"""Serve options a backend or family has no path for, refused before any weight is downloaded."""

from __future__ import annotations

import argparse
import inspect
import math
import sys
import threading
from pathlib import Path
from typing import Any

from tensorfold.gguf_file import is_gguf_source

# Boolean Gemma 4 CUDA serve options and the family capability that admits each one.
CUDA_HEAD_OPTIONS = (("lossless_head", "CUDA_LOSSLESS_HEAD"),
                     ("delta4_head", "CUDA_DELTA4_HEAD"),
                     ("prepare_global_prompt", "CUDA_PREPARE_GLOBAL_PROMPT"),
                     ("dflash_head_w4a16", "CUDA_DFLASH_HEAD_W4A16"),
                     ("clip_sampled_verification", "CUDA_CLIP_SAMPLED_VERIFICATION"),
                     ("spark_global_gqa", "CUDA_SPARK_GLOBAL_GQA"),
                     ("spark_sampled_q", "CUDA_SPARK_SAMPLED_Q"))


def check_numbers(args: argparse.Namespace) -> None:
    """Validate CLI floats before downloads or accelerator/resource acquisition.

    A finite temperature at or below 0 stays greedy; top-p, like min-p, must lie in [0, 1], the range every request
    and both servers' samplers require (a default outside it would fail each request that inherits it);
    memory budgets and decode-share have nonnegative units, SSD pools positive.
    Integer clamping/default policies remain with their existing owners.
    """

    from tensorfold.server.request_limits import optional_limit
    from tensorfold.server.request_options import PENALTY_FIELDS

    eos = getattr(args, "eos_token_ids", None)
    if eos is not None and (not eos or any(type(token) is not int or token < 0 for token in eos)):
        raise ValueError("--eos-token-id must be a nonnegative integer (repeat for multiple IDs)")

    for name in ("max_http_connections", "max_pending_requests", "max_pending_requests_per_principal", "max_engine_calls",
                 "max_waiting_input_bytes", "max_waiting_input_bytes_per_principal", "output_queue_tokens"):
        optional_limit(getattr(args, name, None), "--" + name.replace("_", "-"))
    if (getattr(args, "max_pending_requests_per_principal", None) is not None
            and getattr(args, "max_pending_requests", None) is None):
        raise ValueError("--max-pending-requests-per-principal requires --max-pending-requests")
    parallel = getattr(args, "parallel", None)
    if parallel is not None and str(parallel).strip().lower() != "auto":
        try:
            int(parallel)
        except ValueError:
            # refused before any download; the serve paths parse the same value
            raise ValueError(f"--parallel takes a number or auto, not {parallel!r}") from None
    timeout = getattr(args, "queue_timeout_s", None)
    if timeout is not None and (type(timeout) not in (int, float) or not 0 < timeout <= threading.TIMEOUT_MAX):
        raise ValueError("--queue-timeout-s must be positive, finite and within the runtime wait range")
    budgets = ("prompt_cache_gib", "spill_gib", "pass_cache_gib", "mlx_cache_gib", "ssd_experts")
    for name in (*budgets, "temperature", "top_p", "min_p", *PENALTY_FIELDS, "decode_share", "mtp_confidence",
                 "yarn_factor"):
        value = getattr(args, name, None)
        if value is None:
            continue
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{flag} must be a finite number")
        if name in budgets or name == "decode_share":
            if value < 0 or (name == "ssd_experts" and value == 0):
                raise ValueError(f"{flag} must be {'positive' if name == 'ssd_experts' else 'nonnegative'}")
        if name in ("top_p", "min_p", "mtp_confidence") and not 0 <= value <= 1:
            raise ValueError(f"{flag} must be between 0 and 1")
        if name in ("presence_penalty", "frequency_penalty") and not -2 <= value <= 2:
            raise ValueError(f"{flag} must be between -2 and 2")
        if name == "repetition_penalty" and value <= 0:
            raise ValueError(f"{flag} must be greater than 0")


def prepare_service_options(args: argparse.Namespace) -> None:
    """Freeze explicit cross-field policies before authentication/model owners."""
    from tensorfold.families.qwen4_exp.cuda.retention_policy import parse_retention_policy

    args.retention_policy = parse_retention_policy(**{name: getattr(args, name, None) for name in (
        "retention_tier", "retained_sessions", "retention_lifetime_s", "retention_ram_bytes",
        "retention_chunk_bytes", "retention_progress_bytes", "retention_overlap_bytes")})
    record_store, record_limits = getattr(args, "api_record_store", None), getattr(args, "api_record_limits", None)
    if (record_store is None) != (record_limits is None):
        raise ValueError("--api-record-store and --api-record-limits must be configured together")
    args._api_record_limits = None
    if record_limits is not None:
        from tensorfold.server.request_limits import optional_limit
        from tensorfold.tensor_file import read_metadata_json
        from tensorfold.server.api_records import ApiRecordLimits

        if optional_limit(getattr(args, "max_http_connections", None), "--max-http-connections") is None:
            raise ValueError("durable API records require explicit positive --max-http-connections")
        args._api_record_limits = ApiRecordLimits.from_record(read_metadata_json(record_limits))


def drafter_metadata_source(value: str) -> Path:
    """Resolve a companion without preparing a second target text frontend."""
    from tensorfold import hub

    path = Path(value).expanduser()
    if is_gguf_source(path):
        from tensorfold.gguf_file import resolve_gguf

        selected = resolve_gguf(path)
        if selected is None:
            raise FileNotFoundError(f"{value} is not an existing GGUF companion")
        return selected
    if path.is_dir():
        return path
    if not hub.is_repo_id(value):
        raise FileNotFoundError(f"{value} is neither a drafter directory nor a Hugging Face repo id")
    return hub.metadata(value)


def served_name(args: argparse.Namespace) -> str:
    """The served model id: ``--name``, else a repo id's last segment or the resolved model path's name.

    Both serve paths and the ``--name-priority`` check use it, so a priority for the default id always matches.
    Only the path is resolved: a GGUF source is named by its file or directory, not its prepared cache directory.
    """

    if getattr(args, "name", ""):
        return args.name
    from tensorfold import hub

    model = str(args.model).rstrip("/")
    return model.split("/")[-1] if hub.is_repo_id(str(args.model)) else Path(model).expanduser().resolve().name


def name_priority(args: argparse.Namespace) -> dict[str, str]:
    """``--name-priority ID=background`` parsed: the id and the priority word it defaults to. No I/O."""

    parsed: dict[str, str] = {}
    for entry in getattr(args, "name_priority", None) or []:
        model_id, sep, priority = str(entry).partition("=")
        if not sep or not model_id.strip() or priority.strip().lower() != "background":
            raise ValueError(f"--name-priority takes ID=background, not {entry!r}")
        parsed[model_id.strip()] = "background"
    return parsed


def check(args: argparse.Namespace, family: Any, backend: str, config_dir: Any = None) -> None:
    """Refuse KV cache, draft rule, image, tokenizer, share, slot and precision options the backend or family can't
    serve."""

    placement = getattr(args, "expert_placement", None)
    balance_state = getattr(args, "expert_balance_state", None)
    balance_disabled = getattr(args, "no_expert_balance", False)
    balance_sampling = any(getattr(args, setting, None) is not None for setting in (
        "expert_balance_sample_every", "expert_balance_half_life"))
    etp = getattr(args, "expert_tensor_parallel_size", None)
    if (placement is not None or balance_state is not None or balance_disabled or balance_sampling) and (
            backend != "cuda" or getattr(family, "model_type", "") != "deepseek_v41" or getattr(args, "tp", None) != 8):
        raise ValueError("expert placement and balance history require DeepSeek-V4.1 GGUF on CUDA with --tp 8")
    if balance_disabled and (placement is not None or balance_state is not None or balance_sampling):
        raise ValueError("--no-expert-balance cannot be combined with expert placement or history settings")
    if etp is not None:
        model_type = getattr(family, "model_type", "")
        if model_type == "deepseek_v41":
            from tensorfold.families.deepseek_v4.cuda.weights import checked_etp

            checked_etp(etp)
        elif type(etp) is not int or etp not in (2, 4, 8):
            raise ValueError("--expert-tensor-parallel-size must be 2, 4 or 8")
        if (backend != "cuda" or model_type not in ("qwen4_exp", "qwen3_8_flash_next", "deepseek_v41")
                or type(getattr(args, "tp", None)) is not int or args.tp != 8):
            raise ValueError("--expert-tensor-parallel-size requires Flash Next or DeepSeek-V4.1 GGUF on CUDA with --tp 8")
        if (getattr(args, "expert_ranks", 1) != 1 or getattr(args, "expert_shards", None) is not None
                or getattr(args, "vram_experts", None) is not None or getattr(args, "indexer_history", "gpu") != "gpu"):
            raise ValueError("--expert-tensor-parallel-size requires resident TP8 GPU histories and expert banks")
        from tensorfold.gguf_file import resolve_gguf

        source = config_dir if config_dir is not None else getattr(args, "model", None)
        if source is None or resolve_gguf(source) is None:
            raise ValueError("--expert-tensor-parallel-size requires a local GGUF checkpoint")

    if getattr(args, 'delta4_head', False) and getattr(args, 'lossless_head', False):
        raise ValueError('--delta4-head and --lossless-head are mutually exclusive')

    if getattr(args, "max_pending_requests_per_principal", None) is not None and backend != "cuda":
        raise ValueError("--max-pending-requests-per-principal currently requires the CUDA server")
    family_manifest = getattr(args, "family_manifest", None)
    if family_manifest is not None:
        from tensorfold.tensor_file import read_metadata_json
        from tensorfold.families.qwen4_exp.cuda.sm70_weight_manifest import PROFILE

        declared = read_metadata_json(family_manifest)
        numerical = declared.get("numerical")
        if (backend != "cuda" or getattr(family, "model_type", "") not in ("qwen4_exp", "qwen3_8_flash_next")
                or getattr(args, "precision", None) != "full"
                or not isinstance(numerical, dict) or numerical.get("profile") != PROFILE
                or declared.get("transforms") != []):
            raise ValueError("--family-manifest requires the declared Flash Next SM70 NVFP4 profile and explicit --precision full")
        if getattr(args, "execution_profile_manifest", None) is not None:
            raise ValueError("SM70 NVFP4 measured execution profiles require separate qualification; this recipe executes the reference provider")
        if any(getattr(args, name, None) is not None for name in
               ("tokenizer_file", "chat_template_file", "chat_template_name")):
            raise ValueError("this SM70 family manifest pins the source's default tokenizer/template; overrides require a different implemented profile")
        if any(getattr(args, name, None) is None for name in ("max_pending_requests", "max_http_connections")):
            raise ValueError("adaptive SM70 serving requires explicit positive --max-pending-requests and --max-http-connections")
        if getattr(args, "indexer_history", "gpu") != "gpu":
            raise ValueError("--family-manifest requires compact GPU indexing; full raw RAM archives are unsupported")
    method = getattr(args, "draft_method", "auto")
    if method not in ("auto", "none", "mtp", "dspark", "dflash2"):
        raise ValueError("--draft-method must be auto, none, mtp, dspark or dflash2")
    if method != "auto" and (backend != "cuda" or method not in getattr(family.package, "CUDA_DRAFT_METHODS", ())):
        raise ValueError("--draft-method requires a CUDA model with the selected proposal method")
    fixed_depth = getattr(args, "dspark_fixed_depth", None)
    ds41_dspark = method == "dspark" and getattr(family, "model_type", "") == "deepseek_v41"
    if fixed_depth is not None and not ds41_dspark:
        raise ValueError("--dspark-fixed-depth requires DeepSeek-V4.1 CUDA --draft-method dspark")
    if ds41_dspark:
        from tensorfold.families.deepseek_v4 import ROTOR_KV_DTYPE, check_cuda_dspark_depth

        if getattr(args, "no_drafts", False):
            raise ValueError("DeepSeek-V4.1 CUDA DSpark cannot use --no-drafts")
        check_cuda_dspark_depth(getattr(args, "mtp_drafts", None), fixed_depth)
        drafter = getattr(args, "drafter", "auto")
        if not drafter or drafter in ("auto", "none") or not Path(drafter).expanduser().is_dir():
            raise ValueError("DeepSeek-V4.1 CUDA DSpark requires --drafter with a local FT bundle directory")
        if (getattr(args, "tp", 1) != 8 or getattr(args, "kv_dtype", None) != ROTOR_KV_DTYPE
                or getattr(args, "kv_full_windows", None) is None or getattr(args, "no_graphs", False)
                or getattr(args, "yarn_factor", None) is not None):
            raise ValueError("DeepSeek-V4.1 CUDA DSpark requires TP8 RotorQuant Q4, "
                             "native YaRN, CUDA graphs and --kv-full-windows (auto or N)")
    draft_rows = getattr(args, "draft_rows", None)
    if draft_rows is not None:
        if (backend != "cuda" or not getattr(family.package, "CUDA_DRAFT_ROWS", False)
                or type(draft_rows) is not int or not 2 <= draft_rows <= 128):
            raise ValueError("--draft-rows requires supported CUDA DFlash and an integer from 2 through 128")
        if _cuda_streams(getattr(args, "parallel", "auto")) > 1 and draft_rows > 16:
            raise ValueError("--draft-rows supports at most 16 rows with --parallel")
    ranks = getattr(args, "expert_ranks", 1)
    shards = getattr(args, "expert_shards", None)
    if ranks != 1 or shards is not None:
        if backend != "cuda" or getattr(family, "model_type", "") != "qwen4_exp":
            raise ValueError("expert parallelism is supported by Flash Next CUDA only")
        if getattr(args, "tp", 1) != 1 or getattr(args, "vram_experts", None) is None:
            raise ValueError("expert parallelism requires --tp 1 and --vram-experts GIB|auto")
        from tensorfold.cuda.capacity import config
        from tensorfold.cuda.expert_parallel import ownership
        ownership(ranks, shards, getattr(args, "rank", 0), int(config(config_dir)["num_experts"]))
    history = getattr(args, "indexer_history", "gpu")
    if history not in ("gpu", "ram"):
        raise ValueError("--indexer-history must be gpu or ram")
    if history == "ram":
        if backend != "cuda" or getattr(family, "model_type", "") not in ("qwen4_exp", "qwen3_8_flash_next"):
            raise ValueError("--indexer-history ram requires Flash Next GGUF on CUDA/SM70")
        from tensorfold.gguf_file import resolve_gguf

        source = config_dir if config_dir is not None else getattr(args, "model", None)
        if source is None or resolve_gguf(source) is None and family_manifest is None:
            raise ValueError("--indexer-history ram requires a local Flash Next GGUF checkpoint")
    serving_root = getattr(args, "serving_profile_root", None)
    if serving_root is not None:
        from tensorfold.families.qwen4_exp.cuda.serving_profiles import profile_root
        from tensorfold.server.request_limits import require_finite_endpoint_limits

        require_finite_endpoint_limits(max_pending_requests=getattr(args, "max_pending_requests", None),
                                      max_http_connections=getattr(args, "max_http_connections", None))
        profile_root(serving_root)
    manifest = getattr(args, "execution_profile_manifest", None)
    media_manifest = getattr(args, "media_profile_manifest", None)
    if getattr(args, "no_graphs", False) and (backend != "cuda" or (
            getattr(family, "model_type", "") != "qwen4_exp"
            and not (getattr(getattr(family, "package", None), "CUDA_TP8", False) and getattr(args, "tp", 1) == 8))):
        raise ValueError("--no-graphs is supported by Flash Next and the CUDA_TP8 families (Gemma 4, DeepSeek-V4.1) at --tp 8 on CUDA")
    if media_manifest is not None:
        from tensorfold.gguf_file import resolve_gguf

        source = config_dir if config_dir is not None else getattr(args, "model", None)
        if (backend != "cuda" or getattr(family, "model_type", "") != "qwen4_exp"
                or source is None or resolve_gguf(source) is None
                or getattr(args, "tp", 1) != 8 or getattr(args, "indexer_history", "gpu") != "gpu"
                or not getattr(args, "vision", False) or not getattr(args, "no_graphs", False)
                or getattr(args, "draft_method", "auto") == "dspark"):
            raise ValueError("--media-profile-manifest requires --vision, --no-graphs and resident Flash Next GGUF TP8 GPU histories without DSpark")
        if any(getattr(args, name, None) is not None for name in ("vision_max_images", "vision_image_tokens")) or getattr(args, "vision_offload", False):
            raise ValueError("media profile owns all media limits and fixed encoder placement; legacy vision overrides do not apply")
    positions = getattr(args, "position_profile_manifest", None)
    if positions is not None:
        from tensorfold.gguf_file import resolve_gguf

        source = config_dir if config_dir is not None else getattr(args, "model", None)
        if (backend != "cuda" or getattr(family, "model_type", "") not in ("qwen4_exp", "qwen3_8_flash_next")
                or source is None or resolve_gguf(source) is None and family_manifest is None):
            raise ValueError("--position-profile-manifest requires an explicit Flash Next CUDA/SM70 provider")
        if getattr(args, "draft_method", "auto") == "dspark":
            raise ValueError("DSpark position profile manifests require a separately implemented positional role")
        from tensorfold.cuda.capacity import config
        from tensorfold.families.qwen4_exp.cuda.history_placement import HistoryPlacement

        declared = config(source)
        kv_heads = int(declared["num_key_value_heads"])
        entry = resolve_gguf(source)
        if entry is not None:
            from tensorfold.families.qwen4_exp.gguf import metadata_config

            actual = metadata_config(entry)["text_config"]["num_key_value_heads"]
            if kv_heads != actual:
                raise ValueError("declared KV geometry differs from authoritative GGUF layout")
            kv_heads = actual
        if history != "gpu" or not HistoryPlacement.supports(getattr(args, "tp", 1), kv_heads):
            raise ValueError("--position-profile-manifest requires supported unique TP8 GPU histories")
    if manifest is not None or serving_root is not None:
        from tensorfold.gguf_file import resolve_gguf

        source = config_dir if config_dir is not None else getattr(args, "model", None)
        if (backend != "cuda" or getattr(family, "model_type", "") not in ("qwen4_exp", "qwen3_8_flash_next")
                or history != "gpu" or getattr(args, "vram_experts", None) is not None
                or source is None or resolve_gguf(source) is None):
            raise ValueError("--execution-profile-manifest/--serving-profile-root selection requires resident Flash Next GGUF GPU histories on SM70")
    host_bytes = getattr(args, "prefix_host_bytes", None)
    if host_bytes is not None and (type(host_bytes) is not int or not 0 <= host_bytes <= sys.maxsize):
        raise ValueError("--prefix-host-bytes must be a nonnegative byte count")
    gemma_tp8 = backend == "cuda" and getattr(family, "model_type", "") in ("gemma4", "gemma4_text", "deepseek_v41") \
        and getattr(args, "tp", 1) == 8
    if host_bytes and not gemma_tp8 and (
            backend != "cuda" or getattr(family, "model_type", "") not in ("qwen4_exp", "qwen3_8_flash_next")
            or history != "gpu" or getattr(args, "vram_experts", None) is not None):
        raise ValueError("--prefix-host-bytes requires Flash Next CUDA GGUF GPU histories, or Gemma 4 or DeepSeek-V4.1 "
                         "on eight V100s (--tp 8)")
    halflife = getattr(args, "prefix_value_halflife", None)
    if halflife is not None:
        from tensorfold.families.qwen4_exp.cuda.prefix_index import checked_halflife
        checked_halflife(halflife)
        if not gemma_tp8:
            raise ValueError("--prefix-value-halflife requires Gemma 4 or DeepSeek-V4.1 on eight V100s (--tp 8)")
    pin = [getattr(args, f"prefix_pin_{name}", None) for name in ("ttl", "slots", "fraction")]
    if any(value is not None for value in pin):
        from tensorfold.families.qwen4_exp.cuda.prefix_pins import checked_pins
        checked_pins(*pin)
        if not gemma_tp8:
            raise ValueError("--prefix-pin-ttl/--prefix-pin-slots/--prefix-pin-fraction require Gemma 4 or "
                             "DeepSeek-V4.1 on eight V100s (--tp 8)")
    persist_dir, persist_bytes = getattr(args, "kv_persist_dir", None), getattr(args, "kv_persist_max_bytes", None)
    if persist_bytes is not None and (persist_dir is None or type(persist_bytes) is not int
                                      or not 0 < persist_bytes <= sys.maxsize):
        raise ValueError("--kv-persist-max-bytes requires --kv-persist-dir and a positive byte count")
    if persist_dir is not None and (backend != "cuda" or getattr(family, "model_type", "") != "deepseek_v41"
                                    or getattr(args, "tp", 1) != 8 or host_bytes == 0):
        raise ValueError("--kv-persist-dir requires DeepSeek-V4.1 CUDA serving on eight V100s (--tp 8) with the host "
                         "prefix tier")
    windows = getattr(args, "kv_full_windows", None)
    if getattr(args, "kv_short_window", None) is not None and (
            backend != "cuda" or getattr(family, "model_type", "") not in ("qwen4_exp", "qwen3_8_flash_next")
            or history != "gpu" or getattr(args, "vram_experts", None) is not None or type(windows) is not int
            or str(getattr(args, "parallel", "auto")).strip().lower() == "auto"
            or _cuda_streams(getattr(args, "parallel", "auto")) <= windows):
        raise ValueError("--kv-short-window requires Flash Next CUDA GGUF GPU histories with --parallel P above "
                         "--kv-full-windows N")
    if windows is not None and backend == "cuda" and getattr(family, "model_type", "") == "deepseek_v41":
        if getattr(args, "tp", 1) != 8 or windows != "auto" and (type(windows) is not int or windows < 1):
            raise ValueError("DeepSeek-V4.1 supports --kv-full-windows auto or N >= 1 on CUDA --tp 8")
        if (type(windows) is int and str(getattr(args, "parallel", "auto")).strip().lower() != "auto"
                and windows > _cuda_streams(getattr(args, "parallel", "auto"))):
            raise ValueError("DeepSeek-V4.1 --kv-full-windows N cannot exceed --parallel")
    elif windows is not None:
        if backend != "cuda" or getattr(family, "model_type", "") not in ("qwen4_exp", "qwen3_8_flash_next"):
            raise ValueError("--kv-full-windows requires Flash Next CUDA or DeepSeek-V4.1 CUDA with auto")
        from tensorfold.families.qwen4_exp.ram_experts import check_kv_full_windows
        from tensorfold.gguf_file import resolve_gguf
        resident_gguf = family_manifest is not None or config_dir is not None and resolve_gguf(config_dir) is not None
        adaptive_gguf = resident_gguf and history == "gpu" and getattr(args, "vram_experts", None) is None
        if windows == "auto":
            if not adaptive_gguf:
                raise ValueError("--kv-full-windows auto requires resident GGUF GPU histories and automatic capacity")
        elif type(windows) is not int or windows < 1:
            check_kv_full_windows(windows, streams=1, vram_experts=None)
        elif not adaptive_gguf:
            check_kv_full_windows(windows, streams=_cuda_streams(getattr(args, "parallel", "auto")),
                                  vram_experts=getattr(args, "vram_experts", None), tp=getattr(args, "tp", 1),
                                  resident_gguf=resident_gguf)
    if backend == "cuda":
        _cuda_topology(args, family)
    if backend == "mlx" and getattr(family, "model_type", "") == "qwen3_5_moe" and not getattr(args, "no_drafts", False):
        cap = getattr(args, "mtp_drafts", None)
        if cap is not None:
            if type(cap) is not int or cap < 0:
                raise ValueError("Qwen3.6 MoE --mtp-drafts must be a nonnegative integer")
            if getattr(args, "drafter", "auto") not in ("auto", "none", ""):
                raise ValueError("Qwen3.6 MoE --mtp-drafts selects its included MTP layer; it cannot be combined with "
                                 "an explicit separate --drafter")
    if getattr(args, "max_engine_calls", None) is not None and backend != "mlx":
        raise ValueError("--max-engine-calls bounds the MLX engine RPC queue and is supported on MLX only")
    if getattr(args, "trust_model_code", False):
        if backend != "mlx" or not getattr(family.package, "MLX_MODEL_FILE", False):
            raise ValueError("--trust-model-code requires an MLX family recipe that uses the provider's model_file")
    ram = getattr(args, "vram_experts", None)
    pin = getattr(args, "vram_experts_pin", "off")
    if pin not in ("off", "auto", "on") or pin != "off" and (ram is None or backend != "cuda"):
        raise ValueError("--vram-experts-pin requires supported CUDA --vram-experts and off, auto or on")
    if getattr(args, "ssd_experts", None) is not None and backend == "cuda":
        raise ValueError("--ssd-experts is supported on MLX only; on CUDA, RAM-backed experts use --vram-experts GIB")
    if ram is not None:
        if ram != "auto" and (isinstance(ram, bool) or not isinstance(ram, (int, float))
                              or not math.isfinite(ram) or ram <= 0):
            raise ValueError("--vram-experts must be auto or a finite positive GiB count")
        if getattr(args, "ssd_experts", None) is not None:
            raise ValueError("--vram-experts and --ssd-experts cannot be combined")
        check_ram = getattr(family.package, "check_vram_experts", None)
        if backend != "cuda" or check_ram is None:
            raise ValueError("--vram-experts is supported by Flash Next affine 4-bit on CUDA only")
        check_ram(config_dir, ram, tp=getattr(args, "tp", 1))
    if getattr(args, "yarn_factor", None) is not None:
        if backend != "cuda" or not hasattr(family.package, "rope_parameters"):
            raise ValueError("--yarn-factor is supported by Flash Next, Qwen3.8 dense, Qwen3.6 and DeepSeek-V4.1 on CUDA only")
        family.package.rope_parameters(config_dir, args.yarn_factor)
    if getattr(args, "vision_urls", False) and not getattr(args, "vision", False):
        raise ValueError("--vision-urls needs --vision")
    images = getattr(args, "vision_max_images", None)
    tokens = getattr(args, "vision_image_tokens", None)
    if (images is not None or tokens is not None) and backend == "cuda" and getattr(family, "model_type", "") == "deepseek_v41":
        raise ValueError("remove --vision-max-images and --vision-image-tokens for DeepSeek-V4.1 CUDA; "
                         "images share the prompt-plus-reply context")
    if images is not None:
        if type(images) is not int or images < 1:
            raise ValueError("--vision-max-images must be a positive integer")
        if not getattr(args, "vision", False):
            raise ValueError("--vision-max-images needs --vision")
    if tokens is not None:
        if type(tokens) is not int or not 1 <= tokens <= 65536:
            raise ValueError("--vision-image-tokens must be from 1 to 65,536")
        if not getattr(args, "vision", False):
            raise ValueError("--vision-image-tokens needs --vision")
        if backend != "cuda":
            raise ValueError("--vision-image-tokens sets the CUDA Qwen image budget; the MLX towers size their "
                             "workspace for 4,096 visual tokens")
    if getattr(args, "vision_offload", False):
        if not getattr(args, "vision", False):
            raise ValueError("--vision-offload needs --vision")
        if backend != "cuda":
            raise ValueError("--vision-offload is for the CUDA backend; the Mac's image tower already shares host memory")
    if getattr(args, "tokenizer_file", None) is not None:
        if backend != "cuda":
            raise ValueError("--tokenizer is read by the CUDA server; MLX serves the checkpoint's tokenizer")
        if getattr(args, "vision", False):         # the vision processors encode image prompts with their own tokenizer
            raise ValueError("--tokenizer encodes text prompts only: image prompts would keep the checkpoint's "
                             "tokenizer, so it cannot be combined with --vision")
        if int(getattr(args, "tp", 1) or 1) > 1 or int(getattr(args, "expert_ranks", 1) or 1) > 1:
            raise ValueError("--tokenizer is admitted in one process: several ranks would each compile grammars from "
                             "their own tokenizer, unchecked against rank 0's, so it serves one rank only")
    if getattr(args, "vision", False) and media_manifest is None:  # Legacy checkpoints keep their own tower admission.
        if family.model_type == "glm5_next" and backend != "mlx":
            raise ValueError("GLM-5.3-Flash image input is currently MLX-only")
        from tensorfold.families import read_config
        from tensorfold.vision.config import validate_vision_config

        validate_vision_config(read_config(config_dir) if config_dir else {}, family.model_type)
        if family.model_type == "qwen4_exp" and backend != "cuda":
            raise ValueError("--vision for Flash Next runs on the CUDA engine; the MLX path has no image tower yet")
    share = getattr(args, "decode_share", None)
    if share is not None and backend == "cuda" and not getattr(family.package, "CUDA_DECODE_SHARE", False):
        raise ValueError("--decode-share sets the Mac server's share, and Flash Next's on CUDA; this CUDA engine "
                         "schedules its prompt chunks itself and does not take it")
    if share is not None and share < 0:
        raise ValueError(f"--decode-share is 0 (whole prompts first) or more, not {share}")
    kv = getattr(args, "kv_dtype", "bf16")
    if kv != "bf16" and backend != "cuda":
        raise ValueError(f"--kv-dtype {kv} is a CUDA engine option: the MLX path caches keys and values as bf16")
    supported = getattr(family.package, "CUDA_KV_DTYPES", ("bf16",))
    if kv not in supported:
        raise ValueError(f"{family.title} on CUDA serves a {' or '.join(supported)} KV cache, not --kv-dtype {kv}")
    if "fp16" in (kv, getattr(args, "kv_key_dtype", None), getattr(args, "kv_value_dtype", None)):
        from tensorfold.gguf_file import resolve_gguf

        if (backend != "cuda" or getattr(family, "model_type", "") != "qwen4_exp"
                or resolve_gguf(config_dir or args.model) is None and family_manifest is None):
            raise ValueError("--kv-dtype fp16 requires the Flash Next GGUF FP16 execution provider")
    for name in ("kv_key_dtype", "kv_value_dtype"):
        value = getattr(args, name, None)
        if value is None:
            continue
        flag = "--" + name.replace("_", "-")
        if backend != "cuda" or not getattr(family.package, "CUDA_KV_PAIRS", False):
            raise ValueError(f"{flag} is supported by Flash Next on CUDA only")
        if value not in supported:
            raise ValueError(f"{flag} {value!r}: choose {' or '.join(supported)}")
    slots = getattr(args, "checkpoint_slots", None)
    if slots is not None and backend == "cuda" and getattr(family.package, "CUDA_CHECKPOINT_SLOTS", False):
        if slots < 1:
            raise ValueError(f"--checkpoint-slots is 1 or more, not {slots}")
        if _cuda_streams(getattr(args, "parallel", "auto")) < 2:
            raise ValueError(f"--checkpoint-slots sets the prompt states {family.title}'s concurrent decoder keeps on "
                             "CUDA (--parallel 2 or more); one stream keeps 4, which share its attention buffer")
    if getattr(args, "drafter_bits", None) is not None and backend == "cuda" \
            and not getattr(family.package, "CUDA_DRAFTER_BITS", False):
        raise ValueError(f"--drafter-bits: {family.title} on CUDA runs its draft model at one fixed precision; drop "
                         "the flag")
    cache_bytes = getattr(args, "prefix_cache_bytes", None)
    if cache_bytes is not None:
        if type(cache_bytes) is not int or not 0 <= cache_bytes <= sys.maxsize:
            raise ValueError("--prefix-cache-bytes must be a nonnegative native byte count")
        if backend != "cuda" or not getattr(family.package, "CUDA_PREFIX_CACHE_BYTES", False):
            raise ValueError("--prefix-cache-bytes requires Gemma 4 MoE on CUDA")
        from tensorfold.families import read_config
        cache_config = read_config(config_dir if config_dir is not None else args.model)
        family.package.check_cuda_prefix_cache_metadata(cache_config)
    head_config = None
    for option, capability in CUDA_HEAD_OPTIONS:
        value = getattr(args, option, False)
        flag = "--" + option.replace("_", "-")
        if type(value) is not bool:
            raise ValueError(f"{flag} must be a boolean")
        if value:
            model_format = ('' if option == 'clip_sampled_verification' else 'CT NVFP4' if option == 'delta4_head' else
                            'CT NVFP4 or ModelOpt' if option in ('prepare_global_prompt','dflash_head_w4a16') else 'ModelOpt')
            if backend != "cuda" or not getattr(family.package, capability, False):
                raise ValueError(f"{flag} requires Gemma 4 {model_format} MoE on CUDA")
            if option == 'clip_sampled_verification' and (getattr(args, 'no_drafts', False)
                    or getattr(args, 'draft_method', 'auto') == 'none'):
                raise ValueError('--clip-sampled-verification requires enabled DFlash')
            if option == 'dflash_head_w4a16' and (getattr(args,'no_drafts',False)
                    or getattr(args,'draft_method','auto')=='none' or type(getattr(args,'drafter_bits',None)) is not int
                    or args.drafter_bits!=8):
                raise ValueError('--dflash-head-w4a16 requires enabled DFlash and --drafter-bits 8')
            if head_config is None:
                from tensorfold.families import read_config

                head_config = read_config(config_dir if config_dir is not None else args.model)
            if option == 'clip_sampled_verification':
                family.package.check_cuda_clipped_verification_metadata(head_config, flag=flag)
            elif option == 'delta4_head':
                family.package.check_cuda_delta4_moe_metadata(head_config, flag=flag)
            elif option in ('dflash_head_w4a16', 'prepare_global_prompt'):
                family.package.check_cuda_prepared_global_prompt_metadata(head_config, flag=flag)
            else:
                family.package.check_cuda_modelopt_moe_metadata(head_config, flag=flag)
    fp8 = getattr(family.package, "CUDA_PREFILL_FP8", False) and backend == "cuda"
    if getattr(args, "prefill_fp8", None) and not fp8:              # asked for by name, not a default
        raise ValueError(f"--prefill-fp8 picks FP8 prompt kernels on CUDA; {family.title} on "
                         f"{'CUDA' if backend == 'cuda' else 'MLX'} has none (its prompts run bf16 activations)")
    priorities = name_priority(args)
    if priorities and backend != "cuda":
        raise ValueError("--name-priority is a CUDA server option: the MLX server has its own background rule")
    if priorities:
        served = served_name(args)
        ids = {served, *(str(a).strip() for a in getattr(args, "alias", None) or () if str(a).strip())}
        bad = sorted(set(priorities) - ids)
        if bad:
            raise ValueError(f"--name-priority names {', '.join(bad)}, not --name or an --alias "
                             f"({', '.join(sorted(ids))})")
    confidence = getattr(args, "mtp_confidence", None)
    if confidence is not None:
        engine = getattr(family.package, "cuda_engine", None) if backend == "cuda" else None
        if engine is None or "mtp_confidence" not in inspect.signature(engine).parameters:
            raise ValueError(f"--mtp-confidence sets where a CUDA engine's MTP chains stop; {family.title} on "
                             f"{'CUDA' if backend == 'cuda' else 'MLX'} has no such rule")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"--mtp-confidence is a probability from 0 to 1, not {confidence}")
    _adaptive_service_limits(args, family, backend, config_dir)
    _fifo_options(args, family, backend, config_dir)


def _fifo_options(args, family, backend, config_dir):
    """Resolve the actual unique-history admission capability before downloads."""
    bounds = (getattr(args, "max_waiting_input_bytes", None),
              getattr(args, "max_waiting_input_bytes_per_principal", None), getattr(args, "queue_timeout_s", None),
              getattr(args, "output_queue_tokens", None))
    policy = getattr(args, "retention_policy", None)
    if (backend == "cuda" and getattr(family, "model_type", "") in ("gemma4", "gemma4_text")
            and getattr(args, "tp", 1) == 8):
        # Gemma 4 on eight V100s: a bounded wait for a free --parallel lane only (legacy admission).
        if any(value is not None for i, value in enumerate(bounds) if i != 2) or policy is not None:
            raise ValueError("Gemma 4 on eight V100s takes --queue-timeout-s only, not FIFO input/output or retention limits")
        return
    if backend != "cuda" or getattr(family, "model_type", "") not in ("qwen4_exp", "qwen3_8_flash_next"):
        if any(value is not None for value in bounds) or policy is not None:
            raise ValueError("FIFO input/deadline and retention options require actual adaptive Flash Next unique TP8 GPU histories")
        return
    from tensorfold.gguf_file import resolve_gguf
    from tensorfold.families.qwen4_exp.cuda.serving_profiles import validate_service_options

    source = config_dir if config_dir is not None else getattr(args, "model", None)
    sm70 = source is not None and (resolve_gguf(source) is not None or getattr(args, "family_manifest", None) is not None)
    from tensorfold.families.qwen4_exp.cuda import DEPTH
    from tensorfold.families.qwen4_exp.cuda.speculation import checkpoint_method

    method = getattr(args, "draft_method", "auto")
    enabled = not (getattr(args, "no_drafts", False) or method == "none")
    depth = 0 if not enabled else DEPTH if getattr(args, "mtp_drafts", None) is None else int(args.mtp_drafts)
    choice = getattr(args, "drafter", "auto")
    if sm70 and getattr(args, "tp", 1) == 8 and method == "auto" and depth > 0 and choice not in ("", "none", "auto"):
        method = checkpoint_method(drafter_metadata_source(choice))
    validate_service_options(source, {"tp": getattr(args, "tp", 1), "adaptive_sessions": sm70,
        "depth": depth, "draft_method": method,
        **{name: getattr(args, name, None) for name in ("max_waiting_input_bytes", "queue_timeout_s", "retention_policy", "output_queue_tokens",
                                                     "max_waiting_input_bytes_per_principal", "family_manifest", "vram_experts")},
        "indexer_history": getattr(args, "indexer_history", "gpu")})


def _adaptive_service_limits(args, family, backend, config_dir):
    """Require explicit finite endpoint policy before the SM70 model is loaded.

    Counts remain administrator choices. Allocated GPU sessions do not imply a
    particular CPU request/socket backlog, so no numeric default is derived.
    Other providers and the explicitly selected legacy RAM path keep their
    existing optional-cap contract.
    """
    if (backend != "cuda" or getattr(family, "model_type", "") not in ("qwen4_exp", "qwen3_8_flash_next")
            or getattr(args, "indexer_history", "gpu") != "gpu"):
        return
    from tensorfold.gguf_file import resolve_gguf
    from tensorfold.server.request_limits import require_finite_endpoint_limits

    source = config_dir if config_dir is not None else getattr(args, "model", None)
    if source is None or resolve_gguf(source) is None:
        return
    require_finite_endpoint_limits(max_pending_requests=getattr(args, "max_pending_requests", None),
                                   max_http_connections=getattr(args, "max_http_connections", None))


def _cuda_topology(args: argparse.Namespace, family: Any) -> None:
    """Validate rank topology and the selected Flash Next execution envelope before weights are resolved."""

    tp, rank = getattr(args, "tp", 1), getattr(args, "rank", 0)
    from tensorfold.gguf_file import resolve_gguf

    gguf = (getattr(family, "model_type", "") in ("qwen4_exp", "qwen3_8_flash_next")
            and (resolve_gguf(getattr(args, "model", "")) is not None
                 or getattr(args, "family_manifest", None) is not None))
    tp8 = gguf or getattr(getattr(family, "package", None), "CUDA_TP8", False)
    if type(tp) is not int or tp not in (1, 2, 4, 8) or tp == 8 and not tp8:
        raise ValueError("--tp must be 1, 2 or 4; Flash Next GGUF, Gemma 4 CT NVFP4 and DeepSeek-V4.1 GGUF (eight V100s) support 8")
    if type(rank) is not int or rank < 0:
        raise ValueError("--rank must be a nonnegative integer")
    if tp > 1 and not getattr(args, "master", ""):
        raise ValueError("--tp 2/4/8 needs --master: rank 0's address on the link between the ranks")
    if rank >= max(tp, getattr(args, "expert_ranks", 1)):
        raise ValueError(f"--rank {rank} needs --tp {rank + 1} or more")
    if tp == 4 and not gguf and not getattr(family.package, "CUDA_TP4", False):
        raise ValueError(f"--tp 4: {family.title} runs on one or two GPUs on CUDA")
    port = getattr(args, "master_port", 29551)
    # Every follower connects to this same CLI value; no channel advertises a leader's ephemeral port.
    if max(tp, getattr(args, "expert_ranks", 1)) > 1 and (type(port) is not int or not 1 <= port <= 65535):
        raise ValueError("--master-port must be an integer from 1 to 65535 for multiple ranks")
    if getattr(family, "model_type", "") == "qwen4_exp":
        streams = _cuda_streams(getattr(args, "parallel", "auto"))
        if tp > 1 and streams > 1 and not gguf:
            raise ValueError("--parallel decodes several Flash Next requests together on one GPU; with --tp 2 it "
                             "serves one request at a time for now, so drop --parallel")
        if getattr(args, "vision", False) and getattr(args, "media_profile_manifest", None) is None and (streams < 2 or tp != 1):
            raise ValueError("image input on Flash Next runs on one GPU with --parallel 2 or more")


def _cuda_streams(value: Any) -> int:
    """The streams a CUDA engine serves for ``--parallel`` (auto: one), or 2 for a value the serve command refuses itself."""

    text = str(value).strip().lower()
    if text == "auto":
        return 1
    try:
        return max(1, int(text))
    except ValueError:
        return 2


def vision_options(args: argparse.Namespace) -> dict[str, Any]:
    """``--vision``, ``--vision-urls`` and ``--vision-offload`` as a family's load options."""

    if not getattr(args, "vision", False):
        return {}
    return {"vision": True, "vision_urls": bool(getattr(args, "vision_urls", False)),
            "vision_offload": bool(getattr(args, "vision_offload", False))}


__all__ = ["check", "check_numbers", "prepare_service_options", "drafter_metadata_source", "name_priority", "vision_options"]
