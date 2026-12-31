"""Load local or Hugging Face models and serve them through their family kernels at an OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable

from providerone import cli_args
from providerone.gguf_file import is_gguf_source
from providerone.server import stacks, thinking_notes
from providerone.serve_options import (
    CUDA_HEAD_OPTIONS as _CUDA_HEAD_OPTIONS,
    check as _check_serve_options,
    check_numbers as _check_serve_numbers,
    companion_config as _companion_config,
    prepare_service_options as _prepare_service_options,
    drafter_metadata_source as _drafter_metadata_source,
    name_priority as _name_priority,
    served_name,
    vision_options as _vision_options,
)

COMMANDS = ("serve", "pull", "models", "info", "update", "tui", "quantize")


@dataclass(frozen=True)
class _OwnedExpertQualification:
    """Trusted Python-only entry; never a parser, environment or admin option."""
    before_listener: Callable[[Any], None]
    host_obligation: tuple = ()
    execution_rows: int | None = None
    reference_tiles: bool = False
    grouped_gate_up: object = None
    device_obligation: tuple = ()

    def __post_init__(self):
        if self.host_obligation and (type(self.host_obligation) is not tuple or len(self.host_obligation) != 2
                or type(self.host_obligation[0]) is not int or not 0 < self.host_obligation[0] <= (1 << 63) - 1
                or type(self.host_obligation[1]) is not str or len(self.host_obligation[1]) != 64
                or any(char not in "0123456789abcdef" for char in self.host_obligation[1])):
            raise TypeError("private qualification requires bounded host bytes and SHA256 provenance")
        if type(self.host_obligation) is not tuple:
            raise TypeError("private qualification host obligation must be a tuple")
        if (type(self.device_obligation) is not tuple or self.device_obligation and (
                len(self.device_obligation) != 2 or type(self.device_obligation[0]) is not int
                or not 0 < self.device_obligation[0] <= (1 << 63) - 1
                or type(self.device_obligation[1]) is not str
                or not self.host_obligation or self.device_obligation[1] != self.host_obligation[1])):
            raise TypeError("private qualification device bytes require the same admitted host/input SHA lifetime")
        if not callable(self.before_listener):
            raise TypeError("private qualification requires its receipt/containment owner")
        if self.grouped_gate_up is not None:
            from providerone.cuda.sm70.gguf_ops import _GroupedGateUp
            from providerone.families.qwen4_exp.cuda.onecat_experts import OneCatGU

            if type(self.grouped_gate_up) not in (_GroupedGateUp, OneCatGU):
                raise TypeError("private grouped gate/up requires its typed preparation selector")
        if type(self.reference_tiles) is not bool:
            raise TypeError("private reference tile preparation must be a literal boolean")
        if self.execution_rows is not None and (
                type(self.execution_rows) is not int or not 1 <= self.execution_rows <= 65535):
            raise TypeError("private execution rows must be an integer in 1..65535")


def _private_owned_qualification(args):
    request = getattr(args, "_owned_expert_qualification", None)
    if request is not None and type(request) is not _OwnedExpertQualification:
        raise TypeError("invalid private owned-expert qualification capability")
    return request


def build_parser() -> argparse.ArgumentParser:
    """The ``providerone`` parser with this module's subcommand handlers."""

    return cli_args.build_parser(
        {"serve": cmd_serve, "pull": cmd_pull, "models": cmd_models, "update": cmd_update,
         "info": cmd_info, "quantize_plan": cmd_quantize_plan}
    )


def _refuse_former_settings() -> None:
    """Settings under the project's name before 2026-12-31 are read nowhere: one that is still set (an API key, a memory
    reserve) must stop the start, not be passed over."""
    former = sorted(name for name, value in os.environ.items() if value and name.startswith("TENSORFOLD_"))
    if former:
        raise ValueError("these settings have new names: "
                         + ", ".join(f"{name} is PROVIDERONE_{name.removeprefix('TENSORFOLD_')}" for name in former))


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # ``providerone MODEL ...`` is ``providerone serve MODEL ...``
    if argv and not argv[0].startswith("-") and argv[0] not in COMMANDS:
        from providerone import hub

        if Path(argv[0]).expanduser().is_dir() or Path(argv[0]).suffix.lower() == ".gguf" or hub.is_repo_id(argv[0]):
            argv = ["serve", *argv]
    args = build_parser().parse_args(argv)
    try:
        _refuse_former_settings()
        return int(args.func(args) or 0)
    except (FileNotFoundError, ValueError) as exc:
        print(f"providerone: {exc}", file=sys.stderr)
        return 1


def _config_dir(model: str, *, latest: bool = False) -> Path:
    """Resolve model/ancillary metadata before downloading weights for preflight."""

    from providerone import hub

    path = Path(model).expanduser()
    if is_gguf_source(path):
        from providerone.families.qwen4_exp.gguf_assets import prepare

        return prepare(path)
    if path.is_dir():
        return path
    if not hub.is_repo_id(model):
        raise FileNotFoundError(f"{model} is neither a directory nor a Hugging Face repo id (owner/name)")
    return hub.metadata(model, **({"latest": True} if latest else {}))


def cmd_pull(args: argparse.Namespace) -> int:
    from providerone import families, hub

    for repo in args.repos:
        if not hub.is_repo_id(repo):
            raise ValueError(f"{repo} is not a Hugging Face repo id (owner/name)")
        config = _config_dir(repo, latest=True)
        try:
            family = families.detect(config)
        except ValueError:
            family = None  # a draft model, for example
        if family is not None:
            settings = families.read_config(config)
            if families.quant_method(settings) not in families.readable_quants(family):
                families.require_readable(family, settings)
            _note_untested(family, repo)
            check = getattr(family.package, "check", None)
            if check is not None:
                check(config)
        path = hub.pull(repo, revision=config.name)
        required_files = getattr(family.package, "REQUIRED_FILES", {}).get(repo, ()) if family is not None else ()
        if required_files and not hub._cached_weights_complete(path, required_files=required_files):
            raise FileNotFoundError(f"{repo} is missing required files: {', '.join(required_files)}")
        what = f"{family.title} ({family.model_type})" if family is not None else "no model family (a draft model?)"
        print(f"{repo}: {hub.size_of(path) / 1e9:.1f} GB in {path} [{what}]")
        if required_files:
            print(f"[providerone] required model files ready: {', '.join(required_files)}")
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    from providerone import update

    return update.update(check_only=bool(args.check), force=bool(args.force))


def cmd_models(args: argparse.Namespace) -> int:
    from providerone import families

    for kind, family in sorted(families.families().items()):
        package = family.package
        print(f"{family.title} ({kind}; CUDA engine)")
        for repo in getattr(package, "MODELS", ()):
            print(f"  model    {repo}")
        drafter = getattr(package, "CUDA_DRAFTER", getattr(package, "DRAFTER", ""))
        if drafter:
            print(f"  drafter  {drafter}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    from providerone import families

    directory = _config_dir(args.model)
    config = families.read_config(directory)
    text = config.get("text_config", config)
    family = families.detect(directory)
    print(f"model_type   {family.model_type}")
    print(f"family       {family.title} ({family.module})")
    print("engine       CUDA engine")
    for key in (
        "num_hidden_layers",
        "hidden_size",
        "num_experts",
        "num_experts_per_tok",
        "n_routed_experts",
        "vocab_size",
        "max_position_embeddings",
    ):
        if key in text:
            print(f"{key:12s} {text[key]}" if len(key) <= 12 else f"{key} {text[key]}")
    print(f"quantization {families.describe_quantization(config)}")
    bits = getattr(family.package, "CUDA_AFFINE_BITS", ())
    groups = getattr(family.package, "CUDA_AFFINE_GROUPS", ())
    if bits and groups:
        print(f"CUDA formats affine {'/'.join(map(str, bits))}-bit, groups {'/'.join(map(str, groups))}")
    if families.quant_method(config) in families.readable_quants(family):
        print("runs on      NVIDIA GPUs (CUDA)")
    else:
        print(f"runs on      not yet: no {family.title} engine reads these weights. {families.OWN_MODEL_HELP}")
    generation = _generation_config(directory)
    if generation:
        print(f"sampling     {generation}")
    check = getattr(family.package, "check", None)
    if check is not None:
        check(directory)
    return 0


def cmd_quantize_plan(args: argparse.Namespace) -> int:
    """Print an explicit offline recipe without converting or loading weights."""
    import json
    from providerone.offline_quantization import plan_nvfp4

    options = {} if args.recipe is None else {"recipe": args.recipe}
    print(json.dumps(plan_nvfp4(args.model, **options), indent=2, sort_keys=True))
    return 0


def _generation_config(model_dir: Path, *, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    from providerone.checkpoint_metadata import read_json

    config = read_json(model_dir, "generation_config.json") or {}
    if config.get("do_sample") is not None and type(config["do_sample"]) is not bool:
        raise ValueError("generation_config.json do_sample must be a boolean or null")
    # repetition_penalty is the one penalty Hugging Face generation configs carry; vLLM reads it as a default too
    sampling = {k: config[k] for k in ("temperature", "top_k", "top_p", "min_p", "repetition_penalty")
                if config.get(k) is not None}
    if config.get("do_sample") is False:
        sampling["temperature"] = 0.0
    elif config.get("do_sample") is True and "temperature" not in sampling:
        sampling["temperature"] = 1.0
    sampling.update({name: value for name, value in (overrides or {}).items() if value is not None})
    from providerone.server.request_options import parse_numbers

    return parse_numbers(sampling)


def _sampling_defaults(args: argparse.Namespace, model_dir: Path) -> dict[str, Any]:
    from providerone.server.request_options import PENALTY_FIELDS

    return _generation_config(model_dir, overrides={
        name: getattr(args, name, None) for name in ("temperature", "top_k", "top_p", "min_p", *PENALTY_FIELDS)
    })


def _model_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Pass explicit model bindings before constructors acquire model state."""
    options = {name: getattr(args, name) for name in ("eos_token_ids", "chat_template_file", "chat_template_name")
               if getattr(args, name, None) is not None}
    if "chat_template_file" in options:
        options["chat_template_file"] = str(options["chat_template_file"])
    return options


def _check_model_overrides(args: argparse.Namespace, model_dir: Path, config: dict[str, Any]) -> None:
    """Reject invalid explicit bindings from metadata before downloading weights."""
    options = _model_overrides(args)
    if "eos_token_ids" in options:
        from providerone.token_metadata import token_ids

        text = config.get("text_config") or config
        token_ids(options["eos_token_ids"], field="--eos-token-id", vocab_size=text.get("vocab_size"), required=True)
    if "chat_template_file" in options or "chat_template_name" in options:
        from providerone.chat_metadata import resolve_chat_templates

        resolve_chat_templates(model_dir, template_file=options.get("chat_template_file"),
                               template_name=options.get("chat_template_name"))


def _reply_tokens(args: argparse.Namespace, model_dir: Path) -> int:
    """Explicit launch limit, then HF's reply-only limit, then the server default.

    HF max_length includes the input, so it is not a reply-token default.
    """
    if args.max_tokens is not None:
        return int(args.max_tokens)  # existing request owners clamp explicit limits to at least one
    from providerone.checkpoint_metadata import read_json

    generation = read_json(model_dir, "generation_config.json") or {}
    value = generation.get("max_new_tokens")
    source = "generation_config.json max_new_tokens"
    if value is None:
        value, source = 4096, "default max tokens"
    if type(value) is not int or value < 1:
        raise ValueError(f"{source} must be a positive integer")
    return value


def _model_context(model_dir: Path) -> int:
    from providerone.families import read_config

    config = read_config(model_dir)
    text = config.get("text_config") or config
    limit = text.get("max_position_embeddings") or config.get("max_position_embeddings")
    return int(limit) if isinstance(limit, int) and limit > 0 else 0


def _drafter(family: Any, choice: str, *, model_dir: Path | None = None) -> str:
    """The draft model directory for ``--drafter`` (auto: the family's draft model if it has been pulled)."""

    from providerone import hub

    if choice in ("", "none"):
        return ""
    if choice != "auto":
        if getattr(family, "model_type", "") in ("qwen4_exp", "qwen3_8_flash_next"):
            path = Path(choice).expanduser()
            if is_gguf_source(path):
                return str(_drafter_metadata_source(choice))
        return str(hub.resolve(choice))
    repo = getattr(family.package, "CUDA_DRAFTER", getattr(family.package, "DRAFTER", ""))
    if model_dir is not None:
        select = getattr(family.package, "cuda_drafter", None)
        if select is not None:
            repo = select(model_dir)
    if not repo:
        return ""
    found = hub.cached(repo)
    if found is None or not hub._cached_weights_complete(found):
        print(f"[providerone] no draft model: `providerone pull {repo}` once to draft with it", flush=True)
        return ""
    return str(found)


def _note_untested(family: Any, model: str) -> None:
    """Explain that an unlisted Hugging Face checkpoint runs when its storage format matches the family kernels."""

    from providerone import families, hub

    tested = tuple(getattr(family.package, "MODELS", ())) + tuple(
        filter(None, [getattr(family.package, "DRAFTER", "")])
    )
    if hub.is_repo_id(model) and model not in tested:
        print(
            f"[providerone] note: {model} is not a checkpoint ProviderOne is tested with ({', '.join(tested) or 'none'}). "
            f"It runs when its format matches what the {family.title} kernels read: replies stay exact to serial "
            f"decoding, speed and quality are unmeasured. {families.OWN_MODEL_HELP}",
            flush=True,
        )


def _check_backend(choice: str, family: Any) -> None:
    """Validate the requested serving backend for parsed and Python callers."""

    if choice not in ("auto", "cuda"):
        raise ValueError(f"Unsupported backend {choice!r}; use cuda")
    if not hasattr(family.package, "cuda_engine"):
        raise ValueError(f"{family.title} has no CUDA engine")


def _apply_prefill_rows(args: argparse.Namespace) -> None:
    """`--prefill-rows` takes precedence over PROVIDERONE_PREFILL_ROWS: the engine, every rank and the execution
    identity read the one resolver (geometry.indexed_prefill_rows) through that variable."""

    if getattr(args, "prefill_rows", None) is not None:
        from providerone.cuda.geometry import PREFILL_ROWS_ENV

        os.environ[PREFILL_ROWS_ENV] = str(args.prefill_rows)


def _serve_cuda(args: argparse.Namespace, family: Any, model_dir: Path, context: int | None = None) -> int:
    """Serve a CUDA configuration already validated by ``cmd_serve`` before its weight resolution."""

    qualification = _private_owned_qualification(args)
    _apply_prefill_rows(args)

    sampling = _sampling_defaults(args, model_dir)  # refuse invalid defaults before acquiring the engine
    reply_tokens = _reply_tokens(args, model_dir)
    if getattr(args, "tokenizer_file", None) is not None:      # before the engine, templates or grammars read it
        from providerone.token_metadata import use_tokenizer

        print(use_tokenizer(args.tokenizer_file, model_dir).line(), flush=True)
    started = time.perf_counter()
    no_drafts = bool(args.no_drafts or getattr(args, "draft_method", "auto") == "none")
    if getattr(family, "model_type", "") == "deepseek_v41" and getattr(args, "draft_method", "auto") == "dspark":
        drafter = str(Path(args.drafter).expanduser().resolve(strict=True))
    else:
        drafter = "" if no_drafts else _drafter(family, args.drafter, model_dir=model_dir)
    options: dict[str, Any] = {
        "drafter": drafter,
        "tp": int(args.tp),
        "rank": int(args.rank),
        "master": args.master,
        "master_port": int(args.master_port),
        "no_drafts": no_drafts,
    }
    if qualification is not None:
        options["_owned_expert_native"] = True
        if qualification.grouped_gate_up is not None:
            options["_owned_expert_gate_up"] = qualification.grouped_gate_up
        if qualification.reference_tiles:
            options["_reference_owner_tiles"] = True
        if qualification.host_obligation:
            options["_owned_qualification_host"] = qualification.host_obligation
        if qualification.device_obligation:
            options["_owned_qualification_device"] = qualification.device_obligation
        if qualification.execution_rows is not None:
            options["execution_rows"] = qualification.execution_rows
    options.update(_model_overrides(args))
    if getattr(args, "draft_method", "auto") != "auto":
        options["draft_method"] = args.draft_method
    if getattr(args, "dspark_fixed_depth", None) is not None:
        options["dspark_fixed_depth"] = args.dspark_fixed_depth
    for option, capability in _CUDA_HEAD_OPTIONS:
        if getattr(args, option, False) and getattr(family.package, capability, False):
            options[option] = True
    if getattr(args, "prefix_cache_bytes", None) is not None:
        options["prefix_cache_bytes"] = args.prefix_cache_bytes
    if getattr(family.package, "CUDA_DRAFTER_BITS", False) and getattr(args, "drafter_bits", None) is not None:
        options["drafter_bits"] = args.drafter_bits
    if getattr(args, "draft_rows", None) is not None:
        options["draft_rows"] = args.draft_rows
    if getattr(args, "expert_ranks", 1) > 1:
        options.update(expert_ranks=args.expert_ranks, expert_shards=args.expert_shards)
    if getattr(args, "expert_tensor_parallel_size", None) is not None:
        options["expert_tensor_parallel_size"] = args.expert_tensor_parallel_size
    for name in ("expert_placement", "expert_balance_state", "expert_balance_sample_every", "expert_balance_half_life"):
        if (value := getattr(args, name, None)) is not None:
            options[name] = value
    if getattr(args, "no_expert_balance", False):
        options["no_expert_balance"] = True
    if getattr(args, "kv_full_windows", None) is not None:
        options["kv_full_windows"] = args.kv_full_windows
    if getattr(args, "kv_short_window", None) is not None:
        options["kv_short_window"] = args.kv_short_window
    if getattr(args, "prefix_host_bytes", None) is not None:
        options["prefix_host_bytes"] = args.prefix_host_bytes
    for name in ("prefix_value_halflife", "prefix_pin_ttl", "prefix_pin_slots", "prefix_pin_fraction",
                 "prefix_host_retain", "prefix_host_retain_tokens"):
        if (value := getattr(args, name, None)) is not None:
            options[name] = value
    for name in ("kv_persist_dir", "kv_persist_max_bytes"):
        if (value := getattr(args, name, None)) is not None:
            options[name] = value
    if getattr(args, "prefix_host_shared", False):
        options["prefix_host_shared"] = True
    if getattr(args, "serving_profile_root", None) is not None:
        options["serving_profile_root"] = args.serving_profile_root
    if getattr(args, "execution_profile_manifest", None) is not None:
        options["execution_profile_manifest"] = args.execution_profile_manifest
    if getattr(args, "family_manifest", None) is not None:
        options["family_manifest"] = args.family_manifest
        options["_prepared_family_plan"] = getattr(args, "_prepared_family_plan", None)
    if getattr(args, "position_profile_manifest", None) is not None:
        options["position_profile_manifest"] = args.position_profile_manifest
    if getattr(args, "media_profile_manifest", None) is not None:
        options["media_profile_manifest"] = args.media_profile_manifest
    if getattr(args, "no_graphs", False):
        options["graphs"] = False
    for name in ("max_waiting_input_bytes", "max_waiting_input_bytes_per_principal", "output_queue_tokens", "queue_timeout_s", "retention_policy"):
        if getattr(args, name, None) is not None:
            options[name] = getattr(args, name)
    if getattr(args, "indexer_history", "gpu") != "gpu":
        options["indexer_history"] = args.indexer_history
    if getattr(args, "vram_experts_pin", "off") != "off":
        options["vram_experts_pin"] = args.vram_experts_pin
    if getattr(args, "kv_dtype", "bf16") != "bf16":
        options["kv_dtype"] = args.kv_dtype
    for name in ("kv_key_dtype", "kv_value_dtype"):
        if getattr(args, name, None) is not None:
            options[name] = getattr(args, name)
    options.update(_vision_options(args))
    if getattr(args, "companions", None) is not None:
        options["companions"] = args.companions
    if args.mtp_drafts is not None:
        options["mtp_drafts"] = int(args.mtp_drafts)
    if args.ple_on_ssd:
        options["ple_on_ssd"] = True
    if getattr(args, "vram_experts", None) is not None:
        options["vram_experts"] = args.vram_experts
    if getattr(args, "mtp_confidence", None) is not None:
        options["mtp_confidence"] = float(args.mtp_confidence)
    if getattr(args, "decode_share", None) is not None:
        options["decode_share"] = float(args.decode_share)
    if getattr(args, "yarn_factor", None) is not None:
        options["yarn_factor"] = args.yarn_factor
    options["context"] = context if context is not None else args.context
    options["context_explicit"] = args.context is not None or getattr(args, "position_profile_manifest", None) is not None
    parallel_auto = str(args.parallel).strip().lower() == "auto"
    streams = 1 if parallel_auto else _parallel(args.parallel)
    adaptive_sessions = getattr(family.package, "CUDA_ADAPTIVE_SESSIONS", False)
    if parallel_auto and adaptive_sessions:
        options["parallel_auto"] = True
    deepseek_full_windows = family.model_type == "deepseek_v41" and options.get("kv_full_windows") is not None
    if streams > 1 or (not parallel_auto and (adaptive_sessions or deepseek_full_windows)):
        options["parallel"] = streams
    if getattr(args, "checkpoint_slots", None) is not None and getattr(family.package, "CUDA_CHECKPOINT_SLOTS", False):
        options["checkpoint_slots"] = int(args.checkpoint_slots)
    served = served_name(args)
    where = f", rank {args.rank} of {args.tp}" if args.tp > 1 else ""
    print(f"[providerone] loading {served}: {family.title} ({family.model_type}) on CUDA{where}", flush=True)
    from providerone.cuda import precision, prompt_precision

    asked = getattr(args, "prefill_fp8", None)
    prompt_precision.set_fp8(prompt_precision.FP8_BY_DEFAULT if asked is None else asked)  # before any weight loads
    chosen = getattr(args, "precision", None)
    precision.set_mode(chosen or precision.CHECKPOINT)
    engine = family.package.cuda_engine(model_dir, **options)
    # Serving runs the scheduler/decode loop beside HTTP threads that render and tokenize prompts in Python. With
    # the default 5 ms GIL switch interval a decode-like loop ran +59% slower (mean) while another thread rendered a
    # prompt; at 0.5 ms the penalty was +12% (CPU measurement). Set after loading, for every serving rank.
    sys.setswitchinterval(5e-4)
    if getattr(args, "family_manifest", None) is not None:
        args._prepared_family_plan = None
        options.pop("_prepared_family_plan", None)
    owners = {"engine": engine}
    primary = None
    try:
        if qualification is not None:
            qualification.before_listener(engine)
        if getattr(args, "expert_ranks", 1) > 1 and args.rank != 0:
            # Expert-only followers have no backbone/HTTP precision factory.
            # The leader validates those options against its actual weights.
            stacks.arm()
            print(f"[providerone] expert rank {args.rank} ready; following rank 0", flush=True)
            _follow(engine, args.rank, owners)
            return 0
        weights = getattr(engine, "w", None)
        fp8 = prompt_precision.fp8() and bool(getattr(weights, "fast_prefill", False))
        if asked and not fp8 and getattr(weights, "precision", "full") == precision.CHECKPOINT:
            raise ValueError(
                "--prefill-fp8 needs a supported --precision full prompt path; "
                "this checkpoint retains its native prompt arithmetic"
            )
        if asked and not fp8:
            raise ValueError(
                "--prefill-fp8: this checkpoint's prompt matmuls have no FP8 kernel (EXL3 packs, MLX formats "
                "other than Qwen's 4-bit g64, Flash Next without MXFP8 layers); drop the flag"
            )
        stacks.arm()  # its warmup may have loaded a compiler that took USR1
        if (args.tp > 1 or getattr(args, "expert_ranks", 1) > 1) and args.rank != 0:
            print(f"[providerone] rank {args.rank} ready in {time.perf_counter() - started:.1f}s, following rank 0", flush=True)
            _follow(engine, args.rank, owners)
            return 0
        from providerone.cuda.server import App, Server, make_handler, serve
        from providerone.server.request_body import LIMIT as HTTP_BODY_LIMIT

        app_class = getattr(family.package, "CUDA_APP", None) or App
        record_limits = getattr(args, "_api_record_limits", None)
        vision_max_images = getattr(args, "vision_max_images", None)
        vision_image_tokens = getattr(args, "vision_image_tokens", None)
        app = app_class(
            engine,
            model_dir,
            served,
            default_thinking=bool(args.thinking),
            sampling=sampling,
            max_tokens=reply_tokens,
            context_window=context if context is not None else args.context,
            reasoning_effort=args.reasoning_effort,
            thinking_budget=int(args.thinking_budget),
            thinking_loop_guard=bool(args.thinking_loop_guard),
            vision_max_images=vision_max_images,
            **({"vision_image_tokens": vision_image_tokens} if vision_image_tokens is not None else {}),
            aliases=list(args.alias),
            background_ids=frozenset(_name_priority(args)),
            max_pending_requests=getattr(args, "max_pending_requests", None),
            max_http_connections=getattr(args, "max_http_connections", None),
            max_http_body_bytes=(None if record_limits is None else
                                 max(HTTP_BODY_LIMIT, record_limits.max_operation_bytes)),
            logical_api_limits=record_limits,
            startup_owner=lambda partial: owners.update(app=partial),
            **({"max_pending_requests_per_principal": args.max_pending_requests_per_principal}
               if getattr(args, "max_pending_requests_per_principal", None) is not None else {}),
            **{name: value for name, value in _model_overrides(args).items() if name != "eos_token_ids"},
        )
        owners["app"] = app
        from providerone.server.gc_pauses import GcPauses, freeze_startup

        freeze_startup()        # startup's objects (weights, graphs, a restored prefix tier) never walked again
        app.gc_pauses = owners["gc_pauses"] = GcPauses().install()   # /stats gc: this process's collection pauses
        _configure_api_records(args, app, owners)
        model_sampling = getattr(app.template, "default_temperature", None) is not None
        displayed = app.sampling if model_sampling else sampling
        shown = (
            "greedy"
            if float(displayed.get("temperature", 1.0)) <= 0 or (model_sampling and displayed["top_p"] == 0)
            else ", ".join(f"{k} {v}" for k, v in displayed.items())
        )
        effective_context = app.effective_context_window
        _show_model_bindings(engine.eos, app.template.provenance(), reply_tokens)
        own = getattr(weights, "precision", "") == precision.CHECKPOINT
        prompts = ("FP8 activations" if fp8 else "the checkpoint math" if own else
                   "fp16 activations" if getattr(getattr(weights, "cfg", None), "execution_dtype", None) == "float16"
                   else "bf16 activations")
        print(
            f"[providerone] serving {served} at http://{args.host}:{args.port}/v1 on CUDA{where} "
            f"(sampling: {shown}; drafts: {'off' if no_drafts else 'on'}; prompts: {prompts}; "
            f"context: {'unlimited' if effective_context is None else effective_context}; "
            f"loaded in {time.perf_counter() - started:.1f}s)",
            flush=True,
        )
        app.auth = getattr(args, "auth", None)
        note = thinking_notes.startup(model_dir, app.default_thinking,
                                      template_source=app.template.selected().source.source)
        if note:
            print(note, flush=True)
        server = Server((args.host, int(args.port)), make_handler(app),
                        max_connections=getattr(args, "max_http_connections", None))
        owners["server"] = server
        serve(app, args.host, int(args.port), server=server,
              drain_s=getattr(args, "shutdown_drain_s", 45.0))
        return 0
    except BaseException as error:
        primary = error
        raise
    finally:
        _close_serving(owners, primary)


def _parallel(value: Any) -> int:
    """Resolve an explicit CUDA parallelism limit."""

    try:
        return max(1, int(value))
    except ValueError:
        raise SystemExit(f"--parallel takes a number or auto, not {value!r}") from None


def _family_defaults(args: argparse.Namespace, family: Any, config_dir: Path) -> None:
    """Fill in the options this launch left out with the family's measured values (its ``cuda_serve_defaults``)."""

    choose = getattr(family.package, "cuda_serve_defaults", None)
    chosen = {} if choose is None else choose(args, config_dir)
    chosen = {name: value for name, value in chosen.items() if getattr(args, name, None) != value}
    vars(args).update(chosen)
    if chosen and getattr(args, "rank", 0) == 0:
        print("[providerone] options left out, set to their measured values: "
              + " ".join(f"--{name.replace('_', '-')} {value}" for name, value in chosen.items()), flush=True)


def cmd_serve(args: argparse.Namespace) -> int:
    qualification = _private_owned_qualification(args)
    _check_serve_numbers(args)
    _prepare_service_options(args)
    from providerone.server.authentication import configure

    args.auth = configure(args)
    for name in ("max_pending_requests_per_principal", "max_waiting_input_bytes_per_principal"):
        if getattr(args, name, None) is not None and not args.auth.enabled:
            raise ValueError("--" + name.replace("_", "-") + " requires configured API keys before model loading")
    from providerone import families, hub
    if not args.no_update_check:
        from providerone import update

        update.check_in_background()
        news = update.first_run_notice()
        if news:
            print(news, flush=True)
    config_dir = _config_dir(args.model)
    family = families.detect(config_dir)
    if args.ple_on_ssd and not getattr(family.package, "CUDA_PLE_ON_SSD", False):
        raise ValueError(f"--ple-on-ssd: {family.title} has no n-gram (PLE) tables to read from SSD")
    _check_backend(args.backend, family)
    if qualification is not None and getattr(family.package, "__name__", "") != "providerone.families.qwen4_exp":
        raise ValueError("private owned qualification requires Flash Next CUDA")
    _family_defaults(args, family, config_dir)
    _check_serve_options(args, family, config_dir)
    args.companions = _companion_config(args, family)
    settings = families.read_config(config_dir)
    families.require_readable(family, settings)
    if (family.model_type == "qwen4_exp"
            and (families.quant_method(settings) == "gguf" or getattr(args, "family_manifest", None) is not None)
            and not getattr(args, "_kv_dtype_explicit", False)):
        args.kv_dtype = "fp16"
    _check_model_overrides(args, config_dir, settings)
    _sampling_defaults(args, config_dir)
    _reply_tokens(args, config_dir)
    _note_untested(family, args.model)
    required_files = getattr(family.package, "REQUIRED_FILES", {}).get(args.model, ())
    check = getattr(family.package, "check", None)
    positions = None
    if getattr(args, "family_manifest", None) is not None:
        from providerone.families.qwen4_exp.cuda.sm70_nvfp4_weights import model_plan

        def check(directory):
            # This explicit recipe owns the complete per-tensor contract;
            # the unchanged legacy checker only admits expert-only NVFP4.
            selected_rope = (positions.target.rope if positions is not None else
                             family.package.rope_parameters(directory, getattr(args, "yarn_factor", None)))
            previous = getattr(args, "_prepared_family_plan", None)
            if previous is not None and previous[1].directory == Path(directory).resolve():
                previous[1].manifest.check_cached(args.family_manifest, directory)
                if previous[0].cfg.rope == selected_rope:
                    return
            args._prepared_family_plan = model_plan(directory, args.family_manifest,
                (int(args.rank), int(args.tp)), rope=selected_rope, eos_token_ids=getattr(args, "eos_token_ids", None))
    if check is not None and getattr(args, "family_manifest", None) is None:
        check(config_dir)  # preserve the existing legacy format preflight order
    native_context = _model_context(config_dir)
    context_limit = native_context
    rope_hook = getattr(family.package, "rope_parameters", None)
    if getattr(args, "position_profile_manifest", None) is not None:
        from providerone.families.qwen4_exp.position_profile import prepare_position_vectors, resolve_position_profile
        from providerone.families.qwen4_exp.cuda import DEPTH
        from providerone.families.qwen4_exp.cuda.speculation import checkpoint_method
        from providerone.families.qwen4_exp.kv_formats import get_pair

        # Resolve selected companion metadata, not its weight download. The
        # engine independently revalidates these exact roles before allocation.
        companions = {}
        method = "none"
        enabled = not (args.no_drafts or getattr(args, "draft_method", "auto") == "none")
        depth = 0 if not enabled else (
            DEPTH if args.mtp_drafts is None else int(args.mtp_drafts))
        if enabled:
            method = "mtp" if depth else "none"
            choice = getattr(args, "drafter", "auto")
            source = (_drafter_metadata_source(choice) if choice not in ("", "none", "auto") else
                      _drafter(family, choice, model_dir=config_dir))
            if source:
                selected = checkpoint_method(source)
                method = selected if selected == "dflash2" or depth else "none"
                if method in ("mtp", "dflash2"):
                    companions[method] = Path(source)
        positions = resolve_position_profile(config_dir,
            requested_context=args.context if args.context not in (None, 0) else None,
            yarn_factor=getattr(args, "yarn_factor", None), manifest_path=args.position_profile_manifest,
            companion_configs=companions)
        pair = get_pair(getattr(args, "kv_dtype", "bf16"), getattr(args, "kv_key_dtype", None),
                        getattr(args, "kv_value_dtype", None))
        positions.validate_method(method, pair.identity, 3 if method == "dflash2" else depth)
        prepare_position_vectors(positions, mtp_active=method == "mtp")
        context_limit = positions.target.max_rows
    elif rope_hook is not None:
        context_limit = rope_hook(config_dir, getattr(args, "yarn_factor", None)).context_limit
    context = (context_limit if args.context is None or
               getattr(args, "position_profile_manifest", None) is not None and args.context == 0 else int(args.context))
    if context < 0:
        raise ValueError("--context must be 0 or a positive token count")
    if context_limit and context > context_limit:
        raise ValueError(f"--context {context} exceeds this model's {context_limit}-token window")
    if check is not None and getattr(args, "family_manifest", None) is not None:
        check(config_dir)  # cache only the already resolved/CPU-checked target transform
    needs_full_snapshot = hub.is_repo_id(args.model) and not hub._cached_weights_complete(
        config_dir, required_files=required_files
    )
    model_dir = hub.resolve(args.model, required_files=required_files,
                            **({"revision": config_dir.name} if hub.is_repo_id(args.model) else {}))
    if needs_full_snapshot and check is not None:
        check(model_dir)  # checks that need the complete index, such as an MTP head

    stacks.start()  # `kill -USR1 <pid>` prints every thread's Python stack
    return _serve_cuda(args, family, model_dir, context)


def _configure_api_records(args: argparse.Namespace, app: Any, owners: dict[str, Any]) -> None:
    """Own the explicitly configured logical store before publishing HTTP handlers."""
    path = getattr(args, "api_record_store", None)
    if path is None:
        return
    from providerone.cleanup import rollback
    from providerone.server.api_records import ApiRecordLimits, ApiRecordStore

    limits = getattr(args, "_api_record_limits", None)
    if type(limits) is not ApiRecordLimits:
        raise ValueError("API record limits must be resolved before model startup")
    store = ApiRecordStore(path, limits=limits)
    try:
        owners["api_records"] = store
    except BaseException as primary:
        rollback(store, primary, store.close)
    if getattr(args, "retention_policy", None) is not None:
        owners["engine"].bind_api_record_store(store)
    app.api_record_store = store


def _follow(engine, rank: int, owners: dict[str, Any]) -> None:
    """A tensor-parallel follower: its startup heap frozen and its slow collections logged (any rank's pause stalls
    every rank at the next collective; ``gc_pauses``), then rank 0's announcements until shutdown."""
    from providerone.server.gc_pauses import GcPauses, freeze_startup

    freeze_startup()        # (before the timer: startup's collection is not a serving pause)
    owners["gc_pauses"] = GcPauses(label=f"rank {rank} ").install()
    engine.follow()


def _close_serving(owners: dict[str, Any], primary: BaseException | None) -> None:
    """Drain the handlers before releasing the app and its engine, preserving cleanup failures."""

    failures = []
    drained = True
    for name, method in (("server", "server_close"), ("app", "close"), ("engine", "close"),
                         ("api_records", "close"), ("gc_pauses", "close")):
        resource = owners.get(name)
        if resource is None:
            continue
        if name in ("app", "engine", "api_records") and not drained:
            continue  # a handler may still use its model
        try:
            close = getattr(resource, method, None)
            if close is not None:
                close()
        except BaseException as failure:
            failures.append(failure)
            if name in ("app", "engine", "api_records") or (name == "server" and not getattr(resource, "handlers_drained", False)):
                drained = False
    if failures:
        error = primary if primary is not None else failures[0]
        other = [failure for failure in failures if failure is not error]
        if other:
            if len(other) == 1:
                raise error from other[0]
            raise error from BaseExceptionGroup("serving cleanup failures; owned state remains retained", other)
        raise error


def _show_model_bindings(eos: Any, template: dict[str, str], reply_tokens: int) -> None:
    """Report preparation-owned bindings, never reread files to describe active state."""
    print(f"[providerone] model metadata: EOS {list(eos)}; template {template['source']} "
          f"({template['name']}, sha256 {template['sha256']}); default reply {max(1, reply_tokens)} tokens", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
