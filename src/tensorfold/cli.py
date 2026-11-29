"""Load local or Hugging Face models and serve them through their family kernels at an OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import functools
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any, Callable

from tensorfold import __version__
from tensorfold import cli_args
from tensorfold.server import stacks, thinking_notes
from tensorfold.server.memory_budget import MEMORY_FRACTION
from tensorfold.serve_options import (
    CUDA_HEAD_OPTIONS as _CUDA_HEAD_OPTIONS,
    check as _check_serve_options,
    check_numbers as _check_serve_numbers,
    prepare_service_options as _prepare_service_options,
    drafter_metadata_source as _drafter_metadata_source,
    name_priority as _name_priority,
    vision_options as _vision_options,
)

COMMANDS = ("serve", "pull", "models", "info", "update", "service", "tui", "plan", "quantize")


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
            from tensorfold.cuda.sm70.gguf_ops import _GroupedGateUp
            from tensorfold.families.qwen4_exp.cuda.onecat_experts import OneCatGU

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
    """The ``tensorfold`` parser with this module's subcommand handlers."""

    return cli_args.build_parser(
        {"serve": cmd_serve, "pull": cmd_pull, "models": cmd_models, "update": cmd_update,
         "info": cmd_info, "plan": cmd_plan, "quantize_plan": cmd_quantize_plan}
    )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # ``tensorfold MODEL ...`` is ``tensorfold serve MODEL ...``
    if argv and not argv[0].startswith("-") and argv[0] not in COMMANDS:
        from tensorfold import hub

        if Path(argv[0]).expanduser().is_dir() or Path(argv[0]).suffix.lower() == ".gguf" or hub.is_repo_id(argv[0]):
            argv = ["serve", *argv]
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (FileNotFoundError, ValueError) as exc:
        print(f"tensorfold: {exc}", file=sys.stderr)
        return 1


def _config_dir(model: str, *, latest: bool = False) -> Path:
    """Resolve model/ancillary metadata before downloading weights for preflight."""

    from tensorfold import hub

    path = Path(model).expanduser()
    if path.suffix.lower() == ".gguf" or (path.is_dir() and not (path / "config.json").exists()
                                           and any(path.glob("*.gguf"))):
        from tensorfold.families.qwen4_exp.gguf_assets import prepare

        return prepare(path)
    if path.is_dir():
        return path
    if not hub.is_repo_id(model):
        raise FileNotFoundError(f"{model} is neither a directory nor a Hugging Face repo id (owner/name)")
    return hub.metadata(model, **({"latest": True} if latest else {}))


def cmd_pull(args: argparse.Namespace) -> int:
    from tensorfold import families, hub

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
            readable = [
                b
                for b in families.backends_of(family)
                if families.quant_method(settings) in families.readable_quants(family, b)
            ]
            if not readable:
                families.require_readable(family, settings, families.backends_of(family)[0])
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
            print(f"[tensorfold] required model files ready: {', '.join(required_files)}")
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    from tensorfold import update

    return update.update(check_only=bool(args.check), force=bool(args.force))


def cmd_models(args: argparse.Namespace) -> int:
    from tensorfold import families

    for kind, family in sorted(families.families().items()):
        package = family.package
        print(f"{family.title} ({kind}; {_engines(family)})")
        kernel_package = getattr(package, "KERNEL_PACKAGE", "")
        if kernel_package:
            print(f"  kernels  {kernel_package.removeprefix('tensorfold.kernels.').replace('.', '/')}")
        for repo in getattr(package, "MODELS", ()):
            print(f"  model    {repo}")
        drafter = getattr(package, "DRAFTER", "")
        if drafter:
            print(f"  drafter  {drafter}")
    return 0


def _engines(family: Any) -> str:
    """Which backends serve a family: MLX (its lane or serial engine) and CUDA."""

    found = []
    if hasattr(family.package, "load"):
        found.append(f"MLX {'lane engine' if family.lanes else 'serial engine'}")
    if hasattr(family.package, "cuda_engine"):
        found.append("CUDA engine")
    return ", ".join(found) or "no engine"


def cmd_info(args: argparse.Namespace) -> int:
    from tensorfold import families

    directory = _config_dir(args.model)
    config = families.read_config(directory)
    text = config.get("text_config", config)
    family = families.detect(directory)
    print(f"model_type   {family.model_type}")
    print(f"family       {family.title} ({family.module})")
    print(f"engine       {_engines(family)}")
    kernel_package = getattr(family.package, "KERNEL_PACKAGE", "")
    if kernel_package:
        print(f"kernels      {kernel_package.removeprefix('tensorfold.kernels.').replace('.', '/')}")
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
    readers = [
        b for b in families.backends_of(family) if families.quant_method(config) in families.readable_quants(family, b)
    ]
    if readers:
        print(
            f"runs on      {', '.join('NVIDIA GPUs (CUDA)' if b == 'cuda' else 'Apple Silicon (MLX)' for b in readers)}"
        )
    else:
        print(f"runs on      not yet: no {family.title} engine reads these weights. {families.OWN_MODEL_HELP}")
    generation = _generation_config(directory)
    if generation:
        print(f"sampling     {generation}")
    check = getattr(family.package, "check", None)
    if check is not None:
        check(directory)
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    """Estimate local checkpoint weights without loading a model."""

    from tensorfold.cli_plan import cmd_plan as plan

    return plan(args)


def cmd_quantize_plan(args: argparse.Namespace) -> int:
    """Print an explicit offline recipe without converting or loading weights."""
    import json
    from tensorfold.offline_quantization import plan_nvfp4

    options = {} if args.recipe is None else {"recipe": args.recipe}
    print(json.dumps(plan_nvfp4(args.model, **options), indent=2, sort_keys=True))
    return 0


def _generation_config(model_dir: Path, *, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    from tensorfold.checkpoint_metadata import read_json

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
    from tensorfold.server.request_options import parse_numbers

    return parse_numbers(sampling)


def _sampling_defaults(args: argparse.Namespace, model_dir: Path) -> dict[str, Any]:
    from tensorfold.server.request_options import PENALTY_FIELDS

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
        from tensorfold.token_metadata import token_ids

        text = config.get("text_config") or config
        token_ids(options["eos_token_ids"], field="--eos-token-id", vocab_size=text.get("vocab_size"), required=True)
    if "chat_template_file" in options or "chat_template_name" in options:
        from tensorfold.chat_metadata import resolve_chat_templates

        resolve_chat_templates(model_dir, template_file=options.get("chat_template_file"),
                               template_name=options.get("chat_template_name"))


def _reply_tokens(args: argparse.Namespace, model_dir: Path) -> int:
    """Explicit launch limit, then HF's reply-only limit, then the server default.

    HF max_length includes the input, so it is not a reply-token default.
    """
    if args.max_tokens is not None:
        return int(args.max_tokens)  # existing request owners clamp explicit limits to at least one
    from tensorfold.checkpoint_metadata import read_json

    generation = read_json(model_dir, "generation_config.json") or {}
    value = generation.get("max_new_tokens")
    source = "generation_config.json max_new_tokens"
    if value is None:
        value, source = 4096, "default max tokens"
    if type(value) is not int or value < 1:
        raise ValueError(f"{source} must be a positive integer")
    return value


def _model_context(model_dir: Path) -> int:
    from tensorfold.families import read_config

    config = read_config(model_dir)
    text = config.get("text_config") or config
    limit = text.get("max_position_embeddings") or config.get("max_position_embeddings")
    return int(limit) if isinstance(limit, int) and limit > 0 else 0


def _drafter(family: Any, choice: str, backend: str = "mlx", *, mtp_drafts: int | None = None,
             model_dir: Path | None = None) -> str:
    """The draft model directory for ``--drafter`` (auto: the family's draft model if it has been pulled)."""

    from tensorfold import hub

    if choice in ("", "none"):
        return ""
    if (backend == "mlx" and getattr(family, "model_type", "") == "qwen3_5_moe"
            and choice == "auto" and mtp_drafts is not None):
        return ""  # explicit included-MTP selection must not resolve the implicit separate drafter
    if choice != "auto":
        if backend == "cuda" and getattr(family, "model_type", "") in ("qwen4_exp", "qwen3_8_flash_next"):
            path = Path(choice).expanduser()
            if path.suffix.lower() == ".gguf" or (path.is_dir() and not (path / "config.json").exists()
                                                   and any(path.glob("*.gguf"))):
                return str(_drafter_metadata_source(choice))
        return str(hub.resolve(choice))
    # a family that drafts otherwise on CUDA (Qwen3.6 MoE: its MTP layer) declares CUDA_DRAFTER = ""
    repo = getattr(
        family.package, "CUDA_DRAFTER" if backend == "cuda" else "DRAFTER", getattr(family.package, "DRAFTER", "")
    )
    if backend == "cuda" and model_dir is not None:
        select = getattr(family.package, "cuda_drafter", None)
        if select is not None:
            repo = select(model_dir)
    if not repo:
        return ""
    found = hub.cached(repo)
    if found is None or not hub._cached_weights_complete(found):
        print(f"[tensorfold] no draft model: `tensorfold pull {repo}` once to draft with it", flush=True)
        return ""
    return str(found)


def _note_untested(family: Any, model: str) -> None:
    """Explain that an unlisted Hugging Face checkpoint runs when its storage format matches the family kernels."""

    from tensorfold import families, hub

    tested = tuple(getattr(family.package, "MODELS", ())) + tuple(
        filter(None, [getattr(family.package, "DRAFTER", "")])
    )
    if hub.is_repo_id(model) and model not in tested:
        print(
            f"[tensorfold] note: {model} is not a checkpoint TensorFold is tested with ({', '.join(tested) or 'none'}). "
            f"It runs when its format matches what the {family.title} kernels read: replies stay exact to serial "
            f"decoding, speed and quality are unmeasured. {families.OWN_MODEL_HELP}",
            flush=True,
        )


def _backend(choice: str, family: Any) -> str:
    """mlx or cuda: auto picks MLX on macOS and CUDA elsewhere; a family serves only the backends it has."""

    backend = choice if choice != "auto" else ("mlx" if sys.platform == "darwin" else "cuda")
    if backend == "cuda" and not hasattr(family.package, "cuda_engine"):
        raise ValueError(f"{family.title} has no CUDA engine yet: serve it on Apple Silicon")
    if backend == "mlx" and not hasattr(family.package, "load"):
        raise ValueError(f"{family.title} runs on NVIDIA GPUs only (see docs/recipes)")
    return backend


def _apply_prefill_rows(args: argparse.Namespace, environ: Any = os.environ) -> None:
    """`--prefill-rows` takes precedence over TENSORFOLD_PREFILL_ROWS: the engine, every rank and the execution
    identity read the one resolver (geometry.indexed_prefill_rows) through that variable."""

    if getattr(args, "prefill_rows", None) is not None:
        from tensorfold.cuda.geometry import PREFILL_ROWS_ENV

        environ[PREFILL_ROWS_ENV] = str(args.prefill_rows)


def _serve_cuda(args: argparse.Namespace, family: Any, model_dir: Path, context: int | None = None) -> int:
    """Serve a CUDA configuration already validated by ``cmd_serve`` before its weight resolution."""

    from tensorfold import hub
    qualification = _private_owned_qualification(args)
    _apply_prefill_rows(args)

    sampling = _sampling_defaults(args, model_dir)  # refuse invalid defaults before acquiring the engine
    reply_tokens = _reply_tokens(args, model_dir)
    if getattr(args, "tokenizer_file", None) is not None:      # before the engine, templates or grammars read it
        from tensorfold.token_metadata import use_tokenizer

        print(use_tokenizer(args.tokenizer_file, model_dir).line(), flush=True)
    started = time.perf_counter()
    no_drafts = bool(args.no_drafts or getattr(args, "draft_method", "auto") == "none")
    if getattr(family, "model_type", "") == "deepseek_v41" and getattr(args, "draft_method", "auto") == "dspark":
        drafter = str(Path(args.drafter).expanduser().resolve(strict=True))
    else:
        drafter = "" if no_drafts else _drafter(family, args.drafter, "cuda", model_dir=model_dir)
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
    for name in ("prefix_value_halflife", "prefix_pin_ttl", "prefix_pin_slots", "prefix_pin_fraction"):
        if (value := getattr(args, name, None)) is not None:
            options[name] = value
    for name in ("kv_persist_dir", "kv_persist_max_bytes"):
        if (value := getattr(args, name, None)) is not None:
            options[name] = value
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
    served = args.name or (args.model.rstrip("/").split("/")[-1] if hub.is_repo_id(args.model) else model_dir.name)
    where = f", rank {args.rank} of {args.tp}" if args.tp > 1 else ""
    print(f"[tensorfold] loading {served}: {family.title} ({family.model_type}) on CUDA{where}", flush=True)
    from tensorfold.cuda import precision, prompt_precision

    asked = getattr(args, "prefill_fp8", None)
    prompt_precision.set_fp8(prompt_precision.FP8_BY_DEFAULT if asked is None else asked)  # before any weight loads
    chosen = getattr(args, "precision", None)
    precision.set_mode(chosen or precision.CHECKPOINT, asked=chosen is not None)
    engine = family.package.cuda_engine(model_dir, **options)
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
            print(f"[tensorfold] expert rank {args.rank} ready; following rank 0", flush=True)
            engine.follow()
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
            print(f"[tensorfold] rank {args.rank} ready in {time.perf_counter() - started:.1f}s, following rank 0", flush=True)
            engine.follow()
            return 0
        from tensorfold.cuda.server import App, Server, make_handler, serve
        from tensorfold.server.request_body import LIMIT as HTTP_BODY_LIMIT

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
            f"[tensorfold] serving {served} at http://{args.host}:{args.port}/v1 on CUDA{where} "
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


# a resume point begins a prompt chunk when at least this many tokens follow the last chunk start
MIN_CHUNK = 256


def _parallel(value: Any) -> int:
    """``--parallel``: "auto" is up to 8 requests at once; a number caps it."""

    if str(value).strip().lower() == "auto":
        return 8
    try:
        return max(1, int(value))
    except ValueError:
        raise SystemExit(f"--parallel takes a number or auto, not {value!r}") from None


def cmd_serve(args: argparse.Namespace) -> int:
    qualification = _private_owned_qualification(args)
    _check_serve_numbers(args)
    _prepare_service_options(args)
    from tensorfold.server.authentication import configure

    args.auth = configure(args)
    for name in ("max_pending_requests_per_principal", "max_waiting_input_bytes_per_principal"):
        if getattr(args, name, None) is not None and not args.auth.enabled:
            raise ValueError("--" + name.replace("_", "-") + " requires configured API keys before model loading")
    from tensorfold import families, hub
    if not args.no_update_check:
        from tensorfold import update

        update.check_in_background()
        news = update.first_run_notice()
        if news:
            print(news, flush=True)
    config_dir = _config_dir(args.model)
    family = families.detect(config_dir)
    if args.ssd_experts is not None and (args.ssd_experts <= 0 or not hasattr(family.package, "expert_bytes")):
        raise ValueError(
            f"--ssd-experts takes a positive GiB count for a family that streams experts; {family.title} does not"
        )
    if args.ple_on_ssd and not hasattr(family.package, "ple_bytes"):
        raise ValueError(f"--ple-on-ssd: {family.title} has no n-gram (PLE) tables to read from SSD")
    backend = _backend(args.backend, family)
    if qualification is not None and (backend != "cuda" or getattr(family.package, "__name__", "") != "tensorfold.families.qwen4_exp"):
        raise ValueError("private owned qualification requires Flash Next CUDA")
    _check_serve_options(args, family, backend, config_dir)
    if backend == "mlx" and getattr(family.package, "MLX_MODEL_FILE", False):
        from tensorfold.families.model_code import authorize_model_code

        # Refuse executable metadata before downloading weights or starting MLX.
        config = families.read_config(config_dir)
        if config.get("model_file") is not None and not getattr(args, "trust_model_code", False):
            raise ValueError(
                "this checkpoint's model_file executes Python code; use a maintained TensorFold "
                "family recipe or explicitly authorize it with --trust-model-code"
            )
    settings = families.read_config(config_dir)
    families.require_readable(family, settings, backend)
    if (backend == "cuda" and family.model_type == "qwen4_exp"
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
        from tensorfold.families.qwen4_exp.cuda.sm70_nvfp4_weights import model_plan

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
        from tensorfold.families.qwen4_exp.position_profile import prepare_position_vectors, resolve_position_profile
        from tensorfold.families.qwen4_exp.cuda import DEPTH
        from tensorfold.families.qwen4_exp.cuda.speculation import checkpoint_method
        from tensorfold.families.qwen4_exp.kv_formats import get_pair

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
                      _drafter(family, choice, "cuda", model_dir=config_dir))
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
    elif rope_hook is not None and backend in getattr(family.package, "ROPE_BACKENDS", (backend,)):
        rope = rope_hook(config_dir, getattr(args, "yarn_factor", None))
        if rope.rope_type != "default" and backend != "cuda":
            raise ValueError("Flash Next YaRN text RoPE is supported on CUDA only")
        context_limit = rope.context_limit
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
    if backend == "mlx" and getattr(family.package, "MLX_MODEL_FILE", False):
        authorize_model_code(model_dir, trust_model_code=bool(getattr(args, "trust_model_code", False)))

    stacks.start()  # `kill -USR1 <pid>` prints every thread's Python stack: where a silent server waits
    if backend == "cuda":
        return _serve_cuda(args, family, model_dir, context)
    for key, value in getattr(family.package, "MLX_ENV", {}).items():
        os.environ.setdefault(key, value)  # before MLX starts: it reads them once
    import mlx.core as mx

    from tensorfold.server.memory_budget import PROCESS_BYTES, budget_ceiling, configure_mlx, model_fraction, raise_hint

    fraction = model_fraction(family.package)
    memory_limit = configure_mlx(mx, int(float(args.mlx_cache_gib) * 1024**3), fraction=fraction)
    gib = 1024**3
    note = f" ({fraction:.0%} of RAM, this model's allowance)" if fraction > MEMORY_FRACTION else ""
    ceiling = budget_ceiling(mx)
    more = f"; TENSORFOLD_MEMORY_LIMIT_GB can raise it to {ceiling / gib:.1f}" if ceiling > memory_limit + gib else ""
    print(
        f"[tensorfold] memory budget {memory_limit / gib:.1f} GiB{note}: MLX's buffers up to "
        f"{(memory_limit - PROCESS_BYTES) / gib:.1f} GiB, {PROCESS_BYTES / gib:.0f} GiB for the rest of the process"
        f"{more}",
        flush=True,
    )
    checkpoint = sum(path.stat().st_size for path in Path(model_dir).glob("*.safetensors"))
    estimate = getattr(family.package, "weight_bytes", None)
    weights = checkpoint if estimate is None else estimate(model_dir, ple_on_ssd=args.ple_on_ssd)
    if args.ssd_experts is not None:
        weights += int(args.ssd_experts * gib) - family.package.expert_bytes(model_dir)  # the pool, not the stacks
    if weights < checkpoint:
        print(
            f"[tensorfold] weights: {weights / gib:.1f} GiB resident, "
            f"{(checkpoint - weights) / gib:.1f} GiB file-backed",
            flush=True,
        )
    if weights >= memory_limit - PROCESS_BYTES:
        stream = (
            "stream its routed experts from SSD with --ssd-experts GIB (slower), "
            if args.ssd_experts is None and hasattr(family.package, "expert_bytes")
            else ""
        )
        hint = raise_hint(weights + PROCESS_BYTES, ceiling)
        raise ValueError(
            f"{family.title}'s weights ({weights / gib:.1f} GiB) do not fit this server's "
            f"{memory_limit / gib:.1f} GiB memory budget. {hint or 'Serve it'} on a Mac with more memory, "
            f"{stream}or use a smaller or more quantized checkpoint"
        )
    return _serve_mlx(args, family, model_dir, context, required_files, memory_limit, fraction)


def _configure_api_records(args: argparse.Namespace, app: Any, owners: dict[str, Any]) -> None:
    """Own the explicitly configured logical store before publishing HTTP handlers."""
    path = getattr(args, "api_record_store", None)
    if path is None:
        return
    from tensorfold.cleanup import rollback
    from tensorfold.server.api_records import ApiRecordLimits, ApiRecordStore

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


def _close_serving(owners: dict[str, Any], primary: BaseException | None, unwire: Any = None) -> None:
    """Drain returned/partial serving owners; failed drains retain wiring and owners.

    Independent terminal cleanup still runs if an earlier cleanup fails.
    Failed handler drain retains the app/engine; app/engine failure prevents unwiring. Primary failures keep their identity,
    and native exception chaining retains all cleanup/owner context on failure.
    """

    failures = []
    drained = True
    for name, method in (("line", "stop"), ("server", "server_close"), ("app", "close"), ("engine", "close"),
                         ("api_records", "close")):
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
    if unwire is not None and drained:
        try:
            unwire()
        except BaseException as failure:
            failures.append(failure)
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
    print(f"[tensorfold] model metadata: EOS {list(eos)}; template {template['source']} "
          f"({template['name']}, sha256 {template['sha256']}); default reply {max(1, reply_tokens)} tokens", flush=True)


def _serve_mlx(
    args: argparse.Namespace,
    family: Any,
    model_dir: Path,
    context: int,
    required_files: Any,
    memory_limit: int,
    fraction: float = MEMORY_FRACTION,
) -> int:
    """Keep startup and serving resources owned through every failure boundary."""
    import mlx.core as mx
    from tensorfold.server.residency import unwire

    owners: dict[str, Any] = {}
    primary = None
    try:
        return _serve_mlx_start(args, family, model_dir, context, required_files, memory_limit, fraction, owners)
    except BaseException as error:
        primary = error
        raise
    finally:

        def finish_wiring():
            mx.synchronize(mx.default_stream(mx.gpu))
            mx.synchronize(mx.default_stream(mx.cpu))
            unwire(mx)

        _close_serving(owners, primary, finish_wiring)


def _serve_mlx_start(
    args: argparse.Namespace,
    family: Any,
    model_dir: Path,
    context: int,
    required_files: Any,
    memory_limit: int,
    fraction: float,
    owners: dict[str, Any],
) -> int:
    import mlx.core as mx
    from tensorfold import families, hub
    from tensorfold.engine.lane_engine import LaneEngine
    from tensorfold.engine.prefill_plan import PrefillPlan, message_markers
    from tensorfold.server.request_options import drop_penalties

    sampling = _sampling_defaults(args, model_dir)  # before model loading or background workers
    # the Metal engines have no penalty path: requests asking for one are refused, defaults are named and not applied
    unapplied = drop_penalties(sampling)
    if unapplied:
        print(f"[tensorfold] the Metal backend does not apply penalties; not applying defaults {unapplied}",
              file=sys.stderr, flush=True)
    reply_tokens = _reply_tokens(args, model_dir)
    started = time.perf_counter()
    if args.no_drafts:
        drafter = ""
    elif getattr(family, "model_type", "") == "qwen3_5_moe" and args.mtp_drafts is not None:
        drafter = _drafter(family, args.drafter, mtp_drafts=args.mtp_drafts)
    else:
        drafter = _drafter(family, args.drafter)
    parallel = _parallel(args.parallel)
    options: dict[str, Any] = {
        "lane_kernels": args.lane_kernels,
        "drafter": drafter,
        "drafter_bits": 4 if args.drafter_bits is None else args.drafter_bits,
        "parallel": parallel,
    }
    options.update(_vision_options(args))
    if getattr(family.package, "MLX_MODEL_FILE", False):
        options["trust_model_code"] = bool(getattr(args, "trust_model_code", False))
    if args.mtp_drafts is not None:
        options["mtp_drafts"] = int(args.mtp_drafts)
    if getattr(family.package, "__name__", "") == "tensorfold.families.qwen3_5_moe" and args.no_drafts:
        options["mtp_drafts"] = 0  # the serial reference does not acquire an unused optional MTP head
    if args.ple_on_ssd:
        options["ple_on_ssd"] = True
    if args.ssd_experts is not None:
        options["ssd_experts"] = float(args.ssd_experts)
    served = args.name or (args.model.rstrip("/").split("/")[-1] if hub.is_repo_id(args.model) else model_dir.name)
    snapshot_dir = None if str(args.snapshot_dir).lower() == "none" else Path(args.snapshot_dir).expanduser()
    data_closure = data_identity = code_closure = code_identity = None
    identity_passes = {"model": [], "runtime": []}
    roots, extra = {"model": Path(model_dir)}, {}
    if getattr(args, "chat_template_file", None) is not None:
        extra["chat-template"] = Path(args.chat_template_file).expanduser()
    if drafter:
        roots["drafter"] = Path(drafter)
    if snapshot_dir is not None:
        from tensorfold.engine.model_closure import LoaderClosure, runtime_closure
        from tensorfold.engine.model_identity import capture_model_identity
        from importlib.metadata import version

        if getattr(family.package, "__name__", "") == "tensorfold.families.nemotron_h" and args.mtp_drafts != 0:
            from tensorfold.families.nemotron_h.model import find_mtp_head

            head = find_mtp_head(Path(model_dir))
            if head is not None:
                extra["nemotron-mtp"] = head
                options["mtp_head"] = str(head)  # bind the selected external input at the execution boundary
        if (getattr(family.package, "__name__", "") == "tensorfold.families.qwen3_5_moe"
                and not drafter and options.get("mtp_drafts", 0) > 0):
            from tensorfold.families.qwen3_5_moe import mtp_file

            head = mtp_file(Path(model_dir))
            options["mtp_head"] = "" if head is None else str(head)
            if head is not None:
                extra["qwen36-mtp"] = head
        data_closure = LoaderClosure(roots, extra_files=extra)
        data_identity = capture_model_identity(
            data_closure.files,
            runtime_identity={"model_data_schema": 1},
            authorize=data_closure.authorize,
            max_file_bytes=2**63 - 1,
            max_total_bytes=2**64 - 1,
        )
        identity_passes["model"].append(data_identity)
        code_closure = runtime_closure(Path(__file__).resolve().parent, vision=bool(getattr(args, "vision", False)))
        runtime_identity = {
            "implementation_schema": 1,
            "python": list(sys.version_info[:3]),
            "optimize": sys.flags.optimize,
            "mlx": str(mx.__version__),
            "mlx_lm": version("mlx-lm"),
            "tensorfold": __version__,
            "load_options": options,
            "model_overrides": _model_overrides(args),
        }
        code_identity = capture_model_identity(
            code_closure.files,
            runtime_identity=runtime_identity,
            authorize=code_closure.authorize,
            max_file_bytes=2**63 - 1,
            max_total_bytes=2**64 - 1,
        )
        identity_passes["runtime"].append(code_identity)
    print(f"[tensorfold] loading {served}: {family.title} ({family.model_type})", flush=True)
    model, tokenizer = family.package.load(model_dir, **options)
    owners["model"] = model
    from tensorfold.families.tokenizer import apply_model_metadata

    apply_model_metadata(tokenizer, model_dir, **_model_overrides(args))
    if data_closure is not None:
        data_identity.verify_unchanged()
        code_identity.verify_unchanged()
        data_current = data_closure.verify_unchanged(allow_additions=True)
        code_current = code_closure.verify_unchanged(allow_additions=True)
        if len(data_current) != len(data_closure.selections):
            data_closure = LoaderClosure(roots, extra_files=extra)
            data_identity = capture_model_identity(
                data_closure.files,
                runtime_identity={"model_data_schema": 1},
                authorize=data_closure.authorize,
                max_file_bytes=2**63 - 1,
                max_total_bytes=2**64 - 1,
            )
            identity_passes["model"].append(data_identity)
        if len(code_current) != len(code_closure.selections):
            code_closure = runtime_closure(Path(__file__).resolve().parent, vision=bool(getattr(args, "vision", False)))
            code_identity = capture_model_identity(
                code_closure.files,
                runtime_identity=runtime_identity,
                authorize=code_closure.authorize,
                max_file_bytes=2**63 - 1,
                max_total_bytes=2**64 - 1,
            )
            identity_passes["runtime"].append(code_identity)
        # Include every full successor pass; generated inputs never hide a
        # repeated checkpoint/provider read behind the final receipt's timing.
        owners["identity_diagnostics"] = {
            role: {
                "passes": len(receipts),
                "bytes_read": sum(receipt.bytes_read for receipt in receipts),
                "seconds": sum(receipt.elapsed_seconds for receipt in receipts),
            }
            for role, receipts in identity_passes.items()
        }
        diagnostics = owners["identity_diagnostics"]
        print(
            f"[tensorfold] snapshot content identity: model {diagnostics['model']['bytes_read'] / 1024**3:.3f} GiB "
            f"in {diagnostics['model']['seconds']:.3f}s ({diagnostics['model']['passes']} passes); runtime "
            f"{diagnostics['runtime']['bytes_read'] / 1024**3:.3f} GiB in {diagnostics['runtime']['seconds']:.3f}s "
            f"({diagnostics['runtime']['passes']} passes)",
            flush=True,
        )
    engine_kwargs = dict(getattr(family.package, "engine_settings", lambda m: {})(model))
    if required_files:
        print(
            f"[tensorfold] {family.title} MTP head: "
            f"{'active' if not args.no_drafts and getattr(model, 'mtp', None) is not None else 'inactive'}",
            flush=True,
        )
    from tensorfold.engine import prefill_step
    from tensorfold.server.memory_budget import PROCESS_BYTES
    from tensorfold.server.prompt_memory import probe_tokens
    from tensorfold.server.residency import wire_resident

    getattr(model, "release_rounds", lambda: None)()  # load-time checks' rows go before the weights are wired
    wired = wire_resident(mx, memory_limit - PROCESS_BYTES)
    print(f"[tensorfold] {wired / 1024**3:.1f} GiB of weights kept resident", flush=True)
    # prompt chunks start where replies begin too, so a follow-up resumes where its latest reply began
    openers, assistant = message_markers(tokenizer)
    steps = engine_kwargs.pop("prefill_steps", None) or (LaneEngine.prefill_step,)
    step = prefill_step.choose(
        lambda grid: LaneEngine(model, prefill_plan=PrefillPlan(grid)),
        steps,
        memory_limit - PROCESS_BYTES,
        probe_tokens(tokenizer),
        context,
    )
    plan = PrefillPlan(step, openers, MIN_CHUNK, assistant)
    print(
        f"[tensorfold] prompt chunks of up to {step:,} tokens, cut at replies {plan.min_chunk:,}+ tokens apart",
        flush=True,
    )

    from tensorfold.server.app import ChatApp
    from tensorfold.server.http import Server, make_handler

    engine_factory = functools.partial(
        LaneEngine,
        prefill_plan=plan,  # every family decodes through lanes
        prefill_pass=max(1, int(args.prefill_pass)),
        pass_cache=int(float(args.pass_cache_gib) * 1024**3),
    )
    from importlib.metadata import version

    resolve_prefill = getattr(model, "resolve_prefill_identity", None)
    if resolve_prefill is not None:
        resolve_prefill()  # the prefill mode's self-check runs at startup, before any snapshot key
    model_identity = str(model_dir.resolve()) if data_identity is None else data_identity.model_prefix
    if getattr(family.package, "MLX_MODEL_FILE", False):
        from tensorfold.families.model_code import authorize_model_code

        authorization = authorize_model_code(model_dir, trust_model_code=bool(getattr(args, "trust_model_code", False)))
        if authorization.custom:
            import hashlib
            from uuid import uuid4

            # Arbitrary trusted Python can import state outside the checkpoint.
            # Its disk caches cannot assert equivalent semantics across restarts.
            model_identity = f"custom-code-v1:{hashlib.sha256(model_identity.encode()).hexdigest()}:{uuid4().hex}"
    # Both libraries, the active prompt kernels and how prompts are cut determine a snapshot's bits.
    model_id = (
        f"{model_identity}|runtime={'' if code_identity is None else code_identity.model_prefix}"
        f"|mlx={mx.__version__}|mlx_lm={version('mlx-lm')}"
        f"|kernels={families.kernel_version(family, model)}"
        f"|prefill={plan.name}|tensorfold={__version__}"
    )
    gib = args.prompt_cache_gib
    if gib is None:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        gib = min(16.0, ram / 8 / 1024**3)
    budget = int(float(gib) * 1024**3)
    app = ChatApp(
        model,
        tokenizer,
        served_name=served,
        model_aliases=list(args.alias),
        engine_factory=engine_factory,
        lanes=parallel,
        memory_fraction=fraction if parallel > 1 else None,
        max_rows=int(engine_kwargs.get("max_rows", 16)),
        max_draft=int(engine_kwargs.get("max_draft", 32)),
        default_max_tokens=reply_tokens,
        context_window=context,
        enable_thinking=bool(args.thinking),
        reasoning_effort=args.reasoning_effort,
        thinking_budget=int(args.thinking_budget),
        default_sampling=sampling,
        max_snapshots=int(args.max_snapshots),
        checkpoint_slots=0 if budget <= 0 else args.checkpoint_slots,
        checkpoint_budget_bytes=budget if budget > 0 else None,
        spill_bytes=int(float(args.spill_gib) * 1024**3),
        memory_budget_bytes=memory_limit,
        fit_context=args.context is None,
        use_proposer=not args.no_drafts,
        snapshot_dir=snapshot_dir,
        model_id=model_id,
        model_dir=model_dir,
        decode_share=0.25 if args.decode_share is None else float(args.decode_share),
        grow_checkpoints=args.prompt_cache_gib is None,
        vision_max_images=getattr(args, "vision_max_images", None),
        startup_owner=lambda partial: owners.update(app=partial),
        max_pending_requests=getattr(args, "max_pending_requests", None),
        max_engine_calls=getattr(args, "max_engine_calls", None),
    )
    owners["app"] = app
    _configure_api_records(args, app, owners)
    if app.context_fitted:
        print(
            f"[tensorfold] context window {app.context_window:,} tokens: the most one request can use in the "
            f"{memory_limit / 1024**3:.1f} GiB memory budget and still keep its prompt for the next turn (the "
            f"model's window is {context:,}); have clients compact before it",
            flush=True,
        )
    kept = getattr(getattr(app, "prompt_memory", None), "resumable", None)
    if kept is not None and not app.context_fitted and (not app.context_window or kept < app.context_window):
        print(
            f"[tensorfold] requests up to {kept:,} tokens keep their prompt for the next turn in the "
            f"{memory_limit / 1024**3:.1f} GiB memory budget; a longer one is served, and its next turn prefills "
            "again",
            flush=True,
        )
    hook = getattr(family.package, "setup", None)
    if hook is not None:
        hook(app, model, **options)
    app.auth = getattr(args, "auth", None)
    note = thinking_notes.startup(model_dir, bool(args.thinking))
    if note:
        print(note, flush=True)
    server = Server((args.host, int(args.port)), make_handler(app),
                    max_connections=getattr(args, "max_http_connections", None))  # type: ignore[arg-type]
    owners["server"] = server
    shown = (
        "greedy"
        if float(sampling.get("temperature", 0.0) or 0.0) <= 0
        else ", ".join(f"{k} {v}" for k, v in sampling.items())
    )
    print(
        f"[tensorfold] serving {served} at http://{args.host}:{args.port}/v1 "
        f"(sampling: {shown}; drafts: {'off' if args.no_drafts else 'on'}; "
        f"context: {app.context_window or 'unlimited'}; loaded in {time.perf_counter() - started:.1f}s)",
        flush=True,
    )

    def _terminate(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt  # the cleanup below runs (a plain SIGTERM would skip it)

    signal.signal(signal.SIGTERM, _terminate)
    from tensorfold.server import live

    owners["line"] = live.start(app)  # terminal-only throughput line
    try:
        from contextlib import nullcontext
        with app.auth.signals() if app.auth is not None else nullcontext():
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
