"""Gemma 4 (model_type ``gemma4`` or text-only ``gemma4_text``): MoE and dense CUDA checkpoints."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

MODEL_TYPES = ("gemma4", "gemma4_text")
TITLE = "Gemma 4"
MODELS = ("mlx-community/gemma-4-26b-a4b-it-4bit",)
CUDA_DRAFTER = "z-lab/gemma-4-26B-A4B-it-DFlash"
CUDA_DRAFTER_BITS = True
CUDA_PREFIX_CACHE_BYTES = True
CUDA_LOSSLESS_HEAD = True
CUDA_DELTA4_HEAD = True
CUDA_PREPARE_GLOBAL_PROMPT = True
CUDA_DFLASH_HEAD_W4A16 = True
CUDA_CLIP_SAMPLED_VERIFICATION = True
CUDA_SPARK_GLOBAL_GQA = True
CUDA_SPARK_SAMPLED_Q = True
CUDA_DRAFT_ROWS = True
QUANT_METHODS = ("mlx", "compressed-tensors", "modelopt", None)


def check(model_dir: str | Path) -> None:
    """Validate the common MoE layout; backend-specific quantization is checked separately."""

    from providerone.families import OWN_MODEL_HELP, describe_quantization, quant_method, quantization, read_config

    config = read_config(model_dir)
    from .cuda.e2b_metadata import E2BConfig, is_dense_gemma
    if is_dense_gemma(config):
        E2BConfig.from_checkpoint(config)
        return
    if quant_method(config) in ("compressed-tensors", "modelopt"):
        check_metadata(config)
        return
    text = config.get("text_config") or config
    experts, top_k = int(text.get("num_experts") or 0), int(text.get("top_k_experts") or 0)
    missing = [what for what, ok in (
        ("a MoE block in every layer", bool(text.get("enable_moe_block"))),
        ("no per-layer inputs", not int(text.get("hidden_size_per_layer_input") or 0)),
        ("no shared-KV layers", not int(text.get("num_kv_shared_layers") or 0)),
        ("head dims a multiple of 64", all(int(text.get(k) or 64) % 64 == 0 for k in ("head_dim", "global_head_dim"))),
        ("a positive multiple of 32 experts and top_k in 1..expert count",
         experts > 0 and experts % 32 == 0 and 1 <= top_k <= experts),
    ) if not ok]
    if missing:
        raise ValueError(f"ProviderOne's Gemma 4 kernels cover the MoE checkpoints ({MODELS[0]}); this one lacks "
                         + ", ".join(missing) + f". {OWN_MODEL_HELP}")
    bits, group = quantization(config)
    if bits != 4 or group not in (32, 64):
        raise ValueError(f"Gemma 4's kernels read MLX 4-bit weights in groups of 32 or 64 ({MODELS[0]}); this "
                         f"checkpoint has {describe_quantization(config)}. {OWN_MODEL_HELP}")
    # CUDA also reads original mixed4/6 checkpoints. Format discovery checks their
    # quantization before this model check.


def check_metadata(config: dict) -> None:
    """Native CT activation math and architecture are declared before downloads."""
    from providerone.families import quant_method

    from .cuda.e2b_metadata import E2BConfig, is_dense_gemma
    if is_dense_gemma(config):
        E2BConfig.from_checkpoint(config)
        return
    if quant_method(config) == "modelopt":
        from providerone.cuda.nvfp4.format import config_block

        from .cuda.weights import Config
        Config.from_dict(config)
        block = config_block(config)
        if (not block or block.get('quant_algo') != 'NVFP4' or block.get('kv_cache_scheme') is not None
                or block.get('has_zero_point', False) is not False
                or block.get('transform_config') or block.get('sparsity_config') or block.get('pre_quant_scale')
                or block.get('lora_rank')):
            raise ValueError('Gemma4 MoE ModelOpt requires untransformed NVFP4 with BF16 KV and native BF16 exceptions')
        return
    if quant_method(config) is None:
        raise ValueError("Unquantized Gemma4 CUDA support requires the complete dense E2B/E4B architecture")
    if quant_method(config) == "compressed-tensors":
        from .cuda.weights import Config
        Config.from_dict(config)
        block = config.get("quantization_config") or {}
        if (block.get("format") != "nvfp4-pack-quantized" or block.get("kv_cache_scheme") is not None
                or block.get("transform_config") or block.get("sparsity_config")):
            raise ValueError("Gemma4 CUDA reads original untransformed CT NVFP4 with BF16 KV")


def check_quantization(config: dict) -> None:
    from .cuda.weights import Config, quant_spec, tensor_contract

    cfg = Config.from_dict(config)
    for name in tensor_contract(cfg)[0]:
        quant_spec(config, name)


def check_cuda_modelopt_moe_metadata(config: dict, *, flag: str) -> None:
    """Shared actual-checkpoint boundary for opt-in MoE CUDA features."""
    from providerone.families import quant_method

    text = config.get("text_config") or config
    if (not isinstance(text, dict) or quant_method(config) != "modelopt"
            or text.get("enable_moe_block") is not True):
        raise ValueError(f"{flag} requires Gemma 4 ModelOpt MoE on CUDA; dense Gemma and other formats are unsupported")


def check_cuda_delta4_moe_metadata(config: dict, *, flag: str) -> None:
    """Delta4's existing loader supports CT NVFP4 MoE, separately from Sym8."""
    from providerone.families import quant_method

    text = config.get('text_config') or config
    block = config.get('quantization_config') or {}
    if (config.get('model_type') not in MODEL_TYPES or not isinstance(text, dict)
            or text.get('enable_moe_block') is not True or quant_method(config) != 'compressed-tensors'
            or not isinstance(block, dict)
            or block.get('format') != 'nvfp4-pack-quantized'):
        raise ValueError(f'{flag} requires Gemma 4 CT NVFP4 MoE on CUDA; dense Gemma and other formats are unsupported')


def check_cuda_prepared_global_prompt_metadata(config: dict, *, flag: str) -> None:
    """Expose only the existing native MoE prompt-scratch constructor path."""
    from providerone.families import quant_method

    if config.get('model_type') not in MODEL_TYPES:
        raise ValueError(f'{flag} requires Gemma 4 CT NVFP4 or ModelOpt MoE on CUDA')
    method = quant_method(config)
    if method == 'compressed-tensors':
        check_cuda_delta4_moe_metadata(config, flag=flag)
    elif method == 'modelopt':
        check_cuda_modelopt_moe_metadata(config, flag=flag)
    else:
        raise ValueError(f'{flag} requires Gemma 4 CT NVFP4 or ModelOpt MoE on CUDA; affine and dense formats are unsupported')


def check_cuda_clipped_verification_metadata(config: dict, *, flag: str) -> None:
    """Clipping uses the existing non-dense Gemma CUDA DFlash loop."""
    from .cuda.e2b_metadata import is_dense_gemma

    if config.get('model_type') not in MODEL_TYPES or is_dense_gemma(config):
        raise ValueError(f'{flag} requires Gemma 4 MoE on CUDA with enabled DFlash')


def check_cuda_prefix_cache_metadata(config, *, flag="--prefix-cache-bytes"):
    """The shared archive belongs to the MoE engine, not the dense E2B route."""
    from .cuda.e2b_metadata import is_dense_gemma
    text = config.get("text_config") or config
    if (config.get("model_type") not in MODEL_TYPES or not isinstance(text, dict)
            or text.get("enable_moe_block") is not True or is_dense_gemma(config)):
        raise ValueError(f"{flag} requires Gemma 4 MoE on CUDA")


CUDA_TP8 = True   # --tp 8: the eight-V100 TP8/ETP4 provider (families/gemma4/sm70)
CUDA_COMPANIONS = (8,)   # the --tp values that serve --embedding-model and --rerank-model beside it
KV_PERSIST_TP8 = True   # --tp 8: --kv-persist-dir writes and restores the host prefix tier (cuda.kv_persist)
# --kv-dtype: bf16 is the default (FP16 caches on SM70). The RotorQuant formats quantize the target's full-attention
# caches only (sliding rings and the drafter keep their formats): --tp 8 serves rotorquant8-norm and
# rotorquant-iso64-norm4-h64 (sm70/target.KV_FORMATS), the single-GPU CT NVFP4 MoE serves rotorquant8-norm and
# rotorquant-iso64-norm4 (cuda/state.FULL_KV_FORMATS); the dense E2B route refuses kv_dtype.
CUDA_KV_DTYPES = ("bf16", "rotorquant8-norm", "rotorquant-iso64-norm4", "rotorquant-iso64-norm4-h64")
SM70_OPTIONS = {"context_explicit", "parallel", "draft_rows", "drafter_bits", "eos_token_ids", "chat_template_file",
                "chat_template_name", "vision", "vision_urls", "vision_offload", "kv_dtype", "expert_tensor_parallel_size", "graphs", "prefix_host_bytes",
                "prefix_value_halflife", "prefix_pin_ttl", "prefix_pin_slots", "prefix_pin_fraction",
                "queue_timeout_s", "kv_persist_dir", "kv_persist_max_bytes", "companions"}


def cuda_serve_defaults(args, model_dir) -> dict[str, Any]:
    """The options that this launch left out, where the measured value depends on the launch (docs/recipes/gemma-4.md)."""
    if getattr(args, "tp", 1) == 8:         # one request decodes as fast as with 1, and eight whole contexts fit
        return {"parallel": "8"} if str(args.parallel).strip().lower() == "auto" else {}
    from providerone import hub
    from providerone.families import quant_method, read_config

    from .cuda.e2b_metadata import is_dense_gemma
    raw = read_config(model_dir)
    if (is_dense_gemma(raw) or quant_method(raw) != "compressed-tensors" or args.no_drafts or args.draft_method == "none"
            or args.drafter in ("", "none")):
        return {}
    if args.drafter == "auto":
        found = hub.cached(CUDA_DRAFTER)
        dflash = found is not None and hub._cached_weights_complete(found)
    elif args.drafter == CUDA_DRAFTER:
        dflash = True
    else:
        from .cuda.capacity import companion_kind
        path = Path(args.drafter).expanduser()
        dflash = path.is_dir() and companion_kind(path) == "dflash"
    # Measured on a GB10 with the 26B's DFlash drafter; the engine's own values are 16 and 16.
    measured = {"drafter_bits": 8, "draft_rows": 5} if dflash else {}
    return {name: value for name, value in measured.items() if getattr(args, name, None) is None}


def _sm70_engine(model_dir, *, drafter, rank, master, master_port, no_drafts, context, **options):
    """Eight-V100 TP8/ETP4 provider for the AEON CT NVFP4 26B-A4B checkpoint (families/gemma4/sm70)."""
    unsupported = sorted(set(options) - SM70_OPTIONS)
    if unsupported:
        raise ValueError("Gemma4 on eight V100s (--tp 8) does not implement: " + ", ".join(unsupported))
    # serve_options.vision_options always passes vision_urls/vision_offload with --vision; refuse them only when set.
    if options.pop("vision_urls", False):
        raise ValueError("Gemma4 --tp 8 accepts image/video data URLs only; drop --vision-urls")
    if options.pop("vision_offload", False):
        raise ValueError("Gemma4 --tp 8 keeps its vision tower resident; drop --vision-offload")
    from .sm70.target import KV_FORMATS
    kv_format = options.pop("kv_dtype", "fp16")       # absent: the --kv-dtype bf16 default
    if kv_format not in KV_FORMATS:
        raise ValueError(f"Gemma4 --tp 8 does not serve --kv-dtype {kv_format}: it keeps FP16 KV (SM70 has no BF16 "
                         "tensor cores) unless --kv-dtype selects a quantized full-attention cache: "
                         + " or ".join(k for k in KV_FORMATS if k != "fp16"))
    if options.get("expert_tensor_parallel_size", 4) != 4:
        raise ValueError("Gemma4 --tp 8 uses ETP4 x EP2 experts (--expert-tensor-parallel-size 4)")
    from providerone.families import quant_method, read_config
    if quant_method(read_config(model_dir)) != "compressed-tensors":
        raise ValueError("Gemma4 --tp 8 serves the compressed-tensors NVFP4 export")
    from .sm70.engine import Gemma4SM70Engine
    rows = options.get("draft_rows")
    return Gemma4SM70Engine(Path(model_dir), rank=rank, tp=8, master=master, master_port=master_port,
                            context=context, drafter="" if no_drafts else drafter, no_drafts=no_drafts,
                            depth=None if rows is None else rows - 1, streams=options.get("parallel", 1),
                            kv_format=kv_format, vision=bool(options.get("vision")),
                            **{k: options[k] for k in ("context_explicit", "drafter_bits", "eos_token_ids", "graphs",
                                                       "chat_template_file", "chat_template_name",
                                                       "prefix_host_bytes", "prefix_value_halflife",
                                                       "prefix_pin_ttl", "prefix_pin_slots", "prefix_pin_fraction",
                                                       "queue_timeout_s", "kv_persist_dir", "kv_persist_max_bytes",
                                                       "companions")
                                                   if k in options})


def cuda_engine(model_dir: str | Path, *, drafter: str = "", tp: int = 1, rank: int = 0,
                master: str = "", master_port: int = 29551, no_drafts: bool = False,
                context: int | None = None, **options: Any):
    """Original mixed4/6 affine or CT NVFP4 target, DFlash (BF16, or private FP8 copies at --drafter-bits 8) and
    native image/video input."""
    if tp == 8:
        return _sm70_engine(model_dir, drafter=drafter, rank=rank, master=master, master_port=master_port,
                            no_drafts=no_drafts, context=context, **options)
    if tp != 1 or rank != 0:
        raise ValueError("Gemma4 CUDA currently runs on one GPU; use --tp 1 --rank 0")
    allowed = {"context_explicit", "parallel", "draft_rows", "drafter_bits", "vision", "vision_urls",
               "vision_offload", "eos_token_ids", "chat_template_file", "chat_template_name", "lossless_head",
               "spark_global_gqa", "spark_sampled_q", "delta4_head", "prepare_global_prompt", "dflash_head_w4a16", "clip_sampled_verification", "prefix_cache_bytes",
               "kv_dtype"}
    unsupported = sorted(set(options) - allowed)
    if unsupported:
        raise ValueError("Gemma4 CUDA does not implement: " + ", ".join(unsupported))
    cache_bytes = options.get("prefix_cache_bytes")
    if cache_bytes is not None and (type(cache_bytes) is not int or not 0 <= cache_bytes <= sys.maxsize):
        raise ValueError("prefix_cache_bytes must be a nonnegative native byte count")
    if options.get("vision_offload"):
        raise ValueError("Gemma4's vision tower stays resident; drop --vision-offload")
    kv_dtype = options.get("kv_dtype", "bf16")
    from .cuda.state import FULL_KV_FORMATS
    if kv_dtype not in FULL_KV_FORMATS:
        raise ValueError(f"Gemma4 on one GPU serves --kv-dtype {' or '.join(FULL_KV_FORMATS)}, not {kv_dtype} "
                         "(rotorquant-iso64-norm4-h64 is the --tp 8 V100 format)")
    clip_sampled_verification = options.get('clip_sampled_verification', False)
    if type(clip_sampled_verification) is not bool:
        raise ValueError('clip_sampled_verification must be a bool')
    if clip_sampled_verification and (not drafter or no_drafts):
        raise ValueError('--clip-sampled-verification requires enabled DFlash')
    dflash_head_w4a16 = options.get('dflash_head_w4a16', False)
    if type(dflash_head_w4a16) is not bool:
        raise ValueError('dflash_head_w4a16 must be a bool')
    if dflash_head_w4a16 and (not drafter or no_drafts or type(options.get('drafter_bits',16)) is not int
                            or options.get('drafter_bits',16)!=8):
        raise ValueError('--dflash-head-w4a16 requires enabled DFlash and --drafter-bits 8')
    prepare_global_prompt = options.get('prepare_global_prompt', False)
    if type(prepare_global_prompt) is not bool:
        raise ValueError('prepare_global_prompt must be a bool')
    delta4_head = options.get('delta4_head', False)
    if type(delta4_head) is not bool:
        raise ValueError('delta4_head must be a bool')
    if delta4_head and options.get('lossless_head', False):
        raise ValueError('--delta4-head and --lossless-head are mutually exclusive')
    from providerone.families import read_config

    from .cuda.e2b_metadata import is_dense_gemma
    raw = read_config(model_dir)
    head_options = {}
    if cache_bytes is not None:
        check_cuda_prefix_cache_metadata(raw)
        head_options["prefix_cache_bytes"] = cache_bytes
    if clip_sampled_verification:
        check_cuda_clipped_verification_metadata(raw, flag="--clip-sampled-verification")
        head_options["clip_sampled_verification"] = True
    if dflash_head_w4a16:
        check_cuda_prepared_global_prompt_metadata(raw, flag='--dflash-head-w4a16')
        head_options['dflash_head_w4a16'] = True
    if prepare_global_prompt:
        check_cuda_prepared_global_prompt_metadata(raw, flag='--prepare-global-prompt')
        head_options['prepare_global_prompt'] = True
    if delta4_head:
        check_cuda_delta4_moe_metadata(raw, flag='--delta4-head')
        head_options['delta4_head'] = True
    for option in ("lossless_head", "spark_global_gqa", "spark_sampled_q"):
        value = options.get(option, False)
        if type(value) is not bool:
            raise ValueError(f"{option} must be a bool")
        if value:
            check_cuda_modelopt_moe_metadata(raw, flag="--" + option.replace("_", "-"))
            head_options[option] = True
    if kv_dtype != "bf16":
        head_options["kv_dtype"] = kv_dtype
    if is_dense_gemma(raw):
        if kv_dtype != "bf16":
            raise ValueError(f"--kv-dtype {kv_dtype} quantizes the Gemma 4 MoE target; dense E2B keeps BF16 KV")
        from .cuda.e2b_engine import E2BEngine
        rows = options.get("draft_rows")
        return E2BEngine(Path(model_dir), drafter=drafter, no_drafts=no_drafts,
                         depth=None if rows is None else rows - 1, context=context,
                         streams=options.get("parallel", 1),
                         **{name: options[name] for name in ("context_explicit", "drafter_bits", "vision",
                                                           "vision_urls", "eos_token_ids", "chat_template_file",
                                                           "chat_template_name") if name in options})
    if options.get("vision_urls"):
        raise ValueError("Gemma4 currently accepts embedded images/video; drop --vision-urls")
    from providerone.families import quant_method
    if quant_method(raw) in ("compressed-tensors", "modelopt"):
        from providerone.cuda import precision
        if precision.mode() != precision.CHECKPOINT:
            raise ValueError("Gemma4 native NVFP4 requires --precision checkpoint with calibrated activation math")
    from .cuda.engine import Gemma4Engine

    rows = options.get("draft_rows")
    return Gemma4Engine(Path(model_dir), drafter=drafter, no_drafts=no_drafts,
                        depth=None if rows is None else rows - 1, context=context,
                        streams=options.get("parallel", 1), **head_options,
                        **{name: options[name] for name in ("context_explicit", "drafter_bits", "vision",
                              "eos_token_ids", "chat_template_file", "chat_template_name") if name in options})


def cuda_drafter(model_dir):
    from providerone.families import read_config

    from .cuda.e2b_metadata import E2BConfig, is_dense_gemma
    raw = read_config(model_dir)
    if is_dense_gemma(raw):
        return "rasyosef/gemma-4-E2B-it-dflash2" if E2BConfig.from_checkpoint(raw).profile == "E2B" else ""
    from providerone.families import quant_method
    return "" if quant_method(raw) == "modelopt" else CUDA_DRAFTER
