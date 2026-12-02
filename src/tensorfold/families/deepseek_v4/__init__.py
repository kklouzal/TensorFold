"""DeepSeek-V4-Flash (model_type ``deepseek_v4``): an MLX engine on a 256 GB Mac; DeepSeek-V4.1-Flash
(``deepseek_v41``, GGUF): a CUDA engine on eight V100s (``cuda/``, ported from 1Cat-vLLM's DS41 path)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

MODEL_TYPES = ("deepseek_v4", "deepseek_v41")
V41 = "deepseek_v41"
TITLE = "DeepSeek-V4-Flash"
LANES = True
CUDA_TP8 = True              # DeepSeek-V4.1 GGUF on eight V100s with TP8 attention and dense layers
CUDA_DRAFT_METHODS = ("none", "dspark")
CUDA_DRAFTER = ""            # CUDA DSpark requires an explicit local FT bundle.
DS41_CUDA_DSPARK_DEPTH = 5   # the deepest vector of the stream-count schedule (cuda.engine.DRAFT_DEPTHS)
ROTOR_KV_DTYPE = "rotorquant-iso64-norm4-h64"
NATIVE_KV_DTYPE = "fp8-window+fp4-compressed"
CUDA_KV_DTYPES = (NATIVE_KV_DTYPE, "bf16", ROTOR_KV_DTYPE)
ROPE_BACKENDS = ("cuda",)
# affine 4-bit groups of 64, routed experts in mxfp4 (DeepSeek's own FP4 bytes)
MODELS = ("mlx-community/DeepSeek-V4-Flash-4bit",)
# DeepSeek's DSpark blocks converted (MIT); TensorFold/DeepSeek-V4-Flash-MTP-MLX holds the MTP layer the same way
DRAFTER = "TensorFold/DeepSeek-V4-Flash-DSpark-MLX"
KERNEL_PACKAGE = "tensorfold.kernels.deepseek.v4"
KERNEL_VERSION = "v1"
# the shared pieces this engine runs, hashed into snapshot keys: GLM-5.3's hyper-connections, row linears, their
# configuration (row-kernel selection, activation dtype) and runtime (decode/prompt routing, cache trims), the
# prompt-chunk matmul they call, and dense-Qwen's simd_qmm for decode rows' dense projections
KERNEL_DEPENDENCIES = ("tensorfold.kernels.qdot", "tensorfold.kernels.glm.flash.v1", "tensorfold.families.glm5_next.linear",
                       "tensorfold.families.glm5_next.model", "tensorfold.families.glm5_next.config",
                       "tensorfold.families.glm5_next.runtime", "tensorfold.kernels.qwen.flash_next.v1.prefill_mm",
                       "tensorfold.kernels.qwen.dense.v1.simd_qmm")
QUANT_METHODS = {"mlx": ("mlx",), "cuda": ("gguf",)}
# buffers of 200 ops and 200 MB, so a prompt chunk's memory frees as it runs; no TF32: row kernels repeat fp32
MLX_ENV = {"MLX_MAX_OPS_PER_BUFFER": "200", "MLX_MAX_MB_PER_BUFFER": "200", "MLX_ENABLE_TF32": "0"}
LEAST_MLX = (0, 32, 4)


def check(model_dir: str | Path) -> None:
    """Refuse what the engine does not read, from config.json alone (MLX is not imported here)."""

    import sys

    from tensorfold.families import OWN_MODEL_HELP, read_config

    config = read_config(model_dir)
    if config.get("model_type") == V41:
        from tensorfold.families.deepseek_v4.cuda.weights import Geometry

        Geometry.from_config(config)
        for key in ("gguf_file", "engram_file"):
            if not config.get(key) or not (Path(model_dir) / config[key]).is_file():
                raise ValueError(f"DeepSeek-V4.1's config.json must name an existing {key} "
                                 "(the GGUF backbone's first shard and the llama.cpp Engram file)")
        return
    from tensorfold.families.deepseek_v4.config import Config
    from tensorfold.families.deepseek_v4.weights import unreadable

    Config.from_dict(config)
    bad = unreadable(config)
    if bad:
        raise ValueError(f"DeepSeek-V4-Flash's Mac engine reads MLX affine 4-bit weights in groups of 64 and mxfp4 "
                         f"routed experts ({MODELS[0]}); this checkpoint stores {len(bad)} module(s) otherwise, "
                         f"{bad[0]} first. {OWN_MODEL_HELP}")
    if sys.platform == "darwin":
        _require_mlx(LEAST_MLX)


def _require_mlx(least: tuple[int, ...]) -> None:
    import re
    from importlib.metadata import PackageNotFoundError, version

    try:
        found = version("mlx")
    except PackageNotFoundError:
        return
    if tuple(int(p) for p in re.findall(r"\d+", found)[:3]) < least:
        need = ".".join(str(p) for p in least)
        raise ValueError(f"DeepSeek-V4-Flash needs MLX {need} or later (this is {found}): install it with "
                         f"python -m pip install \"mlx>={need}\"")


def load(model_dir: Path, **options: Any) -> tuple[Any, Any]:
    """The MLX engine and its tokenizer."""

    from tensorfold.families import read_config

    if read_config(model_dir).get("model_type") == V41:
        raise ValueError("DeepSeek-V4.1-Flash runs on the CUDA backend (eight V100s); the Mac engine reads V4")

    import mlx.core as mx

    from tensorfold.families.deepseek_v4.runtime import load as load_runtime

    # about 152 GB of weights on a 256 GB Mac: keep them wired, or macOS can page them out between steps
    if mx.metal.is_available():
        limit = int(mx.device_info().get("max_recommended_working_set_size", 0))
        if limit:
            mx.set_wired_limit(limit)
    return load_runtime(Path(model_dir), **options)


def engine_settings(model: Any) -> dict[str, Any]:
    """Rows a round verifies at most: the widest window checked exact at load."""

    width = int(getattr(model, "exact_width", 1) or 1)
    return {"max_rows": width, "max_draft": max(0, width - 1)}


def kernel_version(model: Any) -> str:
    """Names the kernels behind a prefix snapshot: this engine's, its kernels' and the shared GLM pieces' sources."""

    import hashlib
    import importlib

    import mlx.core as mx

    digest = hashlib.sha256()
    for module in (__name__, KERNEL_PACKAGE, *KERNEL_DEPENDENCIES):
        source = Path(str(importlib.import_module(module).__file__))
        paths = sorted(source.parent.glob("*.py")) if source.name == "__init__.py" else [source]
        for path in paths:
            digest.update(path.relative_to(source.parent).as_posix().encode())
            digest.update(path.read_bytes())
    digest.update(mx.__version__.encode())
    return f"{MODEL_TYPES[0]}-{KERNEL_VERSION}-" + digest.hexdigest()[:12]


def cuda_chat_template(model_dir: str | Path, *, template_file=None, template_name=None):
    """The CUDA server's prompt renderer: DeepSeek-V4.1's own encoder and DSML call grammar (serving_v41); the
    checkpoint's Jinja template (None) otherwise."""
    from tensorfold.families import read_config

    if read_config(model_dir).get("model_type") != V41:
        return None
    from .serving_v41 import chat_template

    return chat_template(model_dir, template_file=template_file, template_name=template_name)


def rope_parameters(model_dir: str | Path, yarn_factor: float | None = None):
    from tensorfold.families import read_config
    from .cuda.weights import Geometry

    config = read_config(model_dir)
    if config.get("model_type") != V41:
        raise ValueError("DeepSeek --yarn-factor requires DeepSeek-V4.1-Flash on CUDA")
    return Geometry.from_config(config).rope_parameters(yarn_factor)


def check_cuda_dspark_depth(mtp_drafts: int | None, fixed_depth: int | None) -> None:
    if fixed_depth is None:
        if mtp_drafts not in (None, DS41_CUDA_DSPARK_DEPTH):
            raise ValueError("DeepSeek-V4.1 CUDA DSpark uses its stream-count depth schedule "
                             f"(--mtp-drafts {DS41_CUDA_DSPARK_DEPTH} or omitted)")
    elif mtp_drafts is not None:
        raise ValueError("--dspark-fixed-depth cannot be combined with --mtp-drafts")
    elif type(fixed_depth) is not int or not 1 <= fixed_depth <= DS41_CUDA_DSPARK_DEPTH:
        raise ValueError(f"--dspark-fixed-depth requires an integer from 1 through {DS41_CUDA_DSPARK_DEPTH}")


def cuda_engine(model_dir: str | Path, *, drafter: str = "", tp: int = 1, rank: int = 0, master: str = "",
                master_port: int = 29551, no_drafts: bool = False, context: int | None = None,
                draft_method: str = "auto", mtp_drafts: int | None = None,
                dspark_fixed_depth: int | None = None, **options: Any):
    """DeepSeek-V4.1-Flash GGUF on eight V100s with selectable routed-expert tensor parallelism."""
    from tensorfold.families import read_config

    if read_config(model_dir).get("model_type") != V41:
        raise ValueError("the CUDA engine serves DeepSeek-V4.1-Flash GGUF (model_type deepseek_v41)")
    if draft_method == "dspark":
        if no_drafts or not drafter:
            raise ValueError("DeepSeek-V4.1 CUDA DSpark requires an explicit draft bundle and cannot use --no-drafts")
        check_cuda_dspark_depth(mtp_drafts, dspark_fixed_depth)
        options.update(draft_root=Path(drafter), dspark_fixed_depth=dspark_fixed_depth)
    elif dspark_fixed_depth is not None:
        raise ValueError("--dspark-fixed-depth requires DeepSeek-V4.1 CUDA --draft-method dspark")
    from .cuda.engine import DS41Engine

    return DS41Engine(Path(model_dir), rank=rank, tp=tp, master=master, master_port=master_port, context=context,
                      serve=True, **options)
