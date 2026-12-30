"""DeepSeek-V4.1-Flash GGUF on eight V100s (model_type ``deepseek_v41``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

V41 = "deepseek_v41"
MODEL_TYPES = (V41,)
TITLE = "DeepSeek-V4.1-Flash"
CUDA_TP8 = True              # DeepSeek-V4.1 GGUF on eight V100s with TP8 attention and dense layers
KV_PERSIST_TP8 = True        # --tp 8: --kv-persist-dir writes and restores the host prefix tier (cuda.kv_persist)
CUDA_COMPANIONS = (8,)       # the --tp values that serve --embedding-model and --rerank-model beside it
CUDA_DRAFT_METHODS = ("none", "dspark")
CUDA_DRAFTER = ""            # CUDA DSpark requires an explicit local FT bundle or DSpark GGUF.
DS41_CUDA_DSPARK_DEPTH = 5   # the drafter's block: the drafts of each stream (cuda.engine.DRAFT_ROWS)
ROTOR_KV_DTYPE = "rotorquant-iso64-norm4-h64"
NATIVE_KV_DTYPE = "fp8-window+fp4-compressed"
CUDA_KV_DTYPES = (NATIVE_KV_DTYPE, "bf16", ROTOR_KV_DTYPE)
QUANT_METHODS = ("gguf",)
RETAIN = 0.0                 # seconds: default --prefix-host-retain (0: off; ``cuda.prefix.HostTier``'s idle retention)
RETAIN_TOKENS = 25000        # default --prefix-host-retain-tokens: shorter conversations re-prefill in seconds


def checked_retain(seconds, tokens=None) -> tuple[float, int]:
    """(``--prefix-host-retain`` seconds, ``--prefix-host-retain-tokens``), defaults filled in; 0 seconds: off."""
    seconds = RETAIN if seconds is None else seconds
    tokens = RETAIN_TOKENS if tokens is None else tokens
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 <= seconds < float("inf"):
        raise ValueError("--prefix-host-retain must be a nonnegative finite number of seconds (0: off)")
    if type(tokens) is not int or tokens < 1:
        raise ValueError("--prefix-host-retain-tokens must be a positive integer")
    return float(seconds), tokens


def check(model_dir: str | Path) -> None:
    """Validate the DeepSeek-V4.1 backbone and required Engram input before startup."""

    from tensorfold.families import read_config

    from .cuda.weights import Geometry

    config = read_config(model_dir)
    Geometry.from_config(config)
    for key in ("gguf_file", "engram_file"):
        if not config.get(key) or not (Path(model_dir) / config[key]).is_file():
            raise ValueError(f"DeepSeek-V4.1's config.json must name an existing {key} "
                             "(the GGUF backbone's first shard and the llama.cpp Engram file)")


def cuda_chat_template(model_dir: str | Path, *, template_file=None, template_name=None):
    """The CUDA server's prompt renderer: TensorFold's version of DeepSeek-V4.1's encoder and its DSML call grammar
    (serving_v41); the checkpoint's Jinja template (None) otherwise."""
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
            raise ValueError("DeepSeek-V4.1 CUDA DSpark uses its stream-count schedule "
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
            raise ValueError("DeepSeek-V4.1 CUDA DSpark requires an explicit --drafter (FT bundle or DSpark GGUF) "
                             "and cannot use --no-drafts")
        check_cuda_dspark_depth(mtp_drafts, dspark_fixed_depth)
        options.update(draft_root=Path(drafter), dspark_fixed_depth=dspark_fixed_depth)
    elif dspark_fixed_depth is not None:
        raise ValueError("--dspark-fixed-depth requires DeepSeek-V4.1 CUDA --draft-method dspark")
    from .cuda.engine import DS41Engine

    return DS41Engine(Path(model_dir), rank=rank, tp=tp, master=master, master_port=master_port, context=context,
                      serve=True, **options)
