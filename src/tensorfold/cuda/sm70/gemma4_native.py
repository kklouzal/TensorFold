"""Native Gemma 4 SM70 kernels (gemma4.cu), built once per source identity through tensorfold.cuda.build."""

from functools import lru_cache
from pathlib import Path

PROFILE = "gemma4-sm70-w4a16-v1"


@lru_cache(maxsize=1)
def extension():
    import torch
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Gemma 4 SM70 kernels require an actual SM70 device")
    root = Path(__file__).parent
    sources = [root / "gemma4_bindings.cpp", root / "gemma4.cu"]
    headers = [root / "rotorquant_q4.cuh", root / "rotorquant_q4_tables.cuh"]   # quantized KV codec (Flash Next's)
    flags = ["-O3"]  # nvcc's default precise math (no --use_fast_math); the identity hashes exactly these flags
    module = load_extension("tf_sm70_gemma4_", sources, headers, seed=repr(flags).encode(), cuda_flags=flags)
    if module.profile != PROFILE:
        raise RuntimeError("compiled Gemma 4 SM70 numerical profile differs from the declared source")
    return module
