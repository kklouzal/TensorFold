"""DeepSeek-V4.1 H64 attention chains at prompt rows (``ds41_rotor_rope.cu``), bit for bit the Triton chains of
``families/deepseek_v4/cuda/kernels/rotor_rope.py``: the query's RoPE + H64 basis and the attention output's
inverse basis + inverse RoPE + FP8 QDQ.

``rows(x, cs, valid, out, status, output, layer)``: one launch over FP16 [T, H, 512] rows; ``cs`` [T, 64] holds each
row's RoPE cosines and sines (``rotor_rope._rope_cs``). Holes, the error contract (latch status, trap before the
failed group's store) and every output bit are the Triton kernels'. Allocation-free, no host synchronization:
graph-capturable once the extension is built (``prepare`` before capture). The caller retains operands until
current-stream completion. ``turn``: a prompt's RoPE without the basis, in one launch as well.
"""

from functools import lru_cache
from pathlib import Path

import torch

CUDA_FLAGS = ("-O3", "--fmad=false")
# Load modes (ds41_rotor_rope.cu): staged 16-byte rows (vector_rows), scalar loads for any other strides.
LOAD_SCALAR, LOAD_STAGED = 0, 1


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 prompt H64 chains require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_rotor_rope.cpp", here / "ds41_rotor_rope.cu"]
    headers = [here / "ds41_rotor_rope.cuh", here / "ds41_rotor_rope_launch.h"]
    return load_extension("p1_ds41_rotor_rope_", sources, headers, seed=repr(CUDA_FLAGS).encode(),
                          cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first prompt call does)."""
    return extension()


def vector_rows(x):
    """Whether FP16 [T, H, 512] ``x`` has 16-byte rows (unit column stride, 8-value-aligned strides and base)."""
    return x.stride(2) == 1 and x.stride(1) % 8 == 0 and x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0


def rows(x, cs, valid, out, status, *, output, layer, scalar=False):
    """``scalar`` forces scalar loads (tests)."""
    load = LOAD_SCALAR if scalar or not vector_rows(x) else LOAD_STAGED
    extension().rows(x, cs, valid, out, status, output, layer, load)
    return out


def turn(x, cs, valid, *, layer, back=False, fp8=None):
    """One launch over contiguous FP16 ``x`` [T, H, 512] or [T, 512]: the bits of ``quant_rope.apply_rope(x)``, whose FP8
    (``rope_qdq(x, group=32)``) goes to ``fp8`` if given; with ``back`` the bits of ``rope_qdq(x, inverse=True, group=32)``.
    Rows that are not ``valid`` (bool [T]) are rows of zeros. A turned value that is not finite, or with ``back`` such a
    value of ``x``, fails a device-side assertion that names ``layer``."""
    out = torch.empty_like(x)
    extension().turn(x, cs, valid, out, fp8, back, layer)
    return out
