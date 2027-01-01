"""The first launch of ``mhc_fused.hc_transition`` above its decode rows on SM70 (``ds41_hc_prompt.cu``): expand the
residual in place, collapse it, and the partial sums of the next mixes, which the second launch finishes.

A block takes 8 rows x 256 columns and reads its part of the 24 x 20,480 mixing matrix once for them (a program a row
read all 1.97 MB of it for every row: 2 GB from the L2 cache at 1,024 rows). The results are those of the Triton kernels
bit for bit, the decode rows' (``_transition_parts3``) and the per-row one it replaced, whatever rows lie together.
"""

from functools import lru_cache
from pathlib import Path

import torch

CUDA_FLAGS = ("-O3", "--fmad=false")


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 prompt transition requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    return load_extension("p1_ds41_hc_prompt_", [here / "ds41_hc_prompt.cpp", here / "ds41_hc_prompt.cu"],
                          [here / "ds41_hc_prompt_launch.h"], seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving (otherwise the first call does)."""
    return extension()


def parts(residual, y, post, comb, pre, fn, collapsed, collapsed_squares, dots=None, squares=None):
    """In place: FP32 ``residual`` [rows, 4, 5120] with FP16 ``y`` [rows, 5120] (or FP32, rounded to FP16 as it is read)
    under ``post`` [rows, 4] and ``comb`` [rows, 4, 4]. Written: ``collapsed`` [rows, 5120] under ``pre`` [rows, 4] and,
    as sums over 256 columns, its squares [rows, 20]; with ``fn`` [24, 20480] also the new residual's ``dots`` with it
    [rows, 20, 24] and ``squares`` [rows, 20]."""
    extension().parts(residual, y, post, comb, pre, fn, collapsed, collapsed_squares, dots, squares)
