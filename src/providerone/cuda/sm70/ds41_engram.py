"""DeepSeek-V4.1 Engram rows from mapped host memory on SM70 (``ds41_engram.cu``): each 144-byte IQ4_NL row is read with
one instruction, so a lookup costs the PCIe link its bytes and not a request per byte load.

``lookup``, or ``fetch`` and later ``decode`` of the same ids: each enqueues one kernel on the current stream;
graph-capturable; no allocation and no state. The caller retains the operands, and the table's registration, until
current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

CUDA_FLAGS = ("-O3",)


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 Engram lookup requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    return load_extension("p1_ds41_engram_", [here / "ds41_engram.cpp", here / "ds41_engram.cu"],
                          [here / "ds41_engram_launch.h"], seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


def lookup(ids, table, rows, out):
    """``out`` FP16 [T, 24 * 256]: the decoded rows ``ids`` int64 [T, 24] of the table of ``rows`` rows at address
    ``table``; zeros for an id outside [0, rows). Returns ``out``."""
    extension().lookup(ids, table, rows, out)
    return out


def fetch(ids, table, rows, out):
    """``out`` uint8 [T, 24, 144]: the bytes of the same rows, not decoded; zeros for an id outside [0, rows)."""
    extension().fetch(ids, table, rows, out)
    return out


def decode(ids, raw, rows, out):
    """``lookup``'s ``out`` from ``raw``, what ``fetch`` wrote for ``ids``."""
    extension().decode(ids, raw, rows, out)
    return out
