"""DeepSeek-V4.1 DSpark draft attention in one launch on SM70 (``ds41_draft_attention.cu``): from the q_b and kv
projections of B requests' ``BLOCK`` rows to the rotated, FP8-quantized attention output, the output projection's operand.

``attend`` allocates its output from the current stream's caching allocator and enqueues one kernel (graph-capturable
once ``prepare`` built the extension). Every window row a request may read must exist in its ring; rows at positions
below ``window_start[slot]`` are masked. The caller retains operands until current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

MAX_REQUESTS = 16
CUDA_FLAGS = ("-O3", "--fmad=false")


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 draft attention requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_draft_attention.cpp", here / "ds41_draft_attention.cu"]
    headers = [here / "ds41_draft_attention_launch.h", here / "ds41_rotor_rope.cuh"]
    return load_extension("tf_ds41_draft_attention_", sources, headers, seed=repr(CUDA_FLAGS).encode(),
                          cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


def attend(queries, kv, kv_norm, sink, frequencies, ring, slots, anchors, window_start, *, scale=512 ** -0.5, eps=1e-20):
    """FP16 [BLOCK B, 4096] of FP16 ``queries`` [BLOCK B, 4096] and ``kv`` [BLOCK B, 512] (before its RMS norm) over ``ring`` FP16
    [slots, rows, 512] (one stage's window; position p at row p mod rows), INT64 ``slots`` and ``anchors`` [B]."""
    out = torch.empty_like(queries)
    extension().attend(queries, kv, kv_norm, sink, frequencies, ring, slots, anchors, window_start, scale, eps, out)
    return out


def store(kv, kv_norm, frequencies, ring, slots, positions, *, padding=None, eps=1e-20):
    """Finish the three stages' kv projections of context rows (FP16 [T, 512] each: RMS norm, RoPE, FP8 QDQ) and store
    them in ``ring`` FP16 [slots, 3, rows, 512] at INT64 ``slots`` and ``positions`` [T] (row position mod rows). Rows of
    the ``padding`` slot go to its INT64 rows [T] instead: (slot, rows). Destinations must be distinct; one outside
    the ring traps the device."""
    slot, rows = (-1, slots) if padding is None else padding
    extension().store(kv, kv_norm, frequencies, ring, slots, positions, slot, rows, eps)
