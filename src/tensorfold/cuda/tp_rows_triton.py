"""``tp_rows.compact_packet`` on CUDA tensors in one launch (it was ten: max, isnan, isposinf, or, any, add, two casts,
stack, contiguous). One program per row walks the row in column order: the first NaN, else the first maximum (-0.0 and
0.0 tie by column, as ``torch.max``), its column + ``rank * width`` as FP32 (IDs < 2**24 are exact) and the NaN/+inf
flag. The stored value is the chosen element itself, so the packet equals the torch expression bit for bit (the
Gemma 4 ``row_packet`` CUDA kernel implements the same order)."""

import torch

from tensorfold.cuda.triton_launch import jit, tl

_BLOCK = 4096
_NONE = 2147483647


@jit
def _row_packet(x, ldx, id0, out, N: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    row = x + r.to(tl.int64) * ldx
    best = float("-inf")
    at = _NONE
    first_nan = _NONE
    bad = 0
    for start in range(0, N, BLOCK):        # N constexpr: one compiled width per vocabulary shard
        i = start + tl.arange(0, BLOCK)
        inside = i < N
        v = tl.load(row + i, inside, float("-inf"))
        nan = (v != v) & inside
        bad = bad | tl.max((((v != v) | (v == float("inf"))) & inside).to(tl.int32), 0)
        first_nan = tl.minimum(first_nan, tl.min(tl.where(nan, i, _NONE), 0))
        finite = tl.where(nan, float("-inf"), v)
        top = tl.max(finite, 0)
        col = tl.min(tl.where((finite == top) & inside, i, _NONE), 0)
        take = (top > best) | (at == _NONE)       # a later block's equal maximum keeps the earlier column
        best = tl.where(take, top, best)
        at = tl.where(take, col, at)
    at = tl.where(first_nan != _NONE, first_nan, at)
    tl.store(out + r * 3, tl.load(row + at))
    tl.store(out + r * 3 + 1, (at + id0).to(tl.float32))
    tl.store(out + r * 3 + 2, bad.to(tl.float32))


def row_packet(local: torch.Tensor, rank: int) -> torch.Tensor:
    """``compact_packet`` of FP32 ``local`` [rows, width] (unit column stride)."""
    rows, width = local.shape
    if local.dtype != torch.float32 or local.stride(1) != 1 or not 0 < width < 1 << 24:
        raise ValueError("row packets read FP32 rows with unit column stride")
    out = torch.empty((rows, 3), dtype=torch.float32, device=local.device)
    if rows:
        _row_packet[(rows,)](local, local.stride(0), rank * width, out, N=width, BLOCK=_BLOCK, num_warps=16)
    return out
