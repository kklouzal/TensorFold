"""``tp_rows.compact_packet`` on CUDA tensors in one launch (it was ten: max, isnan, isposinf, or, any, add, two casts,
stack, contiguous). One program per row walks the row in column order: the first NaN, else the first maximum (-0.0 and
0.0 tie by column, as ``torch.max``), its column + ``rank * width`` as FP32 (IDs < 2**24 are exact) and the NaN/+inf
flag. The stored value is the chosen element itself, so the packet equals the torch expression bit for bit (the
Gemma 4 ``row_packet`` CUDA kernel implements the same order)."""

import torch

from providerone.cuda.triton_launch import jit, tl

_BLOCK = 4096
_NONE: tl.constexpr = 2147483647


@jit
def _row_packet(x, ldx, id0, out, N: tl.constexpr, BLOCK: tl.constexpr):
    # Per lane (column i mod BLOCK) the running maximum and its column; columns rise across blocks, so a strict >
    # keeps a lane's first maximum (a lane's first column is taken even at -inf). Then the minimum column among the
    # lanes holding the row maximum, unless the row has a NaN (its first column wins).
    r = tl.program_id(0)
    row = x + r.to(tl.int64) * ldx
    j = tl.arange(0, BLOCK)
    best = tl.full([BLOCK], float("-inf"), tl.float32)
    at = tl.full([BLOCK], _NONE, tl.int32)
    first_nan = tl.full([BLOCK], _NONE, tl.int32)
    bad = tl.zeros([BLOCK], tl.int32)
    for start in range(0, N, BLOCK):        # N constexpr: one compiled width per vocabulary shard
        i = start + j
        inside = i < N
        v = tl.load(row + i, inside, float("-inf"))
        nan = (v != v) & inside
        bad = bad | (((v != v) | (v == float("inf"))) & inside).to(tl.int32)
        first_nan = tl.minimum(first_nan, tl.where(nan, i, _NONE))
        finite = tl.where(nan, float("-inf"), v)
        take = inside & ((finite > best) | (at == _NONE))
        best = tl.where(take, finite, best)
        at = tl.where(take, i, at)
    top = tl.max(best, 0)
    col = tl.min(tl.where((best == top) & (at != _NONE), at, _NONE), 0)
    nan_col = tl.min(first_nan, 0)
    col = tl.where(nan_col != _NONE, nan_col, col)
    tl.store(out + r * 3, tl.load(row + col))
    tl.store(out + r * 3 + 1, (col + id0).to(tl.float32))
    tl.store(out + r * 3 + 2, tl.max(bad, 0).to(tl.float32))


def row_packet(local: torch.Tensor, rank: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """``compact_packet`` of FP32 ``local`` [rows, width] (unit column stride), in contiguous ``out`` when given."""
    rows, width = local.shape
    if local.dtype != torch.float32 or local.stride(1) != 1 or not 0 < width < 1 << 24:
        raise ValueError("row packets read FP32 rows with unit column stride")
    if out is None:
        out = torch.empty((rows, 3), dtype=torch.float32, device=local.device)
    elif out.shape != (rows, 3) or out.dtype != torch.float32 or out.device != local.device or not out.is_contiguous():
        raise ValueError("a row packet is contiguous FP32 [rows, 3] on the rows' device")
    if rows:
        _row_packet[(rows,)](local, local.stride(0), rank * width, out, N=width, BLOCK=_BLOCK, num_warps=16)
    return out
