"""Untimed eager comparison of Gemma's two quantized full-attention bases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from gemma4_v_only_q4_diagnostic import WIDTH, _require_eager, capture_live_partials

if TYPE_CHECKING:
    from torch import Tensor


Q4, Q8 = 11, 8
HEADS = 2
CODE_BYTES = {Q4: WIDTH // 2, Q8: WIDTH}
MAX_HISTORY = 8192
MAX_SLOTS = 262400
WRITER_CHUNK = 1024


@dataclass(frozen=True)
class _Layout:
    start: int
    small: bool
    tiles: int
    chunks: int
    splits: int
    visited: int


def _layout(history, query_rows, slots):
    if (not all(type(n) is int for n in (history, query_rows, slots))
            or not 0 < query_rows <= min(history, WRITER_CHUNK)
            or not history <= min(slots, MAX_HISTORY)
            or slots > MAX_SLOTS or slots % 256):
        raise ValueError("expected a bounded causal query suffix and its full padded linear extent")
    small = query_rows * HEADS <= 16
    tiles = (query_rows * HEADS + 15) // 16
    block = 64 if small else 256
    chunks = slots // block
    return _Layout(history - query_rows, small, tiles, chunks, min(chunks, (160 + tiles - 1) // tiles),
                   -(-history // block) * block)


def _check_inputs(projection, q_norm, k_norm, inverse, query_rows, slots, output_dtype, eps):
    import torch

    if (not isinstance(projection, torch.Tensor) or projection.layout != torch.strided or projection.ndim != 2
            or projection.dtype != torch.float32 or projection.is_neg() or projection.shape[1] < 3 * WIDTH
            or projection.stride(1) != 1 or projection.stride(0) < projection.shape[1]):
        raise ValueError("expected nonoverlapping FP32 Q/Q/K projection rows")
    layout = _layout(projection.shape[0], query_rows, slots)
    if output_dtype not in (torch.float16, torch.float32) or type(eps) not in (float, int) or not 2**-126 <= eps <= 1:
        raise ValueError("expected FP16 or FP32 output and positive FP32 RMS epsilon")
    for tensor, dtype, shape in ((q_norm, torch.bfloat16, (WIDTH,)), (k_norm, torch.bfloat16, (WIDTH,)),
                                 (inverse, torch.float32, (WIDTH // 2,))):
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.dtype != dtype
                or tensor.device != projection.device or tensor.shape != shape or not tensor.is_contiguous()
                or tensor.is_neg()):
            raise ValueError("expected same-device plain Q/K norms and RoPE frequencies")
    _require_eager(projection)
    # Bound the writer's FP32 sum of squares, and its position times frequency.
    # The packed decoder and Q readback separately reject working-range failures.
    if (not bool((projection[:, :3 * WIDTH].abs() <= 2**58).all())
            or not all(bool(torch.isfinite(t).all()) for t in (q_norm, k_norm))
            or not bool(torch.isfinite(inverse * (projection.shape[0] - 1)).all())):
        raise ValueError("nonfinite or out-of-range QKV writer input")
    return layout


@dataclass(frozen=True)
class _Basis:
    q: Tensor
    k: Tensor
    v: Tensor
    maxima: Tensor
    sums: Tensor


def compare_mixed_kv(ext, projection, q_norm, k_norm, inverse, *, query_rows, slots, output_dtype, eps=1e-6):
    """Calibrate both stock formats, then return all four K/V output pairs and their working operands.

    The caller lends initialized inputs on the current eager CUDA stream for
    the whole call. Only this diagnostic owns writer outputs and pointer tables.
    Shared read-only norm storage is allowed, overlapping projection rows are
    rejected, and no caller tensor can alias the mutable native operands.
    """
    import torch
    from tensorfold.cuda.sm70 import rotorquant_q4_native as rq

    layout = _check_inputs(projection, q_norm, k_norm, inverse, query_rows, slots, output_dtype, eps)
    history, device = projection.shape[0], projection.device
    positions = torch.arange(history, dtype=torch.int32, device=device)
    row_slots = torch.zeros_like(positions)
    seg = torch.zeros((6, layout.tiles), dtype=torch.int32)
    seg[1, 0], seg[2, 0] = layout.start, query_rows
    seg[5] = torch.arange(layout.tiles, dtype=torch.int32) * 16
    seg = seg.to(device)
    normalizer_shape = (layout.splits, layout.tiles * 16)
    output_shape = (query_rows, HEADS * WIDTH)
    pm = torch.empty(normalizer_shape, dtype=torch.float32, device=device)
    pl = torch.empty_like(pm)
    po = torch.empty((*normalizer_shape, WIDTH), dtype=torch.float32, device=device)
    status = torch.tensor([0, -2], dtype=torch.int32, device=device)
    dense_k = torch.zeros((slots, 1, WIDTH), dtype=torch.float16, device=device)
    dense_v = torch.zeros_like(dense_k)
    rotated_out = torch.empty(output_shape, dtype=torch.float32, device=device)

    def table(plane):
        return torch.tensor([plane.data_ptr()], dtype=torch.int64, device=device)

    dense_kt, dense_vt = table(dense_k), table(dense_v)

    def attn(q, kt, vt, out, fmt):
        ext.attn(q, HEADS, WIDTH, kt, vt, None, seg, layout.tiles, layout.small, slots, 0, 0, 1.0,
                 layout.chunks, layout.splits, po, pm, pl, out, fmt)

    def decode(packed, fmt):
        code_bytes = CODE_BYTES[fmt]
        codes = packed[:layout.visited, :code_bytes].contiguous().view(-1, 1, code_bytes)
        words = packed[:layout.visited, code_bytes:].contiguous().view(torch.float32).view(-1, 1, WIDTH // 128)
        plane = torch.empty((layout.visited, 1, WIDTH), dtype=torch.float16, device=device)
        rq.decode(codes, words, plane, codec=fmt, inverse=False, status=status)
        if int(status[0]):
            raise ValueError(f"format {fmt} stock cache could not be decoded as native FP16")
        return plane

    def stock(fmt):
        # The native writer and compressed control both own the full logical
        # backing. Zero cache bytes for masked rows can decode to signed zero.
        packed_k = torch.zeros((slots, CODE_BYTES[fmt] + 4 * (WIDTH // 128)), dtype=torch.uint8, device=device)
        packed_v = torch.zeros_like(packed_k)
        kt, vt = table(packed_k), table(packed_v)
        q = torch.empty((history, HEADS, WIDTH), dtype=torch.float16, device=device)
        for first in range(0, history, WRITER_CHUNK):
            stop = min(history, first + WRITER_CHUNK)
            ext.qkv_prep(projection[first:stop], stop - first, HEADS, WIDTH, 0, q_norm, k_norm, inverse,
                         positions[first:stop], row_slots[first:stop], q[first:stop], kt, vt, None, 0, eps, fmt)
        q = q[layout.start:].clone()
        if not bool(torch.isfinite(q).all()):
            raise ValueError(f"format {fmt} writer produced nonfinite query operands")
        k, v = decode(packed_k, fmt), decode(packed_v, fmt)
        out = torch.empty(output_shape, dtype=output_dtype, device=device)
        attn(q, kt, vt, out, fmt)
        live_po = capture_live_partials(po, pl)
        used = pl > 0
        if (not bool(used[:, :query_rows * HEADS].any(dim=0).all())
                or not bool(torch.isfinite(pm[used]).all()) or not bool(torch.isfinite(live_po).all())
                or not bool(torch.isfinite(pl).all()) or not bool(torch.isfinite(out).all())):
            raise ValueError(f"format {fmt} stock control produced nonfinite attention")
        return _Basis(q, k, v, pm.clone(), pl.clone()), live_po, out

    def dense(key, value, value_format, stock_po=None):
        # The same full-sized dense planes are reused after each synchronized
        # result. Only the prefix touched by native attention ever changes.
        dense_k[:layout.visited].copy_(key.k)
        dense_v[:layout.visited].copy_(value.v)
        attn(key.q, dense_kt, dense_vt, rotated_out, 0)
        if not (_same_bits(pm, key.maxima) and _same_bits(pl, key.sums)):
            raise ValueError("dense replay changed the selected K format's split normalizers")
        if stock_po is not None and not _same_bits(capture_live_partials(po, pl), stock_po):
            raise ValueError(f"format {value_format} calibration changed initialized stock PV partials")
        out = torch.empty(output_shape, dtype=output_dtype, device=device)
        rq.rotate(rotated_out.view(-1, 1, WIDTH), out.view(-1, 1, WIDTH), codec=value_format, inverse=True,
                  status=status)
        if int(status[0]):
            raise ValueError(f"format {value_format} inverse produced an invalid output")
        return out

    bases, outputs = {}, {}
    for fmt in (Q4, Q8):
        basis, stock_po, expected = stock(fmt)
        actual = dense(basis, basis, fmt, stock_po)
        if not _same_bits(actual, expected):
            raise ValueError(f"format {fmt} dense calibration changed the typed stock output")
        bases[fmt], outputs[fmt, fmt] = basis, expected
    for key_format, value_format in ((Q8, Q4), (Q4, Q8)):
        outputs[key_format, value_format] = dense(bases[key_format], bases[value_format], value_format)
    return outputs, bases


def _same_bits(left, right):
    import torch

    return torch.equal(left.view(torch.uint8), right.view(torch.uint8))
