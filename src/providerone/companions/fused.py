"""The companion models' work between two matrix products, as one launch each.

A launch costs about 15 us of the main model's time whatever it computes, so a short text cost 45 ms when every torch operation
was one. Each function here is one Triton kernel on a GPU and the same arithmetic in torch on the CPU. Everything is
computed in FP32; a result of another ``dtype`` is rounded once, as the next product's operand.
"""

from __future__ import annotations

import math

import torch

try:
    from providerone.cuda.triton_launch import INTERPRET, jit, tl, tldevice, triton
except ImportError:             # no Triton: the CPU's arithmetic only
    INTERPRET = jit = None

WEIGHT_SCALE = 4096.0           # softmax weights are scaled into FP16's normal range, their product scaled back in FP32
WIDTHS = (32, 64, 128, 256, 512, 1024)      # scores of a row that one step of the softmax reads: a build of its kernel each
GELU, SILU = 0, 1


def compiled(x) -> bool:
    if x.is_cuda and jit is None:
        raise ImportError("the embedding and rerank models need Triton on a GPU")
    return x.is_cuda or bool(INTERPRET)


if jit is not None:
    # Counts and offsets are ``do_not_specialize``: else Triton builds a kernel again, while replies wait, for a count of 1, of
    # a multiple of 16 and of any other.

    @jit
    def _norm(x, weight, add, out, scale, after, eps, H: tl.constexpr, WEIGHT: tl.constexpr, ADD: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * H
        at = tl.arange(0, BLOCK)
        live = at < H
        value = tl.load(x + row + at, live, 0.0).to(tl.float32) * scale
        value = value * tl.rsqrt(tl.sum(value * value, 0) / H + eps)
        if WEIGHT:
            value = value * tl.load(weight + at, live, 0.0)
        if ADD:
            value = (value + tl.load(add + row + at, live, 0.0)) * after
        tl.store(out + row + at, value.to(out.dtype.element_ty), live)

    @jit(do_not_specialize=["ROWS"])
    def _heads(x, weight, cos, sin, out, eps, ROWS, HEADS: tl.constexpr, D: tl.constexpr, SPAN: tl.constexpr, NORM: tl.constexpr,
               WEIGHT: tl.constexpr, BLOCK: tl.constexpr):
        # One head of one row: normalized, turned by its position, stored at [sequence, head, row].
        program = tl.program_id(0)
        head, line = program % HEADS, program // HEADS
        sequence, row = line // ROWS, line % ROWS
        source = x + program.to(tl.int64) * D
        at = tl.arange(0, BLOCK)
        live = at < D
        value = tl.load(source + at, live, 0.0).to(tl.float32)
        factor = tl.rsqrt(tl.sum(value * value, 0) / D + eps) if NORM else 1.0
        value = value * factor
        if WEIGHT:
            value = value * tl.load(weight + at, live, 0.0)
        if SPAN > 0:
            # ``SPAN`` values turn with the ``SPAN`` after them.
            low = (at % (2 * SPAN)) < SPAN
            other = tl.where(low, at + SPAN, at - SPAN)
            partner = tl.load(source + other, live, 0.0).to(tl.float32) * factor
            if WEIGHT:
                partner = partner * tl.load(weight + other, live, 0.0)
            angle = line.to(tl.int64) * (D // 2) + (at // (2 * SPAN)) * SPAN + at % SPAN
            turn = partner * tl.load(sin + angle, live, 0.0)
            value = value * tl.load(cos + angle, live, 0.0) + tl.where(low, -turn, turn)
        target = ((sequence * HEADS + head).to(tl.int64) * ROWS + row) * D
        tl.store(out + target + at, value.to(out.dtype.element_ty), live)

    @jit(do_not_specialize=["COUNT"])
    def _gated(gate, up, out, COUNT, KIND: tl.constexpr, BLOCK: tl.constexpr):
        at = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        live = at < COUNT
        g = tl.load(gate + at, live, 0.0).to(tl.float32)
        # GELU's tanh form is x sigmoid(2 y), y its tanh's argument; SiLU is x sigmoid(x).
        slope = g if KIND == 1 else 1.5957691216057308 * (g + 0.044715 * g * g * g)
        value = g / (1.0 + tldevice.exp(-slope)) * tl.load(up + at, live, 0.0).to(tl.float32)
        tl.store(out + at, value.to(out.dtype.element_ty), live)

    @jit(do_not_specialize=["ROWS", "KEYS", "FIRST", "LOW", "WINDOW", "SHARED", "ALL", "COUNT"])
    def _weights(scores, table, out, scale, ROWS, KEYS, FIRST, LOW, WINDOW, SHARED, ALL, COUNT, LISTED: tl.constexpr,
                 BLOCK: tl.constexpr):
        # Softmax of one row of scores in three passes over it. A row without a key becomes zeros.
        program = tl.program_id(0)
        row = FIRST + program % ROWS
        base = program.to(tl.int64) * KEYS
        start, end = LOW, KEYS + LOW
        head, stop = LOW, LOW                       # the shared keys, in front of the row's own
        if LISTED:
            entry = table + (program // ROWS // SHARED) * ALL + row
            start = tl.maximum(start, tl.load(entry + COUNT))
            end = tl.minimum(end, tl.load(entry + 2 * COUNT))
            head = tl.maximum(head, tl.load(entry + 3 * COUNT))
            stop = tl.minimum(KEYS + LOW, tl.load(entry + 4 * COUNT))
        if WINDOW >= 0:
            start = tl.maximum(start, row - WINDOW)
            end = tl.minimum(end, row + WINDOW + 1)
        at = tl.arange(0, BLOCK)
        largest = tl.full((BLOCK,), -3.4028234663852886e38, tl.float32)
        for step in range(0, KEYS, BLOCK):
            key = LOW + step + at
            live = ((key >= start) & (key < end)) | ((key >= head) & (key < stop))
            largest = tl.maximum(largest, tl.load(scores + base + step + at, live, -3.4028234663852886e38))
        top = tl.max(largest, 0)
        total = tl.full((BLOCK,), 0.0, tl.float32)
        for step in range(0, KEYS, BLOCK):
            key = LOW + step + at
            live = ((key >= start) & (key < end)) | ((key >= head) & (key < stop))
            value = tl.load(scores + base + step + at, live, 0.0)
            total += tl.where(live, tldevice.exp((value - top) * scale), 0.0)
        whole = tl.sum(total, 0)
        factor = tl.where(whole > 0.0, 4096.0 / tl.where(whole > 0.0, whole, 1.0), 0.0)
        for step in range(0, KEYS, BLOCK):
            key = LOW + step + at
            live = ((key >= start) & (key < end)) | ((key >= head) & (key < stop))
            value = tl.load(scores + base + step + at, live, 0.0)
            value = tl.where(live, tldevice.exp((value - top) * scale) * factor, 0.0)
            tl.store(out + base + step + at, value.to(out.dtype.element_ty), step + at < KEYS)

    @jit(do_not_specialize=["ROWS", "ALL", "FIRST", "HEAD", "OWN"])
    def _merge(part, out, ROWS, ALL, FIRST, HEAD, OWN, HEADS: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
        # [sequences x own, rows, D] -> [sequences, all rows, HEADS, D], rows from FIRST and heads from HEAD on.
        program = tl.program_id(0)
        line, row = program // ROWS, program % ROWS
        sequence, head = line // OWN, line % OWN
        at = tl.arange(0, BLOCK)
        live = at < D
        value = tl.load(part + program.to(tl.int64) * D + at, live, 0.0) * (1.0 / 4096.0)
        target = ((sequence * ALL + FIRST + row).to(tl.int64) * HEADS + HEAD + head) * D
        tl.store(out + target + at, value.to(out.dtype.element_ty), live)


def norm(x, weight=None, *, eps, scale=1.0, add=None, after=1.0, dtype=torch.float32):
    """RMS norm of ``scale * x`` over the last axis, times ``weight``; with ``add``: ``(add + that) * after``."""
    shape = x.shape
    if not compiled(x):
        value = x.float() * scale
        value = value * (value.square().mean(-1, keepdim=True) + eps).rsqrt()
        value = value if weight is None else value * weight
        return (value if add is None else (add + value) * after).to(dtype)
    x = x.contiguous()
    out = torch.empty(shape, dtype=dtype, device=x.device)
    _norm[(x.numel() // shape[-1],)](x, x if weight is None else weight, x if add is None else add.contiguous(), out, float(scale),
                                     float(after), float(eps), H=shape[-1], WEIGHT=weight is not None, ADD=add is not None,
                                     BLOCK=triton.next_power_of_2(shape[-1]), num_warps=4)
    return out


def heads(x, dim, dtype, *, eps=None, weight=None, turn=None, axes=1):
    """[B, n, H x dim] FP32 -> [B, H, n, dim]: RMS-normalized where ``eps`` is given, times ``weight``, turned by
    ``turn`` = (cos, sin) [B, n, dim / 2], whose columns belong to ``axes`` equal parts of the head."""
    batch, rows = x.shape[:2]
    count = x.shape[2] // dim
    if not compiled(x):
        value = x.float().view(batch, rows, count, dim)
        if eps is not None:
            value = value * (value.square().mean(-1, keepdim=True) + eps).rsqrt()
        value = value if weight is None else value * weight
        if turn is not None:
            cos, sin = (t[:, :, None].chunk(axes, -1) for t in turn)
            turned = []
            for piece, c, s in zip(value.chunk(axes, -1), cos, sin):
                a, b = piece.chunk(2, -1)
                turned += [a * c - b * s, b * c + a * s]
            value = torch.cat(turned, -1)
        return value.transpose(1, 2).to(dtype)
    x = x.contiguous()
    out = torch.empty((batch, count, rows, dim), dtype=dtype, device=x.device)
    cos, sin = (x, x) if turn is None else turn
    _heads[(batch * rows * count,)](x, x if weight is None else weight, cos, sin, out, 0.0 if eps is None else float(eps), rows,
                                    HEADS=count, D=dim, SPAN=0 if turn is None else dim // 2 // axes, NORM=eps is not None,
                                    WEIGHT=weight is not None, BLOCK=triton.next_power_of_2(dim), num_warps=1 if dim <= 64 else 4)
    return out


def gated(gate, up, dtype, kind=GELU):
    """``act(gate) * up``; the activation is GELU's tanh form or SiLU."""
    if not compiled(gate):
        act = torch.nn.functional.silu(gate.float()) if kind == SILU else torch.nn.functional.gelu(gate.float(), approximate="tanh")
        return (act * up).to(dtype)
    gate, up = gate.contiguous(), up.contiguous()
    out = torch.empty(gate.shape, dtype=dtype, device=gate.device)
    _gated[(math.ceil(gate.numel() / 1024),)](gate, up, out, gate.numel(), KIND=kind, BLOCK=1024, num_warps=4)
    return out


def attention_weights(scores, dtype, *, scale=1.0, first=0, low=0, window=None, table=None, shared=1):
    """Softmax of ``scale * scores`` [N, r, m], times ``WEIGHT_SCALE``. The rows are the sequence's rows from ``first``
    on, the keys its rows from ``low`` on. ``table``: a ``packed.Batch``'s, of all rows (one sequence for ``shared`` neighbours
    of N): only the keys it gives a row count. Whole, though its first line is not read: Triton builds a kernel again for an address
    that is no multiple of 16. Left out too: own keys more than ``window`` rows away. A row with no key left becomes zeros."""
    count, rows, width = scores.shape
    if not compiled(scores):
        row = torch.arange(first, first + rows, device=scores.device)[:, None]
        key = torch.arange(low, low + width, device=scores.device)
        keep = torch.ones((1, rows, width), dtype=torch.bool, device=scores.device)
        if window is not None:
            keep = keep & ((key - row).abs() <= window)
        if table is not None:
            start, end, head, stop = table[1:, :, first:first + rows].repeat_interleave(shared, 1)[..., None]
            keep = (keep & (key >= start) & (key < end)) | ((key >= head) & (key < stop))
        weights = (scores.float() * scale).masked_fill(~keep, torch.finfo(torch.float32).min).softmax(-1)
        return (weights * keep * WEIGHT_SCALE).to(dtype)
    scores = scores.contiguous()
    out = torch.empty(scores.shape, dtype=dtype, device=scores.device)
    every = 0 if table is None else table.shape[2]
    _weights[(count * rows,)](scores, scores if table is None else table, out, float(scale), rows, width, first, low,
                              -1 if window is None else window, shared, every, 0 if table is None else table.shape[1] * every,
                              LISTED=table is not None, BLOCK=next((block for block in WIDTHS if width <= block), WIDTHS[-1]),
                              num_warps=4)
    return out


def build_softmax(device, dtype, **options):
    """Launch the softmax kernel once at each of its widths. A width's first launch builds it, and a pass takes the width of
    its own length: the other kernels are the same for every length."""
    for width in WIDTHS:
        attention_weights(torch.zeros((1, 1, width), device=device), dtype, **options)


def merge(part, out, *, first=0, head=0, own=1):
    """Store ``part`` [B x own, r, dim] FP32, which still holds ``WEIGHT_SCALE``, in ``out`` [B, n, H, dim]: rows from ``first``
    and heads from ``head`` on."""
    count, rows, dim = part.shape
    if not compiled(part):
        out[:, first:first + rows, head:head + own] = (part / WEIGHT_SCALE).view(-1, own, rows, dim).transpose(1, 2).to(out.dtype)
        return
    _merge[(count * rows,)](part.contiguous(), out, rows, out.shape[1], first, head, own, HEADS=out.shape[2], D=dim,
                            BLOCK=triton.next_power_of_2(dim), num_warps=1 if dim <= 64 else 4)
