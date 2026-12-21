# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Provenance: 1Cat-vLLM 4d57473db67eb77a13018d179e4d95169e82044f
#   vllm/model_executor/kernels/mhc/deepseek_v41_fused.py (blob c38b06bf47b77240a20f65bcda1c5588e9631017)
# TensorFold changes (arithmetic verbatim):
# - @triton.jit -> triton_utils.jit: the same JITFunction; launches add the SM70 Triton 3.2 profile options
#   (ptx_version=83, needed with CUDA 12.9 ptxas). Kernel arithmetic unchanged.
# - vllm.triton_utils -> triton_utils. vllm.envs -> production defaults: VLLM_V41_HC_V3=1,
#   VLLM_V41_HC_V3_GROUPS=8, VLLM_V41_HC_WINDOW=2048, VLLM_V41_HC_V2=0, VLLM_V41_HC_CUDA=0,
#   VLLM_V41_HC_TOKEN_BLOCKED=0 (HC_COLS/PW/FW only configured V2).
# - Removed paths unreachable at those values: V2 (_transition_parts2/_transition_finish2/_hc_transition2),
#   the vLLM CUDA-extension path (_cuda_ready/_hc_transition_cuda) and the token-blocked tl.dot path
#   (_transition_parts_tok/_hc_transition_tok). hc_transition dispatch: V3 for 1..8 tokens, otherwise the
#   windowed per-token kernels, as upstream at these values; V3 up to band.HC_ROWS (32) tokens (the friend's
#   patch 89 band, extended to the measured crossover; V3 and the windowed kernels give the same bits, band.py).
# - V3 scheduling (2026-12-04; same bits, tests/cuda/deepseek_v41/test_ds41_hc_transition.py against the previous
#   kernels kept as v41_hc_transition_oracle): _transition_parts3's grid is (token block, chunk, fn-row group) and,
#   with HOIST, a program loads its fn rows once and serves TPP tokens (_V3_SPLIT picks groups/TPP per token
#   count); without HOIST it is upstream's body. The mixes (_hc_mixes, shared with _transition_finish) hold the
#   [4, 4] Sinkhorn matrix as four column vectors and spell out the reduction trees upstream's tl.sum/tl.max lower
#   to; _transition_finish3 runs them in a program of their own per token at num_warps 1.
# - y (the sublayer output) is loaded as .to(float16).to(float32) (2026-12-07): FP16 y unchanged (the cast to its own
#   type is no operation: the same kernel code), and an FP32 y (Collectives.sum_half: the NCCL path's FP32 total)
#   is rounded to FP16 (round to nearest even, cvt.rn.f16.f32 as torch's .to(float16)) as it is read.
# - _transition_parts (2026-12-09) calls _v3_new_residual and _parts_collapse, the V3 helpers that hold its expand
#   and collapse expressions verbatim; generated code unchanged (Triton 3.2 PTX/SASS identical, sm_70/80/90).
# - Triton 3.2 rewrites: none.
"""Fused V4.1 HC transition: expand (in place) + next mixes + delayed collapse.

One sublayer boundary of DeepSeek-V4.1 is

    residual = expand(y, residual, post, comb)
    pre', post', comb' = sinkhorn(norm_proj(residual, fn_next))
    inputs = rms_norm(collapse(residual, pre_delayed)) * norm_weight

which previously took five launches and a fresh [T, 4, H] FP32 residual. Here
K1 updates the residual in place and emits fixed-order partial reductions; K2
finishes the mixes, Sinkhorn and the normalized FP16 collapse. Reduction order
is fixed per row, so M1..M6 graphs produce identical routes for a token.

Bitwise contract: every kernel configuration (split, tokens per program, warps
of finish3, V3 or windowed path) computes each token's values with the same
per-element operations and the same reduction trees; enable_fp_fusion=False
keeps multiplies and adds unfused.
"""

import torch

from .band import HC_ROWS
from .triton_utils import jit, tl

H = 5120
COLS = 256
CHUNKS = H // COLS  # 20


@jit
def _transition_parts(
    residual,
    y,
    post,
    comb,
    fn,
    cpre,
    cbuf,
    dots,
    squares,
    csquares,
    MIX: tl.constexpr,
    H: tl.constexpr,
    COLS: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    t, chunk = tl.program_id(0), tl.program_id(1)
    col = chunk * COLS + tl.arange(0, COLS)
    n0, n1, n2, n3 = _v3_new_residual(residual, y, post, comb, t, col, H)
    base = residual + t * 4 * H
    tl.store(base + 0 * H + col, n0)
    tl.store(base + 1 * H + col, n1)
    tl.store(base + 2 * H + col, n2)
    tl.store(base + 3 * H + col, n3)
    _parts_collapse(cpre, cbuf, squares, csquares, n0, n1, n2, n3, t, chunk, col, MIX, H, CHUNKS)
    if MIX:
        for r in tl.static_range(24):
            w = fn + r * 4 * H
            d = (
                tl.load(w + 0 * H + col) * n0
                + tl.load(w + 1 * H + col) * n1
                + tl.load(w + 2 * H + col) * n2
                + tl.load(w + 3 * H + col) * n3
            )
            tl.store(dots + (t * CHUNKS + chunk) * 24 + r, tl.sum(d, 0))


@jit
def _hc_mixes(dots, squares, scale, base, pre, post, comb, t, H: tl.constexpr, CHUNKS: tl.constexpr,
              NORM_EPS: tl.constexpr, HC_EPS: tl.constexpr, ITERS: tl.constexpr):
    # Upstream's [4, 4] `value` as four [4]-vectors v<c> = value[:, c] (lane = row), so each element sees the same
    # operations in the same order. Upstream's tl.sum/tl.max over either axis of its [4, 4] layout reduce four
    # unique lanes by butterflies (xor 2, then xor 1): ((x0 + x2) + (x1 + x3)) in every lane (FP add commutes).
    # Row reductions (axis 1) are now that tree in-lane; column reductions (axis 0) are tl.sum of a [4]-vector, one
    # element per lane (sizePerThread 1 at 1..4 warps), the same butterflies. The row max differs from upstream's
    # only in the sign of a zero maximum, which exp(value - max) cannot see (x - (+0) and x - (-0) differ only for
    # x = -0, and exp(-0) = exp(+0) = 1).
    i = tl.arange(0, 4)
    sq = tl.full((), 0, tl.float32)
    for c in tl.static_range(CHUNKS):
        sq += tl.load(squares + t * CHUNKS + c)
    rs = tl.rsqrt(sq / (4 * H) + NORM_EPS)
    p = tl.zeros((4,), tl.float32)
    q = tl.zeros((4,), tl.float32)
    m0 = tl.zeros((4,), tl.float32)
    m1 = tl.zeros((4,), tl.float32)
    m2 = tl.zeros((4,), tl.float32)
    m3 = tl.zeros((4,), tl.float32)
    for c in tl.static_range(CHUNKS):
        row = dots + (t * CHUNKS + c) * 24
        p += tl.load(row + i)
        q += tl.load(row + 4 + i)
        m0 += tl.load(row + 8 + i * 4 + 0)
        m1 += tl.load(row + 8 + i * 4 + 1)
        m2 += tl.load(row + 8 + i * 4 + 2)
        m3 += tl.load(row + 8 + i * 4 + 3)
    p = p * rs * tl.load(scale) + tl.load(base + i)
    q = q * rs * tl.load(scale + 1) + tl.load(base + 4 + i)
    tl.store(pre + t * 4 + i, tl.sigmoid(p) + HC_EPS)
    tl.store(post + t * 4 + i, 2.0 * tl.sigmoid(q))
    s2 = tl.load(scale + 2)
    v0 = m0 * rs * s2 + tl.load(base + 8 + i * 4 + 0)
    v1 = m1 * rs * s2 + tl.load(base + 8 + i * 4 + 1)
    v2 = m2 * rs * s2 + tl.load(base + 8 + i * 4 + 2)
    v3 = m3 * rs * s2 + tl.load(base + 8 + i * 4 + 3)
    top = tl.maximum(tl.maximum(v0, v2), tl.maximum(v1, v3))
    v0 = tl.exp(v0 - top)
    v1 = tl.exp(v1 - top)
    v2 = tl.exp(v2 - top)
    v3 = tl.exp(v3 - top)
    total = (v0 + v2) + (v1 + v3)
    v0 = v0 / total + HC_EPS
    v1 = v1 / total + HC_EPS
    v2 = v2 / total + HC_EPS
    v3 = v3 / total + HC_EPS
    v0 = v0 / (tl.sum(v0, 0) + HC_EPS)
    v1 = v1 / (tl.sum(v1, 0) + HC_EPS)
    v2 = v2 / (tl.sum(v2, 0) + HC_EPS)
    v3 = v3 / (tl.sum(v3, 0) + HC_EPS)
    for _ in range(ITERS - 1):
        total = (v0 + v2) + (v1 + v3) + HC_EPS
        v0 = v0 / total
        v1 = v1 / total
        v2 = v2 / total
        v3 = v3 / total
        v0 = v0 / (tl.sum(v0, 0) + HC_EPS)
        v1 = v1 / (tl.sum(v1, 0) + HC_EPS)
        v2 = v2 / (tl.sum(v2, 0) + HC_EPS)
        v3 = v3 / (tl.sum(v3, 0) + HC_EPS)
    tl.store(comb + t * 16 + i * 4 + 0, v0)
    tl.store(comb + t * 16 + i * 4 + 1, v1)
    tl.store(comb + t * 16 + i * 4 + 2, v2)
    tl.store(comb + t * 16 + i * 4 + 3, v3)


@jit
def _transition_finish(
    dots,
    squares,
    csquares,
    cbuf,
    norm,
    out,
    scale,
    base,
    pre,
    post,
    comb,
    MIX: tl.constexpr,
    H: tl.constexpr,
    CHUNKS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    ITERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    total = tl.full((), 0, tl.float32)
    for c in range(CHUNKS):
        total += tl.load(csquares + t * CHUNKS + c)
    inv = tl.rsqrt(total / H + NORM_EPS)
    for first in range(0, H, BLOCK):
        col = first + tl.arange(0, BLOCK)
        v = tl.load(cbuf + t * H + col) * inv * tl.load(norm + col)
        tl.store(out + t * H + col, v.to(tl.float16))
    if MIX:
        _hc_mixes(dots, squares, scale, base, pre, post, comb, t, H, CHUNKS, NORM_EPS, HC_EPS, ITERS)


_WINDOW = 2048


def join_mixes(mix_stream):
    """Order the current stream after every mixes kernel queued on ``mix_stream`` (hc_transition). mix_stream first
    waits for the current stream: inside a CUDA graph capture that brings it into the capture before the current
    stream waits for it (a wait on a stream whose last work was not captured is a capture isolation error), and it
    orders nothing new (its pending mixes were queued after inputs the current stream had already produced)."""
    current = torch.cuda.current_stream(mix_stream.device)
    mix_stream.wait_stream(current)
    current.wait_stream(mix_stream)


def hc_transition(
    residual,
    y,
    post,
    comb,
    collapse_pre,
    norm_weight,
    fn=None,
    scale=None,
    base=None,
    *,
    norm_eps=1e-20,
    hc_eps=1e-6,
    iters=20,
    mix_stream=None,
):
    """In-place expand; returns (inputs_fp16, (pre, post, comb) or None). ``y`` [T, 5120]: the FP16 sublayer
    output, or FP32 values whose FP16 rounding it is (``Collectives.sum_half``); the kernels round it as they load
    it, so both give the same bits. ``mix_stream`` (a CUDA stream): on the V3 path (1..HC_ROWS tokens) the mixes
    are computed there, ordered after this call's inputs, and are valid on the current stream only after it waits
    for mix_stream (``join_mixes``); this call first joins it itself (its post / comb / collapse_pre may be an
    earlier call's mixes)."""
    if mix_stream is not None:
        join_mixes(mix_stream)
    tokens = residual.shape[0]
    if (
        residual.shape != (tokens, 4, H)
        or residual.dtype != torch.float32
        or not residual.is_contiguous()
        or y.shape != (tokens, H)
        or not y.is_contiguous()
    ):
        raise ValueError("V4.1 fused HC transition requires FP32 [T, 4, 5120]")
    mix = fn is not None
    device = residual.device
    if 0 < tokens <= HC_ROWS:
        return _hc_transition3(
            residual,
            y,
            post,
            comb,
            collapse_pre,
            norm_weight,
            fn,
            scale,
            base,
            norm_eps,
            hc_eps,
            iters,
            mix_stream,
        )
    # Per-token kernels: process bounded windows so the FP32 collapse buffer
    # does not scale with the prefill chunk.
    window = min(tokens, _WINDOW)
    cbuf = torch.empty(window, H, dtype=torch.float32, device=device)
    csq = torch.empty(window, CHUNKS, dtype=torch.float32, device=device)
    if mix:
        dots = torch.empty(window, CHUNKS, 24, dtype=torch.float32, device=device)
        sq = torch.empty(window, CHUNKS, dtype=torch.float32, device=device)
        pre = torch.empty(tokens, 4, dtype=torch.float32, device=device)
        post_n = torch.empty_like(pre)
        comb_n = torch.empty(tokens, 4, 4, dtype=torch.float32, device=device)
    else:
        dots = sq = csq
    out = torch.empty(tokens, H, dtype=torch.float16, device=device)
    for a in range(0, tokens, window):
        b = min(a + window, tokens)
        n = b - a
        if mix:
            pre_w, post_w, comb_w = pre[a:b], post_n[a:b], comb_n[a:b]
        else:
            pre_w = post_w = comb_w = csq
        _transition_parts[(n, CHUNKS)](
            residual[a:b],
            y[a:b],
            post[a:b],
            comb[a:b],
            fn if mix else post,
            collapse_pre[a:b],
            cbuf,
            dots,
            sq,
            csq,
            MIX=mix,
            H=H,
            COLS=COLS,
            CHUNKS=CHUNKS,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _transition_finish[(n,)](
            dots,
            sq,
            csq,
            cbuf,
            norm_weight,
            out[a:b],
            scale if mix else csq,
            base if mix else csq,
            pre_w,
            post_w,
            comb_w,
            MIX=mix,
            H=H,
            CHUNKS=CHUNKS,
            NORM_EPS=norm_eps,
            HC_EPS=hc_eps,
            ITERS=iters,
            BLOCK=1024,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out, ((pre, post_n, comb_n) if mix else None)


_V3_GROUPS = (4, 6, 8, 12, 24)  # fn-row groups _transition_parts3 supports (ROWS = 24 // groups <= 6)
# tokens -> (fn-row groups, tokens per program, hoist) of _transition_parts3 with mixes. Up to 8 tokens upstream's
# V3 split (8, 1, unhoisted): node profiles of serving decode (2026-12-04, 8x V100 ETP4, 185 W) measured the hoisted
# splits that won the isolated sweep slower there (8 rows: 11.0 -> 11.8 us per call). From 9 tokens 4 groups of
# ceil(tokens / 4), hoisted (tests/cuda/deepseek_v41/ds41_hc_transition_bench.py sweep: M16 parts3 20.7 -> 15.6 us;
# whole calls above 16 rows replace the windowed kernels, M24 37.8 -> 29.5, M32 48.5 -> 36.3).
_V3_SPLIT = {t: (8, 1, False) for t in range(1, 9)}
_V3_SPLIT.update({t: (4, -(-t // 4), True) for t in range(9, HC_ROWS + 1)})
_FINISH_WARPS = 1  # finish3 has no 256-column reduction; its [4]-vector reductions use the same lanes at 1-4 warps


@jit
def _v3_new_residual(residual, y, post, comb, t, col, H: tl.constexpr):
    base = residual + t * 4 * H
    r0 = tl.load(base + 0 * H + col)
    r1 = tl.load(base + 1 * H + col)
    r2 = tl.load(base + 2 * H + col)
    r3 = tl.load(base + 3 * H + col)
    yv = tl.load(y + t * H + col).to(tl.float16).to(tl.float32)  # FP32 y: rounded to FP16 here (hc_transition)
    cb = comb + t * 16
    pb = post + t * 4
    # comb[source * 4 + output], same as the reference expand.
    n0 = (
        tl.load(cb + 0) * r0
        + tl.load(cb + 4) * r1
        + tl.load(cb + 8) * r2
        + tl.load(cb + 12) * r3
        + tl.load(pb + 0) * yv
    )
    n1 = (
        tl.load(cb + 1) * r0
        + tl.load(cb + 5) * r1
        + tl.load(cb + 9) * r2
        + tl.load(cb + 13) * r3
        + tl.load(pb + 1) * yv
    )
    n2 = (
        tl.load(cb + 2) * r0
        + tl.load(cb + 6) * r1
        + tl.load(cb + 10) * r2
        + tl.load(cb + 14) * r3
        + tl.load(pb + 2) * yv
    )
    n3 = (
        tl.load(cb + 3) * r0
        + tl.load(cb + 7) * r1
        + tl.load(cb + 11) * r2
        + tl.load(cb + 15) * r3
        + tl.load(pb + 3) * yv
    )
    return n0, n1, n2, n3


@jit
def _fn_row(fn, r, col, H: tl.constexpr):
    w = fn + r * 4 * H
    return tl.load(w + 0 * H + col), tl.load(w + 1 * H + col), tl.load(w + 2 * H + col), tl.load(w + 3 * H + col)


@jit
def _fn_dot(dots, at, w0, w1, w2, w3, n0, n1, n2, n3):
    d = w0 * n0 + w1 * n1 + w2 * n2 + w3 * n3
    tl.store(dots + at, tl.sum(d, 0))


@jit
def _parts_collapse(cpre, cbuf, squares, csquares, n0, n1, n2, n3, t, chunk, col, MIX: tl.constexpr,
                    H: tl.constexpr, CHUNKS: tl.constexpr):
    pc = cpre + t * 4
    coll = (
        n0 * tl.load(pc + 0)
        + n1 * tl.load(pc + 1)
        + n2 * tl.load(pc + 2)
        + n3 * tl.load(pc + 3)
    )
    tl.store(cbuf + t * H + col, coll)
    tl.store(csquares + t * CHUNKS + chunk, tl.sum(coll * coll, 0))
    if MIX:
        tl.store(
            squares + t * CHUNKS + chunk,
            tl.sum(n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3, 0),
        )


@jit(do_not_specialize=["tokens"])
def _transition_parts3(
    residual,
    y,
    post,
    comb,
    fn,
    cpre,
    cbuf,
    dots,
    squares,
    csquares,
    tokens,
    MIX: tl.constexpr,
    H: tl.constexpr,
    COLS: tl.constexpr,
    CHUNKS: tl.constexpr,
    ROWS: tl.constexpr,
    TPP: tl.constexpr,
    HOIST: tl.constexpr,
):
    # v1 arithmetic, but the 24 fn rows are split over program_id(2) (ROWS each) and the
    # residual is left untouched here (finish3 stores the identical update).
    # HOIST: a program serves TPP tokens of its chunk and loads its fn rows once, before them (they were re-read
    # per token). Otherwise one token per program with the fn rows loaded at use: upstream's V3 body verbatim.
    # The per-token expressions and their 256-column reductions (COLS, num_warps 4, one layout) are the same in
    # both, so the partials are the same bits.
    blk, chunk, grp = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    col = chunk * COLS + tl.arange(0, COLS)
    if HOIST:
        first = grp * ROWS
        if MIX:
            a0, a1, a2, a3 = _fn_row(fn, first + 0, col, H)
            if ROWS > 1:
                b0, b1, b2, b3 = _fn_row(fn, first + 1, col, H)
            if ROWS > 2:
                c0, c1, c2, c3 = _fn_row(fn, first + 2, col, H)
            if ROWS > 3:
                d0, d1, d2, d3 = _fn_row(fn, first + 3, col, H)
            if ROWS > 4:
                e0, e1, e2, e3 = _fn_row(fn, first + 4, col, H)
            if ROWS > 5:
                f0, f1, f2, f3 = _fn_row(fn, first + 5, col, H)
        for t in range(blk * TPP, tl.minimum(blk * TPP + TPP, tokens)):
            n0, n1, n2, n3 = _v3_new_residual(residual, y, post, comb, t, col, H)
            if grp == 0:
                _parts_collapse(cpre, cbuf, squares, csquares, n0, n1, n2, n3, t, chunk, col, MIX, H, CHUNKS)
            if MIX:
                at = (t * CHUNKS + chunk) * 24 + first
                _fn_dot(dots, at + 0, a0, a1, a2, a3, n0, n1, n2, n3)
                if ROWS > 1:
                    _fn_dot(dots, at + 1, b0, b1, b2, b3, n0, n1, n2, n3)
                if ROWS > 2:
                    _fn_dot(dots, at + 2, c0, c1, c2, c3, n0, n1, n2, n3)
                if ROWS > 3:
                    _fn_dot(dots, at + 3, d0, d1, d2, d3, n0, n1, n2, n3)
                if ROWS > 4:
                    _fn_dot(dots, at + 4, e0, e1, e2, e3, n0, n1, n2, n3)
                if ROWS > 5:
                    _fn_dot(dots, at + 5, f0, f1, f2, f3, n0, n1, n2, n3)
    else:
        t = blk
        n0, n1, n2, n3 = _v3_new_residual(residual, y, post, comb, t, col, H)
        if grp == 0:
            _parts_collapse(cpre, cbuf, squares, csquares, n0, n1, n2, n3, t, chunk, col, MIX, H, CHUNKS)
        if MIX:
            for i in tl.static_range(ROWS):
                r = grp * ROWS + i
                w = fn + r * 4 * H
                d = (
                    tl.load(w + 0 * H + col) * n0
                    + tl.load(w + 1 * H + col) * n1
                    + tl.load(w + 2 * H + col) * n2
                    + tl.load(w + 3 * H + col) * n3
                )
                tl.store(dots + (t * CHUNKS + chunk) * 24 + r, tl.sum(d, 0))


@jit
def _finish_chunk(residual, y, post_in, comb_in, csquares, cbuf, norm, out, t, chunk, H: tl.constexpr,
                  COLS: tl.constexpr, CHUNKS: tl.constexpr, NORM_EPS: tl.constexpr):
    col = chunk * COLS + tl.arange(0, COLS)
    n0, n1, n2, n3 = _v3_new_residual(residual, y, post_in, comb_in, t, col, H)
    rb = residual + t * 4 * H
    total = tl.full((), 0, tl.float32)
    for c in tl.static_range(CHUNKS):
        total += tl.load(csquares + t * CHUNKS + c)
    inv = tl.rsqrt(total / H + NORM_EPS)
    v = tl.load(cbuf + t * H + col) * inv * tl.load(norm + col)
    tl.store(out + t * H + col, v.to(tl.float16))
    # Every program has read its residual chunk (n above) before storing it.
    tl.store(rb + 0 * H + col, n0)
    tl.store(rb + 1 * H + col, n1)
    tl.store(rb + 2 * H + col, n2)
    tl.store(rb + 3 * H + col, n3)


@jit
def _transition_finish3(
    residual,
    y,
    post_in,
    comb_in,
    dots,
    squares,
    csquares,
    cbuf,
    norm,
    out,
    scale,
    base,
    pre,
    post,
    comb,
    MIX: tl.constexpr,
    H: tl.constexpr,
    COLS: tl.constexpr,
    CHUNKS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    ITERS: tl.constexpr,
):
    # With MIX, program_id(1) == 0 computes the token's mixes (the longest dependency chain, in a program of its
    # own that starts first); programs 1..CHUNKS store chunk program_id(1) - 1. Without MIX, chunk program_id(1).
    t, slot = tl.program_id(0), tl.program_id(1)
    if MIX:
        if slot == 0:
            _hc_mixes(dots, squares, scale, base, pre, post, comb, t, H, CHUNKS, NORM_EPS, HC_EPS, ITERS)
        else:
            _finish_chunk(residual, y, post_in, comb_in, csquares, cbuf, norm, out, t, slot - 1, H, COLS, CHUNKS,
                          NORM_EPS)
    else:
        _finish_chunk(residual, y, post_in, comb_in, csquares, cbuf, norm, out, t, slot, H, COLS, CHUNKS, NORM_EPS)


@jit
def _transition_mixes3(dots, squares, scale, base, pre, post, comb, H: tl.constexpr, CHUNKS: tl.constexpr,
                       NORM_EPS: tl.constexpr, HC_EPS: tl.constexpr, ITERS: tl.constexpr):
    # finish3's mixes program (slot 0) as a kernel of its own (hc_transition's mix_stream): the same code at the same
    # warps, so the same bits.
    _hc_mixes(dots, squares, scale, base, pre, post, comb, tl.program_id(0), H, CHUNKS, NORM_EPS, HC_EPS, ITERS)


def _hc_transition3(
    residual,
    y,
    post,
    comb,
    collapse_pre,
    norm_weight,
    fn,
    scale,
    base,
    norm_eps,
    hc_eps,
    iters,
    mix_stream=None,
):
    tokens = residual.shape[0]
    mix = fn is not None
    device = residual.device
    cbuf = torch.empty(tokens, H, dtype=torch.float32, device=device)
    csq = torch.empty(tokens, CHUNKS, dtype=torch.float32, device=device)
    if mix:
        dots = torch.empty(tokens, CHUNKS, 24, dtype=torch.float32, device=device)
        sq = torch.empty(tokens, CHUNKS, dtype=torch.float32, device=device)
        pre = torch.empty(tokens, 4, dtype=torch.float32, device=device)
        post_n = torch.empty_like(pre)
        comb_n = torch.empty(tokens, 4, 4, dtype=torch.float32, device=device)
        groups, per_program, hoist = _V3_SPLIT[tokens]
    else:
        dots = sq = pre = post_n = comb_n = csq
        groups, per_program, hoist = 1, 1, False
    out = torch.empty(tokens, H, dtype=torch.float16, device=device)
    _transition_parts3[(-(-tokens // per_program), CHUNKS, groups)](
        residual,
        y,
        post,
        comb,
        fn if mix else post,
        collapse_pre,
        cbuf,
        dots,
        sq,
        csq,
        tokens,
        MIX=mix,
        H=H,
        COLS=COLS,
        CHUNKS=CHUNKS,
        ROWS=24 // groups,
        TPP=per_program,
        HOIST=hoist,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if mix and mix_stream is not None:
        # The mixes (Sinkhorn: finish3's longest program) feed only the next transition: on mix_stream they overlap
        # the next sublayer instead of holding finish3's end. The caller joins mix_stream before using them.
        main = torch.cuda.current_stream(device)
        mix_stream.wait_stream(main)
        with torch.cuda.stream(mix_stream):
            _transition_mixes3[(tokens,)](dots, sq, scale, base, pre, post_n, comb_n, H=H, CHUNKS=CHUNKS,
                                          NORM_EPS=norm_eps, HC_EPS=hc_eps, ITERS=iters, num_warps=_FINISH_WARPS,
                                          enable_fp_fusion=False)
        for tensor in (dots, sq, pre, post_n, comb_n):   # allocated on main, used on mix_stream
            tensor.record_stream(mix_stream)
        own_mixes = False
    else:
        own_mixes = mix   # finish3's slot 0
    _transition_finish3[(tokens, CHUNKS + own_mixes)](
        residual,
        y,
        post,
        comb,
        dots,
        sq,
        csq,
        cbuf,
        norm_weight,
        out,
        scale if mix else csq,
        base if mix else csq,
        pre,
        post_n,
        comb_n,
        MIX=own_mixes,
        H=H,
        COLS=COLS,
        CHUNKS=CHUNKS,
        NORM_EPS=norm_eps,
        HC_EPS=hc_eps,
        ITERS=iters,
        num_warps=_FINISH_WARPS,
        enable_fp_fusion=False,
    )
    return out, ((pre, post_n, comb_n) if mix else None)
