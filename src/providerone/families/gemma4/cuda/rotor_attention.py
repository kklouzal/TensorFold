"""Gemma 4 full attention over RotorQuant-coded shared K=V caches (layout L1).

Storage. Per KV head and position a full-attention layer stores five 128-coordinate groups, each encoded by the
pinned Flash Next codec (rotorquant_kernel: per-group RMS normalization, fixed rotation, Lloyd-Max indices, FP32
scale; ``rotorquant8-norm`` codec 8 or ``rotorquant-iso64-norm4`` codec 3), codes group-major then one scale per
group:

    g = 0..3  V = bf16(x * inv) at the natural columns of part R, U1, U2, U3 (``_natural``)
    g = 4     the BF16 post-RoPE K at part R's columns

Part R is the RoPE'd column pairs [0, 64) U [256, 320) and U1..U3 the unrotated columns (attention._global_columns).
The sources are exactly the BF16 path's K and V operands (attention.py, either numerical policy): the same per-element
operations and the same two-half reciprocal RMS reduction. Because K = V * w at the U columns (attention_k_eq_v,
learned k_norm weight w), queries fold w: the prep kernel stores BF16 [rot(q_R) | rot(q_U1 w) | rot(q_U2 w) |
rot(q_U3 w)] in FP32 with one BF16 rounding, so a score is four dot products of stored-basis tiles, with no
per-key RoPE, norm or inverse rotation. Values accumulate in the rotated basis; each output group is inverse
rotated once, after the chunk fold, and scattered to its natural columns. A source group holding a non-finite value
(or one beyond the codec's 2**30 source domain) stores a NaN scale, so the failure propagates like the BF16 path's.

Numerics against BF16: keys and values carry the codec's quantization error, U-part scores use w * V instead of
bf16(V * w), and the folded query is rounded once in the rotated basis. Model-level quality is qualified
separately (docs/recipes/gemma-4.md); tests/gemma_rotorquant_reference.py is the Torch reference.

Row-count invariance (attention.py contract) holds unchanged: every row's operations, chunk partials, fold order
and inverse rotation are independent of the forward's rows, the program's rows and the parallel or sequential
launch. Decode and verification decode codes inside the attention kernel (the cache's bandwidth is the point);
prompt forwards may first decode the layer's prefix to a target-owned BF16 scratch (``full_prepared``), whose rows
are the same decoded bits, so both paths agree. One GPU architecture, Triton build and these launch options scope
these identities.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from providerone.families.qwen4_exp.cuda import rotorquant_kernel as rqk
from providerone.families.qwen4_exp.cuda.rotorquant_kernel import LIFTING_8
from providerone.families.qwen4_exp.cuda.rotorquant_ref import CENTROIDS_8, NORM8_SOURCE_BOUND

from .attention import GLOBAL_DIM, GLOBAL_TILE, LAUNCH, ROTATED, _fold_step, _queries, _scaled
from .state import GLOBAL_CHUNK, QUERY_TILE, ROTOR_GROUPS, ROTOR_PREPARED, SEQUENTIAL_ROWS, full_format

GROUP = tl.constexpr(128)              # coordinates a codec group holds
_GROUPS = tl.constexpr(ROTOR_GROUPS)
_PREPARED = tl.constexpr(ROTOR_PREPARED)
_BOUND = tl.constexpr(float(NORM8_SOURCE_BOUND))   # the codec's finite source domain


@triton.jit
def _natural(g, j):
    """Natural column of coordinate j (0..127) of part g: 0 R, 1 U1, 2 U2, 3 U3."""
    return tl.where(g == 0, tl.where(j < 64, j, 192 + j),
                    tl.where(g == 1, 64 + j, tl.where(g == 2, tl.where(j < 64, 192 + j, 256 + j), 384 + j)))


@triton.jit
def _roped(src, cols, inv, W, FREQ, pos, ROUND: tl.constexpr):
    """BF16 RoPE(_scaled(x * inv, w)) at natural columns ``cols`` of one 512-wide row: _prep_shared's per-element
    operations (each column pairs with column ^ 256; zero-frequency columns keep their scaled value)."""
    partner = cols ^ 256
    low = cols < 256
    own = _scaled(tl.load(src + cols).to(tl.float32) * inv, tl.load(W + cols), ROUND)
    other = _scaled(tl.load(src + partner).to(tl.float32) * inv, tl.load(W + partner), ROUND)
    a = tl.where(low, own, other)
    b = tl.where(low, other, own)
    angle = pos.to(tl.float32) * tl.load(FREQ + (cols & 255))
    c, s = tl.cos(angle), tl.sin(angle)
    return tl.where(low, a * c - b * s, a * s + b * c).to(tl.bfloat16)


@triton.jit
def _prep(QR, KR, QW, KW, FREQ, POS, QO, CODES, SCALES, CENTROIDS, THRESHOLDS,
          H: tl.constexpr, HK: tl.constexpr, EPS: tl.constexpr, BITS: tl.constexpr, CODEC: tl.constexpr,
          ROUND: tl.constexpr):
    """Programs j < H fold query heads into QO; the next HK encode the row's five key groups at its position."""
    row = tl.program_id(0)
    j = tl.program_id(1)
    pos = tl.load(POS) + row
    d = tl.arange(0, 256)
    if j < H:
        src = QR + (row * H + j) * 512
    else:
        src = KR + (row * HK + j - H) * 512
    x1 = tl.load(src + d).to(tl.float32)
    x2 = tl.load(src + 256 + d).to(tl.float32)
    inv = tl.rsqrt((tl.sum(x1 * x1, 0) + tl.sum(x2 * x2, 0)) / 512 + EPS)
    c = tl.arange(0, GROUP)[None, :]
    # Branch-local tiles carry distinct names: Triton types a name assigned in both branches once.
    if j < H:
        part = tl.arange(0, 4)[:, None]
        qcols = _natural(part, c)
        q = _roped(src, qcols, inv, QW, FREQ, pos, ROUND).to(tl.float32)
        # BF16 times BF16 is exact in FP32; the rotation's FP32 result is rounded once.
        q = tl.where(part == 0, q, q * tl.load(KW + qcols).to(tl.float32))
        q = rqk.rotate(q, 4, GROUP, CODEC)
        tl.store(QO + (row * H + j) * 512 + part * GROUP + c, q.to(tl.bfloat16))
    else:
        # Eight rows (power-of-two tiles): V parts 0..3, K_R, three zero rows that are never stored.
        g = tl.arange(0, 8)[:, None]
        cols = _natural(tl.where(g < 4, g, 0), c)
        v = (tl.load(src + cols).to(tl.float32) * inv).to(tl.bfloat16).to(tl.float32)
        k = _roped(src, cols, inv, KW, FREQ, pos, ROUND).to(tl.float32)
        x = tl.where(g < 4, v, tl.where(g == 4, k, 0.0))
        if BITS == 8:
            WB: tl.constexpr = GROUP
            code, scale = rqk.quant_groups_8(x, 8, CODEC, CENTROIDS, THRESHOLDS)
        else:
            tl.static_assert(BITS == 4)
            WB: tl.constexpr = GROUP // 2
            code, scale = rqk.quant_groups_4(x, 8, CODEC)
        ok = tl.abs(x) <= _BOUND        # False for NaN and infinities
        scale = tl.where(tl.sum((~ok).to(tl.int32), 1) != 0, float("nan"), scale)
        slot = pos * HK + j - H
        tl.store(CODES + slot * (_GROUPS * WB) + g * WB + tl.arange(0, WB)[None, :], code, mask=g < _GROUPS)
        gi = tl.arange(0, 8)
        tl.store(SCALES + slot * _GROUPS + gi, scale, mask=gi < _GROUPS)


@triton.jit
def _tile(CODES, SCALES, CENTROIDS, PK, key, held, hk, g: tl.constexpr, HK: tl.constexpr, BK: tl.constexpr,
          BITS: tl.constexpr, PREPARED: tl.constexpr):
    """Group g of keys ``key`` as stored-basis BF16 [BK, 128]: decoded codes, or the prepared scratch rows that hold
    the same decoded bits. Rows outside ``held`` load no payload.

    Both sources must reach tl.dot through an eight-bit producer. Triton sizes a dot operand's register layout (MMA
    kWidth) from the narrowest element type behind it: 4 from the codes' bytes, 2 from a BF16 load. The kWidth fixes
    which K elements one MMA instruction sums together: a BF16 load of the same decoded bits compiled to kWidth 2
    (Triton 3.9 TTGIR, sm_121) and failed the prepared == codes-direct identity on GB10. The scratch rows are therefore
    read as little-endian byte pairs and bitcast, which compiles every variant to kWidth 4.
    """
    c = tl.arange(0, GROUP)
    slot = key * HK + hk
    if PREPARED:
        pairs = tl.load(PK.to(tl.pointer_type(tl.uint8)) + slot[:, None] * (2 * _PREPARED) + 2 * g * GROUP
                        + tl.arange(0, 2 * GROUP)[None, :], mask=held[:, None], other=0)
        low, high = tl.split(tl.reshape(pairs, (BK, GROUP, 2)))
        return (low.to(tl.uint16) | (high.to(tl.uint16) << 8)).to(tl.bfloat16, bitcast=True)
    scale = tl.load(SCALES + slot * _GROUPS + g, mask=held, other=0.0)
    if BITS == 8:
        code = tl.load(CODES + slot[:, None] * (_GROUPS * GROUP) + g * GROUP + c[None, :],
                       mask=held[:, None], other=0)
        return rqk.dequant_quarter_8(code, scale, CENTROIDS)
    else:
        b = tl.arange(0, GROUP // 2)
        code = tl.load(CODES + slot[:, None] * (_GROUPS * GROUP // 2) + g * (GROUP // 2) + b[None, :],
                       mask=held[:, None], other=0)
        return rqk.dequant_group_4(code, scale, BK, GROUP)


@triton.jit
def _chunk(q0, q1, q2, q3, CODES, SCALES, CENTROIDS, PK, chunk, hk, pos, ok, hi,
           HK: tl.constexpr, CH: tl.constexpr, BK: tl.constexpr, BITS: tl.constexpr, PREPARED: tl.constexpr):
    """One chunk's online softmax (attention._global_chunk's), each group decoded where it is consumed."""
    m = tl.full((16,), -float("inf"), tl.float32)
    l = tl.zeros((16,), tl.float32)
    o0 = tl.zeros((16, GROUP), tl.float32)
    o1 = tl.zeros((16, GROUP), tl.float32)
    o2 = tl.zeros((16, GROUP), tl.float32)
    o3 = tl.zeros((16, GROUP), tl.float32)
    begin = chunk * CH
    for at in range(begin, tl.minimum(begin + CH, hi), BK):
        key = at + tl.arange(0, BK)
        held = key < hi
        scores = tl.dot(q0, tl.trans(_tile(CODES, SCALES, CENTROIDS, PK, key, held, hk, 4, HK, BK, BITS, PREPARED)))
        scores = tl.dot(q1, tl.trans(_tile(CODES, SCALES, CENTROIDS, PK, key, held, hk, 1, HK, BK, BITS, PREPARED)),
                        scores)
        scores = tl.dot(q2, tl.trans(_tile(CODES, SCALES, CENTROIDS, PK, key, held, hk, 2, HK, BK, BITS, PREPARED)),
                        scores)
        scores = tl.dot(q3, tl.trans(_tile(CODES, SCALES, CENTROIDS, PK, key, held, hk, 3, HK, BK, BITS, PREPARED)),
                        scores)
        valid = (key[None, :] <= pos[:, None]) & ok[:, None]
        scores = tl.where(valid, scores, -float("inf"))
        tile_max = tl.max(scores, 1)
        active = tile_max != -float("inf")
        next_m = tl.where(active, tl.maximum(m, tile_max), m)
        alpha = tl.where(active, tl.where(m == -float("inf"), 0.0, tl.exp(m - next_m)), 1.0)
        prob = tl.where(valid & active[:, None], tl.exp(scores - next_m[:, None]), 0.0)
        p16 = prob.to(tl.bfloat16)
        o0 = o0 * alpha[:, None] + tl.dot(p16, _tile(CODES, SCALES, CENTROIDS, PK, key, held, hk, 0, HK, BK, BITS,
                                                     PREPARED))
        o1 = o1 * alpha[:, None] + tl.dot(p16, _tile(CODES, SCALES, CENTROIDS, PK, key, held, hk, 1, HK, BK, BITS,
                                                     PREPARED))
        o2 = o2 * alpha[:, None] + tl.dot(p16, _tile(CODES, SCALES, CENTROIDS, PK, key, held, hk, 2, HK, BK, BITS,
                                                     PREPARED))
        o3 = o3 * alpha[:, None] + tl.dot(p16, _tile(CODES, SCALES, CENTROIDS, PK, key, held, hk, 3, HK, BK, BITS,
                                                     PREPARED))
        l = l * alpha + tl.sum(prob, 1)
        m = next_m
    return m, l, o0, o1, o2, o3


@triton.jit
def _emit(OUT, r, head, ok, o, l, g: tl.constexpr, H: tl.constexpr, M: tl.constexpr, CODEC: tl.constexpr):
    """Normalize one rotated output group, inverse-rotate it and store its natural columns."""
    c = tl.arange(0, GROUP)
    out = rqk.rotate(o / l[:, None], M, GROUP, CODEC, INVERSE=True)
    tl.store(OUT + (r[:, None] * H + head[:, None]) * 512 + _natural(g, c)[None, :], out.to(tl.bfloat16),
             mask=ok[:, None])


@triton.jit
def _global(Q, CODES, SCALES, CENTROIDS, PK, POS, PO, PM, PL, OUT, R, SPLITS,
            H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr, CH: tl.constexpr, BK: tl.constexpr,
            SEQUENTIAL: tl.constexpr, BITS: tl.constexpr, CODEC: tl.constexpr, PREPARED: tl.constexpr):
    """attention._global's launch geometry over folded queries: parallel chunk partials (rotated basis) or one
    program folding every chunk in order and writing the natural-basis output."""
    t, hk = tl.program_id(0), tl.program_id(1)
    r, ok, head, pos, _, _, _, _, _, hi = _queries(t, hk, R, POS, POS, POS, G, 0, False)
    c = tl.arange(0, GROUP)
    qrow = Q + (r[:, None] * H + head[:, None]) * 512 + c[None, :]
    q0 = tl.load(qrow, mask=ok[:, None], other=0.0)
    q1 = tl.load(qrow + GROUP, mask=ok[:, None], other=0.0)
    q2 = tl.load(qrow + 2 * GROUP, mask=ok[:, None], other=0.0)
    q3 = tl.load(qrow + 3 * GROUP, mask=ok[:, None], other=0.0)
    if SEQUENTIAL:
        m = tl.full((16,), -float("inf"), tl.float32)
        l = tl.zeros((16,), tl.float32)
        o0 = tl.zeros((16, GROUP), tl.float32)
        o1 = tl.zeros((16, GROUP), tl.float32)
        o2 = tl.zeros((16, GROUP), tl.float32)
        o3 = tl.zeros((16, GROUP), tl.float32)
        for chunk in range((hi + CH - 1) // CH):
            cm, cl, p0, p1, p2, p3 = _chunk(q0, q1, q2, q3, CODES, SCALES, CENTROIDS, PK, chunk, hk, pos, ok, hi,
                                            HK, CH, BK, BITS, PREPARED)
            m2, l2, o0 = _fold_step(m, l, o0, cm, cl, p0)
            o1 = _fold_step(m, l, o1, cm, cl, p1)[2]
            o2 = _fold_step(m, l, o2, cm, cl, p2)[2]
            o3 = _fold_step(m, l, o3, cm, cl, p3)[2]
            m, l = m2, l2
        _emit(OUT, r, head, ok, o0, l, 0, H, 16, CODEC)
        _emit(OUT, r, head, ok, o1, l, 1, H, 16, CODEC)
        _emit(OUT, r, head, ok, o2, l, 2, H, 16, CODEC)
        _emit(OUT, r, head, ok, o3, l, 3, H, 16, CODEC)
    else:
        chunk = tl.program_id(2)
        if chunk * CH < hi:
            m, l, o0, o1, o2, o3 = _chunk(q0, q1, q2, q3, CODES, SCALES, CENTROIDS, PK, chunk, hk, pos, ok, hi,
                                          HK, CH, BK, BITS, PREPARED)
            base = (r * H + head) * SPLITS + chunk
            prow = PO + base[:, None] * 512 + c[None, :]
            tl.store(prow, o0, mask=ok[:, None])
            tl.store(prow + GROUP, o1, mask=ok[:, None])
            tl.store(prow + 2 * GROUP, o2, mask=ok[:, None])
            tl.store(prow + 3 * GROUP, o3, mask=ok[:, None])
            tl.store(PM + base, m, mask=ok)
            tl.store(PL + base, l, mask=ok)


@triton.jit
def _merge(PO, PM, PL, OUT, POS, SPLITS, H: tl.constexpr, CH: tl.constexpr, CODEC: tl.constexpr):
    """Program (row, head, group) folds its row's chunk partials in ascending order (attention._merge), then
    emits the group as the sequential program does."""
    r, head, g = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    c = tl.arange(0, GROUP)
    count = (tl.load(POS) + r) // CH + 1
    m = tl.full((1,), -float("inf"), tl.float32)
    l = tl.zeros((1,), tl.float32)
    o = tl.zeros((1, GROUP), tl.float32)
    base = (r * H + head) * SPLITS
    for s in tl.range(0, count, num_stages=3):
        cm = tl.load(PM + base + s + tl.zeros((1,), tl.int32))
        cl = tl.load(PL + base + s + tl.zeros((1,), tl.int32))
        co = tl.load(PO + (base + s) * 512 + g * GROUP + c)[None, :]
        m, l, o = _fold_step(m, l, o, cm, cl, co)
    out = rqk.rotate(o / l[:, None], 1, GROUP, CODEC, INVERSE=True)
    tl.store(OUT + (r * H + head) * 512 + _natural(g, c)[None, :], out.to(tl.bfloat16))


@triton.jit(do_not_specialize=["LENGTH"])
def _prepare(CODES, SCALES, CENTROIDS, PK, LENGTH, HK: tl.constexpr, BK: tl.constexpr, BITS: tl.constexpr):
    """Decode keys [0, LENGTH) of one layer into the prepared scratch: ``_tile``'s bits for every group."""
    key = tl.program_id(0) * BK + tl.arange(0, BK)
    hk = tl.program_id(1)
    held = key < LENGTH
    c = tl.arange(0, GROUP)
    dst = PK + (key * HK + hk)[:, None] * _PREPARED + c[None, :]
    for g in tl.static_range(_GROUPS):
        tile = _tile(CODES, SCALES, CENTROIDS, PK, key, held, hk, g, HK, BK, BITS, False)
        tl.store(dst + g * GROUP, tile, mask=held[:, None])


class Rotor:
    """Immutable codec selection and device tables of one RotorQuant full-attention format.

    Target-owned: captured graphs read the eight-bit tables (FP32 ``CENTROIDS_8`` and ``LIFTING_8``, the codec's
    exact constants), so the owner outlives every graph. Four-bit formats select centroids at compile time.
    """

    def __init__(self, kv_format: str, device) -> None:
        fmt = full_format(kv_format)
        if fmt is None:
            raise ValueError("BF16 full attention has no RotorQuant codec")
        self.bits, self.codec = fmt.bits, fmt.codec
        self.centroids = self.thresholds = None
        if fmt.bits == 8:
            self.centroids = torch.tensor(CENTROIDS_8, dtype=torch.float32, device=device)
            self.thresholds = torch.tensor(LIFTING_8, dtype=torch.float32, device=device)


def check_geometry(config) -> None:
    """Admit the head geometry and int32 offsets of these kernels before any cache allocation."""
    if config.global_head_dim != GLOBAL_DIM or round(config.global_head_dim * config.global_rotary_fraction) \
            != 2 * ROTATED:
        raise ValueError("Gemma4 RotorQuant full attention implements 512-wide heads with 128 rotated columns")
    if config.max_position * config.global_kv_heads * ROTOR_PREPARED >= 2**31:
        raise ValueError("Gemma4 RotorQuant cache offsets exceed int32 at the checkpoint's position limit")


def prep(q_raw, k_raw, q_norm, k_norm, inverse, pos, codes, scales, rotor: Rotor, *, eps: float,
         round_normalized: bool):
    """Folded queries [R, H, 512]; the forward's key groups encoded at their positions before attention reads them.

    ``round_normalized`` selects MLX's normalized rounding (attention._scaled), so the sources stay the BF16 path's
    operands under either numerical policy.
    """
    rows = q_raw.shape[0]
    _, hk, _ = codes.shape
    h = q_raw.shape[1] // GLOBAL_DIM
    out = torch.empty((rows, h, GLOBAL_DIM), dtype=torch.bfloat16, device=q_raw.device)
    _prep[(rows, h + hk)](q_raw, k_raw, q_norm, k_norm, inverse, pos, out, codes, scales, rotor.centroids,
                          rotor.thresholds, H=h, HK=hk, EPS=eps, BITS=rotor.bits, CODEC=rotor.codec,
                          ROUND=round_normalized, num_warps=4, enable_fp_fusion=False)
    return out


def full(q, codes, scales, pos, rotor: Rotor, *, chunks: int, sequential: bool | None = None, prepared=None):
    """Causal full attention of folded queries over coded rows (attention.full's launch contract)."""
    rows, h, d = q.shape
    _, hk, _ = codes.shape
    g = h // hk
    tiles = -(-rows * g // QUERY_TILE)
    if sequential is None:
        sequential = rows >= SEQUENTIAL_ROWS
    out = torch.empty_like(q)
    common = dict(H=h, HK=hk, G=g, CH=GLOBAL_CHUNK, BK=GLOBAL_TILE, BITS=rotor.bits, CODEC=rotor.codec,
                  PREPARED=prepared is not None, **LAUNCH)
    pk = codes if prepared is None else prepared
    if sequential:
        _global[(tiles, hk, 1)](q, codes, scales, rotor.centroids, pk, pos, out, out, out, out, rows, 1,
                                SEQUENTIAL=True, **common)
        return out
    po = torch.empty((rows, h, chunks, d), dtype=torch.float32, device=q.device)
    pm = torch.empty((rows, h, chunks), dtype=torch.float32, device=q.device)
    pl = torch.empty_like(pm)
    _global[(tiles, hk, chunks)](q, codes, scales, rotor.centroids, pk, pos, po, pm, pl, out, rows, chunks,
                                 SEQUENTIAL=False, **common)
    _merge[(rows, h, 4)](po, pm, pl, out, pos, chunks, H=h, CH=GLOBAL_CHUNK, CODEC=rotor.codec, num_warps=1,
                         enable_fp_fusion=False)
    return out


def full_prepared(q, codes, scales, pos, rotor: Rotor, *, chunks: int, length: int, scratch):
    """Prompt forwards: decode this layer's prefix [0, length) once into the target-owned BF16 scratch, then attend
    over it on the same stream. No view of the scratch survives the call or enters a snapshot."""
    if (type(length) is not int or not 0 < length <= codes.shape[0]
            or scratch.shape != (codes.shape[0], codes.shape[1], ROTOR_PREPARED) or scratch.dtype != torch.bfloat16
            or scratch.device != codes.device or not scratch.is_contiguous()):
        raise ValueError("prepared RotorQuant attention needs fixed BF16 device scratch and a valid written prefix")
    hk = codes.shape[1]
    _prepare[(-(-length // GLOBAL_TILE), hk)](codes, scales, rotor.centroids, scratch, length, HK=hk,
                                              BK=GLOBAL_TILE, BITS=rotor.bits, **LAUNCH)
    return full(q, codes, scales, pos, rotor, chunks=chunks, prepared=scratch)
