"""Exact one-launch glue for the DSpark head's FP32 torch arithmetic (``dspark_stage0`` and ``dspark_head``).

Each kernel replaces a chain of ATen elementwise launches with the same FP32 operations in the same order and the
same FP16 cuts, so its outputs are bit-identical to the torch expressions it replaces (``dspark_stage0`` names them;
tests/cuda/deepseek_v41/test_dspark_glue.py keeps those expressions as its oracle). Rules, compiled SM70 Triton 3.2,
every launch with ``enable_fp_fusion=False``:

- add/sub/mul lower to add.rn/sub.rn/mul.rn.f32 (no contraction, no FTZ), as ATen's FP32 elementwise kernels.
- Division is inline ``div.rn.f32``, the instruction nvcc emits for ATen's float ``a / b`` (``tl.div_rn`` lowers to
  div.rn.ftz.f32 and ``/`` to div.full.f32). rsqrt is inline ``rsqrt.approx.f32``, what nvcc emits for ATen's
  ``::rsqrt(float)`` without -ftz (``tl.rsqrt`` is the .ftz form).
- FP32 -> FP16 is cvt.rn.f16.f32 (ATen ``__float2half_rn``); E4M3FN is c10's ``fp8e4m3fn_from_fp32_value``
  restated (round to nearest even) for the clamped values; frexp/ldexp are exponent-field arithmetic (nvcc's frexpf:
  exponent 0 for inf/NaN).
- max is order-free and exact; NaN is propagated explicitly as ATen's amax/maximum/clamp do (``tl.max`` drops NaN).
- exp, sin, cos, sigmoid, softmax and every sum/mean stay ATen launches (Triton's libdevice runs with the nvvm-reflect
  FTZ flag, and ATen's reduction order is not restated), except the 4x4 mHC sums of ``mix_finish``, which restate the
  pinned ATen order and run only on the pinned stack (``dspark_head._use_stage0_exact_loop``), and the attention.
- ``_stage_attention`` (the attention's two batched GEMMs, masked sink softmax and FP16 probability cut in one launch)
  is the one kernel here that is not bit-identical: same operations and cuts, its own FP32 accumulations (see its
  docstring and dspark_stage0).

Under TRITON_INTERPRET (CPU tests) division and rsqrt are NumPy's IEEE divide and 1/sqrt (ATen CPU's rsqrt); inline
PTX is unavailable there.
"""

import torch

from .kernels.shared_protocol import _fail_if
from .kernels.triton_utils import INTERPRET, jit, tl, tldevice, triton

DIM: tl.constexpr = 512     # head / latent width
ROPE: tl.constexpr = 64     # rotated tail of each 512 row (32 interleaved pairs)

if INTERPRET:

    @jit
    def _div(a, b):
        return tl.div_rn(a, b)

    @jit
    def _rsqrt(x):
        return tl.div_rn(1.0, tl.sqrt_rn(x))

    @jit
    def _add_rn(a, b):
        return a + b

else:

    @jit
    def _div(a, b):
        return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=f,f,f", [a, b],
                                        dtype=tl.float32, is_pure=True, pack=1)

    @jit
    def _rsqrt(x):
        return tl.inline_asm_elementwise("rsqrt.approx.f32 $0, $1;", "=f,f", [x],
                                        dtype=tl.float32, is_pure=True, pack=1)

    @jit
    def _add_rn(a, b):
        return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b],
                                        dtype=tl.float32, is_pure=True, pack=1)


# ---------------------------------------------------------------------------------------------- shared pieces
@jit
def _isnan(x):
    return x != x  # noqa: PLR0124 -- the NaN test without libdevice (absent under the interpreter)


@jit
def _row():
    """A 512 row as [4 blocks, 128] (QDQ blocks), its pair partners and the rotated tail's pair index."""
    d = tl.arange(0, 4)[:, None] * 128 + tl.arange(0, 128)[None, :]
    return d, d ^ 1, (d - (DIM - ROPE)) // 2, d >= DIM - ROPE


@jit
def _rotate(x, partner, pair, rotated, d, cos, sin, position, INVERSE: tl.constexpr):
    """dspark_stage0._rope on a FP16 row x (partner: each value's pair mate): FP32 rotation, FP16 result."""
    c = tl.load(cos + position * 32 + pair, rotated, 0.0)
    s = tl.load(sin + position * 32 + pair, rotated, 0.0)
    if INVERSE:
        s = s * -1.0                                   # torch's -sin: an exact sign flip (Triton's -x is 0 - x)
    even = (d & 1) == 0
    a = tl.where(even, x, partner).to(tl.float32)
    b = tl.where(even, partner, x).to(tl.float32)
    turned = tl.where(even, a * c - b * s, a * s + b * c).to(tl.float16)
    return tl.where(rotated, turned, x)


@jit
def _e4m3(c):
    """FP32 -> E4M3FN -> FP32 of clamped values (|c| <= 448) or NaN: c10's round-to-nearest-even encoder."""
    bits = c.to(tl.int32, bitcast=True)
    mag = bits & 0x7FFFFFFF
    normal = ((mag + 0x7FFFF + ((mag >> 20) & 1)) & -1048576).to(tl.float32, bitcast=True)   # keep 3 mantissa bits
    sub = (mag.to(tl.float32, bitcast=True) + 16384.0) - 16384.0                            # 2^-9 steps below 2^-6
    value = tl.where(mag < (121 << 23), sub, normal)
    value = tl.where(bits < 0, value * -1.0, value)
    return tl.where(_isnan(c), c, value)


@jit
def _qdq(x):
    """dspark_stage0._qdq of FP16 [blocks, 128]: FP32 block amax, power-of-two scale, E4M3FN codes, FP16 result."""
    v = x.to(tl.float32)
    a = tl.abs(v)
    amax = tl.max(a, 1)
    amax = tl.where(tl.max(_isnan(a).to(tl.int32), 1) > 0, float("nan"), amax)
    amax = tl.where(amax < 1e-4, 1e-4, amax)
    # frexp(amax / 448) -> 2^(e - 1) for a mantissa of exactly 0.5, else 2^e: the least power of two >= the
    # quotient. ATen CUDA divides by a Python scalar as a multiply by its FP32 reciprocal; for every reachable
    # amax (FP16 magnitudes >= 1e-4 and FP32 1e-4) both quotients give the same power of two (exhaustive check).
    f = _div(amax, tl.full(amax.shape, 448.0, tl.float32)).to(tl.int32, bitcast=True)
    biased = (f >> 23) & 255
    k = biased - 127 + ((f & 0x7FFFFF) != 0).to(tl.int32)
    k = tl.where(biased == 255, 0, k)                     # nvcc frexpf: exponent 0 for inf and NaN
    scale = ((k + 127) << 23).to(tl.float32, bitcast=True)[:, None]
    c = _div(v, tl.broadcast_to(scale, v.shape))
    c = tl.where(c > 448.0, 448.0, tl.where(c < -448.0, -448.0, c))
    return (_e4m3(c) * scale).to(tl.float16)


# ---------------------------------------------------------------------------------------------- attention
@jit
def _squares(yq, ykv, positions, freqs, squares_q, squares_kv, angles, QH: tl.constexpr, QBLOCK: tl.constexpr):
    """Per (request, row) t: f32(f16(y))^2 of both projections (the RMS means' inputs) and the RoPE angles."""
    t = tl.program_id(0)
    role = tl.program_id(1)
    # (Triton requires a name assigned in several branches to keep one type: each branch has its own names.)
    if role == 0:
        q_at = tl.arange(0, QBLOCK)
        q = tl.load(yq + t * QH + q_at, q_at < QH, 0.0).to(tl.float16).to(tl.float32)
        tl.store(squares_q + t * QH + q_at, q * q, q_at < QH)
    elif role == 1:
        kv_at = tl.arange(0, DIM)
        kv = tl.load(ykv + t * DIM + kv_at).to(tl.float16).to(tl.float32)
        tl.store(squares_kv + t * DIM + kv_at, kv * kv)
    else:
        pair = tl.arange(0, 32)
        tl.store(angles + t * 32 + pair, tl.load(positions + t).to(tl.float32) * tl.load(freqs + pair))


@jit
def _rms_scale(x, mean, weight, out, H: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
               ROUND_IN: tl.constexpr, ROUND_OUT: tl.constexpr):
    """out = (v * rsqrt(mean + EPS)) * weight per row; v = x (FP32) or f32(f16(x)); ROUND_OUT stores f32(f16(.))."""
    row = tl.program_id(0)
    at = tl.arange(0, BLOCK)
    inside = at < H
    v = tl.load(x + row * H + at, inside, 0.0).to(tl.float32)
    if ROUND_IN:
        v = v.to(tl.float16).to(tl.float32)
    y = (v * _rsqrt(tl.load(mean + row) + EPS)) * tl.load(weight + at, inside, 0.0)
    if ROUND_OUT:
        y = y.to(tl.float16).to(tl.float32)
    tl.store(out + row * H + at, y.to(out.dtype.element_ty), inside)


@jit
def _queries_keys(z, ykv, mean_kv, kv_norm, cos, sin, ring, slots, anchor, start, queries, keys, ring_slot_stride,
                  N: tl.constexpr, HEADS: tl.constexpr, WINDOW: tl.constexpr, RING: tl.constexpr,
                  EPS: tl.constexpr):
    """Program (b, j): j < WINDOW gathers window row j (zero unless live), j < WINDOW + N is query KV row
    j - WINDOW (RMS, RoPE, QDQ), the rest are the query heads (RoPE). Keys [B, WINDOW + N, 512] and queries
    [B, N * HEADS, 512] are FP16 (each value is an FP16 result): the operands of ``_stage_attention``."""
    b = tl.program_id(0)
    j = tl.program_id(1)
    d, partner, pair, rotated = _row()
    if j < WINDOW:
        slot = tl.load(slots + b)
        at = tl.load(anchor + b) - WINDOW + j
        live = at >= tl.load(start + slot)
        source = ring + slot * ring_slot_stride + (at & (RING - 1)) * DIM    # at % RING (floor), RING = 2^k
        window = tl.load(source + d, live & (d >= 0), 0.0)
        tl.store(keys + (b * (WINDOW + N) + j) * DIM + d, window)
    elif j < WINDOW + N:
        t = b * N + j - WINDOW
        r = _rsqrt(tl.load(mean_kv + t) + EPS)
        kv = ((tl.load(ykv + t * DIM + d).to(tl.float16).to(tl.float32) * r) * tl.load(kv_norm + d)).to(tl.float16)
        kv_mate = ((tl.load(ykv + t * DIM + partner).to(tl.float16).to(tl.float32) * r)
                   * tl.load(kv_norm + partner)).to(tl.float16)
        key = _qdq(_rotate(kv, kv_mate, pair, rotated, d, cos, sin, t, False))
        tl.store(keys + (b * (WINDOW + N) + j) * DIM + d, key)
    else:
        h = j - WINDOW - N
        row = b * N * HEADS + h
        q = tl.load(z + row * DIM + d).to(tl.float16)
        q_mate = tl.load(z + row * DIM + partner).to(tl.float16)
        query = _rotate(q, q_mate, pair, rotated, d, cos, sin, b * N + h // HEADS, False)
        tl.store(queries + row * DIM + d, query)


@jit
def _stage_attention(queries, keys, sink, slots, anchor, start, scratch, cut, out, N: tl.constexpr,
                     HEADS: tl.constexpr, WINDOW: tl.constexpr, SCALE: tl.constexpr, RB: tl.constexpr,
                     BK: tl.constexpr, WIDE: tl.constexpr, QUARTERS: tl.constexpr,
                     SPLIT: tl.constexpr):
    """Program (b, block): query rows [block * RB, block * RB + RB) of request b (row = position * HEADS + head)
    over its WINDOW + N keys (K = V, no causal mask inside the block), in the FP32 torch expression's operations:
    s = (q.k) * SCALE, -inf off the live window, m = maximum(amax(s), sink) (NaN first), e = exp(s - m),
    p = f32(f16(e / (sum(e) + exp(sink - m)))), o = f16(p.k). The products of the FP16 operands are exact in the
    FP16 tensor-core dots' FP32 accumulation; only the FP32 accumulations (q.k and p.k in the tensor cores' own
    order and rounding, sum(e) in its tree order) differ from the cuBLAS / ATen reductions. exp is libdevice expf
    (ATen's expf; nvvm-reflect FTZ only flushes subnormal results, which the FP16 probability cut flushes as well).

    Triton 3.2 / SM70 (MMAv1): K^T is loaded transposed (a tl.trans'd B operand gives wrong dot results, checked
    against FP32 products on a V100 for the split-key decode attention, afa7622f), and dot results pass through
    this program's FP32 scratch tile before they are reduced (an MMAv1 dot result cannot be reduced, see
    kernels/triton_utils); the FP16 probabilities pass through ``cut`` to be read back per key block."""
    b = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    part = tl.program_id(2)          # output columns [part * QUARTERS * 128, ...): the scores are recomputed per part
    ROWS: tl.constexpr = N * HEADS
    COLS: tl.constexpr = WINDOW + N
    BLOCKS: tl.constexpr = (COLS + BK - 1) // BK
    r = block * RB + tl.arange(0, RB)
    real = r < ROWS
    c = tl.arange(0, 128)
    qr = queries + (b * ROWS + r)[:, None] * DIM + c[None, :]
    q0 = tl.load(qr, real[:, None], 0.0)
    q1 = tl.load(qr + 128, real[:, None], 0.0)
    q2 = tl.load(qr + 256, real[:, None], 0.0)
    q3 = tl.load(qr + 384, real[:, None], 0.0)
    program = (b * tl.num_programs(1) + block) * tl.num_programs(2) + part
    tile = scratch + program * RB * WIDE
    i = tl.arange(0, RB)
    for kb in tl.static_range(BLOCKS):
        j = kb * BK + tl.arange(0, BK)
        kt = keys + (b * COLS + j)[None, :] * DIM + c[:, None]
        mask = (j < COLS)[None, :]
        if SPLIT:   # one tensor-core accumulation chain per 128 columns, the four sums added in order (add.rn)
            s = tl.dot(q0, tl.load(kt, mask, 0.0))
            s = s + tl.dot(q1, tl.load(kt + 128, mask, 0.0))
            s = s + tl.dot(q2, tl.load(kt + 256, mask, 0.0))
            s = s + tl.dot(q3, tl.load(kt + 384, mask, 0.0))
        else:
            s = tl.dot(q0, tl.load(kt, mask, 0.0))
            s = tl.dot(q1, tl.load(kt + 128, mask, 0.0), s)
            s = tl.dot(q2, tl.load(kt + 256, mask, 0.0), s)
            s = tl.dot(q3, tl.load(kt + 384, mask, 0.0), s)
        tl.store(tile + i[:, None] * WIDE + j[None, :], s)
    tl.debug_barrier()
    j = tl.arange(0, WIDE)
    inside = j < COLS
    s = tl.load(tile + i[:, None] * WIDE + j[None, :], inside[None, :], 0.0) * SCALE
    slot = tl.load(slots + b)
    live = (tl.load(anchor + b) - WINDOW + j) >= tl.load(start + slot)
    s = tl.where(((j >= WINDOW) | live)[None, :], s, float("-inf"))
    s = tl.where(inside[None, :], s, float("-inf"))
    m = tl.max(s, 1)
    m = tl.where(tl.max(_isnan(s).to(tl.int32), 1) > 0, float("nan"), m)
    k = tl.load(sink + r % HEADS)
    m = tl.where(_isnan(m), m, tl.where(_isnan(k), k, tl.where(m > k, m, k)))   # torch.maximum (NaN first)
    e = tldevice.exp(s - m[:, None])
    denominator = tl.sum(e, 1) + tldevice.exp(k - m)
    p = _div(e, tl.broadcast_to(denominator[:, None], e.shape)).to(tl.float16)
    probabilities = cut + program * RB * WIDE + i[:, None] * WIDE
    tl.store(probabilities + j[None, :], p)
    tl.debug_barrier()
    for qi in tl.static_range(QUARTERS):
        col = (part * QUARTERS + qi) * 128 + c
        o = tl.zeros([RB, 128], tl.float32)
        for kb in tl.static_range(BLOCKS):
            j = kb * BK + tl.arange(0, BK)
            pk = tl.load(probabilities + j[None, :])
            rows = keys + (b * COLS + j)[:, None] * DIM + col[None, :]
            if SPLIT:
                o = o + tl.dot(pk, tl.load(rows, (j < COLS)[:, None], 0.0))
            else:
                o = tl.dot(pk, tl.load(rows, (j < COLS)[:, None], 0.0), o)
        tl.store(out + (b * ROWS + r)[:, None] * DIM + col[None, :], o.to(tl.float16), real[:, None])


@jit
def _attention_values(o, cos, sin, out, HEADS: tl.constexpr):
    """Row r of the attention output (FP16, or FP32): f16, inverse RoPE, QDQ, FP16 (the wo_a GEMM operand)."""
    r = tl.program_id(0)
    d, partner, pair, rotated = _row()
    x = tl.load(o + r * DIM + d).to(tl.float16)
    xp = tl.load(o + r * DIM + partner).to(tl.float16)
    v = _qdq(_rotate(x, xp, pair, rotated, d, cos, sin, r // HEADS, True))
    tl.store(out + r * DIM + d, v)


# ---------------------------------------------------------------------------------------------- mHC, MoE
@jit
def _mix_logits(projection, mean, scale, base, pre_post, comb, EPS: tl.constexpr):
    """mixed = projection * rsqrt(mean + EPS); logits = mixed * scale[part] + base: [8] pre/post, [16] comb."""
    t = tl.program_id(0)
    c = tl.arange(0, 32)
    inside = c < 24
    mixed = tl.load(projection + t * 24 + c, inside, 0.0) * _rsqrt(tl.load(mean + t) + EPS)
    part = tl.where(c < 4, 0, tl.where(c < 8, 1, 2))
    logits = mixed * tl.load(scale + part) + tl.load(base + c, inside, 0.0)
    tl.store(pre_post + t * 8 + c, logits, c < 8)
    tl.store(comb + t * 16 + c - 8, logits, inside & (c >= 8))


@jit
def _last_axis_four(values):
    even, odd = tl.split(tl.reshape(values, (4, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return a, b, c, d


@jit
def _column_normalize(value, eps):
    a, b, c, d = _last_axis_four(tl.trans(value))
    col = _add_rn(_add_rn(_add_rn(a, b), c), d)
    return _div(value, tl.broadcast_to(_add_rn(col, eps)[None, :], value.shape))


@jit
def _mix_finish(sigmoids, softmax, pre, post, comb, LOOP: tl.constexpr, EPSILON: tl.constexpr):
    """pre = sigmoid + eps, post = 2 * sigmoid, comb = Sinkhorn(softmax + eps): the first column normalization and
    LOOP (row, column) pairs. The pinned ATen kernel reduces contiguous rows with shuffle offsets 2 and 1, and
    strided columns with an ascending lane-local sum."""
    t = tl.program_id(0)
    i = tl.arange(0, 4)
    eps = tl.full((), EPSILON, tl.float32)
    tl.store(pre + t * 4 + i, tl.load(sigmoids + t * 8 + i) + eps)
    tl.store(post + t * 4 + i, tl.load(sigmoids + t * 8 + 4 + i) * 2.0)
    at = t * 16 + i[:, None] * 4 + i[None, :]
    value = _column_normalize(tl.load(softmax + at) + eps, eps)
    for _ in range(LOOP):
        a, b, c, d = _last_axis_four(value)
        row = _add_rn(_add_rn(a, c), _add_rn(b, d))
        value = _div(value, tl.broadcast_to(_add_rn(row, eps)[:, None], value.shape))
        value = _column_normalize(value, eps)
    tl.store(comb + at, value)


@jit
def _expand(mixed, post, x, out, H: tl.constexpr, BLOCK: tl.constexpr):
    """out[b, t, j] = mixed[b, t, j] + post[b, t, j] * f32(x[b, t]) over H; program (b * t, j, block)."""
    bt = tl.program_id(0)
    j = tl.program_id(1)
    at = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    inside = at < H
    row = (bt * 4 + j) * H
    value = tl.load(x + bt * H + at, inside, 0.0).to(tl.float32)
    tl.store(out + row + at, tl.load(mixed + row + at, inside, 0.0) + tl.load(post + bt * 4 + j) * value, inside)


@jit
def _local_routes(ids, used, out, first, count, n, K: tl.constexpr, BLOCK: tl.constexpr):
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = at < n
    local = tl.load(ids + at, inside, 0) - first
    mine = (local >= 0) & (local < count)
    if used is not None:
        mine &= tl.load(used + at // K, inside, 0) != 0
    tl.store(out + at, tl.where(mine, local, -1).to(tl.int32), inside)


# ---------------------------------------------------------------------------------------------- wrappers
def _launch(kernel, grid, *args, **kwargs):
    kernel[grid](*args, enable_fp_fusion=False, **kwargs)


def squares_and_angles(yq, ykv, positions, freqs):
    """yq FP32 [T, QH], ykv FP32 [T, 512], positions int64 [T] -> f32(f16(.))^2 of both, FP32 angles [T, 32]."""
    t, qh = yq.shape
    squares_q, squares_kv = torch.empty_like(yq), torch.empty_like(ykv)
    angles = torch.empty(t, 32, dtype=torch.float32, device=yq.device)
    _launch(_squares, (t, 3), yq, ykv, positions, freqs, squares_q, squares_kv, angles, QH=qh,
            QBLOCK=triton.next_power_of_2(qh), num_warps=4)
    return squares_q, squares_kv, angles


def rms_scale(x, mean, weight, out_dtype, eps, *, round_in=False, round_out=False):
    """Contiguous x [..., H] (FP32, or FP32 rounded to FP16 first with round_in), mean [..., 1] FP32."""
    h = x.shape[-1]
    out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
    block = triton.next_power_of_2(h)
    _launch(_rms_scale, (x.numel() // h,), x, mean, weight, out, H=h, BLOCK=block, EPS=eps, ROUND_IN=round_in,
            ROUND_OUT=round_out, num_warps=8 if block >= 4096 else 4)
    return out


def queries_and_keys(z, ykv, mean_kv, kv_norm, cos, sin, ring, slots, anchor_pos, window_start, *, window, eps):
    """FP16 queries [B, N * heads, 512] and keys [B, window + N, 512] (see _queries_keys)."""
    b, n, width = z.shape
    heads = width // DIM
    if ring.shape[1] & (ring.shape[1] - 1) or ring.stride(1) != DIM or ring.stride(2) != 1:
        raise ValueError("the DSpark window ring is [slots, power-of-two rows, 512] with contiguous rows")
    queries = torch.empty(b, n * heads, DIM, dtype=torch.float16, device=z.device)
    keys = torch.empty(b, window + n, DIM, dtype=torch.float16, device=z.device)
    _launch(_queries_keys, (b, window + n + n * heads), z, ykv, mean_kv, kv_norm, cos, sin, ring, slots, anchor_pos,
            window_start, queries, keys, ring.stride(0), N=n, HEADS=heads, WINDOW=window, RING=ring.shape[1],
            EPS=eps, num_warps=4)
    return queries, keys


# _stage_attention launch shape: 16-row blocks (the smallest tl.dot M; 40 rows -> 3 programs per request), 64-key
# blocks (133 keys -> 3), 4 warps.
_STAGE_RB = 16
_STAGE_BK = 64
_STAGE_QUARTERS = 4      # 128-column output quarters per program (4: one program per row block)
_STAGE_SPLIT = False     # per-128-column (q.k) / per-key-block (p.k) dot sums added in FP32


def stage_attention(queries, keys, sink, slots, anchor_pos, window_start, *, n, window, scale):
    """FP16 queries [B, N * heads, 512], keys [B, window + N, 512] -> FP16 attention output [B, N * heads, 512]
    (see _stage_attention; the window's live mask comes from slots / anchor_pos / window_start)."""
    b, rows_per, dim = queries.shape
    cols = keys.shape[1]
    if (queries.dtype != torch.float16 or keys.dtype != torch.float16 or dim != DIM or cols != window + n
            or keys.shape != (b, cols, DIM) or rows_per % n or sink.shape != (rows_per // n,)
            or not queries.is_contiguous() or not keys.is_contiguous()):
        raise ValueError("stage attention: FP16 contiguous queries [B, N * heads, 512] and keys [B, window + N, 512]")
    blocks = triton.cdiv(rows_per, _STAGE_RB)
    parts = 4 // _STAGE_QUARTERS
    wide = triton.next_power_of_2(triton.cdiv(cols, _STAGE_BK) * _STAGE_BK)
    scratch = torch.empty(b * blocks * parts * _STAGE_RB * wide, dtype=torch.float32, device=queries.device)
    cut = torch.empty(b * blocks * parts * _STAGE_RB * wide, dtype=torch.float16, device=queries.device)
    out = torch.empty_like(queries)
    _launch(_stage_attention, (b, blocks, parts), queries, keys, sink, slots, anchor_pos, window_start, scratch, cut, out,
            N=n, HEADS=rows_per // n, WINDOW=window, SCALE=scale, RB=_STAGE_RB, BK=_STAGE_BK, WIDE=wide,
            QUARTERS=_STAGE_QUARTERS, SPLIT=_STAGE_SPLIT, num_warps=4)
    return out


def attention_values(o, cos, sin, n):
    """o FP32 or FP16 [B, N * heads, 512] -> FP16 [B, N, heads * 512] (qdq(rope^-1(f16(o))))."""
    b, rows_per, _ = o.shape
    out = torch.empty(b, n, rows_per // n * DIM, dtype=torch.float16, device=o.device)
    _launch(_attention_values, (b * rows_per,), o, cos, sin, out, HEADS=rows_per // n, num_warps=4)
    return out


def mix_logits(projection, mean, scale, base, eps):
    """projection FP32 [..., 24], mean [..., 1] -> pre/post logits [..., 8] and comb logits [..., 16]."""
    lead = projection.shape[:-1]
    pre_post = torch.empty(*lead, 8, dtype=torch.float32, device=projection.device)
    comb = torch.empty(*lead, 16, dtype=torch.float32, device=projection.device)
    _launch(_mix_logits, (projection.numel() // 24,), projection, mean, scale, base, pre_post, comb, EPS=eps,
            num_warps=1)
    return pre_post, comb


def mix_finish(sigmoids, softmax, *, eps, iters):
    """sigmoids [..., 8], softmax [..., 4, 4] -> pre [..., 4], post [..., 4], comb [..., 4, 4]."""
    lead = sigmoids.shape[:-1]
    pre = torch.empty(*lead, 4, dtype=torch.float32, device=sigmoids.device)
    post = torch.empty_like(pre)
    comb = torch.empty_like(softmax)
    _launch(_mix_finish, (softmax.numel() // 16,), sigmoids, softmax, pre, post, comb, LOOP=iters - 1,
            EPSILON=eps, num_warps=1)
    return pre, post, comb


def expand(mixed, post, x):
    """mixed FP32 [B, T, 4, H] + post [B, T, 4] (broadcast over H) * f32(x [B, T, H]), all contiguous."""
    h = mixed.shape[-1]
    out = torch.empty_like(mixed)
    _launch(_expand, (x.numel() // h, 4, triton.cdiv(h, 1024)), mixed, post, x, out, H=h, BLOCK=1024, num_warps=4)
    return out


def local_routes(ids, first, count, used=None):
    """int64 global ids [T, K] -> int32 local ids, -1 for experts outside [first, first + count) or unused rows."""
    out = torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    n = ids.numel()
    if n:
        _launch(_local_routes, (triton.cdiv(n, 256),), ids, used, out, first, count, n, K=ids.shape[-1], BLOCK=256,
                num_warps=4)
    return out


@jit
def _ring_insert(ring, kv0, kv1, kv2, slots, positions, pad_slot, scratch_rows, n_slots, PAD: tl.constexpr,
                 RING: tl.constexpr):
    t = tl.program_id(0)
    slot = tl.load(slots + t)
    at = tl.load(positions + t) % RING
    at = tl.where(at < 0, at + RING, at)                   # torch's remainder (floor) for any position
    if PAD:
        at = tl.where(slot == pad_slot, tl.load(scratch_rows + t), at)
    _fail_if(((slot < 0) | (slot >= n_slots) | (at < 0) | (at >= RING)).to(tl.int32))
    col = tl.arange(0, DIM)
    base = ring + (slot * 3 * RING + at) * DIM + col
    tl.store(base, tl.load(kv0 + t * DIM + col))
    tl.store(base + RING * DIM, tl.load(kv1 + t * DIM + col))
    tl.store(base + 2 * RING * DIM, tl.load(kv2 + t * DIM + col))


def ring_insert(ring, rows, slots, positions, padding=None):
    """``ring[slots, i, positions % R] = rows[i]`` for the three stages' FP16 [T, 512] context rows (``padding``: (slot,
    scratch rows int64 [T]) replaces the destination row of that slot's rows): one launch for the remainder, the
    padding select and three index_put launches. Destinations are distinct (``DSparkHead.insert_context``'s contract);
    indices are checked on the device (a failed check traps before any store, as index_put's device assert)."""
    t = slots.numel()
    if (len(rows) != 3 or ring.ndim != 4 or ring.shape[1:] != (3, ring.shape[2], 512) or ring.dtype != torch.float16
            or not ring.is_contiguous() or slots.dtype != torch.int64 or positions.dtype != torch.int64
            or slots.shape != (t,) or positions.shape != (t,)
            or any(r.shape != (t, 512) or r.dtype != torch.float16 or not r.is_contiguous() for r in rows)):
        raise ValueError("ring_insert writes three stages' contiguous FP16 [T, 512] rows at int64 slots/positions")
    pad_slot, scratch_rows = padding if padding is not None else (-1, slots)
    if padding is not None and (scratch_rows.dtype != torch.int64 or scratch_rows.shape != (t,)):
        raise ValueError("ring_insert padding rows are int64 [T]")
    if t:
        _ring_insert[(t,)](ring, *rows, slots.contiguous(), positions.contiguous(), pad_slot,
                           scratch_rows.contiguous(), ring.shape[0], PAD=padding is not None, RING=ring.shape[2],
                           num_warps=2)
