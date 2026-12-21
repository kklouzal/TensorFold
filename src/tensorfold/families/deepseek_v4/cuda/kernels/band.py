# SPDX-License-Identifier: Apache-2.0
"""TensorFold-owned DeepSeek-V4.1 decode-band kernels (SM70 Triton 3.2): the MoE step's small pieces in one launch
each (``route_local``, ``place_routes``, ``add_halves``), and the row-band bounds of the row kernels in ``mhc`` /
``mhc_fused`` / ``norm``.

``route_local``: the vendored router epilogue (``router._route``, arithmetic copied verbatim: sqrt(softplus) scores,
biased top-k, renormalized) plus ``Target.moe``'s expert-group mapping in the same program: global expert id -> this rank's
local id from a contiguous span or loaded placement, rows routed elsewhere -> local id 0 with weight 0.0. It replaces route_topk and nine
elementwise launches (int64 -> int32, subtract, two compares, and, two selects, contiguous, FP32 copy) with the
same bits: the probabilities are the same FP32 expression, the mapping is integer compare/select.

``place_routes``: the same global -> local mapping for routes already chosen (sequence / vision routing).

``add_halves``: FP32 ``a.float() + b.float()`` of two FP16 [rows, cols] tensors (the routed + shared expert sum
before the cross-rank sum): one launch for two converting copies and an add, the same FP32 add.

Row bands (the friend's patch 89 extends V4.1's row-wise decode kernels to 64 rows; one V100, 180 W, CUDA-graph
us per call, tests/cuda/deepseek_v41/ds41_band_bench.py, gpuq/runs/dec-band2r):
  * RMS normalization (M32: 2.7 vs 21.8 us for the torch FP32 expression);
  * ``GATE_ROWS`` (12): the unnormalized FP32 projection (router gate, BF16 [384, 5120]) on ``_row_projection``'s
    row grid (M8 21.7 vs 40.5 us for the FP32 GEMM with its BF16 widening; M16 44.1 vs 42.3, M32 96.3 vs 44.9:
    the GEMM above). A column-program variant reading each weight row once per row group was not faster (M16
    40.7-52.1, M32 85-101 us) and was removed. On SM70, aligned FP16 rows 3..64 take ``ds41_gate`` instead (the
    row grid's bits, weight blocks read once per row tile: M8 13.1 vs 20.7 us, M16 21.0 vs 45.2 (GEMM), M64 63.2
    vs 65.8; measurements in ds41_gate.py); the row grid keeps 1..2 rows (one launch) and other devices / layouts.
    The normalized mHC projection keeps upstream's 6 rows (unmeasured);
  * ``HC_ROWS`` (32): the V3 fused HC transition (bitwise the windowed per-token kernels at every M measured). Cut
    at 16 while V3 re-read the mHC fn per token (M12 25.9 vs 29.2 us, M16 28.7 vs 29.0, M24 40.1 vs 35.4, M32 50.2
    vs 47.2); with fn rows loaded once per program and the per-token Sinkhorn program (mhc_fused, 2026-12-04;
    tests/cuda/deepseek_v41/ds41_hc_transition_bench.py final, 185 W, whole hc_transition calls) V3 beats the
    windowed kernels through M32: M17 25.1 vs 33.0, M24 29.5 vs 37.8, M32 36.3 vs 48.5 us.
"""

import torch

from .triton_utils import jit, tl, triton

GATE_ROWS = 12
HC_ROWS = 32


@jit
def _route_local(logits, bias, local, weights, first, count, expert_to_local, expert_counts, expert_sample, req_slot,
                 chosen_out, E: tl.constexpr, K: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr,
                 PHASE_STRIDE: tl.constexpr, SCRATCH_SLOT: tl.constexpr):
    t = tl.program_id(0)
    e = tl.arange(0, BLOCK)
    valid = e < E
    g = tl.load(logits + t * E + e, valid, 0.0)
    # router._route verbatim: softplus as in torch (threshold 20), then sqrt.
    soft = tl.where(g > 20.0, g, tl.log(1.0 + tl.exp(tl.minimum(g, 20.0))))
    score = tl.sqrt(soft)
    key = tl.where(valid, score + tl.load(bias + e, valid, 0.0), float("-inf"))
    # One max per pick: the key's order-preserving int32 image (sign-magnitude -> two's complement; ``+ 0.0`` makes a
    # -0.0 key +0.0, so equal keys stay equal) above the inverted expert id, so the max is the best key and, among
    # equal keys, the lowest id -- the former max / tied-min pair. A chosen key drops to the int64 minimum.
    bits = (key + 0.0).to(tl.int32, bitcast=True)
    order = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (order.to(tl.int64) << 32) | (BLOCK - 1 - e).to(tl.int64)
    k = tl.arange(0, 8)
    chosen = tl.zeros((8,), tl.int32)
    for j in tl.static_range(K):
        best = tl.max(packed, 0)
        chosen = tl.where(k == j, (BLOCK - 1 - (best & 0xFFFFFFFF)).to(tl.int32), chosen)
        packed = tl.where(packed == best, -9223372036854775808, packed)
    # The chosen experts' scores, recomputed from their logits with the expression above (the same bits).
    g = tl.load(logits + t * E + chosen, k < K, 0.0)
    soft = tl.where(g > 20.0, g, tl.log(1.0 + tl.exp(tl.minimum(g, 20.0))))
    values = tl.where(k < K, tl.sqrt(soft), 0.0)
    total = tl.sum(tl.where(k < K, values, 0.0), 0)
    out = values / (total + 1e-20) * SCALE
    if expert_counts is not None:
        sample = tl.load(expert_sample)
        if (sample == 1) | (sample == 2):
            valid_routes = (k < K) & (chosen >= 0) & (chosen < E)
            if req_slot is not None:
                slot = tl.load(req_slot + t)
                valid_routes &= (slot >= 0) & (slot < SCRATCH_SLOT)
            counts = expert_counts + (sample - 1) * PHASE_STRIDE
            tl.atomic_add(counts + chosen, tl.full((8,), 1, tl.int64), mask=valid_routes, sem="relaxed")
    if chosen_out is not None:
        tl.store(chosen_out + t * K + k, chosen, k < K)
    # The placement is applied only after global routing and tie-breaking.
    if expert_to_local is None:
        shifted = chosen - first
        mine = (shifted >= 0) & (shifted < count)
    else:
        shifted = tl.load(expert_to_local + chosen, (k < K) & (chosen >= 0) & (chosen < E), -1)
        mine = shifted >= 0
    tl.store(local + t * K + k, tl.where(mine, shifted, 0), k < K)
    tl.store(weights + t * K + k, tl.where(mine, out, 0.0), k < K)


def route_local(logits, bias, top_k, scale, first, count, *, expert_to_local=None, expert_counts=None,
                expert_sample=None, req_slot=None, scratch_slot=0, chosen=None):
    """Select global experts, then emit this group's local IDs and FP32 route weights.

    The engine may supply its layer's [phase, expert] counts view and a device sample scalar.
    Captured rows use request slots to exclude padding; all eager token rows are live.
    ``chosen``: contiguous int32 [tokens, top_k] that also receives every row's global expert IDs.
    """
    tokens, experts = logits.shape
    if logits.dtype != torch.float32 or bias.dtype != torch.float32 or top_k > 8 or not logits.is_contiguous():
        raise ValueError("V4.1 fused routing requires contiguous FP32 logits/bias, top_k<=8")
    if chosen is not None and (chosen.shape != (tokens, top_k) or chosen.dtype != torch.int32
                               or not chosen.is_contiguous() or chosen.device != logits.device):
        raise ValueError("route_local writes chosen experts into a contiguous int32 [tokens, top_k] on its device")
    local = torch.empty(tokens, top_k, dtype=torch.int32, device=logits.device)
    weights = torch.empty(tokens, top_k, dtype=torch.float32, device=logits.device)
    if tokens:
        _route_local[(tokens,)](
            logits, bias, local, weights, first, count, expert_to_local, expert_counts, expert_sample, req_slot,
            chosen, E=experts, K=top_k, SCALE=scale, BLOCK=triton.next_power_of_2(experts),
            PHASE_STRIDE=0 if expert_counts is None else expert_counts.stride(0), SCRATCH_SLOT=scratch_slot,
            num_warps=4,
        )
    return local, weights


@jit
def _pair_range(chosen, n, expert_to_local, first, count, out, E: tl.constexpr, BLOCK_E: tl.constexpr,
                BLOCK_N: tl.constexpr, LOWER: tl.constexpr, WIDTH: tl.constexpr, PER_EXPERT: tl.constexpr):
    at = tl.arange(0, BLOCK_N)
    ids = tl.load(chosen + at, at < n, BLOCK_E - 1)   # padding counts in bin BLOCK_E - 1 >= E (not an expert)
    present = tl.histogram(ids, BLOCK_E) > 0
    e = tl.arange(0, BLOCK_E)
    present = present & (e < E)
    if expert_to_local is None:
        mine = (e >= first) & (e < first + count)
    else:
        mine = tl.load(expert_to_local + e, e < E, -1) >= 0
    own = tl.sum((present & mine).to(tl.int32), 0)
    other = tl.sum((present & (mine == 0)).to(tl.int32), 0)
    lower, upper = (own, other) if LOWER else (other, own)
    split = tl.minimum(tl.maximum(WIDTH // 2 + PER_EXPERT // 2 * (upper - lower), 0), WIDTH)
    tl.store(out, 0 if LOWER else split)
    tl.store(out + 1, split if LOWER else WIDTH)


# Shared-expert pair window columns per distinct routed expert of an EP group in one decode round: the shared work
# (gate/up/down, 288 columns per rank) moved to the lighter group per expert of load difference is half of this.
# One V100 node profile of production decode (2026-12-20, C1 drafted, 6 rows; runs/kt-p1214-d1): routed experts
# ~9.6 us per distinct expert slice, the shared expert ~21.6 us per 288 columns: 9.6 / 21.6 x 288 = 128.
PAIR_COLUMNS_PER_EXPERT = 128


def pair_range(chosen, width, lower, first, count, expert_to_local=None, experts=None, *, per_expert=None):
    """This rank's columns [lo, hi) (device int32 [2]) of the shared-expert pair window of ``width`` columns, the
    lower rank's slice first: the pair splits it at width / 2 + per_expert / 2 x (upper group's distinct experts -
    lower group's) of ``chosen`` (int32 global routes, every row), clamped to [0, width]; the lower rank takes [0,
    split). Both ranks compute the same split from the same routes (``first``/``count`` or ``expert_to_local``:
    this rank's group, as route_local), because the two EP groups' experts partition the experts (non-replicated
    placement, ``expert_balance``): an expert outside this rank's group is in the partner's."""
    per_expert = PAIR_COLUMNS_PER_EXPERT if per_expert is None else per_expert
    if per_expert % 64 or width % 64:
        raise ValueError("the pair window splits in 32-column tiles")
    out = torch.empty(2, dtype=torch.int32, device=chosen.device)
    n = chosen.numel()
    _pair_range[(1,)](chosen, n, expert_to_local, first, count, out, E=experts,
                      BLOCK_E=triton.next_power_of_2(experts + 1), BLOCK_N=triton.next_power_of_2(max(n, 16)),
                      LOWER=bool(lower), WIDTH=width, PER_EXPERT=per_expert, num_warps=4)
    return out


@jit
def _place_routes(ids, probabilities, expert_to_local, local, weights, size, experts, BLOCK: tl.constexpr):
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = at < size
    ids = tl.load(ids + at, valid, -1)
    owner = tl.load(expert_to_local + ids, valid & (ids >= 0) & (ids < experts), -1)
    value = tl.load(probabilities + at, valid, 0.0)
    tl.store(local + at, tl.where(owner >= 0, owner, 0), valid)
    tl.store(weights + at, tl.where(owner >= 0, value, 0.0), valid)


def place_routes(ids, probabilities, expert_to_local):
    """Translate contiguous, authoritative global routes after sequence/vision routing."""
    local = torch.empty_like(ids, dtype=torch.int32)
    weights = torch.empty_like(probabilities, dtype=torch.float32)
    size = ids.numel()
    if size:
        _place_routes[(triton.cdiv(size, 256),)](
            ids, probabilities, expert_to_local, local, weights, size, expert_to_local.numel(), BLOCK=256, num_warps=4)
    return local, weights


@jit
def _add_halves(a, b, out, n, BLOCK: tl.constexpr):
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = at < n
    x = tl.load(a + at, mask, 0.0).to(tl.float32)
    y = tl.load(b + at, mask, 0.0).to(tl.float32)
    tl.store(out + at, x + y, mask)


def add_halves(a, b, out=None):
    """FP32 a.float() + b.float() of two contiguous FP16 tensors of one shape (into ``out``, contiguous FP32 of that
    shape, when given)."""
    if a.shape != b.shape or a.dtype != torch.float16 or b.dtype != torch.float16 or not (
            a.is_contiguous() and b.is_contiguous()):
        raise ValueError("add_halves requires two contiguous FP16 tensors of one shape")
    if out is None:
        out = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    elif out.shape != a.shape or out.dtype != torch.float32 or not out.is_contiguous() or out.device != a.device:
        raise ValueError("add_halves writes a contiguous FP32 tensor of the operands' shape")
    n = a.numel()
    _add_halves[(triton.cdiv(n, 1024),)](a, b, out, n, BLOCK=1024, num_warps=4)
    return out
