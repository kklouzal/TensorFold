# SPDX-License-Identifier: Apache-2.0
"""TensorFold-owned DeepSeek-V4.1 decode-band kernels (SM70 Triton 3.2): the MoE step's small pieces in one launch
each, and the FP32 gate projection for 7..64 rows.

``route_local``: the vendored router epilogue (``router._route``, arithmetic copied verbatim: sqrt(softplus) scores,
biased top-k, renormalized) plus ``Target.moe``'s expert-group mapping in the same program: global expert id -> this rank's
local id from a contiguous span or loaded placement, rows routed elsewhere -> local id 0 with weight 0.0. It replaces route_topk and nine
elementwise launches (int64 -> int32, subtract, two compares, and, two selects, contiguous, FP32 copy) with the
same bits: the probabilities are the same FP32 expression, the mapping is integer compare/select.

``add_halves``: FP32 ``a.float() + b.float()`` of two FP16 [rows, cols] tensors (the routed + shared expert sum
before the cross-rank sum): one launch for two converting copies and an add, the same FP32 add.

Row bands (the friend's patch 89 extends V4.1's row-wise decode kernels to 64 rows; one V100, 180 W, CUDA-graph
us per call, tests/cuda/deepseek_v41/ds41_band_bench.py, gpuq/runs/dec-band2r):
  * RMS normalization (M32: 2.7 vs 21.8 us for the torch FP32 expression);
  * ``GATE_ROWS`` (12): the unnormalized FP32 projection (router gate, BF16 [384, 5120]) on ``_row_projection``'s
    row grid (M8 21.7 vs 40.5 us for the FP32 GEMM with its BF16 widening; M16 44.1 vs 42.3, M32 96.3 vs 44.9:
    the GEMM above). A column-program variant reading each weight row once per row group was not faster (M16
    40.7-52.1, M32 85-101 us) and was removed. The normalized mHC projection keeps upstream's 6 rows (unmeasured);
  * ``HC_ROWS`` (16): the V3 fused HC transition (bitwise the windowed per-token kernels at every M measured:
    M12 25.9 vs 29.2 us, M16 28.7 vs 29.0, M24 40.1 vs 35.4, M32 50.2 vs 47.2).
"""

import torch

from .triton_utils import jit, tl, triton

GATE_ROWS = 12
HC_ROWS = 16


@jit
def _route_local(logits, bias, local, weights, first, count, expert_to_local, expert_counts, expert_sample, req_slot,
                 moved_experts, retain_fp32,
                 E: tl.constexpr, K: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr,
                 PHASE_STRIDE: tl.constexpr, SCRATCH_SLOT: tl.constexpr):
    t = tl.program_id(0)
    e = tl.arange(0, BLOCK)
    valid = e < E
    g = tl.load(logits + t * E + e, valid, 0.0)
    # router._route verbatim: softplus as in torch (threshold 20), then sqrt.
    soft = tl.where(g > 20.0, g, tl.log(1.0 + tl.exp(tl.minimum(g, 20.0))))
    score = tl.sqrt(soft)
    key = tl.where(valid, score + tl.load(bias + e, valid, 0.0), float("-inf"))
    k = tl.arange(0, 8)
    chosen = tl.zeros((8,), tl.int32)
    values = tl.zeros((8,), tl.float32)
    for j in tl.static_range(K):
        best = tl.max(key, 0)
        index = tl.min(tl.where(key == best, e, BLOCK), 0)
        value = tl.sum(tl.where(e == index, score, 0.0), 0)
        chosen = tl.where(k == j, index, chosen)
        values = tl.where(k == j, value, values)
        key = tl.where(e == index, float("-inf"), key)
    total = tl.sum(tl.where(k < K, values, 0.0), 0)
    out = values / (total + 1e-20) * SCALE
    if moved_experts is not None:
        live = (k < K) & (chosen >= 0) & (chosen < E) & (out != 0.0)
        slot = tl.load(req_slot + t)
        crossed = tl.load(moved_experts + chosen, live, 0) != 0
        keep = (tl.sum(crossed.to(tl.int32), 0) != 0) & (slot >= 0) & (slot < SCRATCH_SLOT)
        tl.store(retain_fp32 + t, keep)
    if expert_counts is not None:
        sample = tl.load(expert_sample)
        if (sample == 1) | (sample == 2):
            valid_routes = (k < K) & (chosen >= 0) & (chosen < E)
            if req_slot is not None:
                slot = tl.load(req_slot + t)
                valid_routes &= (slot >= 0) & (slot < SCRATCH_SLOT)
            counts = expert_counts + (sample - 1) * PHASE_STRIDE
            tl.atomic_add(counts + chosen, tl.full((8,), 1, tl.int64), mask=valid_routes, sem="relaxed")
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
                expert_sample=None, req_slot=None, scratch_slot=0, moved_experts=None):
    """Select global experts, then emit this group's local IDs and FP32 route weights.

    The engine may supply its layer's [phase, expert] counts view and a device sample scalar.
    Captured rows use request slots to exclude padding; all eager token rows are live.
    With a moved-expert table, also return a per-row uint8 mask derived before local filtering.
    """
    tokens, experts = logits.shape
    if logits.dtype != torch.float32 or bias.dtype != torch.float32 or top_k > 8 or not logits.is_contiguous():
        raise ValueError("V4.1 fused routing requires contiguous FP32 logits/bias, top_k<=8")
    retain_fp32 = None
    if moved_experts is not None:
        _check_moved_experts(logits, experts, moved_experts)
        if (req_slot is None or req_slot.dtype != torch.int32 or req_slot.device != logits.device
                or not req_slot.is_contiguous() or req_slot.ndim != 1 or req_slot.numel() < tokens):
            raise ValueError("V4.1 moved decode routing requires the captured slot vector")
        retain_fp32 = torch.empty(tokens, dtype=torch.uint8, device=logits.device)
    local = torch.empty(tokens, top_k, dtype=torch.int32, device=logits.device)
    weights = torch.empty(tokens, top_k, dtype=torch.float32, device=logits.device)
    if tokens:
        _route_local[(tokens,)](
            logits, bias, local, weights, first, count, expert_to_local, expert_counts, expert_sample, req_slot,
            moved_experts, retain_fp32,
            E=experts, K=top_k, SCALE=scale, BLOCK=triton.next_power_of_2(experts),
            PHASE_STRIDE=0 if expert_counts is None else expert_counts.stride(0), SCRATCH_SLOT=scratch_slot,
            num_warps=4,
        )
    return (local, weights) if retain_fp32 is None else (local, weights, retain_fp32)


@jit
def _place_routes(ids, probabilities, expert_to_local, local, weights, size, experts, BLOCK: tl.constexpr):
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = at < size
    ids = tl.load(ids + at, valid, -1)
    owner = tl.load(expert_to_local + ids, valid & (ids >= 0) & (ids < experts), -1)
    value = tl.load(probabilities + at, valid, 0.0)
    tl.store(local + at, tl.where(owner >= 0, owner, 0), valid)
    tl.store(weights + at, tl.where(owner >= 0, value, 0.0), valid)


@jit
def _place_routes_moved(ids, probabilities, expert_to_local, moved_experts, local, weights, retain_fp32,
                        tokens, experts, ROWS: tl.constexpr, K: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, 8)
    at = rows[:, None] * K + cols[None, :]
    valid = (rows[:, None] < tokens) & (cols[None, :] < K)
    chosen = tl.load(ids + at, valid, -1)
    in_range = valid & (chosen >= 0) & (chosen < experts)
    owner = tl.load(expert_to_local + chosen, in_range, -1)
    value = tl.load(probabilities + at, valid, 0.0)
    crossed = tl.load(moved_experts + chosen, in_range & (value != 0.0), 0) != 0
    tl.store(local + at, tl.where(owner >= 0, owner, 0), valid)
    tl.store(weights + at, tl.where(owner >= 0, value, 0.0), valid)
    tl.store(retain_fp32 + rows, tl.sum(crossed.to(tl.int32), 1) != 0, rows < tokens)


def _check_moved_experts(value, experts, moved_experts):
    if (moved_experts.shape != (experts,) or moved_experts.dtype != torch.uint8
            or moved_experts.device != value.device or not moved_experts.is_contiguous() or moved_experts.is_neg()):
        raise ValueError("V4.1 moved routing requires a contiguous uint8 expert vector on the routes' device")


def place_routes(ids, probabilities, expert_to_local, *, moved_experts=None):
    """Translate contiguous, authoritative global routes after sequence/vision routing."""
    local = torch.empty_like(ids, dtype=torch.int32)
    weights = torch.empty_like(probabilities, dtype=torch.float32)
    size = ids.numel()
    if moved_experts is not None:
        tokens = ids.shape[0]
        _check_moved_experts(ids, expert_to_local.numel(), moved_experts)
        if (ids.shape != (tokens, 6) or ids.dtype != torch.int32 or not ids.is_contiguous()
                or probabilities.shape != ids.shape or probabilities.dtype != torch.float32
                or not probabilities.is_contiguous() or probabilities.device != ids.device):
            raise ValueError("V4.1 moved prefill routing requires contiguous int32 and FP32 [rows, 6] routes")
        retain_fp32 = torch.empty(tokens, dtype=torch.uint8, device=ids.device)
        if tokens:
            _place_routes_moved[(triton.cdiv(tokens, 32),)](
                ids, probabilities, expert_to_local, moved_experts, local, weights, retain_fp32,
                tokens, expert_to_local.numel(), ROWS=32, K=6, num_warps=4)
        return local, weights, retain_fp32
    elif size:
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


def add_halves(a, b):
    """FP32 a.float() + b.float() of two contiguous FP16 tensors of one shape."""
    if a.shape != b.shape or a.dtype != torch.float16 or b.dtype != torch.float16 or not (
            a.is_contiguous() and b.is_contiguous()):
        raise ValueError("add_halves requires two contiguous FP16 tensors of one shape")
    out = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    n = a.numel()
    _add_halves[(triton.cdiv(n, 1024),)](a, b, out, n, BLOCK=1024, num_warps=4)
    return out
