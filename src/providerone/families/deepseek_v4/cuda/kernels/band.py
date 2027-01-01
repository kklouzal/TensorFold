# SPDX-License-Identifier: Apache-2.0
"""ProviderOne-owned DeepSeek-V4.1 decode-band kernels (SM70 Triton 3.2): the MoE step's small pieces in one launch
each (``route_local``, ``place_routes``, ``add_halves``, ``add_terms``), and the row-band bounds of the row kernels in ``mhc`` /
``mhc_fused`` / ``norm``.

``route_local``: the vendored router epilogue (``router._route``, arithmetic copied verbatim: sqrt(softplus) scores,
biased top-k, renormalized) plus ``Target.moe``'s expert-group mapping in the same program: global expert id -> this rank's
local id from a contiguous span or loaded placement, rows routed elsewhere -> local id 0 with weight 0.0. It replaces route_topk and nine
elementwise launches (int64 -> int32, subtract, two compares, and, two selects, contiguous, FP32 copy) with the
same bits: the probabilities are the same FP32 expression, the mapping is integer compare/select.

``place_routes``: the same global -> local mapping for routes already chosen (sequence / vision routing).

``add_halves``: FP32 ``a.float() + b.float()`` of two FP16 [rows, cols] tensors (the routed + shared expert sum
before the cross-rank sum): one launch for two converting copies and an add, the same FP32 add. For prompt rows, whose
partials cross the links in FP16, the launch also scales the sum, rounds it once and zeroes the rows behind it.

``add_terms``: the same sum where the routed experts' part is still one row a route (``ds41_experts``), for prompt rows.

``spec_valid``: a speculative step's live rows, ``valid & (0 <= req < num_reqs) & (0 <= req_slot[clamp(req)] <
scratch)`` (graph padding may fill whole requests at the scratch slot): one launch for ten (clamp, index_select, four
compares, four ands).

``draft_tap``: a DSpark draft tap, ``hidden.index_select(0, rows).mean(1).mul_(2 ** -6).half()`` of the FP32 HC
residual [T, 4, H], written into a column slice of the caller's FP16 taps: one launch for five (index_select, mean,
scale, converting copy, slice copy). The same bits: ATen's mean over the 4 strided copies is one thread per output,
((0 + h0 + h1) + h2) + h3 in order, times its factor 0.25, then the 2^-6 scale and round-to-nearest FP16. Row
indices are checked against T where they are read (a failed check traps before any load, as ``_assert_async``).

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
  * ``HC_ROWS`` (64): the V3 fused HC transition (bitwise the windowed per-token kernels at every M measured). Cut
    at 16 while V3 re-read the mHC fn per token (M12 25.9 vs 29.2 us, M16 28.7 vs 29.0, M24 40.1 vs 35.4, M32 50.2
    vs 47.2); with fn rows loaded once per program and the per-token Sinkhorn program (mhc_fused, 2026-12-04;
    tests/cuda/deepseek_v41/ds41_hc_transition_bench.py final, 185 W, whole hc_transition calls) V3 beats the
    windowed kernels through M32: M17 25.1 vs 33.0, M24 29.5 vs 37.8, M32 36.3 vs 48.5 us; and through M64
    (2026-12-21, 200 W, CUDA graphs of 40 calls with distinct fn / residual tensors, whole calls, V3 vs windowed:
    M36 38.7 vs 50.3, M40 41.7 vs 64.6, M44 45.6 vs 67.2, M48 48.6 vs 70.5, M56 56.2 vs 76.6, M64 65.3 vs 81.0 us),
    which covers the C9-C12 DSpark verify frames (36-48 rows) and 16-row ordinary rounds.
"""

import torch

from .shared_protocol import _fail_if
from .triton_utils import jit, on_triton_device, tl, tldevice, triton

GATE_ROWS = 12
HC_ROWS = 64


@jit
def _route_local(logits, bias, local, weights, first, count, expert_to_local, expert_counts, expert_sample, req_slot,
                 token_req, E: tl.constexpr, K: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr,
                 PHASE_STRIDE: tl.constexpr, SCRATCH_SLOT: tl.constexpr):
    t = tl.program_id(0)
    e = tl.arange(0, BLOCK)
    valid = e < E
    if expert_counts is not None:
        # Issued first so its latency hides behind the logits load and the picks (every frame reads it; 1 in
        # ``sample_every`` counts).
        sample = tl.load(expert_sample)
    g = tl.load(logits + t * E + e, valid, 0.0)
    # router._route verbatim: softplus as in torch (threshold 20), then sqrt.
    soft = tl.where(g > 20.0, g, tldevice.log1p(tl.exp(tl.minimum(g, 20.0))))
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
    soft = tl.where(g > 20.0, g, tldevice.log1p(tl.exp(tl.minimum(g, 20.0))))
    values = tl.where(k < K, tl.sqrt(soft), 0.0)
    total = tl.sum(tl.where(k < K, values, 0.0), 0)
    out = values / (total + 1e-20) * SCALE
    if expert_counts is not None:
        if (sample == 1) | (sample == 2):
            valid_routes = (k < K) & (chosen >= 0) & (chosen < E)
            if req_slot is not None:
                if token_req is None:
                    slot = tl.load(req_slot + t)
                else:
                    # a multi-row request (DSpark verify): the row's request, then its slot; no request (-1) is padding
                    row = tl.load(token_req + t)
                    slot = tl.where(row >= 0, tl.load(req_slot + tl.maximum(row, 0)), -1)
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
                expert_sample=None, req_slot=None, token_req=None, scratch_slot=0):
    """Select global experts, then emit this group's local IDs and FP32 route weights.

    The engine may supply its layer's [phase, expert] counts view and a device sample scalar.
    Captured rows use request slots to exclude padding: row t's slot is ``req_slot[t]`` (one row per request, the
    decode graph), or ``req_slot[token_req[t]]`` with ``token_req`` (int32 request row per token, -1 none: a DSpark
    verify frame's anchor and drafts). Without ``req_slot`` every row counts (eager steps have no padding).
    """
    tokens, experts = logits.shape
    if logits.dtype != torch.float32 or bias.dtype != torch.float32 or top_k > 8 or not logits.is_contiguous():
        raise ValueError("V4.1 fused routing requires contiguous FP32 logits/bias, top_k<=8")
    if token_req is not None and (req_slot is None or token_req.shape != (tokens,) or token_req.dtype != torch.int32):
        raise ValueError("route_local's token_req needs req_slot and one int32 request row per token")
    local = torch.empty(tokens, top_k, dtype=torch.int32, device=logits.device)
    weights = torch.empty(tokens, top_k, dtype=torch.float32, device=logits.device)
    if tokens:
        _route_local[(tokens,)](
            logits, bias, local, weights, first, count, expert_to_local, expert_counts, expert_sample, req_slot,
            token_req, E=experts, K=top_k, SCALE=scale, BLOCK=triton.next_power_of_2(experts),
            PHASE_STRIDE=0 if expert_counts is None else expert_counts.stride(0), SCRATCH_SLOT=scratch_slot,
            num_warps=2,    # V100 graph us/call 3.85-4.21 at 6-48 rows vs 3.97-4.47 at 4 warps (rw/bench_route; same bits)
        )
    return local, weights


@jit(do_not_specialize=["size"])        # one build for every row count: the warm-up's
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
def _add_halves(a, b, out, n, size, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = at < n
    x = tl.load(a + at, mask, 0.0).to(tl.float32)
    y = tl.load(b + at, mask, 0.0).to(tl.float32)
    total = x + y
    if SCALE != 1.0:
        total = total * SCALE
    tl.store(out + at, total.to(out.dtype.element_ty), at < size)


def add_halves(a, b, out=None, scale=1.0):
    """(a.float() + b.float()) * scale of contiguous [rows, cols] tensors, ``b`` FP16 and ``a`` FP16 or FP32: a new FP32
    tensor, or ``out``, contiguous FP32 or (rounded once, to nearest even) FP16, whose rows past the operands' become
    zero. ``scale``: a power of two, so that FP32 holds the product exactly."""
    if (a.shape != b.shape or a.dtype not in (torch.float16, torch.float32) or b.dtype != torch.float16
            or not (a.is_contiguous() and b.is_contiguous())):
        raise ValueError("add_halves requires two contiguous tensors of one shape, FP16 or FP32 and FP16")
    if out is None:
        out = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    elif (out.shape[1:] != a.shape[1:] or out.shape[0] < a.shape[0] or out.dtype not in (torch.float32, torch.float16)
          or not out.is_contiguous() or out.device != a.device):
        raise ValueError("add_halves writes contiguous FP32 or FP16 rows, at least as many as the operands have")
    size = out.numel()
    _add_halves[(triton.cdiv(size, 1024),)](a, b, out, a.numel(), size, SCALE=float(scale), BLOCK=1024, num_warps=4)
    return out


@jit
def _add_terms(terms, weights, shared, out, TERMS: tl.constexpr, DIMS: tl.constexpr, SCALE: tl.constexpr,
               BLOCK: tl.constexpr):
    row = tl.program_id(0)
    at = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = at < DIMS
    total = tl.zeros([BLOCK], tl.float32)
    for k in tl.static_range(0, TERMS):
        term = row * TERMS + k
        columns = tl.where(tl.load(weights + term) != 0.0, DIMS, 0)     # without a weight, the stored words mean nothing
        total += tl.load(terms + term * DIMS + at, at < columns, 0.0).to(tl.float32)
    total += tl.load(shared + row * DIMS + at, mask, 0.0).to(tl.float32)
    tl.store(out + row * DIMS + at, (total * SCALE).to(tl.float16), mask)


def add_terms(terms, weights, shared, scale):
    """FP16 [rows, dims], rounded once: ``scale`` (a power of two) times the FP32 sum of row t's terms, the rows K t + k of FP16
    ``terms`` [rows * K, dims] with a nonzero FP32 ``weights[t, k]`` in the order of k, and of FP16 ``shared`` [rows, dims]."""
    (rows, dims), count = shared.shape, weights.shape[1]
    if (weights.shape[0] != rows or terms.shape != (rows * count, dims) or weights.dtype != torch.float32
            or terms.dtype != torch.float16 or shared.dtype != torch.float16
            or not (terms.is_contiguous() and weights.is_contiguous() and shared.is_contiguous())):
        raise ValueError("add_terms requires contiguous FP16 terms [rows * K, dims], FP32 weights [rows, K] and FP16 [rows, dims]")
    out = torch.empty_like(shared)
    _add_terms[(rows, triton.cdiv(dims, 1024))](terms, weights, shared, out, TERMS=count, DIMS=dims, SCALE=float(scale),
                                                BLOCK=1024, num_warps=4)
    return out


@jit
def _draft_tap(hidden, rows, out, tokens, out_stride, H: tl.constexpr, BLOCK: tl.constexpr):
    r, part = tl.program_id(0), tl.program_id(1)
    row = tl.load(rows + r)
    _fail_if(((row < 0) | (row >= tokens)).to(tl.int32))
    col = part * BLOCK + tl.arange(0, BLOCK)
    src = hidden + row * (4 * H) + col
    total = tl.zeros((BLOCK,), tl.float32) + tl.load(src)
    total += tl.load(src + H)
    total += tl.load(src + 2 * H)
    total += tl.load(src + 3 * H)
    tap = total * 0.25
    tap = tap * 0.015625
    tl.store(out + r.to(tl.int64) * out_stride + col, tap.to(tl.float16))


def draft_tap(hidden, rows, out):
    """``out[i] = fp16(mean(hidden[rows[i]], 0) * 2^-6)`` for FP32 contiguous [T, 4, H] ``hidden``, int64 [R] ``rows``
    (each in [0, T), checked on the device) and FP16 [R, H] ``out`` with unit column stride (a column slice)."""
    t, hc, h = hidden.shape
    if (hc != 4 or h % 1024 or hidden.dtype != torch.float32 or not hidden.is_contiguous() or rows.ndim != 1
            or rows.dtype != torch.int64 or not rows.is_contiguous() or out.shape != (rows.numel(), h)
            or out.dtype != torch.float16 or out.stride(1) != 1):
        raise ValueError("draft_tap reads FP32 [T, 4, H] rows into FP16 [R, H] columns")
    if rows.numel():
        _draft_tap[(rows.numel(), h // 1024)](hidden, rows, out, t, out.stride(0), H=h, BLOCK=1024, num_warps=4,
                                             enable_fp_fusion=False)
    return out


@jit
def _spec_valid(valid, req, req_slot, out, tokens, num_reqs, scratch, BLOCK: tl.constexpr):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = t < tokens
    live = tl.load(valid + t, inside, 0) != 0
    r = tl.load(req + t, inside, -1)
    slot = tl.load(req_slot + tl.minimum(tl.maximum(r, 0), num_reqs - 1), inside, -1)
    tl.store(out + t, live & (r >= 0) & (r < num_reqs) & (slot >= 0) & (slot < scratch), inside)


def spec_valid(valid, req, req_slot, num_reqs, scratch):
    """bool [T]: ``valid`` rows whose request index ``req`` (int32 [T]) is in [0, num_reqs) and whose request's slot
    ``req_slot[req]`` (int32) is in [0, scratch)."""
    if not on_triton_device(valid):
        slot = req_slot.index_select(0, req.clamp(0, num_reqs - 1))
        return valid & (req >= 0) & (req < num_reqs) & (slot >= 0) & (slot < scratch)
    if (valid.dtype != torch.bool or req.dtype != torch.int32 or req_slot.dtype != torch.int32 or valid.ndim != 1
            or req.shape != valid.shape or not (valid.is_contiguous() and req.is_contiguous()
                                                and req_slot.is_contiguous()) or num_reqs < 1):
        raise ValueError("spec_valid takes bool valid, int32 request rows and slots, at least one request")
    out = torch.empty_like(valid)
    tokens = valid.numel()
    if tokens:
        _spec_valid[(triton.cdiv(tokens, 256),)](valid, req, req_slot, out, tokens, num_reqs, scratch, BLOCK=256,
                                                 num_warps=2)
    return out
