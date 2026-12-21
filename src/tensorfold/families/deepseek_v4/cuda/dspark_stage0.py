"""FP32 arithmetic for the first DSpark stage (and TP8 requestwise attention), with the original FP16 cuts.

Every tensor carries a leading request dimension B: one launch per operation serves all requests. The weight
projections are single GEMMs over all B*5 rows and attention is a batched GEMM per request. The head owns the
tensor-parallel reduction and the native MoE.

The four attention projection banks (wq_a, wkv, wq_b, wo_a) and wo_b stay FP16 (exact: every value is an FP16-rounded
FP8 decode), and so is every GEMM row operand (the inputs, the FP16-cut query and the QDQ / FP16-cut attention
outputs), so each product is exact in FP32 and the projections differ from an FP64 product only by their FP32
summation. On SM70 ``_bank`` runs ``dense_small.matmul_k16``: 16-K tensor-core partials (16 exact products each)
summed round-to-nearest in FP32 per K chunk, the chunks into the running sum, then the K splits in fixed order. On
the served drafter's weights and recorded draft operands (5, 20 and 40 rows) its error against the FP64 product is
below the former FP32 cuBLAS SGEMM over widened banks in aggregate (mean abs 7.9e-8 vs 8.9e-8, max abs 3.2e-6 vs
4.9e-6, FP16 cut mismatches 4.9e-4 vs 5.9e-4), within -25%..+8% of it per bank and row count
(tests/cuda/deepseek_v41/ds41_draft_bank_bench.py; docs/recipes/deepseek-v41-v100.md). The launch plan depends on
the row count, so a row's bits may change with the number of requests (draft proposals only; acceptance is the
measured contract). Elsewhere the banks are widened per call for an FP32 matmul.

On Triton devices the elementwise chains between the GEMMs and ATen reductions run as one launch each
(``dspark_stage0_kernels``) with the same FP32 operations and FP16 cuts, so every output is bit-identical to the
torch expressions kept here for other devices (tests/cuda/deepseek_v41/test_dspark_glue.py holds them as its
oracle). exp/sin/cos/sigmoid/softmax and the sum/mean reductions remain the same ATen launches on identically
shaped and strided operands, except inside the attention: ``stage_attention`` is one launch for q.k, the masked sink
softmax and p.k with the same operations and cuts (exact products of the FP16 operands, libdevice expf), whose FP32
accumulations (the tensor-core dots' order and rounding, the row sum's order) differ from the two cuBLAS batched
GEMMs and the ATen row sum; its
error against an FP64 evaluation of the same expression is measured by tests/cuda/deepseek_v41/ds41_stage_attention_bench.py.
"""

from __future__ import annotations

import torch

EPS = 1e-20
WINDOW = 128
SINKHORN_TORCH_GIT = "05adb434bd30d298eb408a72420b0496ee05f8e3"
SINKHORN_TRITON_VERSION = "3.2.0"


def _triton(x):
    from .kernels.triton_utils import on_triton_device
    return on_triton_device(x)


def rms_norm(x, weight, dtype=None):
    """FP32 RMS over the last dimension -> ``dtype`` (default x.dtype). The square-mean is ATen's reduction."""
    values = x.float()
    mean = values.square().mean(-1, keepdim=True)
    dtype = dtype or x.dtype
    if _triton(x) and values.is_contiguous():
        from . import dspark_stage0_kernels as k
        return k.rms_scale(values, mean, weight, dtype, EPS)
    return (values * torch.rsqrt(mean + EPS) * weight).to(dtype)


def _shared(rows, matrix):
    """rows FP32 [B, M, K] @ matrix FP32 [K, N] -> [B, M, N] as one [B*M, K] x [K, N] GEMM (the weight is read
    once). With B = 1 this is the one-request GEMM; with more requests cuBLAS may choose another reduction
    split for the taller GEMM, so a row can differ in its last FP32 bits from its one-request value."""
    return (rows.reshape(-1, rows.shape[-1]) @ matrix).view(*rows.shape[:-1], matrix.shape[-1])


def _linears(rows, weight, *, output_dtype=torch.float16):
    return _shared(rows.float(), weight.float().t()).to(output_dtype)


def _bank(rows, weight, workspace):
    """FP16 rows [..., K] @ FP16 bank [N, K].T -> FP32 [..., N]. ``workspace``: the head's ``dense_small.Workspace``
    (SM70), or None for the device-generic FP32 matmul over the bank widened per call."""
    x = rows.reshape(-1, rows.shape[-1])
    if workspace is None:
        out = x.float() @ weight.float().t()
    else:
        from tensorfold.cuda.sm70 import dense_small
        out = torch.empty(x.shape[0], weight.shape[0], dtype=torch.float32, device=x.device)
        step = dense_small.K16_MAX_ROWS
        for first in range(0, x.shape[0], step):
            dense_small.matmul_k16(x[first:first + step], weight, out[first:first + step], workspace)
    return out.view(*rows.shape[:-1], weight.shape[0])


def frequencies(device):
    return 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64))


def _rope(x, cos, sin):
    """x [B, 5, ..., D] with cos/sin [B, 5, 32]."""
    shape = x.shape[:2] + (1,) * (x.ndim - 3) + (32,)
    cos, sin = cos.view(shape), sin.view(shape)
    a, b = x[..., -64::2].float(), x[..., -63::2].float()
    out = x.clone()
    out[..., -64::2] = (a * cos - b * sin).half()
    out[..., -63::2] = (a * sin + b * cos).half()
    return out


def _qdq(x):
    values = x.float().view(*x.shape[:-1], -1, 128)
    amax = values.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    mantissa, exponent = torch.frexp(amax / 448.0)
    scale = torch.ldexp(torch.ones_like(mantissa), torch.where(mantissa == 0.5, exponent - 1, exponent))
    codes = (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (codes.float() * scale).view(x.shape).half()


def mixes(residual, fn, scale, base, *, iters=20, eps=1e-6, fuse_normalization=False):
    """residual FP32 [B, 5, 4, H] -> pre, post [B, 5, 4] and comb [B, 5, 4, 4].

    ``fuse_normalization`` (the pinned SM70 stack, see ``DSparkHead``): the elementwise parts and the Sinkhorn loop
    run as two launches around ATen's sigmoid and softmax (``mix_finish`` restates the pinned 4x4 sum order)."""
    flat = residual.flatten(2)
    projected = _shared(flat, fn.t())
    mean = flat.square().mean(-1, keepdim=True)
    if (fuse_normalization and residual.shape[-3:-1] == (5, 4) and projected.shape[-1] == 24 and iters == 20
            and eps == 1e-6 and projected.dtype == torch.float32 and residual.is_cuda and projected.is_contiguous()):
        from . import dspark_stage0_kernels as k

        pre_post, comb = k.mix_logits(projected, mean, scale, base, EPS)
        comb = torch.softmax(comb.view(*comb.shape[:-1], 4, 4), -1)
        return k.mix_finish(torch.sigmoid(pre_post), comb, eps=eps, iters=iters)
    mixed = projected * torch.rsqrt(mean + EPS)
    pre = torch.sigmoid(mixed[..., :4] * scale[0] + base[:4]) + eps
    post = 2 * torch.sigmoid(mixed[..., 4:8] * scale[1] + base[4:8])
    comb = torch.softmax((mixed[..., 8:] * scale[2] + base[8:]).view(*mixed.shape[:-1], 4, 4), -1)
    comb = comb + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def collapse(residual, pre, weight):
    """residual FP32 [B, 5, 4, H], pre [B, 5, 4] -> FP16 [B, 5, H]."""
    return rms_norm((residual * pre[..., None]).sum(-2), weight, torch.float16)


def expand(x, residual, post, comb):
    """x [B, 5, H] -> FP32 [B, 5, 4, H]."""
    mixed = torch.einsum("btij,btih->btjh", comb, residual)
    if _triton(x) and mixed.is_contiguous() and x.is_contiguous() and post.is_contiguous():
        from . import dspark_stage0_kernels as k
        return k.expand(mixed, post, x)
    return mixed + post[..., None] * x[:, :, None].float()


def _attention_rows(q, kv, window, live, sink):
    """q FP16 [B, 5, heads, D], kv [B, 5, D], window [B, 128, D], live [B, 128] -> FP16 [B, 5, heads, D]."""
    # K and V are the same FP16 reconstruction. The sink participates in the
    # denominator and supplies no value row.
    b, n, heads, dim = q.shape
    keys = torch.cat((torch.where(live[..., None], window, torch.zeros_like(window)), kv), 1).float()
    valid = torch.cat((live, torch.ones(b, n, dtype=torch.bool, device=kv.device)), 1)
    scores = torch.bmm(q.float().view(b, n * heads, dim), keys.transpose(1, 2)) * 512 ** -0.5
    scores = scores.view(b, n, heads, -1).masked_fill(~valid[:, None, None], float("-inf"))
    sink = sink.view(1, 1, -1, 1)
    maximum = torch.maximum(scores.amax(-1, keepdim=True), sink)
    numerator = torch.exp(scores - maximum)
    probability = (numerator / (numerator.sum(-1, keepdim=True) + torch.exp(sink - maximum))).half()
    return torch.bmm(probability.float().view(b, n * heads, -1), keys).half().view(b, n, heads, dim)


def _output_projection(stage, values, b, n):
    """values FP32 [B, 5, heads * 512] (QDQ attention output) -> the per-group wo_a GEMMs (FP32)."""
    groups = stage.wo_a.shape[0]
    values = values.view(b, n, groups, -1)
    wo_a = stage.wo_a.float()
    return [_shared(values[:, :, g], wo_a[g].t()) for g in range(groups)]


def _cos_sin(rope, angles):
    if rope:
        return rope
    value = angles()
    pair = (torch.cos(value), torch.sin(value))
    if rope is not None:
        rope[:] = pair
    return pair


def attention_partials(stage, inputs, positions, ring, slots, anchor_pos, window_start, freqs, workspace=None,
                       rope=None):
    """Attention for inputs FP16 [B, 5, H] at positions [B, 5] over this stage's window ring FP16 [slots, R, 512]
    (rows anchor-128 .. anchor-1 at position mod R; rows below the slot's window_start read as zero): FP32 output
    projection partials [B, 5, H]. ``workspace``: see ``_bank`` (Triton devices). ``rope``: the caller's list for
    one set of positions: empty, it receives this call's (cos, sin); filled, they are reused (the same values)."""
    b, n = positions.shape
    heads = stage.sink.numel()
    if not _triton(inputs):
        at = anchor_pos[:, None] - WINDOW + torch.arange(WINDOW, device=anchor_pos.device)
        live = at >= window_start[slots][:, None]
        windows = ring[slots[:, None], at % ring.shape[1]]
        query = _linears(rms_norm(_linears(inputs, stage.wq_a), stage.q_norm), stage.wq_b)
        kv = _linears(inputs, stage.wkv)
        cos, sin = _cos_sin(rope, lambda: positions.float()[..., None] * freqs)
        q = _rope(query.view(b, n, heads, 512), cos, sin)
        k = _qdq(_rope(rms_norm(kv, stage.kv_norm), cos, sin))
        out = _attention_rows(q, k, windows, live, stage.sink)
        values = _qdq(_rope(out, cos, -sin).reshape(b, n, stage.wo_a.shape[0], -1)).float()
        projected = torch.stack(_output_projection(stage, values, b, n), 2).half()
        return _linears(projected.reshape(b, n, -1), stage.wo_b, output_dtype=torch.float32)

    from . import dspark_stage0_kernels as k
    yq = _bank(inputs, stage.wq_a, workspace)
    ykv = _bank(inputs, stage.wkv, workspace)
    squares_q, squares_kv, angles = k.squares_and_angles(yq.view(b * n, -1), ykv.view(b * n, -1),
                                                         positions.reshape(-1), freqs)
    mean_q = squares_q.view(yq.shape).mean(-1, keepdim=True)
    mean_kv = squares_kv.view(ykv.shape).mean(-1, keepdim=True)
    query = k.rms_scale(yq, mean_q, stage.q_norm, torch.float16, EPS, round_in=True, round_out=True)
    z = _bank(query, stage.wq_b, workspace)
    cos, sin = _cos_sin(rope, lambda: angles)
    queries, keys = k.queries_and_keys(z, ykv, mean_kv, stage.kv_norm, cos, sin, ring, slots, anchor_pos,
                                       window_start, window=WINDOW, eps=EPS)
    out = k.stage_attention(queries, keys, stage.sink, slots, anchor_pos, window_start, n=n, window=WINDOW,
                            scale=512 ** -0.5)
    values = k.attention_values(out, cos, sin, n).view(b * n, -1)
    width = stage.wo_a.shape[-1]
    parts = [_bank(values[:, g * width:(g + 1) * width], stage.wo_a[g], workspace)
             for g in range(stage.wo_a.shape[0])]
    projected = (parts[0] if len(parts) == 1 else torch.cat(parts, 1)).half()
    return _bank(projected.view(b, n, -1), stage.wo_b, workspace)
