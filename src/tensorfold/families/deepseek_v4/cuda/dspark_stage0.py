"""FP32 arithmetic for the first DSpark stage (and TP8 requestwise attention), with the original FP16 cuts.

Every tensor carries a leading request dimension B: one launch per operation serves all requests. The weight
projections are single GEMMs over all B*5 rows and attention is a batched GEMM per request. A single request
(B = 1) keeps the original one-request arithmetic bit for bit; with more requests a row may differ in its last
FP32 bits (GEMM reduction splits and reduction configurations depend on the row count), which changes only draft
proposals (acceptance is the measured contract). Widen one projection bank at a time and share that temporary
across the requests. The head owns the tensor-parallel reduction and the native MoE.
"""

from __future__ import annotations

import torch

EPS = 1e-20
SINKHORN_TORCH_GIT = "05adb434bd30d298eb408a72420b0496ee05f8e3"
SINKHORN_TRITON_VERSION = "3.2.0"


def _rms(x, weight):
    values = x.float()
    return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + EPS) * weight).to(x.dtype)


def _shared(rows, matrix):
    """rows FP32 [B, M, K] @ matrix FP32 [K, N] -> [B, M, N] as one [B*M, K] x [K, N] GEMM (the weight is read
    once). With B = 1 this is the one-request GEMM; with more requests cuBLAS may choose another reduction
    split for the taller GEMM, so a row can differ in its last FP32 bits from its one-request value."""
    return (rows.reshape(-1, rows.shape[-1]) @ matrix).view(*rows.shape[:-1], matrix.shape[-1])


def _linears(rows, weight, *, output_dtype=torch.float16):
    return _shared(rows.float(), weight.float().t()).to(output_dtype)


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
    """residual FP32 [B, 5, 4, H] -> pre, post [B, 5, 4] and comb [B, 5, 4, 4]."""
    flat = residual.flatten(2)
    mixed = _shared(flat, fn.t()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + EPS)
    pre = torch.sigmoid(mixed[..., :4] * scale[0] + base[:4]) + eps
    post = 2 * torch.sigmoid(mixed[..., 4:8] * scale[1] + base[4:8])
    comb = torch.softmax((mixed[..., 8:] * scale[2] + base[8:]).view(*mixed.shape[:-1], 4, 4), -1)
    comb = comb + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    if (fuse_normalization and comb.shape[-3:] == (5, 4, 4) and iters == 20 and eps == 1e-6
            and comb.dtype == torch.float32 and comb.is_cuda and comb.is_contiguous()):
        from .dspark_stage0_kernels import _normalize_loop

        normalized = torch.empty_like(comb)
        _normalize_loop[(comb.numel() // 16,)](comb, normalized, LOOP=19, EPSILON=eps, num_warps=1,
                                                enable_fp_fusion=False)
        comb = normalized
    else:
        for _ in range(iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def collapse(residual, pre, weight):
    """residual FP32 [B, 5, 4, H], pre [B, 5, 4] -> FP16 [B, 5, H]."""
    return _rms((residual * pre[..., None]).sum(-2), weight).half()


def expand(x, residual, post, comb):
    """x [B, 5, H] -> FP32 [B, 5, 4, H]."""
    return torch.einsum("btij,btih->btjh", comb, residual) + post[..., None] * x[:, :, None].float()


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


def attention_partials(stage, inputs, positions, windows, live, freqs):
    """Attention for inputs FP16 [B, 5, H] at positions [B, 5]: FP32 output projection partials [B, 5, H]."""
    b, n = positions.shape
    query = _linears(_rms(_linears(inputs, stage.wq_a), stage.q_norm), stage.wq_b)
    kv = _linears(inputs, stage.wkv)
    angles = positions.float()[..., None] * freqs
    cos, sin = torch.cos(angles), torch.sin(angles)
    q = _rope(query.view(b, n, stage.sink.numel(), 512), cos, sin)
    k = _qdq(_rope(_rms(kv, stage.kv_norm), cos, sin))
    out = _attention_rows(q, k, windows, live, stage.sink)
    groups = stage.wo_a.shape[0]
    values = _qdq(_rope(out, cos, -sin).reshape(b, n, groups, -1)).float()
    wo_a = stage.wo_a.float()
    projected = torch.stack([_shared(values[:, :, g], wo_a[g].t()) for g in range(groups)], 2).half()
    del wo_a
    return _linears(projected.reshape(b, n, -1), stage.wo_b, output_dtype=torch.float32)
