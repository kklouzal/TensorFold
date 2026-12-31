"""Torch reference of Gemma 4 RotorQuant full-attention layout L1 (src/.../gemma4/cuda/rotor_attention.py).

A validation tool, never a serving path. Per KV head and position the cache holds five 128-coordinate groups, each
encoded by the pinned Flash Next codec (rotorquant_ref.quantize_ref: per-group RMS normalization, fixed rotation,
Lloyd-Max indices, FP32 scale):

    g = 0..3  V = bf16(x * inv) at the columns of part R, U1, U2, U3 (``GROUP_COLUMNS``)
    g = 4     the BF16 post-RoPE K at part R's columns

Part R is the RoPE'd column pairs [0, 64) U [256, 320); U1..U3 the unrotated columns (attention._global_columns).
K = V * w at the U columns (attention_k_eq_v, learned k_norm weight w), so a query folds w into its U parts:
scores = rot(q_R) . K~_R + sum_U rot(q_U * w_U) . u~_U. Values accumulate in the rotated basis over groups 0..3;
one inverse rotation per output group returns the natural columns.
"""

from __future__ import annotations

import torch

from providerone.families.gemma4.cuda.state import full_format
from providerone.families.qwen4_exp.cuda import rotorquant_ref as rq

HALF = 256


def group_columns(device="cpu") -> torch.Tensor:
    """[4, 128] natural column of each coordinate of parts R, U1, U2, U3."""
    j = torch.arange(128, device=device)
    return torch.stack((torch.where(j < 64, j, 192 + j), 64 + j, torch.where(j < 64, 192 + j, 256 + j), 384 + j))


def codec(kv_format: str) -> tuple[int, str]:
    fmt = full_format(kv_format)
    return fmt.bits, fmt.rotor.variant


def bf16_kv(raw, k_weight, inverse_freq, positions, eps):
    """The BF16 path's K and V operands (attention.py arithmetic, CT numerics) in Torch: [T, hk, 512] each.

    A CPU mirror for reference tests; GPU tests take these operands from the BF16 kernels instead.
    """
    x = raw.float()
    inv = torch.rsqrt(((x[..., :HALF] ** 2).sum(-1) + (x[..., HALF:] ** 2).sum(-1)) / (2 * HALF) + eps)
    u = x * inv[..., None]
    y = (u * k_weight.float()).to(torch.bfloat16).float()
    angle = positions.float()[:, None, None] * inverse_freq[:64].float()
    c, s = torch.cos(angle), torch.sin(angle)
    a, b = y[..., :64], y[..., HALF:HALF + 64]
    keys = y.clone()
    keys[..., :64], keys[..., HALF:HALF + 64] = a * c - b * s, a * s + b * c
    return keys.to(torch.bfloat16), u.to(torch.bfloat16)


def sources(keys, values) -> torch.Tensor:
    """BF16 K and V [T, hk, 512] -> the five encoded source groups [T, hk, 5, 128]."""
    cols = group_columns(keys.device)
    return torch.cat((values[..., cols], keys[..., cols[0]].unsqueeze(-2)), -2)


def encode(groups, kv_format):
    """Source groups [T, hk, 5, 128] -> codes [T, hk, 5 * 128 * bits / 8] uint8 and scales [T, hk, 5] FP32."""
    bits, variant = codec(kv_format)
    return rq.quantize_ref(groups.reshape(*groups.shape[:-2], -1), bits, variant)


def decode(codes, scales, kv_format) -> torch.Tensor:
    """Rotated-basis BF16 tiles [T, hk, 5, 128], as the kernels round them before their dot products."""
    bits, variant = codec(kv_format)
    out = rq.dequant_ref(codes, scales, bits, variant).to(torch.bfloat16)
    return out.reshape(*codes.shape[:-1], 5, 128)


def fold_queries(q, k_weight, kv_format) -> torch.Tensor:
    """RoPE'd BF16 queries [R, H, 512] -> BF16 [R, H, 4, 128]: rot(q_R), rot(q_U * w_U) in FP32, one BF16 rounding."""
    _, variant = codec(kv_format)
    cols = group_columns(q.device)
    parts = q.float()[..., cols]
    parts[..., 1:, :] = parts[..., 1:, :] * k_weight.float()[cols[1:]]
    return rq.rotate_ref(parts.reshape(*q.shape[:-1], 512), variant).to(torch.bfloat16).reshape(parts.shape)


def rotation(kv_format, *, inverse=False) -> torch.Tensor:
    """The codec's fixed 128x128 rotation applied to row vectors (x @ M), as float64 of its FP32 coefficients."""
    _, variant = codec(kv_format)
    return rq.rotate_ref(torch.eye(128), variant, inverse=inverse).double()


def attention(folded, decoded, query_positions, kv_format, *, key_count=None) -> torch.Tensor:
    """Float64 causal L1 attention: folded queries [R, H, 4, 128], decoded groups [T, hk, 5, 128] -> [R, H, 512].

    The exact algorithm the kernels implement, with their BF16 operands, in float64 (no BF16 probabilities).
    """
    total = decoded.shape[0] if key_count is None else key_count
    rows, heads = folded.shape[:2]
    g = heads // decoded.shape[1]
    keys = torch.cat((decoded[:total, :, 4:5], decoded[:total, :, 1:4]), 2).double().repeat_interleave(g, 1)
    values = decoded[:total, :, :4].double().repeat_interleave(g, 1)
    scores = torch.einsum("rhgc,khgc->hrk", folded.double(), keys)
    mask = torch.arange(total)[None, :] <= query_positions[:, None]
    p = torch.softmax(scores.masked_fill(~mask[None], float("-inf")), -1)
    rotated = torch.einsum("hrk,khgc->rhgc", p, values)
    natural = rotated @ rotation(kv_format, inverse=True)
    out = torch.empty((rows, heads, 512), dtype=torch.float64)
    out[..., group_columns()] = natural
    return out


def oracle(q, keys, values, query_positions) -> torch.Tensor:
    """Float64 causal attention of the BF16 path's exact operands (scale 1): [R, H, 512]."""
    total = keys.shape[0]
    g = q.shape[1] // keys.shape[1]
    k = keys.double().repeat_interleave(g, 1)
    v = values.double().repeat_interleave(g, 1)
    scores = torch.einsum("rhd,khd->hrk", q.double(), k)
    mask = torch.arange(total)[None, :] <= query_positions[:, None]
    return torch.einsum("hrk,khd->rhd", torch.softmax(scores.masked_fill(~mask[None], float("-inf")), -1), v)


def effective_kv(decoded, k_weight, kv_format):
    """Natural-basis float64 K~ and V~ [T, hk, 512] the folded L1 scores and values stand for."""
    cols = group_columns()
    natural = decoded.double() @ rotation(kv_format, inverse=True)
    values = torch.empty((*decoded.shape[:2], 512), dtype=torch.float64)
    values[..., cols] = natural[..., :4, :]
    keys = values * k_weight.double()
    keys[..., cols[0]] = natural[..., 4, :]
    return keys, values


def quantization_bound(q, keys, values, decoded, k_weight, folded, query_positions, kv_format) -> torch.Tensor:
    """A derived per-(row, head) bound on |L1 kernel output - oracle(q, keys, values)|.

    With every visible score perturbed by at most delta, softmax weights change by a factor in
    [exp(-2 delta), exp(2 delta)], so sum |p~ - p| <= exp(2 delta) - 1 and the output moves by at most
    max |V~ - V| + (exp(2 delta) - 1) max |V|. delta holds the exact score change q . (K - K~) plus the folded
    query's BF16 rounding (2^-9 relative per coordinate, doubled for margin). The kernel's own BF16
    probabilities and output add attention_test's within_bf16 allowance, 2^-7 max |V~|.
    """
    k_eff, v_eff = effective_kv(decoded, k_weight, kv_format)
    total = keys.shape[0]
    g = q.shape[1] // keys.shape[1]
    mask = torch.arange(total)[None, :] <= query_positions[:, None]                  # [R, T]
    dk = (keys.double() - k_eff).repeat_interleave(g, 1)
    shift = torch.einsum("rhd,khd->rhk", q.double(), dk).abs()
    stored = torch.cat((decoded[:, :, 4:5], decoded[:, :, 1:4]), 2).double().abs().repeat_interleave(g, 1)
    fold = 2.0 ** -8 * torch.einsum("rhgc,khgc->rhk", folded.double().abs(), stored)
    delta = torch.where(mask[:, None, :], shift + fold, 0.0).amax(-1)                # [R, H]
    seen = mask.any(0)
    error = (values.double() - v_eff)[seen].abs().amax()
    vmax = values.double()[seen].abs().amax()
    return error + torch.expm1(2 * delta) * vmax + 2.0 ** -7 * v_eff[seen].abs().amax()
