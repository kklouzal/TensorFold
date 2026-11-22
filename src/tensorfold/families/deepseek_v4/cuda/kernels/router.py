# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Provenance: 1Cat-vLLM 4d57473db67eb77a13018d179e4d95169e82044f
#   vllm/model_executor/kernels/mhc/deepseek_v41_router.py (blob 983db097ea2acd0cc1dc867785edadd562f73bc9)
# TensorFold changes (arithmetic verbatim):
# - @triton.jit -> triton_utils.jit: the same JITFunction; launches add the SM70 Triton 3.2 profile options
#   (ptx_version=83, needed with CUDA 12.9 ptxas). Kernel arithmetic unchanged.
# - vllm.triton_utils -> triton_utils.
# - Triton 3.2 rewrites: none.
"""Fused V4.1 router epilogue: sqrt(softplus) scores, biased top-k, renormalize."""

import torch

from .triton_utils import jit, tl, triton


@jit
def _route(
    logits,
    bias,
    vision_bias,
    image,
    probs,
    ids,
    E: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    MIXED: tl.constexpr,
    PACKED: tl.constexpr,
):
    t = tl.program_id(0)
    e = tl.arange(0, BLOCK)
    valid = e < E
    g = tl.load(logits + t * E + e, valid, 0.0)
    # softplus as in torch (threshold 20), then sqrt.
    soft = tl.where(g > 20.0, g, tl.log(1.0 + tl.exp(tl.minimum(g, 20.0))))
    score = tl.sqrt(soft)
    if MIXED:
        bias = tl.where(tl.load(image + t), vision_bias, bias)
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
    index = t * K + k
    if PACKED:
        tl.store(ids + 2 * index, chosen, k < K)
        tl.store(ids + 2 * index + 1, out.to(tl.int32, bitcast=True), k < K)
    else:
        tl.store(probs + index, out, k < K)
        tl.store(ids + index, chosen.to(tl.int64), k < K)


def route_topk(logits, bias, top_k=6, scale=1.5):
    tokens, experts = logits.shape
    if logits.dtype != torch.float32 or bias.dtype != torch.float32 or top_k > 8:
        raise ValueError("V4.1 fused routing requires FP32 logits/bias, top_k<=8")
    probs = torch.empty(tokens, top_k, dtype=torch.float32, device=logits.device)
    ids = torch.empty(tokens, top_k, dtype=torch.int64, device=logits.device)
    if tokens:
        _route[(tokens,)](
            logits.contiguous(),
            bias,
            None,
            None,
            probs,
            ids,
            E=experts,
            K=top_k,
            SCALE=scale,
            BLOCK=triton.next_power_of_2(experts),
            MIXED=False,
            PACKED=False,
            num_warps=4,
        )
    return probs, ids


def route_packet(logits, bias, top_k, scale, *, image=None, vision_bias=None):
    """Pack each global expert ID with the exact FP32 weight bits for one integer all-gather."""
    tokens, experts = logits.shape
    if (
        logits.dtype != torch.float32 or bias.dtype != torch.float32 or not 1 <= top_k <= min(experts, 8)
        or bias.shape != (experts,) or bias.device != logits.device or not bias.is_contiguous()
    ):
        raise ValueError("V4.1 routing needs FP32 logits/bias and up to eight valid routes")
    if image is not None and (
        image.shape != (tokens,) or image.dtype != torch.bool or not image.is_contiguous()
        or vision_bias is None or vision_bias.shape != bias.shape or vision_bias.dtype != torch.float32
        or image.device != logits.device or vision_bias.device != logits.device or not vision_bias.is_contiguous()
    ):
        raise ValueError("V4.1 mixed routing needs a contiguous row mask and a matching FP32 vision bias")
    packet = torch.empty(tokens, top_k, 2, dtype=torch.int32, device=logits.device)
    if tokens:
        _route[(tokens,)](
            logits.contiguous(), bias, vision_bias, image, None, packet, E=experts, K=top_k, SCALE=scale,
            BLOCK=triton.next_power_of_2(experts), MIXED=image is not None, PACKED=True, num_warps=4,
        )
    return packet


@jit
def _localize_packet(packet, ids, weights, first, count, N, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = index < N
    local = tl.load(packet + 2 * index, active, 0) - first
    weight = tl.load(packet + 2 * index + 1, active, 0).to(tl.float32, bitcast=True)
    mine = (local >= 0) & (local < count)
    tl.store(ids + index, tl.where(mine, local, 0), active)
    tl.store(weights + index, tl.where(mine, weight, 0.0), active)


def localize_packet(packet, first, count):
    """Apply the receiving EP half's mapping after the global routes arrive."""
    tokens, top_k, width = packet.shape
    if width != 2 or packet.dtype != torch.int32 or not packet.is_contiguous():
        raise ValueError("V4.1 route packets must be contiguous int32 [tokens, top_k, 2]")
    ids = torch.empty(tokens, top_k, dtype=torch.int32, device=packet.device)
    weights = torch.empty(tokens, top_k, dtype=torch.float32, device=packet.device)
    n = tokens * top_k
    if n:
        _localize_packet[(triton.cdiv(n, 256),)](packet, ids, weights, first, count, n, BLOCK=256)
    return ids, weights
