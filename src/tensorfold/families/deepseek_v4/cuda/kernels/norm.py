# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Provenance: 1Cat-vLLM 4d57473db67eb77a13018d179e4d95169e82044f
#   vllm/models/deepseek_v41/norm.py (blob 9f32f42bdfa6c0e107cc681ab1597a17fa1c48e4)
# TensorFold changes (kernel arithmetic verbatim):
# - @triton.jit -> triton_utils.jit: the same JITFunction; launches add the SM70 Triton 3.2 profile options
#   (ptx_version=83, needed with CUDA 12.9 ptxas). Kernel arithmetic unchanged.
# - vllm.triton_utils -> triton_utils.
# - rms_norm uses on_triton_device(x) (identical in compiled runs; CPU only under TRITON_INTERPRET).
# - Independent rows use the same kernel for decode and prefill.
"""One-launch FP32 RMS arithmetic for V4.1's FP16 rows."""

import torch

from .triton_utils import jit, on_triton_device, tl, triton

RMS_WIDTHS = (128, 512, 1280, 5120)
# Leave room for the masked tail of the largest row tile in 32-bit offsets.
RMS_MAX_ELEMENTS = (1 << 31) - 8192


@jit
def _short_rms(x, weight, out, H: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    at = tl.arange(0, BLOCK)
    value = tl.load(x + row * H + at, at < H, 0).to(tl.float32)
    variance = tl.sum(value * value, 0) / H
    result = value * tl.rsqrt(variance + EPS) * tl.load(weight + at, at < H, 0)
    tl.store(out + row * H + at, result, at < H)


def rms_norm(x, weight, eps):
    if (
        x.ndim == 2
        and x.dtype == torch.float16
        and x.shape[1] in RMS_WIDTHS
        and 1 <= x.numel() <= RMS_MAX_ELEMENTS
        and x.is_contiguous()
        and weight.shape == (x.shape[1],)
        and weight.dtype == torch.float32
        and weight.device == x.device
        and weight.is_contiguous()
        and on_triton_device(x)
    ):
        output = torch.empty_like(x)
        _short_rms[(x.shape[0],)](
            x,
            weight,
            output,
            H=x.shape[1],
            EPS=eps,
            BLOCK=triton.next_power_of_2(x.shape[1]),
            num_warps=4,
            enable_fp_fusion=False,
        )
        return output
    values = x.float()
    return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps) * weight).to(x.dtype)
