"""Graph-capturable proposal embeddings owned by one installed DSpark head."""

from __future__ import annotations

import torch

from . import dspark_weights as dw
from .kernels.triton_utils import jit, tl, triton


@jit
def _assemble_rows(anchors, noise, out, HIDDEN: tl.constexpr, TOKENS: tl.constexpr, BLOCK: tl.constexpr):
    request = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    anchor = tl.load(anchors + request * HIDDEN + columns)
    fixed = tl.load(noise + columns)
    dst = out + request * TOKENS * HIDDEN + columns
    tl.store(dst, anchor)
    for row in tl.static_range(1, TOKENS):
        tl.store(dst + row * HIDDEN, fixed)


class ProposalEmbedding:
    """Retain the installed target's single NOISE row for all graph replays: whole (FP16, ``target_embed``) and this rank's
    part of it (FP32, ``target_terms``: the operand of the embedding's cross-rank sum).

    Prepare on the lane stream before graph capture. Every rank must install the same policy.
    The target returns owned rows. The head owner must keep this object alive until all
    captures and queued reads retire and order other streams after preparation.
    """

    def __init__(self, target_embed, target_terms, device: torch.device):
        if device.type != "cuda":
            raise ValueError("installed DSpark proposal embeddings require a CUDA target")
        self._sources = {}              # dtype -> (the target's lookup, its NOISE row's raw words)
        with torch.inference_mode():
            for dtype, words, lookup in ((torch.float16, torch.int16, target_embed), (torch.float32, torch.int32, target_terms)):
                noise = lookup(torch.full((1,), dw.NOISE, device=device, dtype=torch.int64))
                self._check_rows(noise, 1, device, dtype)
                self._sources[dtype] = lookup, noise.view(words)

    @staticmethod
    def _check_rows(rows, count, device, dtype):
        if (rows.dtype != dtype or rows.device != device or rows.shape != (count, dw.HIDDEN)
                or not rows.is_contiguous()):
            raise ValueError("the installed target embedding must return contiguous CUDA FP16 (its terms FP32) [T, 5120]")

    def __call__(self, anchors, dtype=torch.float16):
        """[B * 5, 5120]: every request's anchor row and four NOISE rows, whole as FP16, this rank's part of them as FP32."""
        lookup, noise = self._sources[dtype]
        if (anchors.dtype != torch.int64 or anchors.ndim != 1 or not anchors.is_contiguous()
                or anchors.device != noise.device or not 1 <= anchors.numel() <= 65535 // dw.BLOCK):
            raise ValueError("DSpark proposal anchors must be a nonempty contiguous CUDA int64 vector on the head device")
        count = anchors.numel()
        rows = lookup(anchors)
        self._check_rows(rows, count, anchors.device, dtype)
        out = torch.empty((count * dw.BLOCK, dw.HIDDEN), device=anchors.device, dtype=dtype)
        block = 512
        # Copy raw words so the assembler preserves signed zeros and every other code.
        _assemble_rows[(count, triton.cdiv(dw.HIDDEN, block))](
            rows.view(noise.dtype), noise, out.view(noise.dtype), dw.HIDDEN, dw.BLOCK, block, num_warps=4)
        return out
