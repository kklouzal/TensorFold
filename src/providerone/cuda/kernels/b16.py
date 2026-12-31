"""A BF16 checkpoint matrix as the families' row-invariant BF16 matmuls take it (GLM EXL3 and Flash Next NVFP4)."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class B16:
    """A BF16 matrix [n, k] as the checkpoint stores it."""

    weight: torch.Tensor      # [n, k] bf16, contiguous
    n: int
    k: int

    def nbytes(self) -> int:
        return self.weight.numel() * self.weight.element_size()


def make_b16(weight: torch.Tensor) -> B16:
    w = weight.to(torch.bfloat16).contiguous()
    return B16(w, int(w.shape[0]), int(w.shape[1]))
