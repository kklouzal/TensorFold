"""Random dmv13 planes for the DeepSeek-V4.1 kernels' tests, and the weights a ds41_dense Group multiplies."""

import torch

from providerone.cuda.sm70 import ds41_dense as dense


def planes(fmt, n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    p = dense.Planes(fmt, n, k, "cuda")
    p.codes.random_(0, 256, generator=g)
    scale = p.scale.view(torch.float16)
    if fmt == dense.Q8:
        scale.copy_((torch.rand(scale.shape, generator=g, device="cuda") + 0.1) * 4e-4)
    else:
        p.high.random_(0, 256, generator=g)
        s = (torch.rand(scale.numel() // 2, generator=g, device="cuda") + 0.1) * 3e-3
        scale.copy_(torch.stack((s, -16 * s), 1).flatten())       # a step's FP16 scale and minus its min
    return p


def weights(g):
    """FP64 weights as dense_rows multiplies them: dense_rows of the identity."""
    parts = []
    for first in range(0, g.k, 32):
        eye = torch.zeros(32, g.k, dtype=torch.float16, device="cuda")
        eye[torch.arange(32), first + torch.arange(32)] = 1
        parts.append([o.double() for o in g(eye)])
    return [torch.cat(p) for p in zip(*parts)]        # [k, n]
