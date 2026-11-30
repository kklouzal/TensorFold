"""Bitwise checks for the pinned SM70 stage-zero DSpark normalization."""

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda import dspark_stage0 as stage0
from tensorfold.families.deepseek_v4.cuda import dspark_stage0_kernels as kernels
from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET, triton


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0)
    or torch.version.git_version != stage0.SINKHORN_TORCH_GIT or INTERPRET
    or triton.__version__ != stage0.SINKHORN_TRITON_VERSION,
    reason="the exact fused reduction uses the pinned native SM70 Torch and Triton builds",
)


@pytest.mark.parametrize("block_size", [5, 7])
def test_stage0_fused_loop_preserves_float32_bits(block_size):
    eps = 1e-6
    tiny = 2 ** -149
    rng = torch.Generator(device="cuda").manual_seed(41)
    initial = torch.rand((block_size, 4, 4), device="cuda", generator=rng)
    initial[0].zero_()
    initial[1] = torch.tensor([
        [tiny, 0.0, tiny, 2 * tiny],
        [0.0, 0.0, tiny, 0.0],
        [tiny, 2 * tiny, 0.0, 0.0],
        [tiny, 0.0, 0.0, tiny],
    ], device="cuda")
    initial[2] = torch.diag(torch.tensor([1.0, 0.25, eps, eps / 8], device="cuda"))
    initial[3].fill_(0.25)
    expected = initial
    for _ in range(19):
        expected = expected / (expected.sum(-1, keepdim=True) + eps)
        expected = expected / (expected.sum(-2, keepdim=True) + eps)

    actual = torch.empty_like(initial)
    kernels._normalize_loop[(block_size,)](
        initial, actual, LOOP=19, EPSILON=eps, num_warps=1, enable_fp_fusion=False)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("block_size", [5, 7])
def test_stage0_mixes_dispatches_exact_fused_block(block_size, monkeypatch):
    launches = []
    native = kernels._normalize_loop

    class Observe:
        def __getitem__(self, grid):
            launches.append(grid)
            return native[grid]

    monkeypatch.setattr(kernels, "_normalize_loop", Observe())
    rng = torch.Generator(device="cuda").manual_seed(17)
    residual = torch.randn((block_size, 4, 5120), device="cuda", generator=rng)
    fn = torch.randn((24, 4 * 5120), device="cuda", generator=rng).mul_(0.1)
    scale = torch.tensor([0.3, 0.5, 0.7], device="cuda")
    base = torch.linspace(-20, 20, 24, device="cuda")
    expected = stage0.mixes(residual, fn, scale, base)
    actual = stage0.mixes(residual, fn, scale, base, fuse_normalization=True)
    assert launches == [(block_size,)]
    assert all(torch.equal(a.view(torch.int32), b.view(torch.int32))
               for a, b in zip(actual, expected, strict=True))
