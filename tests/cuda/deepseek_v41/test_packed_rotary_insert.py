"""The joint writer preserves existing packed pages and the RoPE store boundary."""

import os

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels import mu_packed as packed
from tensorfold.families.deepseek_v4.cuda.kernels.quant_rope import apply_rope, rope_table

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
    reason="CUDA or Triton interpreter required",
)


@pytest.mark.parametrize("ratio", [1, 2])
def test_joint_writer_preserves_both_carriers(ratio):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device).manual_seed(4214)
    positions = torch.tensor([0, 1, 62, 63, 64, 65, 66, 67, 192, 1, 129, -1], device=device)
    rows = len(positions)
    requests = torch.tensor([0] * 9 + [1, 1, -1], dtype=torch.int32, device=device)
    valid = torch.tensor([1] * 6 + [0, 1, 1, 1, 1, 0], dtype=torch.bool, device=device)
    table = torch.tensor([[2, 0, 4, -1], [3, 1, -1, -1]], dtype=torch.int32, device=device)
    rope = rope_table(max_length=64, compressed=True, device=device)
    latent = torch.randn(rows, 512, generator=generator, device=device, dtype=torch.float16)
    keys = torch.randn(rows, 128, generator=generator, device=device, dtype=torch.float16)
    for values in (latent, keys):
        values[-3, -64:-60] = torch.tensor([-0.0, 2.0 ** -24, 0.75, -0.25], device=device)
        values[3, -32:] *= 2.0 ** -18
    layout = packed.PackedLayout({2: ratio, 8: 1}, 64)
    actual = torch.full((5, layout.page_bytes), 0xC3, dtype=torch.uint8, device=device)
    reference = actual.clone()
    start = (positions - (ratio - 1)).clamp_min(0)

    def separate():
        for values, compressed in ((keys, False), (latent, True)):
            packed.insert_rows(reference, apply_rope(values, start, rope), positions, valid, requests, table,
                               layout=layout, layer=2, compressed=compressed)

    def fused():
        packed.rotate_insert_rows(actual, latent, keys, positions, valid, requests, table, rope,
                                  layout=layout, layer=2)

    separate()
    fused()
    assert torch.equal(actual, reference)
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            fused()
        latent.neg_()
        keys.mul_(0.5)
        valid[0] = False
        reference.fill_(0x87)
        actual.fill_(0x87)
        separate()
        graph.replay()
        assert torch.equal(actual, reference)
