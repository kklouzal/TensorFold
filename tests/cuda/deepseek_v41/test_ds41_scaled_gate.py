"""Native checks for the lossless gate storage and small-batch projection."""

from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels.band import GATE_ROWS
from tensorfold.families.deepseek_v4.cuda.kernels.mhc import fp32_projection
from tensorfold.families.deepseek_v4.cuda.weights import Loader, _pack_router_gate

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("per_expert", [False, True])
def test_small_router_batches_keep_original_bits(per_expert):
    generator = torch.Generator(device="cuda").manual_seed(4191)
    weight = torch.randint(-128, 128, (4, 5120), generator=generator, device="cuda").float() / 2048
    if per_expert:
        weight[-1] *= 0.25
        weight[-1, 0] = 2.0 ** -34
    weight[0, 0] = -0.0
    weight = weight.bfloat16()
    packed, inverse = _pack_router_gate(weight)
    assert packed.dtype == torch.float16
    assert isinstance(inverse, torch.Tensor if per_expert else float)
    scale = inverse[:, None] if per_expert else inverse
    assert torch.equal((packed.float() * scale).view(torch.int32), weight.float().view(torch.int32))
    metadata = SimpleNamespace(shape=tuple(weight.shape), ggml_type=30)
    raw = weight.cpu().view(torch.int16).numpy().tobytes()
    shards = SimpleNamespace(tensors={"gate": metadata}, raw=lambda name: (metadata, raw))
    host_packed, host_inverse = Loader(shards, 0, weight.device, None).prepared_router_gate("gate")
    assert host_packed.device == weight.device
    assert torch.equal(host_packed.view(torch.int16), packed.view(torch.int16))
    if per_expert:
        assert torch.equal(host_inverse, inverse)
    else:
        assert host_inverse == inverse

    x = torch.randn(GATE_ROWS, 5120, generator=generator, dtype=torch.float16, device="cuda")
    x[:, :6] = torch.tensor([65504, -65504, 2 ** -24, -(2 ** -24), 0.0, -0.0], device="cuda")
    for rows in (1, 4, 6, 8, GATE_ROWS):
        current = x[:rows]
        got = fp32_projection(current, packed, inverse_scale=inverse)
        expected = fp32_projection(current, weight)
        assert torch.equal(got.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_router_keeps_unsupported_storage(dtype):
    weight = torch.tensor([[1, 2 ** -30], [1, 0]], device="cuda", dtype=dtype)
    packed, inverse = _pack_router_gate(weight)
    assert packed is weight
    assert inverse is None
