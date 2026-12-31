"""Two projection warps retain the one-warp coefficient arithmetic bytes.

The provider's own generic gate/up kernel (taken for unaligned or cropped
banks) is the bitwise control; an FP64 oracle bounds both independently.
"""

import numpy as np
import pytest
import torch

from gguf_fixture import blocks, scalar_reference
from providerone.families.qwen4_exp.cuda.gguf_weights import GGUFDense, GGUFExperts, GGUFPacked
from providerone.gguf_file import FORMATS

pytestmark = pytest.mark.skipif(torch.cuda.get_device_capability() != (7, 0), reason="SM70 projection warps")


def assert_bits(actual, expected):
    torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)


def expert_fixture(kind, *, rows=3, dims=256, width=80, offset=16, down_kind=None, up_kind=None):
    down_kind = kind if down_kind is None else down_kind
    up_kind = kind if up_kind is None else up_kind
    experts = 2
    graw = blocks(kind, experts * width, dims, seed=411)
    uraw = blocks(up_kind, experts * width, dims, seed=412)
    block = FORMATS[down_kind][1]
    physical = -(-(offset + width) // block) * block
    draw = blocks(down_kind, experts * dims, physical, seed=413)
    packed = [GGUFPacked(torch.tensor(raw, device="cuda"), typ, raw.shape[0], k, crop)
              for raw, typ, k, crop in [(graw, kind, dims, 0), (uraw, up_kind, dims, 0),
                                        (draw, down_kind, width, offset)]]
    torch.manual_seed(414)
    shared = [GGUFDense(torch.randn(shape, device="cuda", dtype=torch.float16) * .02)
              for shape in [(width, dims), (width, dims), (dims, width)]]
    bank = GGUFExperts(*packed, shared, count=experts, width=width, dims=dims)
    x = torch.randn((rows, dims), device="cuda", dtype=torch.float16) * .1
    picks = torch.tensor([[0, 1, 2], [2, 1, 1], [1, 2, 0]], dtype=torch.int64, device="cuda")[:rows].contiguous()
    cpu = [torch.from_numpy(scalar_reference(raw, typ, columns).astype(np.float16)).double()
           for raw, typ, columns in [(graw, kind, dims), (uraw, up_kind, dims), (draw, down_kind, physical)]]
    gate, up = [value.reshape(experts, width, dims) for value in cpu[:2]]
    down = cpu[2][:, offset:offset + width].reshape(experts, dims, width)
    return bank, x, picks, (gate, up, down)


def fp64_oracle(bank, x, picks, cpu):
    result = torch.empty((*picks.shape, bank.dims), dtype=torch.float64)
    shared = [part.weight.cpu().double() for part in bank.shared]
    for row in range(x.shape[0]):
        xx = x[row].cpu().double()
        for slot, expert in enumerate(picks[row].cpu().tolist()):
            gate, up, down = shared if expert == bank.count - 1 else [part[expert] for part in cpu]
            activation = (torch.nn.functional.silu(gate @ xx) * (up @ xx)).half().double()
            result[row, slot] = down @ activation
    return result


def unaligned(part):
    """The same packed bytes at an odd address: the provider keeps its generic one-warp gate/up."""
    owner = torch.empty(part.data.numel() + 1, device="cuda", dtype=torch.uint8)
    data = owner[1:].reshape_as(part.data)
    data.copy_(part.data)
    assert data.data_ptr() % 16 == 1
    return GGUFPacked(data, part.ggml_type, part.n, part.k, part.column_offset)


def generic_control(bank):
    return GGUFExperts(unaligned(bank.gate), unaligned(bank.up), bank.down, bank.shared,
                       count=bank.count - 1, width=bank.width, dims=bank.dims)


@pytest.mark.parametrize("kind", [0, 1, 30, 8, 7, 12, 13, 20])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_projection_warps_keep_all_format_bits_signed_zeros_and_fp64_boundary(kind, dtype):
    bank, x, picks, cpu = expert_fixture(kind)
    x[0] = torch.copysign(torch.zeros_like(x[0]), x[0])
    expected = generic_control(bank).forward_blocks2w(x, picks).to(dtype)
    output = torch.empty_like(expected)
    assert bank.forward_blocks2w(x, picks.int(), output) is output
    assert_bits(output, expected)
    oracle = fp64_oracle(bank, x, picks, cpu)
    torch.testing.assert_close(output.cpu().double(), oracle, rtol=.002, atol=5e-5)
    serial = torch.cat([bank.forward_blocks2w(x[row:row + 1], picks[row:row + 1]).to(dtype)
                        for row in range(x.shape[0])])
    assert_bits(output, serial)


@pytest.fixture(scope="module", params=[(12, 12), (13, 13), (12, 13), (13, 12)])
def wide_bank(request):
    kind, up_kind = request.param
    bank, x, picks, _ = expert_fixture(kind, dims=768, down_kind=7, up_kind=up_kind)
    return bank, x.repeat(6, 1), picks.repeat(6, 1)


@pytest.mark.parametrize("rows", [1, 3, 6, 18])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_projection_warps_preserve_three_superblocks_mixed_kinds_and_row_placement(wide_bank, rows, dtype):
    bank, xx, ids = wide_bank
    x, picks = xx[:rows], ids[:rows]
    output = torch.empty((*picks.shape, bank.dims), device="cuda", dtype=dtype)
    bank.forward_blocks2w(x, picks, output)
    assert_bits(output, generic_control(bank).forward_blocks2w(x, picks).to(dtype))
    serial = torch.cat([bank.forward_blocks2w(x[row:row + 1], picks[row:row + 1]).to(dtype)
                        for row in range(rows)])
    assert_bits(output, serial)


@pytest.mark.parametrize("width", [1, 3, 5])
def test_inactive_output_pairs_still_join_the_barrier_and_invalid_routes_do_not_read_banks(width):
    bank, x, picks, _ = expert_fixture(12, width=width, down_kind=7)
    control = generic_control(bank)
    assert_bits(bank.forward_blocks2w(x, picks), control.forward_blocks2w(x, picks))
    picks[0] = torch.tensor([-1, 3, 2**40], device="cuda")
    actual = bank.forward_blocks2w(x, picks)
    assert_bits(actual, control.forward_blocks2w(x, picks))
    assert torch.isnan(actual[0]).all() and torch.isfinite(actual[1:]).all()
    with pytest.raises(RuntimeError, match="FP16 CUDA"):
        bank.forward_blocks2w(x.float(), picks)
    with pytest.raises(RuntimeError, match="contiguous"):
        bank.forward_blocks2w(x, picks[:, ::2])
    with pytest.raises(RuntimeError, match="overlap"):
        bank.forward_blocks2w(x, picks[:, :1].contiguous(), x[:, None])


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_projection_warps_capture_live_routes_with_no_retained_shared_scratch(dtype):
    bank, x, picks, _ = expert_fixture(13, down_kind=7)
    output = torch.empty((*picks.shape, bank.dims), device="cuda", dtype=dtype)
    bank.forward_blocks2w(x, picks, output)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bank.forward_blocks2w(x, picks, output)
    x.mul_(.5)
    picks.copy_(picks.roll(1, dims=1))
    graph.replay()
    torch.cuda.synchronize()
    control = generic_control(bank)
    assert_bits(output, control.forward_blocks2w(x, picks).to(dtype))
    bank.implementation = "packed_blocks2w"
    assert_bits(bank.forward(x, picks), control.forward_blocks2w(x, picks))
