"""TensorFold-owned DS41 decode fusions are bitwise their unfused compositions (CUDA, or CPU under TRITON_INTERPRET=1):
rope_qdq == attention_qdq(apply_rope), route_local == route_topk + Target.moe's former EP mapping, add_halves ==
a.float() + b.float()."""

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels import band, quant_rope as q, router
from tensorfold.families.deepseek_v4.cuda.kernels.fp8_software import (
    fp8_e4m3fn_bits_to_fp32_bitcast,
    fp32_to_fp8_e4m3fn_bits,
    round_fp32_to_e4m3fn_value,
)
from tensorfold.families.deepseek_v4.cuda.kernels.rope_qdq import _normalize_fp8_group, rope_qdq
from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET, jit, tl

DEVICE = "cpu" if INTERPRET else "cuda"
pytestmark = pytest.mark.skipif(not INTERPRET and not torch.cuda.is_available(), reason="CUDA or TRITON_INTERPRET")


def bits(x):
    return x.contiguous().view(-1).view(torch.int16 if x.element_size() == 2 else torch.int32)


@pytest.mark.parametrize("d,heads,group,fp4,inverse,compressed", [
    (512, 1, 128, False, False, False), (512, 1, 128, False, False, True), (512, 8, 128, False, True, True),
    (128, 4, 32, True, False, True), (128, 4, 32, True, False, False)])
def test_rope_qdq_is_the_composition(d, heads, group, fp4, inverse, compressed):
    torch.manual_seed(d + heads)
    table = q.rope_table(16384, compressed=compressed, device=DEVICE)
    x = (torch.randn(9, heads, d, device=DEVICE) * 3).half()
    x[0] = 0                                                   # all-zero groups keep their minimum scale
    positions = torch.tensor([0, 1, 7, 100, 4095, 16383, 16384, 40000, 65535], dtype=torch.int64, device=DEVICE)
    expected = q.attention_qdq(q.apply_rope(x, positions, table, inverse=inverse), fp4=fp4, group=group)
    assert torch.equal(bits(rope_qdq(x, positions, table, inverse=inverse, fp4=fp4, group=group)), bits(expected))


@jit
def _compare_fp8_widened_values(halves, scales, old, new, exact, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.program_id(1)
    value = tl.load(halves + col).to(tl.float32)
    scale = tl.load(scales + row)
    normalized = tl.div_rn(value, scale)
    reciprocal_normalized = _normalize_fp8_group(value, scale)
    # Check finite-source division bits before rounding can hide differences.
    # Exceptional sources are compared below through the actual quantizer.
    finite = (value.to(tl.uint32, bitcast=True) & 0x7FFFFFFF) < 0x7F800000
    same = normalized.to(tl.uint32, bitcast=True) == reciprocal_normalized.to(tl.uint32, bitcast=True)
    tl.store(exact + row * WIDTH + col, (~finite) | same)
    tl.store(old + row * WIDTH + col, fp8_e4m3fn_bits_to_fp32_bitcast(fp32_to_fp8_e4m3fn_bits(normalized)))
    tl.store(new + row * WIDTH + col, round_fp32_to_e4m3fn_value(reciprocal_normalized))


@pytest.mark.skipif(INTERPRET, reason="Native exhaustive FP16 input and exceptional-word comparison")
def test_fp8_widened_rounding_matches_all_scaled_half_words():
    width, block = 65536, 256
    words = torch.arange(-width // 2, width // 2, device=DEVICE, dtype=torch.int32).to(torch.int16).view(torch.float16)
    # Finite group maxima produce exponents in [-22, 8]. Include the scale
    # produced when an exceptional input reaches the group maximum.
    scales = torch.tensor([2.0**e for e in range(-22, 9)] + [float("inf")], device=DEVICE, dtype=torch.float32)
    old = torch.empty((scales.numel(), width), device=DEVICE, dtype=torch.float32)
    new = torch.empty_like(old)
    exact = torch.empty_like(old, dtype=torch.bool)
    _compare_fp8_widened_values[(width // block, scales.numel())](
        words, scales, old, new, exact, WIDTH=width, BLOCK=block, num_warps=4, enable_fp_fusion=False)
    assert exact.all().item()
    assert torch.equal(bits(old), bits(new))


@pytest.mark.skipif(INTERPRET, reason="CUDA graph replay required")
@pytest.mark.parametrize("rows,heads,inverse,compressed", [
    (1, 8, True, False), (8, 1, False, True), (32, 8, True, True), (128, 1, False, False)])
def test_rope_fp8_direct_rounding_matches_composition_over_replay(rows, heads, inverse, compressed):
    rng = torch.Generator(device=DEVICE).manual_seed(6070 + rows)
    x = torch.randn((rows, heads, 512), device=DEVICE, generator=rng).half()
    x[..., 128:256].mul_(2.0**-15)
    x[..., 256:384].mul_(128.0)
    x[0, 0, :7] = torch.tensor([0.0, -0.0, 2.0**-24, -2.0**-24, 65504.0, -448.0, 448.0], device=DEVICE)
    table = q.rope_table(compressed=compressed, device=DEVICE)
    positions = 16383 - torch.arange(rows, dtype=torch.int64, device=DEVICE)
    rope_qdq(x, positions, table, inverse=inverse)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = rope_qdq(x, positions, table, inverse=inverse)
    for _ in range(3):
        graph.replay()
        expected = q.attention_qdq(q.apply_rope(x, positions, table, inverse=inverse))
        assert torch.equal(bits(actual), bits(expected))
        positions.add_(1)
        x.neg_()


@pytest.mark.parametrize("rows", [1, 7, 32, 300])
@pytest.mark.parametrize("first", [0, 192])
def test_route_local_is_route_topk_plus_the_ep_mapping(rows, first):
    torch.manual_seed(rows + first)
    logits = torch.randn(rows, 384, device=DEVICE) * 3
    logits[0, :9] = logits[0, 0]                               # ties pick the lowest expert id
    bias = torch.randn(384, device=DEVICE) * 0.1
    p, ids = router.route_topk(logits, bias, 6, 1.5)
    local = ids.to(torch.int32) - first
    mine = (local >= 0) & (local < 192)
    want_ids = torch.where(mine, local, torch.zeros_like(local))
    want_w = torch.where(mine, p.float(), torch.zeros_like(p, dtype=torch.float32))
    got_ids, got_w = band.route_local(logits, bias, 6, 1.5, first, 192)
    assert torch.equal(got_ids, want_ids) and torch.equal(bits(got_w), bits(want_w))


def test_add_halves_is_the_fp32_sum():
    a, b = (torch.randn(33, 5120, device=DEVICE) * 100).half(), torch.randn(33, 5120, device=DEVICE).half()
    assert torch.equal(bits(band.add_halves(a, b)), bits(a.float() + b.float()))
