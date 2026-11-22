"""TensorFold-owned DS41 decode fusions are bitwise their unfused compositions (CUDA, or CPU under TRITON_INTERPRET=1):
rope_qdq == attention_qdq(apply_rope), route_local == route_topk + Target.moe's former EP mapping, add_halves ==
a.float() + b.float()."""

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels import band, quant_rope as q, router
from tensorfold.families.deepseek_v4.cuda.kernels.rope_qdq import rope_qdq
from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET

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


@pytest.mark.parametrize("rows", [1, 7, 32, 300])
@pytest.mark.parametrize("first", [0, 192])
def test_route_local_is_route_topk_plus_the_ep_mapping(rows, first):
    torch.manual_seed(rows + first)
    logits = torch.randn(rows, 384, device=DEVICE) * 3
    logits[0, :9] = logits[0, 0]                               # ties pick the lowest expert id
    bias = torch.randn(384, device=DEVICE) * 0.1
    assert_local_routes(logits, bias, 6, first)


def assert_local_routes(logits, bias, top_k, first, count=None):
    if count is None:
        count = logits.shape[1] // 2
    p, ids = router.route_topk(logits, bias, top_k, 1.5)
    local = ids.to(torch.int32) - first
    mine = (local >= 0) & (local < count)
    want_ids = torch.where(mine, local, torch.zeros_like(local))
    want_w = torch.where(mine, p, torch.zeros_like(p))
    got_ids, got_w = band.route_local(logits, bias, top_k, 1.5, first, count)
    assert torch.equal(got_ids, want_ids) and torch.equal(bits(got_w), bits(want_w))


@pytest.mark.parametrize("top_k", [1, 6, 8])
def test_route_local_ties_cross_warps_and_expert_groups(top_k):
    boundary = 192
    logits = torch.full((4, 2 * boundary), -32.0, device=DEVICE)
    logits[0, boundary - 4:boundary + 5] = 20.0
    logits[1, [3, 31, 32, 63, 64, 160, 191, 192, 255, 256, 383]] = 21.0
    logits[2].zero_()
    logits[3].fill_(-128.0)  # softplus rounds to zero
    bias = torch.zeros(2 * boundary, device=DEVICE)
    for first in (0, boundary):
        assert_local_routes(logits, bias, top_k, first)
    negative = torch.full_like(bias, -8.0)
    negative[boundary - 5:boundary + 5] = torch.tensor(
        [-2.0, -0.125, -(2.0**-130), -(2.0**-149), -0.0,
         0.0, 2.0**-149, 2.0**-130, -1.0, -0.125], device=DEVICE)
    for first in (0, boundary):
        assert_local_routes(logits[3:], negative, top_k, first)


def test_route_local_preserves_exhausted_and_padded_infinity_ties():
    logits = torch.full((3, 17), -128.0, device=DEVICE)
    logits[0, 0] = 8.0
    logits[1, 8] = 20.0
    logits[2, 16] = 21.0
    bias = torch.full((17,), float("-inf"), device=DEVICE)
    for first in (0, 8, 16):
        assert_local_routes(logits, bias, 8, first)
    bias[8] = 0.0
    for first in (0, 8, 16):
        assert_local_routes(logits, bias, 8, first)


@pytest.mark.skipif(INTERPRET, reason="Triton 3.2 interpreter uses NumPy NaN-propagating maximum")
@pytest.mark.parametrize("experts", [384, 512])
def test_route_local_preserves_native_nonfinite_selection(experts):
    logits = torch.zeros((4, experts), device=DEVICE)
    logits[0, 3:15] = float('inf')
    logits[1, 23:31] = float('nan')
    logits[2].fill_(float('-inf'))
    logits[3, :8] = 32.0
    bias = torch.zeros(experts, device=DEVICE)
    bias[1:7] = float('nan')
    bias[7:12] = float('-inf')
    all_nan = torch.full_like(bias, float('nan'))
    for first in (0, experts // 2):
        assert_local_routes(logits, bias, 6, first)
        assert_local_routes(logits, all_nan, 6, first)
    # Expose the padded expert index (384) or the missing-index sentinel
    # (512). Ordinary EP halves would discard both before weights are visible.
    assert_local_routes(logits, all_nan, 6, experts - 1, count=2)


def test_add_halves_is_the_fp32_sum():
    a, b = (torch.randn(33, 5120, device=DEVICE) * 100).half(), torch.randn(33, 5120, device=DEVICE).half()
    assert torch.equal(bits(band.add_halves(a, b)), bits(a.float() + b.float()))
