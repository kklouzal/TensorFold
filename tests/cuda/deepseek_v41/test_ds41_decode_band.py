"""TensorFold-owned DS41 decode fusions are bitwise their unfused compositions (CUDA, or CPU under TRITON_INTERPRET=1):
rope_qdq == attention_qdq(apply_rope), route_local == route_topk + Target.moe's former EP mapping, add_halves ==
a.float() + b.float()."""

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.expert_usage import ExpertUsage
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
    p, ids = router.route_topk(logits, bias, 6, 1.5)
    local = ids.to(torch.int32) - first
    mine = (local >= 0) & (local < 192)
    want_ids = torch.where(mine, local, torch.zeros_like(local))
    want_w = torch.where(mine, p.float(), torch.zeros_like(p, dtype=torch.float32))
    got_ids, got_w = band.route_local(logits, bias, 6, 1.5, first, 192)
    assert torch.equal(got_ids, want_ids) and torch.equal(bits(got_w), bits(want_w))


@pytest.mark.skipif(INTERPRET, reason="CUDA graph replay required")
@pytest.mark.parametrize("placed", [False, True])
def test_route_local_counts_global_choices_across_graph_replays(placed):
    rng = torch.Generator(device=DEVICE).manual_seed(71)
    logits = torch.randn(8, 384, generator=rng, device=DEVICE) * 3
    logits[0].zero_()  # ties pick the smallest logical IDs regardless of this rank's placement
    bias = torch.zeros(384, device=DEVICE)
    p, ids = router.route_topk(logits, bias, 6, 1.5)
    first, count = 96, 96
    placement = None
    local = ids.to(torch.int32) - first
    if placed:
        placement = torch.full((384,), -1, dtype=torch.int32, device=DEVICE)
        expert_ids = (7 + 3 * torch.arange(count, device=DEVICE)) % 384
        placement[expert_ids] = torch.arange(count, dtype=torch.int32, device=DEVICE)
        local = placement[ids]
    mine = (local >= 0) & (local < count)
    want_ids = torch.where(mine, local, 0)
    want_weights = torch.where(mine, p, 0.0)
    baseline_ids, baseline_weights = band.route_local(logits, bias, 6, 1.5, first, count,
                                                      expert_to_local=placement)
    assert torch.equal(baseline_ids, want_ids)
    assert torch.equal(bits(baseline_weights), bits(want_weights))

    usage = ExpertUsage(DEVICE)
    layer = 17
    usage.counts[0, layer - 1, 0] = 19
    expected = usage.counts.cpu()
    global_ids = ids.cpu()
    flag = torch.zeros((), dtype=torch.int64, device=DEVICE)
    scratch = 32
    slots = torch.full((8,), scratch, dtype=torch.int32, device=DEVICE)

    def launch(req_slot):
        return band.route_local(logits, bias, 6, 1.5, first, count, expert_to_local=placement,
                                expert_counts=usage.counts[:, layer], expert_sample=flag,
                                req_slot=req_slot, scratch_slot=scratch)

    flag.fill_(1)
    eager_ids, eager_weights = launch(None)
    expected[0, layer] += torch.bincount(global_ids.flatten(), minlength=384)
    assert torch.equal(usage.counts.cpu(), expected)
    assert torch.equal(eager_ids, baseline_ids)
    assert torch.equal(bits(eager_weights), bits(baseline_weights))

    flag.zero_()
    launch(slots)  # warm the exact graph specialization with sampling disabled
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got_ids, got_weights = launch(slots)

    for phase, row_slots in (
        (1, [0, 3, scratch, scratch, -1, scratch, scratch, scratch]),
        (0, [0, 3, 5, 6, 7, 11, 12, 13]),
        (2, [scratch, scratch, 4, 8, 2, scratch, scratch, scratch]),
        (2, [5, scratch, scratch, scratch, 4, 6, scratch, 7]),
    ):
        flag.fill_(phase)
        slots.copy_(torch.tensor(row_slots, dtype=slots.dtype, device=DEVICE))
        graph.replay()
        if phase:
            live = torch.tensor([0 <= slot < scratch for slot in row_slots])
            expected[phase - 1, layer] += torch.bincount(global_ids[live].flatten(), minlength=384)
        assert torch.equal(usage.counts.cpu(), expected)
        assert torch.equal(got_ids, baseline_ids)
        assert torch.equal(bits(got_weights), bits(baseline_weights))


def test_raw_c1_owner_round_uses_positive_global_route_and_prompt_flag():
    logits = torch.full((1, 384), -12.0, device=DEVICE)
    logits[0, 4:10] = torch.arange(1, 7, dtype=torch.float32, device=DEVICE)
    logits[0, 0] = 8.0
    bias = torch.zeros(384, device=DEVICE)
    slots = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    phase = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    for owner in (0, 1, 2, 3):
        first, count = owner * 96, 96
        placement = torch.full((384,), -1, dtype=torch.int32, device=DEVICE)
        placement[first:first + count] = torch.arange(count, dtype=torch.int32, device=DEVICE)
        affected = torch.zeros(384, dtype=torch.uint8, device=DEVICE)
        if owner in (0, 1):
            placement[96 - first], placement[first] = 0, -1
            affected[[0, 96]] = 1
        old = band.route_local(logits, bias, 6, 1.5, first, count, expert_to_local=placement)
        for prompt, slot in ((0, 0), (1, 0), (0, 32)):
            slots.fill_(slot)
            phase.fill_(prompt)
            local, weights, round_owner = band.route_local(
                logits, bias, 6, 1.5, first, count, expert_to_local=placement,
                req_slot=slots, scratch_slot=32, affected=affected, round_routed=phase,
            )
            assert torch.equal(local, old[0]) and torch.equal(bits(weights), bits(old[1]))
            assert round_owner.tolist() == [int(prompt or slot == 32 or owner not in (0, 1))]

    # Force a moved logical ID into the top-k with its unbiased score rounded to zero.
    logits[0, 0] = -1000.0
    bias[0] = 99.0
    affected[0] = 1
    slots.zero_()
    _, _, round_owner = band.route_local(logits, bias, 6, 1.5, 0, 96, req_slot=slots, scratch_slot=32,
                                         affected=affected, round_routed=phase)
    assert round_owner.tolist() == [1]


def test_add_halves_is_the_fp32_sum():
    a, b = (torch.randn(33, 5120, device=DEVICE) * 100).half(), torch.randn(33, 5120, device=DEVICE).half()
    assert torch.equal(bits(band.add_halves(a, b)), bits(a.float() + b.float()))
