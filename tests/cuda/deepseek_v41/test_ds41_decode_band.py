"""ProviderOne-owned DS41 decode fusions are bitwise their unfused compositions (CUDA, or CPU under TRITON_INTERPRET=1):
rope_qdq == attention_qdq(apply_rope), route_local == route_topk + Target.moe's former EP mapping, add_halves ==
a.float() + b.float(), add_terms == NumPy's FP32 sum in order, rounded once, draft_tap == the former tap expression (CUDA ATen's mean)."""

import pytest
import torch

from providerone.families.deepseek_v4.cuda.expert_usage import ExpertUsage
from providerone.families.deepseek_v4.cuda.kernels import band, quant_rope as q, router
from providerone.families.deepseek_v4.cuda.kernels.rope_qdq import rope_qdq
from providerone.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET

DEVICE = "cpu" if INTERPRET else "cuda"
pytestmark = pytest.mark.skipif(not INTERPRET and not torch.cuda.is_available(), reason="CUDA or TRITON_INTERPRET")


def bits(x):
    return x.contiguous().view(-1).view(torch.int16 if x.element_size() == 2 else torch.int32)


@pytest.mark.parametrize("d,heads,group,fp4,inverse,compressed", [
    (512, 1, 128, False, False, False), (512, 1, 128, False, False, True), (512, 8, 128, False, True, True),
    (512, 1, 32, False, False, False), (512, 1, 32, False, False, True), (512, 8, 32, False, True, True),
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


def _verify_counting_inputs():
    """Two layouts of the same 12 rows: four verify lanes of three rows (slots 0, scratch, 3, -1; one row without a
    request), and the decode graph's one row per request (slot per row). Returns the shared pieces and both layouts'
    live rows."""
    rng = torch.Generator(device=DEVICE).manual_seed(29)
    logits = torch.randn(12, 384, generator=rng, device=DEVICE) * 3
    bias = torch.zeros(384, device=DEVICE)
    scratch = 9
    lanes = [0, scratch, 3, -1]
    req_slot = torch.tensor(lanes + [scratch] * 8, dtype=torch.int32, device=DEVICE)
    token_req = torch.arange(4, dtype=torch.int32, device=DEVICE).repeat_interleave(3)
    token_req[2] = -1                                   # no request: never counted, whatever req_slot[0] holds
    verify_live = [r >= 0 and 0 <= lanes[r] < scratch for r in token_req.tolist()]
    row_slot = torch.tensor([0, scratch, 3, -1, 7, 8, scratch, 2, 1, 4, 5, 6] + [scratch] * 8,
                            dtype=torch.int32, device=DEVICE)
    graph_live = [0 <= slot < scratch for slot in row_slot.tolist()[:12]]
    return logits, bias, scratch, req_slot, token_req, verify_live, row_slot, graph_live


@pytest.mark.parametrize("phase", [0, 1, 2])
def test_route_local_counts_only_live_rows_of_verify_and_decode_layouts(phase):
    """A drafted verify frame masks by req_slot[token_req[row]] (its padding lanes and request-less rows never count);
    the decode graph's req_slot[row] and an unmasked eager step count as before; routes and weights never change."""
    logits, bias, scratch, req_slot, token_req, verify_live, row_slot, graph_live = _verify_counting_inputs()
    _, ids = router.route_topk(logits, bias, 6, 1.5)
    global_ids = ids.cpu()
    baseline = band.route_local(logits, bias, 6, 1.5, 96, 96)
    counts = torch.zeros((2, 40, 384), dtype=torch.int64, device=DEVICE)
    expected = counts.cpu().clone()  # a CPU tensor's .cpu() is itself
    flag = torch.full((), phase, dtype=torch.int64, device=DEVICE)
    layer = 5
    for slots, rows, live in ((req_slot, token_req, verify_live), (row_slot, None, graph_live),
                              (None, None, [True] * 12)):
        got = band.route_local(logits, bias, 6, 1.5, 96, 96, expert_counts=counts[:, layer], expert_sample=flag,
                               req_slot=slots, token_req=rows, scratch_slot=scratch)
        if phase:
            expected[phase - 1, layer] += torch.bincount(global_ids[torch.tensor(live)].flatten(), minlength=384)
        assert torch.equal(counts.cpu(), expected)
        assert torch.equal(got[0], baseline[0]) and torch.equal(bits(got[1]), bits(baseline[1]))
    with pytest.raises(ValueError, match="token_req"):
        band.route_local(logits, bias, 6, 1.5, 96, 96, expert_counts=counts[:, layer], expert_sample=flag,
                         token_req=token_req, scratch_slot=scratch)


@pytest.mark.skipif(INTERPRET, reason="CUDA graph replay required")
def test_route_local_verify_mask_follows_replayed_slots_and_flag():
    """The captured verify layout (as SpecShape's step: fixed token_req, slots and flag rewritten between replays)."""
    logits, bias, scratch, req_slot, token_req, _, _, _ = _verify_counting_inputs()
    _, ids = router.route_topk(logits, bias, 6, 1.5)
    global_ids = ids.cpu()
    counts = torch.zeros((2, 40, 384), dtype=torch.int64, device=DEVICE)
    expected = counts.cpu().clone()  # a CPU tensor's .cpu() is itself
    flag = torch.zeros((), dtype=torch.int64, device=DEVICE)
    slots = torch.full_like(req_slot, scratch)

    def launch():
        return band.route_local(logits, bias, 6, 1.5, 96, 96, expert_counts=counts[:, 3], expert_sample=flag,
                                req_slot=slots, token_req=token_req, scratch_slot=scratch)

    baseline = launch()           # warm the specialization; scratch lanes only, flag off
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = launch()
    rows = token_req.cpu().tolist()
    for value, lanes in ((2, [0, scratch, 3, -1]), (0, [1, 2, 3, 4]), (2, [scratch, 6, scratch, 2]),
                         (2, [scratch] * 4)):
        flag.fill_(value)
        slots[:4].copy_(torch.tensor(lanes, dtype=slots.dtype, device=DEVICE))
        graph.replay()
        if value:
            live = torch.tensor([r >= 0 and 0 <= lanes[r] < scratch for r in rows])
            expected[1, 3] += torch.bincount(global_ids[live].flatten(), minlength=384)
        assert torch.equal(counts.cpu(), expected)
        assert torch.equal(got[0], baseline[0]) and torch.equal(bits(got[1]), bits(baseline[1]))


@pytest.mark.skipif(INTERPRET, reason="pinned snapshots and the copy stream need CUDA")
def test_expert_usage_snapshots_are_deltas_and_never_reset_the_counters():
    """A snapshot lands through the private copy stream as the growth since the previous one; counts added after
    the request belong to the next snapshot; the serving counters only grow (no reset on the serving stream)."""
    usage = ExpertUsage(DEVICE)
    usage.counts[0, 1, 5] += 3
    usage.counts[1, 39, 383] += 7
    assert usage.request_snapshot() and not usage.request_snapshot()
    usage.counts[0, 1, 5] += 2                       # after the request on the same stream: next snapshot
    usage.synchronize_snapshot()
    first = usage.poll_snapshot()
    assert first[0, 1, 5] == 3 and first[1, 39, 383] == 7 and int(first.sum()) == 10
    assert usage.poll_snapshot() is None              # nothing pending
    assert usage.counts[0, 1, 5].item() == 5
    assert usage.request_snapshot()
    usage.synchronize_snapshot()
    second = usage.poll_snapshot()
    assert second[0, 1, 5] == 2 and int(second.sum()) == 2


def test_add_halves_is_the_fp32_sum():
    a, b = (torch.randn(33, 5120, device=DEVICE) * 100).half(), torch.randn(33, 5120, device=DEVICE).half()
    a[0, :4] = torch.tensor([65504.0, 2.0**-24, -0.0, 1.0])
    b[0, :4] = torch.tensor([65504.0, 2.0**-24, -0.0, 2.0**-11])          # overflow, subnormals, -0, a tie
    assert torch.equal(bits(band.add_halves(a, b)), bits(a.float() + b.float()))
    for refused in (dict(out=torch.empty(32, 5120, device=DEVICE)), dict(out=torch.empty(33, 5121, device=DEVICE)),
                    dict(out=torch.empty(33, 5120, dtype=torch.float64, device=DEVICE))):
        with pytest.raises(ValueError, match="add_halves writes"):
            band.add_halves(a, b, **refused)


@pytest.mark.parametrize("rows", (81, 127))
def test_add_terms_sums_the_rows_with_a_weight_in_order(rows):
    """Against NumPy: the FP32 sum of a row's terms in the order of k, then of the shared row, an eighth of it rounded once.
    The other terms' rows are not read into it (here NaN and infinities), and rows without a route are the shared ones."""
    import numpy as np

    g = torch.Generator().manual_seed(rows)
    terms = (torch.randn(rows * 6, 5120, generator=g) * torch.logspace(-6, 4, 5120)).clamp(-60000, 60000).half()
    shared = torch.randn(rows, 5120, generator=g).half()
    weights = torch.rand(rows, 6, generator=g) * (torch.rand(rows, 6, generator=g) < 0.5)
    weights[0], weights[1] = 0, 1
    unused = (weights == 0).flatten()
    terms[unused] = torch.tensor([float("nan"), float("inf"), float("-inf"), 7.0]).half().repeat(1280)
    total = np.zeros((rows, 5120), np.float32)
    for k in range(6):
        total += np.where((weights[:, k:k + 1] != 0).numpy(), terms.view(rows, 6, 5120)[:, k].numpy(), np.float32(0))
    total += shared.numpy()
    got = band.add_terms(terms.to(DEVICE), weights.to(DEVICE), shared.to(DEVICE), 1 / 8)
    assert got.dtype == torch.float16 and np.array_equal(got.cpu().numpy(), (total / np.float32(8)).astype(np.float16))
    with pytest.raises(ValueError, match="add_terms requires"):
        band.add_terms(terms[1:].to(DEVICE), weights.to(DEVICE), shared.to(DEVICE), 1)


@pytest.mark.skipif(INTERPRET, reason="the contract is CUDA ATen's mean reduction")
@pytest.mark.parametrize("tokens,rows", [(6, 6), (48, 48), (5, 3), (64, 40)])
def test_draft_tap_is_the_former_tap_expression(tokens, rows):
    torch.manual_seed(tokens + rows)
    h = 5120
    hidden = torch.randn(tokens, 4, h, device=DEVICE) * torch.logspace(-9, 7, h, device=DEVICE)  # inf/subnormal FP16
    hidden[0, :, :64] = -0.0
    hidden[-1, 1:, 64:128] = 0.0
    tap_rows = torch.randint(0, tokens, (rows,), device=DEVICE)
    out = torch.full((rows, 3 * h), float("nan"), dtype=torch.float16, device=DEVICE)
    band.draft_tap(hidden, tap_rows, out[:, h:2 * h])
    want = hidden.index_select(0, tap_rows).mean(1).mul_(2.0 ** -6).half()
    assert torch.equal(bits(out[:, h:2 * h]), bits(want))
    assert bool(out[:, :h].isnan().all()) and bool(out[:, 2 * h:].isnan().all())


@pytest.mark.parametrize("skipped", [0, 100])
@pytest.mark.parametrize("sharded", [False, True])
def test_layers_with_draft_taps_write_each_layer_column(sharded, skipped):
    """Target.layers_with_draft_taps wiring (draft_tap per crossed tap layer, its own column; the sharded path's
    gather of the owners' rows; rows of the whole step, of which the first ``skipped`` ran no further): exact
    small-integer residuals, so any reduction order gives the same bits."""
    from types import SimpleNamespace

    from providerone.families.deepseek_v4.cuda.target import DRAFT_TAP_LAYERS, Shard, Target

    h, tokens = 1024, 6
    target = Target.__new__(Target)
    target.w = SimpleNamespace(layers=[SimpleNamespace(index=i, engram_wkv=None) for i in range(40)])
    target.g = SimpleNamespace(hidden=h)
    target.device = torch.empty(0, device=DEVICE).device  # the indexed device (cuda:N); units: two per layer, 80

    def layers(st, stop, marks=None):     # each unit adds one to the residual: every tap column differs
        st["hidden"] += stop - st["next"]
        st["next"] = stop

    target.layers = layers
    shard = Shard.of(64, 0, 8) if sharded else None      # rank 0 owns rows [0, 8) of 64
    local = shard.rows if sharded else tokens
    target.c = SimpleNamespace(world=SimpleNamespace(all_gather=lambda tap, out: out.copy_(tap.expand_as(out))))
    hidden = torch.randint(-64, 64, (local, 4, h), device=DEVICE).float()
    st = {"next": 70, "hidden": hidden.clone(), "shard": shard, "skipped": skipped}
    rows = torch.tensor([5, 0, 3], device=DEVICE)
    out = torch.full((3, len(DRAFT_TAP_LAYERS) * h), float("nan"), dtype=torch.float16, device=DEVICE)
    target.layers_with_draft_taps(st, 80, rows + skipped, out)
    assert st["next"] == 80
    for column, layer in enumerate(DRAFT_TAP_LAYERS):
        want = (hidden + (2 * layer - 70)).index_select(0, rows).mean(1).mul_(2.0 ** -6).half()
        assert torch.equal(bits(out[:, column * h:(column + 1) * h]), bits(want))


def test_spec_valid_is_the_mask_expression():
    torch.manual_seed(5)
    num_reqs, scratch, rows = 6, 7, 5
    valid = torch.rand(num_reqs * rows + 3, device=DEVICE) > 0.2
    req = torch.arange(num_reqs, dtype=torch.int32, device=DEVICE).repeat_interleave(rows)
    req = torch.cat((req, torch.tensor([-1, num_reqs, 2], dtype=torch.int32, device=DEVICE)))
    req_slot = torch.tensor([0, 7, 3, -1, 6, 8, 7, 7], dtype=torch.int32, device=DEVICE)
    got = band.spec_valid(valid, req, req_slot, num_reqs, scratch)
    slot = req_slot.index_select(0, req.clamp(0, num_reqs - 1))
    want = valid & (req >= 0) & (req < num_reqs) & (slot >= 0) & (slot < scratch)
    assert got.dtype == torch.bool and torch.equal(got, want)


@pytest.mark.parametrize("routed_dtype", (torch.float16, torch.float32))
@pytest.mark.parametrize("tokens", (81, 1025, 1031, 1032))
def test_add_halves_scales_rounds_once_and_zeroes_the_rows_behind(tokens, routed_dtype):
    """The send buffer of a prompt's experts (``Collectives.scatter_sum_pair``) against NumPy's FP32 arithmetic and FP16
    rounding: an eighth of the routed plus the shared rows, rounded once, and +0 up to a multiple of eight rows."""
    import numpy as np

    g = torch.Generator().manual_seed(tokens)
    sizes = torch.logspace(-7, 4.5, 5120)
    routed = (torch.randn(tokens, 5120, generator=g) * sizes).clamp(-65504, 65504).to(routed_dtype)
    shared = (torch.randn(tokens, 5120, generator=g) * sizes.flip(0)).clamp(-65504, 65504).half()
    least, ulp = 2.0**-24, 2.0**-10
    # Twice the largest FP16; both zeros; cancellation; scaled ties to even at 1, at the least normal number, between
    # the subnormals and at half the least one; and the first value above such a half.
    routed[0, :9] = torch.tensor([65504.0, -0.0, -0.0, least, 8.0, 8.0, 2.0**-11, 2.0**-21, 2.0**-22])
    shared[0, :9] = torch.tensor([65504.0, -0.0, 0.0, -least, 4 * ulp, 12 * ulp, 2.0**-22, 2.0**-22, 0.0])
    shared[1, :2] = torch.tensor([2.0**-22, -(2.0**-22)])
    routed[1, :2] = torch.tensor([least, -least])
    rows = -(-tokens // 8) * 8
    want = np.zeros((rows, 5120), np.float16)
    total = routed.numpy().astype(np.float32) + shared.numpy().astype(np.float32)
    want[:tokens] = (total / np.float32(8)).astype(np.float16)
    assert want[0, :9].tolist() == [16376.0, 0.0, 0.0, 0.0, 1.0, 1 + 2 * ulp, 2.0**-14, 2 * least, 0.0]
    assert want[1, :2].tolist() == [least, -least] and np.isfinite(want).all()
    out = torch.full((rows, 5120), float("nan"), dtype=torch.float16, device=DEVICE)
    assert band.add_halves(routed.to(DEVICE), shared.to(DEVICE), out=out, scale=1 / 8) is out
    assert np.array_equal(out.cpu().numpy().view(np.uint16), want.view(np.uint16))
