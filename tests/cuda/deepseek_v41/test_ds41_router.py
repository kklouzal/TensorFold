"""ds41_gate.Router: the fused DS41 decode router (gate projection, sqrt-softplus scores, biased top-k, local map,
usage counts) on one SM70 GPU.

Contracts checked: every row's logits / routes are independent of M (1..64); logits lie
within the summation's rounding bound of the FP64 product (adverse magnitudes); routes and weights are the documented
selection over the kernel's own logits (torch FP32 ops, bitwise); ties pick the lowest expert; NaN rows route nowhere;
usage counts and arrival counters across CUDA graph replays; a near-tie key pair is ordered by its FP64 sum.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 CUDA required")

E, K, TOP, SCALE = 384, 5120, 6, 1.5
U = 2.0 ** -24


@pytest.fixture(scope="module")
def ops():
    from tensorfold.cuda.sm70 import ds41_gate
    ds41_gate.prepare()
    return ds41_gate


def operands(seed, rows=64):
    g = torch.Generator(device="cuda").manual_seed(seed)
    # Wide per-element magnitudes (FP16 normal range) and a near-zero-mean gate: cancellation-heavy sums.
    x = (torch.randn(rows, K, generator=g, device="cuda")
         * torch.exp2(torch.randint(-12, 12, (rows, K), generator=g, device="cuda").float())).clamp(-6e4, 6e4).half()
    gate = (torch.randn(E, K, generator=g, device="cuda") * 0.02).bfloat16()
    bias = torch.randn(E, generator=g, device="cuda") * 0.05
    return x, gate, bias


def reference_routes(logits, bias, top_k, scale, first, count, placement=None):
    """The documented selection over given FP32 logits: torch FP32 scores (expf / log1pf / sqrtf), FP64 keys, IEEE
    FP32 weights."""
    score = torch.where(logits > 20, logits, torch.log1p(torch.exp(logits))).sqrt()
    order = torch.sort(score.double() + bias.double(), dim=-1, descending=True, stable=True).indices[:, :top_k]
    values = score.gather(1, order)
    total = torch.zeros_like(values[:, 0])
    for s in range(top_k):
        total = total + values[:, s]
    weights = values / (total[:, None] + 1e-20) * scale
    if placement is None:
        local = order - first
        mine = (local >= 0) & (local < count)
    else:
        local = placement[order].long()
        mine = local >= 0
    return torch.where(mine, local, 0).int(), torch.where(mine, weights, 0.0), order


def test_router_rows_do_not_depend_on_m(ops):
    x, gate, bias = operands(1)
    router = ops.Router("cuda")
    alone = [router(x[r:r + 1], gate, bias, TOP, SCALE, 0, 192) for r in range(64)]
    for m in range(1, 65):
        local, weights, logits = router(x[:m], gate, bias, TOP, SCALE, 0, 192)
        for r in range(m):
            assert torch.equal(logits[r], alone[r][2][0]), (m, r)
            assert torch.equal(local[r], alone[r][0][0]) and torch.equal(weights[r], alone[r][1][0])
    assert not router.counters.any()


@pytest.mark.parametrize("seed", (2, 3))
def test_router_logits_within_rounding_bound_of_fp64(ops, seed):
    """Per lane two FMA chains of four exact products (3 roundings) and their sum (1), a 32-lane tree (5), the FP64
    chunk sum rounded once (1): |error| <= 10 u sum |x w| to first order (11 u checked)."""
    x, gate, bias = operands(seed)
    _, _, logits = ops.Router("cuda")(x, gate, bias, TOP, SCALE, 0, 192)
    exact = x.double() @ gate.double().T
    scale = x.double().abs() @ gate.double().abs().T
    assert ((logits.double() - exact).abs() <= 11 * U * scale + 1e-300).all()


@pytest.mark.parametrize("placed", (False, True))
@pytest.mark.parametrize("top_k", (6, 8))
def test_router_routes_are_the_selection_over_its_logits(ops, placed, top_k):
    x, gate, bias = operands(4 + top_k)
    x[0].zero_()                    # every logit 0: the keys differ by the bias alone
    first, count = 96, 96
    placement = None
    if placed:
        placement = torch.full((E,), -1, dtype=torch.int32, device="cuda")
        placement[(7 + 3 * torch.arange(count, device="cuda")) % E] = torch.arange(count, dtype=torch.int32,
                                                                                      device="cuda")
    local, weights, logits = ops.Router("cuda")(x, gate, bias, top_k, SCALE, first, count, expert_to_local=placement)
    want_local, want_weights, _ = reference_routes(logits, bias, top_k, SCALE, first, count, placement)
    assert torch.equal(local, want_local) and torch.equal(weights, want_weights)
    # all keys equal (zero row, zero bias): the lowest expert ids, in order
    tie_local, _, tie = ops.Router("cuda")(x[:1], gate, torch.zeros_like(bias), top_k, SCALE, 0, E)
    assert not tie.any() and torch.equal(tie_local[0], torch.arange(top_k, dtype=torch.int32, device="cuda"))


def test_router_nan_rows_route_nowhere(ops):
    x, gate, bias = operands(9, rows=8)
    x[3, 17] = float("nan")
    usage = torch.zeros(2, E, dtype=torch.int64, device="cuda")
    flag = torch.ones((), dtype=torch.int64, device="cuda")
    local, weights, logits = ops.Router("cuda")(x, gate, bias, TOP, SCALE, 0, E, expert_counts=usage,
                                                expert_sample=flag)
    assert logits[3].isnan().all() and not weights[3].any() and not local[3].any()
    want_local, want_weights, order = reference_routes(logits[[0, 1, 2, 4, 5, 6, 7]], bias, TOP, SCALE, 0, E)
    assert torch.equal(local[[0, 1, 2, 4, 5, 6, 7]], want_local)
    assert torch.equal(weights[[0, 1, 2, 4, 5, 6, 7]], want_weights)
    assert torch.equal(usage[0].cpu(), torch.bincount(order.flatten().cpu(), minlength=E)) and not usage[1].any()


@pytest.mark.parametrize("rows", (1, 6, 16, 33, 64))
def test_router_counts_and_counters_across_graph_replays(ops, rows):
    x, gate, bias = operands(20 + rows, rows=rows)
    first, count, scratch = 192, 192, 32
    router = ops.Router("cuda")
    usage = torch.zeros(2, 40, E, dtype=torch.int64, device="cuda")
    layer = usage[:, 17]
    flag = torch.zeros((), dtype=torch.int64, device="cuda")
    slots = torch.full((rows + 8,), scratch, dtype=torch.int32, device="cuda")

    def launch():
        return router(x, gate, bias, TOP, SCALE, first, count, expert_counts=layer, expert_sample=flag,
                      req_slot=slots, scratch_slot=scratch)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        local, weights, logits = launch()
    expected = usage.clone()
    g = torch.Generator(device="cuda").manual_seed(rows)
    for phase in (1, 0, 2, 2, 1):
        x.copy_((torch.randn(rows, K, generator=g, device="cuda") * 2).half())
        row_slots = torch.randint(-1, scratch + 1, (rows,), generator=g, device="cuda").int()
        slots[:rows].copy_(row_slots)
        flag.fill_(phase)
        graph.replay()
        torch.cuda.synchronize()
        want_local, want_weights, order = reference_routes(logits, bias, TOP, SCALE, first, count)
        assert torch.equal(local, want_local) and torch.equal(weights, want_weights)
        eager = ops.Router("cuda")(x, gate, bias, TOP, SCALE, first, count)
        assert torch.equal(eager[2], logits) and torch.equal(eager[0], local)
        if phase:
            live = (row_slots >= 0) & (row_slots < scratch)
            expected[phase - 1, 17] += torch.bincount(order[live].flatten(), minlength=E)
        assert torch.equal(usage, expected)
        assert not router.counters.any()


def test_router_orders_keys_by_their_fp64_sum(ops):
    """A zero row gives every expert the same score s; bias 2**-30 on expert 1 vanishes in FP32 (s + b rounds to s)
    but not in FP64, so expert 1 ranks first, then the remaining ties by id."""
    x = torch.zeros(1, K, dtype=torch.float16, device="cuda")
    gate = torch.zeros(E, K, dtype=torch.bfloat16, device="cuda")
    bias = torch.zeros(E, device="cuda")
    bias[1] = 2.0 ** -30
    score = torch.log1p(torch.exp(torch.zeros(1, device="cuda"))).sqrt()
    assert torch.equal(score + bias[1], score)
    local, weights, _ = ops.Router("cuda")(x, gate, bias, TOP, SCALE, 0, E)
    assert local[0].tolist() == [1, 0, 2, 3, 4, 5]
    total = torch.zeros_like(score)
    for _ in range(TOP):
        total = total + score
    assert torch.equal(weights[0], (score / (total + 1e-20) * SCALE).expand(TOP))
