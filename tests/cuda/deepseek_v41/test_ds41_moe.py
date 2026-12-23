"""ds41_moe (a layer's router, shared expert and routed experts in one launch) against the separate launches: the same routes
and route rows bit for bit, the shared expert's rows as close to the FP64 result, for every pair of expert types and row count
band; rows that do not depend on their batch; replayed graphs with usage counts; refused operands.

As a script: OUTPUT.json gets the microseconds of both forms of ``Target.moe`` in captured graphs."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from test_ds41_shared_fork import EXPERTS, HIDDEN, INTER, layer_and_target, pytestmark  # noqa: F401

KINDS = (16, 17, 29)


def rows_of(count, seed):
    x = torch.randn(count, HIDDEN, generator=torch.Generator().manual_seed(seed)) * 0.5
    return (x * (1 + torch.arange(count)[:, None] % 3)).half().cuda()


def separate(owner, layer, x, step=None):
    """What ``_mixture`` returns, by the launches it replaces."""
    from tensorfold.cuda.sm70 import onecat_ds41

    local, weights = owner._route(layer, x, step)
    rows = owner.route_experts.partials(x, local, weights, layer.exp_gate, layer.exp_up, layer.exp_down, layer.gate_up_type,
                                        layer.down_type, layer.down_left)
    return rows, owner._linear(onecat_ds41.shared_swiglu(*layer.sh_gu(x)), layer.sh_down), weights


def exact_shared(layer, x):
    gate, up, down = (p.restore(torch.empty(p.shape, dtype=torch.float16, device="cuda")).double()
                      for p in (*layer.sh_gu.members, *layer.sh_down.members))
    g, u = (x.double() @ gate.T).clamp(max=10), (x.double() @ up.T).clamp(-10, 10)
    return (torch.sigmoid(g) * g * u) @ down.T


@pytest.mark.parametrize("down", KINDS)
@pytest.mark.parametrize("gate", KINDS)
def test_the_separate_launches_routes_and_rows(gate, down):
    layer, owner = layer_and_target(gate, down, shared=INTER, seed=gate + 3 * down)
    was = now = 0.0
    for count in (1, 2, 3, 5, 6, 8, 9, 16, 23, 24, 33, 48, 64):
        x = rows_of(count, count)
        assert owner._mixes(layer, x)
        rows, shared, weights = (t.clone() for t in owner._mixture(layer, x, None))      # the next call reuses the first
        old_rows, old_shared, old_weights = separate(owner, layer, x)
        live = (weights != 0).flatten()
        assert torch.equal(weights, old_weights) and bool(live.any() or count < 3)
        assert torch.equal(rows[live], old_rows[live]), count
        want = exact_shared(layer, x)
        errors = [((s.double() - want).norm(dim=1) / want.norm(dim=1)).square().mean().item() for s in (old_shared, shared)]
        assert torch.isfinite(shared).all() and errors[1] <= 1.3 * errors[0], (count, errors)
        was, now = was + errors[0], now + errors[1]
        for t in {0, count // 2, count - 1}:
            alone = owner._mixture(layer, x[t:t + 1].clone(), None)
            on = alone[2].flatten() != 0
            assert torch.equal(alone[1][0], shared[t]) and torch.equal(alone[0][on], rows[6 * t:6 * t + 6][on]), (count, t)
        for _ in range(10):     # whichever warps take the work
            again = owner._mixture(layer, x, None)
            assert torch.equal(again[1], shared) and torch.equal(again[0][live], rows[live])
    print(f"\ntypes {gate} {down}: the shared rows' mean square relative error {was / 13:.3g} -> {now / 13:.3g}")
    assert now <= 1.05 * was


def test_a_replayed_graph_follows_its_rows_and_counts_their_routes():
    layer, owner = layer_and_target(29, 17, shared=INTER, seed=11)
    owner.slots = 6
    owner.expert_usage = SimpleNamespace(counts=torch.zeros(2, 3, EXPERTS, dtype=torch.int64, device="cuda"))
    ints = lambda *v: torch.tensor(v, dtype=torch.int32, device="cuda")
    step = SimpleNamespace(expert_sample=torch.tensor([2], device="cuda"), spec=object(), single_token_slots=False,
                           req_slot=ints(4, 0, 5, 2), token_req=ints(0, 0, 0, 1, 2, 3, -1, -1))        # 5: the scratch slot
    x = rows_of(8, 1)
    owner._mixture(layer, x, step)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = owner._mixture(layer, x, step)
    for seed in range(2, 6):
        x.copy_(rows_of(8, seed))
        owner.expert_usage.counts.zero_()
        want = [t.clone() for t in separate(owner, layer, x, step)]
        counts = owner.expert_usage.counts.clone()
        owner.expert_usage.counts.zero_()
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        live = (want[2] != 0).flatten()
        assert torch.equal(got[2], want[2]) and torch.equal(got[0][live], want[0][live])
        assert torch.equal(got[1], owner._mixture(layer, x, None)[1])
        assert torch.equal(owner.expert_usage.counts, 5 * counts) and int(counts.sum()) == 5 * 6
    assert owner.meeting.item() % 1024 == 0


def test_refuses_what_it_cannot_serve():
    layer, owner = layer_and_target(16, 29, shared=INTER, seed=2)
    router = (layer.gate, layer.gate_bias, layer.gate_shift, 1.5, 0, 192, layer.expert_to_local)
    banks = (layer.exp_gate, layer.exp_up, layer.exp_down, 16, 29, 0)
    shared, x = (*layer.sh_gu.members, *layer.sh_down.members), rows_of(2, 1)
    owner.mixture(x, router, banks, shared)
    for bad, match in (((x.float(), router, banks, shared), "x must be"), ((x[:, :4096], router, banks, shared), "x must be"),
                       ((rows_of(65, 1), router, banks, shared), "tokens"),
                       ((x, router, (*banks[:3], 16, 17, 0), shared), "down"),
                       ((x, (layer.gate[:, :64], *router[1:]), banks, shared), "gate"),
                       ((x, router, banks, (shared[0], shared[2], shared[1])), "Q5_K planes")):
        with pytest.raises(RuntimeError, match=match):
            owner.mixture(*bad)
    small, _ = layer_and_target(16, 29, seed=2)
    with pytest.raises(RuntimeError, match="Q5_K planes"):
        owner.mixture(x, router, banks, (*small.sh_gu.members, *small.sh_down.members))


def bench(path):
    """Target.moe without its cross-rank sum: the separate launches, the shared expert's beside the others, and the one."""
    result = {"device": torch.cuda.get_device_name(), "us": []}
    for kinds in ((29, 29), (16, 29), (16, 16)):
        layer, owner = layer_and_target(*kinds, shared=INTER, seed=1)
        owner._branch_sum = lambda *parts: parts
        for count in (1, 2, 3, 5, 6, 8, 12, 16, 24, 32, 40, 48, 64):
            graphs, x = {}, rows_of(count, count)
            for name, mixes in (("separate", False), ("one", True)):
                owner._mixes = lambda *_, mixes=mixes: mixes
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    owner.moe(layer, x)
                stream.synchronize()
                graphs[name] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[name], stream=stream):
                    for _ in range(16):
                        owner.moe(layer, x)
            times = {name: [] for name in graphs}
            for turn in range(14):
                for name in (graphs if turn % 2 else reversed(graphs)):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(), graphs[name].replay(), b.record(), b.synchronize()
                    times[name].append(a.elapsed_time(b) * 1e3 / 16)
            result["us"].append({"kinds": kinds, "rows": count, **{n: round(sorted(t)[7], 2) for n, t in times.items()}})
            print(result["us"][-1], flush=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    bench(sys.argv[1])
