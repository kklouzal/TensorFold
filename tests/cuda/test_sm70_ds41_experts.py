"""DeepSeek-V4.1 single-launch decode experts (ds41_experts) on real checkpoint bytes.

Checked: the sum of a token's rows is as close to the FP64 result as the separate launches' (ds41_decode_moe.experts, whose
activations carry the same INT8 rounding) for every pair of gate/up and down types and rank slice; a route's row does not
depend on the routes beside it; dropped routes write nothing; a captured CUDA graph replays new routing; two EP groups that both
hold some experts compute each route once, by the split whose busier group has the least work; bad operands are refused
before a launch.

``python test_sm70_ds41_experts.py OUTPUT.json [SKEW [KEEP]]`` times the launch. SKEW: the spread (sigma) of the experts' lognormal
popularity; 0, the default, draws all alike, which hardly ever gives an expert more than four routes. 1.25 gives as many
units, and as many beyond an expert's first, as rows drawn from a server's decode history do (4 to 5% at 32 rows). KEEP: the share of the routes that have a weight, 1 by default.
``python test_sm70_ds41_experts.py fit OUTPUT.json ...`` fits the time of a unit and of a route, the group split's prices, to
such files. They need several SKEWs, or units and routes grow alike, and several KEEPs, or routes and rows do.
``python test_sm70_ds41_experts.py counters ROWS [SKEW]`` launches each case once, outside a graph and between the
profiler's start and stop, for ``ncu --profile-from-start off``.
"""

import json
import statistics
import sys
from functools import cache, partial

import pytest
import torch

from test_sm70_ds41_decode_moe import ordered, routing
from test_sm70_onecat_ds41 import LOCAL, Carriers, bits_equal, pytestmark  # noqa: F401

KINDS = (16, 17, 29)


@pytest.fixture(scope="module")
def lane():
    from providerone.cuda.sm70 import ds41_decode_moe, ds41_experts

    separate = ds41_decode_moe.Workspace("cuda")
    return separate, ds41_experts.Workspace(separate), {kind: Carriers(kind) for kind in KINDS}


def exact(x, ids, p, weights):
    """The routes' rows [M, 6, 5120] in FP64."""
    gate, up, down = (w.double() for w in weights)
    m = x.shape[0]
    rows, experts = x.double().repeat_interleave(6, 0), ids.flatten().long()
    g = torch.einsum("rhc,rc->rh", gate[experts], rows).clamp(max=10)
    u = torch.einsum("rhc,rc->rh", up[experts], rows).clamp(-10, 10)
    h = torch.sigmoid(g) * g * u * p.double().view(-1, 1)
    return torch.einsum("roh,rh->ro", down[experts], h).view(m, 6, 5120)


def operands(lane, g, d, rank):
    _, _, carriers = lane
    (gate, up, _), (gate_ref, up_ref, _), left = carriers[g].rank(rank)
    (_, _, down), (_, _, down_ref), _ = carriers[d].rank(rank)
    return (*ordered((gate, up, down), g, d, left), g, d, left), (gate_ref, up_ref, down_ref)


@cache
def one_group():
    """The place of the experts 0 .. LOCAL - 1 for a group that holds them all."""
    from providerone.cuda.sm70.ds41_experts import placed

    return placed({expert: expert for expert in range(LOCAL)}).cuda()


def every(one, x, ids, p, banks):
    """The routes' rows of such a group."""
    return one.partials(x, ids, p, one_group(), 0, *banks)[0]


def error(rows, reference):
    return ((rows.double() - reference).norm() / reference.norm()).item()


@pytest.mark.parametrize("d", KINDS)
@pytest.mark.parametrize("g", KINDS)
def test_as_accurate_as_the_separate_launches(lane, g, d):
    separate, one, _ = lane
    generator, total = torch.Generator().manual_seed(100 * g + d), torch.zeros(2, dtype=torch.float64)
    for rank in range(4):
        banks, weights = operands(lane, g, d, rank)
        for m in (1, 2, 3, 6, 8, 16) if rank else (1, 2, 5, 6, 8, 13, 24, 32, 48, 64):
            x = (torch.randn(m, 5120, generator=generator) * (1 + m % 3)).half().cuda()
            ids, p = routing(m, generator, hot=m % 2 == 0, local_share=0.6)
            ids[0, 0], p[0, 0] = LOCAL - 1, 0.25  # the banks' last rows
            live = p != 0
            reference = exact(x, ids, p, weights).sum(1)
            old = separate.experts(x, ids, p, *banks)
            new = torch.where(live[..., None], every(one, x, ids, p, banks).view(m, 6, 5120).float(), 0.0).sum(1)
            was, now = error(old, reference), error(new, reference)
            print(f"types {g} {d} rank {rank} M{m}: relative error {was:.4g} -> {now:.4g}")
            total += torch.tensor([was, now], dtype=torch.float64).square() * int(live.sum())
            assert torch.isfinite(new).all() and now <= was * 1.1, (g, d, rank, m)
    assert total[1] <= total[0] * 1.01, total   # one small case's rounding errors are a sample of the INT8 activations'


@pytest.mark.parametrize("kind", KINDS)
def test_a_route_does_not_depend_on_the_others(lane, kind):
    _, one, _ = lane
    generator = torch.Generator().manual_seed(kind)
    banks, _ = operands(lane, kind, kind, 1)
    for m in (6, 33, 64, 65, 127):                  # from 65 rows on, in two launches
        x = torch.randn(m, 5120, generator=generator).half().cuda()
        ids, p = routing(m, generator, hot=True, local_share=0.8)
        together = every(one, x, ids, p, banks).view(m, 6, 5120).clone()
        for token in (0, m // 2, m - 1, min(m, 64) - 1):
            alone = every(one, *(t[token:token + 1].clone() for t in (x, ids, p)), banks)
            live = p[token] != 0
            assert bits_equal(alone[live], together[token][live]), (kind, m, token)
        for _ in range(20):  # whichever warps take the work
            assert bits_equal(every(one, x, ids, p, banks)[(p != 0).flatten()], together[p != 0])


def test_dropped_routes_write_nothing_and_zero_input_gives_zero(lane):
    _, one, _ = lane
    generator = torch.Generator().manual_seed(5)
    banks, _ = operands(lane, 16, 29, 3)
    x = torch.randn(9, 5120, generator=generator).half().cuda()
    ids, p = routing(9, generator)
    one.rows.fill_(7)
    rows = every(one, x, ids, p, banks).view(9, 6, 5120)
    assert (rows[p == 0] == 7).all() and (one.rows[54:] == 7).all() and not (rows[p != 0] == 7).all(-1).any()
    one.rows.fill_(7)
    assert (every(one, x, ids, torch.zeros_like(p), banks) == 7).all()
    assert not every(one, torch.zeros_like(x), ids, torch.full_like(p, 0.5), banks).any()


def test_a_graph_replays_new_routing(lane):
    _, one, _ = lane
    generator = torch.Generator().manual_seed(6)
    banks, _ = operands(lane, 17, 16, 2)
    x = torch.randn(16, 5120, generator=generator).half().cuda()
    ids, p = routing(16, generator)
    every(one, x, ids, p, banks)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rows = every(one, x, ids, p, banks)
    for hot in (True, False, True):
        fresh_ids, fresh_p = routing(16, generator, hot=hot)
        x.copy_(torch.randn(16, 5120, generator=generator).half()), ids.copy_(fresh_ids), p.copy_(fresh_p)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        replayed = rows[(p != 0).flatten()].clone()
        assert bits_equal(replayed, every(one, x, ids, p, banks)[(p != 0).flatten()])


def work(routes):
    """The launch's estimate of an expert's work (ds41_experts.cu)."""
    return 2 * -(-routes // 4) + 3 * routes


@pytest.mark.parametrize("twice", (0, 1, 2, 5))
def test_two_groups_compute_each_route_once_in_the_best_split(lane, twice):
    from providerone.cuda.sm70.ds41_experts import placed

    _, one, _ = lane
    generator = torch.Generator().manual_seed(twice)
    (gate, up, down, *kinds), _ = operands(lane, 16, 17, 2)
    names = torch.randperm(384, generator=generator)[:LOCAL].tolist()                  # the model's ids of the test's experts
    split = LOCAL // 2, LOCAL - LOCAL // 2
    held = [names[:split[0]], names[split[0]:]]
    copied = [held[1][:(twice + 1) // 2], held[0][:twice // 2]]
    both = [*copied[0], *copied[1]]
    for m in (1, 2, 3, 6, 16, 40, 64, 96):           # 96: in two launches, each with a split of its own
        for hot in (False, True):
            x = torch.randn(m, 5120, generator=generator).half().cuda()
            slots, p = routing(m, generator, hot=hot, local_share=0.9)
            whole = every(one, x, slots, p, (gate, up, down, *kinds)).clone()
            ids, routes = torch.tensor(names, dtype=torch.int32, device="cuda")[slots.long()], [0] * 384
            for expert in ids[p != 0].tolist():
                routes[expert] += 1
            fixed = [sum(work(routes[e]) for e in group if e not in both) for group in held]
            best = min(max(fixed[g] + sum(work(routes[e]) for k, e in enumerate(both) if choice >> k & 1 == g)
                           for g in (0, 1)) for choice in range(1 << twice))
            kept, seen = [], []
            for group in (0, 1):
                mine = [*held[group], *copied[group]]
                order = torch.tensor([names.index(expert) for expert in mine], device="cuda")
                place = placed({expert: slot for slot, expert in enumerate(mine)}, twice=both).cuda()
                rows, took = one.partials(x, ids, p, place, group, gate[order], up[order], down[order], *kinds)
                assert bits_equal(rows[(took != 0).flatten()], whole[(took != 0).flatten()]), (m, hot, group)
                kept.append(took.clone())
                counts = torch.bincount(ids[took != 0].long(), minlength=384).tolist()
                assert m > 64 or all(n in (0, routes[expert]) for expert, n in enumerate(counts))   # an expert is one group's
                seen.append(sum(map(work, counts)))
            assert torch.equal(kept[0] + kept[1], p) and not ((kept[0] != 0) & (kept[1] != 0)).any()
            assert m > 64 or max(seen) == best, (m, hot, seen, best)


def test_refusals(lane):
    from providerone.cuda.sm70.ds41_experts import placed

    _, one, _ = lane
    (gate, up, down, g, d, left), _ = operands(lane, 16, 16, 1)
    place = one_group()
    x = torch.zeros(2, 5120, dtype=torch.float16, device="cuda")
    ids, p = torch.zeros(2, 6, dtype=torch.int32, device="cuda"), torch.zeros(2, 6, device="cuda")
    for bad, match in (((x, ids.long(), p, place, 0, gate, up, down, g, d, left), "ids"),
                       ((x, ids, p.half(), place, 0, gate, up, down, g, d, left), "weights"),
                       ((x, ids, p, place[:-1], 0, gate, up, down, g, d, left), "place"),
                       ((x, ids, p, place, 2, gate, up, down, g, d, left), "group"),
                       ((x, ids, p, place, 0, gate, up, down, g, 29, left), "down"),
                       ((x, ids, p, place, 0, gate, up, down, 12, d, left), "12"),
                       ((x, ids, p, place, 0, gate, up, down, g, d, 32), "slice"),
                       ((x, ids, p, place, 0, gate, up[:-1], down, g, d, left), "up")):
        with pytest.raises((RuntimeError, KeyError), match=match):
            one.partials(*bad)
    for twice in (range(9), (1, 1), (LOCAL,)):
        with pytest.raises(ValueError, match="different experts"):
            placed({expert: expert for expert in range(LOCAL)}, twice)


def cases(rows, skew, calls=40, keep=1.0):
    """(types, rows, the calls of ``calls`` launches, the group's mean units and routes) by the types of gate / up and down.
    Each launch has routes of its own to 384 experts, of which the group holds half (random bytes: 0.4 GB of them, so that the
    weights come from HBM)."""
    from providerone.cuda.sm70 import ds41_decode_moe, ds41_experts

    one, local = ds41_experts.Workspace(ds41_decode_moe.Workspace("cuda")), 192
    place = ds41_experts.placed({expert: expert for expert in range(local)}).cuda(), 0
    generator = torch.Generator().manual_seed(1)
    raw = lambda *shape: torch.randint(256, shape, dtype=torch.uint8, device="cuda")
    for g, d in ((29, 29), (16, 29), (17, 29), (16, 16)):
        side = 20 * {16: 66, 17: 74, 29: 56}[g]
        banks = raw(local, 576, side), raw(local, 576, side), raw(local, 5120, {16: 150, 17: 168, 29: 132}[d]), g, d, 0
        for m in rows:
            x = torch.randn(m, 5120, generator=generator).half().cuda()
            routes, load = [], torch.zeros(2)
            for _ in range(calls):
                popular = skew * torch.randn(2 * local, generator=generator)        # a layer's; six experts a row by Gumbel
                noise = -torch.empty(m, 2 * local).exponential_(generator=generator).log()
                picks = (popular + noise).topk(6, dim=1).indices
                weights = torch.where(torch.rand(m, 6, generator=generator) < keep, 0.2, 0.0)
                counts = picks[weights != 0].bincount(minlength=2 * local)[:local]
                load += torch.stack(((counts + 3).div(4, rounding_mode="floor").sum(), counts.sum())) / calls
                routes.append((picks.int().cuda(), weights.cuda()))
            yield (g, d), m, [partial(one.partials, x, *route, *place, *banks) for route in routes], load.tolist()
        del banks


def bench(path, skew=0.0, keep=1.0):
    """us a launch of each of the ``cases``, in CUDA graphs."""
    found = []
    for types, m, calls, (units, taken) in cases((3, 6, 8, 12, 16, 24, 32, 48, 64), skew, keep=keep):
        calls[0]()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for call in calls:
                call()
        times = []
        for _ in range(11):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) * 1e3 / len(calls))
        found.append({"types": types, "rows": m, "units": round(units, 2), "routes": round(taken, 2),
                      "us": round(statistics.median(times), 2)})
        print(json.dumps(found[-1]), flush=True)
    with open(path, "w") as f:
        json.dump({"device": torch.cuda.get_device_name(), "skew": skew, "keep": keep, "launches": found}, f, indent=1)


def fit(*paths):
    """{types: us of (a launch, a row, a unit, a route)} by least squares on relative errors, and the largest of those."""
    launches, found = [case for path in paths for case in json.load(open(path))["launches"]], {}
    for types in sorted({tuple(case["types"]) for case in launches}):
        rows = [case for case in launches if tuple(case["types"]) == types]
        us = torch.tensor([case["us"] for case in rows], dtype=torch.float64)
        terms = torch.tensor([[1, case["rows"], case["units"], case["routes"]] for case in rows], dtype=torch.float64)
        terms /= us[:, None]
        prices = torch.linalg.lstsq(terms, torch.ones(len(rows), 1, dtype=torch.float64)).solution
        found[types] = prices.flatten().tolist(), float((terms @ prices - 1).abs().max())
        print(json.dumps({"types": types, **dict(zip(("launch", "row", "unit", "route"), (round(v, 3) for v in found[types][0]))),
                          "condition": round(float(torch.linalg.cond(terms / terms.norm(dim=0)))),
                          "largest relative error": round(found[types][1], 4)}), flush=True)
    return found


def counters(rows, skew=1.25):
    """The ``cases`` of one row count for a profiler: 8 launches a pair of types, in their order."""
    for types, m, calls, (units, taken) in cases((rows,), skew, calls=8):
        calls[0]()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for call in calls:
            call()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        print(json.dumps({"types": types, "rows": m, "launches": len(calls), "units": units, "routes": taken}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "counters":
        counters(int(sys.argv[2]), *map(float, sys.argv[3:]))
    elif sys.argv[1] == "fit":
        fit(*sys.argv[2:])
    else:
        bench(sys.argv[1], *map(float, sys.argv[2:]))
