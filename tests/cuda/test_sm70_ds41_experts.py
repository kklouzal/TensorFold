"""DeepSeek-V4.1 single-launch decode experts (ds41_experts) on real checkpoint bytes.

Checked: the sum of a token's rows is as close to the FP64 result as the separate launches' (ds41_decode_moe.experts, whose
activations carry the same INT8 rounding) for every pair of gate/up and down types and rank slice; a route's row does not
depend on the routes beside it; dropped routes write nothing; a captured CUDA graph replays new routing; bad ids and operands are
refused before a launch. ``python test_sm70_ds41_experts.py OUTPUT.json`` times the launch.
"""

import json
import statistics
import sys

import pytest
import torch

from test_sm70_ds41_decode_moe import pack_down_fragments, routing
from test_sm70_onecat_ds41 import LOCAL, Carriers, bits_equal, pytestmark  # noqa: F401

KINDS = (16, 17, 29)


@pytest.fixture(scope="module")
def lane():
    from tensorfold.cuda.sm70 import ds41_decode_moe, ds41_experts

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
    return (gate, up, pack_down_fragments(down, d, left, False), g, d, left), (gate_ref, up_ref, down_ref)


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
            old = separate.experts(x, ids, p, *banks, fragment_down=True)
            new = torch.where(live[..., None], one.partials(x, ids, p, *banks).view(m, 6, 5120).float(), 0.0).sum(1)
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
    for m in (6, 33, 64):
        x = torch.randn(m, 5120, generator=generator).half().cuda()
        ids, p = routing(m, generator, hot=True, local_share=0.8)
        together = one.partials(x, ids, p, *banks).view(m, 6, 5120).clone()
        for token in (0, m // 2, m - 1):
            alone = one.partials(*(t[token:token + 1].clone() for t in (x, ids, p)), *banks)
            live = p[token] != 0
            assert bits_equal(alone[live], together[token][live]), (kind, m, token)
        for _ in range(20):  # whichever warps take the work
            assert bits_equal(one.partials(x, ids, p, *banks)[(p != 0).flatten()], together[p != 0])


def test_dropped_routes_write_nothing_and_zero_input_gives_zero(lane):
    _, one, _ = lane
    generator = torch.Generator().manual_seed(5)
    banks, _ = operands(lane, 16, 29, 3)
    x = torch.randn(9, 5120, generator=generator).half().cuda()
    ids, p = routing(9, generator)
    one.rows.fill_(7)
    rows = one.partials(x, ids, p, *banks).view(9, 6, 5120)
    assert (rows[p == 0] == 7).all() and (one.rows[54:] == 7).all() and not (rows[p != 0] == 7).all(-1).any()
    one.rows.fill_(7)
    assert (one.partials(x, ids, torch.zeros_like(p), *banks) == 7).all()
    assert not one.partials(torch.zeros_like(x), ids, torch.full_like(p, 0.5), *banks).any()


def test_a_graph_replays_new_routing(lane):
    _, one, _ = lane
    generator = torch.Generator().manual_seed(6)
    banks, _ = operands(lane, 17, 16, 2)
    x = torch.randn(16, 5120, generator=generator).half().cuda()
    ids, p = routing(16, generator)
    one.partials(x, ids, p, *banks)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rows = one.partials(x, ids, p, *banks)
    for hot in (True, False, True):
        fresh_ids, fresh_p = routing(16, generator, hot=hot)
        x.copy_(torch.randn(16, 5120, generator=generator).half()), ids.copy_(fresh_ids), p.copy_(fresh_p)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        replayed = rows[(p != 0).flatten()].clone()
        assert bits_equal(replayed, one.partials(x, ids, p, *banks)[(p != 0).flatten()])


def test_refusals(lane):
    _, one, _ = lane
    (gate, up, down, g, d, left), _ = operands(lane, 16, 16, 1)
    x = torch.zeros(2, 5120, dtype=torch.float16, device="cuda")
    ids, p = torch.zeros(2, 6, dtype=torch.int32, device="cuda"), torch.zeros(2, 6, device="cuda")
    for bad, match in (((x, ids.long(), p, gate, up, down, g, d, left), "ids"),
                       ((x, ids, p.half(), gate, up, down, g, d, left), "weights"),
                       ((x, ids, p, gate, up, down, g, 29, left), "down"),
                       ((x, ids, p, gate, up, down, 12, d, left), "12"),
                       ((x, ids, p, gate, up, down, g, d, 32), "slice"),
                       ((x, ids, p, gate, up[:-1], down, g, d, left), "up")):
        with pytest.raises((RuntimeError, KeyError), match=match):
            one.partials(*bad)


def bench(path):
    """us a launch in CUDA graphs of 40, each with routes of its own to half of 384 experts (random bytes: 0.4 GB of them, so
    that the weights come from HBM), by the types of gate / up and down."""
    from tensorfold.cuda.sm70 import ds41_decode_moe, ds41_experts

    one, local, calls, found = ds41_experts.Workspace(ds41_decode_moe.Workspace("cuda")), 192, 40, []
    generator = torch.Generator().manual_seed(1)
    raw = lambda *shape: torch.randint(256, shape, dtype=torch.uint8, device="cuda")
    for g, d in ((29, 29), (16, 29), (17, 29), (16, 16)):
        side = 20 * {16: 66, 17: 74, 29: 56}[g]
        banks = raw(local, 576, side), raw(local, 576, side), raw(local, 5120, {16: 150, 17: 168, 29: 132}[d]), g, d, 0
        for m in (3, 6, 8, 12, 16, 24, 32, 48, 64):
            x = torch.randn(m, 5120, generator=generator).half().cuda()
            routes = []
            for _ in range(calls):
                picks = torch.stack([torch.randperm(2 * local, generator=generator)[:6] for _ in range(m)])
                routes.append((picks.clamp(max=local - 1).int().cuda(), (torch.full((m, 6), 0.2) * (picks < local)).cuda()))
            one.partials(x, *routes[0], *banks)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for ids, p in routes:
                    one.partials(x, ids, p, *banks)
            times = []
            for _ in range(11):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                graph.replay()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b) * 1e3 / calls)
            found.append({"types": [g, d], "rows": m, "us": round(statistics.median(times), 2)})
            print(json.dumps(found[-1]), flush=True)
        del banks
    with open(path, "w") as f:
        json.dump({"device": torch.cuda.get_device_name(), "launches": found}, f, indent=1)


if __name__ == "__main__":
    bench(sys.argv[1])
