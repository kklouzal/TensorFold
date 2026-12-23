"""Target.moe's shared expert beside the routed ones on one V100: in the router's launch (decode rows that route in one,
ds41_route) or forked (from SHARED_FORK_MIN rows below the lattice threshold).

Contract in the router's launch: as close to the FP64 rows as the separate launches'; a row's bits do not depend on the rows
beside it; the routes keep the bits they have without it; a captured graph replays new inputs. ``python
test_ds41_shared_fork.py OUTPUT.json`` times ``moe`` with the shared expert in that launch, forked and inline.

Contract of the fork: the forked branch returns the inline path's bits (same kernels and sum), eagerly and from a captured
CUDA graph replayed with new inputs and routes: up to 64 rows with the routes' own rows in the sum, above with their total.

Synthetic weights at the lane's ETP4 x EP2 rank shapes: random Q5_K shared rows (288 gate/up rows, a 288-column down
slice), IQ2_XXS routed banks with compact down fragments, a BF16 router with a 384 -> 192 local placement. The cross-rank
sum is the identity (one GPU).
"""

import json
import statistics
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_ds41_dense import _q5k_rows

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 CUDA required")

HIDDEN, EXPERTS, LOCAL, INTER, SHARED = 5120, 384, 192, 576, 288


def iq2_xxs(shape, generator):
    raw = torch.randint(256, (*shape, 66), dtype=torch.uint8, generator=generator)
    raw[..., 0] = 0
    raw[..., 1] = 0x14          # FP16 block scale 2**-10
    return raw.flatten(-2)


@pytest.fixture(scope="module")
def layer_and_owner():
    return build()


def build():
    from tensorfold.cuda.sm70 import ds41_decode_moe as em
    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.cuda.sm70 import ds41_experts, onecat_ds41
    from tensorfold.families.deepseek_v4.cuda.kernels.band import add_halves
    from tensorfold.families.deepseek_v4.cuda.target import Target

    dense.prepare()
    onecat_ds41.prepare()
    rng = np.random.default_rng(5)
    generator = torch.Generator().manual_seed(5)
    scratch = dense.Scratch("cuda")

    def planes(n, k, raw):
        p = dense.Planes(dense.Q5K, n, k, "cuda")
        p.pack(torch.from_numpy(raw).cuda(), 13, 0)
        return p

    sh_gu = dense.Group([planes(SHARED, HIDDEN, _q5k_rows(rng, SHARED, HIDDEN)) for _ in range(2)], scratch)
    sh_down = dense.Group([planes(HIDDEN, SHARED, _q5k_rows(rng, HIDDEN, 512))], scratch)
    ext = em.extension()
    down = torch.empty((LOCAL, HIDDEN, ext.compact_down_row_bytes(16)), dtype=torch.uint8)
    for e in range(0, LOCAL, 16):
        source = iq2_xxs((16, HIDDEN, 9), generator).contiguous()
        ext.pack_down_fragments(source.view(-1), down[e:e + 16].view(-1), 16, 0)
    placement = torch.full((EXPERTS,), -1, dtype=torch.int32)
    placement[torch.randperm(EXPERTS, generator=generator)[:LOCAL]] = torch.arange(LOCAL, dtype=torch.int32)
    layer = SimpleNamespace(
        index=0, gate=(torch.randn(EXPERTS, HIDDEN, generator=generator) * 0.02).bfloat16().cuda(), gate_shift=None,
        gate_bias=(torch.randn(EXPERTS, generator=generator) * 0.01).cuda(), expert_to_local=placement.cuda(),
        exp_gate=iq2_xxs((LOCAL, INTER, 20), generator).cuda(), exp_up=iq2_xxs((LOCAL, INTER, 20), generator).cuda(),
        exp_down=down.cuda(), gate_up_type=16, down_type=16, down_left=0, sh_gu=sh_gu, sh_down=sh_down,
        expert_groups_changed=False)
    layer.exp_banks = layer.exp_gate, layer.exp_up, layer.exp_down
    layer.exp_place = ds41_experts.placed({expert: slot for expert, slot in enumerate(placement.tolist()) if slot >= 0}).cuda()
    decode_moe = em.Workspace("cuda")
    owner = Target.__new__(Target)
    owner.__dict__.update(
        g=SimpleNamespace(top_k=6, routed_scale=1.5, experts=EXPERTS), local=range(LOCAL), decode_moe=decode_moe, native_hc=False,
        route_experts=ds41_experts.Workspace(decode_moe), w=SimpleNamespace(compact_expert_down=True, group=0),
        c=SimpleNamespace(sums_terms=lambda rows, dims: rows <= 64, sum_terms_pair=sum_terms_pair, sum_half_pair=add_halves),
        shared_stream=torch.cuda.Stream(), lattice=None, fp32_sp=False)
    return layer, owner


def sum_terms_pair(terms, weights, shared):
    """One rank's ``Collectives.sum_terms_pair``."""
    rows = torch.where(weights[..., None] != 0, terms.view(len(shared), 6, HIDDEN).float(), 0.0)
    return (rows.sum(1) + shared.float()).half()


def moe(owner, layer, x, *, inline):
    from tensorfold.families.deepseek_v4.cuda import target
    with pytest.MonkeyPatch.context() as patch:
        if inline:
            patch.setattr(target, "SHARED_FORK_MIN", 1 << 30)
        return target.Target.moe(owner, layer, x)


@pytest.mark.parametrize("rows", (3, 4, 6, 16, 33, 64, 96, 127))
def test_forked_shared_expert_matches_inline_bits(layer_and_owner, rows):
    layer, owner = layer_and_owner
    generator = torch.Generator().manual_seed(rows)
    x = (torch.randn(rows, HIDDEN, generator=generator) * 0.5).half().cuda()
    expected = moe(owner, layer, x, inline=True)
    actual = moe(owner, layer, x, inline=False)
    torch.cuda.synchronize()
    assert torch.isfinite(expected).all() and expected.abs().max() > 0
    assert torch.equal(actual, expected)

    # Captured fork/join (parallel graph branches), replayed with new rows (new routes).
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        moe(owner, layer, x, inline=False)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = moe(owner, layer, x, inline=False)
    for _ in range(3):
        x.copy_((torch.randn(rows, HIDDEN, generator=generator) * 0.5).half())
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, moe(owner, layer, x, inline=True))


def shared_rows(layer, x):
    """The shared expert's rows of ``x``: of the separate launches, and in FP64."""
    from tensorfold.cuda.sm70 import onecat_ds41

    separate = layer.sh_down(onecat_ds41.shared_swiglu(*layer.sh_gu(x)))[0]
    gate, up, down = (m.restore(torch.empty(m.n, m.k, dtype=torch.float16, device="cuda")).double()
                      for m in (*layer.sh_gu.members, *layer.sh_down.members))
    g, u = (x.double() @ gate.t()).clamp(max=10), (x.double() @ up.t()).clamp(-10, 10)
    return separate, (torch.sigmoid(g) * g * u) @ down.t()


@pytest.fixture(scope="module")
def beside(layer_and_owner):
    """The router's operands with the layer's shared expert."""
    from tensorfold.cuda.sm70 import ds41_gate, ds41_hc, ds41_route

    layer, _ = layer_and_owner
    assert ds41_route.SharedExpert.admits(layer.sh_gu, layer.sh_down)
    assert not ds41_route.SharedExpert.admits(layer.sh_down, layer.sh_gu)
    shared = ds41_route.SharedExpert(layer.sh_gu, layer.sh_down, torch.zeros(2, dtype=torch.int64, device="cuda"))
    meeting, shift = ds41_hc.gate("cuda"), ds41_gate.fp16_shift(layer.gate)
    return shared, meeting, lambda x, shared: ds41_route.route(
        x, layer.gate, shift, layer.gate_bias, 6, 1.5, 0, LOCAL, meeting=meeting, expert_to_local=layer.expert_to_local,
        shared=shared)


@pytest.mark.parametrize("rows", (1, 3, 6, 8, 9, 16, 17, 24, 39, 40, 41, 48, 64))
def test_shared_expert_in_the_routers_launch(layer_and_owner, beside, rows):
    (layer, _), (shared, meeting, route) = layer_and_owner, beside
    x = (torch.randn(rows, HIDDEN, generator=torch.Generator().manual_seed(rows)) * 0.5).half().cuda()
    separate, exact = shared_rows(layer, x)
    alone = route(x, None)
    *routes, actual = route(x, shared)
    assert all(torch.equal(a, b) for a, b in zip(alone, routes))
    was, now = (((t.double() - exact).norm() / exact.norm()).item() for t in (separate, actual))
    print(f"{rows} rows: relative error {was:.4g} -> {now:.4g}")
    assert exact.abs().max() > 0 and now <= was * 1.02
    for _ in range(20):
        assert torch.equal(route(x, shared)[2], actual)
    for row in {0, rows // 2, rows - 1}:
        assert torch.equal(route(x[row:row + 1].clone(), shared)[2][0], actual[row])
    assert meeting.item() % 1024 == 0 and not (shared.meetings % 1024).any()


def test_router_refuses_more_shared_rows(beside):
    shared, _, route = beside
    with pytest.raises(RuntimeError, match="at most 64 tokens"):
        route(torch.zeros(65, HIDDEN, dtype=torch.float16, device="cuda"), shared)


@pytest.mark.parametrize("rows", (3, 6, 24, 48, 64))
def test_moe_with_the_shared_expert_in_the_routers_launch(layer_and_owner, beside, rows):
    from tensorfold.cuda.sm70 import ds41_gate
    from tensorfold.families.deepseek_v4.cuda import target

    layer, owner = layer_and_owner
    shared, meeting, _ = beside
    generator = torch.Generator().manual_seed(rows)
    x = (torch.randn(rows, HIDDEN, generator=generator) * 0.5).half().cuda()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(layer, "gate_shift", ds41_gate.fp16_shift(layer.gate))
        patch.setattr(owner, "meeting", meeting, raising=False)
        patch.setattr(owner, "shared_experts", {0: shared}, raising=False)
        patch.setattr(target, "SHARED_ROUTE_MAX", 64)      # above it the target forks
        moe(owner, layer, x, inline=False)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = moe(owner, layer, x, inline=False)
        for _ in range(3):
            x.copy_((torch.randn(rows, HIDDEN, generator=generator) * 0.5).half())
            graph.replay()
            torch.cuda.synchronize()
            replayed = captured.clone()
            assert torch.equal(replayed, moe(owner, layer, x, inline=False))
            with pytest.MonkeyPatch.context() as without:
                without.setattr(owner, "shared_experts", {})
                forked = moe(owner, layer, x, inline=False)
            assert (replayed.double() - forked.double()).norm() <= 2e-3 * forked.double().norm()


def bench(path):
    """us a ``moe`` in CUDA graphs of 40 calls: one expert bank, each call its own router and shared expert."""
    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.cuda.sm70 import ds41_gate, ds41_hc, ds41_route
    from tensorfold.families.deepseek_v4.cuda import target

    target.SHARED_ROUTE_MAX = 64
    layer, owner = build()
    calls, rng, scratch, layers = 40, np.random.default_rng(7), layer.sh_gu.scratch, []
    owner.meeting, owner.shared_experts = ds41_hc.gate("cuda"), {}
    meetings, beside = torch.zeros(2, dtype=torch.int64, device="cuda"), {}

    def planes(n, k, raw):
        p = dense.Planes(dense.Q5K, n, k, "cuda")
        p.pack(torch.from_numpy(raw).cuda(), 13, 0)
        return p

    for i in range(calls):
        own = SimpleNamespace(**vars(layer))
        own.index, own.gate = i, layer.gate[torch.randperm(EXPERTS, device="cuda")].contiguous()
        own.gate_shift = ds41_gate.fp16_shift(own.gate)
        own.sh_gu = dense.Group([planes(SHARED, HIDDEN, _q5k_rows(rng, SHARED, HIDDEN)) for _ in range(2)], scratch)
        own.sh_down = dense.Group([planes(HIDDEN, SHARED, _q5k_rows(rng, HIDDEN, 512))], scratch)
        beside[i] = ds41_route.SharedExpert(own.sh_gu, own.sh_down, meetings)
        layers.append(own)
    found = []
    for rows in (3, 4, 6, 8, 12, 16, 17, 24, 32, 40, 48, 64):
        x = (torch.randn(rows, HIDDEN, generator=torch.Generator().manual_seed(rows)) * 0.5).half().cuda()
        row = {"rows": rows}
        for name in ("router", "fork", "inline", "inline", "fork", "router"):
            owner.shared_experts = beside if name == "router" else {}
            call = lambda i, x=x, inline=name == "inline": moe(owner, layers[i], x, inline=inline)
            for i in range(2):
                call(i)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for i in range(calls):
                    call(i)
            times = []
            for _ in range(11):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                graph.replay()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b) * 1e3 / calls)
            row[name] = min(row.get(name, 1e9), round(statistics.median(times), 2))
        print(json.dumps(row), flush=True)
        found.append(row)
    with open(path, "w") as f:
        json.dump({"device": torch.cuda.get_device_name(), "us": found}, f, indent=1)


if __name__ == "__main__":
    bench(sys.argv[1])
