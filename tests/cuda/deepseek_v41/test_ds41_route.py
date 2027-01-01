"""ds41_route.route (gate projection and routing in one launch) against FP64 routing, the two separate kernels, itself on
fewer tokens and in graphs."""

import json
import statistics
import sys

import pytest
import torch
import torch.nn.functional as F

from providerone.cuda.sm70 import ds41_gate, ds41_hc, ds41_route
from providerone.families.deepseek_v4.cuda.kernels import band, mhc

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 required")
E, H, PICKS, SCALE = 384, 5120, 6, 1.5


def operands(tokens, seed=0, spread=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, H, generator=g, device="cuda") * torch.exp(torch.randn(H, generator=g, device="cuda"))
    x[:, ::997] *= 50.0
    gate = (torch.randn(E, H, generator=g, device="cuda") * 0.02 * spread).to(torch.bfloat16)
    bias = torch.randn(E, generator=g, device="cuda") * 0.05
    return x.half(), gate, bias


def separate(x, gate, bias, first=0, count=E, **kw):
    return band.route_local(mhc.fp32_projection(x, gate), bias, PICKS, SCALE, first, count, **kw)


def fused(x, gate, bias, first=0, count=E, meeting=None, shift=None, **kw):
    """``shift``: the gate's, which a capture cannot read."""
    shift = ds41_gate.fp16_shift(gate) if shift is None else shift
    meeting = ds41_hc.gate("cuda") if meeting is None else meeting
    return ds41_route.route(x, gate, shift, bias, PICKS, SCALE, first, count, meeting=meeting, **kw)


@pytest.mark.parametrize("spread", [0.2, 1.0, 5.0])
def test_routes_are_the_exact_ones_as_often_as_the_separate_kernels(spread):
    wrong, error = {"fused": 0, "separate": 0}, {"fused": 0.0, "separate": 0.0}
    for tokens in (1, 2, 5, 6, 8, 9, 16, 23, 32, 48, 64):
        for seed in range(6):
            x, gate, bias = operands(tokens, 1000 * tokens + seed, spread)
            score = F.softplus(x.double() @ gate.double().T).sqrt()
            ids = (score + bias.double()).topk(PICKS, dim=1).indices
            want = score.gather(1, ids)
            want = want / want.sum(1, keepdim=True) * SCALE
            for name, path in (("fused", fused), ("separate", separate)):
                got, weights = path(x, gate, bias)
                same = (got == ids).all(1)
                wrong[name] += int((~same).sum())
                error[name] = max(error[name], float(((weights.double() - want) / want).abs()[same].max()))
                assert all(len(set(row)) == PICKS for row in got.tolist())
    print(spread, wrong, error)
    # a swap of two keys closer than the FP32 sums resolve is the only difference possible
    assert wrong["fused"] <= wrong["separate"] + 1 and error["fused"] <= max(1.5 * error["separate"], 1e-6)


def test_a_token_does_not_depend_on_its_batch_and_ties_take_the_lowest_expert():
    x, gate, bias = operands(64, 3)
    ids, weights = fused(x, gate, bias)
    for a, b in ((0, 1), (1, 7), (7, 40), (40, 64), (63, 64)):
        part = fused(x[a:b].contiguous(), gate, bias)
        assert torch.equal(part[0], ids[a:b]) and torch.equal(part[1], weights[a:b])
    x, gate = x[:3].clone(), gate.clone()
    x[1] = 0                                                      # every logit 0, equal keys without a bias
    gate[200:260] = gate[7]
    ids, weights = fused(x, gate, torch.zeros_like(bias))
    assert ids[1].tolist() == list(range(PICKS)) and torch.allclose(weights[1], torch.full((PICKS,), SCALE / PICKS).cuda())
    assert torch.equal(ids, separate(x, gate, torch.zeros_like(bias))[0])
    x[2, 5] = float("nan")
    broken = fused(x, gate, torch.zeros_like(bias))[0]
    assert torch.equal(broken[:2], ids[:2]) and len(set(broken[2].tolist())) == PICKS and int(broken.max()) < E


@pytest.mark.parametrize("placed", [False, True])
@pytest.mark.parametrize("phase", [0, 1, 2])
def test_local_ids_and_counts_are_the_separate_kernels_in_a_replayed_graph(placed, phase):
    x, gate, bias = operands(8, 17)
    placement = None
    if placed:
        order = torch.randperm(E, generator=torch.Generator().manual_seed(1))
        placement = torch.full((E,), -1, dtype=torch.int32)
        placement[order[:96]] = torch.arange(96, dtype=torch.int32)
        placement = placement.cuda()
    flag = torch.tensor([phase], dtype=torch.int64, device="cuda")
    slots = torch.tensor([4, 0, 5, 2], dtype=torch.int32, device="cuda")          # 5 is the scratch slot
    rows = torch.tensor([0, 0, 0, 1, 2, 3, -1, -1], dtype=torch.int32, device="cuda")
    meeting, counts = ds41_hc.gate("cuda"), {n: torch.zeros(2, 3, E, dtype=torch.int64, device="cuda") for n in "fs"}
    kw = dict(first=96, count=96, expert_to_local=placement, expert_sample=flag, req_slot=slots, token_req=rows,
              scratch_slot=5)
    want = separate(x, gate, bias, expert_counts=counts["s"][:, 1], **kw)
    ds41_route.prepare()
    shift = ds41_gate.fp16_shift(gate)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = fused(x, gate, bias, meeting=meeting, shift=shift, expert_counts=counts["f"][:, 1], **kw)
    counts["f"].zero_()
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(got[0], want[0]) and torch.allclose(got[1], want[1], rtol=1e-5)
    assert torch.equal(counts["f"], 20 * counts["s"]) and int(counts["s"].sum()) == (5 * PICKS if phase else 0)
    assert meeting.item() % 1024 == 0


@pytest.mark.parametrize("tokens", [1, 8, 9, 31, 33, 41, 80])
def test_tokens_that_share_a_block_keep_their_routes_and_counts(tokens):
    """However many tokens a block routes: each has the routes it has alone, and is counted if its request's slot is."""
    x, gate, bias = operands(tokens, 100 + tokens)
    slots = torch.tensor([4, 0, 5, 2], dtype=torch.int32, device="cuda")          # 5 is the scratch slot
    rows = torch.arange(tokens, dtype=torch.int32, device="cuda") * 7 % 5 - 1     # -1: no request
    counts, flag = torch.zeros(2, E, dtype=torch.int64, device="cuda"), torch.tensor([2], dtype=torch.int64, device="cuda")
    ids, weights = fused(x, gate, bias, expert_counts=counts, expert_sample=flag, req_slot=slots, token_req=rows, scratch_slot=5)
    for t in range(tokens):
        alone = fused(x[t:t + 1].contiguous(), gate, bias)
        assert torch.equal(alone[0][0], ids[t]) and torch.equal(alone[1][0], weights[t])
    counted = ids[(rows >= 0) & (rows != 2)].flatten().long()
    assert torch.equal(counts[1], torch.bincount(counted, minlength=E)) and not counts[0].any()


def test_refuses_what_it_cannot_serve():
    x, gate, bias = operands(2)
    with pytest.raises(RuntimeError, match="BFloat16"):
        fused(x, gate.float(), bias, shift=0)
    with pytest.raises(RuntimeError, match="1..80 tokens"):
        fused(*operands(81))


def bench(path):
    """us per call in a graph of 40 calls on 40 gates (157 MB: from HBM, as serving)."""
    calls, rows, meeting = 40, [], ds41_hc.gate("cuda")
    gates = [operands(1, i)[1] for i in range(calls)]
    shifts = [ds41_gate.fp16_shift(gate) for gate in gates]

    def per_call(fn):
        for i in range(2):
            fn(i)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(calls):
                fn(i)
        times = []
        for _ in range(15):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) * 1e3 / calls)
        return round(statistics.median(times), 2)

    for m in (1, 2, 4, 6, 8, 12, 16, 24, 32, 40, 48, 52, 64):
        x, _, bias = operands(m, m)
        row = {"m": m}
        for name, path_ in (("separate", separate), ("fused", fused), ("fused", fused), ("separate", separate)):
            more = lambda i: {"meeting": meeting, "shift": shifts[i]} if path_ is fused else {}
            row[name] = min(row.get(name, 1e9), per_call(lambda i: path_(x, gates[i], bias, **more(i))))
        print(json.dumps(row), flush=True)
        rows.append(row)
    with open(path, "w") as f:
        json.dump({"device": torch.cuda.get_device_name(), "us": rows}, f, indent=1)


if __name__ == "__main__":
    bench(sys.argv[1])
