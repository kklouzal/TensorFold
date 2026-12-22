"""The DSpark experts on tensor cores (``ds41_draft_experts``) against an FP64 product of the exact weights and the FP32
kernels they replace (``mxfp4_ds41``). Run as a script for timings: OUTPUT.json."""

import json
import sys

import pytest
import torch

from tensorfold.cuda.sm70 import ds41_draft_experts as de
from tensorfold.cuda.sm70 import mxfp4_ds41 as mx

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="needs a V100")


def banks(seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    out = []
    for rows, columns in ((576, 5120), (576, 5120), (5120, 576)):
        out.append(torch.randint(0, 256, (64, rows, columns // 2), dtype=torch.uint8, device="cuda", generator=g))
        out.append(torch.randint(111, 122, (64, rows, columns // 32), dtype=torch.uint8, device="cuda", generator=g))
    return out


def step(tokens, seed=0, hot=False):
    """x and routes with about half of the experts on another rank; ``hot``: most routes on three experts."""
    g = torch.Generator("cuda").manual_seed(100 + seed)
    x = torch.randn(tokens, 5120, device="cuda", generator=g).half()
    order = torch.rand(tokens, 128, device="cuda", generator=g)
    if hot:
        order[:, :3] += 0.9
    ids = order.topk(3, -1).indices.int()
    probs = torch.rand(tokens, 3, device="cuda", generator=g) + 0.1
    mine = ids < 64
    return x, torch.where(mine, ids, 0), torch.where(mine, probs, 0)


def exact(x, ids, probs, bank):
    return mx.reference(x, routed(ids, probs), probs, *bank, dtype=torch.float64).double()


def routed(ids, probs):
    """The replaced kernels' ids: -1 for a route of another rank."""
    return torch.where(probs > 0, ids, -1)


@pytest.mark.parametrize("tokens,hot", [(1, False), (5, False), (5, True), (13, False), (40, True)])
def test_rows_are_as_accurate_as_the_replaced_kernels(tokens, hot):
    raw = banks()
    bank = de.Bank(*raw)
    x, ids, probs = step(tokens, hot=hot)
    want = exact(x, ids, probs, raw)
    new = bank(x, ids, probs).double()
    old = mx.experts(x, routed(ids, probs), probs, *raw).double()
    size = want.abs().mean()
    errors = [float((got - want).abs().mean() / size) for got in (new, old)]
    assert errors[0] <= max(1.05 * errors[1], 1e-4), errors
    assert not new[(probs == 0).all(-1)].any()


def test_a_token_is_independent_of_the_others():
    bank = de.Bank(*banks(1))
    x, ids, probs = step(80, seed=1, hot=True)
    whole = bank(x, ids, probs)
    for rows in (range(0, 1), range(3, 8), range(20, 60), range(75, 80)):
        assert torch.equal(bank(x[rows.start:rows.stop].contiguous(), ids[rows.start:rows.stop].contiguous(),
                                probs[rows.start:rows.stop].contiguous()), whole[rows.start:rows.stop])


def test_no_local_route_reads_nothing():
    bank = de.Bank(*banks(2))
    x, ids, probs = step(5)
    assert not bank(x, ids, torch.zeros_like(probs)).any()


def test_a_captured_call_follows_new_routes():
    bank = de.Bank(*banks(3))
    x, ids, probs = step(20, seed=2)
    bank(x, ids, probs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = bank(x, ids, probs)
    for seed in (3, 4):
        for live, new in zip((x, ids, probs), step(20, seed=seed, hot=seed == 4)):
            live.copy_(new)
        graph.replay()
        assert torch.equal(out, bank(x, ids, probs))


def test_scales_outside_the_kernels_range_are_refused():
    raw = banks(4)
    raw[1][0, 0, 0] = 90
    with pytest.raises(ValueError, match="FP16 range"):
        de.Bank(*raw)


def bench(path):
    raw, rows = banks(), []
    bank = de.Bank(*raw)
    for tokens in (5, 10, 20, 40, 60, 80):
        x, ids, probs = step(tokens)
        entry = {"tokens": tokens, "experts": int(ids[probs > 0].unique().numel())}
        for name, call in (("new", lambda: bank(x, ids, probs)),
                           ("old", lambda: mx.experts(x, routed(ids, probs), probs, *raw))):
            for _ in range(5):
                call()
            times = []
            for _ in range(7):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(50):
                    call()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 20)
            entry[name] = round(sorted(times)[3], 1)
        rows.append(entry)
        print(entry, flush=True)
    with open(path, "w") as f:
        json.dump(rows, f)


if __name__ == "__main__":
    bench(sys.argv[1])
