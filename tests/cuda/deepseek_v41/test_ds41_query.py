"""ds41_query (one launch from the low-rank projections to the scores' operands) against FP64 arithmetic, the five launches
it replaces, itself on fewer rows and in graphs. ``python test_ds41_query.py OUTPUT.json`` times it beside those launches."""

import json
import statistics
import sys

import pytest
import torch
from test_ds41_dense_spread import planes, weights

from tensorfold.cuda.sm70 import ds41_dense as dense
from tensorfold.cuda.sm70 import ds41_query

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 required")
EPS = 1e-6
STARTS = (0, 127, 16_380, 999_000)


def layer(fmt, seed=0, scratch=None):
    group = dense.Group([planes(fmt, 4096, 1280, seed)], scratch or dense.Scratch("cuda", 0))
    g = torch.Generator(device="cuda").manual_seed(seed + 50)
    q_norm = 0.3 + 2.5 * torch.rand(1280, generator=g, device="cuda")
    kv_norm = 0.2 + torch.rand(512, generator=g, device="cuda")
    return group, q_norm, kv_norm


def inputs(rows, seed, start=127):
    g = torch.Generator(device="cuda").manual_seed(seed)
    normal = lambda *s: torch.randn(*s, generator=g, device="cuda")
    low = normal(rows, 1280) * torch.exp(normal(1280)) * torch.exp(normal(rows, 1))
    kv = normal(rows, 512) * torch.exp(1.5 * normal(512)) * torch.exp(normal(rows, 1))
    low[:, ::211] *= 30
    return low.half(), kv.half(), start + torch.arange(rows, device="cuda"), torch.ones(rows, dtype=torch.bool, device="cuda")


def table():
    from tensorfold.families.deepseek_v4.cuda.kernels.quant_rope import rope_table
    return rope_table(device="cuda")


def status():
    return torch.tensor([0, -2], dtype=torch.int32, device="cuda")


def separate(group, q_norm, kv_norm, low, kv, positions, rope, valid, latch=None):
    """The separate launches: RMS, wq_b, RoPE + basis, RMS, RoPE, packing."""
    from tensorfold.cuda.sm70 import rotorquant_q4_native as native
    from tensorfold.families.deepseek_v4.cuda.kernels.norm import rms_norm
    from tensorfold.families.deepseek_v4.cuda.kernels.quant_rope import apply_rope
    from tensorfold.families.deepseek_v4.cuda.kernels.rotor_rope import rope_rotate

    latch, rows = status() if latch is None else latch, low.shape[0]
    query, = group(rms_norm(low, q_norm, EPS))
    query = rope_rotate(query.view(rows, 8, 512), positions, rope, valid, status=latch, layer=3)
    window = apply_rope(rms_norm(kv, kv_norm, EPS), positions, rope)
    return query, native.pack_h64(window, valid, torch.empty(rows, 272, dtype=torch.uint8, device="cuda"), status=latch,
                                  layer=3)


def basis(x):
    """The H64 basis in FP64, from its quaternion stages."""
    for low in (1, 4, 16):
        a, b, c, d = x.reshape(*x.shape[:-1], -1, 4, low).unbind(-2)
        x = (torch.stack((a - b - c - d, a + b - c + d, a + b + c - d, a - b + c + d), -2) * 0.5).reshape(x.shape)
    return x


def roped(x, positions, rope):
    """RoPE of the last 64 of 512 values in FP64, with the table's angles."""
    length, out = rope.shape[0] - 1, x.clone()
    inside = positions < length
    at = torch.where(inside, positions, 0)
    angle = positions.double()[:, None] * rope[length, :32].double()
    c = torch.where(inside[:, None], rope[at, :32].double(), angle.float().cos().double())
    s = torch.where(inside[:, None], rope[at, 32:].double(), angle.float().sin().double())
    while c.ndim < x.ndim:
        c, s = c[:, None], s[:, None]
    e, o = x[..., 448::2], x[..., 449::2]
    out[..., 448::2], out[..., 449::2] = e * c - o * s, e * s + o * c
    return out


def exact(weight, q_norm, kv_norm, low, kv, positions, rope):
    normed = lambda x, w: x.double() / (x.double().square().mean(1, keepdim=True) + EPS).sqrt() * w.double()
    query = (normed(low, q_norm) @ weight).view(-1, 8, 512)
    return basis(roped(query, positions, rope)), roped(normed(kv, kv_norm), positions, rope)


def decoded(packed):
    """The packed rows' values before the basis' inverse, FP64 [rows, 512]."""
    from tensorfold.families.qwen4_exp.cuda.rotorquant_ref import CENTROIDS_4

    centers = torch.tensor(CENTROIDS_4, dtype=torch.float32, device="cuda").double()
    codes = torch.stack((packed[:, :256] & 15, packed[:, :256] >> 4), 2).flatten(1).long()
    scales = packed[:, 256:].contiguous().view(torch.float16).double()
    return centers[codes] * scales.repeat_interleave(64, 1)


def off(got, want):
    return ((got.double() - want).square().sum() / want.square().sum()).item()


@pytest.mark.parametrize("fmt", [dense.Q8, dense.Q5K], ids=["q8", "q5k"])
@pytest.mark.parametrize("start", STARTS)
def test_rows_are_at_least_as_accurate_as_the_separate_launches(fmt, start):
    group, q_norm, kv_norm = layer(fmt)
    rope, weight = table(), weights(group)[0]
    call = ds41_query.QueryRows(group, q_norm, kv_norm, EPS)
    totals = torch.zeros(4, dtype=torch.float64)     # squared relative errors over the row counts, a row's weight alike
    for rows in (1, 6, 8, 13, 24, 40, 64):
        low, kv, positions, valid = inputs(rows, rows + start, start)
        latch = status()
        query, window = call(low, kv, positions, rope, valid, status=latch, layer=3)
        former_query, former_window = separate(group, q_norm, kv_norm, low, kv, positions, rope, valid)
        want, values = exact(weight, q_norm, kv_norm, low, kv, positions, rope)
        turned = basis(values)
        errors = torch.tensor([off(query, want), off(former_query, want), off(decoded(window), turned),
                               off(decoded(former_window), turned)], dtype=torch.float64)
        totals += rows * errors
        print(f"rows {rows} start {start}: query {errors[0].sqrt():.2e} (separate {errors[1].sqrt():.2e}), "
              f"window {errors[2].sqrt():.6f} (separate {errors[3].sqrt():.6f})")
        assert latch.tolist() == [0, -2]
        same = (window == former_window).float().mean().item()
        assert same > 0.97, same                               # nearly every code and scale is the same
    # One row's rounding errors are a sample; a 4-bit code that ties either way moves the window's error by about 1e-4.
    assert totals[0] <= totals[1] and totals[2] <= totals[3] * (1 + 1e-3)


def test_a_row_does_not_depend_on_its_batch_and_dead_rows_are_zero():
    group, q_norm, kv_norm = layer(dense.Q5K, 3)
    rope, call = table(), ds41_query.QueryRows(group, q_norm, kv_norm, EPS)
    low, kv, positions, valid = inputs(64, 5)
    query, window = call(low, kv, positions, rope, valid, status=status(), layer=0)
    for first, rows in ((0, 1), (7, 6), (30, 16), (3, 33), (20, 44)):
        cut = slice(first, first + rows)
        some, packed = call(low[cut].clone(), kv[cut].clone(), positions[cut].clone(), rope, valid[cut].clone(),
                            status=status(), layer=0)
        assert torch.equal(some, query[cut]) and torch.equal(packed, window[cut])
    dead = torch.arange(64, device="cuda") % 3 == 1
    low[dead], kv[dead] = float("nan"), float("inf")
    latch = status()
    masked, packed = call(low, kv, positions, rope, ~dead, status=latch, layer=0)
    zero, nothing = call(torch.zeros_like(low), torch.zeros_like(kv), positions, rope, valid, status=latch, layer=0)
    assert torch.equal(masked[~dead], query[~dead]) and torch.equal(packed[~dead], window[~dead])
    assert torch.equal(masked[dead], zero[dead]) and torch.equal(packed[dead], nothing[dead]) and not masked[dead].any()
    assert latch.tolist() == [0, -2]


def test_large_and_small_rows_stay_finite():
    group, q_norm, kv_norm = layer(dense.Q8, 9)
    rope, call = table(), ds41_query.QueryRows(group, q_norm, kv_norm, EPS)
    low, kv, positions, valid = inputs(4, 8)
    unit = low.float() / low.float().abs().amax(1, keepdim=True), kv.float() / kv.float().abs().amax(1, keepdim=True)
    size = torch.tensor([65504.0, 100.0, 1.0, 0.05], device="cuda")[:, None]
    low, kv = (unit[0] * size).half(), (unit[1] * size).half()
    latch = status()
    query, window = call(low, kv, positions, rope, valid, status=latch, layer=0)
    want, values = exact(weights(group)[0], q_norm, kv_norm, low, kv, positions, rope)
    assert latch.tolist() == [0, -2]
    for row in range(4):
        assert off(query[row], want[row]) < 2e-3
        assert off(decoded(window)[row], basis(values)[row]) < 0.2


def test_graph_replays_with_new_rows_into_a_given_window():
    group, q_norm, kv_norm = layer(dense.Q8, 4)
    rope, call = table(), ds41_query.QueryRows(group, q_norm, kv_norm, EPS)
    low, kv, positions, valid = inputs(6, 1)
    kept, latch = torch.zeros(6, 272, dtype=torch.uint8, device="cuda"), status()
    call(low, kv, positions, rope, valid, status=latch, layer=0, window=kept)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        query, _ = call(low, kv, positions, rope, valid, status=latch, layer=0, window=kept)
    for seed in range(20):
        fresh = inputs(6, seed, 1000 * seed)
        for t, v in zip((low, kv, positions, valid), fresh):
            t.copy_(v)
        graph.replay()
        got = query.clone(), kept.clone()
        want = call(*(v for v in fresh[:3]), rope, fresh[3], status=latch, layer=0)
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_live_rows_reach_their_ring_across_its_wrap_and_never_the_scratch_slot():
    group, q_norm, kv_norm = layer(dense.Q5K, 6)
    rope, call, latch, scratch = table(), ds41_query.QueryRows(group, q_norm, kv_norm, EPS), status(), 5
    low, kv, positions, valid = inputs(8, 2)
    ring = torch.randint(0, 256, (scratch + 1, 128, 272), dtype=torch.uint8, device="cuda")
    slots = torch.full((16,), scratch, dtype=torch.int32, device="cuda")     # a graph's slots are longer than its rows
    kept = ring.clone()
    window = call(low, kv, positions, rope, valid, status=latch, layer=0, ring=(ring, slots))[1]
    assert torch.equal(ring, kept)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        window = call(low, kv, positions, rope, valid, status=latch, layer=0, ring=(ring, slots))[1]
    for seed, (own, places) in enumerate((([0, 1, 2, 3, 4, 5, 5, 5], [127, 128, 16_383, 16_384, 0, 0, 0, 0]),
                                          ([5, 0, 1, 5, 2, 3, 4, 3], [0, 128, 129, 0, 65_535, 70_000, 1, 70_001]))):
        for t, v in zip((low, kv), inputs(8, 40 + seed)):
            t.copy_(v)
        slots[:8].copy_(torch.tensor(own, dtype=torch.int32))
        positions.copy_(torch.tensor(places))
        valid.copy_(torch.arange(8) != 4)
        graph.replay()
        for row, (slot, place) in enumerate(zip(own, places)):
            if slot != scratch and row != 4:
                kept[slot, place % 128] = window[row]
        assert torch.equal(ring, kept)
    assert latch.tolist() == [0, -2]


def bench(path):
    calls, rope, found, scratch = 40, table(), [], dense.Scratch("cuda", 0)
    for fmt in (dense.Q8, dense.Q5K):
        layers = [layer(fmt, i, scratch) for i in range(calls)]
        fused = [ds41_query.QueryRows(*parts, EPS) for parts in layers]
        for rows in (1, 6, 8, 16, 24, 32, 48, 64):
            low, kv, positions, valid = inputs(rows, rows)
            latch, row = status(), {"fmt": fmt, "rows": rows}
            for name, fn in (("separate", lambda i: separate(*layers[i], low, kv, positions, rope, valid, latch)),
                             ("one", lambda i: fused[i](low, kv, positions, rope, valid, status=latch, layer=0))):
                for i in range(2):
                    fn(i)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for i in range(calls):
                        fn(i)
                times = []
                for _ in range(11):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    graph.replay()
                    b.record()
                    b.synchronize()
                    times.append(a.elapsed_time(b) * 1e3 / calls)
                row[name] = round(statistics.median(times), 2)
            print(json.dumps(row), flush=True)
            found.append(row)
    with open(path, "w") as f:
        json.dump({"device": torch.cuda.get_device_name(), "us": found}, f, indent=1)


if __name__ == "__main__":
    bench(sys.argv[1])
