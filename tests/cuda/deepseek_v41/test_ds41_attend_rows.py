"""ds41_attend_rows (one launch from the queries to the hidden rows' partial sums) against FP64 arithmetic, the launches it
replaces, itself on fewer rows and in graphs. ``python test_ds41_attend_rows.py OUTPUT.json`` times it beside them."""

import json
import statistics
import sys
from types import SimpleNamespace

import pytest
import torch
from test_ds41_dense_spread import planes, weights
from test_sm70_ds41_sparse_attention import SPLIT_CASES, exact_attention, fused, rotor_build, turned_exactly

from tensorfold.cuda.sm70 import ds41_attend_rows
from tensorfold.cuda.sm70 import ds41_dense as dense

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 required")
FORMATS = {"q5k": (dense.Q5K, dense.Q5K), "q8": (dense.Q8, dense.Q8), "mixed": (dense.Q5K, dense.Q8)}


def projections(formats=(dense.Q5K, dense.Q5K), seed=0):
    scratch = dense.Scratch("cuda", 0)
    return [dense.Group([planes(fmt, n, k, seed + i)], scratch)
            for i, (fmt, (n, k)) in enumerate(zip(formats, ds41_attend_rows.SHAPES))]


def rope(length=4096):
    from tensorfold.families.deepseek_v4.cuda.kernels.quant_rope import rope_table
    return rope_table(length, device="cuda"), torch.tensor([0, -2], dtype=torch.int32, device="cuda")


def one_launch(rows, args, kw, table, status, **more):
    query, positions, step, req_slot, ring, window, sink = args
    step = SimpleNamespace(**vars(step), positions=positions, req_slot=req_slot)
    kw = {("layer" if k == "source" else k): v for k, v in kw.items()}
    return rows(query, step, ring, window, sink, (turns(positions, table), status, 5), **kw, **more)


def turns(positions, table):
    from tensorfold.cuda.sm70 import ds41_query
    return ds41_query.rope_rows(positions, (table, table))[0]


def separate(wo_a, wo_b, args, kw, table, status):
    """One CTA a token, the output chain, ``wo_a`` and ``wo_b`` in launches of their own."""
    from tensorfold.families.deepseek_v4.cuda.kernels import rotor_rope

    values = rotor_rope.rotate_rope_qdq(fused(args, kw), args[1], table, args[2].valid, status=status, layer=5)
    latent, = wo_a(values.flatten(1))
    return wo_b(latent, [torch.empty(len(latent), 5120, dtype=torch.float32, device="cuda")])[0]


def request(args, kw, r):
    """Request ``r``'s rows alone."""
    query, positions, step, req_slot, ring, window, sink = args
    a, b = int(step.qsl[r]), int(step.qsl[r + 1])
    alone = SimpleNamespace(valid=step.valid[a:b], token_req=torch.zeros_like(step.token_req[a:b]),
                            qsl=torch.tensor([0, b - a], dtype=torch.int32, device=query.device))
    mine = dict(kw, block_table=kw["block_table"][r:r + 1], topk=kw["topk"][a:b]) if kw else {}
    return (query[a:b].contiguous(), positions[a:b], alone, req_slot[r:r + 1], ring, window[a:b].contiguous(), sink), mine


@pytest.mark.parametrize("formats", list(FORMATS.values()), ids=list(FORMATS))
@pytest.mark.parametrize("name,requests,source,compressed", SPLIT_CASES, ids=[c[0] for c in SPLIT_CASES])
def test_as_accurate_as_the_separate_launches_and_row_wise(name, requests, source, compressed, formats):
    """Positions within the RoPE table and past it; a row's bits do not depend on the rows beside it."""
    from tensorfold.families.deepseek_v4.cuda.kernels import rotor_rope

    groups = projections(formats)
    rows, (table, status) = ds41_attend_rows.AttendRows(*groups), rope()
    into, out_of = (weights(g)[0] for g in groups)
    error = {"one launch": 0.0, "separate": 0.0}
    for seed in range(4):
        args, kw, keys, unused = rotor_build(requests, source=source if compressed else 2, compressed=compressed,
                                             qscale=4.0, seed=200 + seed)
        positions, live = args[1], args[2].valid
        cs = torch.empty(len(positions), 64, dtype=torch.float32, device="cuda")
        rotor_rope._rope_cs[(1,)](positions, table, cs, table.shape[0] - 1, len(positions), BLOCK=128,
                                  num_warps=4, enable_fp_fusion=False)
        _, values = turned_exactly(exact_attention(args[0], args[6], keys, unused), cs)
        exact = (values.flatten(1) @ into @ out_of)[live]
        got = {"one launch": one_launch(rows, args, kw, table, status),
               "separate": separate(*groups, args, kw, table, status)}
        for path, out in got.items():
            error[path] += float((out[live].double() - exact).square().sum() / exact.square().sum())
            assert float(out[~live].abs().sum()) == 0.0
        assert torch.equal(got["one launch"], got["one launch"].half().float())     # FP16-rounded values
        for r in range(len(requests)):
            part = one_launch(rows, *request(args, kw, r), table, status)
            assert torch.equal(part, got["one launch"][int(args[2].qsl[r]):int(args[2].qsl[r + 1])]), r
    print(name, error)
    assert status.tolist() == [0, -2] and rows.meeting.item() % 1024 == 0
    assert error["one launch"] <= 1.01 * error["separate"]


@pytest.mark.parametrize("compressed", [True, False])
def test_every_row_count_keeps_the_rows_bits(compressed):
    groups = projections()
    rows, (table, status) = ds41_attend_rows.AttendRows(*groups), rope()
    args, kw, _, _ = rotor_build([(3000, 64)], compressed=compressed, seed=9)
    whole = one_launch(rows, args, kw, table, status)
    query, positions, step, req_slot, ring, window, sink = args
    for count in (1, 2, 7, 8, 9, 16, 17, 24, 25, 32, 33, 40, 48, 49, 63):
        first = SimpleNamespace(valid=step.valid[:count], token_req=step.token_req[:count],
                                qsl=torch.tensor([0, count], dtype=torch.int32, device="cuda"))
        mine = dict(kw, topk=kw["topk"][:count]) if kw else {}
        got = one_launch(rows, (query[:count], positions[:count], first, req_slot, ring, window[:count], sink), mine,
                         table, status)
        assert torch.equal(got, whole[:count]), count


def test_places_an_earlier_layer_left():
    rows, (table, status) = ds41_attend_rows.AttendRows(*projections()), rope()
    args, kw, _, _ = rotor_build([(3000, 9), (77, 5), (2000, 16)], seed=5)
    nowhere = -2 ** 31                  # no key's place
    places = torch.full((len(args[0]), 640), nowhere, dtype=torch.int32, device="cuda")
    want = one_launch(rows, args, kw, table, status)
    assert torch.equal(one_launch(rows, args, kw, table, status, places=(places, False)), want)
    assert bool((places != nowhere).all())
    kept = dict(kw, topk=torch.full_like(kw["topk"], -1), block_table=torch.full_like(kw["block_table"], -1))
    assert torch.equal(one_launch(rows, args, kept, table, status, places=(places, True)), want)


def test_graph_replays_with_new_rows():
    groups = projections()
    rows, (table, status) = ds41_attend_rows.AttendRows(*groups), rope()
    requests = [(5000, 6), (300, 4)]
    args, kw, _, _ = rotor_build(requests, seed=3)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = one_launch(rows, args, kw, table, status)
    for seed in (3, 4, 5, 6):
        other, more, _, _ = rotor_build(requests, seed=seed)
        for old, new in zip((*args[:2], *args[3:], args[2].valid, kw["cache"], kw["block_table"], kw["topk"]),
                            (*other[:2], *other[3:], other[2].valid, more["cache"], more["block_table"], more["topk"])):
            old.copy_(new)
        want = one_launch(rows, other, more, table, status)
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(actual, want)


def _graph_us(call, before, layers=20, replays=15):
    """Median us per call of ``call`` in a CUDA graph of ``layers`` calls, each behind ``before()`` (subtracted)."""
    def time(*calls):
        for fn in calls:
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(layers):
                for fn in calls:
                    fn()
        took = []
        for _ in range(replays):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            took.append(start.elapsed_time(end) / layers * 1e3)
        return statistics.median(took)
    return time(before, call) - time(before)


def bench(path):
    """us per layer, one launch / split attention + ``wo_a`` + ``wo_b``, back to back and behind 12 MB of weights read by
    another projection (the rest of a decode layer, which evicts machine code and operands from L2)."""
    groups = projections()
    rows, (table, status) = ds41_attend_rows.AttendRows(*groups), rope(16384)
    qa_kv = dense.Group([planes(dense.Q8, n, 5120, 50 + n) for n in (1280, 512)], groups[0].scratch)
    groups[0].use_spread(21)
    out = []
    for compressed in (True, False):
        for m in (1, 3, 6, 12, 17, 24, 32, 40, 48, 64):
            args, kw, _, _ = rotor_build([(4000 + 131 * r, 1) for r in range(m)], compressed=compressed)
            hidden = torch.randn(m, 5120, device="cuda").half()
            partial = torch.empty(m, 5120, dtype=torch.float32, device="cuda")
            turn = turns(args[1], table), status, 5
            step = SimpleNamespace(**vars(args[2]), positions=args[1], req_slot=args[3])
            more = {("layer" if k == "source" else k): v for k, v in kw.items()}

            def split():
                values = fused(args, kw, split=True, turn=turn)
                groups[1](groups[0](values.flatten(1))[0], [partial])
            calls = {"one launch": lambda: rows(args[0], step, *args[4:], turn, **more), "separate": split}
            row = {"rows": m, "compressed": compressed}
            for where, before in (("alone", lambda: None), ("behind", lambda: (qa_kv(hidden), qa_kv(hidden)))):
                for name in ("one launch", "separate", "separate", "one launch"):
                    row.setdefault(f"{where}, {name}", []).append(round(_graph_us(calls[name], before), 1))
            print(json.dumps(row), flush=True)
            out.append(row)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    bench(sys.argv[1])
