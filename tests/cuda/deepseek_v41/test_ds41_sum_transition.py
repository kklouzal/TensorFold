"""ds41_hc.transition of a sum it makes itself (``Collectives.pending``) against the sum's own launch and the transition of
its rows: the same bits, eager and in graphs whose operands change every call. Needs the V100 cube mesh (8 GPUs).

``python test_ds41_sum_transition.py OUTPUT.json``: us per boundary in CUDA graphs, one launch and two; ``... OUTPUT.json
ahead``: us of a boundary and the launch after it, by what of that launch's weights the boundary fetches to the L2 cache."""

import json
import os
import socket
import statistics
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
ROWS = (1, 2, 5, 6, 8, 11, 16, 22, 40, 44, 64, 80)


def run_ranks(*mode, world=8):
    from tensorfold.cuda import small_gather

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else [str(i) for i in range(world)]
    paths = [str(ROOT / "src"), str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]
    environment = {**os.environ, small_gather.ENV: str(small_gather.MAX_CAPACITY), "PYTHONPATH": os.pathsep.join(paths)}
    ranks = [subprocess.Popen([sys.executable, __file__, "rank", str(r), str(world), str(port), *mode],
                              env={**environment, "CUDA_VISIBLE_DEVICES": devices[r]}, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for r in range(world)]
    reports = []
    try:
        for r, rank in enumerate(ranks):
            out, err = rank.communicate(timeout=900)
            assert rank.returncode == 0, f"rank {r}: {err[-4000:]}"
            reports.append(json.loads(out.strip().splitlines()[-1]))
    finally:
        for rank in ranks:
            rank.kill()
    return reports


@pytest.mark.skipif(torch.cuda.device_count() < 8 or torch.cuda.get_device_capability() != (7, 0), reason="8 SM70 GPUs")
def test_one_launch_gives_the_bits_of_two():
    reports = run_ranks("check")
    if not reports[0]["lines"]:
        pytest.skip("the visible GPUs are not the halves of a cube mesh")
    assert [r["errors"] for r in reports] == [[]] * len(reports)
    assert all(r["cases"] == len(ROWS) * 6 and r["calls"] == 2 * 3 * 100 * 40 for r in reports)


def sums(rows, rank, seed):
    """The three kinds of a branch's partials, ``Collectives.pending``'s operands: FP32, an FP16 pair, weighted rows."""
    g = torch.Generator(device="cuda").manual_seed(1000 * seed + rank)
    half = lambda *shape: (torch.randn(*shape, generator=g, device="cuda") * 3).half()
    weights = torch.rand(rows, 6, generator=g, device="cuda")
    weights *= torch.rand(rows, 6, generator=g, device="cuda") < 0.6
    return {"FP32": (half(rows, 5120).float() * 1.0001,), "pair": (half(rows, 5120), half(rows, 5120)),
            "weighted": (half(rows * 6, 5120), half(rows, 5120), weights)}


def boundary(rows, seed):
    from test_ds41_hc import operands, plain

    v = plain(rows, seed)       # the same on every rank
    return v.pop("residual"), {k: x for k, x in operands({**v, "residual": None}).items() if k != "y"}


def check(c, rank):
    from tensorfold.cuda.sm70 import ds41_hc

    same = lambda a, b: all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(a, b))
    gate, errors, cases = ds41_hc.gate("cuda"), [], 0
    for rows in ROWS:
        residual, rest = boundary(rows, rows)
        for name, more in sums(rows, rank, rows).items():
            for mix in (True, False):
                own = {k: x for k, x in rest.items() if mix or k not in ("fn", "scale", "base")}
                a, b = residual.clone(), residual.clone()
                want = ds41_hc.transition(a, c.pending(*more).now(), gate=gate, **own)
                got = ds41_hc.transition(b, c.pending(*more), gate=gate, **own)
                pick = slice(None if mix else 1)
                if not same((*got[pick], b), (*want[pick], a)):
                    errors.append(f"{name} {rows} rows, next {mix}")
                cases += 1
    # New partials in every call of a graph, both forms on the same ones: a sum taken before its lines are there, or a mix
    # before it is solved, shows as a difference.
    wrong, calls, side = torch.zeros((), dtype=torch.int64, device="cuda"), 0, torch.cuda.Stream()
    for rows in (6, 44):
        residual, rest = boundary(rows, 7 + rows)
        for more in sums(rows, rank, rows).values():
            moving = more[0]

            def body():
                for _ in range(40):
                    moving.copy_((moving.float() * 1.37 + 0.11 * rank + 0.01).frac_())
                    a, b = residual.clone(), residual.clone()
                    want = ds41_hc.transition(a, c.pending(*more).now(), gate=gate, **rest)
                    got = ds41_hc.transition(b, c.pending(*more), gate=gate, **rest)
                    for x, y in ((a, b), *zip(want, got)):
                        wrong.add_((x != y).any())
            with torch.cuda.stream(side):
                body()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                body()
            for _ in range(100):
                graph.replay()
                calls += 40
            torch.cuda.synchronize()
            del graph
    if int(wrong):
        errors.append(f"{int(wrong)} results of {calls} graph calls differ")
    return {"errors": errors, "cases": cases, "calls": calls, "met": int(gate.item()) % 1024 == 0}


def timed(*calls):
    """us of the calls one after another: the median replay of 40 times them in a graph."""
    for _ in range(2):
        for fn in calls:
            fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(40):
            for fn in calls:
                fn()
    times = []
    for _ in range(15):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1e3 / 40)
    return statistics.median(times)


def weight_reads():
    """A call that reads 20 MB of weights by a projection: what a layer reads between two boundaries, at least."""
    from test_ds41_dense_spread import planes

    from tensorfold.cuda.sm70 import ds41_dense as dense

    reader = dense.Group([planes(dense.Q8, n, 5120, n) for n in (1280, 512)], dense.Scratch("cuda", 0))
    small = torch.randn(1, 5120, device="cuda").half()

    def reads():
        reader(small)
        reader(small)
    return reads


def ahead(c, rank):
    """us of a boundary and the launch after it behind other reads, less those: the decode layer's first launch and its
    mixture of experts, nothing or the start of their weights fetched by the boundary. Forms in turn, there and back."""
    import test_ds41_query as query
    from test_ds41_shared_fork import layer_and_target

    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.cuda.sm70 import ds41_hc, ds41_query

    gate, reads, found = ds41_hc.gate("cuda"), weight_reads(), []
    parts = query.layer(dense.Q5K, 0, index=True)
    first, latch, rope = ds41_query.QueryRows(*parts[:4], query.EPS, parts[4]), query.status(), query.table()
    layer, owner = layer_and_target(29, 29, seed=1)
    weights = {0: ()}
    for groups in (1, 2, 4):
        weights[groups] = [part for m in parts[0].members for part in m.leading(groups, 4)]
    router = layer.gate.nbytes
    fetched = {"query": weights, "experts": {0: (), 0.5: [(layer.gate, router // 32 // 64 * 64, router // 16)],
                                             1: [(layer.gate, router, router)]}}
    base = timed(reads)
    for rows in (1, 2, 4, 6, 8, 11, 16, 22, 32, 44):
        residual, rest = boundary(rows, rows)
        x, positions, valid = query.inputs(rows, rows)
        turns = ds41_query.rope_rows(positions, (rope, rope))[0]
        after = {"query": lambda: first(x, positions, turns, valid, status=latch, layer=0),
                 "experts": lambda: owner._mixture(layer, x, None)}
        more = sums(rows, rank, rows)["weighted"]
        for name, forms in fetched.items():
            row = {"rows": rows, "next": name}
            for part in (*forms, *reversed(forms)):
                us = timed(reads, lambda: ds41_hc.transition(residual, c.pending(*more), gate=gate, ahead=forms[part], **rest),
                           after[name]) - base
                row.setdefault(str(part), []).append(round(us, 2))
            found.append(row)
    return {"us": found}


def bench(c, rank):
    """us per boundary behind other reads, less those; both orders, the lower."""
    from tensorfold.cuda.sm70 import ds41_hc

    gate, reads, found = ds41_hc.gate("cuda"), weight_reads(), []
    for rows in (1, 6, 11, 16, 22, 33, 44, 64):
        residual, rest = boundary(rows, rows)
        for name, more in sums(rows, rank, rows).items():
            if name == "pair":
                continue
            forms = {"two": lambda: ds41_hc.transition(residual, c.pending(*more).now(), gate=gate, **rest),
                     "one": lambda: ds41_hc.transition(residual, c.pending(*more), gate=gate, **rest)}
            row = {"rows": rows, "sum": name}
            for where, before in (("alone", ()), ("behind reads", (reads,))):
                base = timed(*before) if before else 0.0
                for form in ("two", "one", "one", "two"):
                    us = round(timed(*before, forms[form]) - base, 1)
                    key = f"{where}, {form}"
                    row[key] = min(row.get(key, us), us)
            found.append(row)
    return {"us": found}


def rank_main(rank, world, port, mode):
    from tensorfold.cuda.comm import NCCL
    from tensorfold.families.deepseek_v4.cuda.collectives import Collectives

    comm = NCCL()
    comm.open(rank, world, "127.0.0.1", port, row_reduce=True, hier128=(80, 5120))
    c = Collectives(comm)
    lines = comm.small_gather is not None and comm.small_gather.hier128_units(80, 5120) > 0
    report = {"lines": lines, **({"check": check, "bench": bench, "ahead": ahead}[mode](c, rank) if lines else {})}
    torch.cuda.synchronize()
    comm.close()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "rank":
        rank_main(*map(int, sys.argv[2:5]), sys.argv[5])
    else:
        reports = run_ranks(*(sys.argv[2:] or ("bench",)))
        for row in reports[0]["us"]:
            print(json.dumps(row))
        Path(sys.argv[1]).write_text(json.dumps(reports, indent=1))
