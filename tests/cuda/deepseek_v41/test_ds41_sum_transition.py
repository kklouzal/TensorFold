"""ds41_hc.transition of a sum it makes itself (``Collectives.pending``) and of one whose partials a projection has sent ahead
(``Collectives.ahead``) against the sum's own launch and the transition of its rows: the same bits, eager and in graphs whose
operands change every call. Needs the V100 cube mesh (8 GPUs).

``python test_ds41_sum_transition.py OUTPUT.json``: us per boundary in CUDA graphs, one launch and two; us of a projection
and its boundary, stored and sent ahead."""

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
AHEAD = (1, 2, 5, 6, 8, 9, 11, 16, 17, 22, 24, 31, 32)
ATTEND = (1, 7, 8, 16, 17, 24, 25, 32, 40, 48, 64)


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
    assert all(r["cases"] == len(ROWS) * 6 + (len(AHEAD) * 3 + len(ATTEND) * 2) * 2 and r["calls"] == (2 * 3 + 2) * 100 * 40 for r in reports)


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


def projection(fmt, rank):
    """A rank's [5120, 1024] projection of random planes, as the attention's last one."""
    from test_ds41_dense_spread import planes

    from tensorfold.cuda.sm70 import ds41_dense as dense

    return dense.Group([planes(fmt, 5120, 1024, 31 * rank + fmt)], dense.Scratch("cuda", 0))


def attention(rows, compressed, rank):
    """``ds41_attend_rows`` over a rank's own rows and projections: its partials, or with ``later`` that sum."""
    from test_ds41_attend_rows import one_launch, projections, rope
    from test_sm70_ds41_sparse_attention import rotor_build

    from tensorfold.cuda.sm70 import ds41_attend_rows

    launch, (table, status) = ds41_attend_rows.AttendRows(*projections(seed=2 * rank)), rope()
    args, kw, _, _ = rotor_build([(3000, rows)], compressed=compressed, seed=100 * rank + rows)
    return lambda later=None: one_launch(launch, args, kw, table, status, later)


def stored(c, group, x):
    partial = torch.empty(x.shape[0], 5120, dtype=torch.float32, device="cuda")
    group(x, [partial])
    return c.pending(partial)


def check(c, rank):
    from tensorfold.cuda.sm70 import ds41_dense as dense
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
    g = torch.Generator(device="cuda").manual_seed(rank)
    for fmt in (dense.E8, dense.Q5K, dense.Q8):
        group = projection(fmt, rank)
        for rows in AHEAD:
            residual, rest = boundary(rows, rows)
            x = torch.randn(rows, 1024, generator=g, device="cuda").half()
            for mix in (True, False):
                own = {k: v for k, v in rest.items() if mix or k not in ("fn", "scale", "base")}
                a, b = residual.clone(), residual.clone()
                want = ds41_hc.transition(a, stored(c, group, x), gate=gate, **own)
                got = ds41_hc.transition(b, group.ahead(x, c.ahead(len(x), 5120)), gate=gate, **own)
                pick = slice(None if mix else 1)
                if not same((*got[pick], b), (*want[pick], a)):
                    errors.append(f"ahead, format {fmt}, {rows} rows, next {mix}")
                cases += 1
    for rows in ATTEND:
        residual, rest = boundary(rows, rows)
        for compressed in (True, False):
            attend = attention(rows, compressed, rank)
            for mix in (True, False):
                own = {k: v for k, v in rest.items() if mix or k not in ("fn", "scale", "base")}
                a, b = residual.clone(), residual.clone()
                want = ds41_hc.transition(a, c.pending(attend()), gate=gate, **own)
                got = ds41_hc.transition(b, attend(c.ahead(rows, 5120)), gate=gate, **own)
                pick = slice(None if mix else 1)
                if not same((*got[pick], b), (*want[pick], a)):
                    errors.append(f"ahead, attention of {rows} rows, compressed {compressed}, next {mix}")
                cases += 1
    for rows in (6, 22):
        residual, rest = boundary(rows, 7 + rows)
        x = torch.randn(rows, 1024, generator=g, device="cuda").half()

        def body():
            for _ in range(40):
                x.copy_((x.float() * 1.37 + 0.11 * rank + 0.01).frac_())
                a, b = residual.clone(), residual.clone()
                want = ds41_hc.transition(a, stored(c, group, x), gate=gate, **rest)
                got = ds41_hc.transition(b, group.ahead(x, c.ahead(len(x), 5120)), gate=gate, **rest)
                for p, q in ((a, b), *zip(want, got)):
                    wrong.add_((p != q).any())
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


def bench(c, rank):
    """us per boundary: the median replay of 40 in a graph, each behind 20 MB of weights read by a projection (what a layer
    reads between two boundaries, at least), less those reads alone; both orders, the lower median."""
    from test_ds41_dense_spread import planes

    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.cuda.sm70 import ds41_hc

    gate, scratch, found = ds41_hc.gate("cuda"), dense.Scratch("cuda", 0), []
    reader = dense.Group([planes(dense.Q8, n, 5120, n) for n in (1280, 512)], scratch)
    small = torch.randn(1, 5120, device="cuda").half()

    def timed(*calls):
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

    def reads():
        reader(small)
        reader(small)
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
    group = projection(dense.Q8, rank)
    for rows in (1, 6, 8, 11, 16, 22, 24, 32):
        residual, rest = boundary(rows, rows)
        x, row = torch.randn(rows, 1024, device="cuda").half(), {"rows": rows, "sum": "projection"}
        forms = {"stored": lambda: ds41_hc.transition(residual, stored(c, group, x), gate=gate, **rest),
                 "ahead": lambda: ds41_hc.transition(residual, group.ahead(x, c.ahead(len(x), 5120)), gate=gate, **rest)}
        for where, before in (("alone", ()), ("behind reads", (reads,))):
            base = timed(*before) if before else 0.0
            for i, form in enumerate(("stored", "ahead", "ahead", "stored")):
                row[f"{where}, {form} {1 + i // 2}"] = round(timed(*before, forms[form]) - base, 1)
        found.append(row)
    for rows in (24, 32, 40, 64):
        (residual, rest), attend = boundary(rows, rows), attention(rows, True, rank)
        row = {"rows": rows, "sum": "attention"}
        forms = {"stored": lambda: ds41_hc.transition(residual, c.pending(attend()), gate=gate, **rest),
                 "ahead": lambda: ds41_hc.transition(residual, attend(c.ahead(rows, 5120)), gate=gate, **rest)}
        for where, before in (("alone", ()), ("behind reads", (reads,))):
            base = timed(*before) if before else 0.0
            for i, form in enumerate(("stored", "ahead", "ahead", "stored")):
                row[f"{where}, {form} {1 + i // 2}"] = round(timed(*before, forms[form]) - base, 1)
        found.append(row)
    return {"us": found}


def rank_main(rank, world, port, mode):
    from tensorfold.cuda.comm import NCCL
    from tensorfold.families.deepseek_v4.cuda.collectives import Collectives

    comm = NCCL()
    comm.open(rank, world, "127.0.0.1", port, row_reduce=True, hier128=(80, 5120))
    c = Collectives(comm)
    lines = comm.small_gather is not None and comm.small_gather.hier128_units(80, 5120) > 0
    report = {"lines": lines, **({"check": check, "bench": bench}[mode](c, rank) if lines else {})}
    torch.cuda.synchronize()
    comm.close()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "rank":
        rank_main(*map(int, sys.argv[2:5]), sys.argv[5])
    else:
        reports = run_ranks("bench")
        for row in reports[0]["us"]:
            print(json.dumps(row))
        Path(sys.argv[1]).write_text(json.dumps(reports, indent=1))
