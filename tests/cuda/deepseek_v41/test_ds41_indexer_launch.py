"""The decode indexer in one launch (``ds41_indexer``) against the four launches of ``index_shard.select_decode``: the same
positions and the same published pool on every rank, over key and query kinds, row counts, lengths and CTAs a row, eager and
in graphs whose queries and lengths change every call. Needs the V100 cube mesh (8 GPUs).

``python test_ds41_indexer_launch.py OUTPUT.json [bench | bench-wide]``: us per call in CUDA graphs, behind weight reads."""

import itertools
import json
import os
import socket
import statistics
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
K = 1024
ROWS = (1, 5, 6, 11, 16, 22, 33, 40, 44, 50, 51, 64)
PARTS = ((1, 1), (2, 3), (4, 1), (4, 2), (8, 1))        # (most, least)
FORMS = (("rows", 32 * K, 2), ("publish", 32 * K, 1), ("rows", 32 * K, 1), ("pool", 32 * K, 1), ("pool", 1024 * K, 1),
         ("rows", 128 * K, 2), ("publish", 128 * K, 1), ("rows", 256 * K, 2), ("publish", 256 * K, 1))
WIDE = {64 * K: 22, 128 * K: 11, 256 * K: 6}            # keys a row -> rows that must be admitted; more may be
# Wide rows, also of lengths that the whole form takes, and the rows that must be admitted.
WIDE_FORMS = {("rows", 1024 * K, 2): 40, ("publish", 1024 * K, 1): 11, ("rows", 1024 * K, 1): 20, ("rows", 32 * K, 2): 40,
              ("publish", 32 * K, 1): 40, ("publish", 256 * K, 1): 16}
WIDE_PARTS = ((1, 1), (3, 1), (5, 2), (13, 1), (16, 1))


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
def test_one_launch_selects_what_four_do():
    reports = run_ranks("check")
    if not reports[0]["lines"]:
        pytest.skip("the visible GPUs have no 128-byte-line gather")
    assert [r["errors"] for r in reports] == [[]] * len(reports)
    assert [r["clean"] for r in reports] == [True] * len(reports)       # the launch leaves the shared scratch as it found it
    # key modes, forms, rows, lengths
    assert {(r["cases"], r["calls"]) for r in reports} == {(5 * (len(FORMS) + len(WIDE_FORMS)) * len(ROWS) * 3, 10 * 50 * 20)}


class Frame:
    """A frame's operands for ``select_decode`` and its two forms. ``kind``: "rows"; "publish" (whole rows, and their pool);
    "pool" (the slots of the pool that ``published`` made for these rows)."""

    def __init__(self, comm, rank, selection, made, rows, index_class, ratio, kind, lengths, seed):
        from test_ds41_index_scores_grid import operands, positions_of

        from tensorfold.families.deepseek_v4.cuda.kernels import index_shard

        self.shard, self.comm, self.rank, self.selection = index_shard, comm, rank, selection
        self.layout, self.cache = made
        self.kind, self.ratio, self.width = kind, ratio, index_class // ratio
        q, w, self.table, self.valid, self.req = operands(rows, index_class, seed)     # the same on every rank
        self.packed = torch.cat([q[:, rank].flatten(1), w[:, rank]], 1).contiguous()
        self.pos = positions_of(lengths, ratio)
        self.pool = torch.empty(rows, 2048, dtype=torch.int32, device="cuda")

    def run(self, one, pool=None, most=None, least=None):
        """``one``: False, the four launches; True, the whole form; "wide", wide rows."""
        from tensorfold.cuda.sm70 import ds41_indexer

        hierarchy = None if self.kind == "rows" else (self.pool if pool is None else pool, 8, self.kind == "publish")
        keep = ds41_indexer.admitted, ds41_indexer.select
        ds41_indexer.admitted = lambda *a, wide=False, **k: (
            bool(one) and wide == (one == "wide") and keep[0](*a, wide=wide, most=most, least=least, **k))
        ds41_indexer.select = lambda *a, **k: keep[1](*a, **k, most=most, least=least)
        try:
            return self.shard.select_decode(self.packed, self.pos, self.valid, self.req, self.cache, self.table,
                                            layout=self.layout, source=0, ratio=self.ratio, width=self.width, rank=self.rank,
                                            comm=self.comm, selection=self.selection, hierarchy=hierarchy)
        finally:
            ds41_indexer.admitted, ds41_indexer.select = keep


def lengths_of(rows, most, seed):
    """Equal ones, and mixed frames around every edge: none, k, a pool block, a key block, a group of the ranks' blocks."""
    edges = [0, 1, 511, 512, 513, 519, 520, 521, 1024, 1025, 1535, 4095, most // 3, most // 2 + 5, most - 1, most]
    yield [min(8 * K, most) - 3 * i for i in range(rows)]
    yield [most - 7 * i for i in range(rows)]
    yield [min(edges[(seed + 5 * r) % len(edges)], most) for r in range(rows)]


def check(comm, rank):
    from test_ds41_index_scores_grid import KEYS, keys_for

    from tensorfold.cuda.sm70 import ds41_indexer
    from tensorfold.cuda.sm70.ds41_index_select import Selection

    errors, cases, calls, selection = [], 0, 0, Selection("cuda")
    for mode in KEYS:
        made = {ratio: keys_for(ratio, mode, 11 * ratio) for ratio in (1, 2)}
        for (kind, index_class, ratio), rows, form in [*((*x, True) for x in itertools.product(FORMS, ROWS)),
                                                       *((*x, "wide") for x in itertools.product(WIDE_FORMS, ROWS))]:
            for lengths in lengths_of(rows, index_class // ratio, cases):
                cases += 1
                positions = [n * ratio + (r % ratio if n else 0) for r, n in enumerate(lengths)]
                f = Frame(comm, rank, selection, made[ratio], rows, index_class, ratio, kind, positions, cases)
                if cases % 2:       # an eager row's table ends with the pages of its request
                    f.table = f.table[:, :max(int(f.pos.max()), 0) // f.layout.block_size + 1].contiguous()
                if kind == "pool":
                    f.kind = "publish"
                    f.run(False)
                    f.kind = "pool"
                name = f"{mode} {kind} {index_class // K}K/{ratio} {rows} rows {lengths[:3]} {form}"
                # More than 50 whole rows of 32,768 keys do not fit in the gather's mailbox: the four launches serve them.
                fits = ds41_indexer.admitted(comm, rows, f.width if kind != "pool" else 2048 * 8, wide=form == "wide",
                                             publishes=kind == "publish")
                if form == "wide":
                    expected = fits or rows > WIDE_FORMS[kind, index_class, ratio]
                elif f.width in WIDE and kind != "pool":
                    expected = fits or rows > WIDE[f.width]
                else:
                    expected = fits == (rows <= 50 or kind == "pool" or ratio == 2)
                if not expected:
                    errors.append(f"{name}: admission is {fits}")
                if not fits:
                    continue
                pools = [torch.full_like(f.pool, -7) for _ in range(2)] if kind == "publish" else [None, None]
                want = f.run(False, pools[0])
                for most, least in ((None, None), (PARTS if form is True else WIDE_PARTS)[cases % 5]):
                    if form == "wide" and most and not ds41_indexer.admitted(comm, rows, f.width, wide=True, most=most, least=least,
                                                                            publishes=kind == "publish"):
                        continue
                    got = f.run(form, pools[1], most, least)
                    if not torch.equal(want, got):
                        errors.append(f"{name}, parts {most}/{least}: {int((want != got).any(1).sum())} rows differ")
                    if pools[0] is not None and not torch.equal(*pools):
                        errors.append(f"{name}, parts {most}/{least}: pools differ")
    # New queries and lengths in every call of a graph, both forms on the same ones.
    wrong, side = torch.zeros((), dtype=torch.int64, device="cuda"), torch.cuda.Stream()
    made = {ratio: keys_for(ratio, "random", ratio) for ratio in (1, 2)}
    for (kind, index_class, ratio), rows, form in [*((*x, True) for x in itertools.product(FORMS[:2] + FORMS[3:4], (6, 44))),
                                                   (FORMS[6], 6, True), (("rows", 1024 * K, 2), 6, "wide"),
                                                   (("rows", 1024 * K, 2), 24, "wide"), (("publish", 1024 * K, 1), 6, "wide")]:
        most = index_class // ratio
        f = Frame(comm, rank, selection, made[ratio], rows, index_class, ratio, kind,
                  [(most - 300 * i) * ratio for i in range(rows)], 12)
        if kind == "pool":
            f.kind = "publish"
            f.run(False)
            f.kind = "pool"

        def body():
            for _ in range(20):
                f.packed.copy_(f.packed.roll(1, 0) if rows > 1 else f.packed)
                f.packed[:, 512:] += 0.01
                if kind != "pool":      # a pool belongs to its rows' lengths
                    f.pos.copy_((f.pos + 977 * ratio) % (most * ratio))
                pools = [torch.empty_like(f.pool) for _ in range(2)] if kind == "publish" else [None, None]
                want, got = f.run(False, pools[0]), f.run(form, pools[1])
                wrong.add_((want != got).any())
                if pools[0] is not None:
                    wrong.add_((pools[0] != pools[1]).any())
        side.wait_stream(torch.cuda.current_stream())      # the frame's operands, and its pool's calls on the same mailbox
        with torch.cuda.stream(side):
            body()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            body()
        for _ in range(50):
            graph.replay()
            calls += 20
        torch.cuda.synchronize()
        del graph
    if int(wrong):
        errors.append(f"{int(wrong)} results of {calls} graph calls differ")
    clean = not selection.scratch[4 * 160:4 * 160 + 2 * 160 * 512].any() and not (selection.scratch[:640].view(torch.int64) % 1024).any()
    return {"errors": errors[:20], "cases": cases, "calls": calls, "clean": bool(clean)}


def bench(comm, rank, wide=False):
    """us per call: the median replay of 40 in a graph, each behind 20 MB of weights read by a projection, less those reads
    alone; both orders, the lower median."""
    from ds41_planes import planes
    from test_ds41_index_scores_grid import keys_for

    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.cuda.sm70 import ds41_indexer
    from tensorfold.cuda.sm70.ds41_index_select import Selection

    selection, scratch, found = Selection("cuda"), dense.Scratch("cuda", 0), []
    reader = dense.Group([planes(dense.Q8, n, 5120, n) for n in (1280, 512)], scratch)
    small = torch.randn(1, 5120, device="cuda").half()

    def timed(*calls):
        for fn in calls * 2:
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(40):
                for fn in calls:
                    fn()
        times = []
        for _ in range(12):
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

    made = {ratio: keys_for(ratio, "random", ratio) for ratio in (1, 2)}
    base = timed(reads)
    if wide:            # the 1M class at long contexts, at 100K and 200K also beside the classes that hold them; then those classes
        cells = [*itertools.product((1024 * K,), (8 * K, 100_000, 200_000, 300_000, 500_000, 1_000_000), (1, 6, 12, 16, 24, 32, 40)),
                 *((c, c - 3000, rows) for c in (32 * K, 128 * K, 256 * K) for rows in (8, 16, 32, 52, 64))]
        for kind, ratio in (("rows", 2), ("publish", 1)):
            for index_class, tokens, rows in cells:
                f = Frame(comm, rank, selection, made[ratio], rows, index_class, ratio, kind, [tokens - i for i in range(rows)], 12)
                forms = {"four": lambda f=f: f.run(False)}
                row = {"kind": kind, "class": f"{index_class // K}K", "tokens": tokens, "rows": rows}
                parts = [most for most in (16, 13, 10, 8, 6, 5, 4, 3, 2, 1) if rows * most <= 80 and ds41_indexer.admitted(
                    comm, rows, f.width, wide=True, publishes=kind == "publish", most=most, least=2)]
                for most in parts[:3]:
                    forms[f"wide {most}"] = lambda f=f, most=most: f.run("wide", None, most, 2)
                holds = next(c for c in (32 * K, 128 * K, 256 * K, 1024 * K) if c >= tokens)
                if holds < 1024 * K and ds41_indexer.admitted(comm, rows, holds // ratio):
                    g = Frame(comm, rank, selection, made[ratio], rows, holds, ratio, kind, [tokens - i for i in range(rows)], 12)
                    forms[f"whole {holds // K}K"] = lambda g=g: g.run(True)
                for name in (*forms, *reversed(forms)):
                    us = round(timed(reads, forms[name]) - base, 1)
                    row[name] = min(row.get(name, us), us)
                found.append(row)
                if rank == 0:
                    print(json.dumps(row), file=sys.stderr, flush=True)
        return {"us": found}
    for kind, ratio in (("rows", 2), ("pool", 1), ("publish", 1)):
        for tokens, rows in itertools.product((4 * K, 8 * K, 30 * K), (1, 6, 11, 16, 22, 33, 44)):
            f = Frame(comm, rank, selection, made[ratio], rows, 32 * K, ratio, kind, [tokens - i for i in range(rows)], 12)
            if kind == "pool":
                f.kind = "publish"
                f.run(False)
                f.kind = "pool"
            row = {"kind": kind, "tokens": tokens, "rows": rows}
            forms = {"four": lambda: f.run(False)}
            for most, least in ((2, 2), (4, 1), (4, 2), (4, 4), (8, 1), (8, 2)):
                forms[f"one {most}/{least}"] = lambda most=most, least=least: f.run(True, None, most, least)
            for name in (*forms, *reversed(forms)):
                us = round(timed(reads, forms[name]) - base, 1)
                row[name] = min(row.get(name, us), us)
            found.append(row)
            if rank == 0:
                print(json.dumps(row), file=sys.stderr, flush=True)
    return {"us": found}


def trace(comm, rank):
    from ds41_planes import planes
    from test_ds41_index_scores_grid import keys_for

    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.cuda.sm70 import ds41_indexer
    from tensorfold.cuda.sm70.ds41_index_select import Selection

    selection, scratch = Selection("cuda"), dense.Scratch("cuda", 0)
    reader = dense.Group([planes(dense.Q8, n, 5120, n) for n in (1280, 512)], scratch)
    small = torch.randn(1, 5120, device="cuda").half()
    ext = ds41_indexer.extension()
    marks = torch.zeros(80 * 16, 32, dtype=torch.int64, device="cuda")
    made = {ratio: keys_for(ratio, "random", ratio) for ratio in (1, 2)}
    names = "queries scores own_select send receive order select maxima blocks".split()
    for kind, ratio in (("rows", 2), ("publish", 1)):
        for tokens, rows, most, shared in ((8 * K, 6, 13, 0), (100_000, 6, 13, 0), (100_000, 6, 13, 1), (300_000, 6, 13, 0), (300_000, 6, 13, 1),
                                           (300_000, 1, 16, 0), (300_000, 6, 8, 1), (1_000_000, 6, 13, 1)):
            f = Frame(comm, rank, selection, made[ratio], rows, 1024 * K, ratio, kind, [tokens - i for i in range(rows)], 12)
            f.req.clamp_(min=0)
            if shared:
                f.req.zero_()
            f.valid.fill_(True)
            f.pos.clamp_(max=tokens)
            ext.trace(marks)
            graph = torch.cuda.CUDAGraph()
            for _ in range(2):
                f.run("wide", None, most, 2)
            with torch.cuda.graph(graph):
                for _ in range(10):
                    reader(small)
                    reader(small)
                    f.run("wide", None, most, 2)
            found = []
            for _ in range(8):
                marks.zero_()
                graph.replay()
                torch.cuda.synchronize()
                m = marks[(marks[:, 9] > 0) & (marks[:, 3] > 0)].cpu().double()
                found.append(m)
            ext.trace(None)
            if rank == 0:
                us = lambda x: round(float(x) / 1290, 1)
                m = torch.cat(found)
                last = 7 if kind == "rows" else 9
                steps = {names[i]: (us((m[:, i + 1] - m[:, i]).median()), us((m[:, i + 1] - m[:, i]).max())) for i in range(last)}
                inner = lambda at, start: [us((m[:, at] - m[:, start]).median())] + [us((m[:, at + i + 1] - m[:, at + i]).median()) for i in range(5)]
                print(json.dumps({"kind": kind, "tokens": tokens, "rows": rows, "most": most, "one_chat": shared, "ctas": len(found[0]),
                                  "whole": (us((m[:, 9] - m[:, 0]).median()), us((m[:, 9] - m[:, 0]).max())), **steps,
                                  "own": inner(12, 2), "final": inner(20, 6)}), file=sys.stderr, flush=True)
    return {"us": []}


def rank_main(rank, world, port, mode):
    from tensorfold.cuda.comm import NCCL
    from tensorfold.families.deepseek_v4.cuda.kernels.index_shard import GATHER_BYTES

    comm = NCCL()
    comm.open(rank, world, "127.0.0.1", port, row_reduce=True, hier128=(80, 5120),
              gather128=max(GATHER_BYTES, 6400 * 120) if mode == "bench-wide" else GATHER_BYTES)
    lines = comm.small_gather is not None and comm.small_gather.gather128_slot() > 0
    report = {"lines": lines, **({"check": check, "bench": bench, "trace": trace, "bench-wide": partial(bench, wide=True)}[mode](comm, rank) if lines else {})}
    torch.cuda.synchronize()
    comm.close()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "rank":
        rank_main(*map(int, sys.argv[2:5]), sys.argv[5])
    else:
        reports = run_ranks(*sys.argv[2:3] or ("bench",))
        for row in reports[0]["us"]:
            print(json.dumps(row))
        Path(sys.argv[1]).write_text(json.dumps(reports, indent=1))
