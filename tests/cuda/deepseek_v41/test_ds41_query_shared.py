"""The query launch whose QA and KV tiles the four linked GPUs of a half share (``ds41_query.Shares`` with a communicator)
against each GPU computing all of them: the same bits on every rank, eager and in graphs, with ranks that start apart.
Needs the V100 cube mesh (8 GPUs)."""

import json
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
ROWS = (1, 3, 6, 8, 9, 12, 16, 17, 24, 31, 32, 33, 48, 63, 64)
CALLS = 12


def run_ranks(script=__file__, world=8):
    """The JSON that each of ``world`` processes of a test file, one a GPU, prints last."""
    from providerone.cuda import small_gather

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else [str(i) for i in range(world)]
    paths = [str(ROOT / "src"), str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]
    environment = {**os.environ, small_gather.ENV: str(small_gather.MAX_CAPACITY), "PYTHONPATH": os.pathsep.join(paths)}
    ranks = [subprocess.Popen([sys.executable, script, str(r), str(world), str(port)],
                              env={**environment, "CUDA_VISIBLE_DEVICES": devices[r]}, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for r in range(world)]
    reports = []
    try:
        for r, rank in enumerate(ranks):
            out, err = rank.communicate(timeout=600)
            assert rank.returncode == 0, f"rank {r}: {err[-4000:]}"
            reports.append(json.loads(out.strip().splitlines()[-1]))
    finally:
        for rank in ranks:
            rank.kill()
    return reports


@pytest.mark.skipif(torch.cuda.device_count() < 8 or torch.cuda.get_device_capability() != (7, 0), reason="8 SM70 GPUs")
def test_shared_projections_have_the_bits_of_a_gpus_own():
    reports = run_ranks()
    if not reports[0]["shared"]:
        pytest.skip("the visible GPUs have no fully linked halves")
    assert [r["errors"] for r in reports] == [[]] * len(reports)
    assert [r["latch"] for r in reports] == [[0, -2]] * len(reports)
    assert {r["calls"] for r in reports} == {len(ROWS) * (CALLS + 3 * CALLS)}


def check(comm, rank):
    from providerone.cuda.sm70 import ds41_dense as dense
    from providerone.cuda.sm70 import ds41_query
    from test_ds41_query import EPS, inputs, layer, status, table

    rope, latch, own, apart = table(), status(), dense.Scratch("cuda", 0), random.Random(rank)
    formats = dense.Q8, dense.Q5K
    parts = [layer(formats[i % 2], i, own, rows=formats[i // 2], index=True) for i in range(4)]
    forms = [[ds41_query.QueryRows(*p[:4], EPS, p[4], shares) for p in parts]
             for shares in (ds41_query.Shares("cuda", comm), ds41_query.Shares("cuda"))]
    errors, calls = [], 0
    for rows in ROWS:
        x, positions, valid = inputs(rows, rows)
        valid[rows // 3] = rows < 3
        turns = ds41_query.rope_rows(positions, (rope, rope))[0]
        slots = torch.arange(rows, dtype=torch.int32, device="cuda")

        def run(form):
            """Launches back to back, the layers in turn: an indexer layer's operands and the rings of every other one."""
            outs = []
            for i in range(CALLS):
                extra = {}
                if i % 2:
                    extra = {"index": torch.empty(rows, 516, dtype=torch.float16, device="cuda"),
                             "ring": (torch.zeros(rows + 1, 128, 528, dtype=torch.uint8, device="cuda"), slots)}
                outs += form[i % len(form)](x, positions, turns, valid, status=latch, layer=i, **extra)
                outs += [extra["index"], extra["ring"][0]] if extra else []
            return outs

        want = [t.clone() for t in run(forms[1])]
        got = run(forms[0])
        calls += CALLS
        if not all(map(torch.equal, got, want)):
            errors.append(["eager", rows])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = run(forms[0])
        for turn in range(3):
            for t in got:
                t.zero_()
            time.sleep(apart.random() * 0.003)          # the ranks start apart
            graph.replay()
            calls += CALLS
            if not all(map(torch.equal, got, want)):
                errors.append(["graph", rows, turn])
        del graph
    return {"errors": errors, "calls": calls, "latch": latch.tolist()}


if __name__ == "__main__":
    from providerone.cuda.comm import NCCL
    from providerone.cuda.sm70.ds41_query import MAILBOX_LINES

    index, count, where = map(int, sys.argv[1:4])
    world = NCCL()
    world.open(index, count, "127.0.0.1", where, row_reduce=True, half128=MAILBOX_LINES)
    linked = world.small_gather is not None and world.small_gather.half128_slot() > 0
    report = {"shared": linked, **(check(world, index) if linked else {})}
    torch.cuda.synchronize()
    world.close()
    print(json.dumps(report), flush=True)
