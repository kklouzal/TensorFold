"""Multi-process small all-gather vs NCCL on SM70 GPUs with an NVLink cohort.

Each rank is a separate process with one visible GPU (``small_gather_worker.py``),
as in tensor-parallel serving. Checks bitwise equality with NCCL and with a
deterministic oracle (eager, in place, offset storage, capacity edge, NCCL above
capacity) and varying-data CUDA-graph replays; the row all-reduce against the
gathered partials summed in rank order and rounded to FP16 (eager and replayed
between gathers), the bulk row all-reduce (direct calls at 5-160 rows and 64 rows inside the graph)
against the same oracle, and the FP32-output bulk row all-reduce (direct calls at 1-73 rows of 2816/5632
with signed zeros, NaN, infinities and subnormals, and 40 x 5632 inside the graph) against the gathered
partials summed in rank order in FP32; the hierarchical all-reduce and its bulk variant (FP16 and FP32 sums at
1-26 rows, bulk FP16 at 1-97 rows, of 5120/2816 with the same special values, and 11 x 5120 and bulk 48 x 5120
inside the graph) and the one on 128-byte lines (1-97 rows of 5120/2816/32768, FP32 partials and FP16 pairs, and
38400 replayed calls with new values against the 16-byte lines) against the halves' ordered sums; once from a fresh generation sequence with the FP16-only
mailbox (FP32 sums refused) and once seeded just before the 32-bit generation wrap with the wide mailbox.
``TF_TEST_SMALL_GATHER_WORLD`` selects the rank count (default: all visible
GPUs, at most 8); the visible GPUs must form a cohort with NVLink routes.
"""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorfold.cuda import small_gather

ROOT = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).with_name("small_gather_worker.py")


def _devices():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = [value for value in visible.split(",") if value] if visible else [
        str(index) for index in range(torch.cuda.device_count())]
    world = int(os.environ.get("TF_TEST_SMALL_GATHER_WORLD", min(8, len(devices))))
    return devices[:world]


def _port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


pytestmark = pytest.mark.skipif(
    torch.cuda.get_device_capability() != (7, 0) or len(_devices()) < 2,
    reason="needs at least two SM70 GPUs")


@pytest.mark.parametrize("seed, wide", [(-1, 0), (0xFFFFFFFF - 3, 1)], ids=["fresh", "near-wrap-wide"])
def test_small_gather_matches_nccl_bitwise_eager_and_in_graph(seed, wide):
    devices = _devices()
    world, port = len(devices), _port()
    bulk = 16 * world * (160 * 2560 * 4 // (16 * world))  # FP32 partials of up to 160 x 2560 rows per rank
    environment = {**os.environ, small_gather.ENV: str(small_gather.MAX_CAPACITY), small_gather.BULK_ENV: str(bulk),
                   "PYTHONUNBUFFERED": "1",
                   "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    workers = [subprocess.Popen([sys.executable, str(WORKER), str(rank), str(world), str(port), str(seed), "200", str(wide)],
                                env={**environment, "CUDA_VISIBLE_DEVICES": devices[rank]},
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
               for rank in range(world)]
    reports, failures = [], []
    for rank, worker in enumerate(workers):
        try:
            out, err = worker.communicate(timeout=900)
        except subprocess.TimeoutExpired:
            for other in workers:
                other.kill()
            pytest.fail(f"rank {rank} timed out")
        if worker.returncode:
            failures.append(f"rank {rank} exited {worker.returncode}: {err[-4000:]}")
            continue
        reports.append(json.loads(out.strip().splitlines()[-1]))
    assert not failures, failures
    enabled = {report["enabled"] for report in reports}
    assert len(enabled) == 1, "ranks disagreed on selecting the small all-gather"
    if enabled == {False}:
        pytest.skip("the visible GPUs lack the NVLink routes the small all-gather requires")
    assert [report["errors"] for report in reports] == [[]] * world
    assert all(report["capacity"] == small_gather.MAX_CAPACITY and report["eager_cases"] > 0
               and report["graph_replays"] == 200 and report["reduced_shapes"] >= 5 for report in reports)
    if 2560 % (8 * world) == 0:
        assert all(report["bulk_shapes"] == 7 for report in reports)
    # FP32 sums: refused without the wide mailbox; with it every shape up to the 160 x 2560 FP32 ceiling.
    expected = 0 if not wide else sum(rows * dims <= 160 * 2560 for dims in (2816, 5632)
                                      for rows in (1, 2, 5, 16, 40, 72, 73) if dims % (8 * world) == 0)
    assert all(report["f32_shapes"] == expected for report in reports)
    # FP32 LL sums (the worker flags any shape reduce_lines admits but the call refuses): at least 1/2/5 rows of
    # either width fit the 256 KiB mailbox
    assert all(report["ll32_shapes"] >= 6 for report in reports)
    # Hierarchical all-reduce: on qualifying cohorts (the V100 hybrid cube mesh) every shape up to the mailbox:
    # FP16 rows * dims / h / 2 * 1.5 and FP32 * 2 lines within capacity / 8 (25 rows of 5120 fit FP32, 26 do not).
    hier = {report["hier"] for report in reports}
    assert len(hier) == 1, "ranks disagreed on the hierarchical all-reduce"
    if hier == {True}:
        lines = small_gather.MAX_CAPACITY // 8
        expected = sum(rows * dims // (world // 2) // 2 * scale <= lines
                       for dims in (5120, 2816) for rows in (1, 2, 5, 6, 11, 16, 25, 26) for scale in (1.5, 2)
                       if dims % (2 * world) == 0)
        assert all(report["hier_shapes"] == expected for report in reports)
        # the hierarchical bulk mailbox admits FP32 partials of up to 96 x 5120 per rank in at most 256 units
        # (rows x segments of up to 256 four-column vectors of the part dims / h)
        expected = sum(rows * dims <= 96 * 5120 and rows * -(-dims // (world // 2) // 4 // 256) <= 256
                       for dims in (5120, 2816) for rows in (1, 7, 34, 48, 96, 97) if dims % (2 * world) == 0)
        assert all(report["hier_bulk_shapes"] == expected for report in reports)
        # 128-byte lines: slots for 96 x 5120 FP32 partials, FP32 sums up to half of them
        units = lambda rows, dims: -(-rows * -(-(dims // (world // 2)) // 60) // 4)
        expected = sum(2 * (units(rows, dims) * scale <= units(96, 5120)) for scale in (1, 2)
                       for dims in (5120, 2816, 32768) for rows in (1, 3, 7, 16, 48, 96, 97) if dims % (2 * world) == 0)
        assert all(report["hier128_shapes"] == expected for report in reports)
