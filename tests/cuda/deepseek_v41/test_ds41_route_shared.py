"""The router whose projection the four linked GPUs of a half share (``ds41_route.route`` with a communicator) against each GPU
routing alone: the same bits on every rank, eager and in graphs, with ranks that start apart, between query launches in the same
mailbox and beside another stream's work. Needs the V100 cube mesh (8 GPUs)."""

import json
import random
import sys
import time

import pytest
import torch
from test_ds41_query_shared import run_ranks

ROWS = (1, 3, 6, 8, 9, 12, 16, 17, 24, 31, 32, 33, 47, 48, 49, 63, 64)
CALLS, REPLAYS = 12, 3


@pytest.mark.skipif(torch.cuda.device_count() < 8 or torch.cuda.get_device_capability() != (7, 0), reason="8 SM70 GPUs")
def test_the_shared_router_has_the_bits_of_a_gpus_own():
    reports = run_ranks(__file__)
    if not reports[0]["shared"]:
        pytest.skip("the visible GPUs have no fully linked halves")
    assert [r["errors"] for r in reports] == [[]] * len(reports)
    assert {r["calls"] for r in reports} == {len(ROWS) * CALLS * (1 + REPLAYS)}


def check(comm, rank):
    from providerone.cuda.sm70 import ds41_dense as dense
    from providerone.cuda.sm70 import ds41_gate, ds41_hc, ds41_query, ds41_route
    from test_ds41_query import EPS, inputs, layer, status, table
    from test_ds41_route import E, fused, operands

    rope, latch, meeting, side = table(), status(), ds41_hc.gate("cuda"), torch.cuda.Stream()
    *parts, index = layer(dense.Q8, 0, dense.Scratch("cuda", 0), index=True)
    query = ds41_query.QueryRows(*parts, EPS, index, ds41_query.Shares("cuda", comm))
    layers = [operands(1, i)[1:] for i in range(3)]
    shifts = [ds41_gate.fp16_shift(gate) for gate, _ in layers]
    placement = torch.where(torch.arange(E) % 4 == rank % 4, torch.arange(E) // 4, -1).to(torch.int32).cuda()
    busy, flag = torch.randn(2048, 2048, device="cuda"), torch.tensor([1], dtype=torch.int64, device="cuda")
    errors, calls, apart = [], 0, random.Random(rank)
    for rows in ROWS:
        assert ds41_route.shared(comm, rows)
        x = operands(rows, rows)[0]
        hidden, positions, valid = inputs(rows, rows)
        turns = ds41_query.rope_rows(positions, (rope, rope))[0]
        slots = torch.arange(rows, dtype=torch.int32, device="cuda")

        def run(comm):
            """Launches back to back: routes and, in ``counts``, which experts they took; before some of them a query launch."""
            outs, counts = [], torch.zeros(2, E, dtype=torch.int64, device="cuda")
            for i in range(CALLS):
                gate, bias = layers[i % len(layers)]
                if comm is not None and i % 3 == 1:
                    query(hidden, positions, turns, valid, status=latch, layer=i)
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    beside = busy @ busy
                outs += fused(x, gate, bias, meeting=meeting, shift=shifts[i % len(layers)], comm=comm, scratch_slot=rows - 1,
                              expert_to_local=placement if i % 2 else None, expert_counts=counts, expert_sample=flag, req_slot=slots)
                torch.cuda.current_stream().wait_stream(side)
                del beside
            return [*outs, counts]

        want = [t.clone() for t in run(None)]
        got = run(comm)
        calls += CALLS
        if not all(map(torch.equal, got, want)):
            errors.append(["eager", rows])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = run(comm)
        for turn in range(REPLAYS):
            for t in got[:-1]:
                t.zero_()
            time.sleep(apart.random() * 0.003)          # the ranks start apart
            graph.replay()
            calls += CALLS
            if not all(map(torch.equal, got, want)):
                errors.append(["graph", rows, turn])
        del graph
    if latch.tolist() != [0, -2] or meeting.item() % 1024:
        errors.append(["state", latch.tolist(), meeting.item()])
    return {"errors": errors, "calls": calls}


if __name__ == "__main__":
    from providerone.cuda.comm import NCCL
    from providerone.cuda.sm70.ds41_route import MAILBOX_LINES

    index, count, where = map(int, sys.argv[1:4])
    world = NCCL()
    world.open(index, count, "127.0.0.1", where, row_reduce=True, half128=MAILBOX_LINES)
    linked = world.small_gather is not None and world.small_gather.half128_slot() > 0
    report = {"shared": linked, **(check(world, index) if linked else {})}
    torch.cuda.synchronize()
    world.close()
    print(json.dumps(report), flush=True)
