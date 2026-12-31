"""Gemma 4 SM70 teacher-forced scoring in head blocks (engine._score): every row's scores and a last chunk's last
row are bitwise those of one whole-forward block, the pre-block path, over every rank of a threaded fake
communicator. CPU always; CUDA too when a GPU is visible (the reduction launch configurations differ there).
Logits on a coarse grid make ties in the shard top-k, across ranks and in the merged top-k."""

import itertools
import struct
import threading

import pytest
import torch

from providerone.cuda.tp_rows import score_rows
from providerone.families.gemma4.sm70 import engine as E

CUDA = torch.cuda.is_available()
# (device, world, shard width, row counts): CUDA takes the serving shard width (262,144-token vocabulary over 8)
CASES = [("cpu", 2, 32768, (1, 15, 16, 17, 255, 256, 257, 271, 512, 513, 600))]
if CUDA:
    CASES.append(("cuda", 8, 32768, (*range(1, 34), 255, 256, 257, 271, 300, 511, 512, 513, 527, 768, 1000, 1024,
                                     1025, 1039, 2048, 4096)))


class Cohort:
    """all_gather across ``world`` threads (one per rank): every rank's source, rank-major, into ``dst``."""

    def __init__(self, world):
        self.world, self.slots, self.barrier = world, [None] * world, threading.Barrier(world)

    def rank(self, r):
        cohort = self

        class Comm:
            def all_gather(self, src, dst):
                cohort.slots[r] = src.clone()
                cohort.barrier.wait()
                dst.view(cohort.world, -1).copy_(torch.stack([s.reshape(-1) for s in cohort.slots]))
                cohort.barrier.wait()

        comm = Comm()
        comm.cohort = cohort
        return comm


class Head:
    """Target.head stand-in: rows [start, stop) of this rank's logits copied into one shared scratch (as the
    "logits" buffer: a later block overwrites the earlier one), recording the blocks."""

    def __init__(self, logits):
        self.logits, self.scratch, self.blocks = logits, torch.empty_like(logits), []

    def head(self, x, start, stop):
        self.blocks.append((start, stop))
        out = self.scratch[:stop - start]
        out.copy_(self.logits[start:stop])
        return out


def engines(device, world, shard, rows, seed):
    g = torch.Generator().manual_seed(seed)
    cohort = Cohort(world)
    out = []
    for r in range(world):
        e = object.__new__(E.Gemma4SM70Engine)
        e.rank, e.world, e.comm = r, world, cohort.rank(r)
        e._gather = torch.empty(world * 16 * shard, dtype=torch.float32, device=device)
        logits = (torch.randint(-48, 48, (rows, shard), generator=g).float() / 8).to(device)
        e.target = Head(logits)
        out.append(e)
    targets = torch.randint(0, world * shard, (rows + 1,), generator=g).tolist()
    return out, targets


def run(es, fn):
    results, errors = [None] * len(es), []

    def work(r):
        try:
            results[r] = fn(es[r])
        except BaseException as error:  # noqa: BLE001 - reported on the test thread
            errors.append(error)
            es[r].comm.cohort.barrier.abort()          # peers waiting in a gather fail instead of hanging

    threads = [threading.Thread(target=work, args=(r,)) for r in range(len(es))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    return results


def bits(value):
    if isinstance(value, float):
        return struct.pack("<d", value)
    if isinstance(value, list):
        return [bits(v) for v in value]
    return value


def check(device, world, shard, rows):
    es, targets = engines(device, world, shard, rows, seed=rows)
    score, x = targets[1:], torch.empty(rows, 1)
    whole = run(es, lambda e: (score_rows(e.comm, e.rank, e.world, e.target.logits, score),
                                e._gathered(e.target.logits[-1:])))
    blocked = run(es, lambda e: e._score(x, score, True))
    for r in range(world):
        (ws, wl), (bs, bl) = whole[r], blocked[r]
        assert bits(list(ws)) == bits(list(bs)), (device, rows, r)
        assert torch.equal(wl.view(torch.int32), bl.view(torch.int32)), (device, rows, r)
        blocks = es[r].target.blocks
        assert blocks[0][0] == 0 and blocks[-1][1] == rows
        assert all(a[1] == b[0] for a, b in itertools.pairwise(blocks))
        assert max(b - a for a, b in blocks) <= E.SCORE_ROWS
        assert min(b - a for a, b in blocks) >= min(rows, 16)
    assert bits(list(run(es, lambda e: e._score(x, score, False))[0])) == bits(list(blocked[0][0]))


@pytest.mark.parametrize("device,world,shard,counts", CASES, ids=[c[0] for c in CASES])
def test_blocked_scores_equal_the_whole_forward_bitwise(device, world, shard, counts):
    for rows in counts:
        check(device, world, shard, rows)
