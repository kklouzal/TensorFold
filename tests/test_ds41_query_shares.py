"""Who computes the query launch's and the compressor's projections (``ds41_query.Shares``), without a GPU: a half that has the
mailbox shares them, each launch inside one loan of it; every other cohort's GPUs compute all of them from a mailbox of their
own."""

import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from providerone.cuda import comm as comm_module
from providerone.cuda.sm70 import ds41_compress, ds41_query


class Native:
    """The extension: every call in ``log``."""

    ROW_BYTES, OWN_MAILBOX = 528, 2 * ds41_query.MAILBOX_LINES * 128 + 16

    def __init__(self, log):
        self.log = log

    def own_call(self, box):
        self.log.append(("own", box.dtype, box.nbytes, int(box.count_nonzero())))
        return b"own"

    def work_floats(self, tiles):
        return tiles

    def run(self, x, *operands):
        self.log.append(("run", operands[-1]))


@pytest.fixture
def log(monkeypatch):
    log = []
    for module in (ds41_query, ds41_compress):
        monkeypatch.setattr(module, "extension", lambda: Native(log))
    return log


def communicator(log, slot, rank=5):
    @contextmanager
    def half128_call():
        log.append("lent")
        yield b"half"
        log.append("back")

    return SimpleNamespace(small_gather=SimpleNamespace(half128_slot=lambda: slot), half128_call=half128_call, rank=rank, world=8)


def rows(shares):
    member = lambda n, k: SimpleNamespace(n=n, k=k, codes=None, high=None, scale=None, fmt=4)
    scratch = SimpleNamespace(ws=None, meeting=None, reserve=lambda floats, tiles: None)
    group = lambda *members: SimpleNamespace(members=members, scratch=scratch)
    call = ds41_query.QueryRows(group(member(1280, 5120), member(512, 5120)), group(member(4096, 1280)), torch.ones(1280),
                                torch.ones(512), 1e-6, None, shares)
    return call(torch.zeros(2, 5120), None, None, None, status=None, layer=0)


def test_a_half_with_the_mailbox_lends_it_to_each_launch(log):
    shares = ds41_query.Shares("cpu", communicator(log, ds41_query.MAILBOX_LINES))
    assert log == []                                    # no mailbox of its own
    for _ in range(2):
        query, window = rows(shares)
        assert query.shape == (2, 8, 512) and window.shape == (2, 528)
    assert log == ["lent", ("run", b"half"), "back"] * 2


@pytest.mark.parametrize("comm", [None, SimpleNamespace(small_gather=None), communicator([], 0)])
def test_a_gpu_without_it_has_all_the_shares_in_one_zeroed_mailbox(log, comm):
    shares = ds41_query.Shares("cpu", comm)
    rows(shares)
    rows(shares)
    assert log == [("own", torch.int64, 2 * (2048 + 2304) * 128 + 16, 0), ("run", b"own"), ("run", b"own")]


def compressor(ratio, shares):
    scratch = SimpleNamespace(ws=None, meeting=None, reserve=lambda floats, tiles: None)
    kind, step = (torch.float16, 1.0) if ratio == 1 else (torch.bfloat16, 2.0 ** -20)
    # every value tells its row modulo 128 and its column's group of eight, in BF16's and FP16's precision: two matrices
    matrices = [((torch.arange(512)[:, None] % 128 + 1) * step).to(kind).repeat(1, 5120),
                ((torch.arange(5120)[None] // 8 % 128 + 1) * step).to(kind).repeat(512, 1)]
    more = {} if ratio == 1 else dict(scores=matrices[1], shifts=(21, 22), state=SimpleNamespace(
        eps=1e-6, partial=None, committed=None, err=None))
    return ds41_compress.CompressRows(matrices[0], torch.ones(512), None, None, 1e-6, scratch, shares=shares, **more), matrices


@pytest.mark.parametrize("ratio", [1, 2])
def test_a_compressor_keeps_its_gpus_quarters_in_the_warps_order(log, ratio):
    parts = [compressor(ratio, ds41_query.Shares("cpu", communicator(log, 1, rank)))[0].projections for rank in range(4, 8)]
    alone, matrices = compressor(ratio, None)
    weights, *shifts = alone.projections
    assert shifts == ([0, 0] if ratio == 1 else [21, 22]) and weights.shape == (4, 4 * ratio, 160, 4, 32, 8)
    assert weights.dtype == torch.float16 and torch.equal(torch.cat([p[0] for p in parts]), weights)
    lane = torch.arange(32)
    row = (lane >> 2 & 3) * 8 + (lane & 3) + (lane >> 4) * 4             # dmv13's lane map: every row of a tile once
    assert sorted(row.tolist()) == list(range(32))
    for m, shift in enumerate(shifts[:ratio]):
        whole = matrices[m].float() * 2.0 ** shift
        for share, tile, step in ((0, 0, 0), (1, 3, 7), (3, 2, 159)):
            for eight in range(4):
                columns = slice(step * 32 + eight * 8, step * 32 + eight * 8 + 8)
                assert torch.equal(weights[share, 4 * m + tile, step, eight].float(),
                                   whole[(share * 4 + tile) * 32 + row, columns])


def test_the_compressors_launches_borrow_the_same_mailbox(log):
    layout = SimpleNamespace(regions={2: (1, 64, 0, 0)}, block_size=64)
    call, _ = compressor(1, ds41_query.Shares("cpu", communicator(log, ds41_query.MAILBOX_LINES)))
    for _ in range(2):
        call(None, None, None, None, None, None, None, layout=layout, status=None, layer=2)
    assert log == ["lent", ("run", b"half"), "back"] * 2


def test_the_communicator_lends_the_mailbox_between_begin_and_finish(monkeypatch):
    log = []
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda index: 7, raising=False)
    small = SimpleNamespace(begin=lambda stream: log.append(("begin", stream)) or "capture", half128_call=lambda: b"half",
                            finish=lambda stream, capture: log.append(("finish", stream, capture)))
    lane = SimpleNamespace(_close_lock=threading.RLock(), closed=False, _opened=True, small_gather=small,
                           device=torch.device("cuda", 0))
    with comm_module.NCCL.half128_call(lane) as call:
        log.append(call)
    assert log == [("begin", 7), b"half", ("finish", 7, "capture")]
    lane.closed = True
    with pytest.raises(RuntimeError, match="closed"), comm_module.NCCL.half128_call(lane):
        pass
