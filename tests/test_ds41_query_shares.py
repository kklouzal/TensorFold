"""Who computes the query launch's projections (``ds41_query.Shares``), without a GPU: a half that has the mailbox shares them,
each launch inside one loan of it; every other cohort's GPUs compute all of them from a mailbox of their own."""

import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from providerone.cuda import comm as comm_module
from providerone.cuda.sm70 import ds41_query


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
    monkeypatch.setattr(ds41_query, "extension", lambda: Native(log))
    return log


def communicator(log, slot):
    @contextmanager
    def half128_call():
        log.append("lent")
        yield b"half"
        log.append("back")

    return SimpleNamespace(small_gather=SimpleNamespace(half128_slot=lambda: slot), half128_call=half128_call)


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
    assert log == [("own", torch.int64, 2 * 2048 * 128 + 16, 0), ("run", b"own"), ("run", b"own")]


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
