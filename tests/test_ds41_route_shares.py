"""Who computes the router's projection (``ds41_route.route``), without a GPU: the GPUs of a half that has the mailbox share it, each
launch inside one loan of it; every other cohort's GPUs, and rows past the mailbox's, route by themselves."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from providerone.cuda.sm70 import ds41_query, ds41_route


@pytest.fixture
def log(monkeypatch):
    """Every launch: whether it has partials of its own, and the mailbox's parameters."""
    log = []
    run = lambda x, gate, bias, parts, *operands: log.append((None if parts is None else tuple(parts.shape), operands[-1]))
    monkeypatch.setattr(ds41_route, "extension", lambda: SimpleNamespace(PARTS=20, route=run))
    return log


def communicator(log, slot, world=8):
    @contextmanager
    def half128_call():
        log.append("lent")
        yield b"half"
        log.append("back")

    return SimpleNamespace(world=world, small_gather=SimpleNamespace(half128_slot=lambda: slot), half128_call=half128_call)


def route(rows, comm):
    local, weights = ds41_route.route(torch.zeros(rows, 5120), None, 7, None, 6, 1.5, 0, 384, meeting=None, comm=comm)
    assert local.shape == weights.shape == (rows, 6) and local.dtype == torch.int32


def test_a_half_with_the_mailbox_lends_it_to_each_launch(log):
    lane = communicator(log, ds41_route.MAILBOX_LINES)
    for rows in (3, 64):
        route(rows, lane)
    assert log == ["lent", (None, b"half"), "back"] * 2


@pytest.mark.parametrize("rows, comm", [
    (5, None), (5, SimpleNamespace(small_gather=None)), (5, communicator([], 0)), (5, communicator([], ds41_query.MAILBOX_LINES)),
    (5, communicator([], ds41_route.MAILBOX_LINES, world=4)), (65, communicator([], ds41_route.MAILBOX_LINES))])
def test_a_gpu_without_it_and_more_rows_route_alone(log, rows, comm):
    route(rows, comm)
    assert log == [((rows, 20, 384), None)]
