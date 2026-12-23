"""Operations between two decode rounds never wait for the device: the prompt group launched before them still runs when
they return, so the tokens a round already decided are delivered (``engine.Decoder``: 270 ms gaps otherwise)."""

from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda import prefix
from tensorfold.families.deepseek_v4.cuda.target import BLOCK, Pool

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 CUDA required")

PAGES = 1_048_576 // BLOCK          # a full window's: the largest list of pages any operation uploads
ROWS = 40_000                       # an extent's positions: 20,000 to 40,000 rows of each source


@pytest.fixture(scope="module")
def slots():
    from tensorfold.cuda.host_arena import HostArena
    from tensorfold.families.deepseek_v4.cuda.kernels.mu_packed import PackedLayout

    device = torch.device("cuda")
    layout = PackedLayout({2: 2, 8: 2, 14: 2, 20: 1}, BLOCK, rotorquant=True)
    pool = Pool(SimpleNamespace(layers=40), 2 * PAGES + 200, 3, device, layout=layout)
    c2 = {layer: SimpleNamespace(partial=torch.randn(3, 2, 512, device=device),
                                 committed=torch.zeros(3, dtype=torch.int64, device=device)) for layer in (2, 8, 14)}
    history = torch.full((3, 4), 7, dtype=torch.int64, device=device)
    slab = HostArena.of(torch.zeros(64 << 20, dtype=torch.uint8, pin_memory=True))
    state = prefix.SlotState(SimpleNamespace(pool=pool, c2=c2, hash_state=SimpleNamespace(history=history)), slab)
    for slot in (0, 1):
        pool.attach(slot, PAGES * BLOCK)
    pool.cache[state._index(pool.owned[0][:ROWS // BLOCK + 1])] = torch.randint(
        0, 256, (ROWS // BLOCK + 1, layout.page_bytes), dtype=torch.uint8, device=device)
    return state


@pytest.fixture(scope="module")
def load():
    """Queue about 0.2 s of device work; the event behind it."""
    a = torch.randn(6000, 6000, device="cuda")

    def queue():
        torch.cuda.synchronize()
        for _ in range(6):
            torch.mm(a, a)
        event = torch.cuda.Event()
        event.record()
        return event

    queue()
    return queue


def _running(load, *operations):
    """Run ``operations`` once idle (their first allocations), then behind queued work: it must outlast each."""
    for operation in operations:
        operation(0)
    waited = []
    for operation in operations:
        event = load()
        operation(1)
        if event.query():
            waited.append(operation)
    torch.cuda.synchronize()
    return not waited


def test_prefix_copies_leave_queued_work_running(slots, load):
    s = slots
    rows = [view[torch.tensor(s.pool.owned[0], device="cuda")[k // per], k % per].clone()
            for view, per, lo, hi in s._segments(0, ROWS) for k in (torch.arange(lo, hi, device="cuda"),)]
    assert _running(load,
                    lambda i: s.snap(0, ROWS, i),
                    lambda i: s.hspill(i, 0, ROWS, 20, [1, i, 10 + i, 0, 0]),
                    lambda i: s.copy(0, 1, ROWS),
                    lambda i: s.hrestore(i, 1, 1, 1, [0, 2 + i, 10 + i, 0, ROWS]),
                    lambda i: s.restore(1, 2 + i))
    for (view, per, lo, hi), want in zip(s._segments(0, ROWS), rows, strict=True):
        k = torch.arange(lo, hi, device="cuda")
        assert torch.equal(view[torch.tensor(s.pool.owned[1], device="cuda")[k // per], k % per], want)


def test_a_full_windows_page_table_row_leaves_queued_work_running(slots, load):
    from tensorfold.families.deepseek_v4.cuda.graphs import SlotPages

    table = SlotPages(2, PAGES, "cuda")
    assert _running(load, lambda i: table.set(i, slots.pool.owned[i]))
    assert table.table[1].tolist() == slots.pool.owned[1]


def test_slot_resets_leave_queued_work_running(load):
    from tensorfold.families.deepseek_v4.cuda.dspark_head import DSparkHead
    from tensorfold.families.deepseek_v4.cuda.kernels.mu_state import MuEngramHashState

    history = SimpleNamespace(history=torch.full((3, 4), 7, dtype=torch.int64, device="cuda"))
    head = SimpleNamespace(device=torch.device("cuda"), window_start=torch.zeros(3, dtype=torch.int64, device="cuda"),
                           coverage={})
    assert _running(load, lambda i: MuEngramHashState.reset_slot(history, i),
                    lambda i: DSparkHead.restart_window(head, [2, i], [70 + i, 9 + i]))
    assert history.history.tolist() == [[-1, -1, -1, 0]] * 2 + [[7] * 4]
    assert head.window_start.tolist() == [9, 10, 71]
