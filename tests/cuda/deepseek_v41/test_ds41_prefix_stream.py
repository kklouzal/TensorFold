"""Operations between two decode rounds never wait for the device: the prompt group launched before them still runs when
they return, so the tokens a round already decided are delivered (``engine.Decoder``: 270 ms gaps otherwise)."""

from types import SimpleNamespace

import pytest
import torch

from providerone.families.deepseek_v4.cuda import prefix
from providerone.families.deepseek_v4.cuda.target import BLOCK, Pool

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 CUDA required")

PAGES = 1_048_576 // BLOCK          # a full window's: the largest list of pages any operation uploads
ROWS = 40_000                       # an extent's positions: 20,000 to 40,000 rows of each source


def _state(device, slab, **options):
    """A rank's prefix copies over a pool of two full windows on ``device``."""
    from providerone.families.deepseek_v4.cuda.kernels.mu_packed import PackedLayout

    layout = PackedLayout({2: 2, 8: 2, 14: 2, 20: 1}, BLOCK, rotorquant=True)
    pool = Pool(SimpleNamespace(layers=40), 2 * PAGES + 200, 3, device, layout=layout)
    c2 = {layer: SimpleNamespace(partial=torch.randn(3, 2, 512, device=device),
                                 committed=torch.zeros(3, dtype=torch.int64, device=device)) for layer in (2, 8, 14)}
    history = torch.full((3, 4), 7, dtype=torch.int64, device=device)
    state = prefix.SlotState(SimpleNamespace(pool=pool, c2=c2, hash_state=SimpleNamespace(history=history)), slab,
                             **options)
    for slot in (0, 1):
        pool.attach(slot, PAGES * BLOCK)
    pool.cache[state._index(pool.owned[0][:ROWS // BLOCK + 1])] = torch.randint(
        0, 256, (ROWS // BLOCK + 1, layout.page_bytes), dtype=torch.uint8, device=device)
    return state


def _slab():
    from providerone.cuda.host_arena import HostArena

    return HostArena.of(torch.zeros(64 << 20, dtype=torch.uint8, pin_memory=True))


@pytest.fixture(scope="module")
def slots():
    return _state(torch.device("cuda"), _slab())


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


def test_a_spill_of_the_one_copy_tier_leaves_queued_work_running(load):
    """No collective, and no wait, before a restore needs the bytes."""
    def gather(values):
        raise AssertionError("a spill settled")

    s = _state(torch.device("cuda"), _slab(), shared=True, gather=gather)
    s.snap(0, ROWS, 1)
    assert _running(load, lambda i: s.hspill(i, 0, ROWS, 20, [1, 1, 10 + i, 0, 0])) and s.unsettled


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("busy", [0, 1])
def test_two_gpus_restore_what_was_spilled_while_one_of_them_is_behind(busy):
    """One pinned slab, a rank on each GPU, one of which has 0.2 s of work queued before every operation: rank 1 never
    restores a page rank 0 has yet to write (0), and rank 0 never overwrites one rank 1 has yet to read (1). Bytes equal
    those spilled, over ten chains in the same blocks."""
    import threading

    slab, meet = _slab(), threading.Barrier(2, timeout=60)
    devices = [torch.device("cuda", i) for i in range(2)]
    heavy = torch.randn(6000, 6000, device=devices[busy])

    def rank(r):
        def gather(values):                 # as NCCL: complete once both ranks' streams reached it
            torch.cuda.current_stream(devices[r]).synchronize()
            meet.wait()
            return [list(values)] * 2
        return _state(devices[r], slab, shared=True, rank=r, gather=gather)

    states, failures = [rank(r) for r in range(2)], []
    for layer, own in states[1].target.c2.items():          # the state every rank computes alike
        own.partial.copy_(states[0].target.c2[layer].partial)
    wanted = [torch.randint(0, 256, (ROWS // BLOCK + 1, states[0].pool.layout.page_bytes), dtype=torch.uint8)
              for _ in range(10)]

    def serve(r):
        try:
            torch.cuda.set_device(devices[r])
            s = states[r]
            index = torch.tensor(s.pool.owned[1], device=devices[r])
            source = torch.tensor(s.pool.owned[0][:ROWS // BLOCK + 1], device=devices[r])
            got = []
            for i, pages in enumerate(wanted):
                fill = pages.to(devices[r])
                s.pool.cache[source] = fill
                s.snap(0, ROWS, 100 + i)
                meet.wait()                 # both start here; then only the operations' own collectives
                if r == busy:
                    for _ in range(6):
                        torch.mm(heavy, heavy)
                s.hspill(i, 0, ROWS, 20, [1, 100 + i, 200 + i, 0, 0, *((i - 1, 199 + i) if i else ())])
                s.hrestore(i, 1, 1, 1, [0, 300 + i, 200 + i, 0, ROWS])
                pairs = [(view[index[k // per], k % per], view[source[k // per], k % per])
                         for view, per, lo, hi in s._segments(0, ROWS)
                         for k in (torch.arange(lo, hi, device=devices[r]),)]
                pairs.append([s.pool.cache[torch.tensor(s.pool.owned[("snap", sid)], device=devices[r])]
                              for sid in (100 + i, 300 + i)])
                got.append(torch.stack([(a == b).all() for a, b in pairs]))
                s.drop(100 + i)
                s.drop(300 + i)
            assert all(bool(one.all()) for one in got), f"rank {r}"
        except BaseException as error:  # noqa: BLE001 - raised on the test's thread
            failures.append(error)
            meet.abort()

    threads = [threading.Thread(target=serve, args=(r,)) for r in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)
    if failures:
        raise failures[0]


def test_a_full_windows_page_table_row_leaves_queued_work_running(slots, load):
    from providerone.families.deepseek_v4.cuda.graphs import SlotPages

    table = SlotPages(2, PAGES, "cuda")
    assert _running(load, lambda i: table.set(i, slots.pool.owned[i]))
    assert table.table[1].tolist() == slots.pool.owned[1]


def test_slot_resets_leave_queued_work_running(load):
    from providerone.families.deepseek_v4.cuda.dspark_head import DSparkHead
    from providerone.families.deepseek_v4.cuda.kernels.mu_state import MuEngramHashState

    history = SimpleNamespace(history=torch.full((3, 4), 7, dtype=torch.int64, device="cuda"))
    head = SimpleNamespace(device=torch.device("cuda"), window_start=torch.zeros(3, dtype=torch.int64, device="cuda"),
                           coverage={}, started={})
    assert _running(load, lambda i: MuEngramHashState.reset_slot(history, i),
                    lambda i: DSparkHead.restart_window(head, [2, i], [70 + i, 9 + i]))
    assert history.history.tolist() == [[-1, -1, -1, 0]] * 2 + [[7] * 4]
    assert head.window_start.tolist() == [9, 10, 71]


def test_a_slots_state_moves_and_empties_as_bytes_and_no_other_slots():
    """Every tensor of a slot's state, each of its own type and size, through one launch each way."""
    s = _state(torch.device("cuda"), _slab())               # its own pool: the other tests leave the shared one full
    pool = s.pool
    tensors = [*pool.rings, *(t for c2 in s.target.c2.values() for t in (c2.partial, c2.committed)), s.target.hash_state.history]
    for tensor in tensors:
        tensor.view(torch.uint8).random_(0, 256)
    before = [tensor.view(torch.uint8).clone() for tensor in tensors]
    s.snap(1, 64, 900)
    assert s.restore(2, 900) == 64
    for tensor, was in zip(tensors, before, strict=True):
        now = tensor.view(torch.uint8).view(3, -1)
        assert torch.equal(now[2], was.view(3, -1)[1]) and torch.equal(now[:2], was.view(3, -1)[:2])
    pool.reset_ring(1)
    for ring, was in zip(pool.rings, before):
        assert not ring[1].any() and torch.equal(ring[0], was[0]) and torch.equal(ring[2], was[1])
    s.drop(900)
