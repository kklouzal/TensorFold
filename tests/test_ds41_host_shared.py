"""DeepSeek-V4.1 one-copy host prefix tier (--prefix-host-shared) on CPU: every rank maps the same arena pages (a memfd
rank 0 creates), rank 0 alone writes a spill, every rank restores from the one copy, one collective comes before a restore
that follows a spill and after each restore, and the persisted image holds one payload. No descriptor or mapping outlives a released chunk (growth,
refusal, drop_last, clear, a discarded image); a per-rank image converts explicitly (tools/ds41_kv_image_to_shared.py:
the directory lock, payload equality, atomic publication). Two ranks run as two threads of this process whose
collectives meet in ``_World``; the device page lock (cudaHostRegister) is a stub where a test counts it.
Ported from kered59's PR #86."""

import gc
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from providerone.families.qwen4_exp.cuda.prefix_index import compact
from tests.test_deepseek_v41_prefix import _fill, _rows, _target
from tests.test_ds41_host_persist import IDENTITY, MIB, _Rig

torch = pytest.importorskip("torch")

MEMFD = "providerone-host-prefix"


# ------------------------------------------------------------------------------------------------- harness
class _World:
    """``n`` ranks' collectives (threads): each ``gather(rank)(values)`` call meets the other ranks' same-numbered
    call and returns every rank's values. A rank that enters a collective the others never enter times out."""

    def __init__(self, n=2):
        self.n, self.values = n, [None] * n
        self.barrier = threading.Barrier(n, timeout=30)
        self.calls = [0] * n

    def gather(self, rank):
        def gather(values):
            self.calls[rank] += 1
            self.values[rank] = list(values)
            self.barrier.wait()
            out = [list(v) for v in self.values]
            self.barrier.wait()
            return out
        return gather


def _ranks(*work):
    """Run ``work[r]()`` as rank r's thread; returns their results, raising the first failure."""
    results, errors = [None] * len(work), [None] * len(work)

    def run(r):
        try:
            results[r] = work[r]()
        except BaseException as error:  # noqa: BLE001 - raised on the calling thread below
            errors[r] = error

    threads = [threading.Thread(target=run, args=(r,), name=f"rank{r}") for r in range(len(work))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not any(t.is_alive() for t in threads)
    for error in errors:
        if error is not None:
            raise error
    return results


def _caught(work):
    """``work`` as a rank: its exception (or None) instead of raising."""
    def run():
        try:
            work()
        except BaseException as error:  # noqa: BLE001 - the rank's outcome, asserted by the test
            return error
        return None
    return run


def _fds() -> int:
    return len(os.listdir("/proc/self/fd"))


def _mappings() -> int:
    """This process's mappings of one-copy chunks (once every view of a released chunk is gone)."""
    gc.collect()
    with open("/proc/self/maps") as maps:
        return sum(MEMFD in line for line in maps)


class _Cudart:
    """cudaHostRegister / cudaHostUnregister: ``registered`` holds the locked pointers; ``refuse(name)`` -> a
    nonzero status for that call on this thread."""

    def __init__(self, refuse=lambda name: False):
        self.registered, self.refuse, self.calls = {}, refuse, []
        self.lock = threading.Lock()

    def cudaHostRegister(self, pointer, nbytes, flags):
        with self.lock:
            self.calls.append("register")
            if self.refuse("register"):
                return 2                                   # cudaErrorMemoryAllocation
            self.registered[pointer] = nbytes
            return 0

    def cudaHostUnregister(self, pointer):
        with self.lock:
            self.calls.append("unregister")
            if self.refuse("unregister"):
                return 1
            return 0 if self.registered.pop(pointer, None) is not None else 713   # not registered


def _cuda(monkeypatch, refuse=lambda name: False) -> _Cudart:
    """host_arena sees a device (its page-lock calls go to the stub); nothing else does."""
    from providerone.cuda import host_arena

    stub = _Cudart(refuse)

    class Torch:
        cuda = SimpleNamespace(is_available=lambda: True, cudart=lambda: stub,
                               is_current_stream_capturing=lambda: False)

        def __getattr__(self, name):
            return getattr(torch, name)

    monkeypatch.setattr(host_arena, "torch", Torch())
    return stub


def _arenas(world, cap):
    from providerone.cuda.host_arena import HostArena
    return [HostArena(cap, shared=(r, world.gather(r))) for r in range(world.n)]


def _pin_whole(arena):
    while size := arena.next_size():
        arena.grow(size)
    return arena


# ------------------------------------------------------------------------------------------------- the arena
def test_every_rank_maps_the_same_pages_and_released_chunks_leave_no_descriptor_or_mapping(monkeypatch):
    stub = _cuda(monkeypatch)
    before, mapped = _fds(), _mappings()
    world = _World()
    first, second = _arenas(world, 16 * MIB)

    def grow(arena):
        return lambda: (arena.grow(4 * MIB), arena.grow(8 * MIB))

    _ranks(grow(first), grow(second))
    assert [t.numel() for _, t in second.chunks] == [4 * MIB, 8 * MIB] and second.pinned == first.pinned == 12 * MIB
    assert all(a.data_ptr() != b.data_ptr() for (_, a), (_, b) in zip(first.chunks, second.chunks))   # two mappings
    assert _fds() == before                             # no descriptor outlives a grow (the mappings keep the pages)
    assert _mappings() == mapped + 4 and len(stub.registered) == 4
    assert not bool(first[0:4 * MIB].any())             # fresh pages are zero
    first[5 * MIB:5 * MIB + 4].copy_(torch.tensor([1, 2, 3, 4], dtype=torch.uint8))
    second[0:3].copy_(torch.tensor([9, 8, 7], dtype=torch.uint8))
    assert second[5 * MIB:5 * MIB + 4].tolist() == [1, 2, 3, 4] and first[0:3].tolist() == [9, 8, 7]
    assert first.next_size() == second.next_size() == 4 * MIB
    second.drop_last()
    assert second.pinned == 4 * MIB and len(stub.registered) == 3 and _mappings() == mapped + 3
    first.clear()
    assert first.pinned == 0 and not first.chunks and len(stub.registered) == 1 and _mappings() == mapped + 1
    second.clear()
    assert not stub.registered and _mappings() == mapped and _fds() == before


def test_a_refused_creation_reaches_every_rank_and_leaves_nothing_open(monkeypatch):
    _cuda(monkeypatch)

    def refuse(*_a):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "posix_fallocate", refuse)
    before, mapped = _fds(), _mappings()
    world = _World()
    first, second = _arenas(world, 16 * MIB)
    errors = _ranks(_caught(lambda: first.grow(4 * MIB)), _caught(lambda: second.grow(4 * MIB)))
    assert all(isinstance(e, RuntimeError) for e in errors) and "No space" in str(errors[0])
    assert "rank 0 could not create" in str(errors[1]) and world.calls == [2, 2]   # both collectives entered
    assert not first.chunks and not second.chunks and _fds() == before and _mappings() == mapped


@pytest.mark.parametrize("refusing", ["rank0", "rank1"])
def test_a_refused_page_lock_on_any_rank_releases_every_rank_chunk(monkeypatch, refusing):
    stub = _cuda(monkeypatch, refuse=lambda name: name == "register"
                 and threading.current_thread().name == refusing)
    before, mapped = _fds(), _mappings()
    world = _World()
    first, second = _arenas(world, 16 * MIB)
    errors = _ranks(_caught(lambda: first.grow(4 * MIB)), _caught(lambda: second.grow(4 * MIB)))
    assert all(isinstance(e, RuntimeError) for e in errors)
    assert ["cudaHostRegister refused" in str(e) for e in errors] == [refusing == f"rank{r}" for r in range(2)]
    assert not first.chunks and not second.chunks and not stub.registered     # the other rank's lock released
    assert _fds() == before and _mappings() == mapped


def test_a_refused_unregistration_is_raised_and_every_chunk_is_still_released(monkeypatch):
    stub = _cuda(monkeypatch, refuse=lambda name: name == "unregister")
    world = _World(1)
    (arena,) = _arenas(world, 16 * MIB)
    arena.grow(4 * MIB)
    arena.grow(4 * MIB)
    with pytest.raises(RuntimeError, match="cudaHostUnregister refused"):
        arena.drop_last()
    assert len(arena.chunks) == 1
    arena.grow(4 * MIB)
    with pytest.raises(RuntimeError, match="cudaHostUnregister refused") as caught:
        arena.clear()
    assert not arena.chunks and stub.calls.count("unregister") == 3   # clear went on past the first failure
    assert "owned cleanup also failed" in " ".join(getattr(caught.value, "__notes__", []))


def test_a_vote_refused_by_another_rank_releases_the_mapped_chunk(monkeypatch):
    """SlotState.hgrow: this rank mapped the chunk, another rank's vote refuses it: drop_last unmaps and unlocks it
    and the capacity becomes what is pinned (the startup pin's refusal, ``prefix.SlotState.hpin``)."""
    from providerone.cuda import host_arena
    from providerone.families.deepseek_v4.cuda import prefix

    monkeypatch.setattr(host_arena, "CHUNK_BYTES", 4 * MIB)
    stub = _cuda(monkeypatch)
    before, mapped = _fds(), _mappings()
    world = _World(1)
    (arena,) = _arenas(world, 16 * MIB)
    votes = iter([[1], [0]])                               # the other rank: the first chunk pinned, the next refused
    state = prefix.SlotState(_target(pages=200, rotorquant=True), arena, rank=0, shared=True,
                             gather=lambda values: [list(values), next(votes)])
    assert not state.hpin()
    assert arena.pinned == arena.cap == 4 * MIB and len(stub.registered) == 1 and _mappings() == mapped + 1
    arena.clear()
    assert _fds() == before and _mappings() == mapped and not stub.registered


# ------------------------------------------------------------------------------------------------- serving
def _pair(monkeypatch, persist=(None, None), cap=32 * MIB, shared=True, identical=False):
    """(rank 0's rig, rank 1's SlotState over its own pool): rank 1 follows every announcement of rank 0. Shared: one
    arena mapped by both (pinned whole first, as at startup); else rank 1's own. ``identical``: rank 1's pool starts
    as rank 0's does (``_chain`` fills both alike)."""
    from providerone.cuda import host_arena
    from providerone.families.deepseek_v4.cuda import prefix
    from providerone.families.gemma4.sm70 import prefix_host as gemma_host
    from providerone.families.gemma4.sm70.ops import OP_ATTACH, OP_DETACH

    monkeypatch.setattr(host_arena, "CHUNK_BYTES", 4 * MIB)
    monkeypatch.setattr(gemma_host.HostTier, "_snap", staticmethod(     # no device copy of the logits on CPU
        lambda meta, sid: {"sid": sid, "pos": meta["pos"], "mtp_len": meta["pos"]}))
    if shared:
        arenas = _arenas(_World(), cap)
        _ranks(lambda: _pin_whole(arenas[0]), lambda: _pin_whole(arenas[1]))
    else:
        arenas = [None, prefix.HostArena(cap, allocate=lambda n: torch.zeros(n, dtype=torch.uint8))]
    rig = _Rig(monkeypatch, cap=cap, persist=persist[0], arena=arenas[0])
    rig.rank.shared = shared
    other = _target(pages=200, rotorquant=True)
    follower = prefix.SlotState(other, arenas[1], gather=lambda v: [list(v), list(v)], persist=persist[1], rank=1,
                                shared=shared)
    assert follower.hpin()
    follower.settles = 0
    settle = follower._settle
    follower._settle = lambda: (setattr(follower, "settles", follower.settles + 1), settle())[1]
    real = rig.owner.e.announce

    def announce(op, a=0, b=0, c=0, d=0, ids=()):
        out = real(op, a, b, c, d, ids)
        if op == OP_ATTACH:
            other.pool.attach(a, b)
        elif op == OP_DETACH:
            other.pool.detach(a)
        else:
            follower.run(op, a, b, c, d, list(ids))
        return out

    rig.owner.e.announce = announce
    rig.identical = identical
    return rig, follower


def _chain(rig, follower, rows, seed, *, base=0, exact=False):
    """``_Rig.chain``, rank 1's pool filled alike when the pair is ``identical`` (the KV every rank computes)."""
    if not rig.identical:
        return rig.chain(rows, seed, base=base, exact=exact)
    o = rig.owner
    slot = o.free.pop()
    assert o._grow(slot, rows + 64)
    for target in (rig.target, follower.target):
        s = seed
        for page in target.pool.owned[slot.index]:
            target.pool.cache[page] = torch.randint(0, 256, (target.pool.layout.page_bytes,), dtype=torch.uint8,
                                                    generator=torch.Generator().manual_seed(s))
            s += 1
        _fill(target, slot.index, s)
    seed = s
    ids = compact([base + i for i in range(rows + 1)])
    half = o._snapshot(slot, rows // 2)
    o.kept.append((ids[:rows // 2], slot, {"sid": half, "pos": rows // 2}, None))
    sid = o._snapshot(slot, rows)
    if exact:
        end = {"token": ids[rows], "state": {"sid": sid, "pos": rows}, "tail": None,
               "head": torch.arange(64, dtype=torch.float32) + seed, "last": None}
        o.kept.append((ids[:rows - 1], slot, {"sid": sid, "pos": rows - 1, "exact": True, "at": rows,
                                               "next": ids[rows - 1], "prompt_end": end}, None))
    else:
        o.kept.append((ids[:rows], slot, {"sid": sid, "pos": rows}, None))
    return slot


def test_rank_0_alone_writes_a_spill_and_every_rank_restores_it(monkeypatch):
    rig, follower = _pair(monkeypatch)
    assert rig.pinned_all and rig.arena.pinned == follower.slab.pinned == 32 * MIB
    before = rig.collectives
    slot = rig.chain(640, 3, base=40_000)
    want = _rows(rig.target, slot.index, 0, 640)
    assert any(bool(x.any()) for x in want)
    assert not any(bool(x.any()) for x in _rows(follower.target, slot.index, 0, 640))   # rank 1's pool: other bytes
    rig.spill(slot)
    assert rig.tier.counters["spills"] == 1 and rig.collectives == before and follower.settles == 0
    assert rig.rank.unsettled and follower.unsettled                      # the restore below waits for it
    assert follower.host_layout == rig.rank.host_layout and follower.host_extents == rig.rank.host_extents
    entry = rig.tier.entries[0]
    lo, hi = entry["extent"]["start"] * 2 * MIB, (entry["start"] + entry["blocks"]) * 2 * MIB
    assert torch.equal(follower.slab[lo:hi], rig.arena[lo:hi]) and bool(follower.slab[lo:hi].any())

    dst = rig.owner.free.pop()
    assert rig.owner._grow(dst, 1000)
    for target in (rig.target, follower.target):
        target.pool.cache[target.pool.owned[dst.index]] = 0
    rig.tier.restore(entry, len(entry["points"]) - 1, dst)
    assert rig.collectives == before + 2 and follower.settles == 2 and not follower.unsettled
    assert all(torch.equal(x, y) for x, y in zip(_rows(rig.target, dst.index, 0, 640), want))
    assert all(torch.equal(x, y) for x, y in zip(_rows(follower.target, dst.index, 0, 640), want))
    assert follower.snaps and follower.snaps == rig.rank.snaps            # the restored snapshots, the same bytes
    for sid in follower.snaps:
        ours = follower.pool.cache[follower.pool.owned[("snap", sid)]]
        assert torch.equal(ours, rig.target.pool.cache[rig.target.pool.owned[("snap", sid)]])


class _Stream(torch.overrides.TorchFunctionMode):
    """One rank's device stream: the copies its ``SlotState`` issues into host pages (``copy_``) and out of them
    (``tensor[...] = host rows``) run only when something waits for the stream (``drain``), in order. ``late`` False: at
    once, as on a device that is ahead of the others."""

    def __init__(self, late):
        super().__init__()
        self.late, self.queue = late, []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.late and func in (torch.Tensor.copy_, torch.Tensor.__setitem__):
            self.queue.append((func, args, kwargs))
            return args[0]
        return func(*args, **kwargs)

    def drain(self):
        queue, self.queue = self.queue, []
        for func, args, kwargs in queue:
            func(*args, **kwargs)


def _streams(rig, follower, late):
    """Each rank's host copies on a stream of its own (``late`` each). A collective runs a rank's own copies, then meets the
    other rank. Rank 1 gets every operation first and rank 0 starts it once rank 1 waits in a collective or is through: the
    order in which a missing collective shows."""
    ranks = (rig.rank, follower)
    streams = [_Stream(one) for one in late]
    waiting = threading.Event()                             # rank 1 is in a collective, or through
    meet = threading.Barrier(2, timeout=10)

    def gather(rank):
        def one(values):
            with torch._C.DisableTorchFunction():
                streams[rank].drain()
            if rank == 1:
                waiting.set()
            meet.wait()
            if rank == 1:
                waiting.clear()
            meet.wait()
            return [list(values), list(values)]
        return one

    def both(run):
        def second(args):
            with streams[1]:
                run[1](*args)
            waiting.set()

        def operation(*args):
            waiting.clear()
            thread = threading.Thread(target=second, args=(args,))
            thread.start()
            assert waiting.wait(10)
            with streams[0]:
                run[0](*args)
            thread.join(10)
            assert not thread.is_alive()
        return operation

    for r, rank in enumerate(ranks):
        rank.gather = gather(r)
    for name in ("hspill", "hrestore"):
        setattr(rig.rank, name, both([getattr(rank, name) for rank in ranks]))
        setattr(follower, name, lambda *args: None)         # it ran beside rank 0's
    return streams


@pytest.mark.parametrize("late", [(True, False), (False, True), (True, True)])
def test_no_restore_reads_a_page_before_its_spill_or_after_the_next_one(monkeypatch, late):
    """Spills and restores in random order through an arena that holds a few chains, each rank's copies as late as its
    stream allows (rank 0's writes, rank 1's reads, both): every restore gives both ranks the rows and snapshots that
    were spilled, byte for byte."""
    import random

    rng = random.Random(7)
    rig, follower = _pair(monkeypatch, cap=16 * MIB)
    streams = _streams(rig, follower, late)
    tier, owner, kept, restored, reused = rig.tier, rig.owner, {}, 0, 0
    ranks = ((rig.rank, rig.target), (follower, follower.target))
    for step in range(60):
        if rng.random() < 0.6 or not tier.entries:
            rows = rng.choice((320, 640, 960))
            slot = rig.chain(rows, 1000 * step, base=5000 * step)
            sid = next(k[2]["sid"] for k in owner.kept if k[1] is slot and len(k[0]) == rows)
            want = _rows(rig.target, slot.index, 0, rows), rig.target.pool.cache[
                rig.target.pool.owned[("snap", sid)]].clone()
            before = {e["hid"]: e["start"] for e in tier.entries}
            rig.spill(slot)
            entry = tier.entries[-1]
            kept[entry["hid"]] = rows, *want
            reused += len(before.keys() - {e["hid"] for e in tier.entries})
            continue
        entry = rng.choice(tier.entries[-2:])                   # often the one just spilled
        rows, want, snap = kept[entry["hid"]]
        dst = owner.free.pop()
        assert owner._grow(dst, rows + 64)
        for _rank, target in ranks:
            target.pool.cache[target.pool.owned[dst.index]] = 0
        index = max(range(len(entry["points"])), key=lambda i: len(entry["points"][i][0]))
        tier.restore(entry, index, dst)
        assert not any(stream.queue for stream in streams)      # nothing reads the pages any more
        for rank, target in ranks:
            assert all(torch.equal(x, y) for x, y in zip(_rows(target, dst.index, 0, rows), want)), step
            newest = max(rank.snaps)
            assert rank.snaps[newest] == rows
            assert torch.equal(target.pool.cache[target.pool.owned[("snap", newest)]], snap), step
        restored += 1
        owner._sweep()
        owner._release(dst)
        owner.free.append(dst)
    assert restored > 15 and reused > 10


def test_the_per_rank_tier_issues_no_extra_collective(monkeypatch):
    rig = _Rig(monkeypatch)
    before = rig.collectives
    rig.spill(rig.chain(640, 3, base=40_000))
    assert rig.tier.counters["spills"] == 1 and rig.collectives == before and rig.rank._writes


def test_stats_name_the_one_copy_bytes_without_per_rank(monkeypatch):
    """K3: one copy every rank maps is not a per-rank byte count: /stats keys drop ``_per_rank`` and add ``shared``;
    Prometheus keeps its series names, says so in their help and adds ``prefix_host_shared 1``."""
    from providerone.server import metrics, stats

    rig, _follower = _pair(monkeypatch)
    rig.spill(rig.chain(640, 3, base=40_000))
    record = rig.tier.record()
    assert record["shared"] is True and not any(key.endswith("_per_rank") for key in record)
    assert record["capacity_bytes"] == record["pinned_bytes"] == 32 * MIB and record["used_bytes"] > 0
    rig.tier.retain = 60.0
    assert "retained_bytes" in rig.tier.record() and "retained_bytes_per_rank" not in rig.tier.record()
    plain = _Rig(monkeypatch).tier.record()
    assert "shared" not in plain and {"capacity_bytes_per_rank", "pinned_bytes_per_rank"} <= set(plain)

    real = stats.snapshot
    host = {}

    def snapshot(*args, **kwargs):
        snap = real(*args, **kwargs)
        snap["prefix_cache"] = {"entries": 0, "capacity": 0, "tokens": 0, "host": host}
        return snap

    monkeypatch.setattr(stats, "snapshot", snapshot)
    host.update(record)
    text = metrics.render(SimpleNamespace())
    assert f"prefix_host_capacity_bytes {32 * MIB}" in text and f"prefix_host_pinned_bytes {32 * MIB}" in text
    assert "capacity bytes (one copy every rank maps)" in text and "prefix_host_shared 1" in text
    assert "per rank" not in text.split("prefix_host_capacity_bytes", 1)[1].split("\n", 1)[0]
    host.clear()
    host.update(plain)
    text = metrics.render(SimpleNamespace())
    assert "Host prefix tier capacity bytes per rank." in text and "prefix_host_shared" not in text


# ------------------------------------------------------------------------------------------------- persistence
def _identity(target):
    """The engine's identity fields the converter reads (``DS41Engine._kv_identity``) over a test target."""
    from providerone.families.deepseek_v4.cuda.prefix import SlotState
    from providerone.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES

    layout = target.pool.layout
    return dict(IDENTITY, regions={str(k): list(v) for k, v in sorted(layout.regions.items())},
                compressed_row_bytes=layout.compressed_row_bytes, snapshot_bytes=SlotState(target).snap_bytes,
                block_bytes=BLOCK_BYTES)


def _persists(root, identity, shared):
    from providerone.families.deepseek_v4.cuda.prefix import open_persist
    return tuple(open_persist(root, identity, rank, 2, 1 << 40, shared=shared) for rank in range(2))


def _write(monkeypatch, root, *, shared, identical=True):
    identity = _identity(_target(pages=200, rotorquant=True))
    rig, follower = _pair(monkeypatch, persist=_persists(root, identity, shared), shared=shared,
                          identical=identical)
    slots = [_chain(rig, follower, 640 + 64 * i, 7 * i + 1, base=987_000 + 1000 * i, exact=True) for i in range(3)]
    rig.spill(slots[0])
    assert rig.owner.persist_prefixes(rig.rank.persist)
    return rig, identity


def _restore_both(root, identity, *, shared=True, cap=32 * MIB):
    """Both ranks' startup restore at once (threads; every collective through one ``_World``) -> [(meta, state)]."""
    from providerone.cuda import kv_persist
    from providerone.families.deepseek_v4.cuda import prefix

    world = _World()
    persists = _persists(root, identity, shared)
    states = []
    for rank in range(2):
        arena = (prefix.HostArena(cap, shared=(rank, world.gather(rank))) if shared else
                 prefix.HostArena(cap, allocate=lambda n: torch.zeros(n, dtype=torch.uint8)))
        states.append(prefix.SlotState(_target(pages=200, rotorquant=True), arena, gather=world.gather(rank),
                                       rank=rank, shared=shared))

    def restore(rank):
        state = states[rank]
        return lambda: kv_persist.restore(persists[rank], state.slab, (state.host_layout, state.host_extents),
                                          state.gather, state.decode_tables)

    metas = _ranks(restore(0), restore(1))
    return list(zip(metas, states))


def _listing(where):
    return sorted(p.name for p in where.iterdir())


def test_the_persisted_image_holds_one_payload_and_restores_on_every_rank(monkeypatch, tmp_path):
    root = tmp_path / "kv"
    rig, identity = _write(monkeypatch, root, shared=True, identical=False)
    where = root / "gen-1"
    assert _listing(where) == ["MANIFEST", "ids.bin", "meta.json", "rank-0.bin", "rank-0.json", "rank-1.json"]
    manifest = json.loads((where / "MANIFEST").read_text())
    assert manifest["identity"]["host_shared"] is True
    tables = [json.loads((where / f"rank-{rank}.json").read_text()) for rank in range(2)]
    assert tables[0]["bytes"] == (where / "rank-0.bin").stat().st_size > 0
    assert tables[1]["bytes"] == 0 and tables[1]["sha256"] == [] and tables[1]["runs"] == tables[0]["runs"]
    assert tables[1]["layout"] == tables[0]["layout"] and tables[1]["extents"] == tables[0]["extents"]

    (meta0, state0), (meta1, state1) = _restore_both(root, identity)
    assert meta0 is not None and len(meta0["entries"]) == 3 and meta1 is None
    assert state0.host_layout == state1.host_layout == {
        k: v for k, v in rig.rank.host_layout.items() if k in state0.host_layout}
    assert state0.host_extents == state1.host_extents and state0.host_layout
    for first, blocks in tables[0]["runs"]:
        lo, hi = first * 2 * MIB, (first + blocks) * 2 * MIB
        assert torch.equal(state1.slab[lo:hi], rig.arena[lo:hi])            # rank 1 reads what rank 0 read from disk
        assert torch.equal(state0.slab[lo:hi], rig.arena[lo:hi])


def test_a_discarded_image_releases_every_rank_mapped_chunk(monkeypatch, tmp_path):
    """A one-copy image rejected after its chunks were mapped (rank 0's payload corrupt): ``arena.clear`` on every
    rank, so no page lock, mapping or descriptor is left (``kv_persist.restore``)."""
    root = tmp_path / "kv"
    _rig, identity = _write(monkeypatch, root, shared=True)
    payload = root / "gen-1" / "rank-0.bin"
    data = bytearray(payload.read_bytes())
    data[100] ^= 0xFF
    payload.write_bytes(data)
    del _rig
    stub = _cuda(monkeypatch)
    before, mapped = _fds(), _mappings()
    restored = _restore_both(root, identity)
    assert [meta for meta, _s in restored] == [None, None] and "register" in stub.calls
    assert all(not state.slab.chunks for _m, state in restored)
    assert not stub.registered and _fds() == before + 1                    # rank 0's directory lock (kv_persist)
    del restored
    assert _mappings() == mapped and not (root / "gen-1").exists()          # the rejected image is deleted


def test_ranks_whose_tables_name_different_chunks_restore_nothing_and_wait_for_no_one(monkeypatch, tmp_path):
    root = tmp_path / "kv"
    _rig, identity = _write(monkeypatch, root, shared=True)
    where = root / "gen-1"
    table = json.loads((where / "rank-1.json").read_text())
    table["chunks"] = table["chunks"] + [4 * MIB]           # rank 1 would map one chunk more than rank 0
    data = json.dumps(table, separators=(",", ":")).encode()
    (where / "rank-1.json").write_bytes(data)
    manifest = json.loads((where / "MANIFEST").read_text())
    manifest["files"]["rank-1.json"] = hashlib.sha256(data).hexdigest()
    (where / "MANIFEST").write_text(json.dumps(manifest))
    restored = _restore_both(root, identity, cap=64 * MIB)    # within both ranks' capacity: only the vote refuses
    assert [meta for meta, _s in restored] == [None, None]
    assert all(not state.slab.chunks for _m, state in restored)


@pytest.mark.parametrize("written, reading", [(True, False), (False, True)])
def test_a_one_copy_image_and_a_per_rank_image_are_not_read_as_each_other(monkeypatch, tmp_path, capsys, written,
                                                                          reading):
    from providerone.families.deepseek_v4.cuda.prefix import open_persist

    assert "host_shared" not in open_persist(tmp_path / "plain", IDENTITY, 0, 1, 1 << 40).identity   # unchanged
    root = tmp_path / "kv"
    _rig, identity = _write(monkeypatch, root, shared=written)
    capsys.readouterr()
    restored = _restore_both(root, identity, shared=reading)
    out = capsys.readouterr().out
    assert [meta for meta, _s in restored] == [None, None] and "discarded" in out
    assert ("written with --prefix-host-shared" if written else "ds41_kv_image_to_shared.py") in out
    assert all(not state.slab.chunks for _m, state in restored)


# ------------------------------------------------------------------------------------------------- converter
def _tool():
    spec = importlib.util.spec_from_file_location(
        "ds41_kv_image_to_shared", Path(__file__).parents[1] / "tools" / "ds41_kv_image_to_shared.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def test_a_per_rank_image_converts_to_a_one_copy_image_that_restores(monkeypatch, tmp_path):
    tool = _tool()
    root = tmp_path / "kv"
    root.mkdir(mode=0o700)
    assert tool.convert(root) == "no persisted image"
    rig, identity = _write(monkeypatch, root, shared=False)
    old = root / "gen-1"
    assert (old / "rank-1.bin").stat().st_size == (old / "rank-0.bin").stat().st_size > 0
    inode = (old / "rank-0.bin").stat().st_ino
    runs = json.loads((old / "rank-0.json").read_text())["runs"]
    assert "converted" in tool.convert(root) and "already" in tool.convert(root)
    where = root / "gen-2"
    assert not old.exists() and _listing(where) == ["MANIFEST", "ids.bin", "meta.json", "rank-0.bin",
                                                     "rank-0.json", "rank-1.json"]
    assert (where / "rank-0.bin").stat().st_ino == inode                      # linked, not copied
    assert stat_mode(where) == 0o700

    (meta0, state0), (meta1, state1) = _restore_both(root, identity)
    assert meta0 is not None and len(meta0["entries"]) == 3 and meta1 is None
    assert state1.host_layout == state0.host_layout and state0.host_layout
    for first, blocks in runs:
        lo, hi = first * 2 * MIB, (first + blocks) * 2 * MIB
        assert torch.equal(state1.slab[lo:hi], rig.arena[lo:hi])            # rank 0's bytes, on every rank
    restored = _restore_both(root, identity, shared=False)                    # no longer a per-rank image
    assert [meta for meta, _s in restored] == [None, None]


def stat_mode(path):
    return os.stat(path).st_mode & 0o777


def test_the_converter_refuses_payloads_that_differ_where_every_rank_reads(monkeypatch, tmp_path):
    tool = _tool()
    root = tmp_path / "kv"
    _write(monkeypatch, root, shared=False, identical=False)                 # rank 1's pool held other bytes
    before = {p.name: p.read_bytes() for p in (root / "gen-1").iterdir()}
    with pytest.raises(ValueError, match="rank 1's payload differs from rank 0's"):
        tool.convert(root)
    assert sorted(p.name for p in root.iterdir() if p.name != ".lock") == ["gen-1"]
    assert {p.name: p.read_bytes() for p in (root / "gen-1").iterdir()} == before
    assert tool.main([str(root)]) == 1


def test_the_converter_refuses_while_a_server_holds_the_directory(monkeypatch, tmp_path):
    tool = _tool()
    root = tmp_path / "kv"
    rig, _identity = _write(monkeypatch, root, shared=False)
    os.close(rig.rank.persist._lock)                        # this process's server lock (as if that server ended)
    holder = subprocess.Popen(
        [sys.executable, "-c", ("import fcntl, os, sys; fd = os.open(sys.argv[1], os.O_RDWR); "
                                "fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); print('held', flush=True); "
                                "sys.stdin.read()"),
         str(root / ".lock")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(ValueError, match="in use by another server"):
            tool.convert(root)
    finally:
        holder.stdin.close()
        holder.wait(30)
    assert sorted(p.name for p in root.iterdir() if p.name != ".lock") == ["gen-1"]
    assert "converted" in tool.convert(root)


def test_an_interrupted_conversion_leaves_the_per_rank_image(monkeypatch, tmp_path):
    from providerone.cuda import kv_persist

    tool = _tool()
    root = tmp_path / "kv"
    _rig, identity = _write(monkeypatch, root, shared=False)
    before = {p.name: p.read_bytes() for p in (root / "gen-1").iterdir()}
    real = kv_persist._write_json

    def write(path, value):
        if path.name == kv_persist.MANIFEST:
            raise OSError(5, "Input/output error")
        return real(path, value)

    monkeypatch.setattr(kv_persist, "_write_json", write)
    with pytest.raises(OSError):
        tool.convert(root)
    monkeypatch.setattr(kv_persist, "_write_json", real)
    assert kv_persist._generations(root) == [1]                              # gen-2.tmp is never read
    assert {p.name: p.read_bytes() for p in (root / "gen-1").iterdir()} == before
    restored = _restore_both(root, identity, shared=False)
    assert restored[0][0] is not None and len(restored[0][0]["entries"]) == 3
    assert not (root / "gen-2.tmp").exists()                                  # swept by the startup


@pytest.mark.parametrize("change, error", [
    (lambda m, t: m["identity"].update(world=1000), "at most"),
    (lambda m, t: t.update(bytes=t["bytes"] + 1), "payload size"),
    (lambda m, t: t.update(runs=[[0, -1]]), "run length"),
    (lambda m, t: m["identity"].update(format=1), "format-2"),
])
def test_the_converter_validates_the_image_before_reading_payloads(monkeypatch, tmp_path, change, error):
    tool = _tool()
    root = tmp_path / "kv"
    _write(monkeypatch, root, shared=False)
    where = root / "gen-1"
    manifest = json.loads((where / "MANIFEST").read_text())
    tables = [json.loads((where / f"rank-{r}.json").read_text()) for r in range(2)]
    for table in tables:
        change(manifest, table)
    for r, table in enumerate(tables):
        table["identity"] = manifest["identity"]
        data = json.dumps(table, separators=(",", ":")).encode()
        (where / f"rank-{r}.json").write_bytes(data)
        manifest["files"][f"rank-{r}.json"] = hashlib.sha256(data).hexdigest()
    (where / "MANIFEST").write_text(json.dumps(manifest))
    monkeypatch.setattr(tool, "_compare_payloads", lambda *a: pytest.fail("payloads read before validation"))
    with pytest.raises(ValueError, match=error):
        tool.convert(root)


# ------------------------------------------------------------------------------------------------- options
@pytest.mark.parametrize("model_type, tp, fields, error", [
    ("deepseek_v41", 8, {}, None),
    ("deepseek_v41", 8, {"prefix_host_bytes": 48 << 30, "prefix_host_retain": 600.0}, None),
    ("deepseek_v41", 8, {"prefix_host_bytes": 0}, "host prefix tier"),
    ("deepseek_v41", 1, {}, "DeepSeek-V4.1"),
    ("gemma4", 8, {}, "DeepSeek-V4.1"),
])
def test_serve_options_validate_the_shared_flag(tmp_path, model_type, tp, fields, error):
    from providerone.serve_options import check

    family = SimpleNamespace(title="Test family", model_type=model_type,
                             package=SimpleNamespace(cuda_engine=lambda *a, **k: None, CUDA_TP8=True))
    args = SimpleNamespace(model=str(tmp_path), tp=tp, master="127.0.0.1", prefix_host_shared=True, **fields)
    if error is None:
        check(args, family, "cuda")
    else:
        with pytest.raises(ValueError, match=error):
            check(args, family, "cuda")


def test_the_flag_reaches_the_engine_and_is_off_by_default(monkeypatch, tmp_path):
    from providerone import cli
    from providerone.cuda import precision, prompt_precision
    from providerone.families.deepseek_v4.cuda.engine import DS41Engine

    class Reached(Exception):
        pass

    seen = []

    def factory(_directory, **kwargs):
        seen.append(kwargs)
        raise Reached

    family = SimpleNamespace(title="Fixture", model_type="deepseek_v41", package=SimpleNamespace(cuda_engine=factory))
    monkeypatch.setattr(cli, "_sampling_defaults", lambda *a: None)
    monkeypatch.setattr(cli, "_reply_tokens", lambda *a: 1)
    monkeypatch.setattr(precision, "set_mode", lambda *a, **k: None)
    monkeypatch.setattr(prompt_precision, "set_fp8", lambda *a: None)
    for extra in ([], ["--prefix-host-shared"]):
        args = cli.build_parser().parse_args([
            "serve", str(tmp_path), "--backend", "cuda", "--tp", "8", "--master", "127.0.0.1", "--no-drafts", *extra])
        with pytest.raises(Reached):
            cli._serve_cuda(args, family, tmp_path)
    assert "prefix_host_shared" not in seen[0] and seen[1]["prefix_host_shared"] is True

    reached = {}
    monkeypatch.setattr(DS41Engine, "_initialize", lambda self, path, **options: reached.update(options))
    DS41Engine(tmp_path, rank=0, tp=8, serve=True, no_expert_balance=True, prefix_host_shared=True)
    assert reached["prefix_host_shared"] is True
    DS41Engine(tmp_path, rank=0, tp=8)
    assert reached["prefix_host_shared"] is False
    for options in ({"tp": 4, "serve": True}, {"tp": 8, "serve": False},
                    {"tp": 8, "serve": True, "prefix_host_bytes": 0}):
        with pytest.raises(ValueError, match="--prefix-host-shared"):
            DS41Engine(tmp_path, rank=0, prefix_host_shared=True, **options)


def test_the_launcher_allows_the_one_copy_image_written_by_rank_0_alone(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location(
        "launch_cuda_tp", Path(__file__).parents[1] / "tools" / "launch_cuda_tp.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    monkeypatch.setattr(launch, "supervise", lambda *a, **k: 0)
    gpus = ",".join(str(i) for i in range(8))
    common = ["--gpus", gpus, "--", "MODEL", "--kv-persist-dir", "/d", "--prefix-host-bytes", str(16 << 30)]
    launch.main(common, _command_prefix=["true"])
    per_rank = capsys.readouterr().out
    launch.main([*common, "--prefix-host-shared"], _command_prefix=["true"])
    shared = capsys.readouterr().out
    assert "2.0 GiB/rank" in per_rank and "16.0 GiB on rank 0" in shared
    assert f"KV persist {launch.persist_allowance(16 << 30):.0f} s" in shared


@pytest.mark.parametrize("refusing", [0, 1])
def test_a_rank_refusing_its_image_before_mapping_still_takes_every_chunk_collective(monkeypatch, tmp_path, refusing):
    """A rank that refuses its part of a one-copy image before the chunks are mapped (rank 0: a payload of the wrong
    size; rank 1: a table naming a payload it cannot hold) still maps every chunk with the others, so the restore's
    collectives stay in step: every rank discards the image and releases its chunks, and no rank waits."""
    root = tmp_path / "kv"
    _rig, identity = _write(monkeypatch, root, shared=True)
    where = root / "gen-1"
    if refusing == 0:
        payload = where / "rank-0.bin"
        payload.write_bytes(payload.read_bytes()[:-4096])
    else:
        table = json.loads((where / "rank-1.json").read_text())
        table["bytes"] = 4096
        data = json.dumps(table, separators=(",", ":")).encode()
        (where / "rank-1.json").write_bytes(data)
        manifest = json.loads((where / "MANIFEST").read_text())
        manifest["files"]["rank-1.json"] = hashlib.sha256(data).hexdigest()
        (where / "MANIFEST").write_text(json.dumps(manifest))
    del _rig
    stub = _cuda(monkeypatch)
    restored = _restore_both(root, identity)
    assert [meta for meta, _s in restored] == [None, None] and "register" in stub.calls
    assert all(not state.slab.chunks for _m, state in restored) and not stub.registered
    assert not where.exists()


def test_a_chunk_refused_during_a_restore_discards_the_image_on_every_rank(monkeypatch, tmp_path):
    """Rank 1 cannot page-lock the image's chunk: every rank refuses it alike, discards the image and releases."""
    root = tmp_path / "kv"
    _rig, identity = _write(monkeypatch, root, shared=True)
    del _rig
    stub = _cuda(monkeypatch, refuse=lambda name: name == "register" and threading.current_thread().name == "rank1")
    restored = _restore_both(root, identity)
    assert [meta for meta, _s in restored] == [None, None]
    assert all(not state.slab.chunks for _m, state in restored) and not stub.registered
    assert not (root / "gen-1").exists()
