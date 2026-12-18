"""DeepSeek-V4.1 one-copy host prefix tier (--prefix-host-shared) on CPU: every rank maps the same arena pages, rank 0
alone writes a spill, every rank restores from the one copy, each spill / restore ends with one collective, and the
persisted image holds one payload. Two ranks run in this process: rank 0 first, then rank 1 replays its collectives."""

import json

import pytest

from tests.test_deepseek_v41_prefix import _rows, _target
from tests.test_ds41_host_persist import IDENTITY, MIB, _Rig

torch = pytest.importorskip("torch")


class _World:
    """Rank 0's collectives, then rank 1's: rank 1 receives what rank 0 sent, in order."""

    def __init__(self):
        self.sent = []

    def gather0(self, values):
        self.sent.append(list(values))
        return [list(values), list(values)]

    def gather1(self, values):
        return [self.sent.pop(0), list(values)]


def _votes(values):
    return [list(values), list(values)]


def _pair(monkeypatch, persist=(None, None), cap=32 * MIB, shared=True):
    """(rank 0's rig, rank 1's SlotState over its own differently filled pool): one shared arena, rank 1 following
    every announcement of rank 0."""
    from tensorfold.families.deepseek_v4.cuda import prefix
    from tensorfold.families.gemma4.sm70 import prefix_host as gemma_host
    from tensorfold.families.gemma4.sm70.ops import OP_ATTACH, OP_DETACH

    monkeypatch.setattr(gemma_host.HostTier, "_snap", staticmethod(     # no device copy of the logits on CPU
        lambda meta, sid: {"sid": sid, "pos": meta["pos"], "mtp_len": meta["pos"]}))
    world = _World()
    arenas = [prefix.HostArena(cap, shared=(0, world.gather0)), prefix.HostArena(cap, shared=(1, world.gather1))] \
        if shared else [None, prefix.HostArena(cap, allocate=lambda n: torch.zeros(n, dtype=torch.uint8))]
    rig = _Rig(monkeypatch, cap=cap, persist=persist[0], arena=arenas[0])
    rig.rank.shared = shared
    other = _target(pages=200, rotorquant=True)
    follower = prefix.SlotState(other, arenas[1], gather=_votes, persist=persist[1], rank=1, shared=shared)
    assert follower.hpin() and not world.sent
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
    return rig, follower


def test_every_rank_maps_the_same_pages_and_a_dropped_chunk_is_released(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import prefix

    world = _World()
    first = prefix.HostArena(16 * MIB, shared=(0, world.gather0))
    second = prefix.HostArena(16 * MIB, shared=(1, world.gather1))
    for arena in (first, second):
        arena.grow(4 * MIB)
        arena.grow(8 * MIB)
    assert [t.numel() for _, t in second.chunks] == [4 * MIB, 8 * MIB] and second.pinned == first.pinned == 12 * MIB
    assert all(a.data_ptr() != b.data_ptr() for (_, a), (_, b) in zip(first.chunks, second.chunks))   # two mappings
    assert not bool(first[0:12 * MIB // 3].any())                         # fresh pages are zero
    first[5 * MIB:5 * MIB + 4].copy_(torch.tensor([1, 2, 3, 4], dtype=torch.uint8))
    second[0:3].copy_(torch.tensor([9, 8, 7], dtype=torch.uint8))
    assert second[5 * MIB:5 * MIB + 4].tolist() == [1, 2, 3, 4] and first[0:3].tolist() == [9, 8, 7]
    assert first.next_size() == second.next_size() == 4 * MIB             # the room left under the capacity
    second.drop_last()
    first.clear()
    assert second.pinned == 4 * MIB and first.pinned == 0 and not first.chunks


def test_a_refused_creation_reaches_every_rank_and_no_rank_is_left_waiting(monkeypatch):
    import os

    from tensorfold.families.deepseek_v4.cuda import prefix

    world = _World()
    first = prefix.HostArena(16 * MIB, shared=(0, world.gather0))
    second = prefix.HostArena(16 * MIB, shared=(1, world.gather1))

    def refuse(*_a):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "posix_fallocate", refuse)
    failure = first.map_chunks([4 * MIB, 4 * MIB])
    assert isinstance(failure, RuntimeError) and len(world.sent) == 2      # both collectives were still entered
    failure = second.map_chunks([4 * MIB, 4 * MIB])
    assert isinstance(failure, RuntimeError) and not world.sent and not first.chunks and not second.chunks


def test_rank_0_alone_writes_a_spill_and_every_rank_restores_it(monkeypatch):
    rig, follower = _pair(monkeypatch)
    assert rig.pinned_all and rig.arena.pinned == follower.slab.pinned == 32 * MIB
    before = rig.collectives
    slot = rig.chain(640, 3, base=40_000)
    want = _rows(rig.target, slot.index, 0, 640)
    assert any(bool(x.any()) for x in want)
    assert not any(bool(x.any()) for x in _rows(follower.target, slot.index, 0, 640))   # rank 1's pool: other bytes
    rig.spill(slot)
    assert rig.tier.counters["spills"] == 1 and rig.collectives == before + 1 and follower.settles == 1
    assert follower.host_layout == rig.rank.host_layout and follower.host_extents == rig.rank.host_extents
    entry = rig.tier.entries[0]
    lo, hi = entry["extent"]["start"] * 2 * MIB, (entry["start"] + entry["blocks"]) * 2 * MIB
    assert torch.equal(follower.slab[lo:hi], rig.arena[lo:hi]) and bool(follower.slab[lo:hi].any())

    dst = rig.owner.free.pop()
    assert rig.owner._grow(dst, 1000)
    for target in (rig.target, follower.target):
        target.pool.cache[target.pool.owned[dst.index]] = 0
    rig.tier.restore(entry, len(entry["points"]) - 1, dst)
    assert rig.collectives == before + 2 and follower.settles == 2
    assert all(torch.equal(x, y) for x, y in zip(_rows(rig.target, dst.index, 0, 640), want))
    assert all(torch.equal(x, y) for x, y in zip(_rows(follower.target, dst.index, 0, 640), want))
    assert follower.snaps and follower.snaps == rig.rank.snaps            # the restored snapshots, the same bytes
    for sid in follower.snaps:
        ours = follower.pool.cache[follower.pool.owned[("snap", sid)]]
        assert torch.equal(ours, rig.target.pool.cache[rig.target.pool.owned[("snap", sid)]])


def test_the_per_rank_tier_issues_no_extra_collective(monkeypatch):
    rig = _Rig(monkeypatch)
    before = rig.collectives
    slot = rig.chain(640, 3, base=40_000)
    rig.spill(slot)
    assert rig.tier.counters["spills"] == 1 and rig.collectives == before and rig.rank._writes


def test_the_persisted_image_holds_one_payload_and_restores_on_every_rank(monkeypatch, tmp_path):
    from tensorfold.families.deepseek_v4.cuda import kv_persist, prefix
    from tensorfold.families.deepseek_v4.cuda.kv_persist import Persist

    root = tmp_path / "kv"
    writers = tuple(Persist(root, IDENTITY, rank, 2, 1 << 40, shared=True) for rank in range(2))
    rig, follower = _pair(monkeypatch, persist=writers)
    slots = [rig.chain(640 + 64 * i, 7 * i + 1, base=987_000 + 1000 * i, exact=True) for i in range(3)]
    rig.spill(slots[0])
    assert rig.owner.persist_prefixes(rig.rank.persist)
    where = root / "gen-1"
    names = sorted(p.name for p in where.iterdir())
    assert names == ["MANIFEST", "ids.bin", "meta.json", "rank-0.bin", "rank-0.json", "rank-1.json"]
    manifest = json.loads((where / "MANIFEST").read_text())
    assert manifest["identity"]["host_shared"] is True
    tables = [json.loads((where / f"rank-{rank}.json").read_text()) for rank in range(2)]
    assert tables[0]["bytes"] == (where / "rank-0.bin").stat().st_size > 0
    assert tables[1]["bytes"] == 0 and tables[1]["sha256"] == [] and tables[1]["runs"] == tables[0]["runs"]
    assert tables[1]["layout"] == tables[0]["layout"] and tables[1]["extents"] == tables[0]["extents"]

    world, states, metas = _World(), [], []
    for rank, gather in ((0, world.gather0), (1, world.gather1)):
        persist = Persist(root, IDENTITY, rank, 2, 1 << 40, shared=True)
        state = prefix.SlotState(_target(pages=200, rotorquant=True),
                                 prefix.HostArena(32 * MIB, shared=(rank, gather)), gather=_votes, rank=rank,
                                 shared=True)
        metas.append(kv_persist.restore(persist, state, state.gather))
        states.append(state)
    assert metas[0] is not None and len(metas[0]["entries"]) == 3 and metas[1] is None and not world.sent
    assert states[0].host_layout == states[1].host_layout == {
        k: v for k, v in rig.rank.host_layout.items() if k in states[0].host_layout}
    assert states[0].host_extents == states[1].host_extents and states[0].host_layout
    for first, blocks in tables[0]["runs"]:
        lo, hi = first * 2 * MIB, (first + blocks) * 2 * MIB
        assert torch.equal(states[1].slab[lo:hi], rig.arena[lo:hi])        # rank 1 reads what rank 0 read from disk
        assert torch.equal(states[0].slab[lo:hi], rig.arena[lo:hi])


def test_a_one_copy_image_and_a_per_rank_image_are_not_read_as_each_other(monkeypatch, tmp_path, capsys):
    from tensorfold.families.deepseek_v4.cuda import kv_persist, prefix
    from tensorfold.families.deepseek_v4.cuda.kv_persist import Persist

    assert "host_shared" not in Persist(tmp_path / "plain", IDENTITY, 0, 1, 1 << 40).identity   # unchanged identity
    root = tmp_path / "kv"
    writers = tuple(Persist(root, IDENTITY, rank, 2, 1 << 40, shared=True) for rank in range(2))
    rig, _follower = _pair(monkeypatch, persist=writers)
    rig.spill(rig.chain(640, 1, base=5000))
    assert rig.owner.persist_prefixes(rig.rank.persist)
    monkeypatch.setattr(prefix, "CHUNK_BYTES", 4 * MIB)
    state = prefix.SlotState(_target(pages=200, rotorquant=True),
                             prefix.HostArena(32 * MIB, allocate=lambda n: torch.zeros(n, dtype=torch.uint8)),
                             gather=lambda v: [list(v)])
    assert kv_persist.restore(Persist(root, IDENTITY, 0, 2, 1 << 40), state, state.gather) is None
    assert "discarded" in capsys.readouterr().out and not state.slab.chunks


def test_a_per_rank_image_converts_to_a_one_copy_image_that_restores(monkeypatch, tmp_path):
    import importlib.util
    from pathlib import Path

    from tensorfold.families.deepseek_v4.cuda import kv_persist, prefix
    from tensorfold.families.deepseek_v4.cuda.kv_persist import Persist

    spec = importlib.util.spec_from_file_location(
        "ds41_kv_image_to_shared", Path(__file__).parents[1] / "tools" / "ds41_kv_image_to_shared.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    root = tmp_path / "kv"
    assert tool.convert(tmp_path) == "no persisted image"
    writers = tuple(Persist(root, IDENTITY, rank, 2, 1 << 40) for rank in range(2))
    rig, follower = _pair(monkeypatch, persist=writers, shared=False)
    slots = [rig.chain(640 + 64 * i, 7 * i + 1, base=987_000 + 1000 * i, exact=True) for i in range(3)]
    rig.spill(slots[0])
    assert rig.owner.persist_prefixes(rig.rank.persist)
    where = root / "gen-1"
    assert (where / "rank-1.bin").stat().st_size == (where / "rank-0.bin").stat().st_size > 0
    assert "converted" in tool.convert(root) and "already" in tool.convert(root)
    assert sorted(p.name for p in where.iterdir()) == ["MANIFEST", "ids.bin", "meta.json", "rank-0.bin",
                                                         "rank-0.json", "rank-1.json"]
    runs = json.loads((where / "rank-0.json").read_text())["runs"]

    world, states, metas = _World(), [], []
    for rank, gather in ((0, world.gather0), (1, world.gather1)):
        state = prefix.SlotState(_target(pages=200, rotorquant=True),
                                 prefix.HostArena(32 * MIB, shared=(rank, gather)), gather=_votes, rank=rank,
                                 shared=True)
        metas.append(kv_persist.restore(Persist(root, IDENTITY, rank, 2, 1 << 40, shared=True), state, state.gather))
        states.append(state)
    assert metas[0] is not None and len(metas[0]["entries"]) == 3 and metas[1] is None
    assert states[1].host_layout == states[0].host_layout and states[0].host_layout
    for first, blocks in runs:
        lo, hi = first * 2 * MIB, (first + blocks) * 2 * MIB
        assert torch.equal(states[1].slab[lo:hi], rig.arena[lo:hi])        # rank 0's bytes, on every rank
    assert kv_persist.restore(Persist(root, IDENTITY, 0, 2, 1 << 40), prefix.SlotState(
        _target(pages=200, rotorquant=True), prefix.HostArena(32 * MIB, allocate=lambda n: torch.zeros(
            n, dtype=torch.uint8)), gather=_votes), _votes) is None       # no longer a per-rank image
