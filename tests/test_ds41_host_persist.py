"""DeepSeek-V4.1 host prefix tier on CPU: the arena pinned whole at startup (chunk layout, capacity, all-rank pin
agreement, a refused pin lowering every rank's capacity, no pin during capture or serving), value-aware eviction,
and the shutdown KV image (kv_persist) round trip and rejections."""

import json
import os
import shutil
import stat
from array import array

import pytest

from providerone.families.qwen4_exp.cuda.prefix_index import compact
from tests.test_deepseek_v41_prefix import _Engine, _fill, _rows, _target

torch = pytest.importorskip("torch")

MIB = 1 << 20


def _zeros(nbytes):
    return torch.zeros(nbytes, dtype=torch.uint8)


class _Rig:
    """Rank 0's owner and tier over one real rank (SlotState) whose collectives see ``votes`` from the other ranks.
    As the engine's startup: the arena (with a restored image's chunks, if any) is pinned whole (``hpin``) before the
    owner builds its tier from the agreed capacity."""

    def __init__(self, monkeypatch, cap=32 * MIB, chunk=4 * MIB, persist=None, restored=None, allocate=_zeros,
                 arena=None, target=None, tables=None, votes=()):
        from providerone.cuda import host_arena
        from providerone.families.deepseek_v4.cuda import prefix
        from providerone.families.gemma4.sm70.ops import OP_ATTACH, OP_DETACH

        monkeypatch.setattr(host_arena, "CHUNK_BYTES", chunk)
        self.target = target = target or _target(pages=200, rotorquant=True)
        self.arena = arena or prefix.HostArena(cap, allocate=allocate)
        self.votes = list(votes)                          # other ranks' answers, consumed per collective
        self.collectives = 0
        self.rank = rank = prefix.SlotState(target, self.arena, gather=self._gather, persist=persist)
        if tables is not None:
            rank.host_layout, rank.host_extents = tables
        self.pinned_all = rank.hpin()
        cap = self.arena.cap

        class Engine(_Engine):
            def __init__(inner):
                super().__init__()
                inner.layout = target.pool.layout
                inner.host_per_rank, inner.host_slab = cap, self.arena
                inner.snap_bytes, inner.budget = rank.snap_bytes, target.pool.pages * inner.layout.page_bytes
                inner.page_bytes = inner.layout.page_bytes
                inner.kv_restored = restored

            def announce(inner, op, a=0, b=0, c=0, d=0, ids=()):
                _Engine.announce(inner, op, a, b, c, d, ids)
                if op == OP_ATTACH:
                    return target.pool.attach(a, b)
                if op == OP_DETACH:
                    return target.pool.detach(a)
                return rank.run(op, a, b, c, d, list(ids))

        class Owner(prefix.PrefixOwner):
            broken = None

        self.owner = o = Owner()
        o.e, o.streams, o.filling = Engine(), {}, []
        o._init_prefix(o.e, None)
        self.tier = o.host_tier

    def _gather(self, values):
        self.collectives += 1
        others = self.votes.pop(0) if self.votes else [list(values)] * 7
        return [list(values), *others]

    def chain(self, rows, seed, *, base=0, exact=False):
        """A slot holding ``rows`` filled rows and kept points (the last an exact end with logits when ``exact``)."""
        o = self.owner
        slot = o.free.pop()
        assert o._grow(slot, rows + 64)
        for page in self.target.pool.owned[slot.index]:
            self.target.pool.cache[page] = torch.randint(0, 256, (self.target.pool.layout.page_bytes,),
                                                         dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))
            seed += 1
        _fill(self.target, slot.index, seed)
        ids = compact([base + i for i in range(rows + 1)])     # the owner's kept ids (``PrefixOwner._point_ids``)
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

    def spill(self, slot, points=None):
        """``points`` of ``slot`` (default: its whole chain, as ``prefixes.evict``: the slot is then freed)."""
        o = self.owner
        whole = points is None
        points = [k for k in o.kept if k[1] is slot] if whole else points
        self.tier.spill(points, None)
        o.kept = [k for k in o.kept if not any(k is p for p in points)]
        o._sweep()
        if whole:
            o._release(slot)
            o.free.append(slot)


# ------------------------------------------------------------------------------------------------- arena
def test_startup_pins_the_whole_doubling_layout_and_the_tier_evicts_instead_of_growing(monkeypatch):
    rig = _Rig(monkeypatch, cap=16 * MIB, chunk=4 * MIB)
    layout = [t.numel() for _, t in rig.arena.chunks]
    assert rig.pinned_all and layout == [4 * MIB, 4 * MIB, 8 * MIB] and rig.arena.pinned == rig.arena.cap
    assert rig.collectives == 3                                   # one agreed pin per chunk, nothing else
    for i in range(12):
        rig.spill(rig.chain(640, 10 * i, base=10_000 * i))
    record = rig.tier.record()
    assert [t.numel() for _, t in rig.arena.chunks] == layout and rig.collectives == 3   # serving never pins
    assert record["capacity_bytes_per_rank"] == record["pinned_bytes_per_rank"] == 16 * MIB
    assert rig.tier.counters["evictions"] > 0 and "grows" not in record and "grow_refused" not in record
    assert record["used_bytes_per_rank"] <= rig.arena.pinned


def test_arena_views_never_straddle_chunks_and_next_size_respects_the_cap(monkeypatch):
    from providerone.cuda import host_arena
    from providerone.families.deepseek_v4.cuda import prefix

    monkeypatch.setattr(host_arena, "CHUNK_BYTES", 4 * MIB)
    arena = prefix.HostArena(14 * MIB, allocate=_zeros)
    assert arena.next_size() == 4 * MIB
    arena.grow(4 * MIB)
    assert arena.next_size() == 4 * MIB
    arena.grow(8 * MIB)                                          # (an image's larger chunk)
    assert arena.next_size() == 2 * MIB                          # 2 MiB of room left
    assert arena[4 * MIB:5 * MIB].numel() == MIB and arena.offset_of(arena[5 * MIB:6 * MIB]) == 5 * MIB
    with pytest.raises(IndexError):
        arena[3 * MIB:5 * MIB]
    with pytest.raises(ValueError):
        arena.grow(4 * MIB)
    arena.grow(2 * MIB)
    assert arena.next_size() == 0


def test_host_slab_rounds_each_share_to_whole_blocks_and_reports_a_shortfall(monkeypatch):
    """96 GiB over eight ranks is 12 GiB each (a power-of-two rounding pinned at most 8 GiB of it); a rank whose
    share is smaller sets every rank's, reported as a shortfall; the experimental FP32 profile still gets 2 GiB."""
    from types import SimpleNamespace

    from providerone.cuda import host_arena
    from providerone.families.deepseek_v4.cuda import prefix

    class Agreed:
        def __init__(self):
            self.values = []

        def min(self):
            return min(self.values)

    others = []

    def all_gather(mine, agreed):
        agreed.values = [mine[0], *others]

    monkeypatch.setattr(prefix, "torch", SimpleNamespace(tensor=lambda values, **_: values,
                                                         empty=lambda n, **_: Agreed(), int64=None))
    monkeypatch.setattr(host_arena, "pin", lambda nbytes: pytest.fail("the slab sizing pinned memory"))
    comm = SimpleNamespace(all_gather=all_gather)
    slab = prefix.HostSlab(comm, 8, 96 << 30)
    capacity, arena = slab.finish()
    assert capacity == arena.cap == 12 << 30 and arena.pinned == 0 and not slab.shortfall()
    slab = prefix.HostSlab(comm, 8, (100 << 30) + 12345)    # 12.5 GiB + 1543 B each: whole blocks
    assert slab.per_rank == 25 << 29 and not slab.shortfall()
    others[:] = [10 << 30]
    slab = prefix.HostSlab(comm, 8, 96 << 30)
    assert slab.per_rank == 10 << 30 and slab.shortfall() == 2 << 30
    others[:] = []
    assert prefix.HostSlab(comm, 8, 16 << 30, required_per_rank=2 << 30).per_rank == 2 << 30


def test_a_capacity_that_is_not_a_power_of_two_is_pinned_whole():
    """Chunks double up to the largest power of two within half the capacity; the room left takes the largest power
    of two that fits it, so every block of a whole-block capacity can be pinned."""
    from types import SimpleNamespace

    from providerone.families.deepseek_v4.cuda import prefix

    for cap, tail in (((12 << 30), [4096]), ((12 << 30) + 6 * MIB, [4096, 4, 2])):
        arena = prefix.HostArena(cap, allocate=lambda n: SimpleNamespace(numel=lambda n=n: n))
        sizes = []
        while size := arena.next_size():
            arena.grow(size)
            sizes.append(size >> 20)
        assert sizes == [256, 256, 512, 1024, 2048, 4096, *tail] and arena.pinned == arena.cap
        assert max(blocks for _, blocks in arena.spans()) * 2 * MIB == 4 << 30     # the largest placeable run


def test_a_startup_pin_refused_on_any_rank_releases_the_chunk_everywhere_and_lowers_the_capacity(monkeypatch):
    rig = _Rig(monkeypatch, cap=32 * MIB, chunk=4 * MIB,
               votes=[[[1]] * 7, [[1]] * 7, [[1]] * 6 + [[0]]])   # rank 7 refuses the third chunk
    assert not rig.pinned_all and rig.collectives == 3            # no further pin after the refusal
    assert rig.arena.pinned == rig.arena.cap == 8 * MIB and rig.tier.blocks * 2 * MIB == 8 * MIB
    for i in range(5):
        rig.spill(rig.chain(640, 20 + i, base=1000 * (i + 1)))
    assert rig.arena.pinned == rig.arena.cap == 8 * MIB and rig.collectives == 3   # the tier evicts, never grows
    assert rig.tier.counters["evictions"] > 0 and rig.tier.record()["capacity_bytes_per_rank"] == 8 * MIB


def test_a_local_pin_failure_is_agreed_before_anyone_keeps_the_chunk(monkeypatch):
    def refuse(nbytes):
        raise RuntimeError("cudaHostAlloc refused")

    rig = _Rig(monkeypatch, allocate=refuse)
    assert not rig.pinned_all and rig.collectives == 1
    assert rig.arena.chunks == [] and rig.arena.cap == 0 and rig.tier is None   # no capacity: no tier

    calls = []

    def second_refused(nbytes):
        calls.append(nbytes)
        if len(calls) > 1:
            raise MemoryError
        return _zeros(nbytes)

    rig = _Rig(monkeypatch, allocate=second_refused)
    assert not rig.pinned_all and calls == [4 * MIB, 4 * MIB] and rig.collectives == 2
    assert rig.arena.pinned == rig.arena.cap == 4 * MIB and rig.tier.blocks == 2


def test_every_hgrow_and_hpersist_failure_reaches_the_vote(monkeypatch, tmp_path):
    from providerone.families.deepseek_v4.cuda import prefix

    votes = []
    def gather(values):
        votes.append(list(values))
        return [list(values)]

    def oom(nbytes):
        raise MemoryError

    state = prefix.SlotState(_target(pages=8), prefix.HostArena(32 * MIB, allocate=oom), gather=gather)
    assert state.hgrow(2) is False and votes == [[0]] and state.slab.cap == 0
    state = prefix.SlotState(_target(pages=8), prefix.HostArena(32 * MIB, allocate=oom), gather=gather)
    assert state.hpin() is False and votes == [[0], [0]] and state.slab.cap == 0   # one vote, then stops
    state = prefix.SlotState(_target(pages=8), prefix.HostArena(4 * MIB, allocate=_zeros), gather=gather)
    with pytest.raises(ValueError):                          # an invalid growth: voted, then raised
        state.hgrow(4)
    assert votes[-1] == [0]
    state.persist = _persist(tmp_path / "kv")
    assert state.hpersist(1, [5]) is False and votes[-1] == [0]   # a malformed frame still votes


def test_pinning_is_refused_during_a_graph_capture_and_serving_never_pins(monkeypatch):
    from providerone.cuda import host_arena
    from providerone.families.deepseek_v4.cuda import prefix

    rig = _Rig(monkeypatch)
    layout = list(rig.arena.spans())
    monkeypatch.setattr(host_arena, "capturing", lambda: True)
    monkeypatch.setattr(prefix, "capturing", lambda: True)
    rig.spill(rig.chain(640, 1))                              # a spill copies into pinned chunks only
    assert rig.tier.entries and rig.arena.spans() == layout and rig.collectives == len(layout)
    with pytest.raises(RuntimeError, match="capture"):
        rig.rank.hgrow(2)
    with pytest.raises(RuntimeError, match="capture"):
        rig.arena.grow(2 * MIB)
    state = prefix.SlotState(_target(pages=8), prefix.HostArena(8 * MIB, allocate=_zeros), gather=rig._gather)
    with pytest.raises(RuntimeError, match="capture"):
        state.hpin()
    assert state.slab.chunks == [] and rig.arena.spans() == layout


def test_spill_and_restore_bytes_equal_in_a_later_chunk(monkeypatch):
    from providerone.families.deepseek_v4.cuda import prefix

    arena = prefix.HostArena(32 * MIB, allocate=_zeros)
    arena.grow(2 * MIB)                                   # a small first chunk the run cannot fit (an image's)
    rig = _Rig(monkeypatch, cap=32 * MIB, chunk=4 * MIB, arena=arena)
    assert [b for _, b in arena.spans()] == [1, 2, 4, 8, 1]   # topped up: 2 + 4 + 8 + 16 + 2 MiB
    slot = rig.chain(1500, 5)
    want = _rows(rig.target, slot.index, 0, 1500)
    rig.spill(slot)
    entry = rig.tier.entries[0]
    assert entry["extent"]["start"] >= 1
    dst = rig.owner.free.pop()
    assert rig.owner._grow(dst, 1600)
    rig.target.pool.cache[rig.target.pool.owned[dst.index]] = 0
    rig.tier.restore(entry, 1, dst)
    assert all(torch.equal(a, b) for a, b in zip(_rows(rig.target, dst.index, 0, 1500), want))


# -------------------------------------------------------------------------------------- value-aware eviction
def test_spills_are_classified_whole_or_partial(monkeypatch):
    rig = _Rig(monkeypatch)
    rig.spill(rig.chain(640, 1))                          # an evicted conversation (prefixes.evict): whole
    slot = rig.chain(640, 30, base=5000)
    rig.spill(slot, [rig.owner.kept[-2]])                 # one point only: the chain end stays in VRAM
    rig.spill(slot, [rig.owner.kept[-1]])                 # the chain end (a resume rewrites it): the only copy
    assert [e["whole"] for e in rig.tier.entries] == [True, False, True]


def test_partial_spills_evict_only_cheaper_whole_entries_and_whole_spills_evict_partials_first(monkeypatch):
    rig = _Rig(monkeypatch, cap=8 * MIB, chunk=8 * MIB)
    tier = rig.tier

    tier._value = lambda e: e["test_value"]                  # the classes' order, whatever the values

    held = [1, 2]                                            # a partial entry's longer VRAM point, still kept
    rig.owner.kept.append((held, rig, {}, None))

    def entry(hid, start, value, whole):
        tier.taken[start:start + 2] = bytes([1, 1])
        e = {"hid": hid, "start": start, "blocks": 2, "extent": None, "test_value": value, "stale": False,
             "whole": whole, "above": (rig, (held,)), "points": []}
        tier.entries.append(e)
        return e

    whole, partial = entry(1, 0, 1, True), entry(2, 2, 5, False)
    tier._whole = False
    assert tier._place(2) == 2 and tier.entries == [whole]       # the partial gave way, though worth more
    tier.taken[2:4] = bytes(2)
    tier._incoming = 1
    assert tier._place(4) is None and tier.entries == [whole]    # a partial spill evicts no whole entry worth more
    tier._incoming = 2
    assert tier._place(4) == 0 and tier.entries == []            # ... and one worth less (a cheap one-shot chain)
    tier.taken[0:4] = bytes(4)
    whole = entry(4, 0, 1, True)
    partial = entry(3, 2, 9, False)
    tier._whole = True
    assert tier._place(2) == 2 and tier.entries == [whole]       # a whole spill: partial entries first
    assert partial not in tier.entries and tier.counters["evictions"] == 3


# ------------------------------------------------------------------------------------------- persistence
IDENTITY = {"checkpoint": "abc", "kv_format": 1, "kv_dtype": "q4", "tp": 8, "etp": 4, "page_bytes": 1,
            "dspark": False, "engram": [1], "c2": [2, 8, 14], "snapshot_raw": 9}


_EMPTY = {"next_id": 0, "extents": [], "entries": []}


def _persist(path, identity=IDENTITY, max_bytes=1 << 40):
    from providerone.families.deepseek_v4.cuda.prefix import open_persist
    return open_persist(path, identity, 0, 1, max_bytes)


def _restore_into(persist, state, gather):
    """``kv_persist.restore`` as the engine calls it for this lane (the rank's arena and tables)."""
    from providerone.cuda import kv_persist
    return kv_persist.restore(persist, state.slab, (state.host_layout, state.host_extents), gather,
                              state.decode_tables)


def _listing(root):
    """The image directory's entries but the lock file rank 0 holds (kv_persist.LOCK)."""
    return [p.name for p in root.iterdir() if p.name != ".lock"]


def _write_image(monkeypatch, path, **options):
    rig = _Rig(monkeypatch, persist=_persist(path, **options))
    slots = [rig.chain(640 + 64 * i, 7 * i + 1, base=987_000 + 1000 * i, exact=True) for i in range(3)]
    wants = {s.index: _rows(rig.target, s.index, 0, 640) for s in slots}
    rig.spill(slots[0])                                    # one chain already in host RAM, two still in VRAM
    assert rig.owner.persist_prefixes(rig.rank.persist)
    return rig, wants


def _as_format_1(where):
    """Rewrite a published image as the format-1 writer did: one sha256 over the rank payload, token ids inline in
    meta.json, no ids.bin."""
    import hashlib

    from providerone.cuda import kv_persist

    def dump(name, value):
        data = json.dumps(value, separators=(",", ":"), allow_nan=False, default=list).encode()   # ids inline
        (where / name).write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    manifest = json.loads((where / "MANIFEST").read_text())
    identity = dict(manifest["identity"], format=1)
    meta = kv_persist._unpack(json.loads((where / "meta.json").read_text()), (where / "ids.bin").read_bytes())
    (where / "ids.bin").unlink()
    sums = {"meta.json": dump("meta.json", meta)}
    for name in [n for n in manifest["files"] if n.startswith("rank-")]:
        tables = json.loads((where / name).read_text())
        payload = (where / name.replace(".json", ".bin")).read_bytes()
        sums[name] = dump(name, dict(tables, identity=identity, sha256=hashlib.sha256(payload).hexdigest()))
    dump("MANIFEST", {"identity": identity, "gen": manifest["gen"], "files": sums})


def _restore(monkeypatch, path, identity=IDENTITY, allocate=_zeros):
    from providerone.cuda import host_arena
    from providerone.families.deepseek_v4.cuda import prefix

    monkeypatch.setattr(host_arena, "CHUNK_BYTES", 4 * MIB)
    persist = _persist(path, identity)
    target = _target(pages=200, rotorquant=True)
    state = prefix.SlotState(target, prefix.HostArena(32 * MIB, allocate=allocate), gather=lambda v: [list(v)])
    meta = _restore_into(persist, state, state.gather)
    state.persist = persist
    return meta, state


def test_round_trip_restores_every_chain_bytes_and_logits(monkeypatch, tmp_path, capsys):
    root = tmp_path / "kv"
    rig, wants = _write_image(monkeypatch, root)
    exported = {e["hid"]: e for e in rig.tier.entries}
    runs = [(e["start"], e["blocks"]) for e in rig.tier.entries]
    runs += [(x["start"], x["blocks"]) for x in {id(e["extent"]): e["extent"] for e in rig.tier.entries}.values()]
    assert _listing(root) == ["gen-1"]
    assert stat.S_IMODE(os.stat(root).st_mode) == 0o700
    assert all(stat.S_IMODE(os.stat(f).st_mode) == 0o600 for f in (root / "gen-1").iterdir())
    meta, state = _restore(monkeypatch, root)
    meta_chunks = [t.numel() for _, t in state.slab.chunks]
    assert meta is not None and len(meta["entries"]) == len(exported) == 3 and 0 < len(meta_chunks)
    assert _listing(root) == ["gen-1"]   # kept until a newer generation is published
    assert _restore(monkeypatch, root)[0] is not None      # a failed startup's (or a killed process's) image again
    for start, blocks in runs:                             # the arena bytes of every kept run
        lo, hi = start * 2 * MIB, (start + blocks) * 2 * MIB
        assert torch.equal(state.slab[lo:hi], rig.arena[lo:hi])
    assert state.host_layout == {k: v for k, v in rig.rank.host_layout.items() if k in exported}
    assert {k: v for k, v in state.host_extents.items()} == {
        k: v for k, v in rig.rank.host_extents.items() if k in state.host_extents}

    # a fresh owner over the restored rank adopts the table and restores each chain byte for byte
    from providerone.families.gemma4.sm70 import prefix_host as gemma_host
    monkeypatch.setattr(gemma_host.HostTier, "_snap", staticmethod(     # no device copy of the logits on CPU
        lambda meta, sid: {"sid": sid, "pos": meta["pos"], "mtp_len": meta["pos"]}))
    restored = _Rig(monkeypatch, restored=meta, arena=state.slab, target=state.target,
                    tables=(state.host_layout, state.host_extents))
    tier = restored.tier
    layout = [t.numel() for _, t in restored.arena.chunks]       # the image's chunks, topped up at startup
    assert layout[:len(meta_chunks)] == meta_chunks and layout == [t.numel() for _, t in rig.arena.chunks]
    assert restored.arena.pinned == restored.arena.cap
    spans = restored.arena.spans()
    for first, blocks in [(e["start"], e["blocks"]) for e in tier.entries] + [
            (x["start"], x["blocks"]) for x in {id(e["extent"]): e["extent"] for e in tier.entries}.values()]:
        assert any(lo <= first and first + blocks <= lo + n for lo, n in spans)   # no run straddles a chunk
    assert sorted(e["hid"] for e in tier.entries) == sorted(exported)
    assert tier.next_id == rig.tier.next_id and tier.extents == rig.tier.extents
    assert bytes(tier.taken) == bytes(rig.tier.taken)
    for entry in tier.entries:
        old = exported[entry["hid"]]
        assert entry["points"] == [(ids, {**m, "prompt_end": entry["points"][j][1]["prompt_end"]})
                                   for j, (ids, m) in enumerate(old["points"])]
        assert entry["whole"] and entry["principal"] is None
        head, old_head = entry["points"][-1][1]["prompt_end"]["head"], old["points"][-1][1]["prompt_end"]["head"]
        assert torch.equal(head, old_head)
        chain = (entry["points"][-1][0][0] - 987_000) // 1000
        dst = restored.owner.free.pop() if restored.owner.free else restored.owner.slots[0]
        assert restored.owner._grow(dst, 1000)
        restored.target.pool.cache[restored.target.pool.owned[dst.index]] = 0
        tier.restore(entry, len(entry["points"]) - 1, dst)
        got = _rows(restored.target, dst.index, 0, 640)
        assert all(torch.equal(x, y) for x, y in zip(got, wants[[*wants][chain]]))
        restored.owner._release(dst)
        restored.owner.free.append(dst)
    assert "987" not in capsys.readouterr().out            # no token ids in any log line


def test_restored_points_are_keyed_at_startup_not_by_the_first_lookup(monkeypatch, tmp_path):
    """Production: the first admission after restoring 59 points (~700K-token chains) spent ~1 s hashing them in its
    lookup. The restore keys them (each entry's longest hashed once, the shorter points from its chain), so the
    first lookup hashes only its own prompt."""
    from providerone.families.qwen4_exp.cuda import prefix_index
    root = tmp_path / "kv"
    _write_image(monkeypatch, root)
    meta, state = _restore(monkeypatch, root)
    chains, real_chain = [], prefix_index._chain
    monkeypatch.setattr(prefix_index, "_chain", lambda values, n: chains.append(n) or real_chain(values, n))
    restored = _Rig(monkeypatch, restored=meta, arena=state.slab, target=state.target,
                    tables=(state.host_layout, state.host_extents))
    tier, index = restored.tier, restored.owner.prefix_index
    points = [ids for entry in tier.entries for ids, _meta in entry["points"]]
    assert len(points) > len(tier.entries) and len(chains) == len(tier.entries)    # one hash per entry
    assert all(index._keys[id(ids)][1] == prefix_index.key_of(ids) for ids in points)
    longest = max(points, key=len)
    prompt = [int(str(t)) for t in longest] + [5, 6]          # a new list, as an admission's prompt
    chains.clear()
    index.admitting()
    found = tier.best(prompt, None, index)
    index.admitted()
    ids = found[0]["points"][found[1]][0]
    assert ids and prompt[:len(ids)] == list(ids)
    assert chains == [len(prompt) // prefix_index.BLOCK]       # the prompt's own chain only


@pytest.mark.parametrize("key", sorted(IDENTITY))
def test_any_identity_mismatch_rejects_and_discards_the_image(monkeypatch, tmp_path, key):
    root = tmp_path / "kv"
    _write_image(monkeypatch, root)
    other = dict(IDENTITY, **{key: "different"})
    meta, state = _restore(monkeypatch, root, other)
    assert meta is None and state.slab.chunks == [] and not state.host_layout
    assert not _listing(root)


def test_a_torn_temporary_generation_is_ignored_and_removed(monkeypatch, tmp_path):
    root = tmp_path / "kv"
    _write_image(monkeypatch, root)
    torn = root / "gen-9.tmp"
    torn.mkdir(mode=0o700)
    (torn / "rank-0.bin").write_bytes(b"partial")
    assert _restore(monkeypatch, root)[0] is not None and not torn.exists()
    # only a torn write: nothing to restore
    shutil.rmtree(root / "gen-1")
    torn.mkdir(mode=0o700)
    assert _restore(monkeypatch, root)[0] is None and not torn.exists()


def test_a_persist_killed_mid_write_leaves_the_restored_image(monkeypatch, tmp_path):
    """The restored generation stays until a newer one is published: a shutdown persist killed mid-write (its torn
    .tmp) still restores the previous image at the next startup; a published newer image replaces it."""
    root = tmp_path / "kv"
    _write_image(monkeypatch, root)
    assert _restore(monkeypatch, root)[0] is not None
    killed = _persist(root, IDENTITY)
    gen = killed.begin(_EMPTY)                             # the next shutdown's persist, killed before publishing
    killed._table_sums()                                   # (its table thread finished: no race with the sweep)
    (root / f"gen-{gen}.tmp" / "rank-0.bin").write_bytes(b"partial")
    assert gen == 2 and _restore(monkeypatch, root)[0] is not None
    assert _listing(root) == ["gen-1"]
    _write_image(monkeypatch, root)                        # a completed persist publishes gen-2: gen-1 goes
    assert _listing(root) == ["gen-2"]
    assert _restore(monkeypatch, root)[0] is not None


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("name", ["rank-0.bin", "rank-0.json", "meta.json", "ids.bin"])
def test_corruption_rejects_the_image(monkeypatch, tmp_path, name, legacy):
    from providerone.cuda import kv_persist

    monkeypatch.setattr(kv_persist, "PIECE", 2 * MIB)          # several pieces per run, each with its digest
    root = tmp_path / "kv"
    _write_image(monkeypatch, root)
    if legacy:
        if name == "ids.bin":
            return
        _as_format_1(root / "gen-1")
    path = root / "gen-1" / name
    data = bytearray(path.read_bytes())
    for at in (len(data) // 2, len(data) - 1):                 # a middle piece and the last one
        data[at] ^= 0x40
        path.write_bytes(bytes(data))
        meta, state = _restore(monkeypatch, root)
        assert meta is None and state.slab.chunks == [] and not state.host_layout and not _listing(root)
        _write_image(monkeypatch, root)
        if legacy:
            _as_format_1(root / "gen-1")
        data = bytearray(path.read_bytes())


def test_a_format_1_image_restores_the_same_table_and_bytes(monkeypatch, tmp_path):
    """The image deployed before PIECE digests and ids.bin (format 1) is read and verified as written."""
    root = tmp_path / "kv"
    _write_image(monkeypatch, root)
    want, state = _restore(monkeypatch, root)
    _as_format_1(root / "gen-1")
    assert not (root / "gen-1" / "ids.bin").exists()
    meta, legacy = _restore(monkeypatch, root)
    as_lists = lambda table: json.loads(json.dumps(table, default=list))     # format 1: ids inline (lists)
    assert as_lists(meta) == as_lists(want)
    assert legacy.host_layout == state.host_layout and legacy.host_extents == state.host_extents
    assert [t.numel() for _, t in legacy.slab.chunks] == [t.numel() for _, t in state.slab.chunks]
    assert all(torch.equal(a, b) for (_, a), (_, b) in zip(legacy.slab.chunks, state.slab.chunks))


def test_restore_reads_pinned_chunks_while_pinning_the_next(monkeypatch, tmp_path):
    """The next arena chunk pins while the workers read the chunks already pinned (in the image's chunk order, every
    rank alike), not after the whole image is pinned."""
    import threading

    from providerone.cuda import kv_persist

    monkeypatch.setattr(kv_persist, "PIECE", 2 * MIB)
    root = tmp_path / "kv"
    _write_image(monkeypatch, root)
    chunks = json.loads((root / "gen-1" / "rank-0.json").read_text())["chunks"]
    assert len(chunks) >= 2
    read, pinned = threading.Event(), []
    real = kv_persist._pread
    monkeypatch.setattr(kv_persist, "_pread", lambda fd, view, at: (real(fd, view, at), read.set()))

    def allocate(nbytes):
        if pinned:                                   # a later chunk: a read of an earlier one lands meanwhile
            assert read.wait(10)
        pinned.append(nbytes)
        return _zeros(nbytes)

    meta, _ = _restore(monkeypatch, root, allocate=allocate)
    assert meta is not None and pinned == chunks


@pytest.mark.parametrize("refusal", [RuntimeError, MemoryError])
def test_a_pin_refused_mid_restore_discards_once_no_read_is_in_flight(monkeypatch, tmp_path, refusal):
    import threading
    import time

    from providerone.cuda import kv_persist

    monkeypatch.setattr(kv_persist, "PIECE", 2 * MIB)
    root = tmp_path / "kv"
    _write_image(monkeypatch, root)
    active, lock, pinned = [0], threading.Lock(), []
    real = kv_persist._pread

    def slow(fd, view, at):
        with lock:
            active[0] += 1
        time.sleep(0.05)
        real(fd, view, at)
        with lock:
            active[0] -= 1

    def allocate(nbytes):
        if pinned:
            raise refusal("pin refused")
        pinned.append(nbytes)
        return _zeros(nbytes)

    monkeypatch.setattr(kv_persist, "_pread", slow)
    meta, state = _restore(monkeypatch, root, allocate=allocate)
    assert meta is None and active == [0] and state.slab.chunks == [] and not _listing(root)


def test_a_failed_piece_write_publishes_nothing(monkeypatch, tmp_path):
    from providerone.cuda import kv_persist

    monkeypatch.setattr(kv_persist, "PIECE", 2 * MIB)
    writes, real = [], kv_persist._pwrite

    def failing(fd, view, at):
        writes.append(at)
        if len(writes) == 2:
            raise OSError(28, "No space left on device")
        real(fd, view, at)

    monkeypatch.setattr(kv_persist, "_pwrite", failing)
    root = tmp_path / "kv"
    rig = _Rig(monkeypatch, persist=_persist(root))
    rig.spill(rig.chain(640, 1))
    assert not rig.owner.persist_prefixes(rig.rank.persist)
    assert len(writes) >= 2 and not _listing(root)


def test_a_filesystem_without_direct_io_keeps_buffered_io_and_the_image(monkeypatch, tmp_path):
    """O_DIRECT is refused (EINVAL) by some filesystems: the payload then moves through the page cache, same bytes.
    Any other fcntl failure is raised."""
    import errno
    import fcntl

    from providerone.cuda import kv_persist

    real, refused = fcntl.fcntl, []

    def no_direct(fd, cmd, arg=0):
        if cmd == fcntl.F_SETFL and arg & os.O_DIRECT:
            refused.append(fd)
            raise OSError(errno.EINVAL, "Invalid argument")
        return real(fd, cmd, arg)

    monkeypatch.setattr(kv_persist.fcntl, "fcntl", no_direct)
    root = tmp_path / "kv"
    rig, _ = _write_image(monkeypatch, root)
    meta, state = _restore(monkeypatch, root)
    assert meta is not None and len(refused) == 2                     # the write and the read
    for entry in rig.tier.entries:
        lo, hi = entry["start"] * 2 * MIB, (entry["start"] + entry["blocks"]) * 2 * MIB
        assert torch.equal(state.slab[lo:hi], rig.arena[lo:hi])
    def broken(fd, cmd, arg=0):
        raise OSError(errno.EBADF, "Bad file descriptor")

    monkeypatch.setattr(kv_persist.fcntl, "fcntl", broken)
    with pytest.raises(OSError):
        kv_persist._direct(0)


def test_the_image_directory_is_marked_no_copy_on_write_where_supported(monkeypatch, tmp_path):
    import fcntl
    import struct

    from providerone.cuda import kv_persist

    root = tmp_path / "kv"
    _write_image(monkeypatch, root)
    fd = os.open(root / "gen-1", os.O_RDONLY)
    try:
        flags = struct.unpack("i", fcntl.ioctl(fd, kv_persist._FS_IOC_GETFLAGS, struct.pack("i", 0)))[0]
    except OSError:
        pytest.skip("this filesystem has no inode flags")
    finally:
        os.close(fd)
    probe = tmp_path / "probe"
    probe.mkdir()
    kv_persist._nocow(probe)
    fd = os.open(probe, os.O_RDONLY)
    try:
        supported = struct.unpack("i", fcntl.ioctl(fd, kv_persist._FS_IOC_GETFLAGS, struct.pack("i", 0)))[0]
    finally:
        os.close(fd)
    assert bool(flags & kv_persist._FS_NOCOW_FL) == bool(supported & kv_persist._FS_NOCOW_FL)


def test_a_failed_table_write_publishes_nothing(monkeypatch, tmp_path):
    """Rank 0's table is packed and written on a thread beside the payload writes; its failure fails the publish."""
    from providerone.cuda import kv_persist

    def broken(meta):
        raise ValueError("a host prefix token id does not fit the persisted KV image's int32 ids")

    monkeypatch.setattr(kv_persist, "_pack", broken)
    root = tmp_path / "kv"
    rig = _Rig(monkeypatch, persist=_persist(root))
    rig.spill(rig.chain(640, 1))
    with pytest.raises(ValueError, match="int32"):
        rig.owner.persist_prefixes(rig.rank.persist)
    assert not _listing(root) and rig.rank.persist._table is None
    rig.votes = [[[0]] * 7]                                    # another rank fails: abandon waits for the thread
    monkeypatch.setattr(kv_persist, "_pack", lambda meta: ({}, b""))
    assert not rig.owner.persist_prefixes(rig.rank.persist)
    assert not _listing(root) and rig.rank.persist._table is None


def test_rank_0_decodes_its_table_beside_the_reads_and_a_failure_is_voted(monkeypatch, tmp_path):
    from providerone.cuda import kv_persist

    root = tmp_path / "kv"
    _write_image(monkeypatch, root)
    order, real_pread, real_unpack = [], kv_persist._pread, kv_persist._unpack
    monkeypatch.setattr(kv_persist, "_pread", lambda fd, view, at: (order.append("read"), real_pread(fd, view, at)))
    monkeypatch.setattr(kv_persist, "_unpack", lambda meta, ids: (order.append("decode"), real_unpack(meta, ids))[1])
    meta, _ = _restore(monkeypatch, root)
    assert meta is not None and order.count("decode") == 1 and "read" in order[:order.index("decode") + 1]

    def broken(meta, ids):
        raise ValueError("a persisted KV token id reference lies outside ids.bin")

    monkeypatch.setattr(kv_persist, "_unpack", broken)
    meta, state = _restore(monkeypatch, root)
    assert meta is None and state.slab.chunks == [] and not _listing(root)


def test_token_ids_are_packed_once_per_entry_and_must_fit_int32():
    from providerone.cuda import kv_persist

    long, other = list(range(100, 160)), [7, 8, 9]
    meta = {"next_id": 3, "extents": [{"xid": 1, "ids": [5, 6]}],
            "entries": [{"hid": 2, "points": [[long[:10], {"pos": 10}], [long, {"pos": 60}], [other, {"pos": 3}],
                                               [[], {"pos": 0}]]}]}
    packed, ids = kv_persist._pack(meta)
    assert len(ids) == 4 * (2 + 60 + 3)                                # the prefix points share the longest's ids
    assert ids[:8] == bytes([5, 0, 0, 0, 6, 0, 0, 0])                  # little-endian int32
    assert packed["entries"][0]["points"][0][0] == [packed["entries"][0]["points"][1][0][0], 10]
    back = kv_persist._unpack(json.loads(json.dumps(packed)), ids)
    points = [ids for ids, _m in back["entries"][0]["points"]]
    assert all(type(p) is array and p.typecode == "i" for p in [back["extents"][0]["ids"], *points])   # compact
    assert json.loads(json.dumps(back, default=list)) == meta
    assert len({id(p) for p in points}) == len(points)                # distinct sequences (the prefix index keys by id)
    for bad in ((1 << 31), -(1 << 31) - 1):
        with pytest.raises(ValueError, match="int32"):
            kv_persist._pack(dict(meta, extents=[{"xid": 1, "ids": [bad]}]))
    with pytest.raises(ValueError, match="outside"):
        kv_persist._unpack(packed, ids[:-4])
    with pytest.raises(ValueError, match="outside"):
        kv_persist._unpack(dict(packed, extents=[{"xid": 1, "ids": [True, 1]}]), ids)


def test_another_rank_refusing_discards_on_every_rank(monkeypatch, tmp_path):
    from providerone.families.deepseek_v4.cuda import prefix

    root = tmp_path / "kv"
    _write_image(monkeypatch, root)
    state = prefix.SlotState(_target(pages=200, rotorquant=True), prefix.HostArena(32 * MIB, allocate=_zeros))
    answers = iter([[[1, 1], [1, 1]], [[1, 1], [1, 0]]])      # rank 1 agrees on the image, then fails to load it
    meta = _restore_into(_persist(root), state, lambda v: next(answers))
    assert meta is None and state.slab.chunks == [] and not state.host_layout


def test_a_rank_write_failure_publishes_nothing(monkeypatch, tmp_path):
    root = tmp_path / "kv"
    rig = _Rig(monkeypatch, persist=_persist(root))
    rig.spill(rig.chain(640, 1))
    rig.votes = [[[0]] * 7]                                    # another rank's write failed
    assert not rig.owner.persist_prefixes(rig.rank.persist)
    assert not _listing(root)


def test_the_size_bound_keeps_whole_recent_chains_first(monkeypatch, tmp_path):
    rig = _Rig(monkeypatch)
    now = _clocked(rig)
    for i in range(3):
        now[0] += 10
        rig.spill(_remembered(rig, rig.chain(640, i, base=1000 * i)))
    per = rig.tier.entries[0]["blocks"] + rig.tier.entries[0]["extent"]["blocks"]
    meta, runs, keep = rig.tier.export(per * 2 * MIB)
    assert len(meta["entries"]) == 1 and meta["entries"][0]["hid"] == rig.tier.entries[-1]["hid"]
    assert sum(b for _, b in runs) == per and len(keep) == 2


def test_the_directory_must_be_private_and_owned(tmp_path):
    from providerone.cuda.kv_persist import open_root

    loose = tmp_path / "loose"
    loose.mkdir(mode=0o755)
    os.chmod(loose, 0o755)
    with pytest.raises(ValueError, match="mode 0700"):
        open_root(loose)
    target = tmp_path / "file"
    target.write_text("x")
    with pytest.raises(ValueError, match="not a directory"):
        open_root(target)
    assert stat.S_IMODE(os.stat(open_root(tmp_path / "new")).st_mode) == 0o700


def test_manifest_is_written_last_and_names_identity(monkeypatch, tmp_path):
    root = tmp_path / "kv"
    _write_image(monkeypatch, root)
    manifest = json.loads((root / "gen-1" / "MANIFEST").read_text())
    assert manifest["identity"]["checkpoint"] == "abc" and manifest["identity"]["format"] == 2
    assert set(manifest["files"]) == {"meta.json", "ids.bin", "rank-0.json"}


def test_the_options_are_deepseek_tp8_only(tmp_path):
    import argparse
    from types import SimpleNamespace

    from providerone import serve_options

    ds41 = SimpleNamespace(model_type="deepseek_v41", package=SimpleNamespace(CUDA_TP8=True, KV_PERSIST_TP8=True))
    serve_options.check(argparse.Namespace(tp=8, master="127.0.0.1", kv_persist_dir=tmp_path,
                                           kv_persist_max_bytes=1 << 30), ds41)
    for args, family in ((argparse.Namespace(tp=1, kv_persist_dir=tmp_path), ds41),
                         (argparse.Namespace(tp=8, kv_persist_dir=tmp_path, prefix_host_bytes=0), ds41),
                         (argparse.Namespace(tp=8, kv_persist_max_bytes=1 << 30), ds41),
                         (argparse.Namespace(tp=8, kv_persist_dir=tmp_path, kv_persist_max_bytes=0), ds41)):
        with pytest.raises(ValueError, match="--kv-persist"):
            serve_options.check(args, family)


def test_engine_identity_carries_the_kv_writer_format(monkeypatch):
    """The persisted identity names the KV writer format (target.KV_FORMAT, bumped when the stored representation
    changes), not the source revision: a format bump rejects old images (the mismatch test above covers the key)."""
    from types import SimpleNamespace

    import torch

    from providerone.families.deepseek_v4.cuda import target as target_module
    from providerone.families.deepseek_v4.cuda.engine import DS41Engine

    layout = SimpleNamespace(page_bytes=1, block_size=64, compressed_row_bytes=288, regions={2: (2, 0, 0, 0)})
    engine = SimpleNamespace(
        target=SimpleNamespace(pool=SimpleNamespace(layout=layout), c2={2: None},
                               hash_state=SimpleNamespace(history=torch.zeros(1, 4), max_context=8)),
        _kv_checkpoint="abc", model_kv_dtype="q4", world=8, expert_tensor_parallel_size=4,
        context=8, prefix=SimpleNamespace(raw=9, snap_bytes=64), geometry=SimpleNamespace(engram_layers=[1]),
        _kv_dspark=False)
    first = DS41Engine._kv_identity(engine)
    assert "placement" not in first                     # prefixes survive expert placement changes
    assert first["kv_format"] == target_module.KV_FORMAT
    monkeypatch.setattr(target_module, "KV_FORMAT", target_module.KV_FORMAT + 1)
    assert DS41Engine._kv_identity(engine) != first


def test_hpersist_does_not_restamp_the_identity_and_legacy_placement_images_restore(monkeypatch, tmp_path):
    """The identity no longer names the expert placement: OP_HPERSIST runs without refreshing it, and an image
    written before this change (its identity carries a ``placement`` digest) still restores."""
    import json

    from providerone.families.deepseek_v4.cuda.engine import DS41Engine
    from providerone.families.deepseek_v4.cuda.prefix import OP_HPERSIST

    calls = []
    engine = object.__new__(DS41Engine)
    engine._draft_verify = None
    engine.prefix = type("S", (), {"run": lambda self, *args: calls.append("run") or True})()
    assert engine._run(OP_HPERSIST, 1, 0, 0, 0, [0])
    assert calls == ["run"]

    root = tmp_path / "kv"
    _write_image(monkeypatch, root, identity=dict(IDENTITY, placement="old-layout"))
    meta, _ = _restore(monkeypatch, root)
    assert meta is not None and len(meta["entries"]) == 3
    gen = root / "gen-1"
    manifest = json.loads((gen / "MANIFEST").read_text())
    assert manifest["identity"]["placement"] == "old-layout"


def test_metrics_export_the_host_tier_pinned_bytes(monkeypatch):
    from providerone.server import metrics, stats

    real = stats.snapshot

    def snapshot(*args, **kwargs):
        snap = real(*args, **kwargs)
        snap["prefix_cache"] = {"entries": 0, "capacity": 0, "tokens": 0, "host": {"capacity_bytes_per_rank": 8, "used_bytes_per_rank": 4, "entries": 1,
                                         "spills": 2, "restores": 3, "evictions": 4, "pinned_bytes_per_rank": 6}}
        return snap

    monkeypatch.setattr(stats, "snapshot", snapshot)
    from types import SimpleNamespace
    app = SimpleNamespace()
    text = metrics.render(app)
    assert "prefix_host_pinned_bytes 6" in text and "prefix_host_grow" not in text


def test_arena_chunks_pinned_in_inference_mode_accept_later_copies():
    import torch

    from providerone.cuda.host_arena import pin

    with torch.inference_mode():
        chunk = pin(4096) if torch.cuda.is_available() else None
    if chunk is None:          # CPU runner: the same rule without pinning
        with torch.inference_mode(), torch.inference_mode(False):
            chunk = torch.empty(4096, dtype=torch.uint8)
    assert not chunk.is_inference()
    chunk[:16].copy_(torch.arange(16, dtype=torch.uint8))


def _clocked(rig, start=1000.0):
    """The owner's index clock, advanced by hand (``now[0]``)."""
    now = [start]
    rig.owner.prefix_index.clock = lambda: now[0]
    return now


def _remembered(rig, slot):
    """Key ``slot``'s kept points in the owner's index, as ``prefixes.remember`` does for every kept point."""
    for ids, st, _snap, _tail in rig.owner.kept:
        if st is slot:
            rig.owner.prefix_index.kept(ids)
    return slot


def _cost(entry):
    return entry["blocks"] + (entry["extent"]["blocks"] if entry["extent"] is not None else 0)


def test_the_size_bound_keeps_the_most_recently_used_conversations(monkeypatch):
    """Both chains are still in VRAM at shutdown: the one started first but used last is kept, whatever their order in
    ``kept`` and although the shutdown spill copies both at the same time."""
    rig = _Rig(monkeypatch)
    now = _clocked(rig)
    first = rig.chain(640, 1, base=1000)
    rig.chain(640, 2, base=9000)
    for ids, _slot, _snap, _tail in rig.owner.kept:
        now[0] += 10
        rig.owner.prefix_index.kept(ids)
    now[0] += 100
    rig.owner.prefix_index.kept(max((k[0] for k in rig.owner.kept if k[1] is first), key=len))     # used again
    now[0] += 5
    from providerone.families.qwen4_exp.cuda import prefixes
    prefixes._spill(rig.owner, list(rig.owner.kept))
    per = max(_cost(e) for e in rig.tier.entries)
    meta, runs, _keep = rig.tier.export(per * 2 * MIB)
    assert len(meta["entries"]) == 1 and meta["entries"][0]["points"][0][0][0] == 1000
    assert sum(b for _, b in runs) <= per


def test_a_shared_preamble_used_by_others_does_not_make_a_conversation_recent(monkeypatch):
    rig = _Rig(monkeypatch)
    now = _clocked(rig)
    for base in (1000, 9000):
        rig.spill(_remembered(rig, rig.chain(640, base, base=base)))
        now[0] += 10
    old = next(e for e in rig.tier.entries if e["points"][0][0][0] == 1000)
    rig.owner.prefix_index.kept(min((ids for ids, _m in old["points"]), key=len))
    per = max(_cost(e) for e in rig.tier.entries)
    assert rig.tier.export(per * 2 * MIB)[0]["entries"][0]["points"][0][0][0] == 9000


def test_recency_outranks_value_on_deepseek_and_value_rules_on_gemma(monkeypatch):
    """An older conversation worth more (longer, reused) against a newer, shorter one, under a bound for one: DeepSeek
    keeps the newer one; the base tier's order (Gemma 4) keeps the more valuable one."""
    from providerone.families.deepseek_v4.cuda import prefix
    from providerone.families.gemma4.sm70 import prefix_host

    assert prefix.HostTier.export_recent_first and not prefix_host.HostTier.export_recent_first
    rig = _Rig(monkeypatch)
    now = _clocked(rig)
    rig.spill(_remembered(rig, rig.chain(1200, 1, base=1000)))
    old = rig.tier.entries[-1]
    longest = max((ids for ids, _m in old["points"]), key=len)
    for _ in range(3):
        now[0] += 1
        rig.owner.prefix_index.hit(longest)
    now[0] += 60
    rig.spill(_remembered(rig, rig.chain(320, 2, base=90000)))
    new = rig.tier.entries[-1]
    assert rig.tier._value(old) > rig.tier._value(new) and rig.tier._last_use(new) > rig.tier._last_use(old)
    bound = max(_cost(old), _cost(new)) * 2 * MIB
    assert [e["hid"] for e in rig.tier.export(bound)[0]["entries"]] == [new["hid"]]
    monkeypatch.setattr(rig.tier, "export_recent_first", False)
    assert [e["hid"] for e in rig.tier.export(bound)[0]["entries"]] == [old["hid"]]


def test_last_use_survives_a_restart_and_images_without_it_order_by_value(monkeypatch, tmp_path):
    from providerone.families.gemma4.sm70 import prefix_host

    root = tmp_path / "kv"
    _rig, _wants = _write_image(monkeypatch, root)
    meta, state = _restore(monkeypatch, root)
    wall = prefix_host.time.time()
    for age, entry in zip((50.0, 9000.0, 400.0), meta["entries"]):
        entry["last_use_ms"] = round(1000 * (wall - age))
    want = [e["hid"] for e in sorted(meta["entries"], key=lambda e: -e["last_use_ms"])]
    again = _Rig(monkeypatch, restored=meta, arena=state.slab, target=state.target,
                 tables=(state.host_layout, state.host_extents))
    out = again.tier.export(1 << 40)[0]["entries"]
    assert [e["hid"] for e in out] == want
    assert abs(next(e for e in out if e["hid"] == want[-1])["last_use_ms"] / 1000 - (wall - 9000)) < 5
    oldest = next(e for e in again.tier.entries if e["hid"] == want[-1])            # used after the restart
    clock = again.owner.prefix_index.clock
    again.owner.prefix_index.clock = lambda: clock() + 60
    again.owner.prefix_index.kept(max((ids for ids, _m in oldest["points"]), key=len))
    assert again.tier.export(1 << 40)[0]["entries"][0]["hid"] == want[-1]

    # an image of an earlier build: no last uses, so its entries tie at the restore and order by value (not by the
    # order the restore kept them in, which would put the least valuable first)
    meta, state = _restore(monkeypatch, root)
    for entry in meta["entries"]:
        entry.pop("last_use_ms", None)
    legacy = _Rig(monkeypatch, restored=meta, arena=state.slab, target=state.target,
                  tables=(state.host_layout, state.host_extents))
    out = legacy.tier.export(1 << 40)[0]["entries"]
    assert len(out) == 3 and [e["hid"] for e in out] == [
        e["hid"] for e in sorted(legacy.tier.entries, key=legacy.tier._value, reverse=True)]


@pytest.mark.parametrize("bad", [-1, 1.5, "1", None, True])
def test_a_malformed_last_use_discards_the_image_before_the_vote(monkeypatch, tmp_path, bad):
    from providerone.families.deepseek_v4.cuda import prefix
    from providerone.families.gemma4.sm70 import prefix_host

    root = tmp_path / "kv"
    _write_image(monkeypatch, root)
    meta, _state = _restore(monkeypatch, root)
    meta["entries"][0]["last_use_ms"] = bad
    with pytest.raises(ValueError, match="malformed"):
        prefix.SlotState.decode_tables({"layout": {}, "extents": {}}, meta)
    with pytest.raises(ValueError, match="malformed"):
        prefix_host.check_last_use(meta)
    del meta["entries"][0]["last_use_ms"]
    prefix_host.check_last_use(meta)                                                  # absent: an earlier build's


def test_a_stale_entry_never_outranks_a_live_one_however_recent(monkeypatch):
    rig = _Rig(monkeypatch)
    now = _clocked(rig)
    rig.spill(_remembered(rig, rig.chain(640, 1, base=1000)))
    live = rig.tier.entries[-1]
    now[0] += 100
    rig.spill(_remembered(rig, rig.chain(640, 2, base=9000)))
    stale = rig.tier.entries[-1]
    stale["stale"] = True                                   # a copy a restore found unusable (``_value`` 0)
    assert rig.tier._last_use(stale) > rig.tier._last_use(live)
    bound = max(_cost(live), _cost(stale)) * 2 * MIB
    assert [e["hid"] for e in rig.tier.export(bound)[0]["entries"]] == [live["hid"]]
