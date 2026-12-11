"""Flash Next SM70 shutdown KV image (``--kv-persist-dir``, cuda.kv_persist) on CPU: two tensor-parallel ranks (one
thread each, a barrier for their collectives) of the real engine's persistence methods
(``FlashNextEngine._open_persist``/``_kv_identity``/``persist_rank_image``/``before_close``) over the real
``HostPrefixTier`` and ``prefixes`` spills, with State stand-ins whose pages and indexer pools are owned rank by rank:
persist and restore round trip (the replicated table on every rank, each rank's rows, pools, MTP rows, recurrent
snapshots, compact tails, prompt ends and values byte-exact), identity changes rejected and the image removed,
corrupted and malformed files rejected, a writer killed mid-write publishing nothing, and the directory lock."""

import hashlib
import json
import math
import multiprocessing
import os
import signal
import stat
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tensorfold.families.qwen4_exp.cuda import prefix_host, prefixes  # noqa: E402
from tensorfold.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES, HostPrefixTier, _Region  # noqa: E402
from tensorfold.families.qwen4_exp.cuda.prefix_index import PrefixIndex  # noqa: E402

PAGE, ROWS, SLOTS, LAYERS = 4, 32, 4, 2
SLAB = 16 * BLOCK_BYTES
KV_IDENTITY = ("kv-pair-v1-q4", "stored-basis-native64-v1", ("logical-context-v1", ROWS),
               ("unique-history-v1", 2, 2, LAYERS, PAGE))


class Placement:
    """Pages of a (slot, layer) alternate between the two ranks; each layer's indexer pool has one owner."""
    page_tokens, group_size, degree, target_layers = PAGE, 2, 1, LAYERS

    def __init__(self, world):
        self.world = world

    def owner(self, slot, layer, page):
        return (slot + layer + page) % self.world

    def indexer_owner(self, slot, layer, *, include_mtp=True):
        return (slot + layer) % self.world

    def local_rows(self, slot, layer, rows, rank):
        return sum(PAGE for page in range(-(-rows // PAGE)) if self.owner(slot, layer, page) == rank)


def _cache(placement, rank, slot, layer, g, key_dtype=torch.float16):
    owners = [placement.owner(slot, layer, page) for page in range(ROWS // PAGE)]
    offsets, owned = [], 0
    for owner in owners:
        offsets.append(owned if owner == rank else -1)
        owned += PAGE if owner == rank else 0
    return NS(k=torch.randint(0, 255, (owned, 1, 8), dtype=torch.uint8, generator=g),
              v=torch.randint(0, 255, (owned, 1, 8), dtype=torch.uint8, generator=g),
              ks=torch.randn((owned, 1, 2), generator=g).to(key_dtype),
              vs=torch.randn((owned, 1, 2), generator=g).half(),
              key_format=NS(quantized=True), value_format=NS(quantized=True), offsets=tuple(offsets), owners=owners)


def _state(world, rank, slot, seed, *, zero=False, kv_identity=KV_IDENTITY, key_dtype=torch.float16):
    """A slot's State surface the host tier copies: two target layers and the MTP layer (KV with scales, pooled
    indexer rows), its recurrent snapshot tensors' shapes. ``zero``: an empty restore target."""
    g = torch.Generator().manual_seed(1000 * seed + 10 * slot + rank)
    placement = Placement(world)
    st = NS(kc=[_cache(placement, rank, slot, layer, g, key_dtype) for layer in range(LAYERS)],
            pooled=[torch.randn((ROWS // 4, 3), generator=g) for _ in range(LAYERS)],
            mtp_kc=_cache(placement, rank, slot, LAYERS, g, key_dtype),
            mtp_pooled=torch.randn((ROWS // 4, 3), generator=g),
            history_placement=placement, history_rank=rank, history_slot=slot, ratio=4, kv_identity=kv_identity,
            limit=ROWS, capacity=ROWS, history_native_readers=(), slot_generation=0,
            rec=[torch.zeros(3, 5)], conv=torch.zeros(2, 4, dtype=torch.float16), ple_tail=torch.zeros(6))
    if zero:
        for t in [*(t for c in (*st.kc, st.mtp_kc) for t in (c.k, c.v, c.ks, c.vs)), *st.pooled, st.mtp_pooled]:
            t.zero_()

    def begin():
        st.slot_generation += 1
    st.begin_sequence_generation = begin
    return st


def _snapshot(world, rank, pos, seed, *, principal=None, end=False, kv_identity=KV_IDENTITY):
    """A kept point's State snapshot: recurrent and conv state, PLE tail and n-gram history (NumPy), KV identity and
    status, compact-indexer tails on their owner rank only; with ``end``, the prompt end one row later."""
    g = torch.Generator().manual_seed(7000 * seed + pos * 3 + rank)
    snap = {"pos": pos, "rec": torch.randn((3, 5), generator=g), "conv": torch.randn((2, 4), generator=g).half(),
            "ple_tail": torch.randn(6, generator=g), "ple_history": np.array([7, 8, pos], dtype=np.int64),
            "mtp_len": pos, "kv_identity": kv_identity, "kv_status": (0, -2),
            "compact_indexer": {"schema": "tensorfold.compact-indexer-v1", "lengths": (pos, pos),
                                "tails": tuple({"origin": 0, "length": pos, "pooled_valid": pos // 4,
                                                "raw": torch.randn((4, 2), generator=g).half(),
                                                "coordinates": torch.arange(12).view(4, 3)}
                                               if layer % world == rank else None for layer in range(LAYERS))}}
    if principal is not None:
        snap["prefix_principal"] = principal
    if end:
        snap["prompt_end"] = {"token": 5, "state": _snapshot(world, rank, pos + 1, seed + 1, kv_identity=kv_identity),
                              "tail": torch.randn(4, generator=g), "last": torch.randn(4, generator=g),
                              "head": torch.randn(16, generator=g)}
    return snap


def _model_files(root):
    """A GGUF-less model directory and an MTP companion (made once): their files name the checkpoints."""
    model, mtp = root / "model", root / "mtp"
    with _FILES:                                          # the rank threads share one directory
        for path in (model, mtp):
            if not path.exists():
                path.mkdir(parents=True)
                (path / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
                (path / "model.safetensors").write_bytes(b"weights")
    return model, mtp


_FILES = threading.Lock()


class Cohort:
    """``world`` ranks, one thread each; ``gather`` is their all-gather (a barrier, as the ranks' collective)."""

    def __init__(self, world):
        self.world, self.rows = world, [None] * world
        self.barrier = threading.Barrier(world, timeout=60)

    def gather(self, rank):
        def every(values):
            self.rows[rank] = list(values)
            self.barrier.wait()
            out = [list(row) for row in self.rows]
            self.barrier.wait()
            return out
        return every

    def run(self, work):
        """``work(rank)`` on every rank at once; their results (the first failure raised)."""
        results, errors = [None] * self.world, [None] * self.world

        def one(rank):
            try:
                results[rank] = work(rank)
            except BaseException as error:  # noqa: BLE001 - re-raised below
                errors[rank] = error
                self.barrier.abort()

        threads = [threading.Thread(target=one, args=(rank,)) for rank in range(self.world)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(120)
        failed = next((e for e in errors if e is not None and not isinstance(e, threading.BrokenBarrierError)), None)
        if failed is not None or any(errors):
            raise failed or next(e for e in errors if e is not None)
        return results


def _engine(tmp_path, cohort, rank, *, seed=0, persist=True, max_bytes=None, kv="kv-pair-v1-q4", prefill_rows=512,
            mtp=True, states=None, slab=SLAB, sm70_profile="reference", kv_identity=KV_IDENTITY):
    """One rank of the Flash Next engine's persistence surface over CPU tensors, its image directory opened and
    restored as at startup (after the warmup, before serving)."""
    from tensorfold.families.qwen4_exp.cuda.engine import FlashNextEngine

    model, mtp_dir = _model_files(tmp_path)
    gather = cohort.gather(rank)
    tier = HostPrefixTier(slab, device="cpu", pin=False)
    tier._agree = lambda local: max(row[0] for row in gather([local]))      # the rank-agreed point sizes
    states = states or [_state(cohort.world, rank, slot, seed, zero=True, kv_identity=kv_identity)
                        for slot in range(SLOTS)]
    multi = NS(states=tuple(states), host_tier=tier, kept=[], prefix_index=PrefixIndex(), streams={}, filling=[])
    e = object.__new__(FlashNextEngine)
    e.rank, e.tp, e.model_dir, e.mtp_model_dir = rank, cohort.world, model, mtp_dir if mtp else None
    e.kv_pair, e.prefill_rows, e.multi, e._abort_comm = NS(identity=kv), prefill_rows, multi, False
    e.w, e.sm70_profile, e._owner_preparation = NS(cfg=NS(execution_dtype="float16"), edit=None), sm70_profile, None
    e._sm70_weight_manifest_identity = None             # a GGUF source (an SM70 NVFP4 source: its manifest's digest)
    e.tp_decoder = NS(failure=None, persist_kv=lambda: e.persist_rank_image())
    e._kv_persist = e._open_persist(tmp_path / "kv", max_bytes, gather) if persist else None
    return e


def _conversations(e, world, rank, base=0):
    """Rank ``rank``'s share of three conversations: A's first turn already in the host tier (points 8 and 16, a
    principal, an MTP tail), A's second turn (28, prompt end) and B (20) still kept in VRAM. Returns the source
    States and every point's original snapshot and tail by its ids' first and length."""
    multi = e.multi
    identity = multi.states[0].kv_identity               # the slots' (``_engine``'s kv_identity)
    a, b = _state(world, rank, 0, 1, kv_identity=identity), _state(world, rank, 1, 2, kv_identity=identity)
    points = {}

    def keep(st, n, start, principal=None, end=False, tail=None):
        ids = list(range(base + start, base + start + n))
        snap = _snapshot(world, rank, n, start, principal=principal, end=end, kv_identity=identity)
        points[(ids[0], n)] = (snap, tail)
        return ids, st, snap, tail

    first = [keep(a, 8, 100, "alice"), keep(a, 16, 100, "alice", tail=torch.arange(6.0) + rank)]
    prefixes._spill(multi, first)                    # evicted earlier: A's first turn is in the host tier
    multi.kept = [keep(a, 28, 100, "alice", end=True), keep(b, 20, 500)]
    return {0: a, 1: b}, points


def _image(tmp_path, world=2, base=0, **options):
    """Two ranks persist the three conversations (rank 0 through ``before_close`` and its scheduler operation, the
    other rank through the same operation as a peer). Returns each rank's engine, sources and points."""
    cohort = Cohort(world)

    def work(rank):
        e = _engine(tmp_path, cohort, rank, **options)
        sources, points = _conversations(e, world, rank, base)
        assert (e.before_close() if rank == 0 else e.persist_rank_image()[0])
        return e, sources, points

    return cohort.run(work)


def _restore(tmp_path, world=2, **options):
    cohort = Cohort(world)
    return cohort.run(lambda rank: _engine(tmp_path, cohort, rank, **options))


def _listing(root):
    return sorted(p.name for p in root.iterdir() if p.name != ".lock")


def _same(a, b, path="", seen=None):
    """Structural equality of tier tables: regions by fields, tensors and arrays by bytes and type."""
    seen = set() if seen is None else seen
    if isinstance(a, _Region):
        assert isinstance(b, _Region) and (a.offset, a.nbytes, a.dtype, a.shape) == (b.offset, b.nbytes, b.dtype,
                                                                                      b.shape), path
    elif isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b), path
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b), path
    elif isinstance(a, dict):
        if id(a) in seen:
            return
        seen.add(id(a))
        assert isinstance(b, dict) and set(a) == set(b), (path, set(a) ^ set(b))
        for key in a:
            _same(a[key], b[key], f"{path}.{key}", seen)
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]", seen)
    else:
        assert type(a) is type(b) and a == b, (path, a, b)


def _owned(st, rows):
    """Every owned (k, v, ks, vs) page of the target layers and the MTP layer below ``rows``, and the pools."""
    out = []
    for cache in (*st.kc, st.mtp_kc):
        for page in range(-(-rows // PAGE)):
            offset = cache.offsets[page]
            if offset >= 0:
                n = min(PAGE, rows - page * PAGE)
                out.append(tuple(t[offset:offset + n].clone() for t in (cache.k, cache.v, cache.ks, cache.vs)))
    return out


# ------------------------------------------------------------------------------------------------- round trip
def test_round_trip_restores_every_rank_s_table_rows_snapshots_and_values_byte_exact(tmp_path, capsys):
    old = _image(tmp_path)
    root = tmp_path / "kv"
    assert _listing(root) == ["gen-1"] and stat.S_IMODE(os.stat(root).st_mode) == 0o700
    assert sorted(f.name for f in (root / "gen-1").iterdir()) == ["MANIFEST", "ids.bin", "meta.json", "rank-0.bin",
                                                                  "rank-0.json", "rank-1.bin", "rank-1.json"]
    assert all(stat.S_IMODE(os.stat(f).st_mode) == 0o600 for f in (root / "gen-1").iterdir())
    capsys.readouterr()
    new = _restore(tmp_path)
    out = capsys.readouterr().out
    assert "Flash Next SM70: restored 3 persisted host prefix entries" in out and "100, 101" not in out
    for rank, ((before, sources, points), after) in enumerate(zip(old, new)):
        live, restored = before.multi.host_tier, after.multi.host_tier
        assert len(restored.entries) == 3 and restored.extents == live.extents == 3
        _same(live.entries, restored.entries, f"rank{rank}")         # order, ids, extents, regions, values
        assert restored.clock == live.clock and sorted(restored.free) == sorted(live.free)
        for block in range(restored.blocks):
            if block not in restored.free:
                lo = block * BLOCK_BYTES
                assert torch.equal(restored.slab[lo:lo + BLOCK_BYTES], live.slab[lo:lo + BLOCK_BYTES])
        assert [entry["principal"] for entry in restored.entries] == ["alice", "alice", None]
        assert restored.entries[1]["extent"]["parent"] is restored.entries[0]["extent"]   # shared turn-1 rows
        for entry in restored.entries:                    # each point restores into an empty same-ownership slot
            for index, (ids, _snap, _tail) in enumerate(entry["points"]):
                source = next(st for st in sources.values() if st.history_slot == (0 if ids[0] == 100 else 1))
                target = after.multi.states[source.history_slot + 2]          # same owner class, other slot
                assert restored.restorable(entry, target)
                got_ids, snap, tail = restored.restore(entry, index, target)
                rows = entry["rows"]
                assert got_ids == ids and len(_owned(target, rows)) > 0
                assert all(all(torch.equal(x, y) for x, y in zip(p, q))
                           for p, q in zip(_owned(source, rows), _owned(target, rows), strict=True))
                for layer, pool in enumerate((*source.pooled, source.mtp_pooled)):
                    mine = (target.pooled + [target.mtp_pooled])[layer]
                    if Placement(2).indexer_owner(source.history_slot, layer) == rank:
                        assert torch.equal(mine[:rows // 4], pool[:rows // 4])
                want, want_tail = points[(ids[0], len(ids))]
                _same({k: v for k, v in want.items()}, snap, "snapshot")
                assert (tail is None) == (want_tail is None) and (tail is None or torch.equal(tail, want_tail))
                target.host_rows = None
    tier = new[0].multi.host_tier
    assert new[0].multi.prefix_index._keys                # keyed at startup (prime), not by the first lookup
    entry, index = tier.best(list(range(100, 140)), "alice", new[0].multi.prefix_index)
    assert len(entry["points"][index][0]) == 28 and tier.best(list(range(100, 140)), None, PrefixIndex()) is None


def test_the_restored_image_stays_until_a_newer_one_is_published(tmp_path):
    _image(tmp_path)
    for _ in range(2):                                    # a failed startup or a killed server restores it again
        assert len(_restore(tmp_path)[0].multi.host_tier.entries) == 3
    assert _listing(tmp_path / "kv") == ["gen-1"]
    _image(tmp_path)
    assert _listing(tmp_path / "kv") == ["gen-2"]


def test_a_single_rank_image_round_trips(tmp_path):
    (e, _sources, _points), = _image(tmp_path, world=1)
    restored, = _restore(tmp_path, world=1)
    _same(e.multi.host_tier.entries, restored.multi.host_tier.entries)


def _bound(activation, position="p" * 64):
    """A State kv_identity on the production unique TP8 path: every slot is bound to the (default) position profile
    and to this startup's coordinate activation (a fresh nonce per startup: ``FlashNextEngine._bind_coordinate_profile``,
    with or without --position-profile-manifest)."""
    return (*KV_IDENTITY[:3], ("position-profile-v1", position, 0), ("coordinate-profile-v1", activation),
            *KV_IDENTITY[3:])


def test_a_new_startup_s_coordinate_activation_restores_the_image(tmp_path):
    """Live L12: every slot's identity names its startup's coordinate activation, a nonce no stored byte depends on.
    The image stores none; a restart (a new nonce) restores every entry under its slots' own identity, the snapshots
    (and prompt ends) included, so ``State.restore``'s identity check passes."""
    old = _image(tmp_path, kv_identity=_bound("a" * 64))
    image = tmp_path / "kv" / "gen-1"
    assert all("a" * 64 not in (image / f"rank-{rank}.json").read_text() for rank in range(2))
    new = _restore(tmp_path, kv_identity=_bound("b" * 64))
    for (before, _sources, points), after in zip(old, new):
        restored = after.multi.host_tier
        assert len(restored.entries) == 3 and restored.extents == before.multi.host_tier.extents == 3
        for entry in restored.entries:
            assert entry["kv_identity"] == _bound("b" * 64)
            for index, (ids, _snap, _tail) in enumerate(entry["points"]):
                target = after.multi.states[2 if ids[0] == 100 else 3]
                assert restored.restorable(entry, target)
                _ids, snap, _tail = restored.restore(entry, index, target)
                assert snap["kv_identity"] == target.kv_identity == _bound("b" * 64)
                if "prompt_end" in snap:
                    assert snap["prompt_end"]["state"]["kv_identity"] == _bound("b" * 64)
                want = dict(points[(ids[0], len(ids))][0], kv_identity=_bound("b" * 64))
                if "prompt_end" in want:
                    end = want["prompt_end"]
                    want["prompt_end"] = dict(end, state=dict(end["state"], kv_identity=_bound("b" * 64)))
                _same(want, snap, "snapshot")                 # every other byte and value as written
                target.host_rows = None
            entry_extent = entry["extent"]
            while entry_extent is not None:
                assert entry_extent["kv_identity"] == _bound("b" * 64)
                entry_extent = entry_extent["parent"]


def test_another_position_profile_still_rejects_the_image(tmp_path, capsys):
    """Only the activation nonce is portable: a slot bound to another position profile matches no entry."""
    _image(tmp_path, kv_identity=_bound("a" * 64))
    capsys.readouterr()
    new = _restore(tmp_path, kv_identity=_bound("b" * 64, position="q" * 64))
    assert all(not e.multi.host_tier.entries for e in new) and _listing(tmp_path / "kv") == []
    assert "Flash Next SM70: persisted KV image discarded (ValueError" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------- rejections
@pytest.mark.parametrize("change", ["kv_pair", "prefill_rows", "model", "mtp", "no_mtp", "kv_identity", "geometry",
                                    "kv_format", "world", "numerics"])
def test_a_stale_identity_rejects_and_removes_the_image(tmp_path, monkeypatch, capsys, change):
    _image(tmp_path)
    options, world = {}, 2
    if change == "kv_pair":
        options["kv"] = "kv-pair-v1-q8"
    elif change == "prefill_rows":
        options["prefill_rows"] = 1024
    elif change in ("model", "mtp"):                     # a re-copied checkpoint file: another checkpoint
        path = tmp_path / change / "model.safetensors"
        path.write_bytes(path.read_bytes())
        os.utime(path, ns=(1, 1))
    elif change == "no_mtp":
        options["mtp"] = False
    elif change == "kv_format":
        monkeypatch.setattr(prefix_host, "KV_FORMAT", prefix_host.KV_FORMAT + 1)
    elif change == "world":
        world = 1
    elif change == "numerics":                           # another arithmetic selection: not bit-identical rows
        options["sm70_profile"] = "optimized"
    capsys.readouterr()
    cohort = Cohort(world)

    def work(rank):
        states = None
        if change == "kv_identity":                     # e.g. another logical context: no slot could take it
            states = [_state(world, rank, slot, 0, zero=True, kv_identity=KV_IDENTITY[:2]) for slot in range(SLOTS)]
        elif change == "geometry":                      # another stored row layout (here: the key scales' dtype)
            states = [_state(world, rank, slot, 0, zero=True, key_dtype=torch.float32) for slot in range(SLOTS)]
        return _engine(tmp_path, cohort, rank, states=states, **options)

    engines = cohort.run(work)
    assert all(not e.multi.host_tier.entries for e in engines) and _listing(tmp_path / "kv") == []
    assert "Flash Next SM70: persisted KV image discarded (ValueError" in capsys.readouterr().out


def _resign(where, name, data):
    """Replace ``name`` in the image and its checksum in the MANIFEST (a format defect, not corruption)."""
    (where / name).write_bytes(data)
    manifest = json.loads((where / "MANIFEST").read_text())
    manifest["files"][name] = hashlib.sha256(data).hexdigest()
    (where / "MANIFEST").write_text(json.dumps(manifest))


@pytest.mark.parametrize("name", ["rank-0.bin", "rank-1.bin", "rank-1.json", "meta.json", "ids.bin", "MANIFEST"])
def test_a_corrupted_byte_rejects_and_removes_the_image_on_every_rank(tmp_path, name):
    _image(tmp_path)
    path = tmp_path / "kv" / "gen-1" / name
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x40
    path.write_bytes(bytes(data))
    engines = _restore(tmp_path)
    assert all(not e.multi.host_tier.entries for e in engines) and _listing(tmp_path / "kv") == []


def _mutations():
    def entry(t):
        return t["layout"][next(iter(t["layout"]))]

    def extent(t):
        return t["extents"]["0"][1]

    def first_region(node):                       # the first slab region of a packed snapshot
        if node[0] == "t":
            return node[1]
        for child in (v for _k, v in node[1]) if node[0] == "d" else node[1] if node[0] in ("u", "l") else ():
            found = first_region(child)
            if found is not None:
                return found
        return None

    def region_offset(t):
        first_region(entry(t)["points"][0][0])[0] = 1 << 40

    def region_dtype(t):
        first_region(entry(t)["points"][0][0])[2] = "float64"

    def extent_shape(t):
        extent(t)["layers"][0][4][0][1][0][3][2] += 1

    def extent_pages(t):
        extent(t)["layers"][0][4][0][0][0][0] = 99

    def owners(t):
        extent(t)["layers"][0][3] = []

    def kv_identity(t):
        entry(t)["kv_identity"] = ["v", "another"]

    def diverged(t):                             # this rank allocated other blocks than rank 0's table says
        entry(t)["blocks"] = [b + 1 for b in entry(t)["blocks"]]

    def value_tag(t):
        entry(t)["points"][0][0][1].append(["pos", ["x", ["?", 1]]])

    def rows(meta):
        meta["entries"][0]["rows"] = 1 << 20

    def shared_block(meta):
        meta["entries"][1]["blocks"] = meta["entries"][0]["blocks"]

    def outside_block(meta):
        meta["entries"][0]["blocks"] = [SLAB // BLOCK_BYTES]

    def orphan_extent(meta):
        for e in meta["entries"]:
            if e["extent"] == 2:
                e["extent"] = None

    def parent(meta):
        meta["extents"][0]["parent"] = 1

    def lengths(t):                               # a snapshot past its entry's rows
        snap = entry(t)["points"][0][0]
        for pair in snap[1]:
            if pair[0] == "pos":
                pair[1] = ["x", ["v", ROWS + 1]]

    return [("rank-0.json", region_offset), ("rank-1.json", region_dtype), ("rank-0.json", extent_shape),
            ("rank-1.json", extent_pages), ("rank-0.json", owners), ("rank-1.json", kv_identity), ("rank-1.json", diverged),
            ("rank-0.json", value_tag), ("rank-0.json", lengths), ("meta.json", rows), ("meta.json", shared_block),
            ("meta.json", outside_block), ("meta.json", orphan_extent), ("meta.json", parent)]


@pytest.mark.parametrize("name,mutate", _mutations())
def test_a_malformed_table_is_rejected_before_adoption_on_every_rank(tmp_path, capsys, name, mutate):
    """Structural checks (``HostPrefixTier.decode``): a table this engine cannot adopt as written is voted down and
    discarded like a corrupt one, never adopted (no startup failure after the vote)."""
    _image(tmp_path)
    where = tmp_path / "kv" / "gen-1"
    value = json.loads((where / name).read_text())
    mutate(value)
    _resign(where, name, json.dumps(value).encode())
    capsys.readouterr()
    engines = _restore(tmp_path)
    assert all(not e.multi.host_tier.entries for e in engines) and _listing(tmp_path / "kv") == []
    out = capsys.readouterr().out                         # rank 0 logs its own reason, or that another rank refused
    assert ("persisted KV image discarded (ValueError" if name != "rank-1.json"
            else "persisted KV image discarded (another rank refused it)") in out


def test_an_image_larger_than_the_slab_is_rejected(tmp_path):
    _image(tmp_path)
    engines = _restore(tmp_path, slab=2 * BLOCK_BYTES)
    assert all(not e.multi.host_tier.entries for e in engines) and _listing(tmp_path / "kv") == []


def test_a_rank_write_failure_publishes_nothing(tmp_path, monkeypatch, capsys):
    from tensorfold.cuda import kv_persist
    real = kv_persist.Persist.write_rank

    def write_rank(self, *args):
        if self.rank == 1:
            raise OSError("disk full")
        return real(self, *args)

    monkeypatch.setattr(kv_persist.Persist, "write_rank", write_rank)
    cohort = Cohort(2)

    def work(rank):
        e = _engine(tmp_path, cohort, rank)
        _conversations(e, 2, rank)
        return e.before_close() if rank == 0 else e.persist_rank_image()[0]

    assert cohort.run(work) == [False, False]
    assert _listing(tmp_path / "kv") == [] and "disk full" in capsys.readouterr().out


def test_a_value_the_format_does_not_store_refuses_the_export_on_every_rank(tmp_path, capsys):
    cohort = Cohort(2)

    def work(rank):
        e = _engine(tmp_path, cohort, rank)
        _conversations(e, 2, rank)
        if rank == 1:                                  # an unexpected snapshot value on one rank only
            e.multi.kept[0][2]["odd"] = frozenset({1})
        return e.before_close() if rank == 0 else e.persist_rank_image()

    assert cohort.run(work) == [False, (False, None)]     # voted: no rank writes, nothing is published
    assert _listing(tmp_path / "kv") == []
    assert "exporting this rank's KV image failed: a host prefix value of type frozenset" in capsys.readouterr().out


def test_the_size_bound_keeps_the_most_valuable_entries_and_their_extent_chains(tmp_path):
    old = _image(tmp_path)
    tier = old[0][0].multi.host_tier
    best = max(tier.entries, key=tier._value)
    chain, extent = 0, best["extent"]
    while extent is not None:
        chain, extent = chain + len(extent["blocks"]), extent["parent"]
    meta, runs, keep, layout, extents = tier.export((len(best["blocks"]) + chain) * BLOCK_BYTES)
    assert len(meta["entries"]) == 1 and meta["entries"][0]["points"][0][0] == best["points"][0][0]
    assert sum(n for _first, n in runs) == len(best["blocks"]) + chain and len(keep) == 1 + len(extents)


# ------------------------------------------------------------------------------------------------- crashes, lock
def _persist_and_hang(tmp_path, started):
    """Child process: persist an image whose payload write never finishes (killed there)."""
    from tensorfold.cuda import kv_persist

    real = kv_persist._pwrite

    def hang(fd, view, at):
        real(fd, view, at)
        started.set()
        signal.pause()

    kv_persist._pwrite = hang
    _image(tmp_path, world=1, base=20_000)


def _first_image(tmp_path):
    _image(tmp_path, world=1)


def test_a_writer_killed_mid_write_publishes_nothing_and_keeps_the_previous_image(tmp_path):
    context = multiprocessing.get_context("spawn")
    first = context.Process(target=_first_image, args=(tmp_path,))   # gen-1, written by another (finished) process
    first.start()
    first.join(120)
    assert first.exitcode == 0 and _listing(tmp_path / "kv") == ["gen-1"]
    started = context.Event()
    child = context.Process(target=_persist_and_hang, args=(tmp_path, started))
    child.start()
    assert started.wait(120)
    os.kill(child.pid, signal.SIGKILL)                    # kill -9 inside the payload write
    child.join(60)
    assert child.exitcode == -signal.SIGKILL
    assert _listing(tmp_path / "kv") == ["gen-1", "gen-2.tmp"]   # nothing published
    restored, = _restore(tmp_path, world=1)               # the torn write is swept, gen-1 restores
    assert len(restored.multi.host_tier.entries) == 3 and _listing(tmp_path / "kv") == ["gen-1"]


def _try_open(tmp_path, result):
    try:
        _restore(tmp_path, world=1)
        result.put("opened")
    except ValueError as error:
        result.put(str(error))


def test_the_directory_lock_refuses_a_second_server(tmp_path):
    _restore(tmp_path)                                    # this process's rank 0 holds DIR/.lock from here on
    lock = tmp_path / "kv" / ".lock"
    assert lock.exists() and stat.S_IMODE(os.stat(lock).st_mode) == 0o600
    context = multiprocessing.get_context("spawn")
    result = context.Queue()
    child = context.Process(target=_try_open, args=(tmp_path, result))
    child.start()
    child.join(120)
    message = result.get(timeout=5)
    assert "is in use by another server" in message and ".lock" in message


# ------------------------------------------------------------------------------------------------- engine surface
def test_identity_names_what_the_stored_bytes_depend_on(tmp_path):
    cohort = Cohort(1)
    e = _engine(tmp_path, cohort, 0, persist=False)
    identity = e._kv_identity()
    assert identity["family"] == "qwen4_exp-sm70" and identity["kv_format"] == prefix_host.KV_FORMAT
    assert identity["kv_pair"] == "kv-pair-v1-q4" and identity["prefill_rows"] == 512 and identity["mtp"]
    assert (identity["page_tokens"], identity["attention_degree"], identity["group_size"]) == (PAGE, 1, 2)
    assert identity["target_layers"] == LAYERS and identity["mtp_layer"] and identity["block_bytes"] == BLOCK_BYTES
    assert "parallel" not in identity and "capacity" not in identity
    assert identity["numerics"] == {"execution_dtype": "float16", "sm70_profile": "reference",
                                    "precision": "checkpoint", "prompt_fp8": False, "owner_preparation": None,
                                    "family_manifest": None}
    e._owner_preparation = NS(numerical_selection={"native_family": {"policy": "p", "reference_bit_identity": False}})
    assert e._kv_identity()["numerics"]["owner_preparation"]["native_family"]["policy"] == "p"
    e._sm70_weight_manifest_identity = "f" * 64           # NVFP4: the manifest names the linear/expert kernel families
    assert e._kv_identity()["numerics"]["family_manifest"] == "f" * 64
    assert "residual_edit" not in identity["numerics"]    # no edit: images written before the flag keep their identity
    e.w.edit = NS(identity={"direction_sha256": "d" * 64, "scale": 1.8})   # --abliteration-lora: other residual bytes
    assert e._kv_identity()["numerics"]["residual_edit"] == {"direction_sha256": "d" * 64, "scale": 1.8}
    json.dumps(identity, allow_nan=False)                 # stored as JSON
    e.mtp_model_dir = None
    assert e._kv_identity()["mtp"] is None


def test_open_persist_requires_a_pinned_tier_and_the_tensor_parallel_scheduler(tmp_path):
    cohort = Cohort(1)
    e = _engine(tmp_path, cohort, 0, persist=False)
    e.multi.host_tier = None                              # the default tier's pin was refused
    with pytest.raises(ValueError, match="requires the Flash Next host prefix tier"):
        e._open_persist(tmp_path / "kv", None, cohort.gather(0))
    e = _engine(tmp_path, cohort, 0, persist=False)
    e.tp_decoder = None
    with pytest.raises(ValueError, match="requires the Flash Next host prefix tier"):
        e._open_persist(tmp_path / "kv", None, cohort.gather(0))


def test_before_close_persists_only_an_idle_unpoisoned_decoder_on_rank_0(tmp_path, capsys):
    cohort = Cohort(1)
    e = _engine(tmp_path, cohort, 0)
    calls = []
    e.tp_decoder.persist_kv = lambda: calls.append("persist") or (True, None)
    assert e.before_close() and calls == ["persist"]
    e.multi.streams = {1: object()}
    assert not e.before_close() and "not idle" in capsys.readouterr().out
    e.multi.streams, e.tp_decoder.failure = {}, RuntimeError("poisoned")
    assert not e.before_close() and calls == ["persist"]
    e.tp_decoder.failure = None
    e.tp_decoder.persist_kv = lambda: (False, OSError("publish failed"))
    with pytest.raises(OSError, match="publish failed"):
        e.before_close()
    e.rank = 1
    assert not e.before_close()
    e.rank, e._kv_persist = 0, None
    assert not e.before_close()


def test_close_persists_before_the_stop_frame_and_raises_a_persist_failure_after_releasing(tmp_path):
    from tensorfold.families.qwen4_exp.cuda.engine import FlashNextEngine
    e = object.__new__(FlashNextEngine)
    order = []
    e._lifecycle, e._calls, e.scheduler, e.comm = threading.Condition(), {}, None, object()
    e._closing = e._closed = e._close_running = e._receiving = e._abort_comm = False
    e._prune_requests = lambda: None
    e._send_shutdown = lambda: order.append("stop")
    e._close_resources = lambda: order.append("release")
    e.before_close = lambda: order.append("persist")
    e.close()
    assert order == ["persist", "stop", "release"] and e._closed
    e._closed, order[:] = False, []

    def fail():
        order.append("persist")
        raise OSError("disk full")
    e.before_close = fail
    with pytest.raises(OSError, match="disk full"):
        e.close()
    assert order == ["persist", "stop", "release"] and e._closed


def test_the_scheduler_operation_runs_the_rank_image_write():
    from tensorfold.families.qwen4_exp.cuda.tp_scheduler import TensorParallelDecoder
    d = object.__new__(TensorParallelDecoder)
    d.admission_policy, d.requests = "legacy", {}
    d.decoder, d.engine = NS(), NS(persist_rank_image=lambda: (True, None))
    body = {"sequence": 0, "kind": "kv_persist",
            "control": {"forget": [], "cancel": [], "arrived": False, "pass_rows": 0}}
    assert d._dispatch(body) == (True, None)
    sent = []
    d._invoke = lambda body: sent.append(body) or (False, None)
    assert d.persist_kv() == (False, None) and sent == [{"kind": "kv_persist"}]


def test_the_options_take_flash_next_tp8(tmp_path):
    import argparse

    from tensorfold import serve_options
    from tensorfold.families import qwen4_exp

    family = NS(model_type="qwen4_exp", package=qwen4_exp)
    options = dict(master="127.0.0.1", kv_persist_dir=tmp_path / "kv")
    try:                                                  # later checks need a real GGUF checkpoint: past this gate
        serve_options.check(argparse.Namespace(tp=8, kv_persist_max_bytes=1 << 30, **options), family)
    except ValueError as error:
        assert "--kv-persist" not in str(error)
    with pytest.raises(ValueError, match="--kv-persist-dir requires Gemma 4, DeepSeek-V4.1 or Flash Next"):
        serve_options.check(argparse.Namespace(tp=4, **options), family)
    with pytest.raises(ValueError, match="--kv-persist-dir requires Gemma 4, DeepSeek-V4.1 or Flash Next"):
        serve_options.check(argparse.Namespace(tp=8, prefix_host_bytes=0, **options), family)


def test_plain_values_round_trip_with_their_types():
    from tensorfold.families.qwen4_exp.cuda.prefix_host import _plain_in, _plain_out
    value = {"a": (1, "x", None, True, 2.5, [np.int64(3), np.float32(0.5)]),
             "array": np.arange(6, dtype=np.int64).reshape(2, 3), "cpu": torch.arange(4, dtype=torch.bfloat16)}
    back = _plain_in(json.loads(json.dumps(_plain_out(value))))
    _same(value, back)
    assert type(back["a"][5][0]) is np.int64
    for bad in (frozenset(), float("nan"), {1: 2}, object()):
        with pytest.raises(ValueError):
            _plain_out(bad)
    with pytest.raises(ValueError):
        _plain_in(["a", "int64", [3], "AAAA"])        # 3 bytes for 24
    assert math.isclose(_plain_in(["v", 1.5]), 1.5)
