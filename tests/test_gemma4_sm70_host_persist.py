"""Gemma 4 SM70 shutdown KV image (``--kv-persist-dir``, cuda.kv_persist) on CPU: one rank of the real engine's
prefix and host-tier operations (``Gemma4SM70Engine._prefix_op``/``_host_op``/``_tables``/``_decode_tables``/
``_kv_identity``) over a real ``target.Pool`` (RotorQuant Q8 full rows, FP16 rings) and a DFlash-shaped drafter
stand-in, CPU tensors and fake votes: persist and restore round trip (rows, ring snapshots, exact-end logits, reply
ends), every identity change rejected and the image removed, corruption and malformed tables rejected, a writer
killed mid-write publishing nothing, and the directory lock."""

import hashlib
import json
import multiprocessing
import os
import signal
import stat
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

MIB = 1 << 20
SLAB = 32 * MIB


def _model_files(root):
    """A model and a drafter directory (made once): their files and configurations name the checkpoints."""
    model, drafter = root / "model", root / "drafter"
    for path, config in ((model, {"model_type": "gemma4", "text_config": {"hidden_size": 2816}}),
                         (drafter, {"model_type": "dflash", "block_size": 16})):
        if path.exists():
            continue
        path.mkdir(parents=True)
        (path / "config.json").write_text(json.dumps(config))
        (path / "model.safetensors").write_bytes(b"weights")
    return model, drafter


class _Drafter:
    """The DFlash surface the engine's prefix and host-tier copies use: FP16 sliding rings (2 layers, window 6, d 8)
    and one full-attention layer's linear cache per slot."""

    def __init__(self, slots, bits=8):
        from providerone.families.gemma4.sm70.target import ring_restore, ring_snapshot
        self.bits, self.window, self.d, self.ring, self.slots = bits, 6, 8, 16, slots
        self.ring_k = torch.zeros((2, slots, self.ring, self.d), dtype=torch.float16)
        self.ring_v = torch.zeros_like(self.ring_k)
        self.ring_p = torch.full((2, slots, self.ring), -1, dtype=torch.int32)
        self.rings = [(None,), None, (None,)]            # sliding, full, sliding
        self.full = [None] * slots
        self._snapshot, self._restore = ring_snapshot, ring_restore

    def token_bytes(self):
        return 1 * 2 * self.d * 2

    def snapshot_bytes(self):
        return self.ring_k.shape[0] * (self.window + 1) * self.d * 2 * 2

    def attach(self, slot, capacity):
        self.full[slot] = torch.zeros((1, 2, capacity, self.d), dtype=torch.float16)
        self.ring_p[:, slot].fill_(-1)

    def detach(self, slot):
        self.full[slot] = None

    def snapshot(self, slot, pos):
        return self._snapshot(self.ring_k, self.ring_v, slot, pos, self.window, self.ring)

    def restore(self, slot, snap):
        self._restore(self.ring_k, self.ring_v, self.ring_p, slot, snap, self.ring)


def _engine(tmp_path, *, kv_format="rotorquant8-norm", prompt_rows=256, drafter_bits=8, slots=6, votes=None,
            persist=True, rank=0, max_bytes=None):
    """One rank of the Gemma engine over CPU tensors, the image directory opened and restored as at startup."""
    from providerone.cuda.host_arena import HostArena
    from providerone.families.gemma4.sm70.engine import Gemma4SM70Engine
    from providerone.families.gemma4.sm70.target import Pool

    model, drafter = _model_files(tmp_path)
    c = SimpleNamespace(head_dim=4, window=8, global_head_dim=128)
    layers = [SimpleNamespace(sliding=s) for s in (True, True, False, True, False)]
    target = SimpleNamespace(c=c, device=torch.device("cpu"), ring=8 + prompt_rows, kv_format=kv_format,
                             w=SimpleNamespace(layers=layers), alloc=2048, shard=64)
    target.pool = Pool(target, slots)
    e = object.__new__(Gemma4SM70Engine)
    e.rank, e.world, e.streams, e.keep_slots, e.block = rank, 1, 2, slots - 3, 3
    e.prompt_rows, e.context_window, e.vocab = prompt_rows, 2000, 512
    e.prefix_value_halflife, e.prefix_pin = 120.0, (30.0, None, 0.25)
    e.target, e.head = target, _Drafter(slots, drafter_bits)
    e.w = SimpleNamespace(files=(model / "model.safetensors",),
                          raw_config=json.loads((model / "config.json").read_text()))
    e.token_bytes = target.pool.token_bytes() + e.head.token_bytes()
    e.budget = 1 << 40
    e.snaps, e.host_layout, e.host_extents = {}, {}, {}
    e.host_per_rank, e.host_slab = SLAB, HostArena.of(torch.zeros(SLAB, dtype=torch.uint8))
    e.votes, e.collectives = list(votes or ()), 0

    def gather(values):
        e.collectives += 1
        others = e.votes.pop(0) if e.votes else []
        return [list(values), *others]

    def announce(op, a=0, b=0, c=0, d=0, ids=()):
        return e._run(op, a, b, c, d, list(ids))

    e._gather_ints, e.announce = gather, announce
    e.kv_restored = e._kv_persist = None
    if persist:
        e._kv_persist = e._open_persist(tmp_path / "kv", max_bytes, model, drafter)
    return e


class _Owner:
    """Rank 0's prefix owner and host tier over the engine (the Decoder's prefix surface)."""

    def __new__(cls, e):
        from providerone.families.gemma4.sm70.prefix import PrefixOwner
        from providerone.families.gemma4.sm70.prefix_host import HostTier

        class Owner(PrefixOwner):
            pass

        o = Owner()
        o.e, o.streams, o.filling, o._broken = e, {}, [], None
        o._init_prefix(e, None)
        o.host_tier = HostTier(o, e.host_per_rank)
        o._load_restored(e)
        return o


def _stream(prompt):
    return SimpleNamespace(prompt=list(prompt), count=8, draft=True, st=None, slot=None, cached=0, pos=0, head=None,
                           stops=[], vision=None)


def _conversation(e, o, prompt, seed, *, reply=()):
    """A placed, prefilled (random rows and rings, as written by forwards) and finished request: its aligned points,
    exact end with logits and, with ``reply``, its reply end. Returns its slot and the rows its points cover."""
    g = torch.Generator().manual_seed(seed)
    s = _stream(prompt)
    n = len(prompt) + len(reply)
    o.place(s, -(-(n + 8) // 256) * 256, True)
    pool, head = e.target.pool, e.head
    full = pool.full[s.slot]
    full.copy_(torch.randint(0, 256, full.shape, dtype=torch.uint8, generator=g))
    pool.ring_k[:, s.slot].copy_(torch.randn(pool.ring_k[:, s.slot].shape, generator=g).half())
    pool.ring_v[:, s.slot].copy_(torch.randn(pool.ring_v[:, s.slot].shape, generator=g).half())
    head.full[s.slot].copy_(torch.randn(head.full[s.slot].shape, generator=g).half())
    head.ring_k[:, s.slot].copy_(torch.randn(head.ring_k[:, s.slot].shape, generator=g).half())
    head.ring_v[:, s.slot].copy_(torch.randn(head.ring_v[:, s.slot].shape, generator=g).half())
    start = 0
    while start < len(prompt):
        o.keep_before(s, start)
        start = min(len(prompt), (start // e.prompt_rows + 1) * e.prompt_rows)
    o.keep_end(s, torch.randn((1, 64), generator=g))
    if reply:
        s.out, s.done, s.drafts = list(reply), True, True
        o.keep_reply(s)
    st = s.st
    o.retire_slot(s)
    return st, {"full": full[:, :, :n].clone(), "draft": head.full[st.index][:, :, :n].clone()}


def _image(tmp_path, base=0, **options):
    """Three conversations (one already in the host tier, two still in VRAM, one with a reply end) persisted.
    Returns the engine, its owner and each conversation's rows as written (by its first token id)."""
    from providerone.families.qwen4_exp.cuda import prefixes

    e = _engine(tmp_path, **options)
    o = _Owner(e)
    first, expect = _conversation(e, o, range(base + 1000, base + 1700), 1)
    prefixes._spill(o, [k for k in o.kept if k[1] is first])
    o.kept = [k for k in o.kept if k[1] is not first]
    o._sweep()
    rows = {base + 1000: expect,
            base + 5000: _conversation(e, o, range(base + 5000, base + 5600), 2, reply=(7, 8, 9, 10))[1],
            base + 9000: _conversation(e, o, range(base + 9000, base + 9300), 3)[1]}
    assert o.persist_prefixes(e._kv_persist)
    return e, o, rows


def _listing(root):
    return sorted(p.name for p in root.iterdir() if p.name != ".lock")


def _restore(tmp_path, monkeypatch, **options):
    """A fresh engine and owner restoring the directory's image at startup (exact ends' logits stay on the CPU)."""
    from providerone.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host.HostTier, "_snap", staticmethod(
        lambda meta, sid: {"sid": sid, "pos": meta["pos"], "mtp_len": meta["pos"]}))
    e = _engine(tmp_path, **options)
    return e, (_Owner(e) if e.kv_restored is not None else None)


# ------------------------------------------------------------------------------------------------- round trip
def test_round_trip_restores_rows_snapshots_logits_and_reply_ends_byte_exact(tmp_path, monkeypatch, capsys):
    old, owner, written = _image(tmp_path)
    root = tmp_path / "kv"
    assert _listing(root) == ["gen-1"] and stat.S_IMODE(os.stat(root).st_mode) == 0o700
    assert all(stat.S_IMODE(os.stat(f).st_mode) == 0o600 for f in (root / "gen-1").iterdir())
    exported = {e["hid"]: e for e in owner.host_tier.entries}
    e, o = _restore(tmp_path, monkeypatch)
    assert o is not None and "Gemma 4 SM70: restored 3 persisted host prefix entries" in capsys.readouterr().out
    tier = o.host_tier
    assert sorted(x["hid"] for x in tier.entries) == sorted(exported)
    assert bytes(tier.taken) == bytes(owner.host_tier.taken) and tier.next_id == owner.host_tier.next_id
    assert e.host_layout == {k: v for k, v in old.host_layout.items() if k in exported}
    assert e.host_extents and e.host_extents == {k: v for k, v in old.host_extents.items() if k in e.host_extents}
    for block in (i for i, used in enumerate(tier.taken) if used):     # every kept block's bytes
        lo, hi = block * 2 * MIB, (block + 1) * 2 * MIB
        assert torch.equal(e.host_slab[lo:hi], old.host_slab[lo:hi])
    reply_ends = 0
    for entry in tier.entries:
        before = exported[entry["hid"]]
        assert [(list(ids), m["pos"], m["exact"]) for ids, m in entry["points"]] == [
            (list(ids), m["pos"], m["exact"]) for ids, m in before["points"]]
        for (_ids, m), (_ids0, m0) in zip(entry["points"], before["points"]):
            assert (m["prompt_end"] is None) == (m0["prompt_end"] is None)
            if m0["prompt_end"] is not None:                 # exact end: its last-row logits
                assert torch.equal(m["prompt_end"]["head"], m0["prompt_end"]["head"])
        reply_ends += any(ids[0] == 5000 and len(ids) == 603 and not m["exact"] for ids, m in entry["points"])
        # the longest point into a slot that held other rows: rows and ring snapshots byte-exact
        index = max(range(len(entry["points"])), key=lambda j: len(entry["points"][j][0]))
        ids = entry["points"][index][0]
        dst = o.free.pop()
        assert o._grow(dst, 2048)
        e.target.pool.full[dst.index].fill_(7)
        e.head.full[dst.index].fill_(7)
        _ids, snap, _tail = tier.restore(entry, index, dst)
        rows, want = entry["rows"], written[ids[0]]
        assert torch.equal(e.target.pool.full[dst.index][:, :, :rows], want["full"][:, :, :rows])
        assert torch.equal(e.head.full[dst.index][:, :, :rows], want["draft"][:, :, :rows])
        k = before["points"][index][1]["snap"]
        (lo, pos, tk, tv), (dlo, dpos, dk, dv) = e.snaps[snap["sid"]]
        regions, snaps = old.host_layout[entry["hid"]]
        get = lambda r: old.host_slab[r[0]:r[0] + torch.Size(r[2]).numel() * 2].view(torch.float16).view(r[2])
        assert [torch.equal(t, get(r)) for t, r in zip((tk, tv, dk, dv), regions[4 * k:4 * k + 4])] == [True] * 4
        assert ((lo, pos), (dlo, dpos)) == snaps[k]
        o._release(dst)
        o.free.append(dst)
    assert reply_ends == 1
    assert "5000" not in capsys.readouterr().out          # no token ids in any log line


def test_the_restored_image_stays_until_a_newer_one_is_published(tmp_path, monkeypatch):
    _image(tmp_path)
    for _ in range(2):                                    # a failed startup or a killed server restores it again
        assert _restore(tmp_path, monkeypatch)[1] is not None
    assert _listing(tmp_path / "kv") == ["gen-1"]
    _image(tmp_path)
    assert _listing(tmp_path / "kv") == ["gen-2"]


# ------------------------------------------------------------------------------------------------- rejections
@pytest.mark.parametrize("change", ["kv_format", "prompt_rows", "drafter_bits", "model", "drafter", "no_drafter"])
def test_a_stale_identity_rejects_and_removes_the_image(tmp_path, monkeypatch, capsys, change):
    _image(tmp_path)
    options = {}
    if change == "kv_format":
        options["kv_format"] = "rotorquant-iso64-norm4-h64"
    elif change == "prompt_rows":
        options["prompt_rows"] = 512
    elif change == "drafter_bits":
        options["drafter_bits"] = 16
    elif change in ("model", "drafter"):                  # a re-copied checkpoint file: another checkpoint
        path = tmp_path / change / "model.safetensors"
        path.write_bytes(path.read_bytes())
        os.utime(path, ns=(1, 1))
    capsys.readouterr()
    if change == "no_drafter":
        from providerone.families.gemma4.sm70.engine import Gemma4SM70Engine
        real = Gemma4SM70Engine._kv_identity
        monkeypatch.setattr(Gemma4SM70Engine, "_kv_identity",
                            lambda self, model, drafter: dict(real(self, model, drafter), drafter=None))
    e, o = _restore(tmp_path, monkeypatch, **options)
    assert o is None and e.kv_restored is None and not e.host_layout and not e.host_extents
    assert _listing(tmp_path / "kv") == []
    assert "Gemma 4 SM70: persisted KV image discarded (ValueError" in capsys.readouterr().out


def _resign(where, name, data):
    """Replace ``name`` in the image and its checksum in the MANIFEST (a format defect, not corruption)."""
    (where / name).write_bytes(data)
    manifest = json.loads((where / "MANIFEST").read_text())
    manifest["files"][name] = hashlib.sha256(data).hexdigest()
    (where / "MANIFEST").write_text(json.dumps(manifest))


@pytest.mark.parametrize("name", ["rank-0.bin", "rank-0.json", "meta.json", "ids.bin", "MANIFEST"])
def test_a_corrupted_byte_rejects_and_removes_the_image(tmp_path, monkeypatch, name):
    _image(tmp_path)
    path = tmp_path / "kv" / "gen-1" / name
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x40
    path.write_bytes(bytes(data))
    e, o = _restore(tmp_path, monkeypatch)
    assert o is None and not e.host_layout and _listing(tmp_path / "kv") == []


def _mutations():
    def region(tables, change):
        hid = next(iter(tables["layout"]))
        change(tables["layout"][hid][0][0])

    def offset(r):
        r[0] = 1 << 40

    def dtype(r):
        r[1] = "float32"

    def shape(r):
        r[2][2] += 1

    def snapshot(tables):
        hid = next(iter(tables["layout"]))
        tables["layout"][hid][1][0][0][0] += 1

    def extent_rows(tables):
        xid = next(iter(tables["extents"]))
        tables["extents"][xid][1][0][2][0] += 1

    def drafter(tables):
        hid = next(iter(tables["layout"]))
        tables["layout"][hid][1][0][1] = None

    def layout_type(tables):
        tables["layout"] = []

    def rows(meta):
        meta["entries"][0]["rows"] = 1 << 20

    def snap_index(meta):
        meta["entries"][0]["points"][0][1]["snap"] = 99

    def head(meta):
        end = next(m["prompt_end"] for e in meta["entries"] for _ids, m in e["points"] if m["prompt_end"])
        end["head"][0] = 0

    def head_dtype(meta):
        end = next(m["prompt_end"] for e in meta["entries"] for _ids, m in e["points"] if m["prompt_end"])
        end["head"][1] = "int64"

    def orphan_extent(meta):
        meta["entries"][0]["extent"] = None

    return [("rank-0.json", lambda t: region(t, offset)), ("rank-0.json", lambda t: region(t, dtype)),
            ("rank-0.json", lambda t: region(t, shape)), ("rank-0.json", snapshot),
            ("rank-0.json", extent_rows), ("rank-0.json", drafter), ("rank-0.json", layout_type),
            ("meta.json", rows), ("meta.json", snap_index), ("meta.json", head), ("meta.json", head_dtype),
            ("meta.json", orphan_extent)]


@pytest.mark.parametrize("name,mutate", _mutations())
def test_a_malformed_table_is_rejected_before_adoption_on_every_rank(tmp_path, monkeypatch, capsys, name, mutate):
    """Structural checks (``_decode_tables``, ``prefix_host.check_table``): a table this engine cannot adopt as
    written is voted down and discarded like a corrupt one, never adopted (no startup failure after the vote)."""
    _image(tmp_path)
    where = tmp_path / "kv" / "gen-1"
    value = json.loads((where / name).read_text())
    mutate(value)
    _resign(where, name, json.dumps(value).encode())
    capsys.readouterr()
    e, o = _restore(tmp_path, monkeypatch)
    assert o is None and not e.host_layout and not e.host_extents and _listing(tmp_path / "kv") == []
    assert "persisted KV image discarded (ValueError" in capsys.readouterr().out


def test_another_rank_refusing_discards_everywhere(tmp_path, monkeypatch):
    _image(tmp_path)
    e, o = _restore(tmp_path, monkeypatch, votes=[[[1, 1]], [[1, 0]]])   # rank 1 agrees, then fails to read
    assert o is None and not e.host_layout and _listing(tmp_path / "kv") == []
    assert e.host_slab.chunks and e.host_slab.pinned == SLAB            # the fixed slab is kept


def test_an_image_larger_than_the_slab_is_rejected(tmp_path, monkeypatch):
    from providerone.cuda.host_arena import HostArena
    _image(tmp_path)
    real = HostArena.of
    monkeypatch.setattr(HostArena, "of", classmethod(lambda cls, t: real(t[:2 * MIB])))
    e, o = _restore(tmp_path, monkeypatch)
    assert o is None and _listing(tmp_path / "kv") == []


def test_a_rank_write_failure_publishes_nothing(tmp_path):
    from providerone.families.qwen4_exp.cuda import prefixes
    e = _engine(tmp_path)
    e.votes = [[[0]]]                                     # another rank's write fails
    o = _Owner(e)
    st, _ = _conversation(e, o, range(100, 700), 4)
    prefixes._spill(o, [k for k in o.kept if k[1] is st])
    assert not o.persist_prefixes(e._kv_persist)
    assert _listing(tmp_path / "kv") == []


def test_the_size_bound_keeps_the_most_valuable_entries(tmp_path):
    e, o, _rows = _image(tmp_path)
    per = min(x["blocks"] + (x["extent"]["blocks"] if x["extent"] else 0) for x in o.host_tier.entries)
    meta, runs, keep = o.host_tier.export(per * 2 * MIB)
    assert 1 <= len(meta["entries"]) and sum(b for _, b in runs) <= per


# ------------------------------------------------------------------------------------------------- crashes, lock
def _persist_and_hang(tmp_path, started):
    """Child process: persist an image whose payload write never finishes (killed there)."""
    from providerone.cuda import kv_persist

    real = kv_persist._pwrite

    def hang(fd, view, at):
        real(fd, view, at)
        started.set()
        signal.pause()

    kv_persist._pwrite = hang
    _image(tmp_path, base=20_000)                         # new conversations beside the restored ones


def test_a_writer_killed_mid_write_publishes_nothing_and_keeps_the_previous_image(tmp_path, monkeypatch):
    context = multiprocessing.get_context("spawn")
    first = context.Process(target=_image, args=(tmp_path,))      # gen-1, written by another (finished) process
    first.start()
    first.join(60)
    assert first.exitcode == 0 and _listing(tmp_path / "kv") == ["gen-1"]
    started = context.Event()
    child = context.Process(target=_persist_and_hang, args=(tmp_path, started))
    child.start()
    assert started.wait(60)
    os.kill(child.pid, signal.SIGKILL)                    # kill -9 inside the payload write
    child.join(60)
    assert child.exitcode == -signal.SIGKILL
    assert _listing(tmp_path / "kv") == ["gen-1", "gen-2.tmp"]   # nothing published
    e, o = _restore(tmp_path, monkeypatch)               # the torn write is swept, gen-1 restores
    assert o is not None and len(o.host_tier.entries) == 3 and _listing(tmp_path / "kv") == ["gen-1"]


def _try_open(tmp_path, result):
    try:
        _engine(tmp_path)
        result.put("opened")
    except ValueError as error:
        result.put(str(error))


def test_the_directory_lock_refuses_a_second_server_and_ranks_above_0_take_none(tmp_path):
    _engine(tmp_path)                                     # this process's rank 0 holds DIR/.lock from here on
    lock = tmp_path / "kv" / ".lock"
    assert lock.exists() and stat.S_IMODE(os.stat(lock).st_mode) == 0o600
    context = multiprocessing.get_context("spawn")
    result = context.Queue()
    child = context.Process(target=_try_open, args=(tmp_path, result))
    child.start()
    child.join(60)
    message = result.get(timeout=5)
    assert "is in use by another server" in message and ".lock" in message
    assert _listing(tmp_path / "kv") == []                # the refused server touched nothing
    _engine(tmp_path, rank=1)                             # other ranks never lock (rank 0 alone sweeps/publishes)


def test_a_lock_released_by_a_dead_server_is_taken_again(tmp_path):
    context = multiprocessing.get_context("spawn")
    child = context.Process(target=_engine, args=(tmp_path,))
    child.start()
    child.join(60)
    assert child.exitcode == 0
    _engine(tmp_path)                                     # its lock ended with its process


# ------------------------------------------------------------------------------------------------- engine surface
def test_identity_names_what_the_stored_bytes_depend_on(tmp_path):
    from providerone.families.gemma4.sm70 import target as target_module
    e = _engine(tmp_path, persist=False)
    model, drafter = tmp_path / "model", tmp_path / "drafter"
    identity = e._kv_identity(model, drafter)
    assert identity["family"] == "gemma4-sm70" and identity["kv_format"] == target_module.KV_FORMAT
    assert identity["kv_dtype"] == "rotorquant8-norm" and identity["prompt_rows"] == 256
    assert identity["drafter"]["bits"] == 8 and "draft_rows" not in identity and "parallel" not in identity
    json.dumps(identity, allow_nan=False)                 # stored as JSON
    e.head = None
    assert e._kv_identity(model, "")["drafter"] is None


def test_before_close_persists_only_an_idle_decoder_and_fences_its_last_batch(tmp_path):
    e = _engine(tmp_path)
    calls = []
    decoder = SimpleNamespace(broken=None, idle=lambda: True, fence_idle=lambda: calls.append("fence"),
                              persist_prefixes=lambda persist: calls.append("persist") or True)
    e.decoder, e.pipes = decoder, SimpleNamespace(broken=False)
    assert e.before_close() and calls == ["fence", "persist"]
    decoder.idle = lambda: False
    assert not e.before_close() and calls == ["fence", "persist"]
    decoder.idle, e.pipes.broken = (lambda: True), True
    assert not e.before_close()
    e._kv_persist = None
    assert not e.before_close()


def test_idle_and_fence_idle_collect_a_retired_stream_s_batch(monkeypatch):
    from providerone.families.gemma4.sm70.engine import Decoder
    d = object.__new__(Decoder)
    d.e = SimpleNamespace(part=None)
    d.streams, d.filling, d.split, d.inflight, d.finishing, d.timed = {}, [], None, [("batch",)], None, []
    assert d.idle()
    collected = []
    d._collect = lambda: collected.append(True) or []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    d.fence_idle()
    assert collected == [True]
    d.split = object()
    assert not d.idle()
    d.split, d.finishing = None, (object(), None, None)          # a last chunk whose result is not read yet
    assert not d.idle()


def test_the_options_take_gemma_and_deepseek_tp8_only(tmp_path):
    import argparse

    from providerone import serve_options
    from providerone.families import deepseek_v4, gemma4

    for package in (gemma4, deepseek_v4):
        family = SimpleNamespace(model_type="x", package=package)
        serve_options.check(argparse.Namespace(tp=8, master="127.0.0.1", kv_persist_dir=tmp_path,
                                               kv_persist_max_bytes=1 << 30), family)
    other = SimpleNamespace(model_type="qwen4_exp", package=SimpleNamespace(CUDA_TP8=False))
    with pytest.raises(ValueError, match="Gemma 4, DeepSeek-V4.1 or Flash Next"):
        serve_options.check(argparse.Namespace(tp=8, kv_persist_dir=tmp_path), other)
    with pytest.raises(ValueError, match="--kv-persist-dir"):
        serve_options.check(argparse.Namespace(tp=1, kv_persist_dir=tmp_path),
                            SimpleNamespace(model_type="gemma4", package=gemma4))
    assert {"kv_persist_dir", "kv_persist_max_bytes"} <= gemma4.SM70_OPTIONS
