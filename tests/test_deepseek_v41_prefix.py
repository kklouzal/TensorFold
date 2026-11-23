"""DeepSeek-V4.1 prompt-prefix reuse (families/deepseek_v4/cuda/prefix.py) on CPU: the rank-local slot-state copies
(snapshots in pool pages, forks, host row extents) and the owner's placement rules on a recording engine."""

from types import SimpleNamespace

import pytest

from tensorfold.families.gemma4.sm70.ops import OP_RESTORE

torch = pytest.importorskip("torch")


def _target(slots=4, pages=64, layers=3):
    from tensorfold.families.deepseek_v4.cuda.target import Pool
    ratios = [0] * 21
    for layer in (2, 8, 14):
        ratios[layer] = 2
    ratios[20] = 1
    geometry = SimpleNamespace(compress_ratios=ratios, kv_sources=(2, 8, 14, 20), layers=layers)
    pool = Pool(geometry, pages, slots, torch.device("cpu"))
    c2 = {layer: SimpleNamespace(partial=torch.zeros(slots, 2, 512), committed=torch.zeros(slots, dtype=torch.int64))
          for layer in (2, 8, 14)}
    history = torch.full((slots, 4), -1, dtype=torch.int64)
    return SimpleNamespace(pool=pool, c2=c2, hash_state=SimpleNamespace(history=history))


def _fill(target, slot, seed):
    g = torch.Generator().manual_seed(seed)
    for ring in target.pool.rings:
        ring[slot] = torch.randn(128, 512, generator=g).half()
    for state in target.c2.values():
        state.partial[slot] = torch.randn(2, 512, generator=g)
        state.committed[slot] = seed
    target.hash_state.history[slot] = torch.tensor([seed, seed + 1, seed + 2, seed + 3])


def _state(target, slot):
    return ([r[slot].clone() for r in target.pool.rings],
            [(s.partial[slot].clone(), s.committed[slot].clone()) for s in target.c2.values()],
            target.hash_state.history[slot].clone())


def _same(a, b):
    return (all(torch.equal(x, y) for x, y in zip(a[0], b[0]))
            and all(torch.equal(p, q) and torch.equal(c, d) for (p, c), (q, d) in zip(a[1], b[1]))
            and torch.equal(a[2], b[2]))


def test_snapshot_pages_roundtrip_and_fork():
    from tensorfold.families.deepseek_v4.cuda import prefix
    t = _target()
    state = prefix.SlotState(t)
    page = t.pool.layout.page_bytes
    assert t.pool.layout.bytes_per_token == 890
    assert state.raw == prefix.snapshot_bytes(3, 3) and state.pages == -(-state.raw // page)
    free = len(t.pool.free)
    _fill(t, 1, 7)
    want = _state(t, 1)
    state.run(prefix.OP_SNAP, 1, 640, 5, 0, [])
    assert len(t.pool.free) == free - state.pages          # snapshots are ledgered pool pages
    _fill(t, 1, 9)
    state.run(prefix.OP_RESTORE, 2, 5, 0, 0, [])           # into another slot: slot-independent values
    assert _same(_state(t, 2), want)
    # fork: KV pages [0, rows) of slot 1 into slot 2
    t.pool.attach(1, 200)
    t.pool.attach(2, 200)
    for p in t.pool.owned[1]:
        t.pool.cache[p] = torch.randint(0, 255, (page,), dtype=torch.uint8)
    state.run(prefix.OP_COPY, 1, 2, 130, 0, [])
    for a, b in zip(t.pool.owned[1][:3], t.pool.owned[2][:3]):
        assert torch.equal(t.pool.cache[a], t.pool.cache[b])
    state.run(prefix.OP_DROP, 5, 0, 0, 0, [])
    assert ("snap", 5) not in t.pool.owned
    with pytest.raises(RuntimeError):
        state.copy(1, 3, 64)                               # the destination holds no pages


def _rows(t, slot, first, end):
    """Every source's latent and index rows of positions [first, end) of ``slot`` (reference: plain loops)."""
    out = []
    layout = t.pool.layout
    for layer in sorted(layout.regions):
        ratio, per, c_off, i_off = layout.regions[layer]
        for off, size in ((c_off, 288), (i_off, 68)):
            for k in range(first // ratio, end // ratio):
                page = t.pool.owned[slot][k // per]
                at = off + (k % per) * size
                out.append(t.pool.cache[page, at:at + size].clone())
    return out


def test_host_extents_exact_bytes_and_chain_restore():
    from tensorfold.families.deepseek_v4.cuda import prefix
    from tensorfold.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES
    t = _target(pages=96)
    slab = torch.zeros(8 * BLOCK_BYTES, dtype=torch.uint8)
    state = prefix.SlotState(t, slab)
    t.pool.attach(0, 1000)
    for p in t.pool.owned[0]:
        t.pool.cache[p] = torch.randint(0, 255, (t.pool.layout.page_bytes,), dtype=torch.uint8)
    _fill(t, 0, 3)
    state.snap(0, 333, 1)
    # a parent extent [0, 333) and a child [333, 701): odd boundaries split ratio-2 groups
    state.run(prefix.OP_HSPILL, 10, 0, 333, 1, [0, 11, 0, 0])
    state.run(prefix.OP_HSPILL, 12, 0, 701, 3, [1, 1, 13, 333, 2])
    for first, end in ((0, 333), (333, 701), (5, 6), (6, 7)):
        assert prefix.extent_bytes(t.pool.layout, first, end) == sum(r.numel() for r in _rows(t, 0, first, end))
    assert prefix.extent_bytes(t.pool.layout, 0, 640) == 640 * 890
    want_rows, want_state = _rows(t, 0, 0, 701), _state(t, 0)
    t.pool.attach(3, 1000)
    t.pool.cache[t.pool.owned[3]] = 0
    # restore: the child's rows, then the parent's below the child's first row, and the entry's snapshot as sid 4
    state.run(prefix.OP_HRESTORE, 12, 3, 2, 1, [0, 4, 13, 333, 701, 11, 0, 333])
    got = _rows(t, 3, 0, 701)
    assert all(torch.equal(a, b) for a, b in zip(got, want_rows))
    assert state.restore(2, 4) == 333 and _same(_state(t, 2), want_state)


class _Engine:
    """The surface PrefixOwner reads, recording announcements and checking the page ledger against them."""

    def __init__(self, rows=64, pages=400):
        self.context, self.prompt_rows, self.streams, self.keep_slots = 4096, rows, 2, 2
        self.host_per_rank, self.host_slab, self.page_bytes = 0, None, 100
        self.snap_bytes = 3 * self.page_bytes
        self.budget = pages * self.page_bytes
        self.ops, self.snaps = [], {}

    def slot_bytes(self, capacity):
        return -(-capacity // 64) * self.page_bytes

    def announce(self, op, a=0, b=0, c=0, d=0, ids=()):
        from tensorfold.families.deepseek_v4.cuda import prefix
        self.ops.append((op, a, b, c))
        self.ids = ids
        if op == prefix.OP_SNAP:
            self.snaps[c] = b
        elif op == prefix.OP_HRESTORE:                    # (entry snapshot index, new snapshot id) pairs
            for sid in list(ids)[1:2 * d:2]:
                self.snaps[sid] = "host"
        elif op == prefix.OP_DROP:
            del self.snaps[a]


def _owner(rows=64):
    from tensorfold.families.deepseek_v4.cuda.prefix import PrefixOwner

    class Owner(PrefixOwner):
        broken = None

    o = Owner()
    o.e, o.streams, o.filling = _Engine(rows), {}, []
    o._init_prefix(o.e, None)
    return o


class _Head:
    """A last-row logits stand-in whose device/host copies are itself."""

    def clone(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def numel(self):
        return 1 << 18

    def element_size(self):
        return 4


def _serve(o, prompt, reuse=True):
    """A request through admission, its chunks (keep_before / keep_end as the Decoder calls them) and retirement;
    returns (cached tokens, request) with ``s.chunks`` the chunk starts it computed."""
    from tensorfold.families.deepseek_v4.cuda.prefix import chunk_end
    s = SimpleNamespace(prompt=list(prompt), count=4, draft=True)
    o.place(s, o._cap(len(prompt) + 4), reuse)
    cached = s.cached
    s.chunks = []
    if s.head is None:
        o.filling.append(s)
        start = s.pos
        assert all(s.cached < b < len(prompt) for b in s.bounds)
        while start < len(prompt):
            s.chunks.append(start)
            o.keep_before(s, start)
            start = chunk_end(s.bounds, start, len(prompt))
        o.filling.remove(s)
        if s.keep_end:
            o.keep_end(s, _Head())
    o.retire_slot(s)
    return cached, s


def _restored(o):
    return o.e.snaps[[x for x in o.e.ops if x[0] == OP_RESTORE][-1][2]]


def test_owner_exact_repeat_extension_and_boundary_end():
    o = _owner()
    o.keep = 64                                          # placement only: no entry evicted
    p = list(range(1, 201))                              # 200 tokens: chunks [0,64) [64,128) [128,192) [192,200)
    assert _serve(o, p)[0] == 0
    cached, s = _serve(o, p)
    assert cached == 200                                 # exact repeat: the kept end's state and logits
    assert _restored(o) == 200                           # (a fork: the chain keeps its end at 200 too)
    cached, _ = _serve(o, p + [7, 8, 9])                 # an extension resumes the exact end's state
    assert cached == 200 and _restored(o) == 200
    assert not any(len(k[0]) % 64 == 0 for k in o.kept)  # the 64-row cap's splits keep no point
    assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes
    # n - 1 on a kept (message) split: that point serves the exact repeat (no resume of the state at n at n - 1)
    o = _owner(rows=8192)
    o.keep, o.points = 64, _toy_points
    q = list(range(500, 800)) + [U]                      # 301 tokens: a message point at n - 1 = 300
    _serve(o, q)
    cached, _ = _serve(o, q[:300] + [3, 4])              # the split at 300 resumes
    assert cached == 300 and _restored(o) == 300
    _serve(o, q)
    cached, _ = _serve(o, q + [1])
    assert cached == 301
    cached, _ = _serve(o, q + [1])                       # its own end (q's was resumed without its logits)
    assert cached == 302
    assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes
    assert set(o.e.snaps) == o.snap_ids


def test_owner_no_reuse_keeps_nothing():
    o = _owner()
    p = list(range(1, 150))
    _serve(o, p, reuse=False)
    assert not o.kept and not o.snap_ids
    assert _serve(o, p)[0] == 0


def _fanout_requests(owner, width=3):
    point = 15_155
    system = list(range(point))
    owner.e.context, owner.e.budget, owner.keep = 65_536, 10**8, 64
    owner.points = lambda ids: [point]
    built = []
    for i in range(width):
        prompt = system + [20_000 + i]
        if i == 2:
            prompt[8192] = 30_000
        request = SimpleNamespace(prompt=prompt, count=4, pending_prefix=None, on_fill=None)
        owner.place(request, owner._cap(len(prompt) + 4), True)
        assert request.stops == [point] and request.cached == 0
        request.prefill_prefix = request.stops[0]
        request.prefill_prefix_hash = None
        request.pos = 8192
        owner.filling.append(request)
        built.append(request)
    donor, recipient, other = built[:3]
    donor.pos = point
    return point, donor, recipient, other


def test_fanout_restores_live_point_and_accounts_only_uncomputed_rows():
    from tensorfold.families.deepseek_v4.cuda import prefix

    owner = _owner(rows=8192)
    point, donor, recipient, other = _fanout_requests(owner)
    initial_slot, initial_bounds = recipient.st, recipient.bounds[:]
    published = []
    recipient.on_fill = lambda rows: published.append((rows, recipient.cached))
    owner.publish_fanout_prefix(donor, point, owner.filling)
    assert donor.stops == [] and recipient.pending_prefix is not None and other.pending_prefix is None
    sid, boundary = recipient.pending_prefix
    assert boundary == point and owner.e.snaps[sid] == point
    held, n = owner.held, len(owner.e.ops)
    owner.restore_fanout_prefix(recipient)
    assert [op[:3] for op in owner.e.ops[n:]] == [(prefix.OP_COPY, donor.slot, recipient.slot),
                                                (prefix.OP_RESTORE, recipient.slot, sid)]
    assert owner.held == held and recipient.st is initial_slot and recipient.bounds == initial_bounds
    assert (recipient.pos, recipient.cached, recipient.stops) == (point, point - 8192, [])
    assert published == [(point, point - 8192)]
    assert owner.prefix_counters["fork_hits"] == 1 and owner.prefix_counters["fork_tokens"] == point - 8192


def test_fanout_failed_publication_and_evicted_snapshot_continue_cold(monkeypatch):
    owner = _owner(rows=8192)
    point, donor, recipient, _ = _fanout_requests(owner)
    with monkeypatch.context() as denied:
        denied.setattr(owner, "_snapshot", lambda slot, pos: None)
        owner.publish_fanout_prefix(donor, point, owner.filling)
        assert donor.stops == [point] and recipient.pending_prefix is None
    owner.publish_fanout_prefix(donor, point, owner.filling)
    assert recipient.pending_prefix is not None
    owner._drop_kept(donor.st)
    n = len(owner.e.ops)
    owner.restore_fanout_prefix(recipient)
    assert len(owner.e.ops) == n and recipient.pos == 8192 and recipient.cached == 0
    assert recipient.stops == [point] and recipient.pending_prefix is None


def test_fanout_caches_unmatched_boundary_hashes_for_later_donors():
    owner = _owner(rows=8192)
    point, donor, recipient, other = _fanout_requests(owner, width=8)
    other.pos, donor.pos = point, 8192
    owner.publish_fanout_prefix(other, point, owner.filling)
    assert other.stops == [point]
    assert donor.pending_prefix is None and recipient.pending_prefix is None
    assert donor.prefill_prefix_hash == recipient.prefill_prefix_hash == hash(tuple(donor.prompt[:point]))

    donor.pos = point
    owner.publish_fanout_prefix(donor, point, owner.filling)
    assert recipient.pending_prefix is not None


def test_fanout_hash_collision_still_requires_exact_tokens():
    owner = _owner(rows=8192)
    point, donor, recipient, other = _fanout_requests(owner)
    for s in (donor, recipient, other):
        s.prefill_prefix_hash = 12
    owner.publish_fanout_prefix(donor, point, owner.filling)
    assert recipient.pending_prefix is not None and other.pending_prefix is None


def test_fanout_skips_token_slice_for_a_different_cached_hash():
    class SliceForbidden(list):
        def __getitem__(self, key):
            assert not isinstance(key, slice)
            return super().__getitem__(key)

    owner = _owner(rows=8192)
    point, donor, recipient, other = _fanout_requests(owner)
    donor.prefill_prefix_hash = recipient.prefill_prefix_hash = 12
    other.prefill_prefix_hash = 24
    other.prompt = SliceForbidden(other.prompt)
    owner.publish_fanout_prefix(donor, point, owner.filling)
    assert recipient.pending_prefix is not None and other.pending_prefix is None


def test_chunk_splits_rules():
    from tensorfold.families.deepseek_v4.cuda.prefix import chunk_end, chunk_splits
    assert chunk_splits([], 0, 100, 64) == [64]
    assert chunk_splits([], 0, 128, 64) == [64]                 # a split never ends the prompt
    assert chunk_splits([300, 400, 900], 0, 1000, 8192) == [300, 900]          # the first and the last point
    assert chunk_splits([1, 300, 900], 0, 1000, 8192) == [300, 900]   # (a point at the prompt's start: no split)
    assert chunk_splits([1, 900], 0, 1000, 8192) == [900]
    assert chunk_splits([300, 400, 900], 400, 1000, 8192) == [900]             # resumed: the last point only
    assert chunk_splits([300], 0, 20000, 8192) == [300, 300 + 8192, 300 + 2 * 8192]
    assert chunk_splits([300, 900], 950, 20000, 8192) == [950 + 8192, 950 + 2 * 8192]
    assert chunk_end([300, 900], 0, 1000) == 300 and chunk_end([300, 900], 900, 1000) == 1000


U, A, T, E = 9000, 9001, 9002, 9003           # toy controls: message start, assistant, think token, EOS


def _toy_points(ids):
    return [p for p in range(1, len(ids)) if ids[p] == U or (p >= 2 and ids[p - 2] == A and ids[p - 1] == T)]


def _msg(seed, n):
    return [100 + (seed * 131 + i * 7) % 5000 for i in range(n)]


def _cold_chunks(prompt):
    o = _owner(rows=8192)
    o.points = _toy_points
    return _serve(o, prompt, reuse=False)[1].chunks


def test_owner_resumes_at_message_boundaries():
    o = _owner(rows=8192)
    o.e.context = 1 << 16
    o.points = _toy_points
    p1 = [1] + _msg(1, 300) + [U] + _msg(2, 300) + [A, T]                    # system, user, generation header
    n1 = len(p1)
    assert _serve(o, p1)[1].chunks == [0, 301] == _cold_chunks(p1)          # split at the system prompt's end
    # an agent turn: the reply (reasoning, call) and a tool result extend the prompt; it resumes at its end
    p2 = p1 + _msg(3, 280) + [E, U] + _msg(4, 400) + [A, T]
    cached, s = _serve(o, p2)
    assert cached == n1 and _restored(o) == n1
    assert s.chunks == [n1, n1 + 281]                                        # and at the tool result's start
    assert _cold_chunks(p2) == [0, 301, n1 + 281]
    # an exact repeat computes nothing; a regenerated last turn resumes at that message's start
    assert _serve(o, p2)[0] == len(p2)
    p3 = p2[:n1 + 282] + _msg(5, 500) + [A, T]
    cached, s = _serve(o, p3)
    assert cached == n1 + 281 and s.chunks == [cached]
    # thinking without tools re-renders the previous header (</think>): the turn resumes at that user message
    p4 = p1[:n1 - 1] + [T + 10] + _msg(6, 300) + [E, U] + _msg(7, 300) + [A, T]
    cached, s = _serve(o, p4)
    assert cached == 301 and s.chunks == [301, 905]
    # another conversation with the same system prompt resumes after it
    cached, s = _serve(o, [1] + _msg(1, 300) + [U] + _msg(9, 600) + [A, T])
    assert cached == 301
    assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes
    assert set(o.e.snaps) == o.snap_ids


def test_owner_extension_of_an_exact_end_and_of_its_ids_less_one():
    """A prompt extending a kept end resumes its state; one sharing all but its last id (a re-rendered header)
    lands on the longest kept point below, and the chain's points past it go."""
    o = _owner(rows=8192)
    o.e.context = 1 << 16
    o.points = _toy_points
    p1 = [1] + _msg(1, 300) + [U] + _msg(2, 300) + [U] + _msg(3, 300)        # raw prompt, ends mid-message
    _serve(o, p1)
    assert _serve(o, p1 + _msg(4, 50))[0] == len(p1)
    p3 = p1[:-1] + _msg(5, 80)
    cached, s = _serve(o, p3)
    assert cached == 602 and s.chunks == [602]
    assert all(len(k[0]) <= 602 or k[0][:len(p3) - 80] == p3[:len(p3) - 80] for k in o.kept)


def _host_owner(mib=64):
    """An owner with the DeepSeek host tier over a real page layout (slab copies are the ranks' work: stubbed)."""
    from tensorfold.families.deepseek_v4.cuda.prefix import PrefixOwner

    class Owner(PrefixOwner):
        broken = None

    o = Owner()
    o.e, o.streams, o.filling = _Engine(8192, pages=4000), {}, []
    o.e.context = 1 << 16
    o.e.layout = _target().pool.layout
    o.e.host_per_rank = mib << 20
    o.e.host_slab = torch.zeros(mib << 20, dtype=torch.uint8)
    o._init_prefix(o.e, _toy_points)
    return o


def test_owner_extension_spill_restore_and_dead_exact_points(monkeypatch):
    """A conversation's chain is extended (in place), superseded by others until it spills to the host tier, then
    continued from host RAM on a boundary; exact points whose end a resume removed never stay kept or spill."""
    from tensorfold.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)   # the ranks' copies
    o = _host_owner()
    p1 = [1] + _msg(1, 300) + [U] + _msg(2, 300) + [A, T]
    n1 = len(p1)
    _serve(o, p1)
    # thinking without tools: the next turn re-renders p1's header, resuming p1's exact point (popped in place)
    p2 = p1[:n1 - 1] + [T + 10] + _msg(3, 300) + [E, U] + _msg(4, 300) + [A, T]
    assert _serve(o, p2)[0] == 301
    p3 = p2 + _msg(5, 280) + [E, U] + _msg(6, 400) + [A, T]                  # extension in place
    assert _serve(o, p3)[0] == len(p2)
    for k in o.kept:
        assert not (k[2].get("exact") and k[2].get("prompt_end") is None)
    for i in range(12):                                                      # longer conversations take every slot
        _serve(o, [1] + _msg(100 + i, 2500) + [U] + _msg(200 + i, 300) + [A, T])
    assert all(len(k[0]) < 1000 or k[0][:20] != p3[:20] for k in o.kept)    # p3's chain left VRAM
    spilled = [m for e in o.host_tier.entries for _ids, m in e["points"]]
    assert spilled and not any(m["exact"] and m["prompt_end"] is None for m in spilled)
    hits = o.prefix_counters["host_hits"]
    p4 = p3 + _msg(7, 300) + [E, U] + _msg(8, 300) + [A, T]
    cached, s = _serve(o, p4)
    assert o.prefix_counters["host_hits"] == hits + 1
    assert cached == len(p3) and s.chunks == [len(p3), len(p3) + 301]
    assert _serve(o, p4)[0] == len(p4)                                        # and its exact repeat
    assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes
    assert set(o.e.snaps) == o.snap_ids


def _honest(o):
    """No kept or spilled point claims a state other than its snapshot's (``prefix.at``)."""
    from tensorfold.families.deepseek_v4.cuda.prefix import state_at as at
    for ids, _st, snap, _tail in o.kept:
        if snap.get("exact"):
            assert snap.get("prompt_end") is not None and at(snap) == len(ids) + 1
        else:                                            # a split, or an end resumed without its end (``next``)
            assert at(snap) == len(ids) or (at(snap) == len(ids) + 1 and "next" in snap)
    for entry in o.host_tier.entries:
        for _ids, meta in entry["points"]:
            assert not meta["exact"] or meta["prompt_end"] is not None


def test_owner_extension_demotion_spill_and_repeats(monkeypatch):
    """host_probe3's path on this lane: A keeps its exact end, B extends A in place (``prefixes`` demotes A's
    end: its state stays one row past the point), C diverges at A's last token (lands below; never resumed one
    row early), other prompts push the chains to the host tier, then B's repeat and extension restore from host."""
    from tensorfold.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    o = _host_owner()
    a = [1] + _msg(1, 2099)
    b = a + _msg(2, 100)
    assert _serve(o, a)[0] == 0
    assert _serve(o, b)[0] == len(a)                     # in place, from A's end (demoted: no logits now)
    assert _serve(o, b)[0] == len(b)
    c = a[:-1] + [7] + _msg(3, 50)
    cached, s = _serve(o, c)
    assert cached < len(a) - 1 and (cached == 0 or _restored(o) == cached)
    _honest(o)
    for i in range(12):
        _serve(o, [1] + _msg(100 + i, 2500) + [U] + _msg(200 + i, 300) + [A, T])
        _honest(o)
    hits = o.prefix_counters["host_hits"]
    assert _serve(o, b)[0] == len(b)                     # B's repeat: its exact end from host RAM
    assert _serve(o, b + _msg(4, 30))[0] == len(b)       # and an extension of it
    assert o.prefix_counters["host_hits"] > hits
    _honest(o)
    assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes
    assert set(o.e.snaps) == o.snap_ids


def test_owner_fork_of_an_exact_end_copies_its_last_row():
    """A prompt continuing a kept end while that chain holds a longer point forks it: the fork copies the
    point's rows and the end's last one, and resumes the end's state."""
    from tensorfold.families.deepseek_v4.cuda.prefix import OP_COPY
    o = _owner(rows=8192)
    o.e.context = 1 << 16
    a = [1] + _msg(1, 699)
    _serve(o, a)
    _serve(o, a + _msg(2, 300))                          # in place: the chain now holds a longer end
    cached, s = _serve(o, a + _msg(3, 40))               # continues a's end, not the longer one: a fork
    assert cached == len(a) and _restored(o) == len(a)
    copies = [x for x in o.e.ops if x[0] == OP_COPY]
    assert copies[-2][3] == len(a) - 1 and copies[-1][1:] == (copies[-2][1], copies[-2][2], len(a))


def test_owner_cap_splits_keep_no_point_and_resumes_compute_the_cold_chunks():
    """Points only at natural breaks: a 20K-token message splits its chunks at the 8192-row cap but keeps no point
    there; a resume from the system prompt's end computes exactly the chunks its cold prefill computes from there."""
    o = _owner(rows=8192)
    o.e.context, o.e.budget, o.keep, o.points = 1 << 16, 10 ** 8, 64, _toy_points
    system = [1] + _msg(1, 300)
    p1 = system + [U] + _msg(2, 20000) + [A, T]
    _, s = _serve(o, p1)
    assert s.chunks == [0, 301, 301 + 8192, 301 + 2 * 8192] == _cold_chunks(p1)
    assert sorted(len(k[0]) for k in o.kept) == [301, len(p1) - 1]
    p2 = system + [U] + _msg(3, 20000) + [A, T]
    cached, s = _serve(o, p2)
    assert cached == 301 and s.chunks == _cold_chunks(p2)[1:]
    # an edit inside the long message (a capped split at 8493 would have served it: a mid-message point) resumes
    # at the system prompt's end
    p3 = p1[:12000] + [5] + p1[12001:]
    assert _serve(o, p3)[0] == 301


def test_owner_keeps_the_newest_turns_last_message_point():
    """Under the entry cap, each conversation's newest points (its last message's start and its exact end) outlive
    its older history points: a turn whose header re-renders (thinking without tools) resumes at the last message's
    start of the latest turn, not further back."""
    o = _owner(rows=8192)
    o.e.context, o.e.budget, o.points = 1 << 16, 10 ** 8, _toy_points
    system = [1] + _msg(1, 300)
    convs = [system + [U] + _msg(10 + i, 300) + [A, T] for i in range(4)]     # four chains in four slots
    for i in range(4):
        _serve(o, convs[i])
    for turn in range(6):                    # (the plain GreedyDual ladder lost 20 of these 24 newest points)
        for i in range(4):
            p = convs[i] + _msg(20 + 7 * turn + i, 300) + [E, U] + _msg(60 + 7 * turn + i, 300) + [A, T]
            assert _serve(o, p)[0] == len(convs[i])
            convs[i] = p
            assert len(o.kept) <= o.keep
            for c in convs[:i + 1] if turn == 0 else convs:
                last = max(_toy_points(c))
                assert any(k[0] == c[:last] for k in o.kept), (turn, i)
    p = convs[0][:-1] + [T + 10] + _msg(99, 100) + [E, U] + _msg(98, 100) + [A, T]
    assert _serve(o, p)[0] == max(_toy_points(convs[0]))


def test_host_point_beats_an_exact_end_its_prompt_cannot_continue(monkeypatch):
    """The host tier's MIN_GAIN compares against where a VRAM point resumes: an exact end whose next token the
    prompt does not continue reaches only the point below it, so a longer host point is restored."""
    from tensorfold.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    o = _host_owner()
    p1 = [1] + _msg(1, 300) + [U] + _msg(2, 300) + [U] + _msg(3, 300) + [A, T]
    _serve(o, p1)
    assert sorted(len(k[0]) for k in o.kept) == [301, 602, len(p1) - 1]
    o.host_tier.spill(list(o.kept), None)                # the chain in host RAM too, then its 602 point gone
    o.kept = [k for k in o.kept if len(k[0]) != 602]
    o._sweep()
    q = p1[:-1] + [T + 10] + _msg(4, 100) + [E, U] + _msg(5, 100) + [A, T]   # a re-rendered header
    hits = o.prefix_counters["host_hits"]
    cached, s = _serve(o, q)
    assert cached == 602 and o.prefix_counters["host_hits"] == hits + 1
    assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes
    assert set(o.e.snaps) == o.snap_ids
