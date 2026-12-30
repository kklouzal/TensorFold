"""DeepSeek-V4.1 prompt-prefix reuse (families/deepseek_v4/cuda/prefix.py) on CPU: the rank-local slot-state copies
(snapshots in pool pages, forks, host row extents) and the owner's placement rules on a recording engine."""

from types import SimpleNamespace

import pytest

from tensorfold.families.gemma4.sm70.ops import OP_RESTORE
from tensorfold.families.qwen4_exp.cuda import prefixes

torch = pytest.importorskip("torch")


def _target(slots=4, pages=64, layers=3, *, rotorquant=False):
    from tensorfold.families.deepseek_v4.cuda.kernels.mu_packed import PackedLayout
    from tensorfold.families.deepseek_v4.cuda.target import BLOCK, Pool
    ratios = [0] * 21
    for layer in (2, 8, 14):
        ratios[layer] = 2
    ratios[20] = 1
    geometry = SimpleNamespace(compress_ratios=ratios, kv_sources=(2, 8, 14, 20), layers=layers)
    layout = PackedLayout({layer: ratios[layer] for layer in geometry.kv_sources}, BLOCK, rotorquant=rotorquant)
    pool = Pool(geometry, pages, slots, torch.device("cpu"), layout=layout)
    c2 = {layer: SimpleNamespace(partial=torch.zeros(slots, 2, 512), committed=torch.zeros(slots, dtype=torch.int64))
          for layer in (2, 8, 14)}
    history = torch.full((slots, 4), -1, dtype=torch.int64)
    return SimpleNamespace(pool=pool, c2=c2, hash_state=SimpleNamespace(history=history))


def test_native_full_windows_use_real_snapshot_geometry_and_exact_graph_buckets():
    from tensorfold.families.deepseek_v4.cuda.graphs import shape_keys
    from tensorfold.families.deepseek_v4.cuda.prefix import SlotState, full_window_plan

    target = _target(slots=2, pages=1, layers=40, rotorquant=True)
    snapshots = SlotState(target)
    ring_bytes = sum(ring[0].nbytes for ring in target.pool.rings)
    assert snapshots.raw == sum(part.nbytes for part in snapshots._parts(0)) == 2_715_704
    assert snapshots.pages == 50
    layout = target.pool.layout
    assert layout.page_bytes == 54_400 and layout.block_size == 64

    def plan(free, ceiling, keep=None):
        return full_window_plan(free, 1_048_576, ceiling, keep, layout, ring_bytes, len(target.c2),
                                prompt_reserve=3072 << 20, graph_fixed=128 << 20, graph_each=40 << 20)

    def fits(lanes, keep, graphs):
        return (((3072 + 128 + graphs * 40) << 20) + (lanes + keep + 1) * 2_703_360
                + (lanes * 16_384 + 50 * 6 * max(1, keep)) * 54_400)

    exact = fits(17, 17, 45)
    funded = plan(exact, 32)
    assert funded["funded_lanes"] == funded["keep_slots"] == 17
    assert funded["graph_keys"] == shape_keys(17, 1_048_576)
    assert (17, 1_048_576) in funded["graph_keys"]
    assert funded["pool_pages"] == 17 * 16_384 + 102 * 50
    assert plan(exact - 1, 32)["funded_lanes"] == 16

    explicit = plan(fits(1, 0, 1), 1, 0)
    assert (explicit["keep_slots"], explicit["stable_snapshot_points"], explicit["funded_lanes"]) == (0, 6, 1)
    assert plan(fits(1, 12, 1), 1, 12)["keep_slots"] == 12
    with pytest.raises(ValueError, match="cannot fund one"):
        plan(fits(1, 8, 1) - 1, 32)

    # --kv-full-windows N: the lanes share the pool and only N concurrent full windows are funded.
    def shared(free, ceiling, windows):
        return full_window_plan(free, 1_048_576, ceiling, None, layout, ring_bytes, len(target.c2),
                                prompt_reserve=3072 << 20, graph_fixed=128 << 20, graph_each=40 << 20,
                                windows=windows)

    keys16 = len(shape_keys(16, 1_048_576))
    need = fits(16, 16, keys16) - 15 * 16_384 * 54_400
    sixteen = shared(need, 16, 1)
    assert (sixteen["funded_lanes"], sixteen["guaranteed_windows"]) == (16, 1)
    assert sixteen["policy"] == "deepseek-shared-windows-v1"
    assert sixteen["pool_pages"] == 16_384 + 96 * 50
    assert shared(need - 1, 16, 1)["funded_lanes"] == 15
    assert shared(need + 16_384 * 54_400, 16, 2)["guaranteed_windows"] == 2
    assert plan(need, 16)["funded_lanes"] < 16

    draft_graph = lambda lanes: (480 + 8 * lanes) << 20       # no vector is wider than the lanes
    draft_state = lambda slots: slots << 20
    exact = fits(3, 0, 3) + draft_graph(3) + draft_state(4)

    def draft_plan(free):
        return full_window_plan(free, 1_048_576, 32, 0, layout, ring_bytes, len(target.c2),
                                prompt_reserve=3072 << 20, graph_fixed=128 << 20, graph_each=40 << 20,
                                draft_graph_bytes=draft_graph, draft_state_bytes=draft_state)

    funded = draft_plan(exact)
    assert funded["funded_lanes"] == 3 and funded["window_pages_each"] == 16_384
    assert funded["draft_state_bytes"] == draft_state(4)
    assert funded["draft_graph_allowance_bytes"] == draft_graph(3)
    narrower = draft_plan(exact - 1)
    assert narrower["funded_lanes"] == 2 and narrower["draft_graph_allowance_bytes"] == draft_graph(2)
    with pytest.raises(ValueError, match="cannot fund one"):
        draft_plan(fits(1, 0, 1) + draft_graph(1) + draft_state(2) - 1)


def _fill(target, slot, seed):
    g = torch.Generator().manual_seed(seed)
    for ring in target.pool.rings:
        if ring.dtype == torch.uint8:
            ring[slot] = torch.randint(0, 256, ring.shape[1:], dtype=torch.uint8, generator=g)
        else:
            ring[slot] = torch.randn(ring.shape[1:], generator=g).half()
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


@pytest.mark.parametrize("rotorquant,row_bytes,token_bytes", [(False, 1024, 890), (True, 528, 850)])
def test_snapshot_pages_roundtrip_and_fork(rotorquant, row_bytes, token_bytes):
    from tensorfold.families.deepseek_v4.cuda import prefix
    from tensorfold.families.deepseek_v4.cuda.target import window_ring_bytes

    t = _target(rotorquant=rotorquant)
    state = prefix.SlotState(t)
    page = t.pool.layout.page_bytes
    assert t.pool.layout.bytes_per_token == token_bytes and page == token_bytes * 64
    assert window_ring_bytes(rotorquant) == 128 * row_bytes
    assert state.raw == 3 * 128 * row_bytes + 3 * (2 * 512 * 4 + 8) + 32
    assert state.pages == -(-state.raw // page)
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
    latent_bytes = 272 if layout.rotorquant else 288
    for layer in sorted(layout.regions):
        ratio, per, c_off, i_off = layout.regions[layer]
        for off, size in ((c_off, latent_bytes), (i_off, 68)):
            for k in range(first // ratio, end // ratio):
                page = t.pool.owned[slot][k // per]
                at = off + (k % per) * size
                out.append(t.pool.cache[page, at:at + size].clone())
    return out


@pytest.mark.parametrize("rotorquant,token_bytes", [(False, 890), (True, 850)])
def test_host_extents_exact_bytes_and_chain_restore(rotorquant, token_bytes):
    from tensorfold.families.deepseek_v4.cuda import prefix
    from tensorfold.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES
    t = _target(pages=96, rotorquant=rotorquant)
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
    assert prefix.extent_bytes(t.pool.layout, 0, 640) == 640 * token_bytes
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
        self.context = self.context_window = 4096
        self.prompt_rows, self.streams, self.keep_slots = rows, 2, 2
        self.prefix_value_halflife = 120.0
        self.prefix_pin = (30.0, None, 0.25)          # the serving defaults (prefix_pins)
        self.host_per_rank, self.host_slab, self.page_bytes = 0, None, 100
        self.graph_measured_bytes = self.startup_spare_bytes = self.draft_graph_measured_bytes = None
        self.free_device_bytes = lambda: 1 << 30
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


def _serve(o, prompt, reuse=True, reply=None, fed=-1, publish=True):
    """A request through admission, its chunks (keep_before / keep_end as the Decoder calls them) and retirement;
    returns (cached tokens, request) with ``s.chunks`` the chunk starts it computed. ``reply``: the tokens it
    generated, its slot's state holding prompt + reply up to ``fed`` positions past the end (-1: the last reply
    token unfed) when it finishes (``keep_reply``, as ``Decoder.finish`` calls it)."""
    from tensorfold.families.deepseek_v4.cuda.prefix import chunk_end
    s = SimpleNamespace(prompt=list(prompt), count=4, draft=True)
    o.place(s, o._cap(len(prompt) + 4), reuse, publish=publish)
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
    if reply is not None:
        s.out, s.error = list(reply), None
        s.fed = len(prompt) + len(reply) + fed
        o.keep_reply(s)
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
    assert {len(k[0]) for k in o.kept} == {199, 202}        # the 64-row cap's splits keep none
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


@pytest.mark.parametrize("outcome", ("text-finished", "vision-finished", "vision-cancelled"))
def test_decoder_finish_releases_uncached_slot(outcome):
    from tensorfold.families.deepseek_v4.cuda.engine import Decoder, DS41Engine, OP_ATTACH, OP_DETACH

    engine = _Engine(pages=16)
    engine._draft_verify = None
    engine.target = _target(pages=16)
    engine.target.reset_slot = lambda slot: None
    pool = engine.target.pool
    engine.page_bytes = pool.layout.page_bytes
    engine.budget = pool.pages * engine.page_bytes
    engine.token_bytes = pool.token_bytes()
    slot_pages, tower_frees = {}, []
    engine.slot_pages = SimpleNamespace(set=lambda slot, pages: slot_pages.__setitem__(slot, tuple(pages)))
    engine.tower_free = lambda handles: tower_frees.append(tuple(handles))
    record = engine.announce

    def announce(op, slot, capacity=0):
        record(op, slot, capacity)
        if op == OP_ATTACH:
            DS41Engine._attach(engine, slot, capacity)
        else:
            assert op == OP_DETACH
            DS41Engine._detach(engine, slot)

    engine.announce = announce
    decoder = object.__new__(Decoder)
    decoder.e, decoder.streams, decoder.filling, decoder._broken, decoder.memory_waits = engine, {}, [], None, 0
    decoder.device_free_min = None
    decoder.paused, decoder.finishing = {}, None
    decoder._init_prefix(engine, None)
    vision = outcome.startswith("vision")
    stream = SimpleNamespace(sid=7, prompt=list(range(1, 150)), count=4, draft=False,
                             vision=object() if vision else None, encoded={0: 11} if vision else {},
                             encoding=(1, 13) if vision else None)
    capacity = decoder._cap(len(stream.prompt) + stream.count)
    decoder.place(stream, capacity, reuse=False)
    state, slot = stream.st, stream.slot
    assert stream.cached == 0 and state.capacity == capacity
    assert decoder.held == engine.slot_bytes(capacity) > 0
    assert slot_pages[slot] == tuple(pool.owned[slot]) and pool.owned[slot]
    if vision:
        decoder.filling.append(stream)
    else:
        decoder.streams[stream.sid] = stream
    if outcome == "vision-cancelled":
        assert decoder.cancel([stream]) == [stream]
        assert stream.done and stream.st is state and slot in pool.owned
        assert tower_frees == [(11, 13)]

    decoder.finish([stream])
    decoder.retain_finished([stream])

    assert decoder.live() == 0 and decoder.broken is None
    assert stream.st is None and stream.slot is None
    assert state.capacity == decoder.held == 0
    assert tower_frees == ([(11, 13)] if vision else [])
    assert not stream.encoded and stream.encoding is None
    assert list(engine.ops) == [(OP_ATTACH, slot, capacity, 0), (OP_DETACH, slot, 0, 0)]
    assert not pool.owned and len(pool.free) == pool.pages and slot_pages[slot] == ()
    assert sum(free is state for free in decoder.free) == 1
    assert decoder.usage()["kv"]["free_tokens_estimate"] == pool.pages * 64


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
    assert chunk_end([300, 900], 0, 1000) == 300 and chunk_end([300, 900], 300, 1000) == 900
    # The rows before a split or the prompt's end: 64 at a time while they are fewer than the lattice experts' fewest.
    assert [chunk_end([300, 900], start, 1000) for start in (900, 964)] == [964, 1000]
    assert [chunk_end([300], start, 1000) for start in (172, 173, 237)] == [300, 237, 300]
    assert chunk_end([], 0, 64) == 64 and chunk_end([], 0, 65) == 64 and chunk_end([], 64, 65) == 65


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
    assert _cold_chunks(p2) == [0, 301, n1, n1 + 281]                      # early message points all split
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


def _toy_rerendered(ids):
    """``prompts_v41.rerendered_header`` over the toy controls (no tools token in toy prompts)."""
    return len(ids) - 1 if len(ids) >= 3 and ids[-2] == A and ids[-1] == T else None


def test_owner_thinking_turn_without_tools_resumes_at_its_rerendered_header():
    """The measured 3-turn session: a cold 20K-token first turn of one user message. Its next turn re-renders the
    generation header's <think> as </think> (thinking without tools), so it shares n - 1 ids: the n - 1 split keeps
    the state there (one extra one-row forward), and the turn resumes at n - 1, not at its start."""
    def points(ids):                     # _toy_points with T + 10 as </think>
        return [p for p in range(1, len(ids)) if ids[p] == U or (p >= 2 and ids[p - 2] == A and ids[p - 1] in (T, T + 10))]

    def session(rerendered):
        o = _owner(rows=8192)
        o.e.context, o.e.budget, o.keep, o.points, o.rerendered = 1 << 16, 10 ** 8, 64, points, rerendered
        p1 = [1, U] + _msg(1, 20308) + [A, T]                                 # 20,312 tokens
        n1 = len(p1)
        c1, s1 = _serve(o, p1, reply=_msg(2, 200))
        p2 = p1[:-1] + [T + 10] + _msg(3, 60) + [E, U] + _msg(4, 36) + [A, T]  # 20,412: </think>, reply, new user
        c2, s2 = _serve(o, p2, reply=_msg(5, 200))
        p3 = p2[:-1] + [T + 10] + _msg(6, 7) + [E, U] + [7, A, T]            # 20,424
        c3, s3 = _serve(o, p3)
        assert (n1, len(p2), len(p3)) == (20312, 20412, 20424)
        assert s3.chunks == [c3, c3 + 64]                                     # 112 or 113 rows, in steps of 64
        assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes
        assert set(o.e.snaps) == o.snap_ids
        return (c1, c2, c3), (s1.chunks, s2.chunks)

    # without it: no message point below the first turn's end
    cached, chunks = session(None)
    assert cached == (0, 0, 20312) and chunks == ([0, 8192, 16384], [0, 8192, 16384, 20312, 20376])
    cached, chunks = session(_toy_rerendered)
    # turn 2 resumes at n1 - 1; its own n - 1 is under MIN_CHUNK past that start (no split), so turn 3 resumes at
    # turn 1's n - 1 (turn 2's split at 20,312 is gone: its chunk starts at 20,311)
    assert cached == (0, 20311, 20311) and chunks == ([0, 8192, 16384, 20311], [20311, 20375])


def test_owner_gated_continuation_resumes_the_reply_and_keeps_nothing():
    """D-ST9: a thinking-budget / required-tool continuation (``cache_prompt`` False: the request's prompt + its reply
    so far + forced tokens) resumes the first run's kept reply end instead of prefilling everything cold, and keeps
    no point of its own; the request's own points stay."""
    o = _owner(rows=8192)
    o.e.context, o.e.budget, o.keep, o.points = 1 << 16, 10 ** 8, 64, _toy_points
    p = [1] + _msg(1, 300) + [U] + _msg(2, 3000) + [A, T]
    reply = _msg(3, 500)
    _serve(o, p, reply=reply)                                   # the first run, cut by the gate
    before = sorted(len(k[0]) for k in o.kept)
    assert len(p) + len(reply) - 1 in before                     # its reply end
    forced = [T + 10, 5, 6]                                     # e.g. a forced </think>
    cached, s = _serve(o, p + reply + forced, publish=False)
    assert cached == len(p) + len(reply) - 1 and s.chunks == [cached] and not s.keep_end and not s.stops
    assert sorted(len(k[0]) for k in o.kept) == before           # nothing kept, nothing dropped
    assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes
    assert set(o.e.snaps) == o.snap_ids
    # the old path (no reuse at all) prefilled the whole prompt + reply cold
    assert _serve(o, p + reply + forced, reuse=False)[0] == 0


def test_engine_continuation_drafts_and_resumes_without_publishing():
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    engine = DS41Engine.__new__(DS41Engine)
    calls = []
    engine.rank, engine.vocab, engine.context, engine._closed, engine.tower = 0, 1000, 4096, False, None
    engine.scheduler = SimpleNamespace(submit=lambda *a, **k: calls.append((a, k)) or {})
    engine.generate([1, 2, 3], 4, None, lambda new: False)
    engine.generate([1, 2, 3], 4, None, lambda new: False, cache_prompt=False)
    engine.generate([1, 2, 3], 4, None, lambda new: False, draft=False)
    assert [(a[3], k["publish"]) for a, k in calls] == [(True, True), (True, False), (False, True)]


def test_chunk_splits_rerendered_header():
    from tensorfold.families.deepseek_v4.cuda.prefix import MIN_CHUNK, chunk_splits
    assert chunk_splits([], 0, 1000, 8192, 999) == [999]
    assert chunk_splits([300], 0, 1000, 8192, 999) == [300, 999]
    assert chunk_splits([300], 0, 300 + MIN_CHUNK, 8192, 299 + MIN_CHUNK) == [300]   # under MIN_CHUNK: no split
    assert chunk_splits([], 0, 20000, 8192, 19999) == [8192, 16384, 19999]
    assert chunk_splits([], 19999, 20000, 8192, 19999) == []                         # resumed there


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
    assert all(len(k[0]) <= 602 or list(k[0][:len(p3) - 80]) == p3[:len(p3) - 80] for k in o.kept)


def _host_owner(mib=64):
    """An owner with the DeepSeek host tier over a real page layout (slab copies are the ranks' work: stubbed)."""
    from tensorfold.families.deepseek_v4.cuda.prefix import HostArena, PrefixOwner

    class Owner(PrefixOwner):
        broken = None

    o = Owner()
    o.e, o.streams, o.filling = _Engine(8192, pages=4000), {}, []
    o.e.context = 1 << 16
    o.e.layout = _target().pool.layout
    o.e.host_per_rank = mib << 20
    o.e.host_slab = HostArena.of(torch.empty(mib << 20, dtype=torch.uint8))     # never read: no memory behind it
    o._init_prefix(o.e, _toy_points)
    return o


def _age(o, seconds):
    """Advance the owner's prefix value clock (an injected clock, started at the real one) by ``seconds``."""
    now = o.prefix_index.clock() + seconds
    o.prefix_index.clock = lambda: now


def test_an_admission_records_its_host_entries_and_the_time_their_walks_took():
    from tensorfold.cuda.memory_gate import NoRoom
    o = _host_owner()
    _cached, s = _serve(o, [1] + _msg(1, 300) + [A, T])
    assert s.admission == {"image": False, "host_entries": 0, "host_scan_s": s.admission["host_scan_s"]}
    assert 0 < s.admission["host_scan_s"] <= round(o.host_tier.scan_s, 6)
    held = SimpleNamespace(prompt=[1] + _msg(2, 300) + [A, T], count=4, draft=True, vision=object())
    free, o.free = o.free, []
    o._busy = lambda: {id(st) for st in o.slots}
    with pytest.raises(NoRoom):                          # held: every slot busy
        o.place(held, 512, True)
    first = held.admission["host_scan_s"]
    o.free = free
    del o._busy
    o.place(held, 512, True)
    assert held.admission["image"] and held.admission["host_scan_s"] > first       # both attempts', as ``admit_s``
    none = _owner()
    assert _serve(none, [1] + _msg(1, 300) + [A, T])[1].admission == {"image": False}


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
        _age(o, 60.0)                                                        # a minute apart: p3's chain ages out
        _serve(o, [1] + _msg(100 + i, 2500) + [U] + _msg(200 + i, 300) + [A, T])
    assert all(len(k[0]) < 1000 or list(k[0][:20]) != p3[:20] for k in o.kept)    # p3's chain left VRAM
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
        _age(o, 60.0)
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


def test_owner_keeps_points_at_messages_and_every_eighth_cap():
    """A 20K-token message splits its chunks at the 8192-row cap without keeping a point there; a longer one keeps the
    cap POINT_ROWS past the last point. A resume at any point computes exactly the chunks its cold prefill computes."""
    from tensorfold.families.deepseek_v4.cuda.prefix import POINT_ROWS
    o = _owner(rows=8192)
    o.e.context, o.e.budget, o.keep, o.points = 1 << 18, 10 ** 8, 64, _toy_points
    system = [1] + _msg(1, 300)
    p1 = system + [U] + _msg(2, 20000) + [A, T]
    _, s = _serve(o, p1)
    assert s.chunks == [0, 301, 301 + 8192, 301 + 2 * 8192] == _cold_chunks(p1) and s.whole == (301,)
    assert sorted(len(k[0]) for k in o.kept) == [301, len(p1) - 1]
    p2 = system + [U] + _msg(3, 150000) + [A, T]
    cached, s = _serve(o, p2)
    assert cached == 301 and s.chunks == _cold_chunks(p2)[1:]
    assert s.whole == (301 + POINT_ROWS, 301 + 2 * POINT_ROWS)
    # an edit inside the long message (or the same prompt after a cancelled fill) resumes at the point below it
    p3 = p2[:100000] + [5] + p2[100001:]
    cached, s = _serve(o, p3)
    assert cached == 301 + POINT_ROWS and s.chunks == [c for c in _cold_chunks(p3) if c >= cached]
    assert s.whole == (301 + 2 * POINT_ROWS,)
    _, s = _serve(o, p2, reuse=False)                    # nothing is kept: only the prompt's end needs its state
    assert s.whole == () and s.chunks == _cold_chunks(p2)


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
                assert any(list(k[0]) == c[:last] for k in o.kept), (turn, i)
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


def test_an_exact_repeat_whose_end_only_the_host_holds_restores_it_below_min_gain(monkeypatch):
    """Live L8/L17: a prompt's exact end in host RAM only (a restart, then its chain resumed in place below its end)
    and a VRAM point 22 tokens below it: the exact repeat restores the end from host RAM (no prompt row, the end's
    logits), though it saves less than MIN_GAIN (Gemma 4's tier does not: tests/test_gemma4_sm70_prefix.py)."""
    from tensorfold.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    o = _host_owner()
    p1 = [1] + _msg(1, 300) + [U] + _msg(2, 300) + [U] + _msg(3, 20) + [A, T]
    _serve(o, p1)
    assert sorted(len(k[0]) for k in o.kept) == [301, 602, len(p1) - 1]
    o.host_tier.spill(list(o.kept), None)                # the chain in host RAM too, then its exact end gone
    o.kept = [k for k in o.kept if not k[2].get("exact")]
    o._sweep()
    hits = o.prefix_counters["host_hits"]
    cached, s = _serve(o, p1)
    assert cached == len(p1) and s.chunks == [] and o.prefix_counters["host_hits"] == hits + 1
    assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes
    assert set(o.e.snaps) == o.snap_ids


def test_decoder_usage_splits_reserved_cached_and_free_pool():
    from tensorfold.families.deepseek_v4.cuda.engine import Decoder

    page, per_token = 54_400, 850
    engine = SimpleNamespace(budget=100 * page, token_bytes=per_token, context=1_048_576, context_window=1_048_576,
                             slot_bytes=lambda capacity: -(-capacity // 64) * page,
                             graph_measured_bytes=500 << 20, startup_spare_bytes=4 << 30,
                             draft_graph_measured_bytes=700 << 20)
    decoder = object.__new__(Decoder)
    decoder.e, decoder.memory_waits, decoder.device_free_min = engine, 3, 2 << 30
    # 10 pages reserved; a 436-token prompt and 64 reply tokens: context 500 (``pos`` stops at the prompt end)
    live = SimpleNamespace(st=SimpleNamespace(capacity=640), pos=436, out=[7] * 64)
    filling = SimpleNamespace(st=SimpleNamespace(capacity=1280), pos=64, out=[])  # 20 pages, 64 prompt rows
    decoder.streams, decoder.filling = {1: live}, [filling, SimpleNamespace(st=None, pos=0)]
    decoder.held = 30 * page + 45 * page                                  # live slots + idle chains/snapshots
    decoder.prefix_usage = lambda: {"entries": 0}
    kv = decoder.usage()["kv"]
    assert kv["pool_tokens"] == 6400 and kv["reserved_tokens"] == 30 * 64
    assert kv["prefix_cache_tokens"] == 45 * 64 and kv["free_tokens"] == 25 * 64
    assert kv["available_tokens"] == kv["free_tokens_estimate"] == kv["max_request_tokens"] == 70 * 64
    assert kv["context_tokens"] == 564 and kv["usage_ratio"] == 0.3
    usage = decoder.usage()
    assert (usage["memory_waits"], usage["memory_stops"]) == (3, 0)
    assert kv["memory"] == {"graph_measured_bytes": 500 << 20, "draft_graph_measured_bytes": 700 << 20,
                            "startup_spare_bytes": 4 << 30,
                            "device_free_min_bytes": 2 << 30}


def test_verify_captures_are_charged_against_their_allowance(monkeypatch):
    """The allowance check charges the verifier's buffers, captures and eager warm-up, less its funded state."""
    import torch

    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    free = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free.pop(0), 32 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    e = object.__new__(DS41Engine)
    e.rank, e._draft_graph_budget = 1, 1000 << 20
    e._draft_verify = SimpleNamespace(capture=lambda: None, shapes=(), capture_bytes=[])
    e._warm_draft_eager = lambda: None
    gib = 1 << 30
    # 10 GiB free before the verifier; its buffers took 200 MiB + 50 MiB state, then captures 400 MiB.
    free[:] = [10 * gib - (250 << 20), 10 * gib - (650 << 20)]
    e._capture_draft_graphs(1 << 30, 10 * gib, 50 << 20)
    assert e.draft_graph_measured_bytes == 600 << 20
    # Captures of 801 MiB: 1001 MiB in all > the 1000 MiB allowance.
    free[:] = [10 * gib - (250 << 20), 10 * gib - (1051 << 20)]
    with pytest.raises(RuntimeError, match="verify captures took 1001 MiB"):
        e._capture_draft_graphs(1 << 30, 10 * gib, 50 << 20)


def test_decoder_usage_counts_live_slots_snapshots_as_reserved():
    """Snapshots kept on a live stream's slot are not evictable (``prefixes.evict`` skips busy slots), so they are
    reserved, not prefix cache; an idle chain's snapshots stay cache."""
    from tensorfold.families.deepseek_v4.cuda.engine import Decoder

    page, per_token = 54_400, 850
    engine = SimpleNamespace(budget=100 * page, token_bytes=per_token, context=1_048_576, context_window=1_048_576,
                             slot_bytes=lambda capacity: -(-capacity // 64) * page,
                             graph_measured_bytes=500 << 20, startup_spare_bytes=4 << 30,
                             draft_graph_measured_bytes=700 << 20)
    decoder = object.__new__(Decoder)
    decoder.e, decoder.memory_waits, decoder.snap_bytes, decoder.device_free_min = engine, 0, 2 * page, None
    busy, idle = SimpleNamespace(capacity=640), SimpleNamespace(capacity=640)
    decoder.streams, decoder.filling = {1: SimpleNamespace(st=busy, pos=100, out=[])}, []
    end = {"state": {"sid": 2}}
    decoder.kept = [([1], busy, {"sid": 1, "prompt_end": end}, None), ([2], idle, {"sid": 3}, None)]
    decoder.held = 10 * page + 10 * page + 3 * 2 * page          # two slots + three snapshots
    decoder.prefix_usage = lambda: {"entries": 2}
    kv = decoder.usage()["kv"]
    assert kv["reserved_tokens"] == (10 + 4) * 64                  # the live slot and its two snapshots
    assert kv["prefix_cache_tokens"] == (10 + 2) * 64              # the idle chain's slot and snapshot
    assert kv["available_tokens"] == 86 * 64 and kv["free_tokens"] == 74 * 64


def test_wanted_points_early_ladder_and_tail():
    from tensorfold.families.deepseek_v4.cuda.prefix import (EARLY_POINTS, EARLY_ROWS, MIN_CHUNK, TAIL_POINTS,
                                                             chunk_splits, wanted_points)
    points = list(range(300, 40000, 1000))                       # a message every 1000 tokens
    wanted = wanted_points(points, 50000)
    assert wanted[:EARLY_POINTS] == points[:EARLY_POINTS]        # the first several message points, then the tail
    assert wanted[EARLY_POINTS:] == points[-TAIL_POINTS:]
    assert len(wanted) == EARLY_POINTS + TAIL_POINTS
    close = [300, 400, 700, 800]                                 # MIN_CHUNK apart: 400 and 800 are too close
    assert wanted_points(close + [5000], 6000)[:2] == [300, 700]
    assert wanted_points([EARLY_ROWS + 1, EARLY_ROWS + 5000], 60000) == [EARLY_ROWS + 1, EARLY_ROWS + 5000]
    assert all(b - a >= MIN_CHUNK for a, b in zip(wanted, wanted[1:]))
    # independent of where a request resumes: a resume at a split computes the cold splits past it
    cold = chunk_splits(points, 0, 50000, 8192)
    for split in cold:
        assert chunk_splits(points, split, 50000, 8192) == [b for b in cold if b > split]


def test_owner_keeps_early_message_points_and_a_fork_protects_the_shared_preamble():
    """A sub-agent session shares a long preamble (several messages) with an earlier one: it forks at the last shared
    message boundary, not at the system prompt's end, and that point stays kept after the first chain moves on (every
turn of either chain reuses it: its value grows)."""
    o = _owner(rows=8192)
    o.e.context, o.e.budget, o.points = 1 << 16, 10 ** 8, _toy_points
    preamble = [1] + _msg(1, 300) + [U] + _msg(2, 2000) + [U] + _msg(3, 3000)      # system, tools, instructions
    shared = len(preamble)
    a = preamble + [U] + _msg(4, 600) + [A, T]
    _serve(o, a)
    assert {301, 2302, shared} <= {len(k[0]) for k in o.kept}
    b = preamble + [U] + _msg(5, 700) + [A, T]
    cached, _ = _serve(o, b)
    assert cached == shared
    point = next(k for k in o.kept if len(k[0]) == shared and list(k[0]) == preamble)
    assert o.prefix_index.refs(point[0]) == 1                  # one fork copied it
    for turn in range(3):                                       # chain a moves on; its early points age
        a = a + _msg(10 + turn, 300) + [E, U] + _msg(20 + turn, 300) + [A, T]
        _serve(o, a)
    assert any(list(k[0]) == preamble for k in o.kept)              # each of a's turns reused it too: it stays
    assert _serve(o, preamble + [U] + _msg(6, 500) + [A, T])[0] == shared
    assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes
    assert set(o.e.snaps) == o.snap_ids


def test_owner_forks_a_shared_preamble_into_the_slot_a_cold_placement_would_evict(monkeypatch):
    """Every slot keeps a chain and the preamble's chain is too long to resume in place: the new session's request
    spills and evicts the cheapest idle chain (what the cold path evicts) and forks the preamble into that slot; the
    victim's spill is announced before the copy that overwrites its rows, and the page ledger stays exact."""
    from tensorfold.families.gemma4.sm70 import prefix_host
    from tensorfold.families.gemma4.sm70.ops import OP_COPY, OP_HSPILL
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)   # the ranks' copies
    o = _host_owner()
    preamble = [1] + _msg(1, 300) + [U] + _msg(2, 1200)
    _serve(o, preamble + [U] + _msg(3, 5000) + [A, T])
    source = next(k[1] for k in o.kept if list(k[0]) == preamble)
    for i in range(len(o.slots) - 1):
        _age(o, 1.0)
        _serve(o, [1] + _msg(100 + i, 300 + 100 * i) + [U] + _msg(200 + i, 200) + [A, T])
    victim = next(k[1] for k in o.kept if len(k[0]) == 503)              # the cheapest idle chain
    assert not o.free and prefixes._idle(o, o._busy())[1] is victim
    chain = sorted(len(k[0]) for k in o.kept if k[1] is source)
    ops, forks = len(o.e.ops), o.prefix_counters["fork_hits"]
    cached, _ = _serve(o, preamble + [U] + _msg(9, 400) + [A, T])
    assert cached == len(preamble) and o.prefix_counters["fork_hits"] == forks + 1
    new = [x[0] for x in o.e.ops[ops:]]
    copy = new.index(OP_COPY)
    assert OP_HSPILL in new[:copy] and o.e.ops[ops + copy][1:3] == (source.index, victim.index)
    assert sorted(len(k[0]) for k in o.kept if k[1] is source) == chain         # the source chain stays whole
    assert any(len(ids) == 503 for e in o.host_tier.entries for ids, _ in e["points"])    # the victim spilled
    assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes
    assert set(o.e.snaps) == o.snap_ids


@pytest.mark.parametrize("fed", (-1, 0))
def test_owner_resumes_a_next_turn_at_the_previous_reply_end(fed):
    """A finished request keeps its reply end; a next turn that re-renders the reply's tokens resumes past them (the
    last reply token's state included when it was fed); one whose rendering differs falls back to the prompt end."""
    from tensorfold.families.deepseek_v4.cuda.prefix import state_at
    o = _owner(rows=8192)
    o.e.context, o.e.budget, o.points = 1 << 16, 10 ** 8, _toy_points
    p1 = [1] + _msg(1, 300) + [U] + _msg(2, 300) + [A, T]
    reply = _msg(3, 120) + [E]
    _serve(o, p1, reply=reply, fed=fed)
    end = len(p1) + len(reply)
    point = next(k for k in o.kept if len(k[0]) == end - 1)
    assert state_at(point[2]) == end + fed and o.e.snaps[point[2]["sid"]] == end + fed
    p2 = p1 + reply + [U] + _msg(4, 200) + [A, T]
    cached, s = _serve(o, p2)
    assert cached == end + fed and _restored(o) == end + fed
    assert s.chunks[0] == cached
    restore = [x for x in o.e.ops if x[0] == OP_RESTORE][-1]
    assert restore[3] == 1 and restore[1] == s.slot      # its own slot's point: the draft ring stays valid
    # a re-rendered reply (reasoning dropped): token comparison fails past the prompt; the prompt end serves
    o2 = _owner(rows=8192)
    o2.e.context, o2.e.budget, o2.points = 1 << 16, 10 ** 8, _toy_points
    _serve(o2, p1, reply=reply, fed=fed)
    p3 = p1 + _msg(7, 50) + [E, U] + _msg(4, 200) + [A, T]
    assert _serve(o2, p3)[0] == len(p1)
    assert o2.held == sum(o2._bytes(st) for st in o2.slots) + len(o2.snap_ids) * o2.snap_bytes


def test_owner_keeps_no_reply_end_without_an_exact_state():
    o = _owner(rows=8192)
    o.e.context, o.e.budget, o.points = 1 << 16, 10 ** 8, _toy_points
    p1 = [1] + _msg(1, 300) + [U] + _msg(2, 300) + [A, T]
    lengths = lambda: sorted(len(k[0]) for k in o.kept)
    _serve(o, p1)
    before = lengths()
    for fed in (1, -2):                                         # rows past the reply, or a token short: no point
        _serve(o, p1, reply=_msg(3, 20), fed=fed)
        assert lengths() == before
    _serve(o, p1, reply=[5])                                    # a one-token reply: the prompt end serves
    assert lengths() == before


def test_owner_keeps_the_last_three_message_points():
    o = _owner(rows=8192)
    o.e.context, o.e.budget, o.points = 1 << 16, 10 ** 8, _toy_points
    p = [1] + _msg(1, 300)
    for i in range(12):                                        # 12 messages past the early region's 8 points
        p = p + [U] + _msg(10 + i, 4000 if i < 9 else 400)
    p = p + [A, T]
    _serve(o, p)
    marks = [m for m in _toy_points(p) if m < len(p)]
    kept = {len(k[0]) for k in o.kept}
    assert set(marks[-3:]) <= kept


def test_generate_validates_and_hashes_compact_prompt_ids_as_the_list():
    """``prompt_ids`` (the server's compact copy) gives the scheduler the same int64 values, hence the same prefix
    hash chain and compact ids bit for bit, and refuses the same prompts with the same error."""
    import gc
    import random
    from array import array

    import numpy as np

    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine
    from tensorfold.families.qwen4_exp.cuda.prefix_index import PromptHash

    seen = []

    def submit(prompt, *args, prompt_values=None, **options):
        seen.append((prompt, prompt_values))
        return {}

    engine = SimpleNamespace(rank=0, tower=None, vocab=129_280, context=1 << 20, _closed=False,
                             scheduler=SimpleNamespace(submit=submit))
    rng = random.Random(3)
    prompt = [0, 129_279] + [rng.randrange(129_280) for _ in range(5_000)]
    for compact in (None, array("i", prompt)):
        DS41Engine.generate(engine, prompt, 8, None, lambda new: False, prompt_ids=compact)
    (first, plain), (second, packed) = seen
    assert type(first) is type(second) is tuple and first == second == tuple(prompt)     # the Stream's one tuple
    assert not gc.is_tracked(first)                                      # ints only: never walked by the collector
    DS41Engine.generate(engine, first, 8, None, lambda new: False)
    assert seen.pop()[0] is first                                        # a tuple is passed on, never copied
    assert plain.dtype == packed.dtype == np.int64 and plain.tobytes() == packed.tobytes()
    a, b = PromptHash(prompt, plain), PromptHash(prompt, packed)
    assert a.chain == b.chain and a.ids == b.ids
    refused = "DeepSeek-V4.1 needs a nonempty list of in-vocabulary prompt token IDs"
    for bad in ([*prompt, 129_280], [-1, *prompt]):
        for compact in (None, array("i", bad)):
            with pytest.raises(ValueError, match=refused):
                DS41Engine.generate(engine, bad, 8, None, lambda new: False, prompt_ids=compact)
    for wrong in (array("i", prompt[:-1]), array("q", prompt), tuple(prompt), list(prompt)):
        with pytest.raises(ValueError, match="prompt_ids"):
            DS41Engine.generate(engine, prompt, 8, None, lambda new: False, prompt_ids=wrong)
    assert len(seen) == 2


def test_retirement_releases_the_prompt_list_and_keeps_and_resumes_as_before():
    """``retain_finished`` keeps the reply end and retires the slot as before, then the prefix index lets go of the
    request's prompt list (its entry keeps the compact ids): the next turns resume exactly where they did."""
    import gc

    from tensorfold.families.deepseek_v4.cuda.engine import Decoder

    def turn(o, prompt, reply, release, kind):
        s = SimpleNamespace(prompt=kind(prompt), count=4, draft=True, vision=None, publish=True)
        o.prepare_prompt(s)                                  # on the submitting thread, as Scheduler.submit
        cached, _ = _serve_placed(o, s)
        s.out, s.error, s.owed = list(reply), None, []
        s.fed = len(prompt) + len(reply) - 1
        if release:
            Decoder.retain_finished(o, [s])
        else:                                                # the retirement before release existed
            o.keep_reply(s)
            o.retire_slot(s)
        return cached, s

    runs = []
    for release, kind in ((False, list), (True, list), (True, tuple)):   # a tuple: DS41Engine.generate's Stream prompt
        o = _owner()
        o._broken = None
        prompt, got = list(range(1, 201)), []
        for n in range(4):
            reply = [300 + n, 301 + n, 302 + n]
            cached, s = turn(o, prompt, reply, release, kind)
            got.append((cached, sorted(len(k[0]) for k in o.kept)))
            held = [h for h in o.prefix_index._prompts.values() if h.tokens is s.prompt]
            assert bool(held) is not release
            if release:
                assert all(r is s or r is vars(s) for r in gc.get_referrers(s.prompt))      # the request only
            prompt = prompt + reply + [400 + n, 401 + n]
        runs.append(got)
    assert runs[0] == runs[1] == runs[2] and runs[1][-1][0] > 200


def _serve_placed(o, s):
    """``_serve``'s admission and chunks for a request ``prepare_prompt`` already hashed."""
    from tensorfold.families.deepseek_v4.cuda.prefix import chunk_end
    o.place(s, o._cap(len(s.prompt) + 4), True)
    cached = s.cached
    if s.head is None:
        o.filling.append(s)
        start = s.pos
        while start < len(s.prompt):
            o.keep_before(s, start)
            start = chunk_end(s.bounds, start, len(s.prompt))
        o.filling.remove(s)
        if s.keep_end:
            o.keep_end(s, _Head())
    return cached, s
