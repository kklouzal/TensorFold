"""Regressions from the DeepSeek-V4.1 TP8 production prefix cache (2026-11-29), on the CPU recording engine of
test_deepseek_v41_prefix: placement must never lose the point it resumes, and lookups must stay O(points)."""

from array import array
from types import SimpleNamespace

import pytest

from providerone.families.deepseek_v4.cuda.prefix import chunk_end
from tests.test_deepseek_v41_prefix import OP_RESTORE, U, A, T, _Head, _msg

torch = pytest.importorskip("torch")

MIB = 1 << 20


def _restores_live_snapshots(o):
    """Every OP_RESTORE named a live snapshot, and every kept point (and kept end) references one."""
    for _ids, _st, snap, _tail in o.kept:
        assert snap["sid"] in o.snap_ids and snap["sid"] in o.e.snaps
        end = snap.get("prompt_end")
        assert end is None or end["state"]["sid"] in o.snap_ids
    assert not getattr(o.e, "dead_restores", ())


def _checked(o):
    """Record OP_RESTOREs of snapshots the engine no longer holds (the ranks' ``KeyError: ('snap', sid)``)."""
    announce, o.e.dead_restores = o.e.announce, []

    def checked(op, a=0, b=0, c=0, d=0, ids=()):
        if op == OP_RESTORE and b not in o.e.snaps:
            o.e.dead_restores.append(b)
        return announce(op, a, b, c, d, ids)
    o.e.announce = checked
    return o


def test_a_host_restored_point_is_never_evicted_by_its_own_keep(monkeypatch):
    """Production ``KeyError: ('snap', 340)`` / ``('snap', 104)`` in OP_RESTORE: ``_restore_host`` keeps the
    restored point with ``remember`` before ``place`` restores its snapshot; at the points cap that keep evicted
    the least valuable point, which can be the restored point itself (a fresh node: weight 1, while warm points
    carry reuse counts), and ``_sweep`` then dropped the snapshot the admission restores."""
    from tests.test_deepseek_v41_prefix import _host_owner, _serve
    from providerone.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    o = _checked(_host_owner())
    p1 = [1] + _msg(1, 300) + [U] + _msg(2, 300) + [A, T]
    _serve(o, p1)
    point = next(k for k in o.kept if len(k[0]) == 301)
    o.host_tier.spill([point], None)                     # its 301-token message point in host RAM only
    o.kept = []
    o._sweep()
    for slot in o.slots:
        if slot.capacity:
            o._release(slot)
    o.free[:] = reversed(o.slots)
    warm = [7] + _msg(3, 3000) + [U] + _msg(4, 3000) + [A, T]
    for _ in range(3):                                   # a warm chain: reuse counts, longer points
        _serve(o, warm)
    o.keep = len(o.kept)                                 # the cap is full
    q = p1[:301] + _msg(5, 200) + [A, T]
    hits = o.prefix_counters["host_hits"]
    cached, s = _serve(o, q)
    _restores_live_snapshots(o)
    assert o.prefix_counters["host_hits"] == hits + 1 and cached == 301
    assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes
    assert set(o.e.snaps) == o.snap_ids


def test_arena_layout_keeps_room_for_a_long_chain(monkeypatch):
    """Production: the ~680K-token conversation (~580 MB/rank of rows) never survived in the 2 GiB/rank host tier
    (cached=0 after its VRAM chain was evicted; not in the shutdown image). A spill is one contiguous run inside one
    pinned chunk; chunks grown at the smallest size for many small spills (256 MiB x 4, then 512 x 2) left no chunk
    that a long chain's run fits, for the life of the process (and the image replays the chunk layout). The layout
    (pinned whole at startup) doubles the pinned total (each chunk at least what is pinned): the largest chunk is
    at least half the capacity, so any run up to half of it can be placed."""
    from tests.test_deepseek_v41_prefix import _target
    from tests.test_ds41_host_persist import _Rig
    from providerone.families.deepseek_v4.cuda.prefix import extent_bytes
    rig = _Rig(monkeypatch, cap=64 * MIB, chunk=4 * MIB, target=_target(pages=1200, rotorquant=True))
    rig.owner.e.context = 1 << 20
    layout = rig.target.pool.layout
    rows_for = lambda mib: next(r for r in range(64, 1 << 20, 64) if extent_bytes(layout, 0, r) >= mib * MIB)
    small = rows_for(1)
    for i in range(10):                                 # small chains: a 4 MiB chunk each at the old sizes
        rig.spill(rig.chain(small, 10 * i, base=10_000 * i))
    big = rows_for(20)
    assert big < rig.target.pool.pages * 64 - 64
    skipped = rig.tier.counters["spill_skipped"]
    rig.spill(rig.chain(big, 99, base=900_000))
    chunks = [t.numel() >> 20 for _, t in rig.arena.chunks]
    assert rig.tier.counters["spill_skipped"] == skipped, chunks
    assert any(max(len(p[0]) for p in e["points"]) == big for e in rig.tier.entries)
    assert max(chunks) * 2 >= sum(chunks), chunks
    assert all(c & (c - 1) == 0 for c in chunks), chunks          # powers of two (the pinned allocator's sizes)


def test_admission_lookup_hashes_only_the_new_prompt(monkeypatch):
    """Production lookup_us p50 73 ms / p99 413 ms on the scheduler thread: kept points cut from a prompt, their
    host-tier copies (``list(ids)``: new identities) and restored points were each keyed by a token comparison
    against recent prompts or a full rehash (~24 ms per 680K tokens), a resume in place compared every chain point
    with the resumed one (two slice comparisons each, ~20 ms per 680K tokens), and the chosen candidate was
    verified again by each of an admission's lookups. Now keys come from the request's hashed prompt (``share``),
    host entries share the kept lists, a slot's chain points are prefixes by invariant, and a verification is
    remembered: an admission over 100 kept points and 72 host entries of a 680K-token conversation hashes the new
    prompt once and compares its tokens with one candidate once."""
    import time
    from providerone.families.qwen4_exp.cuda import prefix_index
    index = prefix_index.PrefixIndex()
    base = [100 + (i * 7919) % 120000 for i in range(680_000)]
    index.longest(base, [])                              # the previous turn's admission hashed its prompt
    kept = []
    for n in sorted({*range(4096, 680_000, 6800), 679_999}):
        ids = base[:n]
        index.share(ids, base)
        kept.append((ids, n))
    host = [(kept[i][0], ("host", i)) for i in range(0, 100, 1)][:72]   # host entries share the kept lists
    for ids, _n in kept:
        index.kept(ids)
    prompt = [int(str(t)) for t in base] + [5, 6, 7]       # the next turn: a new list, distinct int objects
    chains, real_chain = [], prefix_index._chain
    monkeypatch.setattr(prefix_index, "_chain", lambda values, n: chains.append(n) or real_chain(values, n))
    start = time.perf_counter()
    index.admitting()
    index.note_reuse(prompt)
    found = index.longest(prompt, host + kept, minimum=1)
    index.longest(prompt, kept, minimum=1)
    index.hit(found[0], prompt=prompt)
    index.prune([ids for ids, _n in kept])
    verified = len(index._verified)
    index.admitted()
    elapsed = time.perf_counter() - start
    assert found[0] is kept[-1][0] and len(chains) == 1 and chains[0] == len(prompt) // 64
    assert verified == 1 and not index._verified            # one comparison; no prompt list held after
    print(f"admission index work: {elapsed * 1e6:.0f} us; recorded {index.record()['lookup_us_p50']} us")


def test_a_shared_sub_agent_preamble_survives_one_shot_churn():
    """Production (2026-11-29): sub-agent forks share a ~1.8K-token preamble but each sends ~20K tokens of its own;
    their 8192-row cap-split points and ends (never reused) outranked the preamble, which was evicted, lost its hit
    history, and could not rebuild value: later forks resumed 0 tokens. A never-reused point now counts half weight
    and an evicted reused node's history is restored when its key returns, so every fork resumes the preamble."""
    from tests.test_deepseek_v41_prefix import _owner, _serve, _toy_points
    o = _owner(rows=8192)
    o.e.context, o.e.budget, o.points = 1 << 16, 10 ** 8, _toy_points
    _checked(o)
    preamble = [1] + _msg(1, 647) + [U] + _msg(2, 562) + [U] + _msg(3, 637) + [U]
    assert _toy_points(preamble + [5])[:3] == [648, 1211, 1849]
    for i in range(12):
        cached, _s = _serve(o, preamble + _msg(10 + i, 20000) + [A, T])
        assert i == 0 or cached == len(preamble) - 1, (i, cached)
        o.keep = 10                                      # the cap binds from the second fork on
        _restores_live_snapshots(o)
    assert any(len(k[0]) == len(preamble) - 1 for k in o.kept)
    assert o.prefix_index.evicted_reused <= 2


@pytest.mark.parametrize("seed", range(6))
def test_random_traffic_keeps_every_point_true_to_its_slot_and_every_restore_live(monkeypatch, seed):
    """Random conversations (continuations, reply ends, divergences, forks of a shared preamble, exact repeats,
    aging) through a small points cap, ledger and host tier. After every request: each kept point's tokens are its
    slot's actual history (a shadow of what each slot's rows hold: the resume filter, a host restore's shorter
    points and ``HostTier._shorter`` rely on one history per slot with no token comparison), each host entry's
    points prefix its longest, and every OP_RESTORE named a live snapshot and every OP_COPY a slot holding the
    rows it copies (the production ``KeyError: ('snap', N)``)."""
    import random
    from tests.test_deepseek_v41_prefix import _age, _host_owner, _serve
    from providerone.families.deepseek_v4.cuda.prefix import OP_COPY
    from providerone.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    rng = random.Random(seed)
    o = _checked(_host_owner(mib=24))
    o.e.budget = 900 * o.e.page_bytes
    o.keep = 4
    announce, dead_copies = o.e.announce, []

    def checked(op, a=0, b=0, c=0, d=0, ids=()):
        if op == OP_COPY and o.slots[a].capacity < c:
            dead_copies.append((a, b, c))
        return announce(op, a, b, c, d, ids)
    o.e.announce = checked
    preamble = [1] + _msg(1, 700) + [U]
    convs, rows = [], {}                                 # conversations' latest full text; slot -> its history
    for step in range(40):
        kind = rng.random()
        if not convs or kind < 0.2:                     # a new fork of the shared preamble
            prompt = preamble + _msg(1000 + step, rng.randrange(50, 3000)) + [A, T]
        elif kind < 0.6:                                # the next turn of a conversation
            prompt = rng.choice(convs) + [U] + _msg(2000 + step, rng.randrange(20, 900)) + [A, T]
        elif kind < 0.8:                                # an edit: diverges inside an earlier turn
            base = rng.choice(convs)
            prompt = base[:rng.randrange(2, len(base))] + _msg(3000 + step, rng.randrange(20, 600)) + [A, T]
        else:                                           # an exact repeat of a conversation's last prompt
            prompt = list(rng.choice(convs))
        prompt = prompt[:8000]
        reply = _msg(4000 + step, rng.randrange(2, 80)) if rng.random() < 0.7 else None
        fed = rng.choice((-1, 0))
        cached, s = _serve(o, prompt, reply=reply, fed=fed)
        assert cached < len(prompt) or s.head is not None
        full = prompt + (reply or [])
        rows[s.slot] = full if reply is not None and fed == 0 else full[:len(full) - 1] if reply else prompt
        if reply is not None:
            convs.append(prompt + reply)
        else:
            convs.append(prompt)
        convs = convs[-6:]
        for ids, st, _snap, _tail in o.kept:
            assert list(ids) == rows[st.index][:len(ids)], (step, st.index, len(ids))
        for entry in o.host_tier.entries:
            top = max((p[0] for p in entry["points"]), key=len)
            assert all(top[:len(p[0])] == p[0] for p in entry["points"]), step
        _restores_live_snapshots(o)
        assert not dead_copies, dead_copies
        assert set(o.e.snaps) == o.snap_ids
        if rng.random() < 0.3:
            _age(o, rng.choice((5.0, 60.0, 400.0)))
    assert o.prefix_counters["resume_hits"] + o.prefix_counters["fork_hits"] + o.prefix_counters["host_hits"]


def test_startup_top_up_after_an_image_with_a_large_chunk_stays_powers_of_two_within_the_capacity(monkeypatch):
    """An image persisted by a build that grew a larger chunk for a long run leaves a pinned total that is not a
    power of two; the startup top-up continues with powers of two (each at least what is pinned, else the largest
    the room holds) up to exactly the capacity, so no chunk is ever past it."""
    from providerone.cuda import host_arena
    from providerone.families.deepseek_v4.cuda import prefix
    monkeypatch.setattr(host_arena, "CHUNK_BYTES", 4 * MIB)
    arena = host_arena.HostArena(64 * MIB, allocate=lambda n: torch.empty(n, dtype=torch.uint8))
    arena.grow(4 * MIB)
    arena.grow(32 * MIB)                                     # the image's chunks: 36 MiB pinned
    from tests.test_deepseek_v41_prefix import _target
    state = prefix.SlotState(_target(pages=8), arena, gather=lambda values: [list(values)] * 8)
    assert state.hpin()
    assert [t.numel() >> 20 for _, t in arena.chunks] == [4, 32, 16, 8, 4] and arena.pinned == arena.cap


def _bare_tier(monkeypatch, blocks=8):
    """A DS41 host tier over one pinned chunk whose entries are table rows only (``_place`` decisions)."""
    from tests.test_ds41_host_persist import _Rig
    rig = _Rig(monkeypatch, cap=blocks * 2 * MIB, chunk=blocks * 2 * MIB)    # pinned at startup: one chunk
    tier = rig.tier
    tier._value = lambda e: e["test_value"]

    def entry(start, value, *, whole=True, above=None):
        tier.taken[start:start + 2] = bytes([1, 1])
        e = {"hid": start, "start": start, "blocks": 2, "extent": None, "test_value": value, "stale": False,
             "whole": whole, "above": above, "points": []}
        tier.entries.append(e)
        return e
    return rig, tier, entry


def test_a_restore_keeps_its_entry_while_making_room(monkeypatch):
    """Production ``prompt=709953 cached=0`` with the conversation in the host tier: ``_restore_host`` grows its
    slot, which evicts idle VRAM chains, whose spills evicted host entries by value, the restoring entry among them
    (a whole spill takes partial entries first); the restore then found its entry gone and the prompt went cold. The
    entry being restored is not a victim (``HostTier.restoring``)."""
    rig, tier, entry = _bare_tier(monkeypatch, blocks=4)
    target = entry(0, 1.0)
    entry(2, 5.0)
    tier.restoring = target
    assert tier._place(2) == 2 and tier.entries == [target]      # the cheaper entry is spared, the other goes
    tier.taken[2:4] = bytes([1, 1])
    assert tier._place(2) is None and tier.entries == [target]   # nothing else to evict: the spill is skipped
    tier.restoring = None
    assert tier._place(2) == 0 and tier.entries == []


def test_a_partial_entry_becomes_whole_once_its_chain_leaves_vram(monkeypatch):
    """A partial entry (spilled while its chain's longer points stayed in VRAM) was evicted before every whole entry
    for good, even after the VRAM chain was evicted or its unservable end dropped: the conversation's only copy lost
    to one-shot sessions' chains. Partiality is now live: the longer VRAM points, by identity, still kept."""
    rig, tier, entry = _bare_tier(monkeypatch)
    longer = [7] * 3
    rig.owner.kept.append((longer, rig, {}, None))
    partial = entry(0, 9.0, whole=False, above=(rig, (longer,)))
    assert tier._partial(partial)
    rig.owner.kept.clear()                                    # the chain left VRAM
    assert not tier._partial(partial)
    cheap = entry(2, 1.0)
    for start in (4, 6):
        entry(start, 5.0)
    tier._whole = True
    assert tier._place(2) == 2 and partial in tier.entries and cheap not in tier.entries


def test_an_evicting_spill_still_marks_its_entry(monkeypatch):
    """``spill`` marked the new entry whole/partial only when the entry count grew; a spill that evicted an entry to
    place itself left its entry unmarked (read as whole)."""
    from tests.test_ds41_host_persist import _Rig
    rig = _Rig(monkeypatch, cap=8 * MIB, chunk=8 * MIB)
    rig.spill(rig.chain(640, 1))
    slot = rig.chain(640, 30, base=5000)
    for _ in range(8):
        if rig.tier.counters["evictions"]:
            break
        rig.spill(slot, [rig.owner.kept[-2]])                # partial: the chain end stays in VRAM
        slot = rig.chain(640, 31 + len(rig.tier.entries), base=9000 + 1000 * len(rig.tier.entries))
    assert rig.tier.counters["evictions"]
    assert rig.tier.entries[-1]["whole"] is False and "above" in rig.tier.entries[-1]


def _restore_rig(monkeypatch):
    """A host-held 301-token point, a warm VRAM chain, and a destination only ``evict`` can supply (no free slot);
    that eviction first makes the host tier evict everything it may (its spill's room-making, ``_place``)."""
    from tests.test_deepseek_v41_prefix import _host_owner, _serve
    from providerone.families.gemma4.sm70 import prefix_host
    from providerone.families.qwen4_exp.cuda import prefixes
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    o = _checked(_host_owner())
    p1 = [1] + _msg(1, 300) + [U] + _msg(2, 300) + [A, T]
    _serve(o, p1)
    point = next(k for k in o.kept if len(k[0]) == 301)
    o.host_tier.spill([point], None)
    o.kept = []
    o._sweep()
    for slot in o.slots:
        if slot.capacity:
            o._release(slot)
    o.free[:] = reversed(o.slots)
    _serve(o, [7] + _msg(3, 3000) + [U] + _msg(4, 3000) + [A, T])
    tier, real_evict = o.host_tier, prefixes.evict
    target = tier.entries[0]

    def evict(owner, *args, **kwargs):
        if kwargs.get("where") is not None:          # the restore's destination: its spill needs the whole arena
            for entry, _pinned, _value in tier._order(tier._evictable(tier.entries)):
                tier._drop(entry)
        return real_evict(owner, *args, **kwargs)
    monkeypatch.setattr(prefixes, "_take_free", lambda owner, extent=None, where=None: None)
    monkeypatch.setattr(prefixes, "evict", evict)
    real_restore = tier.restore

    def restore(entry, index, dst):                  # OP_HRESTORE reads a live entry's blocks
        assert any(held is entry for held in tier.entries)
        return real_restore(entry, index, dst)
    monkeypatch.setattr(tier, "restore", restore)
    return o, tier, target, p1[:301] + _msg(5, 200) + [A, T], _serve


def test_a_restore_keeps_its_entry_through_its_destination_eviction(monkeypatch):
    """``restoring`` was set only after the destination slot was chosen, so the spill of the idle chain ``evict``
    takes for that slot could evict the very entry being restored (a cold prompt). It now covers slot selection."""
    o, tier, target, q, serve = _restore_rig(monkeypatch)
    hits = o.prefix_counters["host_hits"]
    cached, _s = serve(o, q)
    assert o.prefix_counters["host_hits"] == hits + 1 and cached == 301
    assert any(held is target for held in tier.entries) and tier.restoring is None
    assert any(len(k[0]) == 301 for k in o.kept)
    _restores_live_snapshots(o)


def test_a_failed_restore_clears_restoring(monkeypatch):
    """``restoring`` is cleared on every exit, an exception while growing the destination included."""
    o, tier, _target, q, serve = _restore_rig(monkeypatch)

    def grow(st, rows):
        assert tier.restoring is not None
        raise RuntimeError("injected")
    monkeypatch.setattr(o, "_grow", grow)
    from providerone.families.qwen4_exp.cuda import prefixes
    with pytest.raises(RuntimeError, match="injected"):
        prefixes._restore_host(o, q, prefixes._UNSCOPED, None)
    assert tier.restoring is None


def test_retained_token_ids_are_compact_and_cut_from_the_prepared_prompt(monkeypatch):
    """Production (2026-12-07): rank 0's kept points, host points and host row extents held their token ids as lists
    (~200M pointers in all), and every full garbage collection walked them for 1.5-2.2 s with every stream stalled.
    Every point and extent the owner retains (kept at a split, at the prompt end, at the reply end; spilled; restored)
    is a compact ``array('i')`` cut from the request's compact prompt (``PromptHash.ids``: no second copy), never a
    list, and a lookup against list prompts still verifies and serves it (no collision)."""
    import numpy as np

    from tests.test_deepseek_v41_prefix import _age, _host_owner, _serve
    from providerone.families.gemma4.sm70 import prefix_host
    from providerone.families.qwen4_exp.cuda.prefix_index import PromptHash
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    o = _host_owner()

    def compact_only():
        held = [k[0] for k in o.kept] + [ids for e in o.host_tier.entries for ids, _m in e["points"]]
        for entry in o.host_tier.entries:
            x = entry["extent"]
            while x is not None:
                held.append(x["ids"])
                x = x["parent"]
        assert held and all(type(ids) is array and ids.typecode == "i" for ids in held)

    p1 = [1] + _msg(1, 9000) + [U] + _msg(2, 300) + [A, T]
    _serve(o, p1, reply=_msg(3, 40))
    compact_only()
    for i in range(12):                                  # other conversations push p1's chain into host RAM
        _age(o, 60.0)
        _serve(o, [1] + _msg(100 + i, 2500) + [U] + _msg(200 + i, 300) + [A, T], reply=_msg(300 + i, 20))
    assert any(list(ids[:20]) == p1[:20] for e in o.host_tier.entries for ids, _m in e["points"])
    compact_only()
    hits = o.prefix_counters["host_hits"]
    p2 = p1 + _msg(4, 300) + [U] + _msg(5, 200) + [A, T]
    s = SimpleNamespace(sid=0, prompt=list(p2), count=4, draft=True, vision=None)
    o.prepare_prompt(s, np.asarray(p2, dtype=np.int64))
    prepared = s.prompt_hash
    assert type(prepared) is PromptHash and type(prepared.ids) is array
    o.place(s, o._cap(len(p2) + 4), True)
    assert s.prompt_ids is prepared.ids and s.cached > 9000
    assert o.prefix_counters["host_hits"] == hits + 1 and o.prefix_index.collisions == 0
    o.filling.append(s)
    start = s.pos
    while start < len(p2):
        o.keep_before(s, start)
        start = chunk_end(s.bounds, start, len(p2))
    o.filling.remove(s)
    o.keep_end(s, _Head())
    s.out, s.error, s.fed = _msg(6, 30), None, len(p2) + 29
    o.keep_reply(s)
    o.retire_slot(s)
    compact_only()
    assert any(len(k[0]) == len(p2) + 29 and list(k[0]) == p2 + s.out[:29] for k in o.kept)   # the reply end
    assert _serve(o, p2 + s.out + [U, 9, A, T])[0] >= len(p2) + 29                         # served from it


def test_streams_retained_together_never_evict_each_others_unretired_slots():
    """Port 11 D13 review (2026-12-08): ``Decoder.retain_finished`` keeps the reply ends of every stream that finished
    in a round after ``finish`` took them out of ``streams``. With the pool full, the first reply end's snapshot room
    (``_room`` -> ``prefixes.evict``) took the only idle-looking chain: the second stream's, whose slot was not retired
    yet. It was released and freed, then given that stream's reply end: a kept point over detached pages, resumed
    later from stale rows. The streams being retained count as busy (``retaining``) until each is retired."""
    from providerone.families.deepseek_v4.cuda.engine import Decoder
    from tests.test_deepseek_v41_prefix import _owner

    o = _owner()
    o._broken = None
    streams = []
    for seed in (1, 2):
        prompt = [seed] + _msg(seed, 300) + [U] + _msg(seed + 10, 100) + [A, T]
        s = SimpleNamespace(prompt=list(prompt), count=40, draft=True, sid=seed)
        o.place(s, o._cap(len(prompt) + 40), True)
        o.filling.append(s)
        start = s.pos
        while start < len(prompt):
            o.keep_before(s, start)
            start = chunk_end(s.bounds, start, len(prompt))
        o.filling.remove(s)
        o.keep_end(s, _Head())
        s.out, s.error = _msg(seed + 20, 30), None
        s.fed = len(prompt) + len(s.out) - 1
        o.streams[s.sid] = s
        streams.append(s)
    o.e.budget = o.held                                  # the pool is full: a reply end's snapshot needs room
    for s in streams:                                    # ``Decoder.finish``: out of the rounds, slots still held
        o.streams.pop(s.sid)
        s.slot = None
    Decoder.retain_finished(o, streams)
    assert not o.retaining
    assert not any(k[1] is st for k in o.kept for st in o.free)
    assert all(k[1].capacity for k in o.kept)
    assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes <= o.e.budget
    assert any(len(k[0]) == len(streams[1].prompt) + 29 for k in o.kept)    # the second reply end, on its own slot
