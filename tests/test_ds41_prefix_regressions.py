"""Regressions from the DeepSeek-V4.1 TP8 production prefix cache (2026-11-29), on the CPU recording engine of
test_deepseek_v41_prefix: placement must never lose the point it resumes, and lookups must stay O(points)."""

import pytest

from tests.test_deepseek_v41_prefix import OP_RESTORE, U, A, T, _msg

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
    from tensorfold.families.gemma4.sm70 import prefix_host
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


def test_arena_growth_keeps_room_for_a_long_chain(monkeypatch):
    """Production: the ~680K-token conversation (~580 MB/rank of rows) never survived in the 2 GiB/rank host tier
    (cached=0 after its VRAM chain was evicted; not in the shutdown image). A spill is one contiguous run inside one
    pinned chunk; chunks grown at the smallest size for many small spills (256 MiB x 4, then 512 x 2) left no chunk
    that a long chain's run fits, for the life of the process (and the image replays the chunk layout). Growth now
    doubles the pinned total (each chunk at least what is pinned): the largest chunk is always at least half the
    capacity, so any run up to half of it can be placed."""
    from tests.test_deepseek_v41_prefix import _target
    from tests.test_ds41_host_persist import _Rig
    from tensorfold.families.deepseek_v4.cuda.prefix import extent_bytes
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
    from tensorfold.families.qwen4_exp.cuda import prefix_index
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
    chains, real_chain = [], prefix_index.chain
    monkeypatch.setattr(prefix_index, "chain", lambda tokens, n: chains.append(n) or real_chain(tokens, n))
    start = time.perf_counter()
    index.admitting()
    index.note_reuse(prompt)
    found = index.longest(prompt, host + kept, minimum=1)
    index.longest(prompt, kept, minimum=1)
    index.hit(found[0], prompt=prompt)
    index.prune([ids for ids, _n in kept])
    index.admitted()
    elapsed = time.perf_counter() - start
    assert found[0] is kept[-1][0] and len(chains) == 1 and chains[0] == len(prompt) // 64
    assert len(index._verified) == 1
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
