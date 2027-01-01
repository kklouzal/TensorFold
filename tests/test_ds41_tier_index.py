"""DeepSeek-V4.1's host tier finds its points through ``tier_index.TierIndex`` instead of walking its table. Differential:
randomized conversations over whole owners (VRAM slots, session pins, idle retention, two principals, restarts) at tier
sizes from two blocks up make the same placements, spills, evictions and restores, in the same order, and leave the
same table, index nodes and forgotten histories as the walks it replaced (kept here as the oracle)."""

import random
from collections import OrderedDict
from types import SimpleNamespace

import pytest

from providerone.families.deepseek_v4.cuda import prefix
from providerone.families.deepseek_v4.cuda.prefix import chunk_end
from providerone.families.deepseek_v4.cuda.tier_index import TierIndex
from providerone.families.gemma4.sm70 import prefix_host
from providerone.families.qwen4_exp.cuda import prefix_index
from providerone.families.qwen4_exp.cuda.prefix_index import PrefixIndex, compact
from tests.test_deepseek_v41_prefix import A, T, U, _Head, _host_owner

NOW = prefix.HostTier


class Walks(NOW):
    """The tier as it was: every lookup reads every entry, and ``PrefixIndex.prune`` every point."""

    indexed = False
    _points = prefix_host.HostTier._points
    _unpinned = prefix_host.HostTier._unpinned
    bytes_holding = prefix_host.HostTier.bytes_holding

    @staticmethod
    def _top(entry):
        return max((ids for ids, _meta in entry["points"]), key=len)

    def _partial(self, entry, _kept=None):
        if entry.get("whole", True):
            return False
        st, above = entry["above"]
        return any(k[1] is st and any(k[0] is ids for ids in above) for k in self.owner.kept)

    def _superseder(self, principal, hid, other, skip=None):
        return next((e for e in self.entries
                     if e is not skip and self._holds(e, self._top(e), principal, hid, other)), None)

    def _enter(self, entry):
        if self.retain > 0:
            top = self._top(entry)
            for x in self.entries:
                if x is not entry and not x.get("superseded") and self._holds(
                        entry, top, x["principal"], x["hid"], self._top(x)):
                    x["superseded"] = entry
            entry["superseded"] = self._superseder_of(entry)

    def _drop(self, entry):
        prefix_host.HostTier._drop(self, entry)
        if self.retain > 0:
            for x in self.entries:
                if x.get("superseded") is entry:
                    x["superseded"] = self._superseder_of(x)

    def load(self, meta):
        prefix_host.HostTier.load(self, meta)
        for entry in self.entries:
            entry["whole"] = True
        if self.retain > 0:
            for entry in self.entries:
                entry["superseded"] = self._superseder_of(entry)


PREAMBLES = [[U, *range(1000 + 500 * p, 1300 + 500 * p)] for p in range(2)]


def _of(ids):
    """The principal a scenario's token sequence belongs to: its token past the shared preamble."""
    at = len(PREAMBLES[0])
    return "b" if len(ids) > at and ids[at] % 2 else None


def _build(monkeypatch, walks, mib, retain, pin, clock):
    with monkeypatch.context() as patch:
        patch.setattr(prefix, "HostTier", Walks if walks else NOW)
        patch.setattr(prefix, "TierIndex", PrefixIndex if walks else TierIndex)
        patch.setattr("tests.test_deepseek_v41_prefix._Engine.prefix_host_retain", retain, raising=False)
        o = _host_owner(mib)
    o._broken = None
    assert type(o.prefix_index) is (PrefixIndex if walks else TierIndex)
    o.prefix_index.clock = o.prefix_pins.clock = lambda: clock[0]
    o.prefix_pins.ttl, o.prefix_pins.slots, o.prefix_pins.fraction = pin
    tier = o.host_tier
    tier.log = []
    spill, best, drop = tier.spill, tier.best, tier._drop

    def dropped(entry):
        tier.log.append(("drop", entry["hid"]))
        drop(entry)

    def found(prompt, _principal, index):
        hit = best(prompt, _of(prompt), index)
        tier.log.append(("best", None if hit is None else (hit[0]["hid"], hit[1])))
        return hit

    def spilled(points, _principal):
        tier.log.append(("spill", tier.next_id, len(points)))
        spill(points, _of(max((k[0] for k in points), key=len)))
    tier.spill, tier.best, tier._drop = spilled, found, dropped
    return o


def _turn(o, prompt, reply, session):
    from providerone.cuda.memory_gate import NoRoom
    s = SimpleNamespace(sid=0, prompt=compact(prompt), count=4, draft=True, session=session, publish=True)
    try:
        o.place(s, o._cap(len(prompt) + 4), True)
    except NoRoom:
        return "held"
    if s.head is None:
        o.filling.append(s)
        start = s.pos
        while start < len(prompt):
            o.keep_before(s, start)
            start = chunk_end(s.bounds, start, len(prompt))
        o.filling.remove(s)
        if s.keep_end:
            o.keep_end(s, _Head())
    s.out, s.error, s.done, s.fed = list(reply), None, True, len(prompt) + len(reply) - 1
    o.retain_finished([s])
    return s.cached, tuple(s.bounds)


def _state(o):
    index, tier = o.prefix_index, o.host_tier
    node = lambda n: (n.hits, n.last, n.refs)
    return {"kept": [(k[0].tobytes(), k[1].index, k[2]["pos"], k[2]["sid"]) for k in o.kept],
            "entries": [(e["hid"], e["start"], e["blocks"], e["stale"], e["principal"], bool(e.get("superseded")),
                         tier._partial(e), [ids.tobytes() for ids, _m in e["points"]]) for e in tier.entries],
            "taken": bytes(tier.taken), "gone": list(tier._gone), "counters": (dict(tier.counters), dict(o.prefix_counters)),
            "retained": (tier.retain_evictions, tier.retain_skipped),
            "pins": ([(pin.slot.index, pin.expires) for pin in o.prefix_pins._pins.values()], o.prefix_pins.overrides),
            "nodes": [(k, node(n)) for k, n in index.nodes.items()], "history": list(index._history.items()),
            "keys": sorted(key for _ids, key, _v in index._keys.values()), "log": tier.log, "ops": o.e.ops}


def _sound(o):
    """What ``TierIndex`` and ``HostTier`` state about their tables."""
    index, tier = o.prefix_index, o.host_tier
    points = [(ids, entry, j) for entry in tier.entries for j, (ids, _m) in enumerate(entry["points"])]
    held = [(ids, entry, j) for taken in index.held.values() for ids, (entry, j) in taken.values()]
    assert sorted((id(i), id(e), j) for i, e, j in points) == sorted((id(i), id(e), j) for i, e, j in held)
    assert set(index._held_ids) == {id(ids) for ids, _e, _j in points}
    assert set(index._keys) == set(index._held_ids) | index._loose and not set(index._held_ids) & index._loose
    assert index._loose_nodes == set(index.nodes) - set(index.held) and set(index._made) == set(index.nodes)
    assert {k for keys in index._by_hash.values() for k in keys} == set(index.nodes) | set(index.held)
    assert set(tier._live) == {e["hid"] for e in tier.entries if not e.get("superseded")}
    alive = {e["hid"] for e in tier.entries}
    assert {h for under in tier._under.values() for h in under} == alive - set(tier._live)
    assert all(hid in alive for hid, under in tier._under.items() if under)


def _restart(o, new):
    """``new`` with ``o``'s table as a persisted image gives it back."""
    image = o.host_tier.export(1 << 40)[0]
    for entry in image["entries"]:                  # (the logits live in the slab; these are stand-ins)
        for _ids, meta in entry["points"]:
            meta["prompt_end"], meta["exact"] = None, False
    new.host_tier.load(image)
    return new


@pytest.mark.parametrize("mib,seed,hashes", [*((mib, seed, None) for mib in (4, 6, 10, 24, 64, 200) for seed in range(6)),
                                             *((mib, seed, 1) for mib in (6, 24, 64) for seed in range(4))])
def test_every_decision_is_the_one_the_walks_made(monkeypatch, mib, seed, hashes):
    """``hashes``: only so many block hashes, so that points of different texts collide at every lookup."""
    if hashes:
        chained = prefix_index._chain
        monkeypatch.setattr(prefix_index, "_chain", lambda values, blocks: [h % hashes for h in chained(values, blocks)])
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    monkeypatch.setattr(prefix.HostArena, "offset_of", lambda arena, head: 0)
    monkeypatch.setattr(_Head, "dtype", "torch.float16", raising=False)
    monkeypatch.setattr(_Head, "shape", (1,), raising=False)
    wall = [1e9]
    monkeypatch.setattr(prefix_host.time, "time", lambda: wall[0])
    rng = random.Random(1000 * mib + seed)
    clock = [5000.0]
    options = mib, rng.choice(((0, 0), (600.0, 400), (3600.0, 1200))), rng.choice(((30.0, 1, 0.25), (300.0, 3, 0.5)))
    build = lambda walks: _build(monkeypatch, walks, *options, clock)
    now, before = build(False), build(True)
    fresh = iter(range(10_000, 1 << 30))
    text = lambda n: [next(fresh) for _ in range(n)]

    def chat():
        return [*rng.choice(PREAMBLES), *text(rng.randrange(1, 3)), *text(rng.choice((5, 300, 900, 2500)))]
    chats, seen = [chat() for _ in range(5)], {"best": 0, "drop": 0}
    collided = 0
    for turn in range(160):
        step = rng.choice((0.0, 1.0, 5.0, 60.0, 400.0))
        clock[0], wall[0] = clock[0] + step, wall[0] + step
        c = rng.randrange(len(chats))
        roll = rng.random()
        if roll < 0.12 or len(chats[c]) > 9000:
            chats[c] = chat()
        elif roll < 0.2:                             # a fork: another conversation from an earlier turn of this one
            chats[rng.randrange(len(chats))] = chats[c][:rng.randrange(1, len(chats[c]))]
        elif roll < 0.25:                            # an exact repeat, once
            pass
        ids = chats[c]
        if roll >= 0.25 or ids[-2:] != [A, T]:
            ids = [*ids, U, *text(rng.choice((3, 40, 200, 700))), A, T]
        reply = text(rng.choice((2, 70, 400)))
        session = rng.choice((None, f"chat {c}"))
        assert _turn(now, ids, reply, session) == _turn(before, ids, reply, session), turn
        got, want = _state(now), _state(before)
        for name in want:
            assert got[name] == want[name], (turn, name)
        _sound(now)
        assert now.host_tier.record() == before.host_tier.record()
        chats[c] = [*ids, *reply] if rng.random() < 0.8 else ids
        for kind in seen:
            seen[kind] += sum(e[0] == kind and e[1] is not None for e in now.host_tier.log)
        now.host_tier.log.clear(), before.host_tier.log.clear()
        collided = max(collided, now.prefix_index.collisions)
        if turn in (60, 120):
            now, before = _restart(now, build(False)), _restart(before, build(True))
            assert _state(now) == _state(before)
            _sound(now)
    assert seen["best"] and seen["drop"] or mib in (4, 200)
    assert collided or not hashes


def test_the_index_alone_agrees_with_the_linear_one_whatever_calls_it_gets():
    """``TierIndex`` against ``PrefixIndex`` under random keeps, hits, forks, holds, drops and prunes, points of less
    than a block, equal points in several copies and blocks whose hash is 0 included."""
    for seed in range(60):
        rng = random.Random(seed)
        clock = [0.0]
        new, old = (kind(halflife=20, clock=lambda: clock[0]) for kind in (TierIndex, PrefixIndex))
        alphabet = [0] if seed % 5 == 0 else [0, 1, 2]
        bases = [[rng.choice(alphabet) for _ in range(400)] for _ in range(3)]
        cut = lambda: compact(rng.choice(bases)[:rng.choice((1, 5, 63, 64, 65, 128, 200, 320, 399))])
        kept, tier = [], []
        for _ in range(120):
            clock[0] += rng.choice((0.0, 1.0, 30.0))
            roll = rng.random()
            if roll < 0.35:
                ids, previous = cut(), rng.choice(kept) if kept and rng.random() < 0.5 else None
                kept.append(ids)
                new.kept(ids, previous), old.kept(ids, previous)
            elif roll < 0.5 and kept:
                ids = rng.choice(kept)
                tier.append((ids, new.hold(ids, len(tier))))
            elif roll < 0.6 and tier:
                new.drop(tier.pop(rng.randrange(len(tier)))[1])
            elif roll < 0.7 and kept:
                kept.pop(rng.randrange(len(kept)))
            elif roll < 0.85 and (kept or tier):
                ids, fork = rng.choice([*kept, *(ids for ids, _ in tier)]), rng.random() < 0.3
                new.hit(ids, fork=fork), old.hit(ids, fork=fork)
            else:
                new.prune(kept), old.prune([*kept, *(ids for ids, _ in tier)])
                assert set(new._keys) == set(old._keys)
            prompt = compact(rng.choice(bases)[:rng.randrange(1, 401)])
            assert {id(ids) for ids, _p in new.held_along(prompt)} == {
                id(ids) for ids, _ in tier if prompt[:len(ids)] == ids}
            state = lambda index: ([(k, n.hits, n.last, n.refs) for k, n in index.nodes.items()], index._history)
            assert state(new) == state(old) and type(new._history) is OrderedDict
