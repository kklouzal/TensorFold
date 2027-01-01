"""Host prefix tier placement: a spill that must evict, on randomized tiers (chunks, shared row extents, partial/whole
entries, pins, stale entries, tied values, a restoring entry). Gemma 4 SM70 orders its victims once (``_order``) and
scans for a free run in C (``bytearray.find``); it evicts exactly the victims, in the same order, with the same pin
overrides, counters, freed ids and resulting run as the per-eviction rescan it replaced (kept here as the oracle).
DeepSeek-V4.1 walks its own order and evicts only what lies in the run it takes: checked against its rule written out
over sets of blocks."""

import random
from types import SimpleNamespace

import pytest

from providerone.families.deepseek_v4.cuda import prefix as ds_prefix
from providerone.families.gemma4.sm70 import prefix_host
from providerone.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES


class _Index:
    """``prefix_index``: keys are token tuples; host weights (Gemma) and last uses (DeepSeek-V4.1) drawn from a few
    values (ties)."""

    def __init__(self, weights):
        self.weights, self.held = weights, {}         # held: DeepSeek-V4.1's (``tier_index.TierIndex``)
        self.nodes, self.clock = {}, lambda: 0.0

    @staticmethod
    def key(ids):
        return tuple(ids)

    def weight(self, ids, host=False):
        assert host
        return self.weights[tuple(ids)]

    def hold(self, ids, payload):
        self.held.setdefault(tuple(ids), {})[id(payload[0]), payload[1]] = (ids, payload)
        return tuple(ids), (id(payload[0]), payload[1])

    def drop(self, point):
        del self.held[point[0]][point[1]]


class _Pins:
    def __init__(self, pinned):
        self.pinned, self.overrides = pinned, 0

    def keys(self, owner):
        return set(self.pinned)


class _Arena:
    def __init__(self, spans):
        self._spans = spans

    def spans(self):
        return list(self._spans)


# ------------------------------------------------------------------------------------------- the old algorithm
def _old_victim(tier, entries):
    free = prefix_host.HostTier._unpinned(tier, entries)
    victim = min(free or entries, key=tier._value)
    if not free:
        tier.owner.prefix_pins.overrides += 1
    return victim


def _old_run_gemma(tier, k):
    run = 0
    for i, used in enumerate(tier.taken):
        run = 0 if used else run + 1
        if run == k:
            return i - k + 1
    return None


def _old_place_gemma(tier, k):
    start = _old_run_gemma(tier, k)
    while start is None and tier._evictable(tier.entries):
        tier._drop(_old_victim(tier, tier._evictable(tier.entries)))
        tier.counters["evictions"] += 1
        start = _old_run_gemma(tier, k)
    return start


def _old_run_ds(tier, k):
    taken = tier.taken
    for first, blocks in tier.arena.spans():
        run = 0
        for i in range(first, first + blocks):
            run = 0 if taken[i] else run + 1
            if run == k:
                return i - k + 1
    return None


def _blocks(part):
    return set(range(part["start"], part["start"] + part["blocks"]))


def _reached(entries):
    """The blocks of ``entries`` and of every row extent one of them references."""
    out = set()
    for entry in entries:
        out |= _blocks(entry)
        extent = entry["extent"]
        while extent is not None:
            out |= _blocks(extent)
            extent = extent["parent"]
    return out


def _ds_order(tier):
    """DeepSeek-V4.1's order of eviction, class by class."""
    by_worth = sorted(tier._evictable(tier.entries),
                      key=lambda x: len(tier._top(x)) / max(1.0, -tier.owner.prefix_index.nodes[tuple(tier._top(x))].last))
    free = {x["hid"] for x in prefix_host.HostTier._unpinned(tier, by_worth)}
    older = [x for x in by_worth if x["hid"] in free and x["superseded"] is not None]
    rest = [x for x in by_worth if x not in older]
    resident = [x for x in rest if x["stale"] or tier._partial(x)]
    only = [x for x in rest if x not in resident]
    order = older + [x for x in resident if x["hid"] in free] + [x for x in resident if x["hid"] not in free]
    if tier._whole:
        return order + [x for x in only if x["hid"] in free] + [x for x in only if x["hid"] not in free]
    return order + [x for x in only if x["hid"] in free and tier._worth(x) < tier._incoming]


def _check_ds(tier, k):
    """``_place`` by its rule: the shortest head of the order whose going frees a run of ``k`` blocks in one chunk; of
    it, the entries with blocks in the run go, the others and everything behind it stay. Returns the evictions."""
    entries, order, was = list(tier.entries), _ds_order(tier), bytes(tier.taken)
    pinned = {x["hid"] for x in entries} - {x["hid"] for x in prefix_host.HostTier._unpinned(tier, entries)}

    def runs(head):
        used = _reached([x for x in entries if x not in order[:head]])
        return [at for lo, n in tier.arena.spans() for at in range(lo, lo + n - k + 1)
                if not used & set(range(at, at + k))]
    head = next((n for n in range(len(order) + 1) if runs(n)), None)
    start = tier._place(k)
    if head is None:
        assert start is None and tier.entries == entries and bytes(tier.taken) == was and not tier._gone
        return 0
    assert start in runs(head)
    gone = [x for x in order[:head] if _reached([x]) & set(range(start, start + k))]
    assert tier.entries == [x for x in entries if x not in gone]
    assert {i for i, used in enumerate(tier.taken) if used} == _reached(tier.entries)
    assert tier.counters["evictions"] == len(gone)
    assert tier.owner.prefix_pins.overrides == sum(x["hid"] in pinned for x in gone)
    return len(gone)


# ------------------------------------------------------------------------------------------- random tiers
def _tier(seed, ds):
    """A full-ish tier built deterministically from ``seed``: chunks (DeepSeek), shared extent chains, entries."""
    rng = random.Random(seed)
    blocks = rng.choice((64, 160, 400))
    spans = [(0, blocks)]
    if ds and rng.random() < 0.7:                     # the arena's chunks: runs never straddle them
        cuts = sorted(rng.sample(range(8, blocks - 8), rng.randint(1, 3)))
        spans = [(a, b - a) for a, b in zip([0, *cuts], [*cuts, blocks])]
    weights, pinned, kept = {}, set(), []
    owner = SimpleNamespace(e=SimpleNamespace(host_slab=_Arena(spans)), kept=kept, prefix_index=_Index(weights),
                            prefix_pins=_Pins(pinned))
    tier = (ds_prefix.HostTier if ds else prefix_host.HostTier)(owner, blocks * BLOCK_BYTES)
    st = object()
    free_set = set(range(blocks))

    def take(n):
        """``n`` contiguous free blocks within one span at a random place, or None."""
        for _ in range(20):
            first, size = rng.choice(spans)
            if size < n:
                continue
            at = rng.randint(first, first + size - n)
            if all(i in free_set for i in range(at, at + n)):
                free_set.difference_update(range(at, at + n))
                tier.taken[at:at + n] = b"\x01" * n
                return at
        return None

    chains = []
    for _ in range(rng.randint(1, 6)):                # conversations: a chain of row extents each
        parent = None
        for depth in range(1, rng.randint(1, 3) + 1):
            n = rng.randint(1, 6)
            at = take(n)
            if at is None:
                break
            parent = {"xid": tier.next_id, "parent": parent, "first": 0, "end": 1, "start": at, "blocks": n,
                      "depth": depth, "refs": 0, "alive": True, "ids": []}
            tier.next_id += 1
            chains.append(parent)
    for _ in range(rng.randint(3, 60)):
        n = rng.randint(1, 3)
        at = take(n)
        if at is None:
            continue
        extent = rng.choice(chains + [None]) if chains else None
        if extent is not None:
            extent["refs"] += 1
        length = rng.randint(1, 40)
        points = []
        for j in range(rng.randint(1, 3)):
            ids = [rng.randint(0, 5), length + j]     # distinct lists, some sharing a key's weight draw
            weights.setdefault(tuple(ids), rng.choice((0.5, 1.0, 1.0, 2.0, 3.5)))
            owner.prefix_index.nodes.setdefault(tuple(ids), SimpleNamespace(last=-rng.choice((0.0, 1.0, 1.0, 2.0, 30.0))))
            points.append((ids, {}))
            if rng.random() < 0.15:
                pinned.add(tuple(ids))
        entry = {"hid": tier.next_id, "points": points, "rows": length, "start": at, "blocks": n, "extent": extent,
                 "stale": rng.random() < 0.1, "principal": None}
        tier.next_id += 1
        if ds:
            above = ([7, entry["hid"]],)
            entry["whole"] = rng.random() < 0.6
            entry["above"] = (st, above)
            if not entry["whole"] and rng.random() < 0.6:     # its chain end still kept in VRAM: partial
                kept.append((above[0], st, {}, None))
        tier.entries.append(entry)
        if ds:
            tier._enter(entry)
    for extent in chains:                             # a child extent references its parent
        if extent["parent"] is not None:
            extent["parent"]["refs"] += 1
    for extent in reversed(chains):                   # an extent nothing references was freed: drop it
        if extent["refs"]:
            tier.extents += 1
        else:
            extent["alive"] = False
            tier.taken[extent["start"]:extent["start"] + extent["blocks"]] = bytes(extent["blocks"])
            if extent["parent"] is not None:
                extent["parent"]["refs"] -= 1
    if tier.entries and rng.random() < 0.3:
        tier.restoring = rng.choice(tier.entries)
    if ds:
        tier._whole = rng.random() < 0.5
        tier._incoming = rng.choice((0.0, 1.5, 2.0, 4.5, 1e9))
    k = rng.randint(1, max(spans, key=lambda s: s[1])[1] + 2)
    return tier, k


def _state(tier, start):
    return (start, list(tier._gone), bytes(tier.taken), [e["hid"] for e in tier.entries], dict(tier.counters),
            tier.owner.prefix_pins.overrides, tier.extents)


def test_one_ordering_evicts_exactly_what_the_per_eviction_rescan_did():
    evicting = 0
    for seed in range(1500):
        old, k = _tier(seed, False)
        new, k2 = _tier(seed, False)
        assert k == k2 and bytes(old.taken) == bytes(new.taken)
        expected = _state(old, _old_place_gemma(old, k))
        assert _state(new, new._place(k)) == expected, seed
        evicting += bool(expected[4]["evictions"])
    assert evicting > 300                             # most scenarios had to evict


def test_deepseek_evicts_what_lies_in_the_run_its_order_frees_first():
    evicted = [_check_ds(*_tier(seed, True)) for seed in range(1500)]
    assert sum(map(bool, evicted)) > 300 and max(evicted) > 8


@pytest.mark.parametrize("ds", [False, True], ids=["gemma", "deepseek"])
def test_free_run_scan_matches_the_python_scan(ds):
    for seed in range(300):
        tier, _ = _tier(seed, ds)
        for k in range(1, 70):
            assert tier._run(k) == (_old_run_ds if ds else _old_run_gemma)(tier, k)
