"""prefix_index: the hash index selects exactly what the linear scans it replaced selected (a differential test against
those scans, kept here as the oracle), never serves a hash collision, and its values, instrumentation and flag."""

import random
from types import SimpleNamespace

import pytest

from tensorfold.families.deepseek_v4.cuda import prefix as ds41
from tensorfold.families.gemma4.sm70 import prefix as gemma
from tensorfold.families.gemma4.sm70 import prefix_host as gemma_host
from tensorfold.families.qwen4_exp.cuda import prefix_host as qwen_host
from tensorfold.families.qwen4_exp.cuda import prefix_index, prefixes
from tensorfold.families.qwen4_exp.cuda.prefix_index import BLOCK, PrefixIndex, checked_halflife

_UNSCOPED = prefixes._UNSCOPED


def _eq(a, b):
    """Token equality by value (a compact ``array`` never equals a list by ``==``)."""
    return list(a) == list(b)


# ----------------------------------------------------------------------------------- oracle: the replaced scans
def old_best(kept, prompt, busy=(), *, principal=_UNSCOPED, extent=None):
    if principal is not _UNSCOPED:
        kept = (entry for entry in kept if "prefix_principal" in entry[2] and entry[2]["prefix_principal"] == principal)
    return max((k for k in kept if id(k[1]) not in busy and len(k[0]) < len(prompt)
                and _eq(prompt[:len(k[0])], k[0]) and (extent is None or prefixes.fits(k[1], extent))),
               key=lambda k: len(k[0]), default=None)


def old_reach(kept, entry, prompt):
    snap, n = entry[2], len(entry[0])
    end = snap.get("prompt_end")
    if end is not None and len(prompt) == n + 1 and prompt[-1] == end["token"]:
        return n + 1
    if ds41.state_at(snap) == n:
        return n
    if ds41.state_at(snap) == n + 1 < len(prompt) and snap.get("next") == prompt[n]:
        return n + 1
    return max((len(k[0]) for k in kept if len(k[0]) <= n and ds41.state_at(k[2]) == len(k[0])
                and _eq(prompt[:len(k[0])], k[0])), default=0)


def old_aligned_ds41(kept, prompt, cached):
    aligned, sid = 0, None
    for ids, _st, snap, _tail in kept:
        n = len(ids)
        if aligned < n <= cached and ds41.state_at(snap) == n and _eq(prompt[:n], ids):
            aligned, sid = n, snap["sid"]
    return aligned, sid


def old_aligned_gemma(kept, prompt, cached, rows):
    best = (0, None)
    for ids, _st, snap, _tail in kept:
        n = len(ids)
        if best[0] < n <= cached and n % rows == 0 and not snap.get("exact") and _eq(prompt[:n], ids):
            best = (n, snap["sid"])
    return best


def old_host_gemma(entries, prompt, principal):
    found, length = None, 0
    for entry in entries:
        if entry["principal"] != principal:
            continue
        for index, (ids, meta) in enumerate(entry["points"]):
            n = len(ids)
            if meta["exact"] and not (len(prompt) == n + 1 and prompt[-1] == meta["prompt_end"]["token"]):
                continue
            if length < n < len(prompt) and prompt[n - 1] == ids[-1] and _eq(prompt[:n], ids):
                found, length = (entry, index), n
    return found


def old_host_ds41(entries, prompt, principal):
    found, length = None, 0
    for entry in entries:
        if entry["principal"] != principal:
            continue
        for index, (ids, meta) in enumerate(entry["points"]):
            n = len(ids)
            if meta["exact"] and (len(prompt) <= n or prompt[n] != meta["prompt_end"]["token"]):
                continue
            if length < n < len(prompt) and prompt[n - 1] == ids[-1] and _eq(prompt[:n], ids):
                found, length = (entry, index), n
    return found


def old_host_qwen(entries, prompt, principal):
    found, length = None, 0
    for entry in entries:
        if entry["principal"] != principal:
            continue
        for index, (ids, _snap, _tail) in enumerate(entry["points"]):
            n = len(ids)
            if length < n < len(prompt) and prompt[n - 1] == ids[-1] and prompt[0] == ids[0] and _eq(prompt[:n], ids):
                found, length = (entry, index), n
    return found


# ----------------------------------------------------------------------------------- randomized corpora
class Slot:
    def __init__(self, limit):
        self.limit = limit


def corpus(rng, pack=list):
    """Shared preambles, multi-turn chains (several points per slot), exact ends (demoted or not), next-extensions,
    principals and host entries, over a three-token alphabet so prompts share long prefixes. ``pack``: the kept and
    host points' representation (DeepSeek-V4.1 keeps them compact, ``prefix_index.compact``)."""
    preambles = [[rng.randrange(1, 4) for _ in range(rng.randrange(1, 3 * BLOCK))] for _ in range(3)]
    slots = [Slot(rng.choice((10**9, 400, 900))) for _ in range(5)]
    kept, convs, sid = [], [], 0
    for _ in range(rng.randrange(1, 14)):
        conv = list(rng.choice(preambles))
        for _turn in range(rng.randrange(1, 4)):
            conv += [rng.randrange(1, 4) for _ in range(rng.randrange(1, 2 * BLOCK))]
            convs.append(list(conv))
        slot = rng.choice(slots)
        principal = rng.choice((_UNSCOPED, None, "a"))
        for c in convs[-3:]:
            cut = rng.randrange(1, len(c) + 1)
            ids = pack(c[:cut])
            snap = {"sid": sid, "pos": cut}
            sid += 1
            kind = rng.random()
            if kind < 0.25:                                   # an exact end (its prompt one token past it)
                end = {"token": rng.randrange(1, 4), "state": {"sid": sid}}
                snap.update(exact=True, at=cut + 1, next=end["token"], prompt_end=end)
            elif kind < 0.4:                                  # an exact end resumed without its end: demoted
                snap.update(at=cut + 1, next=rng.randrange(1, 4))
            elif kind < 0.5:                                  # a Gemma aligned point
                snap["pos"] = cut
            if principal is not _UNSCOPED:
                snap["prefix_principal"] = principal
            kept.append((ids, slot, snap, None))
    host = []
    for h in range(rng.randrange(0, 5)):
        points = []
        for c in rng.sample(convs, min(len(convs), rng.randrange(1, 4))):
            ids = pack(c[:rng.randrange(1, len(c) + 1)])
            exact = rng.random() < 0.3
            meta = {"exact": exact, "prompt_end": {"token": rng.randrange(1, 4)} if exact else None, "pos": len(ids)}
            points.append((ids, meta))
        host.append({"hid": h, "principal": rng.choice((None, "a")), "points": points})
    return preambles, convs, slots, kept, host


def prompts(rng, preambles, convs):
    out = []
    for _ in range(12):
        base = list(rng.choice(convs + preambles))
        cut = rng.randrange(0, len(base) + 1)
        tail = [rng.randrange(1, 4) for _ in range(rng.randrange(0, BLOCK + 3))]
        out.append(base[:cut] + tail if rng.random() < 0.8 else tail or [1])
    return out


@pytest.mark.parametrize("pack", [list, prefix_index.compact], ids=["lists", "compact"])
@pytest.mark.parametrize("seed", range(60))
def test_the_index_selects_what_the_linear_scans_selected(seed, pack):
    """List prompts against list or compact points (``prefix_index.compact``: DeepSeek-V4.1's), by value."""
    rng = random.Random(seed)
    preambles, convs, slots, kept, host = corpus(rng, pack)
    index = PrefixIndex()
    owner = SimpleNamespace(kept=kept, prefix_index=index)
    owner._at_length = lambda prompt, limit: ds41.PrefixOwner._at_length(owner, prompt, limit)
    owner.e = SimpleNamespace(prompt_rows=rng.choice((1, 16, 64)))
    tier = SimpleNamespace(entries=host)
    tier._points = lambda principal: gemma_host.HostTier._points(tier, principal)
    qwen = SimpleNamespace(entries=[{**e, "points": [(ids, None, None) for ids, _m in e["points"]]} for e in host],
                           counters={"lookups": 0})
    for prompt in prompts(rng, preambles, convs):
        busy = {id(s) for s in slots if rng.random() < 0.3}
        extent = rng.choice((None, 300, 800))
        for principal in (_UNSCOPED, None, "a"):
            want = old_best(kept, prompt, busy, principal=principal, extent=extent)
            assert prefixes._best(owner, prompt, busy, principal=principal, extent=extent) is want
        best = old_best(kept, prompt)
        if best is not None:
            assert ds41.PrefixOwner.prefix_reach(owner, best, prompt) == old_reach(kept, best, prompt)
        cached = rng.randrange(0, len(prompt) + 1)
        below = ds41.PrefixOwner._at_length(owner, prompt, cached)
        assert ((0, None) if below is None else (len(below[0]), below[2]["sid"])) == \
            old_aligned_ds41(kept, prompt, cached)
        assert gemma.PrefixOwner._aligned(owner, prompt, cached) == \
            old_aligned_gemma(kept, prompt, cached, owner.e.prompt_rows)
        for principal in (None, "a"):
            assert gemma_host.HostTier.best(tier, prompt, principal, index) == old_host_gemma(host, prompt, principal)
            assert ds41.HostTier.best(tier, prompt, principal, index) == old_host_ds41(host, prompt, principal)
            got = qwen_host.HostPrefixTier.best(qwen, prompt, principal, index)
            want = old_host_qwen(qwen.entries, prompt, principal)
            assert got == want


def test_a_hash_collision_is_verified_away_and_counted(monkeypatch):
    """Every block hashes alike: a point whose tokens differ from the prompt's matches by hash, is compared token by
    token once, skipped, and the true (shorter) prefix is served."""
    monkeypatch.setattr(prefix_index, "_chain", lambda values, blocks: [0] * blocks)
    index = PrefixIndex()
    slot = Slot(10**9)
    prompt = [1] * (2 * BLOCK) + [2] * 10
    impostor = ([3] * (2 * BLOCK), slot, {}, None)           # same length, same (forced) hash, other tokens
    true = ([1] * BLOCK, slot, {}, None)
    owner = SimpleNamespace(kept=[impostor, true], prefix_index=index)
    assert prefixes._best(owner, prompt) is true
    assert index.collisions == 1 and index.record()["index_collisions"] == 1


def test_a_held_retry_hashes_its_prompt_once(monkeypatch):
    calls = []
    real = prefix_index._chain
    monkeypatch.setattr(prefix_index, "_chain", lambda values, blocks: calls.append(blocks) or real(values, blocks))
    index = PrefixIndex()
    prompt = list(range(10 * BLOCK))
    owner = SimpleNamespace(kept=[(prompt[:3 * BLOCK], Slot(10**9), {}, None)], prefix_index=index)
    for _ in range(5):
        assert prefixes._best(owner, prompt) is owner.kept[0]
    assert calls == [10]            # the prompt once; the point (a prefix of it) keyed from its chain, never rehashed


# ----------------------------------------------------------------------------------- values
class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_value_weight_decays_by_the_half_life_and_hits_go_through_prefixes():
    clock = Clock()
    index = PrefixIndex(halflife=10, clock=clock)
    root, turn = list(range(100)), list(range(300))
    index.kept(root)
    index.kept(turn, root)
    assert index.weight(root) == index.weight(turn) == 0.5      # never reused: the half-weight prior
    index.hit(turn)                                           # a resume of the turn reused its system block too
    assert index.weight(root) == index.weight(turn) == 2.0
    clock.now = 10.0
    assert index.weight(turn) == pytest.approx(1.0)           # (1 + 1) * 0.5
    later = list(range(400))
    index.kept(later, turn)                                   # inherits its chain's decayed reuse count
    assert index.weight(later) == pytest.approx(1.5)         # 1 + 1 * 0.5, used now
    assert index.refs(turn) == 0
    index.hit(turn, fork=True)
    assert index.refs(turn) == 1 and index.refs(root) == 0


def test_host_entries_decay_with_the_host_half_life_and_vram_points_with_theirs():
    clock = Clock()
    index = PrefixIndex(clock=clock)                          # VRAM: the default 120 s
    ids = list(range(200))
    index.kept(ids)
    index.hit(ids)                                            # 1 hit: (1 + 1) x recency
    assert index.weight(ids) == index.weight(ids, host=True) == 2.0
    clock.now = prefix_index.HALFLIFE
    assert index.weight(ids) == pytest.approx(1.0)
    assert index.weight(ids, host=True) == pytest.approx(2.0 * 0.5 ** (prefix_index.HALFLIFE / 1800.0))
    assert prefix_index.HOST_HALFLIFE == 1800.0
    clock.now = 1800.0
    assert index.weight(ids, host=True) == pytest.approx(1.0)
    assert index.weight(ids) == pytest.approx(2.0 * 0.5 ** 15)
    index.kept(ids)                                           # the reuse count still decays with the VRAM half-life
    assert index.nodes[index.key(ids)].hits == pytest.approx(0.5 ** 15)


def test_a_forgotten_reused_node_keeps_its_history_when_kept_again():
    clock = Clock()
    index = PrefixIndex(halflife=10, clock=clock)
    shared, once = list(range(100)), list(range(1000, 1100))
    index.kept(shared)
    index.kept(once)
    index.hit(shared)
    index.hit(shared)
    index.prune([])                                           # both evicted: no copy holds either key
    assert not index.nodes and list(index._history) == [index.key(shared)]
    clock.now = 10.0
    index.kept(list(shared))                                  # kept again (a new list: re-keyed)
    index.kept(list(once))
    assert index.weight(shared) == pytest.approx(2.0)         # 1 + 2 hits * 0.5 (decayed by its age)
    assert index.weight(once) == 0.5 and not index._history
    for i in range(prefix_index.HISTORY_CAP + 1):             # bounded: least recently forgotten first
        index.nodes[(i, i, ())] = prefix_index.Node(0.0)
        index.nodes[(i, i, ())].hits = 1.0
    index.prune([])
    assert len(index._history) == prefix_index.HISTORY_CAP and (0, 0, ()) not in index._history


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan"), True, "120"])
def test_the_half_life_must_be_a_positive_finite_number(bad):
    with pytest.raises(ValueError, match="prefix-value-halflife"):
        checked_halflife(bad)
    assert checked_halflife(None) == prefix_index.HALFLIFE and checked_halflife(30) == 30.0


class Owner:
    """The decoder surface prefixes reads (as test_flashnext_prefix_retention's), with an injected value clock."""

    class Slot:
        limit = 10**9
        slot_generation = 0
        compact_indexer = None

        def begin_sequence_generation(self):
            self.slot_generation += 1

        def copy_prefix(self, source, pos, mtp_len):
            self.copied = (source, pos)

    def __init__(self, slots=4, keep=8):
        self.clock = Clock()
        self.free = [self.Slot() for _ in range(slots)]
        self.kept, self.keep, self.depth = [], keep, 3
        self.prefix_index = PrefixIndex(clock=self.clock)
        self.busy = set()
        self.host_tier, self.prefix_counters = None, dict.fromkeys(prefixes.COUNTERS, 0)

    def _busy(self):
        return set(self.busy)

    def _drop_kept(self, st):
        self.kept = [k for k in self.kept if k[1] is not st]

    def _grow(self, st, rows, *, protect=None):
        return True


def serve(owner, prompt):
    st, _, cached = prefixes.slot_for(owner, prompt, True)
    if len(prompt) - 1 > cached:
        prefixes.remember(owner, list(prompt[:-1]), st, {"pos": len(prompt) - 1, "mtp_len": len(prompt) - 2}, None)
    if not any(k[1] is st for k in owner.kept) and all(f is not st for f in owner.free):
        owner.free.append(st)
    return st, cached


def test_a_canonical_home_is_forked_rather_than_resumed_in_place():
    """Two forks copied the shared preamble: it is a canonical home, so a third prompt extending it copies it into
    a free slot instead of rewriting the home's slot, and the home stays a ladder's non-spare point."""
    owner = Owner(slots=4)
    preamble = list(range(1000))
    home, _ = serve(owner, preamble + [1])
    for i in range(2):                                        # the home's own chain is longer: these fork
        owner.kept.append((preamble + [5000 + i] * 10, home, {"pos": 1010, "mtp_len": 1009}, None))
        st, cached = serve(owner, preamble + [7000 + i] * 20)
        assert st is not home and cached == 1000
        owner.kept = [k for k in owner.kept if not (k[1] is home and len(k[0]) > 1000)]
    assert owner.prefix_index.refs(preamble) == 2
    st, cached = serve(owner, preamble + [9] * 30)            # nothing longer on the home: still a fork
    assert st is not home and cached == 1000 and st.copied == (home, 1000)


def test_an_idle_chain_held_elsewhere_or_in_host_costs_less_to_evict():
    owner = Owner(slots=2)
    a, _ = serve(owner, list(range(500)))
    b, _ = serve(owner, list(range(10_000, 10_400)))
    assert prefixes._idle(owner, set())[1] is b               # 399 tokens against 499
    owner.host_tier = SimpleNamespace(entries=[{"points": [(list(range(499)),)]}])
    assert prefixes._idle(owner, set())[1] is a               # a's point is also in host RAM: half its cost


def _all_kept(owner, chains):
    """Pop one free slot per chain and keep each chain's points there (``remember``); returns the slots."""
    slots = []
    for points in chains:
        st = owner.free.pop()
        for ids in points:
            prefixes.remember(owner, ids, st, {"pos": len(ids), "mtp_len": len(ids)}, None)
        slots.append(st)
    return slots


def _preamble_chains():
    preamble = list(range(1000))
    source = [preamble, preamble + list(range(50_000, 55_000))]          # the preamble, then a long conversation
    cheap = [list(range(20_000, 20_500))]
    costly = [list(range(30_000, 33_000))]
    return preamble, [source, cheap, costly]


def test_a_fork_takes_the_slot_a_cold_placement_would_evict():
    """Every slot keeps a chain and the shared preamble's chain is too long to resume in place: the prompt forks the
    preamble into the slot the cold path evicts (the cheapest idle chain) instead of prefilling it."""
    owner = Owner(slots=3, keep=64)
    preamble, chains = _preamble_chains()
    source, cheap, costly = _all_kept(owner, chains)
    assert not owner.free
    st, cached = serve(owner, preamble + [7] * 40)
    assert st is cheap and cached == len(preamble) and st.copied == (source, len(preamble))
    assert owner.prefix_counters["fork_hits"] == 1
    assert {len(k[0]) for k in owner.kept if k[1] is source} == {1000, 6000}       # the source chain stays whole
    assert any(k[1] is costly for k in owner.kept)


def test_fork_into_victim_never_evicts_its_source_and_a_busy_source_still_forks():
    owner = Owner(slots=3, keep=64)
    preamble = list(range(1000))
    _all_kept(owner, [[preamble], [list(range(20_000, 23_000))], [list(range(30_000, 34_000))]])
    fork = next(k for k in owner.kept if k[0] == preamble)
    assert prefixes._fork_into_victim(owner, fork, preamble + [7] * 40, None) is None   # the source costs least
    assert len(owner.kept) == 3 and fork in owner.kept and not owner.free
    owner = Owner(slots=3, keep=64)
    preamble, chains = _preamble_chains()
    source, cheap, costly = _all_kept(owner, chains)
    owner.busy = {id(source)}                                                       # a live request in the source
    st, cached = serve(owner, preamble + [7] * 40)
    assert st is cheap and cached == len(preamble) and st.copied == (source, len(preamble))
    assert any(k[1] is costly for k in owner.kept)


def test_fork_into_victim_takes_pinned_chains_last():
    from tensorfold.families.qwen4_exp.cuda.prefix_pins import Pins
    owner = Owner(slots=3, keep=64)
    owner.e, owner._chain_bytes = SimpleNamespace(budget=10**12), lambda st: 0
    owner.prefix_pins = Pins(ttl=30.0, slots=4, fraction=1.0, clock=owner.clock)
    preamble, chains = _preamble_chains()
    source, cheap, costly = _all_kept(owner, chains)
    owner.prefix_pins.pin(owner, cheap)
    st, cached = serve(owner, preamble + [7] * 40)
    assert st is costly and cached == len(preamble) and owner.prefix_pins.overrides == 0
    assert st.copied == (source, len(preamble))
    assert any(k[1] is cheap for k in owner.kept)


def test_fork_into_victim_changes_nothing_with_a_free_slot_or_without_room():
    owner = Owner(slots=4, keep=64)
    preamble, chains = _preamble_chains()
    source, cheap, costly = _all_kept(owner, chains)
    free = owner.free[0]
    st, cached = serve(owner, preamble + [7] * 40)
    assert st is free and cached == len(preamble) and st.copied == (source, len(preamble))
    assert {id(k[1]) for k in owner.kept} == {id(source), id(cheap), id(costly), id(free)}
    owner = Owner(slots=3, keep=64)
    _, cheap, _ = _all_kept(owner, chains)
    owner._grow = lambda st, rows, *, protect=None: False                           # no room for the copy
    st, cached = serve(owner, preamble + [7] * 40)
    assert st is cheap and cached == 0 and not hasattr(st, "copied")             # the cold path's own victim


# ----------------------------------------------------------------------------------- instrumentation
def test_lookup_times_and_evicted_then_reused_points_are_recorded():
    owner = Owner(slots=1)
    first = list(range(3 * BLOCK))
    serve(owner, first + [1])
    record = prefixes.usage(owner, owner.kept)
    assert record["lookup_samples"] == 1 and record["lookup_us_p50"] >= 0 and record["evicted_reused"] == 0
    owner.free.append(prefixes.evict(owner, None))            # the point goes by value
    owner.clock.now = 30.0
    serve(owner, first + [2, 3])                              # extends it within 60 s: counted once
    serve(owner, first + [2, 4])
    assert prefixes.usage(owner, owner.kept)["evicted_reused"] == 1
    other = list(range(5000, 5000 + 2 * BLOCK))
    owner.prefix_index.evicted(other)
    owner.clock.now = 200.0                                   # past the window: not counted
    serve(owner, other + [1, 2])
    record = prefixes.usage(owner, owner.kept)
    assert record["evicted_reused"] == 1 and record["lookup_samples"] == 4
    assert record["lookup_us_p99"] >= record["lookup_us_p50"]
    # at any age: both extensions counted, with the tokens their placements did not resume and their ages
    assert record["evicted_extended"] == 2
    assert record["evicted_extended_by_age"] == {"le_1m": 1, "le_10m": 1, "le_1h": 0, "gt_1h": 0}
    assert record["evicted_extended_max_age_s"] == 170.0
    assert record["evicted_extended_tokens"] == 3 * BLOCK + 2 * BLOCK       # both were cold placements


def test_an_evicted_point_counts_once_its_placement_succeeds_and_at_any_age():
    """A failed placement (a held request) leaves its matches remembered for the retry; an eviction an hour old
    still counts, and a resume that reaches part of it loses only the rest."""
    index = PrefixIndex(clock=Clock())
    long = list(range(10 * BLOCK))
    index.evicted(long)
    index.clock.now = 5000.0
    prompt = long + [7, 8]
    index.admitting()
    index.note_reuse(prompt)
    index.admitted()                                          # NoRoom: nothing resumed, nothing counted
    assert index.record()["evicted_extended"] == 0
    index.admitting()
    index.note_reuse(prompt)
    index.resumed(4 * BLOCK)                                  # a host or shorter point resumed 4 blocks of it
    index.admitted()
    record = index.record()
    assert record["evicted_extended"] == 1 and record["evicted_reused"] == 0
    assert record["evicted_extended_tokens"] == 6 * BLOCK
    assert record["evicted_extended_by_age"]["gt_1h"] == 1 and record["evicted_extended_max_age_s"] == 5000.0
    index.admitting()
    index.note_reuse(prompt)                                  # counted once
    index.resumed(0)
    index.admitted()
    assert index.record()["evicted_extended"] == 1
    points = [list(range(i, i + BLOCK)) for i in range(prefix_index.EVICTED_CAP + 1)]   # distinct one-block points
    for point in points:                                      # bounded: the most recent evictions
        index.evicted(point)
    assert len(index._evicted) == prefix_index.EVICTED_CAP
    assert index.key(points[0])[1] not in index._evicted and index.key(points[-1])[1] in index._evicted


def test_point_keys_from_a_hashed_prompt_equal_fresh_keys():
    """Points kept from a looked-up prompt take their keys from its chain: the same keys as hashing them afresh."""
    rng = random.Random(7)
    prompt = [rng.randrange(1000) for _ in range(5 * BLOCK + 9)]
    index = PrefixIndex()
    index.longest(prompt, [])
    for n in (0, 1, BLOCK - 1, BLOCK, 3 * BLOCK + 5, len(prompt)):
        assert index.key(prompt[:n]) == prefix_index.key_of(prompt[:n])
    other = prompt[:2 * BLOCK] + [1001] * 3                  # not a prefix of the prompt: hashed afresh
    assert index.key(other) == prefix_index.key_of(other)


def test_compact_points_key_share_and_verify_like_lists(monkeypatch):
    """Compact points (``array('i')``: DeepSeek-V4.1's kept and host ids) cut from a list prompt's compact copy take
    the list path's keys, are verified against list prompts by value through their int32 views (no collision
    counted), prefix a compact prompt (a restored host entry's longest, ``prime``) from its chain, and keep their own
    buffer: a PromptHash of compact tokens holds them as its ``ids``, and ``compact`` returns them as they are."""
    import numpy as np

    rng = random.Random(5)
    prompt = [rng.randrange(129280) for _ in range(40 * BLOCK + 11)]
    hashed = prefix_index.PromptHash(prompt, np.asarray(prompt, dtype=np.int64))
    assert type(hashed.ids) is prefix_index.array and list(hashed.ids) == prompt
    assert np.shares_memory(hashed.array, np.frombuffer(hashed.ids, dtype=np.int32))
    assert prefix_index.compact(hashed.ids) is hashed.ids
    again = prefix_index.PromptHash(hashed.ids)
    assert again.ids is hashed.ids and again.chain == hashed.chain
    lists, packed = PrefixIndex(), PrefixIndex()
    lists.offer(prefix_index.PromptHash(prompt), prompt)
    packed.offer(hashed, prompt)
    cuts = (1, BLOCK, 7 * BLOCK + 3, 40 * BLOCK)
    for n in cuts:
        packed.share(hashed.ids[:n], prompt)
        assert packed.key(hashed.ids[:n]) == lists.key(prompt[:n]) == prefix_index.key_of(prompt[:n])
    end = hashed.ids + prefix_index.compact([9, 8, 7] * 30)        # a reply end: prompt + reply
    packed.share(end, prompt)
    assert packed.key(end) == prefix_index.key_of(prompt + [9, 8, 7] * 30)
    slot = Slot(10**9)
    points = [hashed.ids[:n] for n in cuts]
    unshared = prefix_index.compact(prompt[:5 * BLOCK])             # keyed by ``key`` (its own view), not shared
    found = packed.longest(prompt + [1], [(ids, ids) for ids in [unshared, *points]])
    assert found[0] is points[-1] and packed.collisions == 0
    assert packed.longest(prompt, [(unshared, unshared)], minimum=1)[0] is unshared and packed.collisions == 0
    assert packed.longest(prompt[:BLOCK] + [5], [(unshared, unshared)]) is None and packed.collisions == 0
    restored = PrefixIndex()                                    # a restored entry: compact points, a compact longest
    longest = prefix_index.compact(prompt)
    shorter = [longest[:n] for n in cuts]
    calls, real = [], prefix_index._chain
    monkeypatch.setattr(prefix_index, "_chain", lambda v, blocks: calls.append(blocks) or real(v, blocks))
    restored.prime([*shorter, longest])
    assert calls == [len(prompt) // BLOCK]                         # the longest hashed once, the rest covered
    assert [restored.key(ids) for ids in shorter] == [prefix_index.key_of(prompt[:n]) for n in cuts]


def test_a_hash_built_before_admission_serves_the_same_keys_and_hits_without_hashing(monkeypatch):
    """A request's PromptHash, built off the scheduler thread from its validation copy (int64 values) and offered at
    placement, equals the one the lookup builds from the list, and the lookups, point keys and shares it serves equal
    the list path's on a long prompt; the offered prompt is never rehashed. A hash of another list (an image
    prompt's re-keyed ids) or of a changed length is ignored."""
    import numpy as np

    rng = random.Random(11)
    prompt = [rng.randrange(129280) for _ in range(300_000 + 17)]
    values = np.asarray(prompt, dtype=np.int64)
    built, fresh = prefix_index.PromptHash(prompt, values), prefix_index.PromptHash(prompt)
    assert built.chain == fresh.chain and np.array_equal(built.array, fresh.array)
    with pytest.raises(ValueError):
        prefix_index.PromptHash(prompt, values[:-1])
    slot = Slot(10**9)
    points = [prompt[:n] for n in (BLOCK, 777 * BLOCK, 4000 * BLOCK + 3)] + [prompt[:5 * BLOCK] + [7]]
    lists, offered = PrefixIndex(), PrefixIndex()
    want = [lists.longest(prompt, [(ids, (ids, slot)) for ids in points], limit=limit)
            for limit in (None, 777 * BLOCK, 2 * BLOCK)]
    end = prompt + [5, 6]
    end_key = prefix_index.key_of(end)
    calls = []
    real = prefix_index._chain
    monkeypatch.setattr(prefix_index, "_chain", lambda v, blocks: calls.append(blocks) or real(v, blocks))
    offered.offer(built, prompt)
    got = [offered.longest(prompt, [(ids, (ids, slot)) for ids in points], limit=limit)
           for limit in (None, 777 * BLOCK, 2 * BLOCK)]
    assert [None if f is None else f[0] for f in got] == [None if f is None else f[0] for f in want]
    assert [offered.key(ids) for ids in points[:3]] == [lists.key(ids) for ids in points[:3]]
    offered.share(end, prompt)
    assert offered.key(end) == end_key and offered.collisions == lists.collisions == 0
    assert calls and all(blocks < 10 for blocks in calls)    # only the short non-prefix point: no prompt rehash
    ignored = PrefixIndex()
    ignored.offer(built, list(prompt))                       # another list: not this prompt's identity
    ignored.offer(prefix_index.PromptHash(prompt[:10]), prompt)
    assert not ignored._prompts


def test_ds41_prepare_prompt_builds_the_hash_and_message_points_the_admission_would():
    import numpy as np

    from tensorfold.families.deepseek_v4.prompts_v41 import message_points, rerendered_header
    from tensorfold.families.deepseek_v4.vendor import encoding_dsv41 as native

    names = {native.USER_SP_TOKEN: 3, native.SYSTEM_SP_TOKEN: 4, native.LATEST_REMINDER_SP_TOKEN: 5,
             native.ASSISTANT_SP_TOKEN: 6, native.thinking_start_token: 7, native.thinking_end_token: 8,
             native.dsml_token: 14}
    points, rerendered = message_points(names.get), rerendered_header(names.get)
    rng = random.Random(3)
    prompt = [rng.choice((3, 4, 6, 7, 8, 9, 10, 11, 12, 13)) for _ in range(5000)] + [6, 7]
    owner = object.__new__(ds41.PrefixOwner)         # only the two immutable fields prepare_prompt reads
    owner.points, owner.rerendered = points, rerendered
    for values in (None, np.asarray(prompt, dtype=np.int64)):
        s = SimpleNamespace(prompt=list(prompt), vision=None)
        owner.prepare_prompt(s, values)
        assert s.message_points == points(prompt) and s.prompt_hash.tokens is s.prompt
        assert s.header_point == rerendered(prompt) == len(prompt) - 1
        assert s.prompt_hash.chain == prefix_index.PromptHash(prompt).chain
    image = SimpleNamespace(prompt=list(prompt), vision=object())   # re-keyed at admission: nothing prepared
    owner.prepare_prompt(image, None)
    assert not hasattr(image, "prompt_hash") and not hasattr(image, "message_points")


def test_a_released_prompt_list_is_not_retained_and_its_chain_still_serves_prefixes():
    """``release``: the recent-prompt entry keeps its compact ids (same chain, same LRU place) and lets the list go,
    so no garbage collection walks a finished request's prompt list; prefix keys stay bit-identical to hashing."""
    import gc

    from tensorfold.families.qwen4_exp.cuda.prefix_index import PromptHash, compact, key_of

    rng = random.Random(5)
    first, prompt = ([rng.randrange(1, 129_280) for _ in range(n)] for n in (3 * BLOCK + 9, 9 * BLOCK + 17))
    index = PrefixIndex()
    for tokens in (first, prompt):
        index.offer(PromptHash(tokens), tokens)
    hashed = index._prompts[id(prompt)]
    ids = compact(prompt[:5 * BLOCK + 3])
    index.share(ids, prompt)                                   # a kept point cut from the live prompt
    shared = index.key(ids)

    index.release(prompt)
    assert hashed.tokens is hashed.ids and list(hashed.ids) == prompt
    assert next(iter(index._prompts.values())).tokens is first          # order kept: the other entry is older
    assert list(index._prompts.values())[-1] is hashed and id(prompt) not in index._prompts
    assert not any(r is hashed or r is index._prompts for r in gc.get_referrers(prompt))
    assert shared == key_of(prompt[:5 * BLOCK + 3])
    for n in (BLOCK - 1, 4 * BLOCK, 7 * BLOCK + 5, len(prompt)):     # prefixes keyed from the kept chain, as hashed
        part = compact(prompt[:n])
        assert index._covering(part) is hashed and index.key(part) == key_of(prompt[:n])
    later = compact(prompt[:6 * BLOCK])
    index.share(later, prompt)             # the list's identity no longer resolves: hashed instead, same key
    assert index.key(later) == key_of(prompt[:6 * BLOCK])
    index.release(prompt)                  # released already: nothing left to release
    index.release(first)
    assert all(h.tokens is h.ids and index._prompts[id(h.ids)] is h for h in index._prompts.values())
