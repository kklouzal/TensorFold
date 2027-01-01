"""Select and retain prompt prefixes without consuming a longer chain when a spare slot can hold a copy.

Lookup goes through the owner's ``prefix_index`` (``prefix_index.PrefixIndex``: chained block hashes, one token
verification of the chosen point), with the selection rules unchanged: the longest kept point the prompt extends.

Retention values come from the index's nodes (``prefix_index``): a point is worth the tokens it saves x (1 + its
decayed reuse count) x 0.5^(age since its last use / half-life). The tokens it saves are those past the next shorter
point of its chain, or all of them for a chain's end, a lone point or a canonical home (a point two or more forks
copied from: a shared preamble). Past ``keep`` the least valuable point goes; a slot for a new prompt (or room for a
growing stream) comes from the idle chain that costs least: the sum, over its points no other slot also holds, of the
tokens each saves past the chain's previous point x its node weight, halved where the host tier also holds it.

Past ``keep``, a chain's spare points go before any value: a chain keeps one point a doubling of distance from its end
(its ``LADDER``), so a prompt that diverges anywhere in it resumes within about that distance again, not cold.
Canonical homes are never a ladder's spare, forks of one copy from an idle home when one holds it, and a prompt that
would resume one in place forks it instead when a free slot can hold the copy. A prompt whose point must be copied
(its slot busy, its chain longer, a home) with no free slot, and that would otherwise go cold, forks it into the slot
the cold placement evicts (never the point's own: ``_fork_into_victim``).

An owner may carry session pins (``prefix_pins``, ``owner.prefix_pins``): pinned chains and points are evicted after
every unpinned one (value order within each group) and taken, counted, only when nothing else is left.
One optional owner hook: ``prefix_reach(entry, prompt)`` is how far a resume from a VRAM point actually reaches (the
host tier's ``MIN_GAIN`` comparison).
"""

from contextlib import nullcontext

from providerone.cleanup import raise_failures
from providerone.cuda.memory_gate import NoRoom

from .prefix_pins import OFF

LADDER = 4096          # tokens: the nearest band of a chain's ladder, each farther band twice as wide
_UNSCOPED = object()   # Legacy policy only; None is the explicit local/no-auth domain in selected FIFO profiles.


def entry_end(prompt) -> int:
    """Where a prompt's kept point ends: one token early, since a next turn re-renders the generation prompt's tail
    there (a turn sent back without its reasoning renders ``<think>`` and two newlines in its place)."""
    return max(1, len(prompt) - 1)


# Automatic prefix reuse by tier (``slot_for``): lookups, and hits/tokens resumed in place, forked into another slot
# (free, or the cold placement's victim) or restored from host RAM (the owner's ``prefix_counters``).
COUNTERS = ("lookups", "resume_hits", "resume_tokens", "fork_hits", "fork_tokens", "host_hits", "host_tokens")


def usage(owner, kept, **extra) -> dict:
    """The /stats ``prefix_cache`` record of ``kept`` (the caller reads ``owner.kept`` once; ``extra`` keys go
    before the counters)."""
    ends: dict[int, int] = {}
    for ids, slot, _snap, _tail in kept:
        ends[id(slot)] = max(ends.get(id(slot), 0), len(ids))
    return {"entries": len(kept), "capacity": owner.keep, "slots": len(ends), "tokens": sum(ends.values()), **extra,
            **dict(owner.prefix_counters), **owner.prefix_index.record(),
            **(OFF if getattr(owner, "prefix_pins", None) is None else owner.prefix_pins.record(owner)),
            "host": None if owner.host_tier is None else owner.host_tier.record()}


def fits(st, extent) -> bool:
    """Whether a slot's resident window holds a request's whole extent (None: uniform slots, every slot fits)."""
    return extent is None or st.limit >= extent


def _take_free(owner, extent=None, where=None):
    """Remove and return the free slot that fits ``extent`` (and passes ``where``) with the shortest window (best fit
    keeps longer windows for longer requests); among equal windows the last, as ``pop()``. None when none fits."""
    if extent is None and where is None:
        return owner.free.pop() if owner.free else None
    index = None
    for i in range(len(owner.free) - 1, -1, -1):
        st = owner.free[i]
        if (fits(st, extent) and (where is None or where(st))
                and (index is None or st.limit < owner.free[index].limit)):
            index = i
    return None if index is None else owner.free.pop(index)


def has_room(owner, extent, busy=None) -> bool:
    """A free slot, or an idle kept one, whose window holds ``extent``."""
    busy = owner._busy() if busy is None else busy
    return any(fits(st, extent) for st in owner.free) or _idle(owner, busy, extent=extent) is not None


def _best(owner, prompt, busy=(), *, principal=_UNSCOPED, extent=None, prefer=None):
    """The longest kept point (first in ``kept`` order among equal lengths; ``prefer`` orders ties first) shorter
    than the prompt that it extends, in no ``busy`` slot, of ``principal`` and in a slot that holds ``extent``."""

    def accept(k):
        return (id(k[1]) not in busy and (extent is None or fits(k[1], extent))
                and (principal is _UNSCOPED or "prefix_principal" in k[2] and k[2]["prefix_principal"] == principal))

    found = owner.prefix_index.longest(prompt, [(k[0], k) for k in owner.kept], accept, prefer=prefer)
    return None if found is None else found[1]


def _resumed(entry, prompt):
    """What a prompt resumes from ``entry``: the kept point itself, or, for an exact repeat of the prompt that kept it
    (its ids plus the one token after them), that prompt's end (``MultiDecoder._keep_end``). Returns the state, the
    MTP tail, the cached token count and the end's head/stream rows (None unless exact)."""

    end = entry[2].get("prompt_end")
    if end is not None and len(prompt) == len(entry[0]) + 1 and prompt[-1] == end["token"]:
        return end["state"], end["tail"], len(prompt), end
    return entry[2], entry[3], len(entry[0]), None


def _drop_end(snap) -> None:
    """A prompt resuming a kept point without its end rewrites the end's last row (and MTP row): the point keeps only
    its own state. A point marked ``exact`` (Gemma 4: its snapshot is the end's, which also resumes the point one row
    earlier) serves exact repeats only through its end, so it becomes an ordinary point: never exact without an end."""
    snap.pop("prompt_end", None)
    snap.pop("exact", None)


def _resume(state, tail, end, entry):
    resume = {"state": state, "tail": tail}
    if end is not None:     # the kept point it came from, which a refused admission keeps again
        resume.update(head=end["head"], last=end["last"], kept=(entry[0], entry[2], entry[3]))
    return resume


def _longer(kept, entry):
    return any(k[1] is entry[1] and len(k[0]) > len(entry[0]) for k in kept)


def _lost(kept, entry) -> int:
    """The kept tokens a prompt resuming ``entry`` in place discards from its chain."""

    return max(len(k[0]) for k in kept if k[1] is entry[1]) - len(entry[0])


def _home(owner, entry) -> bool:
    """Whether ``entry`` is a canonical home: two or more forks copied from its point (a shared preamble)."""
    return owner.prefix_index.refs(entry[0]) >= 2


def _point_value(owner, entry) -> float:
    """What dropping one kept point loses: the tokens it saves past the next shorter point of its chain (all of them
    for a chain's end, a lone point or a canonical home) x its node weight (``prefix_index``)."""

    n = len(entry[0])
    if not _home(owner, entry):
        lengths = [len(k[0]) for k in owner.kept if k[1] is entry[1]]
        shorter = [m for m in lengths if m < n]
        if shorter and n < max(lengths):
            n -= max(shorter)
    return n * owner.prefix_index.weight(entry[0])


def _host_keys(owner) -> set:
    host = getattr(owner, "host_tier", None)
    if host is None:
        return set()
    index = owner.prefix_index
    if getattr(host, "indexed", False):          # its points are known to the index (``tier_index.TierIndex``)
        return index.held
    with _scan(host):
        return {index.key(point[0]) for entry in host.entries for point in entry["points"]}


def _scan(host):
    """The context a walk over ``host``'s entries runs in: a tier that times its walks (``scanning``), or none."""
    return nullcontext() if getattr(host, "scanning", None) is None else host.scanning()


def _idle(owner, busy, *spared, extent=None, where=None):
    """The idle kept slot (none of ``spared``; one that holds ``extent``; one ``where`` accepts) whose chain costs
    least to drop (the module docstring), as its longest entry, or None."""

    chains: dict[int, list] = {}
    for k in owner.kept:
        if id(k[1]) not in busy and all(k[1] is not s for s in spared) and (extent is None or fits(k[1], extent)) \
                and (where is None or where(k[1])):
            chains.setdefault(id(k[1]), []).append(k)
    if not chains:
        return None
    index = owner.prefix_index
    homes: dict[tuple, set] = {}
    for k in owner.kept:
        homes.setdefault(index.key(k[0]), set()).add(id(k[1]))
    host = _host_keys(owner)
    pins = getattr(owner, "prefix_pins", None)
    pinned = set() if pins is None else pins.slots_of(owner)
    best, low = None, None
    for slot, points in chains.items():
        points = sorted(points, key=lambda k: len(k[0]))
        cost, previous = 0.0, 0
        for k in points:
            key = index.key(k[0])
            if len(homes[key]) == 1:            # no other slot holds this point
                cost += (len(k[0]) - previous) * index.weight(k[0]) * (0.5 if key in host else 1.0)
            previous = len(k[0])
        cost = (slot in pinned, cost)                # pinned chains last (``prefix_pins``)
        if low is None or cost < low:
            best, low = points[-1], cost
    return best


def pinned_victim(owner, slot) -> None:
    """An eviction took a pinned slot chain (no unpinned victim was left): count the override."""
    pins = getattr(owner, "prefix_pins", None)
    if pins is not None and id(slot) in pins.slots_of(owner):
        pins.overrides += 1


def _spare(kept, protected=lambda entry: False, weight=lambda entry: 0) -> list:
    """Points a chain's ladder does not need: in each band of distance from its end, [2^b, 2^(b+1)) * LADDER, all but
    the one most likely reused (the highest node ``weight``: the band already bounds the tokens a divergence inside
    it loses; a conversation's newest message start, kept last with its chain's reuse count, outweighs its older
    turns' points), equal weights the farthest (a prompt diverging inside the band resumes there rather than a band
    farther out). A hit counts on every point the reused one extends, so an ancestor weighs at least as much as the
    deeper points reused through it and in practice ties go to the shallower point; the never-reused half weight and
    evicted-key history (``prefix_index``) keep shared preambles without changing this rule. Never its end, nor its root (its shortest point, as a rule the system block other conversations
    share), nor a ``protected`` point (it neither takes nor fills its band)."""

    ends: dict[int, tuple[int, int]] = {}
    for k in kept:
        low, high = ends.get(id(k[1]), (len(k[0]), len(k[0])))
        ends[id(k[1])] = (min(low, len(k[0])), max(high, len(k[0])))
    bands: dict[tuple, list] = {}
    for k in sorted(kept, key=lambda k: len(k[0])):    # a chain's points shortest first
        root, end = ends[id(k[1])]
        gap = end - len(k[0])
        if gap == 0 or len(k[0]) == root or protected(k):
            continue
        bands.setdefault((id(k[1]), (gap // LADDER).bit_length()), []).append(k)
    spare = []
    for points in bands.values():
        keep = max(points, key=weight)               # first (farthest) among equal weights
        spare.extend(k for k in points if k is not keep)
    return spare


def _spill(owner, entries) -> None:
    """Copy kept points the cache is about to drop into the host tier (``prefix_host``), one entry per slot chain."""

    host = getattr(owner, "host_tier", None)
    if host is None:
        return
    groups: dict[tuple, list] = {}
    for k in entries:                        # kept order: the same on every tensor-parallel rank
        groups.setdefault((id(k[1]), k[2].get("prefix_principal")), []).append(k)
    for (_slot, principal), points in groups.items():
        host.spill(points, principal)


def _restore_host(owner, prompt, principal, extent):
    """Restore the host tier's longest point the prompt extends into a free (or freed idle) slot with the same
    history ownership, when it saves ``MIN_GAIN`` tokens beyond the best VRAM point, or, with a tier that declares
    ``exact_repeat_below_min_gain``, when it is the exact end of this very prompt (an exact repeat: no prompt row
    computed, the original reply) and no VRAM point reaches that end; else None. (A host restore resumes in place: a
    prompt resuming an entry's shorter point, as a next turn resumes its previous prompt's reply-start boundary,
    leaves that prompt's exact end in host RAM only, where a VRAM fork would have kept it on its chain; such a tier
    serves its exact repeat from there as it would have been from VRAM, any other resumes the VRAM point.)"""

    from .prefix_host import MIN_GAIN

    host = owner.host_tier
    with _scan(host):
        found = host.best(prompt, None if principal is _UNSCOPED else principal, owner.prefix_index)
    if found is None:
        return None
    entry, index = found
    vram = _best(owner, prompt, principal=principal)
    if vram is not None:
        reach = getattr(owner, "prefix_reach", None)
        vram_reach = _resumed(vram, prompt)[2] if reach is None else reach(vram, prompt)
        n = len(entry["points"][index][0])
        exact = (host.exact_repeat_below_min_gain and n + 1 == len(prompt)
                 and host.ends_with(entry, index, prompt[-1]))
        if n - vram_reach < MIN_GAIN and not (exact and vram_reach < len(prompt)):
            return None
    rows = max(entry["rows"], len(prompt) + owner.depth + 2)

    def usable(st):
        return host.restorable(entry, st) and fits(st, extent) and st.limit >= rows

    # Evicting a slot for the destination, growing it and the tier's own preparation may make room by spilling;
    # those spills evict other entries, never this one (tiers that honor ``restoring``; with any other the entry may
    # be gone, its blocks holding the new one: restore only an entry still present).
    host.restoring = entry
    try:
        dst = _take_free(owner, where=usable)
        if dst is None:
            dst = evict(owner, None, extent=extent, where=usable)
        if dst is None:
            return None
        try:
            # restore() copies the entry's rows below its LONGEST point (a chain's ladder can pass this prompt), so
            # the slot's page table must already cover them.
            prepare = getattr(host, "prepare", None)
            if not (owner._grow(dst, rows) and (prepare is None or prepare(entry, index, dst))
                    and any(held is entry for held in host.entries)):
                owner.free.append(dst)
                return None
            dst.begin_sequence_generation()
            ids, snap, tail = host.restore(entry, index, dst)
            point = (ids, dst, snap, tail)
            state, resumed_tail, cached, end = _resumed(point, prompt)
            if end is None:     # as a resume in place: this prompt rewrites the restored end's last row
                _drop_end(snap)
            host.hold(dst, host.held(dst), state["pos"], state["mtp_len"])     # the request writes from its resume row
            remember(owner, ids, dst, snap, tail, principal=principal)    # kept in its new slot, as a resume in place
        except BaseException as primary:  # retain the popped slot even on cancellation
            try:
                owner._quarantine(dst)
                owner._retire_failed_slot(dst)
            except BaseException as cleanup:  # noqa: BLE001 - preserve restore and exclusive-retirement failures
                raise_failures(primary, [cleanup])
            raise
    finally:
        host.restoring = None
    owner.prefix_counters["host_hits"] += 1
    owner.prefix_counters["host_tokens"] += cached
    owner.prefix_index.hit(ids, prompt=prompt)
    return dst, _resume(state, resumed_tail, end, point), cached


def _count(owner, kind, cached):
    counters = getattr(owner, "prefix_counters", None)
    if counters is not None:
        counters[kind + "_hits"] += 1
        counters[kind + "_tokens"] += cached


def slot_for(owner, prompt: list[int], reuse: bool, *, principal=_UNSCOPED, extent=None):
    """``_place`` a request; the slot's writes then wait (GPU-side) for any host-tier spill still reading its rows.
    A reusing placement is one admission lookup of the index's instrumentation."""

    index = owner.prefix_index
    if reuse:
        index.admitting()
        index.note_reuse(prompt)
    try:
        placed = _place(owner, prompt, reuse, principal=principal, extent=extent)
        if reuse:
            index.resumed(placed[2])
    finally:
        _tidy(owner)
        if reuse:
            index.admitted()
    if getattr(owner, "host_tier", None) is not None:
        from .prefix_host import await_spill

        await_spill(placed[0])
    return placed


def _tidy(owner) -> None:
    """Forget index keys (and their references to token lists) and nodes no kept or host point holds any more."""
    host = getattr(owner, "host_tier", None)
    with _scan(host):
        owner.prefix_index.prune([*(k[0] for k in owner.kept),
                                  *(() if host is None or getattr(host, "indexed", False)
                                    else (p[0] for entry in host.entries for p in entry["points"]))])


def _place(owner, prompt: list[int], reuse: bool, *, principal=_UNSCOPED, extent=None):
    """Copy a fork into spare capacity; else resume a chain in place when that keeps more than it discards.

    ``extent`` (prompt + reply + speculative guard rows) restricts every placement, resume and fork target to
    slots whose resident window holds it (mixed windows); None keeps uniform slots' behavior."""

    counters = getattr(owner, "prefix_counters", None)
    if counters is not None and reuse:
        counters["lookups"] += 1
    if reuse and getattr(owner, "host_tier", None) is not None:
        restored = _restore_host(owner, prompt, principal, extent)
        if restored is not None:
            return restored
    busy = owner._busy()
    index = owner.prefix_index
    best = _best(owner, prompt, principal=principal,      # a canonical home's forks copy from an idle home
                 prefer=lambda k: id(k[1]) not in busy or not _home(owner, k)) if reuse else None
    fork = None             # a point to copy that found no free slot: the cold path's victim slot may take the copy
    if best is not None and (id(best[1]) in busy or _longer(owner.kept, best) or not fits(best[1], extent)
                             or _home(owner, best)):
        spare = _take_free(owner, extent)
        if spare is None:
            fork = best
    else:
        spare = None
    if spare is not None:
        placed = _fork(owner, best, spare, prompt)
        if placed is not None:
            return placed
        owner.free.append(spare)        # no room for the copy: a cold prefill would need as much, so resume in place
    best = _best(owner, prompt, busy, principal=principal, extent=extent) if reuse else None
    if best is not None:
        # resume in place unless that discards more kept tokens than going cold costs: the reused tokens prefilled
        # again, and with no free slot the whole chain a cold prefill evicts (best's own, if it is worth least)
        cold, lost = len(best[0]), _lost(owner.kept, best)
        if lost > cold and not any(fits(st, extent) for st in owner.free):
            victim = _idle(owner, busy, extent=extent)[1]
            cold += max(len(k[0]) for k in owner.kept if k[1] is victim)
        if lost > cold:
            best = None
    if best is not None:
        host = getattr(owner, "host_tier", None)
        held = None if host is None else host.held(best[1])
        best[1].begin_sequence_generation()
        if host is not None:
            host.hold(best[1], held)        # a resume keeps the slot's rows: they stay until the request writes
        n = len(best[0])
        # A slot's kept points are prefixes of its one history (every keep cuts the slot's running request; a resume
        # drops the points past it), so its points up to n are best's prefixes: no token comparison (each would
        # cost milliseconds at 680K tokens on the scheduler thread).
        _spill(owner, [k for k in owner.kept if k[1] is best[1] and len(k[0]) > n])   # the resume rewrites them
        owner.kept = [k for k in owner.kept if k[1] is not best[1] or len(k[0]) <= n]
        index.hit(best[0], prompt=prompt)
        state, tail, cached, end = _resumed(best, prompt)
        if host is not None:
            host.hold(best[1], host.held(best[1]), state["pos"], state["mtp_len"])
        if end is None:     # this prompt rewrites the end's last row (and MTP row) in place: the end no longer holds
            _drop_end(best[2])
        _count(owner, "resume", cached)
        return best[1], _resume(state, tail, end, best), cached
    idle = _take_free(owner, extent)
    if idle is not None:
        try:
            idle.begin_sequence_generation()
        except BaseException:
            owner.free.append(idle)
            raise
        return idle, None, 0
    if fork is not None:
        placed = _fork_into_victim(owner, fork, prompt, extent)
        if placed is not None:
            return placed
    idle = evict(owner, None, new_sequence=True, extent=extent)
    if idle is None:
        if extent is not None and (owner.free or _idle(owner, owner._busy()) is not None):
            raise NoRoom(f"a {extent}-row request waits for a slot whose resident window holds it")
        raise RuntimeError("no free stream slot")
    return idle, None, 0


def _fork(owner, best, spare, prompt):
    """Copy ``best``'s state into the popped slot ``spare`` (grown for the prompt, ``best``'s slot protected from the
    room it makes): the placement, or None without room (``spare`` is the caller's again)."""
    try:
        if not owner._grow(spare, len(prompt) + owner.depth + 2, protect=best[1]):
            return None
        spare.begin_sequence_generation()
        if getattr(owner, "host_tier", None) is not None:
            from .prefix_host import await_spill

            await_spill(spare)                  # the fork writes this slot before slot_for returns
        state, tail, n, end = _resumed(best, prompt)
        restored = spare.copy_prefix(best[1], n, state["mtp_len"],
            **({"indexer_snapshot": state["compact_indexer"], "poison_control": owner.poison_control}
               if spare.compact_indexer is not None else {}))
        if getattr(owner, "host_tier", None) is not None:   # the copied rows equal the source's host rows
            owner.host_tier.hold(spare, owner.host_tier.held(best[1]), n, state["mtp_len"])
        owner.prefix_index.hit(best[0], fork=True, prompt=prompt)
        state = state if restored is None else {**state, "compact_indexer": restored}
        _count(owner, "fork", n)
        return spare, _resume(state, tail, end, best), n
    except BaseException as primary:  # retain a popped fork slot even on cancellation
        try:
            owner._quarantine(spare)
            owner._retire_failed_slot(spare)
        except BaseException as cleanup:  # noqa: BLE001 - preserve fork and exclusive-retirement failures
            raise_failures(primary, [cleanup])
        raise


def _fork_into_victim(owner, fork, prompt, extent):
    """A prompt with a point to fork but no free slot that would otherwise go cold: the cold path evicts the idle
    chain that costs least (``evict``) anyway, so evict that same chain and copy the point into its slot instead of
    prefilling it (a shared preamble whose slots are all kept). Never the fork's source: when the source's chain is
    the least valuable, the cold path stays (``_place`` resumes such a source in place before it gets here). Without
    room for the copy the victim slot serves the cold placement it was evicted for. None: no victim."""
    victim = _idle(owner, owner._busy(), extent=extent)
    if victim is None or victim[1] is fork[1]:
        return None
    spare = evict(owner, None, fork[1], extent=extent)      # the same chain: only a costlier one is excluded
    if spare is None:
        return None
    placed = _fork(owner, fork, spare, prompt)
    if placed is not None:
        return placed
    try:
        spare.begin_sequence_generation()
    except BaseException:
        owner.free.append(spare)
        raise
    return spare, None, 0


def evict(owner, keep, protect=None, *, new_sequence=False, extent=None, where=None):
    """The idle kept slot whose chain costs least (never ``keep`` or ``protect``; one that holds ``extent``; one
    ``where`` accepts), its entries spilled to the host tier (if any) and dropped, or None."""

    idle = _idle(owner, owner._busy(), keep, protect, extent=extent, where=where)
    if idle is None:
        return None
    pinned_victim(owner, idle[1])
    chain = [k for k in owner.kept if k[1] is idle[1]]
    _spill(owner, chain)
    if new_sequence:
        idle[1].begin_sequence_generation()
    for k in chain:
        owner.prefix_index.evicted(k[0])
    owner._drop_kept(idle[1])
    return idle[1]


def remember(owner, ids, st, snap, tail, *, principal=_UNSCOPED) -> None:
    """Keep a point of ``st``'s chain; past ``keep`` entries, the least valuable spare ladder point goes first, then
    the least valuable point, displaced idle slots back to the free list."""

    if principal is _UNSCOPED:
        gone = [k[1] for k in owner.kept if k[0] == ids]
        owner.kept = [k for k in owner.kept if k[0] != ids] + [(ids, st, snap, tail)]
    else:
        if "prefix_principal" not in snap or snap["prefix_principal"] != principal:
            raise ValueError("prefix publication differs from its actual request principal")
        def same(entry):
            return entry[0] == ids and "prefix_principal" in entry[2] and entry[2]["prefix_principal"] == principal
        gone = [entry[1] for entry in owner.kept if same(entry)]
        owner.kept = [entry for entry in owner.kept if not same(entry)] + [(ids, st, snap, tail)]
    shorter = [k[0] for k in owner.kept if k[1] is st and len(k[0]) < len(ids)]
    owner.prefix_index.kept(ids, max(shorter, key=len) if shorter else None)
    pins = getattr(owner, "prefix_pins", None)
    new = owner.kept[-1]
    while len(owner.kept) > owner.keep:
        # Never the point just kept: its caller resumes it next (a host restore's ``place`` restores its snapshot,
        # which ``_sweep`` would drop with it) or has just paid for its snapshot.
        others = [k for k in owner.kept if k is not new]
        spare = [k for k in _spare(owner.kept, lambda k: _home(owner, k), lambda k: owner.prefix_index.weight(k[0]))
                 if k is not new]
        pinned = set() if pins is None else pins.points()
        def held(k):
            return (id(k[1]), id(k[0])) in pinned
        # spare ladder points first, then any point; pinned points after every unpinned one (``prefix_pins``)
        group = next((g for g in ([k for k in spare if not held(k)], [k for k in others if not held(k)],
                                  spare, others) if g), None)
        if group is None:
            break
        entry = min(group, key=lambda k: _point_value(owner, k))
        if pinned and held(entry):
            pins.overrides += 1
        owner.prefix_index.evicted(entry[0])
        _spill(owner, [entry])
        owner.kept = [k for k in owner.kept if k is not entry]      # by identity: entries hold tensors
        gone.append(entry[1])
    busy = owner._busy()
    for old in gone:
        if old is not st and id(old) not in busy and all(k[1] is not old for k in owner.kept) and \
                all(f is not old for f in owner.free):
            owner.free.append(old)
