"""Session pins for the kept-point prefix cache (``prefixes``): a just-finished conversation's chain is evicted last
for a few seconds, so its next turn resumes instead of being displaced by unrelated churn in between.

A pin is keyed by its session: an explicit client session id (OpenAI ``user`` / ``X-Session-Id``) or, without one,
the slot chain the finished request kept (the next turn resuming in place refreshes it). It records the slot and the
chain's points at pin time (their token lists and ``PrefixIndex`` keys) and expires ``ttl`` seconds after its latest
refresh. A slot is pinned while a live pin names it and the slot still keeps one of the pinned points (a slot that
was evicted, or rewritten by another chain, is not); a host-tier entry is pinned while it holds a live pin's point
(the chain was spilled).

Pins only change victim order: every eviction (``prefixes._idle``/``evict``, the points cap in ``remember``, the
host tier's placement) takes unpinned victims first, by value, then pinned ones, by value. An eviction that has to
take a pinned victim proceeds and is counted (``overrides``); pins never refuse room or hold a request. Bounds: at
most ``slots`` pins; the VRAM chains of pins whose slot still keeps them at most ``fraction`` of the owner's KV budget
(ledger bytes); and the host-tier entries of host-only pins (their chain left VRAM, a spilled copy remains) at most
``fraction`` of the host tier's capacity per rank. Over a cap the least valuable pin that counts toward it goes, the
prefix tier's value: its chain's longest point's tokens x that point's node weight (``PrefixIndex.key_weight``:
reuse count and recency), oldest first among equals, so a large live session is not unpinned to keep a small idle
one. The count and VRAM caps are enforced when a pin is made, the host cap also whenever the host tier chooses a
victim (a pin becomes host-only after it was made). Expired pins drop lazily, on the next use. ``clock`` is
injectable for tests. Rank 0 decides; nothing is announced or persisted.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict

TTL = 30.0                  # seconds: default --prefix-pin-ttl
FRACTION = 0.25             # default --prefix-pin-fraction of the KV budget


def checked_pins(ttl, slots, fraction) -> tuple[float, int | None, float]:
    """(--prefix-pin-ttl seconds, --prefix-pin-slots or None for keep_slots // 2, --prefix-pin-fraction), defaults
    filled; ttl 0 turns pinning off."""
    ttl = TTL if ttl is None else ttl
    fraction = FRACTION if fraction is None else fraction
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or not 0 <= ttl < math.inf:
        raise ValueError("--prefix-pin-ttl must be a nonnegative finite number of seconds (0: no pins)")
    if slots is not None and (type(slots) is not int or slots < 0):
        raise ValueError("--prefix-pin-slots must be a nonnegative integer")
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 <= fraction <= 1:
        raise ValueError("--prefix-pin-fraction must be a number in [0, 1]")
    return float(ttl), slots, float(fraction)


class Pin:
    """``points``: the chain's kept token lists at pin time, by identity (a kept point keeps its list while it
    exists; held here so ids stay unique); ``keys``: their index keys (host-tier entries hold copies); ``top``: the
    longest point's (tokens, key), its value (``Pins._value``)."""
    __slots__ = ("slot", "points", "ids", "keys", "expires", "top")

    def __init__(self, slot, points, keys, expires: float, top: tuple[int, tuple]) -> None:
        self.slot, self.points, self.keys, self.expires, self.top = slot, points, keys, expires, top
        self.ids = frozenset(id(p) for p in points)


class Pins:
    def __init__(self, *, ttl: float, slots: int, fraction: float, clock=time.monotonic) -> None:
        self.ttl, self.slots, self.fraction, self.clock = ttl, slots, fraction, clock
        self._pins: OrderedDict = OrderedDict()      # session key -> Pin, oldest refresh first
        self.pins = 0                                # pins made or refreshed
        self.expired = 0
        self.overrides = 0                           # evictions that had to take a pinned victim

    @property
    def enabled(self) -> bool:
        return self.ttl > 0 and self.slots > 0 and self.fraction > 0

    def _expire(self) -> None:
        now = self.clock()
        for key in [k for k, pin in self._pins.items() if pin.expires <= now]:
            del self._pins[key]
            self.expired += 1

    @staticmethod
    def _holds(owner, pin) -> bool:
        """Whether ``pin``'s slot still keeps one of its points (identity only: safe from the /stats thread)."""
        return any(k[1] is pin.slot and id(k[0]) in pin.ids for k in owner.kept)

    def pin(self, owner, slot, session=None) -> None:
        """Pin (or refresh) ``slot``'s kept chain for ``session`` (None: the slot itself), then enforce the caps."""
        if not self.enabled:
            return
        self._expire()
        points = tuple(k[0] for k in owner.kept if k[1] is slot)
        if not points:
            return
        index = owner.prefix_index
        keys = frozenset(index.key(p) for p in points)
        top = max(points, key=len)
        name = ("slot", id(slot)) if session is None else ("session", session)
        for other in [k for k, pin in self._pins.items() if pin.slot is slot or k == name]:
            del self._pins[other]                    # one pin per slot: a session that moved, or the implicit pin
        self._pins[name] = Pin(slot, points, keys, self.clock() + self.ttl, (len(top), index.key(top)))
        self.pins += 1
        self._cap(owner)

    def _value(self, owner, pin) -> float:
        n, key = pin.top
        return n * owner.prefix_index.key_weight(key)

    def _drop_least(self, owner, names) -> None:
        """Drop the least valuable of the pins ``names`` (oldest first among equal values)."""
        order = {name: i for i, name in enumerate(self._pins)}
        del self._pins[min(names, key=lambda name: (self._value(owner, self._pins[name]), order[name]))]

    def _cap(self, owner) -> None:
        """At a pin: the pin count and pinned VRAM chains' bytes, then the host cap (the module docstring), each by
        dropping the least valuable pin that counts toward it."""
        while len(self._pins) > self.slots:
            self._drop_least(owner, list(self._pins))
        vram = self.fraction * owner.e.budget
        while True:
            held = [name for name, pin in self._pins.items() if self._holds(owner, pin)]
            if not held or sum(owner._chain_bytes(self._pins[name].slot) for name in held) <= vram:
                break
            self._drop_least(owner, held)
        self._cap_host(owner)

    def _cap_host(self, owner) -> None:
        """Host-only pins' host-tier entries within ``fraction`` of the tier's capacity per rank."""
        tier = getattr(owner, "host_tier", None)
        if tier is None:
            return
        cap = self.fraction * tier.capacity_bytes
        while True:
            only = [name for name, pin in self._pins.items() if not self._holds(owner, pin)]
            if not only or tier.bytes_holding(set().union(*(self._pins[name].keys for name in only))) <= cap:
                break
            self._drop_least(owner, only)

    def slots_of(self, owner) -> set[int]:
        """ids of the slots whose chains are pinned now."""
        if not self._pins:
            return set()
        self._expire()
        return {id(pin.slot) for pin in self._pins.values() if self._holds(owner, pin)}

    def points(self) -> set[tuple[int, int]]:
        """(id(slot), id(token list)) of every live pin's VRAM points: the pinned slot's own points, by identity (a
        point of another slot with an equal key, say a shared system-prompt root, is not pinned)."""
        if not self._pins:
            return set()
        self._expire()
        return {(id(pin.slot), i) for pin in self._pins.values() for i in pin.ids}

    def keys(self, owner) -> set:
        """Index keys of every live pin's points (VRAM or spilled), host-only pins within their host cap: the host
        tier asks when it chooses a victim."""
        if not self._pins:
            return set()
        self._expire()
        self._cap_host(owner)
        return set().union(*(pin.keys for pin in self._pins.values()))

    def record(self, owner) -> dict:
        """/stats fields (read on another thread: snapshots only, nothing dropped here)."""
        now = self.clock()
        held = [pin for pin in list(self._pins.values()) if pin.expires > now and self._holds(owner, pin)]
        return {"session_pins": self.pins, "pin_expired": self.expired, "pin_overrides": self.overrides,
                "pinned_slots": len(held), "pinned_bytes": sum(owner._chain_bytes(pin.slot) for pin in held)}


OFF = {"session_pins": 0, "pin_expired": 0, "pin_overrides": 0, "pinned_slots": 0, "pinned_bytes": 0}
