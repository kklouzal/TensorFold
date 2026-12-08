"""Gemma 4 SM70 prompt-prefix reuse: Flash Next's retention policy (qwen4_exp ``prefixes``) over this engine's slots.

A kept point is (prompt ids, slot, snapshot record, None): the slot's full-attention caches hold every row below the
point (rows past it are rewritten before any read) and a snapshot holds the sliding-window ring rows the point needs
(target and drafter rings are overwritten as the slot moves on). Points are the template's message starts
(``cuda.markers.resume_points``: the second message, the last assistant and the last other message) and the prompt's
end less one token (``entry_end``: a next turn re-renders the generation prompt's tail), which also keeps the exact
prompt end with its last-row logits, so an exact repeat resumes with no prompt row at all and replies exactly as the
original request did. A kept point's ids are a compact slice (``array('i')``) of its request's compact prompt
(``PromptHash.ids``, hashed on the submitting thread: ``prepare_prompt``), never a list the garbage collector walks.
Placement (resume in place, fork into a free slot, cold), the lookup index, retention values, session pins
(``prefix_pins``: a finished request's chain is evicted last for ``--prefix-pin-ttl`` seconds) and the chain ladder
are ``prefixes``' own; this mixin supplies the owner surface it reads (``kept``, ``free``, ``prefix_index``, ``keep``,
``depth``, ``_busy``, ``_grow``, ``_drop_kept`` ...) and the memory ledger: full caches and snapshots are charged to
the engine's KV budget; a request that needs room first releases free slots' caches, then evicts the least valuable
idle chains.

Every operation is announced to all ranks (rank 0 decides); snapshot ids are rank-replicated.
"""

from __future__ import annotations

from array import array

import numpy as np

from tensorfold.cuda.memory_gate import NoRoom
from tensorfold.families.qwen4_exp.cuda import prefixes
from tensorfold.families.qwen4_exp.cuda.prefix_index import PrefixIndex, PromptHash, compact
from tensorfold.families.qwen4_exp.cuda.prefix_pins import Pins

from .ops import OP_ATTACH, OP_COPY, OP_DETACH, OP_DROP, OP_GROW, OP_RESTORE, OP_SNAP


def pins_for(engine) -> Pins:
    """The engine's session pins (``prefix_pins``): ``engine.prefix_pin`` = (ttl, slots or None, fraction)."""
    ttl, slots, fraction = engine.prefix_pin
    return Pins(ttl=ttl, slots=engine.keep_slots // 2 if slots is None else slots, fraction=fraction)


class Slot:
    """One KV slot as ``prefixes`` sees it: identity, resident window (``limit``) and the fork copy."""

    compact_indexer = None

    def __init__(self, owner, index: int) -> None:
        self.owner, self.index = owner, index
        self.capacity = 0                  # attached full-cache rows (0: detached)
        self.slot_generation = 0           # admissions so far (prefix_host.held: rows known only within one)

    @property
    def limit(self) -> int:
        """Resident window: every slot can grow to the whole context (uniform slots)."""
        return self.owner.e.target.alloc

    def begin_sequence_generation(self) -> None:
        """A new admission (every write is ordered on the one device stream: nothing to retire)."""
        self.slot_generation += 1

    def copy_prefix(self, src: Slot, n: int, mtp_len: int, **_ignored):
        self.owner.e.announce(OP_COPY, src.index, self.index, n)

    def __repr__(self) -> str:
        return f"Slot({self.index}, {self.capacity})"


class PrefixOwner:
    """Mixin for the engine's Decoder (rank 0): slots, the prefix-cache owner surface and the KV ledger."""

    def _init_prefix(self, engine, points) -> None:
        self.slots = [Slot(self, i) for i in range(engine.streams + engine.keep_slots)]
        self.free = list(reversed(self.slots))          # prefixes pops from the end
        self.kept: list = []
        self.prefix_index = PrefixIndex(halflife=engine.prefix_value_halflife)
        self.prefix_pins = pins_for(engine)
        self.keep = 4 * max(1, engine.keep_slots)        # kept points (a prompt keeps up to four)
        self.depth = engine.block - 1
        self.host_tier = None
        self.prefix_counters = dict.fromkeys(prefixes.COUNTERS, 0)
        self.points = points                             # message starts of a prompt (markers), or None
        self.held = 0                                    # ledger bytes: attached full caches + snapshots
        self.snap_bytes = engine.target.pool.snapshot_bytes() + (
            engine.head.snapshot_bytes() if engine.head is not None else 0)
        self.snap_ids: set[int] = set()
        self.next_snap = 0
        self._extent = 0
        self._counted = None                             # the prefix tier the latest placement counted

    # ------------------------------------------------------------------------------------------ owner surface
    def _busy(self) -> set[int]:
        return {id(s.st) for s in (*self.streams.values(), *self.filling) if s.st is not None}

    def _cap(self, rows: int) -> int:
        from .target import CHUNK
        return min(self.e.target.alloc, -(-rows // CHUNK) * CHUNK)

    def _bytes(self, st: Slot) -> int:
        return self.e.slot_bytes(st.capacity) if st.capacity else 0

    def _room(self, need: int, *spared) -> bool:
        """Make ``need`` more ledger bytes available: free slots' caches first, then the least valuable idle chain
        (never ``spared``). False when the live streams hold the rest."""
        budget = self.e.budget
        while self.held + need > budget:
            idle = next((st for st in self.free if st.capacity and all(st is not x for x in spared)), None)
            if idle is None:
                victim = prefixes.evict(self, *(spared + (None, None))[:2])
                if victim is None:
                    return False
                self._sweep()
                self.free.append(victim)
                idle = victim
            self._release(idle)
        return True

    def _chain_bytes(self, st: Slot) -> int:
        """Ledger bytes a kept chain holds: its slot's caches and its points' snapshots (``prefix_pins`` caps)."""
        sids = set()
        for _ids, slot, snap, _tail in self.kept:
            if slot is st:
                sids.add(snap["sid"])
                end = snap.get("prompt_end")
                if end is not None:
                    sids.add(end["state"]["sid"])
        return self._bytes(st) + len(sids) * self.snap_bytes

    def _release(self, st: Slot) -> None:
        self.held -= self._bytes(st)
        st.capacity = 0
        st.host_rows = None                              # its rows are gone
        self.e.announce(OP_DETACH, st.index)

    def _grow(self, st: Slot, rows: int, protect=None) -> bool:
        """The slot holds ``max(rows, the admitted request's extent)`` rows, its rows kept; False without room."""
        cap = self._cap(max(rows, self._extent))
        if st.capacity >= cap:
            return True
        need = self.e.slot_bytes(cap) - self._bytes(st)
        if not self._room(need, st, protect):
            return False
        if st.capacity:
            self.e.announce(OP_GROW, st.index, cap, st.capacity)
        else:
            self.e.announce(OP_ATTACH, st.index, cap)
        self.held += need
        st.capacity = cap
        return True

    def _drop_kept(self, st: Slot) -> None:
        self.kept = [k for k in self.kept if k[1] is not st]
        st.host_rows = None                              # prefix_host.held: no host rows are known to equal it
        self._sweep()

    def _quarantine(self, st: Slot) -> None:
        """A failed placement: the ranks' slot state is unknown; the decoder stops serving (``broken``)."""
        self.broken = self.broken or RuntimeError(f"a Gemma 4 prefix placement failed in slot {st.index}")

    def _retire_failed_slot(self, st: Slot) -> None:
        self._drop_kept(st)

    # ------------------------------------------------------------------------------------------ snapshots
    def _snapshot(self, st: Slot, pos: int) -> int | None:
        """Snapshot ``st``'s rings at ``pos`` (charged to the ledger), or None without room."""
        if not self._room(self.snap_bytes, st):
            return None
        sid, self.next_snap = self.next_snap, self.next_snap + 1
        self.e.announce(OP_SNAP, st.index, pos, sid)
        self.snap_ids.add(sid)
        self.held += self.snap_bytes
        return sid

    def _sweep(self) -> None:
        """Drop snapshots no kept point (or kept prompt end) refers to."""
        live = set()
        for _ids, _st, snap, _tail in self.kept:
            live.add(snap["sid"])
            end = snap.get("prompt_end")
            if end is not None:
                live.add(end["state"]["sid"])
        for sid in sorted(self.snap_ids - live):
            self.snap_ids.discard(sid)
            self.held -= self.snap_bytes
            self.e.announce(OP_DROP, sid)

    # ------------------------------------------------------------------------------------------ admission
    def prepare_prompt(self, s, values=None):
        """On the submitting thread, before the request is queued: its prompt's prefix hash (``PromptHash``) and
        message points, from ``values`` (the prompt as int64, the engine's validation copy) when given, so its
        admission lookups and kept points on the scheduler thread compute neither (each ~10 ms per 285K tokens from
        the list there, ~1 ms from the array here). Returns ``values`` (None for an image prompt: re-keyed at
        admission, as before). Reads only immutable owner state."""
        if s.vision is not None:
            return None
        if values is None:
            values = np.frombuffer(array("q", s.prompt), dtype=np.int64)
        s.prompt_hash = PromptHash(s.prompt, values)
        s.message_points = self.points(values) if self.points is not None else []
        return values

    def place(self, s, capacity: int, reuse: bool, publish: bool = True) -> None:
        """Choose ``s``'s slot (reuse a kept point, or cold) with ``capacity`` full-cache rows; NoRoom when the
        live streams hold the memory. Sets ``s.st``, ``s.slot``, ``s.cached``, ``s.pos`` and ``s.head`` (an exact
        repeat's stored last-row logits). ``publish`` False (a gated continuation of one request, ``Stream.publish``)
        still resumes a kept point when ``reuse``, but keeps none of its own (no split points, no prompt end)."""
        hashed = getattr(s, "prompt_hash", None)
        if reuse and hashed is not None:
            self.prefix_index.offer(hashed, s.prompt)
        if reuse and publish:            # the compact ids its kept points are cut from (``_point_ids``)
            s.prompt_ids = (hashed.ids if hashed is not None and hashed.tokens is s.prompt and hashed.ids is not None
                            else compact(s.prompt))
        self._extent = capacity
        before = dict(self.prefix_counters)
        try:
            try:
                st, resume, cached = prefixes.slot_for(self, s.prompt, reuse)
            except RuntimeError as error:
                raise NoRoom(f"a {len(s.prompt)}-token prompt waits for a free slot") from error
            finally:
                self._sweep()
            self._counted = next((t for t in ("resume", "fork", "host")
                                  if self.prefix_counters[t + "_hits"] != before[t + "_hits"]), None)
            if resume is None:
                cached = 0
                if st.capacity != capacity:
                    need = self.e.slot_bytes(capacity) - self._bytes(st)
                    if need > 0 and not self._room(need, st):
                        self.free.append(st)
                        raise NoRoom(f"a {len(s.prompt)}-token prompt waits for KV memory until a live stream finishes")
                    self.held += need
                    st.capacity = capacity
                self.e.announce(OP_ATTACH, st.index, capacity)
                s.head = None
            else:
                if not self._grow(st, capacity):
                    if all(k[1] is not st for k in self.kept):
                        self.free.append(st)
                    raise NoRoom(f"a {len(s.prompt)}-token prompt waits for KV memory until a live stream finishes")
                sid, s.head = resume["state"]["sid"], resume.get("head")
                cached, sid = self._resume_at(s, st, resume, cached, sid)
                if self.host_tier is not None:               # this request writes its rows from ``cached``
                    self.host_tier.hold(st, self.host_tier.held(st), cached)
                if sid is None:
                    self.e.announce(OP_ATTACH, st.index, st.capacity)          # same capacity: empty rings only
                else:
                    # c: the snapshot is one of ``st``'s own kept points (a resume in place of the same chain), so state
                    # tied to the slot's positions below it (DeepSeek's draft ring) stays valid
                    same = any(k[1] is st and (k[2].get("sid") == sid
                                               or ((k[2].get("prompt_end") or {}).get("state") or {}).get("sid") == sid)
                               for k in self.kept)
                    self.e.announce(OP_RESTORE, st.index, sid, int(same))
            s.st, s.slot, s.cached, s.pos = st, st.index, cached, cached
            s.stops = self._stops(s) if reuse else []
            s.keep_end = reuse
            if not publish:
                s.stops, s.keep_end = [], False
        except NoRoom:
            # A held request is placed again later: only the placement that admits it counts (lookup, hit, tokens).
            self.prefix_counters.update(before)
            raise
        s.prompt_hash = None             # placed: the index holds it while it serves; a held retry kept it

    def _resume_at(self, s, st, resume, cached: int, sid):
        """Where a placed request resumes (its cached count and the snapshot to restore): an exact-end point
        extended resumes at the aligned boundary below it (exact chunk arithmetic)."""
        if s.head is None and cached % self.e.prompt_rows:
            aligned, sid = self._aligned(s.prompt, cached)
            self._recount(cached - aligned, cold=aligned == 0)
            cached = aligned
        return cached, sid

    def _recount(self, tokens: int, cold: bool = False) -> None:
        """Take back reused tokens a placement counted but the request recomputes (its latest counted tier); ``cold``:
        it recomputes them all (no aligned point below), so the placement was no hit either."""
        tier = self._counted
        if tier is not None:
            self.prefix_counters[tier + "_tokens"] -= tokens
            if cold:
                self.prefix_counters[tier + "_hits"] -= 1
                self._counted = None

    def _stops(self, s) -> list[int]:
        """Chunk boundaries (multiples of the engine's prompt_rows) this prompt keeps states at: the boundary at or before each
        message start and before its end. Prefill chunks are aligned to these boundaries, so a request resuming at
        one computes exactly the chunks a cold prefill of its prompt would: its replies equal the cold ones."""
        rows = self.e.prompt_rows
        found = getattr(s, "message_points", None)       # prepare_prompt's
        if found is None:
            found = self.points(s.prompt) if self.points is not None else []
        bounds = {p // rows * rows for p in (*found, prefixes.entry_end(s.prompt))}
        return sorted(b for b in bounds if s.cached < b < len(s.prompt))

    def keep_before(self, s, start: int) -> None:
        """Before the prompt chunk at ``start``: keep the state there when it is one of the stream's stops."""
        while s.stops and s.stops[0] < start:
            s.stops.pop(0)
        if not s.stops or s.stops[0] != start:
            return
        s.stops.pop(0)
        sid = self._snapshot(s.st, start)
        if sid is not None:
            ids = self._point_ids(s, start)
            self.prefix_index.share(ids, s.prompt)
            prefixes.remember(self, ids, s.st, {"sid": sid, "pos": start, "mtp_len": start}, None)
            self._sweep()

    def _point_ids(self, s, n: int):
        """The token ids of a point kept at ``n`` of ``s``'s prompt: a slice of its compact ids (``place``; never
        mutated: kept, spilled and keyed by identity, and no list for the garbage collector to walk)."""
        return s.prompt_ids[:n]

    def keep_end(self, s, logits) -> None:
        """After the prompt's last chunk: keep its exact end (state and last-row logits) for exact repeats, as the
        point one token before it (``prefixes``' prompt-end convention). A request that merely extends this point
        resumes at the aligned boundary below it instead (``place``)."""
        n = len(s.prompt)
        if n < 2:
            return
        sid = self._snapshot(s.st, n)
        if sid is None:
            return
        snap = {"sid": sid, "pos": n - 1, "mtp_len": n - 1, "exact": True,
                "prompt_end": {"token": s.prompt[-1], "state": {"sid": sid, "pos": n, "mtp_len": n},
                               "tail": None, "head": logits.clone(), "last": None}}
        ids = self._point_ids(s, n - 1)
        self.prefix_index.share(ids, s.prompt)
        prefixes.remember(self, ids, s.st, snap, None)
        self._sweep()

    def _aligned(self, prompt, cached: int):
        """The longest kept chunk-boundary point at or below ``cached`` that prefixes ``prompt`` (its length and
        snapshot id), or (0, None)."""
        rows = self.e.prompt_rows
        found = self.prefix_index.longest(prompt, [(k[0], k) for k in self.kept],
                                          lambda k: len(k[0]) % rows == 0 and not k[2].get("exact"),
                                          limit=cached, minimum=1)
        return (0, None) if found is None else (len(found[0]), found[1][2]["sid"])

    def retire_slot(self, s) -> None:
        """A finished stream's slot: idle kept when it holds points, else free (its caches released)."""
        st, s.st = s.st, None
        if st is None:
            return
        if any(k[1] is st for k in self.kept):
            if getattr(s, "error", None) is None:     # its next turn resumes here: evicted last for a while
                self.prefix_pins.pin(self, st, getattr(s, "session", None))
            return
        if all(x is not st for x in self.free):
            self.free.append(st)
        self._release(st)

    def prefix_usage(self) -> dict:
        return prefixes.usage(self, self.kept, snapshots=len(self.snap_ids))
