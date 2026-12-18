"""Host-RAM tier for Gemma 4 SM70 prefix reuse (on by default, ``--prefix-host-bytes`` sizes it, 0 disables): spill
kept points instead of dropping them, restore them into a free slot on a later hit.

``prefixes`` (qwen4_exp) calls ``spill`` with the points of one slot chain it is about to drop (evicted, past
``keep``, or rewritten by a resume in place) while that slot's rows are still intact, and ``best``/``restore`` when
a host point saves more than ``MIN_GAIN`` tokens beyond the best VRAM point. An entry holds every point's ring
snapshot and references the slot's full-cache rows below its longest point (target and drafter) as a chain of row
extents: a spill copies only the rows past those the slab already holds for the slot's current history (an earlier
spill of the chain, or the entry it was restored from), so a conversation's turns hold each row once. A spill takes
one run of fixed blocks of each rank's pinned slab (allocated at startup, so the HTTP host pool is sized without it)
for its new extent and its entry; an extent is freed with the last entry or extent that references it. Copies are
ordered on the device stream (no host synchronization): a later write to the slot or the slab region follows them.
Restored rows and snapshots are byte copies, so a restored point resumes exactly as the VRAM-resident point would.

A restore also keeps the entry's shorter points along the restored one (a conversation's system block and earlier
message starts), so they travel with the chain to its next spill; the entry, left holding only older requests' exact
ends, is stale: evicted before any other entry. Otherwise entries holding no pinned point (``prefix_pins``) go
first, each group in order of value: their longest point's tokens x its ``prefix_index`` node host weight (the VRAM
cache's decayed reuse count x a host recency factor with the longer ``HOST_HALFLIFE``).

Idle retention (``--prefix-host-retain SECONDS``, DeepSeek-V4.1; 0, the default, turns it off). Production
(ow-ai-01, several concurrent 100K-1M-token agent sessions): idle conversations lost their only host copy after 5-20
minutes because an entry's value is tokens x decayed recency and busier chains' spills displaced it. With retention
on, an entry is retained while it is its conversation's newest copy (no later entry of the same principal extends its
longest point: ``superseded``), whole (``_partial`` false), not stale, at least ``retain_tokens`` long
(``--prefix-host-retain-tokens``, default 25000), and touched (spilled or restored) within the window. Victims come
from unretained, unpinned entries first by value; then retained unpinned entries, least recently touched first
(``retain_evictions``); then pinned ones (a pin override). Only a spill that would itself be retained (DeepSeek's
``_place``) may displace a retained entry; a shorter one is skipped instead. Rank 0's clock (the owner's
``prefix_index.clock``) decides, like pins; nothing is announced.

Rank 0 owns the entry table and decides; every rank executes the same copies (``OP_HSPILL``/``OP_HRESTORE``) and
derives identical slab offsets from identical tensor shapes. Nothing is persisted.

Stale rows: a spill whose longest point disagrees with the host chain its slot's rows are recorded to equal (``held``)
means a kept point or that record is stale: a point left on a slot another request then reused (e649695a's
``Decoder.retain_finished`` freed a slot whose reply end it kept next; fixed upstream in fee961ee). Nothing tells
which one is stale, so the spill is dropped (``stale_spills``) and the slot spills nothing more until its next
admission (``_stale``): no rows are ever stored under tokens they do not hold, and the cohort keeps serving (this
check used to fail it: production 2026-12-13, "a slot's history changed within one admission generation").
"""

from __future__ import annotations

from tensorfold.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES

from .ops import OP_HRESTORE, OP_HSPILL

MAX_CHAIN = 4                # row extents a restore reads at most (``_base`` merges longer chains)
ALIGN = 256                  # byte alignment of an exact end's logits inside its entry
RETAIN = 0.0                 # seconds: default --prefix-host-retain (0: off)
RETAIN_TOKENS = 25000        # default --prefix-host-retain-tokens: shorter conversations re-prefill in seconds


def checked_retain(seconds, tokens=None) -> tuple[float, int]:
    """(``--prefix-host-retain`` seconds, ``--prefix-host-retain-tokens``), defaults filled; 0 seconds: off."""
    seconds = RETAIN if seconds is None else seconds
    tokens = RETAIN_TOKENS if tokens is None else tokens
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 <= seconds < float("inf"):
        raise ValueError("--prefix-host-retain must be a nonnegative finite number of seconds (0: off)")
    if type(tokens) is not int or tokens < 1:
        raise ValueError("--prefix-host-retain-tokens must be a positive integer")
    return float(seconds), tokens


def _to_slab(slab, offset, tensor):
    """``tensor``'s bytes into the pinned slab at ``offset``, ordered on the device stream (no synchronization); a
    restore reads them back on the same stream after the copy, and a later spill reusing these blocks writes after
    that read. Returns the slab view."""
    size = tensor.numel() * tensor.element_size()
    return slab[offset:offset + size].view(tensor.dtype).view(tensor.shape).copy_(tensor, non_blocking=True)


class HostTier:
    def __init__(self, owner, capacity_bytes: int) -> None:
        if capacity_bytes < BLOCK_BYTES:
            raise ValueError("the host prefix tier needs at least one 2 MiB block per rank")
        self.owner = owner
        self.blocks = capacity_bytes // BLOCK_BYTES
        self.taken = bytearray(self.blocks)          # 1: block holds an entry's snapshots or a row extent
        self.entries: list[dict] = []
        self.restoring = None                        # the entry a restore is preparing (``_evictable``)
        self.extents = 0                             # live row extents
        self.next_id = 0                             # entry and extent ids share one space (the ranks' layouts)
        self._gone: list[int] = []                   # freed ids the ranks drop with the next spill
        self.counters = dict.fromkeys(("spills", "spill_skipped", "spill_bytes", "shared_bytes", "restores",
                                       "restore_bytes", "evictions", "stale_spills"), 0)
        self.retain, self.retain_tokens = 0.0, RETAIN_TOKENS   # idle retention (the module docstring); 0 s: off
        self.retain_evictions = 0                    # evictions that had to take a retained entry
        self.retain_skipped = 0                      # spills too short to displace a retained entry, skipped
        self._retained_now: set[int] = set()         # ids of the entries ``_order`` found retained

    @property
    def capacity_bytes(self) -> int:
        """Per rank (``blocks``; DeepSeek-V4.1 lowers it after a refused pin)."""
        return self.blocks * BLOCK_BYTES

    # ------------------------------------------------------------------------------------------ allocation
    def _run(self, k: int) -> int | None:
        """The first block of the lowest run of ``k`` free blocks, or None."""
        start = self.taken.find(bytes(k))
        return None if start < 0 else start

    def _drop(self, entry) -> None:
        self.taken[entry["start"]:entry["start"] + entry["blocks"]] = bytes(entry["blocks"])
        self.entries = [x for x in self.entries if x is not entry]
        self._gone.append(entry["hid"])
        self._release(entry["extent"])

    def _release(self, extent) -> None:
        """Drop one reference to ``extent``: unreferenced, it frees its blocks and its own reference to its parent."""
        while extent is not None:
            extent["refs"] -= 1
            if extent["refs"]:
                return
            extent["alive"] = False
            self.taken[extent["start"]:extent["start"] + extent["blocks"]] = bytes(extent["blocks"])
            self._gone.append(extent["xid"])
            self.extents -= 1
            extent = extent["parent"]

    def _evictable(self, entries) -> list:
        """``entries`` but the one a restore is preparing (``prefixes._restore_host`` sets ``restoring``: the room
        it makes may spill, and that spill must not evict the entry being restored)."""
        return [x for x in entries if x is not self.restoring]

    def _place(self, k: int) -> int | None:
        start = self._run(k)
        if start is None:
            start = self._evict(k, self._order(self._evictable(self.entries)))
        return start

    def _evict(self, k: int, order) -> int | None:
        """Evict ``order``'s (entry, pinned, value) in turn until a run of ``k`` blocks is free: its start, or None
        (every one evicted). Each pinned victim counts a pin override."""
        for entry, pinned, _value in order:
            self._drop(entry)
            self.counters["evictions"] += 1
            if id(entry) in self._retained_now:
                self.retain_evictions += 1
            if pinned:
                self.owner.prefix_pins.overrides += 1
            start = self._run(k)
            if start is not None:
                return start
        return None

    def _order(self, entries) -> list:
        """``entries`` as (entry, pinned, ``_value``) in eviction order: those holding no pinned point
        (``prefix_pins``), then the pinned ones (each a pin override), each group by value, lowest first, ties in
        table order: each victim is the least valuable unpinned entry left, else the least valuable one. Values and
        pins are read once, not per victim: evicting an entry changes no other entry's value or pins (a pin can only
        expire meanwhile, or leave the host cap as entries go), so one ordering serves a spill's every eviction."""
        free = self._unpinned(entries)
        unpinned = {id(x) for x in free}
        if self.retain > 0:              # retained conversations after every other unpinned entry, idlest first
            now = self._now()
            kept = [x for x in free if self._retained(x, now)]
            self._retained_now = {id(x) for x in kept}
            loose = [x for x in free if id(x) not in self._retained_now]
            order = sorted(((x, False, self._value(x)) for x in loose), key=lambda item: item[2])
            order += [(x, False, self._value(x)) for x in sorted(kept, key=lambda x: x["touched"])]
        else:
            self._retained_now = set()
            order = sorted(((x, False, self._value(x)) for x in free), key=lambda item: item[2])
        return order + sorted(((x, True, self._value(x)) for x in entries if id(x) not in unpinned),
                              key=lambda item: item[2])

    def _value(self, entry) -> float:
        """Eviction order (lowest first): 0 for a stale entry (``restore``), else its longest point's tokens x its
        node's host weight in the owner's ``prefix_index`` (``weight(ids, host=True)``)."""
        if entry["stale"]:
            return 0.0
        ids = max((point[0] for point in entry["points"]), key=len)
        return len(ids) * self.owner.prefix_index.weight(ids, host=True)

    # ------------------------------------------------------------------------------------------ idle retention
    def _partial(self, entry) -> bool:
        """Whether VRAM still holds ``entry``'s chain end (DeepSeek's tier tracks it; here: never)."""
        return False

    def _now(self) -> float:
        return self.owner.prefix_index.clock()

    def _retained(self, entry, now) -> bool:
        """Whether idle retention protects ``entry`` (the module docstring)."""
        touched = entry.get("touched")
        return (self.retain > 0 and touched is not None and now - touched < self.retain
                and not entry["stale"] and not entry.get("superseded")
                and entry.get("rows", 0) >= self.retain_tokens and not self._partial(entry))

    def _supersede(self, entry) -> None:
        """Mark the entries ``entry``'s longest point extends (same principal) superseded: a conversation's older
        copies are never retained (their rows stay shared through the newest copy's extents). A cheap three-token
        filter before the full compare (array slices: a 1M-token chain compares in a few milliseconds)."""
        if not entry["points"]:
            return
        top = max((ids for ids, _meta in entry["points"]), key=len)
        n = len(top)
        for x in self.entries:
            if x is entry or x.get("superseded") or x["principal"] != entry["principal"] or not x["points"]:
                continue
            other = max((ids for ids, _meta in x["points"]), key=len)
            m = len(other)
            if m > n or not m:
                continue
            if other[0] != top[0] or other[m - 1] != top[m - 1] or other[m // 2] != top[m // 2]:
                continue
            if top[:m] == other:
                x["superseded"] = True

    def _unpinned(self, entries) -> list:
        """``entries`` holding no pinned point (``prefix_pins``; stale entries hold none)."""
        pins = getattr(self.owner, "prefix_pins", None)
        pinned = set() if pins is None else pins.keys(self.owner)
        if not pinned:
            return list(entries)
        key = self.owner.prefix_index.key
        return [x for x in entries
                if x["stale"] or not any(key(point[0]) in pinned for point in x["points"])]

    def bytes_holding(self, keys) -> int:
        """Bytes per rank of the entries holding a point keyed in ``keys`` (``prefix_pins``' host cap): their
        snapshot blocks and the row extents they reference (each shared extent counted once)."""
        if not keys:
            return 0
        key = self.owner.prefix_index.key
        blocks, seen = 0, set()
        for entry in self.entries:
            if entry["stale"] or not any(key(point[0]) in keys for point in entry["points"]):
                continue
            blocks += entry["blocks"]
            extent = entry["extent"]
            while extent is not None and id(extent) not in seen:
                seen.add(id(extent))
                blocks += extent["blocks"]
                extent = extent["parent"]
        return blocks * BLOCK_BYTES

    def _rows_bytes(self, first: int, rows: int) -> int:
        """Slab bytes of a row extent holding rows [first, rows) (per-row caches: every row the same size)."""
        return (rows - first) * self.owner.e.token_bytes

    # ------------------------------------------------------------------------------------------ shared rows
    # As Flash Next's tier (qwen4_exp prefix_host): a spill stores the slot's rows past those the slab already holds
    # for its current history as a row extent (rows [first, end) after its parent chain's), and ``st.host_rows``
    # records which chain the slot's rows equal below which row, for one admission generation of the slot.
    def held(self, st):
        """(extent, rows, rows): the host chain ``st``'s rows equal below that row in its current admission
        generation, or None."""
        stamp = getattr(st, "host_rows", None)
        if stamp is None:
            return None
        tier, extent, rows, generation = stamp
        if (tier is not self or generation != st.slot_generation or not extent["alive"]
                or getattr(st, "host_untrusted", None) == generation):
            return None
        return extent, rows, rows

    def hold(self, st, held, rows=None, _mtp_rows=None) -> None:
        """Record that ``st``'s rows equal ``held``'s (cut to ``rows``: where the slot's next request writes) for its
        current generation; None clears it."""
        if held is None:
            st.host_rows = None
            return
        extent, have, _ = held
        rows = have if rows is None else min(rows, have)
        while extent is not None and extent["first"] >= rows:
            extent = extent["parent"]                   # it holds nothing below the rows that stay
        st.host_rows = None if extent is None else (self, extent, rows, st.slot_generation)

    def _stale(self, st, ids) -> bool:
        """Whether a spill of ``st``'s point ``ids`` is dropped as stale (the module docstring): the slot is untrusted
        in this admission generation, or ``ids`` disagree with the host chain ``held`` records its rows equal. The
        latter makes the slot untrusted until its next admission (``begin_sequence_generation``) and forgets that
        record. Counted in ``stale_spills``."""
        generation = st.slot_generation
        if getattr(st, "host_untrusted", None) != generation:
            held = self.held(st)
            if held is None:
                return False
            extent, have, _ = held
            common = min(len(extent["ids"]), len(ids), have)
            if extent["ids"][:common] == ids[:common]:
                return False
            st.host_untrusted, st.host_rows = generation, None
        self.counters["stale_spills"] += 1
        return True

    def _base(self, st, ids, rows):
        """What a spill of ``st``'s rows below ``rows`` builds on: (extent or None, first row it copies), or
        (extent, None) when that extent's chain already holds them. An extent mostly past what this spill can use
        is not built on (its needed part is copied again), so shared rows never pin more unusable rows than they
        save. ``ids`` agree with the chain (``_stale`` dropped any spill that does not)."""
        held = self.held(st)
        if held is None:
            return None, 0
        extent, have, _ = held
        if rows <= have:
            while extent["parent"] is not None and extent["first"] >= rows:
                extent = extent["parent"]
            if extent["end"] - rows <= rows - extent["first"]:
                return extent, None
            base, first = extent["parent"], extent["first"]
        elif extent["end"] - have > have - extent["first"]:
            base, first = extent["parent"], min(extent["first"], have)
        else:
            base, first = extent, have
        if base is None:
            return None, 0
        # A restore copies once per extent of its chain: this extent takes in every base extent no larger than what
        # it copies (and its base past MAX_CHAIN): logarithmic chains, logarithmic copies again.
        while base["parent"] is not None and (base["depth"] >= MAX_CHAIN or first - base["first"] <= rows - first):
            first = min(first, base["first"])
            base = base["parent"]
        return base, first

    @staticmethod
    def _chain_blocks(extent) -> int:
        blocks = 0
        while extent is not None:
            blocks += extent["blocks"]
            extent = extent["parent"]
        return blocks

    def _servable(self, point) -> bool:
        """Whether a kept point serves a later request from host RAM: an exact end, or an aligned chunk boundary."""
        return bool(point[2].get("exact")) or len(point[0]) % self.owner.e.prompt_rows == 0

    # ------------------------------------------------------------------------------------------ prefixes surface
    def spill(self, points, principal) -> None:
        o = self.owner
        # A host point serves exact repeats (an exact end) or extensions from an aligned chunk boundary (``best``,
        # ``PrefixOwner.place``'s exact chunk arithmetic). A former exact end whose end a resume rewrote (``prefixes``
        # drops both) is neither unless aligned: its rows would be copied for nothing.
        points = [k for k in points if self._servable(k)]
        if not points:
            return
        st = points[0][1]
        if not st.capacity:
            return
        sids, metas, rows, heads = [], [], 0, []
        for ids, _st, snap, _tail in points:
            end = snap.get("prompt_end")
            rows = max(rows, len(ids), end["state"]["pos"] if end is not None else 0)
            if snap["sid"] not in sids:
                sids.append(snap["sid"])
            metas.append((ids, {"pos": snap["pos"], "snap": sids.index(snap["sid"]), "exact": bool(snap.get("exact")),
                                      "prompt_end": None if end is None else
                                      {"token": end["token"], "pos": end["state"]["pos"], "head": None}}))
            if end is not None:
                heads.append((metas[-1][1]["prompt_end"], end["head"]))
        rows = min(rows, st.capacity)
        ids = max((meta[0] for meta in metas), key=len)
        if self._stale(st, ids):
            return
        base, first = self._base(st, ids, rows)
        # One run of blocks: the new extent's rows (every rank) from its first block, then the snapshots (every
        # rank) and rank 0's exact-end logits after them (the tier's capacity bounds them too).
        x_bytes = 0 if first is None else self._rows_bytes(first, rows)
        xk = -(-x_bytes // BLOCK_BYTES)
        need = -(-(len(sids) * o.snap_bytes) // ALIGN) * ALIGN
        at = []
        for _meta, head in heads:
            at.append(need)
            need += -(-(head.numel() * head.element_size()) // ALIGN) * ALIGN
        k = -(-need // BLOCK_BYTES)
        if base is not None:
            base["refs"] += 1                        # the new extent's (or entry's) reference: no eviction frees it
        start = None
        if xk + k <= self.blocks - self._chain_blocks(base):
            start = self._place(xk + k)
        if start is None and base is not None:
            self._release(base)                      # no room beside it: copy every row
            base, first = None, 0
            x_bytes = self._rows_bytes(0, rows)
            xk = -(-x_bytes // BLOCK_BYTES)
            if xk + k <= self.blocks:
                start = self._place(xk + k)
        if start is None:
            self.counters["spill_skipped"] += 1
            return
        extent = base
        xid = -1
        if first is not None:
            xid, self.next_id = self.next_id, self.next_id + 1
            extent = {"xid": xid, "parent": base, "first": first, "end": rows, "start": start, "blocks": xk,
                      "depth": 1 if base is None else base["depth"] + 1, "refs": 1, "alive": True, "ids": ids}
            self.extents += 1
        hid, self.next_id = self.next_id, self.next_id + 1
        gone, self._gone = self._gone, []
        o.e.announce(OP_HSPILL, hid, st.index, rows, start + xk,
                     [len(sids), *sids, xid, 0 if first is None else first, start, *gone])
        for (meta, head), offset in zip(heads, at):
            meta["head"] = _to_slab(o.e.host_slab, (start + xk) * BLOCK_BYTES + offset, head)
        self.taken[start:start + xk + k] = b"\x01" * (xk + k)
        if first is not None:
            st.host_rows = (self, extent, rows, st.slot_generation)
        self.entries.append({"hid": hid, "points": metas, "rows": rows, "start": start + xk, "blocks": k,
                             "extent": extent, "stale": False,
                             "principal": principal, "touched": self._now(), "superseded": False})
        if self.retain > 0:
            self._supersede(self.entries[-1])
        self.counters["spills"] += 1
        self.counters["spill_bytes"] += x_bytes + need
        self.counters["shared_bytes"] += self._rows_bytes(0, rows) - x_bytes

    def _points(self, principal):
        """Every (ids, (entry, index)) of ``principal``'s entries, in entry then point order (``best``'s ties)."""
        return [(ids, (entry, index)) for entry in self.entries if entry["principal"] == principal
                for index, (ids, _meta) in enumerate(entry["points"])]

    def best(self, prompt, principal, index):
        """The (entry, point index) with the longest point the prompt extends (``index``: the owner's
        ``prefix_index``), an exact end only for an exact repeat (aligned points serve the rest), or None."""

        def accept(found):
            ids, meta = found[0]["points"][found[1]]
            return not meta["exact"] or len(prompt) == len(ids) + 1 and prompt[-1] == meta["prompt_end"]["token"]

        found = index.longest(prompt, self._points(principal), accept, minimum=1)
        return None if found is None else found[1]

    def restorable(self, entry, st) -> bool:
        """Every slot can hold any entry (uniform slots). A pure check: ``prefixes`` calls it while scanning the
        free list and the kept chains, so it must not evict or release anything."""
        return True

    def _shorter(self, entry, index) -> list[int]:
        """The entry's other points the restored point extends (their rows are below it): kept again with it."""
        ids = entry["points"][index][0]
        return [j for j, (other, _meta) in enumerate(entry["points"])
                if j != index and len(other) < len(ids)]         # one chain's points: prefixes of its longest

    def prepare(self, entry, index, st) -> bool:
        """After ``st`` grew: room for the snapshots ``restore`` charges, the restored point's and those of the
        entry's shorter points along it (a conversation's system block and earlier messages stay resumable and
        travel with the chain to its next spill), else the restored point's alone (False: none; the caller then
        also re-checks that ``entry`` survived any spill this made)."""
        o = self.owner
        points = [index] + self._shorter(entry, index)
        snaps = {entry["points"][j][1]["snap"] for j in points}
        if len(snaps) > 1 and o._room(len(snaps) * o.snap_bytes, st):
            self._plan = (entry["hid"], index, points)
            return True
        self._plan = (entry["hid"], index, [index])
        return o._room(o.snap_bytes, st)

    def restore(self, entry, index, st):
        """The entry's rows (each extent of its chain below the next one's first row) and the planned points'
        snapshots into ``st`` (one ``OP_HRESTORE``). The shorter points are kept on the chain here; the restored
        point is returned for ``prefixes`` to keep. What the chain now keeps is spilled again with it (its rows
        shared with this entry's), so an entry left holding only older exact ends (exact repeats of superseded
        requests) drops to the lowest value: other entries' points outlive it."""
        from tensorfold.families.qwen4_exp.cuda.prefixes import remember
        o = self.owner
        plan = getattr(self, "_plan", None)
        points = plan[2] if plan is not None and plan[:2] == (entry["hid"], index) else [index]
        self._plan = None
        sids, pairs = {}, []
        for j in points:
            k = entry["points"][j][1]["snap"]
            if k not in sids:
                sids[k], o.next_snap = o.next_snap, o.next_snap + 1
                pairs += [k, sids[k]]
        copies, upto, extent = [], entry["rows"], entry["extent"]
        while extent is not None:
            if extent["first"] < upto:
                copies += [extent["xid"], extent["first"], min(extent["end"], upto)]
            upto = min(upto, extent["first"])
            extent = extent["parent"]
        o.e.announce(OP_HRESTORE, entry["hid"], st.index, len(copies) // 3, len(sids), pairs + copies)
        if entry["extent"] is not None:
            st.host_rows = (self, entry["extent"], entry["rows"], st.slot_generation)
        for sid in sids.values():
            o.snap_ids.add(sid)
        o.held += len(sids) * o.snap_bytes
        for j in points[1:]:
            ids, meta = entry["points"][j]
            remember(o, ids, st, self._snap(meta, sids[meta["snap"]]), None)
        rest = [m for j, (_ids, m) in enumerate(entry["points"]) if j not in points]
        if len(points) > 1 and all(m["exact"] for m in rest):
            # Everything else this entry holds serves only exact repeats of its older requests: evicted first.
            entry["stale"] = True
        else:
            entry["stale"] = False
        entry["touched"] = self._now()               # a restored conversation is active again (idle retention)
        ids, meta = entry["points"][index]
        self.counters["restores"] += 1
        self.counters["restore_bytes"] += self._rows_bytes(0, entry["rows"]) + len(sids) * o.snap_bytes
        return ids, self._snap(meta, sids[meta["snap"]]), None

    @staticmethod
    def _snap(meta, sid) -> dict:
        snap = {"sid": sid, "pos": meta["pos"], "mtp_len": meta["pos"], **({"exact": True} if meta["exact"] else {})}
        end = meta["prompt_end"]
        if end is not None:
            snap["prompt_end"] = {"token": end["token"], "state": {"sid": sid, "pos": end["pos"], "mtp_len": end["pos"]},
                                  "tail": None, "head": end["head"].to("cuda", non_blocking=True), "last": None}
        return snap

    def record(self) -> dict:
        """The /stats ``prefix_cache.host`` record (keys as Flash Next's tier, read by server.metrics)."""
        out = {"capacity_bytes_per_rank": self.capacity_bytes, "used_bytes_per_rank": sum(self.taken) * BLOCK_BYTES,
               "entries": len(self.entries), "extents": self.extents,
               "points": sum(len(entry["points"]) for entry in self.entries), **dict(self.counters)}
        if self.retain > 0:
            # (read on the /stats thread: a snapshot of the entry list; extents shared by retained chains count once)
            now, seen, blocks = self._now(), set(), 0
            held = [x for x in list(self.entries) if self._retained(x, now)]
            for x in held:
                blocks += x["blocks"]
                extent = x["extent"]
                while extent is not None and id(extent) not in seen:
                    seen.add(id(extent))
                    blocks += extent["blocks"]
                    extent = extent["parent"]
            out.update(retain_seconds=self.retain, retain_tokens=self.retain_tokens, retained=len(held),
                       retained_bytes_per_rank=blocks * BLOCK_BYTES, retained_tokens=sum(x["rows"] for x in held),
                       retain_evictions=self.retain_evictions, retain_skipped=self.retain_skipped,
                       retained_oldest_idle_s=round(max((now - x["touched"] for x in held), default=0.0), 1))
        return out
