"""Host-RAM tier for Gemma 4 SM70 prefix reuse (on by default, ``--prefix-host-bytes`` sizes it, 0 disables): spill
kept points instead of dropping them, restore them into a free slot on a later hit.

``prefixes`` (qwen4_exp) calls ``spill`` with the points of one slot chain it is about to drop (evicted, past
``keep``, or rewritten by a resume in place) while that slot's rows are still intact, and ``best``/``restore`` when
a host point saves at least ``MIN_GAIN`` tokens beyond the best VRAM point (``prefixes._restore_host``; Gemma 4 makes
no exception for an exact repeat's end, DeepSeek-V4.1's subclass does: ``exact_repeat_below_min_gain``). An entry holds
every point's ring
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

Rank 0 owns the entry table and decides; every rank executes the same copies (``OP_HSPILL``/``OP_HRESTORE``) and
derives identical slab offsets from identical tensor shapes.

Persistence (``--kv-persist-dir``, ``cuda.kv_persist``): at a graceful shutdown the owner spills every kept chain and
``export`` turns this table into plain data for the image; at the next startup ``load`` adopts the restored table
over an arena already holding its blocks. DeepSeek-V4.1's tier (``deepseek_v4.cuda.prefix.HostTier``) subclasses this
one and shares both.
"""

from __future__ import annotations

import math
import time

from providerone.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES
from providerone.families.qwen4_exp.cuda.prefix_index import compact

from .ops import OP_HRESTORE, OP_HSPILL
from .prefix import state_at

MAX_CHAIN = 4                # row extents a restore reads at most (``_base`` merges longer chains)
ALIGN = 256                  # byte alignment of an exact end's logits inside its entry
HEAD_DTYPES = ("float16", "bfloat16", "float32")    # an exact end's stored logits (a restored table names one)


def check_last_use(meta) -> None:
    """Raise ValueError unless every entry of a restored table (``HostTier.export``'s form) records its
    ``last_use_ms`` as a non-negative int (wall-clock milliseconds) or not at all (images of earlier builds)."""
    try:
        if any("last_use_ms" in e and (type(e["last_use_ms"]) is not int or e["last_use_ms"] < 0)
               for e in meta["entries"]):
            raise ValueError
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("the persisted host prefix table is malformed") from error


def check_table(meta, runs, rows_limit: int, snaps: dict, extents: set) -> None:
    """Raise ValueError unless ``meta`` (a restored image's rank-0 table, ``HostTier.export``'s form with compact ids)
    is one ``HostTier.load`` adopts as written: ids and references consistent (extent parents listed before their
    children, every entry's extent listed, every extent referenced), every entry and extent inside one of the image's
    ``runs`` ([[first block, blocks]]) and in this rank's tables (``snaps``: entry id -> snapshots, ``extents``: extent
    ids), at most ``rows_limit`` rows, point snapshot indices inside the entry, and exact ends' logits of a known dtype
    inside their entry's blocks. Run before the restore's last vote, so a malformed image is discarded on every rank
    instead of failing the startup after it."""
    def ints(*values):
        return all(type(v) is int and v >= 0 for v in values)

    def inside(start, blocks):
        return blocks == 0 or any(first <= start and start + blocks <= first + n for first, n in runs)

    try:
        next_id, seen, refs = meta["next_id"], set(), {}
        if not ints(next_id):
            raise ValueError
        for x in meta["extents"]:
            parent = x["parent"]
            if (not ints(x["xid"], x["first"], x["end"], x["start"], x["blocks"], x["depth"])
                    or x["xid"] in seen or x["xid"] >= next_id or x["xid"] not in extents
                    or not x["first"] <= x["end"] <= rows_limit or len(x["ids"]) > rows_limit
                    or parent is not None and parent not in seen or not inside(x["start"], x["blocks"])):
                raise ValueError
            seen.add(x["xid"])
            refs[x["xid"]] = 0
            if parent is not None:
                refs[parent] += 1
        hids = set()
        for e in meta["entries"]:
            hid, extent = e["hid"], e["extent"]
            if (not ints(hid, e["rows"], e["start"], e["blocks"]) or hid in hids or hid in seen or hid >= next_id
                    or hid not in snaps or e["rows"] > rows_limit or not inside(e["start"], e["blocks"])
                    or extent is not None and extent not in seen or type(e["value"]) not in (int, float)):
                raise ValueError
            hids.add(hid)
            if extent is not None:
                refs[extent] += 1
            for ids, m in e["points"]:
                end = m["prompt_end"]
                if (len(ids) > e["rows"] or not ints(m["pos"], m["snap"]) or m["snap"] >= snaps[hid]
                        or type(m["exact"]) is not bool):
                    raise ValueError
                if end is not None:
                    offset, name, shape = end["head"]
                    if not ints(end["token"], end["pos"], offset, *shape) or name not in HEAD_DTYPES:
                        raise ValueError
                    size = {"float16": 2, "bfloat16": 2, "float32": 4}[name]
                    for n in shape:
                        size *= n
                    if not e["start"] * BLOCK_BYTES <= offset <= offset + size <= (
                            e["start"] + e["blocks"]) * BLOCK_BYTES:
                        raise ValueError
        if any(not n for n in refs.values()):
            raise ValueError
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("the persisted host prefix table is malformed") from error
    check_last_use(meta)


def _to_slab(slab, offset, tensor):
    """``tensor``'s bytes into the pinned slab at ``offset``, ordered on the device stream (no synchronization); a
    restore reads them back on the same stream after the copy, and a later spill reusing these blocks writes after
    that read. Returns the slab view."""
    size = tensor.numel() * tensor.element_size()
    return slab[offset:offset + size].view(tensor.dtype).view(tensor.shape).copy_(tensor, non_blocking=True)


class HostTier:
    # Whether ``prefixes._restore_host`` restores an exact repeat's end only this tier holds when it saves fewer than
    # ``MIN_GAIN`` tokens over the best VRAM point. Not on Gemma 4: an entry's restore copies its whole chain's
    # full-cache rows (about 402 MiB/rank for a 29.5K-token conversation) where the VRAM point recomputes a few rows
    # in one round. Live 2026-12-09, TP8, that conversation's exact repeat after a restart with 8 streams decoding:
    # host exact end 0.107 s TTFT and a 69 ms decode stall, the VRAM reply-start point (4 rows) 0.061 s and 22 ms,
    # the same reply. DeepSeek-V4.1's tier sets it.
    exact_repeat_below_min_gain = False
    # How ``export`` orders entries when the image bound (``--kv-persist-max-bytes``) cannot hold them all: by value
    # (here), or most recently used first (``_last_use``; DeepSeek-V4.1's tier sets it).
    export_recent_first = False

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
                                       "restore_bytes", "evictions"), 0)

    @property
    def capacity_bytes(self) -> int:
        """Per rank (``blocks``; DeepSeek-V4.1 lowers it after a refused pin)."""
        return self.blocks * BLOCK_BYTES

    @property
    def arena(self):
        """The pinned host memory the blocks address (``cuda.host_arena.HostArena``)."""
        return self.owner.e.host_slab

    def _partial(self, entry) -> bool:
        """Whether VRAM still holds the chain end of ``entry`` (DeepSeek-V4.1 classifies spills; here every entry is
        whole): ``export`` keeps whole entries first."""
        return False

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
        order = sorted(((x, False, self._value(x)) for x in free), key=lambda item: item[2])
        return order + sorted(((x, True, self._value(x)) for x in entries if id(x) not in unpinned),
                              key=lambda item: item[2])

    def _value(self, entry) -> float:
        """Eviction order (lowest first): 0 for a stale entry (``restore``), else its longest point's tokens x its
        node's host weight in the owner's ``prefix_index`` (``weight(ids, host=True)``)."""
        if entry["stale"]:
            return 0.0
        ids = self._top(entry)
        return len(ids) * self.owner.prefix_index.weight(ids, host=True)

    @staticmethod
    def _top(entry):
        """The entry's longest point."""
        return max((ids for ids, _meta in entry["points"]), key=len)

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
        if tier is not self or generation != st.slot_generation or not extent["alive"]:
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

    def _base(self, st, ids, rows):
        """What a spill of ``st``'s rows below ``rows`` builds on: (extent or None, first row it copies), or
        (extent, None) when that extent's chain already holds them. An extent mostly past what this spill can use
        is not built on (its needed part is copied again), so shared rows never pin more unusable rows than they
        save."""
        held = self.held(st)
        if held is None:
            return None, 0
        extent, have, _ = held
        common = min(len(extent["ids"]), len(ids), have)
        if extent["ids"][:common] != ids[:common]:
            raise RuntimeError("a slot's history changed within one admission generation: its host rows are stale")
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
        """Any point whose state is at its length (a resume needs no alignment) and an exact end with its end; an
        exact end ``prefixes`` demoted (its state one row past it) serves nothing from here."""
        snap = point[2]
        return snap.get("prompt_end") is not None if snap.get("exact") else state_at(snap) == len(point[0])

    # ------------------------------------------------------------------------------------------ prefixes surface
    def spill(self, points, principal) -> None:
        o = self.owner
        # A host point serves a prompt extending it from its state (``best``, ``PrefixOwner._resume_at``). A former
        # exact end whose end a resume rewrote (``prefixes`` drops both) serves nothing: its rows would be copied for
        # nothing.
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
                             "principal": principal})
        self.counters["spills"] += 1
        self.counters["spill_bytes"] += x_bytes + need
        self.counters["shared_bytes"] += self._rows_bytes(0, rows) - x_bytes

    def _points(self, principal, _prompt):
        """Every (ids, (entry, index)) of ``principal``'s entries, in entry then point order (``best``'s ties). A tier
        may leave out points ``_prompt`` cannot extend."""
        return [(ids, (entry, index)) for entry in self.entries if entry["principal"] == principal
                for index, (ids, _meta) in enumerate(entry["points"])]

    def best(self, prompt, principal, index):
        """The (entry, point index) with the longest point the prompt extends (``index``: the owner's
        ``prefix_index``), an exact end only when the prompt continues it (an exact repeat, or a prompt extending the
        end: ``PrefixOwner._resume_at``), or None."""

        def accept(found):
            ids, meta = found[0]["points"][found[1]]
            return not meta["exact"] or prompt[len(ids)] == meta["prompt_end"]["token"]

        found = index.longest(prompt, self._points(principal, prompt), accept, minimum=1)
        return None if found is None else found[1]

    def ends_with(self, entry, index, token) -> bool:
        """Whether ``entry``'s point ``index`` keeps its prompt's exact end and ``token`` is that prompt's last token
        (a prompt of the point's ids and ``token`` is its exact repeat)."""
        end = entry["points"][index][1]["prompt_end"]
        return end is not None and end["token"] == token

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
        from providerone.families.qwen4_exp.cuda.prefixes import remember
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
        if meta["exact"]:                    # the snapshot holds the end's state (``PrefixOwner.keep_end``)
            snap.update(at=end["pos"], next=end["token"])
        return snap

    def record(self) -> dict:
        """The /stats ``prefix_cache.host`` record (keys as Flash Next's tier, read by server.metrics)."""
        return {"capacity_bytes_per_rank": self.capacity_bytes, "used_bytes_per_rank": sum(self.taken) * BLOCK_BYTES,
                "entries": len(self.entries), "extents": self.extents,
                "points": sum(len(entry["points"]) for entry in self.entries), **dict(self.counters)}

    # ------------------------------------------------------------------------------------------ persistence
    # (cuda.kv_persist): rank 0's table as plain data, and back
    def _last_use(self, entry, *, peek: bool = False) -> float:
        """When the conversation of ``entry`` was last used (the index clock): its longest point's last use, not a
        shorter point's (a shared preamble is used by other conversations too) nor the time it was copied here (the
        shutdown spill copies every VRAM chain at once). An entry restored at startup and unused since keeps the last
        use its image recorded (``load``). -inf without a node (every kept point has one, ``prefixes.remember``, and
        ``prefixes._tidy`` keeps host points' nodes): unknown, the oldest. ``peek``: a reading on another thread
        (/stats) hashes nothing and writes no key cache (``PrefixIndex.cached_key``; an uncached key reads as -inf)."""
        last = self._use_of(self._top(entry), peek=peek)
        restored = entry.get("restored_use")
        return restored[1] if restored is not None and last <= restored[0] else last

    def _use_of(self, ids, *, peek: bool = False) -> float:
        """The index's last use of the point ``ids``, -inf without a node (``_last_use``)."""
        index = self.owner.prefix_index
        key = index.cached_key(ids) if peek else index.key(ids)
        node = None if key is None else index.nodes.get(key)
        return -math.inf if node is None else node.last

    def _export_order(self, entry) -> tuple:
        """``export``'s sort key, highest first: whole before partial; then by value, or (``export_recent_first``)
        live before stale, each most recently used first with ties by value."""
        if self.export_recent_first:
            return not self._partial(entry), not entry["stale"], self._last_use(entry), self._value(entry)
        return not self._partial(entry), self._value(entry)

    def export(self, max_bytes: int):
        """The entries (``_export_order``) whose blocks and extent chains fit ``max_bytes`` per rank, as (metadata,
        merged block runs [[first, blocks]], their entry and extent ids). Exact ends' logits are recorded as arena
        offsets (they live in the entries' blocks on rank 0); each entry's last use as wall-clock milliseconds
        (``last_use_ms``), so it survives a restart."""
        chosen, extents, used = [], {}, 0
        now, wall = self.owner.prefix_index.clock(), time.time()
        for entry in sorted(self.entries, key=self._export_order, reverse=True):
            new, extent = [], entry["extent"]
            while extent is not None and extent["xid"] not in extents:
                new.append(extent)
                extent = extent["parent"]
            cost = (entry["blocks"] + sum(x["blocks"] for x in new)) * BLOCK_BYTES
            if used + cost > max_bytes:
                continue
            used += cost
            chosen.append(entry)
            extents.update((x["xid"], x) for x in new)

        def last_use_of(entry):
            last = self._last_use(entry)        # wall clock in the image: it survives a restart (none when unknown)
            return {"last_use_ms": max(0, round(1000 * (wall - now + last)))} if math.isfinite(last) else {}

        def end_of(meta):
            end = meta["prompt_end"]
            if end is None:
                return None
            head = end["head"]
            return {"token": end["token"], "pos": end["pos"],
                    "head": [self.arena.offset_of(head), str(head.dtype).removeprefix("torch."), list(head.shape)]}

        meta = {"next_id": self.next_id,
                "extents": [{"xid": x["xid"], "parent": None if x["parent"] is None else x["parent"]["xid"],
                             "first": x["first"], "end": x["end"], "start": x["start"], "blocks": x["blocks"],
                             "depth": x["depth"], "ids": x["ids"]}
                            for x in sorted(extents.values(), key=lambda x: x["depth"])],
                "entries": [{"hid": e["hid"], "rows": e["rows"], "start": e["start"], "blocks": e["blocks"],
                             "extent": None if e["extent"] is None else e["extent"]["xid"],
                             "value": self._value(e), "principal": e["principal"], "whole": not self._partial(e),
                             **last_use_of(e),
                             "points": [[ids, {"pos": m["pos"], "snap": m["snap"], "exact": m["exact"],
                                                     "prompt_end": end_of(m)}] for ids, m in e["points"]]}
                            for e in chosen]}
        spans = sorted([(e["start"], e["blocks"]) for e in chosen]
                       + [(x["start"], x["blocks"]) for x in extents.values() if x["blocks"]])
        chunk_of = lambda block: next(i for i, (lo, n) in enumerate(self.arena.spans()) if lo <= block < lo + n)
        runs: list = []                              # merged within a chunk (an arena view never spans two)
        for first, blocks in spans:
            if runs and runs[-1][0] + runs[-1][1] == first and chunk_of(runs[-1][0]) == chunk_of(first):
                runs[-1][1] += blocks
            else:
                runs.append([first, blocks])
        return meta, runs, [e["hid"] for e in chosen] + list(extents)

    def load(self, meta) -> None:
        """Adopt a restored table (``export``'s metadata) over an arena already holding its blocks. An exact end's
        logits must be one of HEAD_DTYPES and lie inside its entry's blocks."""
        import torch

        if self.entries or self.extents or any(self.taken):
            raise RuntimeError("a restored host prefix table needs an empty tier")
        extents = {}
        index = self.owner.prefix_index
        now, wall, used = index.clock(), time.time(), []
        for x in meta["extents"]:
            parent = None if x["parent"] is None else extents[x["parent"]]
            extents[x["xid"]] = {"xid": x["xid"], "parent": parent, "first": x["first"], "end": x["end"],
                                 "start": x["start"], "blocks": x["blocks"], "depth": x["depth"], "refs": 0,
                                 "alive": True, "ids": compact(x["ids"])}
            if parent is not None:
                parent["refs"] += 1
        for e in meta["entries"]:
            points = []
            for ids, m in e["points"]:
                end = m["prompt_end"]
                if end is not None:
                    offset, name, shape = end["head"]
                    if name not in HEAD_DTYPES:
                        raise ValueError(f"a restored host prefix entry's logits have an unknown dtype {name!r}")
                    dtype = getattr(torch, name)
                    size = dtype.itemsize
                    for n in shape:
                        size *= n
                    lo, hi = e["start"] * BLOCK_BYTES, (e["start"] + e["blocks"]) * BLOCK_BYTES
                    if not lo <= offset <= offset + size <= hi:
                        raise ValueError("a restored host prefix entry's logits lie outside its blocks")
                    end = {"token": end["token"], "pos": end["pos"],
                           "head": self.arena[offset:offset + size].view(dtype).view(shape)}
                points.append((compact(ids), {"pos": m["pos"], "snap": m["snap"], "exact": m["exact"],
                                           "prompt_end": end}))
            extent = None if e["extent"] is None else extents[e["extent"]]
            if extent is not None:
                extent["refs"] += 1
            self.entries.append({"hid": e["hid"], "points": points, "rows": e["rows"], "start": e["start"],
                                 "blocks": e["blocks"], "extent": extent, "stale": not e["value"],
                                 "principal": e["principal"]})
            self.taken[e["start"]:e["start"] + e["blocks"]] = bytes([1]) * e["blocks"]
            if points:      # a restored entry's longest point starts with a fresh node (the index is not persisted)
                index.prime([ids for ids, _meta in points])     # keyed now: the first lookup hashes nothing
                longest = max((ids for ids, _meta in points), key=len)
                index.kept(longest)
                age = 0.0 if "last_use_ms" not in e else max(0.0, wall - e["last_use_ms"] / 1000)
                used.append((self.entries[-1], longest, now - age))
        for x in extents.values():
            if not x["refs"]:
                raise ValueError("a restored host prefix extent has no referrer")
            self.taken[x["start"]:x["start"] + x["blocks"]] = bytes([1]) * x["blocks"]
        self.extents = len(extents)
        self.next_id = meta["next_id"]
        # Until it is used again, an entry's last use is the one its image recorded (wall clock, clamped to now), read
        # against its node's state after every entry is kept (two restored copies of one chain share a node). Images
        # of earlier builds record none: their entries tie at the restore and order by value.
        for entry, longest, last in used:
            entry["restored_use"] = (index.node(longest).last, last)
