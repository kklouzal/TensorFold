"""DeepSeek-V4.1 prompt-prefix reuse: the Gemma 4 SM70 ``PrefixOwner`` (the Flash Next retention policy, qwen4_exp
``prefixes``) and host-RAM tier (``prefix_host``, shared row extents) over this lane's packed KV pages and slots.

What a kept point at position h must hold. A slot's per-request state after a forward that ends at h is a function
of its first h tokens only (patch 85's slot semantics; every kernel resolves its own request's rows):

  * KV rows below h in the slot's 64-token pages: per source layer (2, 8, 14 at ratio 2; 20 at ratio 1) a compressed
    latent row (288 B in the native format) and an indexer key row (68 B) at every position p with (p + 1) % ratio == 0, row p // ratio.
    They stay in the slot (resume in place) or are copied page by page into another slot (a fork, ``copy``).
    Rows at positions >= h may hold anything (a later reply, a cancelled chunk, another slot's old data in a reused
    page): a forward writes a position's rows before any read of them (insert precedes select/attend per layer,
    and reads are causal), exactly as a cold prefill into reused pages relies on.
  * The window rings (128 FP16 or RotorQuant rows per slot/layer): after a forward ending at h a ring holds positions
    h-128..h-1 at p % 128 (patch 87 writes each request's last 128 positions); copied whole.
  * The ratio-2 compressor partials (``MuC2State``: partial [2, 512] FP32 + committed position per source) and the
    Engram n-gram history (``MuEngramHashState.history`` [4] int64: three compressed ids + committed position);
    copied whole, so any h is a valid point (a continuing forward checks committed == its start: the trap words).
  * No other per-slot state: the decode/prefill indexers read only the pages (Full mode, no patch-170 reuse
    state); DeepSeek-V4.1's compress ratios are 0/1/2 (no ratio 4 / 128 groups to align to).

So the state at any forward boundary of a slot is exact, and a point may be kept wherever a forward ends, provided its
decoder layers ran the rows the point needs (``target.prompt_rows``: about 2,500 rows before it in layer 20, fewer in
each later one; a forward whose end keeps no point leaves them to the next).
Where chunks end is a cost choice: a prompt forward costs about 0.21 s plus 0.45 ms per row at TP8 (pfx2-a), so a
prompt is split only where a later request is likely to resume (``chunk_splits``, ``wanted_points``), and every
such split keeps a point: the first EARLY_POINTS message points within the first EARLY_ROWS tokens (the system prompt's end
and a shared preamble's boundaries: agent sub-sessions share tens of thousands of tokens of system prompt, tools and
instructions, and fork at the last shared message), the last TAIL_POINTS message points (a regenerated or
re-rendered turn resumes there), every eighth of the ``prompt_rows`` (8192) chunk caps in a row (``POINT_ROWS``: what a
prompt diverging inside a long message, or cancelled in one and sent again, recomputes at most; a point at every cap
makes every chunk run the decoder layers for the 2,541 rows below it) and, for a thinking prompt without tools, n - 1
(``prompts_v41.rerendered_header``: its next turn re-renders the generation header's ``<think>`` as ``</think>``, so
it shares n - 1 ids, not the exact end; without that split it resumed at the last split below, recomputing its last
message's rows: 3,927 of a 20,312-token first turn). A next turn that extends the prompt resumes at its exact end
(``keep_end``) or, when it re-renders the previous reply's tokens identically, at that reply's end (``keep_reply``: the
state after the reply's last fed token, kept when the request finishes). Chunking every message boundary instead
(bitwise cached == cold by construction, pfx2-a cachecheck 22/22 identical) cost 1.28-1.85x the one-chunk cold prefill
on multi-turn prompts, hence the bounded early and tail counts.

Cached vs cold: the splits are a function of the prompt alone and the caps continue from the previous split, so a
resume from any kept split computes exactly the chunks a cold prefill of its prompt computes from there (bitwise
equal). A next turn resumed at the previous prompt's exact end or reply end computes its rows in other chunks than its
cold prefill would: equal up to the reductions' rounding, gated by tools/quality_eval cachecheck compare (cached vs
cold NLL). An exact repeat computes no prompt row at all (its reply is the cold reply).

Retention: ``prefixes``' index node values (tokens saved x decayed reuse x recency, ``--prefix-value-halflife``;
a point two or more forks copied from, a shared preamble, is a canonical home: never a ladder's spare and worth all
its tokens; docs/components/deepseek-v41-prefix-cache.md). ``prefix_reach`` lets the host tier compare against where a VRAM point
actually resumes (an exact end a prompt does not continue reaches only the point below it).

Token ids: every kept point, host-tier point and row extent holds its ids compact (``prefix_index.compact``,
``array('i')``), cut from the request's compact prompt (``PromptHash.ids``, built on the submitting thread), never a
list: rank 0 holds hundreds of millions of them (a production host tier: ~1,100 points and ~330 extents of up to 1M
tokens), which as lists made every full garbage collection walk ~200M pointers (1.5-2.2 s stalls of every stream).

Ranks: rank 0's owner decides and announces the Gemma ``ops`` codes; every rank runs ``SlotState`` on its own
tensors in announcement order (identical shapes and page ids, so snapshot ids and slab offsets are rank-replicated).
Snapshots live in pool pages, so the KV ledger (pages) bounds them with the slots' caches.

One-copy host tier (``--prefix-host-shared``, off by default; kered59's production, PR #86): the slab is ONE arena
every rank maps (``HostArena(shared=...)``) instead of one identical copy per rank, so the same host RAM holds eight
times the rows. A spill's rows and snapshots are the same bytes on every rank (rank-replicated state), so rank 0 alone
writes them and every rank reads them; ``SlotState._settle``, one collective, comes between a spill and the next
restore, and after each restore. Its speed is unmeasured on this project's V100s
(docs/components/deepseek-v41-prefix-cache.md).
"""

from __future__ import annotations

import time
from bisect import bisect_right
from contextlib import contextmanager
from itertools import chain

import torch

from providerone.cuda import kv_persist
from providerone.cuda.host_arena import HostArena, capturing
from providerone.cuda.memory_gate import NoRoom
from providerone.families.deepseek_v4 import RETAIN, RETAIN_TOKENS
from providerone.families.gemma4.sm70 import prefix as _gemma
from providerone.families.gemma4.sm70 import prefix_host as _gemma_host
from providerone.families.gemma4.sm70.ops import (OP_COPY, OP_DROP, OP_GROW, OP_HPERSIST, OP_HRESTORE, OP_HSPILL,
                                                 OP_RESTORE, OP_SNAP)
from providerone.families.qwen4_exp.cuda import prefixes
from providerone.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES

from .kernels.kv_pack import I_ROW
from .reply_pages import REPLY_STEP, spare
from .target import BLOCK
from .tier_index import TierIndex

WIDTH = 512
LANE = "DeepSeek-V4.1 SM70: "   # log prefix (kv_persist)
OPS = (OP_SNAP, OP_RESTORE, OP_DROP, OP_COPY, OP_GROW, OP_HSPILL, OP_HRESTORE, OP_HPERSIST)


def comparable(identity):
    """A persisted KV image identity as compared with the current one (``kv_persist.Persist``). Images written before
    prefixes survived expert placement changes also carry a ``placement`` digest; the KV they hold is numerically
    equivalent under any placement (only the expert reduction order differs), so that field is ignored and such
    images restore. A format-1 image holds the same payload bytes and table (only its checksum and token id encodings
    differ, both still read: ``kv_persist.Persist.find``, ``read_rank``), so it restores too."""
    if isinstance(identity, dict):
        identity = {k: v for k, v in identity.items() if k != "placement"}
        if identity.get("format") == 1:
            identity["format"] = kv_persist.FORMAT
    return identity


def open_persist(root, identity: dict, rank: int, world: int, max_bytes: int, *,
                 shared: bool = False) -> kv_persist.Persist:
    """This lane's view of the image directory (its log prefix and ``comparable``); ``shared``: the one-copy tier's
    image (``kv_persist``: rank 0 alone holds the payload)."""
    return kv_persist.Persist(root, identity, rank, world, max_bytes, lane=LANE, comparable=comparable, shared=shared)


def snapshot_bytes(ring_bytes: int, c2_sources: int) -> int:
    """Raw bytes of one kept point's slot state on one rank: every layer's ring rows, the C2 partials and committed
    positions, the Engram history."""
    return ring_bytes + c2_sources * (2 * WIDTH * 4 + 8) + 4 * 8


def extent_bytes(layout, first: int, end: int) -> int:
    """Bytes of the KV rows of positions [first, end) (every source's rows first // r .. end // r)."""
    return sum((end // ratio - first // ratio) * (layout.compressed_row_bytes + I_ROW)
               for ratio, _, _, _ in layout.regions.values())


MIN_CHUNK = 256          # rows: no split closer than this to the previous one (a forward costs ~470 rows' work)
EARLY_ROWS = 32768       # the early part of a prompt: conversations (agent sub-sessions) share long preambles here
EARLY_POINTS = 8         # message points kept there (the system prompt's end among them), MIN_CHUNK apart
TAIL_POINTS = 3          # the last message points of a prompt (a regenerated or re-rendered turn resumes there)
POINT_ROWS = 65536       # rows without a message point after which a chunk cap keeps one


def wanted_points(points, n: int) -> list[int]:
    """The message points (``points`` sorted) a prompt of ``n`` tokens splits at and keeps: the first EARLY_POINTS
    at least MIN_CHUNK rows into the prompt and MIN_CHUNK apart within its first EARLY_ROWS tokens (the system
    prompt's end and the shared preamble's message boundaries other conversations fork from), and its last
    TAIL_POINTS points. A function of the prompt alone (never of where a request resumes), so a resume from any of
    them computes the same later splits as a cold prefill."""
    early, prev = [], 0
    for p in points:
        if p > EARLY_ROWS or p >= n or len(early) == EARLY_POINTS:
            break
        if p >= MIN_CHUNK and p - prev >= MIN_CHUNK:
            early.append(p)
            prev = p
    return sorted({*early, *[p for p in points if p < n][-TAIL_POINTS:]})


def chunk_splits(points, start: int, n: int, rows: int, header: int | None = None) -> list[int]:
    """Where a prompt computed from ``start`` splits its chunks in (start, n): its ``wanted_points`` past ``start``,
    then ``header`` (n - 1 when the next turn re-renders the prompt's last id, ``prompts_v41.rerendered_header``),
    each at least MIN_CHUNK rows past the previous split, and every ``rows`` rows past the previous split (the chunk
    cap). ``kept_splits`` says which of them keep a point. The caps continue from the previous split, so the splits
    past a kept split are the same whether a prompt starts cold or resumes there."""
    out: list[int] = []
    prev = start
    wanted = wanted_points(points, n)
    if header is not None and (not wanted or header > wanted[-1]):
        wanted.append(header)
    for p in (*(p for p in wanted if start < p), n):
        while p - prev > rows:
            prev += rows
            out.append(prev)
        if p < n and p - prev >= MIN_CHUNK:
            out.append(p)
            prev = p
    return out


def kept_splits(splits, points, start: int, n: int, header: int | None = None) -> list[int]:
    """The ``chunk_splits`` that keep a prefix point: the message points, the ``header``, and a cap POINT_ROWS rows or more
    past the previous kept one (from any of them on: a resume there keeps the same later ones)."""
    wanted, out, last = {*wanted_points(points, n), header}, [], start
    for p in splits:
        if p in wanted or p - last >= POINT_ROWS:
            out.append(p)
            last = p
    return out


def chunk_end(bounds, start: int, n: int) -> int:
    """Where the prompt chunk at ``start`` ends: the next split, or the prompt end."""
    k = bisect_right(bounds, start)
    return bounds[k] if k < len(bounds) else n


def default_keep_slots(streams: int) -> int:
    """Idle slots that keep conversations' prefix chains in VRAM. Their caches come from the page budget (evicted
    first when a live stream needs pages); a slot's own fixed cost is its rings (2.6 MiB/rank with RotorQuant) and the
    kept points' last-row logits on rank 0 (517 KB each, outside the page ledger), so the count stays near the stream
    count."""
    return max(8, streams)


def kept_points(keep_slots: int) -> int:
    return 6 * max(1, keep_slots)


def full_window_plan(free_bytes, context, ceiling, keep_slots, layout, ring_bytes_per_slot, c2_sources, *,
                     prompt_reserve, graph_fixed, graph_each, draft_graph_bytes=None, draft_state_bytes=None,
                     windows=None):
    """Choose the most lanes (up to ``ceiling``) whose shared pool funds the guaranteed full windows and the stable
    prefix points. ``windows`` None guarantees a window per lane; N guarantees N concurrent full windows, and the
    remaining lanes share the pool, their pages growing with their replies (``reply_pages``). DSpark serving's
    ``draft_graph_bytes(lanes)`` and ``draft_state_bytes(slots)`` come out of the free memory too."""
    from .graphs import shape_keys

    window_pages = -(-context // layout.block_size)
    snapshot_raw = snapshot_bytes(ring_bytes_per_slot, c2_sources)
    snapshot_pages = -(-snapshot_raw // layout.page_bytes)
    for lanes in range(ceiling, 0, -1):
        keep = default_keep_slots(lanes) if keep_slots is None else keep_slots
        ring_bytes = (lanes + keep + 1) * ring_bytes_per_slot
        keys = shape_keys(lanes, context)
        graph_bytes = graph_fixed + graph_each * len(keys)
        drafting = draft_state_bytes is not None
        draft_state = draft_state_bytes(lanes + keep + 1) if drafting else 0
        draft_graph = draft_graph_bytes(lanes) if drafting else 0
        pages = (free_bytes - prompt_reserve - graph_bytes - ring_bytes - draft_graph - draft_state) // layout.page_bytes
        points = kept_points(keep)
        guaranteed = lanes if windows is None else min(lanes, windows)
        if pages >= guaranteed * window_pages + points * snapshot_pages:
            plan = {"policy": "deepseek-full-windows-auto-v1" if windows is None else "deepseek-shared-windows-v1",
                    "context_window": context, "requested_lanes": ceiling, "guaranteed_windows": guaranteed,
                    "funded_lanes": lanes, "keep_slots": keep, "rank_min_free_bytes": free_bytes,
                    "page_tokens": layout.block_size, "page_bytes": layout.page_bytes, "pool_pages": pages,
                    "window_pages_each": window_pages, "stable_snapshot_points": points,
                    "snapshot_raw_bytes": snapshot_raw, "snapshot_pages_each": snapshot_pages,
                    "ring_bytes": ring_bytes, "prompt_reserve_bytes": prompt_reserve,
                    "graph_allowance_bytes": graph_bytes, "graph_keys": keys}
            if drafting:
                plan.update(draft_state_bytes=draft_state, draft_graph_allowance_bytes=draft_graph)
            return plan
    raise ValueError(f"DeepSeek-V4.1 SM70 cannot fund one lane with its guaranteed {context}-token window")


def default_host_bytes(engram_bytes: int) -> int:
    """The host tier across the ranks when --prefix-host-bytes is unset: ``HOST_BYTES``, at most three fifths of the memory that
    the Engram table leaves (MemAvailable still counts the table: page cache, though pinned). The host in daily use has 128 of
    about 230 GiB in the tier. 0 (no tier) when /proc/meminfo is unreadable."""
    from providerone.cuda.capacity import _meminfo

    from .. import HOST_BYTES

    memory = _meminfo()
    return 0 if memory is None else max(0, min(HOST_BYTES, (memory["MemAvailable"] - engram_bytes) * 3 // 5))


class HostSlab:
    """The host tier's per-rank capacity: ``requested`` bytes across the ranks, each rank's share rounded down to whole
    2 MiB blocks and agreed as the smallest rank's by one
    collective (``requested_per_rank``: the share before rounding and agreement). Nothing is pinned here: ``finish``
    -> (capacity, ``HostArena``), which startup pins whole (``SlotState.hpin``) in power-of-two chunks, so the
    capacity itself need not be a power of two (Gemma 4 SM70 and Flash Next pin one fixed slab: they round down to
    one). ``shared`` = (rank, gather): the one-copy tier (``HostArena``), whose ONE copy every rank maps, so the
    requested bytes are that copy's size (``per_rank`` and ``requested_per_rank`` then name it), not eight shares."""

    def __init__(self, comm, tp: int, requested: int, *, required_per_rank=None, shared=None) -> None:
        if type(requested) is not int or requested < 0:
            raise ValueError("prefix_host_bytes must be a nonnegative byte count")
        self.shared = shared
        self.requested_per_rank = requested if shared is not None else requested // tp
        mine = torch.tensor([self.requested_per_rank // BLOCK_BYTES * BLOCK_BYTES], dtype=torch.int64, device="cuda")
        agreed = torch.empty(tp, dtype=torch.int64, device="cuda")
        comm.all_gather(mine, agreed)
        self.per_rank = int(agreed.min())
        if required_per_rank is not None and self.per_rank != required_per_rank:
            raise ValueError(f"experimental FP32 requires {required_per_rank} host prefix bytes per rank")

    def shortfall(self) -> int:
        """Bytes per rank the agreed capacity falls short of the requested share by beyond the block rounding (a
        rank whose default share was smaller), or 0."""
        short = self.requested_per_rank - self.per_rank
        return short if short >= BLOCK_BYTES else 0

    def finish(self):
        return (self.per_rank, HostArena(self.per_rank, shared=self.shared)) if self.per_rank else (0, None)


# ---------------------------------------------------------------------------------------------- rank 0: the owner
class Slot(_gemma.Slot):
    @property
    def limit(self) -> int:
        """Resident window: every slot can grow to the admitted context."""
        return self.owner.e.context


class PrefixOwner(_gemma.PrefixOwner):
    """The Gemma 4 SM70 prefix owner with this lane's surface: page-granular slot capacities, the page ledger
    (``e.budget``, ``e.slot_bytes``, ``e.snap_bytes``: snapshots are stored in pool pages) and the DeepSeek host
    tier. The engine supplies ``e.context``, ``e.prompt_rows``, ``e.streams``, ``e.keep_slots``, ``e.snap_bytes``,
    ``e.prefix_value_halflife``, ``e.prefix_pin``, ``e.host_per_rank``, ``e.host_slab``, ``e.kv_restored``,
    ``e.layout`` and ``e.announce``."""

    def _init_prefix(self, engine, points, rerendered=None) -> None:
        # The Gemma owner's fields (its _init_prefix reads Gemma's pool and drafter for the snapshot size).
        self.slots = [Slot(self, i) for i in range(engine.streams + engine.keep_slots)]
        self.free = list(reversed(self.slots))          # prefixes pops from the end
        self.kept: list = []
        self.prefix_index = TierIndex(halflife=engine.prefix_value_halflife)
        self.prefix_pins = _gemma.pins_for(engine)
        self.keep = kept_points(engine.keep_slots)      # kept points (a prompt: its kept_splits and its end)
        self.depth = 0                                   # no drafter rows past the prompt
        self.prefix_counters = dict.fromkeys(prefixes.COUNTERS, 0)
        self.points = points
        self.rerendered = rerendered                     # prompts_v41.rerendered_header, or None
        self.reply_rerendered = None                     # every reply end is kept (``keep_reply``)
        self.held = 0                                    # ledger bytes: attached slot pages + snapshot pages
        self.claim = 0                                   # the whole claim (rows) of the request being placed
        self.pauses = 0                                  # times a reply paused for pages (``kv_usage``)
        self.snap_bytes = engine.snap_bytes
        self.snap_ids: set[int] = set()
        self.next_snap = 0
        self._extent = 0
        self._counted = None
        self.host_tier = (HostTier(self, engine.host_per_rank,
                                   retain=getattr(engine, "prefix_host_retain", (RETAIN, RETAIN_TOKENS)))
                          if engine.host_per_rank else None)
        self._load_restored(engine)

    def _cap(self, rows: int) -> int:
        return min(self.e.context, -(-rows // BLOCK) * BLOCK)

    # ---- pages for the replies (``reply_pages``: the rule and why no request waits for ever)
    def _bank(self, *pinned, before=None) -> tuple[int, list]:
        """(ledger bytes that neither the live requests nor the slots ``pinned`` hold, the live requests' (bytes still to
        take, bytes held), oldest first; ``before``: only those older than that one). HTTP threads read it too: each
        shared field once."""
        snaps: dict[int, set] = {}
        for _ids, st, snap, _tail in list(self.kept):
            own = snaps.setdefault(id(st), set())
            own.add(snap["sid"])
            if (end := snap.get("prompt_end")) is not None:
                own.add(end["state"]["sid"])
        free, seen, live = self.e.budget, set(), []
        for s in sorted((*self.streams.values(), *self.filling), key=lambda s: s.sid):
            if (st := s.st) is None:
                continue
            pages = self._bytes(st)
            held = pages + len(snaps.get(id(st), ())) * self.snap_bytes
            seen.add(id(st))
            free -= held
            if before is None or s.sid < before.sid:
                live.append((max(0, self.e.slot_bytes(s.claim) - pages), held))
        for st in pinned:
            if st is not None and id(st) not in seen:
                seen.add(id(st))
                free -= self._bytes(st) + len(snaps.get(id(st), ())) * self.snap_bytes
        return free, live

    def _room(self, need: int, *spared, rows: int = 0) -> bool:
        """Gemma's, where the rule allows ``need`` more bytes: for a live request's snapshot, or for the request being
        placed in the first ``spared`` slot (the youngest; ``rows``: its capacity with them)."""
        free, live = self._bank(*spared)
        st = spared[0]
        if all(st is not s.st for s in (*self.streams.values(), *self.filling)):
            has = self.e.slot_bytes(rows) if rows else self._bytes(st)
            live.append((max(0, self.e.slot_bytes(self.claim) - has), 0))
        return need <= spare(free, live, self.e.slot_bytes(REPLY_STEP)) and super()._room(need, *spared)

    def _grow(self, st, rows: int, protect=None) -> bool:
        """Gemma's; a kept chain with pages enough also needs the rule's leave: once a request resumes it, the others can
        no longer evict it."""
        if st.capacity >= self._cap(max(rows, self._extent)) and not self._room(0, st, protect):
            return False
        return super()._grow(st, rows, protect)

    def lengthen(self, s) -> bool:
        """The next ``REPLY_STEP`` tokens of pages for the live request ``s``, at most its claim; False: they stay with
        the older requests, and the reply waits."""
        st = s.st
        rows = min(s.claim, st.capacity + REPLY_STEP)
        need = self.e.slot_bytes(rows) - self._bytes(st)
        free, older = self._bank(before=s)
        if need > spare(free, older, 0) or not super()._room(need, st):
            # The oldest request always gets its step, at the latest once a prompt cancelled in this very pass has given
            # back its slot (``Decoder.cancel``, then ``retire_slot``).
            settled = {id(x) for x in (*self.free, *(k[1] for k in self.kept))} | self._busy()
            if not older and all(id(x) in settled for x in self.slots if x.capacity):
                raise RuntimeError(f"the KV page ledger has no {need} bytes for the oldest request")
            return False
        self.e.announce(OP_GROW, st.index, rows, st.capacity)
        self.held += need
        st.capacity = rows
        return True

    def place(self, s, claim: int, reuse: bool, publish: bool = True) -> None:
        """Gemma's placement with the pages of the prompt and the first ``REPLY_STEP`` tokens of the reply; ``claim``: the
        rows the request may fill in all. NoRoom at once, before any lookup, where the rule refuses even those pages.
        A prompt that keeps nothing (``reuse`` False) also gets its chunk splits (``_splits``).
        ``s.whole``: the splits that keep a point, whose state the decoder layers must complete (``Decoder._fill``).
        ``s.admission`` (``streams.ADMISSION``, the ``done`` line): held attempts' walks included, as in ``admit_s``."""
        tier, seen = self.host_tier, {"image": getattr(s, "vision", None) is not None}
        if tier is not None:
            before = tier.scan_s - getattr(s, "admission", {}).get("host_scan_s", 0.0)
        s.claim = self.claim = claim
        first = min(claim, self._cap(len(s.prompt) + REPLY_STEP))
        rest = self.e.slot_bytes(claim) - self.e.slot_bytes(first)
        try:
            free, live = self._bank()
            if self.e.slot_bytes(first) > spare(free, [*live, (rest, 0)], self.e.slot_bytes(REPLY_STEP)):
                raise NoRoom(f"a {len(s.prompt)}-token prompt waits for KV memory until a live stream finishes")
            super().place(s, first, reuse, publish)
        finally:
            if tier is not None:
                seen.update(host_entries=len(tier.entries), host_scan_s=round(tier.scan_s - before, 6))
            s.admission, self.claim = seen, 0
        if not reuse:
            s.bounds = self._splits(s)
        s.whole = tuple(s.stops)

    def _splits(self, s) -> list[int]:
        if getattr(s, "message_points", None) is None:
            s.message_points = self.points(s.prompt) if self.points is not None else []
            s.header_point = self.rerendered(s.prompt) if self.rerendered is not None else None
        return chunk_splits(s.message_points, s.cached, len(s.prompt), self.e.prompt_rows, s.header_point)

    def _stops(self, s) -> list[int]:
        """The splits of this request's chunks (``s.bounds``) that keep a point (``kept_splits``)."""
        s.bounds = self._splits(s)
        return kept_splits(s.bounds, s.message_points, s.cached, len(s.prompt), s.header_point)

    def _keep_header(self, s) -> None:
        """Nothing after the prompt's last chunk: the rerendered header is a chunk split (``_stops``), kept there (the
        compressor partials and Engram history hold only the state where a forward ends, no earlier position)."""

    def _reply_fed(self, s, n: int) -> int | None:
        """The positions the slot's state holds, counted as the rows were fed (``Decoder``: ``s.fed``)."""
        return getattr(s, "fed", None)

    def kv_usage(self) -> dict:
        """Gemma's record, where ``available_tokens`` and its twins are what the rule leaves for a new request: one of at
        most that many tokens, prompt and ``max_tokens``, is admitted now, and a longer one whose prompt and next two
        ``REPLY_STEP`` fit. ``pauses``: how often a reply paused for pages so far."""
        out = super().kv_usage()
        tokens = max(0, spare(*self._bank(), self.e.slot_bytes(REPLY_STEP))) // self.e.token_bytes
        return {**out, "available_tokens": tokens, "free_tokens_estimate": tokens,
                "max_request_tokens": min(self.e.context_window, tokens), "pauses": self.pauses}


state_at = _gemma.state_at                       # (the Gemma base's: an exact end's state is one row past it)


class HostTier(_gemma_host.HostTier):
    """Gemma 4 SM70's host tier; a row extent [first, end) holds every source's rows first // r .. end // r.

    Memory: ``self.blocks`` is the capacity (blocks per rank), all of it pinned at startup (``SlotState.hpin``; a
    refused pin lowered the capacity to what was pinned before this tier is built) in the arena's chunks. A run that
    fits no free span of one chunk evicts.

    Eviction is value-aware by servability: an entry spilled while its slot still keeps, in VRAM, a point extending
    its longest point (a ladder's spare point or a point past ``keep``: the chain's end stays resident, so a
    returning conversation resumes from VRAM, not from it) is partial while those VRAM points stay kept
    (``_partial``); any other entry (a whole evicted chain, ``prefixes.evict`` or the shutdown persist; the points a
    resume in place rewrites; a partial entry whose chain end has since left VRAM) is the only copy a returning
    conversation can restore: whole. Any spill evicts partial entries before whole ones (each class by value); a
    partial spill evicts only whole entries worth less than it.

    Unlike Gemma 4's, it restores an exact repeat's end only it holds even below ``MIN_GAIN``
    (``prefixes._restore_host``): live 2026-12-09 on 8xV100, an exact repeat after a restart took 0.054 s from host
    RAM (cold: 0.761 s).

    A bounded persisted image (``--kv-persist-max-bytes`` below the tier) keeps the most recently used conversations
    (``export_recent_first``): kered59's production choice (PR #86), where a returning user matters more than a long
    idle session's past reuse.

    Idle retention (``--prefix-host-retain SECONDS``; 0, the default, turns it off and leaves every decision above
    as it is). kered59's production (V100_HOST, several concurrent 100K-1M-token agent sessions, PR #86): an idle
    conversation lost its only host copy after 5-20 minutes, its value (tokens x decayed recency) outbid by busier
    chains' spills. With retention on, an entry is retained (``_retained``) while it is whole (``_partial`` false),
    not stale, not superseded, its longest point at least ``retain_tokens`` long (``--prefix-host-retain-tokens``)
    and used within the window (``_last_use``: the index's last use of that point, the one recency the tier's
    values and the persisted image's order read; it survives a restart through the image's ``last_use_ms``). An
    entry is superseded while another entry of its principal holds its longest point as a prefix of a longer one,
    or of an equal one spilled later (a higher ``hid``): of a conversation's copies only the newest whole one is
    retained (``_superseder``; at a restart recomputed for the whole restored table). A spill's victims: partial
    entries, then unretained unpinned ones by value, then retained ones least recently used first
    (``retain_evictions``), then pinned ones. Only a spill that would itself be retained (``_incoming_retained``:
    whole, long enough, used within the window, held by no entry) reaches past the unretained entries; any other
    spill that finds no room there is skipped (``retain_skipped``). Rank 0's clock decides (``prefix_index.clock``,
    as pins); nothing is announced.

    Walks. A tier of 48 GiB holds about 3,000 entries, and every admission, kept prompt end and spill runs on the
    scheduler thread, which the decoding streams wait for. The owner's index therefore holds the entries' points by
    hash (``tier_index.TierIndex``: ``_enter`` and ``_drop`` tell it), and supersession is looked for among the
    entries nothing supersedes (``_live``): "holds" is transitive, so where any entry holds a point, one of them does.
    What is decided, and in which order, is what walking every entry decided (tests/test_ds41_tier_index.py)."""

    indexed = True
    exact_repeat_below_min_gain = True
    export_recent_first = True

    def __init__(self, owner, capacity_bytes: int, *, retain=(RETAIN, RETAIN_TOKENS)) -> None:
        super().__init__(owner, capacity_bytes)
        self._whole = True
        self._incoming = 0.0                         # the spilling entry's value (``_place``)
        self.retain, self.retain_tokens = retain     # idle retention (the class docstring); 0 s: off
        self._incoming_retained = False              # the spilling entry would be retained (``_place``)
        self._held_back = False                      # this spill's ``_place`` spared retained entries
        self.retain_evictions = 0                    # victims that were retained entries
        self.retain_skipped = 0                      # spills skipped because retained entries were spared
        self.scan_s = 0.0                            # host seconds of the walks over the entries (``scanning``)
        self._in_scan = False
        self._live: dict[int, dict] = {}             # hid -> entry: those without ``superseded``
        self._under: dict[int, dict] = {}            # hid -> the entries it supersedes, by hid

    @contextmanager
    def scanning(self):
        """Scheduler thread: the time a walk over the entries takes adds to ``scan_s``, nested ones once."""
        if self._in_scan:
            yield
            return
        self._in_scan, began = True, time.perf_counter()
        try:
            yield
        finally:
            self._in_scan = False
            self.scan_s += time.perf_counter() - began

    def _run(self, k: int) -> int | None:
        """The first block of the lowest run of ``k`` free blocks within one chunk, or None."""
        zeros = bytes(k)
        for first, blocks in self.arena.spans():
            start = self.taken.find(zeros, first, first + blocks)
            if start >= 0:
                return start
        return None

    def _place(self, k: int) -> int | None:
        start = self._run(k)
        if start is not None or k > max((blocks for _, blocks in self.arena.spans()), default=0):
            return start
        with self.scanning():
            return self._make_room(k)

    def _make_room(self, k: int) -> int | None:
        """Evict entries until a run of ``k`` blocks is free (``_place``)."""
        # Partial entries go first (pinned ones last among them), then: for a whole spill every other entry; for a
        # partial spill only unpinned whole entries worth less than it (``_value``): its chain's end stays in VRAM,
        # but that end may not serve from here (a reply end or an end resumed without its end), so a long
        # conversation's only servable copy must not lose to a cheap one-shot session's whole chain. It never
        # displaces a pinned whole entry (an active session's only copy). ``_partial`` reads only VRAM's kept points,
        # which no eviction changes: the classes, like values and pins (``_order``), are read once.
        order = self._order(self._evictable(self.entries))
        kept_ids = {(id(k[1]), id(k[0])) for k in self.owner.kept}
        partial = [item for item in order if self._partial(item[0], kept_ids)]
        claimed = {id(item[0]) for item in partial}
        rest = [item for item in order if id(item[0]) not in claimed and (
            self._whole or not item[1] and item[2] < self._incoming)]
        if self.retain > 0:
            now = self._now()
            kept = [item for item in rest if not item[1] and self._retained(item[0], now, kept=kept_ids)]
            if kept:
                # Idle retention (the class docstring): retained entries after every unretained unpinned one, least
                # recently used first. A spill that would not itself be retained stops before them, and so before
                # the pinned entries after them too (a victim order is never skipped over).
                retained = {id(item[0]) for item in kept}
                kept.sort(key=lambda item: self._last_use(item[0]))
                loose = [item for item in rest if not item[1] and id(item[0]) not in retained]
                if not self._incoming_retained:
                    start = self._evict(k, partial + loose)
                    self._held_back |= start is None
                    return start
                pinned = [item for item in rest if item[1]]
                return self._evict(k, chain(partial + loose, self._counted(kept), pinned))
        return self._evict(k, partial + rest)

    def _counted(self, kept):
        """``kept`` (retained victims) as ``_evict`` takes them, lazily: each counted in ``retain_evictions`` as it is
        evicted (``_evict`` stops at the first that makes room)."""
        for item in kept:
            self.retain_evictions += 1
            yield item

    def spill(self, points, principal) -> None:
        """Gemma's spill, its entry marked whole or partial (the class docstring)."""
        if not points:
            return
        st, top = points[0][1], max((k[0] for k in points), key=len)
        # (a slot's kept points are prefixes of its one history: a longer one extends ``top``)
        above = tuple(k[0] for k in self.owner.kept
                      if k[1] is st and not any(k is p for p in points) and len(k[0]) >= len(top))
        self._whole = not above
        self._incoming = len(top) * self.owner.prefix_index.weight(top, host=True)   # the new entry's ``_value``
        if self.retain > 0:
            # What the new entry's ``_retained`` will read: its longest point is the longest servable one.
            servable = [k[0] for k in points if self._servable(k)]
            longest = max(servable, key=len) if servable else None
            with self.scanning():
                self._incoming_retained = (longest is not None and self._whole
                                           and self._retains(longest, self._use_of(longest), self._now())
                                           and self._superseder(principal, self.next_id, longest) is None)
        spills, skipped = self.counters["spills"], self.counters["spill_skipped"]
        try:
            super().spill(points, principal)
        finally:
            whole, self._whole = self._whole, True
            held_back, self._held_back, self._incoming_retained = self._held_back, False, False
        if held_back and self.counters["spill_skipped"] > skipped:
            self.retain_skipped += 1
        # (by the spills made: one that evicted entries may leave their count unchanged, and one skipped after it evicted
        # the last entry leaves an older one there, whose marks are its own)
        if self.counters["spills"] > spills:
            entry = self.entries[-1]
            entry["whole"] = whole
            entry["above"] = (st, above)
            with self.scanning():
                self._enter(entry)

    def _enter(self, entry) -> None:
        """A new table row: its points are the index's too, and the newest copy supersedes the older ones it holds."""
        entry["top"] = self._top(entry)
        entry["held"] = [self.owner.prefix_index.hold(ids, (entry, j)) for j, (ids, _meta) in enumerate(entry["points"])]
        self._live[entry["hid"]] = entry
        if self.retain > 0:
            for x in list(self._live.values()):
                if x is not entry and self._holds(entry, entry["top"], x["principal"], x["hid"], self._top(x)):
                    self._supersede(x, entry)
            self._supersede(entry, self._superseder_of(entry))

    def _supersede(self, x, by) -> None:
        """Record ``by`` as what supersedes ``x`` (None: nothing does)."""
        x["superseded"] = by
        if by is None:
            self._live[x["hid"]] = x
        else:
            self._live.pop(x["hid"], None)
            self._under.setdefault(by["hid"], {})[x["hid"]] = x

    def _points(self, principal, prompt):
        """The base's points, but those ``prompt`` cannot extend."""
        return [point for point in self.owner.prefix_index.held_along(prompt) if point[1][0]["principal"] == principal]

    def _holding(self, keys) -> dict:
        """The live-conversation entries (not stale) with a point keyed in ``keys``, by identity."""
        held = self.owner.prefix_index.held
        return {id(entry): entry for key in keys for _ids, (entry, _j) in held.get(key, {}).values() if not entry["stale"]}

    def _unpinned(self, entries) -> list:
        pins = getattr(self.owner, "prefix_pins", None)
        pinned = self._holding(() if pins is None else pins.keys(self.owner))
        return [x for x in entries if id(x) not in pinned]

    def bytes_holding(self, keys) -> int:
        blocks, seen = 0, set()
        for entry in self._holding(keys).values():
            blocks += entry["blocks"]
            extent = entry["extent"]
            while extent is not None and id(extent) not in seen:
                seen.add(id(extent))
                blocks += extent["blocks"]
                extent = extent["parent"]
        return blocks * BLOCK_BYTES

    def _partial(self, entry, kept=None) -> bool:
        """Whether VRAM still holds the chain end of ``entry``: a partial spill whose longer VRAM points (by identity,
        in their slot) are still kept. Once they are gone (the chain evicted, or its end dropped unspilled: a reply
        end or demoted end never serves from here) the entry is the conversation's only copy: whole. ``kept``: the
        kept points as (id(slot), id(ids)), from a caller that asks for many entries."""
        if entry.get("whole", True):
            return False
        st, above = entry["above"]
        if kept is not None:
            return any((id(st), id(ids)) in kept for ids in above)
        return any(k[1] is st and any(k[0] is ids for ids in above) for k in self.owner.kept)

    # ---- idle retention (the class docstring)
    def _now(self) -> float:
        return self.owner.prefix_index.clock()

    @staticmethod
    def _top(entry):
        top = entry.get("top")                       # (/stats may read an entry before ``_enter`` set it)
        return _gemma_host.HostTier._top(entry) if top is None else top

    def _retains(self, top, last: float, now: float) -> bool:
        """Whether a whole, live, unsuperseded entry with longest point ``top`` last used at ``last`` is retained."""
        return self.retain > 0 and len(top) >= self.retain_tokens and now - last < self.retain

    def _retained(self, entry, now: float, *, peek: bool = False, kept=None) -> bool:
        """Whether idle retention protects ``entry`` (``peek``: a reading on another thread, ``_last_use``; ``kept``:
        ``_partial``'s)."""
        return (self.retain > 0 and not entry["stale"] and not entry.get("superseded") and not self._partial(entry, kept)
                and self._retains(self._top(entry), self._last_use(entry, peek=peek), now))

    @staticmethod
    def _holds(entry, top, principal, hid, other) -> bool:
        """Whether ``entry`` (its longest point ``top``) holds ``other``, the longest point of entry ``hid`` of
        ``principal``, as a prefix of a longer point, or of an equal one spilled later (a higher ``hid``: ids are
        allocated in spill order, and the persisted image keeps them). Never both ways, so of equal copies exactly the
        newest is unsuperseded. A three-token filter before the full compare (array slices: a 1M-token chain compares
        in a few milliseconds)."""
        if principal != entry["principal"]:
            return False
        m, n = len(other), len(top)
        if m > n or m == n and hid > entry["hid"] or not m:
            return False
        if other[0] != top[0] or other[m - 1] != top[m - 1] or other[m // 2] != top[m // 2]:
            return False
        return top[:m] == other

    def _superseder(self, principal, hid, other, skip=None):
        """An entry but ``skip`` that nothing supersedes and that holds ``other`` (``_holds``), or None."""
        return next((e for e in self._live.values()
                     if e is not skip and self._holds(e, self._top(e), principal, hid, other)), None)

    def _superseder_of(self, x):
        """What ``x["superseded"]`` records: an entry holding ``x``'s longest point, or None."""
        return self._superseder(x["principal"], x["hid"], self._top(x), x)

    def _drop(self, entry) -> None:
        super()._drop(entry)
        for point in entry.pop("held", ()):
            self.owner.prefix_index.drop(point)
        hid, by = entry["hid"], entry.get("superseded")
        self._live.pop(hid, None)
        if by is not None:
            self._under.get(by["hid"], {}).pop(hid, None)
        # What ``entry`` superseded may be its conversation's newest now: the newest of them first, so that it is
        # among the live ones when those it holds look for what supersedes them.
        for x in sorted(self._under.pop(hid, {}).values(), key=lambda x: (len(self._top(x)), x["hid"]), reverse=True):
            self._supersede(x, self._superseder_of(x))

    def record(self) -> dict:
        """The base record, plus the pinned bytes and idle-retention readings. The one-copy tier (``shared``: true)
        names its bytes without ``_per_rank``: one copy every rank maps, held once on the host."""
        out = super().record()
        out["pinned_bytes_per_rank"] = self.arena.pinned
        if self.retain > 0:
            # Read on the /stats thread: a snapshot of the entry list, no index writes (``peek``); extents shared by
            # retained chains count once.
            now, seen, blocks = self._now(), set(), 0
            held = [(x, self._last_use(x, peek=True)) for x in list(self.entries)
                    if self._retained(x, now, peek=True)]
            for x, _last in held:
                blocks += x["blocks"]
                extent = x["extent"]
                while extent is not None and id(extent) not in seen:
                    seen.add(id(extent))
                    blocks += extent["blocks"]
                    extent = extent["parent"]
            out.update(retain_seconds=self.retain, retain_tokens=self.retain_tokens, retained=len(held),
                       retained_bytes_per_rank=blocks * BLOCK_BYTES,
                       retained_tokens=sum(len(self._top(x)) for x, _last in held),
                       retain_evictions=self.retain_evictions, retain_skipped=self.retain_skipped,
                       retained_oldest_idle_s=round(max((now - last for _x, last in held), default=0.0), 1))
        if self.arena.shared is not None:
            out = {k.removesuffix("_per_rank"): v for k, v in out.items()}
            out["shared"] = True
        return out

    def load(self, meta) -> None:
        """The base tier's restore; every restored entry is whole (nothing is in VRAM now). With idle retention, the
        restored table's superseded copies are found anew (a function of the table alone: no load order decides)."""
        super().load(meta)
        for entry in self.entries:
            entry["whole"] = True
            self._enter(entry)

    def _rows_bytes(self, first: int, rows: int) -> int:
        return extent_bytes(self.owner.e.layout, first, rows)


# ---------------------------------------------------------------------------------------------- every rank: copies
class SlotState:
    """One rank's prefix copies over ``target`` (its pool pages, rings, C2 partials, Engram history) and the host
    tier's pinned ``slab``. Snapshot ``sid`` occupies pool pages owned under the key ("snap", sid)."""

    def __init__(self, target, slab=None, *, gather=None, persist=None, rank: int = 0, shared: bool = False) -> None:
        self.target, self.pool, self.slab = target, target.pool, slab
        # ``shared``: the slab is the one copy every rank maps (``HostArena(shared=...)``). A spill's rows and
        # snapshots are the same bytes on every rank (rank-replicated state), so rank 0 alone writes them (``_writes``)
        # and every rank reads them; ``_settle`` orders rank 0's writes and the other ranks' reads across devices.
        self.rank, self.shared = rank, shared
        self.unsettled = False          # shared: spills whose copies no ``_settle`` has followed yet (equal on every rank)
        self.gather = gather            # one collective: this rank's int list -> every rank's (hpin, OP_HPERSIST)
        self.persist = persist          # kv_persist.Persist (OP_HPERSIST), or None
        ring_bytes = sum(ring.nbytes // ring.shape[0] for ring in self.pool.rings)
        self.raw = snapshot_bytes(ring_bytes, len(target.c2))
        self.pages = -(-self.raw // self.pool.layout.page_bytes)     # pool pages per snapshot
        self.snaps: dict[int, int] = {}                              # sid -> position
        self.host_layout: dict[int, list] = {}                       # entry id -> [(slab offset, position)]
        self.host_extents: dict[int, tuple] = {}                     # extent id -> (first, [segment offsets])

    @property
    def snap_bytes(self) -> int:
        return self.pages * self.pool.layout.page_bytes

    def run(self, op, a, b, c, d, ids):
        if op == OP_SNAP:                      # slot a at position b -> snapshot c
            return self.snap(a, b, c)
        if op == OP_RESTORE:                   # snapshot b into slot a
            return self.restore(a, b)
        if op == OP_DROP:
            return self.drop(a)
        if op == OP_COPY:                      # KV rows [0, c) of slot a into slot b
            return self.copy(a, b, c)
        if op == OP_GROW:                      # slot a to capacity b, its rows kept
            return self.pool.attach(a, b)
        if op == OP_HSPILL:
            return self.hspill(a, b, c, d, ids)
        if op == OP_HRESTORE:
            return self.hrestore(a, b, c, d, ids)
        if op == OP_HPERSIST:
            return self.hpersist(a, ids)
        raise RuntimeError(f"unknown DeepSeek-V4.1 prefix operation {op}")

    # ---- slot state
    def _parts(self, slot: int) -> list:
        t = self.target
        parts = [ring[slot] for ring in self.pool.rings]
        for layer in sorted(t.c2):
            parts += [t.c2[layer].partial[slot], t.c2[layer].committed[slot]]
        parts.append(t.hash_state.history[slot])
        return [p.reshape(-1).view(torch.uint8) for p in parts]      # views of the live tensors

    def _index(self, pages) -> torch.Tensor:
        """``pages`` on the device, as an index, without waiting for the device: at four bytes a page a full window's
        pages (1M positions) are 64 KB, the most CUDA copies from pageable memory without first waiting for everything
        launched in the stream. Such a wait holds back every stream's already decided tokens until the prompt group
        launched before it ends (270 ms gaps at each spill of more than 8,192 rows)."""
        return torch.tensor(pages, dtype=torch.int32).to(self.pool.cache.device, non_blocking=True).long()

    def _pack(self, slot: int) -> torch.Tensor:
        buf = torch.zeros(self.snap_bytes, dtype=torch.uint8, device=self.pool.cache.device)
        torch.cat(self._parts(slot), out=buf[:self.raw])
        return buf

    def _unpack(self, slot: int, buf: torch.Tensor) -> None:
        at = 0
        for part in self._parts(slot):
            part.copy_(buf[at:at + part.numel()])
            at += part.numel()

    def snap(self, slot: int, pos: int, sid: int) -> None:
        """Keep ``slot``'s state (at a forward boundary, position ``pos``) in fresh pool pages."""
        if sid in self.snaps:
            raise ValueError(f"prefix snapshot {sid} exists")
        pages = self.pool.attach(("snap", sid), self.pages * BLOCK)
        self.pool.cache[self._index(pages)] = self._pack(slot).view(self.pages, -1)
        self.snaps[sid] = pos

    def restore(self, slot: int, sid: int) -> int:
        """Snapshot ``sid`` into ``slot`` (any slot: every value is slot-independent); returns its position."""
        pages = self.pool.owned[("snap", sid)]
        self._unpack(slot, self.pool.cache[self._index(pages)].reshape(-1))
        return self.snaps[sid]

    def drop(self, sid: int) -> None:
        del self.snaps[sid]
        self.pool.detach(("snap", sid))

    def copy(self, src: int, dst: int, rows: int) -> None:
        k = -(-rows // BLOCK)
        have, want = self.pool.owned.get(src, []), self.pool.owned.get(dst, [])
        if len(have) < k or len(want) < k:
            raise RuntimeError(f"prefix fork of {rows} rows: slot {src} holds {len(have)} pages, slot {dst} "
                               f"{len(want)}")
        if k:
            cache = self.pool.cache
            cache[self._index(want[:k])] = cache[self._index(have[:k])]

    # ---- the host arena (every rank alike: startup, or announcement order)
    def hpin(self) -> bool:
        """Startup, every rank alike, before any graph capture and after ``kv_persist.restore``: pin the arena's
        remaining chunks (``HostArena.next_size``: continuing a restored image's chunks) up to its capacity, one
        agreed ``hgrow`` each. The capacity and pinned bytes are rank-agreed, so every rank runs the same chunks and
        collectives. Returns whether every chunk pinned; on a refusal every rank's capacity is what it pinned before."""
        while size := self.slab.next_size():
            if not self.hgrow(size // BLOCK_BYTES):
                return False
        return True

    def hgrow(self, blocks: int) -> bool:
        """Pin one more arena chunk of ``blocks`` blocks; every rank keeps it, or (any rank refused) every rank
        releases it and lowers its capacity. A capture in progress is an invariant failure, identical on every rank
        (no rank enters the collective)."""
        if capturing():
            raise RuntimeError("the host prefix arena cannot grow during a CUDA graph capture")
        failure = None
        try:
            self.slab.grow(blocks * BLOCK_BYTES)
        except Exception as error:                   # every failure still reaches the vote (no rank left waiting)
            failure = error
        if all(ok for ok, in self.gather([int(failure is None)])):
            return True
        if failure is None:
            self.slab.drop_last()
        self.slab.lower_cap()
        if failure is not None and not isinstance(failure, (RuntimeError, MemoryError)):
            raise failure                            # an invalid growth is a defect, not a refused pin
        return False

    def hpersist(self, gen: int, ids) -> bool:
        """Write this rank's arena image of generation ``gen`` (``kv_persist.persist_rank``); every rank's outcome is
        agreed."""
        return kv_persist.persist_rank(self.persist, self.slab, gen, ids, self.tables, self.gather, LANE)

    def tables(self, keep):
        """This rank's host tables of the kept entry and extent ids, as the image stores them."""
        return ({k: v for k, v in self.host_layout.items() if k in keep},
                {k: v for k, v in self.host_extents.items() if k in keep})

    @staticmethod
    def decode_tables(tables, meta):
        """A restored image's rank tables (``tables``' layout and extents) as ``host_layout``/``host_extents`` hold
        them (``kv_persist.restore``); rank 0's ``meta`` must record valid last uses (before the restore's vote)."""
        if meta is not None:
            _gemma_host.check_last_use(meta)
        return ({int(k): [tuple(r) for r in v] for k, v in tables["layout"].items()},
                {int(k): (v[0], list(v[1])) for k, v in tables["extents"].items()})

    # ---- KV rows by position (host extents)
    def _segments(self, first: int, end: int):
        """(region view [pages, rows per page, row bytes], first row, end row) of every source's latent and index
        rows of positions [first, end), in a fixed order."""
        cache = self.pool.cache
        for layer in sorted(self.pool.layout.regions):
            ratio, per, c_offset, i_offset = self.pool.layout.regions[layer]
            for offset, size in ((c_offset, self.pool.layout.compressed_row_bytes), (i_offset, I_ROW)):
                view = cache[:, offset:offset + per * size].unflatten(1, (per, size))
                yield view, per, first // ratio, end // ratio

    @staticmethod
    def _where(pages: torch.Tensor, per: int, lo: int, hi: int):
        """The page and in-page row of a region's rows [lo, hi) of a slot with ``pages`` (``_index``)."""
        k = torch.arange(lo, hi, dtype=torch.long, device=pages.device)
        return pages[k // per], k % per

    def _put(self, at: int, tensor: torch.Tensor) -> int:
        size = tensor.numel()
        self.slab[at:at + size].view(tensor.shape).copy_(tensor, non_blocking=True)
        return at + size

    @property
    def _writes(self) -> bool:
        """Whether this rank copies a spill's bytes into the slab (the one-copy tier: rank 0 alone)."""
        return not self.shared or self.rank == 0

    def _settle(self) -> None:
        """The one-copy tier, between copies of different ranks that touch the same shared pages: one collective every
        rank reads on the host. A rank's part runs on its stream after its own copies, and no rank's completes before
        every rank's part ran, so when it returns every copy issued before it is done: rank 0's device-to-host copies of
        spills are in the shared pages, and every rank's host-to-device copies of a restore have read theirs. The
        per-rank tier issues nothing.

        Where one is needed, by what touches a page first and then:

          * spill, restore: the other ranks' streams do not wait for rank 0's. ``hrestore`` settles before it reads.
          * restore, spill into freed blocks: rank 0's stream does not wait for the others'. ``hrestore`` settles at
            its end, so no later operation finds a read pending.
          * spill, spill: only rank 0 writes, in the order of its one stream; the others read nothing before their
            next restore, which settles.
          * spill, image file: only rank 0 reads, after ``torch.cuda.synchronize`` (``kv_persist.persist_rank``).

        A dropped entry touches no page: its blocks are written again by a spill, or never."""
        if self.shared:
            self.gather([0])
            self.unsettled = False

    def hspill(self, hid: int, slot: int, end: int, block: int, ids) -> None:
        """Host entry ``hid`` <- slot: its KV rows [first, end) as extent xid at slab block xblock (xid -1: none) and
        the snapshots ``sids`` from slab block ``block``; ids: n, sids, xid, first, xblock, ids freed meanwhile."""
        n = ids[0]
        sids, (xid, first, xblock), gone = ids[1:1 + n], ids[1 + n:4 + n], ids[4 + n:]
        for old in gone:
            self.host_layout.pop(old, None)
            self.host_extents.pop(old, None)
        if xid >= 0:
            at, offsets = xblock * BLOCK_BYTES, []
            owned = self._index(self.pool.owned[slot]) if self._writes else None
            for view, per, lo, hi in self._segments(first, end):
                offsets.append(at)
                if hi > lo and self._writes:
                    pages, rows = self._where(owned, per, lo, hi)
                    at = self._put(at, view[pages, rows])
                elif hi > lo:
                    at += (hi - lo) * view.shape[2]          # rank 0 writes these bytes of the one copy
            if at > block * BLOCK_BYTES:
                raise RuntimeError("a host prefix extent overran its blocks")
            self.host_extents[xid] = (first, offsets)
        at, regions = block * BLOCK_BYTES, []
        for sid in sids:
            regions.append((at, self.snaps[sid]))
            if self._writes:
                at = self._put(at, self.pool.cache[self._index(self.pool.owned[("snap", sid)])].reshape(-1))
            else:
                at += self.snap_bytes
        self.host_layout[hid] = regions
        self.unsettled = self.shared        # the next restore waits for these copies (``_settle``), nothing else does

    def hrestore(self, hid: int, slot: int, copies: int, pairs: int, ids) -> None:
        """Host entry ``hid`` -> slot: ids holds ``pairs`` (entry snapshot index, new snapshot id) pairs, then
        ``copies`` (extent id, first position, end position) row copies."""
        if self.unsettled:
            self._settle()
        regions = self.host_layout[hid]
        device = self.pool.cache.device
        owned = self._index(self.pool.owned[slot]) if copies else None
        for xid, lo, hi in zip(ids[2 * pairs::3], ids[2 * pairs + 1::3], ids[2 * pairs + 2::3]):
            first, offsets = self.host_extents[xid]
            for (view, per, r0, r1), (_v, _p, base, _e), at in zip(self._segments(lo, hi), self._segments(first, lo),
                                                                    offsets):
                if r1 > r0:
                    size = view.shape[2]
                    start = at + (r0 - base) * size
                    rows = self.slab[start:start + (r1 - r0) * size].view(r1 - r0, size)
                    pages, index = self._where(owned, per, r0, r1)
                    view[pages, index] = rows.to(device, non_blocking=True)
        for k, sid in zip(ids[0:2 * pairs:2], ids[1:2 * pairs:2]):
            at, pos = regions[k]
            pages = self.pool.attach(("snap", sid), self.pages * BLOCK)
            data = self.slab[at:at + self.snap_bytes].to(device, non_blocking=True)
            self.pool.cache[self._index(pages)] = data.view(self.pages, -1)
            self.snaps[sid] = pos
        self._settle()
