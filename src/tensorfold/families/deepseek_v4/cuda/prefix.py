"""DeepSeek-V4.1 prompt-prefix reuse: the Gemma 4 SM70 ``PrefixOwner`` (the Flash Next retention policy, qwen4_exp
``prefixes``) and host-RAM tier (``prefix_host``, shared row extents) over this lane's packed KV pages and slots.

What a kept point at position h must hold. A slot's per-request state after a forward that ends at h is a function
of its first h tokens only (patch 85's slot semantics; every kernel resolves its own request's rows):

  * KV rows below h in the slot's 64-token pages: per source layer (2, 8, 14 at ratio 2; 20 at ratio 1) a compressed
    latent row (288 B) and an indexer key row (68 B) at every position p with (p + 1) % ratio == 0, row p // ratio.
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

So the state at any forward boundary of a slot is exact, and a point may be kept wherever a forward ends.
Where chunks end is a cost choice: a prompt forward costs about 0.21 s plus 0.45 ms per row at TP8 (pfx2-a), so a
prompt is split only where a later request is likely to resume (``chunk_splits``, ``wanted_points``), and every
split keeps a point: the first EARLY_POINTS message points within the first EARLY_ROWS tokens (the system prompt's end
and a shared preamble's boundaries: agent sub-sessions share tens of thousands of tokens of system prompt, tools and
instructions, and fork at the last shared message), the last TAIL_POINTS message points (a regenerated or
re-rendered turn resumes there), the ``prompt_rows`` (8192) chunk caps (a forward ends there anyway: a prompt
diverging inside a long message recomputes at most a cap's rows) and, for a thinking prompt without tools, n - 1
(``prompts_v41.rerendered_header``: its next turn re-renders the generation header's ``<think>`` as ``</think>``, so
it shares n - 1 ids, not the exact end; without that split it resumed at the last split below, recomputing up to a
cap's rows of its last message: 3,927 of a 20,312-token first turn). A next turn that extends the prompt resumes at
its exact end (``keep_end``) or, when it re-renders the
previous reply's tokens identically, at that reply's end (``keep_reply``: the state after the reply's last fed
token, kept when the request finishes). Chunking every message boundary instead (bitwise cached == cold by
construction, pfx2-a cachecheck 22/22 identical) cost 1.28-1.85x the one-chunk cold prefill on multi-turn prompts,
hence the bounded early and tail counts.

Cached vs cold: the splits are a function of the prompt alone and the caps continue from the previous split, so a
resume from any kept split computes exactly the chunks a cold prefill of its prompt computes from there (bitwise
equal). A next turn resumed at the previous prompt's exact end or reply end computes its rows in other chunks than its
cold prefill would: equal up to the reductions' rounding, gated by tools/quality_eval cachecheck compare (cached vs
cold NLL). An exact repeat computes no prompt row at all (its reply is the cold reply).

Retention: ``prefixes``' index node values (tokens saved x decayed reuse x recency, ``--prefix-value-halflife``;
a point two or more forks copied from, a shared preamble, is a canonical home: never a ladder's spare and worth all
its tokens; docs/deepseek-v41-prefix-cache.md). ``prefix_reach`` lets the host tier compare against where a VRAM point
actually resumes (an exact end a prompt does not continue reaches only the point below it).

Token ids: every kept point, host-tier point and row extent holds its ids compact (``prefix_index.compact``,
``array('i')``), cut from the request's compact prompt (``PromptHash.ids``, built on the submitting thread), never a
list: rank 0 holds hundreds of millions of them (a production host tier: ~1,100 points and ~330 extents of up to 1M
tokens), which as lists made every full garbage collection walk ~200M pointers (1.5-2.2 s stalls of every stream).

Ranks: rank 0's owner decides and announces the Gemma ``ops`` codes; every rank runs ``SlotState`` on its own
tensors in announcement order (identical shapes and page ids, so snapshot ids and slab offsets are rank-replicated).
Snapshots live in pool pages, so the KV ledger (pages) bounds them with the slots' caches.
"""

from __future__ import annotations

from bisect import bisect_right

import time
import torch

from tensorfold.families.gemma4.sm70 import prefix as _gemma
from tensorfold.families.gemma4.sm70 import prefix_host as _gemma_host
from tensorfold.families.gemma4.sm70.ops import (OP_COPY, OP_DROP, OP_GROW, OP_HRESTORE, OP_HSPILL, OP_RESTORE,
                                                 OP_SNAP)
from tensorfold.families.qwen4_exp.cuda import prefixes
from tensorfold.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES
from tensorfold.families.qwen4_exp.cuda.prefix_index import PrefixIndex, PromptHash, compact

from .kernels.kv_pack import I_ROW
from .target import BLOCK

WIDTH = 512
OP_HPERSIST = 39            # every rank writes its host arena image (kv_persist) and agrees (38: retired OP_HGROW)
OPS = (OP_SNAP, OP_RESTORE, OP_DROP, OP_COPY, OP_GROW, OP_HSPILL, OP_HRESTORE, OP_HPERSIST)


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
    cap). ``PrefixOwner._stops`` keeps a point at every split: a cap split bounds what a prompt diverging inside a
    long message recomputes, at no extra forward. The caps continue from the previous split, so the splits past a
    kept split are the same whether a prompt starts cold or resumes there."""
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


def chunk_end(bounds, start: int, n: int) -> int:
    """Where the prompt chunk at ``start`` ends: the next split, or the prompt end."""
    k = bisect_right(bounds, start)
    return bounds[k] if k < len(bounds) else n


def default_keep_slots(streams: int) -> int:
    """Idle slots that keep conversations' prefix chains in VRAM. Their caches come from the page budget (evicted
    first when a live stream needs pages); a slot's own fixed cost is its rings (5.2 MiB/rank) and the kept points'
    last-row logits on rank 0 (517 KB each, outside the page ledger), so the count stays near the stream count."""
    return max(8, streams)


def kept_points(keep_slots: int) -> int:
    return 6 * max(1, keep_slots)


def full_window_plan(free_bytes, context, ceiling, keep_slots, layout, ring_bytes_per_slot, c2_sources, *,
                     prompt_reserve, graph_fixed, graph_each, draft_graph_bytes=0, draft_state_bytes=None,
                     min_lanes=1, windows=None):
    """Choose the most lanes (up to ``ceiling``) whose shared pool funds the guaranteed full windows and the stable
    prefix points. ``windows`` None guarantees a window per lane; N guarantees N concurrent full windows, and the
    remaining lanes share the pool through admission reservations (prompt + max_tokens per request)."""
    from .graphs import shape_keys

    window_pages = -(-context // layout.block_size)
    snapshot_raw = snapshot_bytes(ring_bytes_per_slot, c2_sources)
    snapshot_pages = -(-snapshot_raw // layout.page_bytes)
    for lanes in range(ceiling, min_lanes - 1, -1):
        keep = default_keep_slots(lanes) if keep_slots is None else keep_slots
        ring_bytes = (lanes + keep + 1) * ring_bytes_per_slot
        keys = shape_keys(lanes, context)
        graph_bytes = graph_fixed + graph_each * len(keys)
        draft_state = draft_state_bytes(lanes + keep + 1) if draft_state_bytes is not None else 0
        pages = (free_bytes - prompt_reserve - graph_bytes - ring_bytes - draft_graph_bytes - draft_state) // layout.page_bytes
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
            if draft_state_bytes is not None:
                plan.update(draft_state_bytes=draft_state, draft_graph_allowance_bytes=draft_graph_bytes)
            return plan
    target = "one" if min_lanes == 1 else str(min_lanes)
    raise ValueError(f"DeepSeek-V4.1 SM70 cannot fund {target} lane(s) with their guaranteed {context}-token window(s)")


class HostSlab:
    """The host tier's per-rank capacity: ``requested`` bytes across the ranks (unset: Flash Next's
    ``default_bytes``), each rank's share rounded down to whole 2 MiB blocks and agreed as the smallest rank's by one
    collective (``requested_per_rank``: the share before rounding and agreement). Nothing is pinned here: ``finish``
    -> (capacity, ``HostArena``), which startup pins whole (``SlotState.hpin``) in power-of-two chunks, so the
    capacity itself need not be a power of two (Gemma 4 SM70 and Flash Next pin one fixed slab: they round down to
    one)."""

    def __init__(self, comm, tp: int, requested: int | None, *, required_per_rank=None, shared=None) -> None:
        from tensorfold.families.qwen4_exp.cuda.prefix_host import default_bytes
        if requested is not None and (type(requested) is not int or requested < 0):
            raise ValueError("prefix_host_bytes must be a nonnegative byte count")
        total = requested if requested is not None else default_bytes()
        # ``shared`` (rank, gather): every rank maps ONE copy of the tier (``HostArena``), so the requested bytes
        # are that copy's size, not eight shares of it.
        self.shared = shared
        self.requested_per_rank = total if shared is not None else total // tp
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


CHUNK_BYTES = 256 << 20      # the arena's smallest pinned chunk per rank (a power of two of 2 MiB blocks)


def _pin(nbytes: int):
    # A normal tensor even when the startup pin or restore runs inside inference mode: an inference tensor refuses
    # the in-place spill copies made later outside that mode.
    with torch.inference_mode(False):
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _map_shared(fd: int, nbytes: int):
    """``nbytes`` of the shared memory object ``fd`` as a uint8 tensor mapped read/write into this process and
    page-locked for its device (``cudaHostRegister``: the device copies to and from it are asynchronous, as with
    ``_pin``'s allocation). Every rank maps the same pages, so the tier's bytes exist once."""
    import mmap

    view = mmap.mmap(fd, nbytes)                     # MAP_SHARED, PROT_READ | PROT_WRITE
    with torch.inference_mode(False):
        tensor = torch.frombuffer(view, dtype=torch.uint8)
    if torch.cuda.is_available():
        status = torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), nbytes, 0)
        if int(status):
            raise RuntimeError(f"cudaHostRegister refused a {nbytes >> 20} MiB shared host prefix chunk "
                               f"(CUDA error {int(status)})")
    return tensor


def _unmap_shared(tensor) -> None:
    if torch.cuda.is_available():
        torch.cuda.cudart().cudaHostUnregister(tensor.data_ptr())


class HostArena:
    """One rank's host prefix memory, pinned in chunks up to ``cap`` bytes (the tier's capacity) at startup.

    Byte offsets address one virtual range: chunk i covers [its start, start + size), the chunks back to back from 0,
    each a power of two (the pinned allocator's granularity) of at least ``CHUNK_BYTES`` and the bytes already pinned
    (``next_size``), except that the last chunks take the largest power of two the remaining room holds (``cap`` is
    whole blocks, not necessarily a power of two). Every view (``arena[a:b]``) lies inside one chunk:
    ``HostTier._run`` never places a run across a chunk boundary. Chunks are added only by ``grow`` on every rank
    alike, at startup (a persisted image's chunks, ``kv_persist.restore``, then the rest, ``SlotState.hpin``), never
    during a CUDA graph capture (a pinned allocation is not allowed in a global-mode capture), and are kept until the
    process ends. Serving never pins: growing inline on the scheduler thread (the former ``OP_HGROW``) froze all
    serving for 2.5-44 s on one 1 GiB/rank chunk pinned by 8 V100 ranks at once."""

    def __init__(self, cap: int, *, allocate=None, shared=None) -> None:
        if cap % BLOCK_BYTES:
            raise ValueError("the host prefix arena capacity must be whole 2 MiB blocks")
        self.cap = cap
        self.chunks: list = []                       # [(start byte, pinned uint8 tensor)]
        self._allocate = _pin if allocate is None else allocate
        # (rank, gather) of the one-copy tier: rank 0 creates each chunk as an anonymous shared memory object
        # (memfd: no name to leak or collide) and every other rank maps the same pages through rank 0's
        # /proc/<pid>/fd entry (one process tree, one user). Only rank 0 writes the tier (``SlotState``).
        self.shared = shared
        self._fds: list[int] = []                    # rank 0: the chunks' objects, open while the process lives

    @classmethod
    def of(cls, tensor):
        """A fully pinned arena over one existing buffer (tests, fixed slabs)."""
        arena = cls(tensor.numel())
        arena.chunks.append((0, tensor))
        return arena

    @property
    def pinned(self) -> int:
        return sum(t.numel() for _, t in self.chunks)

    def spans(self):
        """(first block, blocks) of every chunk."""
        return [(base // BLOCK_BYTES, t.numel() // BLOCK_BYTES) for base, t in self.chunks]

    def __getitem__(self, key: slice):
        start, stop = key.start, key.stop
        for base, t in self.chunks:
            if base <= start and stop <= base + t.numel():
                return t[start - base:stop - base]
        raise IndexError(f"host prefix range [{start}, {stop}) is not inside one pinned chunk")

    def offset_of(self, tensor) -> int:
        """The arena offset of a view ``__getitem__`` returned."""
        pointer = tensor.data_ptr()
        for base, t in self.chunks:
            if t.data_ptr() <= pointer < t.data_ptr() + t.numel():
                return base + pointer - t.data_ptr()
        raise ValueError("the tensor is not a view of the host prefix arena")

    def next_size(self) -> int:
        """The bytes of the next chunk (0: the arena is at its capacity): at least what is pinned already, so the
        pinned total doubles and the largest chunk stays at least half of it. A run lies inside one chunk; doubling
        keeps every run up to the largest power of two not above half the capacity placeable (half of a power-of-two
        capacity; 4 GiB of 12 GiB: two 4 GiB chunks). Past the doublings the remaining room (whole blocks) takes the
        largest power of two that fits it. The size is a power of two even when what is pinned is not (a restored
        image persisted by a build whose runtime growth pinned a larger chunk for a long run): the pinned allocator
        rounds a request up to one."""
        room = self.cap - self.pinned
        size = max(CHUNK_BYTES, 1 << max(0, self.pinned - 1).bit_length())   # a power of two
        return size if size <= room else 1 << (room.bit_length() - 1) if room > 0 else 0

    def grow(self, nbytes: int) -> None:
        if _capturing():
            raise RuntimeError("the host prefix arena cannot pin memory during a CUDA graph capture")
        if nbytes % BLOCK_BYTES or nbytes <= 0 or self.pinned + nbytes > self.cap:
            raise ValueError(f"invalid host prefix arena growth by {nbytes} B")
        if self.shared is not None:
            failure = self.map_chunks([nbytes])
            if failure is not None:
                raise failure
            return
        self.chunks.append((self.pinned, self._allocate(nbytes)))

    def map_chunks(self, sizes) -> BaseException | None:
        """The one-copy tier, every rank alike and in the same order: one more chunk per size. Each chunk is one
        collective (rank 0's process id and descriptor of the chunk's object) that every rank enters whatever
        failed here before, so no rank is left waiting; returns this rank's first failure (a RuntimeError: a
        refused creation, mapping or page-lock) or None. A rank that failed maps nothing further; the caller's
        vote then releases every rank's chunks (``drop_last`` / ``clear``)."""
        import os

        rank, gather = self.shared
        failure = None
        for nbytes in sizes:
            fd = -1
            if rank == 0 and failure is None:
                try:
                    fd = os.memfd_create("tensorfold-ds41-host-prefix")
                    os.ftruncate(fd, nbytes)
                    os.posix_fallocate(fd, 0, nbytes)        # the pages exist now: no SIGBUS on a later touch
                    self._fds.append(fd)
                except OSError as error:
                    if fd >= 0:
                        os.close(fd)
                    fd, failure = -1, RuntimeError(f"creating a shared host prefix chunk failed: {error}")
            pid, owner_fd = gather([os.getpid(), fd])[0]
            if failure is not None:
                continue
            opened = -1
            try:
                if owner_fd < 0:
                    raise RuntimeError("rank 0 could not create a shared host prefix chunk")
                if rank != 0:
                    opened = fd = os.open(f"/proc/{pid}/fd/{owner_fd}", os.O_RDWR)
                    if os.fstat(fd).st_size != nbytes:
                        raise RuntimeError("a shared host prefix chunk has the wrong size")
                self.chunks.append((self.pinned, _map_shared(fd, nbytes)))
            except (OSError, RuntimeError, MemoryError, ValueError) as error:
                failure = error if isinstance(error, (RuntimeError, MemoryError)) else RuntimeError(
                    f"mapping a shared host prefix chunk failed: {error}")
            finally:
                if opened >= 0:
                    os.close(opened)                         # the mapping keeps the pages
        return failure

    def drop_last(self) -> None:
        _base, tensor = self.chunks.pop()
        if self.shared is not None:
            _unmap_shared(tensor)

    def clear(self) -> None:
        while self.chunks:
            self.drop_last()

    def lower_cap(self) -> None:
        """A refused pin: the capacity becomes what is pinned (for the rest of the process)."""
        self.cap = self.pinned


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
        self.prefix_index = PrefixIndex(halflife=engine.prefix_value_halflife)
        self.prefix_pins = _gemma.pins_for(engine)
        self.keep = kept_points(engine.keep_slots)      # kept points (a prompt: its splits and its end)
        self.depth = 0                                   # no drafter rows past the prompt
        self.prefix_counters = dict.fromkeys(prefixes.COUNTERS, 0)
        self.points = points
        self.rerendered = rerendered                     # prompts_v41.rerendered_header, or None
        self.held = 0                                    # ledger bytes: attached slot pages + snapshot pages
        self.snap_bytes = engine.snap_bytes
        self.snap_ids: set[int] = set()
        self.next_snap = 0
        self._extent = 0
        self._counted = None
        self.host_tier = HostTier(self, engine.host_per_rank) if engine.host_per_rank else None
        if self.host_tier is not None:                  # idle retention (gemma4 sm70 prefix_host)
            self.host_tier.retain, self.host_tier.retain_tokens = getattr(engine, "prefix_host_retain", (0.0, 25000))
        restored = getattr(engine, "kv_restored", None)    # kv_persist.restore's table (startup)
        if restored is not None:
            engine.kv_restored = None
            self.host_tier.load(restored)

    def persist_prefixes(self, persist) -> bool:
        """Graceful shutdown, rank 0, the owner idle: every kept chain is spilled whole into the host tier, then the
        tier's entries (whole chains first, most valuable first, up to ``persist.max_bytes`` per rank) are written by
        every rank (``OP_HPERSIST``) and published. Returns whether an image was published."""
        tier = self.host_tier
        if tier is None or self.streams or self.filling:
            return False
        prefixes._spill(self, list(self.kept))
        meta, runs, keep = tier.export(persist.max_bytes)
        if not meta["entries"]:
            return False
        gen = persist.begin(meta)                   # rank 0's table is written beside the ranks' payloads
        try:
            if not self.e.announce(OP_HPERSIST, gen, ids=[len(runs), *(v for run in runs for v in run), *keep]):
                persist.abandon(gen)
                return False
            persist.publish(gen)
        except BaseException:
            persist.abandon(gen)
            raise
        return True

    def _cap(self, rows: int) -> int:
        return min(self.e.context, -(-rows // BLOCK) * BLOCK)

    def prepare_prompt(self, s, values=None) -> None:
        """On the submitting thread, before the request is queued: its prompt's prefix hash (``PromptHash``) and
        message points, from ``values`` (the prompt as int64, the engine's validation copy) when given, so its
        admission lookups and chunk splits on the scheduler thread compute neither (each ~10 ms per 285K tokens
        from the list there, ~1 ms from the array here). Image prompts are re-keyed at admission
        (``vision.prefix_ids``): both are computed there, as before. Reads only immutable owner state."""
        if s.vision is not None:
            return
        from array import array

        import numpy as np

        if values is None:
            values = np.frombuffer(array("q", s.prompt), dtype=np.int64)
        s.prompt_hash = PromptHash(s.prompt, values)
        s.message_points = self.points(values) if self.points is not None else []
        s.header_point = self.rerendered(values) if self.rerendered is not None else None

    def place(self, s, capacity: int, reuse: bool, publish: bool = True) -> None:
        """Gemma's placement; ``publish`` False (a gated continuation of one request) still resumes a kept point
        when ``reuse``, but keeps none of its own (no split points, prompt end or reply end)."""
        hashed = getattr(s, "prompt_hash", None)
        if reuse and hashed is not None:
            self.prefix_index.offer(hashed, s.prompt)
        if reuse and publish:            # the ids its kept points are cut from (``_point_ids``)
            s.prompt_ids = (hashed.ids if hashed is not None and hashed.tokens is s.prompt and hashed.ids is not None
                            else compact(s.prompt))         # an image prompt: re-keyed at admission
        super().place(s, capacity, reuse)
        s.prompt_hash = None             # placed: the index holds it while it serves; a held retry kept it
        if not reuse:
            s.bounds = self._splits(s)
        elif not publish:
            s.stops, s.keep_end = [], False

    def _point_ids(self, s, n: int):
        return s.prompt_ids[:n]

    def _splits(self, s) -> list[int]:
        if getattr(s, "message_points", None) is None:
            s.message_points = self.points(s.prompt) if self.points is not None else []
            s.header_point = self.rerendered(s.prompt) if self.rerendered is not None else None
        return chunk_splits(s.message_points, s.cached, len(s.prompt), self.e.prompt_rows, s.header_point)

    def _stops(self, s) -> list[int]:
        """Every split of this request's chunks (``s.bounds``: its wanted message points and the ``prompt_rows``
        caps) keeps a point: the state there is exact and costs no extra forward."""
        s.bounds = self._splits(s)
        return list(s.bounds)

    # ---- lookup hook (``prefixes``)
    def _at_length(self, prompt, limit: int):
        """The longest kept point of at most ``limit`` tokens the prompt extends whose state is at its length."""
        found = self.prefix_index.longest(prompt, [(k[0], k) for k in self.kept],
                                          lambda k: state_at(k[2]) == len(k[0]), limit=limit, minimum=1)
        return None if found is None else found[1]

    def prefix_reach(self, entry, prompt) -> int:
        """Where a resume from VRAM point ``entry`` lands for ``prompt`` (``_resumed`` then ``_resume_at``)."""
        snap, n = entry[2], len(entry[0])
        end = snap.get("prompt_end")
        if end is not None and len(prompt) == n + 1 and prompt[-1] == end["token"]:
            return n + 1
        if state_at(snap) == n:
            return n
        if state_at(snap) == n + 1 < len(prompt) and snap.get("next") == prompt[n]:
            return n + 1
        below = self._at_length(prompt, n)
        return 0 if below is None else len(below[0])

    def _resume_at(self, s, st, resume, cached: int, sid):
        """A kept point's state is exact at its length, except an exact end's: kept one token early (``prefixes``'
        prompt-end convention), its snapshot holds the state at the prompt end (``at``), one token (``next``)
        further. A prompt continuing with that token resumes there (a next turn: the exact end extended; a fork
        copies that row too); any other lands on the longest kept point below whose state is at its length, or
        cold, and the points of ``st`` past the landing go (this request rewrites their rows), so no point whose
        state is not at its length is resumed there. (``prefixes`` demotes an end it resumes without its end:
        ``at`` and ``next`` stay; such a point never spills, ``HostTier._servable``.)"""
        state = resume["state"]
        if s.head is not None or state_at(state) == cached:
            return cached, sid
        if state_at(state) == cached + 1 < len(s.prompt) and state.get("next") == s.prompt[cached]:
            src = next((k[1] for k in self.kept if k[2] is state), st)
            if src is not st:                            # a fork copied the point's rows: also the end's last
                self.e.announce(OP_COPY, src.index, st.index, cached + 1)
            self._recount(-1)
            return cached + 1, sid
        below = self._at_length(s.prompt, cached)
        aligned, sid = (0, None) if below is None else (len(below[0]), below[2]["sid"])
        self._recount(cached - aligned, cold=aligned == 0)
        if any(k[1] is st and len(k[0]) > aligned for k in self.kept):
            self.kept = [k for k in self.kept if not (k[1] is st and len(k[0]) > aligned)]
            self._sweep()
        return aligned, sid

    def keep_end(self, s, logits) -> None:
        """The exact prompt end (state at n) as the point one token early with the last-row logits (an exact
        repeat computes nothing) and the token past it (``next``: a prompt continuing it resumes at n). When n - 1
        is a kept split, that point serves both (one row computed)."""
        n = len(s.prompt)
        ids = s.prompt_ids[:n - 1]
        if n < 2 or any(k[1] is s.st and k[0] == ids and state_at(k[2]) == n - 1 for k in self.kept):
            return
        sid = self._snapshot(s.st, n)
        if sid is None:
            return
        end = {"token": s.prompt[-1], "state": {"sid": sid, "pos": n, "mtp_len": n}, "tail": None,
               "head": logits.clone(), "last": None}
        self.prefix_index.share(ids, s.prompt)
        prefixes.remember(self, ids, s.st, {"sid": sid, "pos": n - 1, "mtp_len": n - 1, "exact": True, "at": n,
                                            "next": s.prompt[-1], "prompt_end": end}, None)
        self._sweep()

    def keep_reply(self, s) -> None:
        """A finished request's reply end: its slot holds the state of its first ``s.fed`` tokens of prompt + reply
        (every token fed back; the last reply token is fed only when a run-ahead row or a cancelled batch fed it).
        Kept as an ordinary point at len - 1 (the last token unfed) or, when it was fed, as the point one token
        early whose state is at the end (``at``, ``next``: the exact prompt end's convention), so a next turn that
        re-renders the reply's tokens identically resumes past it; one that does not matches the prompt's own
        points (``_best`` compares tokens). Nothing is kept for a failed or one-token reply, or when the
        fed count is not one of those two (rows past the reply: tokens the host never chose)."""
        st, fed = s.st, getattr(s, "fed", None)
        n = len(s.prompt) + len(getattr(s, "out", ()))
        if (not s.keep_end or st is None or getattr(s, "error", None) is not None
                or n - 1 <= len(s.prompt) or fed not in (n - 1, n)):
            return
        full = s.prompt_ids + compact(s.out)
        ids = full[:n - 1]
        if any(k[1] is st and k[0] == ids for k in self.kept):
            return
        sid = self._snapshot(st, fed)
        if sid is None:
            return
        snap = {"sid": sid, "pos": n - 1, "mtp_len": n - 1}
        if fed == n:
            snap.update(at=n, next=full[-1])
        self.prefix_index.share(ids, s.prompt)          # prompt + reply: only the reply's blocks are hashed
        prefixes.remember(self, ids, st, snap, None)
        self._sweep()


def state_at(snap) -> int:
    """The position a kept point's snapshot holds the state of (an exact end's ``at``, else its ``pos``)."""
    return snap.get("at", snap["pos"])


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
    partial spill evicts only whole entries worth less than it."""

    def __init__(self, owner, capacity_bytes: int) -> None:
        super().__init__(owner, capacity_bytes)
        self._whole = True
        self._incoming = 0.0                         # the spilling entry's value (``_place``)
        self._incoming_tokens = 0                    # the spilling entry's longest point (idle retention)

    @property
    def arena(self):
        return self.owner.e.host_slab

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
        # Partial entries go first (pinned ones last among them), then: for a whole spill every other entry; for a
        # partial spill only unpinned whole entries worth less than it (``_value``): its chain's end stays in VRAM,
        # but that end may not serve from here (a reply end or an end resumed without its end), so a long
        # conversation's only servable copy must not lose to a cheap one-shot session's whole chain. It never
        # displaces a pinned whole entry (an active session's only copy). ``_partial`` reads only VRAM's kept points,
        # which no eviction changes: the classes, like values and pins (``_order``), are read once.
        order = self._order(self._evictable(self.entries))
        partial = [item for item in order if self._partial(item[0])]
        claimed = {id(item[0]) for item in partial}
        # Idle retention: a retained entry (``_order`` puts it after every unretained unpinned one) never loses to a
        # partial spill, nor to a whole spill shorter than ``retain_tokens`` (a short chat re-prefills in seconds):
        # only another retainable conversation displaces it, the least recently used first.
        retained = self._retained_now
        may_displace = self._whole and self._incoming_tokens >= self.retain_tokens
        rest = [item for item in order if id(item[0]) not in claimed and (
            self._whole or not item[1] and item[2] < self._incoming)
            and (id(item[0]) not in retained or may_displace)]
        start = self._evict(k, partial + rest)
        if start is None and retained and not may_displace:
            self.retain_skipped += 1
        return start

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
        self._incoming_tokens = len(top)
        last = self.entries[-1] if self.entries else None
        try:
            super().spill(points, principal)
        finally:
            whole, self._whole = self._whole, True
        # (by identity: a spill that evicted entries leaves their count unchanged, and its entry was left unmarked,
        # so a partial entry counted as whole)
        if self.entries and self.entries[-1] is not last:
            self.entries[-1]["whole"] = whole
            self.entries[-1]["above"] = (st, above)

    def _partial(self, entry) -> bool:
        """Whether VRAM still holds the chain end of ``entry``: a partial spill whose longer VRAM points (by identity,
        in their slot) are still kept. Once they are gone (the chain evicted, or its end dropped unspilled: a reply
        end or demoted end never serves from here) the entry is the conversation's only copy: whole."""
        if entry.get("whole", True):
            return False
        st, above = entry["above"]
        return any(k[1] is st and any(k[0] is ids for ids in above) for k in self.owner.kept)

    def record(self) -> dict:
        out = super().record()
        out["pinned_bytes_per_rank"] = self.arena.pinned
        return out

    # ---- shutdown persistence (kv_persist): rank 0's table as plain data, and back
    def _last_use(self, entry) -> float:
        """When the conversation of ``entry`` was last used (the index clock): its longest point's last use, not the
        time it was copied here (the shutdown spill copies every VRAM chain at once) nor a shorter point's (a shared
        preamble is used by other conversations too). An entry restored at startup and unused since keeps the last use
        its image recorded (``load``)."""
        if not entry["points"]:
            return entry.get("touched", 0.0)
        index = self.owner.prefix_index
        node = index.nodes.get(index.key(max((ids for ids, _meta in entry["points"]), key=len)))
        last = entry.get("touched", 0.0) if node is None else node.last
        restored = entry.get("restored_use")
        return restored[1] if restored is not None and last <= restored[0] else last

    def export(self, max_bytes: int):
        """The entries whose blocks and extent chains fit ``max_bytes`` per rank, as (metadata, merged block runs
        [[first, blocks]], their entry and extent ids): whole before partial, retained conversations first, then live
        ones before superseded or stale copies, each class most recently used first (``_last_use``; ties by value).
        Exact ends' logits are recorded as arena offsets (they live in the entries' blocks on rank 0)."""
        chosen, extents, used = [], {}, 0
        now, wall = self._now(), time.time()
        for entry in sorted(self.entries, key=lambda x: (not self._partial(x), self._retained(x, now),
                                                         not (x["stale"] or x.get("superseded")),
                                                         self._last_use(x), self._value(x)), reverse=True):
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
                             "last_use_ms": round(1000 * (wall - now + self._last_use(e))),   # wall clock: survives a restart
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
        """Adopt a restored table (``export``'s metadata) over an arena already holding its blocks."""
        if self.entries or self.extents or any(self.taken):
            raise RuntimeError("a restored host prefix table needs an empty tier")
        extents = {}
        now, wall = self._now(), time.time()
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
                    dtype = getattr(torch, name)
                    size = dtype.itemsize
                    for n in shape:
                        size *= n
                    end = {"token": end["token"], "pos": end["pos"],
                           "head": self.arena[offset:offset + size].view(dtype).view(shape)}
                points.append((compact(ids), {"pos": m["pos"], "snap": m["snap"], "exact": m["exact"],
                                           "prompt_end": end}))
            extent = None if e["extent"] is None else extents[e["extent"]]
            if extent is not None:
                extent["refs"] += 1
            self.entries.append({"hid": e["hid"], "points": points, "rows": e["rows"], "start": e["start"],
                                 "blocks": e["blocks"], "extent": extent, "stale": not e["value"],
                                 "principal": e["principal"], "whole": True,    # (nothing is in VRAM now)
                                 "touched": self._now(), "superseded": False})  # retention restarts at startup
            self.taken[e["start"]:e["start"] + e["blocks"]] = bytes([1]) * e["blocks"]
            if points:      # a restored entry's longest point starts with a fresh node (the index is not persisted)
                index = self.owner.prefix_index
                index.prime([ids for ids, _meta in points])     # keyed now: the first lookup hashes nothing
                longest = max((ids for ids, _meta in points), key=len)
                index.kept(longest)
                if e.get("last_use_ms") is not None:    # absent in images of earlier builds
                    self.entries[-1]["restored_use"] = (index.node(longest).last,
                                                        now - max(0.0, wall - e["last_use_ms"] / 1000))
        for x in extents.values():
            if not x["refs"]:
                raise ValueError("a restored host prefix extent has no referrer")
            self.taken[x["start"]:x["start"] + x["blocks"]] = bytes([1]) * x["blocks"]
        self.extents = len(extents)
        self.next_id = meta["next_id"]
        if self.retain > 0:
            for entry in sorted(self.entries, key=lambda x: x["rows"]):      # older copies of a restored chain
                self._supersede(entry)

    def _rows_bytes(self, first: int, rows: int) -> int:
        return extent_bytes(self.owner.e.layout, first, rows)

    def _servable(self, point) -> bool:
        """Any point whose state is at its length (a message boundary: a resume needs no alignment here) and an exact end
        with its end; an exact end ``prefixes`` demoted (its state one row past it) serves nothing from here."""
        snap = point[2]
        return snap.get("prompt_end") is not None if snap.get("exact") else state_at(snap) == len(point[0])

    def best(self, prompt, principal, index):
        """Gemma 4 SM70's lookup, where an exact end also serves a prompt continuing it (``_resume_at``)."""

        def accept(found):
            ids, meta = found[0]["points"][found[1]]
            return not meta["exact"] or prompt[len(ids)] == meta["prompt_end"]["token"]

        found = index.longest(prompt, self._points(principal), accept, minimum=1)
        return None if found is None else found[1]

    @staticmethod
    def _snap(meta, sid) -> dict:
        snap = _gemma_host.HostTier._snap(meta, sid)
        if meta["exact"]:                    # the snapshot holds the end's state (``PrefixOwner.keep_end``)
            snap.update(at=meta["prompt_end"]["pos"], next=meta["prompt_end"]["token"])
        return snap


# ---------------------------------------------------------------------------------------------- every rank: copies
class SlotState:
    """One rank's prefix copies over ``target`` (its pool pages, rings, C2 partials, Engram history) and the host
    tier's pinned ``slab``. Snapshot ``sid`` occupies pool pages owned under the key ("snap", sid)."""

    def __init__(self, target, slab=None, *, gather=None, persist=None, rank: int = 0, shared: bool = False) -> None:
        self.target, self.pool, self.slab = target, target.pool, slab
        # ``shared``: the slab is one copy every rank maps (``HostArena.shared``). The rows and snapshots are the
        # same bytes on every rank (rank-replicated state; measured on a serving tier), so rank 0 alone writes
        # them and every rank reads them. Its writes and the other ranks' reads run on different devices'
        # streams, so ``_settle`` ends each spill and restore with one collective.
        self.rank, self.shared = rank, shared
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
        return torch.tensor(pages, dtype=torch.long).to(self.pool.cache.device, non_blocking=True)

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
        if _capturing():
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
        """Write this rank's arena image of generation ``gen``; ids: n runs, the runs' (first block, blocks) pairs,
        then the kept entry and extent ids. Every rank's outcome is agreed; returns whether all succeeded."""
        failure = None
        try:
            n = ids[0]
            runs = [[ids[1 + 2 * i], ids[2 + 2 * i]] for i in range(n)]
            keep = set(ids[1 + 2 * n:])
            if torch.cuda.is_available():
                torch.cuda.synchronize()             # the spills' device-to-host copies are complete
            self.persist.write_rank(gen, self.slab, runs,
                                    {k: v for k, v in self.host_layout.items() if k in keep},
                                    {k: v for k, v in self.host_extents.items() if k in keep})
        except Exception as error:                   # every failure still reaches the vote (no rank left waiting)
            failure = error
            print(f"[tensorfold] DeepSeek-V4.1 SM70: writing this rank's KV image failed: "
                  f"{type(error).__name__}: {error}", flush=True)
        return all(ok for ok, in self.gather([int(failure is None)]))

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

    def _where(self, slot: int, per: int, lo: int, hi: int):
        k = torch.arange(lo, hi, dtype=torch.long)
        table = torch.tensor(self.pool.owned[slot], dtype=torch.long)
        device = self.pool.cache.device
        return table[k // per].to(device, non_blocking=True), (k % per).to(device, non_blocking=True)

    def _put(self, at: int, tensor: torch.Tensor) -> int:
        size = tensor.numel()
        self.slab[at:at + size].view(tensor.shape).copy_(tensor, non_blocking=True)
        return at + size

    @property
    def _writes(self) -> bool:
        """Whether this rank copies a spill's bytes into the slab (the one-copy tier: rank 0 only)."""
        return not self.shared or self.rank == 0

    def _settle(self) -> None:
        """The one-copy tier, after a spill's or a restore's copies were issued: one collective every rank reads
        on the host. A rank's part in it runs on its stream after its own copies, and no rank's completes before
        every rank's part ran, so when it returns rank 0's device-to-host copies of a spill are in the shared
        pages (a later restore on any rank reads them) and every rank's host-to-device copies of a restore are
        done (a later spill that reuses those blocks cannot overwrite them first)."""
        if self.shared:
            self.gather([0])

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
            for view, per, lo, hi in self._segments(first, end):
                offsets.append(at)
                if hi > lo and self._writes:
                    pages, rows = self._where(slot, per, lo, hi)
                    at = self._put(at, view[pages, rows])
                elif hi > lo:
                    at += (hi - lo) * view.shape[2]          # rank 0 wrote these bytes of the one copy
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
        self._settle()

    def hrestore(self, hid: int, slot: int, copies: int, pairs: int, ids) -> None:
        """Host entry ``hid`` -> slot: ids holds ``pairs`` (entry snapshot index, new snapshot id) pairs, then
        ``copies`` (extent id, first position, end position) row copies."""
        regions = self.host_layout[hid]
        device = self.pool.cache.device
        for xid, lo, hi in zip(ids[2 * pairs::3], ids[2 * pairs + 1::3], ids[2 * pairs + 2::3]):
            first, offsets = self.host_extents[xid]
            for (view, per, r0, r1), (_v, _p, base, _e), at in zip(self._segments(lo, hi), self._segments(first, lo),
                                                                    offsets):
                if r1 > r0:
                    size = view.shape[2]
                    start = at + (r0 - base) * size
                    rows = self.slab[start:start + (r1 - r0) * size].view(r1 - r0, size)
                    pages, index = self._where(slot, per, r0, r1)
                    view[pages, index] = rows.to(device, non_blocking=True)
        for k, sid in zip(ids[0:2 * pairs:2], ids[1:2 * pairs:2]):
            at, pos = regions[k]
            pages = self.pool.attach(("snap", sid), self.pages * BLOCK)
            data = self.slab[at:at + self.snap_bytes].to(device, non_blocking=True)
            self.pool.cache[self._index(pages)] = data.view(self.pages, -1)
            self.snaps[sid] = pos
        self._settle()
