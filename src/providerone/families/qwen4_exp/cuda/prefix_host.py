"""Host-RAM tier for the automatic prefix cache: spill kept prompt points instead of dropping them.

The concurrent decoder keeps prompt points (``MultiDecoder.kept``: ids, slot State, snapshot, MTP tail) in idle
full-window slots. When value-based eviction drops a point (its slot is reused, it falls past ``keep``, or a resume
in place rewrites it), ``spill`` copies that slot's committed rows below the point and the point's complete snapshot
into a bounded, pinned per-rank host slab. Rows the slab already holds for the slot's current history (an earlier
point of the same chain, the entry it was restored from, the chain it was forked from) are not copied again: a spill
stores only the rows past them as a row extent that references them, so a conversation spilled point by point, turn
by turn, holds each row once. ``restore`` copies them back into a free slot whose unique-history page
ownership is identical (same slot residue for KV owners and the same indexer owner of every layer), so every rank
copies only its own pages: no collective, and the restored rows and snapshot are bit-identical to the VRAM-resident
point (the request then runs exactly as a resume of that point would).

Determinism across tensor-parallel ranks: every decision here is a pure function of the replicated kept tables, the
request and rank-identical byte counts (rows from the page placement; each point shape's size agreed once by an
all-gather), so all ranks hold the same entries in the same blocks.
The cache key is the ordered token IDs, the request principal (FIFO), and the State ``kv_identity`` (model KV format,
history/indexer layout, logical context); the process's weights, prefix policy and tokenizer are fixed for its
lifetime. Memory: one pinned slab of ``capacity`` bytes per rank, allocated at startup and charged to the host
commitment; entries take fixed blocks, so allocation never fails once admitted.

Persistence (``--kv-persist-dir``, ``cuda.kv_persist``): at a graceful shutdown every rank spills its kept points and
``export``s this tier: the replicated table (entries, row extents, blocks, values; rank 0 writes it, every rank reads
it back) and the rank's own tables (each point's packed snapshot and each extent's runs as slab regions, with the
State ``kv_identity`` and owner class they were spilled under), written beside the rank's slab blocks. At the next
startup ``decode`` checks a restored image against this rank's States (every region where and as this geometry stores
it) before the restore's last vote, and ``adopt`` installs it: entries, extents, order, values and blocks as they were,
so a restore from a persisted entry copies the same bytes into a slot as the live tier would have. A State
``kv_identity``'s coordinate-profile marker is the one part that is not stored (``_portable``): it names the process's
resident coordinate activation, a fresh nonce every startup that no stored byte depends on; a restored entry and its
snapshots take the matching slot's own.

On by default (``DEFAULT_BYTES`` across the ranks, at most a quarter of MemAvailable; ``--prefix-host-bytes 0``
disables; a default slab that cannot be pinned starts without the tier): a repeated or extended prompt restores in
milliseconds instead of seconds (11.4K tokens: 0.16 s against 3.8 s cold). Under a stream of unique prompts every
eviction spills and nothing is restored, which measured about -0.9% prefill and -0.8..-1.9% decode (trimmed
geomeans) on the 8xV100 production fastbench before shared rows (coordinator time ~3 ms/spill): the cost is the
device-to-host traffic per spill (~48 MB/rank then), mostly recurrent snapshots.

Cost model (SC117, Q4 KV, TP8): restoring n tokens copies about 1 KiB/token/rank plus a ~14.6 MB recurrent snapshot
per point over PCIe (~12 GB/s), about 1.2 ms + 85 ns/token, against ~364 us/token of prefill: any point a request can
use beyond its best VRAM point by ``MIN_GAIN`` tokens is restored, and so is an exact repeat's end that no VRAM point
reaches (``prefixes._restore_host``, ``HostPrefixTier.exact_repeat_below_min_gain``).
"""

from __future__ import annotations

import base64
import contextlib
import copy
import math
import time

import numpy as np
import torch

BLOCK_BYTES = 1 << 21        # fixed allocation unit of the pinned slab
DEFAULT_BYTES = 64 << 30     # all ranks together when --prefix-host-bytes is unset (capped at MemAvailable / 4)
# Version of the stored representation of this tier (``--kv-persist-dir``: a persisted image restores only under the
# same value; the engine's identity, ``FlashNextEngine._kv_identity``, names it). Bump it whenever a change alters what
# a stored byte or table means without changing the State ``kv_identity`` (which names the KV pair codec, working
# policy, history layout and logical context): a cache tensor's row layout or codec rows (``_cache_tensors``), the
# extent run order (``_copy_rows``), the snapshot packing (``_pack``: order and tensor regions), the GatedDeltaNet
# recurrent/conv state, PLE tail or compact-indexer tail layout a snapshot holds, or the MTP tail. The source
# revision is deliberately not part of the identity, so deploys keep their images.
KV_FORMAT = 1
# The State ``kv_identity`` part naming the resident coordinate activation of a bound position profile
# (``FlashNextEngine._bind_coordinate_profile``): a namespace hashed from a fresh rank-0 nonce at every startup, so
# that in-process coordinate frames and retained state never cross activations; not a content certificate. Nothing a
# slot stores depends on it (State snapshots and compact-indexer tails hold positions, not the identity), and what the
# activation binds (checkpoint, KV codec, numerics, position profile) is in the rest of the State identity and the
# engine's image identity. An image therefore stores it as None and a restore binds the slot's current activation.
_ACTIVATION = "coordinate-profile-v1"


def default_bytes() -> int:
    """The tier's size across the ranks when ``--prefix-host-bytes`` is unset: ``DEFAULT_BYTES``, at most a quarter
    of the host's MemAvailable (0, the tier off, when /proc/meminfo is unreadable)."""
    from providerone.cuda.capacity import _meminfo

    memory = _meminfo()
    return 0 if memory is None else min(DEFAULT_BYTES, memory["MemAvailable"] // 4)


def pin_agreed(allocate, gather_ok, per_rank: int, *, explicit: bool, requested: int, rank: int, lane: str = ""):
    """``allocate()`` (pins this rank's slab or tier), then one collective ``gather_ok(ok)`` -> every rank's flag,
    called exactly once on every rank whatever happened here. Returns the allocation, or None on every rank when any
    rank's pinning was refused (cudaHostAlloc: host memory/locking limits): an explicit size then fails startup, the
    default serves without the tier."""
    failure = None
    try:
        allocated = allocate()
    except RuntimeError as error:
        allocated, failure = None, error
    refused = [r for r, ok in enumerate(gather_ok(failure is None)) if not ok]
    if not refused:
        return allocated
    message = (f"pinning the {per_rank} B/rank host prefix tier failed on rank(s) "
               f"{refused}" + ("" if failure is None else f": {failure}"))
    if explicit:
        raise RuntimeError(f"--prefix-host-bytes {requested}: {message}") from failure
    if rank == 0:
        print(f"[providerone] {lane}{message}; serving without the host prefix tier "
              "(--prefix-host-bytes sets it explicitly)", flush=True)
    return None


def pinned_slab_bytes(per_rank: int, block: int = BLOCK_BYTES) -> int:
    """The largest per-rank slab not above ``per_rank`` that pinning allocates exactly, or 0 below one block.

    PyTorch's pinned (CachingHostAllocator) allocation rounds every request up to a power of two (torch 2.16:
    pinned_max_round_threshold and pinned_max_cached_size are unbounded by default), so a 6 GiB request pins 8 GiB.
    A power-of-two slab (``block`` is one) keeps the pinned bytes equal to the bytes the host budget charges.
    """
    if type(per_rank) is not int or per_rank < block:
        return 0
    return 1 << (per_rank.bit_length() - 1)
MAX_CHAIN = 4                # row extents a restore reads at most (``_base`` merges longer chains)
MIN_GAIN = 64                # tokens a host point must save beyond the best VRAM point (~23 ms of prefill)


class _Region:
    """A byte range of an entry's blocks, laid out sequentially; copies split at block boundaries."""

    __slots__ = ("dtype", "nbytes", "offset", "shape")

    def __init__(self, offset, nbytes, dtype, shape):
        self.offset, self.nbytes, self.dtype, self.shape = offset, nbytes, dtype, shape


def _bytes_of(tensor):
    return tensor.reshape(-1).view(torch.uint8)


def await_spill(st):
    """Order a slot's next write after a pending spill of its rows (a GPU-side wait, no host sync)."""
    ready = getattr(st, "host_spill_ready", None)
    if ready is not None:
        torch.cuda.current_stream().wait_event(ready)
        st.host_spill_ready = None


class HostPrefixTier:
    """One rank's pinned host slab and the rank-replicated host entry table."""

    # ``prefixes._restore_host`` restores an exact repeat's end only this tier holds even when it saves fewer than
    # ``MIN_GAIN`` tokens over the best VRAM point: the end's logits, no prompt row (live F1 on 8xV100 passes with it).
    exact_repeat_below_min_gain = True

    def __init__(self, capacity_bytes: int, *, device, comm=None, block_bytes: int = BLOCK_BYTES, pin: bool = True):
        if type(capacity_bytes) is not int or capacity_bytes < block_bytes:
            raise ValueError("a host prefix tier needs at least one block of explicit bytes")
        self.block_bytes = block_bytes
        self.blocks = capacity_bytes // block_bytes
        self.capacity = self.blocks * block_bytes
        self.slab = torch.empty(self.capacity, dtype=torch.uint8, pin_memory=pin)
        self.device = torch.device(device)
        # Spills copy on their own stream, after everything already queued on the coordinator's stream, so decode
        # and prefill keep running; a slot's next writer and a restore of the entry wait on the spill's event.
        self.stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self.free = list(range(self.blocks - 1, -1, -1))      # pop() hands out ascending blocks
        self.entries: list[dict] = []
        self.extents = 0                                      # live row extents (shared history rows)
        self.device, self.comm = torch.device(device), comm
        self.clock = 0.0
        self._point_bounds = {}
        self.counters = {"spills": 0, "spill_bytes": 0, "spill_skipped": 0, "restores": 0, "restore_bytes": 0,
                         "restored_tokens": 0, "evictions": 0, "lookups": 0, "hits": 0, "shared_bytes": 0,
                         "spill_seconds": 0.0}           # coordinator-thread time issuing spills (telemetry)

    @property
    def arena(self):
        """The slab as one fixed pinned chunk (``cuda.host_arena.HostArena``: what ``kv_persist`` reads and writes)."""
        from providerone.cuda.host_arena import HostArena

        return HostArena.of(self.slab)

    # ------------------------------------------------------------------------------------------------- layout
    def _views(self, blocks, offset, nbytes):
        """(slab view, start within the region) pieces covering ``nbytes`` at ``offset`` of the entry's blocks; a run
        of consecutive slab blocks is one piece (one copy)."""
        done = 0
        while done < nbytes:
            index, within = divmod(offset + done, self.block_bytes)
            last = index
            while last + 1 < len(blocks) and blocks[last + 1] == blocks[last] + 1 \
                    and (last + 1 - index) * self.block_bytes - within < nbytes - done:
                last += 1
            take = min(nbytes - done, (last + 1 - index) * self.block_bytes - within)
            start = blocks[index] * self.block_bytes + within
            yield self.slab[start:start + take], done
            done += take

    def _put(self, blocks, cursor, tensor):
        source = _bytes_of(tensor.contiguous())
        if self.stream is not None:
            # The copy reads this device memory on the side stream: keep it from reuse until that work is done.
            source.record_stream(self.stream)
        region = _Region(cursor[0], source.numel(), tensor.dtype, tuple(tensor.shape))
        for view, at in self._views(blocks, region.offset, region.nbytes):
            view.copy_(source[at:at + view.numel()], non_blocking=True)
        cursor[0] += region.nbytes
        return region

    def _get_into(self, blocks, region, target):
        if not target.is_contiguous():
            raise RuntimeError("host prefix restore targets must be contiguous cache rows")
        flat = _bytes_of(target)
        if flat.numel() != region.nbytes:
            raise RuntimeError("host prefix region differs from its restore target")
        for view, at in self._views(blocks, region.offset, region.nbytes):
            flat[at:at + view.numel()].copy_(view, non_blocking=True)

    def _get(self, blocks, region):
        target = torch.empty(region.shape, dtype=region.dtype, device=self.device)
        self._get_into(blocks, region, target)
        return target

    # ------------------------------------------------------------------------------------------- snapshots
    def _local(self, tensor):
        """A tensor on this rank's device, which the slab stores (others are host values, copied as such)."""
        return tensor.device.type == self.device.type and (
            self.device.index is None or tensor.device.index in (None, self.device.index))

    def _pack(self, blocks, cursor, value):
        """Deep structure of a snapshot with every tensor stored in the slab (device tensors only)."""
        if isinstance(value, torch.Tensor):
            if not self._local(value):
                return ("value", value.clone())
            return ("tensor", self._put(blocks, cursor, value))
        if isinstance(value, dict):
            return ("dict", {key: self._pack(blocks, cursor, item) for key, item in value.items()})
        if isinstance(value, tuple):
            return ("tuple", tuple(self._pack(blocks, cursor, item) for item in value))
        if isinstance(value, list):
            return ("list", [self._pack(blocks, cursor, item) for item in value])
        return ("value", copy.deepcopy(value))

    def _unpack(self, blocks, packed):
        kind, value = packed
        if kind == "tensor":
            return self._get(blocks, value)
        if kind == "dict":
            return {key: self._unpack(blocks, item) for key, item in value.items()}
        if kind == "tuple":
            return tuple(self._unpack(blocks, item) for item in value)
        if kind == "list":
            return [self._unpack(blocks, item) for item in value]
        return copy.deepcopy(value)

    def _tensor_bytes(self, value):
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size() if self._local(value) else 0
        if isinstance(value, dict):
            return sum(self._tensor_bytes(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return sum(self._tensor_bytes(item) for item in value)
        return 0

    # ------------------------------------------------------------------------------------------- history
    @staticmethod
    def _layers(st, rows, mtp_rows):
        layers = [(ordinal, st.kc[ordinal], st.pooled[ordinal], rows) for ordinal in range(len(st.kc))]
        if hasattr(st, "mtp_kc") and mtp_rows:
            layers.append((len(st.kc), st.mtp_kc, st.mtp_pooled, mtp_rows))
        return layers

    @staticmethod
    def _runs(cache, rows, page_tokens, first=0):
        """This rank's pages from page ``first`` below ``rows`` grouped into maximal runs contiguous in its arena:
        (arena offset, rows, ((page, rows), ...)). A rank packs its owned pages back to back, so with pages striped
        over the group (every fourth page per rank) a layer is still one run: one copy per tensor, not one per page."""
        runs = []
        for page in range(first, (rows + page_tokens - 1) // page_tokens):
            offset = cache.offsets[page]
            if offset < 0:
                continue
            count = min(page_tokens, rows - page * page_tokens)
            if runs and runs[-1][0] + runs[-1][1] == offset:
                runs[-1][1] += count
                runs[-1][2].append((page, count))
            else:
                runs.append([offset, count, [(page, count)]])
        return [(offset, count, tuple(pages)) for offset, count, pages in runs]

    @staticmethod
    def _targets(cache, pages):
        """(source row within the run, target arena offset, rows) copies placing a run's ``pages`` in ``cache``:
        consecutive pages whose target offsets are contiguous share one copy."""
        copies, at = [], 0
        for page, count in pages:
            offset = cache.offsets[page] if page < len(cache.offsets) else -1
            if offset < 0:
                raise RuntimeError("host prefix restore target lacks an owned history run")
            if copies and copies[-1][1] + copies[-1][2] == offset and copies[-1][0] + copies[-1][2] == at:
                copies[-1][2] += count
            else:
                copies.append([at, offset, count])
            at += count
        return copies

    @staticmethod
    def _cache_tensors(cache):
        tensors = [cache.k, cache.v]
        if cache.key_format.quantized:
            tensors.append(cache.ks)
        if cache.value_format.quantized:
            tensors.append(cache.vs)
        return tensors

    @staticmethod
    def owner_class(placement, slot, layers):
        """What decides which rank owns each page/pool of a slot: equal classes restore rank-locally."""
        return ((slot % placement.group_size, placement.degree)
                + tuple(placement.indexer_owner(slot, layer, include_mtp=layers > placement.target_layers)
                        for layer in range(layers)))

    @staticmethod
    def _history_bound(st, rows, mtp_rows, start=(0, 0)):
        """Bytes the largest rank copies for the rows from ``start`` (page-aligned (rows, MTP rows); at or past a
        layer's end: none of it) below these rows: the same on every rank, from the page placement alone."""
        placement = st.history_placement
        total = 0
        for ordinal, cache, pool, count in HostPrefixTier._layers(st, rows, mtp_rows):
            first = start[ordinal == len(st.kc)]
            if first >= count:
                continue
            row_bytes = sum(math.prod(tensor.shape[1:]) * tensor.element_size()
                            for tensor in HostPrefixTier._cache_tensors(cache))
            owned = max(placement.local_rows(st.history_slot, ordinal, count, rank)
                        - placement.local_rows(st.history_slot, ordinal, first, rank) for rank in range(placement.world))
            total += owned * row_bytes + (count // st.ratio - first // st.ratio) * pool.shape[-1] * pool.element_size()
        return total

    def _point_bound(self, point):
        """A point's snapshot/tail bytes: fixed-size tensors (recurrent state, rows, compact tails on their owner
        rank), so one all-gather per point shape agrees the largest rank's size; later spills reuse it."""
        local = self._tensor_bytes(point[2]) + self._tensor_bytes(point[3])
        key = ("prompt_end" in point[2], point[3] is None)
        bound = self._point_bounds.get(key)
        if bound is None:
            bound = self._agree(local)
            self._point_bounds[key] = bound
        elif local > bound:
            raise RuntimeError("host prefix point outgrew its rank-agreed size")
        return bound

    # ------------------------------------------------------------------------------------------- policy
    def _value(self, entry):
        """GreedyDual-Size-Frequency: recency (clock at last use) + uses x tokens saved per block held. An entry holds
        its snapshot blocks and an equal share of every row extent its restore reads (shared rows split their cost)."""
        held = len(entry["blocks"])
        extent = entry["extent"]
        while extent is not None:
            held += len(extent["blocks"]) / extent["users"]
            extent = extent["parent"]
        return entry["used"] + entry["uses"] * max(len(point[0]) for point in entry["points"]) / max(held, 1)

    def _evict_one(self):
        victim = min(self.entries, key=self._value)
        self.clock = max(self.clock, self._value(victim))
        self.entries = [entry for entry in self.entries if entry is not victim]
        self.free.extend(reversed(victim["blocks"]))
        extent = victim["extent"]
        while extent is not None:
            extent["users"] -= 1
            extent = extent["parent"]
        self._release(victim["extent"])
        self.counters["evictions"] += 1

    def _release(self, extent):
        """Drop one reference to ``extent``: unreferenced, it frees its blocks and its own reference to its parent."""
        while extent is not None:
            extent["refs"] -= 1
            if extent["refs"]:
                return
            extent["alive"] = False
            self.free.extend(reversed(extent["blocks"]))
            self.extents -= 1
            extent = extent["parent"]

    @staticmethod
    def _chain_blocks(extent):
        blocks = 0
        while extent is not None:
            blocks += len(extent["blocks"])
            extent = extent["parent"]
        return blocks

    def _agree(self, local_bytes):
        comm = self.comm
        if comm is None or comm.world == 1:
            return local_bytes
        from providerone.cuda.capacity import gather_ints

        return max(row[0] for row in gather_ints(torch, comm.all_gather, [local_bytes], world=comm.world))

    # ------------------------------------------------------------------------------------------- shared rows
    # A spill stores a slot's history rows as a row extent: its rows from ``start`` (rows, MTP rows; page-aligned,
    # or ``end`` in a dimension it holds none of) below ``end``, the rows below ``start`` coming from its parent's
    # chain. An extent's chain (each extent's rows below the next one's start) equals the slot's rows below ``end``
    # when it was spilled. ``st.host_rows`` records which chain the slot's rows still equal, below which rows, for one
    # admission generation of the slot: every admission begins a new one, and ``prefixes`` carries the record only
    # where the rows stay (a resume in place, a fork's copied rows, a restore), truncated where the request writes.
    # A later spill of the slot copies only the rows past it; an entry restores its chain below its own rows.
    def _owner_class_of(self, st):
        return self.owner_class(st.history_placement, st.history_slot, len(st.kc) + hasattr(st, "mtp_kc"))

    def held(self, st):
        """(extent, rows, MTP rows): the host chain ``st``'s rows equal below those rows in its current admission
        generation, or None."""
        stamp = getattr(st, "host_rows", None)
        if stamp is None:
            return None
        tier, extent, rows, mtp_rows, generation = stamp
        if tier is not self or generation != st.slot_generation or not extent["alive"]:
            return None
        return extent, rows, mtp_rows

    def hold(self, st, held, rows=None, mtp_rows=None):
        """Record that ``st``'s rows equal ``held`` (``held``'s rows, cut to ``rows``/``mtp_rows`` when given: where
        the slot's next request writes) for its current generation; None, or another page ownership, clears it."""
        if held is None:
            st.host_rows = None
            return
        extent, have, have_mtp = held
        rows = have if rows is None else min(rows, have)
        mtp_rows = have_mtp if mtp_rows is None else min(mtp_rows, have_mtp)
        if extent["kv_identity"] != st.kv_identity or extent["class"] != self._owner_class_of(st):
            st.host_rows = None
            return
        while extent is not None and extent["start"][0] >= rows and extent["start"][1] >= mtp_rows:
            extent = extent["parent"]                   # it holds nothing below the rows that stay
        st.host_rows = None if extent is None else (self, extent, rows, mtp_rows, st.slot_generation)

    @staticmethod
    def _parts(extent, upto, weights):
        """Layer-weighted rows ``extent`` stores below ``upto`` and at or past it."""
        below = past = 0
        for first, end, limit, weight in zip(extent["start"], extent["end"], upto, weights):
            below += max(0, min(end, limit) - first) * weight
            past += max(0, end - max(first, limit)) * weight
        return below, past

    def _base(self, st, ids, rows, mtp_rows):
        """What a spill of ``st``'s rows below (rows, MTP rows) builds on: (extent or None for a new root, start), or
        (extent, None) when that extent's chain already holds them (a reference, nothing copied). An extent whose
        stored rows are mostly past what this spill can use is not built on (nor referenced): its part this spill
        needs is copied again instead, so shared rows never pin more unusable rows than they save."""
        held = self.held(st)
        if held is None:
            return None, (0, 0)
        extent, have, have_mtp = held
        common = min(len(extent["ids"]), len(ids), have)
        if extent["ids"][:common] != ids[:common]:
            raise RuntimeError("a slot's history changed within one admission generation: its host rows are stale")
        need, weights = (rows, mtp_rows), (len(st.kc), 1)
        if rows <= have and mtp_rows <= have_mtp:
            while extent["parent"] is not None and extent["start"][0] >= rows and extent["start"][1] >= mtp_rows:
                extent = extent["parent"]
            below, past = self._parts(extent, need, weights)
            if past <= below:
                return extent, None
            base, valid = extent["parent"], tuple(min(first, n) for first, n in zip(extent["start"], need))
        else:
            below, past = self._parts(extent, (have, have_mtp), weights)
            if past > below:
                base, valid = extent["parent"], (min(extent["start"][0], have), min(extent["start"][1], have_mtp))
            else:
                base, valid = extent, (have, have_mtp)
        if base is None:
            valid = (0, 0)
        align = math.lcm(st.history_placement.page_tokens, st.ratio)
        start = tuple(n if n <= v else v // align * align for n, v in zip(need, valid))
        # A restore copies once per extent of its chain: this extent takes in every base extent no larger than what
        # it copies (and its base past MAX_CHAIN), so chains stay logarithmic in their spills and each row is copied
        # again only a logarithmic number of times as they merge.
        while base is not None and base["parent"] is not None and (
                base["depth"] >= MAX_CHAIN or start[0] - base["start"][0] <= rows - start[0]):
            start = tuple(min(first, own) for first, own in zip(start, base["start"]))
            base = base["parent"]
        return base, start

    def _copy_rows(self, st, rows, mtp_rows, start, parent, blocks):
        """Queue the copies of ``st``'s rows from ``start`` below (rows, MTP rows) into ``blocks``: a new extent."""
        cursor = [0]
        placement = st.history_placement
        layers = []
        for ordinal, cache, pool, count in self._layers(st, rows, mtp_rows):
            first = start[ordinal == len(st.kc)]
            if first >= count:
                continue
            runs = []
            for offset, length, pages in self._runs(cache, count, placement.page_tokens, first // placement.page_tokens):
                runs.append((pages, [self._put(blocks, cursor, tensor[offset:offset + length])
                                     for tensor in self._cache_tensors(cache)]))
            pooled = None
            if st.history_rank == placement.indexer_owner(st.history_slot, ordinal,
                                                          include_mtp=hasattr(st, "mtp_kc")):
                pooled = self._put(blocks, cursor, pool[first // st.ratio:count // st.ratio])
            layers.append((ordinal, first, count, tuple(cache.owners[:(count + placement.page_tokens - 1)
                                                                     // placement.page_tokens]), runs, pooled))
        if cursor[0] > len(blocks) * self.block_bytes:
            raise RuntimeError("host prefix spill exceeded its rank-agreed allocation")
        self.extents += 1
        return {"parent": parent, "start": start, "end": (rows, mtp_rows), "blocks": blocks, "layers": layers,
                "depth": 1 if parent is None else parent["depth"] + 1, "refs": 1, "users": 0, "alive": True, "kv_identity": st.kv_identity, "class": self._owner_class_of(st)}

    # ------------------------------------------------------------------------------------------- spill
    def spill(self, points, principal):
        """Copy one slot's kept ``points`` [(ids, State, snapshot, tail)] before the decoder drops them.

        Called at the same ordered point on every rank. A point whose ids and principal an entry already holds is
        not copied again (its use is counted); the rest share one copy of the slot's rows below the longest point,
        past the rows the host already holds for this slot (``held``).
        """
        began = time.perf_counter()
        try:
            self._spill(points, principal)
        finally:
            self.counters["spill_seconds"] += time.perf_counter() - began

    def _spill(self, points, principal):
        fresh = []
        for point in points:
            same = next((entry for entry in self.entries if entry["principal"] == principal
                         and any(old[0] == point[0] for old in entry["points"])), None)
            if same is None:
                fresh.append(point)
            else:
                same["uses"] += 1
                same["used"] = self.clock
        if not fresh:
            return
        st = fresh[0][1]
        rows = max(max(point[2]["pos"], point[2].get("prompt_end", {}).get("state", {}).get("pos", 0))
                   for point in fresh)
        mtp_rows = max(max(point[2]["mtp_len"], point[2].get("prompt_end", {}).get("state", {}).get("mtp_len", 0))
                       for point in fresh)
        for reader in tuple(st.history_native_readers):
            reader.wait_native_reuse()
        # Rank-identical without a per-spill collective: rows from the placement, points from agreed sizes, the
        # base from the replicated host tables and slot generations.
        ids = max((point[0] for point in fresh), key=len)
        base, start = self._base(st, ids, rows, mtp_rows)
        full = self._history_bound(st, rows, mtp_rows)
        row_need = 0 if start is None else full if base is None else self._history_bound(st, rows, mtp_rows, start)
        point_need = sum(self._point_bound(point) for point in fresh)
        row_blocks, point_blocks = -(-row_need // self.block_bytes), -(-point_need // self.block_bytes)
        if base is not None:
            base["refs"] += 1                       # the new extent's (or entry's) reference: no eviction frees it
            if row_blocks + point_blocks > self.blocks - self._chain_blocks(base):
                self._release(base)                 # no room beside it: copy every row
                base, start, row_need = None, (0, 0), full
                row_blocks = -(-full // self.block_bytes)
        if row_blocks + point_blocks > self.blocks:
            self.counters["spill_skipped"] += 1
            return
        while len(self.free) < row_blocks + point_blocks:
            self._evict_one()
        extent_blocks = [self.free.pop() for _ in range(row_blocks)] if start is not None else []
        blocks = [self.free.pop() for _ in range(point_blocks)]
        context = contextlib.nullcontext()
        if self.stream is not None:
            # After the rows' writers and any queued restore that read these blocks (stream order).
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            context = torch.cuda.stream(self.stream)
        ready = rows_ready = None
        extent = base
        with context:
            if start is not None:
                extent = self._copy_rows(st, rows, mtp_rows, start, base, extent_blocks)
                extent["ids"] = list(ids)
                if self.stream is not None:
                    # The slot's own rows are read by now: its next writer waits only for these copies. The snapshots
                    # below are the kept points' own device copies (record_stream keeps them alive), not slot memory.
                    rows_ready = torch.cuda.Event()
                    rows_ready.record(self.stream)
            cursor = [0]
            packed = [(list(point[0]), self._pack(blocks, cursor, point[2]),
                       None if point[3] is None else self._pack(blocks, cursor, point[3])) for point in fresh]
            if self.stream is not None:
                ready = torch.cuda.Event()
                ready.record(self.stream)
        if cursor[0] > len(blocks) * self.block_bytes:
            raise RuntimeError("host prefix spill exceeded its rank-agreed allocation")
        if rows_ready is not None:
            st.host_spill_ready = rows_ready         # prefixes.slot_for: the slot's next writer waits on it
        if start is not None:
            st.host_rows = (self, extent, rows, mtp_rows, st.slot_generation)
        chain = extent
        while chain is not None:
            chain["users"] += 1
            chain = chain["parent"]
        # A restore waits on ``ready``: the chain's earlier extents were copied before it on the same stream.
        self.entries.append({"principal": principal, "points": packed, "blocks": blocks, "extent": extent,
                             "ready": ready, "point_bytes": point_need, "rows": rows, "mtp_rows": mtp_rows,
                             "kv_identity": st.kv_identity, "class": self._owner_class_of(st),
                             "used": self.clock, "uses": 1})
        self.counters["spills"] += 1
        self.counters["spill_bytes"] += row_need + point_need
        self.counters["shared_bytes"] += full - row_need

    # ------------------------------------------------------------------------------------------- lookup/restore
    def best(self, prompt, principal, index):
        """The (entry, point index) with the longest point the prompt extends (``index``: the owner's
        ``prefix_index``; ties: entry then point order), or None."""
        self.counters["lookups"] += 1
        points = [(point[0], (entry, i)) for entry in self.entries if entry["principal"] == principal
                  for i, point in enumerate(entry["points"])]
        found = index.longest(prompt, points, minimum=1)
        return None if found is None else found[1]

    def ends_with(self, entry, index, token) -> bool:
        """Whether ``entry``'s point ``index`` keeps its prompt's exact end and ``token`` is that prompt's last token
        (a prompt of the point's ids and ``token`` is its exact repeat: ``prefixes._resumed``)."""
        end = entry["points"][index][1][1].get("prompt_end")
        return end is not None and end[1]["token"] == ("value", token)

    def restorable(self, entry, st):
        return (st.kv_identity == entry["kv_identity"] and st.limit >= entry["rows"]
                and self._owner_class_of(st) == entry["class"])

    def restore(self, entry, index, st):
        """Copy ``entry``'s rows into the free, already admitted ``st`` and return (ids, snapshot, tail) on device."""
        for reader in tuple(st.history_native_readers):
            reader.wait_native_reuse()
        await_spill(st)
        if entry["ready"] is not None:
            torch.cuda.current_stream(self.device).wait_event(entry["ready"])
        rows, mtp_rows = entry["rows"], entry["mtp_rows"]
        caches = {ordinal: (cache, pool) for ordinal, cache, pool, _count in self._layers(st, rows, mtp_rows)}
        page_tokens = st.history_placement.page_tokens
        upto, moved = [rows, mtp_rows], 0
        extent = entry["extent"]
        while extent is not None:                   # each extent's rows below the next one's start: disjoint copies
            for ordinal, first, count, owners, runs, pooled in extent["layers"]:
                stop = min(count, upto[ordinal == len(st.kc)])
                if first >= stop:
                    continue
                cache, pool = caches[ordinal]
                pages = -(-stop // page_tokens)
                if tuple(cache.owners[:pages]) != owners[:pages]:
                    raise RuntimeError("host prefix restore target owns different history pages")
                tensors = self._cache_tensors(cache)
                for run, regions in runs:
                    total = regions[0].shape[0]                     # the run's rows
                    if run[-1][0] * page_tokens + run[-1][1] > stop:  # the restore ends inside this run
                        run = tuple((page, min(n, stop - page * page_tokens)) for page, n in run
                                    if page * page_tokens < stop)
                        if not run:
                            continue
                    for at, offset, length in self._targets(cache, run):
                        for tensor, region in zip(tensors, regions, strict=True):
                            row = region.nbytes // total
                            part = _Region(region.offset + at * row, length * row, region.dtype,
                                           (length, *region.shape[1:]))
                            self._get_into(extent["blocks"], part, tensor[offset:offset + length])
                            moved += part.nbytes
                low, high = first // st.ratio, stop // st.ratio
                if pooled is not None and high > low:
                    row = pooled.nbytes // pooled.shape[0]
                    part = _Region(pooled.offset, (high - low) * row, pooled.dtype, (high - low, *pooled.shape[1:]))
                    self._get_into(extent["blocks"], part, pool[low:high])
                    moved += part.nbytes
            upto = [min(upto[0], extent["start"][0]), min(upto[1], extent["start"][1])]
            extent = extent["parent"]
        st.host_rows = None if entry["extent"] is None else (self, entry["extent"], rows, mtp_rows, st.slot_generation)
        ids, snap, tail = entry["points"][index]
        entry["uses"] += 1
        entry["used"] = self.clock
        self.counters["hits"] += 1
        self.counters["restores"] += 1
        self.counters["restored_tokens"] += len(ids)
        self.counters["restore_bytes"] += moved + entry["point_bytes"]
        blocks = entry["blocks"]
        return list(ids), self._unpack(blocks, snap), None if tail is None else self._unpack(blocks, tail)

    def record(self):
        return {"capacity_bytes_per_rank": self.capacity, "used_bytes_per_rank": (self.blocks - len(self.free))
                * self.block_bytes, "entries": len(self.entries), "extents": self.extents,
                "points": sum(len(entry["points"]) for entry in self.entries), **self.counters}

    # ------------------------------------------------------------------------------------------- persistence
    # (cuda.kv_persist): the replicated table as plain data (``meta``: rank 0 writes it, every rank reads it back) and
    # this rank's tables (``layout``: entry id -> its kv_identity, owner class, blocks and its points' packed snapshots
    # and tails; ``extents``: extent id -> (its first row, its kv_identity, owner class, blocks and per-layer runs)),
    # and back. A rank's own blocks must equal rank 0's table (the ranks' replicated allocations agreed).
    # Ids: extents 0..X-1 (parents first), entries X.. in the tier's order.
    def export(self, max_bytes: int):
        """The entries (most valuable first; ties in the tier's order) whose blocks and not yet chosen extent chains fit
        ``max_bytes`` per rank: (meta, merged block runs [[first, blocks]], their entry and extent ids, this rank's
        layout, this rank's extents). Every rank selects the same entries (a pure function of the replicated table)."""
        if self.block_bytes != BLOCK_BYTES:
            raise ValueError("a persisted host prefix image needs the tier's standard 2 MiB blocks")
        chosen, extents, used = set(), {}, 0
        for entry in sorted(self.entries, key=self._value, reverse=True):
            new, extent = [], entry["extent"]
            while extent is not None and id(extent) not in extents:
                new.append(extent)
                extent = extent["parent"]
            cost = (len(entry["blocks"]) + sum(len(x["blocks"]) for x in new)) * self.block_bytes
            if used + cost > max_bytes:
                continue
            used += cost
            chosen.add(id(entry))
            extents.update((id(x), x) for x in new)
        entries = [entry for entry in self.entries if id(entry) in chosen]
        ordered = sorted(extents.values(), key=lambda x: x["depth"])           # parents first
        xid = {id(x): i for i, x in enumerate(ordered)}
        base = len(ordered)

        def ref(extent):
            return None if extent is None else xid[id(extent)]

        meta = {"clock": self.clock,
                "extents": [{"xid": xid[id(x)], "parent": ref(x["parent"]), "start": list(x["start"]),
                             "end": list(x["end"]), "blocks": list(x["blocks"]), "depth": x["depth"], "ids": x["ids"]}
                            for x in ordered],
                "entries": [{"hid": base + i, "principal": e["principal"], "blocks": list(e["blocks"]),
                             "extent": ref(e["extent"]), "rows": e["rows"], "mtp_rows": e["mtp_rows"],
                             "point_bytes": e["point_bytes"], "used": e["used"], "uses": e["uses"],
                             "points": [[ids, {}] for ids, _snap, _tail in e["points"]]}
                            for i, e in enumerate(entries)]}
        layout = {base + i: {"kv_identity": _plain_out(_portable(e["kv_identity"])), "class": _plain_out(e["class"]),
                             "blocks": list(e["blocks"]),
                             "points": [[_packed_out(_portable_snapshot(snap)), None if tail is None else _packed_out(tail)]
                                        for _ids, snap, tail in e["points"]]}
                  for i, e in enumerate(entries)}
        rows = {xid[id(x)]: (x["start"][0], {
                    "kv_identity": _plain_out(_portable(x["kv_identity"])), "class": _plain_out(x["class"]),
                    "blocks": list(x["blocks"]), "layers": [[ordinal, first, count, list(owners),
                                [[[list(page) for page in pages], [_region_out(r) for r in regions]]
                                 for pages, regions in runs], None if pooled is None else _region_out(pooled)]
                               for ordinal, first, count, owners, runs, pooled in x["layers"]]})
                for x in ordered}
        runs: list = []                         # one fixed slab: adjacent blocks merge
        for block in sorted(b for owner in (*entries, *ordered) for b in owner["blocks"]):
            if runs and runs[-1][0] + runs[-1][1] == block:
                runs[-1][1] += 1
            else:
                runs.append([block, 1])
        return meta, runs, [base + i for i in range(len(entries))] + list(range(base)), layout, rows

    @staticmethod
    def template(st) -> dict:
        """What this rank's slots store, as ``decode`` checks a restored image against it: each cache layer's (dtype,
        row shape) per tensor and its pool's, the page and pooling geometry, and the snapshot's recurrent tensors."""
        layers = {}
        for ordinal, cache, pool, _rows in HostPrefixTier._layers(st, 1, 1):
            layers[ordinal] = ([(t.dtype, tuple(t.shape[1:])) for t in HostPrefixTier._cache_tensors(cache)],
                               (pool.dtype, tuple(pool.shape[1:])))
        snapshot = {}
        for name in ("rec", "conv", "ple_tail"):
            tensor = getattr(st, name, None)
            if name == "rec" and tensor is not None:
                tensor = tensor[0]                       # the committed recurrent state (State.snapshot)
            if isinstance(tensor, torch.Tensor):
                snapshot[name] = (tensor.dtype, tuple(tensor.shape))
        return {"layers": layers, "target": len(st.kc), "page_tokens": st.history_placement.page_tokens,
                "ratio": st.ratio, "world": st.history_placement.world, "snapshot": snapshot}

    def decode(self, meta, layout, extents, states):
        """A restored image (``export``'s meta, with ``kv_persist``'s compact token ids, and this rank's stored
        tables) as the tier's own entries and extents ({id: entry}, {id: extent}), checked against this tier and the
        decoder's ``states`` before anything is adopted: ids, references and blocks consistent (every extent referenced,
        no block held twice, every block inside the slab), rows within the slots' capacity, every slab region where and
        as this rank's geometry (``template``) stores it, and each entry's kv_identity one of the States'. Raises
        ValueError (the restore's vote then discards the image on every rank)."""
        try:
            return self._decode(meta, layout, extents, states)
        except (AttributeError, IndexError, KeyError, TypeError, OverflowError) as error:
            raise ValueError(f"a persisted host prefix table is malformed ({type(error).__name__})") from error

    def _decode(self, meta, layout, extents, states):
        identities = []                     # the slots' distinct KV identities (equality, not hashing)
        for st in states:
            if all(known != st.kv_identity for known in identities):
                identities.append(st.kv_identity)
        template = self.template(states[0])
        capacity = max(st.limit for st in states)      # the largest resident window a restore may target
        taken: set = set()

        def ints(*values, top=None):
            return all(type(v) is int and 0 <= v and (top is None or v <= top) for v in values)

        def blocks_of(value):
            if type(value) is not list or any(type(b) is not int or not 0 <= b < self.blocks for b in value) \
                    or len(set(value)) != len(value) or taken.intersection(value):
                raise ValueError("a persisted host prefix block list is malformed or shared")
            taken.update(value)
            return list(value)

        def identity_of(record):
            kv_identity, owner = _plain_in(record["kv_identity"]), _plain_in(record["class"])
            same = [known for known in identities if _portable(known) == _portable(kv_identity)]
            if not same:
                raise ValueError("a persisted host prefix entry's KV identity matches no slot of this decoder")
            if type(owner) is not tuple or not all(type(v) is int for v in owner):
                raise ValueError("a persisted host prefix owner class is malformed")
            return same[0], owner

        clock = meta["clock"]
        if type(clock) not in (int, float) or not math.isfinite(clock) or clock < 0:
            raise ValueError("a persisted host prefix clock is malformed")
        if set(extents) != set(range(len(meta["extents"]))):
            raise ValueError("a persisted host prefix image's extents differ from its table")
        built: dict = {}
        for i, x in enumerate(meta["extents"]):
            parent, start, end = x["parent"], tuple(x["start"]), tuple(x["end"])
            if (x["xid"] != i or parent is not None and (type(parent) is not int or not 0 <= parent < i)
                    or len(start) != 2 or len(end) != 2 or not ints(*start, *end, top=capacity)
                    or any(a > b for a, b in zip(start, end))
                    or x["depth"] != (1 if parent is None else built[parent]["depth"] + 1)):
                raise ValueError("a persisted host prefix extent is malformed")
            first, rank_table = extents[i]
            if first != start[0] or rank_table["blocks"] != x["blocks"]:
                raise ValueError("a persisted host prefix extent differs from its rank table")
            kv_identity, owner = identity_of(rank_table)
            blocks = blocks_of(x["blocks"])
            cursor = [0]
            layers = [self._decode_layer(layer, start, end, template, cursor) for layer in rank_table["layers"]]
            ordinals = [layer[0] for layer in layers]
            if ordinals != sorted(set(ordinals)) or cursor[0] > len(blocks) * self.block_bytes:
                raise ValueError("a persisted host prefix extent's layers are malformed or exceed its blocks")
            built[i] = {"parent": None if parent is None else built[parent], "start": start, "end": end,
                        "blocks": blocks, "layers": layers, "depth": x["depth"], "refs": 0, "users": 0, "alive": True,
                        "kv_identity": kv_identity, "class": owner, "ids": list(x["ids"])}
            if parent is not None:
                built[parent]["refs"] += 1
        base = len(built)
        hids = [e["hid"] for e in meta["entries"]]
        if hids != list(range(base, base + len(hids))) or set(layout) != set(hids):
            raise ValueError("a persisted host prefix image's entries differ from its table")
        entries = {}
        for e in meta["entries"]:
            hid, principal, extent, rows, mtp_rows = e["hid"], e["principal"], e["extent"], e["rows"], e["mtp_rows"]
            point_bytes, used, uses = e["point_bytes"], e["used"], e["uses"]
            if (principal is not None and (type(principal) is not str or not principal)
                    or extent is not None and (type(extent) is not int or not 0 <= extent < base)
                    or not ints(rows, mtp_rows, top=capacity) or not ints(uses, point_bytes)
                    or type(used) not in (int, float) or not math.isfinite(used) or not e["points"]):
                raise ValueError("a persisted host prefix entry is malformed")
            blocks = blocks_of(e["blocks"])
            if point_bytes > len(blocks) * self.block_bytes:
                raise ValueError("a persisted host prefix entry's points exceed its blocks")
            rank_table = layout[hid]
            kv_identity, owner = identity_of(rank_table)
            if len(rank_table["points"]) != len(e["points"]) or rank_table["blocks"] != e["blocks"]:
                raise ValueError("a persisted host prefix entry's points differ from its rank table")
            points, cursor = [], [0]
            for (ids, extra), (snap, tail) in zip(e["points"], rank_table["points"]):
                if extra != {} or len(ids) > capacity:
                    raise ValueError("a persisted host prefix point is malformed")
                snap = _packed_in(snap, cursor, point_bytes)
                tail = None if tail is None else _packed_in(tail, cursor, point_bytes)
                _check_snapshot(snap, rows, mtp_rows, template["snapshot"], kv_identity)
                points.append((list(ids), snap, tail))
            chain = None if extent is None else built[extent]
            entries[hid] = {"principal": principal, "points": points, "blocks": blocks, "extent": chain,
                            "ready": None, "point_bytes": point_bytes, "rows": rows, "mtp_rows": mtp_rows,
                            "kv_identity": kv_identity, "class": owner, "used": used, "uses": uses}
            if chain is not None:
                chain["refs"] += 1
            while chain is not None:
                chain["users"] += 1
                chain = chain["parent"]
        if any(not x["refs"] for x in built.values()):
            raise ValueError("a persisted host prefix extent has no referrer")
        return entries, built

    @staticmethod
    def _decode_layer(layer, start, end, template, cursor):
        """One extent layer of a rank table (``_copy_rows``' (ordinal, first, count, owners, runs, pooled)), checked
        against ``template``; its regions must follow ``cursor`` (the extent's blocks fill in order)."""
        ordinal, first, count, owners, runs, pooled = layer
        tensors, pool = template["layers"][ordinal]
        page, ratio = template["page_tokens"], template["ratio"]
        mtp = ordinal == template["target"]
        if (type(ordinal) is not int or type(first) is not int or type(count) is not int or first != start[mtp]
                or count != end[mtp] or not first < count):
            raise ValueError("a persisted host prefix extent layer is malformed")
        pages = -(-count // page)
        if len(owners) != pages or any(type(o) is not int or not 0 <= o < template["world"] for o in owners):
            raise ValueError("a persisted host prefix extent layer's owners are malformed")
        out, last = [], first // page - 1
        for run, regions in runs:
            run = tuple((p, n) for p, n in run)
            if not run or len(regions) != len(tensors):
                raise ValueError("a persisted host prefix extent run is malformed")
            for p, n in run:
                if type(p) is not int or type(n) is not int or not last < p < pages or not 0 < n <= page:
                    raise ValueError("a persisted host prefix extent run's pages are malformed")
                last = p
            rows = sum(n for _p, n in run)
            out.append((run, [_region_in(r, cursor, None, dtype, (rows, *shape))
                              for r, (dtype, shape) in zip(regions, tensors)]))
        if pooled is not None:
            pooled = _region_in(pooled, cursor, None, pool[0], (count // ratio - first // ratio, *pool[1]))
        return ordinal, first, count, tuple(owners), out, pooled

    def adopt(self, meta, entries, extents) -> None:
        """Install a decoded image (``decode``) into this empty tier: its entries in their order, extents, values,
        clock and blocks (the rest free, handed out in ascending order)."""
        if self.entries or self.extents or len(self.free) != self.blocks:
            raise RuntimeError("a restored host prefix table needs an empty tier")
        self.entries = [entries[e["hid"]] for e in meta["entries"]]
        self.extents = len(extents)
        self.clock = meta["clock"]
        taken = {b for owner in (*self.entries, *extents.values()) for b in owner["blocks"]}
        self.free = [b for b in range(self.blocks - 1, -1, -1) if b not in taken]


# ------------------------------------------------------------------------------------------------- image codecs
# JSON forms of the tier's packed points and regions. A region is [offset, bytes, dtype, shape]; a packed node is
# ["t", region] (a slab tensor), ["d", [[key, node]...]], ["u", [node...]] (tuple), ["l", [node...]] (list) or
# ["x", plain] (a value held outside the slab); a plain value is ["v", None/bool/int/float/str], ["u"|"l"|"d", ...]
# as above, ["n", dtype, item] (a NumPy scalar), ["a", dtype, shape, base64] (a NumPy array: the PLE n-gram history)
# or ["c", dtype, shape, base64] (a CPU tensor). Any other value refuses the export (nothing is published).
_DTYPES = ("bool", "uint8", "int8", "int16", "int32", "int64", "float16", "bfloat16", "float32", "float64")
_NUMPY = ("bool", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64", "float16", "float32",
          "float64")
_DEPTH = 16                     # nesting a restored node may have (a snapshot nests four levels)


def _dtype_name(dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _region_out(region):
    return [region.offset, region.nbytes, _dtype_name(region.dtype), list(region.shape)]


def _region_in(value, cursor, limit, dtype=None, shape=None):
    """A stored region as a ``_Region``: at ``cursor`` (regions fill their blocks in order, so it advances), of a
    known dtype (``dtype`` when given) and shape (``shape`` when given), its byte size that of its shape, ending
    within ``limit`` bytes when given."""
    at, nbytes, name, got = value
    if name not in _DTYPES or dtype is not None and name != _dtype_name(dtype):
        raise ValueError("a persisted host prefix region's dtype does not match this engine")
    kind = getattr(torch, name)
    if (type(got) is not list or any(type(n) is not int or n < 0 for n in got)
            or shape is not None and tuple(got) != tuple(shape)):
        raise ValueError("a persisted host prefix region's shape does not match this engine")
    if (type(at) is not int or at != cursor[0] or type(nbytes) is not int
            or nbytes != math.prod(got) * kind.itemsize or limit is not None and at + nbytes > limit):
        raise ValueError("a persisted host prefix region lies outside its blocks")
    cursor[0] += nbytes
    return _Region(at, nbytes, kind, tuple(got))


def _plain_out(value):
    if value is None or type(value) in (bool, int, str):
        return ["v", value]
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("a host prefix value is not a finite number")
        return ["v", value]
    if isinstance(value, tuple):
        return ["u", [_plain_out(v) for v in value]]
    if isinstance(value, list):
        return ["l", [_plain_out(v) for v in value]]
    if isinstance(value, dict):
        if any(type(k) is not str for k in value):
            raise ValueError("a host prefix value's dict keys are not strings")
        return ["d", [[k, _plain_out(v)] for k, v in value.items()]]
    if isinstance(value, np.generic) and value.dtype.name in _NUMPY:
        return ["n", value.dtype.name, value.item()]
    if isinstance(value, np.ndarray) and value.dtype.name in _NUMPY:
        data = np.ascontiguousarray(value).tobytes()
        return ["a", value.dtype.name, list(value.shape), base64.b64encode(data).decode("ascii")]
    if isinstance(value, torch.Tensor) and value.device.type == "cpu" and _dtype_name(value.dtype) in _DTYPES:
        data = value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        return ["c", _dtype_name(value.dtype), list(value.shape), base64.b64encode(data).decode("ascii")]
    raise ValueError(f"a host prefix value of type {type(value).__name__} cannot be persisted")


def _plain_in(node, depth=0):
    if depth > _DEPTH:
        raise ValueError("a persisted host prefix value nests too deeply")
    tag = node[0]
    if tag == "v":
        value = node[1]
        if value is not None and type(value) not in (bool, int, float, str):
            raise ValueError("a persisted host prefix value is malformed")
        return value
    if tag in ("u", "l"):
        items = [_plain_in(v, depth + 1) for v in node[1]]
        return tuple(items) if tag == "u" else items
    if tag == "d":
        if any(type(k) is not str for k, _v in node[1]):
            raise ValueError("a persisted host prefix value's keys are malformed")
        return {k: _plain_in(v, depth + 1) for k, v in node[1]}
    if tag == "n" and node[1] in _NUMPY and type(node[2]) in (bool, int, float):
        return np.dtype(node[1]).type(node[2])
    if tag in ("a", "c") and node[1] in (_NUMPY if tag == "a" else _DTYPES):
        shape = node[2]
        if type(shape) is not list or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError("a persisted host prefix array's shape is malformed")
        data = base64.b64decode(node[3], validate=True)
        dtype = np.dtype(node[1]) if tag == "a" else getattr(torch, node[1])
        if len(data) != math.prod(shape) * dtype.itemsize:
            raise ValueError("a persisted host prefix array's size does not match its shape")
        if tag == "a":
            return np.frombuffer(data, dtype=dtype).reshape(shape).copy()
        return torch.frombuffer(bytearray(data), dtype=torch.uint8).view(dtype).reshape(shape).clone()
    raise ValueError("a persisted host prefix value is malformed")


def _packed_out(packed):
    kind, value = packed
    if kind == "tensor":
        return ["t", _region_out(value)]
    if kind == "dict":
        if any(type(k) is not str for k in value):
            raise ValueError("a host prefix snapshot's dict keys are not strings")
        return ["d", [[k, _packed_out(v)] for k, v in value.items()]]
    if kind in ("tuple", "list"):
        return ["u" if kind == "tuple" else "l", [_packed_out(v) for v in value]]
    return ["x", _plain_out(value)]


def _packed_in(node, cursor, limit, depth=0):
    """``_packed_out``'s inverse: ``_pack``'s structure with every region checked (``_region_in``)."""
    if depth > _DEPTH:
        raise ValueError("a persisted host prefix snapshot nests too deeply")
    tag, value = node
    if tag == "t":
        return ("tensor", _region_in(value, cursor, limit))
    if tag == "d":
        if any(type(k) is not str for k, _v in value):
            raise ValueError("a persisted host prefix snapshot's keys are malformed")
        return ("dict", {k: _packed_in(v, cursor, limit, depth + 1) for k, v in value})
    if tag in ("u", "l"):
        items = [_packed_in(v, cursor, limit, depth + 1) for v in value]
        return ("tuple", tuple(items)) if tag == "u" else ("list", items)
    if tag == "x":
        return ("value", _plain_in(value))
    raise ValueError("a persisted host prefix snapshot is malformed")


def _portable(identity):
    """A State ``kv_identity`` as an image stores and compares it: its coordinate activation (``_ACTIVATION``) None."""
    if type(identity) is not tuple:
        return identity
    return tuple((_ACTIVATION, None) if type(part) is tuple and len(part) == 2 and part[0] == _ACTIVATION else part
                 for part in identity)


def _packed_value(node):
    """The plain value of a packed node holding no slab tensor (``_pack``'s form of a tuple/list/dict of values)."""
    kind, value = node
    if kind == "tuple":
        return tuple(_packed_value(item) for item in value)
    if kind == "list":
        return [_packed_value(item) for item in value]
    if kind == "dict":
        return {key: _packed_value(item) for key, item in value.items()}
    if kind != "value":
        raise ValueError("a host prefix snapshot's KV identity holds a tensor")
    return value


def _packed_plain(value):
    """``_pack``'s form of a plain value (no tensor): ``_packed_value``'s inverse."""
    if isinstance(value, tuple):
        return ("tuple", tuple(_packed_plain(item) for item in value))
    if isinstance(value, list):
        return ("list", [_packed_plain(item) for item in value])
    if isinstance(value, dict):
        return ("dict", {key: _packed_plain(item) for key, item in value.items()})
    return ("value", copy.deepcopy(value))


def _portable_snapshot(packed):
    """A packed point snapshot (``_pack``) with its and its prompt end's State ``kv_identity`` portable, for the image;
    the live snapshot is not changed (the unchanged parts are shared: ``_packed_out`` only reads them)."""
    kind, snap = packed
    if kind != "dict":
        return packed
    out = dict(snap)
    if "kv_identity" in snap:
        out["kv_identity"] = _packed_plain(_portable(_packed_value(snap["kv_identity"])))
    end = snap.get("prompt_end")
    if end is not None and end[0] == "dict" and "state" in end[1]:
        out["prompt_end"] = ("dict", {**end[1], "state": _portable_snapshot(end[1]["state"])})
    return ("dict", out)


def _check_snapshot(packed, rows, mtp_rows, shapes, kv_identity):
    """A restored point's (and its prompt end's) committed lengths within its entry's rows, its recurrent tensors as
    this rank's States hold them (``shapes``: name -> (dtype, shape)) and its State ``kv_identity`` its entry's
    (``kv_identity``: the matching slot's own, which it then holds: ``State.restore`` compares it)."""
    kind, snap = packed
    if kind != "dict":
        raise ValueError("a persisted host prefix snapshot is not a dictionary")
    node = snap.get("kv_identity")
    if node is None or _portable(_packed_value(node)) != _portable(kv_identity):
        raise ValueError("a persisted host prefix snapshot's KV identity differs from its entry's")
    snap["kv_identity"] = _packed_plain(kv_identity)
    for name, limit in (("pos", rows), ("mtp_len", mtp_rows)):
        node = snap.get(name)
        if node is None or node[0] != "value" or type(node[1]) is not int or not 0 <= node[1] <= limit:
            raise ValueError("a persisted host prefix snapshot's lengths are malformed")
    for name, (dtype, shape) in shapes.items():
        node = snap.get(name)
        if node is not None and (node[0] != "tensor" or node[1].dtype != dtype or node[1].shape != shape):
            raise ValueError("a persisted host prefix snapshot's recurrent state does not match this engine")
    end = snap.get("prompt_end")
    if end is not None:
        state = end[1].get("state") if end[0] == "dict" else None
        if state is None:
            raise ValueError("a persisted host prefix prompt end is malformed")
        _check_snapshot(state, rows, mtp_rows, shapes, kv_identity)
