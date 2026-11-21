"""DeepSeek-V4.1 prompt-prefix reuse: the friend's patch 230 (+ 90, 261, 390, 502) mapped onto TensorFold's prefix
owner (the Gemma 4 SM70 ``PrefixOwner`` over qwen4_exp ``prefixes``, the Flash Next policy) and host-RAM tier.

What a kept point needs (patch 230's observation: a slot's per-request state after h tokens is a function of its first
h tokens). For DeepSeek-V4.1 that state is

  * the KV pages below h (packed latent + index rows of sources 2/8/14/20): they stay in the slot (resume in place)
    or are copied page by page into another slot (a fork; ``kv_owner.OwnerPages.copy_plan`` under owner sharding:
    the owner rule is slot-independent, so each rank copies only its own pages);
  * the window rings ([slots, 128, 512] FP16 per layer, 40 layers = 5 MiB per point): after the forward that ends
    at h a ring holds exactly positions h-128..h-1 (patch 87 writes each request's last 128 positions), so the
    snapshot is the whole ring row block of the slot, taken at a forward boundary (TensorFold keeps points only at
    prompt-chunk boundaries and the prompt end: ``keep_before`` / ``keep_end``; patch 230's in-forward capture for
    anchors inside a chunk is not needed);
  * the ratio-2 compressor partials (patch 85 ``MuC2State``: partial [2, 512] FP32 and committed position, sources
    2/8/14) and the Engram hash history (``MuEngramHashState.history`` [4] int64: three compressed ids + committed
    position). Patch 90 rebuilds these at a hit instead (history from the ids, C2 partial 0 at even h), which is why
    230 restricts anchors to block-aligned (even) lengths; TensorFold's prompt-end point is one token early
    (``prefixes.entry_end``: len - 1, odd for half the prompts), so the snapshot carries them (12 KiB): any h works.

Patch mapping: 230 anchors -> kept points at message starts / chunk boundaries (``PrefixOwner._stops``) plus the
exact prompt end; 390 ladder (anchor every 32768 tokens inside long prefills) -> ``prefixes.LADDER`` (a chain keeps
one point per doubling of distance) and ``_stops``' chunk boundaries; 261 value-tiered retention -> ``prefixes``'
GreedyDual-Size values; 502 tail anchors (learn the re-rendered tail L, anchor at P - L) -> ``entry_end`` plus the
template's resume points (``cuda.markers.resume_points``: last assistant / last other message start), which cover the
re-rendered tail structurally; 470 superseded-first ring eviction -> ``prefixes``' spare-point eviction. The
host-RAM tier (``gemma4.sm70.prefix_host``, shared row extents) needs per-rank extents under owner sharding (each
rank spills its own pages; slab offsets follow each rank's owned page counts, not identical shapes).

Ranks: rank 0's ``PrefixOwner`` decides and announces (the Gemma ``ops`` codes: OP_SNAP slot, pos -> sid;
OP_RESTORE slot, sid; OP_DROP sid; OP_COPY src, dst, rows; OP_GROW slot, capacity, rows); every rank runs
``SlotSnapshots`` on its own tensors in announcement order, so snapshot ids are rank-replicated.
"""

from __future__ import annotations

import torch

from tensorfold.families.gemma4.sm70 import prefix as _gemma

from . import kv_owner

RING = 128
WIDTH = 512


def snapshot_bytes(layers: int, c2_sources: int) -> int:
    """Device bytes of one kept point on one rank: every layer's ring rows, the C2 partials and committed positions,
    the Engram history."""
    return layers * RING * WIDTH * 2 + c2_sources * (2 * WIDTH * 4 + 8) + 4 * 8


class SlotSnapshots:
    """Rank-local snapshot store over a slot state: ``rings`` (per layer [S + 1, 128, 512] FP16), ``c2`` (MuC2State
    modules: ``partial`` [S + 1, 2, 512] FP32, ``committed`` [S + 1] int64) and ``history`` (the Engram hash state's
    [S + 1, 4] int64). Snapshots are device copies held until ``drop`` (charged to the KV ledger by rank 0)."""

    def __init__(self, rings, c2, history):
        self.rings, self.c2, self.history = list(rings), list(c2), history
        self.snaps: dict[int, tuple] = {}

    def bytes(self) -> int:
        return snapshot_bytes(len(self.rings), len(self.c2))

    def snap(self, slot: int, pos: int, sid: int) -> None:
        """Keep ``slot``'s state at ``pos`` (called at a forward boundary: the slot's committed position is ``pos``)."""
        if sid in self.snaps:
            raise ValueError(f"prefix snapshot {sid} exists")
        rings = torch.stack([ring[slot] for ring in self.rings])
        c2 = [(state.partial[slot].clone(), state.committed[slot].clone()) for state in self.c2]
        self.snaps[sid] = (pos, rings, c2, self.history[slot].clone())

    def restore(self, slot: int, sid: int) -> int:
        """Write snapshot ``sid`` into ``slot`` (a resume in place or a fork into a fresh slot); returns its position.
        Every value is slot-independent, so any slot may take any snapshot."""
        pos, rings, c2, history = self.snaps[sid]
        for ring, rows in zip(self.rings, rings.unbind(0)):
            ring[slot].copy_(rows)
        for state, (partial, committed) in zip(self.c2, c2):
            state.partial[slot].copy_(partial)
            state.committed[slot].copy_(committed)
        self.history[slot].copy_(history)
        return pos

    def drop(self, sid: int) -> None:
        del self.snaps[sid]


def slot_bytes(capacity: int, page_bytes: int, *, sharded: bool, world: int = kv_owner.WORLD) -> int:
    """The KV ledger's bytes for a slot of ``capacity`` positions: rank 0's pages (sharded: rank 0 owns the most
    pages of every slot, ``kv_owner``) or all of them (replicated M1 pool)."""
    pages = kv_owner.pages_for(capacity)
    return (kv_owner.owned_pages(pages, 0, world) if sharded else pages) * page_bytes


class PrefixOwner(_gemma.PrefixOwner):
    """The Gemma 4 SM70 prefix owner (S2 reuse of the Flash Next policy) with DeepSeek-V4.1 slot capacities: page
    granular (64 positions) up to the context. The engine supplies the surface ``_gemma.PrefixOwner`` reads:
    ``e.target.alloc`` (context positions), ``e.slot_bytes(capacity)`` (``slot_bytes``), ``e.budget``,
    ``e.announce`` (Gemma ``ops`` codes), ``e.prompt_rows`` (prefill chunk, a multiple of 64: points land on chunk
    boundaries so a resumed prompt computes exactly the cold chunks), ``e.streams``, ``e.keep_slots``, ``e.block``,
    ``e.head`` (the DSpark drafter's state or None) and ``e.target.pool.snapshot_bytes()`` (``SlotSnapshots.bytes``)."""

    def _cap(self, rows: int) -> int:
        return min(self.e.target.alloc, kv_owner.pages_for(rows) * kv_owner.BLOCK)
