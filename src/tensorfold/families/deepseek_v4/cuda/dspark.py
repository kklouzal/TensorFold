"""DSpark drafting in the DeepSeek-V4.1 SM70 serving lane: the draft + verify round of B streams (every rank).

A round for stream b (anchor token a_b at position p_b: the token decided last round, not yet in the KV) is, in one
startup CUDA graph per (bucket B, depth D, index class) captured on every rank:

1. ``Speculation.commit``: the stream's previous verify keeps its accepted rows (count from the host; -1: none).
2. Draft (D > 0): the DSpark head drafts 5 tokens from [a_b, noise x4] over its window ring (target-verified context
   rows p_b-128 .. p_b-1); the first D are verified.
3. Verify: the target runs the B x (D+1) rows [a_b, d_1 .. d_D] at p_b .. p_b+D (decode indexer: <= 8 rows per
   request), snapshotting (not committing) the per-slot state, and collects the draft taps (layers 37-39) of every row.
4. Context: every verify row's taps become draft context rows at its position (rows past the accepted ones lie at
   or after the next anchor and are rewritten before any draft reads them).
5. The compact greedy packet of every row is all-gathered (``round_sampling``); rows a sampled stream needs are
   gathered after the replay.

The host (rank 0, ``Decoder``) decides each stream's tokens from its D+1 rows: the target's own choice at each
position (greedy: argmax; sampled: the request's position-keyed sampler ``sample_rows``), and a draft survives only
if it equals that choice (``accepted_prefix``). Every emitted token is therefore exactly the token the target chooses
at its position from its own verify row (greedy: exact; sampled: the serial sampler's draw), whatever was drafted.

Depth: one D per batch bucket (``depth_for``), fixed at startup, so every bucket's graph is captured once.
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

from .round_sampling import compact_packet
from .target import Step
from .dspark_head import RING

MAX_DEPTH = 5
# Depth by batch bucket (upper bound of streams -> drafted tokens a round), from the ds41-dspark3 sweep (4K screen,
# 180 W): C1 decode 63 -> 85 / 112 / 132 tok/s at D1 / D2 / D3; C8 28 -> 26 / 29 / 31; C16 18 -> 15 / 17 / 17;
# C32 11 -> 8.5 / 9.6 / 12 with prefill -33..-40% under load; then C1 D4 / D5 144 / 149 (winner 5), C8 D4 / D5 29 / 29
# (winner 3). Buckets past 8 streams verify no drafts (depth 0). Buckets 2-7 are interpolated from the rounds' GPU
# time per token (B2: D3 = D4, B4: D4 best, B5-7: D3 = D4), not measured as matrix cells.
DEPTH_TABLE = ((1, 5), (4, 4), (8, 3), (32, 0))
# Rounds while a prompt fills verify no drafts (depth 0): a drafting round takes about twice a serial round's GPU
# time, so under the 175 ms decode-gap policy it took the filling prompt's share (ab-ds-1 C8: decode +11..16%,
# prefill -15..-21%, output -1..-4%).
FILL_SERIAL = True


def depth_for(bucket: int, fixed: int | None) -> int:
    if fixed is not None:
        return fixed
    return next(d for top, d in DEPTH_TABLE if bucket <= top)


class SpecShape:
    """One (bucket, depth, index context) verify round: static inputs, body, optional startup graph."""

    def __init__(self, drafter, count: int, depth: int, index_context: int):
        e = drafter.e
        t = e.target
        dev = t.device
        self.d, self.e = drafter, e
        self.count, self.depth, self.index_context = count, depth, index_context
        rows = depth + 1
        n = count * rows
        if n > RING:
            raise ValueError("DSpark graph padding needs one distinct scratch-ring row per verify row")
        self.n = n
        self.scratch = e.slots - 1
        self.host = np.zeros((4, count), dtype=np.int64)
        self.staged = torch.zeros((4, count), dtype=torch.int64, device=dev)
        req_slot = torch.full((count + 8,), self.scratch, dtype=torch.int32, device=dev)
        self.req_slot = req_slot
        self.offsets = torch.arange(rows, dtype=torch.int64, device=dev)
        self.rows = torch.arange(n, dtype=torch.long, device=dev)
        self.ids = torch.zeros(n, dtype=torch.int64, device=dev)
        self.positions = torch.zeros(n, dtype=torch.int64, device=dev)
        self.step = Step(ids=self.ids, positions=self.positions, valid=torch.ones(n, dtype=torch.bool, device=dev),
                         token_req=torch.arange(count, dtype=torch.int32, device=dev).repeat_interleave(rows),
                         qsl=(torch.arange(count + 1, dtype=torch.int32, device=dev) * rows),
                         qsl_cpu=[r * rows for r in range(count + 1)], num_reqs=count, req_slot=req_slot,
                         block_table=torch.full((count, e.slot_pages.width), -1, dtype=torch.int32, device=dev),
                         prefill=[], decode_index=None, tap_rows=self.rows,
                         # depth 0 keeps every row: the forward commits the slot state (no snapshot / ring backup)
                         spec=drafter.spec if depth else None)
        self.graph = None
        self.out = None
        self.local = None
        if e.rank == 0:
            self.host_compact = torch.empty((e.world, n, 3), dtype=torch.float32, pin_memory=True)
            self.host_drafts = torch.empty((count, max(depth, 1)), dtype=torch.int64, pin_memory=True)

    def stage(self, entries) -> None:
        """entries [(slot, anchor position, anchor token, commit count)] in row order; the rest of the bucket pads."""
        k = len(entries)
        h = self.host
        for r, (slot, pos, token, commit) in enumerate(entries):
            h[0, r], h[1, r], h[2, r], h[3, r] = token, pos, slot, commit
        h[0, k:], h[1, k:], h[2, k:], h[3, k:] = self.e.geometry.bos, 0, self.scratch, -1
        self.staged.copy_(torch.from_numpy(h), non_blocking=True)

    def body(self):
        e, t, d = self.e, self.e.target, self.d
        step, rows = self.step, self.depth + 1
        anchors, pos, slots = self.staged[0], self.staged[1], self.staged[2]
        self.req_slot[:self.count].copy_(slots)
        if self.depth:
            d.spec.commit(self.req_slot[:self.count], self.staged[3])
            drafts = d.head.draft(anchors, pos, slots, t.embed, d.head_logits)[:, :self.depth]
            ids = torch.cat((anchors[:, None], drafts), 1)
        else:
            drafts = anchors[:, None]
            ids = anchors[:, None]
        self.ids.copy_(ids.reshape(-1))
        self.positions.copy_((pos[:, None] + self.offsets).reshape(-1))
        torch.index_select(e.slot_pages.table, 0, self.req_slot[:self.count], out=step.block_table)
        state = t.begin(step)
        t.index_context = self.index_context
        try:
            t.layers(state, t.units)
        finally:
            t.index_context = t.context
        local = t.end(state, self.rows)
        self.local = local
        d.head.insert_context(slots.repeat_interleave(rows), torch.cat(state["taps"], 1), self.positions,
                              padding=(self.scratch, self.rows))
        packed = compact_packet(local, e.rank)
        recv = torch.empty((e.world,) + tuple(packed.shape), dtype=torch.float32, device=local.device)
        e.comm.all_gather(packed, recv)
        return recv, drafts

    def run(self, entries):
        self.stage(entries)
        # Every rank gets the same commit counts in the round frame. Outside the graph, settle any earlier
        # draft when switching to serial, in stream order before the serial replay will read slot state.
        if not self.depth and any(count >= 0 for _, _, _, count in entries):
            n = len(entries)
            slots = self.req_slot[:n]
            slots.copy_(self.staged[2, :n])
            self.d.spec.commit(slots, self.staged[3, :n])
        if self.graph is not None:
            self.graph.replay()
            return self.out
        return self.body()

    def capture(self, pool, stream) -> None:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):          # compile/grow every kernel and scratch outside capture
                self.body()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=stream):
            self.out = self.body()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = graph


class Drafter:
    """The engine's DSpark state on one rank: head, verify speculation state, round shapes (graphs or eager)."""

    def __init__(self, engine, directory, *, fixed_depth: int | None):
        """Load this rank's head weights (before the KV pool is sized: they come out of it); ``attach`` after the
        target exists."""
        from . import dspark_weights as dw
        from pathlib import Path
        started = time.perf_counter()
        directory = Path(directory)
        config = directory if (directory / "config.json").is_file() else directory.parent / "official"
        if not (config / "config.json").is_file():
            raise ValueError(f"DSpark drafter {directory}: no release config.json (official 1017 layout) there or in "
                             f"../official")
        if fixed_depth is not None and (type(fixed_depth) is not int or not 0 <= fixed_depth <= MAX_DEPTH):
            raise ValueError(f"DeepSeek-V4.1 DSpark drafts 0 to {MAX_DEPTH} tokens a round (--mtp-drafts)")
        self.e = engine
        self.w = dw.load(directory, layout=dw.Layout(engine.rank, engine.world, 4), device="cuda",
                         config_dir=config)
        # the GPU decode's temporaries return to the device before the KV pool is sized from free memory
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.fixed = fixed_depth
        self.seconds = time.perf_counter() - started
        self.shapes = {}
        self.graphs = False
        self.capture_seconds = 0.0
        self.graph_bytes = 0

    @staticmethod
    def state_bytes(slots: int, layers: int, c2_layers: int) -> int:
        """Device bytes ``attach`` allocates (bounded above): the draft window ring and the verify state."""
        from .speculation import MAX_ROWS
        from . import dspark_weights as dw
        j = MAX_ROWS + 2
        ring = slots * dw.STAGES * RING * 512 * 2
        spec = layers * slots * MAX_ROWS * 512 * 2 + c2_layers * slots * j * (2 * 512 * 4 + 8) + slots * (j * 32 + 16)
        return ring + spec + (16 << 20)

    def attach(self, target) -> None:
        from .dspark_head import DSparkHead
        from .speculation import Speculation
        self.head = DSparkHead(self.w, slots=self.e.slots, comm=self.e.coll, device=target.device,
                               vocab_first=target.w.embed_first)
        self.spec = Speculation(target, target.pool.ring_bank)
        target.extra_state.append(self.head.ring)
        self.bytes = self.w.nbytes() + self.head.ring.numel() * 2 + self.spec.nbytes

    def head_logits(self, x):
        t = self.e.target
        return t._linear(x, t.w.head).float()

    def keys(self, streams: int, context: int):
        """Each bucket's drafting depth, and depth 0 for buckets that draft (rounds while a prompt fills)."""
        from .graphs import shape_keys
        out = []
        for b, c in shape_keys(streams, context):
            d = depth_for(b, self.fixed)
            out += [(b, d, c)] + ([(b, 0, c)] if d and FILL_SERIAL else [])
        return out

    def build(self, streams: int, capture: bool) -> None:
        """Every (bucket, depth, class) shape; with ``capture`` their startup graphs, largest first (every rank)."""
        t = self.e.target
        for key in self.keys(streams, t.context):
            self.shapes[key] = SpecShape(self, *key)
        if not capture:
            return
        torch.cuda.synchronize()
        before = torch.cuda.mem_get_info()[0]
        t0 = time.perf_counter()
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream()
        with torch.inference_mode():
            for key in sorted(self.shapes, reverse=True):
                shape = self.shapes[key]
                shape.stage([])
                shape.capture(pool, stream)
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        self.capture_seconds = time.perf_counter() - t0
        torch.cuda.empty_cache()
        self.graph_bytes = before - torch.cuda.mem_get_info()[0]
        self.graphs = True
        self.sizes = sorted({b for b, _, _ in self.shapes})

    def bucket(self, n: int) -> int:
        return next(b for b in sorted({b for b, _, _ in self.shapes}) if b >= n)

    def shape(self, entries, depth) -> SpecShape:
        b = self.bucket(len(entries))
        need = max(pos for _, pos, _, _ in entries) + depth + 1
        c = min(c for (bb, dd, c) in self.shapes if bb == b and c >= need)
        return self.shapes[(b, depth, c)]

    def run(self, entries, full, depth):
        """One round (every rank, same order). ``full``: row indices whose full-vocabulary rows rank 0 needs
        (gathered after the round, every rank). Rank 0 gets (shape, pinned compact packet [world, n, 3], pinned
        drafts [B, max(D, 1)], full rows or None), landed once a later event completes; other ranks None."""
        shape = self.shape(entries, depth)
        packet, drafts = shape.run(entries)
        rows = None
        if full:
            index = torch.tensor(full, dtype=torch.long).to(shape.local.device, non_blocking=True)
            rows = self.e.coll.gather(shape.local.index_select(0, index))
        if self.e.rank != 0:
            return None
        shape.host_compact.copy_(packet, non_blocking=True)
        shape.host_drafts.copy_(drafts, non_blocking=True)
        return shape, shape.host_compact, shape.host_drafts, rows
