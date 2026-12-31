"""Gemma 4 26B-A4B target on one TP8/ETP4 rank (SM70), profile gemma4-sm70-w4a16-v1.

Every rank runs the identical operation sequence on identical inputs; the leader alone samples. A forward's
rows are segments of KV slots (one stream each, see Layout/Pool). Decode and verification forwards, of any
number of streams, use the native W4A16 GEMVs with FP32 activations; prompt forwards (one stream's chunk)
use exact FP16 dequantized weights on cuBLAS tensor cores (FP32 accumulation and output) with
FP16 activations. Both share the norm, RoPE/KV, routing and attention kernels. The residual stream is FP32.
Two cross-rank reductions per layer (attention output, [dense | routed] FFN partials): decode rows all-gather
the FP32 partials and the tail kernels sum them in rank order, or (from LL_REDUCE_ROWS rows) take the bitwise-equal
rank-ordered FP32 low-latency all-reduce, or (from BULK_REDUCE_ROWS rows) the bulk one; prompt rows use an FP32 NCCL
all-reduce.
"""

from __future__ import annotations

import ctypes
import math
import os

import torch

from providerone.cuda.sm70.gemma4_native import MAX_PROMPT_ROWS, extension

from ..cuda.weights import TAP_LAYERS

DECODE_ROWS = 16
PROMPT_ROWS = 1024          # default rows of one prompt forward (`serve --prefill-rows`; sliding ring = window + rows)
CHUNK = 256                 # attention key chunk (native AC)
# Decode rows from which each cross-rank sum takes the rank-ordered FP32 bulk all-reduce (NCCL.all_reduce_rows_f32;
# bitwise the tails' rank-order sum of the gathered partials). Against the all-gather alone (small gather up to
# 256 KiB per rank, else NCCL), in-graph per call on 8x V100-SXM2 (gather vs bulk, us): attention [rows, 2816]
# 8/12/16/24/40 rows 24.7/32.1/40.9/52.5/73.1 vs 31.2/35.1/34.9/39.4/46.1; FFN [rows, 5632] 4/5/6/8/24/40 rows
# 23.5/28.0/32.2/40.9/75.8/105.7 vs 30.3/27.6/30.9/34.9/50.4/63.4 (the tail also reads one partial instead of 8).
# In serving (--parallel 8, DFlash 3 rows, A B B A) the FFN bulk at 6 rows (C2 rounds) lost 1.2% decode, so the
# bulk thresholds were 16 / 8 rows until the low-latency tier below took the rows under 26 / 13.
# From LL_REDUCE_ROWS rows below BULK_REDUCE_ROWS the sums take the low-latency FP32 row all-reduce instead
# (NCCL.all_reduce_rows_ll into an FP32 output: the same rank-order sums through the small-gather mailboxes, about a
# third of the gather's NVLink bytes). In-graph per call on 8x V100-SXM2 (2026-12-20, gather / LL / bulk, us, every
# LL and bulk sum bitwise the gathered rank-order sum): attention 3/4/5/8/16/24/28/32 rows 11.0/13.6/16.6/22.5/
# 38.7/48.4/52.4/57.8 vs 13.3/13.8/14.0/15.4/25.0/36.6/42.4/48.6 vs 27.3/31.0/27.0/30.3/34.7/39.3/40.1/40.8; FFN
# 1/2/4/8/12/14 rows 7.8/13.3/22.4/38.8/48.5/52.3 vs 11.7/12.3/15.3/25.0/36.6/42.5 vs 17.8/22.5/30.1/34.7/39.3/37.6.
# Attention takes LL from 4 rows (a tie on the exchange; the tail then reads one row of sums instead of 8 partials).
# The DFlash drafter's [rows, 2816] attention and MLP partials (dflash_o, dflash_down: at most DECODE_ROWS rows on
# this path) take the attention thresholds.
LL_REDUCE_ROWS = {"o_parts": 4, "red_parts": 2, "dflash_o": 4, "dflash_down": 4}
BULK_REDUCE_ROWS = {"o_parts": 26, "red_parts": 13, "dflash_o": 26, "dflash_down": 26}
# Fewest decode rows whose dense MLP runs on a forked stream beside the router and routed experts (captured, the fork
# and join become parallel graph branches). DeepSeek-V4.1's shared-expert threshold (SHARED_FORK_MIN, measured there
# per MoE layer: forked 0.6-1.4% slower at 1-2 rows, 2-7% faster from 3 rows). Gemma 4 (2026-12-19, 8x V100 TP8,
# calibration round ms by shape and C1 sampled decode, threshold 3 vs never vs 1): never forking was slower on every
# shape of 3+ rows (3 rows 5.8 -> 6.1, 32 rows 19.2 -> 19.9, DFlash C1 6.9 -> 7.0, C32 36.6 -> 37.8 ms; C1 decode
# -1.6%); forking from 1 row left the 1-2 row shapes and C1 decode unchanged (0.999), so 3 stays.
DENSE_FORK_MIN = 3


class AllReduce:
    """In-place FP32 sum over the cohort via the communicator's NCCL handle (no comm.py change)."""

    def __init__(self, comm):
        self.comm = comm
        fn = comm.lib.ncclAllReduce
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        self.fn = fn

    def __call__(self, t: torch.Tensor):
        if t.dtype != torch.float32 or not t.is_contiguous():
            raise ValueError("all-reduce requires contiguous FP32")
        stream = torch.cuda.current_stream(t.device).cuda_stream
        code = self.fn(t.data_ptr(), t.data_ptr(), t.numel(), 7, 0, self.comm.comm, stream)
        if code != 0:
            self.comm._check(code)


class Layout:
    """Rows of one forward, grouped in segments: segment g is one stream's ``rows`` consecutive rows at positions
    ``pos .. pos + rows - 1`` of KV slot ``slot``. Device int32 tables (one buffer, one host-to-device copy):
    row_pos/row_slot per row, the rows' token ids, and per attention head count H the native ``seg`` table
    [6, width] (segment slot, pos, rows, first row; tile segment, tile first local row). A tile is 16 attention
    rows of one segment. Graph layouts keep their shape and restage slots/positions/ids before each replay.

    ``split`` (causal decode rows only): a segment of more than 16 attention rows for H heads attends as consecutive
    parts of 16 // H rows each (``parts``), so every part takes the one-tile kernel (64-key chunks, the splits of one
    tile) of serial and DFlash decode rows: each row's scores are the same arithmetic whatever its round's depth.
    A split layout's attention entries are its parts (positions restaged by ``stage``; ``Shape.advance`` never
    moves one)."""

    def __init__(self, device, rows_per_segment, segments: int, heads=(2,), split=False):
        import numpy as np
        self.n, self.count = int(rows_per_segment), int(segments)
        self.rows = rows = self.n * self.count
        self.heads = tuple(heads)
        self.tiles, self.small, self.parts, self._seg, self._part_offsets = {}, {}, {}, {}, {}
        width, size = {}, {}
        for H in self.heads:
            size[H] = min(self.n, 16 // H) if split and self.n * H > 16 else self.n   # rows of one attention part
            self.parts[H] = -(-self.n // size[H])
            per = -(-(size[H] * H) // 16)
            self.tiles[H] = per * self.parts[H] * self.count
            self.small[H] = size[H] * H <= 16
            width[H] = max(self.parts[H] * self.count, self.tiles[H])
        total = 3 * rows + sum(6 * width[H] for H in self.heads)
        self.host = np.zeros(total, dtype=np.int32)
        self.dev = torch.zeros(total, dtype=torch.int32, device=device)
        self.row_pos = self.dev[:rows]
        self.row_slot = self.dev[rows:2 * rows]
        self.ids32 = self.dev[2 * rows:3 * rows]
        self._offsets = np.tile(np.arange(self.n, dtype=np.int32), self.count)
        at = 3 * rows
        for H in self.heads:
            w = width[H]
            self._seg[H] = (at, w)
            view = self.host[at:at + 6 * w].reshape(6, w)
            a, parts = size[H], self.parts[H]
            per = -(-(a * H) // 16)
            for g in range(self.count):
                for j in range(parts):
                    e = g * parts + j
                    view[2, e] = min(a, self.n - j * a)
                    view[3, e] = g * self.n + j * a
                    for t in range(per):
                        view[4, e * per + t] = e
                        view[5, e * per + t] = 16 * t
            self._part_offsets[H] = np.tile(np.arange(parts, dtype=np.int32) * a, self.count)
            at += 6 * w
        self.slots = [0] * self.count
        self.positions = [0] * self.count

    def seg(self, H):
        at, w = self._seg[H]
        return self.dev[at:at + 6 * w].view(6, w)

    def stage(self, slots, positions, ids=None):
        """Host tables for these segments (and the rows' token ids); ``upload`` copies them."""
        import numpy as np
        self.slots, self.positions = list(slots), list(positions)
        n, h, rows = self.n, self.host, self.rows
        pos = np.asarray(positions, dtype=np.int32)
        slot = np.asarray(slots, dtype=np.int32)
        h[:rows] = np.repeat(pos, n) + self._offsets
        h[rows:2 * rows] = np.repeat(slot, n)
        if ids is not None:
            h[2 * rows:3 * rows] = ids
        for H in self.heads:
            at, w = self._seg[H]
            parts = self.parts[H]
            e = parts * self.count
            h[at:at + e] = np.repeat(slot, parts)
            h[at + w:at + w + e] = np.repeat(pos, parts) + self._part_offsets[H]

    def upload(self):
        """Pageable source: the copy is staged before return, so the host buffer is reusable at once."""
        self.dev.copy_(torch.from_numpy(self.host), non_blocking=True)


# Full-attention KV formats (--kv-dtype): name -> native format (RotorQuant kernel codec, 0 = FP16) and bytes of one
# 512-wide K or V row (codes, then one four-byte metadata word per 128 values; gemma4.cu kv_row_bytes).
KV_FORMATS = {"fp16": 0, "rotorquant8-norm": 8, "rotorquant-iso64-norm4-h64": 11}
# Version of the stored KV representation (cuda.kv_persist: a persisted host prefix image restores only under the
# same value; the engine's identity, Gemma4SM70Engine._kv_identity, names it). Bump it whenever a change alters what
# any stored byte means: the gemma4.cu full-attention codec rows (kv_row_bytes and their encoding), the ring snapshot
# layout (ring_snapshot), a host extent's row order (engine._host_op), or how the DFlash drafter's context K/V are
# computed. The source revision is deliberately not part of the identity, so deploys keep their images.
KV_FORMAT = 1


def kv_row_bytes(fmt: int, d: int) -> int:
    return {0: 2 * d, 8: d + 4 * (d // 128), 11: d // 2 + 4 * (d // 128)}[fmt]


def prompt_rows() -> int:
    """Rows of one prompt chunk: `serve --prefill-rows` (PROVIDERONE_PREFILL_ROWS, read the same on every rank),
    ``checked_prompt_rows``; default PROMPT_ROWS. Chunk boundaries (and the prefix cache's kept points) are multiples
    of it from position 0, fixed for the server's life."""
    from providerone.cuda.geometry import PREFILL_ROWS_ENV, prefill_rows_value
    value = os.environ.get(PREFILL_ROWS_ENV, "").strip()
    return checked_prompt_rows(prefill_rows_value(value) if value else PROMPT_ROWS)


def checked_prompt_rows(rows: int) -> int:
    """``rows`` when one prompt chunk may take them: a multiple of the 256-key attention chunk up to the native prompt
    kernels' bound (``gemma4_native.MAX_PROMPT_ROWS``); else ValueError naming the limit (serve_options checks
    `--prefill-rows` before any weight loads)."""
    if rows % CHUNK or not 0 < rows <= MAX_PROMPT_ROWS:
        raise ValueError(f"Gemma 4 --tp 8 --prefill-rows: a multiple of {CHUNK} up to {MAX_PROMPT_ROWS} (the most rows "
                         f"the SM70 prompt kernels take), not {rows}")
    return rows


def ring_snapshot(ring_k, ring_v, slot: int, pos: int, window: int, ring: int):
    """A slot's sliding-ring rows of positions [pos - window - 1, pos) (a point at ``pos`` or ``pos`` - 1 resumes
    from it): (lo, pos, K rows, V rows). Target and drafter rings alike."""
    lo = max(0, pos - window - 1)
    index = torch.arange(lo, pos, device=ring_k.device) % ring
    return lo, pos, ring_k[:, slot].index_select(1, index), ring_v[:, slot].index_select(1, index)


def ring_restore(ring_k, ring_v, ring_p, slot: int, snap, ring: int) -> None:
    """Write a ``ring_snapshot`` back into a slot's rings; every other ring row is emptied."""
    lo, pos, k, v = snap
    at = torch.arange(lo, pos, device=ring_k.device)
    index = at % ring
    ring_k[:, slot].index_copy_(1, index, k)
    ring_v[:, slot].index_copy_(1, index, v)
    ring_p[:, slot].fill_(-1)
    ring_p[:, slot].index_copy_(1, index, at.to(torch.int32).expand(ring_p.shape[0], -1).contiguous())


def ring_slot_bytes(weights, rows: int = PROMPT_ROWS) -> int:
    """Device bytes one slot's target sliding-window rings take on this rank (FP16 K and V, int32 positions; ``Pool``)
    with ``rows``-row prompt chunks."""
    c, n = weights.config, sum(layer.sliding for layer in weights.layers)
    return n * (c.window + rows) * (2 * 2 * c.head_dim + 4)


class Pool:
    """Every KV slot's caches on this rank. Sliding-window rings exist for every slot from startup ([layers, slots,
    ring, head_dim], ring positions -1 when empty; every sliding layer of a slot holds the same positions);
    full-attention caches are attached per stream with the capacity it may reach. Native kernels address slot
    caches through per-layer int64 address tables; a detached slot's entries are zero and no layout names it.

    Prefix reuse: rows below a kept point stay valid in the full caches (later rows are rewritten before any read);
    the ring rows a point needs (its last ``window`` positions) are copied out by ``snapshot`` right after the prompt
    chunk containing the point (a chunk of prompt_rows rows never overwrites them: ring = window + prompt_rows) and
    written back by ``restore``.

    Full caches hold FP16 rows or, with a quantized ``target.kv_format``, uint8 rows of ``kv_row_bytes`` (codes and
    scales together, so attach/grow/copy/host-tier copies stay row slices); rings and snapshots stay FP16."""

    def __init__(self, target, slots: int):
        c, dev = target.c, target.device
        self.target, self.slots = target, slots
        self.fmt = KV_FORMATS[target.kv_format]
        self.row = kv_row_bytes(self.fmt, c.global_head_dim)
        sliding = [layer.sliding for layer in target.w.layers]
        n = sum(sliding)
        self.ring_k = torch.zeros((n, slots, target.ring, c.head_dim), dtype=torch.float16, device=dev)
        self.ring_v = torch.zeros_like(self.ring_k)
        self.ring_p = torch.full((n, slots, target.ring), -1, dtype=torch.int32, device=dev)
        self.sk, self.sv, self.sp = list(self.ring_k.unbind(0)), list(self.ring_v.unbind(0)), list(self.ring_p.unbind(0))
        self.sk_tab = self._table(self.sk)
        self.sv_tab = self._table(self.sv)
        self.sp_tab = self._table(self.sp)
        self.full_layers = sum(1 for s in sliding if not s)
        self.fk_tab = torch.zeros((self.full_layers, slots), dtype=torch.int64, device=dev)
        self.fv_tab = torch.zeros_like(self.fk_tab)
        self.full = [None] * slots
        self.capacity = [0] * slots

    def _table(self, tensors):
        return torch.tensor([[t[s].data_ptr() for s in range(self.slots)] for t in tensors], dtype=torch.int64,
                            device=self.target.device)

    def token_bytes(self) -> int:
        """Full-attention cache bytes one token position adds to a slot."""
        return self.full_layers * 2 * self.row

    def snapshot_bytes(self) -> int:
        """Device bytes of one kept point's ring rows (``snapshot``)."""
        return self.ring_k.shape[0] * (self.target.c.window + 1) * self.target.c.head_dim * 2 * 2

    def _full(self, capacity: int):
        """Zeroed full caches (masked keys of a visited chunk must be finite: zero codes and scales decode to 0)."""
        if self.fmt:
            return torch.zeros((self.full_layers, 2, capacity, self.row), dtype=torch.uint8, device=self.target.device)
        return torch.zeros((self.full_layers, 2, capacity, self.target.c.global_head_dim), dtype=torch.float16,
                           device=self.target.device)

    def _bind(self, slot, t):
        self.full[slot], self.capacity[slot] = t, t.shape[2]
        self.fk_tab[:, slot].copy_(torch.tensor([t[i, 0].data_ptr() for i in range(self.full_layers)]))
        self.fv_tab[:, slot].copy_(torch.tensor([t[i, 1].data_ptr() for i in range(self.full_layers)]))

    def attach(self, slot: int, capacity: int):
        """Allocate (zeroed: masked keys of a visited chunk must be finite) full caches for ``capacity`` rows and
        empty the slot's rings: a new sequence."""
        if capacity % CHUNK:
            raise ValueError("a KV slot's capacity must be a multiple of the attention chunk")
        self._bind(slot, self._full(capacity))
        self.ring_p[:, slot].fill_(-1)

    def grow(self, slot: int, capacity: int, rows: int):
        """Reallocate the slot's full caches for ``capacity`` rows keeping rows [0, ``rows``) (rings untouched)."""
        if capacity % CHUNK or rows > min(capacity, self.capacity[slot]):
            raise ValueError("a KV slot grows to a chunk multiple holding its kept rows")
        old = self.full[slot]
        t = self._full(capacity)
        t[:, :, :rows].copy_(old[:, :, :rows])
        self._bind(slot, t)

    def detach(self, slot: int):
        self.fk_tab[:, slot].zero_()
        self.fv_tab[:, slot].zero_()
        self.full[slot], self.capacity[slot] = None, 0

    def copy_rows(self, src: int, dst: int, rows: int):
        """Full-cache rows [0, ``rows``) of slot ``src`` into slot ``dst`` (a fork; rings come from a snapshot)."""
        if rows > min(self.capacity[src], self.capacity[dst]):
            raise ValueError("a prefix copy exceeds a slot's capacity")
        self.full[dst][:, :, :rows].copy_(self.full[src][:, :, :rows])

    def snapshot(self, slot: int, pos: int):
        return ring_snapshot(self.ring_k, self.ring_v, slot, pos, self.target.c.window, self.target.ring)

    def restore(self, slot: int, snap):
        ring_restore(self.ring_k, self.ring_v, self.ring_p, slot, snap, self.target.ring)


class Target:
    def __init__(self, weights, comm, *, context: int, slots: int = 1, kv_format: str = "fp16",
                 prompt_rows: int = PROMPT_ROWS):
        if kv_format not in KV_FORMATS:
            raise ValueError(f"Gemma 4 SM70 full-attention KV formats: {', '.join(KV_FORMATS)}")
        self.kv_format = kv_format
        ext = extension()
        self.ext = ext
        self.w = weights
        self.c = c = weights.config
        self.comm = comm
        self.rank, self.world = weights.rank, weights.world
        self.device = weights.embed.device
        self.all_reduce = AllReduce(comm)
        self.context = context
        self.alloc = -(-(context + DECODE_ROWS) // CHUNK) * CHUNK    # largest slot capacity (decode chunk bound)
        self.prompt_rows = prompt_rows
        self.ring = c.window + prompt_rows
        if self.ring % CHUNK:
            raise ValueError("sliding ring must be a multiple of the attention chunk")
        self.tap_layers = tuple(i for i in TAP_LAYERS if i < c.layers)
        self.embed_scale = float(torch.tensor(c.hidden ** 0.5, dtype=torch.bfloat16))
        self.router_root = float(torch.tensor(c.hidden ** -0.5, dtype=torch.bfloat16))
        self.inverse = {}
        for kind, d, base, rotated in (("sliding", c.head_dim, c.rope_theta, c.head_dim),
                                       ("full", c.global_head_dim, c.global_rope_theta,
                                        int(c.global_head_dim * c.global_rotary_fraction))):
            exponent = torch.arange(0, d, 2, dtype=torch.float32, device=self.device) / d
            inv = torch.pow(torch.tensor(base, dtype=torch.float32, device=self.device), -exponent)
            inv[rotated // 2:] = 0
            self.inverse[kind] = inv.contiguous()
        self.shard = c.vocab // self.world
        self._scratch = {}
        self.frozen = False        # set after graph capture: captured scratch must never be reallocated
        # fused router: one last-block counter per 2-row tile (zeroed; each tile's last block resets its own), for
        # up to 32 streams x 16-row blocks
        self.router_counter = torch.zeros(256, dtype=torch.int32, device=self.device)
        # The decode dense MLP's forked branch (``layers``); created here, outside any graph capture.
        self.dense_stream = torch.cuda.Stream(self.device)
        self.pool = Pool(self, slots)
        # layer -> its index among the sliding (ring) or the full-attention layers (address tables)
        self._layer_index, counts = [], [0, 0]
        for layer in weights.layers:
            self._layer_index.append(counts[layer.sliding])
            counts[layer.sliding] += 1
        self._head16 = None

    # ------------------------------------------------------------------------------------------ helpers
    def _buf(self, name, shape, dtype=torch.float32):
        key = (name, dtype)
        t = self._scratch.get(key)
        n = math.prod(shape)
        if t is None or t.numel() < n or t.dtype != dtype:
            if self.frozen and t is not None:
                raise RuntimeError(f"Gemma 4 scratch {name} would grow after CUDA graph capture")
            t = torch.empty(max(n, 1), dtype=dtype, device=self.device)
            self._scratch[key] = t
        return t[:n].view(shape)

    def _attention(self, q, lay, heads, d, ktab, vtab, ptab, slots, window, out, *, noncausal=False, scale=1.0,
                   fmt=0, qhi=None):
        """Per-segment split-key attention. ``slots``: keys a segment's chunks may span (its ring, or the linear
        extent). Splits follow the one-stream rule (160 blocks over a segment's tiles), so a segment's arithmetic
        does not depend on the other segments of the launch. ``qhi``: device int32 [rows], each row's last visible
        key position (sliding rings: a visual block's rows see their whole block), or None (causal)."""
        small = lay.small[heads]
        tiles = lay.tiles[heads]
        chunks = -(-slots // (64 if small else CHUNK))    # the native kernel's keys per chunk for this tile count
        splits = max(1, min(chunks, -(-160 // (tiles // (lay.count * lay.parts[heads])))))
        po = self._buf("attn_po", (splits, tiles * 16, d))
        pm = self._buf("attn_pm", (splits, tiles * 16))
        pl = self._buf("attn_pl", (splits, tiles * 16))
        self.ext.attn(q, heads, d, ktab, vtab, ptab, lay.seg(heads), tiles, small, slots, window,
                      1 if noncausal else 0, scale, chunks, splits, po, pm, pl, out, fmt, qhi)

    def _reduce(self, part, name, prompt):
        """Cross-rank sum source for a tail kernel: (tensor, world). Decode rows take the rank-ordered FP32
        low-latency all-reduce from LL_REDUCE_ROWS[name] and the bulk one from BULK_REDUCE_ROWS[name] where the
        communicator admits the shape, else all-gather the FP32 partials (small-collective path when configured)
        for the tail to sum in rank order (bitwise the same sums); prompt rows all-reduce."""
        if prompt:
            self.all_reduce(part)
            return part, 1
        rows, low, high = part.shape[0], LL_REDUCE_ROWS[name], BULK_REDUCE_ROWS[name]
        # The warm-up's widest shapes may all take an all-reduce: reserve the gather's largest shape below `high` on
        # every decode call, so no captured shape grows (reallocates) it. That is below `low` unless the mailbox
        # refuses the LL tier's widest shape (LL admission shrinks as rows grow, so it then refuses an upper run of
        # the tier, e.g. at P1_SMALL_GATHER_BYTES=131072). Bulk refusals likewise run from some row count up, so they
        # include the warm-up's widest shape, which sizes the gather itself.
        small = getattr(self.comm, "small_gather", None)
        ll_all = small is not None and small.reduce_lines(high - 1, part.numel() // rows, True) > 0
        self._buf(name, (self.world, low - 1 if ll_all else high - 1) + tuple(part.shape[1:]))
        if rows >= low:
            total = self._buf(name + "_sum", tuple(part.shape))
            send, recv = part.view(rows, -1), total.view(rows, -1)
            if (self.comm.all_reduce_rows_f32(send, recv) if rows >= high
                    else self.comm.all_reduce_rows_ll(send, recv)):
                return total, 1
        parts = self._buf(name, (self.world,) + tuple(part.shape))
        self.comm.all_gather(part, parts)
        return parts, self.world

    def _project(self, x, rows, packed, n, out, ldo, geglu):
        """Decode-row projection: the row-invariant W4 GEMV (exact C1 arithmetic)."""
        self.ext.w4_rows(x, rows, packed.codes, packed.scales, packed.rowmul, n, packed.k, out, ldo, geglu)

    def _dense(self, x, rows, layer, act, out):
        """Decode rows' dense MLP: GEGLU gate/up into ``act``, then down into ``out`` (row stride 2 x hidden)."""
        width, D = self.w.dense_width, self.c.hidden
        self._project(x, rows, layer.gate_up, width, act, width, True)
        self._project(act, rows, layer.down, D, out, 2 * D, False)

    def head_wide(self, x, out, softcap):
        """Wide rows (DFlash proposal blocks beyond one row tile) through this rank's vocabulary shard: cuBLAS FP16 tensor cores on hi/lo-split rows and an exact
        per-row power-of-two scaled FP16 copy of the BF16 head (built once), FP32 accumulation, then the softcap."""
        if self._head16 is None:
            w = self.w.head.float()
            exponent = torch.floor(torch.log2(w.abs().amax(1).clamp_min(2.0 ** -100)))
            scale = torch.pow(2.0, 14 - exponent)
            self._head16 = ((w * scale[:, None]).half().contiguous(), (1.0 / scale).contiguous())
            del w
        w16, inverse = self._head16
        m = x.shape[0]
        hi = x.half()
        both = torch.cat([hi, (x - hi.float()).half()])     # one GEMM reads the head once for hi and lo rows
        y = torch.mm(both, w16.t(), out_dtype=torch.float32)
        torch.mul(y[:m].add_(y[m:]), inverse, out=out)
        if softcap:
            out.div_(softcap).tanh_().mul_(softcap)
        return out

    def _matmul_prompt(self, x16, packed, out=None):
        """FP16 rows x exact dequantized weights (tensor cores, FP32 out) x per-row multiplier."""
        n, k = packed.n, packed.k
        w16 = self._buf("dequant", (n, k), torch.float16)
        self.ext.w4_dequant(packed.codes, packed.scales, n, k, w16)
        y = torch.mm(x16, w16.t(), out_dtype=torch.float32)
        y.mul_(packed.rowmul)
        if out is not None:
            out.copy_(y)
            return out
        return y

    # ------------------------------------------------------------------------------------------ forward
    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, lay: Layout, *, prompt: bool, logits: str = "all", taps: bool = False,
                embeddings: torch.Tensor | None = None, visual=None):
        """Rows ``ids`` at the layout's slots/positions (uploaded by the caller). logits: 'all' | 'last' | 'none'
        (this rank's vocab shard, softcapped).

        ``prompt``: one segment of up to prompt_rows rows on the prompt arithmetic (FP16 activations, dequantized
        tensor-core GEMMs, all-reduced partials). Otherwise every row takes the decode arithmetic (FP32-activation
        GEMVs, all-gathered partials summed in rank order), identical per row for any number of rows/segments.
        Full-attention decode chunks span the largest slot capacity (later keys are never visited), so one CUDA
        graph per layout shape serves every position. Returns (local_logits [n, shard] or None, taps
        [rows, 6, hidden] FP32 or None), views of target-owned scratch valid until the next forward."""
        state = self.begin(ids, lay, prompt=prompt, logits=logits, taps=taps, embeddings=embeddings, visual=visual)
        self.layers(state, len(self.w.layers))
        return self.end(state)

    @torch.inference_mode()
    def begin(self, ids, lay, *, prompt: bool, logits: str = "all", taps: bool = False, embeddings=None,
              visual=None) -> dict:
        """Embed the rows: the state ``layers`` advances and ``end`` finishes (``forward`` = all three).

        ``visual`` (prompt forwards only): (rows int64 [n], features FP32 [n, hidden], qhi int32 [rows]) on the
        device: the soft-token rows take the vision features in place of their (scaled) embeddings, unscaled as in
        HF Gemma 4, and the sliding layers attend with ``qhi`` (``_attention``; every visual block lies wholly in
        this forward). Full-attention layers stay causal (HF ``create_masks_for_vision_model``).

        A prompt forward may be advanced in several ``layers`` calls with decode forwards (graph replays) between
        them: its residual stream and taps live in prompt-only scratch ("prompt_h", "prompt_taps"), which no decode
        forward touches; every other buffer is used within one layer. The kernel sequence, and so the arithmetic, is
        the same however the layers are grouped."""
        rows = lay.rows
        if prompt and (lay.count != 1 or rows > self.prompt_rows):
            raise ValueError("Gemma 4 prompt forwards take one segment of at most prompt_rows rows")
        c, ext = self.c, self.ext
        D = c.hidden
        h = self._buf("prompt_h" if prompt else "h", (rows, D))
        if embeddings is None:
            ext.embed(ids.to(torch.int64).contiguous(), rows, self.w.embed, D, self.embed_scale, h)
        else:
            h.copy_(embeddings)
        qhi = None
        if visual is not None:
            if not prompt:
                raise ValueError("Gemma 4 visual rows take the prompt arithmetic")
            at, features, qhi = visual
            h.index_copy_(0, at, features)
        xdt = torch.float16 if prompt else torch.float32
        x = self._buf("x", (rows, D), xdt)
        ext.rms(h, rows, self.w.layers[0].norms["input"], D, c.eps, 1.0, x)
        tap_out = self._buf("prompt_taps" if prompt else "taps", (rows, len(self.tap_layers), D)) if taps else None
        return {"lay": lay, "rows": rows, "prompt": prompt, "logits": logits, "h": h, "x": x, "taps": tap_out,
                "xdt": xdt, "next": 0, "qhi": qhi}

    @torch.inference_mode()
    def layers(self, state: dict, stop: int, marks=None) -> None:
        """Advance ``state`` through layers [state['next'], ``stop``). ``marks``: a list that receives (first layer,
        [CUDA event at entry, one after each layer]) (the leader's per-layer cost measurement), or None."""
        pool = self.pool
        c, ext = self.c, self.ext
        D = c.hidden
        if marks is not None:
            events = [torch.cuda.Event(enable_timing=True)]
            events[0].record()
            marks.append((state["next"], events))
        lay, rows, prompt, xdt = state["lay"], state["rows"], state["prompt"], state["xdt"]
        h, x, tap_out = state["h"], state["x"], state["taps"]
        red = self._buf("red", (rows, 2, D))
        o_red = self._buf("o_red", (rows, D))
        dense_in = self._buf("dense_in", (rows, D), xdt)
        expert_in = self._buf("expert_in", (rows, D), xdt)
        router_in = self._buf("router_in", (rows, D))
        logits_e = self._buf("router_logits", (rows, c.experts))
        ids_sel = self._buf("route_ids", (rows, c.top_k), torch.int32)
        weights_sel = self._buf("route_w", (rows, c.top_k))
        local_sel = self._buf("route_local", (rows, c.top_k), torch.int32)
        for i in range(state["next"], stop):
            layer = self.w.layers[i]
            n = layer.norms
            if layer.sliding:
                si = self._layer_index[i]
                d, kt, vt, pt, fmt = c.head_dim, pool.sk_tab[si], pool.sv_tab[si], pool.sp_tab[si], 0
                inv, ring, window, slots = self.inverse["sliding"], self.ring, c.window, self.ring
            else:
                fi = self._layer_index[i]
                d, kt, vt, pt, fmt = c.global_head_dim, pool.fk_tab[fi], pool.fv_tab[fi], None, pool.fmt
                inv, ring, window = self.inverse["full"], 0, 0
                # Decode/verify rows span the largest capacity, eager or graph: the split partition (keys per
                # split) is then fixed, so every forward of a segment shape is bitwise equal; splits wholly after
                # every query exit at once. Prompt chunks span their own keys.
                slots = -(-(lay.positions[0] + rows) // CHUNK) * CHUNK if prompt else self.alloc
            proj_n = layer.qkv.n
            if prompt:
                proj = self._matmul_prompt(x, layer.qkv)
            else:
                proj = self._buf("proj", (rows, proj_n))
                self._project(x, rows, layer.qkv, proj_n, proj, proj_n, False)
            q = self._buf("q", (rows, 2, d), torch.float16)
            ext.qkv_prep(proj, rows, 2, d, 1 if layer.sliding else 0, n["q"], n["k"], inv, lay.row_pos, lay.row_slot,
                         q, kt, vt, pt, ring, c.eps, fmt)
            att = self._buf("att", (rows, 2 * d), xdt)
            self._attention(q, lay, 2, d, kt, vt, pt, slots, window, att, fmt=fmt,
                            qhi=state["qhi"] if layer.sliding else None)
            if prompt:
                self._matmul_prompt(att, layer.o, o_red)
            else:
                self._project(att, rows, layer.o, D, o_red, D, False)
            o_src, o_world = self._reduce(o_red, "o_parts", prompt)
            ext.attn_tail(o_src, rows, o_world, rows * D, h, n["post_attn"], n["pre_ff"], n["pre_ff2"], n["router_scale"],
                          self.router_root, c.eps, dense_in, expert_in, router_in)
            dense_out, routed_out = red[:, 0], red[:, 1]
            width = self.w.dense_width
            # Decode rows from DENSE_FORK_MIN: the dense MLP (independent of routing until the FFN sum) runs on
            # dense_stream, forked here and joined before the cross-rank sum, so the kernels, their inputs and the
            # sum are the inline path's. Ownership: dense_in was written on the forward's stream before the fork;
            # the branch alone writes dense_act (target-owned, allocated on the forward's stream) and red's dense
            # half, which the routed experts never touch (they write the other half); everything that reads or
            # rewrites them runs after the join, and the next fork waits for the forward's stream.
            fork = not prompt and rows >= DENSE_FORK_MIN
            if fork:
                main, side = torch.cuda.current_stream(), self.dense_stream
                act = self._buf("dense_act", (rows, width))
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    self._dense(dense_in, rows, layer, act, dense_out)
            # routing (identical on every rank)
            if prompt:
                torch.mm(router_in, layer.router.float().t(), out=logits_e)
                ext.route(logits_e, rows, c.experts, c.top_k, n["expert_scale"], self.w.expert_first,
                          self.w.expert_count, ids_sel, weights_sel, local_sel)
            else:
                ext.router(router_in, rows, layer.router, c.experts, D, logits_e, self.router_counter, c.top_k,
                           n["expert_scale"], self.w.expert_first, self.w.expert_count, ids_sel, weights_sel,
                           local_sel)
            if prompt:
                gu = self._matmul_prompt(dense_in, layer.gate_up)
                act = (torch.nn.functional.gelu(gu[:, :width], approximate="tanh") * gu[:, width:]).half()
                dense_out.copy_(self._matmul_prompt(act, layer.down))
                self._experts_prompt(layer, expert_in, local_sel, weights_sel, routed_out, rows)
            else:
                if not fork:
                    self._dense(dense_in, rows, layer, self._buf("dense_act", (rows, width)), dense_out)
                ew = self.w.expert_width
                eact = self._buf("expert_act", (rows * c.top_k, ew))
                eg, ed = layer.experts_gate_up, layer.experts_down
                ext.w4_expert_gateup(expert_in, rows * c.top_k, c.top_k, local_sel, eg.codes, eg.scales,
                                     eg.rowmul, ew, D, eact)
                ext.w4_expert_down(eact, rows, c.top_k, local_sel, weights_sel, ed.codes, ed.scales, ed.rowmul,
                                   D, ew, routed_out, 2 * D)
            if fork:
                main.wait_stream(side)
            red_src, red_world = self._reduce(red, "red_parts", prompt)
            following = self.w.layers[i + 1].norms["input"] if i + 1 < len(self.w.layers) else self.w.norm
            tap = None
            if tap_out is not None and i in self.tap_layers:
                tap = tap_out[:, self.tap_layers.index(i)]
            if i + 1 == len(self.w.layers) and prompt:   # the head reads the final norm in FP32 on both paths
                x = state["x"] = self._buf("x_final", (rows, D))
            ext.ffn_tail(red_src, rows, red_world, rows * 2 * D, h, n["post_ff1"], n["post_ff2"], n["post_ff"],
                         n["scalar"], following, c.eps, x, tap)
            if marks is not None:
                events.append(torch.cuda.Event(enable_timing=True))
                events[-1].record()
        state["next"] = max(state["next"], stop)

    @torch.inference_mode()
    def end(self, state: dict):
        """The head over the finished state: (local_logits or None, taps or None), as ``forward``."""
        if state["next"] != len(self.w.layers):
            raise RuntimeError("a Gemma 4 forward ended before its last layer")
        rows, logits = state["rows"], state["logits"]
        out = None
        if logits != "none":
            out = self.head(state["x"], 0 if logits == "all" else rows - 1, rows)
        return out, state["taps"]

    def head(self, x, start, stop):
        """This rank's softcapped vocabulary-shard logits of the final rows ``x[start:stop]``, in the "logits"
        scratch (valid until the next head). Row-count invariant (bf16_rows), so any row split gives the same bits."""
        m = stop - start
        out = self._buf("logits", (m, self.shard))
        self.ext.bf16_rows(x[start:stop].contiguous(), m, self.w.head, self.shard, self.c.hidden, out, self.shard,
                           self.c.softcap)
        return out

    def _experts_prompt(self, layer, x16, local, weights, out, rows):
        """Prompt experts: one batch for short chunks, otherwise groups of sixteen.

        One host count read per layer prepares bounded group geometry. Original expert IDs and stable
        within-expert pair order survive packing; the final combine remains in original top-k slot order.
        """
        c = self.c
        ew = self.w.expert_width
        D = c.hidden
        E = self.w.expert_count
        pairs = rows * c.top_k
        flat = local.reshape(-1).long()
        valid = flat >= 0
        counts = torch.bincount(flat[valid], minlength=E)
        if rows < 64:
            # Below the observed 64-row GEMM tile, keep the original geometry
            # and avoid extra group launches and packing metadata transfers.
            width = max(1, int(counts.max().item()))
            groups, bases, packed_rows = [(0, E, width, 0)], None, E * width
        else:
            populations = counts.cpu().tolist()
            groups, bases, packed_rows = [], [], 0
            for first in range(0, E, 16):
                end = min(first + 16, E)
                width = max(populations[first:end])
                groups.append((first, end, width, packed_rows))
                bases.extend(packed_rows + expert * width for expert in range(end - first))
                packed_rows += (end - first) * width
        order = torch.argsort(torch.where(valid, flat, E), stable=True)        # local pairs grouped by expert
        starts = torch.cumsum(counts, 0) - counts
        sorted_e = torch.where(valid, flat, E)[order]
        keep = sorted_e < E
        order, sorted_e = order[keep], sorted_e[keep]
        slot = torch.arange(order.numel(), device=self.device) - starts[sorted_e]
        if bases is None:
            dest = sorted_e * width + slot
        else:
            expert_base = torch.tensor(bases, dtype=torch.int64, device=self.device)
            dest = expert_base[sorted_e] + slot
        index = torch.full((packed_rows,), rows, dtype=torch.long, device=self.device)   # pad -> zero row
        index[dest] = order // c.top_k
        padded = torch.cat([x16, x16.new_zeros((1, D))]).index_select(0, index)
        eg, ed = layer.experts_gate_up, layer.experts_down
        gu16 = self._buf("e_gu16", (E, 2 * ew, D), torch.float16)
        dn16 = self._buf("e_dn16", (E, D, ew), torch.float16)
        self.ext.w4_dequant(eg.codes, eg.scales, E * 2 * ew, D, gu16)
        self.ext.w4_dequant(ed.codes, ed.scales, E * D, ew, dn16)
        # Keep one output allocation, with no group-output concatenation. If this rank has no pairs,
        # a positive dummy extent satisfies the native boundary; every map entry is -1 so none is read.
        y = torch.empty((max(packed_rows, 1), D), dtype=torch.float32, device=self.device)
        for first, end, width, base in groups:
            if not width:
                continue
            stop = base + (end - first) * width
            x_group = padded[base:stop].view(end - first, width, D)
            gu = torch.bmm(x_group, gu16[first:end].transpose(1, 2), out_dtype=torch.float32)
            gu.mul_(eg.rowmul[first:end, None, :])
            act = (torch.nn.functional.gelu(gu[..., :ew], approximate="tanh") * gu[..., ew:]).half()
            torch.bmm(act, dn16[first:end].transpose(1, 2), out_dtype=torch.float32,
                      out=y[base:stop].view(end - first, width, D))
            del gu, act  # same-stream allocator reuse bounds intermediates to one group
        # Each retained original pair occurs once in order; dest is in [0, packed_rows).
        # Missing local pairs stay -1. Gather directly into the slot-ordered sum instead
        # of materializing [rows, top_k, D] and a separate tensor for every arithmetic step.
        pair_dest = torch.full((pairs,), -1, dtype=torch.int64, device=self.device)
        pair_dest[order] = dest
        self.ext.expert_prompt_combine(y, pair_dest.view(rows, c.top_k), weights,
                                      local, ed.rowmul, out)
