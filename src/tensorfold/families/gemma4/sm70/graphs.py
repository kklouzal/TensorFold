"""Batched decode shapes for Gemma 4 SM70: serial steps and DFlash rounds over B streams, eager or CUDA graphs.

A shape (mode, B) owns a Layout of B segments (one per stream, padded with the pad slot), its staged token
inputs and its outputs. Serial: one row per stream (its last token); serial-taps also appends the row's taps
to the drafter (drafting requests that take a serial round). Lookup: n rows per stream, its anchor and n - 1
copy proposals the host staged (prompt lookup), verified like a round's with every row's taps appended.
Round: the drafter proposes n - 1 rows per stream (n: the bucket's verify rows, engine ``round_rows``, at most
block, or fewer in a shallower round: ``verify_rows``; greedy, all-gathered argmax), the target verifies
[anchor, proposals] and the drafter appends every verified row's taps (positions a later block rewrites before
reading them). None leaves pending state, so a stream may switch modes between rounds. Outputs: per verify
row the all-gathered shard maxima (value, global index, NaN/+inf flag) [world, rows, 3]; the proposals; and
the local logit shard for requests that need complete rows (gathered after the replay).

Graphs are captured identically on every rank at startup (the bodies contain collectives) in one shared pool,
after an eager warm-up has grown every scratch buffer to its largest shape. Slots and positions arrive through
the layout's device tables, so one graph per shape serves every stream and position.

Run-ahead (``Shape.advance``, engine ``OP_AHEAD``): a shape's next round over the same streams can be staged on the
device from its last round's outputs, with no host decision: each segment's verify tokens as rank 0 would decide
them (the compact packet's greedy choice, or the segment's device draws), the accepted count (``accepted_prefix``
without its room/end cuts: the leader runs ahead only where neither can bind), the next anchor and positions. Every
rank holds the same all-gathered packet, proposals and draws, so every rank stages the same tables.
"""

from __future__ import annotations

import numpy as np
import torch

from tensorfold.cuda.tp_rows import compact_packet
from tensorfold.cuda.triton_launch import jit, tl

from .target import DECODE_ROWS, Layout

MODE_SERIAL, MODE_ROUND, MODE_SERIAL_TAPS = 1, 2, 3     # TAPS: serial steps that keep the drafter context
MODE_DEPTH = 16         # MODE_DEPTH + r: a DFlash round of r verify rows, fewer than the bucket's ``round_rows``
MODE_LOOKUP = 48        # MODE_LOOKUP + r: r verify rows of host-staged copy proposals (prompt lookup), taps kept
BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32)


def buckets(streams: int) -> tuple[int, ...]:
    """Batch sizes with a shape: the bucket ladder up to ``streams``, and ``streams`` itself."""
    return tuple(sorted({b for b in BUCKETS if b < streams} | {streams}))


def gathers_all(mode: int, count: int) -> bool:
    """Plain serial shapes of one row tile (the sampled/grammar/penalty path) gather every row's complete vocabulary
    inside the graph, as the C1 engine did: no eager collective after the replay, and no compact packet."""
    return mode == MODE_SERIAL and count <= 16


def drafts(mode: int) -> bool:
    """A DFlash round (the bucket's full depth, MODE_ROUND, or a shallower MODE_DEPTH + r), not a serial step."""
    return mode == MODE_ROUND or MODE_DEPTH < mode < MODE_LOOKUP


def looks_up(mode: int) -> bool:
    """A lookup round: the anchor and host-staged copy proposals verified (no drafter proposals; taps kept)."""
    return mode > MODE_LOOKUP


def verifies(mode: int) -> bool:
    """A round that verifies proposals (DFlash or lookup): its reply takes the accepted prefix, not one row."""
    return drafts(mode) or looks_up(mode)


def lookup_mode(rows: int) -> int:
    """The mode of a lookup round of ``rows`` verify rows (the anchor and ``rows - 1`` copy proposals)."""
    return MODE_LOOKUP + rows


def depth_mode(rows: int) -> int:
    """The mode of a DFlash round of ``rows`` verify rows shallower than its bucket's ``round_rows`` (adaptive depth)."""
    return MODE_DEPTH + rows


def verify_rows(round_rows, mode: int, count: int) -> int:
    """Verify rows a stream of shape (mode, count): the bucket's DFlash rows (``round_rows``), r for a shallower
    round MODE_DEPTH + r or a lookup round MODE_LOOKUP + r, one for serial shapes."""
    if mode == MODE_ROUND:
        return round_rows[count]
    if looks_up(mode):
        return mode - MODE_LOOKUP
    return mode - MODE_DEPTH if mode > MODE_DEPTH else 1


@jit(do_not_specialize=["compact", "proposals", "index", "drawn", "scratch", "seg_a", "seg_b", "row_pos", "ids32",
                        "starts", "anchors", "k", "n", "m", "vocab", "RANK_STRIDE"])
def _advance(compact, proposals, index, drawn, scratch, seg_a, seg_b, row_pos, ids32, starts, anchors, k, n, m,
             vocab, RANK_STRIDE, WORLD: tl.constexpr, KP: tl.constexpr, NP: tl.constexpr, MP: tl.constexpr,
             SEGS: tl.constexpr):
    """``Shape.advance`` in one program: the first ``k`` segments of ``n`` verify rows. A row's token is the
    compact packet's greedy choice (``tp_rows.greedy_tokens``' rule, torch's argmax over the ranks: the first
    maximum, NaN above every number) or, for the ``m`` rows ``index`` names, its device draw ``drawn``; a draw
    outside [0, vocab) (only a row whose NaN/+inf/no-finite check fails it on rank 0, so its stream ends) becomes
    token 0, which a run-ahead row may embed. Accepted: one plus the leading proposals equal to their rows' tokens
    (``draft_acceptance.accepted_prefix`` without the room and end cuts). Each segment's start moves on by its
    accepted count (int64 ``starts``; the int32 attention entries of the SEGS head counts and the rows' positions),
    its anchor (int64 ``anchors``) is its last accepted token and its anchor row's id. One specialization per
    (world, draws or none, head counts): KP and NP are the largest bucket and DECODE_ROWS (a DFlash block's limit)
    and no argument is specialized, so no shape or round compiles another (``Gemma4SM70Engine._warm_sampling``)."""
    g = tl.arange(0, KP)[:, None]
    j = tl.arange(0, NP)[None, :]
    valid = (g < k) & (j < n)
    row = g * n + j
    value = tl.load(compact + row * 3, valid, 0.0)
    column = tl.load(compact + row * 3 + 1, valid, 0.0)
    for r in tl.static_range(1, WORLD):
        v = tl.load(compact + r * RANK_STRIDE + row * 3, valid, 0.0)
        better = (v > value) | ((v != v) & (value == value))       # noqa: PLR0124 -- NaN tests
        value = tl.where(better, v, value)
        column = tl.where(better, tl.load(compact + r * RANK_STRIDE + row * 3 + 1, valid, 0.0), column)
    tokens = column.to(tl.int64)
    if MP > 0:
        tl.store(scratch + row, tokens, valid)
        tl.debug_barrier()
        i = tl.arange(0, MP)
        drawing = i < m
        token = tl.load(drawn + i, drawing, 0)
        tl.store(scratch + tl.load(index + i, drawing, 0), tl.where((token >= 0) & (token < vocab), token, 0), drawing)
        tl.debug_barrier()
        tokens = tl.load(scratch + row, valid, 0)
    proposal = tl.load(proposals + g * (n - 1) + j, valid & (j < n - 1), 0)
    first = tl.min(tl.where((tokens != proposal) & (j < n - 1), j, n - 1), 1)           # accepted - 1
    anchor = tl.sum(tl.where(j == first[:, None], tokens, 0), 1)
    segment = tl.arange(0, KP)
    live = segment < k
    start = tl.load(seg_a + segment, live, 0).to(tl.int64) + 1 + first
    tl.debug_barrier()                  # every replica read the old starts before any writes them
    tl.store(starts + segment, start, live)
    tl.store(anchors + segment, anchor, live)
    tl.store(seg_a + segment, start.to(tl.int32), live)
    if SEGS == 2:
        tl.store(seg_b + segment, start.to(tl.int32), live)
    tl.store(row_pos + row, (start[:, None] + j).to(tl.int32), valid)
    tl.store(ids32 + segment * n, anchor.to(tl.int32), live)


class Shape:
    def __init__(self, engine, mode: int, count: int):
        t = engine.target
        self.e, self.mode, self.count = engine, mode, count
        self.n = verify_rows(engine.round_rows, mode, count)
        heads = (2, engine.head.heads) if engine.head is not None else (2,)
        self.lay = Layout(t.device, self.n, count, heads, split=looks_up(mode))   # lookup: one-tile attention parts
        rows = self.lay.rows
        self.ids_host = np.zeros(rows, dtype=np.int32)
        self.ids = torch.zeros(rows, dtype=torch.int64, device=t.device)
        if drafts(mode):
            self.ids_host.fill(engine.head.mask_id)
            self.verify = torch.zeros(rows, dtype=torch.int64, device=t.device)
            index = torch.arange(rows, device=t.device)
            self.proposal_rows = index[index % self.n != 0].contiguous()
            m = count * (self.n - 1)
            self.prop_arange = torch.arange(m, device=t.device)
        # Plain serial shapes of one row tile (the sampled/grammar/penalty path) also gather every row's complete
        # vocabulary inside the graph, as the C1 engine did: no eager collective after the replay.
        self.gather_all = gathers_all(mode, count)
        self.full_rows = None
        self.graph = None
        self.scratch = torch.empty(rows, dtype=torch.int64, device=t.device)    # ``advance``: the rows' tokens
        self.row_index = torch.arange(rows, dtype=torch.int64, device=t.device)   # drawn row prefixes (engine)
        self.out = None
        self.local = None

    def stage(self, slots, positions, anchors, proposals=None):
        """``proposals`` (a lookup round): each segment's ``n - 1`` rows after its anchor."""
        self.ids_host[0::self.n] = anchors
        if proposals is not None:
            for g, rows in enumerate(proposals):
                self.ids_host[g * self.n + 1:(g + 1) * self.n] = rows
        self.lay.stage(slots, positions, self.ids_host)
        self.lay.upload()

    def advance(self, k, compact, proposals, drawn=None, vocab=0):
        """Stage, on the device, this shape's round after its last one over the same ``k`` streams (``successor``
        of that round's outputs ``compact``/``proposals``/``drawn``): each segment's positions move on by its
        accepted count and its anchor row takes the decided token; slots, row counts, mask rows and padding stay
        as the last ``stage`` left them. Stream-ordered behind the last round and before the next replay, which
        overwrites its outputs. -> (int64 [k] new segment starts, int64 [k] anchors)."""
        n, lay = self.n, self.lay
        dev = compact.device
        starts = torch.empty(k, dtype=torch.int64, device=dev)
        anchors = torch.empty(k, dtype=torch.int64, device=dev)
        index, tokens = drawn if drawn is not None else (starts, starts)        # not read without draws
        segs = [lay.seg(H)[1] for H in dict.fromkeys(lay.heads)]
        _advance[(1,)](compact, proposals if proposals is not None else starts, index, tokens, self.scratch,
                       segs[0], segs[-1], lay.row_pos, lay.ids32, starts, anchors, k, n,
                       0 if drawn is None else index.numel(), vocab, compact.stride(0), WORLD=compact.shape[0],
                       KP=BUCKETS[-1], NP=DECODE_ROWS, MP=0 if drawn is None else BUCKETS[-1] * DECODE_ROWS,
                       SEGS=len(segs), num_warps=4)
        return starts, anchors

    def _compact(self, local):
        t = self.e.target
        packed = compact_packet(local, t.rank)          # local: this rank's [rows, t.shard] logits
        recv = torch.empty((t.world,) + tuple(packed.shape), dtype=torch.float32, device=t.device)
        t.comm.all_gather(packed, recv)
        return recv

    def body(self):
        t, head = self.e.target, self.e.head
        self.ids.copy_(self.lay.ids32)          # staged int32 ids -> the embedding's int64 (captured)
        if not drafts(self.mode):
            append = self.mode == MODE_SERIAL_TAPS or looks_up(self.mode)
            local, taps = t.forward(self.ids, self.lay, prompt=False, logits="all", taps=append)
            if append:
                head.append(taps, self.lay)
            self.local = local
            if self.gather_all:                  # complete rows replace the compact maxima
                recv = torch.empty((t.world,) + tuple(local.shape), dtype=torch.float32, device=t.device)
                t.comm.all_gather(local, recv)
                self.full_rows = recv.permute(1, 0, 2).reshape(local.shape[0], -1)
                return None, None
            return self._compact(local), None
        drafted = head.logits(self.ids, self.lay)
        m = drafted.shape[0]
        values, index = drafted.max(dim=-1)
        packed = torch.stack([values, (index + t.rank * t.shard).float()], -1).contiguous()
        recv = torch.empty((t.world, m, 2), dtype=torch.float32, device=t.device)
        t.comm.all_gather(packed, recv)
        best = recv[:, :, 0].argmax(dim=0)          # first (lowest) rank among equal maxima
        proposals = recv[best, self.prop_arange, 1].long()
        self.verify.copy_(self.ids)
        self.verify.index_copy_(0, self.proposal_rows, proposals)
        local, taps = t.forward(self.verify, self.lay, prompt=False, logits="all", taps=True)
        head.append(taps, self.lay)
        self.local = local
        return self._compact(local), proposals

    def run(self):
        """Execute the staged shape: (compact [world, rows, 3], proposals or None) on device."""
        if self.graph is not None:
            self.graph.replay()
            return self.out
        return self.body()

    def capture(self, pool):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):          # warm allocations/kernels outside capture
                self.body()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=stream):
            self.out = self.body()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = graph
