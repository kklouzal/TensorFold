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

from .target import Layout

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


def successor(compact: torch.Tensor, proposals, k: int, n: int, drawn=None, vocab: int = 0):
    """The device decision of a round's first ``k`` segments of ``n`` verify rows: (int64 [k] tokens each accepts,
    int64 [k] the next anchor). A row's token is the compact packet's greedy choice (``tp_rows.greedy_tokens``'
    rule: the first rank holding the row maximum, its column) or, for the rows of ``drawn`` = (int64 row index,
    int64 tokens), its device draw; a draw outside [0, vocab) (only a row whose NaN/+inf/no-finite check fails it on
    rank 0, so its stream ends) becomes token 0, which a run-ahead row may embed. Accepted: one plus the leading
    proposals equal to their rows' tokens (``draft_acceptance.accepted_prefix`` without the room and end cuts)."""
    rows = k * n
    best = compact[:, :rows]
    choice = best[:, :, 0].argmax(0)                     # first (lowest) rank among equal maxima
    tokens = best[:, :, 1].gather(0, choice[None])[0].long()
    if drawn is not None:
        index, drawn_tokens = drawn
        valid = (drawn_tokens >= 0) & (drawn_tokens < vocab)
        tokens.index_copy_(0, index, torch.where(valid, drawn_tokens, torch.zeros_like(drawn_tokens)))
    tokens = tokens.view(k, n)
    if n > 1:
        match = (tokens[:, :n - 1] == proposals.reshape(-1, n - 1)[:k]).long()
        counts = 1 + match.cumprod(1).sum(1)
    else:
        counts = torch.ones(k, dtype=torch.int64, device=tokens.device)
    return counts, tokens.gather(1, (counts - 1)[:, None])[:, 0]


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
        counts, anchors = successor(compact, proposals, k, n, drawn, vocab)
        starts = lay.seg(lay.heads[0])[1, :k].long() + counts
        rows = k * n
        lay.row_pos[:rows].copy_((starts[:, None] + torch.arange(n, device=starts.device)).reshape(-1))
        for H in lay.heads:
            lay.seg(H)[1, :k].copy_(starts)
        lay.ids32[0:rows:n].copy_(anchors)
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
