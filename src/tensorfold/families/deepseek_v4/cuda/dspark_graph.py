"""One explicitly prepared DeepSeek-V4.1 draft/verify replay shape."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import torch

from tensorfold.cuda.tp_rows import compact_packet

from .dspark_weights import BLOCK as DRAFT_BLOCK, RING as DRAFT_RING
from .graphs import buckets, index_classes, smallest_class
from .kernels.triton_utils import jit, on_triton_device, tl, triton
from .target import BLOCK, DRAFT_TAP_LAYERS, Step


@dataclass(frozen=True)
class VerifyCommit:
    """Host owner's resolved preceding block, consumed once before the next use of its slot."""

    position: int
    rows: int
    accepted: int


@dataclass(frozen=True)
class VerifyEntry:
    slot: int
    position: int
    anchor: int
    pending: VerifyCommit | None = None
    noise: tuple[int, int] | None = None    # (keyed seed, inverse temperature FP64 bits) of a sampled lane


class VerifyOutput(NamedTuple):
    compact: torch.Tensor                    # [world, rows + 1, 3]: each rank's packet rows, then its status row
    drafts: torch.Tensor                     # [lanes, depth]; -1: not verified (a shape that shares its rows)
    local_logits: torch.Tensor
    full_logits: torch.Tensor | None = None
    sampled: torch.Tensor | None = None      # device-sampled lanes' keyed tokens, their rows in vector order
    # rank 0 after a run-ahead launch: the preceding vector's device-committed counts (pinned host) and the event
    # after which they and that vector's outputs have landed
    accepted: tuple[torch.Tensor, object] | None = None


# End tokens a device decision compares against (the AHEAD / COMMIT_DEVICE frames carry at most 16): a fixed block,
# with the count unspecialized, so one startup compile per shape serves every end-token list.
MAX_END_TOKENS = 16
# Rank 0 with expert balancing stages one more frame row: its column 0 is the frame's expert-sample flag (0 off, 2
# decode), which every capture's router reads (``Step.expert_sample``). Each frame's staging writes it: the frame's
# host upload (``SpecShape._stage``) or, for a run-ahead successor, the acceptance launch from the decision upload.
EXPERT_ROW = 7
# A copying lane's drafts past the head's block (``_extend_lanes``): COPY_TOKENS of what may follow its text are staged
# per slot at a time, and each such draft counts as kept with the chance COPY_CONFIDENCE is the logit of (0.925: 36
# replayed coding-agent turns, 2026-12-22, one stream: of the copies whose first five tokens held, each later one held
# with .92-.93).
COPY_TOKENS = 128
COPY_CONFIDENCE = 2.5


@jit(do_not_specialize=["n_eos"])
def _accept_lanes(compact, drafts, rooms, stops, picks, eos, sampled, staged, counts, expert_sample, n_eos,
                  RANK_STRIDE, DRAFT_STRIDE, STAGED_STRIDE, ROWS: tl.constexpr, RP: tl.constexpr, WORLD: tl.constexpr,
                  EP: tl.constexpr, SAMPLED: tl.constexpr, FLAG_ROW: tl.constexpr):
    """``SpecShape.accept`` for lane program_id(0): one launch for every lane (its torch ops, value for value).
    With ``expert_sample`` (rank 0's staged frame has the flag row), lane 0 also stages the next run's flag."""
    i = tl.program_id(0)
    if expert_sample is not None:  # noqa: SIM102 - a compile-time specialization around a runtime branch
        if i == 0:
            tl.store(staged + FLAG_ROW * STAGED_STRIDE, tl.load(expert_sample))
    j = tl.arange(0, RP)
    live = j < ROWS
    at = compact + (i * ROWS + j) * 3
    best = tl.load(at, live, 0.0)
    token = tl.load(at + 1, live, 0.0)
    bad = tl.load(at + 2, live, 0.0) != 0
    # argmax over the ranks: the first maximum, a NaN above any number (x != x: the NaN test without libdevice,
    # absent under the interpreter)
    for r in tl.static_range(1, WORLD):
        value = tl.load(at + r * RANK_STRIDE, live, 0.0)
        take = (value > best) | ((value != value) & (best == best))  # noqa: PLR0124
        best = tl.where(take, value, best)
        token = tl.where(take, tl.load(at + r * RANK_STRIDE + 1, live, 0.0), token)
        bad = bad | (tl.load(at + r * RANK_STRIDE + 2, live, 0.0) != 0)
    error = live & (bad | (best != best) | (tl.abs(best) == float("inf")))  # noqa: PLR0124
    tokens = token.to(tl.int64)
    if SAMPLED:
        pick = tl.load(picks + i)
        tokens = tl.where(pick >= 0, tl.load(sampled + pick * ROWS + j, live & (pick >= 0), 0), tokens)
    room = tl.load(rooms + i)
    head = j < ROWS - 1
    e = tl.arange(0, EP)
    on = (e < n_eos) & (((tl.load(stops + i) >> e) & 1) != 0)      # the end tokens that end this lane
    ends = tl.max(((tokens[:, None] == tl.load(eos + e, on, 0)[None, :]) & on[None, :]).to(tl.int32), 1) != 0
    go = head & (tokens == tl.load(drafts + i * DRAFT_STRIDE + j, head, 0)) & (j + 1 < room)
    go = tl.where(ends, j < 0, go)
    chosen = 1 + tl.min(tl.where(go | (j >= ROWS - 1), ROWS - 1, j), 0)     # 1 + the leading continued rows
    failed = (tl.max((error & (j < chosen)).to(tl.int32), 0) != 0) | (room <= 0)
    count = tl.where(failed, 0, chosen).to(tl.int64)
    tl.store(counts + i, count)
    anchor = tl.sum(tl.where(j == chosen - 1, tokens, 0), 0)
    tl.store(staged + i, tl.where(failed, tl.load(staged + i), anchor))
    tl.store(staged + STAGED_STRIDE + i, tl.load(staged + STAGED_STRIDE + i) + count)
    tl.store(staged + 3 * STAGED_STRIDE + i, count)
    tl.store(staged + 4 * STAGED_STRIDE + i, tl.load(staged + 2 * STAGED_STRIDE + i))


@jit
def _status_words(engram, first, second, third, out):
    """``SpecShape._status_row``'s torch operations in one launch, for up to three C2 states (None: absent)."""
    word = tl.load(engram).to(tl.int64)
    bad, most = (word != 0).to(tl.int64), word * 0
    if first is not None:
        c2 = tl.load(first).to(tl.int64)
        bad += (c2 != 0).to(tl.int64)
        most = c2
    if second is not None:
        c2 = tl.load(second).to(tl.int64)
        bad += (c2 != 0).to(tl.int64)
        most = tl.maximum(most, c2)
    if third is not None:
        c2 = tl.load(third).to(tl.int64)
        bad += (c2 != 0).to(tl.int64)
        most = tl.maximum(most, c2)
    tl.store(out, bad.to(tl.float32))
    tl.store(out + 1, word.to(tl.float32))
    tl.store(out + 2, most.to(tl.float32))


def shared_rows(confidence: torch.Tensor, live: torch.Tensor, budget: int) -> torch.Tensor:
    """How many rows each lane verifies (int64 [lanes], its anchor's included) when the vector verifies ``budget``
    drafts: the drafts likeliest to be kept. A draft is kept only if every draft before it is, so its chance is the
    product of the ``confidence`` sigmoids (FP32 [lanes, depth] logits; NaN counts as no chance) up to it, which never
    rises along a lane: the choice is a prefix of every lane. Ties go to the earlier draft, then the lower lane; a lane
    that is not ``live`` has no chance. The rule of ``_share_rows``, in torch operations: the greedy order of arXiv
    2607.05147, 3.2.2, at a fixed row count."""
    lanes, depth = confidence.shape
    chance = torch.where(confidence == confidence, torch.sigmoid(confidence), 0.0).cumprod(1) * live[:, None]
    order = chance.t().reshape(-1).sort(descending=True, stable=True).indices[:budget]
    return 1 + torch.bincount(order % lanes, minlength=lanes)


def chosen_size(confidence: torch.Tensor, live: torch.Tensor, sizes: tuple[int, ...], price: float) -> int:
    """Which of the vector's verify row counts ``sizes`` (ascending) a frame runs: the one whose drafts (the likeliest,
    ``shared_rows``) add the most expected tokens over ``price``, the tokens the lanes would have kept in the time one
    more row takes. The first of equal ones."""
    lanes = confidence.shape[0]
    chance = torch.where(confidence == confidence, torch.sigmoid(confidence), 0.0).cumprod(1) * live[:, None]
    worth = (chance.reshape(-1).sort(descending=True).values - price).cumsum(0)
    values = [worth[size - lanes - 1].item() for size in sizes]
    return values.index(max(values))


@jit(do_not_specialize=["forced"])        # the warm-up's forced launches compile the kernel the captured frame runs
def _share_rows(confidence, stride, drafts, staged, staged_stride, ids, positions, valid, token_req, qsl, row_of, kept,
                sizes, flags, price, forced, SIZES: tl.constexpr, KP: tl.constexpr, LANES: tl.constexpr,
                LP: tl.constexpr, DEPTH: tl.constexpr, SCRATCH: tl.constexpr):
    """``chosen_size`` (of ``sizes`` int32 [SIZES]; ``forced`` >= 0: that one) and ``shared_rows`` for the whole vector
    in one program, and the frame's row tensors from them: lane i's anchor and its chosen drafts at rows ``qsl[i]``
    onward. ``flags`` [SIZES]: true at the chosen size. ``row_of[i * (DEPTH + 1) + j]``: the verify row of lane i's
    block row j (its last row past its end); ``kept``: the drafts with -1 in place of those not verified, which ends
    every acceptance rule there (no target token is negative)."""
    i = tl.arange(0, LP)
    at_size = tl.arange(0, KP)
    lane = i < LANES
    slot = tl.load(staged + 2 * staged_stride + i, lane, SCRATCH)
    live = lane & (slot != SCRATCH)
    budgets = tl.load(sizes + at_size, at_size < SIZES, LANES) - LANES
    counts = lane[:, None].to(tl.int32) + tl.zeros([LP, KP], tl.int32)     # each lane's rows at each size
    worth = tl.zeros([KP], tl.float32)
    chance = live.to(tl.float32)
    for j in tl.static_range(DEPTH):
        c = tl.load(confidence + i * stride + j, lane, 0.0)
        chance = chance * tl.where(c == c, 1.0 / (1.0 + tl.exp(-c)), 0.0)  # noqa: PLR0124
        other = live.to(tl.float32)
        ahead = tl.zeros([LP], tl.int32)
        for k in tl.static_range(DEPTH):
            d = tl.load(confidence + i * stride + k, lane, 0.0)
            other = other * tl.where(d == d, 1.0 / (1.0 + tl.exp(-d)), 0.0)  # noqa: PLR0124
            before = other[None, :] > chance[:, None]
            if k < j:
                before = before | (other[None, :] == chance[:, None])
            if k == j:
                before = before | ((other[None, :] == chance[:, None]) & (i[None, :] < i[:, None]))
            ahead += tl.sum((before & lane[None, :]).to(tl.int32), 1)
        verified = lane[:, None] & (ahead[:, None] < budgets[None, :])
        counts += verified.to(tl.int32)
        worth += tl.sum(tl.where(verified, chance[:, None] - price, 0.0), 0)
    worth = tl.where(at_size < SIZES, worth, float("-inf"))
    best = tl.min(tl.where(worth == tl.max(worth, 0), at_size, KP), 0)
    chosen = at_size == tl.where(forced < 0, best, forced)
    tl.store(flags + at_size, chosen, at_size < SIZES)
    rows = tl.max(tl.where(chosen[None, :], counts, 0), 1)
    # summed as FP32 (exact: at most 96 rows), because the Triton interpreter widens an int32 sum to int64 and would
    # store it past the int32 ``qsl``
    start = tl.sum(tl.where(i[None, :] < i[:, None], rows[None, :].to(tl.float32), 0.0), 1).to(tl.int32)
    tl.store(qsl + i + 1, start + rows, lane)
    first = tl.load(staged + staged_stride + i, lane, 0)
    for j in tl.static_range(DEPTH + 1):
        on = lane & (j < rows)
        at = start + j
        if j == 0:
            token = tl.load(staged + i, lane, 0)
        else:
            token = tl.load(drafts + i * DEPTH + j - 1, lane, 0)
            tl.store(kept + i * DEPTH + j - 1, tl.where(on, token, -1), lane)
        tl.store(ids + at, token, on)
        tl.store(positions + at, first + j, on)
        tl.store(valid + at, live, on)
        tl.store(token_req + at, i, on)
        tl.store(row_of + i * (DEPTH + 1) + j, (start + tl.minimum(j, rows - 1)).to(tl.int64), lane)


def extended_drafts(copies, slots, positions, drafts, confidence, depth: int):
    """(drafts, confidence) of ``depth`` columns: the head's, then, on a lane whose staged continuation (``copies``
    [slots, 1 + COPY_TOKENS]: the position of its first token, the tokens, -1 past them) holds every draft of the head
    at its position, the tokens that follow them there, each with COPY_CONFIDENCE; elsewhere token 0 without a chance.
    The rule of ``_extend_lanes``, in torch operations."""
    own = drafts.shape[1]
    row = copies[slots]
    index = positions[:, None] - row[:, :1] + 1 + torch.arange(depth, device=drafts.device)
    known = (index >= 0) & (index < COPY_TOKENS)
    told = torch.where(known, row[:, 1:].gather(1, index.clamp(0, COPY_TOKENS - 1)), -1)
    more = (told[:, :own] == drafts).all(1, keepdim=True) & (told[:, own:] >= 0)
    return (torch.cat((drafts, torch.where(more, told[:, own:], 0)), 1),
            torch.cat((confidence, torch.where(more, COPY_CONFIDENCE, float("-inf"))), 1))


@jit
def _extend_lanes(copies, copies_stride, slots, positions, drafts, confidence, stride, out_drafts, out_confidence, logit,
                  OWN: tl.constexpr, DEPTH: tl.constexpr, TOKENS: tl.constexpr, DP: tl.constexpr):
    """``extended_drafts`` for lane program_id(0)."""
    i = tl.program_id(0)
    j = tl.arange(0, DP)
    row = copies + tl.load(slots + i) * copies_stride
    index = tl.load(positions + i) - tl.load(row) + 1 + j
    told = tl.load(row + 1 + index, (j < DEPTH) & (index >= 0) & (index < TOKENS), -1)
    head = j < OWN
    own = tl.load(drafts + i * OWN + j, head, 0)
    agree = tl.min(tl.where(head, (told == own).to(tl.int32), 1), 0) != 0
    more = agree & (told >= 0)
    tl.store(out_drafts + i * DEPTH + j, tl.where(head, own, tl.where(more, told, 0)), j < DEPTH)
    chance = tl.where(head, tl.load(confidence + i * stride + j, head, 0.0), tl.where(more, logit, float("-inf")))
    tl.store(out_confidence + i * DEPTH + j, chance, j < DEPTH)


class SpecShape:
    """One (bucket, depth, index context) for identical rank-ordered calls. The index context is one of the
    decode indexer's classes (``graphs.index_classes``) and bounds every verified row's end (position + rows).

    The caller owns pending blocks across all shapes. Supply a pending commit
    exactly once for a still-owned previous block, only after rank 0 read every
    rank's clean status row of that block's packet, except that a run-ahead
    successor (``accept``) commits the block before rank 0 reads it, and rank 0
    refuses the block's packet before publishing anything decided from it. The
    run's first kernels write the commit, and the next packet's status rows
    report its failure. Settle
    ending/canceled slots before any read, detach, reset or reuse. The slot-page table, target
    state, head weights and draft ring must retain their storage for this
    shape's entire graph lifetime. Do not run two shapes concurrently on
    those owners. Device results are stream-ordered and valid through the
    next run's submission; a consumer must finish its reads before reuse.
    After a failed submission retire the cohort using the engine's failure
    policy; do not retry a frame that may already have consumed its receipt.

    Depth zero here refreshes draft context. The normal no-drafter decode
    graph remains a separate owner.

    ``copies``: the owner's table of staged continuations (``FixedVerifyOwner.stage_copy``).
    ``depth`` may then pass the head's block: a lane's drafts continue with
    its staged tokens where these agree with the whole block
    (``extended_drafts``), and share the rows like the others.

    ``tokens``: the frame's verify rows, by default every lane's anchor and
    drafts. Fewer are shared among the lanes on the device, each frame anew:
    the drafts the head thinks likeliest to be kept (``shared_rows``). What
    the frame returns keeps the full [bucket, depth + 1] layout, with -1 for
    a draft it did not verify. Which drafts are verified never changes a
    token: each one is the target's own choice at its position (its maximum,
    or the keyed draw of its seed and position). The ranking may therefore
    read every draft's confidence; under rejection sampling, which tests
    drafts against the drafter's probabilities, that would bias the reply.

    ``menu``: (row counts below ``tokens``, ascending; the price of a row in
    tokens). Each frame then verifies one of those counts or ``tokens``,
    chosen on the device from the same confidences (``chosen_size``). A
    captured frame holds one target forward per count, each the body of a
    conditional graph node, and the device runs the chosen one: the host
    neither waits for the choice nor learns it, and reads the same outputs.
    """

    def __init__(self, engine, head, spec, bucket: int, depth: int, index_context: int, *,
                 use_prepared_embedding: bool = False, tokens: int | None = None,
                 menu: tuple[tuple[int, ...], float] | None = None, copies: torch.Tensor | None = None):
        target = engine.target
        if (type(bucket) is not int or type(depth) is not int or type(index_context) is not int
                or bucket not in buckets(engine.streams) or index_context not in index_classes(engine.context)
                or not 0 <= depth <= (DRAFT_BLOCK if copies is None else spec.max_rows - 1)):
            raise ValueError("DSpark requires an admitted bucket, depth and index class")
        rows = depth + 1
        tokens = bucket * rows if tokens is None else tokens
        if type(tokens) is not int or not (bucket < tokens or not depth) or tokens > bucket * rows:
            raise ValueError("a DSpark frame verifies every anchor, at least one draft and at most every draft")
        if tokens > min(DRAFT_RING, target.hash_state.max_tokens):
            raise ValueError("DSpark verify rows exceed the shape's scratch ring or target budget")
        fewer, self.price = menu or ((), 0.0)
        self.sizes = (*fewer, tokens)                 # the row counts a frame may verify
        if (any(type(size) is not int for size in fewer) or fewer and not bucket < fewer[0]
                or any(a >= b for a, b in zip(self.sizes, self.sizes[1:]))
                or menu is not None and not (fewer and 0 < self.price < 1)):
            raise ValueError("a DSpark row menu lists ascending counts between the anchors and the frame's rows, and a "
                             "price of a row between 0 and 1 token")
        self.engine, self.target, self.head, self.spec = engine, target, head, spec
        self._embed = None if use_prepared_embedding or depth == 0 else target.embed
        self.bucket, self.depth, self.index_context = bucket, depth, index_context
        self.rows, self.tokens = rows, tokens         # a lane's rows in the outputs; the frame's verify rows
        self.copies = copies if depth > DRAFT_BLOCK else None
        self.shared = tokens < bucket * rows or bool(fewer) or self.copies is not None
        self.scratch = engine.slots - 1
        self._page_table = engine.slot_pages.table
        device = target.device
        if spec._target is not target:
            raise ValueError("DSpark verify state belongs to another target")
        if (spec.slots != self.scratch
                or self._page_table.shape != (engine.slots, engine.slot_pages.width)
                or self._page_table.dtype != torch.int32 or self._page_table.device != device
                or not self._page_table.is_contiguous()
                or head.ring.shape != (engine.slots, len(DRAFT_TAP_LAYERS), DRAFT_RING, target.g.head_dim)
                or head.ring.dtype != torch.float16 or head.ring.device != device or not head.ring.is_contiguous()):
            raise ValueError("DSpark requires contiguous device page storage and the prepared draft ring")
        # anchor, position, slot, pending accepted count, pending slot, keyed seed, inverse temperature FP64 bits,
        # and on rank 0 with expert balancing the expert-sample flag (EXPERT_ROW, column 0; zero elsewhere)
        self.expert_sampled = getattr(target, "expert_usage", None) is not None
        staged_rows = EXPERT_ROW + self.expert_sampled
        self._host = np.empty((staged_rows, bucket), dtype=np.int64)
        self._padding = np.zeros((staged_rows, 1), dtype=np.int64)
        self._padding[:5, 0] = engine.geometry.bos, 0, self.scratch, -1, self.scratch
        self._staged = torch.empty((staged_rows, bucket), dtype=torch.int64, device=device)
        self.commit_slots = torch.full((bucket,), self.scratch, dtype=torch.int32, device=device)
        self.offsets = torch.arange(rows, dtype=torch.int64, device=device)
        self.row_indices = torch.arange(tokens, dtype=torch.int64, device=device)
        self.taps = torch.empty((tokens, len(DRAFT_TAP_LAYERS) * target.g.hidden), dtype=torch.float16, device=device)
        self.empty_drafts = torch.empty((bucket, 0), dtype=torch.int64, device=device)
        # Every rank's packet rows plus its status row (``status_row``), gathered in the same collective.
        self.compact = torch.empty((engine.world, bucket * rows + 1, 3), dtype=torch.float32, device=device)
        # Shared rows: the verify row of each [bucket, rows] output row, and the drafts verified (-1: not verified).
        # ``_sizes`` and ``_flags``: the row counts, and which of them a frame runs (``_share_rows``).
        self.row_of = self.kept = self._sizes = self._flags = None
        if self.shared:
            self.row_of = torch.empty(bucket * rows, dtype=torch.int64, device=device)
            self.kept = torch.empty((bucket, depth), dtype=torch.int64, device=device)
            self._sizes = torch.tensor(self.sizes, dtype=torch.int32, device=device)
            self._flags = torch.zeros(len(self.sizes), dtype=torch.bool, device=device)
        self._extended = None if self.copies is None else (
            torch.empty((bucket, depth), dtype=torch.int64, device=device),
            torch.empty((bucket, depth), dtype=torch.float32, device=device))
        even = [i * tokens // bucket for i in range(bucket + 1)]    # shared: a nominal split, rewritten by each frame
        self._status = (target.hash_state.err, *(state.err for state in target.c2.values()))     # one word each
        if len(self._status) > 4:
            raise ValueError("a DSpark verify frame reports the Engram and at most three C2 states")
        self.step = Step(
            ids=torch.empty(tokens, dtype=torch.int64, device=device),
            positions=torch.empty(tokens, dtype=torch.int64, device=device),
            valid=torch.empty(tokens, dtype=torch.bool, device=device),
            token_req=torch.tensor([i for i in range(bucket) for _ in range(even[i], even[i + 1])], dtype=torch.int32,
                                   device=device),
            qsl=torch.tensor(even, dtype=torch.int32, device=device),
            qsl_cpu=even,
            num_reqs=bucket,
            req_slot=torch.full((bucket + 8,), self.scratch, dtype=torch.int32, device=device),
            block_table=torch.empty((bucket, engine.slot_pages.width), dtype=torch.int32, device=device),
            prefill=[],
            decode_index=None,
            single_token_slots=depth == 0,
            spec=spec if depth else None,
            expert_sample=self._staged[EXPERT_ROW, 0] if self.expert_sampled else None,
        )
        # One forward per row count, over the first rows of the same tensors.
        self.steps = tuple(replace(
            self.step, qsl_cpu=[i * size // bucket for i in range(bucket + 1)],
            **{name: getattr(self.step, name)[:size] for name in ("ids", "positions", "valid", "token_req")})
            for size in fewer) + (self.step,)
        for step in self.steps:
            spec.validate_step(target, step)   # even depth zero may settle a prior verify block
        self.graph = None
        self._graph_out = None
        self._outs = None       # (drafts, logits) buffers outside the shared capture pool (``capture``)

    def _stage(self, entries, expert_sample=0):
        if expert_sample not in (0, 2) or expert_sample and not self.expert_sampled:
            raise ValueError("a DSpark verify frame samples decode routes only on rank 0 with expert balancing")
        if len(entries) > self.bucket:
            raise ValueError("DSpark frame exceeds its prepared bucket")
        seen = set()
        owned = self.target.pool.owned
        for entry in entries:
            if (type(entry) is not VerifyEntry or any(type(v) is not int for v in (
                    entry.slot, entry.position, entry.anchor))
                    or entry.noise is not None and (
                        type(entry.noise) is not tuple or len(entry.noise) != 2
                        or any(type(v) is not int or not -(1 << 63) <= v < 1 << 63 for v in entry.noise))):
                raise ValueError("DSpark verify entries require integer slot, position and token")
            slot, pos = entry.slot, entry.position
            end = pos + self.rows
            pages = owned.get(slot, ())
            if (slot in seen or not 0 <= slot < self.scratch or not 0 <= pos
                    or end > self.index_context or end > len(pages) * BLOCK
                    or not 0 <= entry.anchor < self.engine.geometry.vocab):
                raise ValueError("DSpark frame has an invalid or duplicate live slot, position or token")
            seen.add(slot)
            pending = entry.pending
            if pending is not None and (
                type(pending) is not VerifyCommit
                or any(type(v) is not int for v in (pending.position, pending.rows, pending.accepted))
                or not 0 <= pending.position
                or not 2 <= pending.rows <= self.spec.max_rows
                or not 0 <= pending.accepted <= pending.rows
                or pending.position + pending.rows > min(self.engine.context, len(pages) * BLOCK)
                or pending.position + pending.accepted != pos
            ):
                raise ValueError("DSpark pending verify count does not lead to the next anchor")
        host = self._host
        host[:] = self._padding
        for i, entry in enumerate(entries):
            host[:3, i] = entry.anchor, entry.position, entry.slot
            if entry.pending is not None:
                host[3:5, i] = entry.pending.accepted, entry.slot
            if entry.noise is not None:
                host[5:7, i] = entry.noise
        if self.expert_sampled:
            host[EXPERT_ROW, 0] = expert_sample
        # Like SlotPages.set, the pageable input is staged before the host can rewrite it.
        self._staged.copy_(torch.from_numpy(host), non_blocking=True)

    def _head_logits(self, value):
        return self.target._linear(value, self.target.w.head).float()

    def _body(self, size: int | None = None, stream=None):
        """The frame. ``size``: the row count to run by its index, whatever the confidences say. ``stream``: the stream
        a captured frame's menu bodies run on (``_menu``)."""
        # Every sum of the frame, the drafter's and the target's, selects its path with the verify limit; the path is
        # chosen here, at capture, so replays keep it (collectives.py).
        from .collectives import HIER_MAX, VERIFY_LL_MAX

        coll = self.target.c
        prior = coll.ll_max, coll.hier_max
        coll.ll_max = VERIFY_LL_MAX
        if len(self.steps) > 1:
            coll.hier_max = HIER_MAX    # a menu's bodies cannot run NCCL, which ETP 2 and 1 take past 16 and 11 rows
        try:
            hidden = self.target.g.hidden
            if len(self.steps) > 1 and coll.path(max(self.sizes) * hidden, hidden) == "nccl":
                raise RuntimeError(f"the DSpark row menu {self.sizes} needs the small NVLink collectives for "
                                   f"{max(self.sizes)} rows, which this host or its settings leave to NCCL; give "
                                   "TENSORFOLD_DS41_EXPERIMENT_DRAFT_ROWS one row count per width")
            return self._frame(size, stream)
        finally:
            coll.ll_max, coll.hier_max = prior

    def _frame(self, size, stream):
        target, step = self.target, self.step
        # The staged pending blocks commit first (scratch slots and count -1 skip), before this frame's snapshot,
        # backups and writes; any failure stays in the sticky status this run's packet reports.
        self.commit_slots.copy_(self._staged[4])
        self.spec.commit(self.commit_slots, self._staged[3])
        anchors, positions, slots = self._staged[:3]
        step.req_slot[:self.bucket].copy_(slots)
        noise = self._staged[5], self._staged[6].view(torch.float64)
        if self.shared:
            drafts, confidence = self.head.draft(anchors, positions, slots, self._embed, self._head_logits,
                                                 depth=min(self.depth, DRAFT_BLOCK), noise=noise, confidence=True)
            if self.copies is not None:
                drafts, confidence = self._extend(drafts, confidence, positions, slots)
            drafts = self._share(drafts, confidence, size)
        else:
            # one launch each, into [bucket, rows] views of the step's row tensors
            blocks = (self.bucket, self.rows)
            torch.ne(slots[:, None].expand(blocks), self.scratch, out=step.valid.view(blocks))
            ids = step.ids.view(blocks)
            ids[:, 0].copy_(anchors)
            # the drafts land in the step's ids (row j + 1 of each block): they live, like compact, until the next frame
            if not self.depth:
                drafts = self.empty_drafts
            else:
                drafts = self.head.draft(anchors, positions, slots, self._embed, self._head_logits, depth=self.depth,
                                         noise=noise, out=ids[:, 1:])
            torch.add(positions[:, None], self.offsets, out=step.positions.view(blocks))
        torch.index_select(self._page_table, 0, step.req_slot[:self.bucket], out=step.block_table)
        return self._verify(step, drafts) if len(self.steps) == 1 else self._menu(drafts, stream)

    def _menu(self, drafts, stream) -> VerifyOutput:
        """Run the forward of the chosen row count. A captured frame holds them all, each in a conditional node: a
        body is a capture of its own, which may not use a stream the enclosing capture used. The bodies run on
        ``stream``, the one the other shapes are captured on, so they reuse those shapes' temporaries (the allocator
        reuses a pool's blocks per stream); the target's second stream is theirs alone, the frame around them uses
        neither."""
        capturing = self._flags.is_cuda and torch.cuda.is_current_stream_capturing()
        graph = torch.cuda.CUDAGraph.get_currently_capturing_graph() if capturing else None
        output = None
        for flag, step in zip(self._flags, self.steps, strict=True):
            if graph is None:
                if flag.item():
                    output = self._verify(step, drafts)
                continue
            graph.begin_capture_to_if_node(flag)
            try:
                body = torch.cuda.current_stream()
                stream.wait_stream(body)
                with torch.cuda.stream(stream):
                    output = self._verify(step, drafts)
                body.wait_stream(stream)
            finally:
                graph.end_capture_to_conditional_node()
        return output

    def _verify(self, step, drafts) -> VerifyOutput:
        target, slots = self.target, self._staged[2]
        indices = self.row_indices[:step.ids.shape[0]]
        taps = self.taps[:step.ids.shape[0]]
        prior = target.index_context
        target.index_context = self.index_context
        try:
            state = target.begin(step)
            target.layers_with_draft_taps(state, target.units, indices, taps)
            # every verify row, in order (indices), into the frame's own rows when they are its output's
            logits = target.end(state, slice(None), out=None if self._outs is None or self.shared else self._outs[1])
        finally:
            target.index_context = prior
        # Only live slots can expose draft context. Scratch rows use distinct
        # physical destinations and retain the staged rotary positions.
        owners = slots.index_select(0, step.token_req) if self.shared else slots.repeat_interleave(self.rows)
        self.head.insert_context(owners, taps, step.positions, padding=(self.scratch, indices))
        packet = self._packet(logits)
        self.engine.comm.all_gather(packet, self.compact)
        if self._outs is None:
            return VerifyOutput(self.compact, drafts, logits.index_select(0, self.row_of) if self.shared else logits)
        # Captured shapes share one pool, so a frame's outputs, read after later frames run, live in its own buffers.
        self._outs[0].copy_(drafts)
        if self.shared:
            torch.index_select(logits, 0, self.row_of, out=self._outs[1])
        return VerifyOutput(self.compact, *self._outs)

    def _packet(self, logits) -> torch.Tensor:
        """This rank's compact packet of the output rows, then its status row: FP32 [bucket * rows + 1, 3]."""
        if not on_triton_device(logits):
            packet = compact_packet(logits, self.engine.rank)
            if self.shared:
                packet = packet.index_select(0, self.row_of)
            return torch.cat((packet, self._status_row()[None]))
        from tensorfold.cuda.tp_rows_triton import row_packet

        packet = torch.empty(self.compact.shape[1:], dtype=torch.float32, device=logits.device)
        if self.shared:
            torch.index_select(row_packet(logits, self.engine.rank), 0, self.row_of, out=packet[:-1])
        else:
            row_packet(logits, self.engine.rank, packet[:-1])
        _status_words[(1,)](*self._status, *(None,) * (4 - len(self._status)), packet[-1:])
        return packet

    def _extend(self, drafts, confidence, positions, slots):
        """The head's drafts and confidences, continued by the lanes' staged copies (``extended_drafts``)."""
        if not on_triton_device(drafts):
            return extended_drafts(self.copies, slots, positions, drafts, confidence, self.depth)
        _extend_lanes[(self.bucket,)](
            self.copies, self.copies.stride(0), slots, positions, drafts.contiguous(), confidence, confidence.stride(0),
            *self._extended, COPY_CONFIDENCE, OWN=drafts.shape[1], DEPTH=self.depth, TOKENS=COPY_TOKENS,
            DP=triton.next_power_of_2(self.depth), num_warps=1)
        return self._extended

    def _share(self, drafts, confidence, size: int | None = None) -> torch.Tensor:
        """Choose this frame's row count (``chosen_size``, or the one at index ``size``) and lay out its rows
        (``shared_rows``) in the step's tensors; the verified drafts (``kept``)."""
        staged = self._staged
        if on_triton_device(staged):
            step = self.step
            _share_rows[(1,)](confidence, confidence.stride(0), drafts, staged, staged.stride(0), step.ids,
                              step.positions, step.valid, step.token_req, step.qsl, self.row_of, self.kept,
                              self._sizes, self._flags, float(self.price), -1 if size is None else size,
                              SIZES=len(self.sizes), KP=triton.next_power_of_2(max(len(self.sizes), 2)),
                              LANES=self.bucket, LP=triton.next_power_of_2(max(self.bucket, 2)),
                              DEPTH=self.depth, SCRATCH=self.scratch, num_warps=4)
            return self.kept
        live = staged[2] != self.scratch
        if size is None:
            size = chosen_size(confidence, live, self.sizes, self.price) if len(self.sizes) > 1 else 0
        self._flags.zero_()[size] = True
        step = self.steps[size]
        rows = shared_rows(confidence, live, self.sizes[size] - self.bucket)
        start = rows.cumsum(0) - rows
        lane = torch.arange(self.bucket).repeat_interleave(rows)
        j = torch.arange(self.sizes[size]) - start[lane]
        step.qsl[1:] = (start + rows).int()
        step.token_req.copy_(lane)
        step.ids.copy_(torch.cat((staged[0][:, None], drafts), 1)[lane, j])
        step.positions.copy_(staged[1][lane] + j)
        step.valid.copy_(live[lane])
        torch.add(start[:, None], torch.minimum(self.offsets, rows[:, None] - 1), out=self.row_of.view(-1, self.rows))
        self.kept.copy_(torch.where(self.offsets[1:] < rows[:, None], drafts, -1))
        return self.kept

    def _status_row(self) -> torch.Tensor:
        """This rank's sticky target status after the commit and verify: [nonzero words, Engram, largest C2]."""
        words = torch.cat(self._status).long()
        c2 = words[1:].amax() if words.numel() > 1 else torch.zeros_like(words[0])
        return torch.stack((words.ne(0).sum(), words[0], c2)).float()

    def commit_checked(self, slots: torch.Tensor, counts: torch.Tensor) -> None:
        """Fence this rank before writes and before its commit may be acknowledged."""
        before = torch.cat(self._status).tolist()
        if any(before):
            raise RuntimeError(f"DeepSeek DSpark refused a poisoned verification state: {before}")
        self.spec.commit(slots, counts)
        after = torch.cat(self._status).tolist()
        if any(after):
            raise RuntimeError(f"DeepSeek DSpark commit failed: {after}")

    def run(self, entries, expert_sample=0) -> VerifyOutput:
        """Enqueue this shape on the current stream; its first kernels commit the entries' pending blocks.
        ``expert_sample``: rank 0's decode-route sample flag for this frame (0 off, 2 decode)."""
        self._stage(entries, expert_sample)
        return self.replay()

    def replay(self) -> VerifyOutput:
        """Enqueue this shape over its staged frame (``run``, or ``accept`` for a run-ahead successor)."""
        if self.graph is None:
            return self._body()
        self.graph.replay()
        return self._graph_out

    def accept(self, output: VerifyOutput, sampled, picks, rooms, stops, eos, count: int,
               expert_sample=None) -> torch.Tensor:
        """Every rank, on the device, after this shape's last run ``output`` over ``count`` live lanes: each lane's
        committed input count exactly as rank 0's ``dspark_serving.decide`` chooses it from the same gathered packet
        and device draws. A row's token is the first maximal rank's ID, or the lane's keyed draw (``sampled``,
        lane-major rows of the keyed lanes; ``picks`` [count]: a lane's index among them, -1 for none); a NaN/+inf
        flag or a non-finite maximum errors a reached row; a row continues to the next while its token is the next
        draft, is not one of the lane's end tokens (``eos[e]`` for each bit e of its ``stops``) and the count stays
        below the lane's ``rooms``. An erroring lane, or a room of zero (a lane that ended, was cancelled or waits),
        commits nothing and keeps its anchor. ``picks``, ``rooms``, ``stops`` and ``eos`` are int64 device vectors.

        Stages the counts as this shape's pending commit and the next anchors and positions as its entries (slots
        and keyed noise unchanged), so ``replay`` verifies the lanes' next blocks; returns the counts [count].
        ``expert_sample`` (a one-element int64 device vector, required exactly when the frame has the flag row) is
        staged as the next run's expert-sample flag, so a run-ahead successor never replays its predecessor's."""
        n, staged, compact, drafts = count, self._staged, output.compact, output.drafts
        if (expert_sample is not None) != self.expert_sampled:
            raise ValueError("DSpark acceptance stages an expert-sample flag exactly on rank 0 with expert balancing")
        if on_triton_device(staged):
            return self._accept_device(compact, drafts, staged, sampled, picks, rooms, stops, eos, n, expert_sample)
        # The host path (CPU tensors), the same rule in torch operations.
        packet = compact[:, :n * self.rows]
        rank = packet[:, :, 0].argmax(0)                      # the first maximal rank, as greedy_tokens chooses
        best = packet.gather(0, rank.view(1, -1, 1).expand(1, -1, 3))[0]
        tokens = best[:, 1].long().view(n, self.rows)
        error = (packet[:, :, 2].ne(0).any(0) | ~torch.isfinite(best[:, 0])).view(n, self.rows)
        if sampled is not None:
            tokens[picks >= 0] = sampled.view(-1, self.rows)
        head = tokens[:, :-1]
        on = (stops[:, None] >> torch.arange(eos.numel(), device=eos.device) & 1).bool()
        ends = ((head[:, :, None] == eos) & on[:, None]).any(-1)
        go = (head == drafts[:n]) & ~ends & (self.offsets[1:] < rooms[:, None])
        chosen = 1 + go.long().cumprod(1).sum(1)
        failed = (error & (self.offsets < chosen[:, None])).any(1) | (rooms <= 0)
        counts = torch.where(failed, 0, chosen)
        staged[0, :n] = torch.where(failed, staged[0, :n], tokens.gather(1, (chosen - 1)[:, None])[:, 0])
        staged[1, :n] += counts
        staged[3, :n] = counts
        staged[4, :n] = staged[2, :n]
        if expert_sample is not None:
            staged[EXPERT_ROW, 0] = expert_sample[0]
        return counts

    def _accept_device(self, compact, drafts, staged, sampled, picks, rooms, stops, eos, n, expert_sample=None):
        """``accept``'s one launch (``_accept_lanes``) over ``staged``, this shape's frame or a scratch copy."""
        if not compact.is_contiguous() or drafts.stride(1) != 1 or not staged.is_contiguous():
            raise ValueError("DSpark acceptance needs the shape's contiguous packet, drafts and staged frame")
        if eos.numel() > MAX_END_TOKENS:
            raise ValueError(f"DSpark acceptance compares at most {MAX_END_TOKENS} end tokens")
        counts = torch.empty(n, dtype=torch.int64, device=staged.device)
        _accept_lanes[(n,)](compact, drafts, rooms, stops, picks, eos, counts if sampled is None else sampled,
                            staged, counts, expert_sample, eos.numel(), compact.stride(0), drafts.stride(0),
                            staged.stride(0),
                            ROWS=self.rows, RP=triton.next_power_of_2(self.rows), WORLD=compact.shape[0],
                            EP=MAX_END_TOKENS, SAMPLED=sampled is not None, FLAG_ROW=EXPERT_ROW,
                            num_warps=1)
        return counts

    @torch.inference_mode()
    def warm_eager(self) -> None:
        """Startup, after ``capture``: compile the eager Triton work between this shape's replays (``accept``
        with and without keyed lanes, any end-token count; ``device_sampling.lane_rows`` at every keyed lane count)
        on scratch copies of its buffers, so no serving round compiles."""
        from tensorfold.cuda.device_sampling import lane_rows

        if self._outs is None or not on_triton_device(self._staged):
            return
        n, dev = self.bucket, self._staged.device
        compact, drafts, staged = torch.zeros_like(self.compact), torch.zeros_like(self._outs[0]), torch.zeros_like(
            self._staged)
        lanes = torch.zeros(n, dtype=torch.int64, device=dev)
        # rank 0's run-ahead flag: a 16-byte aligned element of the decision upload (``FixedVerifyOwner._accept``)
        flag = torch.zeros(2, dtype=torch.int64, device=dev)[:1] if self.expert_sampled else None
        # ``_accept`` slices rooms, stops, picks and end tokens from one upload, so with an odd lane count stops and
        # end tokens start 8 bytes off a 16-byte boundary: Triton specializes pointers on that alignment, so the warm
        # launches both layouts.
        odd = torch.zeros(2 * n + 2, dtype=torch.int64, device=dev)
        for stops, eos in ((lanes, odd[:1]), (odd[1:n + 1], odd[n + 1:n + 2])):
            for sampled in (None, torch.zeros(n * self.rows, dtype=torch.int64, device=dev)):
                self._accept_device(compact, drafts, staged, sampled, lanes - 1, lanes, stops, eos, n, flag)
        for k in range(1, n + 1):
            lane_rows(staged[1], lanes[:k], compact, self.rows)

    @torch.inference_mode()
    def capture(self, pool, stream, outer=None) -> None:
        """Capture a scratch-only frame using the target's warmed inference workspaces. A menu's frame is captured on
        ``outer``, its forwards on ``stream`` (``_menu``)."""
        if self.graph is not None:
            raise RuntimeError("DSpark verify shape is already captured")
        self._stage(())
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Warm with every slot masked to scratch (the commit skips them), so no
            # replayed kernel, the commit's restore included, compiles while live.
            for size in range(len(self.sizes)):
                warm = self._body(size)
            self._outs = (torch.empty_like(warm.drafts), torch.empty_like(warm.local_logits))
        torch.cuda.current_stream().wait_stream(stream)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        frame = stream if len(self.steps) == 1 else outer
        with torch.cuda.graph(graph, pool=pool, stream=frame):
            self._graph_out = self._body(stream=stream)
        torch.cuda.current_stream().wait_stream(frame)
        self.graph = graph


def refuse_poisoned(compact) -> None:
    """Rank 0, from the landed host packet [world, rows + 1, 3]: refuse a vector any rank's status row poisons."""
    status = compact[:, -1]
    if status[:, 0].any():
        raise RuntimeError("DeepSeek DSpark refused a poisoned verification state: "
                           f"(nonzero words, Engram, C2) per rank {status.long().tolist()}")


class FixedVerifyOwner:
    """One unresolved verification per rank across prepared vector shapes.

    The engine transport submits identical frames on every rank. Rank 0 reads
    every rank's status row (``refuse_poisoned``) before publishing a vector's
    output, then settles the vector either inside the next verify frame (every
    pending slot continues at its committed position) or with ``commit_batch``,
    whose acknowledgments it joins before any other operation or slot reuse.
    A vector whose lanes can only continue may instead be decided on every
    device (``verify_ahead``: its successor verifies at once and commits the
    device's counts, which rank 0 checks against its own decision), or settled
    by ``commit_device`` under rank 0's rooms. A failed CUDA submission poisons
    the cohort.

    Every vector width is prepared at each of the same index classes (``graphs.VERIFY_INDEX_CLASSES`` below the
    context, then the context), and a frame replays its width's smallest class covering every row it verifies (``graphs.smallest_class``). A
    run-ahead frame's rows are staged on the device, so its class covers the furthest rows its lanes can reach
    (``ahead_end``), which rank 0 computes from the located positions and the frame carries to every rank.

    ``copies`` (the shapes' own table, or None): what may follow each slot's text, which the host stages between
    frames (``stage_copy``). A frame uses a slot's tokens only where the head's drafts agree with them, so stale ones
    never change a token.

    ``plain``: for widths whose menu has counts only copies can fill, the same width with the counts below those, at
    every index class. A vector none of whose slots has staged tokens (``copying``, the same on every rank: the
    stages precede the frame) runs that shape: each count of a menu costs a frame a conditional graph node, chosen
    or not. Its outputs have the same layout, so nothing after a frame depends on which of the two ran it.
    """

    def __init__(self, *shapes: SpecShape, copies: torch.Tensor | None = None, plain: tuple[SpecShape, ...] = ()):
        if not shapes:
            raise ValueError("fixed DSpark verification needs a verify shape")
        if any(not s.depth for s in shapes):
            raise ValueError("fixed DSpark verification needs a positive depth")
        self._by_key = {(s.bucket, s.index_context): s for s in shapes}
        self._widths = sorted({s.bucket for s in shapes})
        self.classes = sorted({s.index_context for s in shapes})
        widest = self._by_key.get((self._widths[-1], self.classes[-1]))
        # Each vector width has its own depth and row counts, the same at every index class; widths are
        # consecutive from one, or one width serves every count up to it. Distinct keys, as many as widths x
        # classes, are exactly every (width, class) pair.
        if (len(self._by_key) != len(shapes) or len(shapes) != len(self._widths) * len(self.classes)
                or len(self._widths) > 1 and self._widths != list(range(1, len(self._widths) + 1))
                or any(s.spec is not widest.spec or s.head is not widest.head
                       or (s.depth, s.sizes) != (self._by_key[(s.bucket, self.classes[-1])].depth,
                                                 self._by_key[(s.bucket, self.classes[-1])].sizes)
                       for s in shapes)):
            raise ValueError("DSpark catalogue requires consecutive widths at every index class and shared device "
                             "state")
        if any(s.copies is not None and s.copies is not copies for s in shapes):
            raise ValueError("DSpark verify shapes must read their owner's staged copies")
        self._plain = {(s.bucket, s.index_context): s for s in plain}
        if (len(self._plain) != len(plain) or len(plain) != len({s.bucket for s in plain}) * len(self.classes)
                or any((full := self._by_key.get(key)) is None or s.spec is not full.spec or s.head is not full.head
                       or s.copies is not full.copies or s.copies is None or s.depth != full.depth
                       or len(s.sizes) >= len(full.sizes) or s.sizes != full.sizes[:len(s.sizes)]
                       for key, s in self._plain.items())):
            raise ValueError("a DSpark shape without copies needs the first counts of its width's menu at every index "
                             "class")
        self.copies = copies
        self.copying: set[int] = set()                        # the slots whose staged copy holds tokens
        self.shape = widest
        self.shapes = tuple(sorted((*shapes, *plain), key=lambda s: (s.bucket, s.index_context, s.tokens)))
        self.bucket, self.head = widest.bucket, widest.head
        self.depth = max(s.depth for s in shapes)             # the deepest vector: draft room and context checks
        self.next_sequence = 0
        self.pending: tuple[int, tuple[int, ...]] | None = None
        self.pending_shape: SpecShape | None = None           # the shape that verified ``pending`` (staged, outputs)
        self._pending_positions: dict[int, int] | None = {}   # None: staged on the device (a run-ahead vector)
        self._pending_output: VerifyOutput | None = None
        self.draws: tuple[int, tuple[int, ...]] = (0, ())     # the pending vector's keyed lanes (mask, words)
        self._sampled = None                                 # their device draws (``note_draws``)
        # rank 0: (sequence, ((slot, count), ...)) decided for ``pending``, not yet announced
        self.decided: tuple[int, tuple[tuple[int, int], ...]] | None = None
        # rank 0: (sequence, rooms, stops, end tokens) that settle the pending run-ahead vector on the device
        # (``commit_device``)
        self.settle_rooms: tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None
        # rank 0: (sequence, counts) a ``commit_device`` committed
        self.device_settled: tuple[int, tuple[int, ...]] | None = None
        self._host_slots = np.full(widest.bucket, widest.scratch, dtype=np.int32)
        self._host_counts = np.full(widest.bucket, -1, dtype=np.int64)
        self._slots = torch.from_numpy(self._host_slots).to(widest.target.device, copy=True)
        self._counts = torch.from_numpy(self._host_counts).to(widest.target.device, copy=True)
        # Warm the separately aligned serving ABI with no live destination.
        widest.spec.commit(self._slots, self._counts)
        self._expert_flag = 0       # the next frame's decode-route sample (host only; every shape shares the target)

    def stage_expert_sample(self, flag: int) -> None:
        """Rank 0, before announcing a verify frame: that frame's decode-route sample (0 off, 2 decode;
        ``ExpertObserver.sample(1)``). Host state only: the next ``verify_batch`` or ``verify_ahead`` consumes it
        and stages it in the upload that frame already makes, so a frame never reads another frame's flag."""
        if flag not in (0, 2) or flag and not self.shape.expert_sampled:
            raise ValueError("DSpark verify frames sample decode routes only on rank 0 with expert balancing")
        self._expert_flag = flag

    def _take_expert_flag(self) -> int:
        flag, self._expert_flag = self._expert_flag, 0
        return flag

    def stage_copy(self, slot: int, position: int, tokens) -> None:
        """Every rank: ``tokens`` (at most COPY_TOKENS) may follow ``slot``'s text from ``position`` on; none: nothing
        may. Frames already enqueued read the tokens staged before (stream order)."""
        if (self.copies is None or not 0 <= slot < self.shape.scratch or position < 0 or len(tokens) > COPY_TOKENS
                or any(not 0 <= token < self.shape.engine.geometry.vocab for token in tokens)):
            raise ValueError("invalid staged copy of a DSpark slot")
        row = torch.full((1 + COPY_TOKENS,), -1, dtype=torch.int64)
        row[0] = position
        row[1:1 + len(tokens)] = torch.tensor(tokens, dtype=torch.int64)
        row = row.pin_memory() if self.copies.is_cuda else row
        self.copies[slot].copy_(row, non_blocking=True)
        (self.copying.add if len(tokens) else self.copying.discard)(slot)

    def _width(self, count: int) -> int:
        return count if len(self._widths) > 1 else self._widths[0]

    def _shape(self, slots, end: int) -> SpecShape:
        """The shape of a vector of ``slots`` whose rows end at most at ``end`` (position + rows): its width's
        smallest index class covering them, without the counts for copies when no slot has any staged; refuses rows
        past every class."""
        key = self._width(len(slots)), smallest_class(self.classes, end)
        return self._by_key[key] if not self.copying.isdisjoint(slots) else self._plain.get(key, self._by_key[key])

    def depth_for(self, count: int) -> int:
        """The most drafts of one stream in a vector of ``count`` streams."""
        return self._by_key[(self._width(count), self.classes[-1])].depth

    def capture(self) -> None:
        stream = torch.cuda.Stream()
        outer = torch.cuda.Stream() if any(len(shape.steps) > 1 for shape in self.shapes) else None
        self.capture_bytes = [0] * len(self.shapes)    # device memory each shape's capture took, in ``shapes`` order
        # One verify frame runs at a time on one stream, and every frame's state that outlives it (inputs, staged
        # commits, compact packet, drafts and logits) is in buffers allocated outside capture. Their captures share
        # one pool, so the shapes replay in any order over temporaries sized by the largest: the widest frame at
        # the widest index class first.
        pool = torch.cuda.graph_pool_handle()
        for i in sorted(range(len(self.shapes)), reverse=True,
                        key=lambda i: (self.shapes[i].tokens, self.shapes[i].index_context)):
            shape = self.shapes[i]
            torch.cuda.synchronize()
            before = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            shape.capture(pool, stream, outer)
            torch.cuda.synchronize()
            after = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            self.capture_bytes[i] = before - after
        torch.cuda.synchronize()

    def carried(self, decisions, positions) -> dict[int, VerifyCommit]:
        """The pending vector's commits, by slot, as the next verify's entries at ``positions`` (by slot) carry them.
        A run-ahead vector's positions were staged on the device: rank 0 checked they lead to these entries."""
        known = self._pending_positions
        return {slot: VerifyCommit(known[slot] if known is not None else positions[slot] - count,
                                   self.pending_shape.rows, count) for slot, count in decisions}

    def locate(self, positions: dict[int, int]) -> None:
        """Rank 0: the pending run-ahead vector's positions, by slot, once its predecessor's tokens are decided."""
        if self.pending is None or set(positions) != set(self.pending[1]):
            raise ValueError("DSpark positions must name the pending vector's slots")
        self._pending_positions = dict(positions)

    def carries(self, entries) -> bool:
        """Rank 0: whether the decided pending vector can settle inside a verify of ``entries`` ((slot, position)
        pairs): every pending slot verifies again at its committed position."""
        if self.decided is None:
            return False
        positions = dict(entries)
        return all(positions.get(slot) == self._pending_positions[slot] + count for slot, count in self.decided[1])

    def note_draws(self, draws, sampled) -> None:
        """Every rank, after a verify with keyed lanes: their (mask, words) and device draws (a run-ahead verify
        keeps them: the same lanes draw again)."""
        self.draws, self._sampled = draws, sampled

    def ahead_end(self) -> int | None:
        """The furthest row end (position + rows) the pending vector's run-ahead successor can verify: each lane
        commits at most its block's rows, then verifies a block as long. None on a rank that does not hold the
        pending positions (a run-ahead vector's until ``locate``, which only rank 0 calls)."""
        known = self._pending_positions
        if self.pending is None or known is None:
            return None
        return max(known.values()) + 2 * self.pending_shape.rows

    def ahead_shape(self, end) -> SpecShape:
        """The run-ahead successor's shape for rank 0's ``ahead_end`` (``end``, carried by the frame). A rank that
        holds the pending positions refuses any other value: rank 0 checks it before sending the frame, so no
        rank replays a class the lanes' rows could pass."""
        known = self.ahead_end()
        if self.pending is None or type(end) is not int or end <= 0 or known is not None and end != known:
            raise ValueError("a DSpark run-ahead verify must cover its lanes' furthest rows")
        return self._shape(self.pending[1], end)

    def _accept(self, rooms, stops, eos, expert_flag=0):
        count = len(self.pending[1])
        shape = self.pending_shape
        if len(rooms) != count or len(stops) != count:
            raise ValueError("a DSpark device decision must cover the pending vector's lanes")
        device = shape.target.device
        picks = [-1] * count                    # each keyed lane's index among the keyed lanes
        keyed = [i for i in range(count) if self.draws[0] >> i & 1]
        for k, i in enumerate(keyed):
            picks[i] = k
        # one staged upload: rooms, stops, picks, end tokens, and on rank 0 with expert balancing the next run's
        # expert-sample flag at an even index (a 16-byte aligned element: the one specialization warm_eager compiles)
        n, e = count, len(eos)
        flag = [0] * ((3 * n + e) % 2) + [expert_flag] if shape.expert_sampled else []
        values = torch.tensor([*rooms, *stops, *picks, *eos, *flag], dtype=torch.int64)
        values = values.pin_memory() if device.type == "cuda" else values
        values = values.to(device, non_blocking=True)
        if keyed and (self._sampled is None or self._sampled.numel() != len(keyed) * shape.rows):
            raise ValueError("a DSpark device decision needs one keyed draw per row of each keyed lane")
        return shape, shape.accept(self._pending_output, self._sampled if keyed else None, values[2 * n:3 * n],
                                   values[:n], values[n:2 * n], values[3 * n:3 * n + e], count,
                                   values[-1:] if flag else None)

    def verify_ahead(self, sequence: int, rooms, stops, eos, end: int, *, snapshot: bool = False) -> VerifyOutput:
        """Every rank: decide the pending vector on the device (``SpecShape.accept``), then verify the same lanes'
        next blocks at the index class covering ``end`` (``ahead_shape``); that run's first kernels commit the
        decided counts. ``snapshot`` (rank 0): copy the counts to pinned host memory before the run reuses the
        outputs, behind one event (``VerifyOutput.accepted``)."""
        if self.pending is None or self.decided is not None or type(sequence) is not int \
                or sequence != self.next_sequence:
            raise ValueError("a DSpark run-ahead verify needs the undecided pending vector and the next sequence")
        successor = self.ahead_shape(end)
        # the acceptance launch stages the successor's own sample flag before the frame is copied to it
        shape, counts = self._accept(rooms, stops, eos, self._take_expert_flag())
        accepted = None
        if snapshot:
            event = torch.cuda.Event() if counts.is_cuda else None
            host = counts.to("cpu", non_blocking=True)
            if event is not None:
                event.record()
            accepted = host, event
        if successor is not shape:
            # The same width at another class: it replays the frame ``accept`` staged (anchors, positions, slots,
            # commits and keyed noise), stream-ordered after it.
            successor._staged.copy_(shape._staged)
        output = successor.replay()
        self.pending = sequence, self.pending[1]
        self.pending_shape = successor
        self._pending_positions = None
        self._pending_output = output
        self.settle_rooms = self.device_settled = None
        self.next_sequence += 1
        return output._replace(accepted=accepted)

    def commit_device(self, sequence: int, rooms, stops, eos) -> tuple[int, ...]:
        """Every rank: decide the pending vector on the device and commit it (checked, as ``commit_batch``)."""
        if self.pending is None or self.decided is not None or sequence != self.pending[0]:
            raise ValueError("a DSpark device commit needs the undecided pending vector")
        shape, counts = self._accept(rooms, stops, eos)          # no run follows: its flag row stays unread
        n = counts.shape[0]
        slots = torch.full_like(self._slots, self.shape.scratch)
        slots[:n] = shape._staged[2, :n]
        full = torch.full_like(self._counts, -1)
        full[:n] = counts
        self.shape.commit_checked(slots, full)    # fences this rank: the counts below are already landed
        self.pending = self.settle_rooms = None
        self.device_settled = sequence, tuple(counts.tolist())
        return self.device_settled[1]

    def verify_batch(self, sequence: int, entries: tuple[VerifyEntry, ...]) -> VerifyOutput:
        """Verify ``entries``. With a pending vector, the entries of its slots carry their commits (``carried``):
        every pending slot exactly once; the other entries carry none."""
        count = len(entries)
        if (type(sequence) is not int or sequence != self.next_sequence or not 1 <= count <= self.bucket
                or any(type(entry) is not VerifyEntry or type(entry.position) is not int for entry in entries)):
            raise ValueError("invalid fixed DSpark verify sequence or owner count")
        carried = [entry.slot for entry in entries if entry.pending is not None]
        known = self._pending_positions
        if sorted(carried) != sorted(self.pending[1] if self.pending is not None else ()) or any(
                entry.pending.rows != self.pending_shape.rows
                or known is not None and entry.pending.position != known[entry.slot]
                for entry in entries if entry.pending is not None):
            raise ValueError("a DSpark verify must carry exactly its pending vector's commits")
        shape = self._shape([entry.slot for entry in entries],
                            max(entry.position for entry in entries) + self.depth_for(count) + 1)
        output = shape.run(entries, expert_sample=self._take_expert_flag())
        self.pending = sequence, tuple(entry.slot for entry in entries)
        self.pending_shape = shape
        self._pending_positions = {entry.slot: entry.position for entry in entries}
        self._pending_output = output
        self.decided = self.settle_rooms = self.device_settled = None
        self.draws, self._sampled = (0, ()), None
        self.next_sequence += 1
        return output

    def _check_decisions(self, sequence, decisions):
        if (self.pending is None or type(sequence) is not int or len(decisions) != len(self.pending[1])
                or any(type(slot) is not int or type(count) is not int or not 0 <= count <= self.pending_shape.rows
                       for slot, count in decisions)):
            raise ValueError("invalid fixed DSpark commit owners or consumed counts")
        if self.pending != (sequence, tuple(slot for slot, _ in decisions)):
            raise ValueError("fixed DSpark commit must settle the pending slots in frame order")

    def decide(self, sequence: int, decisions: tuple[tuple[int, int], ...]) -> None:
        """Rank 0: record the pending vector's consumed counts for the next verify or ``commit_batch``."""
        self._check_decisions(sequence, decisions)
        self.decided = sequence, tuple(decisions)

    def commit_batch(self, sequence: int, decisions: tuple[tuple[int, int], ...]) -> None:
        self._check_decisions(sequence, decisions)
        slots, counts = zip(*decisions, strict=True)
        n = len(slots)
        self._host_slots.fill(self.shape.scratch)
        self._host_counts.fill(-1)
        self._host_slots[:n] = slots
        self._host_counts[:n] = counts
        self._slots.copy_(torch.from_numpy(self._host_slots), non_blocking=True)
        self._counts.copy_(torch.from_numpy(self._host_counts), non_blocking=True)
        self.shape.commit_checked(self._slots, self._counts)
        self.pending = self.decided = self.settle_rooms = None
