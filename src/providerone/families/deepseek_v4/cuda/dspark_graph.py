"""One explicitly prepared DeepSeek-V4.1 draft/verify replay shape."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import torch

from providerone.cuda.sm70 import ds41_reject, ds41_round
from providerone.cuda.tp_rows import compact_packet

from .dspark_serving import proposal_law
from . import ab    # experiment only
from .dspark_weights import BLOCK as DRAFT_BLOCK, RING as DRAFT_RING
from .graphs import buckets, index_classes, smallest_class, verify_classes
from .kernels.triton_utils import on_triton_device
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
    reject: int = 0                         # its drafts are verified by ``ds41_reject`` (``TOKEN``, ``BLOCK``), if the shape can


class VerifyOutput(NamedTuple):
    packets: torch.Tensor                    # FP32 [world, words]: every rank's packet (``ds41_round.packet_words``)
    drafts: torch.Tensor                     # [lanes, depth]; -1: not verified
    local_logits: torch.Tensor               # this rank's shard of the verified rows
    row_of: torch.Tensor | None = None       # each [lanes, depth + 1] output row's verified row; None: no drafts
    full_logits: torch.Tensor | None = None
    sampled: torch.Tensor | None = None      # the tokens drawn after the frame (``note_draws``), in vector order
    # rank 0 after a run-ahead launch: the preceding vector's device-committed counts (pinned host) and the event
    # after which they have landed
    accepted: tuple[torch.Tensor, object] | None = None

    @property
    def compact(self) -> torch.Tensor:
        return packet_rows(self.packets)

    def lane_logits(self, lanes, rows: int) -> torch.Tensor:
        """The output rows of the ascending ``lanes`` of ``rows`` each, in order."""
        source = self.local_logits if self.row_of is None else self.row_of
        first, count = lanes[0], len(lanes)
        if lanes[-1] - first == count - 1:
            chosen = source[first * rows:(first + count) * rows]
        else:
            chosen = torch.cat([source[i * rows:(i + 1) * rows] for i in lanes])
        return chosen if self.row_of is None else self.local_logits.index_select(0, chosen)


def packet_rows(packets: torch.Tensor) -> torch.Tensor:
    """The ranks' greedy rows and status row [world, rows + 1, 3] of ``VerifyOutput.packets``."""
    return packets[:, :(packets.shape[1] + ds41_round.WORDS) // 2].unflatten(1, (-1, ds41_round.WORDS))


def packet_draws(packets: np.ndarray) -> np.ndarray:
    """The keyed draw of every output row from the landed ``VerifyOutput.packets``: the first rank's of the highest score."""
    drawn = packets[:, (packets.shape[1] + ds41_round.WORDS) // 2:].reshape(len(packets), -1, ds41_round.WORDS)
    rank = np.ascontiguousarray(drawn[:, :, :2]).view(np.float64)[:, :, 0].argmax(0)
    return drawn[rank, np.arange(drawn.shape[1]), 2].astype(np.int64)


def keyed_rows(logits: torch.Tensor, first_id: int, positions, seeds, inverse) -> torch.Tensor:
    """The draws half of a packet (``ds41_round.Finish``) of CPU ``logits``: per row argmax of value * inverse temperature
    - log(-log(uniform(seed, position + 1, id))) in FP64, as FP32 words [rows, 3]."""
    from providerone.engine.exact_sampling import uniform

    values, ids = logits.double().numpy(), np.arange(first_id, first_id + logits.shape[1])
    out = np.zeros((len(values), ds41_round.WORDS), dtype=np.float32)
    score = np.full(len(values), -np.inf)
    for i, (position, seed, scale) in enumerate(zip(positions.tolist(), seeds.tolist(), inverse.tolist(), strict=True)):
        if scale > 0:
            noisy = values[i] * scale - np.log(-np.log(uniform(seed, position + 1, ids)))
            noisy[np.isnan(noisy)] = -np.inf
            best = int(noisy.argmax())
            score[i], out[i, 2] = noisy[best], ids[best] if noisy[best] > -np.inf else 0
    out[:, :2] = score[:, None].view(np.float32)
    return torch.from_numpy(out)


# End tokens a device decision compares against (the AHEAD / COMMIT_DEVICE frames carry at most 16).
MAX_END_TOKENS = 16
# Rank 0 with expert balancing stages one more frame row: its column 0 is the frame's expert-sample flag (0 off, 2
# decode), which every capture's router reads (``Step.expert_sample``). Each frame's staging writes it: the frame's
# host upload (``SpecShape._stage``) or, for a run-ahead successor, the acceptance launch.
EXPERT_ROW = 7
REJECT_ROW = 8      # with rejection sampling: each lane's flag
# A copying lane's drafts past the head's block (``extended_drafts``): COPY_TOKENS of what may follow its text are staged
# per slot at a time. Behind n tokens that repeat an earlier place, the next one breaks with the chance COPY_BREAK / n:
# 1.1 to 1.4 of them did at every length from 11 to 250 tokens (2,507 replies of public coding agents, 402,216 tokens,
# 2026-12-31). So a copy that has just begun gets few rows, and one that goes on for long gets many.
COPY_TOKENS = 256
COPY_BREAK = 1.2
# The price in tokens of a verify row for a copied draft, in the choice of a menu's count. It is higher than the menu's own price,
# for the head's drafts: while a stream copies, a round brings 16 to 32 tokens, so the time of a row is worth more of them. By
# simulated rounds of those replies at .45 to .6 ms a row: 6/16/32 rows x1.025 to x1.032 at .4, x1.006 to x1.022 at .13.
COPY_PRICE = 0.4


class StagedCopies(NamedTuple):
    """By slot (INT64): what may follow its text, and since where the text repeats that place."""

    rows: torch.Tensor      # [slots, 1 + COPY_TOKENS]: the position of the first token, the tokens, -1 past them
    since: torch.Tensor     # [slots]: the position of the first token of the text that the place has too

    @classmethod
    def empty(cls, slots: int, device) -> StagedCopies:
        return cls(torch.full((slots, 1 + COPY_TOKENS), -1, dtype=torch.int64, device=device),
                   torch.zeros(slots, dtype=torch.int64, device=device))


def shared_rows(confidence: torch.Tensor, live: torch.Tensor, budget: int) -> torch.Tensor:
    """How many rows each lane verifies (int64 [lanes], its anchor's included) when the vector verifies ``budget``
    drafts: the drafts likeliest to be kept. A draft is kept only if every draft before it is, so its chance is the
    product of the ``confidence`` sigmoids (FP32 [lanes, depth] logits; NaN counts as no chance) up to it, which never
    rises along a lane: the choice is a prefix of every lane. Ties go to the earlier draft, then the lower lane; a lane
    that is not ``live`` has no chance. The rule of ``ds41_round``'s layout, in torch operations: the greedy order
    of arXiv 2607.05147, 3.2.2, at a fixed row count."""
    lanes, depth = confidence.shape
    chance = torch.where(confidence == confidence, torch.sigmoid(confidence), 0.0).cumprod(1) * live[:, None]
    order = chance.t().reshape(-1).sort(descending=True, stable=True).indices[:budget]
    return 1 + torch.bincount(order % lanes, minlength=lanes)


def row_prices(confidence: torch.Tensor, price: float) -> torch.Tensor:
    """What the row of every draft costs, in tokens: ``price`` for the head's, COPY_PRICE for copied ones behind them."""
    prices = torch.full(confidence.shape, COPY_PRICE)
    prices[:, :DRAFT_BLOCK] = price
    return prices


def chosen_size(confidence: torch.Tensor, live: torch.Tensor, sizes: tuple[int, ...], price: float) -> int:
    """Which of the vector's verify row counts ``sizes`` (ascending) a frame runs: the one whose drafts (the likeliest,
    ``shared_rows``) add the most expected tokens over their ``row_prices``, the tokens the lanes would have kept in the
    time one more row takes. The first of equal ones."""
    lanes = confidence.shape[0]
    chance = torch.where(confidence == confidence, torch.sigmoid(confidence), 0.0).cumprod(1) * live[:, None]
    ranked = chance.t().reshape(-1).sort(descending=True, stable=True)      # as ``shared_rows`` ranks them
    worth = (ranked.values - row_prices(confidence, price).t().reshape(-1)[ranked.indices]).cumsum(0)
    values = [worth[size - lanes - 1].item() for size in sizes]
    return values.index(max(values))


def stepwise_size(confidence: torch.Tensor, steady: torch.Tensor, tested: torch.Tensor, live: torch.Tensor,
                  sizes: tuple[int, ...], price: float) -> int:
    """``chosen_size`` for a frame with lanes whose drafts are ``tested`` (bool [lanes]) by rejection. Such a draft may
    not be verified, or left out, for what it is, or the reply no longer follows the target. So the choice starts at
    the smallest count and goes on to the next while the drafts that one adds are worth their price, judged by what
    the drafts verified so far tell. They tell the ``confidence`` of every draft up to the lane's first one that is
    not verified, and once all of the head's are, its copies. For the head's drafts beyond stand their ``steady``
    logits (FP32 [lanes, the head's depth]), which no draft moves, and copies beyond have no chance. Every length of a
    lane is then decided by the drafts before it alone, as is the order of ``shared_rows``. A lane that is not tested
    is read in full: its tokens are the same whatever is verified, and tell nothing of another lane's.

    The likeliest drafts come first, so where a count is not worth it no later one is, except that a copied draft's higher price
    can hide cheaper rows of another lane behind it: those are left out."""
    lanes, depth = confidence.shape
    own, column = steady.shape[1], torch.arange(depth, device=confidence.device)
    prices = row_prices(confidence, price).t().reshape(-1)
    blind = torch.cat((steady, steady.new_full((lanes, depth - own), float("-inf"))), 1)
    for at, (size, more) in enumerate(zip(sizes, sizes[1:])):
        verified = shared_rows(confidence, live, size - lanes)[:, None] - 1
        logits = torch.where(~tested[:, None] | (column <= verified) | (verified >= own), confidence, blind)
        chance = torch.where(logits == logits, torch.sigmoid(logits), 0.0).cumprod(1) * live[:, None]
        added = chance.t().reshape(-1).sort(descending=True, stable=True)
        added = (added.values - prices[added.indices])[size - lanes:more - lanes]
        if not added.sum().item() > 0:
            return at
    return len(sizes) - 1


def extended_drafts(copies, slots, positions, drafts, confidence, depth: int):
    """(drafts, confidence) of ``depth`` columns: the head's, then, on a lane whose staged continuation (``copies``:
    ``StagedCopies``) holds every draft of the head at its position, the tokens that follow them there, each with the
    logit of 1 - COPY_BREAK / n behind n repeated tokens; elsewhere token 0 without a chance. The rule of
    ``ds41_round``'s layout, in torch operations."""
    own = drafts.shape[1]
    row = copies.rows[slots]
    place = positions[:, None] + 1 + torch.arange(depth, device=drafts.device)      # of the drafts
    index = place - row[:, :1]
    known = (index >= 0) & (index < COPY_TOKENS)
    told = torch.where(known, row[:, 1:].gather(1, index.clamp(0, COPY_TOKENS - 1)), -1)
    more = (told[:, :own] == drafts).all(1, keepdim=True) & (told[:, own:] >= 0)
    chance = ((place - copies.since[slots][:, None]).float() / COPY_BREAK - 1).clamp_min(1).log()
    return (torch.cat((drafts, torch.where(more, told[:, own:], 0)), 1),
            torch.cat((confidence, torch.where(more, chance[:, own:], float("-inf"))), 1))


class PostedDrafts:
    """Rank 0's early sight of the drafts a frame verifies. The frame's layout launch writes them ([lanes, depth], -1 not
    verified) and then the number of frames so far to pinned host memory, before the forward runs: the host can work on
    them beside it."""

    def __init__(self, device):
        self.host = torch.zeros(ds41_round.extension().POSTED + 1, dtype=torch.int64, pin_memory=True)
        self.frames = torch.zeros(1, dtype=torch.int64, device=device)
        self.sent = 0

    def restart(self) -> None:
        """After the captures, whose warm-ups ran the launch without being sent as frames."""
        self.frames.zero_()
        torch.cuda.synchronize()
        self.host.zero_()
        self.sent = 0

    def wait(self, event) -> np.ndarray:
        """The words of the last frame sent, once written; ``event`` completes behind that frame (and raises its
        device's error). Valid until another frame is sent."""
        words = self.host.numpy()
        while words[-1] != self.sent:
            if event.query() and words[-1] != self.sent:
                raise RuntimeError("a DSpark verify frame ended without posting its drafts")
            time.sleep(20e-6)
        return words


class SpecShape:
    """One (bucket, depth, index context) for identical rank-ordered calls. The index context is one of the
    decode indexer's classes (``graphs.verify_classes``) and bounds every verified row's end (position + rows).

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

    ``posted`` (rank 0): where a frame posts its drafts.

    ``recorder`` (``ds41_reject.Recorder``, off by default): what else reads the tested rows, behind the frame.

    ``rejection``: lanes staged with ``VerifyEntry.reject`` verify the
    head's own drafts by rejection sampling (``ds41_reject``), one by one or
    as one block, instead of by the target's keyed draw. Their replies follow the target's distribution
    all the same, but are no longer the serial decoder's for the seed. That
    needs two things of the frame. The drafts come from noise of their own.
    And whether a draft is verified may not depend on the draft: its rank
    among the frame's drafts does not (its confidence reads only the drafts
    before it), but a menu's choice by all confidences would, so a frame with
    such a lane chooses count by count and reads only what the drafts
    verified so far tell (``stepwise_size``). A reply with
    a grammar is never staged so: a draft that starts the grammar would
    choose the rule that decides it (``dspark_serving.rejects``).
    """

    def __init__(self, engine, head, spec, bucket: int, depth: int, index_context: int, *,
                 use_prepared_embedding: bool = False, tokens: int | None = None,
                 menu: tuple[tuple[int, ...], float] | None = None, copies: StagedCopies | None = None,
                 posted: PostedDrafts | None = None, rejection: bool = False, recorder=None):
        target = engine.target
        if (type(bucket) is not int or type(depth) is not int or type(index_context) is not int
                or bucket not in buckets(engine.streams) or index_context not in
                {*index_classes(engine.context), *verify_classes(engine.context)}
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
        self.posted = posted if depth else None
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
        self.rejection = bool(rejection and depth)
        if self.rejection and target.device.type != "cuda":
            raise ValueError("DSpark rejection sampling runs on SM70 only")
        staged_rows = REJECT_ROW + 1 if self.rejection else EXPERT_ROW + self.expert_sampled
        self._host = np.empty((staged_rows, bucket), dtype=np.int64)
        self._padding = np.zeros((staged_rows, 1), dtype=np.int64)
        self._padding[:5, 0] = engine.geometry.bos, 0, self.scratch, -1, self.scratch
        self._staged = torch.empty((staged_rows, bucket), dtype=torch.int64, device=device)
        self.offsets = torch.arange(rows, dtype=torch.int64, device=device)
        self.row_indices = torch.arange(tokens, dtype=torch.int64, device=device)
        self.taps = torch.empty((tokens, len(DRAFT_TAP_LAYERS) * target.g.hidden), dtype=torch.float16, device=device)
        self.empty_drafts = torch.empty((bucket, 0), dtype=torch.int64, device=device)
        # Every rank's packet: its maxima, status row (``_status_row``) and keyed draws, in one collective.
        self.packets = torch.empty((engine.world, ds41_round.packet_words(bucket * rows)), dtype=torch.float32,
                                   device=device)
        self._finish = ds41_round.Finish(tokens, device) if device.type == "cuda" else None
        self.sharpen, self.steer = proposal_law() if self.rejection else (1.0, 0.0)
        self._reject = ds41_reject.Reject(tokens, engine.comm, device) if self.rejection else None
        self._own = (torch.empty(self.packets.shape[1], dtype=torch.float32, device=device)     # this rank's packet
                     if self.rejection else None)
        self.recorder = recorder if self.rejection and depth >= DRAFT_BLOCK else None
        self.flagged = False        # whether the staged frame has a lane whose drafts are tested
        self._steady = (torch.empty((bucket, min(depth, DRAFT_BLOCK)), dtype=torch.float32, device=device)
                        if self.rejection else None)
        # With drafts: the verify row of each [bucket, rows] output row (a lane's last one past its end), the drafts
        # verified (-1: not verified, which ends every acceptance rule there: no target token is negative), the verify
        # rows' slots, and which of the row counts a frame runs (``_share``).
        self.row_of = self.kept = self.owners = self._flags = None
        if depth:
            self.row_of = torch.empty(bucket * rows, dtype=torch.int64, device=device)
            self.kept = torch.empty((bucket, depth), dtype=torch.int64, device=device)
            self.owners = torch.empty(tokens, dtype=torch.int64, device=device)
            self._flags = torch.zeros(len(self.sizes), dtype=torch.bool, device=device)
        even = [i * tokens // bucket for i in range(bucket + 1)]    # with drafts: a nominal split, rewritten by each frame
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
        self.variant = ab.VARIANTS.index(ab.current)    # experiment only
        self.graph = None
        self._graph_out = None
        self._logits = None     # the frame's logits outside the shared capture pool (``capture``)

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
        self.flagged = any(entry.reject and entry.noise is not None for entry in entries)
        for i, entry in enumerate(entries):
            host[:3, i] = entry.anchor, entry.position, entry.slot
            if entry.pending is not None:
                host[3:5, i] = entry.pending.accepted, entry.slot
            if entry.noise is not None:
                host[5:7, i] = entry.noise
                if self.rejection:
                    host[REJECT_ROW, i] = entry.reject
        if self.expert_sampled:
            host[EXPERT_ROW, 0] = expert_sample
        # Like SlotPages.set, the pageable input is staged before the host can rewrite it.
        self._staged.copy_(torch.from_numpy(host), non_blocking=True)

    def _scores(self):
        """The drafter's scores of this shape's lanes, which every shape keeps in one buffer."""
        return self.head.scores[:self.bucket * DRAFT_BLOCK]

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
                                   "PROVIDERONE_DS41_EXPERIMENT_DRAFT_ROWS one row count per width")
            return self._frame(size, stream)
        finally:
            coll.ll_max, coll.hier_max = prior

    def _frame(self, size, stream):
        target, step = self.target, self.step
        # The staged pending blocks commit first (scratch slots and count -1 skip), before this frame's snapshot,
        # backups and writes; any failure stays in the sticky status this run's packet reports. The same launch reads the
        # frame's slots and their page tables.
        anchors, positions, slots = self._staged[:3]
        self.spec.commit(self._staged[4], self._staged[3],
                         frame=(slots, step.req_slot[:self.bucket], self._page_table, step.block_table))
        noise = self._staged[5], self._staged[6].view(torch.float64)
        if self.depth:
            kept = {}
            if self.rejection:
                kept = {"kept": self._scores(), "steady": self._steady, "flags": self._staged[REJECT_ROW],
                        "sharpen": self.sharpen, "copies": None if self.copies is None else self.copies.rows,
                        "bonus": self.steer}
            drafts = self._share(*self.head.draft(anchors, positions, slots, self._embed, self.target.head_logits,
                                                  depth=min(self.depth, DRAFT_BLOCK), noise=noise, **kept), size)
        else:
            drafts = self.empty_drafts
            torch.ne(slots, self.scratch, out=step.valid)
            step.ids.copy_(anchors)
            step.positions.copy_(positions)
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
        # Only live slots can expose draft context. Scratch rows use distinct
        # physical destinations and retain the staged rotary positions.
        owners = self.owners[:len(indices)] if self.depth else slots
        taps = self.taps[:step.ids.shape[0]]
        # The drafter's context runs beside the target on its second stream, in a Scratch of its own. The taps are ready before
        # the last layer's attention, and their projection fits beside what follows that layer's queries. Later it would
        # wait: V100 starts the blocks of concurrent launches in the order of the launches, and the head has 505. So the
        # gather goes first too: it is forked before ``end`` stores the window rows, which the head waits for. Nothing it runs
        # beside waits for another GPU. The context rows take the SMs that the head's last blocks leave free.
        # One V100, 200 W, CUDA graphs, 2026-12-23, us, all of it after the head / beside it: 1 lane of 6 rows 140 / 132, 2 of 6
        # 171 / 154, 4 of 6 220 / 202, 8 of 3 217 / 201, 8 of 5 364 / 348.
        main = side = None
        if taps.is_cuda:
            main, side = torch.cuda.current_stream(), target.shared_stream
        projected = []

        def project():
            if side is not None:
                side.wait_stream(main)
            with torch.cuda.stream(side):
                projected.append(self.head.project(taps))

        prior = target.index_context
        target.index_context = self.index_context
        try:
            state = target.begin(step)
            if ab.on("tap"):     # experiment only; otherwise the order before: window rows, projection, gather, rows, head
                target.layers_with_draft_taps(state, target.units, indices, taps, beside=project)
            else:
                target.layers_with_draft_taps(state, target.units, indices, taps)
                target.end(state, None)     # stores the window rows
                project()
            if side is not None:
                side.wait_stream(main)
            with torch.cuda.stream(side):
                self.head.store_context(owners, projected.pop(), step.positions, padding=(self.scratch, indices))
            # every verify row, in order (indices); captured shapes share one pool, so a frame's logits, read after later
            # frames run, live in its own buffer, as the packets and drafts do
            logits = target.end(state, slice(None), out=None if self._logits is None else self._logits[:len(indices)])
        finally:
            target.index_context = prior
        if side is not None:
            main.wait_stream(side)
        own = self._packet(step, logits)
        if not self.rejection:      # else behind the graph (``_exchange``)
            self.engine.comm.all_gather(own, self.packets)
        return VerifyOutput(self.packets, drafts, logits if self._logits is None else self._logits, self.row_of)

    def _packet(self, step, logits, masks=None) -> torch.Tensor:
        """This rank's packet of the output rows (``ds41_round.packet_words``): their maxima, its status row, and the keyed
        draws of the lanes with a staged inverse temperature; ``masks`` (``mask``) are applied to ``logits`` first."""
        first_id, noise = self.engine.rank * logits.shape[1], self._staged[5:7]
        if self._finish is not None:
            out = (self._own if self.rejection else
                   torch.empty(self.packets.shape[1], dtype=torch.float32, device=logits.device))
            self._finish(logits, step.token_req, step.qsl, step.positions, noise, self._status, out,
                         block=self.rows, first_id=first_id, masks=masks)
            return out
        lane = step.token_req.long()
        if masks is not None:
            own, bits = masks[:self.bucket * self.rows], masks[self.bucket * self.rows:].view(-1, logits.shape[1] // 32)
            which = own[lane * self.rows + torch.arange(len(lane)) - step.qsl.long()[lane]]
            allowed = (bits[:, :, None] >> torch.arange(32) & 1).bool().flatten(1)
            for row in (which >= 0).nonzero()[:, 0].tolist():
                logits[row].masked_fill_(~allowed[which[row]], float("-inf"))
        rows = (compact_packet(logits, self.engine.rank),
                keyed_rows(logits, first_id, step.positions, noise[0][lane], noise[1].view(torch.float64)[lane]))
        if self.depth:
            rows = [part.index_select(0, self.row_of) for part in rows]
        return torch.cat((rows[0].flatten(), self._status_row(), rows[1].flatten()))

    def _exchange(self, logits) -> None:
        """With ``rejection``, behind the frame's graph: the tested draws of its flagged lanes, then every rank's packet. A
        frame without such a lane (greedy ones) has nothing but the gather here, which a frame needs anyway: launches inside
        the graph would run in every frame, and a conditional node costs as much as they do. ``logits`` may have rows past the
        ones the frame verified; ``qsl`` ends before them."""
        if self.flagged:
            step = next(step for step in self.steps if step.ids.shape[0] == logits.shape[0])
            self._reject(logits, self._scores(), step.token_req, step.qsl, step.positions, self._staged[5:7],
                         self._staged[REJECT_ROW], self.kept, self._own, first_id=self.engine.rank * logits.shape[1])
        self.engine.comm.all_gather(self._own, self.packets)

    def _note(self, logits, warm: bool = False) -> None:
        """With a ``recorder``, behind a flagged frame's ``_exchange`` over the same ``logits``."""
        step = next(step for step in self.steps if step.ids.shape[0] == logits.shape[0])
        staged = self._staged
        self.recorder(self._reject, logits, self._scores(),
                      (step.token_req, step.qsl, step.positions, staged[5:7], staged[REJECT_ROW], self.kept),
                      (self.recorder.confidence[:self.bucket], staged[0], staged[2],
                       None if self.copies is None else self.copies.rows),
                      first_id=self.engine.rank * logits.shape[1], warm=warm)

    def mask(self, output: VerifyOutput, masks: torch.Tensor) -> VerifyOutput:
        """Every rank, after this shape's last run ``output``: its packets again, with every token a grammar does not
        allow at -inf, in the frame's logits too. ``masks`` INT32 on the device: [bucket * rows] which mask an output row
        has (-1: none; a lane's row past its verified ones is not read), then the masks of this rank's tokens, 32 to a
        word."""
        logits = output.local_logits
        step = next(step for step in self.steps if step.ids.shape[0] == logits.shape[0])
        own = self._packet(step, logits, masks)
        if self.rejection:          # a flagged lane has no masks: its rows are drawn as the first time
            self._exchange(logits)
        else:
            self.engine.comm.all_gather(own, self.packets)
        return output

    def _share(self, drafts, confidence, size: int | None = None) -> torch.Tensor:
        """Continue the head's drafts by the lanes' staged copies (``extended_drafts``), choose this frame's row count
        (``chosen_size``, ``stepwise_size`` where a lane's drafts are tested, or the one at index ``size``) and lay out its
        rows (``shared_rows``) in the step's tensors; the verified drafts (``kept``)."""
        staged = self._staged
        if self.recorder is not None:
            self.recorder.confidence[:self.bucket].copy_(confidence)
        if staged.is_cuda:
            step = self.step
            ds41_round.extension().layout(
                drafts, confidence, None if self.copies is None else (*self.copies, COPY_BREAK, COPY_PRICE), staged, self.scratch,
                self.sizes, self.price, -1 if size is None else size,
                (step.ids, step.positions, step.valid, step.token_req, self.owners), step.qsl, self.row_of, self.kept,
                self._flags, None if self.posted is None else (self.posted.host, self.posted.frames), self._steady)
            return self.kept
        # The host path (CPU tensors), the same rules in torch operations; no draft is tested here (``rejection``).
        if self.copies is not None:
            drafts, confidence = extended_drafts(self.copies, staged[2], staged[1], drafts, confidence, self.depth)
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
        self.owners[:len(lane)] = staged[2][lane]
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
        if self.posted is not None:
            self.posted.sent += 1
        if self.graph is None:
            output = self._body()
        else:
            self.graph.replay()
            output = self._graph_out
        if self.rejection:
            self._exchange(output.local_logits)
            if self.recorder is not None and self.flagged:
                self._note(output.local_logits)
        return output

    def accept(self, output: VerifyOutput, sampled, picks, rooms, stops, eos, expert_sample: int = 0) -> torch.Tensor:
        """Every rank, on the device, after this shape's last run ``output`` over ``len(rooms)`` live lanes: each lane's
        committed input count exactly as rank 0's ``dspark_serving.decide`` chooses it from the same gathered packets
        and device draws. A row's token is the first maximal rank's ID (``picks``: a lane's is -1), the frame's keyed
        draw (``ds41_round.FRAME_DRAW``) or the lane's rows of ``sampled`` (its index among the lanes that have some); a
        NaN/+inf flag or a non-finite maximum errors a reached row; a row continues to the next while its token is the
        next draft, is not one of the lane's end tokens (``eos[e]`` for each bit e of its ``stops``) and the count stays
        below the lane's ``rooms``. An erroring lane, or a room of zero (a lane that ended or was cancelled),
        commits nothing and keeps its anchor. ``picks``, ``rooms``, ``stops`` and ``eos`` are the host's integers.

        Stages the counts as this shape's pending commit and the next anchors and positions as its entries (slots
        and keyed noise unchanged), so ``replay`` verifies the lanes' next blocks; returns the counts.
        ``expert_sample`` is staged as the next run's expert-sample flag where the frame has the flag row, so a
        run-ahead successor never replays its predecessor's."""
        n, staged, drafts = len(rooms), self._staged, output.drafts
        if len(eos) > MAX_END_TOKENS:
            raise ValueError(f"DSpark acceptance compares at most {MAX_END_TOKENS} end tokens")
        if expert_sample and not self.expert_sampled:
            raise ValueError("DSpark acceptance stages an expert-sample flag only on rank 0 with expert balancing")
        if staged.is_cuda:
            counts = torch.empty(n, dtype=torch.int64, device=staged.device)
            ds41_round.extension().accept(output.packets, drafts, sampled, staged, counts, list(rooms), list(picks),
                                          list(stops), list(eos), EXPERT_ROW if self.expert_sampled else -1, expert_sample)
            return counts
        # The host path (CPU tensors), the same rule in torch operations.
        picks, rooms, stops, eos = (torch.tensor(values, dtype=torch.int64) for values in (picks, rooms, stops, eos))
        packet = output.compact[:, :n * self.rows]
        rank = packet[:, :, 0].argmax(0)                      # the first maximal rank, as greedy_tokens chooses
        best = packet.gather(0, rank.view(1, -1, 1).expand(1, -1, 3))[0]
        tokens = best[:, 1].long().view(n, self.rows)
        error = (packet[:, :, 2].ne(0).any(0) | ~torch.isfinite(best[:, 0])).view(n, self.rows)
        drawn = torch.from_numpy(packet_draws(output.packets.numpy()))[:n * self.rows].view(n, self.rows)
        blocks = [ds41_reject.resolve_block(own, kept) if pick == ds41_round.FRAME_DRAW else (own, [False] * self.rows)
                  for own, kept, pick in zip(drawn.tolist(), drafts[:n].tolist(), picks.tolist(), strict=True)]
        drawn, error = torch.tensor([own for own, _ in blocks]), error | torch.tensor([broken for _, broken in blocks])
        tokens = torch.where(picks[:, None] == ds41_round.FRAME_DRAW, drawn, tokens)
        if sampled is not None:
            tokens[picks >= 0] = sampled.view(-1, self.rows)
        head = tokens[:, :-1]
        on = (stops[:, None] >> torch.arange(eos.numel()) & 1).bool()
        ends = ((head[:, :, None] == eos) & on[:, None]).any(-1)
        go = (head == drafts[:n]) & ~ends & (self.offsets[1:] < rooms[:, None])
        chosen = 1 + go.long().cumprod(1).sum(1)
        failed = (error & (self.offsets < chosen[:, None])).any(1) | (rooms <= 0)
        counts = torch.where(failed, 0, chosen)
        staged[0, :n] = torch.where(failed, staged[0, :n], tokens.gather(1, (chosen - 1)[:, None])[:, 0])
        staged[1, :n] += counts
        staged[3, :n] = counts
        staged[4, :n] = staged[2, :n]
        if self.expert_sampled:
            staged[EXPERT_ROW, 0] = expert_sample
        return counts

    @torch.inference_mode()
    def warm_eager(self) -> None:
        """Startup: compile the eager Triton work between this shape's replays (``device_sampling.lane_rows`` at every
        count of lanes drawn after the frame), so no serving round compiles."""
        from providerone.cuda.device_sampling import lane_rows

        if on_triton_device(self._staged):
            lanes = torch.zeros(self.bucket, dtype=torch.int64, device=self._staged.device)
            for k in range(1, self.bucket + 1):
                lane_rows(self._staged[1], lanes[:k], packet_rows(self.packets), self.rows)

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
            if self.rejection:
                self.flagged = True
                self._exchange(warm.local_logits)
                if self.recorder is not None:
                    self._note(warm.local_logits, warm=True)
                self.flagged = False
            self._logits = torch.empty((self.tokens, warm.local_logits.shape[1]), dtype=torch.float32,
                                       device=self._staged.device)
        torch.cuda.current_stream().wait_stream(stream)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        frame = stream if len(self.steps) == 1 else outer
        with torch.cuda.graph(graph, pool=pool, stream=frame):
            self._graph_out = self._body(stream=stream)
        torch.cuda.current_stream().wait_stream(frame)
        self.graph = graph


class Readback:
    """Rank 0's copies of a round's results to pinned host memory, on a stream of their own: the forward's, whose peers
    wait for this rank at the next cross-rank sum, goes on beside them."""

    def __init__(self, device):
        self.stream = torch.cuda.Stream(device) if torch.device(device).type == "cuda" else None

    def __call__(self, *tensors):
        """The host tensors and the event after which they have landed (None on the CPU), behind the current stream's work.
        The caller keeps the tensors from being overwritten until then."""
        if self.stream is None:
            return [t.clone() for t in tensors], None
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            host = [t.to("cpu", non_blocking=True) for t in tensors]
            event = torch.cuda.Event()
            event.record()
        for t in tensors:
            t.record_stream(self.stream)
        return host, event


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

    Every vector width is prepared at the index classes of ``graphs.verify_classes`` (one below the context, then the
    context), and a frame replays its width's smallest class covering every row it verifies (``graphs.smallest_class``). A
    run-ahead frame's rows are staged on the device, so its class covers the furthest rows its lanes can reach
    (``ahead_end``), which rank 0 computes from the located positions and the frame carries to every rank.

    ``copies`` (the shapes' own table, or None): what may follow each slot's text, which the host stages between
    frames (``stage_copy``). A frame uses a slot's tokens only where the head's drafts agree with them, so stale ones
    never change a token.

    ``plain``: for widths whose menu has counts only copies can fill, the same width with the counts below those, at
    each of its index classes. A vector none of whose slots has staged tokens (``copying``, the same on every rank: the
    stages precede the frame) runs that shape: each count of a menu costs a frame a conditional graph node, chosen
    or not. Its outputs have the same layout, so nothing after a frame depends on which of the two ran it.

    A lane under an active grammar is decided like any other once ``mask`` has put its masks on the frame's rows, which
    rank 0 can compute while the frame runs (``drafts``).
    """

    def __init__(self, *shapes: SpecShape, copies: StagedCopies | None = None, plain: tuple[SpecShape, ...] = (),
                 recorder=None):
        if not shapes:
            raise ValueError("fixed DSpark verification needs a verify shape")
        if any(not s.depth for s in shapes):
            raise ValueError("fixed DSpark verification needs a positive depth")
        self._by_key = {(s.bucket, s.index_context): s for s in shapes}
        self._widths = sorted({s.bucket for s in shapes})
        self.context = max(s.index_context for s in shapes)
        self.classes = {width: sorted(c for w, c in self._by_key if w == width) for width in self._widths}
        widest = self._by_key.get((self._widths[-1], self.context))
        # Each vector width has its own depth and row counts, the same at each of its index classes, the last of which is
        # the context; widths are consecutive from one, or one width serves every count up to it.
        if (len(self._by_key) != len(shapes) or any(own[-1] != self.context for own in self.classes.values())
                or len(self._widths) > 1 and self._widths != list(range(1, len(self._widths) + 1))
                or any(s.spec is not widest.spec or s.head is not widest.head
                       or (s.depth, s.sizes) != (self._by_key[(s.bucket, self.context)].depth,
                                                 self._by_key[(s.bucket, self.context)].sizes)
                       for s in shapes)):
            raise ValueError("DSpark catalogue requires consecutive widths, each up to the widest index class, and shared "
                             "device state")
        if any(s.copies is not None and s.copies is not copies for s in shapes):
            raise ValueError("DSpark verify shapes must read their owner's staged copies")
        self._plain = {(s.bucket, s.index_context): s for s in plain}
        if (len(self._plain) != len(plain)
                or len(plain) != sum(len(self.classes.get(width, ())) for width in {s.bucket for s in plain})
                or any((full := self._by_key.get(key)) is None or s.spec is not full.spec or s.head is not full.head
                       or s.copies is not full.copies or s.copies is None or s.depth != full.depth
                       or len(s.sizes) >= len(full.sizes) or s.sizes != full.sizes[:len(s.sizes)]
                       for key, s in self._plain.items())):
            raise ValueError("a DSpark shape without copies needs the first counts of its width's menu at each of its "
                             "index classes")
        self.alternates: dict[int, tuple[dict, dict]] = {}    # experiment only: each variant's shapes, as the two above
        self.copies = copies
        self.recorder = recorder                              # the shapes' own (``ds41_reject.Recorder``), for /stats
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
        self._sampled = None                                 # the tokens of those drawn after the frame (``note_draws``)
        self.readback = None        # rank 0: the event after which the pending vector's outputs may be overwritten
        device = widest.target.device
        self._uploads = torch.cuda.Stream(device) if device.type == "cuda" else None    # the masks', beside the frame
        # rank 0: (sequence, ((slot, count), ...)) decided for ``pending``, not yet announced
        self.decided: tuple[int, tuple[tuple[int, int], ...]] | None = None
        # rank 0: returns the (sequence, rooms, stops, end tokens) that settle the pending run-ahead vector on the device
        # (``commit_device``), its masks applied
        self.settle_rooms: Callable[[], tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] | None = None
        # rank 0: (sequence, counts) a ``commit_device`` committed
        self.device_settled: tuple[int, tuple[int, ...]] | None = None
        self._host_slots = np.full(widest.bucket, widest.scratch, dtype=np.int64)
        self._host_counts = np.full(widest.bucket, -1, dtype=np.int64)
        self._slots = torch.from_numpy(self._host_slots).to(widest.target.device, copy=True)
        self._counts = torch.from_numpy(self._host_counts).to(widest.target.device, copy=True)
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

    def stage_copy(self, slot: int, position: int, matched: int, tokens) -> None:
        """Every rank: ``tokens`` (at most COPY_TOKENS) may follow ``slot``'s text from ``position`` on, whose last
        ``matched`` tokens stand before them in the place they are from; none: nothing may. Frames already enqueued read
        what was staged before (stream order)."""
        if (self.copies is None or not 0 <= slot < self.shape.scratch or not 0 <= matched <= position
                or len(tokens) > COPY_TOKENS
                or any(not 0 <= token < self.shape.engine.geometry.vocab for token in tokens)):
            raise ValueError("invalid staged copy of a DSpark slot")
        words = torch.full((2 + COPY_TOKENS,), -1, dtype=torch.int64)
        words[0], words[1] = position - matched, position
        words[2:2 + len(tokens)] = torch.tensor(tokens, dtype=torch.int64)
        words = words.pin_memory() if self.copies.rows.is_cuda else words
        self.copies.since[slot].copy_(words[0], non_blocking=True)
        self.copies.rows[slot].copy_(words[1:], non_blocking=True)
        (self.copying.add if len(tokens) else self.copying.discard)(slot)

    def _width(self, count: int) -> int:
        return count if len(self._widths) > 1 else self._widths[0]

    def _shape(self, slots, end: int) -> SpecShape:
        """The shape of a vector of ``slots`` whose rows end at most at ``end`` (position + rows): its width's
        smallest index class covering them, without the counts for copies when no slot has any staged; refuses rows
        past every class."""
        width = self._width(len(slots))
        key = width, smallest_class(self.classes[width], end)
        # experiment only: the variant whose turn the next frame is, where it has a shape for this key
        by_key, plain = self.alternates.get(ab.turn(self.next_sequence), (self._by_key, self._plain))
        if key not in by_key:
            by_key, plain = self._by_key, self._plain
        return by_key[key] if not self.copying.isdisjoint(slots) else plain.get(key, by_key[key])

    def depth_for(self, count: int) -> int:
        """The most drafts of one stream in a vector of ``count`` streams."""
        return self._by_key[(self._width(count), self.context)].depth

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
        for variant, (by_key, plain) in self.alternates.items():      # experiment only
            ab.choose(ab.VARIANTS[variant])
            before = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            # In one order on every rank, which a set of shapes with equal rows does not have: each capture's warm-up
            # runs cross-rank sums.
            own = sorted({*by_key.values(), *plain.values()}, key=lambda s: (-s.tokens, s.bucket))
            for shape in own:
                shape.capture(pool, stream, outer)
            torch.cuda.synchronize()
            after = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            launches = ", ".join(f"{name} {count}" for (of, name), count in ab.calls.items() if of == ab.current)
            print(f"[providerone] A/B variant {variant} {ab.current}: rank {self.shape.engine.rank}, {len(own)} shapes, "
                  f"{sum(len(s.sizes) for s in own)} forwards, {(before - after) / (1 << 20):.0f} MiB of "
                  f"{ab.VARIANT_BYTES >> 20}, launches of its own modules: {launches or 'none'}", flush=True)
        ab.choose(ab.VARIANTS[0])
        torch.cuda.synchronize()
        for posted in {shape.posted for shape in self.shapes} - {None}:
            posted.restart()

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
        """Every rank, after a verify with keyed lanes: their (mask, words) and the tokens of those with a nucleus or
        min-p cut, which draw after the frame, else None (a run-ahead verify keeps them: the same lanes draw again)."""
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

    def drafts(self, event) -> list[list[int]] | None:
        """Rank 0: the drafts the pending vector verifies, by lane, as soon as its frame has posted them (None: it does
        not; they are among its outputs). ``event`` completes behind the frame."""
        shape = self.pending_shape
        if shape.posted is None:
            return None
        count = len(self.pending[1])
        return shape.posted.wait(event)[:count * shape.depth].reshape(count, shape.depth).tolist()

    def mask(self, sequence: int, index, bits) -> VerifyOutput:
        """Every rank: put masks on the pending vector's rows before it is decided (``SpecShape.mask``). ``index``: which
        mask each of its lanes' rows has, -1 none; ``bits``: the masks of this rank's tokens (INT32 arrays)."""
        shape = self.pending_shape
        if self.pending is None or sequence != self.pending[0] or self.decided is not None:
            raise ValueError("DSpark masks belong to the undecided pending vector")
        words = np.full(shape.bucket * shape.rows + len(bits), -1, dtype=np.int32)
        words[:len(index)], words[shape.bucket * shape.rows:] = index, bits
        masks = torch.from_numpy(words)
        if self._uploads is not None:       # it lands while the frame still runs
            stream = torch.cuda.current_stream()
            with torch.cuda.stream(self._uploads):
                masks = masks.pin_memory().to(shape.target.device, non_blocking=True)
            stream.wait_stream(self._uploads)
            masks.record_stream(stream)
        self._landed()
        self._pending_output = shape.mask(self._pending_output, masks)
        return self._pending_output

    def _accept(self, rooms, stops, eos, expert_flag=0):
        from providerone.cuda.device_sampling import WORDS, whole_row

        count = len(self.pending[1])
        shape = self.pending_shape
        if len(rooms) != count or len(stops) != count:
            raise ValueError("a DSpark device decision must cover the pending vector's lanes")
        (keyed, words), picks, k, later = self.draws, [-1] * count, 0, 0
        for i in range(count):
            if keyed >> i & 1:
                if whole_row(words[k * WORDS:(k + 1) * WORDS]):
                    picks[i] = ds41_round.FRAME_DRAW
                else:
                    picks[i], later = later, later + 1
                k += 1
        if later and (self._sampled is None or self._sampled.numel() != later * shape.rows):
            raise ValueError("a DSpark device decision needs one keyed draw per row of each lane drawn after the frame")
        return shape, shape.accept(self._pending_output, self._sampled if later else None, picks, rooms, stops, eos,
                                   expert_flag)

    def _landed(self) -> None:
        """Before anything overwrites a frame's outputs: behind the host's copies of the pending ones."""
        if self.readback is not None:
            torch.cuda.current_stream().wait_event(self.readback)
            self.readback = None

    def verify_ahead(self, sequence: int, rooms, stops, eos, end: int, *, snapshot=None) -> VerifyOutput:
        """Every rank: decide the pending vector on the device (``SpecShape.accept``), then verify the same lanes'
        next blocks at the index class covering ``end`` (``ahead_shape``); that run's first kernels commit the
        decided counts. ``snapshot`` (rank 0): what copies the counts to the host (``Readback``), behind an event
        (``VerifyOutput.accepted``)."""
        if self.pending is None or self.decided is not None or type(sequence) is not int \
                or sequence != self.next_sequence:
            raise ValueError("a DSpark run-ahead verify needs the undecided pending vector and the next sequence")
        successor = self.ahead_shape(end)
        # the acceptance launch stages the successor's own sample flag before the frame is copied to it
        shape, counts = self._accept(rooms, stops, eos, self._take_expert_flag())
        accepted = None
        if snapshot is not None:
            (host,), event = snapshot(counts)
            accepted = host, event
        if successor is not shape:
            # The same width at another class: it replays the frame ``accept`` staged (anchors, positions, slots,
            # commits and keyed noise), stream-ordered after it.
            successor._staged.copy_(shape._staged)
            successor.flagged = shape.flagged
        self._landed()
        output = successor.replay()
        if ab.log is not None and snapshot is not None:     # experiment only
            ab.log.accepted(sequence - 1, host)
            ab.log.frame(sequence, successor, True)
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
        self._landed()
        output = shape.run(entries, expert_sample=self._take_expert_flag())
        if ab.log is not None and shape.engine.rank == 0:   # experiment only
            ab.log.frame(sequence, shape, False)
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
