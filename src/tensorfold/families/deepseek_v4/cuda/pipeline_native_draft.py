"""Private C1 native proposal, target verification and FT tap owner for PP2."""

from dataclasses import replace
from hashlib import sha256
from time import monotonic, sleep

import torch

from tensorfold.cleanup import finish

from . import dspark_serving
from .device_sampling import lane_noise, row_words
from .dspark_head import WINDOW
from .pipeline_dispatch import PipelinePreparedDraft
from .pipeline_draft_receipts import PipelineDraftReceipts
from .pipeline_proposals import PipelineProposalLane, PipelineProposals
from .pipeline_transport import PipelineTransport
from .round_sampling import compact_packet, greedy_tokens
from .speculation import PipelineInputSpeculation, PipelineWindowRollback


def tap_rows(tokens, end):
    """Full-step source rows for the latest available FT window."""
    start = end - tokens
    return tuple((row, start + row) for row in range(max(0, tokens - WINDOW), tokens))


def proposal_noise(policy):
    if not dspark_serving.sampled_draftable(policy):
        return None
    # The FT head consumes only seed and inverse temperature. The target
    # verifier still applies the original policy, including every filter.
    return lane_noise(row_words(replace(policy, top_k=0, top_p=1.0, min_p=0.0)))


class PipelineNativeDraft:
    """One stage-local producer. The dispatcher owns its command and commit."""

    def __init__(self, world, target, namespace, *, vocabulary, eos, timeout_s):
        stage = target.w.stage
        if (stage is None or target.slots != 2 or target.pool.owned or vocabulary != target.g.vocab
                or type(eos) is not tuple or any(type(token) is not int or not 0 <= token < vocabulary for token in eos)):
            raise ValueError("native PP2 draft owner requires one fresh text slot and its EOS table")
        self.world, self.target, self.eos = world, target, eos
        self.input_stage = stage.owns_input
        self.rollback = PipelineInputSpeculation(target) if self.input_stage else PipelineWindowRollback(target)
        self.proposals = PipelineProposals(
            world, target, sha256(namespace + b"/proposal").digest()[:16],
            max_anchors=1, max_frame_bytes=8192, timeout_s=timeout_s)
        self.verify = PipelineTransport(
            world, sha256(namespace + b"/verify").digest()[:16],
            max_tokens=6, max_frame_bytes=8192, timeout_s=timeout_s)
        self.receipts = PipelineDraftReceipts(
            world, namespace, slots=1, vocabulary=vocabulary, timeout_s=timeout_s)
        self.ready = self.closed = self.failed = False
        self.pending = None

    def prepare(self, frame, weights=None):
        if self.ready or self.closed or self.failed:
            raise RuntimeError("native PP2 draft owner is already prepared or retired")
        try:
            self.proposals.prepare(frame, weights)
        except BaseException:
            self.failed = True
            raise
        self.ready = True

    def _idle(self):
        if not self.ready or self.closed or self.failed or self.pending is not None:
            raise RuntimeError("native PP2 draft owner is unready, poisoned or still borrowed")

    def reset_slot(self, slot):
        self._idle()
        if slot != 0:
            raise ValueError("native PP2 draft owner requires slot zero")
        if not self.input_stage:
            try:
                self.proposals.head.reset_slot(slot)
            except BaseException:
                self.failed = True
                raise

    def ordinary_output(self, step, scores, incoming, end):
        """Seed the current FT window from contiguous ordinary target rows."""
        self._idle()
        if self.input_stage or step.num_reqs != 1:
            raise ValueError("native PP2 ordinary taps require the one output-stage request")
        try:
            requested = tap_rows(step.ids.numel(), end)
            out = self.target.forward_stage(step, scores, boundary=incoming, draft_taps=requested)
            head = self.proposals.head
            head.insert_context(torch.zeros_like(out.positions), out.taps, out.positions)
            head.note_rows(0, requested[0][1], end)
            return out.logits
        except BaseException:
            self.failed = True
            raise

    def prepare_draft(self, sequence, wire, request, materialize):
        self._idle()
        try:
            pending = self.pending = {}
            slot, at, depth = request.handle.slot, request.position, request.depth
            policy = request.sampling
            sampled = dspark_serving.sampled_draftable(policy)
            head = self.proposals.head
            if head is not None and not head.covers(slot, max(0, at - WINDOW), at, at):
                raise ValueError("native PP2 draft requires the complete latest FT tap window")
            lane = PipelineProposalLane(slot, at, request.anchor, proposal_noise(policy))
            result = self.proposals.draft(sequence + 1, wire, (lane,), depth=depth)
            local = None if result is None else tuple(result.tolist()[0])
            proposed = self.receipts.proposals(sequence, wire, slot=slot, depth=depth, room=request.room, local=local)
            ids = (request.anchor, *proposed)
            width = len(ids)
            frame = wire + b"".join(token.to_bytes(4, "little") for token in ids)
            target, rollback = self.target, self.rollback

            def compute(incoming):
                step = rollback.begin(replace(materialize(ids), spec=rollback, single_token_slots=False))
                pending["step"] = step
                if self.input_stage:
                    state = target.begin_pipeline_verify(step)
                    target.layers(state, target.units)
                    return state["boundary"]
                rollback.validate_step(target, step)
                state = target._resume_stage(step, incoming)
                rows = torch.arange(width, device=target.device, dtype=torch.long)
                taps = pending["taps"] = torch.empty((width, 3 * target.g.hidden), dtype=torch.float16,
                                                       device=target.device)
                target.layers_with_draft_taps(state, target.units, rows, taps)
                scores = target.end(state, rows)
                if sampled:
                    return target.c.gather(scores)
                return target.c.gather_rank_major(compact_packet(scores, target.w.rank))

            scores = self.verify.execute(sequence, width, frame, compute)
            local = None
            if self.world.rank == 4:
                eos = self.eos if request.stop_eos else ()
                if sampled:
                    local = tuple(dspark_serving.decide_sampled(policy, scores, ids[0], proposed, at, request.room, eos))
                else:
                    choices = greedy_tokens(scores.cpu(), width)
                    local = tuple(dspark_serving.decide(choices, ids[0], proposed, request.room, eos))
            emitted = self.receipts.verdict(sequence, local)
            ft_done = torch.cuda.Event() if head is not None else None

            def check(keep):
                rollback.validate_commit((keep,))

            def apply(keep):
                rollback.commit((keep,))
                if ft_done is not None:
                    if keep:
                        positions = pending["step"].positions[:keep]
                        head.insert_context(torch.full_like(positions, slot), pending["taps"][:keep], positions)
                    ft_done.record()

            def fence(deadline):
                while not rollback.commit_complete() or ft_done is not None and not ft_done.query():
                    self.world.check()
                    if monotonic() >= deadline:
                        raise TimeoutError("native PP2 speculation did not fence its retained taps")
                    sleep(0)
                target.lattice.check()
                self.world.check()
                return True

            def retire(receipt):
                self.receipts.retire(receipt)
                if not rollback.retire():
                    raise RuntimeError("native PP2 released a target lease before local completion")
                (_, kept), = receipt.decisions
                if head is not None:
                    head.note_rows(slot, at, at + kept)
                self.pending = None

            return PipelinePreparedDraft(proposed, emitted, check, apply, fence, retire)
        except BaseException:
            self.failed = True
            raise

    def close(self):
        if self.closed:
            return
        if (self.failed or self.pending is not None) and (not self.world.retired or not self.target.c.world.retired):
            raise RuntimeError("native PP2 draft owner requires fenced retirement of both communicators")
        finish((self.receipts.close, self.verify.close, self.proposals.close))
        self.pending = None
        self.closed = True
