"""DeepSeek-V4.1-Flash-1017 DSpark head (3 stages, block 5) on one SM70 rank of the TP8 x (ETP4 x EP2) lane.

Port of 1Cat-vLLM 4d57473d ``vllm/models/deepseek_v41/dspark.py`` (V41DraftModel / V41DraftAttention /
V41DraftMoE / DSparkDeepseekV41ForCausalLM), ``markov_fused.py`` and the DSpark parts of
``vllm/v1/spec_decode/{dspark,dflash}.py`` + ``utils.copy_and_expand_dflash_inputs_kernel`` (SAMPLE_FROM_ANCHOR).
The device programs are the target's decode kernels (``dspark_fused``) and the token step ``ds41_draft_tokens``.

Equations (upstream):
- context rows (target-verified tokens at positions t): ``states = main_norm(main_proj(taps))`` with
  ``taps = cat(mean_hc(h_37), mean_hc(h_38), mean_hc(h_39)) * 2^-6`` in FP16, h_i the FP32 HC residual entering
  target layer i (pre-block, ``DeepseekV41TextConfig.eagle_aux_hidden_state_layer_ids == dspark_target_layer_ids``);
  per stage ``kv = qdq(rope(kv_norm(wkv(states)), t))`` is stored in that stage's window at t. The context rows are
  NOT run through the draft stages.
- proposal for anchor a (the target's newly sampled token) at position p: query ids [a, noise x4] at p..p+4,
  embedded with the TARGET embedding, HC-expanded (4 FP32 streams, pre=[1,0,0,0]); each stage is V41Block's
  unfused order (attention collapse uses the previous sub-layer's pre-mix); attention is non-causal over the 128
  window rows p-128..p-1 plus the 5 query KVs (own sinks, MQA latent 512, scale 512^-0.5); MoE = 128 experts top-3
  (sqrtsoftplus, scale 1.5) + shared expert, partials summed in FP32. Output ``h = collapse_hc(hidden, pre)``
  (FP32, unnormalized); logits = TARGET head(fp16(norm(h))); all 5 rows are sampled: row j proposes the token at
  p+1+j. Markov: ``logits_j + W_head @ embed(prev_j)`` with prev_0 = a, prev_j = draft_{j-1}; greedy = argmax
  (lowest index on ties). Confidence logit_j = ``w_conf . cat(h_j, embed(prev_j))``: sigmoid(logit_j) estimates the
  chance that draft j is kept given that the drafts before it are.
ProviderOne changes, recorded:
- TP8 dense/attention (8 heads, 1 output group per rank) and ETP4 x EP2 experts instead of TP4; the target's decode
  kernels over exact packed weights (``dspark_fused``), with FP32 cross-rank sums.
- Window: a per-slot ring [slots, 3, 256, 512] FP16 indexed by position mod 256 instead of the paged draft cache
  (same rows; reads p-128..p-1 only). Rows of rejected positions may stay in the ring: they lie at >= p and are
  never read before being overwritten.
- Requests are batched: B requests x 5 rows in one pass; a row does not depend on the requests beside it.
- Markov embedding in its exact BF16 (upstream rounds it to FP16: 1 flushed, ~350 rounded values, see the audit).
- TP8 vocabulary: the target head is vocabulary-sharded (rank r: rows [V/8 r, +V/8)), so the Markov head is too; the
  sequential steps and the ranks' maxima (lowest index on ties) are one launch (``ds41_draft_tokens``). ``main_proj``
  is row-sharded (640 output features per rank, all-gathered): 137 MiB less replicated memory per rank.
"""

from __future__ import annotations

import torch

from . import dspark_weights as dw

RING, WINDOW = dw.RING, 128


class DSparkHead:
    """One rank's DSpark head: the per-slot draft window ring and the batched proposals.

    ``w``: the rank's weights with their packed projections and experts (``w.packed``). ``comm``: the lane's
    ``Collectives``, whose communicator needs the draft kernel's line mailbox (``ds41_draft_tokens.admitted``).
    ``vocab_first``: this rank's first vocabulary row (the target head's shard). ``target_embed`` optionally prepares
    one NOISE row from the installed target before graph capture."""

    def __init__(self, w: dw.DSparkWeights, *, slots: int, comm, device="cuda", vocab_first: int = 0, target_embed=None):
        from providerone.cuda.sm70 import ds41_draft_tokens

        from .dspark_fused import Forward

        if not ds41_draft_tokens.admitted(comm.world):
            raise RuntimeError("DeepSeek-V4.1 drafting needs the small NVLink collectives (providerone.cuda.small_gather) "
                               "between all eight GPUs")
        self.w, self.device = w, torch.device(device)
        self.ring = torch.zeros(slots, dw.STAGES, RING, dw.HEAD_DIM, dtype=torch.float16, device=self.device)
        # First position whose ring row a slot's proposals may read. An ordinary round may write no ring rows
        # (``DecodeGraphs.tapped``), so a stream that resumes drafting after it masks the rows it did not refresh (proposal
        # quality only: the verification decides every emitted token). Graph inputs read it in place.
        self.window_start = torch.zeros(slots, dtype=torch.int64, device=self.device)
        # Host bookkeeping per slot of the ring rows its current chain holds: (lo, hi, top) = rows for positions
        # [lo, hi) are valid (proposals read them from window_start on), and top is the highest position written since the
        # last reset (rows wrap modulo RING, so a later write can overwrite an older valid row).
        self.coverage = {}
        self.started = {}               # slot -> its ``window_start``, where one was set since its last reset
        self._proposal_embed = None
        if target_embed is not None:
            from .dspark_embedding import ProposalEmbedding
            self._proposal_embed = ProposalEmbedding(target_embed, self.ring.device)
        self.fused = Forward(w, w.packed, comm, self.ring, self.window_start)
        self.tokens = ds41_draft_tokens.Tokens(comm.world, w.markov_head, w.markov_embed, w.confidence, vocab_first)

    def insert_context(self, slots, taps, positions):
        """Store context rows: slots int64 [T] (one slot per row), FP16 taps [T, 15360] (the layers 37, 38, 39 HC means
        times 2^-6), positions int64 [T]: ``project``, then ``store_context``."""
        if taps.shape[0]:
            self.store_context(slots, self.project(taps), positions)

    def project(self, taps):
        """This rank's columns [T, 640] of the projected taps. No other rank takes part. Graph-capturable."""
        return self.fused.project(taps)

    def store_context(self, slots, part, positions, *, padding=None):
        """Store the context rows of the taps that every rank projected to its ``part``; launched after ``project`` in one
        stream order, by every rank in the same place among its collectives.
        The positions for each live slot must be distinct modulo RING. Verify blocks and the final WINDOW
        prompt positions have this property. A graph may supply (scratch slot, distinct scratch rows) for the
        padded lanes. Those destinations do not change the rotary positions. Graph-capturable."""
        if not (slots.shape == positions.shape == (part.shape[0],)):
            raise ValueError("DSpark context rows need one slot and position per tap row")
        self.fused.store_context(slots, part, positions, padding)

    def reset_slot(self, slot):
        self.ring[slot].zero_()
        self.window_start[slot] = 0
        self.coverage.pop(slot, None)
        self.started.pop(slot, None)

    def truncate(self, slot, position):
        """The slot's chain resumed at ``position`` (its own snapshot): rows past it may belong to the abandoned
        continuation, so coverage ends there."""
        old = self.coverage.get(slot)
        if old is not None:
            self.coverage[slot] = (old[0], max(old[0], min(old[1], position)), old[2])

    def note_rows(self, slot, lo, hi):
        """Rows for positions [lo, hi) of the slot's current chain were written. Rows past ``hi`` from an earlier
        write may belong to a diverged continuation, so a write never extends coverage beyond its own end."""
        if hi <= lo:
            return
        old = self.coverage.get(slot)
        top = hi if old is None else max(old[2], hi)
        if old is not None and old[0] <= lo <= old[1]:
            self.coverage[slot] = (old[0], hi, top)
        else:
            self.coverage[slot] = (lo, hi, top)

    def covers(self, slot, lo, hi, end):
        """Do valid rows cover positions [lo, hi) for a window ending at ``end`` (no newer write wrapped onto
        them: every write since the reset lies below lo + RING)?"""
        c = self.coverage.get(slot)
        return c is not None and c[0] <= lo and c[1] >= hi and c[2] <= lo + RING and hi <= end

    def masks(self, slot, lo):
        """Does the slot's window start lie past position ``lo`` (an earlier restart at a later anchor, e.g. of a
        continuation the slot's chain rewound past)? The coverage cannot tell: rows of a prompt or of ordinary rounds
        extend it below a start that no vector has moved since."""
        return self.started.get(slot, 0) > lo

    def restart_window(self, slots, starts):
        """Proposals for each slot read only ring rows at or after its start position (a resumed stream's anchor, or
        the first row a newly admitted prompt's window may read). Rows already written from ``start`` on stay covered."""
        rows, first = torch.tensor([slots, starts], dtype=torch.int64).to(self.device, non_blocking=True)
        self.window_start[rows] = first
        for slot, start in zip(slots, starts):
            self.started[slot] = start
            old = self.coverage.get(slot)
            if old is not None and old[0] <= start <= old[1]:
                self.coverage[slot] = (start, old[1], old[2])
            else:
                self.coverage[slot] = (start, start, start if old is None else old[2])

    def _proposal_rows(self, anchors, embed):
        if embed is None:
            if self._proposal_embed is None:
                raise ValueError("DSpark needs an installed target embedding or a standalone embedding callback")
            return self._proposal_embed(anchors)
        b = anchors.shape[0]
        ids = torch.full((b, dw.BLOCK), dw.NOISE, dtype=torch.int64, device=self.device)
        ids[:, 0] = anchors
        x = embed(ids.reshape(-1))
        if x.dtype != torch.float16 or x.shape != (b * dw.BLOCK, dw.HIDDEN):
            raise ValueError("the target embedding callback returns FP16 [B*5, 5120]")
        return x

    def draft(self, anchors, anchor_pos, slots, embed, head, *, depth: int = dw.BLOCK, noise=None, kept=None, steady=None,
              flags=None, sharpen: float = 1.0, copies=None, bonus: float = 0.0):
        """(drafts int64 [B, depth], their confidence logits FP32 [B, depth], rank 0's on every rank): positions
        p+1 .. p+depth, greedy or keyed ``noise`` rows, for B requests with anchors, anchor positions and slots as int64
        [B]; graph-capturable.

        Depth is fixed for the graph and shared by every rank. The bidirectional forward and target head compute
        all five rows per request; the sequential Markov steps stop at the depth.
        ``embed(ids [B*5]) -> FP16 [B*5, 5120]``, or ``None`` for the installed target's.
        ``head(fp16 [B*5, 5120]) -> FP32 [B*5, V_local]`` is this rank's vocabulary shard of the target head.
        ``noise``: (seeds int64 [B], inverse temperatures FP64 [B]): rows with a positive inverse temperature propose
        the keyed Gumbel maximum the target's sampler draws at each draft position (coupled proposals).
        ``kept``, ``steady``, ``flags``, ``sharpen``, ``copies``, ``bonus``: ``ds41_draft_tokens.Tokens.draft``.
        """
        if type(depth) is not int or not 1 <= depth <= dw.BLOCK:
            raise ValueError(f"DSpark draft depth must be an integer in [1, {dw.BLOCK}]")
        from providerone.cuda.sm70 import ds41_hc

        # The confidences read only the pre-mix, a sigmoid of its own logits: the Sinkhorn passes over comb are not needed.
        inputs, residual, mix = self.fused.draft_rows(self._proposal_rows(anchors, embed), slots, anchor_pos)
        tokens = torch.empty(anchors.shape[0], depth, dtype=torch.int64, device=self.device)
        scores = self.tokens.draft(head(inputs), anchors, tokens,
                                   noise=None if noise is None else (*noise, anchor_pos),
                                   residual=residual, pre=ds41_hc.mixes(mix, iters=1)[0],
                                   **({} if flags is None else {"kept": kept, "steady": steady, "flags": flags, "sharpen": sharpen,
                                       **({} if copies is None or not bonus else
                                          {"slots": slots, "copies": copies, "bonus": bonus})}))
        return tokens, scores
