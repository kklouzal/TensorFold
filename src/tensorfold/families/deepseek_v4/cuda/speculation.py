"""Target-side state of DeepSeek-V4.1 verify forwards (DSpark): rejected draft rows leave no per-slot state behind.

A verify forward runs each drafting request's block [anchor, d1 .. dD] at positions p .. p+D (D <= 5) through the
target; only the anchor and the accepted drafts (``count`` = 1 + accepted inputs) are kept. Per-slot state and how a
rejected row is undone:

- KV pages (compressed latent / indexer rows): nothing to undo. A position's rows are written before any read of
  them (insert precedes select/attend per layer, reads are causal), so a rejected position's rows are rewritten by
  the next forward that reaches it (``prefix.py``'s contract for rows past a slot's length).
- Window rings ([slots, 128, 512] FP16 per layer, row p % 128): a verify row at p+j overwrites the row of position
  p+j-128, which later queries still read. ``backup`` copies every such row (per layer, slot, j) before the ring
  insert; ``commit`` writes back rows j >= count. (1Cat-vLLM upstream instead sizes its rings 256 > 128 + 6.)
- Engram n-gram history and ratio-2 compressor partials: the forward does not commit them (patch 85's
  ``commit_all``); it snapshots one candidate per possible count instead (the friend's ``MuSpeculation`` kernels,
  ``kernels/mu_state.py``: upstream ``_history_candidates`` / ``_pool_c2`` candidates with a slot axis) and
  ``commit`` stores the candidate of ``count`` inputs. A count above the block, or a commit for a slot whose last
  forward was not a verify forward, sets the states' trap word (the forward checks committed == start).

``commit(slots, counts)`` runs before the slot's next forward, on every rank (count < 0: nothing to commit; the
slot's last forward committed everything). Every launch is graph-capturable (no host reads).
"""

from __future__ import annotations

import torch

from .kernels.mu_state import (_mu_c2_candidates, _mu_commit_c2_accepted, _mu_commit_history_accepted,
                               _mu_history_candidates, _mu_snapshot_lengths)
from .kernels.triton_utils import jit, tl

MAX_ROWS = 8           # rows of one verify request (anchor + up to 5 drafts, padded to a power of two)


@jit
def _ring_backup(ring, backup, positions, token_req, qsl, req_slot, first, S: tl.constexpr, RING: tl.constexpr,
                 K: tl.constexpr):
    """backup[slot, j] = ring[slot, (p0 + j) % RING] for each verify token (j = its offset in its request)."""
    t = tl.program_id(0)
    r = tl.load(token_req + t).to(tl.int64)
    rr = tl.where(r >= 0, r, 0)
    s0 = tl.load(qsl + rr).to(tl.int64)
    slot = tl.load(req_slot + rr).to(tl.int64)
    position = tl.load(positions + t).to(tl.int64)
    j = t - s0
    ok = (r >= 0) & (slot >= 0) & (slot < S) & (j < K) & (position >= 0)
    col = tl.arange(0, 512)
    data = tl.load(ring + (slot * RING + position % RING) * 512 + col, ok, 0)
    tl.store(backup + (slot * K + j) * 512 + col, data, ok)
    if j == 0:
        tl.store(first + slot, position, ok)


@jit
def _ring_restore(rings, backup, first, lengths, slots, counts, layer_stride, backup_stride, S: tl.constexpr,
                  RING: tl.constexpr, K: tl.constexpr):
    """Every layer l: ring[l, slot, (p0 + j) % RING] = backup[l, slot, j] for count <= j < n (n: the slot's last
    verify length)."""
    e, layer, j = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(slots + e).to(tl.int64)
    count = tl.load(counts + e).to(tl.int64)
    live = (slot >= 0) & (slot < S) & (count >= 0)
    safe = tl.where(live, slot, 0)
    n = tl.load(lengths + safe)
    position = tl.load(first + safe) + j
    ok = live & (j >= count) & (j < n) & (position >= 0)
    col = tl.arange(0, 512)
    data = tl.load(backup + layer * backup_stride + (safe * K + j) * 512 + col, ok, 0)
    tl.store(rings + layer * layer_stride + (safe * RING + position % RING) * 512 + col, data, ok)


class Speculation:
    """Candidate snapshots of one Target's per-slot state (``hash_state``, ``c2``) and its ring backups.

    ``rings``: the pool's ring bank [layers, slots, 128, 512] FP16 (the per-layer rings are its views)."""

    def __init__(self, target, rings: torch.Tensor):
        hs = target.hash_state
        self.hash_state, self.c2 = hs, target.c2
        self.S = hs.slots                                  # real slots; index S is the scratch slot
        self.J = MAX_ROWS + 2
        dev = rings.device
        self.rings = rings
        self.ring_rows = rings.shape[2]
        self.cand_n = torch.zeros(self.S + 1, dtype=torch.int64, device=dev)
        self.history = torch.full((self.S + 1, self.J, 4), -1, dtype=torch.int64, device=dev)
        self.partials = {l: torch.zeros(self.S + 1, self.J, 2, 512, dtype=torch.float32, device=dev) for l in self.c2}
        self.cand_pos = {l: torch.zeros(self.S + 1, self.J, dtype=torch.int64, device=dev) for l in self.c2}
        self.backup = torch.zeros(rings.shape[0], self.S + 1, MAX_ROWS, 512, dtype=torch.float16, device=dev)
        self.first = torch.zeros(self.S + 1, dtype=torch.int64, device=dev)

    @property
    def nbytes(self) -> int:
        tensors = [self.cand_n, self.history, self.backup, self.first, *self.partials.values(),
                   *self.cand_pos.values()]
        return sum(t.numel() * t.element_size() for t in tensors)

    # ---- inside a verify forward (Target, every rank)
    def snapshot_hash(self, step) -> None:
        if not step.num_reqs:
            return
        hs = self.hash_state
        _mu_snapshot_lengths[(step.num_reqs,)](step.qsl, step.req_slot, step.token_req, self.cand_n, S=self.S)
        _mu_history_candidates[(step.num_reqs, self.J)](
            step.ids, step.positions, step.valid, step.qsl, step.req_slot, step.token_req, hs.token_map, hs.history,
            self.history, S=self.S, VOCAB=hs.token_map.numel(), J=self.J)

    def snapshot_c2(self, layer: int, values, scores, step) -> None:
        if not step.num_reqs:
            return
        _mu_c2_candidates[(step.num_reqs, self.J)](
            values.contiguous(), scores.contiguous(), step.positions, step.qsl, step.req_slot, step.token_req,
            self.c2[layer].partial, self.partials[layer], self.cand_pos[layer], S=self.S, J=self.J, D=512, BLOCK=512)

    def backup_ring(self, layer: int, step) -> None:
        """Before ``layer``'s ring insert: keep the rows the verify tokens overwrite."""
        tokens = step.positions.shape[0]
        if tokens:
            _ring_backup[(tokens,)](self.rings[layer], self.backup[layer], step.positions, step.token_req, step.qsl,
                                    step.req_slot, self.first, S=self.S, RING=self.ring_rows, K=MAX_ROWS)

    # ---- before the slot's next forward (every rank)
    def commit(self, slots: torch.Tensor, counts: torch.Tensor) -> None:
        """slots int32 [E], counts int64 [E] (inputs kept; < 0: none pending) of the slots' last verify forward."""
        e = slots.shape[0]
        if not e:
            return
        hs = self.hash_state
        _mu_commit_history_accepted[(e,)](hs.history, self.history, self.cand_n, slots, counts, hs.err, S=self.S,
                                          J=self.J)
        for layer, state in self.c2.items():
            _mu_commit_c2_accepted[(e,)](state.partial, state.committed, self.partials[layer], self.cand_pos[layer],
                                         self.cand_n, slots, counts, state.err, S=self.S, J=self.J, D=512, BLOCK=512)
        _ring_restore[(e, self.rings.shape[0], MAX_ROWS)](
            self.rings, self.backup, self.first, self.cand_n, slots, counts, self.rings.stride(0),
            self.backup.stride(0), S=self.S, RING=self.ring_rows, K=MAX_ROWS)
