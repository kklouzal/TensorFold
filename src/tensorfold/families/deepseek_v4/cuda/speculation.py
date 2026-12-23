"""Target-side DeepSeek-V4.1 state for a DSpark verify block.

Keep the anchor and accepted draft inputs by committing their count. Engram and
C2 compute per-count candidates without overwriting the committed state.
The window ring restores the overwritten rows for every rejected input, even
when a verify block wraps. Compressed and index rows beyond the accepted end
remain unreachable by causal selection. The next forward writes those rows
before their first causal read, including ratio-2 rows completed from the
accepted C2 partial.

The engine serializes snapshot, layer backup/write and commit on the same
stream. Each live slot occurs once within a verify or commit batch. The
engine's pending-verify state chooses at most one nonnegative commit per
block, before any consumer or slot reuse. Zero rejects the entire block, and
a negative count skips the slot. The owner and its original ring allocations
outlive all graph replays that use their addresses.
"""

from __future__ import annotations

import torch

from .kernels.kv_pack import C_DIM, ROTOR_ROW
from .kernels.mu_packed import RING
from .kernels.mu_state import MuSpeculation, _mu_c2_candidates, _mu_history_candidates, _mu_snapshot_lengths
from .kernels.triton_utils import jit, tl


MAX_ROWS = 8  # anchor and up to five drafts, with room for the power-of-two verify block
_WORD_BYTES = 4


@jit
def _ring_backup_insert(addresses, backup, saved, values, positions, valid, insert_valid, token_req, qsl, req_slot,
                        TOKENS, S: tl.constexpr, REQUESTS: tl.constexpr, K: tl.constexpr, RING_ROWS: tl.constexpr,
                        ROW_WORDS: tl.constexpr, BLOCK: tl.constexpr):
    """One (verify row, layer) of a forward: back up the stored ring row it overwrites, then insert the row
    ``values[layer, row]`` (``mu_packed._pk_ring_insert``'s rule, as words: the same bytes).

    A row writes only the ring row it backed up: a verify request's rows hold distinct positions (at most
    K consecutive ones, K < RING_ROWS) and distinct live slots, so no other row reads or writes it.
    The barrier orders this row's backup reads before its ring writes across the program's threads."""
    t, layer = tl.program_id(0), tl.program_id(1).to(tl.int64)
    ring = tl.multiple_of(tl.load(addresses + layer).to(tl.pointer_type(tl.int32)), 16)
    r = tl.load(token_req + t).to(tl.int64)
    request = (r >= 0) & (r < REQUESTS)
    start = tl.load(qsl + r, request, 0).to(tl.int64)
    slot = tl.load(req_slot + r, request, -1).to(tl.int64)
    position = tl.load(positions + t).to(tl.int64)
    j = t - start
    owned = request & (slot >= 0) & (slot < S) & (j >= 0) & (j < K)
    live = owned & (position >= 0) & tl.load(valid + t)
    if layer == 0:
        tl.store(saved + slot * K + j, tl.where(live, position, -1), owned)
    col = tl.arange(0, BLOCK)
    copy = live & (col < ROW_WORDS)
    data = tl.load(ring + (slot * RING_ROWS + position % RING_ROWS) * ROW_WORDS + col, copy, 0)
    tl.store(backup + ((layer * (S + 1) + slot) * K + j) * ROW_WORDS + col, data, copy)
    tl.debug_barrier()
    rr = tl.where(r >= 0, r, 0)
    inserted = (tl.load(insert_valid + t) != 0) & (r >= 0)
    s1 = tl.load(qsl + rr + 1, inserted, 0).to(tl.int64)
    last = tl.load(positions + s1 - 1, inserted, 0).to(tl.int64)
    target = tl.load(req_slot + rr, inserted, S).to(tl.int64)
    ok = inserted & (position >= 0) & (target >= 0) & (target < S) & (position > last - RING_ROWS)
    write = ok & (col < ROW_WORDS)
    row = tl.load(values + (layer * TOKENS + t) * ROW_WORDS + col, write, 0)
    tl.store(ring + (target * RING_ROWS + position % RING_ROWS) * ROW_WORDS + col, row, write)


@jit
def _ring_restore(addresses, backup, saved, lengths, slots, counts, S: tl.constexpr,
                  K: tl.constexpr, RING_ROWS: tl.constexpr, ROW_WORDS: tl.constexpr, BLOCK: tl.constexpr):
    request, layer, j = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(slots + request).to(tl.int64)
    count = tl.load(counts + request).to(tl.int64)
    live = (slot >= 0) & (slot < S) & (count >= 0)
    n = tl.load(lengths + slot, live, 0)
    rejected = live & (j >= count) & (j < n) & (n <= K)
    position = tl.load(saved + slot * K + j, rejected, -1)
    if position >= 0:
        ring = tl.multiple_of(tl.load(addresses + layer).to(tl.pointer_type(tl.int32)), 16)
        col = tl.arange(0, BLOCK)
        row = (layer * (S + 1) + slot) * K + j
        data = tl.load(backup + row * ROW_WORDS + col, col < ROW_WORDS, 0)
        tl.store(ring + (slot * RING_ROWS + position % RING_ROWS) * ROW_WORDS + col, data, col < ROW_WORDS)


class Speculation(MuSpeculation):
    """Per-slot verify candidates and backups of the target's separately owned window rings.

    Each ring is a zero-copy view of its original storage. Its address is
    recorded once after the backing tensors are allocated. The pool may clear
    and write those tensors in place, and may not replace or resize them while
    this owner is live. A verify forward keeps its layers' window rows (``windows``) and stores them once, after its
    last layer (``backup_insert_rings``): a layer's attention reads its own ring only, before that.
    ``max_rows``: the most rows a verify request holds (past MAX_ROWS only where copied drafts follow the head's); it sizes every
    slot's candidates and backups and the commit's launches.
    """

    def __init__(self, target, max_rows: int = MAX_ROWS):
        hs, c2 = target.hash_state, target.c2
        rings = tuple(target.pool.rings)
        if not rings:
            raise ValueError("DSpark requires one window ring per target layer")
        if not MAX_ROWS <= max_rows < RING:
            raise ValueError("DSpark verify requests must hold a block and stay below the window ring")
        first = rings[0]
        dev = hs.history.device
        width = ROTOR_ROW if first.dtype == torch.uint8 else C_DIM
        if (dev.type != "cuda" or first.dtype not in (torch.float16, torch.uint8)
                or any(ring.device != dev or ring.dtype != first.dtype or not ring.is_contiguous()
                       or ring.shape != (hs.slots + 1, RING, width) for ring in rings)):
            raise ValueError("DSpark requires matching contiguous FP16 or H64 window rings on the target device")
        addresses = tuple(ring.data_ptr() for ring in rings)
        ordered = sorted(addresses)
        if any(addr <= 0 or addr % 16 for addr in addresses) or any(
            left + first.nbytes > right for left, right in zip(ordered, ordered[1:])
        ):
            raise ValueError("DSpark window rings must be aligned and disjoint")

        super().__init__(hs, c2.values(), slots=hs.slots, max_inputs=max_rows)
        self._target, self.max_rows = target, max_rows
        self._c2_indices = {layer: index for index, layer in enumerate(c2)}
        # Copy storage words so FP16 values and the H64 scale tail retain their original bits.
        self._rings = tuple(ring.view(torch.int32) for ring in rings)
        self._row_words = self._rings[0].shape[-1]
        self._block = 1 << (self._row_words - 1).bit_length()
        self._addresses = torch.tensor(addresses, dtype=torch.int64, device=dev)
        self._saved = torch.full((self.slots + 1, max_rows), -1, dtype=torch.int64, device=dev)
        self._backup = torch.empty(len(rings), self.slots + 1, max_rows, self._row_words,
                                   dtype=torch.int32, device=dev)

    @staticmethod
    def state_bytes(slots: int, layers: int, c2_layers: int, row_bytes: int, max_rows: int = MAX_ROWS) -> int:
        """Exact device payload for `slots` real slots plus the scratch slot."""
        candidates = max_rows + 2
        per_slot = 8 + candidates * (4 * 8 + c2_layers * (2 * 512 * 4 + 8))
        per_slot += max_rows * (8 + layers * row_bytes)
        return (slots + 1) * per_slot + layers * 8

    @property
    def nbytes(self) -> int:
        return self.state_bytes(self.slots, len(self._rings), len(self._c2_indices), self._row_words * _WORD_BYTES,
                                self.max_rows)

    def validate_step(self, target, step) -> None:
        """Check the static metadata before any target state work is enqueued.

        The caller owns the device query offsets and token mapping, with
        distinct live slots (scratch may repeat): qsl_cpu's, or rewritten by
        each frame to another split of the same rows that gives every request
        1 to max_rows of them (``dspark_graph._share_rows``).
        It stages valid positions, token IDs and page-table storage on this
        stream and settles the block before another use of a pending slot.
        """
        if target is not self._target:
            raise ValueError("DSpark verify state belongs to another target")
        if step.image is not None or step.prefill or step.decode_index is not None:
            raise ValueError("DSpark verify requires a text decode step")
        tokens, requests = step.ids.numel(), step.num_reqs
        offsets = step.qsl_cpu
        if (not 0 < tokens <= self.hash_state.max_tokens or type(requests) is not int
                or not 0 < requests <= self.slots + 1
                or len(offsets) != requests + 1 or offsets[0] != 0 or offsets[-1] != tokens
                or any(type(offset) is not int for offset in offsets)
                or any(not 1 <= stop - start <= self.max_rows for start, stop in zip(offsets, offsets[1:]))
                or (step.single_token_slots and requests != tokens)):
            raise ValueError("DSpark verify requests do not match the bounded token rows")
        device = self.hash_state.history.device
        rows = ((step.ids, torch.int64, tokens), (step.positions, torch.int64, tokens),
                (step.valid, torch.bool, tokens), (step.token_req, torch.int32, tokens),
                (step.qsl, torch.int32, requests + 1))
        if any(t.shape != (count,) or t.dtype != dtype or t.device != device or not t.is_contiguous()
               for t, dtype, count in rows):
            raise ValueError("DSpark verify requires contiguous target-device row metadata")
        slots, table = step.req_slot, step.block_table
        if (slots.ndim != 1 or slots.numel() < requests or slots.dtype != torch.int32
                or slots.device != device or not slots.is_contiguous() or table.ndim != 2
                or table.shape[0] != requests or table.shape[1] < 1 or table.dtype != torch.int32
                or table.device != device or not table.is_contiguous()):
            raise ValueError("DSpark verify requires slot and page tables for every request row")

    def snapshot_hash(self, step) -> None:
        if not step.num_reqs:
            return
        hs = self.hash_state
        _mu_snapshot_lengths[(step.num_reqs,)](step.qsl, step.req_slot, step.token_req, self.cand_n, S=self.slots)
        _mu_history_candidates[(step.num_reqs, self.J)](
            step.ids, step.positions, step.valid, step.qsl, step.req_slot, step.token_req, hs.token_map, hs.history,
            self.history, S=self.slots, VOCAB=hs.token_map.numel(), J=self.J)

    def snapshot_c2(self, layer: int, values, scores, step) -> None:
        if not step.num_reqs:
            return
        index = self._c2_indices[layer]
        _mu_c2_candidates[(step.num_reqs, self.J)](
            values.contiguous(), scores.contiguous(), step.positions, step.qsl, step.req_slot, step.token_req,
            self.c2_states[index].partial, self.partials[index], self.positions[index],
            S=self.slots, J=self.J, D=C_DIM, BLOCK=C_DIM)

    def kept_c2(self, layer: int) -> tuple:
        """Where the compressor's own launch keeps what ``snapshot_c2`` does (``ds41_compress.CompressRows``)."""
        index = self._c2_indices[layer]
        return self.partials[index], self.positions[index]

    def windows(self, tokens: int) -> torch.Tensor:
        """Uninitialized [layers, tokens, row] rows of the rings' type for one verify forward's windows."""
        ring = self._target.pool.rings[0]
        return torch.empty((len(self._rings), tokens, ring.shape[-1]), dtype=ring.dtype, device=ring.device)

    def backup_insert_rings(self, step, windows, valid) -> None:
        """Copy the complete stored rows that a verify forward's ``windows`` (every layer's) overwrite and record
        their positions, then ``mu_packed.insert_ring`` the rows valid in ``valid``, for all layers in one launch."""
        tokens, ring = step.positions.shape[0], self._target.pool.rings[0]
        if (windows.shape != (len(self._rings), tokens, ring.shape[-1]) or windows.dtype != ring.dtype
                or windows.device != ring.device or not windows.is_contiguous()):
            raise ValueError("DSpark ring insert requires every layer's window rows")
        if valid.shape != (tokens,) or valid.dtype != torch.bool or valid.device != windows.device:
            raise ValueError("DSpark ring insert requires one bool flag per verify row")
        if tokens:
            _ring_backup_insert[(tokens, len(self._rings))](
                self._addresses, self._backup, self._saved, windows.view(torch.int32), step.positions, step.valid,
                valid, step.token_req, step.qsl, step.req_slot, tokens, S=self.slots, REQUESTS=step.num_reqs,
                K=self.max_rows, RING_ROWS=RING, ROW_WORDS=self._row_words, BLOCK=self._block)

    def commit(self, slots: torch.Tensor, counts: torch.Tensor) -> None:
        """Commit accepted input counts for the slots' pending verify blocks."""
        e = slots.shape[0]
        if not e:
            return
        super().commit(slots, counts, e)
        _ring_restore[(e, len(self._rings), self.max_rows)](
            self._addresses, self._backup, self._saved, self.cand_n, slots, counts, S=self.slots,
            K=self.max_rows, RING_ROWS=RING, ROW_WORDS=self._row_words, BLOCK=self._block)
