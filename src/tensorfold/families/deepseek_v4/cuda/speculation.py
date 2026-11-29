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
from .kernels.triton_utils import INTERPRET, jit, tl
from .weights import LocalPipelineStage


MAX_ROWS = 8  # anchor and up to five drafts, with room for the power-of-two verify block
_WORD_BYTES = 4


@jit
def _ring_backup(ring, backup, saved, positions, valid, token_req, qsl, req_slot, S: tl.constexpr,
                 REQUESTS: tl.constexpr, K: tl.constexpr, RING_ROWS: tl.constexpr, ROW_WORDS: tl.constexpr,
                 BLOCK: tl.constexpr, RECORD_POSITIONS: tl.constexpr):
    t = tl.program_id(0)
    r = tl.load(token_req + t).to(tl.int64)
    request = (r >= 0) & (r < REQUESTS)
    start = tl.load(qsl + r, request, 0).to(tl.int64)
    slot = tl.load(req_slot + r, request, -1).to(tl.int64)
    position = tl.load(positions + t).to(tl.int64)
    j = t - start
    owned = request & (slot >= 0) & (slot < S) & (j >= 0) & (j < K)
    live = owned & (position >= 0) & tl.load(valid + t)
    if RECORD_POSITIONS:
        tl.store(saved + slot * K + j, tl.where(live, position, -1), owned)
    col = tl.arange(0, BLOCK)
    copy = live & (col < ROW_WORDS)
    data = tl.load(ring + (slot * RING_ROWS + position % RING_ROWS) * ROW_WORDS + col, copy, 0)
    tl.store(backup + (slot * K + j) * ROW_WORDS + col, data, copy)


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
    this owner is live. Forward calls back up layer zero before other layers.
    """

    def __init__(self, target):
        hs, c2 = target.hash_state, target.c2
        rings = tuple(target.pool.rings)
        if not rings:
            raise ValueError("DSpark requires one window ring per target layer")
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

        super().__init__(hs, c2.values(), slots=hs.slots, max_inputs=MAX_ROWS)
        self._target = target
        self._c2_indices = {layer: index for index, layer in enumerate(c2)}
        # Copy storage words so FP16 values and the H64 scale tail retain their original bits.
        self._rings = tuple(ring.view(torch.int32) for ring in rings)
        self._row_words = self._rings[0].shape[-1]
        self._block = 1 << (self._row_words - 1).bit_length()
        self._addresses = torch.tensor(addresses, dtype=torch.int64, device=dev)
        self._saved = torch.full((self.slots + 1, MAX_ROWS), -1, dtype=torch.int64, device=dev)
        self._backup = torch.empty(len(rings), self.slots + 1, MAX_ROWS, self._row_words,
                                   dtype=torch.int32, device=dev)

    @staticmethod
    def state_bytes(slots: int, layers: int, c2_layers: int, row_bytes: int) -> int:
        """Exact device payload for `slots` real slots plus the scratch slot."""
        candidates = MAX_ROWS + 2
        per_slot = 8 + candidates * (4 * 8 + c2_layers * (2 * 512 * 4 + 8))
        per_slot += MAX_ROWS * (8 + layers * row_bytes)
        return (slots + 1) * per_slot + layers * 8

    @property
    def nbytes(self) -> int:
        return self.state_bytes(self.slots, len(self._rings), len(self._c2_indices), self._row_words * _WORD_BYTES)

    def validate_step(self, target, step) -> None:
        """Check the static metadata before any target state work is enqueued.

        The caller owns the immutable device query offsets and token mapping
        corresponding to qsl_cpu, with distinct live slots (scratch may repeat).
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
                or any(not 1 <= stop - start <= MAX_ROWS for start, stop in zip(offsets, offsets[1:]))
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

    def backup_ring(self, layer: int, step) -> None:
        """Copy the complete stored rows before this layer inserts its verify window."""
        tokens = step.positions.shape[0]
        if tokens:
            _ring_backup[(tokens,)](
                self._rings[layer], self._backup[layer], self._saved, step.positions, step.valid,
                step.token_req, step.qsl, step.req_slot, S=self.slots, REQUESTS=step.num_reqs,
                K=MAX_ROWS, RING_ROWS=RING, ROW_WORDS=self._row_words, BLOCK=self._block,
                RECORD_POSITIONS=layer == 0)

    def commit(self, slots: torch.Tensor, counts: torch.Tensor) -> None:
        """Commit accepted input counts for the slots' pending verify blocks."""
        e = slots.shape[0]
        if not e:
            return
        super().commit(slots, counts, e)
        _ring_restore[(e, len(self._rings), MAX_ROWS)](
            self._addresses, self._backup, self._saved, self.cand_n, slots, counts, S=self.slots,
            K=MAX_ROWS, RING_ROWS=RING, ROW_WORDS=self._row_words, BLOCK=self._block)


class _PipelinePending:
    """A private eager stage's lease of one verify block.

    A serialized caller holds the target and immutable Step metadata through
    local retirement. Live table rows list the slot's owned pages in order
    with -1 padding. A scratch table row contains only -1. On one stream the
    caller begins, backs up each owned layer before it overwrites its window
    rows, then commits an accepted input count per request. Retirement covers
    local CUDA work. A partial or failed forward poisons the owner and requires
    cohort retirement.
    """

    def __init__(self, target, *, owns_input: bool):
        stage = target.w.stage
        device = torch.device(target.device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if (type(stage) is not LocalPipelineStage or stage.owns_input != owns_input or target.w.tp != 4
                or target.rotor_cache is None
                or type(target.slots) is not int or target.slots <= 1
                or not (device.type == "cuda" or INTERPRET and device.type == "cpu")):
            raise ValueError("PP2 speculation requires the matching TP4 RotorQuant stage owner")
        layers = stage.layer_ids
        if [layer.index for layer in target.w.layers] != list(layers) or len(target.pool.rings) != layers.stop:
            raise ValueError("PP2 speculation requires the full stage-local layer ownership")
        self._target, self._device = target, device
        self._layers, self._slots = layers, target.slots - 1
        self._page_size = target.pool.layout.block_size
        self._step = self._counts = self._stream = None
        self._event = torch.cuda.Event() if device.type == "cuda" else None
        self._sizes = ()
        self._next = 0
        self._poisoned = False
        self._complete = False
        # Rotor has a two-word status (error bits, first offending layer).
        self._rotor_status = target.rotor_cache.status
        self._temporal_status = (() if target.hash_state is None else (target.hash_state.err,)) + tuple(
            state.err for state in target.c2.values())

    def _current_stream(self):
        if self._device.type == "cuda":
            if torch.cuda.current_device() != self._device.index:
                raise RuntimeError("PP2 window rollback requires its owning CUDA device to be current")
            return torch.cuda.current_stream(self._device)
        return None

    def _require_live(self):
        if self._poisoned:
            raise RuntimeError("PP2 window rollback is poisoned; retire the cohort")

    def poison(self) -> None:
        """Invalidate this owner after ambiguous submission or a partial forward and retain its buffers."""
        self._poisoned = True

    def _check_status(self, phase):
        try:
            words = torch.cat((self._rotor_status, *self._temporal_status)).tolist()
            if words[0] or any(words[2:]):
                raise RuntimeError(f"PP2 {phase} rejected sticky RotorQuant/Engram/C2 status {words}")
        except BaseException:
            self.poison()
            raise

    def _bind_rows(self, step):
        from .target import Step, normalize_verify_step

        if type(step) is not Step:
            raise ValueError("PP2 window rollback requires a real target Step")
        tokens, requests = step.ids.numel(), step.num_reqs
        offsets = step.qsl_cpu
        if (step.image is not None or step.prefill or step.decode_index is not None
                or step.spec is not None and step.spec is not self
                or not 0 < tokens <= self._target.max_tokens or type(requests) is not int
                or not 0 < requests <= self._slots + 1 or len(offsets) != requests + 1
                or any(type(offset) is not int for offset in offsets)
                or offsets[0] != 0 or offsets[-1] != tokens
                or any(not 1 <= end - start <= MAX_ROWS for start, end in zip(offsets, offsets[1:]))
                or step.single_token_slots and requests != tokens):
            raise ValueError("PP2 window rollback requires a bounded text verify step")
        rows = ((step.ids, torch.int64, tokens), (step.positions, torch.int64, tokens),
                (step.valid, torch.bool, tokens), (step.token_req, torch.int32, tokens),
                (step.qsl, torch.int32, requests + 1))
        slots, table = step.req_slot, step.block_table
        if (any(t.shape != (count,) or t.dtype != dtype or t.device != self._device or not t.is_contiguous()
                for t, dtype, count in rows) or slots.ndim != 1 or slots.numel() < requests
                or slots.dtype != torch.int32 or slots.device != self._device or not slots.is_contiguous()):
            raise ValueError("PP2 window rollback requires contiguous target-device verify metadata")
        max_pages = -(-self._target.context // self._page_size)
        if (table.ndim != 2 or table.shape[0] != requests or not 0 < table.shape[1] <= max_pages
                or table.dtype != torch.int32 or table.device != self._device or not table.is_contiguous()):
            raise ValueError("PP2 window rollback requires a bounded stage-local page table")
        # The stock verify mask handles scratch rows. Still check their actual
        # request bindings and all live page extents before leasing this Step.
        step = normalize_verify_step(step, self._slots)
        metadata = torch.cat((step.qsl, slots[:requests], step.positions, step.token_req, step.valid,
                              table.view(-1))).tolist()
        at = requests + 1
        if metadata[:at] != list(offsets):
            raise ValueError("PP2 window verify offsets do not match the agreed host rows")
        physical = metadata[at:at + requests]
        at += requests
        positions, owners, valid = (metadata[at + i * tokens:at + (i + 1) * tokens] for i in range(3))
        live_slots, sizes = set(), []
        at += 3 * tokens
        width = table.shape[1]
        for request, (start, end, slot) in enumerate(zip(offsets[:-1], offsets[1:], physical, strict=True)):
            if slot == self._slots and not any(valid[start:end]):
                pages = ()
                sizes.append(-1)
            else:
                position, count = positions[start], end - start
                pages = self._target.pool.owned.get(slot, ())
                if (not 0 <= slot < self._slots or slot in live_slots
                        or not all(valid[start:end]) or any(owner != request for owner in owners[start:end])
                        or not 0 <= position < position + count <= self._target.context
                        or position + count > len(pages) * self._page_size
                        or positions[start:end] != list(range(position, position + count))):
                    raise ValueError("PP2 window verify rows require distinct live slots and contiguous owned positions")
                live_slots.add(slot)
                sizes.append(count)
            first = at + request * width
            row = metadata[first:first + width]
            if len(pages) > width or row[:len(pages)] != list(pages) or any(page != -1 for page in row[len(pages):]):
                raise ValueError("PP2 window verify page table does not match its stage-local slot owner")
        return step, tuple(sizes)

    def begin(self, step):
        """Return the normalized Step; use this identity until local retirement."""
        self._require_live()
        if self._step is not None:
            raise RuntimeError("retire the pending PP2 window block before starting another")
        stream = self._current_stream()
        step, sizes = self._bind_rows(step)
        self._stream = stream
        self._step, self._sizes, self._next = step, sizes, 0
        self._complete = False
        try:
            self._start_snapshots(step)
        except BaseException:
            self.poison()
            raise
        return step

    def _require_step(self, step) -> None:
        self._require_live()
        if (self._step is None or step is not self._step or self._counts is not None
                or self._current_stream() != self._stream):
            raise ValueError("PP2 speculative state must match the pending Step and its owning stream")

    def validate_step(self, target, step) -> None:
        if target is not self._target:
            raise ValueError("PP2 speculative state belongs to another stage target")
        self._require_step(step)

    def backup_ring(self, layer: int, step) -> None:
        self._require_step(step)
        local = self._next
        if type(layer) is not int or local >= len(self._layers) or layer != self._layers[local]:
            raise ValueError("PP2 window backups must match the pending Step and local layer order")
        try:
            self._save_window(local, step)
        except BaseException:
            self.poison()
            raise
        self._next += 1

    def validate_commit(self, counts: tuple[int, ...]) -> None:
        """Check this stage's ordered commit counts before the coordinator admits mutation."""
        self._require_live()
        if (self._step is None or self._counts is not None or self._current_stream() != self._stream
                or self._next != len(self._layers)):
            raise RuntimeError("PP2 window commit requires the complete pending block on its owning stream")
        if (type(counts) is not tuple or len(counts) != len(self._sizes)
                or any(type(count) is not int or not (count == -1 if n == -1 else 0 <= count <= n)
                       for count, n in zip(counts, self._sizes, strict=True))):
            raise ValueError("PP2 window commit counts do not match the live and scratch request rows")
        self._check_status("pre-commit")

    def commit(self, counts: tuple[int, ...]) -> None:
        self.validate_commit(counts)
        try:
            self._counts = torch.tensor(counts, dtype=torch.int64, device=self._device)
            self._restore_accepted(self._step.req_slot[:len(counts)], self._counts)
            if self._event is not None:
                self._event.record(self._stream)
        except BaseException:
            self.poison()
            raise

    def commit_complete(self) -> bool:
        """Query local restore completion while retaining the pending block and all buffers."""
        self._require_live()
        if self._counts is None:
            raise RuntimeError("PP2 window retirement requires a submitted commit")
        if self._complete:
            return True
        if self._current_stream() != self._stream:
            raise RuntimeError("PP2 completion must be checked on the owning stream")
        try:
            if self._event is not None and not self._event.query():
                return False
        except BaseException:
            self.poison()
            raise
        self._check_status("post-commit")
        self._complete = True
        return True

    def retire(self) -> bool:
        """Release the local Step and counts after restoration completes; false while work remains."""
        if not self.commit_complete():
            return False
        self._step = self._counts = self._stream = None
        self._sizes = ()
        return True


class PipelineWindowRollback(_PipelinePending):
    """Output-stage window owner, with candidate lengths but no Engram or C2 state."""

    def __init__(self, target):
        super().__init__(target, owns_input=False)
        if target.hash_state is not None or target.c2:
            raise ValueError("PP2 output stage requires window-only rollback")
        layers, device = self._layers, self._device
        rings = tuple(target.pool.rings[layer] for layer in layers)
        if any(ring is not None for ring in target.pool.rings[:layers.start]) or any(
            ring is None or ring.device != device or ring.dtype != torch.uint8 or not ring.is_contiguous()
            or ring.shape != (target.slots, RING, ROTOR_ROW) for ring in rings
        ):
            raise ValueError("PP2 window rollback requires matching contiguous owned H64 rings")
        addresses = tuple(ring.data_ptr() for ring in rings)
        ordered = sorted(addresses)
        if any(addr <= 0 or addr % 16 for addr in addresses) or any(
            left + rings[0].nbytes > right for left, right in zip(ordered, ordered[1:])
        ):
            raise ValueError("PP2 window rings must be aligned and disjoint")
        self._rings = tuple(ring.view(torch.int32) for ring in rings)
        self._addresses = torch.tensor(addresses, dtype=torch.int64, device=device)
        self._lengths = torch.zeros(target.slots, dtype=torch.int64, device=device)
        self._saved = torch.full((target.slots, MAX_ROWS), -1, dtype=torch.int64, device=device)
        self._row_words = ROTOR_ROW // _WORD_BYTES
        self._block = 1 << (self._row_words - 1).bit_length()
        self._backup = torch.empty((len(layers), target.slots, MAX_ROWS, self._row_words),
                                   dtype=torch.int32, device=device)

    @property
    def nbytes(self) -> int:
        """Persistent tensor payload. The transaction adds one int64 count per request."""
        return sum(tensor.nbytes for tensor in (self._addresses, self._lengths, self._saved, self._backup))

    def _start_snapshots(self, step):
        _mu_snapshot_lengths[(step.num_reqs,)](step.qsl, step.req_slot, step.token_req, self._lengths, S=self._slots)

    def _save_window(self, local, step):
        _ring_backup[(step.ids.numel(),)](
            self._rings[local], self._backup[local], self._saved, step.positions, step.valid,
            step.token_req, step.qsl, step.req_slot, S=self._slots, REQUESTS=step.num_reqs,
            K=MAX_ROWS, RING_ROWS=RING, ROW_WORDS=self._row_words, BLOCK=self._block,
            RECORD_POSITIONS=local == 0)

    def _restore_accepted(self, slots, counts):
        _ring_restore[(counts.numel(), len(self._layers), MAX_ROWS)](
            self._addresses, self._backup, self._saved, self._lengths, slots, counts, S=self._slots,
            K=MAX_ROWS, RING_ROWS=RING, ROW_WORDS=self._row_words, BLOCK=self._block)


class PipelineInputSpeculation(_PipelinePending):
    """The input stage's existing Engram, C2 and window arithmetic behind the PP2 lease."""

    def __init__(self, target):
        super().__init__(target, owns_input=True)
        hs = target.hash_state
        c2_layers = frozenset(target.c2)
        expected_c2 = {layer.index for layer in target.w.layers if layer.owns_kv and layer.ratio == 2}
        if (hs is None or hs.history.device != self._device or hs.slots != self._slots
                or hs.max_tokens < target.max_tokens or c2_layers != expected_c2
                or any(ring is None or ring.dtype != torch.uint8 for ring in target.pool.rings)):
            raise ValueError("PP2 input speculation requires its own Engram, C2 and H64 rings")
        # Input owns absolute layer zero and its pool has no holes. The stock
        # owner's ring indexing and position recording already match this stage.
        self._backend = Speculation(target)
        self._c2_layers = c2_layers
        self._c2_ready = set()
        self._hash_ready = False

    @property
    def nbytes(self) -> int:
        return self._backend.nbytes

    def _start_snapshots(self, _step):
        self._hash_ready = False
        self._c2_ready.clear()

    def snapshot_hash(self, step) -> None:
        self._require_step(step)
        if self._hash_ready or self._next:
            raise RuntimeError("PP2 Engram must snapshot once before layer execution")
        try:
            self._backend.snapshot_hash(step)
        except BaseException:
            self.poison()
            raise
        self._hash_ready = True

    def snapshot_c2(self, layer: int, values, scores, step) -> None:
        self._require_step(step)
        if (not self._hash_ready or type(layer) is not int or layer not in self._c2_layers
                or layer in self._c2_ready or self._next >= len(self._layers) or layer != self._layers[self._next]):
            raise RuntimeError("PP2 C2 must snapshot once before its owning layer's window overwrite")
        if any(t.shape != (step.ids.numel(), C_DIM) or t.dtype != torch.float32 or t.device != self._device
               for t in (values, scores)):
            raise ValueError("PP2 C2 snapshots require target-device FP32 values and scores for every row")
        try:
            self._backend.snapshot_c2(layer, values, scores, step)
            self._c2_ready.add(layer)
        except BaseException:
            self.poison()
            raise

    def _save_window(self, local, step):
        layer = self._layers[local]
        if not self._hash_ready or layer in self._c2_layers and layer not in self._c2_ready:
            raise RuntimeError("PP2 input window backup requires its Engram and C2 snapshots")
        self._backend.backup_ring(layer, step)

    def _restore_accepted(self, slots, counts):
        self._backend.commit(slots, counts)
