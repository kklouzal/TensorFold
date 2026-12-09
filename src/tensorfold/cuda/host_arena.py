"""One rank's pinned host prefix memory (the host prefix tier's arena), shared by the lanes whose tiers persist
(``kv_persist``): DeepSeek-V4.1 SM70 pins it in chunks at startup (``HostArena``, ``grow``), Gemma 4 SM70 pins one
fixed slab (``HostArena.of``)."""

from __future__ import annotations

import torch

from tensorfold.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES

CHUNK_BYTES = 256 << 20      # the arena's smallest pinned chunk per rank (a power of two of 2 MiB blocks)


def pin(nbytes: int):
    # A normal tensor even when the startup pin or restore runs inside inference mode: an inference tensor refuses
    # the in-place spill copies made later outside that mode.
    with torch.inference_mode(False):
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)


def capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


class HostArena:
    """One rank's host prefix memory, pinned in chunks up to ``cap`` bytes (the tier's capacity) at startup.

    Byte offsets address one virtual range: chunk i covers [its start, start + size), the chunks back to back from 0,
    each a power of two (the pinned allocator's granularity) of at least ``CHUNK_BYTES`` and the bytes already pinned
    (``next_size``), except that the last chunks take the largest power of two the remaining room holds (``cap`` is
    whole blocks, not necessarily a power of two). Every view (``arena[a:b]``) lies inside one chunk: the tiers never
    place a run across a chunk boundary (DeepSeek-V4.1 ``HostTier._run``). Chunks are added only by ``grow`` on every
    rank alike, at startup (a persisted image's chunks, ``kv_persist.restore``, then the rest, DeepSeek-V4.1
    ``SlotState.hpin``), never during a CUDA graph capture (a pinned allocation is not allowed in a global-mode
    capture), and are kept until the process ends. Serving never pins: growing inline on the scheduler thread (the
    former ``OP_HGROW``) froze all serving for 2.5-44 s on one 1 GiB/rank chunk pinned by 8 V100 ranks at once."""

    def __init__(self, cap: int, *, allocate=None) -> None:
        if cap % BLOCK_BYTES:
            raise ValueError("the host prefix arena capacity must be whole 2 MiB blocks")
        self.cap = cap
        self.chunks: list = []                       # [(start byte, pinned uint8 tensor)]
        self._allocate = pin if allocate is None else allocate

    @classmethod
    def of(cls, tensor):
        """A fully pinned arena over one existing buffer: a fixed slab (Gemma 4 SM70 pins one power-of-two tensor per
        rank at startup) or a test buffer. ``kv_persist`` restores into it without growing it."""
        arena = cls(tensor.numel())
        arena.chunks.append((0, tensor))
        return arena

    @property
    def pinned(self) -> int:
        return sum(t.numel() for _, t in self.chunks)

    def spans(self):
        """(first block, blocks) of every chunk."""
        return [(base // BLOCK_BYTES, t.numel() // BLOCK_BYTES) for base, t in self.chunks]

    def __getitem__(self, key: slice):
        start, stop = key.start, key.stop
        for base, t in self.chunks:
            if base <= start and stop <= base + t.numel():
                return t[start - base:stop - base]
        raise IndexError(f"host prefix range [{start}, {stop}) is not inside one pinned chunk")

    def offset_of(self, tensor) -> int:
        """The arena offset of a view ``__getitem__`` returned."""
        pointer = tensor.data_ptr()
        for base, t in self.chunks:
            if t.data_ptr() <= pointer < t.data_ptr() + t.numel():
                return base + pointer - t.data_ptr()
        raise ValueError("the tensor is not a view of the host prefix arena")

    def next_size(self) -> int:
        """The bytes of the next chunk (0: the arena is at its capacity): at least what is pinned already, so the
        pinned total doubles and the largest chunk stays at least half of it. A run lies inside one chunk; doubling
        keeps every run up to the largest power of two not above half the capacity placeable (half of a power-of-two
        capacity; 4 GiB of 12 GiB: two 4 GiB chunks). Past the doublings the remaining room (whole blocks) takes the
        largest power of two that fits it. The size is a power of two even when what is pinned is not (a restored
        image persisted by a build whose runtime growth pinned a larger chunk for a long run): the pinned allocator
        rounds a request up to one."""
        room = self.cap - self.pinned
        size = max(CHUNK_BYTES, 1 << max(0, self.pinned - 1).bit_length())   # a power of two
        return size if size <= room else 1 << (room.bit_length() - 1) if room > 0 else 0

    def grow(self, nbytes: int) -> None:
        if capturing():
            raise RuntimeError("the host prefix arena cannot pin memory during a CUDA graph capture")
        if nbytes % BLOCK_BYTES or nbytes <= 0 or self.pinned + nbytes > self.cap:
            raise ValueError(f"invalid host prefix arena growth by {nbytes} B")
        self.chunks.append((self.pinned, self._allocate(nbytes)))

    def drop_last(self) -> None:
        self.chunks.pop()

    def lower_cap(self) -> None:
        """A refused pin: the capacity becomes what is pinned (for the rest of the process)."""
        self.cap = self.pinned
