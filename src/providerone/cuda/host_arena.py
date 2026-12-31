"""One rank's pinned host prefix memory (the host prefix tier's arena), shared by the lanes whose tiers persist
(``kv_persist``): DeepSeek-V4.1 SM70 pins it in chunks at startup (``HostArena``, ``grow``), Gemma 4 SM70 pins one
fixed slab (``HostArena.of``). DeepSeek-V4.1's ``--prefix-host-shared`` maps ONE copy of the arena into every rank
(``HostArena(shared=...)``)."""

from __future__ import annotations

import mmap
import os

import torch

from providerone.cleanup import raise_failures
from providerone.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES

CHUNK_BYTES = 256 << 20      # the arena's smallest pinned chunk per rank (a power of two of 2 MiB blocks)


def pin(nbytes: int):
    # A normal tensor even when the startup pin or restore runs inside inference mode: an inference tensor refuses
    # the in-place spill copies made later outside that mode.
    with torch.inference_mode(False):
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)


def capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def map_shared(fd: int, nbytes: int):
    """``nbytes`` of the shared memory object ``fd`` as a uint8 tensor mapped read/write into this process
    (MAP_SHARED) and page-locked for its device (``cudaHostRegister``: device copies to and from it are asynchronous,
    as with ``pin``'s). The tensor holds the mapping: it is unmapped when the tensor and every view of it are gone. On
    a failure nothing stays mapped or registered."""
    view = mmap.mmap(fd, nbytes, trackfd=False)      # MAP_SHARED, PROT_READ | PROT_WRITE; keeps no descriptor
    tensor = None
    try:
        with torch.inference_mode(False):            # a normal tensor (``pin``)
            tensor = torch.frombuffer(view, dtype=torch.uint8)
        if torch.cuda.is_available():
            status = int(torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), nbytes, 0))
            if status:
                raise RuntimeError(f"cudaHostRegister refused a {nbytes >> 20} MiB shared host prefix chunk "
                                   f"(CUDA error {status})")
    except BaseException as primary:
        tensor = None                                # its buffer export ends here: the mapping can close
        try:
            view.close()
        except BaseException as cleanup:  # noqa: BLE001 - reported with the primary failure, which is raised
            raise_failures(primary, [cleanup])
        raise
    return tensor


def unmap_shared(tensor) -> None:
    """``map_shared``'s page lock released (the mapping itself goes with the tensor's last reference); a refused
    unregistration is raised."""
    if torch.cuda.is_available():
        status = int(torch.cuda.cudart().cudaHostUnregister(tensor.data_ptr()))
        if status:
            raise RuntimeError(f"cudaHostUnregister refused a {tensor.numel() >> 20} MiB shared host prefix chunk "
                               f"(CUDA error {status})")


class HostArena:
    """One rank's host prefix memory, pinned in chunks up to ``cap`` bytes (the tier's capacity) at startup.

    Byte offsets address one virtual range: chunk i covers [its start, start + size), the chunks back to back from 0,
    each a power of two (the pinned allocator's granularity) of at least ``CHUNK_BYTES`` and the bytes already pinned
    (``next_size``), except that the last chunks take the largest power of two the remaining room holds (``cap`` is
    whole blocks, not necessarily a power of two). Every view (``arena[a:b]``) lies inside one chunk: the tiers never
    place a run across a chunk boundary (DeepSeek-V4.1 ``HostTier._run``). Chunks are added only by ``grow`` on every
    rank alike, at startup (a persisted image's chunks, ``kv_persist.restore``, then the rest, DeepSeek-V4.1
    ``SlotState.hpin``), never during a CUDA graph capture (a pinned allocation is not allowed in a global-mode
    capture), and are kept until the process ends or a vote releases them (``drop_last``, ``clear``). Serving never
    pins: growing inline on the scheduler thread (the former ``OP_HGROW``) froze all serving for 2.5-44 s on one
    1 GiB/rank chunk pinned by 8 V100 ranks at once.

    ``shared`` = (rank, gather) makes it the one-copy tier (DeepSeek-V4.1 ``--prefix-host-shared``): ``grow`` is then
    a collective step every rank takes alike, in which rank 0 creates the chunk as an anonymous shared memory object
    (memfd: no name to leak or collide; its pages allocated up front, so no later touch faults) and every rank maps
    the same pages (the other ranks through rank 0's /proc/<pid>/fd entry: one process tree, one user) and page-locks
    its mapping (``map_shared``). ``gather(values)`` is one collective -> every rank's values. A chunk's descriptors
    are closed within its ``grow`` (the mappings keep the pages), so the arena holds no descriptor: the chunk's
    memory is the host's again once every rank released it (``drop_last``, ``clear``) and its views are gone."""

    def __init__(self, cap: int, *, allocate=None, shared=None) -> None:
        if cap % BLOCK_BYTES:
            raise ValueError("the host prefix arena capacity must be whole 2 MiB blocks")
        self.cap = cap
        self.chunks: list = []                       # [(start byte, pinned uint8 tensor)]
        self._allocate = pin if allocate is None else allocate
        self.shared = shared                         # None, or (rank, gather): the one-copy tier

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
        if self.shared is not None:
            self.chunks.append((self.pinned, self._map_chunk(nbytes)))
            return
        self.chunks.append((self.pinned, self._allocate(nbytes)))

    def _map_chunk(self, nbytes: int):
        """The one-copy tier's next chunk (the class docstring): two collectives every rank enters whatever failed
        here before them (no rank is left waiting): rank 0's process id and chunk descriptor (-1: it could not create
        one), then every rank's mapping outcome. Returns the mapped tensor, or raises on every rank when any rank
        failed: this rank's failure (a RuntimeError: a refused creation, mapping or page lock) or a RuntimeError
        naming another rank's. Rank 0 closes its descriptor only after the second collective (every rank has opened
        it by then); a failure to close it is raised on rank 0 alone, its chunk released, so the callers' votes
        (``SlotState.hgrow``, ``kv_persist.restore``) release the other ranks' chunks."""
        rank, gather = self.shared
        fd, failure, tensor, closing = -1, None, None, []
        if rank == 0:
            try:
                fd = os.memfd_create("providerone-host-prefix", os.MFD_CLOEXEC)
                os.ftruncate(fd, nbytes)
                os.posix_fallocate(fd, 0, nbytes)    # the pages exist now: no SIGBUS on a later touch
            except OSError as error:
                failure = RuntimeError(f"creating a {nbytes >> 20} MiB shared host prefix chunk failed: {error}")
                failure.__cause__ = error
                if fd >= 0:
                    try:
                        os.close(fd)                 # announced as -1 below: no rank opens it
                    except OSError as cleanup:
                        closing.append(cleanup)
                    fd = -1
        pid, owner = gather([os.getpid(), fd])[0]
        if failure is None:
            opened = -1
            try:
                if owner < 0:
                    raise RuntimeError("rank 0 could not create a shared host prefix chunk")
                if rank != 0:
                    opened = os.open(f"/proc/{pid}/fd/{owner}", os.O_RDWR | os.O_CLOEXEC)
                    if os.fstat(opened).st_size != nbytes:
                        raise RuntimeError("a shared host prefix chunk has the wrong size")
                tensor = map_shared(fd if rank == 0 else opened, nbytes)
            except (OSError, RuntimeError, MemoryError, ValueError) as error:
                failure = error if isinstance(error, (RuntimeError, MemoryError)) else RuntimeError(
                    f"mapping a shared host prefix chunk failed: {error}")
                if failure is not error:
                    failure.__cause__ = error
            finally:
                if opened >= 0:
                    try:
                        os.close(opened)             # the mapping keeps the pages
                    except OSError as cleanup:
                        closing.append(cleanup)
        agreed = all(ok for ok, in gather([int(failure is None)]))
        if fd >= 0:
            try:
                os.close(fd)                         # every rank has opened it (or failed): the mappings keep it
            except OSError as cleanup:
                closing.append(cleanup)
        if failure is None and closing:
            failure = closing.pop(0)                 # this rank alone: its chunk is released below
        if failure is None and not agreed:
            failure = RuntimeError("another rank could not map a shared host prefix chunk")
        if failure is not None:
            if tensor is not None:
                try:
                    unmap_shared(tensor)
                except BaseException as cleanup:  # noqa: BLE001 - reported with the failure raised below
                    closing.append(cleanup)
                tensor = None
            raise_failures(failure, closing)
        return tensor

    def drop_last(self) -> None:
        """Release the last chunk (a refused vote). The one-copy tier's page lock is released here; a refused
        unregistration is raised once the chunk is gone from the arena."""
        _base, tensor = self.chunks.pop()
        if self.shared is not None:
            unmap_shared(tensor)

    def clear(self) -> None:
        """Release every chunk (a discarded persisted image, ``kv_persist.restore``): each is released even when an
        earlier one's release failed; the first failure is raised, the others reported with it."""
        failures = []
        while self.chunks:
            try:
                self.drop_last()
            except BaseException as error:  # noqa: BLE001 - every chunk is released; the failures are raised below
                failures.append(error)
        raise_failures(None, failures)

    def lower_cap(self) -> None:
        """A refused pin: the capacity becomes what is pinned (for the rest of the process)."""
        self.cap = self.pinned
