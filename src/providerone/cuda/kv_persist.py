"""The host prefix tier written to disk at a graceful shutdown and restored at the next startup (``--kv-persist-dir``,
off by default): shared by the lanes whose tiers are the Gemma 4 SM70 ``HostTier`` (DeepSeek-V4.1 SM70 and Gemma 4
SM70 on eight V100s) and by Flash Next SM70's ``HostPrefixTier`` (TP8 unique histories, every rank holding the
replicated table: ``Persist(replicated=True)``). This module moves bytes and tables; a lane supplies what they mean:
its identity (everything that fixes the meaning of the payload bytes), its rank tables' encoding and decoding, its log
prefix, and when to persist (an idle decoder at shutdown).

This is user-authorized conversation KV, opt-in and bounded (``--kv-persist-max-bytes`` per rank), not a cache of
prepared weights or graphs (the project keeps no disk caches of prepared data): every byte restored is a byte copy of
what the host tier held, and a restored point resumes exactly as the host-tier point would have.

Layout (one image per directory; one directory per deployment)::

    DIR/gen-N/rank-R.bin     the rank's arena blocks of the kept entries, run after run
    DIR/gen-N/rank-R.json    the rank's tables (entry snapshot regions, extent offsets), runs, chunk sizes, and the
                             sha256 of every PIECE of the payload (each run cut into PIECE-byte pieces)
    DIR/gen-N/meta.json      rank 0's host-tier table (principals, points, extents; a replicated lane's every rank
                             reads it); token id lists are [offset, length] references into ids.bin (an entry's
                             points that prefix its longest share it)
    DIR/gen-N/ids.bin        those token ids, little-endian int32
    DIR/gen-N/MANIFEST       identity, generation, sha256 of every other file (written last)
    DIR/.lock                held (POSIX record lock) by the serving process's rank 0 for its lifetime: a second
                             server pointed at DIR fails at startup instead of deleting the first one's image

Publication: rank 0 creates ``gen-N.tmp`` (no copy-on-write where the filesystem has it: ``_nocow``) and writes
``meta.json`` and ``ids.bin`` on one thread while every rank writes and fsyncs its files; when every rank succeeded
rank 0 writes ``MANIFEST``, fsyncs, renames the directory to ``gen-N`` and fsyncs ``DIR``; older generations are then
deleted. A ``.tmp`` directory (a torn write) is never read and is removed at the next startup. Restore validates the
manifest's identity (the lane's, plus this module's format version and the world size: DeepSeek-V4.1 names its
checkpoint, KV format, TP/ETP, page and snapshot geometry, C2 set, Engram, DSpark, not the expert placement) and
every checksum, on every rank, before the restored table is adopted; any mismatch or failure on any rank discards the
image on every rank. A format-1 image (DeepSeek-V4.1 only: one sha256 over the payload, token ids inline in
meta.json) is read and verified as written.

Throughput (8 ranks restore and persist ~13 GiB each at once; sha256 runs ~0.4 GB/s per core here): every rank
hashes and moves its pieces on WORKERS threads (hashlib, numpy copies and file syscalls release the GIL); the restore
pins the next arena chunk on the calling thread while those threads read and verify the pieces of the chunks already
pinned (a fixed slab, ``HostArena.of``, is pinned already: nothing to pin), and rank 0 decodes its table there once
every piece is submitted. Payload IO is direct (``O_DIRECT``) where
the filesystem supports it, through page-aligned bounce buffers (no alignment needed from the arena, and no direct IO
into pinned memory): the image neither fills the page cache nor makes it reclaim (a buffered restore reclaimed ~34M
pages under memory pressure; a buffered shutdown write can evict cached model files), and on a no-copy-on-write
btrfs file the write is direct too (btrfs routes a checksummed file's direct write through the page cache). Without
direct IO each piece's pages are dropped once read or durable.

A restored image stays on disk until a newer generation is published (``publish`` removes the older ones), so a
startup that fails after the restore, a process that dies while serving, and a shutdown persist killed mid-write (a
torn ``.tmp``, never read) all leave it for the next startup. Restoring that older image is safe, because every
entry is content-addressed by its exact token ids under an identical identity (checkpoint, KV format, layout), so
its KV is what a fresh prefill of those tokens would produce, independent of anything served since (under any expert
placement: only the expert reduction order differs, numerically equivalent, not bit-identical); it only lacks newer
entries. Disk: while a shutdown persist writes, the directory holds the restored image and the new one.

A rejected image is deleted, whichever lane wrote it: use one directory per deployment. The lock file sits outside
every ``gen-*`` directory, so images written before it existed restore unchanged.

One-copy images (``Persist(shared=True)``, DeepSeek-V4.1 ``--prefix-host-shared``: every rank maps one copy of the
tier, ``host_arena.HostArena(shared=...)``): rank 0 alone writes and reads the payload (``rank-0.bin``; ``max_bytes``
bounds that one payload), every other rank writes only its tables (``bytes`` 0, no digests, no ``rank-R.bin``). The
identity then carries ``host_shared``, so a one-copy image is never read as a per-rank one nor the reverse (either is
rejected, and deleted, at a startup in the other mode; ``tools/ds41_kv_image_to_shared.py`` converts a per-rank
image explicitly). At the restore every rank maps the image's chunks alike (collectives; the restore's first vote
also agrees the chunk list), and rank 0 reads the payload into them.

Security: ``DIR`` is created 0700 and must be owned by this effective user with no group/other permissions (else
startup fails); files are created 0600. Token ids are written to ``meta.json`` and ``ids.bin`` only, never logged.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import mmap
import os
import queue
import shutil
import stat
import struct
import sys
import time
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from providerone.cleanup import raise_failures

if array("i").itemsize != 4:
    raise ImportError("kv_persist stores token ids as C int, which must be 32 bits here")

FORMAT = 2              # 2: PIECE digests and ids.bin (1: one payload digest, inline token ids; still read)
MANIFEST = "MANIFEST"
IDS = "ids.bin"
LOCK = ".lock"
PIECE = 64 << 20        # payload digest and IO unit: whole 2 MiB arena blocks (a different size is a new FORMAT)
WORKERS = 4             # per rank: 8 ranks x 4 threads keep 2 NVMe busy (sha256 ~0.4 GB/s per thread)
_SLICE = 1 << 16        # token ids converted per call (_pack)
_FS_IOC_GETFLAGS, _FS_IOC_SETFLAGS, _FS_NOCOW_FL = 0x80086601, 0x40086602, 0x00800000   # linux/fs.h


def open_root(path) -> Path:
    """Create (0700) or check ``path``: a directory owned by this effective user, no group or other permissions."""
    root = Path(path)
    try:
        root.mkdir(mode=0o700, parents=True)
    except FileExistsError:
        pass
    info = os.lstat(root)
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"--kv-persist-dir {root} is not a directory")
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError(f"--kv-persist-dir {root} must be owned by uid {os.geteuid()} with mode 0700 "
                         f"(found uid {info.st_uid}, mode {stat.S_IMODE(info.st_mode):04o})")
    return root


def files_stamp(files, config) -> str:
    """A checkpoint's identity from its ordered file identities ``files`` ((resolved path, device, inode, size,
    mtime_ns, ctime_ns) each) and parsed configuration: sha256 of both as canonical JSON. Names the checkpoint without
    reading its payload again (also DeepSeek-V4.1's expert placement identity); a re-copied file is another
    checkpoint, so its images are discarded, never misread."""
    payload = json.dumps([files, config], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def checkpoint_stamp(paths, config) -> str:
    """``files_stamp`` of the files at ``paths`` (stat'ed now)."""
    files = []
    for path in paths:
        path = Path(path).resolve(strict=True)
        info = path.stat()
        files.append((str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return files_stamp(files, config)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_bytes(path: Path, data) -> str:
    """``data`` (bytes-like) into a new 0600 file, fsynced; returns its sha256."""
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, value) -> str:
    return _write_bytes(path, json.dumps(value, separators=(",", ":"), allow_nan=False).encode())


def _read_bytes(path: Path, digest: str | None = None, limit: int = 1 << 34) -> bytes:
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW)) as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path.name} is too large")
    if digest is not None and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path.name} checksum mismatch")
    return data


def _read_json(path: Path, digest: str | None = None, limit: int = 1 << 34):
    return json.loads(_read_bytes(path, digest, limit))


def _pack(meta):
    """``meta`` with every token id list replaced by its [offset, length] in one little-endian int32 array (returned
    with it, as bytes). An entry's points that are prefixes of its longest point share that point's ids. Converted in
    slices of _SLICE ids, so no call holds the GIL long (the ranks' IO threads keep running beside it). Writing 1.1
    GB of inline JSON token lists took ~20 s (json.dumps) and reading it ~29 s (sha256 + json.loads) on rank 0,
    while every rank waited."""
    out, total = array("i"), 0

    def put(ids):
        nonlocal total
        try:
            for at in range(0, len(ids), _SLICE):
                out.extend(ids[at:at + _SLICE])
        except OverflowError as error:
            raise ValueError("a host prefix token id does not fit the persisted KV image's int32 ids") from error
        total += len(ids)
        return [total - len(ids), len(ids)]

    extents = [dict(x, ids=put(x["ids"])) for x in meta["extents"]]
    entries = []
    for entry in meta["entries"]:
        longest = max((ids for ids, _m in entry["points"]), key=len, default=None)
        base = None if longest is None else put(longest)[0]
        entries.append(dict(entry, points=[
            [[base, len(ids)] if ids is longest or longest[:len(ids)] == ids else put(ids), m]
            for ids, m in entry["points"]]))
    if sys.byteorder != "little":
        out.byteswap()
    return dict(meta, extents=extents, entries=entries), out.tobytes()


def _unpack(meta, data: bytes):
    """``_pack``'s inverse over the bytes of ``ids.bin``: every [offset, length] reference becomes its own compact
    sequence (``prefix_index.compact``: ``array('i')``, which the garbage collector never walks), a slice of the one
    read at its offset. Each is a copy of contiguous int32 (none holds the GIL long)."""
    if len(data) % 4:
        raise ValueError(f"{IDS} is not whole int32 ids")
    ids = np.frombuffer(data, dtype="<i4")
    refs = [x["ids"] for x in meta["extents"]] + [ref for e in meta["entries"] for ref, _m in e["points"]]
    longest: dict = {}
    for ref in refs:
        at, n = ref
        if not (type(at) is int and type(n) is int and 0 <= at and 0 <= n and at + n <= len(ids)):
            raise ValueError(f"a persisted KV token id reference lies outside {IDS}")
        longest[at] = max(n, longest.get(at, 0))
    lists = {at: array("i", ids[at:at + n].astype(np.int32).tobytes()) for at, n in longest.items()}   # native order

    def get(ref):
        return lists[ref[0]][:ref[1]]

    return dict(meta, extents=[dict(x, ids=get(x["ids"])) for x in meta["extents"]],
                entries=[dict(e, points=[[get(ref), m] for ref, m in e["points"]]) for e in meta["entries"]])


def _pieces(runs, block: int):
    """(file offset, arena offset, bytes) of the payload's pieces: each run [first block, blocks] cut into PIECE-byte
    pieces (its last one shorter), the runs back to back in the file."""
    at = 0
    for first, blocks in runs:
        lo, hi = first * block, (first + blocks) * block
        while lo < hi:
            n = min(PIECE, hi - lo)
            yield at, lo, n
            at, lo = at + n, lo + n


def _pwrite(fd: int, view: memoryview, at: int) -> None:
    while len(view):
        n = os.pwrite(fd, view, at)
        view, at = view[n:], at + n


def _pread(fd: int, view: memoryview, at: int) -> None:
    while len(view):
        n = os.preadv(fd, [view], at)
        if not n:
            raise ValueError("a persisted KV rank payload is truncated")
        view, at = view[n:], at + n


def _direct(fd: int) -> None:
    """O_DIRECT on ``fd`` where the filesystem supports it (EINVAL: it does not; the IO stays buffered and each
    piece's pages leave the page cache once read or durable). Direct IO keeps the payload out of the page cache
    without allocating and reclaiming it, and moves it without the page-cache copy."""
    try:
        fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_DIRECT)
    except OSError as error:
        if error.errno != errno.EINVAL:
            raise


def _nocow(path: Path) -> None:
    """Mark the new directory ``path`` no-copy-on-write where the filesystem has the attribute (btrfs; elsewhere it
    is not supported and nothing changes): the files created in it inherit it, so their direct writes are direct
    (btrfs otherwise writes a checksummed file's direct IO through the page cache) and carry no filesystem checksums
    or compression. The image's own sha256 digests cover every byte, and the payload does not compress (KV)."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        flags = struct.unpack("i", fcntl.ioctl(fd, _FS_IOC_GETFLAGS, struct.pack("i", 0)))[0]
        fcntl.ioctl(fd, _FS_IOC_SETFLAGS, struct.pack("i", flags | _FS_NOCOW_FL))
    except OSError as error:
        if error.errno not in (errno.ENOTTY, errno.EOPNOTSUPP, errno.EINVAL):
            raise
    finally:
        os.close(fd)


def _transfer(work, count: int, feed=None):
    """``work(i, bounce)`` for i < count on WORKERS threads, each holding one page-aligned PIECE-byte ``bounce``
    buffer for its call (direct IO needs no alignment from the arena, nor support from pinned memory); returns the
    results in order. ``feed(submit)``, when given, submits the indices itself (the restore pins between them);
    otherwise every index is submitted at once. A failure cancels what has not started and is raised once every
    started call returned: no thread still touches the caller's buffers or descriptor."""
    free = queue.SimpleQueue()
    for _ in range(min(WORKERS, count)):
        free.put(mmap.mmap(-1, PIECE))

    def one(i):
        bounce = free.get()
        try:
            return work(i, bounce)
        finally:
            free.put(bounce)

    futures = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        def submit(i):
            futures[i] = pool.submit(one, i)

        try:
            if feed is None:
                for i in range(count):
                    submit(i)
            else:
                feed(submit)
            return [futures[i].result() for i in range(count)]
        finally:
            for future in futures.values():
                future.cancel()


def _generations(root: Path) -> list[int]:
    out = []
    for child in root.iterdir():
        name = child.name
        if name.startswith("gen-") and name[4:].isdigit() and child.is_dir() and not child.is_symlink():
            out.append(int(name[4:]))
    return sorted(out)


def _lock(root: Path) -> int:
    """An exclusive POSIX record lock on ``root``/LOCK (created 0600), held on the returned descriptor until the process
    ends (it is never closed: closing any descriptor of the file would release the process's lock). A record lock
    belongs to the process, so it excludes another server (another process, or a container on this host), not a
    second ``Persist`` in this one."""
    fd = os.open(root / LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        os.close(fd)
        if error.errno in (errno.EACCES, errno.EAGAIN):
            raise ValueError(f"--kv-persist-dir {root} is in use by another server (it holds {LOCK})") from error
        raise
    return fd


class Persist:
    """One rank's view of the image directory (every rank holds the same ``identity``). ``lane`` prefixes the log
    lines; ``comparable`` (the lane's, or None: the identity as stored) maps a stored identity to the form compared
    with the current one (a lane's migration of images written by an earlier build); ``replicated``: every rank reads
    the host-tier table (``meta.json``, ``ids.bin``), for a lane whose ranks each hold that table (Flash Next SM70),
    not rank 0 alone; ``shared``: a one-copy image (the module docstring), whose identity carries ``host_shared``.
    Rank 0 holds the directory's lock from here on."""

    def __init__(self, root, identity: dict, rank: int, world: int, max_bytes: int, *, lane: str,
                 comparable=None, replicated: bool = False, shared: bool = False) -> None:
        self.root = open_root(root)
        self.rank, self.world, self.max_bytes, self.replicated = rank, world, max_bytes, replicated
        self.shared = shared
        self.lane, self._comparable = lane, comparable or (lambda stored: stored)
        self.identity = json.loads(json.dumps(dict(identity, format=FORMAT, world=self.world,
                                                   **({"host_shared": True} if shared else {}))))
        self._table = None                  # rank 0, from begin to publish/abandon: (thread, future) writing meta
        self._lock = _lock(self.root) if rank == 0 else None

    # ---- shutdown (rank 0 drives; every rank writes its part)
    def begin(self, meta: dict) -> int:
        """Rank 0: a fresh ``gen-N.tmp`` directory (N past every published generation); returns N. ``meta`` (the
        host-tier table, not modified until ``publish`` or ``abandon``) is packed and written into it by one thread
        while the ranks write their payloads."""
        gens = _generations(self.root)
        gen = (gens[-1] + 1) if gens else 1
        tmp = self.root / f"gen-{gen}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(mode=0o700)
        _nocow(tmp)

        def write_table():
            packed, ids = _pack(meta)
            return {"meta.json": _write_json(tmp / "meta.json", packed), IDS: _write_bytes(tmp / IDS, ids)}

        pool = ThreadPoolExecutor(1)
        self._table = pool, pool.submit(write_table)
        return gen

    def _table_sums(self) -> dict:
        """Wait for ``begin``'s table write; its checksums (or its failure, raised)."""
        pool, future = self._table
        self._table = None
        pool.shutdown()
        return future.result()

    @property
    def payload(self) -> bool:
        """Whether this rank writes and reads a payload (a one-copy image: rank 0 alone)."""
        return not self.shared or self.rank == 0

    def write_rank(self, gen: int, arena, runs, layout: dict, extents: dict) -> None:
        """This rank's blocks ``runs`` ([[first block, blocks]]) of ``arena`` and its tables, fsynced. WORKERS threads
        hash and write the pieces (``_pieces``); a rank without a payload (``payload``) writes its tables only."""
        from providerone.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES

        tmp = self.root / f"gen-{gen}.tmp"
        pieces = list(_pieces(runs, BLOCK_BYTES)) if self.payload else []
        views = [arena[lo:lo + n].numpy() for _at, lo, n in pieces]

        def put(i, bounce):
            at, _lo, n = pieces[i]
            digest = hashlib.sha256(views[i]).hexdigest()
            np.copyto(np.frombuffer(bounce, np.uint8, n), views[i])
            _pwrite(fd, memoryview(bounce)[:n], at)
            return digest

        digests = []
        if self.payload:
            fd = os.open(tmp / f"rank-{self.rank}.bin", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            try:
                _direct(fd)
                digests = _transfer(put, len(pieces))
                os.fsync(fd)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)     # buffered (no O_DIRECT): durable, so dropped
            finally:
                os.close(fd)
        chunks = [t.numel() for _, t in arena.chunks]
        last = max(((first + blocks) * BLOCK_BYTES for first, blocks in runs), default=0)
        while chunks and sum(chunks[:-1]) >= last:
            chunks.pop()                                   # trailing chunks no kept run uses
        _write_json(tmp / f"rank-{self.rank}.json", {
            "identity": self.identity, "gen": gen, "rank": self.rank, "chunks": chunks, "runs": runs,
            "bytes": sum(n for _at, _lo, n in pieces), "sha256": digests,
            "layout": {str(k): v for k, v in layout.items()},
            "extents": {str(k): [first, offsets] for k, (first, offsets) in extents.items()}})

    def publish(self, gen: int) -> None:
        """Rank 0, after every rank wrote: the table (``begin``), manifest, atomic rename, older generations
        removed."""
        tmp = self.root / f"gen-{gen}.tmp"
        sums = self._table_sums()
        for rank in range(self.world):             # each rank file carries its payload's sha256
            name = f"rank-{rank}.json"
            with open(tmp / name, "rb") as stream:
                sums[name] = hashlib.sha256(stream.read()).hexdigest()
        _write_json(tmp / MANIFEST, {"identity": self.identity, "gen": gen, "files": sums})
        _fsync_dir(tmp)
        os.rename(tmp, self.root / f"gen-{gen}")
        _fsync_dir(self.root)
        for old in _generations(self.root):
            if old < gen:
                shutil.rmtree(self.root / f"gen-{old}", ignore_errors=True)

    def abandon(self, gen: int) -> None:
        if self._table is not None:                 # its thread writes into the directory: let it finish first
            try:
                self._table_sums()
            except (OSError, ValueError) as error:  # the image is abandoned anyway; the caller reports why
                print(f"[providerone] {self.lane}writing the KV image table failed too: "
                      f"{type(error).__name__}: {error}", flush=True)
        shutil.rmtree(self.root / f"gen-{gen}.tmp", ignore_errors=True)

    # ---- startup (every rank)
    def sweep(self) -> None:
        """Rank 0: remove torn ``.tmp`` directories."""
        for child in self.root.iterdir():
            if child.name.startswith("gen-") and child.name.endswith(".tmp"):
                shutil.rmtree(child, ignore_errors=True)

    def find(self):
        """(gen, this rank's validated tables, rank 0 (every rank when ``replicated``): a call returning the meta) of
        the newest published image, or None when there is none; raises ValueError on an image that does not match or
        is corrupt (checksums of the table files). The meta's token ids are decoded later (``restore``: beside the
        payload reads)."""
        gens = _generations(self.root)
        if not gens:
            return None
        gen = gens[-1]
        where = self.root / f"gen-{gen}"
        manifest = _read_json(where / MANIFEST, limit=1 << 20)
        stored = self._comparable(manifest.get("identity"))
        if stored != self.identity or manifest.get("gen") != gen:
            if (isinstance(stored, dict) and bool(stored.get("host_shared")) != self.shared
                    and {k: v for k, v in stored.items() if k != "host_shared"}
                    == {k: v for k, v in self.identity.items() if k != "host_shared"}):
                raise ValueError("the persisted KV image was written with --prefix-host-shared" if stored.get(
                    "host_shared") else "the persisted KV image was written without --prefix-host-shared (convert "
                    "it with tools/ds41_kv_image_to_shared.py before the first startup with it)")
            raise ValueError("the persisted KV image was written by a different model, KV format or layout")
        files = manifest["files"]
        tables = _read_json(where / f"rank-{self.rank}.json", files[f"rank-{self.rank}.json"])
        if (tables.get("identity") != manifest["identity"] or tables.get("rank") != self.rank
                or tables.get("gen") != gen):
            raise ValueError("a persisted KV rank file does not belong to this image")
        meta = None
        if self.rank == 0 or self.replicated:
            table = _read_json(where / "meta.json", files["meta.json"])
            if manifest["identity"]["format"] == 1:             # token ids inline
                meta = lambda: table
            else:
                ids = _read_bytes(where / IDS, files[IDS])
                meta = lambda: _unpack(table, ids)
        return gen, tables, meta

    def read_rank(self, gen: int, arena, tables, beside=None):
        """Read this rank's blocks into ``arena``, checksums verified: an empty arena first pins the image's chunks
        (``tables['chunks']``; this thread pins chunk i + 1 while WORKERS threads read and hash the pieces of the
        chunks already pinned, in the image's order, every rank alike); a pinned one (a fixed slab) takes the blocks
        where its own chunks hold them. ``beside()``, when given, runs on this thread once every piece is submitted
        (while the last ones read). A rank without a payload (``payload``: a one-copy image's other ranks) maps the
        chunks alike and reads nothing. Returns (seconds spent pinning, ``beside()``'s result or None)."""
        from providerone.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES

        fixed = bool(arena.chunks)
        # A one-copy tier maps each chunk in collective steps (``HostArena(shared=...)``): every rank takes every
        # chunk's step whatever it refused (its own image part, or a chunk), so no rank is left waiting in one; the
        # restore's last vote then discards the image on every rank.
        collective = self.shared and not fixed
        single = tables["identity"]["format"] == 1          # format 1: one payload digest
        chunks = [t.numel() for _, t in arena.chunks] if fixed else tables["chunks"]
        pieces, by_chunk, want, fd, refused = [], [[] for _ in chunks], None, -1, None
        try:
            if not self.payload and (tables["bytes"] != 0 or tables["sha256"] != []):
                raise ValueError("a one-copy KV image's rank file other than rank 0's holds a payload")
            pieces = list(_pieces(tables["runs"], BLOCK_BYTES)) if self.payload else []
            ends = [sum(chunks[:j + 1]) for j in range(len(chunks))]
            for i, (_at, lo, n) in enumerate(pieces):   # the pieces inside each chunk (a view never spans two)
                j = next((j for j, end in enumerate(ends) if lo < end), None)
                if j is None or lo + n > ends[j]:
                    raise ValueError("a persisted KV run lies outside the image's arena chunks")
                by_chunk[j].append(i)
            want = tables["sha256"]
            if single != isinstance(want, str) or not single and len(want) != len(pieces):
                raise ValueError("a persisted KV rank file's checksums do not match its runs")
            if self.payload:
                fd = os.open(self.root / f"gen-{gen}" / f"rank-{self.rank}.bin", os.O_RDONLY | os.O_NOFOLLOW)
                if os.fstat(fd).st_size != tables["bytes"] or sum(n for _at, _lo, n in pieces) != tables["bytes"]:
                    raise ValueError("a persisted KV rank payload has the wrong size")
                _direct(fd)
        except (OSError, ValueError, KeyError, TypeError) as error:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError as cleanup:
                    raise_failures(error, [cleanup])
                fd = -1
            if not collective:
                raise
            refused, pieces, by_chunk = error, [], [[] for _ in chunks]
        views: list = [None] * len(pieces)
        pinning, result = 0.0, None

        def get(i, bounce):
            at, _lo, n = pieces[i]
            _pread(fd, memoryview(bounce)[:n], at)
            np.copyto(views[i], np.frombuffer(bounce, np.uint8, n))
            os.posix_fadvise(fd, at, n, os.POSIX_FADV_DONTNEED)   # buffered (no O_DIRECT): consumed, so dropped
            return None if single else hashlib.sha256(views[i]).hexdigest()

        def feed(submit):
            nonlocal pinning, result
            unmapped = []                           # a one-copy tier's refused chunks (``collective``)
            for j, size in enumerate(chunks):
                if not fixed:
                    started = time.perf_counter()
                    try:
                        arena.grow(size)
                    except Exception as error:
                        if not collective:
                            raise
                        unmapped.append(error)      # the later chunks' steps are still taken, reading nothing
                    pinning += time.perf_counter() - started
                if unmapped:
                    continue
                for i in by_chunk[j]:
                    _at, lo, n = pieces[i]
                    views[i] = arena[lo:lo + n].numpy()
                    submit(i)
            if unmapped:
                raise_failures(refused or unmapped[0], unmapped if refused else unmapped[1:])
            if beside is not None and refused is None:
                result = beside()

        try:
            got = _transfer(get, len(pieces), feed)
        finally:
            if fd >= 0:
                os.close(fd)
        if refused is not None:
            raise refused
        if not self.payload:                        # every chunk mapped as rank 0 maps it (collectives)
            return pinning, result
        if single:                                  # format 1 (read once, then rewritten): the stream as written
            digest = hashlib.sha256()
            for view in views:
                digest.update(view)
            got = digest.hexdigest()
        if got != want:
            raise ValueError("a persisted KV rank payload checksum mismatch")
        return pinning, result

    def discard(self) -> None:
        """Rank 0: remove every generation (restored, or rejected)."""
        for gen in _generations(self.root):
            shutil.rmtree(self.root / f"gen-{gen}", ignore_errors=True)


def _why(failure) -> str:
    return "another rank refused it" if failure is None else f"{type(failure).__name__}: {failure}"


def persist_rank(persist: Persist, arena, gen: int, ids, tables, gather, lane: str) -> bool:
    """Every rank, at rank 0's announcement of generation ``gen``: write this rank's arena image; ``ids``: n runs, the
    runs' (first block, blocks) pairs, then the kept entry and extent ids; ``tables(keep)`` -> this rank's (layout,
    extents) of those ids, JSON-ready. Every rank's outcome is agreed (one ``gather``); returns whether all
    succeeded."""
    import torch

    failure = None
    try:
        n = ids[0]
        runs = [[ids[1 + 2 * i], ids[2 + 2 * i]] for i in range(n)]
        keep = set(ids[1 + 2 * n:])
        if torch.cuda.is_available():
            torch.cuda.synchronize()             # the spills' device-to-host copies are complete
        persist.write_rank(gen, arena, runs, *tables(keep))
    except Exception as error:                   # every failure still reaches the vote (no rank left waiting)
        failure = error
        print(f"[providerone] {lane}writing this rank's KV image failed: {type(error).__name__}: {error}", flush=True)
    return all(ok for ok, in gather([int(failure is None)]))


def _run_end(tables) -> int:
    """The arena bytes a rank file's runs reach."""
    from providerone.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES

    return max(((first + blocks) * BLOCK_BYTES for first, blocks in tables["runs"]), default=0)


def restore(persist: Persist, arena, into, gather, decode):
    """Startup, every rank (with a chunked arena: before any CUDA graph capture, which forbids pinning): the newest
    image into ``arena`` and the rank tables ``into`` = (layout dict, extents dict). ``gather(values)`` is one
    collective -> every rank's values. ``decode(tables, meta)`` -> (layout, extents) decodes this rank's stored tables
    (``meta``: rank 0's host-tier table; None on other ranks unless ``persist.replicated``) and raises ValueError (or
    KeyError/TypeError) on a malformed image, which joins the vote. Returns that host-tier metadata (None on other
    ranks unless replicated, or when nothing was restored). Every rank restores, or none does; a rejected image is
    removed now (a chunked arena's chunks released: ``HostArena.clear``), an adopted one when a newer generation is
    published. A one-copy image (``persist.shared``) is restored only when every rank's tables name the same chunks
    (the first vote compares them): every rank maps each chunk in one collective step."""
    fixed = bool(arena.chunks)              # a pinned fixed slab: the image's runs must fit it
    found, failure = None, None
    if persist.rank == 0:
        persist.sweep()
    try:
        found = persist.find()
        if found is not None and (_run_end(found[1]) if fixed else sum(found[1]["chunks"])) > arena.cap:
            raise ValueError("the persisted KV image exceeds this host prefix tier's capacity")
    except (OSError, ValueError, KeyError, TypeError) as error:
        found, failure = None, error
    gen = -1 if found is None else found[0]
    agree = []
    if persist.shared:                      # the chunk list, as one int: equal on every rank, or no restore
        chunks = json.dumps(found[1]["chunks"] if found is not None else None).encode()
        agree = [int.from_bytes(hashlib.sha256(chunks).digest()[:7], "little")]
    votes = gather([gen, int(failure is None), *agree])
    if gen < 0 or any(v != votes[0] or not v[1] for v in votes):
        if persist.rank == 0 and any(v[:2] != [-1, 1] for v in votes):
            why = ("the ranks' tables name different arena chunks" if failure is None and gen >= 0
                   and all(v[:2] == votes[0][:2] and v[1] for v in votes) else _why(failure))
            print(f"[providerone] {persist.lane}persisted KV image discarded ({why})", flush=True)
            persist.discard()
        return None
    _gen, tables, meta = found
    started = time.perf_counter()
    try:
        pinning, meta = persist.read_rank(gen, arena, tables, meta)   # the table is decoded beside the reads
        layout, extents = decode(tables, meta)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError) as error:   # a refused pin too
        failure = error
    votes = gather([gen, int(failure is None)])
    if not all(v[1] for v in votes):
        if not fixed:
            arena.clear()                   # (a one-copy tier's page locks too)
        if persist.rank == 0:
            print(f"[providerone] {persist.lane}persisted KV image discarded ({_why(failure)})", flush=True)
            persist.discard()
        return None
    into[0].update(layout)
    into[1].update(extents)
    if persist.rank == 0:
        per = ", one copy every rank maps" if persist.shared else "/rank"
        print(f"[providerone] {persist.lane}restored {len(meta['entries'])} persisted host prefix entries "
              f"({tables['bytes'] >> 20} MiB{per}, {arena.pinned >> 20} MiB{per} pinned) in "
              f"{time.perf_counter() - started:.1f} s (pinning {pinning:.1f} s of it)", flush=True)
    return meta
