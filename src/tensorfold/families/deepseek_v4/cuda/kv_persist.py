"""DeepSeek-V4.1 SM70: the host prefix tier written to disk at a graceful shutdown and restored at the next startup
(``--kv-persist-dir``, off by default).

This is user-authorized conversation KV, opt-in and bounded (``--kv-persist-max-bytes`` per rank), not a cache of
prepared weights or graphs (the project keeps no disk caches of prepared data): every byte restored is a byte copy of
what the host tier held, and a restored point resumes exactly as the host-tier point would have.

Layout (one image per directory; one directory per deployment)::

    DIR/gen-N/rank-R.bin     the rank's arena blocks of the kept entries, run after run
    DIR/gen-N/rank-R.json    the rank's tables (entry snapshot regions, extent offsets), runs, chunk sizes, sha256
    DIR/gen-N/meta.json      rank 0's host-tier table (token ids, principals, points, extents)
    DIR/gen-N/MANIFEST       identity, generation, sha256 of every other file (written last)

Publication: the ranks write into ``gen-N.tmp`` and fsync; when every rank succeeded rank 0 writes ``meta.json`` and
``MANIFEST``, fsyncs, renames the directory to ``gen-N`` and fsyncs ``DIR``; older generations are then deleted. A
``.tmp`` directory (a torn write) is never read and is removed at the next startup. Restore validates the manifest's
identity (checkpoint, KV format, TP/ETP, page and snapshot geometry, C2 set, Engram, DSpark, format version; not
the expert placement) and every checksum, on every rank; any mismatch or failure on any rank discards the image on
every rank.
A restored image is deleted only once startup has fully succeeded (``retire_restored``, after the scheduler
started), so a startup that fails after the restore keeps the image for the next attempt. If the process dies after
serving started but before the deletion, a later startup restores that same older image: this is safe, because every
entry is content-addressed by its exact token ids under an identical identity (checkpoint, KV format, layout), so
its KV is what a fresh prefill of those tokens would produce, independent of anything served since (under any expert
placement: only the expert reduction order differs, numerically equivalent, not bit-identical); it only lacks newer
entries. The next graceful shutdown publishes a newer generation, which removes older ones.

Security: ``DIR`` is created 0700 and must be owned by this effective user with no group/other permissions (else
startup fails); files are created 0600. Token ids are written to ``meta.json`` only, never logged.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from pathlib import Path

FORMAT = 1
MANIFEST = "MANIFEST"
_READ = 64 << 20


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


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _create(path: Path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb")


def _write_json(path: Path, value) -> str:
    data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    with _create(path) as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path, digest: str | None = None, limit: int = 1 << 34):
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW)) as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path.name} is too large")
    if digest is not None and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path.name} checksum mismatch")
    return json.loads(data)


def _generations(root: Path) -> list[int]:
    out = []
    for child in root.iterdir():
        name = child.name
        if name.startswith("gen-") and name[4:].isdigit() and child.is_dir() and not child.is_symlink():
            out.append(int(name[4:]))
    return sorted(out)


def _comparable(identity):
    """An image identity as compared with the current one. Images written before prefixes survived expert
    placement changes also carry a ``placement`` digest; the KV they hold is numerically equivalent under any
    placement (only the expert reduction order differs), so that field is ignored and such images restore."""
    if isinstance(identity, dict):
        identity = {k: v for k, v in identity.items() if k != "placement"}
    return identity


class Persist:
    """One rank's view of the image directory (every rank holds the same ``identity``)."""

    def __init__(self, root, identity: dict, rank: int, world: int, max_bytes: int) -> None:
        self.root = open_root(root)
        self.rank, self.world, self.max_bytes = rank, world, max_bytes
        self.restored = None            # the generation restore() adopted, removed by retire_restored()
        self.identity = json.loads(json.dumps(dict(identity, format=FORMAT, world=self.world)))

    # ---- shutdown (rank 0 drives; every rank writes its part)
    def begin(self) -> int:
        """Rank 0: a fresh ``gen-N.tmp`` directory (N past every published generation); returns N."""
        gens = _generations(self.root)
        gen = (gens[-1] + 1) if gens else 1
        tmp = self.root / f"gen-{gen}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(mode=0o700)
        return gen

    def write_rank(self, gen: int, arena, runs, layout: dict, extents: dict) -> None:
        """This rank's blocks ``runs`` ([[first block, blocks]]) of ``arena`` and its tables, fsynced."""
        from tensorfold.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES

        tmp = self.root / f"gen-{gen}.tmp"
        digest, size = hashlib.sha256(), 0
        with _create(tmp / f"rank-{self.rank}.bin") as out:
            for first, blocks in runs:
                view = arena[first * BLOCK_BYTES:(first + blocks) * BLOCK_BYTES].numpy()
                digest.update(view)
                out.write(memoryview(view))
                size += view.nbytes
            out.flush()
            os.fsync(out.fileno())
        chunks = [t.numel() for _, t in arena.chunks]
        last = max(((first + blocks) * BLOCK_BYTES for first, blocks in runs), default=0)
        while chunks and sum(chunks[:-1]) >= last:
            chunks.pop()                                   # trailing chunks no kept run uses
        _write_json(tmp / f"rank-{self.rank}.json", {
            "identity": self.identity, "gen": gen, "rank": self.rank, "chunks": chunks, "runs": runs,
            "bytes": size, "sha256": digest.hexdigest(),
            "layout": {str(k): v for k, v in layout.items()},
            "extents": {str(k): [first, offsets] for k, (first, offsets) in extents.items()}})

    def publish(self, gen: int, meta: dict) -> None:
        """Rank 0, after every rank wrote: meta, manifest, atomic rename, older generations removed."""
        tmp = self.root / f"gen-{gen}.tmp"
        sums = {"meta.json": _write_json(tmp / "meta.json", meta)}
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
        shutil.rmtree(self.root / f"gen-{gen}.tmp", ignore_errors=True)

    # ---- startup (every rank)
    def sweep(self) -> None:
        """Rank 0: remove torn ``.tmp`` directories."""
        for child in self.root.iterdir():
            if child.name.startswith("gen-") and child.name.endswith(".tmp"):
                shutil.rmtree(child, ignore_errors=True)

    def find(self):
        """(gen, this rank's validated tables, rank 0: the meta) of the newest published image, or None when there
        is none; raises ValueError on an image that does not match or is corrupt (checksums of the json files)."""
        gens = _generations(self.root)
        if not gens:
            return None
        gen = gens[-1]
        where = self.root / f"gen-{gen}"
        manifest = _read_json(where / MANIFEST, limit=1 << 20)
        if _comparable(manifest.get("identity")) != self.identity or manifest.get("gen") != gen:
            raise ValueError("the persisted KV image was written by a different model, KV format or layout")
        files = manifest["files"]
        tables = _read_json(where / f"rank-{self.rank}.json", files[f"rank-{self.rank}.json"])
        if (_comparable(tables.get("identity")) != self.identity or tables.get("rank") != self.rank
                or tables.get("gen") != gen):
            raise ValueError("a persisted KV rank file does not belong to this image")
        meta = _read_json(where / "meta.json", files["meta.json"]) if self.rank == 0 else None
        return gen, tables, meta

    def read_rank(self, gen: int, arena, tables) -> None:
        """This rank's blocks into ``arena`` (already grown to ``tables['chunks']``), checksum verified."""
        from tensorfold.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES

        digest, size = hashlib.sha256(), 0
        path = self.root / f"gen-{gen}" / f"rank-{self.rank}.bin"
        with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW)) as stream:
            if os.fstat(stream.fileno()).st_size != tables["bytes"]:
                raise ValueError("a persisted KV rank payload has the wrong size")
            for first, blocks in tables["runs"]:
                view = memoryview(arena[first * BLOCK_BYTES:(first + blocks) * BLOCK_BYTES].numpy())
                at = 0
                while at < len(view):
                    got = stream.readinto(view[at:at + _READ])
                    if not got:
                        raise ValueError("a persisted KV rank payload is truncated")
                    at += got
                digest.update(view)
                size += len(view)
        if size != tables["bytes"] or digest.hexdigest() != tables["sha256"]:
            raise ValueError("a persisted KV rank payload checksum mismatch")

    def retire_restored(self) -> None:
        """Rank 0, once startup fully succeeded: remove the image restore() adopted (kept until then)."""
        gen, self.restored = self.restored, None
        if gen is not None and self.rank == 0:
            shutil.rmtree(self.root / f"gen-{gen}", ignore_errors=True)

    def discard(self) -> None:
        """Rank 0: remove every generation (restored, or rejected)."""
        for gen in _generations(self.root):
            shutil.rmtree(self.root / f"gen-{gen}", ignore_errors=True)


def _why(failure) -> str:
    return "another rank refused it" if failure is None else f"{type(failure).__name__}: {failure}"


def restore(persist: Persist, state, gather):
    """Startup, every rank, before any CUDA graph capture: the newest image into ``state``'s arena and host tables.
    ``gather(values)`` is one collective -> every rank's values. Returns rank 0's host-tier metadata (None on other
    ranks, or when nothing was restored). Every rank restores, or none does; a rejected image is removed now, an
    adopted one by ``retire_restored`` once startup succeeded."""
    arena = state.slab
    found, failure = None, None
    if persist.rank == 0:
        persist.sweep()
    try:
        found = persist.find()
        if found is not None and sum(found[1]["chunks"]) > arena.cap:
            raise ValueError("the persisted KV image exceeds this host prefix tier's capacity")
    except (OSError, ValueError, KeyError, TypeError) as error:
        found, failure = None, error
    gen = -1 if found is None else found[0]
    votes = gather([gen, int(failure is None)])
    if gen < 0 or any(v != votes[0] or not v[1] for v in votes):
        if persist.rank == 0 and any(v != [-1, 1] for v in votes):
            print(f"[tensorfold] DeepSeek-V4.1 SM70: persisted KV image discarded ({_why(failure)})", flush=True)
            persist.discard()
        return None
    _gen, tables, meta = found
    try:
        for size in tables["chunks"]:
            arena.grow(size)
        persist.read_rank(gen, arena, tables)
        layout = {int(k): [tuple(r) for r in v] for k, v in tables["layout"].items()}
        extents = {int(k): (v[0], list(v[1])) for k, v in tables["extents"].items()}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        failure = error
    votes = gather([gen, int(failure is None)])
    if not all(v[1] for v in votes):
        arena.chunks.clear()
        if persist.rank == 0:
            print(f"[tensorfold] DeepSeek-V4.1 SM70: persisted KV image discarded ({_why(failure)})", flush=True)
            persist.discard()
        return None
    state.host_layout.update(layout)
    state.host_extents.update(extents)
    persist.restored = gen
    if persist.rank == 0:
        print(f"[tensorfold] DeepSeek-V4.1 SM70: restored {len(meta['entries'])} persisted host prefix entries "
              f"({tables['bytes'] >> 20} MiB/rank, {arena.pinned >> 20} MiB/rank pinned)", flush=True)
    return meta
