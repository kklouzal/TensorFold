#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert a persisted DeepSeek-V4.1 KV image (--kv-persist-dir) written by the per-rank host prefix tier into the
one-copy form --prefix-host-shared restores (rank 0's payload once, every rank's tables). Ported from kered59's PR #86.

    python tools/ds41_kv_image_to_shared.py DIR

Run it while no server uses DIR: it takes DIR/.lock as a server does (kv_persist's lock) and refuses while another
process holds it. Only the newest published generation N is converted. Before anything is written it checks the
image (manifest, every rank table's checksum, identity, generation, and that every rank's table names the same
chunks, runs, snapshot regions and extents) and compares every rank's payload with rank 0's over the bytes the
one-copy tier reads on every rank (each snapshot region and each extent's row segments; rank 0's exact-end logits and
block padding are rank 0's own and not compared): the one-copy tier serves rank 0's bytes to every rank, so any
difference refuses the conversion. Rank 0's payload pieces are verified against their checksums on the way.

The result is published as kv_persist publishes a shutdown image: generation N + 1 is built in ``gen-(N+1).tmp``
(rank 0's payload, ``meta.json`` and ``ids.bin`` hard-linked, not copied; new rank tables and MANIFEST written and
fsynced), the directory fsynced, renamed to ``gen-(N+1)`` and DIR fsynced; only then is generation N (with the other
ranks' payloads) removed. An interruption leaves generation N, or N + 1 complete; a torn ``.tmp`` is never read.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

from providerone.cuda import kv_persist

MAX_WORLD = 64              # ranks an image may name (DeepSeek-V4.1 serves --tp 8)
TABLE_LIMIT = 1 << 30       # bytes of one rank table or meta.json read


def _int(value, name: str, low: int = 0) -> int:
    if type(value) is not int or value < low:
        raise ValueError(f"the image's {name} is not an integer >= {low}")
    return value


def _segment_sizes(identity, first: int, end: int, extent_bytes, i_row: int) -> list[int]:
    """Byte sizes of an extent's row segments, in ``prefix.SlotState._segments`` order: per source layer (ascending)
    its compressed latent rows, then its indexer key rows, positions [first, end) at that layer's ratio."""
    regions = {int(k): tuple(v) for k, v in identity["regions"].items()}
    crb = _int(identity["compressed_row_bytes"], "compressed row size", 1)
    sizes = []
    for layer in sorted(regions):
        ratio = _int(regions[layer][0], "compression ratio", 1)
        rows = end // ratio - first // ratio
        sizes += [rows * crb, rows * i_row]
    if sum(sizes) != extent_bytes(SimpleNamespace(regions=regions, compressed_row_bytes=crb), first, end):
        raise ValueError("an extent's row segments do not add up to its rows")
    return sizes


def _compared(identity, tables, meta, extent_bytes, i_row) -> list[tuple[int, int]]:
    """[(arena offset, bytes)] of every region the one-copy tier reads on every rank, sorted."""
    snap = _int(identity["snapshot_bytes"], "snapshot size", 1)
    out = [(_int(at, "snapshot offset"), snap) for regions in tables["layout"].values() for at, _pos in regions]
    ends = {x["xid"]: (x["first"], x["end"]) for x in meta["extents"]}
    for xid, (first, offsets) in tables["extents"].items():
        if int(xid) not in ends or ends[int(xid)][0] != first:
            raise ValueError(f"extent {xid} of the rank tables is not in the image's host-tier table")
        sizes = _segment_sizes(identity, _int(first, "extent start"), _int(ends[int(xid)][1], "extent end"),
                               extent_bytes, i_row)
        if len(offsets) != len(sizes) or any(_int(b, "segment offset") != a + n
                                             for a, b, n in zip(offsets, offsets[1:], sizes)):
            raise ValueError(f"extent {xid}'s segment offsets do not match its rows")
        out += [(at, n) for at, n in zip(offsets, sizes) if n]
    return sorted(out)


def _file_spans(runs, block: int, regions) -> list[tuple[int, int]]:
    """``regions`` (arena offsets) as payload file spans [(file offset, bytes)]: the runs lie back to back in the
    file. A region must lie inside one run."""
    starts, at = [], 0
    for first, blocks in runs:
        starts.append((first * block, (first + blocks) * block, at))
        at += blocks * block
    out = []
    for lo, n in regions:
        run = next((r for r in starts if r[0] <= lo and lo + n <= r[1]), None)
        if run is None:
            raise ValueError("a snapshot region or extent segment lies outside the image's runs")
        out.append((run[2] + lo - run[0], n))
    return out


def _compare_payloads(where: Path, world: int, tables0, spans, block: int) -> None:
    """Read rank 0's payload piece by piece (checksums verified) and every other rank's same pieces; refuse on any
    difference inside ``spans``. Two PIECE-byte buffers whatever the image's size."""
    pieces = list(kv_persist._pieces(tables0["runs"], block))
    digests = tables0["sha256"]
    if not isinstance(digests, list) or len(digests) != len(pieces):
        raise ValueError("rank 0's checksums do not match its runs")
    fds = []
    try:
        for rank in range(world):
            fds.append(os.open(where / f"rank-{rank}.bin", os.O_RDONLY | os.O_NOFOLLOW))
            if os.fstat(fds[-1]).st_size != tables0["bytes"]:
                raise ValueError(f"rank {rank}'s payload has the wrong size")
        base = bytearray(kv_persist.PIECE)
        other = bytearray(kv_persist.PIECE)
        for (at, _lo, n), digest in zip(pieces, digests):
            ours = memoryview(base)[:n]
            kv_persist._pread(fds[0], ours, at)
            if hashlib.sha256(ours).hexdigest() != digest:
                raise ValueError("rank 0's payload checksum mismatch")
            inside = [(max(a, at) - at, min(a + m, at + n) - at) for a, m in spans if a < at + n and at < a + m]
            for rank in range(1, world):
                theirs = memoryview(other)[:n]
                kv_persist._pread(fds[rank], theirs, at)
                if any(ours[lo:hi] != theirs[lo:hi] for lo, hi in inside):
                    raise ValueError(f"rank {rank}'s payload differs from rank 0's in bytes every rank reads: the "
                                     f"image cannot be served as one copy")
    finally:
        for fd in fds:
            os.close(fd)


def convert(root) -> str:
    """Convert ``root``'s newest image; returns what was done (one line). Raises ValueError on a directory another
    process holds, or an image that is not a consistent format-2 per-rank DeepSeek-V4.1 image."""
    from providerone.families.deepseek_v4.cuda.kernels.kv_pack import I_ROW
    from providerone.families.deepseek_v4.cuda.prefix import extent_bytes
    from providerone.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES as block

    root = kv_persist.open_root(root)
    lock = kv_persist._lock(root)
    try:
        gens = kv_persist._generations(root)
        if not gens:
            return "no persisted image"
        gen = gens[-1]
        where = root / f"gen-{gen}"
        manifest = kv_persist._read_json(where / kv_persist.MANIFEST, limit=1 << 20)
        identity, files = manifest.get("identity"), manifest.get("files")
        if not isinstance(identity, dict) or not isinstance(files, dict) or manifest.get("gen") != gen:
            raise ValueError("the image's manifest is malformed")
        if identity.get("host_shared"):
            return f"gen-{gen} is a one-copy image already"
        if identity.get("format") != kv_persist.FORMAT:
            raise ValueError(f"only a format-{kv_persist.FORMAT} image is converted (restore and persist it with "
                             f"this build first)")
        if identity.get("block_bytes") != block or not isinstance(identity.get("regions"), dict):
            raise ValueError("not a DeepSeek-V4.1 image of this build's layout")
        world = _int(identity.get("world"), "world size", 1)
        if world > MAX_WORLD:
            raise ValueError(f"the image names {world} ranks (at most {MAX_WORLD})")
        tables = []
        for rank in range(world):
            name = f"rank-{rank}.json"
            if type(files.get(name)) is not str:
                raise ValueError(f"the manifest has no checksum of {name}")
            table = kv_persist._read_json(where / name, files[name], TABLE_LIMIT)
            if table.get("identity") != identity or table.get("rank") != rank or table.get("gen") != gen:
                raise ValueError(f"rank {rank}'s table does not belong to this image")
            if tables and any(table.get(key) != tables[0].get(key)
                              for key in ("chunks", "runs", "layout", "extents", "bytes")):
                raise ValueError(f"rank {rank}'s arena layout differs from rank 0's")
            tables.append(table)
        runs = tables[0]["runs"]
        if not isinstance(runs, list) or any(not isinstance(r, list) or len(r) != 2 for r in runs):
            raise ValueError("the image's runs are malformed")
        for first, blocks in runs:
            _int(first, "run start")
            _int(blocks, "run length", 1)
        if _int(tables[0]["bytes"], "payload size") != sum(n * block for _first, n in runs):
            raise ValueError("the image's payload size does not match its runs")
        if not all(isinstance(files.get(name), str) for name in ("meta.json", kv_persist.IDS)):
            raise ValueError("the manifest has no checksum of the host-tier table")
        meta = kv_persist._read_json(where / "meta.json", files["meta.json"], TABLE_LIMIT)
        spans = _file_spans(runs, block, _compared(identity, tables[0], meta, extent_bytes, I_ROW))
        _compare_payloads(where, world, tables[0], spans, block)

        new = gen + 1
        shared = dict(identity, host_shared=True)
        tmp = root / f"gen-{new}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(mode=0o700)
        for name in ("rank-0.bin", "meta.json", kv_persist.IDS):
            os.link(where / name, tmp / name, follow_symlinks=False)
        sums = {name: files[name] for name in ("meta.json", kv_persist.IDS)}
        for rank, table in enumerate(tables):
            table = dict(table, identity=shared, gen=new, **({"bytes": 0, "sha256": []} if rank else {}))
            sums[f"rank-{rank}.json"] = kv_persist._write_json(tmp / f"rank-{rank}.json", table)
        kv_persist._write_json(tmp / kv_persist.MANIFEST, {"identity": shared, "gen": new, "files": sums})
        kv_persist._fsync_dir(tmp)
        os.rename(tmp, root / f"gen-{new}")
        kv_persist._fsync_dir(root)
        freed = sum((where / f"rank-{rank}.bin").stat().st_size for rank in range(1, world))
        for old in kv_persist._generations(root):
            if old < new:
                shutil.rmtree(root / f"gen-{old}")
        return (f"gen-{gen} converted to gen-{new}: one payload of {tables[0]['bytes'] >> 20} MiB kept, "
                f"{freed >> 20} MiB of identical copies removed")
    finally:
        os.close(lock)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        print(convert(Path(argv[0])))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:  # the published image is unchanged
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
