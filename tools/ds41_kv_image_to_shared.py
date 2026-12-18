# SPDX-License-Identifier: Apache-2.0
"""Convert a persisted DeepSeek-V4.1 KV image (--kv-persist-dir) written by the per-rank host prefix tier into the
one-copy form --prefix-host-shared restores: rank 0's payload is kept (the tier's rows and snapshots are the same
bytes on every rank; rank 0's also holds its exact-end logits), the other ranks' payloads are removed and their
tables kept. Run while no server uses the directory:

    python tools/ds41_kv_image_to_shared.py DIR

Only the newest published generation is converted, in place. An interruption leaves an image whose checksums do not
match; the next startup then discards it and starts without one (never with wrong rows).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path


def _write(path: Path, value) -> str:
    data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    tmp = path.with_name(path.name + ".convert")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    return hashlib.sha256(data).hexdigest()


def convert(root: Path) -> str:
    """Convert ``root``'s newest image; returns what was done (one line). Raises ValueError on an image that is not
    a consistent format-2 per-rank image."""
    gens = sorted(int(c.name[4:]) for c in root.iterdir()
                  if c.name.startswith("gen-") and c.name[4:].isdigit() and c.is_dir() and not c.is_symlink())
    if not gens:
        return "no persisted image"
    where = root / f"gen-{gens[-1]}"
    manifest = json.loads((where / "MANIFEST").read_bytes())
    identity, files = manifest["identity"], manifest["files"]
    if identity.get("host_shared"):
        return f"gen-{gens[-1]} is a one-copy image already"
    if identity.get("format") != 2:
        raise ValueError("only a format-2 image is converted")
    world = identity["world"]
    tables = []
    for rank in range(world):
        data = (where / f"rank-{rank}.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != files[f"rank-{rank}.json"]:
            raise ValueError(f"rank {rank}'s table does not match the manifest")
        tables.append(json.loads(data))
        if tables[-1]["identity"] != identity or tables[-1]["rank"] != rank or tables[-1]["gen"] != gens[-1]:
            raise ValueError(f"rank {rank}'s table does not belong to this image")
        if any(tables[-1][key] != tables[0][key] for key in ("chunks", "runs", "layout", "extents", "bytes")):
            raise ValueError(f"rank {rank}'s arena layout differs from rank 0's")
    if (where / "rank-0.bin").stat().st_size != tables[0]["bytes"]:
        raise ValueError("rank 0's payload has the wrong size")
    shared = dict(identity, host_shared=True)
    sums = dict(files)
    for rank, table in enumerate(tables):
        table["identity"] = shared
        if rank:
            table["bytes"], table["sha256"] = 0, []
        sums[f"rank-{rank}.json"] = _write(where / f"rank-{rank}.json", table)
    _write(where / "MANIFEST", {"identity": shared, "gen": gens[-1], "files": sums})
    for name in [f"rank-{rank}.json" for rank in range(world)] + ["MANIFEST"]:
        os.replace(where / (name + ".convert"), where / name)
    freed = 0
    for rank in range(1, world):
        payload = where / f"rank-{rank}.bin"
        if payload.exists():
            freed += payload.stat().st_size
            payload.unlink()
    fd = os.open(where, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return (f"gen-{gens[-1]} converted: one payload of {tables[0]['bytes'] >> 20} MiB kept, "
            f"{freed >> 20} MiB of identical copies removed")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(convert(Path(sys.argv[1])))
