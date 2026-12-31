"""Read only a local checkpoint's vision tensors, including shards shared with language weights."""

from __future__ import annotations

import json
from pathlib import Path
import struct

PREFIXES = ("model.language_model.visual.", "model.visual.", "vision_tower.", "vision_model.", "visual.")


def vision_key(name: str) -> str | None:
    for prefix in PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return None


def _header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as stream:
        size = stream.read(8)
        if len(size) != 8:
            raise ValueError(f"Incomplete safetensors header: {path.name}")
        length = struct.unpack("<Q", size)[0]
        if not 2 <= length <= min(64 * 1024**2, path.stat().st_size - 8):
            raise ValueError(f"Invalid safetensors header length: {path.name}")
        header = json.loads(stream.read(length))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header: {path.name}")
    return header, 8 + length


def vision_tensors(model_dir: Path, *, weights_path: Path | None = None) -> dict[str, tuple[Path, dict, int]]:
    """Inspect headers only and return local tower names with their file, tensor metadata and data start."""
    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    expected = None
    if weights_path is not None:
        files = [Path(weights_path)]
    elif index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        expected = {name: shard for name, shard in mapping.items() if vision_key(name) is not None}
        shards = sorted(set(expected.values()))
        if any(Path(p).is_absolute() or ".." in Path(p).parts for p in shards):
            raise ValueError("Vision checkpoint index contains an invalid shard path")
        files = [model_dir / shard for shard in shards]
    else:
        files = sorted(model_dir.glob("*.safetensors"))
    result, seen = {}, set()
    for path in files:
        header, begin = _header(path)
        for name, item in header.items():
            local = vision_key(name)
            if local is None or "position_ids" in local:
                continue
            if expected is not None and name not in expected:
                continue
            if local in result:
                raise ValueError(f"Duplicate vision tensor: {local}")
            result[local] = (path, item, begin)
            seen.add(name)
    missing = set(expected or ()) - seen
    missing = {name for name in missing if "position_ids" not in name}
    if missing:
        raise ValueError(f"Vision checkpoint is missing indexed tensors: {sorted(missing)[:3]}")
    if not result:
        raise ValueError("This local checkpoint has no vision tower weights; use a complete multimodal checkpoint")
    return result
