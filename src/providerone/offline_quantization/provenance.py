"""Byte encoding used by offline quantization metadata identities."""

import hashlib
import json


def canonical_json_bytes(value) -> bytes:
    """Encode compact, sorted, ASCII-escaped JSON with finite numbers."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def canonical_json_sha256(value) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()
