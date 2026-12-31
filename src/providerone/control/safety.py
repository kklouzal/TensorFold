"""Bounded, literal terminal text and private atomic snapshot files."""
from __future__ import annotations

import contextlib
import os
import re
import tempfile
import unicodedata
from pathlib import Path


class ControlError(RuntimeError):
    """A recoverable user-facing monitoring error."""


# Remove OSC/DCS (including hyperlinks/clipboard sequences), CSI and short escapes before C0 filtering.
_ESCAPE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\|$)|"
                     r"\x1b[P^_].*?(?:\x1b\\|$)|\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-_]", re.DOTALL)
_SECRET = re.compile(r"(?i)((?:authorization|x-api-key)\s*[:=]\s*(?:bearer\s+)?)[^\s,;]+|"
                     r"((?:hf_token|api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*)"
                     r"(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)|\b(?:hf_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{12,})")


def clean(value: object, limit: int = 4096) -> str:
    """Strip terminal control sequences and bound the resulting text."""
    text = _ESCAPE.sub("", str(value)[:max(0, limit) * 2])
    return "".join(c for c in text if c in "\n\t" or unicodedata.category(c) not in {"Cc", "Cf", "Cs"})[:limit]


def redact(value: object, limit: int = 4096) -> str:
    def replace(match: re.Match) -> str:
        return (match.group(1) or match.group(2) or "") + "[REDACTED]"
    return _SECRET.sub(replace, clean(value, limit))


def absolute(path: str | Path) -> Path:
    """Expand a path without resolving symlinks."""
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def no_symlinks(path: Path) -> None:
    """Reject existing symlink components, including a dangling leaf. No mutations here."""
    for item in (path, *path.parents):
        if item.is_symlink():
            raise ControlError(f"refusing symlink: {item}")


def private_dir(path: Path) -> None:
    no_symlinks(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    st = path.stat()
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise ControlError(f"directory is not owned by this user: {path}")
    path.chmod(0o700)


def atomic_write(path: Path, data: bytes) -> None:
    private_dir(path.parent)
    no_symlinks(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), 0o600) if hasattr(os, "fchmod") else None
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
