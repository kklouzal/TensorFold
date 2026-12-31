"""Digest-only API keys and atomic reloads of a restricted file."""

from contextlib import contextmanager
from contextvars import ContextVar

from providerone.cleanup import raise_failures
from providerone.file_io import FileStreams
import hashlib
import hmac
import ipaddress
import os
from pathlib import Path
import re
import signal
import threading
import time


_LABEL = re.compile(r"[A-Za-z0-9_.-]{1,64}\Z")
_PRINCIPAL = ContextVar("providerone-authenticated-principal", default=None)


def current_principal():
    """Verified request identity, or None for the single unauthenticated domain.

    Only the HTTP authentication dispatcher binds this context. Request bodies,
    cache hints and metric labels never establish an authenticated identity.
    """
    return _PRINCIPAL.get()


@contextmanager
def principal_scope(identity):
    """Restore the previous identity on every normal, nested and failed dispatch."""
    if identity is not None and (type(identity) is not str or not identity):
        raise ValueError("authenticated principal must be a nonempty opaque string")
    token = _PRINCIPAL.set(identity)
    try:
        yield
    finally:
        _PRINCIPAL.reset(token)


def _digest(key):
    if not isinstance(key, str) or not key or any(char.isspace() or ord(char) < 32 for char in key):
        raise ValueError("API keys must be nonempty text without whitespace")
    return hashlib.sha256(key.encode("utf-8")).digest()


class _KeyFileCleanupError(RuntimeError):
    """An unretired key-file owner stops the affected authentication operation."""


class KeyStore:
    """Startup configuration is fixed per listener; only key-file content/validity/labels reload.

    Static key digests, key_file and metrics_open are configured before handler
    construction. Replacing these requires a new listener, while an invalid
    configured file remains an enabled gate that refuses authentication.
    """

    def __init__(self, keys=(), *, key_file=None, environment="", metrics_open=False, clock=time.monotonic):
        self._static = tuple((_digest(key), f"cli-{i}") for i, key in enumerate(keys, 1))
        self._static += tuple((_digest(key.strip()), f"env-{i}")
                              for i, key in enumerate(environment.split(","), 1) if key.strip())
        self.key_file = Path(key_file).expanduser() if key_file else None
        self.metrics_open = bool(metrics_open)
        self._clock = clock
        self._lock = threading.Lock()
        self._reload = threading.Event()
        self._checked = float("-inf")
        self._stamp = None
        self._file = ()
        self._valid = True
        self._read_scope = None
        if self.key_file is not None:
            try:
                self._file, self._stamp = self._read()
            except OSError:
                raise ValueError("API key file cannot be opened safely") from None
        self._labels = frozenset(label for _, label in self._static + self._file)

    @property
    def enabled(self):
        return bool(self._static or self.key_file is not None)

    def _read(self):
        if self._read_scope is not None:
            raise _KeyFileCleanupError("API key file has an unretired resource owner")
        # Publish the scope before acquisition; its journal survives every failure until drain retires it.
        scope = self._read_scope = FileStreams(max_files=1)
        primary = None
        result = None
        try:
            record, info = scope.open(self.key_file, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) |
                                      getattr(os, "O_NONBLOCK", 0), "rb", max_bytes=1 << 20)
            if info.st_mode & 0o044:
                raise ValueError("API key file must be a regular file unreadable by other users; use chmod 600")
            raw = record.stream.read((1 << 20) + 1)
            if len(raw) > 1 << 20:
                raise ValueError("API key file exceeds 1 MiB")
            text = raw.decode("utf-8")
            after = os.fstat(record.owner.fileno())
            def stamp(value):
                return value.st_dev, value.st_ino, value.st_mtime_ns, value.st_size, value.st_mode
            if stamp(info) != stamp(after):
                raise ValueError("API key file changed while being read")
            keys = []
            for line in text.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                label, separator, key = line.partition(":")
                if separator:
                    label, key = label.strip(), key.strip()
                    if not _LABEL.fullmatch(label):
                        raise ValueError("API key labels need 1-64 letters, digits, dots, underscores or hyphens")
                else:
                    label, key = f"file-{len(keys) + 1}", line
                keys.append((_digest(key), label))
            if not keys:
                raise ValueError("API key file contains no keys")
            result = tuple(keys), stamp(info)
        except BaseException as error:
            primary = error
        errors = scope.drain()
        if scope.retired:
            self._read_scope = None
        if errors:
            raise_failures(_KeyFileCleanupError("API key file resource retirement failed"),
                           ([primary] if primary is not None else []) + errors)
        raise_failures(primary, [])
        return result

    def request_reload(self, *_):
        self._reload.set()

    def refresh(self):
        if self.key_file is None:
            return
        with self._lock:
            if self._read_scope is not None:
                raise _KeyFileCleanupError("API key file has an unretired resource owner")
            now = self._clock()
            forced = self._reload.is_set()
            if not forced and now - self._checked < 1:
                return
            self._reload.clear()
            self._checked = now
            try:
                info = self.key_file.stat()
                stamp = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size, info.st_mode)
                if forced or not self._valid or stamp != self._stamp:
                    keys, stamp = self._read()
                    labels = frozenset(label for _, label in self._static + keys)
                    if labels == self._labels:
                        labels = self._labels
                    self._file, self._stamp, self._valid, self._labels = keys, stamp, True, labels
            except _KeyFileCleanupError:
                self._file, self._valid = (), False
                self._labels = frozenset()
                raise
            except (OSError, UnicodeError, ValueError):
                was_valid = self._valid
                self._file, self._valid = (), False
                self._labels = frozenset()
                if was_valid:
                    print("[providerone] API key file reload refused; authenticated routes remain closed", flush=True)

    @contextmanager
    def metric_labels(self):
        """Pin active labels while reply metrics reconcile; lock order is key store then metrics."""
        with self._lock:
            yield self._labels

    def match_identity(self, headers):
        """Resolve metric label and stable key-domain identity in one key snapshot.

        Key rotation can reuse a label; it cannot inherit the previous key's
        record/quota domain. The same key under multiple labels remains one
        principal. Digests and identities are internal and never response fields.
        """
        self.refresh()
        with self._lock:
            keys = self._static + self._file
            valid = self._valid
        raw = []
        for name in ("Authorization", "x-api-key"):
            values = headers.get_all(name, []) if hasattr(headers, "get_all") else [headers.get(name, "")]
            value = values[0] if len(values) == 1 else ""
            if name == "Authorization":
                scheme, separator, value = value.partition(" ")
                value = value.strip() if separator and scheme.lower() == "bearer" else ""
            try:
                raw.append(_digest(value))
            except ValueError:
                raw.append(hashlib.sha256(b"").digest())
        label = principal = None
        for digest, candidate_label in keys:
            matched = False
            for candidate in raw:
                matched |= hmac.compare_digest(digest, candidate)
            if matched and label is None:
                label = candidate_label
                principal = "key-sha256:" + digest.hex()
        return (label, principal) if valid else (None, None)

    def match(self, headers):
        """Compatibility metric-label lookup; authorization uses match_identity."""
        return self.match_identity(headers)[0]

    @contextmanager
    def signals(self):
        supported = self.key_file is not None and hasattr(signal, "SIGHUP")
        supported = supported and threading.current_thread() is threading.main_thread()
        previous = signal.signal(signal.SIGHUP, self.request_reload) if supported else None
        try:
            yield
        finally:
            if supported:
                signal.signal(signal.SIGHUP, previous)


def configure(args):
    store = KeyStore(getattr(args, "api_key", ()) or (), key_file=getattr(args, "api_key_file", None),
                     environment=os.environ.pop("PROVIDERONE_API_KEY", ""),
                     metrics_open=getattr(args, "metrics_open", False))
    if hasattr(args, "api_key"):
        args.api_key = []
    if not store.enabled:
        try:
            loopback = ipaddress.ip_address(args.host).is_loopback
        except ValueError:
            loopback = str(args.host).lower() == "localhost"
        if not loopback:
            print("[providerone] warning: non-loopback server has no API key; requests are open", flush=True)
    return store
