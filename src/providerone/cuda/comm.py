"""NCCL all-gather on the current stream so CUDA graphs capture it; a rank-order sum after it keeps ranks bit-equal."""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import hashlib
import importlib.util
import os
import re
import secrets
import socket
import threading
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import torch

from providerone.cleanup import raise_failures, rollback

_DTYPES = {torch.float32: 7, torch.bfloat16: 9, torch.int32: 2, torch.int64: 4,
           torch.uint8: 1, torch.int8: 0, torch.float16: 6}
BACKEND_ENV = "P1_COMM_BACKEND"


def validate_store_backend(store, expected: bool) -> None:
    """Check the client's configured flag; this does not attest its daemon."""
    try:
        actual = getattr(store, "libuvBackend", None)
        if type(actual) is not bool or actual is not expected:
            raise ValueError(f"the prepared TCPStore backend requires use_libuv={expected}; actual={actual!r}")
    finally:
        store = None


def _agent_store_reuse(port: int) -> bool:
    """Only exclude the native predicate that can suppress a server bind error.

    Pinned c10d getCvarBool lowercases without stripping; getCvarInt uses
    std::stoi's signed decimal prefix. Invalid values cannot enable fallback:
    native parsing throws on bind failure, but is unused on successful bind.
    """
    if os.environ.get("TORCHELASTIC_USE_AGENT_STORE", "").lower() not in {"y", "yes", "1", "t", "true"}:
        return False
    value = os.environ.get("MASTER_PORT")
    if value is None:
        parsed = 0
    else:
        match = re.match(r"[ \t\n\r\v\f]*([+-]?)([0-9]+)", value)
        if match is None:
            return False
        digits = match[2].lstrip("0")
        if len(digits) > 10:
            return False  # Native signed-int conversion cannot succeed.
        parsed = int(digits or "0") * (-1 if match[1] == "-" else 1)
        if not -(2**31) <= parsed < 2**31:
            return False
    return parsed == port


def _guard_owned_server(port):
    if _agent_store_reuse(port):
        raise ValueError("adaptive unique profile cannot establish daemon ownership with active native agent-store reuse")



# Small row all-reduce for tensor-parallel partials (small_gather.cu); P1_SMALL_ALLREDUCE=0 keeps the gather.
_SMALL_ALLREDUCE = os.environ.get("P1_SMALL_ALLREDUCE", "1") != "0"
# Its two dependent phases cost a fixed ~14 us on 8x V100-SXM2 (isolated in-graph, [rows, 2560] FP32): the
# gather is faster at 1-2 rows (6.6-7.6/8.1-9.4 us) and slower from five (5/8/16 rows 18.1/22-23/60 us vs
# 14.1-14.2/14.4-14.8/22.2-22.4 us). In serving (cross-rank skew included) the median five-row call took
# 16.7 vs 18.6 us; four rows is about break-even, so the gather keeps them.
_SMALL_ALLREDUCE_MIN_ROWS = 5
# From this many rows the bulk row all-reduce (plain-store chunks, P1_SMALL_ALLREDUCE_BYTES mailbox) takes
# decode partials. In-graph on 8x V100-SXM2 at [rows, 2560], bulk vs LL: 17/24/28 rows 33/36/40 vs 23/30/34 us,
# 32 rows 40.3 vs 40.4 (a tie keeps the LL kernel), 36/39/40 rows 41/42/45 vs 46/51/52; past the LL mailbox,
# 80/120/160 rows 60/77/94 vs 95/132/150 us for the NCCL FP32 all-gather alone (before its 8-partial sum).
_BULK_ALLREDUCE_MIN_ROWS = 33

class _TCPStoreOrigin:
    """Process-local factory provenance, retained with its exact native Store.

    Only guarded rank0 creation issues daemon ownership; client flags alone do
    not. The existing NCCL cohort verifies that issuer before adaptive unique-profile use.
    """

    def validate(self, store, rank, world, *, verified=False):
        try:
            if (self.retired or self.pid != os.getpid() or self.store is not store or self.rank != rank or self.world != world
                    or self.server_owned is not (rank == 0) or verified and not self.verified):
                raise ValueError("adaptive unique profile requires this process's owned TCPStore/cohort origin")
            validate_store_backend(store, False)
        finally:
            store = None

    def adopt(self, token):
        if self.retired or self.adopted_by is not None:
            raise ValueError("owned TCPStore origin has already transferred or retired")
        self.adopted_by = token

    def retire(self, token=None):
        if self.retired:
            return
        if self.adopted_by is not token:
            raise RuntimeError("only the owning communicator may retire this Store origin")
        listener = self.listener
        if listener is not None:
            if listener.phase in ("native_handoff", "unresolved"):
                from .local_store import UnresolvedStoreOwner

                raise UnresolvedStoreOwner(listener)
            listener.store = None
        self.store = None
        self.verified = False
        self.retired = True  # Publish last: an interrupted retirement remains safely retryable.

    def record(self):
        return {"use_libuv": False, "rank0_owned_server": self.server_owned,
                "cohort_verified": self.verified, "retired": self.retired,
                "source": "guarded-process-factory"}


def create_owned_tcp_store(rank: int, world: int, master: str, port: int, *, timeout_s: float):
    """Create the selected legacy Store; never enable native listener reuse."""
    from .local_store import open_bound_store

    if (type(world) is not int or not 1 <= world <= 2**31 - 1 or type(rank) is not int or not 0 <= rank < world
            or type(port) is not int or not 0 <= port <= 65535):
        raise ValueError("owned TCPStore requires valid integer rank/world/port")
    if rank == 0:
        _guard_owned_server(port)
    owner = _TCPStoreOrigin()
    owner.pid, owner.rank, owner.world = os.getpid(), rank, world
    owner.server_owned, owner.verified, owner.retired = False, False, False
    owner.adopted_by = owner.store = None
    owner.listener = None
    try:
        # The FD API inherits the shared no-constructor-barrier contract. The
        # existing CPU policy and NCCL cohort agreements admit all workers.
        if rank:
            owner.store = open_bound_store(master, port, world, rank, timeout_s=timeout_s,
                                            family=socket.AF_INET, bind_host="")
        else:
            families = list(dict.fromkeys(row[0] for row in socket.getaddrinfo(master or "localhost", port,
                type=socket.SOCK_STREAM) if row[0] in (socket.AF_INET, socket.AF_INET6)))
            for family in families:
                try:
                    owner.store = open_bound_store(master, port, world, rank, timeout_s=timeout_s,
                        family=family, bind_host="::" if family == socket.AF_INET6 else "0.0.0.0",
                        register=lambda listener: setattr(owner, "listener", listener),
                        before_handoff=lambda actual: _guard_owned_server(actual) if actual != port else None)
                    break
                except OSError:
                    if owner.listener is None or owner.listener.phase != "retired":
                        raise
                    if family == families[-1]:
                        raise
            if owner.store is None:
                raise ValueError("adaptive unique profile master has no supported TCP address family")
            _verify_owned_store_endpoint(owner, timeout_s=timeout_s)
            owner.server_owned = True
        validate_store_backend(owner.store, False)
        return owner
    except BaseException as primary:
        rollback(owner, primary, owner.retire)


def _verify_owned_store_endpoint(origin, *, timeout_s):
    """A fresh independent nonce ties the configured client to the exact FD.

    The family comes from the socket we bound and handed to native code; no
    dual-stack or hostname-locality assumption is made. This is endpoint
    identity within the existing trusted Store cohort, not authentication.
    """
    from datetime import timedelta
    from torch.distributed import TCPStore

    key, value = "p1_owned_store/v1/" + secrets.token_hex(16), secrets.token_bytes(32)
    client, attempted, primary = None, False, None
    try:
        host = "::1" if origin.listener.socket.family == socket.AF_INET6 else "127.0.0.1"
        client = TCPStore(host, origin.store.port, None, False, timeout=timedelta(seconds=timeout_s),
                           use_libuv=False, wait_for_workers=False)
        attempted = True
        client.set(key, value)
        if client.get(key) != value:  # Same-connection reply fences the reply-free SET.
            raise ValueError("owned TCPStore endpoint nonce was corrupted")
        if not origin.store.check([key]) or origin.store.get(key) != value:
            raise ValueError("configured master does not reach the owned TCPStore listener")
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            if client is not None and attempted:
                client.delete_key(key)
        except BaseException as cleanup:
            if primary is not None:
                raise_failures(primary, [cleanup])
            raise
        finally:
            client = None


def validate_store_origin(origin, store, rank, world, *, verified=False):
    try:
        if type(origin) is not _TCPStoreOrigin:
            raise ValueError("adaptive unique profile refuses a borrowed Store without owned daemon/cohort provenance")
        origin.validate(store, rank, world, verified=verified)
    finally:
        store = None


class _UniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * 128)]


def _load_library(path: str, source: str) -> ctypes.CDLL:
    """An explicitly selected environment provider must load, never silently change."""
    try:
        return ctypes.CDLL(path)
    except OSError as error:
        raise RuntimeError(f"cannot load NCCL from {source}: {path!r}") from error


def _python_nccl_library() -> str | None:
    """Resolve the current interpreter's NVIDIA namespace, including virtualenv wheels."""
    parent = importlib.util.find_spec("nvidia")
    if parent is None or parent.submodule_search_locations is None:
        return None
    # NVIDIA's wheel RECORD places the runtime under nccl/lib. Inspect those
    # paths directly: a dotted spec lookup can execute package initialization
    # or require the deliberately unimported namespace parent in sys.modules.
    missing = None
    for location in parent.submodule_search_locations:
        path = Path(location) / "nccl" / "lib" / "libnccl.so.2"
        try:
            path.stat()
        except FileNotFoundError as error:
            try:
                path.parent.parent.stat()
            except FileNotFoundError:
                continue  # this namespace portion has no NCCL package
            missing = error
            continue  # namespace portions may contain headers without the library
        return str(path)
    if missing is not None:
        raise RuntimeError("active nvidia.nccl package has no lib/libnccl.so.2; repair that environment "
                           "or select P1_NCCL_LIB explicitly") from missing
    return None


def _library() -> ctypes.CDLL:
    """Load lazily; the communicator retains the returned CDLL through native retirement."""
    if os.name == "nt":
        raise RuntimeError("ProviderOne does not run tensor-parallel (NCCL) on Windows: CUDA on Windows has no "
                           "libnccl to wrap; use one GPU per process there")
    override = os.environ.get("P1_NCCL_LIB")
    if override:
        return _load_library(override, "P1_NCCL_LIB")
    packaged = _python_nccl_library()
    if packaged is not None:
        return _load_library(packaged, "the active Python environment")
    bundled = sorted(glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libnccl.so*")))
    if bundled:
        return _load_library(bundled[0], "the Torch bundle")
    candidates = []
    found = ctypes.util.find_library("nccl")
    if found:
        candidates.append(found)
    candidates += sorted(glob.glob("/usr/lib/*/libnccl.so.2"))
    last_error = None
    attempted = set()
    for path in candidates:
        if path in attempted:
            continue
        attempted.add(path)
        try:
            return ctypes.CDLL(path)
        except OSError as error:
            last_error = error
    raise RuntimeError("libnccl not found in the active environment or system (set P1_NCCL_LIB)") from last_error


class NCCL:
    # Peers that share this rank's host may exchange scheduler control frames
    # through FIFOs rendezvoused over ``store`` (providerone.cuda.control_pipes).
    control_pipes = True

    def __init__(self) -> None:
        """An empty valid owner; journal it before calling one-shot ``open``."""
        self._close_lock = threading.Lock()
        self.store = self.lib = self.device = None
        self.store_origin = None
        self._store_origin_token = object()
        self.comm = ctypes.c_void_p()
        self.closed = self.retired = False
        self._native_release_started = self._native_retired = False
        self._release_error = None
        self._opened = False
        self.native_state_slots_highwater = 0
        self.native_nofile_hard_limit = None
        self.small_gather = None  # Opt-in native path for small all-gathers (small_gather.py).
        self.small_gather_bytes = 0
        self.gather_bytes = 0     # bytes a rank that all_gather takes without NCCL (multiples of 8, 8-byte aligned)

    def bind_native_nofile(self, limit: int) -> None:
        """Native socket/vector capacity survives model drains and lower limits."""
        if type(limit) is not int or not 0 < limit < 1 << 63:
            raise ValueError("native metadata requires a finite positive hard descriptor limit")
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("native metadata binding requires an open communicator")
            if self.native_nofile_hard_limit is not None and self.native_nofile_hard_limit != limit:
                raise ValueError("the native hard descriptor limit is fixed for this communicator lifetime")
            self.native_nofile_hard_limit = limit

    def note_native_state_slots(self, count: int) -> None:
        """Keep the paid Store metadata bound across in-process model drains.

        Capacity probes only read this field. The selected count is reserved
        before warmup can grow native buckets; failed warmup does not lower it.
        """
        if type(count) is not int or not 0 < count < 1 << 63:
            raise ValueError("native State reservation requires a positive signed-63 count")
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("native State reservation requires an open communicator")
            self.native_state_slots_highwater = max(self.native_state_slots_highwater, count)

    def open(self, rank: int, world: int, master: str, port: int, *, timeout_s: float = 600,
             key: str = "p1_nccl_uid", store=None, use_libuv: bool | None = None, store_origin=None,
             row_reduce: bool = False, fp32_rows: bool = False,
             hier128: tuple[int, ...] | None = None, lines: int = 0, gather128: int = 0, half128: int = 0) -> None:
        """Acquire into a published slot; failure closes or retains that slot.

        ``row_reduce``: this communicator reduces tensor-parallel decode partials (``all_reduce_rows``), so
        it also opens the bulk row all-reduce mailbox (``P1_SMALL_ALLREDUCE_BYTES``). ``fp32_rows`` (with
        ``row_reduce``) sizes that mailbox for FP32 sums as well (``all_reduce_rows_f32``). ``hier128`` = (rows,
        dims) or (rows, dims, half_rows): on a cohort with the hierarchical all-reduce, its mailbox of 128-byte lines for that
        many FP32 partials (``all_reduce_rows_hier128``) and ``half_rows`` FP16 ones (``all_reduce_rows_hier16``;
        ``small_gather.hier128_mailbox_bytes``). ``lines`` > 0: on such a cohort, a
        mailbox of that many 16-byte lines for another module's kernel (``SmallGather.lines_boxes``). ``gather128`` > 0:
        the small all-gather's mailbox of 128-byte lines for payloads up to that many bytes, which ``all_gather`` prefers.
        ``half128`` > 0: on a cohort with the hierarchical all-reduce, a mailbox of that many 128-byte lines a parity among
        each half's ranks, for another module's kernel (``half128_call``).

        Native init writes directly into ``comm`` before Python regains control.
        The released GIL syscall cannot expose an unjournaled Python result.
        TCPStore's native provider owns its listener through reference lifetime.
        """
        acquiring = False
        try:
            with self._close_lock:
                if self.closed or self._opened:
                    raise RuntimeError("communicator open is one-shot")
                acquiring = True
                self._initialize(rank, world, master, port, timeout_s=timeout_s, key=key, store=store,
                                 use_libuv=use_libuv, store_origin=store_origin, row_reduce=row_reduce,
                                 fp32_rows=fp32_rows, hier128=hier128, lines=lines, gather128=gather128, half128=half128)
                self._opened = True
        except BaseException as error:
            if not acquiring:
                raise
            rollback(self, error, lambda: self.close(abort=True))
        finally:
            store = store_origin = None  # Failure tracebacks cannot keep a retired owned listener alive.

    def _initialize(self, rank: int, world: int, master: str, port: int, *, timeout_s: float = 600,
                    key: str = "p1_nccl_uid", store=None, use_libuv: bool | None = None, store_origin=None,
                    row_reduce: bool = False, fp32_rows: bool = False,
                    hier128: tuple[int, ...] | None = None, lines: int = 0, gather128: int = 0, half128: int = 0) -> None:
        try:
            from datetime import timedelta
            from math import isfinite

            if (type(world) is not int or not 1 <= world <= 2**31 - 1
                    or type(rank) is not int or not 0 <= rank < world
                    or type(port) is not int or not 0 <= port <= 65535 or not isinstance(master, str)):
                raise ValueError("NCCL requires integer world/rank/port ranges and a master hostname")
            if (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
                    or not isfinite(timeout_s) or timeout_s <= 0
                    or not isinstance(key, str) or not key):
                raise ValueError("NCCL requires a positive finite timeout and nonempty rendezvous key")
            if use_libuv is not None and type(use_libuv) is not bool:
                raise ValueError("use_libuv must be an explicit boolean or None for the existing default")
            if store is not None and use_libuv is False:
                validate_store_origin(store_origin, store, rank, world)  # Before NCCL or any Store mutation.
            from torch.distributed import TCPStore

            self.rank, self.world = rank, world
            self.store, self.store_origin = store, store_origin if use_libuv is False else None
            store = store_origin = None
            if self.store_origin is not None:
                self.store_origin.adopt(self._store_origin_token)  # Both journals precede fallible transfer.
            if self.store is None and use_libuv is False:
                self.store_origin = create_owned_tcp_store(rank, world, master, port, timeout_s=timeout_s)
                self.store_origin.adopt(self._store_origin_token)
                self.store = self.store_origin.store
            self.lib = _library()
            lib = self.lib
            lib.ncclGetErrorString.restype = ctypes.c_char_p
            lib.ncclGetErrorString.argtypes = [ctypes.c_int]
            lib.ncclGetUniqueId.argtypes = [ctypes.POINTER(_UniqueId)]
            lib.ncclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, _UniqueId, ctypes.c_int]
            lib.ncclAllGather.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p,
                                          ctypes.c_void_p]
            for function in (lib.ncclCommDestroy, lib.ncclCommAbort):
                function.argtypes = [ctypes.c_void_p]
                function.restype = ctypes.c_int
            if self.store is None:
                self.store = TCPStore(master, port, world, rank == 0,
                    timeout=timedelta(seconds=timeout_s), **({} if use_libuv is None else {"use_libuv": use_libuv}))
            uid = _UniqueId()
            if rank == 0:
                self._check(self.lib.ncclGetUniqueId(ctypes.byref(uid)))
                self.store.set(key, bytes(uid.internal))
            else:
                raw = self.store.get(key)
                if not isinstance(raw, bytes) or len(raw) != ctypes.sizeof(_UniqueId):
                    raise ValueError("NCCL rendezvous unique ID must contain exactly 128 bytes")
                ctypes.memmove(ctypes.addressof(uid), raw, 128)
            self.comm = ctypes.c_void_p()
            self.device = torch.device("cuda", torch.cuda.current_device())
            self._check(self.lib.ncclCommInitRank(ctypes.byref(self.comm), world, uid, rank))
            if not self.comm.value:
                raise RuntimeError("NCCL initialization returned no communicator")
            capacity = 0
            if world > 1:
                from .small_gather import configured_bulk, configured_capacity, open_small_gather

                capacity = configured_capacity()
                # Only the communicator whose decode partials use all_reduce_rows holds the bulk mailbox.
                bulk = configured_bulk(world) if capacity and row_reduce else 0
            if capacity:
                # Every rank holds the same unique ID, and each open draws a new one.
                nonce = hashlib.sha256(bytes(uid.internal)).hexdigest()[:32]
                self.small_gather = open_small_gather(self.store, key, rank, world, capacity, nonce, bulk,
                                                      bool(fp32_rows), hier128=hier128, lines=lines, gather128=gather128,
                                                      half128=half128)
                self.small_gather_bytes = capacity if self.small_gather is not None else 0
                self.gather_bytes = max(self.small_gather_bytes, gather128 if self.small_gather is not None else 0)
                if self.small_gather is None and rank == 0:
                    print("[providerone] small all-gather unavailable for this cohort's topology; using NCCL", flush=True)
        finally:
            store = store_origin = None

    def verify_store_cohort(self):
        """Use the existing communicator to agree guarded rank0 issuance."""
        origin = self.store_origin
        validate_store_origin(origin, self.store, self.rank, self.world)
        mine = torch.tensor([int(origin.server_owned), self.rank, self.world], dtype=torch.int64, device=self.device)
        received = torch.empty((self.world * 3,), dtype=torch.int64, device=self.device)
        self.all_gather(mine, received)
        rows = received.view(self.world, 3).cpu().tolist()
        if rows != [[int(rank == 0), rank, self.world] for rank in range(self.world)]:
            raise ValueError("adaptive unique profile ranks did not agree an owned rank0 TCPStore daemon")
        origin.verified = True

    def _retire_store(self):
        origin = self.store_origin
        if origin is not None:
            if origin.adopted_by is self._store_origin_token:
                origin.retire(self._store_origin_token)
            elif origin.adopted_by is None:
                origin.retire()  # A failed transfer can still leave its journal unadopted.
            elif self.comm.value:
                raise RuntimeError("native communicator lost its Store-origin ownership")
            else:
                self.store_origin = None  # A rejected second transfer never owned the existing transport.
        self.store = None

    def _check(self, code: int) -> None:
        if code != 0:
            raise RuntimeError(f"NCCL error {code}: {self.lib.ncclGetErrorString(code).decode()}")

    def all_gather(self, send: torch.Tensor, recv: torch.Tensor, used: torch.Tensor | None = None) -> None:
        """Gather contiguous CUDA tensors on this communicator's device.

        Input production must precede the device's current stream. Both storage
        allocations remain borrowed until that stream completes; callers must
        not resize/mutate/free them meanwhile. Legal in-place input is exactly
        this rank's slice of recv. Other overlapping spans are invalid. NCCL2
        selects the communicator device internally, so another current device
        on the calling thread does not change which stream is submitted.

        ``used``: INT32 [send.shape[0]], the same on every rank: of each row r of ``send`` only the first used[r] bytes, a
        multiple of 8, matter. The rest of ``recv`` may stay unwritten (128-byte lines) or be gathered as well (elsewhere).
        """
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("all_gather: communicator admission is closed")
            self._all_gather(send, recv, used)

    def all_reduce_rows(self, send: torch.Tensor, recv: torch.Tensor, bulk: bool = True) -> bool:
        """Rank-ordered FP32 sums of every rank's [rows, dims] partials, rounded once to FP16 into recv.

        The sums are bitwise what a consumer of the all-gathered partials forms (rank 0 first, then
        each rank in order, FP32) followed by one FP16 rounding. Only the small-collective path
        implements it: returns False (nothing submitted) when it is unavailable or the shape does not
        fit its mailboxes, and the caller keeps the all-gather. ``bulk=False`` keeps shapes that only the bulk
        all-reduce admits on the caller's path. Same borrowing contract as all_gather.
        """
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("all_reduce_rows: communicator admission is closed")
            small = self.small_gather
            if small is None or not _SMALL_ALLREDUCE:
                return False
            if (not isinstance(send, torch.Tensor) or not isinstance(recv, torch.Tensor) or send.ndim != 2
                    or send.dtype != torch.float32 or recv.dtype != torch.float16 or recv.shape != send.shape
                    or send.device != self.device or recv.device != self.device
                    or not send.is_contiguous() or not recv.is_contiguous()):
                raise ValueError("all_reduce_rows: contiguous FP32 [rows, dims] input and FP16 output required")
            rows, dims = send.shape
            if rows < _SMALL_ALLREDUCE_MIN_ROWS:
                return False
            a, b = send.data_ptr(), recv.data_ptr()
            bulk = bulk and rows >= _BULK_ALLREDUCE_MIN_ROWS and small.bulk_chunk_rows(rows, dims) > 0
            if not bulk and small.reduce_lines(rows, dims) == 0:
                return False
            if bulk and (a % 16 or b % 8):  # a rank-local fallback would desynchronize the cohort's calls
                raise ValueError("all_reduce_rows: bulk rows need 16-byte aligned input and 8-byte aligned output")
            if a < b + recv.numel() * 2 and b < a + send.numel() * 4:
                raise ValueError("all_reduce_rows: input and output must not overlap")
            stream = torch._C._cuda_getCurrentRawStream(self.device.index)
            if bulk:
                small.allreduce_bulk(a, b, rows, dims, stream)
            else:
                small.allreduce(a, b, rows, dims, stream)
            return True

    def all_reduce_rows_f32(self, send: torch.Tensor, recv: torch.Tensor) -> bool:
        """Rank-ordered FP32 sums of every rank's [rows, dims] partials into FP32 recv (bulk all-reduce only).

        Bitwise what a consumer of the all-gathered partials forms: rank 0 first, then each rank in order
        (FP32 adds; signed zeros and NaNs as those adds give them). Needs a communicator opened with
        ``row_reduce`` and ``fp32_rows``; returns False (nothing submitted) when the small collectives are off
        or the shape does not fit the bulk mailbox, and the caller keeps the all-gather. Row thresholds are
        the caller's. Same borrowing contract as all_gather.
        """
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("all_reduce_rows_f32: communicator admission is closed")
            small = self.small_gather
            if small is None or not _SMALL_ALLREDUCE:
                return False
            if (not isinstance(send, torch.Tensor) or not isinstance(recv, torch.Tensor) or send.ndim != 2
                    or send.dtype != torch.float32 or recv.dtype != torch.float32 or recv.shape != send.shape
                    or send.device != self.device or recv.device != self.device
                    or not send.is_contiguous() or not recv.is_contiguous()):
                raise ValueError("all_reduce_rows_f32: contiguous FP32 [rows, dims] input and output required")
            rows, dims = send.shape
            if small.bulk_chunk_rows(rows, dims, True) == 0:
                return False
            a, b = send.data_ptr(), recv.data_ptr()
            if a % 16 or b % 16:  # a rank-local fallback would desynchronize the cohort's calls
                raise ValueError("all_reduce_rows_f32: input and output must be 16-byte aligned")
            if a < b + recv.numel() * 4 and b < a + send.numel() * 4:
                raise ValueError("all_reduce_rows_f32: input and output must not overlap")
            small.allreduce_bulk_f32(a, b, rows, dims, torch._C._cuda_getCurrentRawStream(self.device.index))
            return True

    def all_reduce_rows_ll(self, send: torch.Tensor, recv: torch.Tensor) -> bool:
        """``all_reduce_rows``' low-latency row all-reduce with the size policy left to the caller (no row
        thresholds): the same sums (rank 0 first, FP32) and contract, rounded once to FP16 into an FP16 recv or
        stored unrounded into an FP32 recv (bitwise ``all_reduce_rows_f32``'s sums; phase-2 lines then carry two
        sums instead of four, so a slot needs L / 2 more lines and admits somewhat fewer rows). Returns False (nothing
        submitted) when the small collectives are off or the mailbox does not admit the shape; every rank must select
        it for the same shapes and output dtype."""
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("all_reduce_rows_ll: communicator admission is closed")
            small = self.small_gather
            if small is None or not _SMALL_ALLREDUCE:
                return False
            if (not isinstance(send, torch.Tensor) or not isinstance(recv, torch.Tensor) or send.ndim != 2
                    or send.dtype != torch.float32 or recv.dtype not in (torch.float16, torch.float32)
                    or recv.shape != send.shape or send.device != self.device or recv.device != self.device
                    or not send.is_contiguous() or not recv.is_contiguous()):
                raise ValueError("all_reduce_rows_ll: contiguous FP32 [rows, dims] input and FP16 or FP32 output "
                                 "required")
            rows, dims = send.shape
            f32 = recv.dtype == torch.float32
            if small.reduce_lines(rows, dims, f32) == 0:
                return False
            a, b = send.data_ptr(), recv.data_ptr()
            if a < b + recv.numel() * recv.element_size() and b < a + send.numel() * 4:
                raise ValueError("all_reduce_rows_ll: input and output must not overlap")
            small.allreduce(a, b, rows, dims, torch._C._cuda_getCurrentRawStream(self.device.index), f32)
            return True

    def all_reduce_rows_hier(self, send: torch.Tensor, recv: torch.Tensor, addend: torch.Tensor | None = None) -> bool:
        """``all_reduce_rows_ll``'s contract (FP16 or FP32 recv, size policy left to the caller) with the
        hierarchical all-reduce (small_gather.cu ``hier_allreduce_kernel``): three NVLink hops instead of the
        relayed four, on cohorts whose halves are fully connected and paired (``small_gather.hierarchical``). The sums
        associate as (ranks 0..h-1 in order) + (ranks h..2h-1 in order), h = world / 2, in FP32 (identical on every
        rank, not the rank-ordered sequence). ``addend``: send and addend are FP16 rows whose FP32 sum
        ``send.float() + addend.float()`` is this rank's partial (``add_halves`` fused into the all-reduce, the same
        bits). Returns False (nothing submitted) when the small collectives are off, the topology does not qualify or
        the mailbox does not admit the shape; every rank must select it for the same shapes and output dtype."""
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("all_reduce_rows_hier: communicator admission is closed")
            small = self.small_gather
            if small is None or not _SMALL_ALLREDUCE:
                return False
            inputs = (send,) if addend is None else (send, addend)
            dtype = torch.float32 if addend is None else torch.float16
            if (not all(isinstance(t, torch.Tensor) and t.ndim == 2 and t.dtype == dtype and t.shape == send.shape
                        and t.device == self.device and t.is_contiguous() for t in inputs)
                    or not isinstance(recv, torch.Tensor) or recv.dtype not in (torch.float16, torch.float32)
                    or recv.shape != send.shape or recv.device != self.device or not recv.is_contiguous()):
                raise ValueError("all_reduce_rows_hier: contiguous FP32 [rows, dims] input (FP16 with an addend) and "
                                 "FP16 or FP32 output required")
            rows, dims = send.shape
            f32 = recv.dtype == torch.float32
            if small.hier_lines(rows, dims, f32) == 0:
                return False
            b, align = recv.data_ptr(), 8 if addend is None else 4
            for t in inputs:  # a rank-local fallback would desynchronize the cohort's calls
                a = t.data_ptr()
                if a % align or b % 8:
                    raise ValueError(f"all_reduce_rows_hier: {align}-byte aligned inputs and 8-byte aligned output "
                                     "required")
                if a < b + recv.numel() * recv.element_size() and b < a + t.numel() * t.element_size():
                    raise ValueError("all_reduce_rows_hier: inputs and output must not overlap")
            small.allreduce_hier(send.data_ptr(), b, rows, dims, torch._C._cuda_getCurrentRawStream(self.device.index),
                                 f32, 0 if addend is None else addend.data_ptr())
            return True

    def _hier128_operands(self, name, send, recv, addend, weights) -> bool:
        """``all_reduce_rows_hier128``'s operand checks: False when the mailbox does not admit the shape. ``recv`` None: FP16
        sums that stay in the mailbox (``rows_hier128_call``)."""
        inputs = (send,) if addend is None else (send, addend)
        dtype = torch.float32 if addend is None else torch.float16
        stored = () if recv is None else (recv,)
        shape = (recv if stored else inputs[-1]).shape
        if (not all(isinstance(t, torch.Tensor) and t.ndim == 2 and t.dtype == dtype
                    and t.device == self.device and t.is_contiguous() for t in inputs)
                or any(not isinstance(t, torch.Tensor) or t.dtype not in (torch.float16, torch.float32)
                       or t.device != self.device or not t.is_contiguous() for t in stored)
                or inputs[-1].shape != shape
                or send.shape != (shape if weights is None else (6 * shape[0], shape[1]))):
            raise ValueError(f"{name}: contiguous FP32 [rows, dims] input (FP16 with an addend) "
                             "and FP16 or FP32 output required")
        f32 = recv is not None and recv.dtype == torch.float32
        if weights is not None and (addend is None or f32 or weights.dtype != torch.float32
                                    or weights.shape != (shape[0], 6) or weights.device != self.device
                                    or not weights.is_contiguous()):
            raise ValueError(f"{name}: weights are contiguous FP32 [rows, 6], with an addend and FP16 output")
        rows, dims = shape
        if self.small_gather.hier128_units(rows, dims, f32) == 0:
            return False
        b, align, to = 0 if recv is None else recv.data_ptr(), 16 if addend is None else 8, 16 if f32 else 8
        for t in inputs:  # a rank-local fallback would desynchronize the cohort's calls
            a = t.data_ptr()
            if a % align or b % to:
                raise ValueError(f"{name}: {align}-byte aligned inputs and {to}-byte aligned output required")
            if stored and a < b + recv.numel() * recv.element_size() and b < a + t.numel() * t.element_size():
                raise ValueError(f"{name}: inputs and output must not overlap")
        return True

    def all_reduce_rows_hier128(self, send: torch.Tensor, recv: torch.Tensor, addend: torch.Tensor | None = None,
                                weights: torch.Tensor | None = None) -> bool:
        """``all_reduce_rows_hier``'s sums (FP16 or FP32 recv, bitwise) over 128-byte lines, 120 payload bytes in each
        (small_gather.cu ``hier128_kernel``). ``addend`` as there. ``weights`` (FP32 [rows, 6], with an addend and FP16
        recv): ``send`` is FP16 [rows * 6, dims], and row t's partial the FP32 sum of its rows 6 t + k with a nonzero
        ``weights[t, k]`` (k ascending; the other rows' values are not used), then the addend's row. Returns False
        (nothing submitted) when the small collectives are off, the mailbox was not opened (``open(hier128=...)``) or
        does not admit the shape; every rank must select it for the same shapes and output dtype."""
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("all_reduce_rows_hier128: communicator admission is closed")
            small = self.small_gather
            if small is None or not _SMALL_ALLREDUCE:
                return False
            rows, dims = recv.shape
            f32 = recv.dtype == torch.float32
            if not self._hier128_operands("all_reduce_rows_hier128", send, recv, addend, weights):
                return False
            small.allreduce_hier128(send.data_ptr(), recv.data_ptr(), rows, dims,
                                    torch._C._cuda_getCurrentRawStream(self.device.index), f32,
                                    0 if addend is None else addend.data_ptr(),
                                    0 if weights is None else weights.data_ptr())
            return True

    def all_reduce_rows_hier16(self, send: torch.Tensor, recv: torch.Tensor, addend: torch.Tensor | None = None,
                               scale: float = 1.0) -> bool:
        """The FP16 sum of every rank's FP16 [rows, dims] part over the same lines, FP16 on every hop (small_gather.cu
        ``hier16_kernel``, whose header names the roundings): ``send`` is the part times ``scale`` (a power of two), or with an
        ``addend`` the part is ``send + addend`` and crosses the links times ``scale``. ``recv`` may be ``send``. Returns False
        (nothing submitted) when the small collectives are off or the mailbox was not opened for the shape
        (``open(hier128=(.., dims, half_rows))``); every rank must select it for the same shapes."""
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("all_reduce_rows_hier16: communicator admission is closed")
            small = self.small_gather
            if small is None or not _SMALL_ALLREDUCE:
                return False
            operands = (send, recv) if addend is None else (send, recv, addend)
            if not all(isinstance(t, torch.Tensor) and t.ndim == 2 and t.dtype == torch.float16 and t.shape == send.shape
                       and t.device == self.device and t.is_contiguous() and t.data_ptr() % 8 == 0 for t in operands):
                raise ValueError("all_reduce_rows_hier16: contiguous, 8-byte aligned FP16 [rows, dims] operands required")
            rows, dims = send.shape
            if small.hier16_units(rows, dims) == 0:
                return False
            a, size = recv.data_ptr(), recv.numel() * 2
            if any(t.data_ptr() != a and abs(t.data_ptr() - a) < size for t in operands):
                raise ValueError("all_reduce_rows_hier16: an input is the output or does not overlap it")
            small.allreduce_hier16(send.data_ptr(), a, rows, dims, torch._C._cuda_getCurrentRawStream(self.device.index),
                                   scale, 0 if addend is None else addend.data_ptr())
            return True

    @contextmanager
    def rows_hier128_call(self, send: torch.Tensor, addend: torch.Tensor | None = None,
                          weights: torch.Tensor | None = None):
        """``all_reduce_rows_hier128`` made by a kernel of another module (``sm70.ds41_hc``) that takes the FP16 sums from the
        mailbox itself: the call's parameters (``Hier128Params``' bytes) for exactly one launch on the current stream
        inside the context. Every rank does the same for the same call. The caller retains the operands until that launch
        completes."""
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("rows_hier128_call: communicator admission is closed")
            shape = (send if addend is None else addend).shape
            if not self._hier128_operands("rows_hier128_call", send, None, addend, weights):
                raise ValueError(f"rows_hier128_call: no FP16 sum of {list(shape)} over 128-byte lines")
            small, stream = self.small_gather, torch._C._cuda_getCurrentRawStream(self.device.index)
            capture = small.begin(stream)
            yield small.hier128_call(send.data_ptr(), *shape,
                                     0 if addend is None else addend.data_ptr(),
                                     0 if weights is None else weights.data_ptr())
            small.finish(stream, capture)

    @contextmanager
    def lines128_call(self):
        """``rows_hier128_call`` of no sum: the mailbox and routes alone, for exactly one launch that makes a call of their
        sequence with lines of its own (``sm70.ds41_hc_quarter.joined``). Every rank does the same for the same call. Only
        where the hierarchical all-reduce over 128-byte lines is open."""
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("lines128_call: communicator admission is closed")
            small, stream = self.small_gather, torch._C._cuda_getCurrentRawStream(self.device.index)
            capture = small.begin(stream)
            yield small.hier128_box()
            small.finish(stream, capture)

    @contextmanager
    def gather128_call(self):
        """The mailbox and routes of the all-gather over 128-byte lines (``Gather128Params``' bytes), lent to exactly one launch
        of another module's kernel (``sm70.ds41_indexer``) on the current stream inside the context, which makes its exchange
        there in at most ``small_gather.gather128_slot()`` lines a slot. Every rank does the same for the same call."""
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("gather128_call: communicator admission is closed")
            small, stream = self.small_gather, torch._C._cuda_getCurrentRawStream(self.device.index)
            capture = small.begin(stream)
            yield small.gather128_call()
            small.finish(stream, capture)

    @contextmanager
    def half128_call(self):
        """The mailbox of 128-byte lines among this rank's half (``Half128Params``' bytes), lent to exactly one launch of another
        module's kernel (``sm70.ds41_query``) on the current stream inside the context, which makes its exchange there. Every
        rank does the same for the same call. Only where ``small_gather.half128_slot()`` is not 0."""
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("half128_call: communicator admission is closed")
            small, stream = self.small_gather, torch._C._cuda_getCurrentRawStream(self.device.index)
            capture = small.begin(stream)
            yield small.half128_call()
            small.finish(stream, capture)

    def all_reduce_half(self, send: torch.Tensor, recv: torch.Tensor) -> bool:
        """Sum every rank's FP32 [rows, dims] partials in place, then round once to FP16 into recv.

        NCCL's sum order is its own (not rank 0 first), but every rank receives the same bytes. ``send`` is
        overwritten with the FP32 sums. Each rank moves about 2/world of the bytes the all-gather of the
        partials would receive. Returns False (nothing submitted) when the partials fit the small gather,
        whose mailboxes beat an NCCL launch there. Same borrowing contract as all_gather.
        """
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("all_reduce_half: communicator admission is closed")
            if (not isinstance(send, torch.Tensor) or not isinstance(recv, torch.Tensor) or send.ndim != 2
                    or send.dtype != torch.float32 or recv.dtype != torch.float16 or recv.shape != send.shape
                    or send.device != self.device or recv.device != self.device
                    or not send.is_contiguous() or not recv.is_contiguous()):
                raise ValueError("all_reduce_half: contiguous FP32 [rows, dims] input and FP16 output required")
            if self.small_gather is not None and send.numel() * 4 <= self.small_gather_bytes:
                return False
            a, b = send.data_ptr(), recv.data_ptr()
            if a < b + recv.numel() * 2 and b < a + send.numel() * 4:
                raise ValueError("all_reduce_half: input and output must not overlap")
            function = self.lib.ncclAllReduce
            function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_void_p]
            function.restype = ctypes.c_int
            self._check(function(a, a, send.numel(), _DTYPES[torch.float32], 0,      # ncclSum
                                 self.comm, torch._C._cuda_getCurrentRawStream(self.device.index)))
            recv.copy_(send)
            return True

    def _all_gather(self, send: torch.Tensor, recv: torch.Tensor, used: torch.Tensor | None) -> None:
        """Submit while the caller holds this communicator's lifetime lease."""
        if not isinstance(send, torch.Tensor) or not isinstance(recv, torch.Tensor):
            raise ValueError("all_gather: input and output must be CUDA tensors")
        count, dtype = send.numel(), send.dtype
        if recv.numel() != count * self.world or dtype != recv.dtype:
            raise ValueError("all_gather: recv must hold world x send of the same dtype")
        if (dtype not in _DTYPES or send.device != self.device or recv.device != self.device
                or not send.is_contiguous() or not recv.is_contiguous()):
            raise ValueError("all_gather: supported dtype and contiguous storage on the communicator's CUDA device required")
        source, destination = send.data_ptr(), recv.data_ptr()
        size = count * send.element_size()
        if (source < destination + size * self.world and destination < source + size
                and source != destination + self.rank * size):
            raise ValueError("all_gather: overlapping input must be this rank's exact receive slice")
        rows = 1
        if used is not None:
            rows = send.shape[0] if send.ndim else 0
            if (send.ndim < 2 or used.dtype != torch.int32 or used.shape != (rows,) or used.device != self.device
                    or not used.is_contiguous()):
                raise ValueError("all_gather: used must be contiguous INT32, one value for each row of a [rows, ...] input")
        stream = torch._C._cuda_getCurrentRawStream(self.device.index)
        small = self.small_gather
        if (small is not None and size and source % 8 == destination % 8 == 0
                and small.gather128_lines(rows, size // rows)):
            small.gather128(source, destination, rows, size // rows, 0 if used is None else used.data_ptr(), stream)
            return
        if small is not None and 0 < size <= self.small_gather_bytes:
            small.gather(source, destination, size, stream)
            return
        self._check(self.lib.ncclAllGather(source, destination, count, _DTYPES[dtype],
                                           self.comm, stream))

    def close(self, *, abort: bool = False) -> None:
        """Retire this owned communicator after its borrowers are quiescent.

        Callers stop graph replays and all borrowed store operations first.
        Ordinary close fences the device before destroy; failed startup/work
        aborts before fencing. Every active rank must participate in teardown.
        An entered destroy/abort pointer is never retried, even after an error
        or an interrupted return. Such an unresolved owner requires containment.
        TCPStore has native RAII lifetime; borrowed store references must retire
        before releasing this owner's final reference can close its listener.
        """
        if type(abort) is not bool:
            raise ValueError("typed communicator abort policy required")
        with self._close_lock:
            self.closed = True
            if self.retired:
                return
            if self._native_release_started and not self._native_retired:
                raise RuntimeError("native communicator retirement is unresolved; pointer cannot retry") from self._release_error
            fenced = False
            if self.comm.value and not self._native_retired:
                if not abort:
                    torch.cuda.synchronize(self.device)
                    fenced = True
                else:
                    if self.small_gather is not None:
                        self.small_gather.abort()  # Spinning small gathers exit; their outputs are undefined.
                    # Rank zero's listener departure wakes its idle peer, which
                    # then enters the same failed-operation teardown policy.
                    self._retire_store()
                release = self.lib.ncclCommAbort if abort else self.lib.ncclCommDestroy
                self._native_release_started = True
                try:
                    self._check(release(self.comm))
                except BaseException as error:
                    self._release_error = error
                    raise
                self._native_retired = True
                self.comm = ctypes.c_void_p()
            if self.device is not None and not fenced:
                torch.cuda.synchronize(self.device)
            if self.small_gather is not None:
                small, self.small_gather = self.small_gather, None
                small.release()  # After the device fence: no small gather is in flight on this rank.
            self._retire_store()
            self.retired = True

    def ready(self, label: str, *, every: float = 60.0, timeout: float = 3600.0) -> None:
        """Every rank finishes ``label`` before any goes on; a rank missing after ``timeout`` s is named."""
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("ready: communicator admission is closed")
            self._ready(label, every=every, timeout=timeout)

    def _ready(self, label: str, *, every: float, timeout: float) -> None:

        import time
        from datetime import timedelta
        from providerone.cuda.store_wait import timed_out

        self.store.set(f"p1_ready/{label}/{self.rank}", "1")
        others = [r for r in range(self.world) if r != self.rank]
        keys = [f"p1_ready/{label}/{r}" for r in others]
        interval = timedelta(seconds=every)
        started = time.monotonic()
        while True:
            try:
                self.store.wait(keys, interval)
                return
            except Exception as error:
                if not timed_out(error, keys, interval):
                    raise
            waited = time.monotonic() - started
            missing = ", ".join(str(r) for r in others)
            if waited >= timeout:
                raise RuntimeError(f"rank {self.rank} finished {label} but rank {missing} has not after "
                                   f"{waited / 60:.0f} min: check that rank's log (a CUDA extension build waiting on "
                                   "a lock names the lock there)")
            print(f"[providerone] rank {self.rank} finished {label}; waiting for rank {missing} ({waited:.0f} s)",
                  flush=True)

    def exchange(self, sends: list[torch.Tensor], recvs: list[torch.Tensor], peer: int) -> None:
        """Submit borrowed contiguous CUDA buffers; their storage survives current-stream completion.

        Admission and group submission share the communicator lifetime lease.
        Validate every buffer before entering the native group; closing may only
        retire it after caller graph/buffer borrowers have stopped.
        """
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("exchange: communicator admission is closed")
            if (len(sends) != len(recvs) or type(peer) is not int
                    or peer == self.rank or not 0 <= peer < self.world):
                raise ValueError("exchange: one receive per send, with another rank")
            for tensor in (*sends, *recvs):
                if (not isinstance(tensor, torch.Tensor) or tensor.dtype not in _DTYPES
                        or tensor.device != self.device or not tensor.is_contiguous()):
                    raise ValueError("exchange: supported contiguous tensors on the communicator's CUDA device required")
            reads = [(tensor.data_ptr(), tensor.numel() * tensor.element_size()) for tensor in sends]
            writes = [(tensor.data_ptr(), tensor.numel() * tensor.element_size()) for tensor in recvs]
            for index, (begin, size) in enumerate(writes):
                if any(size and extent and begin < other + extent and other < begin + size
                       for other, extent in [*reads, *writes[:index]]):
                    raise ValueError("exchange: receive storage must not overlap sends or other receives")
            lib = self.lib
            if not getattr(self, "_p2p", False):
                for name in ("ncclSend", "ncclRecv"):
                    getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                                                   ctypes.c_void_p, ctypes.c_void_p]
                    getattr(lib, name).restype = ctypes.c_int
                lib.ncclGroupStart.argtypes = []
                lib.ncclGroupEnd.argtypes = []
                lib.ncclGroupStart.restype = lib.ncclGroupEnd.restype = ctypes.c_int
                self._p2p = True
            stream = torch.cuda.current_stream(self.device).cuda_stream
            self._check(lib.ncclGroupStart())
            primary = None
            try:
                for send, recv in zip(sends, recvs):
                    if send.numel():
                        self._check(lib.ncclSend(send.data_ptr(), send.numel(), _DTYPES[send.dtype], peer, self.comm, stream))
                    if recv.numel():
                        self._check(lib.ncclRecv(recv.data_ptr(), recv.numel(), _DTYPES[recv.dtype], peer, self.comm, stream))
            except BaseException as error:
                primary = error
            errors = []
            try:
                self._check(lib.ncclGroupEnd())
            except BaseException as error:
                errors.append(error)
            raise_failures(primary, errors)

    def broadcast(self, tensor: torch.Tensor, root: int = 0) -> None:
        """Borrow one contiguous tensor until current-stream completion; every rank submits the same shape/type."""
        with self._close_lock:
            self._buffer(tensor)
            if type(root) is not int or not 0 <= root < self.world:
                raise ValueError("broadcast requires an in-range root rank")
            function = self.lib.ncclBroadcast
            function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            function.restype = ctypes.c_int
            self._check(function(tensor.data_ptr(), tensor.data_ptr(), tensor.numel(), _DTYPES[tensor.dtype],
                                 root, self.comm, torch.cuda.current_stream(self.device).cuda_stream))

    def _buffer(self, tensor: torch.Tensor) -> None:
        if self.closed or not self._opened:
            raise RuntimeError("communicator admission is closed")
        if (not isinstance(tensor, torch.Tensor) or tensor.device != self.device
                or tensor.dtype not in _DTYPES or not tensor.is_contiguous()):
            raise ValueError("NCCL requires supported contiguous storage on the communicator device")

    def send(self, tensor: torch.Tensor, peer: int) -> None:
        self._transfer(tensor, peer, "ncclSend")

    def recv(self, tensor: torch.Tensor, peer: int) -> None:
        self._transfer(tensor, peer, "ncclRecv")

    def _transfer(self, tensor: torch.Tensor, peer: int, name: str) -> None:
        """Point-to-point borrowed storage, matched by the peer's identical type/count and submission order."""
        with self._close_lock:
            self._buffer(tensor)
            if type(peer) is not int or not 0 <= peer < self.world or peer == self.rank:
                raise ValueError("NCCL point-to-point peer must be another valid rank")
            function = getattr(self.lib, name)
            function.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_void_p]
            function.restype = ctypes.c_int
            self._check(function(tensor.data_ptr(), tensor.numel(), _DTYPES[tensor.dtype], peer, self.comm,
                                 torch.cuda.current_stream(self.device).cuda_stream))

    def check(self) -> None:
        """Observe deferred native errors without treating successful submission as completed communication."""
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("communicator admission is closed")
            error = ctypes.c_int()
            function = self.lib.ncclCommGetAsyncError
            function.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
            function.restype = ctypes.c_int
            self._check(function(self.comm, ctypes.byref(error)))
            self._check(error.value)

    def barrier(self) -> None:
        with self._close_lock:
            if self.closed or not self._opened:
                raise RuntimeError("barrier: communicator admission is closed")
            x = torch.zeros((1,), dtype=torch.float32, device=self.device)
            y = torch.zeros((self.world,), dtype=torch.float32, device=self.device)
            self._all_gather(x, y)
            torch.cuda.synchronize(self.device)


def agree_eos(all_gather: Callable[[torch.Tensor, torch.Tensor], None], stops, *, world: int, device) -> None:
    """Exact startup stop-set agreement before any rank enters a decoder.

    All ranks gather validity/count first and take the same refusal branch;
    differing lengths never cause incompatible payload collectives. IDs cross
    the existing int64 tensor boundary only after validating their native range.
    Stop membership ignores declaration order and duplicate IDs.
    The synchronous gather callable accepts (send, receive), independently of
    whether the owner uses a Comm object or PyTorch's distributed process group.
    """
    if type(world) is not int or not 1 <= world <= 8:
        raise ValueError("EOS agreement requires one through eight participants")
    valid = (type(stops) in (tuple, list) and bool(stops)
             and all(type(value) is int and 0 <= value <= 2**63 - 1 for value in stops))
    ids = sorted(set(stops)) if valid else []
    header = torch.tensor((int(valid), len(ids)), dtype=torch.int64, device=device)
    headers = torch.empty((world * 2,), dtype=torch.int64, device=device)
    all_gather(header, headers)
    participants = headers.cpu().view(world, 2).tolist()
    if any(accepted != 1 or not 1 <= count <= 2**63 - 1 for accepted, count in participants):
        raise ValueError("a rank supplied invalid native EOS token IDs")
    if any(count != participants[0][1] for _, count in participants):
        raise RuntimeError("ranks have different effective EOS stop sets")
    source = torch.tensor(ids, dtype=torch.int64, device=device)
    gathered = torch.empty((world * len(ids),), dtype=torch.int64, device=device)
    all_gather(source, gathered)
    sets = gathered.cpu().view(world, len(ids)).tolist()
    if any(values != sets[0] for values in sets):
        raise RuntimeError("ranks have different effective EOS stop sets")


def open_comm(rank: int, world: int, master: str, port: int, *, use_libuv: bool | None = None,
              register: Callable[[NCCL], None] | None = None, **nccl) -> NCCL:
    """The NCCL communicator; P1_COMM_BACKEND, when set, must name nccl and the ranks check they agree."""

    name = os.environ.get(BACKEND_ENV, "").strip().lower()
    if name not in ("", "nccl"):
        raise ValueError(f"{BACKEND_ENV}={name!r}: expected nccl")
    if use_libuv is not None:
        nccl["use_libuv"] = use_libuv
    base = NCCL()
    try:
        if register is not None:
            register(base)  # The selected Engine owns this slot before any native acquisition.
        base.open(rank, world, master, port, **nccl)  # Native open and this result journal share idempotent close.
        store = getattr(base, "store", None)
        if store is not None and world > 1:          # every rank selects the same Store policy before its first exchange
            # Configuration agreement is not daemon attestation. Every rank
            # takes this existing CPU phase before any optional GPU collective.
            advertised = "nccl" + ("\0owned-unique-store-v1" if use_libuv is False else "")
            store.set(f"p1_comm_backend/{rank}", advertised)
            names = [store.get(f"p1_comm_backend/{r}").decode() for r in range(world)]
            if len(set(names)) > 1:
                raise RuntimeError("the ranks selected different communication or adaptive unique profile Store policies")
        if use_libuv is False:
            base.verify_store_cohort()
        return base
    except BaseException as error:
        rollback(base, error, lambda: base.close(abort=True))
    finally:
        nccl.clear()  # Each owned Store survives only through its explicit live owner after return/failure.
        store = None
