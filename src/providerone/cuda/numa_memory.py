"""Explicit NUMA-local anonymous archives and registered small host stages.

The caller supplies admitted byte grants and drains all CPU/DMA consumers before
close. Exported Tensor views retain their native mapping even after owner close.
Only owned ranges are bound; unrelated PLE mappings are never changed, and a thread
memory policy only inside interleave_thread_memory's scope, which restores it. CPU
copy workers must enter Placement.scope themselves.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import errno
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import sys
import threading
import uuid
import weakref

from providerone.cleanup import raise_failures

POLICY = "numa-local-private-anon-mbind-verified-v1"


def _ids(text):
    result = set()
    for item in text.strip().split(","):
        edges = item.split("-")
        if not 1 <= len(edges) <= 2 or any(not x.isascii() or not x.isdecimal() for x in edges):
            raise ValueError("malformed kernel CPU/node list")
        first, last = int(edges[0]), int(edges[-1])
        if first > last or last-first > 1048576:
            raise ValueError("invalid kernel CPU/node range")
        result.update(range(first, last+1))
    return result


def _gpu_uuid(value):
    return "GPU-"+str(uuid.UUID(str(value).removeprefix("GPU-")))


@dataclass(frozen=True)
class Placement:
    gpu_uuid: str
    pci_bus_id: str
    node: int
    cpus: tuple[int, ...]
    sockets: tuple[int, ...]
    page_size: int

    @property
    def receipt(self):
        return {"policy": POLICY, **asdict(self), "thread_memory_policy": "unchanged"}

    @contextmanager
    def scope(self):
        """Bind this exact OS thread, restoring its prior mask on every exit."""
        thread = threading.get_native_id()
        previous = os.sched_getaffinity(0)
        selected = set(self.cpus) & previous
        _check_allowed_node(self.node)
        if not selected:
            raise RuntimeError("GPU NUMA node has no CPUs in the caller's affinity allowance")
        os.sched_setaffinity(0, selected)
        primary = None
        try:
            yield self
            if os.sched_getaffinity(0) != selected:
                raise RuntimeError("NUMA CPU allowance changed during an owned operation")
            _check_allowed_node(self.node)
        except BaseException as error:
            primary = error
            raise
        finally:
            errors = []
            try:
                if threading.get_native_id() != thread:
                    raise RuntimeError("NUMA thread scope exited on another OS thread")
                os.sched_setaffinity(0, previous)
                if os.sched_getaffinity(0) != previous:
                    raise RuntimeError("NUMA scope could not restore its previous CPU allowance")
            except BaseException as error:
                errors.append(error)
            if errors:
                raise_failures(primary, errors)

    def probe(self):
        with self.scope():
            mapping = _native().Mapping(self.page_size, self.node)
            return _verify(mapping, self)


def _check_allowed_node(node):
    rows = Path("/proc/self/status").read_text().splitlines()
    allowed = next((line.split(":", 1)[1] for line in rows if line.startswith("Mems_allowed_list:")), None)
    if allowed is None or node not in _ids(allowed):
        raise RuntimeError("GPU NUMA node is no longer in the process memory allowance")


def discover_gpu_uuid(gpu_uuid, *, proc=Path("/proc"), sysfs=Path("/sys"), affinity=None):
    """Resolve actual CUDA identity through NVIDIA's kernel PCI inventory."""
    identity = _gpu_uuid(gpu_uuid)
    matches = []
    for file in (proc/"driver/nvidia/gpus").glob("*/information"):
        fields = dict(line.split(":", 1) for line in file.read_text().splitlines() if ":" in line)
        if _gpu_uuid(fields.get("GPU UUID", "").strip()) == identity:
            bus = fields["Bus Location"].strip().lower()
            if bus != file.parent.name.lower():
                raise ValueError("GPU UUID/PCI kernel inventory disagrees")
            matches.append(bus)
    if len(matches) != 1:
        raise RuntimeError("CUDA GPU UUID needs exactly one matching kernel PCI device")
    bus = matches[0]
    pci = sysfs/"bus/pci/devices"/bus
    node = int((pci/"numa_node").read_text())
    if node < 0 or node not in _ids((sysfs/"devices/system/node/online").read_text()):
        raise RuntimeError("GPU has no observable online host NUMA node")
    allowed = os.sched_getaffinity(0) if affinity is None else set(affinity)
    cpus = tuple(sorted(_ids((pci/"local_cpulist").read_text()) & allowed))
    status = (proc/"self/status").read_text().splitlines()
    mems = next((line.split(":", 1)[1] for line in status if line.startswith("Mems_allowed_list:")), None)
    if not cpus or mems is None or node not in _ids(mems):
        raise RuntimeError("GPU NUMA node is outside allowed CPU/memory nodes")
    sockets = tuple(sorted({int((sysfs/f"devices/system/cpu/cpu{cpu}/topology/physical_package_id").read_text())
                            for cpu in cpus}))
    return Placement(identity, bus, node, cpus, sockets, int(os.sysconf("SC_PAGE_SIZE")))


def configure_gpu_numa(device, *, torch_module=None):
    if sys.platform != "linux":
        raise RuntimeError("NUMA-local archive mode requires Linux NUMA placement APIs")
    if torch_module is None:
        import torch as torch_module
    return discover_gpu_uuid(torch_module.cuda.get_device_properties(device).uuid)


def bind_process_to_placement(placement, *, proc=Path("/proc")):
    """Restrict every thread of this process to ``placement.cpus`` (a discovered GPU node's allowed CPUs).

    A tensor-parallel rank's host threads otherwise migrate across sockets; node-local CPUs keep the
    rank's launch/collective host work next to its GPU's PCIe root. Threads started later inherit the
    mask. Thread memory policy is unchanged. The CPUs were already intersected with this process's
    allowance, so a refused mask is a fault and propagates (threads listed earlier may already be bound).
    """
    cpus = set(placement.cpus)
    for task in (proc/"self/task").iterdir():
        try:
            os.sched_setaffinity(int(task.name), cpus)
        except ProcessLookupError:
            continue  # the thread exited after the listing


RANK_NODE_ENV = "PROVIDERONE_RANK_NUMA_NODE"   # set by exec_rank_on_gpu_node: the node this rank was started on


def bind_rank_to_gpu_node(tp):
    """Run every host thread of a tensor-parallel rank on its GPU's NUMA node, unless a strict NUMA plan or
    ``exec_rank_on_gpu_node`` (tools/launch_cuda_tp.py) already placed this worker or there is a single rank.
    This in-process bind serves the other rank launchers; memory first touched before it may be remote.

    Call it right after the rank selects its device and before it starts helper threads or allocates host memory:
    later threads inherit the mask, and with the default (local) memory policy their first touches then land on
    the GPU's node, so launches, pinned staging and host-tier buffers stay off the socket interconnect.
    Unobservable topology (no Linux NVIDIA PCI inventory, no online GPU node or no allowed node-local CPU) is
    logged and leaves the threads unbound; an observed node whose allowed CPUs are refused is a fault.
    """
    if tp < 2 or any(name in os.environ for name in
                     ("PROVIDERONE_NUMA_PLAN", "PROVIDERONE_NUMA_PLAN_SHA256", "PROVIDERONE_NUMA_RANK", RANK_NODE_ENV)):
        return None
    try:
        placement = configure_gpu_numa(0)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"[providerone] rank host threads left unbound: GPU NUMA topology unavailable ({error})", flush=True)
        return None
    bind_process_to_placement(placement)
    print(f"[providerone] rank host threads bound to GPU {placement.pci_bus_id} NUMA node {placement.node} "
          f"({len(placement.cpus)} CPUs)", flush=True)
    return placement


def _driver_gpu_uuid():
    """UUID of CUDA device 0 as this process's CUDA_VISIBLE_DEVICES/CUDA_DEVICE_ORDER select it, through the
    driver API: cuInit loads the driver but creates no context."""
    import ctypes
    cuda = ctypes.CDLL("libcuda.so.1")
    device, raw = ctypes.c_int(), (ctypes.c_ubyte * 16)()
    get_uuid = getattr(cuda, "cuDeviceGetUuid_v2", None) or cuda.cuDeviceGetUuid
    for name, call in (("cuInit", lambda: cuda.cuInit(0)), ("cuDeviceGet", lambda: cuda.cuDeviceGet(ctypes.byref(device), 0)),
                       ("cuDeviceGetUuid", lambda: get_uuid(raw, device))):
        code = call()
        if code != 0:
            raise RuntimeError(f"{name} failed (CUresult {code})")
    return uuid.UUID(bytes=bytes(raw))


def exec_rank_on_gpu_node(command):
    """Start a tensor-parallel rank already bound to its GPU's NUMA node: resolve the GPU this environment selects,
    restrict this (single) thread to the node's allowed CPUs, then exec ``command``, which inherits the mask.

    Binding before exec means every page of the rank, from the interpreter and imports through the CUDA context,
    is first touched on the GPU's node (the in-process bind_rank_to_gpu_node runs only after those). The exec'd
    rank sees RANK_NODE_ENV and does not bind again. Unobservable topology is logged and the rank runs unbound.
    """
    try:
        placement = discover_gpu_uuid(_driver_gpu_uuid())
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"[providerone] rank host threads left unbound: GPU NUMA topology unavailable ({error})", flush=True)
    else:
        os.sched_setaffinity(0, placement.cpus)
        os.environ[RANK_NODE_ENV] = str(placement.node)
        print(f"[providerone] rank host threads bound to GPU {placement.pci_bus_id} NUMA node {placement.node} "
              f"({len(placement.cpus)} CPUs) before start", flush=True)
    sys.stderr.flush()
    os.execvp(command[0], command)      # PATH lookup, as subprocess.Popen and rank_placement's exec do


# Thread memory policy syscalls (glibc has no wrappers; libnuma is not required for these two calls).
_MEMPOLICY_SYSCALLS = {"x86_64": (238, 239), "aarch64": (237, 236)}     # (set_mempolicy, get_mempolicy)
_MPOL_INTERLEAVE = 3
_MPOL_F_NODE, _MPOL_F_ADDR = 1, 2
_MASK_BITS = 1024           # node mask buffer; the calls take maxnode = bits + 1 (the kernel reads maxnode - 1 bits)


@lru_cache(maxsize=1)
def _mempolicy_calls():
    import ctypes
    import platform
    numbers = _MEMPOLICY_SYSCALLS.get(platform.machine())
    if sys.platform != "linux" or numbers is None:
        return None
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return ctypes, libc, numbers


@contextmanager
def interleave_thread_memory():
    """While active, pages this OS thread allocates, including page cache it reads in, alternate over the
    process's allowed NUMA nodes; the thread's previous policy is restored on exit.

    For memory shared by ranks on several nodes (the DS41 Engram table's file pages), so its placement does not
    depend on which rank's thread touches a page first. Yields True when the policy is active; a host with one
    allowed node, or whose kernel/container refuses the call (Docker's default seccomp without CAP_SYS_NICE),
    yields False and leaves the default policy, since placement is a performance property, not a contract.
    """
    calls = _mempolicy_calls()
    status = next((line.split(":", 1)[1] for line in Path("/proc/self/status").read_text().splitlines()
                   if line.startswith("Mems_allowed_list:")), "") if calls else ""
    nodes = sorted(_ids(status)) if status.strip() else []
    if len(nodes) < 2 or max(nodes) >= _MASK_BITS:
        yield False
        return
    ctypes, libc, (set_call, get_call) = calls
    width = 8 * ctypes.sizeof(ctypes.c_ulong)
    words, maxnode = _MASK_BITS // width, ctypes.c_ulong(_MASK_BITS + 1)
    previous, previous_mask, mask = ctypes.c_int(0), (ctypes.c_ulong * words)(), (ctypes.c_ulong * words)()
    if libc.syscall(ctypes.c_long(get_call), ctypes.byref(previous), previous_mask, maxnode, None,
                    ctypes.c_ulong(0)) != 0:
        yield False
        return
    for node in nodes:
        mask[node // width] |= 1 << (node % width)
    if libc.syscall(ctypes.c_long(set_call), ctypes.c_int(_MPOL_INTERLEAVE), mask, maxnode) != 0:
        yield False
        return
    primary = None
    try:
        yield True
    except BaseException as error:
        primary = error
        raise
    finally:
        if libc.syscall(ctypes.c_long(set_call), previous, previous_mask, maxnode) != 0:
            raise_failures(primary, [OSError(ctypes.get_errno(), "restoring the thread NUMA memory policy failed")])


def sample_page_nodes(address, length, *, samples=4096):
    """Count which NUMA node backs ``samples`` resident pages of a mapping, one at a seeded random page of each of
    ``samples`` equal strata (get_mempolicy with MPOL_F_NODE|MPOL_F_ADDR: no page-table walk of the whole range;
    interleaved placement alternates page by page, so a fixed stride would alias to one node). Returns
    {node: pages}, or None when the query is unavailable."""
    import random

    calls = _mempolicy_calls()
    if calls is None or length <= 0:
        return None
    ctypes, libc, (_, get_call) = calls
    page = os.sysconf("SC_PAGE_SIZE")
    pages = max(1, length // page)
    count, pick = min(samples, pages), random.Random(0)
    counts, node = {}, ctypes.c_int(-1)
    for i in range(count):
        at = address + pick.randrange(i * pages // count, (i + 1) * pages // count) * page
        if libc.syscall(ctypes.c_long(get_call), ctypes.byref(node), None, ctypes.c_ulong(0), ctypes.c_void_p(at),
                        ctypes.c_ulong(_MPOL_F_NODE | _MPOL_F_ADDR)) != 0:
            return None
        counts[node.value] = counts.get(node.value, 0) + 1
    return counts


def backing_bytes(size, *, page_size=None):
    if type(size) is not int or size < 0:
        raise ValueError("host byte extent must be a nonnegative integer")
    page = int(os.sysconf("SC_PAGE_SIZE")) if page_size is None else page_size
    if type(page) is not int or page <= 0:
        raise ValueError("host page size must be a positive integer")
    return ((size+page-1)//page)*page+2*page if size else 0


@lru_cache(maxsize=1)
def _native():
    import torch
    from .build import load_cpu
    from .sm70.source_cache import stage_sources

    source = Path(__file__).with_suffix(".cpp")
    key = hashlib.sha256(source.read_bytes()+str(torch.__version__).encode()).hexdigest()[:20]
    staged = stage_sources([source], source_root=source.parent)
    return load_cpu("tf_host_numa_"+key, staged, with_cuda=False, extra_cflags=["-O2"], verbose=False)


def _proc_nodes(mapping):
    start, stop = mapping.address, mapping.address+mapping.extent
    spans = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        bounds = line.split(None, 1)[0].split("-")
        if int(bounds[0], 16) == start and int(bounds[1], 16) == stop:
            spans.append(line)
    if len(spans) != 1:
        raise RuntimeError("NUMA placement proof requires its dedicated guarded VMA")
    for line in Path("/proc/self/numa_maps").read_text().splitlines():
        fields = line.split()
        if int(fields[0], 16) == start:
            return {int(key[1:]): int(value) for token in fields[1:] if "=" in token
                    for key, value in [token.split("=", 1)] if key.startswith("N") and key[1:].isdecimal()}
    raise RuntimeError("owned NUMA mapping is absent from numa_maps")


def _verify(mapping, placement):
    method, unavailable = "move_pages-self-query", None
    try:
        nodes = mapping.nodes()
    except OSError as error:
        if error.errno not in (errno.EPERM, errno.EACCES, errno.ENOSYS):
            raise
        method, unavailable = "guarded-vma-numa_maps", error.errno
        nodes = _proc_nodes(mapping)
    pages = mapping.extent//placement.page_size
    if nodes != {placement.node: pages}:
        raise RuntimeError(f"host pages are not entirely on GPU NUMA node {placement.node}: {nodes}")
    return {"method": method, "query_unavailable_errno": unavailable, "pages": pages,
            "node_pages": nodes, "extent_bytes": mapping.extent, "verified": True}


class OwnedHostBuffer:
    """Factory-owned range; close requires all DMA and CPU consumers quiescent."""

    def _initialize(self, allocator, shape, dtype, pinned, tag):
        import torch

        self.tensor = self._mapping = self._pin = None
        self._closed = False
        self._allocator = weakref.ref(allocator)
        self.receipt = {"placement": allocator.target.receipt, "shape": list(shape), "dtype": str(dtype),
                        "pinned": pinned, "tag": str(tag)[:160],
                        "mapping": "MAP_PRIVATE|MAP_ANONYMOUS", "bind_mode": 32770,
                        "bind_flags": 0, "write_first_touch": True}
        count = math.prod(shape)
        size = count*torch.empty((), dtype=dtype, device="meta").element_size()
        with allocator.target.scope():
            if size:
                self._mapping = _native().Mapping(size, allocator.target.node, allocator._budget)
                self.tensor = torch.frombuffer(self._mapping, dtype=dtype, count=count).view(shape)
                self.receipt["before_pin"] = _verify(self._mapping, allocator.target)
                if pinned:
                    from .expert_pin import _native as registration
                    native = registration()
                    pages = torch.frombuffer(self._mapping, dtype=torch.uint8)
                    self._pin = native.Registration(pages)
                    code = self._pin.pin()
                    if code:
                        raise RuntimeError(f"NUMA-local host registration failed: {native.error_text(code)}")
                    self.receipt["cuda_runtime"] = native.runtime_info()
                    self.receipt["after_pin"] = _verify(self._mapping, allocator.target)
                    if not self.tensor.is_pinned():
                        raise RuntimeError("registered NUMA stage is not visible as pinned to the loaded CUDA runtime")
            else:
                self.tensor = torch.empty(shape, dtype=dtype, device="cpu")
        self.receipt.update(payload_bytes=size, backing_bytes=backing_bytes(size, page_size=allocator.target.page_size))

    def close(self):
        if self._closed:
            return
        if self._pin is not None:
            code = self._pin.close()
            if code:
                from .expert_pin import PinCleanupError
                raise PinCleanupError(self, code)
        self._pin_charge = 0
        self._pin = self.tensor = self._mapping = None
        self._closed = True
        allocator = self._allocator() if hasattr(self, "_allocator") else None
        if allocator is not None:
            allocator._retired(self)


class HostAllocator:
    """One rank's explicit admitted budget; all partial owners stay journaled."""

    def __init__(self, target, *, byte_limit, pinned_limit):
        if type(target) is not Placement or any(type(n) is not int or n < 0 for n in (byte_limit, pinned_limit)):
            raise ValueError("host allocator needs an immutable placement and explicit nonnegative byte grants")
        self.target, self.byte_limit, self.pinned_limit = target, byte_limit, pinned_limit
        self._budget = _native().Budget(byte_limit)
        self.buffers = []
        self._lock = threading.RLock()
        self._failure = None
        self._closed = False

    def __call__(self, shape, dtype, *, pinned=False, tag=""):
        import torch

        if (not isinstance(shape, (tuple, list)) or any(type(n) is not int or n < 0 for n in shape)
                or type(pinned) is not bool):
            raise ValueError("host tensor needs nonnegative integer dimensions and an explicit pinned flag")
        size = math.prod(shape)*torch.empty((), dtype=dtype, device="meta").element_size()
        charge = backing_bytes(size, page_size=self.target.page_size)
        pin = max(0, charge-2*self.target.page_size) if pinned and size else 0
        with self._lock:
            if self._closed or self._failure is not None:
                raise RuntimeError("host allocation session is closed or failed")
            if charge > self.byte_limit-self.used or pin > self.pinned_limit-self.pinned:
                raise MemoryError("NUMA host allocation exceeds its admitted archive/staging grant")
            owner = object.__new__(OwnedHostBuffer)
            self.buffers.append(owner)  # journal before mmap, registration or publication can succeed
            owner.tensor = owner._mapping = owner._pin = None
            owner._closed = False
            owner._pin_charge = pin
            try:
                owner._initialize(self, shape, dtype, pinned, tag)
            except BaseException as error:
                self._failure = error
                raise
            return owner

    @property
    def used(self):
        return self._budget.held

    @property
    def pinned(self):
        return sum(owner._pin_charge for owner in self.buffers)

    def _retired(self, owner):
        with self._lock:
            self.buffers = [item for item in self.buffers if item is not owner]

    @property
    def receipt(self):
        return {"policy": POLICY, "placement": self.target.receipt, "grant_bytes": self.byte_limit,
                "pinned_grant_bytes": self.pinned_limit, "charged_bytes": self.used,
                "pinned_extent_bytes": self.pinned, "allocations": [buffer.receipt for buffer in self.buffers
                                                                    if hasattr(buffer, "receipt")]}

    def close(self):
        with self._lock:
            self._closed = True
            errors = []
            for owner in reversed(tuple(self.buffers)):
                try:
                    owner.close()
                except BaseException as error:
                    errors.append(error)
            raise_failures(None, errors)


def node_memory_snapshot(node):
    """Raw kernel node counters; caller owns grants/reserve/reclaim policy."""
    if type(node) is not int or node < 0:
        raise ValueError("NUMA memory snapshot requires a nonnegative node")
    wanted = {"MemTotal", "MemFree", "FilePages", "Active(file)", "Inactive(file)",
              "Dirty", "Writeback", "Unevictable", "Mlocked", "Shmem"}
    counters = {}
    for line in Path(f"/sys/devices/system/node/node{node}/meminfo").read_text().splitlines():
        fields = line.split()
        if len(fields) == 5 and fields[:2] == ["Node", str(node)] and fields[2].endswith(":"):
            key = fields[2][:-1]
            if key in wanted:
                if not fields[3].isdecimal() or fields[4] != "kB" or key in counters:
                    raise ValueError("invalid NUMA memory counter")
                counters[key] = int(fields[3])*1024
    if set(counters) != wanted:
        raise RuntimeError("NUMA node memory counters cannot establish the required allowance")
    return {"node": node, "counters": counters, "snapshot_is_reservation": False}


def verify_node_grants(rows, allowances):
    """Validate a common rank packet against explicit parent-owned grants."""
    if not isinstance(allowances, dict) or any(type(k) is not int or k < 0 or type(v) is not int or v < 0
                                              for k, v in allowances.items()):
        raise ValueError("NUMA node allowances must contain nonnegative integer bytes")
    totals, ranks = {}, set()
    for row in rows:
        rank, node, size = (row[key] for key in ("rank", "node", "bytes"))
        if (any(type(n) is not int or n < 0 for n in (rank, node, size)) or rank in ranks
                or node not in allowances):
            raise ValueError("NUMA rank budget packet is malformed")
        ranks.add(rank)
        totals[node] = totals.get(node, 0)+size
    result = [{"node": node, "requested_bytes": size, "allowance_bytes": allowances[node]}
              for node, size in sorted(totals.items())]
    if any(row["requested_bytes"] > row["allowance_bytes"] for row in result):
        raise MemoryError("rank archives and stages exceed a GPU-local NUMA node allowance")
    return {"nodes": result, "admitted": True, "snapshot_is_reservation": False}


if __name__ == "__main__":       # python -m providerone.cuda.numa_memory -- COMMAND...: exec_rank_on_gpu_node
    if len(sys.argv) < 3 or sys.argv[1] != "--":
        raise SystemExit("usage: python -m providerone.cuda.numa_memory -- COMMAND [ARG...]")
    exec_rank_on_gpu_node(sys.argv[2:])
