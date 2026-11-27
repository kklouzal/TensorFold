"""Optional rank-owner allocator samples for the existing Gemma pressure witness."""

from collections import Counter
import json
import os
from pathlib import Path
import stat
from time import monotonic_ns


TORCH_GIT = "05adb434bd30d298eb408a72420b0496ee05f8e3"
PHASES = ("post_reservation_retirement", "post_prefix", "before_mixed", "late_prefill")
BOUNDARIES = PHASES[:2]
CHUNK = 1024
LATE_START = 260096
KNOWN_STATES = {"active_allocated", "active_awaiting_free", "inactive"}
OPTIONAL_ERRORS = (AttributeError, KeyError, TypeError, ValueError, RuntimeError)


def nonnegative(value):
    return value if type(value) is int and value >= 0 else None


def graph_pool(engine):
    graphs = [shape.graph for shape in engine.shapes.values() if shape.graph is not None]
    pools = {tuple(graph.pool()) for graph in graphs}
    if any(len(pool) != 2 or not any(pool) or any(nonnegative(i) is None for i in pool) for pool in pools):
        raise ValueError("invalid private graph pool")
    return len(graphs), [list(pool) for pool in sorted(pools)]


def block_pending(segment):
    """Only call a byte pending when the native block supplies that state."""
    blocks = segment.get("blocks")
    if type(blocks) is not list:
        return None
    totals = Counter()
    for block in blocks:
        if not isinstance(block, dict):
            return None
        size = nonnegative(block.get("size"))
        state = block.get("state")
        if size is None or state not in KNOWN_STATES:
            return None
        totals[state] += size
    if (sum(totals.values()) != segment["total_size"]
            or totals["active_allocated"] != segment["allocated_size"]
            or totals["active_allocated"] + totals["active_awaiting_free"] != segment["active_size"]):
        return None
    return totals["active_awaiting_free"]


def segment_totals(segments, device, reserved, allocated):
    pools = {}
    for segment in segments:
        if segment["device"] != device:
            continue
        pool = tuple(segment["segment_pool_id"])
        size, live, active = (nonnegative(segment[key]) for key in ("total_size", "allocated_size", "active_size"))
        if (len(pool) != 2 or any(nonnegative(item) is None for item in pool)
                or None in (size, live, active) or not live <= active <= size):
            raise ValueError("unexpected native segment schema")
        row = pools.setdefault(pool, {
            "pool_id": list(pool), "reserved_bytes": 0, "allocated_bytes": 0, "active_bytes": 0,
            "wholly_inactive_segment_bytes": 0, "inactive_in_live_segment_bytes": 0, "pending_free_bytes": 0,
        })
        row["reserved_bytes"] += size
        row["allocated_bytes"] += live
        row["active_bytes"] += active
        field = "inactive_in_live_segment_bytes" if active else "wholly_inactive_segment_bytes"
        row[field] += size - active
        pending = block_pending(segment)
        if pending is None:
            row["pending_free_bytes"] = None
        elif row["pending_free_bytes"] is not None:
            row["pending_free_bytes"] += pending
    snapshot_reserved = sum(row["reserved_bytes"] for row in pools.values())
    snapshot_allocated = sum(row["allocated_bytes"] for row in pools.values())
    if (snapshot_reserved, snapshot_allocated) != (reserved, allocated):
        raise ValueError("snapshot and live counters differ")
    return [pools[pool] for pool in sorted(pools)]


def optional_snapshot(cuda, device, reserved, allocated, unavailable):
    try:
        index = device.index if device.index is not None else cuda.current_device()
        rows = segment_totals(cuda.memory_snapshot(include_traces=False), index, reserved, allocated)
    except OPTIONAL_ERRORS:
        unavailable.append("native segment details unavailable or inconsistent")
        return None, None
    try:
        pools = cuda.memory.memory_stats_as_nested_dict(device)["reserved_bytes_by_private_pools"]
        if not isinstance(pools, dict):
            raise ValueError("wrong native private pool schema")
        private_reserved = {tuple(row["pool_id"]): row["reserved_bytes"] for row in rows if any(row["pool_id"])}
        if private_reserved.keys() - pools.keys():
            raise ValueError("snapshot names an unknown private pool")
        peaks = []
        for pool, sizes in sorted(pools.items()):
            if type(pool) is not tuple or len(pool) != 2 or not any(pool) or any(nonnegative(i) is None for i in pool):
                raise ValueError("invalid private pool identifier")
            value = sizes["all"]
            current, peak = nonnegative(value["current"]), nonnegative(value["peak"])
            if current != private_reserved.get(pool, 0) or peak is None or peak < current:
                raise ValueError("native private pool counters changed")
            peaks.append({"pool_id": list(pool), "reserved_bytes": current, "peak_reserved_bytes": peak})
    except OPTIONAL_ERRORS:
        unavailable.append("native private pool peaks unavailable or inconsistent")
        peaks = None
    if any(row["pending_free_bytes"] is None for row in rows):
        unavailable.append("native pending-free block state unavailable")
    return rows, peaks


def observe_allocator(torch, engine):
    """Sample the owner's allocator without a device fence or cache mutation."""
    cuda, device = torch.cuda, engine.target.device
    free, total = cuda.mem_get_info(device)
    allocated, reserved = cuda.memory_allocated(device), cuda.memory_reserved(device)
    if any(nonnegative(value) is None for value in (free, total, allocated, reserved)) or not (
            free <= total and allocated <= reserved <= total):
        raise ValueError("inconsistent shallow allocator counters")
    unavailable = []
    try:
        native = cuda.memory.get_allocator_backend()
    except OPTIONAL_ERRORS:
        native = None
    try:
        count, graph_ids = graph_pool(engine)
    except OPTIONAL_ERRORS:
        count, graph_ids = None, None
        unavailable.append("graph pool identity unavailable")
    pinned = (native, torch.version.git_version, torch.version.cuda) == ("native", TORCH_GIT, "12.9")
    stats = {}
    if pinned:
        try:
            stats = cuda.memory_stats(device)
        except OPTIONAL_ERRORS:
            pass
    selectors = {
        "allocated_peak_bytes": "allocated_bytes.all.peak", "reserved_peak_bytes": "reserved_bytes.all.peak",
        "active_bytes": "active_bytes.all.current", "inactive_split_bytes": "inactive_split_bytes.all.current",
        "inactive_split_peak_bytes": "inactive_split_bytes.all.peak", "allocation_retries": "num_alloc_retries",
        "ooms": "num_ooms",
    }
    if not isinstance(stats, dict):
        stats = {}
    details = {key: nonnegative(stats.get(field)) for key, field in selectors.items()}
    if any(value is None for value in details.values()):
        unavailable.append("one or more native allocator counters unavailable")
    distribution, peaks = None, None
    if pinned:
        distribution, peaks = optional_snapshot(cuda, device, reserved, allocated, unavailable)
    else:
        unavailable.append("segment accounting requires the pinned native allocator")
    return {"driver_free_bytes": free, "driver_total_bytes": total, "allocated_bytes": allocated,
            "reserved_bytes": reserved, "allocator_backend": native, "graph_count": count,
            "graph_pool_ids": graph_ids, "counters": details, "segments_by_pool": distribution,
            "private_pool_peaks": peaks, "unavailable": unavailable}


def mark_boundary(folder, phase):
    if phase not in BOUNDARIES:
        raise ValueError("invalid owner boundary")
    path = folder / f"{phase}.ready"
    pending = path.with_suffix(".part")
    if os.path.lexists(path):
        raise FileExistsError(path)
    with pending.open("x") as stream:
        stream.write(phase + "\n")
    pending.rename(path)


def drive(witness, tape, mixed, boundaries):
    """Use the pressure holder's existing client workload and actual idle gates."""
    reserved = witness.reserved(tape)
    mark_boundary(boundaries, BOUNDARIES[0])  # reserved() waits for true idle.
    prefix = witness.prefix(tape)
    witness.idle()  # prefix() can return before its last retirement.
    mark_boundary(boundaries, BOUNDARIES[1])
    return {"reserved": reserved, "prefix": prefix, "late": mixed(witness, tape)}


def boundary_ready(folder, phase):
    path = folder / f"{phase}.ready"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return False
    with os.fdopen(fd, "rb") as stream:
        entry = os.fstat(stream.fileno())
        expected = (phase + "\n").encode()
        if (not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1 or entry.st_size != len(expected)
                or stream.read(len(expected) + 1) != expected):
            raise ValueError("unowned pressure boundary")
    return True


class RankProbe:
    def __init__(self, torch, boundaries, out):
        self.torch = torch
        self.boundaries, self.out = boundaries, out
        self.index = 0
        self.long_slot = None

    def sample(self, engine, operator, a, b, c):
        phase = PHASES[self.index]
        try:
            memory = observe_allocator(self.torch, engine)
        except OPTIONAL_ERRORS:
            memory = None
        batch = engine._ring_witness.get("last_batch")
        receipt = {"phase": phase, "index": self.index, "rank": engine.rank, "operator": operator,
                   "command_args": [a, b, c], "side": "after" if phase == "late_prefill" else "before",
                   "read_monotonic_ns": monotonic_ns(), "last_decode_peers": None if batch is None else len(batch),
                   "memory": memory, "status": "unavailable" if memory is None else "observed"}
        path = self.out / f"rank-{engine.rank}.allocator-{phase}.json"
        with path.open("x") as file:
            json.dump(receipt, file, allow_nan=False, sort_keys=True)
            file.write("\n")
        self.index += 1

    def before(self, engine, operator, slot, cursor, rows):
        if self.index == 0 and boundary_ready(self.boundaries, BOUNDARIES[1]):
            raise ValueError("post-reservation readpoint was missed")
        if self.index < len(BOUNDARIES) and boundary_ready(self.boundaries, PHASES[self.index]):
            self.sample(engine, operator, slot, cursor, rows)
        if self.index == 2 and operator == "OP_FORWARD" and cursor == 0 and rows == CHUNK:
            self.sample(engine, operator, slot, cursor, rows)
            self.long_slot = slot

    def after(self, engine, operator, slot, cursor, rows):
        if (self.index == 3 and operator == "OP_FORWARD" and cursor == LATE_START and rows == CHUNK
                and slot == self.long_slot == engine._ring_witness.get("late_slot")):
            self.sample(engine, operator, slot, cursor, rows)


def install_rank_probe(cls, ops, torch, boundaries, out):
    """Wrap the already installed exact fixture, leaving its invocation and errors intact."""
    probe = RankProbe(torch, boundaries, out)
    original = cls._run
    names = {getattr(ops, name): name for name in ("OP_FORWARD", "OP_BATCH", "OP_ATTACH", "OP_HRESTORE",
                                                   "OP_RESTORE", "OP_SNAP", "OP_DROP", "OP_GROW", "OP_DETACH",
                                                   "OP_HSPILL", "OP_LAYERS") if hasattr(ops, name)}
    failed = False

    def observe(callback, engine, name, a, b, c):
        nonlocal failed
        try:
            callback(engine, name, a, b, c)
        except (OSError, ValueError):
            failed = True  # Missing or incomplete readpoints remain explicit at collection.

    def run(engine, op, a, b, c, d, ids):
        name = names.get(op)
        ready = not failed and name is not None and hasattr(engine, "_ring_witness")
        if ready:
            observe(probe.before, engine, name, a, b, c)
        result = original(engine, op, a, b, c, d, ids)
        if ready and not failed:
            observe(probe.after, engine, name, a, b, c)
        return result

    cls._run = run


def collect(out, ranks=range(8)):
    """Read optional diagnostics without fabricating any absent rank or phase."""
    observed = []
    incomplete = []
    for rank in ranks:
        upper = 0
        for index, phase in enumerate(PHASES):
            path = out / f"rank-{rank}.allocator-{phase}.json"
            try:
                descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(descriptor, "rb") as file:
                    receipt = os.fstat(file.fileno())
                    if not stat.S_ISREG(receipt.st_mode) or receipt.st_nlink != 1 or not 0 < receipt.st_size <= 65536:
                        raise ValueError("invalid pressure diagnostic extent")
                    raw = file.read(65537)
                if len(raw) != receipt.st_size:
                    raise ValueError("truncated pressure diagnostic")
                row = json.loads(raw)
                clock = row["read_monotonic_ns"]
                if ((row["rank"], row["index"], row["phase"]) != (rank, index, phase)
                        or type(row["rank"]) is not int or type(row["index"]) is not int
                        or type(clock) is not int or not upper < clock
                        or row["status"] != "observed" or not isinstance(row["memory"], dict)):
                    raise ValueError("mismatched or unavailable readpoint")
                upper = clock
                observed.append(row)
            except (OSError, ValueError, KeyError, TypeError):
                incomplete.append({"rank": rank, "phase": phase})
    return {"scope": "untimed Gemma allocator pressure diagnostic", "complete": not incomplete,
            "readpoints": observed, "unavailable_readpoints": incomplete}
