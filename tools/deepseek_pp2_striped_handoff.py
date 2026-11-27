"""Opt-in component for the serialized DeepSeek FP32 HC PP2 handoff."""

from argparse import ArgumentParser
from csv import reader
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import runpy
from statistics import median
import subprocess
from time import monotonic_ns
from uuid import UUID


ROWS = (1, 2, 4, 8, 16)
STATE = (4, 5120)
PAIRS = ((0, 4), (1, 5), (2, 6), (3, 7))
ORDER = ("direct", "striped", "striped", "direct")
PROFILES = (("isolated", 1), ("steady_burst", 64))
WARMUPS = 16
BLOCKS = 12
MAILBOX = 262144
PROBE_SHA = "194af89428d144c2713bedb4200c1245237d6be795bbf357de1127aaedc7c178"
SOURCE_SHA = "9e9345c06fddee9d32e22497b41e37b7fc9dfb5d81015f6ed97978c40fbd0204"
SOURCE_COMMIT = "c56f562f6518543cc42ba77dd726cda5d100ed4b"
SCREEN_SHA = "3eb7f6c620ec6999b84557d5598372779ba4feb921f6654f85dbdbeb6ad053a7"


def describe():
    return {"source": SOURCE_COMMIT, "screen_sha256": SCREEN_SHA,
            "pairs": PAIRS, "roles": ORDER, "warmups": WARMUPS, "blocks": BLOCKS,
            "profiles": dict(PROFILES), "stage_b_gather_policy_bytes": MAILBOX,
            "shapes": [{"shape": [rows, *STATE], "direct_bytes_per_pair": rows * 4 * 5120 * 4,
                        "stripe_bytes_per_pair": rows * 5120 * 4} for rows in ROWS],
            "scope": "model-free serialized isolated transfer and steady burst"}


def scripts(directory):
    for name, expected in (("probe.py", PROBE_SHA), ("source.json", SOURCE_SHA)):
        path = directory / name
        if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"incorrect transport authority member: {name}")
    return runpy.run_path(str(directory / "probe.py"))


def patterns(rows, block, device):
    import torch

    # Different finite words by coordinate, stripe and block. Include signed
    # zero and subnormal controls without any FP32 arithmetic in the transport.
    elements = rows * 4 * 5120
    words = torch.arange(elements, dtype=torch.int32, device=device)
    words.add_(0x3F000000 + block * 0x8000)
    words[2::7].bitwise_xor_(-0x80000000)
    stride = elements // 4
    words[::stride] = 1
    words[1::stride] = 0
    words[2::stride] = -0x80000000
    return words.view(torch.float32).view(rows, *STATE)


def allocate(rows, rank, world, stage):
    import torch

    source = torch.empty((rows, *STATE), dtype=torch.float32, device=world.device)
    peer = rank + 4 if rank < 4 else rank - 4
    length = source.numel() // 4
    flat = source.view(-1)
    stripe = flat[(rank % 4) * length:(rank % 4 + 1) * length]
    if rank < 4:
        return source, {
            "direct": ("nccl-send", lambda: world.send(source, peer), ()),
            "striped": ("nccl-send", lambda: world.send(stripe, peer), ()),
        }
    direct = torch.empty_like(source)
    incoming = torch.empty_like(stripe)
    rebuilt = torch.empty_like(source)
    parts = rebuilt.view(4, length)
    assert len({item.data_ptr() for item in (source, direct, incoming, rebuilt)}) == 4

    def striped():
        world.recv(incoming, peer)
        # Both operations borrow their buffers on the same current stream.
        # Appending the gather after the receive is the actual dependency.
        stage.all_gather(incoming, parts)

    path = "small-fp32-gather" if stage.small_gather is not None and incoming.nbytes <= stage.small_gather_bytes \
        else "nccl-fp32-gather"
    return source, {"direct": ("nccl-recv", lambda: world.recv(direct, peer), (direct,)),
                    "striped": ("nccl-recv+" + path, striped, (incoming, rebuilt))}


def check(rank, arm, source, expected, results):
    import torch

    def same(a, b):
        return torch.equal(a.view(torch.int32), b.view(torch.int32))

    assert same(source, expected), f"rank {rank}: source changed"
    if rank >= 4:
        assert same(results[-1], expected), f"rank {rank}: {arm} reconstructed different bits"
        if arm == "striped":
            shard = expected.view(4, -1)[rank - 4]
            assert same(results[0], shard), f"rank {rank}: wrong ordered incoming stripe"


def measure(rank, world, stage, barrier):
    import torch

    stream = torch.cuda.Stream(device=world.device)
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    records = []
    with torch.cuda.stream(stream):
        for rows in ROWS:
            source, paths = allocate(rows, rank, world, stage)
            for block in range(BLOCKS):
                expected = patterns(rows, block, world.device)
                source.copy_(expected)
                for visit, arm in enumerate(ORDER):
                    path, step, results = paths[arm]
                    for result in results:
                        result.fill_(float("nan"))
                    stream.synchronize()
                    barrier.wait()
                    for _ in range(WARMUPS):
                        step()
                    stream.synchronize()
                    check(rank, arm, source, expected, results)
                    for mode, count in PROFILES:
                        for result in results:
                            result.fill_(float("nan"))
                        stream.synchronize()
                        barrier.wait()
                        begin = monotonic_ns()
                        start.record(stream)
                        for _ in range(count):
                            step()
                        stop.record(stream)
                        stop.synchronize()
                        end = monotonic_ns()
                        device_us = start.elapsed_time(stop) * 1000 / count
                        assert isfinite(device_us) and device_us > 0 and end > begin
                        check(rank, arm, source, expected, results)
                        records.append({"rows": rows, "block": block, "visit": visit, "role": arm, "profile": mode,
                                        "ops": count, "path": path, "start_ns": begin, "end_ns": end,
                                        "device_us_per_op": device_us, "checked": True})
                        barrier.wait()
                world.check()
                stage.check()
            # No reuse of the rank's send view, stripe or full receive storage
            # until the last consumer and all recorded completions are done.
            stream.synchronize()
            del source, paths, expected, step, results
    return records


def library(comm):
    import ctypes

    value = ctypes.c_int()
    version = comm.lib.ncclGetVersion
    version.argtypes = [ctypes.POINTER(ctypes.c_int)]
    version.restype = ctypes.c_int
    comm._check(version(ctypes.byref(value)))
    assert value.value > 0
    return {"version": value.value, "loader_path": str(comm.lib._name)}


def direct_peer_witness(rank, world, barrier):
    """Check one full-width direct packet per pair, after all timed work."""
    import torch

    sender = rank % 4
    peer = rank + 4 if rank < 4 else rank - 4
    expected = torch.arange(STATE[0] * STATE[1], dtype=torch.int32, device=world.device)
    expected.add_(0x3F000000 + (sender << 16))
    wire = expected.view(torch.float32) if rank < 4 else torch.full_like(expected, -1).view(torch.float32)
    stream = torch.cuda.current_stream(world.device)
    stream.synchronize()
    barrier.wait()
    if rank < 4:
        world.send(wire, peer)
    else:
        world.recv(wire, peer)
    stream.synchronize()
    if rank >= 4 and not torch.equal(wire.view(torch.int32), expected):
        raise ValueError(f"rank {rank}: direct handoff from rank {peer} did not deliver its distinct packet")
    return {"sender": sender, "receiver": sender + 4, "bytes": wire.nbytes, "checked_receive": rank >= 4}


def worker(rank, port, barrier, directory):
    import torch
    from tensorfold.cleanup import finish, raise_failures
    from tensorfold.cuda.comm import open_comm

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    world = stage = None
    try:
        world = open_comm(rank, 8, "127.0.0.1", port, backend="nccl", timeout_s=180,
                          row_reduce=True, fp32_rows=True)
        stage = open_comm(rank % 4, 4, "127.0.0.1", port + 1 + rank // 4, backend="nccl", timeout_s=180,
                          row_reduce=True, fp32_rows=True)
        backend = library(world)
        assert backend == library(stage)
        samples = measure(rank, world, stage, barrier)
        peer_proof = direct_peer_witness(rank, world, barrier)
        barrier.wait()
    except BaseException as primary:
        try:
            finish([lambda comm=comm: comm.close(abort=True) for comm in (stage, world) if comm is not None])
        except BaseException as error:
            raise_failures(primary, [error])
        raise
    else:
        finish((stage.close, world.close))
    write(directory / f"rank-{rank}.json", {"rank": rank, "pid": os.getpid(), "samples": samples, "nccl": backend,
                                            "direct_peer_witness": peer_proof})


def selection(rows, role, paths):
    if len(paths) != 8 or role not in ORDER or rows not in ROWS:
        raise ValueError("wrong handoff witness domain")
    if any(p != "nccl-send" for p in paths[:4]):
        raise ValueError("stage A did not use the pinned NCCL peer transport")
    receivers = set(paths[4:])
    if role == "direct":
        if receivers != {"nccl-recv"}:
            raise ValueError("unexpected direct receive paths")
        return next(iter(receivers))
    accepted = {"nccl-recv+nccl-fp32-gather"}
    if rows * 5120 * 4 <= MAILBOX:
        accepted.add("nccl-recv+small-fp32-gather")
    if len(receivers) != 1 or not receivers <= accepted:
        raise ValueError("stage B chose divergent or out-of-envelope gather paths")
    return next(iter(receivers))


def summarize(records):
    assert [part["rank"] for part in records] == list(range(8))
    assert len({part["pid"] for part in records}) == 8
    assert all(part["nccl"] == records[0]["nccl"] for part in records)
    streams = [iter(part["samples"]) for part in records]
    panels = []
    for rows in ROWS:
        for profile, count in PROFILES:
            panels.append({"rows": rows, "profile": profile, "ops": count, "blocks": []})
        cases = panels[-len(PROFILES):]
        for block in range(BLOCKS):
            for case in cases:
                case["blocks"].append({"visits": []})
            for visit, role in enumerate(ORDER):
                for (profile, count), case in zip(PROFILES, cases, strict=True):
                    samples = [next(stream) for stream in streams]
                    assert all(s["checked"] is True
                               and (s["rows"], s["block"], s["visit"], s["role"], s["profile"], s["ops"])
                               == (rows, block, visit, role, profile, count) for s in samples)
                    assert all(s["end_ns"] > s["start_ns"] and isfinite(s["device_us_per_op"])
                               and s["device_us_per_op"] > 0 for s in samples)
                    selected = selection(rows, role, [s["path"] for s in samples])
                    host = (max(s["end_ns"] for s in samples) - min(s["start_ns"] for s in samples)) / 1000 / count
                    slow = max(s["device_us_per_op"] for s in samples)
                    consumer = max(s["device_us_per_op"] for s in samples[4:])
                    case["blocks"][-1]["visits"].append({"role": role, "path": selected, "host_us": host,
                                                         "max_rank_device_us": slow, "stage_b_device_us": consumer})
    assert all(next(stream, None) is None for stream in streams)
    for case in panels:
        blocks = case["blocks"]
        assert len({row["path"] for frame in blocks for row in frame["visits"] if row["role"] == "striped"}) == 1
        for metric in ("host_us", "max_rank_device_us", "stage_b_device_us"):
            case[metric + "_striped_minus_direct_by_block"] = [
                (v[1][metric] + v[2][metric] - v[0][metric] - v[3][metric]) / 2
                for v in (frame["visits"] for frame in blocks)]
            case[metric + "_median_delta"] = median(case[metric + "_striped_minus_direct_by_block"])
    return panels


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true", help="print the fixed plan without importing Torch")
    parser.add_argument("--directory", type=Path, help="fresh owned output directory")
    parser.add_argument("--transport-authority", type=Path, help="read-only original probe.py and source.json")
    parser.add_argument("--port", type=int, help="base of three private same-host rendezvous ports")
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(describe(), sort_keys=True))
        return
    if args.directory is None or args.transport_authority is None or args.port is None or not 1024 <= args.port <= 65533:
        parser.error("execution requires a private directory, original transport authority and valid port range")
    if not __debug__:
        parser.error("execution requires enabled assertions")
    directory = args.directory
    if (not directory.is_absolute() or directory.parent.resolve(strict=True) != directory.parent
            or os.path.lexists(directory)):
        parser.error("execution requires a fresh absolute owned output directory")
    support = scripts(args.transport_authority)
    assert support["require_source"]() == SOURCE_COMMIT
    import torch

    if torch.cuda.device_count() != 8 or any(torch.cuda.get_device_capability(i) != (7, 0) for i in range(8)):
        raise ValueError("requires the eight physical V100s in R2 order")
    raw = subprocess.check_output(("nvidia-smi", "topo", "-m"), text=True, timeout=10)
    topology = support["topology"](raw)
    hardware = subprocess.check_output(
        ("nvidia-smi", "--query-gpu=index,name,uuid,pci.bus_id,compute_cap,driver_version,power.limit", "--format=csv,noheader"),
        text=True, timeout=10)
    physical = {int(row[0]): row[2].strip() for row in reader(hardware.splitlines())}
    observed = {i: "GPU-" + str(UUID(str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-")))
                for i in range(8)}
    if physical != observed:
        raise ValueError("CUDA ordering differs from the physical paired topology")
    os.environ.update(TF_SMALL_GATHER_BYTES=str(MAILBOX), TF_SMALL_ALLREDUCE="1", TF_SMALL_ALLREDUCE_BYTES="1638400")
    directory.mkdir(mode=0o700)
    (directory / "topology.txt").write_text(raw)
    (directory / "hardware.csv").write_text(hardware)
    barrier = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=180)
    torch.multiprocessing.spawn(worker, args=(args.port, barrier, directory), nprocs=8)
    records = [json.loads((directory / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    write(directory / "summary.json", {"plan": describe(), "topology": topology, "torch": str(torch.__version__),
                                       "torch_git": torch.version.git_version, "cuda": torch.version.cuda,
                                       "nccl": records[0]["nccl"], "panels": summarize(records)})


if __name__ == "__main__":
    main()
