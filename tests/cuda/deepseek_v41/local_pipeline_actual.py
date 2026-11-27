"""Private V100 model diagnostic for DeepSeek TP8 and local TP4 + PP2."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import file_digest, sha256
from math import isfinite, log
import gc
import json
import os
from pathlib import Path
import re
from stat import S_ISREG
from subprocess import check_output
from time import monotonic_ns
from uuid import UUID


VOCAB = 129280
CONTEXT = 131072
PROMPT_ROWS = 8192
SHORT = 33
FORCED = 4
OVERLAP_TURNS = 64 - SHORT
OVERLAP_VISITS = (False, True, False, True, True, False)
HARDWARE_SHA = "5f4fa549ac3b179e6442f43434b9e8b891c7ecd0f4d49c73616b98b02186ccb5"
PAIRS = ((0, 4, "NV2"), (1, 5, "NV2"), (2, 6, "NV1"), (3, 7, "NV1"))
WIRE_FIELDS = (
    ("hidden", (4, 5120), "float32", 4),
    ("y", (5120,), "float16", 2),
    ("pre", (4,), "float32", 4),
    ("post", (4,), "float32", 4),
    ("comb", (4, 4), "float32", 4),
)
WIRE_ROW_BYTES = 92256
EXPANDED_ROW_BYTES = 81936
EXPANDED_FIELDS = (WIRE_FIELDS[0], WIRE_FIELDS[2])
COPY_EXPANDED = "pp2-expanded"
DIRECT_EXPANDED = "pp2-direct-expanded"


@dataclass(frozen=True, slots=True)
class Frame:
    label: str
    entries: tuple         # (logical slot, first position, count), exact order
    ids: tuple
    probes: tuple          # (flat row, next forced token)
    reset: tuple = ()


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def frames(path, sha):
    if not path.is_file() or path.is_symlink():
        raise ValueError("requires an ordinary tape file")
    with path.open("rb") as stream:
        raw = stream.read(131073)
    if len(raw) > 131072 or sha256(raw).hexdigest() != sha:
        raise ValueError("unexpected fixed token tape bytes")
    value = json.loads(raw)
    if set(value) != {"schema", "long", "short", "forced"} or value["schema"] != "tensorfold.ds41.local-pp2.v1":
        raise ValueError("wrong local pipeline tape schema")
    long, short, forced = (value[key] for key in ("long", "short", "forced"))
    for row, length in ((long, PROMPT_ROWS), (short, SHORT + FORCED), (forced, FORCED)):
        if (type(row) is not list or len(row) != length or
                any(type(token) is not int or not 0 <= token < VOCAB for token in row)):
            raise ValueError("wrong local pipeline tape shape or token")
    result = [
        Frame("prompt-8k", ((0, 0, PROMPT_ROWS),), tuple(long), ((PROMPT_ROWS - 1, forced[0]),)),
        Frame("prompt-33", ((1, 0, SHORT),), tuple(short[:SHORT]), ((SHORT - 1, short[SHORT]),)),
    ]
    for i in range(FORCED - 1):
        result.append(Frame(f"forced-{i}", ((0, PROMPT_ROWS + i, 1), (1, SHORT + i, 1)),
                            (forced[i], short[SHORT + i]), ((0, forced[i + 1]), (1, short[SHORT + i + 1]))))
    result.append(Frame("reset-33", result[1].entries, result[1].ids, result[1].probes, (1,)))
    return tuple(result)


def describe(workload, degree):
    return {
        "scope": "eager target-only forced tape, serialized TP8 then same-host TP4+PP2",
        "stage_layers": [[0, 20], [20, 40]], "context": CONTEXT, "yarn": 16, "kv": "rotorquant-iso64-norm4-h64",
        "peer_links": PAIRS, "etp": degree, "deferred_hc_bytes_per_row": WIRE_ROW_BYTES,
        "frames": [{"label": f.label, "entries": f.entries, "targets": f.probes, "reset": f.reset,
                     "ids_sha256": sha256(",".join(map(str, f.ids)).encode()).hexdigest()} for f in workload],
    }


def hardware():
    import torch

    query = "index,name,uuid,compute_cap,driver_version,power.limit"
    raw = check_output(("nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"), timeout=5)
    if sha256(raw).hexdigest() != HARDWARE_SHA or torch.cuda.device_count() != 8:
        raise ValueError("this diagnostic requires the approved ordered eight-V100 185 W roster")
    for rank, line in enumerate(raw.decode().splitlines()):
        uuid = line.split(",")[2].strip()
        visible = "GPU-" + str(UUID(str(torch.cuda.get_device_properties(rank).uuid).removeprefix("GPU-")))
        if visible != uuid or torch.cuda.get_device_capability(rank) != (7, 0):
            raise ValueError("CUDA rank order or compute capability differs from the physical roster")
    topo = check_output(("nvidia-smi", "topo", "-m"), text=True, timeout=5)
    matrix = {}
    for line in topo.splitlines():
        cols = line.split()
        if len(cols) >= 9 and re.fullmatch(r"GPU[0-7]", cols[0]) and "X" in cols[1:9]:
            rank = int(cols[0][-1])
            if rank in matrix or cols[1 + rank] != "X":
                raise ValueError("malformed topology")
            matrix[rank] = cols[1:9]
    if len(matrix) != 8 or any(matrix[a][b] != link or matrix[b][a] != link for a, b, link in PAIRS):
        raise ValueError("unexpected paired NVLink links")
    if any(matrix[a][b] not in ("NV1", "NV2") for a in range(8) for b in range(8) if a != b and a // 4 == b // 4):
        raise ValueError("unexpected stage-local NVLink links")
    return raw.decode(), topo


def byte_views(packet, rows, *, expanded=False):
    """One contiguous uint8 message with disjoint, aligned typed field views."""
    import torch

    stride = EXPANDED_ROW_BYTES if expanded else WIRE_ROW_BYTES
    if rows <= 0 or packet.dtype != torch.uint8 or packet.shape != (rows * stride,) or not packet.is_contiguous():
        raise ValueError("wrong mHC packet geometry")
    at, views = 0, []
    for name, shape, dtype, width in EXPANDED_FIELDS if expanded else WIRE_FIELDS:
        count = rows
        for dimension in shape:
            count *= dimension
        size = count * width
        view = packet[at:at + size].view(getattr(torch, dtype)).reshape(rows, *shape)
        views.append((name, view))
        at += size
    if at != packet.numel():
        raise RuntimeError("mHC packet fields do not cover the declared wire")
    return views


def packet_sha(packet):
    checksum = sha256()
    for start in range(0, packet.numel(), 8 << 20):
        checksum.update(memoryview(packet[start:start + (8 << 20)].cpu().numpy()))
    return checksum.hexdigest()


def use_expanded_prefill(step, rows):
    """Only the frozen pure 8192-token prompt qualifies (2048 rows per peer)."""
    return (step.ids.shape == (PROMPT_ROWS,) and rows == PROMPT_ROWS // 4
            and step.num_reqs == 1 and step.prefill == [(0, 0, PROMPT_ROWS, PROMPT_ROWS - 1)])


def handoff(world, target, step, boundary=None, *, hash_wire=True, transfer_end=None,
            expand_long_prefill=False, pack_direct=False, observe=False):
    import torch
    from tensorfold.families.deepseek_v4.cuda.target import PipelineBoundary, SP_MIN, Shard

    rank, tokens = world.rank, step.ids.shape[0]
    local = rank % 4
    rows = tokens if tokens < SP_MIN else Shard.of(tokens, local, 4).rows
    expanded = expand_long_prefill and use_expanded_prefill(step, rows)
    direct = expanded and pack_direct
    started = monotonic_ns() if observe else None
    if expanded:
        from tensorfold.families.deepseek_v4.cuda.target import ExpandedPipelineBoundary

        receiver_type = ExpandedPipelineBoundary
        if rank < 4 and not direct:
            # This owner also retains the original asynchronous mHC operands
            # until the same-stream packet copy and transport below finish.
            boundary = boundary.expand_on_sender(local, tokens, rows, target.device)
    else:
        receiver_type = PipelineBoundary
    stride = EXPANDED_ROW_BYTES if expanded else WIRE_ROW_BYTES
    packet = torch.empty(rows * stride, dtype=torch.uint8, device=target.device)
    views = byte_views(packet, rows, expanded=expanded)
    if rank < 4:
        if direct:
            boundary.expand_into_packet(local, tokens, rows, target.device, views[0][1], views[1][1])
        else:
            exact = boundary.take(local, tokens, rows, target.device)
            for (_, view), operand in zip(views, exact, strict=True):
                view.copy_(operand)
        world.send(packet, rank + 4)
        received = None
    else:
        world.recv(packet, rank - 4)
        received = receiver_type(local, tokens, *(view for _, view in views))
    stream = torch.cuda.current_stream(target.device)
    if transfer_end is not None:
        transfer_end.record(stream)
    stream.synchronize()
    ended = monotonic_ns() if observe else None
    wire = {"peer": rank ^ 4, "rows": rows, "bytes": packet.numel(), "sha256": packet_sha(packet) if hash_wire else None}
    if observe:
        wire["handoff_ns"] = [started, ended]
    return received, wire


def build_target(rank, model, degree, world, stage, stage_comm, owners, *, expand_long_prefill=False,
                 pack_direct=False):
    import torch

    from tensorfold.checkpoint_metadata import read_config
    from tensorfold.cuda.sm70 import ds41_lattice_moe
    from tensorfold.families.deepseek_v4.cuda import collectives, engram, target as target_source, weights
    from tensorfold.families.deepseek_v4.cuda.expert_placement import placement_identity
    from tensorfold.families.deepseek_v4.cuda.kernels.mu_packed import PackedLayout
    from tensorfold.families.deepseek_v4.cuda.target import BLOCK, Target

    raw = read_config(model)
    geometry = weights.Geometry.from_config(raw)
    rope = geometry.rope_parameters()
    if geometry.vocab != VOCAB or rope.factor != 16 or rope.context_limit < CONTEXT:
        raise ValueError("unexpected ETP diagnostic checkpoint/RoPE profile")
    dev = world.device
    with_files = weights.Shards(model / (raw.get("gguf_file") or raw["gguf_entrypoint"]),
                                 model / raw["engram_file"], bind_files=True)
    owners["files"] = with_files
    facts = placement_identity(with_files.placement_files(), raw)
    token = torch.tensor(list(bytes.fromhex(facts)), dtype=torch.uint8, device=dev)
    agree = torch.empty((8, token.numel()), dtype=torch.uint8, device=dev)
    world.all_gather(token, agree)
    if not torch.equal(agree, token.expand_as(agree)):
        raise ValueError("checkpoint identity differs between ranks")
    tp = 8 if stage is None else 4
    local = rank % tp
    memory_owner = None
    if stage is None or stage.owns_input:
        entry = with_files.engram
        # The PP2 arms reuse their store. Followers must await this arm's
        # rank-zero pin even while the first arm's publication remains visible.
        engram_key = "ds41/diagnostic-engram"
        if pack_direct:
            engram_key += "-direct-expanded"
        elif expand_long_prefill:
            engram_key += "-expanded"
        memory_owner = engram.HostEngram(
            entry.path, entry.offset, weights.engram_split(with_files, geometry),
            local, stage_comm.store, key=engram_key,
            open_fd=with_files.duplicate_file)
        owners["engram"] = memory_owner
    loaded = weights.load(with_files, geometry, local, dev, stage=stage, expert_tensor_parallel_size=degree,
                          compact_expert_down=degree == 4)
    with_files.verify_placement_files()
    with_files.close()
    del owners["files"]
    local_layers = range(40) if stage is None else stage.layer_ids
    sources = {i: geometry.compress_ratios[i] for i in geometry.kv_sources if i in local_layers}
    layout = PackedLayout(sources, BLOCK, rotorquant=True)
    lattice_kwargs = {} if degree == 4 else {"tile": len(loaded.local_experts), "intermediate": geometry.moe_inter // degree}
    lattice = ds41_lattice_moe.Workspace(dev, **lattice_kwargs)
    capacities = (PROMPT_ROWS + FORCED, SHORT + FORCED)
    pages = sum(-(-capacity // BLOCK) for capacity in capacities)
    target = Target(loaded, collectives.Collectives(stage_comm), slots=3, pages=pages,
                    max_tokens=PROMPT_ROWS, context=CONTEXT, engram=memory_owner, device=dev,
                    lattice=lattice, rope=rope, layout=layout)
    for slot, capacity in enumerate(capacities):
        target.pool.attach(slot, capacity)
        target.reset_slot(slot)
    torch.cuda.synchronize(dev)
    grants = [list(target.pool.owned[slot]) for slot in range(len(capacities))]
    if len(set(grants[0] + grants[1])) != pages or target.pool.free:
        raise RuntimeError("diagnostic slots do not own the funded pages disjointly")
    return target, {"checkpoint": facts, "owned_layers": list(local_layers), "page_bytes": layout.page_bytes,
                    "sources": sources, "pages": pages, "slot_grants": grants, "local_experts": len(loaded.local_experts),
                    "engram_owner": memory_owner is not None, "compact_w576": loaded.compact_expert_down,
                    "source_sha256": {module.__name__: digest(Path(module.__file__))
                                      for module in (target_source, weights, collectives)}}


def step_for(target, frame, progress):
    import torch
    from tensorfold.families.deepseek_v4.cuda.target import DECODE_MAX, Step

    dev = target.device
    offsets, positions, token_req, slots, pages, prefill, decode = [0], [], [], [], [], [], []
    for request, (slot, start, count) in enumerate(frame.entries):
        if start != progress[slot] or count <= 0 or start + count > 64 * len(target.pool.owned[slot]):
            raise ValueError("forcing a noncausal frame or an unowned KV row")
        end = start + count
        positions.extend(range(start, end))
        low = offsets[-1]
        token_req.extend([request] * count)
        offsets.append(low + count)
        slots.append(slot)
        pages.append(target.pool.owned[slot])
        if count > DECODE_MAX:
            prefill.append((request, low, low + count, end - 1))
        else:
            decode.extend(range(low, low + count))
    if offsets[-1] != len(frame.ids):
        raise ValueError("frame token and request row counts differ")
    tensor = lambda data, kind: torch.tensor(data, dtype=kind, device=dev)  # noqa: E731
    width = max(map(len, pages))
    positions = tensor(positions, torch.long)
    table = [row + [0] * (width - len(row)) for row in pages]
    return Step(ids=tensor(frame.ids, torch.long), positions=positions,
                valid=torch.ones_like(positions, dtype=torch.bool), token_req=tensor(token_req, torch.int32),
                qsl=tensor(offsets, torch.int32), qsl_cpu=offsets, num_reqs=len(slots),
                req_slot=tensor(slots + [target.slots - 1] * 8, torch.int32), block_table=tensor(table, torch.int32),
                prefill=prefill, decode_index=tensor(decode, torch.long) if prefill else None)


def native_files():
    from tensorfold.cuda.sm70 import (ds41_decode_moe, ds41_dense, ds41_lattice_moe, ds41_sparse_attention,
                                      onecat_ds41, rotorquant_q4_native)

    result = {}
    maps = [line.split(maxsplit=5) for line in Path("/proc/self/maps").read_text().splitlines()]
    for source in (ds41_decode_moe, ds41_dense, ds41_lattice_moe, ds41_sparse_attention,
                   onecat_ds41, rotorquant_q4_native):
        extension = source.extension()
        path = Path(extension.__file__).resolve(strict=True)
        info = path.stat()
        matches = [m[0] for m in maps if len(m) == 6 and m[5] == str(path) and "x" in m[1] and int(m[4]) == info.st_ino]
        if not matches:
            raise RuntimeError(f"no executable model extension mapping for {path}")
        result[source.__name__.rsplit(".", 1)[-1]] = {"path": str(path), "sha256": digest(path), "segments": matches}
    return result


def cohort_schedule(rounds, *, input_stage, overlapping, step, signals, timeout=240, observe_wait=None):
    """Use one completion credit per cohort and paired rank as the causal dependency."""
    def take_credit(slot):
        if not signals[slot].acquire(timeout=timeout):
            raise TimeoutError("paired output rank did not complete the prior cohort")

    wait = take_credit
    if observe_wait is not None:
        def wait(slot):
            begin = monotonic_ns()
            take_credit(slot)
            observe_wait(slot, monotonic_ns() - begin)

    for turn, frames in enumerate(rounds):
        for slot, frame in enumerate(frames):
            if input_stage and overlapping and turn:
                wait(slot)
            step(frame)
            if not input_stage:
                signals[slot].release()
            elif not overlapping:
                wait(slot)
    if input_stage and overlapping:
        for slot in range(len(signals)):
            wait(slot)


def overlap_probe(workload, target, world, stage, fence, signals, *, profile=False):
    """Compare closed-loop eager timing on two identical one-request cohorts."""
    import torch

    turns = OVERLAP_TURNS
    if tuple(frame.label for frame in workload) != (
            "prompt-8k", "prompt-33", "forced-0", "forced-1", "forced-2", "reset-33"):
        raise ValueError("two-cohort replay needs both original context prefixes")
    prefix_end = (PROMPT_ROWS, SHORT)
    for slot, end in enumerate(prefix_end):
        if end + turns > len(target.pool.owned[slot]) * target.pool.layout.block_size:
            raise ValueError("two-cohort positions exceed the original page grants")
    ids = tuple(frame.ids for frame in workload[2:-1])
    if len(ids) != 3 or any(len(row) != 2 for row in ids):
        raise ValueError("two-cohort replay needs the original forced-token pairs")
    rounds = tuple(tuple(Frame(f"cohort-{i}-{slot}", ((slot, end + i, 1),),
                               (ids[i % len(ids)][slot],), ())
                         for slot, end in enumerate(prefix_end))
                   for i in range(turns))
    output_rows = torch.tensor([0], device=target.device, dtype=torch.long)
    prefix_rows = tuple(torch.tensor([end - 1], device=target.device, dtype=torch.long) for end in prefix_end)
    output = None if stage.owns_input else torch.empty(
        (2 * turns, VOCAB // 4), device=target.device, dtype=torch.float32)
    visits, profiles = [], []
    order = OVERLAP_VISITS + ((False, True) if profile else ())
    for index, overlapping in enumerate(order):
        profiling = index >= len(OVERLAP_VISITS)
        markers = [tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
                   for _ in range(2 * turns)] if profiling else None
        credit_waits = []
        stream = torch.cuda.current_stream(target.device)
        progress = [0, 0]
        for slot in (0, 1):
            target.reset_slot(slot)
        for slot, frame in enumerate(workload[:2]):
            step = step_for(target, frame, progress)
            if stage.owns_input:
                handoff(world, target, step, target.forward_stage(step), hash_wire=False)
            else:
                incoming, _ = handoff(world, target, step, hash_wire=False)
                target.forward_stage(step, prefix_rows[slot], boundary=incoming)
            torch.cuda.current_stream(target.device).synchronize()
            progress[slot] = prefix_end[slot]
            fence.wait()
        saved = 0
        position = 0

        def observe_wait(slot, elapsed):
            credit_waits.append({"cohort": slot, "elapsed_ns": elapsed})

        def run(frame):
            nonlocal saved, position
            slot, start, count = frame.entries[0]
            step = step_for(target, frame, progress)
            device_end = None
            if markers is not None:
                device_begin, boundary_ready, device_end = markers[position]
                device_begin.record(stream)
            if stage.owns_input:
                boundary = target.forward_stage(step)
                if markers is not None:
                    boundary_ready.record(stream)
                handoff(world, target, step, boundary, hash_wire=False, transfer_end=device_end)
            else:
                incoming, _ = handoff(world, target, step, hash_wire=False,
                                      transfer_end=boundary_ready if markers is not None else None)
                value = target.forward_stage(step, output_rows, boundary=incoming)
                output[saved:saved + 1].copy_(value)
                # The peer credit applies only once the result and its saved row are complete.
                if device_end is not None:
                    device_end.record(stream)
                stream.synchronize()
                saved += 1
            if markers is not None:
                position += 1
            progress[slot] = start + count

        fence.wait()
        begin = monotonic_ns()
        cohort_schedule(rounds, input_stage=stage.owns_input, overlapping=overlapping, step=run, signals=signals,
                        observe_wait=observe_wait if profiling and stage.owns_input else None)
        end = monotonic_ns()
        fence.wait()
        if progress != [prefix + turns for prefix in prefix_end]:
            raise RuntimeError("a two-cohort visit did not complete its frozen positions")
        digest = None
        if output is not None:
            if saved != 2 * turns or not bool(output.isfinite().all()):
                raise RuntimeError("incomplete two-cohort output")
            digest = sha256(memoryview(output.cpu().numpy()).cast("B")).hexdigest()
        mode = "overlap" if overlapping else "serial"
        if markers is None:
            visits.append({"mode": mode, "warm": index < 2, "begin_ns": begin, "end_ns": end, "output_sha256": digest})
        else:
            device = []
            for first, middle, last in markers:
                span = (first.elapsed_time(middle), middle.elapsed_time(last))
                compute, transfer_wait = span if stage.owns_input else span[::-1]
                device.append({"forward_ms": compute, "transfer_wait_ms": transfer_wait})
            profiles.append({"mode": mode, "device": device, "host_credit_waits": credit_waits,
                             "output_sha256": digest})
    result = {"cohorts": 2, "turns": turns, "visits": visits}
    if profile:
        result["profiling_visits"] = profiles
    return result


def overlap_report(records):
    captures = [record["pp2"]["overlap"] for record in records]
    if len(captures) != 8 or any((capture["cohorts"], capture["turns"]) != (2, OVERLAP_TURNS) for capture in captures):
        raise ValueError("wrong native two-cohort topology")
    expected_order = tuple(("overlap" if overlap else "serial", i < 2) for i, overlap in enumerate(OVERLAP_VISITS))
    for rank, capture in enumerate(captures):
        visits = capture["visits"]
        if tuple((visit["mode"], visit["warm"]) for visit in visits) != expected_order:
            raise ValueError("inconsistent two-cohort measurement order")
        if any(not 0 < visit["begin_ns"] < visit["end_ns"] for visit in visits):
            raise ValueError("invalid per-rank two-cohort timing window")
        hashes = {visit["output_sha256"] for visit in visits}
        if rank < 4:
            if hashes != {None}:
                raise ValueError("input stage unexpectedly produced vocabulary logits")
        elif len(hashes) != 1 or None in hashes:
            raise ValueError("retimed execution changed an output-stage logit")
    paired = []
    rows = 2 * OVERLAP_TURNS
    for visits in zip(*(row["visits"][2:] for row in captures), strict=True):
        elapsed = max(row["end_ns"] for row in visits) - min(row["begin_ns"] for row in visits)
        paired.append({"mode": visits[0]["mode"], "elapsed_ns": elapsed, "forced_rows_per_s": rows * 1e9 / elapsed})
    return {"scope": "Eager two causal forced cohorts with host completion credits; no HTTP or sampling",
            "timed_rows_per_visit": rows, "visits": paired, "full_logits_match_within_topology": True}


def overlap_profile_report(records):
    """Validate the extra instrumented visits without using them for the uninstrumented timing estimate."""
    rows = 2 * OVERLAP_TURNS
    members = []
    for rank, record in enumerate(records):
        overlap = record["pp2"]["overlap"]
        profiles = overlap["profiling_visits"]
        if tuple(visit["mode"] for visit in profiles) != ("serial", "overlap"):
            raise ValueError("incorrect instrumented two-cohort order")
        digest = overlap["visits"][0]["output_sha256"]
        for visit in profiles:
            if visit["output_sha256"] != digest or len(visit["device"]) != rows:
                raise ValueError("incorrect instrumented result or event count")
            for sample in visit["device"]:
                if any(type(sample[key]) is not float or not isfinite(sample[key]) or sample[key] < 0
                       for key in ("forward_ms", "transfer_wait_ms")):
                    raise ValueError("invalid CUDA sample from instrumented pipeline")
            waits = visit["host_credit_waits"]
            expected = [0] * OVERLAP_TURNS + [1] * OVERLAP_TURNS if rank < 4 else []
            if (sorted(row["cohort"] for row in waits) != expected
                    or any(type(row["elapsed_ns"]) is not int or row["elapsed_ns"] <= 0 for row in waits)):
                raise ValueError("incorrect host credit wait telemetry")
        members.append({"rank": rank, "stage": rank // 4, "visits": profiles})
    if len(members) != 8:
        raise ValueError("missing instrumented physical ranks")
    return {"scope": "Two additional instrumented visits; transfer intervals include peer wait and staging",
            "rows_per_visit": rows, "ranks": members}


def execute(rank, model, degree, out, workload, world, comm, stage, fence, owners, signals=None, *,
            profile=False, expand_long_prefill=False, pack_direct=False, pair_timing=False):
    import torch

    baseline = stage is None
    if expand_long_prefill and (baseline or signals is not None):
        raise ValueError("expanded prefill requires the private serialized PP2 comparison")
    if (pack_direct or pair_timing) and not expand_long_prefill:
        raise ValueError("direct packing and paired timing require expanded long prefill")
    dev = world.device
    torch.cuda.reset_peak_memory_stats(dev)
    started = monotonic_ns()
    target, report = build_target(rank, model, degree, world, stage, comm, owners,
                                  expand_long_prefill=expand_long_prefill, pack_direct=pack_direct)
    ready = monotonic_ns()
    report["target_setup_ns"] = ready - started
    report["ready_free_bytes"] = torch.cuda.mem_get_info(dev)[0]
    role = "tp8" if baseline else DIRECT_EXPANDED if pack_direct else COPY_EXPANDED if expand_long_prefill else "pp2"
    report["frames"] = []
    progress = [0, 0]
    for frame in workload:
        for slot in frame.reset:
            target.pool.detach(slot)
            target.pool.attach(slot, SHORT + FORCED)
            target.reset_slot(slot)
            progress[slot] = 0
        step = step_for(target, frame, progress)
        logits_rows = torch.tensor([row for row, _ in frame.probes], dtype=torch.long, device=dev)
        observe = pair_timing and frame.label == "prompt-8k"
        values = wire = None
        if baseline:
            values = target.forward(step, logits_rows)
        elif stage.owns_input:
            outgoing = target.forward_stage(step)
            if observe:
                torch.cuda.current_stream(dev).synchronize()
                fence.wait()
            _, wire = handoff(world, target, step, outgoing, expand_long_prefill=expand_long_prefill,
                              pack_direct=pack_direct, observe=observe)
            del outgoing
        else:
            if observe:
                torch.cuda.current_stream(dev).synchronize()
                fence.wait()
            incoming, wire = handoff(world, target, step, expand_long_prefill=expand_long_prefill,
                                     pack_direct=pack_direct, observe=observe)
            values = target.forward_stage(step, logits_rows, boundary=incoming)
            del incoming
        row = {"label": frame.label, "probes": frame.probes, "wire": wire}
        if values is not None:
            expected = (len(frame.probes), VOCAB // (8 if baseline else 4))
            if values.shape != expected or values.dtype != torch.float32 or not bool(torch.isfinite(values).all()):
                raise ValueError("invalid vocabulary shard in forced target tape")
            file = f"{role}-{rank}-{frame.label}.f32"
            with (out / file).open("xb") as stream:
                stream.write(memoryview(values.cpu().contiguous().numpy()).cast("B"))
            row["logits"] = {"path": file, "shape": list(expected), "sha256": digest(out / file)}
        torch.cuda.synchronize(dev)
        for slot, start, count in frame.entries:
            progress[slot] = start + count
        report["frames"].append(row)
        fence.wait()
    if signals is not None:
        report["overlap"] = overlap_probe(workload, target, world, stage, fence, signals, profile=profile)
    for slot in (0, 1):
        target.pool.detach(slot)
        target.reset_slot(slot)
    torch.cuda.synchronize(dev)
    target.lattice.check()
    if int(target.rotor_cache.status[0]) != 0:
        raise RuntimeError("RotorQuant reported invalid operands in the diagnostic")
    if target.pool.owned or len(target.pool.free) != target.pool.pages:
        raise RuntimeError("target did not retire both diagnostic slots")
    report["pages_retired"] = True
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(dev)
    report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(dev)
    report["native"] = native_files()
    return report


def worker(rank, model, degree, out, workload, port, fence, feedback, profile, compare_expanded=False,
           compare_direct=False):
    import torch
    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.comm import open_comm
    from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    local = world = primary = None
    ownership = {}
    results = {}
    try:
        with torch.inference_mode():
            world = open_comm(rank, 8, "127.0.0.1", port, backend="nccl", timeout_s=240)
            if not (compare_expanded or compare_direct):
                results["tp8"] = execute(rank, model, degree, out, workload, world, world, None, fence, ownership)
                ownership["engram"].close()
                del ownership["engram"]
                gc.collect()
                torch.cuda.empty_cache()
                fence.wait()
            stage = LocalPipelineStage(rank // 4)
            local = open_comm(rank % 4, 4, "127.0.0.1", port + 1 + stage.index, backend="nccl", timeout_s=240)
            arms = (COPY_EXPANDED, DIRECT_EXPANDED) if compare_direct else ("pp2", COPY_EXPANDED) if compare_expanded else ("pp2",)
            for index, arm in enumerate(arms):
                if index:
                    gc.collect()
                    torch.cuda.empty_cache()
                    fence.wait()
                results[arm] = execute(rank, model, degree, out, workload, world, local, stage, fence, ownership,
                                       None if feedback is None else feedback[rank % 4], profile=profile,
                                       expand_long_prefill=arm != "pp2", pack_direct=arm == DIRECT_EXPANDED,
                                       pair_timing=compare_direct)
                if "engram" in ownership:
                    ownership["engram"].close()
                    del ownership["engram"]
                fence.wait()
    except BaseException as error:
        primary = error
    failures = []
    for comm in (local, world):
        if comm is not None:
            try:
                comm.close(abort=primary is not None)
            except BaseException as error:
                failures.append(error)
    fenced = True
    if primary is not None:
        # Abort unmatched peer operations before waiting for native borrowers.
        try:
            torch.cuda.synchronize()
        except BaseException as error:
            fenced = False
            failures.append(error)
    for kind, owner in ownership.items():
        if kind == "engram" and not fenced:
            # Failed device retirement leaves the mapping owned until process exit.
            continue
        try:
            owner.close()
        except BaseException as error:
            failures.append(error)
    raise_failures(primary, failures)
    write(out / f"rank-{rank}.json", {"rank": rank, "pid": os.getpid(), **results})


def compare(out, workload, degree):
    import numpy as np

    records = [json.loads((out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    if ([record["rank"] for record in records] != list(range(8)) or len({r["pid"] for r in records}) != 8
            or len({arm["checkpoint"] for record in records for arm in (record["tp8"], record["pp2"])}) != 1):
        raise ValueError("incompatible diagnostic worker identities")
    reference = records[0]["tp8"]
    native_identity = {key: (value["path"], value["sha256"]) for key, value in reference["native"].items()}
    for rank, record in enumerate(records):
        first = 20 * (rank // 4)
        for role, expected in (("tp8", list(range(40))), ("pp2", list(range(first, first + 20)))):
            arm = record[role]
            width = 8 if role == "tp8" else 4
            page = 54400 if role == "tp8" else 32640 if rank < 4 else 21760
            if (arm["owned_layers"] != expected or arm["pages_retired"] is not True or arm["page_bytes"] != page
                    or arm["pages"] != 130 or len(arm["frames"]) != len(workload)
                    or list(map(len, arm["slot_grants"])) != [129, 1]
                    or sorted(arm["slot_grants"][0] + arm["slot_grants"][1]) != list(range(130))
                    or arm["source_sha256"] != reference["source_sha256"]
                    or arm["engram_owner"] is not (role == "tp8" or rank < 4)
                    or arm["local_experts"] != 384 * degree // width or arm["compact_w576"] is not (degree == 4)):
                raise ValueError("mismatched stage-owned payload or retirement")
            modules = {key: (value["path"], value["sha256"]) for key, value in arm["native"].items()}
            if modules != native_identity:
                raise ValueError("mismatched executable extension identity")
    observations = []
    for i, frame in enumerate(workload):
        groups = {}
        for role, ranks in (("tp8", range(8)), ("pp2", range(4, 8))):
            shards = []
            for rank in ranks:
                result = records[rank][role]["frames"][i]
                item = result["logits"]
                file = f"{role}-{rank}-{frame.label}.f32"
                path = out / file
                columns = VOCAB // (8 if role == "tp8" else 4)
                if (result["label"] != frame.label or result["probes"] != list(map(list, frame.probes))
                        or item["path"] != file or item["shape"] != [len(frame.probes), columns]
                        or path.is_symlink() or digest(path) != item["sha256"]):
                    raise ValueError("a matching forced score shard is missing")
                values = np.fromfile(path, dtype="<f4").reshape(item["shape"])
                shards.append(values)
            groups[role] = np.concatenate(shards, axis=1)
        for rank in range(4):
            sent, received = (records[r]["pp2"]["frames"][i] for r in (rank, rank + 4))
            a, b = sent["wire"], received["wire"]
            rows = len(frame.ids)
            if rows == PROMPT_ROWS:
                rows //= 4
            if ("logits" in sent or sent["label"] != frame.label or (a["peer"], b["peer"]) != (rank + 4, rank)
                    or a["rows"] != rows or a["bytes"] != WIRE_ROW_BYTES * rows
                    or any(a[k] != b[k] for k in ("rows", "bytes", "sha256"))):
                raise ValueError("the exact deferred mHC byte handoff differs")
        for j, (_, token) in enumerate(frame.probes):
            metrics = {}
            for role, all_rows in groups.items():
                row = all_rows[j].astype(np.float64)
                if row.shape != (VOCAB,) or not np.isfinite(row).all():
                    raise ValueError("invalid complete vocabulary at comparison")
                peak = float(row.max())
                lp = float(row[token]) - (peak + log(float(np.exp(row - peak).sum())))
                if not isfinite(lp):
                    raise ValueError("invalid forced log probability")
                metrics[role] = {"logprob": lp, "greedy": int(row.argmax())}
            observations.append({"frame": frame.label, "target": token, **metrics,
                                 "exact_fp32_values": int(np.count_nonzero(groups["tp8"][j].view("u4") ==
                                                                          groups["pp2"][j].view("u4")))})
    for rank in range(8):
        for role in ("tp8", "pp2"):
            initial, reset = (records[rank][role]["frames"][i].get("logits") for i in (1, len(workload) - 1))
            if initial != reset and (initial is None or reset is None or initial["sha256"] != reset["sha256"]):
                raise ValueError("short-prompt replay after slot retirement changed the same-layout output")
    return {"checkpoint": reference["checkpoint"], "source_sha256": reference["source_sha256"], "scores": observations,
            "all_paired_boundaries_exact": True, "same_layout_short_reuse_exact": True, "release_authorized": False}


def same_topology_logits(out, frame, rank, role, receipt):
    file = f"{role}-{rank}-{frame.label}.f32"
    columns = VOCAB // 4
    shape = [len(frame.probes), columns]
    size = 4 * shape[0] * shape[1]
    if receipt["path"] != file or receipt["shape"] != shape or not 0 < size <= columns * 8:
        raise ValueError("wrong same-topology forced-logit shard")
    with os.fdopen(os.open(out / file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != size:
            raise ValueError("wrong physical same-topology shard")
        raw = stream.read(size + 1)
    if len(raw) != size or sha256(raw).hexdigest() != receipt["sha256"]:
        raise ValueError("same-topology shard disagrees with its receipt")
    return raw


def compare_long_prefill(out, workload, degree, *, direct=False):
    roles = (COPY_EXPANDED, DIRECT_EXPANDED) if direct else ("pp2", COPY_EXPANDED)
    ranks = [json.loads((out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    reference = ranks[0][roles[0]]
    native_identity = {key: (value["path"], value["sha256"]) for key, value in reference["native"].items()}
    if [row["rank"] for row in ranks] != list(range(8)) or len({row["pid"] for row in ranks}) != 8:
        raise ValueError("incomplete same-topology rank cohort")
    for rank, row in enumerate(ranks):
        stage = rank // 4
        for role in roles:
            arm = row[role]
            if (arm["checkpoint"] != reference["checkpoint"] or arm["source_sha256"] != reference["source_sha256"]
                    or arm["owned_layers"] != list(range(20 * stage, 20 * (stage + 1)))
                    or arm["page_bytes"] != (32640 if stage == 0 else 21760) or arm["pages"] != 130
                    or arm["pages_retired"] is not True or len(arm["frames"]) != len(workload)
                    or list(map(len, arm["slot_grants"])) != [129, 1]
                    or sorted(arm["slot_grants"][0] + arm["slot_grants"][1]) != list(range(130))
                    or arm["engram_owner"] is not (stage == 0) or arm["local_experts"] != 384 * degree // 4
                    or arm["compact_w576"] is not (degree == 4)):
                raise ValueError("same-topology stage payload, placement or retirement differed")
            if {key: (value["path"], value["sha256"]) for key, value in arm["native"].items()} != native_identity:
                raise ValueError("same-topology executable identity differed")
    pairs = []
    clocks_by_role = {role: [] for role in roles}
    for index, frame in enumerate(workload):
        large = frame.entries == ((0, 0, PROMPT_ROWS),) and len(frame.ids) == PROMPT_ROWS
        rows = len(frame.ids) // 4 if large else len(frame.ids)
        probes = list(map(list, frame.probes))
        for left in range(4):
            right = left + 4
            wire_hashes, outputs, bytes_by_arm, clocks = [], [], [], []
            for role in roles:
                send, recv = (ranks[rank][role]["frames"][index] for rank in (left, right))
                a, b = send["wire"], recv["wire"]
                stride = EXPANDED_ROW_BYTES if large and role != "pp2" else WIRE_ROW_BYTES
                if ("logits" in send or send["label"] != frame.label or recv["label"] != frame.label
                        or send["probes"] != probes or recv["probes"] != probes
                        or (a["peer"], b["peer"], a["rows"], b["rows"], a["bytes"], b["bytes"])
                        != (right, left, rows, rows, stride * rows, stride * rows)
                        or re.fullmatch(r"[0-9a-f]{64}", a["sha256"]) is None or a["sha256"] != b["sha256"]):
                    raise ValueError("same-topology wire was not an exact typed peer pair")
                wire_hashes.append(a["sha256"])
                bytes_by_arm.append(stride * rows)
                outputs.append(same_topology_logits(out, frame, right, role, recv["logits"]))
                if large and direct:
                    intervals = [wire["handoff_ns"] for wire in (a, b)]
                    if any(len(interval) != 2 or any(type(t) is not int for t in interval)
                           or not 0 < interval[0] < interval[1] for interval in intervals):
                        raise ValueError("wrong paired handoff clock interval")
                    clocks_by_role[role].extend(intervals)
                    clocks.append(max(interval[1] for interval in intervals)
                                  - min(interval[0] for interval in intervals))
                elif any("handoff_ns" in wire for wire in (a, b)):
                    raise ValueError("unexpected timing outside the paired prompt")
            if ((direct or not large) and wire_hashes[0] != wire_hashes[1]) or outputs[0] != outputs[1]:
                raise ValueError("same-topology logits or same-layout handoff differ")
            if direct:
                pairs.append({"frame": frame.label, "pair": [left, right], "rows": rows,
                              "packet_bytes": bytes_by_arm[0], "exact_packet_sha256": wire_hashes[0]})
                if large:
                    pairs[-1].update({"copy_host_ns": clocks[0], "direct_host_ns": clocks[1]})
                continue
            pairs.append({"frame": frame.label, "pair": [left, right], "rows": rows,
                          "deferred_bytes": bytes_by_arm[0], "candidate_bytes": bytes_by_arm[1],
                          "deferred_sha256": wire_hashes[0], "candidate_sha256": wire_hashes[1]})
    report = {"scope": "serialized same-depth PP2 forced-logit and peer-packet diagnostic",
              "checkpoint": reference["checkpoint"], "source_sha256": reference["source_sha256"], "handoffs": pairs,
              "exact_full_vocabulary_rows": sum(len(frame.probes) for frame in workload), "release_authorized": False}
    if direct:
        copy, packed = (clocks_by_role[role] for role in roles)
        if len(copy) != 8 or len(packed) != 8 or max(end for _, end in copy) >= min(start for start, _ in packed):
            raise ValueError("all copy endpoints must complete before any direct endpoint begins")
        report["timing_scope"] = "one fixed-order copy then direct physical handoff; hash outside both intervals"
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tape", type=Path, required=True)
    parser.add_argument("--tape-sha256", required=True)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--etp", type=int, choices=(4, 2, 1), default=4)
    parser.add_argument("--two-cohort-overlap", action="store_true",
                        help="Private paired eager diagnostic on two causal forced decode cohorts")
    parser.add_argument("--profile-two-cohort-overlap", action="store_true",
                        help="Separate CUDA event and host-credit visits after the native timing loop")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-expanded-long-prefill", action="store_true",
                            help="Compare deferred and expanded layer-19 boundaries for the 8192-token PP2 prompt")
    comparison.add_argument("--compare-direct-expanded-long-prefill", action="store_true",
                            help="Compare copy and direct packing for the exact expanded 8192-token PP2 prompt")
    args = parser.parse_args()
    if args.profile_two_cohort_overlap and not args.two_cohort_overlap:
        parser.error("--profile-two-cohort-overlap requires --two-cohort-overlap")
    compare_expanded = args.compare_expanded_long_prefill or args.compare_direct_expanded_long_prefill
    if compare_expanded and (args.etp != 4 or args.two_cohort_overlap):
        parser.error("expanded long-prefill comparison requires serialized ETP4 PP2")
    workload = frames(args.tape, args.tape_sha256)
    plan = describe(workload, args.etp)
    if args.two_cohort_overlap:
        plan["two_cohort_overlap"] = {"cohorts": 2, "turns": OVERLAP_TURNS, "distinct_prefix_rows": [PROMPT_ROWS, SHORT]}
    if args.profile_two_cohort_overlap:
        plan["two_cohort_profile"] = {"additional_visits": ["serial", "overlap"], "included_in_timing": False}
    if compare_expanded:
        plan["scope"] = ("serialized same-depth TP4+PP2, copy-expanded then direct-expanded long prefill"
                         if args.compare_direct_expanded_long_prefill
                         else "serialized same-depth TP4+PP2, deferred then expanded long prefill")
        plan["expanded_long_prefill"] = {"logical_prompt_rows": PROMPT_ROWS,
                                         "physical_rows_per_pair": PROMPT_ROWS // 4,
                                         "input_boundary_bytes_per_row": EXPANDED_ROW_BYTES,
                                         "qualifying_frames": ["prompt-8k"]}
    if args.describe:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return
    if args.model is None or args.out is None or args.port is None or not 1024 <= args.port <= 65533:
        parser.error("native diagnostic needs the pinned model, fresh absolute output and three rendezvous ports")
    if (not args.out.is_absolute() or args.out.parent.resolve(strict=True) != args.out.parent
            or os.path.lexists(args.out) or os.statvfs(args.model).f_flag & os.ST_RDONLY == 0):
        parser.error("native diagnostic requires fresh output and an immutable checkpoint mount")

    import torch

    raw, topo = hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(raw)
    (args.out / "topology.txt").write_text(topo)
    write(args.out / "plan.json", plan)
    context = torch.multiprocessing.get_context("spawn")
    barrier = context.Barrier(8, timeout=300)
    feedback = tuple(tuple(context.Semaphore(0) for _ in range(2)) for _ in range(4)) if args.two_cohort_overlap else None
    torch.multiprocessing.spawn(worker, args=(args.model, args.etp, args.out, workload, args.port, barrier, feedback,
                                               args.profile_two_cohort_overlap, args.compare_expanded_long_prefill,
                                               args.compare_direct_expanded_long_prefill),
                                nprocs=8)
    report = (compare_long_prefill(args.out, workload, args.etp, direct=args.compare_direct_expanded_long_prefill)
              if compare_expanded else compare(args.out, workload, args.etp))
    report.update({"etp": args.etp, "torch": str(torch.__version__), "torch_git": torch.version.git_version,
                   "cuda": torch.version.cuda, "tape_sha256": args.tape_sha256})
    write(args.out / "verdict.json", report)
    if args.two_cohort_overlap:
        records = [json.loads((args.out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
        write(args.out / "overlap.json", overlap_report(records))
        if args.profile_two_cohort_overlap:
            write(args.out / "overlap-profile.json", overlap_profile_report(records))


if __name__ == "__main__":
    main()
