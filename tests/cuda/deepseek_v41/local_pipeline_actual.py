"""Private V100 model diagnostic for DeepSeek TP8 and local TP4 + PP2."""

from argparse import ArgumentParser
import csv
from dataclasses import asdict, dataclass
from datetime import timedelta
from hashlib import file_digest, sha256
from math import isfinite, log
import gc
import json
import os
from pathlib import Path
import re
from secrets import token_bytes
from stat import S_ISREG
import struct
from subprocess import check_output
from time import monotonic, monotonic_ns
from uuid import UUID


VOCAB = 129280
CONTEXT = 131072
FULL_CONTEXT = 1048576
PROMPT_ROWS = 8192
SHORT = 33
FORCED = 4
CONTINUATION_SEED = 20261129
CONTINUATION_ROLES = ("pp2-feedback", "pp2-replay")
_NEXT_TOKENS = struct.Struct("<II")
PAIRS = tuple((rank, rank + 4) for rank in range(4))
WIRE_FIELDS = (
    ("hidden", (4, 5120), "float32", 4),
    ("y", (5120,), "float16", 2),
    ("pre", (4,), "float32", 4),
    ("post", (4,), "float32", 4),
    ("comb", (4, 4), "float32", 4),
)
WIRE_ROW_BYTES = 92256
_ARM_TIMEOUT_S = 900  # The archived two-arm worker deadline was 1,800 seconds.


@dataclass(frozen=True, slots=True)
class Frame:
    label: str
    entries: tuple         # (logical slot, first position, count), exact order
    ids: tuple
    probes: tuple          # (flat row, next forced token or None for closed-loop decode)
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


def roles(compare_transports):
    return ("tp8", "pp2", "pp2-agreed") if compare_transports else ("tp8", "pp2")


def describe(workload, degree, compare_transports=False, continuation_rounds=None):
    plan = {
        "scope": "eager target-only forced tape, serialized TP8 then same-host TP4+PP2",
        "stage_layers": [[0, 20], [20, 40]], "context": CONTEXT, "kv": "rotorquant-iso64-norm4-h64",
        "peer_pairs": PAIRS, "etp": degree, "deferred_hc_bytes_per_row": WIRE_ROW_BYTES,
        "arms": roles(compare_transports), "worker_timeout_s": _ARM_TIMEOUT_S * len(roles(compare_transports)),
        "frames": [{"label": f.label, "entries": f.entries, "targets": f.probes, "reset": f.reset,
                     "ids_sha256": sha256(",".join(map(str, f.ids)).encode()).hexdigest()} for f in workload],
    }
    if continuation_rounds is not None:
        plan["continuation"] = {"rounds": continuation_rounds, "arms": CONTINUATION_ROLES, "prompt_rows": SHORT,
                                "sampled_seed": CONTINUATION_SEED, "top_p": 0.95}
        plan["worker_timeout_s"] += _ARM_TIMEOUT_S * len(CONTINUATION_ROLES)
    return plan


def hardware():
    import torch

    query = "index,name,uuid,compute_cap,driver_version,power.limit"
    raw = check_output(("nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"), text=True, timeout=5)
    devices = list(csv.reader(raw.splitlines(), skipinitialspace=True))
    if len(devices) != 8 or torch.cuda.device_count() != 8:
        raise ValueError("this diagnostic requires eight visible V100 devices")
    for rank, (index, name, uuid, major_minor, _, _) in enumerate(devices):
        visible = "GPU-" + str(UUID(str(torch.cuda.get_device_properties(rank).uuid).removeprefix("GPU-")))
        if (int(index) != rank or "V100" not in name or uuid != visible or major_minor != "7.0"
                or torch.cuda.get_device_capability(rank) != (7, 0)):
            raise ValueError("CUDA rank order or V100 capability differs from the physical roster")
    topo = check_output(("nvidia-smi", "topo", "-m"), text=True, timeout=5)
    matrix = {}
    for line in topo.splitlines():
        cols = line.split()
        if len(cols) >= 9 and re.fullmatch(r"GPU[0-7]", cols[0]) and "X" in cols[1:9]:
            rank = int(cols[0][-1])
            if rank in matrix or cols[1 + rank] != "X":
                raise ValueError("malformed topology")
            matrix[rank] = cols[1:9]
    links = (*PAIRS, *((a, b) for a in range(8) for b in range(a + 1, 8) if a // 4 == b // 4))
    if len(matrix) != 8 or any(matrix[a][b] != matrix[b][a] or not re.fullmatch(r"NV[1-9]\d*", matrix[a][b])
                               for a, b in links):
        raise ValueError("expected an NVLink for every local stage and paired peer connection")
    return raw, topo


def byte_views(packet, rows):
    """One contiguous uint8 message with disjoint, aligned typed field views."""
    import torch

    if (not 0 < rows <= PROMPT_ROWS or packet.dtype != torch.uint8
            or packet.shape != (rows * WIRE_ROW_BYTES,) or not packet.is_contiguous()):
        raise ValueError("wrong mHC packet geometry")
    at, views = 0, []
    for name, shape, dtype, width in WIRE_FIELDS:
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


def wire_receipt(packet, rank):
    return {"peer": rank ^ 4, "rows": packet.numel() // WIRE_ROW_BYTES, "bytes": packet.numel(),
            "sha256": packet_sha(packet)}


def handoff(world, target, step, boundary=None):
    """Serialized in-fixture transport witness. Each rank visits the same fixed frame order."""
    import torch
    from tensorfold.families.deepseek_v4.cuda.target import PipelineBoundary, SP_MIN, Shard

    rank, tokens = world.rank, step.ids.shape[0]
    local = rank % 4
    rows = tokens if tokens < SP_MIN else Shard.of(tokens, local, 4).rows
    packet = torch.empty(rows * WIRE_ROW_BYTES, dtype=torch.uint8, device=target.device)
    views = byte_views(packet, rows)
    if rank < 4:
        exact = boundary.take(local, tokens, rows, target.device)
        for (_, view), operand in zip(views, exact, strict=True):
            view.copy_(operand)
        world.send(packet, rank + 4)
        received = None
    else:
        world.recv(packet, rank - 4)
        received = PipelineBoundary(local, tokens, *(view for _, view in views))
    torch.cuda.current_stream(target.device).synchronize()
    return received, wire_receipt(packet, rank)


def context_profile(raw, context):
    from tensorfold.families.deepseek_v4.cuda.weights import Geometry

    geometry = Geometry.from_config(raw)
    rope = geometry.rope_parameters()
    if geometry.vocab != VOCAB or rope.context_limit < context:
        raise ValueError("unexpected ETP diagnostic checkpoint/RoPE profile for the requested context")
    return geometry, rope


def build_target(rank, model, degree, world, stage, stage_comm, owners, role, *, capacities=None, context=CONTEXT,
                 lattice_bank_mode=None):
    if capacities is None:
        capacities = (PROMPT_ROWS + FORCED, SHORT + FORCED)
    if (type(context) is not int or context not in (CONTEXT, FULL_CONTEXT)
            or type(capacities) is not tuple or not 0 < len(capacities) <= 32
            or any(type(tokens) is not int or not 0 < tokens <= context for tokens in capacities)):
        raise ValueError("native PP2 target requires bounded live-slot capacities")
    lattice_modes = (None, "separate", "shared")
    if lattice_bank_mode not in lattice_modes or (lattice_bank_mode is not None and (stage is None or degree != 2)):
        raise ValueError("the private lattice-bank comparison requires TP4+PP2 with ETP2")
    import torch

    from tensorfold.checkpoint_metadata import read_config
    from tensorfold.cuda.sm70 import ds41_lattice_moe
    from tensorfold.families.deepseek_v4.cuda import collectives, engram, pipeline_transport, target as target_source, weights
    from tensorfold.families.deepseek_v4.cuda.expert_placement import placement_identity
    from tensorfold.families.deepseek_v4.cuda.kernels import attention_ops, index_shard, mu_packed, mu_reindex
    from tensorfold.families.deepseek_v4.cuda.kernels.mu_packed import PackedLayout
    from tensorfold.families.deepseek_v4.cuda.target import BLOCK, Target

    raw = read_config(model)
    geometry, rope = context_profile(raw, context)
    dev = world.device
    with_files = weights.Shards(model / (raw.get("gguf_file") or raw["gguf_entrypoint"]),
                                 model / raw["engram_file"], bind_files=True)
    owners["files"] = with_files
    checkpoint_files = with_files.placement_files()
    if any(not os.statvfs(path).f_flag & os.ST_RDONLY for path, *_ in checkpoint_files):
        raise ValueError("the GGUF and Engram mounts must be read-only")
    facts = placement_identity(checkpoint_files, raw)
    # Context uses at most 21 bits, leaving its top byte for the private mode.
    startup_options = context | (lattice_modes.index(lattice_bank_mode) << 24)
    token = torch.tensor(list(bytes.fromhex(facts) + startup_options.to_bytes(4, "little")),
                         dtype=torch.uint8, device=dev)
    agree = torch.empty((8, token.numel()), dtype=torch.uint8, device=dev)
    world.all_gather(token, agree)
    if not torch.equal(agree, token.expand_as(agree)):
        raise ValueError("checkpoint identity, context or lattice-bank mode differs between ranks")
    tp = 8 if stage is None else 4
    local = rank % tp
    memory_owner = None
    if stage is None or stage.owns_input:
        entry = with_files.engram
        memory_owner = engram.HostEngram(
            entry.path, entry.offset, weights.engram_split(with_files, geometry),
            local, stage_comm.store, key=f"ds41/diagnostic-engram/{role}",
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
    if lattice_bank_mode is not None:
        torch.cuda.synchronize(dev)
        after_weights = torch.cuda.memory_allocated(dev)
        lattice_kwargs["shared_banks"] = lattice_bank_mode == "shared"
    lattice = ds41_lattice_moe.Workspace(dev, **lattice_kwargs)
    lattice_report = {}
    if lattice_bank_mode is not None:
        torch.cuda.synchronize(dev)
        shared = lattice.banks["gu"] is lattice.banks["dn"]
        if shared != lattice_kwargs["shared_banks"]:
            raise RuntimeError("the actual lattice bank ownership differs from the approved mode")
        lattice_report["lattice_workspace"] = {
            "mode": lattice_bank_mode, "tile": lattice.tile, "intermediate": lattice.intermediate,
            "bank_payload_bytes": lattice.nbytes, "allocated_after_weights_bytes": after_weights,
            "allocated_after_workspace_bytes": torch.cuda.memory_allocated(dev),
            "source_sha256": digest(Path(ds41_lattice_moe.__file__)),
        }
    pages = sum(-(-capacity // BLOCK) for capacity in capacities)
    target = Target(loaded, collectives.Collectives(stage_comm), slots=len(capacities) + 1, pages=pages,
                    max_tokens=PROMPT_ROWS, context=context, engram=memory_owner, device=dev,
                    lattice=lattice, rope=rope, layout=layout)
    for slot, capacity in enumerate(capacities):
        target.pool.attach(slot, capacity)
        target.reset_slot(slot)
    torch.cuda.synchronize(dev)
    grants = [list(target.pool.owned[slot]) for slot in range(len(capacities))]
    if len({page for row in grants for page in row}) != pages or target.pool.free:
        raise RuntimeError("diagnostic slots do not own the funded pages disjointly")
    return target, {"checkpoint": facts, "checkpoint_files": [[str(path), *stamp] for path, *stamp in checkpoint_files],
                    "model": {"rope": asdict(rope), "candidate_geometry": [geometry.candidate_source,
                               geometry.candidate_blocks, geometry.candidate_block]},
                    "owned_layers": list(local_layers), "page_bytes": layout.page_bytes,
                    "sources": sources, "pages": pages, "slot_grants": grants, "local_experts": len(loaded.local_experts),
                    "engram_owner": memory_owner is not None, "compact_w576": loaded.compact_expert_down,
                    **lattice_report,
                    "source_sha256": {module.__name__: digest(Path(module.__file__))
                                      for module in (target_source, weights, collectives, pipeline_transport, attention_ops,
                                                     index_shard, mu_packed, mu_reindex)}}


def step_for(target, frame, progress):
    import torch
    from tensorfold.families.deepseek_v4.cuda.target import DECODE_MAX, Step

    dev = target.device
    offsets, positions, token_req, slots, pages, prefill, decode = [0], [], [], [], [], [], []
    for request, (slot, start, count) in enumerate(frame.entries):
        if (start != progress[slot] or count <= 0
                or start + count > min(target.context, 64 * len(target.pool.owned[slot]))):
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
    table = [row + [-1] * (width - len(row)) for row in pages]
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


def logical_frame(frame):
    """Canonical host identity includes reset intent, slots, positions, tokens and probes."""
    return json.dumps(asdict(frame), separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")


def frame_inputs(target, frame, progress, *, score):
    import torch

    for slot in frame.reset:
        target.pool.detach(slot)
        target.pool.attach(slot, SHORT + FORCED)
        target.reset_slot(slot)
        progress[slot] = 0
    step = step_for(target, frame, progress)
    logits = torch.tensor([row for row, _ in frame.probes], dtype=torch.long, device=target.device) if score else None
    return step, logits


def agreed_step(rank, target, frame, sequence, progress, stage, transport):
    wire = None

    def inspect(packet):
        nonlocal wire
        wire = wire_receipt(packet, rank)

    def compute(incoming):
        # Build stage-local page tables and apply reset only after agreement.
        step, logits = frame_inputs(target, frame, progress, score=stage.owns_output)
        return target.forward_stage(step, logits, boundary=incoming)

    values = transport.execute(sequence, len(frame.ids), logical_frame(frame), compute, observe=inspect)
    return values, wire


def score_record(out, role, rank, label, values, expected):
    import torch

    if values.shape != expected or values.dtype != torch.float32 or not bool(torch.isfinite(values).all()):
        raise ValueError("invalid vocabulary shard in diagnostic tape")
    file = f"{role}-{rank}-{label}.f32"
    with (out / file).open("xb") as stream:
        stream.write(memoryview(values.cpu().contiguous().numpy().astype("<f4", copy=False)).cast("B"))
    return {"path": file, "shape": list(expected), "sha256": digest(out / file)}


def retire_target(target, report):
    import torch

    for slot in range(target.slots - 1):
        target.pool.detach(slot)
        target.reset_slot(slot)
    torch.cuda.synchronize(target.device)
    target.lattice.check()
    if int(target.rotor_cache.status[0]) != 0:
        raise RuntimeError("RotorQuant reported invalid operands in the diagnostic")
    if (target.hash_state is not None and int(target.hash_state.err)
            or any(int(state.err) for state in target.c2.values())):
        raise RuntimeError("Engram or C2 reported invalid state in the diagnostic")
    if target.pool.owned or len(target.pool.free) != target.pool.pages:
        raise RuntimeError("target did not retire all diagnostic slots")
    report["pages_retired"] = True
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(target.device)
    report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(target.device)
    report["native"] = native_files()


def execute(rank, model, degree, out, workload, world, comm, stage, fence, owners, *, transport=None):
    import torch

    baseline = stage is None
    role = "tp8" if baseline else "pp2" if transport is None else "pp2-agreed"
    dev = world.device
    torch.cuda.reset_peak_memory_stats(dev)
    started = monotonic_ns()
    target, report = build_target(rank, model, degree, world, stage, comm, owners, role)
    ready = monotonic_ns()
    report["target_setup_ns"] = ready - started
    report["ready_free_bytes"] = torch.cuda.mem_get_info(dev)[0]
    report["frames"] = []
    progress = [0, 0]
    for sequence, frame in enumerate(workload):
        values = wire = None
        if transport is not None:
            values, wire = agreed_step(rank, target, frame, sequence, progress, stage, transport)
        else:
            step, logits = frame_inputs(target, frame, progress, score=baseline or stage.owns_output)
            if baseline:
                values = target.forward(step, logits)
            elif stage.owns_input:
                _, wire = handoff(world, target, step, target.forward_stage(step))
            else:
                incoming, wire = handoff(world, target, step)
                values = target.forward_stage(step, logits, boundary=incoming)
                del incoming
        torch.cuda.synchronize(dev)
        fence.wait()
        row = {"label": frame.label, "probes": frame.probes, "wire": wire}
        if values is not None:
            row["logits"] = score_record(out, role, rank, frame.label, values,
                                         (len(frame.probes), VOCAB // (8 if baseline else 4)))
        for slot, start, count in frame.entries:
            progress[slot] = start + count
        report["frames"].append(row)
        fence.wait()
    retire_target(target, report)
    return report


def continuation_frame(prompt, sequence, previous=None):
    if type(prompt) is not tuple or len(prompt) != SHORT or type(sequence) is not int or not 0 <= sequence < FORCED:
        raise ValueError("continuation requires the short pinned prompt and bounded sequence")
    if sequence == 0:
        if previous is not None:
            raise ValueError("the first continuation frame starts from the prompt")
        return Frame("continuation-0", ((0, 0, SHORT), (1, 0, SHORT)), prompt + prompt,
                     ((SHORT - 1, None), (2 * SHORT - 1, None)))
    if (type(previous) is not tuple or len(previous) != 2
            or any(type(token) is not int or not 0 <= token < VOCAB for token in previous)):
        raise ValueError("continuation frame needs two prior vocabulary tokens")
    position = SHORT + sequence - 1
    return Frame(f"continuation-{sequence}", ((0, position, 1), (1, position, 1)), previous, ((0, None), (1, None)))


def continuation_policy():
    from tensorfold.engine.exact_sampling import Sampling

    return Sampling(seed=CONTINUATION_SEED, top_k=0, top_p=0.95)


def continuation_tokens(world, key, choices):
    # Rank zero reaches this handoff only after PipelineDecode has joined all
    # eight frame receipts. The following frame still goes through admission.
    if world.rank == 0:
        if (choices is None or len(choices) != 2
                or any(type(choice.token) is not int or not 0 <= choice.token < VOCAB for choice in choices)):
            raise ValueError("missing or invalid continuation choices")
        tokens = tuple(choice.token for choice in choices)
        world.store.set(key, _NEXT_TOKENS.pack(*tokens))
    else:
        world.store.wait([key], timedelta(seconds=240))
        raw = world.store.get(key)
        if len(raw) != _NEXT_TOKENS.size:
            raise ValueError("invalid continuation handoff size")
        tokens = _NEXT_TOKENS.unpack(raw)
        if any(token >= VOCAB for token in tokens):
            raise ValueError("invalid continuation vocabulary token")
    return tokens


def execute_continuation(rank, model, degree, out, prompt, rounds, world, comm, stage, fence, owners, namespace,
                         *, replay=None):
    import torch
    from tensorfold.families.deepseek_v4.cuda.pipeline_decode import DecodeRow, PipelineDecode

    feedback = replay is None
    role = CONTINUATION_ROLES[0 if feedback else 1]
    torch.cuda.reset_peak_memory_stats(world.device)
    target, report = build_target(rank, model, degree, world, stage, comm, owners, role)
    report["frames"] = []
    progress = [0, 0]
    transcript = []
    previous = None
    prefix = f"tensorfold/ds41/pp2-continuation/v1/{namespace.hex()}"
    if feedback:
        decode = PipelineDecode(world, target.c if stage.owns_output else None, namespace, max_tokens=2 * SHORT,
                                max_rows=2, max_frame_bytes=4096, vocabulary=VOCAB, timeout_s=240)
        owners["decode"] = decode
    for sequence in range(rounds):
        frame = continuation_frame(prompt, sequence, previous) if feedback else replay[sequence]
        frame_bytes = logical_frame(frame)
        values = wire = choices = None
        if feedback:
            position = SHORT + sequence
            rows = (DecodeRow(frame.probes[0][0], position),
                    DecodeRow(frame.probes[1][0], position, continuation_policy()))

            def compute(incoming, score_rows):
                nonlocal values
                step = step_for(target, frame, progress)
                if stage.owns_input:
                    return target.forward_stage(step)
                logits = torch.tensor(score_rows, dtype=torch.long, device=world.device)
                values = target.forward_stage(step, logits, boundary=incoming)
                return values

            def inspect(packet):
                nonlocal wire
                wire = wire_receipt(packet, rank)

            choices = decode.execute(sequence, len(frame.ids), frame_bytes, rows, compute, observe=inspect)
            if sequence + 1 < rounds:
                previous = continuation_tokens(world, f"{prefix}/{sequence}", choices)
        else:
            step, logits = frame_inputs(target, frame, progress, score=stage.owns_output)
            if stage.owns_input:
                _, wire = handoff(world, target, step, target.forward_stage(step))
            else:
                incoming, wire = handoff(world, target, step)
                values = target.forward_stage(step, logits, boundary=incoming)
                del incoming
        torch.cuda.synchronize(world.device)
        record = {"logical_sha256": sha256(frame_bytes).hexdigest(), "wire": wire}
        if stage.owns_output:
            record["logits"] = score_record(out, role, rank, frame.label, values, (2, VOCAB // 4))
        if choices is not None:
            record["choices"] = choices
        report["frames"].append(record)
        transcript.append(frame)
        for slot, start, count in frame.entries:
            progress[slot] = start + count
        fence.wait()
    if feedback:
        decode.close()
        del owners["decode"]
        if rank == 0:
            for sequence in range(rounds - 1):
                world.store.delete_key(f"{prefix}/{sequence}")
    retire_target(target, report)
    return report, tuple(transcript)


def worker(rank, model, degree, out, workload, port, fence, namespace, continuation):
    import torch
    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.comm import open_comm
    from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    local = world = transport = primary = None
    ownership = {}
    results = {}
    try:
        with torch.inference_mode():
            world = open_comm(rank, 8, "127.0.0.1", port, backend="nccl", timeout_s=240)
            results["tp8"] = execute(rank, model, degree, out, workload, world, world, None, fence, ownership)
            ownership["engram"].close()
            del ownership["engram"]
            gc.collect()
            torch.cuda.empty_cache()
            fence.wait()
            stage = LocalPipelineStage(rank // 4)
            local = open_comm(rank % 4, 4, "127.0.0.1", port + 1 + stage.index, backend="nccl", timeout_s=240)
            results["pp2"] = execute(rank, model, degree, out, workload, world, local, stage, fence, ownership)
            if stage.owns_input:
                ownership["engram"].close()
                del ownership["engram"]
            fence.wait()
            if namespace is not None:
                from tensorfold.families.deepseek_v4.cuda.pipeline_transport import PipelineTransport

                gc.collect()
                torch.cuda.empty_cache()
                transport = PipelineTransport(world, namespace, max_tokens=PROMPT_ROWS, timeout_s=240,
                                              max_frame_bytes=max(len(logical_frame(frame)) for frame in workload))
                results["pp2-agreed"] = execute(rank, model, degree, out, workload, world, local, stage, fence,
                                                ownership, transport=transport)
                transport.close()
                transport = None
                if stage.owns_input:
                    ownership["engram"].close()
                    del ownership["engram"]
                fence.wait()
            if continuation is not None:
                rounds, continuation_namespace = continuation
                prompt = workload[1].ids
                replay = None
                for role in CONTINUATION_ROLES:
                    gc.collect()
                    torch.cuda.empty_cache()
                    results[role], replay = execute_continuation(
                        rank, model, degree, out, prompt, rounds, world, local, stage, fence, ownership,
                        continuation_namespace, replay=replay)
                    if stage.owns_input:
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
    if transport is not None:
        try:
            transport.close()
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
        if kind in ("engram", "decode") and not fenced:
            # Failed device retirement leaves the mapping owned until process exit.
            continue
        try:
            owner.close()
        except BaseException as error:
            failures.append(error)
    raise_failures(primary, failures)
    write(out / f"rank-{rank}.json", {"rank": rank, "pid": os.getpid(), **results})


def compare(out, workload, degree, compare_transports=False):
    import numpy as np

    records = [json.loads((out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    arm_roles = roles(compare_transports)
    if ([record["rank"] for record in records] != list(range(8)) or len({r["pid"] for r in records}) != 8
            or any(set(record) != {"rank", "pid", *arm_roles} for record in records)
            or len({record[role]["checkpoint"] for record in records for role in arm_roles}) != 1):
        raise ValueError("incompatible diagnostic worker identities")
    reference = records[0]["tp8"]
    native_identity = {key: (value["path"], value["sha256"]) for key, value in reference["native"].items()}
    for rank, record in enumerate(records):
        first = 20 * (rank // 4)
        for role in arm_roles:
            expected = list(range(40)) if role == "tp8" else list(range(first, first + 20))
            arm = record[role]
            width = 8 if role == "tp8" else 4
            page = 54400 if role == "tp8" else 32640 if rank < 4 else 21760
            sources = {str(layer): ratio for layer, ratio in ((2, 2), (8, 2), (14, 2), (20, 1))
                       if layer in expected}
            if (arm["owned_layers"] != expected or arm["pages_retired"] is not True or arm["page_bytes"] != page
                    or arm["sources"] != sources
                    or arm["pages"] != 130 or len(arm["frames"]) != len(workload)
                    or list(map(len, arm["slot_grants"])) != [129, 1]
                    or sorted(arm["slot_grants"][0] + arm["slot_grants"][1]) != list(range(130))
                    or arm["checkpoint_files"] != reference["checkpoint_files"] or arm["model"] != reference["model"]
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
        for role in arm_roles:
            ranks = range(8) if role == "tp8" else range(4, 8)
            shards = []
            for rank in ranks:
                result = records[rank][role]["frames"][i]
                item = result["logits"]
                file = f"{role}-{rank}-{frame.label}.f32"
                path = out / file
                columns = VOCAB // (8 if role == "tp8" else 4)
                if (result["label"] != frame.label or result["probes"] != list(map(list, frame.probes))
                        or item["path"] != file or item["shape"] != [len(frame.probes), columns]
                        or path.is_symlink() or not path.is_file() or path.stat().st_size != len(frame.probes) * columns * 4
                        or digest(path) != item["sha256"]):
                    raise ValueError("a matching forced score shard is missing")
                values = np.fromfile(path, dtype="<f4").reshape(item["shape"])
                shards.append(values)
            groups[role] = np.concatenate(shards, axis=1)
        for role in arm_roles[1:]:
            for rank, peer in PAIRS:
                sent, received = (records[r][role]["frames"][i] for r in (rank, peer))
                a, b = sent["wire"], received["wire"]
                rows = len(frame.ids)
                if rows == PROMPT_ROWS:
                    rows //= 4
                if ("logits" in sent or sent["label"] != frame.label or sent["probes"] != list(map(list, frame.probes))
                        or (a["peer"], b["peer"]) != (peer, rank)
                        or a["rows"] != rows or a["bytes"] != WIRE_ROW_BYTES * rows
                        or not re.fullmatch(r"[0-9a-f]{64}", a["sha256"])
                        or any(a[k] != b[k] for k in ("rows", "bytes", "sha256"))):
                    raise ValueError("the exact deferred mHC byte handoff differs")
                if role == "pp2-agreed" and a != records[rank]["pp2"]["frames"][i]["wire"]:
                    raise ValueError("the agreed-frame transport changed the donor wire bytes")
        if compare_transports and not np.array_equal(groups["pp2"].view("<u4"), groups["pp2-agreed"].view("<u4")):
            raise ValueError("the agreed-frame transport changed the donor logits bytes")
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
        for role in arm_roles:
            initial, reset = (records[rank][role]["frames"][i].get("logits") for i in (1, len(workload) - 1))
            if initial != reset and (initial is None or reset is None or initial["sha256"] != reset["sha256"]):
                raise ValueError("short-prompt replay after slot retirement changed the same-layout output")
    result = {"checkpoint": reference["checkpoint"], "model": reference["model"],
              "checkpoint_files": reference["checkpoint_files"], "source_sha256": reference["source_sha256"],
              "scores": observations, "all_paired_boundaries_exact": True, "same_layout_short_reuse_exact": True}
    if compare_transports:
        result["agreed_frame_matches_donor_wire_and_logits"] = True
    return result


def compare_continuation(out, prompt, rounds, sampled_token):
    """Prove each generated frame and each selected token against donor replay."""
    import numpy as np

    records = [json.loads((out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    identity = ("checkpoint", "checkpoint_files", "model", "source_sha256", "owned_layers", "engram_owner",
                "local_experts", "compact_w576", "page_bytes", "sources", "pages", "slot_grants")
    for record in records:
        donor = record["pp2"]
        for role in CONTINUATION_ROLES:
            arm = record[role]
            if (any(arm[key] != donor[key] for key in identity) or arm["pages_retired"] is not True
                    or len(arm["frames"]) != rounds
                    or {key: (value["path"], value["sha256"]) for key, value in arm["native"].items()}
                    != {key: (value["path"], value["sha256"]) for key, value in donor["native"].items()}):
                raise ValueError("continuation changed stage identity, scope or retirement")

    result = []
    previous = None
    columns = VOCAB // 4
    for sequence in range(rounds):
        expected = continuation_frame(prompt, sequence, previous)
        identity_bytes = sha256(logical_frame(expected)).hexdigest()
        for role in CONTINUATION_ROLES:
            for rank, record in enumerate(records):
                frame = record[role]["frames"][sequence]
                if (frame["logical_sha256"] != identity_bytes or ("logits" in frame) != (rank >= 4)
                        or ("choices" in frame) != (rank == 0 and role == CONTINUATION_ROLES[0])):
                    raise ValueError("continuation frame or feedback ownership disagrees with the prior token")
        for left, right in PAIRS:
            outgoing = records[left][CONTINUATION_ROLES[1]]["frames"][sequence]["wire"]
            incoming = records[right][CONTINUATION_ROLES[1]]["frames"][sequence]["wire"]
            rows = len(expected.ids)  # this short tape never enters the sequence-parallel row split
            if (outgoing["peer"] != right or incoming["peer"] != left or outgoing["rows"] != rows
                    or outgoing["bytes"] != WIRE_ROW_BYTES * rows or not re.fullmatch(r"[0-9a-f]{64}", outgoing["sha256"])
                    or any(outgoing[key] != incoming[key] for key in ("rows", "bytes", "sha256"))
                    or outgoing != records[left][CONTINUATION_ROLES[0]]["frames"][sequence]["wire"]
                    or incoming != records[right][CONTINUATION_ROLES[0]]["frames"][sequence]["wire"]):
                raise ValueError("continuation feedback and replay changed the paired boundary")

        replayed = []
        for rank in range(4, 8):
            scores, digests = [], []
            for role in CONTINUATION_ROLES:
                item = records[rank][role]["frames"][sequence]["logits"]
                file = f"{role}-{rank}-{expected.label}.f32"
                path = out / file
                if (item["path"] != file or item["shape"] != [2, columns] or path.is_symlink()
                        or not path.is_file() or path.stat().st_size != 2 * columns * 4
                        or digest(path) != item["sha256"]):
                    raise ValueError("invalid continuation score shard")
                scores.append(np.fromfile(path, dtype="<f4").reshape(2, columns))
                digests.append(item["sha256"])
            if digests[0] != digests[1] or not np.isfinite(scores[1]).all():
                raise ValueError("continuation feedback and replay changed the raw logits")
            replayed.append(scores[1])
        full = np.concatenate(replayed, axis=1)
        position = SHORT + sequence
        picked = (int(full[0].argmax()), sampled_token(full[1], position))
        choices = records[0][CONTINUATION_ROLES[0]]["frames"][sequence]["choices"]
        if (type(choices) is not list or len(choices) != 2 or any(
                type(choice) is not list or len(choice) != 2 or type(choice[0]) is not int or type(choice[1]) is not float
                or type(token) is not int or not 0 <= token < VOCAB or choice[0] != token
                or not abs(choice[1]) <= np.finfo(np.float32).max
                or struct.pack("<f", choice[1]) != struct.pack("<f", float(full[i, token]))
                for i, (token, choice) in enumerate(zip(picked, choices, strict=True)))):
            raise ValueError("continuation feedback differs from replay token or score")
        result.append({"position": position, "tokens": picked, "scores": [choice[1] for choice in choices],
                       "logical_sha256": identity_bytes})
        previous = picked
    return {"rank_zero_choices_match_replay": True, "feedback_and_replay_wire_and_logits_exact": True,
            "rounds": result, "sampling_seed": CONTINUATION_SEED}


def join_workers(workers, timeout_s):
    """Bound the worker group, including ranks stopped inside native calls."""
    from tensorfold.cleanup import raise_failures

    deadline = monotonic() + timeout_s
    try:
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("DeepSeek diagnostic worker group exceeded its deadline")
            if workers.join(timeout=remaining):
                return
    except BaseException as primary:
        failures = []
        for process in workers.processes:
            try:
                if process.is_alive():
                    process.kill()
            except BaseException as error:
                failures.append(error)
        for process in workers.processes:
            try:
                process.join(timeout=10)
                if process.is_alive():
                    raise RuntimeError(f"DeepSeek diagnostic worker {process.pid} did not retire")
            except BaseException as error:
                failures.append(error)
        raise_failures(primary, failures)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tape", type=Path, required=True)
    parser.add_argument("--tape-sha256", required=True)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--compare-transports", action="store_true", help="compare donor and agreed-frame PP2")
    parser.add_argument("--continuation-rounds", type=int, choices=range(2, FORCED + 1), metavar="N",
                        help="also exercise bounded closed-loop TP4+PP2 decode and donor replay")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--etp", type=int, choices=(4, 2, 1), default=4)
    args = parser.parse_args()
    if args.continuation_rounds is not None and not args.compare_transports:
        parser.error("continuation requires --compare-transports before its independent replay")
    workload = frames(args.tape, args.tape_sha256)
    plan = describe(workload, args.etp, args.compare_transports, args.continuation_rounds)
    if args.describe:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return
    if args.model is None or args.out is None or args.port is None or not 1024 <= args.port <= 65533:
        parser.error("native diagnostic needs the pinned model, fresh absolute output and three rendezvous ports")
    if os.environ.get("TRITON_INTERPRET", "0") != "0":
        parser.error("native diagnostic requires TRITON_INTERPRET=0")
    if (not args.out.is_absolute() or args.out.parent.resolve(strict=True) != args.out.parent
            or os.path.lexists(args.out)
            or any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (args.model, args.model / "config.json"))):
        parser.error("native diagnostic requires fresh output and an immutable checkpoint mount")

    import torch

    raw, topo = hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    plan["collectives"] = {"tp8_small_gather_bytes": 262144, "tp8_small_allreduce": True, "tp4_reduction": "nccl"}
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(raw)
    (args.out / "topology.txt").write_text(topo)
    write(args.out / "plan.json", plan)
    context = torch.multiprocessing.get_context("spawn")
    barrier = context.Barrier(8, timeout=300)
    namespace = token_bytes(16) if args.compare_transports else None
    continuation = None
    if args.continuation_rounds is not None:
        continuation_namespace = token_bytes(16)
        if continuation_namespace == namespace:
            raise RuntimeError("continuation requires a distinct cohort namespace")
        continuation = args.continuation_rounds, continuation_namespace
    workers = torch.multiprocessing.spawn(worker, args=(args.model, args.etp, args.out, workload, args.port, barrier,
                                                       namespace, continuation), nprocs=8, join=False)
    join_workers(workers, plan["worker_timeout_s"])
    if hardware() != (raw, topo):
        raise RuntimeError("GPU roster, topology or power cap changed during the diagnostic")
    report = compare(args.out, workload, args.etp, args.compare_transports)
    report.update({"etp": args.etp, "torch": str(torch.__version__), "torch_git": torch.version.git_version,
                   "cuda": torch.version.cuda, "tape_sha256": args.tape_sha256,
                   "actor_sha256": digest(Path(__file__))})
    if continuation is not None:
        from tensorfold.cuda.sampling import sample_rows

        def oracle(row, position):
            token, = sample_rows(torch.from_numpy(row).view(1, -1).to("cuda:0"), (position,), continuation_policy())
            return token

        result = compare_continuation(args.out, workload[1].ids, args.continuation_rounds, oracle)
        result.update({"checkpoint": report["checkpoint"], "tape_sha256": args.tape_sha256, "etp": args.etp})
        write(args.out / "continuation.json", result)
        report["continuation_replay_verified"] = True
    write(args.out / "verdict.json", report)


if __name__ == "__main__":
    main()
