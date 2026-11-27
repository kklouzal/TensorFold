"""Private eight-V100 AEON TP8 vs local TP4/PP2 target bring-up.

Run only inside a verified exclusive dispatcher capsule with the frozen model,
source, tapes and serving runtime. This produces finite logits and score
diagnostics. It does not exercise HTTP admission, DFlash, or serving timing.
"""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
import gc
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
from stat import S_ISREG
from subprocess import check_output
from uuid import UUID


MODEL = "90c8601b1a439497bc15d8fba9e52990b45ea0cb"
TAPES_SHA = "e3cbe0265b2dbe4f23341bea0d12ad2509d39e2e94ab549bbf6d24dac9912258"
TAPES_BYTES = 17282
TOKENIZER_SHA = "9d0e1c859267d7cded7ad6c23bbb72a838536716fa4c37a3f5671b7918f59de4"
CONTEXT, HIDDEN, VOCAB = 262144, 2816, 262144
MAX_LOGIT_SHARD_BYTES = 12 * (VOCAB // 4) * 4  # Packed 12-row tail, output-stage TP4.
KV = "rotorquant-iso64-norm4-h64"
PAIRS = ((0, 4, "NV2"), (1, 5, "NV2"), (2, 6, "NV1"), (3, 7, "NV1"))


@dataclass(frozen=True, slots=True)
class Frame:
    label: str
    mode: str
    width: int
    slots: tuple[int, ...]
    starts: tuple[int, ...]
    tokens: tuple[int, ...]
    scores: tuple[tuple[int, int, int, int], ...]  # slot, position, token, following token

    @property
    def graph(self):
        return self.label == "packed-tail"


def frames(path):
    with path.open("rb") as stream:
        raw = stream.read(TAPES_BYTES + 1)
    if len(raw) != TAPES_BYTES or sha256(raw).hexdigest() != TAPES_SHA:
        raise ValueError("PP2 bring-up requires the exact frozen Gemma tape")
    document = json.loads(raw)
    if document["schema"] != "tensorfold.gemma4.pp2-bringup-tapes" or document["version"] != 1:
        raise ValueError("wrong Gemma tape schema")
    if document["tokenizer_sha256"] != TOKENIZER_SHA:
        raise ValueError("wrong Gemma tape tokenizer")
    tapes = document["tapes"]
    if len(tapes) != 3:
        raise ValueError("expected exactly three frozen tapes")
    tokens, starts = [], []
    for slot, (tape, expected) in enumerate(zip(tapes, (("cg-01", 39), ("tp-02", 522), ("tl-06", 517)), strict=True)):
        prompt, continuation = tape["prompt_ids"], tape["continuation_ids"]
        sequence = prompt + continuation
        if ((tape["id"], len(prompt)) != expected or tape["slot"] != slot or tape["initial_position"] != 0
                or tape["first_continuation_position"] != len(prompt) or len(continuation) != 7
                or any(type(token) is not int or not 0 <= token < VOCAB for token in sequence)
                or sha256(json.dumps(sequence, separators=(",", ":")).encode()).hexdigest() != tape["tape_sha256"]):
            raise ValueError(f"invalid canonical Gemma tape for slot {slot}")
        tokens.append(tuple(sequence))
        starts.append(len(prompt))

    def prompt(slot):
        seq, stop = tokens[slot], starts[slot]
        return Frame(f"prompt-{slot}", "prompt", stop, (slot,), (0,), seq[:stop],
                     ((slot, stop - 1, seq[stop - 1], seq[stop]),))

    def decode(label, slots, width):
        rows, targets = [], []
        for slot in slots:
            start, seq = starts[slot], tokens[slot]
            rows.extend(seq[start:start + width])
            targets.extend((slot, pos, seq[pos], seq[pos + 1]) for pos in range(start, start + width))
        return Frame(label, "decode", width, slots, tuple(starts[slot] for slot in slots), tuple(rows), tuple(targets))

    return (prompt(0), decode("ordinary-c1", (0,), 1), prompt(1), prompt(2), decode("packed-tail", (1, 2), 6))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def capture_logits(path, length, expected_sha):
    if type(length) is not int or not 0 < length <= MAX_LOGIT_SHARD_BYTES:
        raise ValueError("invalid logits shard extent")

    def opener(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    with open(path, "rb", buffering=0, opener=opener) as stream:
        info = os.fstat(stream.fileno())
        if not S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != length:
            raise ValueError("invalid logits shard file")
        owned = bytearray(length)
        with memoryview(owned) as view:
            offset = 0
            while offset < length:
                count = stream.readinto(view[offset:])
                if not count:
                    raise ValueError("logits shard was truncated during capture")
                offset += count
        if stream.read(1):
            raise ValueError("logits shard grew during capture")
    if sha256(owned).hexdigest() != expected_sha:
        raise ValueError("logits shard bytes differ from their rank receipt")
    return owned


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def hardware():
    import torch

    if torch.cuda.device_count() != 8 or any(torch.cuda.get_device_capability(i) != (7, 0) for i in range(8)):
        raise ValueError("requires exactly eight visible V100-class SM70 GPUs")
    raw = check_output(("nvidia-smi", "topo", "-m"), text=True, timeout=5)
    matrix = {}
    for line in raw.splitlines():
        fields = line.split()
        if len(fields) >= 9 and re.fullmatch(r"GPU[0-7]", fields[0]) and "X" in fields[1:9]:
            rank = int(fields[0][-1])
            if fields[1 + rank] != "X" or rank in matrix:
                raise ValueError("malformed physical NVLink topology")
            matrix[rank] = fields[1:9]
    if len(matrix) != 8 or any(matrix[a][b] != width or matrix[b][a] != width for a, b, width in PAIRS):
        raise ValueError("physical rank pairs differ from the verified PP2 transport")
    if any(matrix[a][b] not in ("NV1", "NV2") for a in range(8) for b in range(8)
           if a != b and a // 4 == b // 4):
        raise ValueError("stage-local ranks no longer share the verified NVLink quartet")
    query = check_output(("nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id", "--format=csv,noheader"),
                         text=True, timeout=5)
    cards = {}
    for line in query.splitlines():
        index, uuid, name, pci = (field.strip() for field in line.split(","))
        cards[int(index)] = {"uuid": uuid, "name": name, "pci": pci}
    for rank in range(8):
        visible = "GPU-" + str(UUID(str(torch.cuda.get_device_properties(rank).uuid).removeprefix("GPU-")))
        if cards[rank]["uuid"] != visible or "V100" not in cards[rank]["name"]:
            raise ValueError("CUDA order no longer matches the verified physical V100 order")
    return {"cards": cards, "links": matrix, "pairs": PAIRS}


def tensor_bytes(value):
    return memoryview(value.detach().cpu().contiguous().numpy()).cast("B")


def store_logits(output, role, rank, frame, value):
    import torch

    width = VOCAB // (8 if role == "tp8" else 4)
    if value.dtype != torch.float32 or tuple(value.shape) != (len(frame.scores), width) or not value.isfinite().all():
        raise ValueError(f"{role} rank {rank} produced incomplete or nonfinite logits for {frame.label}")
    raw = tensor_bytes(value)
    path = output / f"{role}-{rank}-{frame.label}.f32"
    with path.open("xb") as stream:
        stream.write(raw)
    return {"path": path.name, "sha256": sha256(raw).hexdigest(), "shape": list(value.shape)}


def execute(body, capture, peers):
    import torch

    value = body()
    if not capture:
        return value, None
    # Warm the exact tail on its attached slots, preserving all earlier prefix rows.
    saved = value.clone()
    torch.cuda.synchronize()
    peers.wait()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    peers.wait()
    with torch.cuda.graph(graph, stream=stream):
        value = body()
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.cuda.current_stream().synchronize()
    if not torch.equal(value.view(torch.int32), saved.view(torch.int32)):
        raise ValueError("within-topology captured and eager tail differ")
    # Caller owns this graph until its value and all dependent copies are retired.
    return value, graph


def run_target(rank, model, output, workload, world, local, order, peers, stage, etp, *, sharded=False):
    import torch

    from tensorfold.families.gemma4.sm70 import target as T, weights as W

    tp = 8 if stage is None else 4
    comm = world if stage is None else local
    role = "tp8" if stage is None else ("pp2-sharded" if sharded else "pp2")
    weights = W.load(model, rank % tp, world=tp, device=comm.device, expert_tensor_parallel_size=etp, stage=stage,
                     _shard_input_embedding=sharded and stage.owns_input)
    if (weights.config.hidden, weights.config.vocab, weights.config.layers) != (HIDDEN, VOCAB, 30):
        raise ValueError("wrong full Gemma geometry")
    target = T.Target(weights, comm, context=CONTEXT, slots=3, kv_format=KV)
    for slot in range(3):
        end = max(start + frame.width for frame in workload
                  for owner, start in zip(frame.slots, frame.starts, strict=True) if owner == slot)
        target.pool.attach(slot, -(-end // T.CHUNK) * T.CHUNK)
    records = []
    torch.cuda.synchronize()
    order.wait()
    for frame in workload:
        prompt = frame.mode == "prompt"
        mode = "last" if prompt else "all"
        layout = T.Layout(comm.device, frame.width, len(frame.slots), target.layout_heads)
        layout.stage(frame.slots, frame.starts, frame.tokens)
        layout.upload()
        inputs = layout.ids32.long()
        graph = residual = None
        report = {"label": frame.label, "capture": frame.graph}
        if stage is None:
            def body():
                return target.forward(inputs, layout, prompt=prompt, logits=mode)[0]

            value, graph = execute(body, frame.graph, peers)
            report["logits"] = store_logits(output, "tp8", rank, frame, value)
        elif stage.owns_input:
            def body():
                return target.forward_boundary(inputs, layout, prompt=prompt)[0]

            residual, graph = execute(body, frame.graph, peers)
            if (tuple(residual.shape) != (layout.rows, HIDDEN) or not residual.is_contiguous()
                    or residual.dtype != torch.float32 or not residual.isfinite().all()):
                raise ValueError("invalid pipeline residual publication")
            world.send(residual, rank + 4)
            torch.cuda.current_stream().synchronize()  # Release the sender's scratch borrow only here.
        else:
            residual = torch.empty((layout.rows, HIDDEN), dtype=torch.float32, device=comm.device)
            world.recv(residual, rank - 4)
            torch.cuda.current_stream().synchronize()  # Receive is complete before warm-up and capture.

            def body():
                return target.forward(None, layout, prompt=prompt, logits=mode, residual=residual)[0]

            value, graph = execute(body, frame.graph, peers)
            report["logits"] = store_logits(output, role, rank, frame, value)
        if residual is not None:
            wire = tensor_bytes(residual)
            report["boundary"] = {"peer": rank + 4 if stage.owns_input else rank - 4,
                                  "bytes": wire.nbytes, "sha256": sha256(wire).hexdigest()}
        torch.cuda.synchronize()
        del graph, residual
        order.wait()
        records.append(report)
    module = Path(target.ext.__file__).resolve(strict=True)
    inode = module.stat().st_ino
    if not any(line.endswith(" " + str(module)) and "x" in line.split()[1] and int(line.split()[4]) == inode
               for line in Path("/proc/self/maps").read_text().splitlines()):
        raise ValueError("target kernel image is not mapped executable")
    return {"frames": records, "pool_token_bytes": target.pool.token_bytes(), "capacities": target.pool.capacity,
            "target_weight_bytes": weights.nbytes(), "owned_layers": list(range(30) if stage is None else stage.layer_ids),
            "expert_geometry": [weights.expert_first, weights.expert_count, weights.expert_width],
            "target_source_sha256": digest(Path(T.__file__)), "loader_source_sha256": digest(Path(W.__file__)),
            "native_sha256": digest(module), "native_file": module.name}


def worker(rank, model, output, workload, port, order, stage_peers, etp, compare_stage0_embedding=False):
    import torch

    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.comm import open_comm
    from tensorfold.families.gemma4.sm70.weights import LocalPipelineStage

    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    world = local = primary = None
    results = {}

    def retire_between_targets():
        # Target/Pool form a cycle. Graphs and their scratch must retire before
        # loading another target on the same stage and communicator.
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        order.wait()

    try:
        with torch.inference_mode():
            world = open_comm(rank, 8, "127.0.0.1", port, backend="nccl", timeout_s=240,
                              row_reduce=True, fp32_rows=True)
            if not compare_stage0_embedding:
                results["tp8"] = run_target(rank, model, output, workload, world, None, order, order, None, etp)
                retire_between_targets()
            stage = LocalPipelineStage(rank // 4)
            local = open_comm(rank % 4, 4, "127.0.0.1", port + 1 + stage.index, backend="nccl",
                              timeout_s=240, row_reduce=True, fp32_rows=True)
            peers = stage_peers[stage.index]
            results["pp2"] = run_target(rank, model, output, workload, world, local, order, peers, stage, etp)
            if compare_stage0_embedding:
                retire_between_targets()
                results["pp2-sharded"] = run_target(rank, model, output, workload, world, local, order, peers, stage,
                                                    etp, sharded=True)
            torch.cuda.synchronize()
            gc.collect()
            order.wait()
    except BaseException as failure:
        primary = failure
    failures = []
    for comm in (local, world):
        if comm is not None:
            try:
                comm.close(abort=primary is not None)
            except BaseException as failure:
                failures.append(failure)
    raise_failures(primary, failures)
    write_json(output / f"rank-{rank}.json", {"rank": rank, "stage": rank // 4, **results})


def compare(output, workload, etp):
    import torch

    ranks = [json.loads((output / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    for rank, row in enumerate(ranks):
        if (row["rank"], row["stage"]) != (rank, rank // 4):
            raise ValueError("rank receipts incomplete")
        first = 15 * (rank // 4)
        for role, layers, tp in (("tp8", range(30), 8), ("pp2", range(first, first + 15), 4)):
            info = row[role]
            if (len(info["frames"]) != len(workload) or info["owned_layers"] != list(layers)
                    or info["capacities"] != [256, 768, 768]):
                raise ValueError("rank receipt changed the matched frames, layers, or slots")
            count = 128 * etp // tp
            if info["expert_geometry"] != [rank % tp // etp * count, count, 704 // etp]:
                raise ValueError("rank receipt changed the matched expert degree or rank slice")
    for field in ("target_source_sha256", "loader_source_sha256", "native_sha256"):
        if len({r[role][field] for r in ranks for role in ("tp8", "pp2")}) != 1:
            raise ValueError(f"{field} changed between the two paths")
    results = []
    for index, frame in enumerate(workload):
        for rank in range(8):
            for role in ("tp8", "pp2"):
                record = ranks[rank][role]["frames"][index]
                if record["label"] != frame.label or record["capture"] is not frame.graph:
                    raise ValueError("a rank processed the wrong frame or graph mode")
        for left, right, _ in PAIRS:
            send = ranks[left]["pp2"]["frames"][index]["boundary"]
            recv = ranks[right]["pp2"]["frames"][index]["boundary"]
            if (send["peer"], recv["peer"], send["bytes"], recv["bytes"], send["sha256"]) != (
                    right, left, 4 * len(frame.tokens) * HIDDEN, 4 * len(frame.tokens) * HIDDEN, recv["sha256"]):
                raise ValueError("rank-pair residual bytes differ")

        def full(role, selected):
            shards = []
            width = VOCAB // len(selected)
            for rank in selected:
                receipt = ranks[rank][role]["frames"][index]["logits"]
                expected = output / f"{role}-{rank}-{frame.label}.f32"
                shape = [len(frame.scores), width]
                size = shape[0] * shape[1]
                if receipt["path"] != expected.name or receipt["shape"] != shape:
                    raise ValueError("ordered logits shard receipt disagrees with the frame")
                owned = capture_logits(expected, 4 * size, receipt["sha256"])
                shards.append(torch.frombuffer(owned, count=size, dtype=torch.float32).view(shape))
            return torch.cat(shards, dim=1)

        stock = full("tp8", range(8))
        pp2 = full("pp2", range(4, 8))
        pos = []
        for row, (slot, position, token, next_id) in enumerate(frame.scores):
            a, b = stock[row], pp2[row]
            order_a, order_b = (torch.argsort(logits, descending=True, stable=True) for logits in (a, b))
            nll_a, nll_b = (-(logits.double().log_softmax(dim=0)[next_id].item()) for logits in (a, b))
            pos.append({"slot": slot, "position": position, "token": token, "target": next_id,
                        "tp8_nll": nll_a, "pp2_nll": nll_b, "delta_nll": nll_b - nll_a,
                        "top8_tp8": order_a[:8].tolist(), "top8_pp2": order_b[:8].tolist(),
                        "rank_tp8": (order_a == next_id).nonzero().item() + 1,
                        "rank_pp2": (order_b == next_id).nonzero().item() + 1,
                        "changed_logit_words": (a.view(torch.int32) != b.view(torch.int32)).sum().item(),
                        "changed_ranking_positions": (order_a != order_b).sum().item(),
                        "max_abs_logit_delta": (a.double() - b.double()).abs().max().item()})
        results.append({"frame": frame.label, "positions": pos})
    return results


def compare_stage0_shard(output, workload, etp):
    ranks = [json.loads((output / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    expected_weight_delta = -(VOCAB - VOCAB // 4) * HIDDEN * 2
    source_fields = ("target_source_sha256", "loader_source_sha256", "native_sha256", "native_file")
    roles = ("pp2", "pp2-sharded")
    if any(len({rank[role][field] for rank in ranks for role in roles}) != 1 for field in source_fields):
        raise ValueError("the PP2 embedding comparison requires one mapped kernel and implementation")
    weight_deltas = []
    for rank, row in enumerate(ranks):
        if (row["rank"], row["stage"]) != (rank, rank // 4):
            raise ValueError("wrong rank ordering in PP2 embedding comparison")
        a, b = (row[role] for role in roles)
        layer_ids = list(range(15 * row["stage"], 15 * (row["stage"] + 1)))
        local_experts = 128 * etp // 4
        for value in (a, b):
            if (value["expert_geometry"], value["capacities"], value["owned_layers"], len(value["frames"])) != (
                    [rank % 4 // etp * local_experts, local_experts, 704 // etp], [256, 768, 768],
                    layer_ids, len(workload)):
                raise ValueError("wrong ETP or owned state for same-topology embedding comparison")
        delta = b["target_weight_bytes"] - a["target_weight_bytes"]
        if delta != (expected_weight_delta if rank < 4 else 0) or a["pool_token_bytes"] != b["pool_token_bytes"]:
            raise ValueError("the embedding shard changed storage outside its local tied rows")
        weight_deltas.append(delta)
    for index, frame in enumerate(workload):
        for left, right, _ in PAIRS:
            frames = [ranks[rank][role]["frames"][index] for rank in (left, right) for role in roles]
            if any((value["label"], value["capture"]) != (frame.label, frame.graph) for value in frames):
                raise ValueError("divergent token frame or graph mode")
            wire = frames[0]["boundary"]["sha256"]
            for value, peer in zip(frames, (right, right, left, left), strict=True):
                if value["boundary"] != {"peer": peer, "bytes": 4 * len(frame.tokens) * HIDDEN, "sha256": wire}:
                    raise ValueError("stage-0 sharded embedding changed the FP32 pipeline residual")
            shape = [len(frame.scores), VOCAB // 4]
            raw = []
            for value, role in zip(frames[2:], roles, strict=True):
                logits = value["logits"]
                path = output / f"{role}-{right}-{frame.label}.f32"
                if (logits["path"], logits["shape"]) != (path.name, shape):
                    raise ValueError("incorrect tensor shard in same-topology embedding comparison")
                raw.append(capture_logits(path, 4 * shape[0] * shape[1], logits["sha256"]))
            if raw[0] != raw[1]:
                raise ValueError("stage-0 sharded embedding changed same-topology logits")
    return {"paired_frames": len(workload), "exact_fp32_vocabulary_rows": sum(len(frame.scores) for frame in workload),
            "exact_pair_handoffs": len(PAIRS) * len(workload), "named_target_weight_bytes_delta_by_rank": weight_deltas}


def main():
    import torch

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tapes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Commit attested by the surrounding sealed source capsule")
    parser.add_argument("--port", type=int, required=True, help="First of three reserved loopback rendezvous ports")
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), default=4, help="Expert tensor degree in both roles")
    parser.add_argument("--compare-stage0-embedding-shard", action="store_true",
                        help="Private same-degree TP4/PP2 replica versus stage-0 embedding shard diagnostic")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.source) or not 1024 <= args.port <= 65533:
        raise ValueError("requires the exact source receipt and three typed loopback ports")
    model = args.model.resolve(strict=True)
    if model.name != MODEL or digest(model / "tokenizer.json") != TOKENIZER_SHA:
        raise ValueError("requires the pinned AEON serving checkpoint and tokenizer")
    workload = frames(args.tapes)  # Authenticates the tape and validates each signed ID before creating the cohort.
    args.output.mkdir(mode=0o700)
    output = args.output.resolve(strict=True)
    write_json(output / "inputs.json", {"source": args.source, "model": str(model), "tokenizer": TOKENIZER_SHA,
                                      "checkpoint_config": digest(model / "config.json"),
                                      "fixture_sha256": digest(Path(__file__)),
                                      "tapes": TAPES_SHA, "kv": KV, "context": CONTEXT, "etp": args.etp,
                                      "torch": str(torch.__version__), "torch_git": torch.version.git_version,
                                      "cuda": torch.version.cuda,
                                      "frames": [asdict(frame) for frame in workload], "hardware": hardware()})
    torch.set_num_threads(1)
    os.environ.setdefault("TF_SMALL_GATHER_BYTES", "262144")
    if os.environ["TF_SMALL_GATHER_BYTES"] != "262144":
        raise ValueError("requires the serving SM70 mailbox size")
    context = torch.multiprocessing.get_context("spawn")
    order = context.Barrier(8, timeout=360)
    stage_peers = tuple(context.Barrier(4, timeout=360) for _ in range(2))
    torch.multiprocessing.spawn(worker, (model, output, workload, args.port, order, stage_peers, args.etp,
                                           args.compare_stage0_embedding_shard), nprocs=8)
    if args.compare_stage0_embedding_shard:
        write_json(output / "report.json", {"source": args.source, "tapes": TAPES_SHA, "model_revision": MODEL,
                                          "topology": "same-degree TP4/PP2 replica vs stage-0 embedding shard",
                                          "etp": args.etp, "scope": "exact target logits and wire, no capacity or timing",
                                          "comparison": compare_stage0_shard(output, workload, args.etp)})
        return
    write_json(output / "report.json", {"source": args.source, "tapes": TAPES_SHA, "model_revision": MODEL,
                                      "topology": "ordinary TP8 and serial two-stage TP4, same source", "etp": args.etp,
                                      "scope": "finite target logits and wire diagnostics, no serving or PPL qualification",
                                      "comparison": compare(output, workload, args.etp)})


if __name__ == "__main__":
    main()
