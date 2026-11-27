"""Private eight-V100 AEON TP8 vs local TP4/PP2 target bring-up.

Run only inside a verified exclusive dispatcher capsule with the frozen model,
source, tapes and serving runtime. This produces finite logits and score
diagnostics. It does not exercise HTTP admission, DFlash, or serving timing.
"""

from argparse import ArgumentParser
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import gc
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
from subprocess import check_output
from uuid import UUID


MODEL = "90c8601b1a439497bc15d8fba9e52990b45ea0cb"
TAPES_SHA = "e3cbe0265b2dbe4f23341bea0d12ad2509d39e2e94ab549bbf6d24dac9912258"
TAPES_BYTES = 17282
TOKENIZER_SHA = "9d0e1c859267d7cded7ad6c23bbb72a838536716fa4c37a3f5671b7918f59de4"
CONTEXT, HIDDEN, VOCAB = 262144, 2816, 262144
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


def execute(body, capture, peers, trace=None):
    import torch

    value = body()
    observations = None
    if trace is not None:
        # Preserve original eager bytes before the observation can reuse scratch.
        original = value.clone()
        value, observations = trace()
        if not torch.equal(value.view(torch.int32), original.view(torch.int32)):
            raise ValueError("traced eager output disagrees with the ordinary eager call")
    if not capture:
        return value, None, observations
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
    return value, graph, observations


def run_target(rank, model, output, workload, world, local, order, peers, stage, trace_mode, replay_projection):
    import torch

    from tensorfold.families.gemma4.sm70 import target as T, weights as W

    tp = 8 if stage is None else 4
    comm = world if stage is None else local
    weights = W.load(model, rank % tp, world=tp, device=comm.device, expert_tensor_parallel_size=4, stage=stage)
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
    trace_key = "layer_trace"
    if trace_mode == "layers":
        from gemma4_local_pipeline_trace import Trace

        role = "tp8" if stage is None else "pp2"
        witness = Trace(target, output / f"{role}-{rank}.layer-trace.f32")
    elif trace_mode == "layer0_kv":
        from gemma4_local_pipeline_layer0_kv import KVTrace

        trace_key = "layer0_kv"
        witness = KVTrace(target, output)
    else:
        witness = nullcontext()
    with witness as trace:
        trace_bytes = run_frames(rank, output, workload, world, order, peers, stage, target, comm,
                                 records, trace, trace_key, replay_projection)
    module = Path(target.ext.__file__).resolve(strict=True)
    inode = module.stat().st_ino
    if not any(line.endswith(" " + str(module)) and "x" in line.split()[1] and int(line.split()[4]) == inode
               for line in Path("/proc/self/maps").read_text().splitlines()):
        raise ValueError("target kernel image is not mapped executable")
    result = {"frames": records, "pool_token_bytes": target.pool.token_bytes(), "capacities": target.pool.capacity,
            "target_weight_bytes": weights.nbytes(), "owned_layers": list(range(30) if stage is None else stage.layer_ids),
            "target_source_sha256": digest(Path(T.__file__)), "loader_source_sha256": digest(Path(W.__file__)),
            "native_sha256": digest(module), "native_file": module.name}

    if trace_bytes is not None:
        result["trace_bytes" if trace_mode == "layers" else "layer0_kv_bytes"] = trace_bytes
    return result


def run_frames(rank, output, workload, world, order, peers, stage, target, comm, records,
               trace, trace_key, replay_projection):
    import torch

    from tensorfold.families.gemma4.sm70.target import Layout

    for frame in workload:
        prompt = frame.mode == "prompt"
        mode = "last" if prompt else "all"
        layout = Layout(comm.device, frame.width, len(frame.slots), target.layout_heads)
        layout.stage(frame.slots, frame.starts, frame.tokens)
        layout.upload()
        inputs = layout.ids32.long()
        graph = residual = None
        report = {"label": frame.label, "capture": frame.graph}

        frame_trace = trace if trace_key == "layer_trace" or not prompt else None
        project = replay_projection and prompt

        def observe():
            scope = nullcontext()
            if project:
                from gemma4_local_pipeline_projection import observe as observe_projection

                scope = observe_projection(target, output, frame.label, rank, stage)
            with scope:
                if frame_trace is not None:
                    return frame_trace.run(frame, inputs if stage is None or stage.owns_input else None,
                                           layout, prompt, mode, residual)
                return body(), None

        # The hook can be rank-selective. This extra eager call still
        # participates on every rank of the enclosing target collective.
        observer = observe if frame_trace is not None or project else None
        if stage is None:
            def body():
                return target.forward(inputs, layout, prompt=prompt, logits=mode)[0]

            value, graph, layer_trace = execute(body, frame.graph, peers, observer)
            report["logits"] = store_logits(output, "tp8", rank, frame, value)
        elif stage.owns_input:
            def body():
                return target.forward_boundary(inputs, layout, prompt=prompt)[0]

            residual, graph, layer_trace = execute(body, frame.graph, peers, observer)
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

            value, graph, layer_trace = execute(body, frame.graph, peers, observer)
            report["logits"] = store_logits(output, "pp2", rank, frame, value)
        if layer_trace is not None:
            report[trace_key] = layer_trace
        if residual is not None:
            wire = tensor_bytes(residual)
            report["boundary"] = {"peer": rank + 4 if stage.owns_input else rank - 4,
                                  "bytes": wire.nbytes, "sha256": sha256(wire).hexdigest()}
        torch.cuda.synchronize()
        del graph, residual
        order.wait()
        records.append(report)
    return trace.offset if trace is not None else None


def worker(rank, model, output, workload, port, order, stage_peers, trace_mode, replay_projection):
    import torch

    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.comm import open_comm
    from tensorfold.families.gemma4.sm70.weights import LocalPipelineStage

    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    world = local = primary = None
    try:
        with torch.inference_mode():
            world = open_comm(rank, 8, "127.0.0.1", port, backend="nccl", timeout_s=240,
                              row_reduce=True, fp32_rows=True)
            stock = run_target(rank, model, output, workload, world, None, order, order, None,
                               trace_mode, replay_projection)
            # Target/Pool form a cycle. Drain work and retire the reference's model before loading TP4.
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            order.wait()
            stage = LocalPipelineStage(rank // 4)
            local = open_comm(rank % 4, 4, "127.0.0.1", port + 1 + stage.index, backend="nccl",
                              timeout_s=240, row_reduce=True, fp32_rows=True)
            pp2 = run_target(rank, model, output, workload, world, local, order, stage_peers[stage.index], stage,
                             trace_mode, replay_projection)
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
    write_json(output / f"rank-{rank}.json", {"rank": rank, "stage": rank // 4, "tp8": stock, "pp2": pp2})


def compare(output, workload):
    import torch

    ranks = [json.loads((output / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    for rank, row in enumerate(ranks):
        if (row["rank"], row["stage"]) != (rank, rank // 4):
            raise ValueError("rank receipts incomplete")
        first = 15 * (rank // 4)
        for role, layers in (("tp8", range(30)), ("pp2", range(first, first + 15))):
            info = row[role]
            if (len(info["frames"]) != len(workload) or info["owned_layers"] != list(layers)
                    or info["capacities"] != [256, 768, 768]):
                raise ValueError("rank receipt changed the matched frames, layers, or slots")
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
                if (receipt["path"] != expected.name or receipt["shape"] != shape
                        or expected.is_symlink() or not expected.is_file()
                        or expected.stat().st_size != 4 * size or digest(expected) != receipt["sha256"]):
                    raise ValueError("ordered logits shard receipt disagrees with the byte stream")
                shards.append(torch.from_file(str(expected), size=size, dtype=torch.float32).view(shape))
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


def main():
    import torch

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tapes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Commit attested by the surrounding sealed source capsule")
    parser.add_argument("--port", type=int, required=True, help="First of three reserved loopback rendezvous ports")
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument("--trace-layers", dest="trace_mode", action="store_const", const="layers",
                            help="Private native per-layer eager diagnostic")
    diagnostic.add_argument("--replay-layer0-kv", dest="trace_mode", action="store_const", const="layer0_kv",
                            help="Private same-operand replay of two matching layer-zero attention head pairs")
    parser.add_argument("--replay-layer0-projection", action="store_true",
                        help="Compare the layer-zero prompt GEMM shapes on identical loaded panels")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.source) or not 1024 <= args.port <= 65533:
        raise ValueError("requires the exact source receipt and three typed loopback ports")
    model = args.model.resolve(strict=True)
    if model.name != MODEL or digest(model / "tokenizer.json") != TOKENIZER_SHA:
        raise ValueError("requires the pinned AEON serving checkpoint and tokenizer")
    workload = frames(args.tapes)
    args.output.mkdir(mode=0o700)
    output = args.output.resolve(strict=True)
    inputs = {"source": args.source, "model": str(model), "tokenizer": TOKENIZER_SHA,
              "checkpoint_config": digest(model / "config.json"), "fixture_sha256": digest(Path(__file__)),
              "tapes": TAPES_SHA, "kv": KV, "context": CONTEXT, "torch": str(torch.__version__),
              "torch_git": torch.version.git_version, "cuda": torch.version.cuda,
              "frames": [asdict(frame) for frame in workload], "hardware": hardware()}
    if args.trace_mode == "layers":
        inputs["trace_sha256"] = digest(Path(__file__).with_name("gemma4_local_pipeline_trace.py"))
    elif args.trace_mode == "layer0_kv":
        inputs["layer0_kv_sha256"] = digest(Path(__file__).with_name("gemma4_local_pipeline_layer0_kv.py"))
    if args.replay_layer0_projection:
        inputs["projection_sha256"] = digest(Path(__file__).with_name("gemma4_local_pipeline_projection.py"))
    write_json(output / "inputs.json", inputs)
    torch.set_num_threads(1)
    os.environ.setdefault("TF_SMALL_GATHER_BYTES", "262144")
    if os.environ["TF_SMALL_GATHER_BYTES"] != "262144":
        raise ValueError("requires the serving SM70 mailbox size")
    context = torch.multiprocessing.get_context("spawn")
    order = context.Barrier(8, timeout=360)
    stage_peers = tuple(context.Barrier(4, timeout=360) for _ in range(2))
    torch.multiprocessing.spawn(worker, (model, output, workload, args.port, order, stage_peers,
                                         args.trace_mode, args.replay_layer0_projection), nprocs=8)
    result = compare(output, workload)
    write_json(output / "report.json", {"source": args.source, "tapes": TAPES_SHA, "model_revision": MODEL,
                                      "topology": "ordinary TP8 and serial two-stage TP4, same source",
                                      "scope": "finite target logits and wire diagnostics, no serving or PPL qualification",
                                      "comparison": result})
    if args.trace_mode == "layers":
        from gemma4_local_pipeline_trace import compare as compare_trace

        write_json(output / "layer-comparison.json", {"schema": "gemma4.pp2.layer-diagnostic.v1",
                                                      "frames": compare_trace(output, workload)})
    elif args.trace_mode == "layer0_kv":
        from gemma4_local_pipeline_layer0_kv import replay

        write_json(output / "layer0-kv-replay.json", replay(output, workload))
    if args.replay_layer0_projection:
        from gemma4_local_pipeline_projection import compare as compare_projection

        write_json(output / "projection-comparison.json", compare_projection(output))


if __name__ == "__main__":
    main()
