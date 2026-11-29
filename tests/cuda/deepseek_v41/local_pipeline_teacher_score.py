"""Private V100 teacher-forced v1 corpus scorer for eager PP2 or the matched TP8 control."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from secrets import token_bytes
from time import monotonic
from types import SimpleNamespace

import local_pipeline_actual as actor


TOKENS_SHA256 = "e1a6e26654da494e6f2e56db0d0904fd41e1c3e6222887b640c9228bb1cb3605"
PHASE_COUNTS = (4522, 2645)
DOCUMENT_COUNT = 16
CAPACITY = 688
TOP = 20
TRANSPORT_SECONDS = 240
WORKER_SECONDS = 1200


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    kind: str
    prompt: tuple[int, ...]
    continuation: tuple[int, ...]

    def frames(self):
        yield actor.Frame(
            f"{self.id}/prefill", ((0, 0, len(self.prompt)),), self.prompt,
            tuple(enumerate((*self.prompt[1:], self.continuation[0]))))
        for offset, (token, successor) in enumerate(zip(self.continuation, self.continuation[1:])):
            position = len(self.prompt) + offset
            yield actor.Frame(f"{self.id}/decode", ((0, position, 1),), (token,), ((0, successor),))


def frozen_documents(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("teacher scoring needs the bounded frozen v1 token file")
    data = path.read_bytes()
    if sha256(data).hexdigest() != TOKENS_SHA256:
        raise ValueError("teacher scoring needs the exact DeepSeek v1 token file")
    raw = json.loads(data)
    if raw["schema"] != "tensorfold.quality-corpus-tokens" or raw["version"] != 1:
        raise ValueError("unexpected v1 corpus token schema")
    docs = tuple(Document(rec["id"], rec["kind"], tuple(rec["prompt"]), tuple(rec["continuation"]))
                 for rec in raw["documents"])
    prefill = sum(len(doc.prompt) for doc in docs)
    decode = sum(len(doc.continuation) - 1 for doc in docs)
    if (len(docs) != DOCUMENT_COUNT or len({doc.id for doc in docs}) != DOCUMENT_COUNT
            or (prefill, decode) != PHASE_COUNTS or any(
                not doc.id or not doc.kind or len(doc.prompt) < 2 or not doc.continuation
                or len(doc.prompt) + len(doc.continuation) > CAPACITY
                or any(type(token) is not int or not 0 <= token < actor.VOCAB
                       for token in (*doc.prompt, *doc.continuation)) for doc in docs)):
        raise ValueError("v1 corpus rows or token IDs are outside the frozen contract")
    return docs


def frame_bytes(document_index, frame):
    framing = f"{TOKENS_SHA256}/{document_index}/".encode()
    return framing + actor.logical_frame(frame)


def update_trace(trace, frame):
    trace.update(len(frame).to_bytes(4, "little"))
    trace.update(frame)


def describe(documents, layout, degree, context):
    frames, max_bytes, max_tokens = 0, 0, 0
    trace = sha256()
    for index, document in enumerate(documents):
        for frame in document.frames():
            wire = frame_bytes(index, frame)
            update_trace(trace, wire)
            frames += 1
            max_bytes = max(max_bytes, len(wire))
            max_tokens = max(max_tokens, len(frame.ids))
    return {"layout": layout, "etp": degree, "context": context, "vocabulary": actor.VOCAB,
            "tokens_sha256": TOKENS_SHA256, "phase_counts": list(PHASE_COUNTS), "frames": frames,
            "fixed_slot_capacity": CAPACITY, "max_frame_bytes": max_bytes, "max_tokens": max_tokens,
            "causal_sha256": trace.hexdigest(), "decode_mode": "serial", "execution": "eager-target",
            "expert_order": "identity", "worker_timeout_s": WORKER_SECONDS}


def score_records(targets, start, packet, origin=None):
    logprobs, tops, top_ids = packet
    result = []
    for offset, (token, lp, ids, scores) in enumerate(zip(targets, logprobs, top_ids, tops, strict=True)):
        if (not isfinite(lp) or lp > 0 or len(ids) != TOP or len(scores) != TOP or len(set(ids)) != TOP
                or any(type(i) is not int or not 0 <= i < actor.VOCAB for i in ids)
                or any(not isfinite(value) or value > 0 for value in scores)):
            raise ValueError("teacher scoring returned malformed normalized vocabulary probabilities")
        result.append({"position": start + offset, "id": token, "logprob": lp,
                       "top": [[i, s] for i, s in zip(ids, scores, strict=True)],
                       **({"origin": origin} if origin is not None else {})})
    return result


def checked_shard(local, count, group, device):
    import torch

    if (not isinstance(local, torch.Tensor) or local.shape != (count, actor.VOCAB // group.size)
            or local.dtype != torch.float32
            or local.device != device):
        raise ValueError("teacher scoring requires the ordered stage-owned FP32 vocabulary shard")
    return local


def full_row(local, token, group):
    import torch

    values = group.gather(local)
    if values.shape != (1, actor.VOCAB):
        raise ValueError("teacher scoring did not gather a full vocabulary row")
    if group.world.rank:
        return None
    logprobs = torch.log_softmax(values[0], -1)
    top, ids = torch.topk(logprobs, TOP)
    return [float(logprobs[token])], [top.tolist()], [ids.tolist()]


def score_frame(target, stage, step, boundary, targets, prefill, position, score_peer):
    import torch
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    if stage is not None and stage.owns_input:
        return target.forward_stage(step)
    count = len(targets)
    rows = torch.arange(count, device=target.device)
    start = position + 1
    if prefill:
        # Match Engine._end: the prompt head scores the entire chunk, but its
        # terminal row is rescored with the standalone one-row head.
        state = target.begin(step) if stage is None else target._resume_stage(step, boundary)
        target.layers(state, target.units)
        local = checked_shard(target.end(state, rows), count, target.c, target.device)
        prompt = DS41Engine._score_rows(score_peer, local, targets)
        del local
        local = target.end(state, rows[-1:])
    else:
        local = target.forward(step, rows) if stage is None else target.forward_stage(step, rows, boundary=boundary)
    terminal = full_row(checked_shard(local, 1, target.c, target.device), targets[-1], target.c)
    if terminal is None:
        return None
    if not prefill:
        return score_records(targets, start, terminal, [0, 1])
    prompt = tuple(values[:-1] for values in prompt)
    return score_records(targets[:-1], start, prompt) + score_records(targets[-1:], start + count - 1,
                                                                    terminal, "prompt-end")


def check_device(target):
    target.lattice.check()
    if (int(target.rotor_cache.status[0]) or target.hash_state is not None and int(target.hash_state.err)
            or any(int(state.err) for state in target.c2.values())):
        raise RuntimeError("teacher-forced PP2 target reported invalid device state")


def execute(rank, target, stage, world, fence, documents, plan, transport):
    import torch

    trace = sha256()
    seq = 0
    writer = 0 if stage is None else 4
    peer = SimpleNamespace(rank=target.w.rank, world=target.c.size, comm=target.c.world)
    scored = [] if rank == writer else None
    for index, document in enumerate(documents):
        target.reset_slot(0)
        progress = [0]
        results = {"id": document.id, "kind": document.kind, "prefill": [], "decode": [], "stats": {"drafted": 0}}
        for frame in document.frames():
            prefill = progress[0] == 0
            targets = tuple(token for _, token in frame.probes)
            wire = frame_bytes(index, frame)
            update_trace(trace, wire)

            def compute(boundary):
                step = actor.step_for(target, frame, progress)
                if not prefill:
                    step = replace(step, single_token_slots=True)
                return score_frame(target, stage, step, boundary, targets, prefill, frame.entries[0][1], peer)

            if transport is None:
                result = compute(None)
                torch.cuda.current_stream(target.device).synchronize()
            else:
                result = transport.execute(seq, len(frame.ids), wire, compute)
            check_device(target)
            progress[0] += len(frame.ids)
            seq += 1
            if scored is not None:
                phase = "prefill" if prefill else "decode"
                results[phase].extend(result)
        # No slot can be reset or a document published until both stages have
        # checked their local state and reached this document's frontier.
        if progress[0] != len(document.prompt) + len(document.continuation) - 1:
            raise ValueError("teacher forcing did not commit its exact input frontier")
        fence.wait()
        if scored is not None:
            scored.append(results)
    if (seq, trace.hexdigest()) != (plan["frames"], plan["causal_sha256"]):
        raise ValueError("teacher forcing consumed a different frame tape")
    return scored


def worker(rank, args, documents, plan, fence, namespace):
    import torch
    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.comm import open_comm
    from tensorfold.families.deepseek_v4.cuda.pipeline_transport import PipelineTransport
    from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    world = local = transport = primary = None
    owners = {}
    try:
        with torch.inference_mode():
            world = open_comm(rank, 8, "127.0.0.1", args.port, backend="nccl", timeout_s=TRANSPORT_SECONDS)
            stage = None if plan["layout"] == "tp8-eager" else LocalPipelineStage(rank // 4)
            if stage is not None:
                local = open_comm(rank % 4, 4, "127.0.0.1", args.port + 1 + stage.index,
                                  backend="nccl", timeout_s=TRANSPORT_SECONDS)
                transport = PipelineTransport(world, namespace, max_tokens=plan["max_tokens"],
                                              max_frame_bytes=plan["max_frame_bytes"], timeout_s=TRANSPORT_SECONDS)
            target, report = actor.build_target(rank, args.model, args.etp, world, stage, local or world, owners,
                                                plan["layout"], capacities=(CAPACITY,), context=args.context)
            fence.wait()
            scores = execute(rank, target, stage, world, fence, documents, plan, transport)
            actor.retire_target(target, report)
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
        try:
            torch.cuda.synchronize()
        except BaseException as error:
            fenced = False
            failures.append(error)
    for name, owner in owners.items():
        if name != "engram" or fenced:
            try:
                owner.close()
            except BaseException as error:
                failures.append(error)
    raise_failures(primary, failures)
    if scores is not None:
        actor.write(args.out / "score-owner.json", scores)
    report.update({"rank": rank, "pid": os.getpid(), "actor_sha256": actor.digest(Path(__file__)),
                   "score_owner": scores is not None, "causal_sha256": plan["causal_sha256"],
                   "frames": plan["frames"], "tokens_sha256": TOKENS_SHA256,
                   "score_sha256": actor.digest(args.out / "score-owner.json") if scores is not None else None})
    actor.write(args.out / f"rank-{rank}.json", report)


def check_docs(documents, scores):
    counts = [0, 0]
    for doc, actual in zip(documents, scores, strict=True):
        expected = ((0, (*doc.prompt[1:], doc.continuation[0])), (len(doc.prompt), doc.continuation[1:]))
        if actual["id"] != doc.id or actual["kind"] != doc.kind or actual["stats"] != {"drafted": 0}:
            raise ValueError("teacher score document identity differs")
        for i, ((start, ids), phase) in enumerate(zip(expected, ("prefill", "decode"), strict=True)):
            rows = actual[phase]
            for index, (token, row) in enumerate(zip(ids, rows, strict=True)):
                expected_origin = ([0, 1] if i else "prompt-end" if index + 1 == len(ids) else None)
                if (row["position"] != start + index + 1 or row["id"] != token or row.get("origin") != expected_origin
                        or not isfinite(row["logprob"])):
                    raise ValueError("teacher score row identity or phase differs")
            counts[i] += len(rows)
    if tuple(counts) != PHASE_COUNTS:
        raise ValueError("teacher score corpus phase counts differ")


def publish(args, plan, documents, seconds):
    records = [json.loads((args.out / f"rank-{r}.json").read_bytes()) for r in range(8)]
    tp8 = plan["layout"] == "tp8-eager"
    owner = 0 if tp8 else 4
    score_path = args.out / "score-owner.json"
    reference = records[0]
    identity = reference["checkpoint"]
    if len({record["pid"] for record in records}) != 8 or not reference["source_sha256"] or not reference["native"]:
        raise ValueError("teacher scoring lacks eight distinct worker identities or executable provenance")
    native = {key: (value["path"], value["sha256"]) for key, value in reference["native"].items()}
    score_bytes = score_path.read_bytes()
    score_sha = sha256(score_bytes).hexdigest()
    for rank, record in enumerate(records):
        start = 20 * (rank // 4)
        layers = list(range(40)) if tp8 else list(range(start, start + 20))
        page_bytes = 54400 if tp8 else 32640 if rank < 4 else 21760
        mapped = {key: (value["path"], value["sha256"]) for key, value in record["native"].items()}
        if (record["rank"] != rank or record["checkpoint"] != identity or record["pages_retired"] is not True
                or record["checkpoint_files"] != reference["checkpoint_files"] or record["model"] != reference["model"]
                or record["source_sha256"] != reference["source_sha256"] or mapped != native
                or record["actor_sha256"] != plan["actor_sha256"]
                or any(not value["segments"] for value in record["native"].values())
                or record["owned_layers"] != layers or record["page_bytes"] != page_bytes
                or record["engram_owner"] is not (tp8 or rank < 4)
                or record["local_experts"] != 384 * plan["etp"] // (8 if tp8 else 4)
                or record["compact_w576"] is not (plan["etp"] == 4)
                or record["pages"] != 11 or len(record["slot_grants"]) != 1
                or sorted(record["slot_grants"][0]) != list(range(11))
                or record["frames"] != plan["frames"] or record["causal_sha256"] != plan["causal_sha256"]
                or record["tokens_sha256"] != TOKENS_SHA256 or record["score_owner"] != (rank == owner)
                or record["score_sha256"] != (score_sha if rank == owner else None)):
            raise ValueError("teacher scoring lacks all eight matching rank receipts")
    scores = json.loads(score_bytes)
    check_docs(documents, scores)
    run = {"schema": "tensorfold.quality-run", "version": 1, "backend": "tensorfold", "label": plan["layout"],
           "top": TOP, "tokens_file": args.tokens.name, "tokens_sha256": TOKENS_SHA256, "decode_mode": "serial",
           "execution": plan["execution"], "causal_sha256": plan["causal_sha256"], "checkpoint": identity,
           "score_sha256": score_sha, "etp": plan["etp"], "context": plan["context"],
           "source_sha256": reference["source_sha256"], "native": native, "actor_sha256": plan["actor_sha256"],
           "runs": [{"seconds": round(seconds, 3), "documents": scores}]}
    actor.write(args.out / "quality.json", run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--layout", choices=("pp2", "tp8-eager"), default="pp2")
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--context", type=int, choices=(actor.CONTEXT, actor.FULL_CONTEXT), default=actor.FULL_CONTEXT)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    documents = frozen_documents(args.tokens)
    plan = describe(documents, args.layout, args.etp, args.context)
    if args.describe:
        print(json.dumps(plan, indent=2))
        return
    if (args.model is None or args.out is None or args.port is None or not 1024 <= args.port <= 65533
            or not args.out.is_absolute() or args.out.parent.resolve(strict=True) != args.out.parent
            or os.path.lexists(args.out) or os.environ.get("TRITON_INTERPRET", "0") != "0"
            or any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (args.model, args.model / "config.json"))):
        parser.error("native scoring requires an immutable model mount, a fresh absolute output and three ports")

    import torch

    hardware = actor.hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(hardware[0])
    (args.out / "topology.txt").write_text(hardware[1])
    plan.update({"actor_sha256": actor.digest(Path(__file__)), "torch": str(torch.__version__),
                 "torch_git": torch.version.git_version, "cuda": torch.version.cuda})
    actor.write(args.out / "plan.json", plan)
    fence = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=300)
    start = monotonic()
    workers = torch.multiprocessing.spawn(worker, args=(args, documents, plan, fence, token_bytes(16)),
                                          nprocs=8, join=False)
    actor.join_workers(workers, WORKER_SECONDS)
    if actor.hardware() != hardware or actor.digest(args.tokens) != TOKENS_SHA256:
        raise ValueError("hardware configuration or frozen corpus changed during scoring")
    publish(args, plan, documents, monotonic() - start)


if __name__ == "__main__":
    main()
