"""Private TP4+PP2 D0 batch diagnostic for frozen DeepSeek 8K matrix cells."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from secrets import token_bytes
import struct
from types import SimpleNamespace

import local_pipeline_actual as actor


CONCURRENCIES = (1, 8, 16, 32)


@dataclass(frozen=True, slots=True)
class Lane:
    key: str
    ids: tuple[int, ...]
    seed: int | None


def token_digest(ids):
    return sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def render_lanes(plan, corpus, mode, concurrency, repeat, encode):
    from tools import matrix_benchmark as bench

    lanes = []
    for slot in range(concurrency):
        key = bench.prompt_key(mode, "sync", concurrency, actor.PROMPT_ROWS, repeat, slot)
        entry = plan["prompts"].get(key)
        if (not isinstance(entry, dict) or entry["tokens"] != actor.PROMPT_ROWS
                or type(entry["start"]) is not int or type(entry["end"]) is not int
                or not 0 <= entry["start"] < entry["end"] <= len(corpus)):
            raise ValueError(f"matrix plan is missing a valid frozen 8K row {key}")
        text = bench.message(key, corpus[entry["start"]:entry["end"]])
        if bench.sha256(text.encode()) != entry["sha256"]:
            raise ValueError(f"regenerated matrix prompt {key} changed its bytes")
        body = bench.request_body(SimpleNamespace(model="deepseek-v4.1-flash", output_tokens=512), mode, key, text)
        ids = tuple(encode(body["messages"]))
        if len(ids) != actor.PROMPT_ROWS or any(type(token) is not int or not 0 <= token < actor.VOCAB for token in ids):
            raise ValueError(f"rendered matrix prompt {key} is not exactly 8192 vocabulary IDs")
        lanes.append(Lane(key, ids, body.get("seed")))
    return tuple(lanes)


def frozen_cell(args):
    from tokenizers import __version__
    from tensorfold.families.deepseek_v4.serving_v41 import V41ChatTemplate
    from tensorfold.token_metadata import load_tokenizer
    from tools import matrix_benchmark as bench

    with args.plan.open("rb") as stream:
        raw = stream.read((1 << 20) + 1)
    if len(raw) > 1 << 20 or sha256(raw).hexdigest() != args.plan_sha256:
        raise ValueError("native PP2 matrix cell requires the bounded pinned plan")
    plan = json.loads(raw)
    if (plan.get("schema") != bench.PLAN_SCHEMA or plan.get("version") != 1
            or plan.get("header") != bench.HEADER or plan.get("footer") != bench.FOOTER
            or plan.get("render") != "TensorFold DeepSeek-V4.1 native chat encoder, enable_thinking=False"
            or plan.get("tokenizers") != __version__):
        raise ValueError("matrix plan schema, rendering or tokenizer version differs")
    tokenizer_digest = actor.digest(args.tokenizer / "tokenizer.json")
    if tokenizer_digest != plan["tokenizer_sha256"]:
        raise ValueError("matrix plan tokenizer identity changed")
    template = V41ChatTemplate(args.tokenizer)
    if template.provenance()["sha256"] != plan["template_sha256"]:
        raise ValueError("matrix plan chat encoder identity changed")
    tokenizer = load_tokenizer(args.tokenizer)
    corpus = bench.load_corpus(args.corpus, plan["corpus_sha256"])

    def encode(messages):
        rendered = template.render(messages, tools=None, enable_thinking=False)
        return template.encode(tokenizer, rendered)

    lanes = render_lanes(plan, corpus, args.mode, args.concurrency, args.repeat, encode)
    identities = {"plan_sha256": args.plan_sha256, "corpus_sha256": plan["corpus_sha256"],
                  "tokenizer_sha256": tokenizer_digest, "template_sha256": plan["template_sha256"],
                  "tokenizers": __version__}
    return lanes, identities


def bind_model_tokenizer(model, expected_sha256):
    """Require the native model to interpret the frozen plan's exact token IDs."""
    tokenizer = model / "tokenizer.json"
    if not os.statvfs(tokenizer).f_flag & os.ST_RDONLY:
        raise ValueError("native PP2 batch requires an immutable model tokenizer")
    digest = actor.digest(tokenizer)
    if digest != expected_sha256:
        raise ValueError("native PP2 model tokenizer differs from the frozen matrix plan")
    return digest


def model_context_receipt(model, context, expected_tokenizer):
    from tensorfold.checkpoint_metadata import read_config

    config = model / "config.json"
    if not os.statvfs(config).f_flag & os.ST_RDONLY:
        raise ValueError("native PP2 batch requires an immutable model context configuration")
    _, rope = actor.context_profile(read_config(model), context)
    return {"model_config_sha256": actor.digest(config),
            "model_tokenizer_sha256": bind_model_tokenizer(model, expected_tokenizer),
            "model_context_limit": rope.context_limit, "rope_factor": rope.factor}


def planned_state(context, slots, output_tokens, stage, *, pages=None):
    from tensorfold.families.deepseek_v4.cuda.kernels.kv_pack import C_DIM, ROTOR_ROW
    from tensorfold.families.deepseek_v4.cuda.kernels.mu_packed import RING
    from tensorfold.families.deepseek_v4.cuda.target import BLOCK

    if pages is None:
        pages = -(-(actor.PROMPT_ROWS + output_tokens) // BLOCK) * slots
    rope = {"shape": [16385, 64], "dtype": "torch.float32", "bytes": 16385 * 64 * 4}
    physical = slots + 1
    return {"context": context, "index_context": context, "max_prompt_rows": actor.PROMPT_ROWS,
            "physical_slots": physical, "page_tokens": BLOCK,
            "packed_pool_bytes": pages * (32640 if stage == 0 else 21760),
            "window_ring_bytes": 20 * physical * RING * ROTOR_ROW,
            "window_rope": rope, "compressed_rope": rope,
            "engram_context": context if stage == 0 else None,
            "engram_history_bytes": physical * 4 * 8 if stage == 0 else 0,
            "c2_partial_bytes": 3 * physical * 2 * C_DIM * 4 if stage == 0 else 0,
            "c2_committed_bytes": 3 * physical * 8 if stage == 0 else 0}


def state_receipt(target):
    def tensor_geometry(table):
        return {"shape": list(table.shape), "dtype": str(table.dtype), "bytes": table.nbytes}

    history = target.hash_state
    return {"context": target.context, "index_context": target.index_context, "max_prompt_rows": target.max_tokens,
            "physical_slots": target.slots, "page_tokens": target.pool.layout.block_size,
            "packed_pool_bytes": target.pool.cache.nbytes,
            "window_ring_bytes": sum(ring.nbytes for ring in target.pool.rings if ring is not None),
            "window_rope": tensor_geometry(target.window_rope), "compressed_rope": tensor_geometry(target.compressed_rope),
            "engram_context": None if history is None else history.max_context,
            "engram_history_bytes": 0 if history is None else history.history.nbytes,
            "c2_partial_bytes": sum(state.partial.nbytes for state in target.c2.values()),
            "c2_committed_bytes": sum(state.committed.nbytes for state in target.c2.values())}


def prompt_frames(lanes):
    return tuple(actor.Frame(f"prefill-{slot}", ((slot, 0, actor.PROMPT_ROWS),), lane.ids,
                             ((actor.PROMPT_ROWS - 1, None),)) for slot, lane in enumerate(lanes))


def decode_frame(previous, position):
    count = len(previous)
    return actor.Frame(f"decode-{position}", tuple((slot, position, 1) for slot in range(count)), previous,
                       tuple((row, None) for row in range(count)))


def add_trace(digest, sequence, frame_bytes):
    digest.update(struct.pack("<II", sequence, len(frame_bytes)))
    digest.update(frame_bytes)


def context_trace(context, trace_sha256):
    return sha256(context.to_bytes(4, "little") + bytes.fromhex(trace_sha256)).hexdigest()


def next_ids(world, fence, prefix, step, choices, slots):
    key = f"{prefix}/{step}"
    if world.rank == 0:
        if (choices is None or len(choices) != slots
                or any(type(choice.token) is not int or not 0 <= choice.token < actor.VOCAB for choice in choices)):
            raise ValueError("invalid committed PP2 choices for the next batch")
        world.store.set(key, struct.pack(f"<{slots}I", *(choice.token for choice in choices)))
    fence.wait()
    raw = world.store.get(key)
    if len(raw) != slots * 4:
        raise ValueError("invalid PP2 batch handoff width")
    ids = struct.unpack(f"<{slots}I", raw)
    if any(token >= actor.VOCAB for token in ids):
        raise ValueError("PP2 batch handoff contains a foreign vocabulary token")
    fence.wait()
    if world.rank == 0:
        world.store.delete_key(key)
    return ids


def execute_batch(rank, target, stage, world, fence, owners, namespace, lanes, output_tokens, top_p):
    import torch
    from tensorfold.engine.exact_sampling import Sampling
    from tensorfold.families.deepseek_v4.cuda.pipeline_decode import DecodeRow, PipelineDecode

    count = len(lanes)
    policies = tuple(None if lane.seed is None else Sampling(seed=lane.seed, top_k=0, top_p=top_p) for lane in lanes)
    prompts = prompt_frames(lanes)
    longest_batch = decode_frame((actor.VOCAB - 1,) * count, actor.PROMPT_ROWS + output_tokens - 2)
    # PipelineDecode also binds its bounded row and policy envelope. The
    # extra 4 KiB covers at most 32 rows and both fixed frame headers.
    max_frame_bytes = max(len(actor.logical_frame(frame)) for frame in (*prompts, longest_batch)) + 4096
    decode = PipelineDecode(world, target.c if stage.owns_output else None, namespace, max_tokens=actor.PROMPT_ROWS,
                            max_rows=count, max_frame_bytes=max_frame_bytes, vocabulary=actor.VOCAB, timeout_s=240)
    owners["decode"] = decode
    prefix = f"native-8k/{namespace.hex()}/committed"
    progress = [0] * count
    trace = sha256()
    first = []
    selected_scores = []

    def execute(sequence, frame, rows, ordinary):
        frame_bytes = actor.logical_frame(frame)

        def compute(incoming, score_rows):
            step = actor.step_for(target, frame, progress)
            if ordinary:
                step = replace(step, single_token_slots=True)
            if stage.owns_input:
                return target.forward_stage(step)
            scores = torch.tensor(score_rows, dtype=torch.long, device=target.device)
            return target.forward_stage(step, scores, boundary=incoming)

        choices = decode.execute(sequence, len(frame.ids), frame_bytes, rows, compute)
        for slot, position, length in frame.entries:
            progress[slot] = position + length
        add_trace(trace, sequence, frame_bytes)
        return choices

    for slot, frame in enumerate(prompts):
        choices = execute(slot, frame, (DecodeRow(actor.PROMPT_ROWS - 1, actor.PROMPT_ROWS, policies[slot]),), False)
        if rank == 0:
            first.append(choices[0])
    previous = next_ids(world, fence, prefix, 0, first if rank == 0 else None, count)
    tokens = [previous]
    if rank == 0:
        selected_scores.append(tuple(choice.score for choice in first))
    for i in range(1, output_tokens):
        position = actor.PROMPT_ROWS + i - 1
        frame = decode_frame(previous, position)
        rows = tuple(DecodeRow(slot, position + 1, policy) for slot, policy in enumerate(policies))
        choices = execute(count + i - 1, frame, rows, True)
        previous = next_ids(world, fence, prefix, i, choices, count)
        tokens.append(previous)
        if rank == 0:
            selected_scores.append(tuple(choice.score for choice in choices))
    decode.close()
    del owners["decode"]
    trace_sha256 = trace.hexdigest()
    return {"tokens": tokens, "trace_sha256": trace_sha256,
            "context_trace_sha256": context_trace(target.context, trace_sha256), "committed_input_frontiers": progress,
            "selected_scores": selected_scores if rank == 0 else None}


def worker(rank, args, out, lanes, fence, namespace):
    import torch
    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.comm import open_comm
    from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    local = world = primary = None
    owners = {}
    try:
        with torch.inference_mode():
            world = open_comm(rank, 8, "127.0.0.1", args.port, backend="nccl", timeout_s=240)
            stage = LocalPipelineStage(rank // 4)
            local = open_comm(rank % 4, 4, "127.0.0.1", args.port + 1 + stage.index, backend="nccl", timeout_s=240)
            capacities = (actor.PROMPT_ROWS + args.output_tokens,) * len(lanes)
            torch.cuda.reset_peak_memory_stats(world.device)
            target, report = actor.build_target(rank, args.model, args.etp, world, stage, local, owners,
                                                "pp2-batch", capacities=capacities, context=args.context)
            report["state"] = state_receipt(target)
            report["model_config_sha256"] = actor.digest(args.model / "config.json")
            report["ready_free_bytes"] = torch.cuda.mem_get_info(world.device)[0]
            report.update(execute_batch(rank, target, stage, world, fence, owners, namespace, lanes,
                                        args.output_tokens, args.top_p))
            actor.retire_target(target, report)
            del target
            if stage.owns_input:
                owners["engram"].close()
                del owners["engram"]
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
        try:
            torch.cuda.synchronize()
        except BaseException as error:
            fenced = False
            failures.append(error)
    for kind, owner in owners.items():
        if kind != "files" and not fenced:
            continue
        try:
            owner.close()
        except BaseException as error:
            failures.append(error)
    raise_failures(primary, failures)
    actor.write(out / f"rank-{rank}.json", {"rank": rank, "pid": os.getpid(), **report})


def compare(records, lanes, output_tokens, degree, *, context=actor.CONTEXT, model_binding=None, pool_shape=None):
    count = len(lanes)
    if ([r["rank"] for r in records] != list(range(8)) or len({r["pid"] for r in records}) != 8
            or len({r["checkpoint"] for r in records}) != 1):
        raise ValueError("PP2 batch needs one retired, same-checkpoint eight-rank cohort")
    reference = records[0]
    tokens = reference["tokens"]
    if (len(tokens) != output_tokens or any(len(row) != count or any(
            type(token) is not int or not 0 <= token < actor.VOCAB for token in row) for row in tokens)):
        raise ValueError("PP2 batch output is incomplete or outside the vocabulary")
    scores = reference["selected_scores"]
    if (len(scores) != output_tokens or any(len(row) != count or any(type(value) is not float or not isfinite(value)
            for value in row) for row in scores)):
        raise ValueError("PP2 rank-zero score receipt is incomplete or nonfinite")

    trace = sha256()
    for slot, frame in enumerate(prompt_frames(lanes)):
        add_trace(trace, slot, actor.logical_frame(frame))
    for i, previous in enumerate(tokens[:-1]):
        frame = decode_frame(tuple(previous), actor.PROMPT_ROWS + i)
        add_trace(trace, count + i, actor.logical_frame(frame))
    expected_trace = trace.hexdigest()
    bound_trace = context_trace(context, expected_trace)
    grant_size = -(-(actor.PROMPT_ROWS + output_tokens) // 64)
    slots, pages = (count, grant_size * count) if pool_shape is None else pool_shape
    frontiers = [actor.PROMPT_ROWS + output_tokens - 1] * count
    native = {name: (value["path"], value["sha256"]) for name, value in reference["native"].items()}
    for rank, record in enumerate(records):
        first = 0 if rank < 4 else 20
        sources = {"2": 2, "8": 2, "14": 2} if rank < 4 else {"20": 1}
        grants = record["slot_grants"]
        rope = record["model"]["rope"]
        wrong_model = model_binding is not None and (rope["context_limit"] != model_binding["model_context_limit"]
                                                      or rope["factor"] != model_binding["rope_factor"]
                                                      or record["model_config_sha256"] != model_binding["model_config_sha256"])
        if (any(record[key] != reference[key] for key in ("source_sha256", "model", "checkpoint_files"))
                or record["pages_retired"] is not True or record["owned_layers"] != list(range(first, first + 20))
                or record["engram_owner"] is not (rank < 4) or record["local_experts"] != 384 * degree // 4
                or record["compact_w576"] is not (degree == 4)
                or record["page_bytes"] != (32640 if rank < 4 else 21760) or record["pages"] != pages
                or record["sources"] != sources
                or record["state"] != planned_state(context, slots, output_tokens, rank // 4, pages=pages)
                or rope["context_limit"] < context or wrong_model
                or len(grants) != count or any(len(row) != grant_size for row in grants)
                or any(type(page) is not int or not 0 <= page < pages for row in grants for page in row)
                or len({page for row in grants for page in row}) != grant_size * count):
            raise ValueError("PP2 batch changed stage ownership or retired incompletely")
        if ({name: (value["path"], value["sha256"]) for name, value in record["native"].items()} != native
                or record["tokens"] != tokens or record["trace_sha256"] != expected_trace
                or record["context_trace_sha256"] != bound_trace
                or record["committed_input_frontiers"] != frontiers or (record["selected_scores"] is not None) != (rank == 0)):
            raise ValueError("PP2 batch trace or committed frontier disagrees across ranks")
    outputs = []
    for slot, lane in enumerate(lanes):
        ids = [row[slot] for row in tokens]
        outputs.append({"key": lane.key, "generated_ids": ids, "generated_sha256": token_digest(ids),
                        "scores": [row[slot] for row in scores]})
    return {"checkpoint": reference["checkpoint"], "trace_sha256": expected_trace, "context_trace_sha256": bound_trace,
            "target_context": context, "all_ranks_retired": True,
            "committed_input_frontiers": frontiers, "outputs": outputs}


def publish(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--mode", choices=("greedy", "sampled"), required=True)
    parser.add_argument("--concurrency", type=int, choices=CONCURRENCIES, required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--context", type=int, choices=(actor.CONTEXT, actor.FULL_CONTEXT), default=actor.CONTEXT,
                        help="configure target context without changing the frozen 8192-token prompt")
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.repeat < 0 or not 5 <= args.output_tokens <= 512 or not 0 <= args.top_p <= 1.0:
        parser.error("requires a frozen repeat, 5–512 output tokens and top-p within [0, 1]")
    lanes, identities = frozen_cell(args)
    plan = {**identities, "concurrency": args.concurrency, "mode": args.mode, "repeat": args.repeat,
            "target_etp": args.etp, "output_tokens": args.output_tokens, "sampled_top_p": args.top_p,
            "target_context": args.context,
            "planned_rank_state_by_stage": [planned_state(args.context, args.concurrency, args.output_tokens, stage)
                                            for stage in (0, 1)],
            "full_decode_fp32_score_plane_bytes_by_stage": [args.concurrency * args.context // ratio * 4
                                                            for ratio in (2, 1)],
            "prompt_rows": actor.PROMPT_ROWS, "prompt_batching": "serial whole 8K prompts, grouped eager decode",
            "lanes": [{"key": lane.key, "rows": len(lane.ids), "token_sha256": token_digest(lane.ids), "seed": lane.seed}
                      for lane in lanes]}
    model_binding = (model_context_receipt(args.model, args.context, identities["tokenizer_sha256"])
                     if args.model is not None else None)
    if model_binding is not None:
        plan.update(model_binding)
    if args.describe:
        print(json.dumps(plan, sort_keys=True))
        return
    if None in (args.model, args.out, args.port) or not 1024 <= args.port <= 65533:
        parser.error("native batch needs an immutable model, a fresh output directory and three rendezvous ports")
    if (os.environ.get("TRITON_INTERPRET", "0") != "0" or not args.out.is_absolute()
            or args.out.parent.resolve(strict=True) != args.out.parent or os.path.lexists(args.out)
            or any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (args.model, args.model / "config.json"))):
        parser.error("native batch requires native CUDA, fresh output and immutable checkpoint mounts")
    import torch

    raw, topology = actor.hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(raw)
    (args.out / "topology.txt").write_text(topology)
    actor.write(args.out / "plan.json", plan)
    fence = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=300)
    workers = torch.multiprocessing.spawn(worker, args=(args, args.out, lanes, fence, token_bytes(16)),
                                          nprocs=8, join=False)
    actor.join_workers(workers, actor._ARM_TIMEOUT_S)
    if actor.hardware() != (raw, topology):
        raise RuntimeError("GPU roster, topology or power cap changed during native batch")
    records = [json.loads((args.out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    report = compare(records, lanes, args.output_tokens, args.etp, context=args.context, model_binding=model_binding)
    report.update({"input_plan": plan, "actor_sha256": actor.digest(Path(actor.__file__)),
                   "witness_sha256": actor.digest(Path(__file__)), "torch": str(torch.__version__),
                   "torch_git": torch.version.git_version, "cuda": torch.version.cuda})
    publish(args.out / "verdict.json", report)


if __name__ == "__main__":
    main()
