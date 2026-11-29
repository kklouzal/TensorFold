"""Run the native PP2 FIFO scheduler and the fixed direct 8K D0 oracle."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from secrets import token_bytes
import struct
import sys
from threading import Event

import local_pipeline_actual as actor
import local_pipeline_batch as batch
from local_pipeline_dispatch_parity import plan_for


class Trace:
    def __init__(self, lanes, output_tokens):
        self.prompt_index = {batch.token_digest(lane.ids): index for index, lane in enumerate(lanes)}
        if len(self.prompt_index) != len(lanes):
            raise ValueError("scheduler witness requires distinct frozen prompts to identify requests")
        self.limit = actor.PROMPT_ROWS + output_tokens - 1
        self.bindings, self.attached, self.retired = {}, {}, set()
        self.fed = [[] for _ in lanes]
        self.frontiers = [0] * len(lanes)
        self.frames = []
        self.digest = sha256()

    def record(self, sequence, wire, inputs, ends):
        lanes = []
        for item, end in zip(inputs, ends, strict=True):
            start = end - len(item.ids)
            if start == 0:
                index = self.prompt_index[batch.token_digest(item.ids)]
                if item.handle in self.bindings or len(item.ids) != actor.PROMPT_ROWS:
                    raise ValueError("unexpected scheduler prompt shape or reused live handle")
                self.bindings[item.handle] = index
            else:
                index = self.bindings[item.handle]
                if len(item.ids) != 1:
                    raise ValueError("native scheduler witness expects one committed continuation row")
                self.fed[index].append(item.ids[0])
            if start != self.frontiers[index] or end > self.limit:
                raise ValueError("scheduler recorded a noncausal lane frontier")
            self.frontiers[index] = end
            lanes.append((index, end))
        if len({index for index, _ in lanes}) != len(lanes) or sequence != len(self.frames):
            raise ValueError("scheduler trace has duplicate lanes or an out-of-order frame")
        self.frames.append(lanes)
        batch.add_trace(self.digest, sequence, wire)


def run_requests(dispatch, lanes, output_tokens, top_p, device_binding):
    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.scheduler import Scheduler
    from tensorfold.engine.exact_sampling import Sampling
    from tensorfold.families.deepseek_v4.cuda.pipeline_scheduler import PipelineD0Decoder

    ready = Event()
    decoder = PipelineD0Decoder(dispatch)
    input_bytes = sum(sys.getsizeof(list(lane.ids)) + sum(map(sys.getsizeof, lane.ids)) for lane in lanes)
    scheduler = Scheduler(decoder, max_streams=len(lanes), max_pending_requests=len(lanes),
                          admission_policy="fifo", max_waiting_input_bytes=input_bytes,
                          output_queue_tokens=1, worker_prepare=device_binding)

    def request(index, lane):
        ready.wait()
        policy = None if lane.seed is None else Sampling(seed=lane.seed, top_k=0, top_p=top_p)
        received = []
        stats = scheduler.submit(lane.ids, output_tokens, policy, False, received.extend, stop_eos=False)
        return index, {"generated_ids": received, "stats": stats}

    outputs = [None] * len(lanes)
    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        primary = None
        try:
            scheduler.start()
            futures = [pool.submit(request, index, lane) for index, lane in enumerate(lanes)]
            ready.set()
            for future in as_completed(futures):
                index, result = future.result()
                outputs[index] = result
        except BaseException as error:
            primary = error
        ready.set()
        failures = []
        try:
            scheduler.close()
        except BaseException as error:
            failures.append(error)
        raise_failures(primary, failures)
    if not decoder.stopped or decoder.live() != 0 or scheduler.pending_requests != 0:
        raise ValueError("native FIFO scheduler did not complete its drained STOP")
    return outputs


def execute(rank, target, world, owners, namespace, lanes, output_tokens, top_p, report):
    import torch
    from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineDispatch

    trace = Trace(lanes, output_tokens)
    decisions = [[] for _ in lanes]
    grant_pages = len(report["slot_grants"][0])

    class TracedDispatch(PipelineDispatch):
        def _set_slot(self, handle, capacity):
            super()._set_slot(handle, capacity)
            grant = tuple(target.pool.owned[handle.slot])
            if len(grant) != grant_pages:
                raise ValueError("native FIFO scheduler changed the full request grant size")
            trace.attached[handle] = grant

        def _drop_slot(self, handle):
            super()._drop_slot(handle)
            trace.retired.add(handle)

        def _forward(self, wire, inputs, prepared):
            sequence = self._step_sequence
            result = super()._forward(wire, inputs, prepared)
            trace.record(sequence, wire, inputs, prepared[2])
            return result

        def step(self, inputs):
            result = super().step(inputs)
            for item, choice in zip(inputs, result, strict=True):
                decisions[trace.bindings[item.handle]].append(choice)
            return result

    # Reuse the pinned builder unchanged, with the same exactly funded pool.
    # The scheduler and its detached counterparts perform the live grants.
    for slot, pages in enumerate(report["slot_grants"]):
        if target.pool.owned[slot] != pages:
            raise ValueError("native FIFO setup lost its bound KV pool")
        target.pool.detach(slot)

    dispatch = TracedDispatch(world, target, namespace, vocabulary=actor.VOCAB, timeout_s=240)
    owners["dispatcher"] = dispatch
    outputs = None
    if rank == 0:
        outputs = run_requests(dispatch, lanes, output_tokens, top_p, lambda: torch.cuda.set_device(target.device))
        for output, choices in zip(outputs, decisions, strict=True):
            if output["generated_ids"] != [choice.token for choice in choices]:
                raise ValueError("native FIFO callbacks differ from its committed token decisions")
            output["scores"] = [choice.score for choice in choices]
    else:
        dispatch.follow(wait_idle=True)
    if (target.pool.owned or len(target.pool.free) != target.pool.pages
            or len(trace.bindings) != len(lanes) or set(trace.attached) != set(trace.bindings)
            or trace.retired != set(trace.attached)
            or dispatch._sequence != 2 * len(lanes) + dispatch._step_sequence + 1
            or dispatch._step_sequence != len(trace.frames)):
        raise ValueError("native FIFO scheduler left a grant or incomplete command sequence")
    dispatch.close()
    del owners["dispatcher"]
    report.update({"scheduler": {"ordered_step_sha256": trace.digest.hexdigest(),
                                  "committed_input_frontiers": trace.frontiers, "fed_ids": trace.fed,
                                  "step_count": len(trace.frames), "command_count": dispatch._sequence,
                                  "grants": [[handle.slot, handle.generation, trace.bindings[handle], list(grant)]
                                             for handle, grant in trace.attached.items()],
                                  "frames": trace.frames if rank == 0 else None, "outputs": outputs,
                                  "stopped_and_retired": True}})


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
                                                "pp2-scheduler-witness", capacities=capacities, context=args.context)
            report["state"] = batch.state_receipt(target)
            report["model_config_sha256"] = actor.digest(args.model / "config.json")
            execute(rank, target, world, owners, namespace, lanes, args.output_tokens, args.top_p, report)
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


def compare(direct, scheduled, lanes, output_tokens, degree, context, model_binding):
    reference = batch.compare(direct, lanes, output_tokens, degree, context=context, model_binding=model_binding)
    if ([record["rank"] for record in scheduled] != list(range(8))
            or len({record["pid"] for record in scheduled}) != 8):
        raise ValueError("scheduler needs eight distinct rank process receipts")
    count = len(lanes)
    head = scheduled[0]["scheduler"]
    frontiers = [actor.PROMPT_ROWS + output_tokens - 1] * count
    if (head["committed_input_frontiers"] != frontiers or len(head["outputs"]) != count
            or head["step_count"] != len(head["frames"]) or head["command_count"] != 2 * count + head["step_count"] + 1):
        raise ValueError("scheduler recorded incomplete results or commands")
    common = ("ordered_step_sha256", "committed_input_frontiers", "fed_ids", "step_count", "command_count")
    geometry = ("checkpoint", "checkpoint_files", "state", "model", "model_config_sha256", "owned_layers",
                "page_bytes", "sources", "pages", "local_experts", "compact_w576", "engram_owner", "source_sha256")
    for rank, (control, observed) in enumerate(zip(direct, scheduled, strict=True)):
        result = observed["scheduler"]
        if (any(control[key] != observed[key] for key in geometry)
                or any(result[key] != head[key] for key in common)
                or observed["pages_retired"] is not True or result["stopped_and_retired"] is not True
                or (result["outputs"] is None) != (rank != 0) or (result["frames"] is None) != (rank != 0)):
            raise ValueError(f"rank {rank} changed geometry or disagreed on execution and retirement")
        native = {key: (value["path"], value["sha256"]) for key, value in observed["native"].items()}
        if native != {key: (value["path"], value["sha256"]) for key, value in control["native"].items()}:
            raise ValueError(f"rank {rank} changed the loaded native code")
        grants = result["grants"]
        if (len(grants) != count or sorted(lane for _, _, lane, _ in grants) != list(range(count))
                or any(not 0 <= slot < count or generation < 1 or len(pages) != len(control["slot_grants"][lane])
                       or len(set(pages)) != len(pages) or any(not 0 <= page < observed["pages"] for page in pages)
                       for slot, generation, lane, pages in grants)):
            raise ValueError(f"rank {rank} changed the scheduler's lane ownership or exact page grant")
        if [row[:3] for row in grants] != [row[:3] for row in head["grants"]]:
            raise ValueError(f"rank {rank} disagreed on the logical admission order")

    frame_at = [dict() for _ in lanes]
    for frame, entries in enumerate(head["frames"]):
        if not 0 < len(entries) <= count or len({lane for lane, _ in entries}) != len(entries):
            raise ValueError("scheduler trace has invalid frame geometry")
        for lane, end in entries:
            if not 0 <= lane < count or end != actor.PROMPT_ROWS + len(frame_at[lane]):
                raise ValueError("scheduler trace has a missing or reordered causal position")
            frame_at[lane][end] = (frame, len(entries))
    if any(len(rows) != output_tokens for rows in frame_at) or len(head["fed_ids"]) != count:
        raise ValueError("scheduler trace lacks the exact per-request decode depth")

    outputs = []
    for lane, (prompt, direct_lane, scheduled_lane) in enumerate(zip(lanes, reference["outputs"], head["outputs"], strict=True)):
        ids, scores = scheduled_lane["generated_ids"], scheduled_lane["scores"]
        if (len(ids) != output_tokens or ids[:-1] != head["fed_ids"][lane] or len(scores) != output_tokens
                or scheduled_lane["stats"]["committed_output_tokens"] != output_tokens
                or any(type(token) is not int or not 0 <= token < actor.VOCAB for token in ids)
                or any(type(score) is not float or not isfinite(score) for score in scores)):
            raise ValueError(f"{prompt.key}: incomplete or invalid FIFO callback transcript")
        matching_ids = matching_scores = 0
        first = None
        for index, (expected, observed, x, y) in enumerate(zip(direct_lane["generated_ids"], ids,
                                                              direct_lane["scores"], scores, strict=True)):
            same_id = expected == observed
            same_score = struct.pack("<f", x) == struct.pack("<f", y)
            matching_ids += same_id
            matching_scores += same_score
            if first is None and not (same_id and same_score):
                frame, width = frame_at[lane][actor.PROMPT_ROWS + index]
                first = {"output_index": index, "scheduler_frame": frame, "scheduler_frame_lanes": width,
                         "direct_frame_lanes": 1 if index == 0 else count,
                         "direct_id": expected, "scheduler_id": observed, "direct_score": x, "scheduler_score": y}
        outputs.append({"key": prompt.key, "matching_ids": matching_ids, "bit_exact_selected_scores": matching_scores,
                        "first_difference": first, "direct": direct_lane, "scheduler": scheduled_lane})
    return {"all_ranks_retired": True, "checkpoint": reference["checkpoint"], "outputs": outputs,
            "direct_trace_sha256": reference["trace_sha256"], "scheduler_step_sha256": head["ordered_step_sha256"],
            "direct_scored_steps": count + output_tokens - 1, "scheduler_scored_steps": head["step_count"],
            "committed_input_frontiers": frontiers, "all_ids_and_score_bits_match": all(
                lane["first_difference"] is None for lane in outputs)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--mode", choices=("greedy", "sampled"), required=True)
    parser.add_argument("--concurrency", type=int, choices=batch.CONCURRENCIES, required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--context", type=int, choices=(actor.CONTEXT, actor.FULL_CONTEXT), default=actor.CONTEXT)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.repeat < 0 or not 5 <= args.output_tokens <= 512 or not 0 <= args.top_p <= 1.0:
        parser.error("requires a frozen repeat, 5–512 output tokens and top-p within [0, 1]")
    lanes, identities = batch.frozen_cell(args)
    Trace(lanes, args.output_tokens)
    binding = (batch.model_context_receipt(args.model, args.context, identities["tokenizer_sha256"])
               if args.model is not None else None)
    plan = {**plan_for(args, lanes, identities, binding), "arms": ["direct", "scheduler"], "output_queue_tokens": 1}
    if args.describe:
        print(json.dumps(plan, sort_keys=True))
        return
    if None in (args.model, args.out, args.port) or not 1024 <= args.port <= 65533:
        parser.error("native scheduler witness needs an immutable model, fresh output and three rendezvous ports")
    if (os.environ.get("TRITON_INTERPRET", "0") != "0" or not args.out.is_absolute()
            or args.out.parent.resolve(strict=True) != args.out.parent or os.path.lexists(args.out)
            or any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (args.model, args.model / "config.json"))):
        parser.error("native scheduler witness requires CUDA, fresh output and immutable checkpoint mounts")
    import torch
    from tensorfold.families.deepseek_v4.cuda import pipeline_dispatch, pipeline_scheduler

    hardware = actor.hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(hardware[0])
    (args.out / "topology.txt").write_text(hardware[1])
    actor.write(args.out / "plan.json", plan)
    arms = []
    for role, run in (("direct", batch.worker), ("scheduler", worker)):
        out = args.out / role
        out.mkdir(mode=0o700)
        fence = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=300)
        workers = torch.multiprocessing.spawn(run, args=(args, out, lanes, fence, token_bytes(16)), nprocs=8, join=False)
        actor.join_workers(workers, actor._ARM_TIMEOUT_S)
        if actor.hardware() != hardware:
            raise RuntimeError("GPU roster, topology or power cap changed during scheduler witness")
        arms.append([json.loads((out / f"rank-{rank}.json").read_bytes()) for rank in range(8)])
    report = compare(*arms, lanes, args.output_tokens, args.etp, args.context, binding)
    report.update({"input_plan": plan, "actor_sha256": actor.digest(Path(actor.__file__)),
                   "direct_sha256": actor.digest(Path(batch.__file__)), "witness_sha256": actor.digest(Path(__file__)),
                   "dispatcher_sha256": actor.digest(Path(pipeline_dispatch.__file__)),
                   "decoder_sha256": actor.digest(Path(pipeline_scheduler.__file__)), "torch": str(torch.__version__),
                   "torch_git": torch.version.git_version, "cuda": torch.version.cuda})
    batch.publish(args.out / "verdict.json", report)


if __name__ == "__main__":
    main()
