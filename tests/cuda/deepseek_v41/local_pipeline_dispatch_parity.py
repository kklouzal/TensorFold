"""Compare fixed 8K D0 direct, whole-prompt dispatch, and opt-in split dispatch."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from secrets import token_bytes
import struct

import local_pipeline_batch as batch
import local_pipeline_actual as actor


def prompt_chunk(slot, start, ids):
    end = start + len(ids)
    label = f"prefill-{slot}" if (start, end) == (0, actor.PROMPT_ROWS) else f"prefill-{slot}-{start}"
    probes = ((len(ids) - 1, None),) if end == actor.PROMPT_ROWS else ()
    return actor.Frame(label, ((slot, start, len(ids)),), ids, probes)


class DispatchTrace:
    """Capture frames actually run by this rank. Only rank zero selects tokens."""

    def __init__(self, count):
        self.frames, self.wires = sha256(), sha256()
        self.frontiers, self.fed = [0] * count, []
        self.unscored = 0

    def record(self, sequence, wire, inputs, ends, rows=None):
        entries = tuple((entry.handle.slot, end - len(entry.ids), len(entry.ids))
                        for entry, end in zip(inputs, ends, strict=True))
        ids = tuple(token for entry in inputs for token in entry.ids)
        slot, start, count = entries[0]
        if start < actor.PROMPT_ROWS:
            if len(entries) != 1 or start + count > actor.PROMPT_ROWS:
                raise ValueError("dispatcher changed the frozen prompt's lane or chunk boundary")
            frame = prompt_chunk(slot, start, ids)
        else:
            frame = batch.decode_frame(ids, start)
            if frame.entries != entries:
                raise ValueError("dispatcher changed the frozen cohort's logical decode lanes")
            self.fed.append(ids)
        if rows is not None and tuple((row.source, row.position, row.sampling) for row in rows) != tuple(
                (source, end, item.sampling) for (source, _), end, item in zip(frame.probes, ends, inputs)):
            raise ValueError("dispatcher changed the frozen score rows, keyed positions or sampling policy")
        self.unscored += not frame.probes
        for slot, position, count in entries:
            if position != self.frontiers[slot]:
                raise ValueError("dispatcher changed the frozen cohort's logical frontier")
            self.frontiers[slot] += count
        batch.add_trace(self.frames, sequence, actor.logical_frame(frame))
        batch.add_trace(self.wires, sequence, wire)


def drive(leader, lanes, output_tokens, top_p, *, split_at=None):
    from tensorfold.engine.exact_sampling import Sampling
    from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineInput

    policies = tuple(None if lane.seed is None else Sampling(seed=lane.seed, top_k=0, top_p=top_p) for lane in lanes)
    handles = tuple(leader.attach(slot, actor.PROMPT_ROWS + output_tokens) for slot in range(len(lanes)))
    first = []
    for handle, lane, policy in zip(handles, lanes, policies, strict=True):
        if split_at is not None:
            leader.append_prompt(handle, lane.ids[:split_at])
        first.append(leader.step((PipelineInput(handle, lane.ids[split_at:], policy),))[0])
    choices = tuple(first)
    scores = [tuple(choice.score for choice in choices)]
    for _ in range(1, output_tokens):
        choices = leader.step(tuple(PipelineInput(handle, (choice.token,), policy)
                                    for handle, choice, policy in zip(handles, choices, policies, strict=True)))
        scores.append(tuple(choice.score for choice in choices))
    for handle in handles:
        leader.detach(handle)
    leader.stop()
    return choices, scores


def check_prompt_layout(step, item, end, pages, scratch):
    """Check the stage-local Step entering the actual split-prompt forward."""
    from tensorfold.families.deepseek_v4.cuda.target import DECODE_MAX

    count = len(item.ids)
    prefill = [(0, 0, count, end - 1)] if count > DECODE_MAX else []
    wrong_decode_index = (step.decode_index is None or step.decode_index.numel() != 0
                          if prefill else step.decode_index is not None)
    if (step.ids.tolist() != list(item.ids) or step.positions.tolist() != list(range(end - count, end))
            or not step.valid.all().item() or step.token_req.tolist() != [0] * count
            or step.qsl_cpu != [0, count] or step.qsl.tolist() != [0, count] or step.num_reqs != 1
            or step.req_slot.tolist() != [item.handle.slot, *([scratch] * 8)]
            or step.block_table.tolist() != [pages] or step.prefill != prefill
            or wrong_decode_index or step.single_token_slots):
        raise ValueError("split PP2 prompt changed its stage-local positions, slot, pages or forward layout")


def execute(rank, target, world, fence, owners, namespace, lanes, output_tokens, top_p, report, *, split_at=None):
    from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineDispatch

    trace = DispatchTrace(len(lanes))
    granted = [None] * len(lanes)
    layout_checks = 0

    class TracedDispatch(PipelineDispatch):
        def _set_slot(self, handle, capacity):
            super()._set_slot(handle, capacity)
            granted[handle.slot] = list(target.pool.owned[handle.slot])

        def _forward(self, wire, inputs, prepared):
            sequence = self._step_sequence
            result = super()._forward(wire, inputs, prepared)
            trace.record(sequence, wire, inputs, prepared[2], prepared[1])
            return result

        def _materialize(self, inputs, ends):
            nonlocal layout_checks
            step = super()._materialize(inputs, ends)
            if split_at is not None and ends[0] <= actor.PROMPT_ROWS:
                item = inputs[0]
                check_prompt_layout(step, item, ends[0], granted[item.handle.slot], target.slots - 1)
                layout_checks += 1
            return step

    # The direct builder establishes exact target geometry and preallocates
    # the pool. Give those empty grants back, preserving the independent
    # original actor and exercising actual dispatcher attachment.
    for slot, pages in enumerate(report["slot_grants"]):
        if target.pool.owned[slot] != pages:
            raise ValueError("dispatcher setup lost its bound pool")
        target.pool.detach(slot)

    controller = TracedDispatch(world, target, namespace, vocabulary=actor.VOCAB, timeout_s=240)
    owners["dispatcher"] = controller
    terminal = scores = None
    if rank == 0:
        terminal, scores = drive(controller, lanes, output_tokens, top_p, split_at=split_at)
    else:
        controller.follow()
    unscored = len(lanes) if split_at is not None else 0
    scored = len(lanes) + output_tokens - 1
    if (controller._sequence != 3 * len(lanes) + output_tokens + unscored
            or controller._step_sequence != scored + unscored or trace.unscored != unscored
            or layout_checks != 2 * unscored):
        raise ValueError("dispatcher did not complete the planned attach/prefill/decode/detach/STOP sequence")
    if granted != report["slot_grants"] or target.pool.owned or len(target.pool.free) != target.pool.pages:
        raise ValueError("dispatcher changed its physical grants or STOP left live local pages")
    # Every preceding result was independently observed as the next input
    # by each rank. Only the final result has no subsequent STEP to record.
    final = batch.next_ids(world, fence, f"native-dispatch/{namespace.hex()}/terminal", 0, terminal, len(lanes))
    controller.close()
    del owners["dispatcher"]
    causal = trace.frames.hexdigest()
    report.update({"tokens": [*trace.fed, final], "selected_scores": scores,
                   "trace_sha256": causal, "context_trace_sha256": batch.context_trace(target.context, causal),
                   "committed_input_frontiers": trace.frontiers, "dispatch_wire_sha256": trace.wires.hexdigest(),
                   "dispatch_completed_commands": controller._sequence, "dispatch_scored_steps": scored,
                   "dispatch_slots_retired": True})
    if split_at is not None:
        report.update(dispatch_unscored_steps=unscored, dispatch_prompt_layout_checks=layout_checks)


def worker(rank, args, out, lanes, fence, namespace):
    """Same native cohort bootstrap as the direct oracle, with live slot dispatch."""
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
                                                "pp2-dispatch-parity", capacities=capacities, context=args.context)
            report["state"] = batch.state_receipt(target)
            report["model_config_sha256"] = actor.digest(args.model / "config.json")
            report["ready_free_bytes"] = torch.cuda.mem_get_info(world.device)[0]
            execute(rank, target, world, fence, owners, namespace, lanes, args.output_tokens, args.top_p, report,
                    split_at=args.prompt_split_at)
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


def compare(direct, dispatch, lanes, output_tokens, degree, context, model_binding, *, split_at=None):
    def receipt(records):
        return batch.compare(records, lanes, output_tokens, degree, context=context, model_binding=model_binding)

    reference = receipt(direct)
    if split_at is None:
        actual = receipt(dispatch)
        causal_keys = ("checkpoint", "trace_sha256", "context_trace_sha256", "committed_input_frontiers")
    else:
        chunks = tuple(prompt_chunk(slot, start, lane.ids[start:end]) for slot, lane in enumerate(lanes)
                       for start, end in ((0, split_at), (split_at, actor.PROMPT_ROWS)))
        actual = batch.compare(dispatch, lanes, output_tokens, degree, context=context, model_binding=model_binding,
                               expected_prompt_frames=chunks)
        causal_keys = ("checkpoint", "committed_input_frontiers")
    if any(actual[key] != reference[key] for key in causal_keys):
        raise ValueError("direct and dispatcher causal evidence differs")
    wires = {r["dispatch_wire_sha256"] for r in dispatch}
    unscored = len(lanes) if split_at is not None else 0
    if (len(wires) != 1 or any(r["dispatch_slots_retired"] is not True
                              or r["dispatch_completed_commands"] != 3 * len(lanes) + output_tokens + unscored
                              or r["dispatch_scored_steps"] != len(lanes) + output_tokens - 1
                              or r.get("dispatch_unscored_steps", 0) != unscored
                              or r.get("dispatch_prompt_layout_checks", 0) != 2 * unscored
                              for r in dispatch)):
        raise ValueError("dispatcher did not commit one agreed and fully retired command sequence")
    for control, observed in zip(direct, dispatch, strict=True):
        def native_paths(record):
            return {k: (v["path"], v["sha256"]) for k, v in record["native"].items()}

        if (native_paths(control) != native_paths(observed) or any(
                control[k] != observed[k] for k in
                ("slot_grants", "state", "source_sha256", "checkpoint_files", "model"))):
            raise ValueError("parity arms changed checkpoint, physical grants, target code, or native binaries")
    differences = []
    for control, observed in zip(reference["outputs"], actual["outputs"], strict=True):
        first_token = first_score = None
        for index, (wanted, found, x, y) in enumerate(zip(control["generated_ids"], observed["generated_ids"],
                                                          control["scores"], observed["scores"], strict=True)):
            same_score = struct.pack("<f", x) == struct.pack("<f", y)
            if split_at is None and (wanted != found or not same_score):
                raise ValueError(f"PP2 dispatch parity failed for {control['key']} output {index}: "
                                 f"direct {wanted}/{x} versus dispatch {found}/{y}")
            if wanted != found and first_token is None:
                first_token = index
            if not same_score and first_score is None:
                first_score = index
        if first_token is not None or first_score is not None:
            differences.append({"key": control["key"], "first_output_id_difference": first_token,
                                "first_selected_logit_bit_difference": first_score})
    if split_at is not None:
        return {**actual, "dispatch_wire_sha256": next(iter(wires)), "output_tokens_and_scores_exact": not differences,
                "direct": reference, "differences": differences, "prompt_split_at": split_at,
                "dispatch_unscored_steps": unscored, "dispatch_prompt_layout_checks_per_rank": 2 * unscored,
                "quality_scope": "Selected raw logits only. Teacher-forced NLL and perplexity were not measured."}
    return {**actual, "dispatch_wire_sha256": next(iter(wires)), "output_tokens_and_scores_exact": True,
            "direct_trace_sha256": reference["trace_sha256"]}


def plan_for(args, lanes, identities, binding):
    plan = {**identities, **(binding or {}), "mode": args.mode, "concurrency": args.concurrency,
            "repeat": args.repeat, "output_tokens": args.output_tokens, "sampled_top_p": args.top_p,
            "target_etp": args.etp, "target_context": args.context, "workers_per_arm": 8,
            "arms": ["direct", "dispatch"], "prompt_rows": actor.PROMPT_ROWS,
            "arm_timeout_s": actor._ARM_TIMEOUT_S,
            "lanes": [{"key": lane.key, "rows": len(lane.ids), "token_sha256": batch.token_digest(lane.ids),
                       "seed": lane.seed} for lane in lanes]}
    if args.prompt_split_at is not None:
        plan["dispatch_prompt_chunk_rows"] = [args.prompt_split_at, actor.PROMPT_ROWS - args.prompt_split_at]
    return plan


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
    parser.add_argument("--prompt-split-at", type=int, metavar="ROW",
                        help="run the same frozen 8192-token prompt as two internal dispatcher chunks")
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
    if args.prompt_split_at is not None and (not 0 < args.prompt_split_at < actor.PROMPT_ROWS
                                             or args.output_tokens != 512):
        parser.error("split prompt probes require 1–8191 first-chunk rows and exactly 512 outputs")
    lanes, identities = batch.frozen_cell(args)
    binding = (batch.model_context_receipt(args.model, args.context, identities["tokenizer_sha256"])
               if args.model is not None else None)
    plan = plan_for(args, lanes, identities, binding)
    if args.describe:
        print(json.dumps(plan, sort_keys=True))
        return
    if None in (args.model, args.out, args.port) or not 1024 <= args.port <= 65533:
        parser.error("native parity needs an immutable model, a fresh output directory and three rendezvous ports")
    if (os.environ.get("TRITON_INTERPRET", "0") != "0" or not args.out.is_absolute()
            or args.out.parent.resolve(strict=True) != args.out.parent or os.path.lexists(args.out)
            or any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (args.model, args.model / "config.json"))):
        parser.error("native parity requires native CUDA, fresh output and immutable checkpoint mounts")
    import torch
    from tensorfold.families.deepseek_v4.cuda import pipeline_dispatch

    hardware = actor.hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(hardware[0])
    (args.out / "topology.txt").write_text(hardware[1])
    actor.write(args.out / "plan.json", plan)
    arms = []
    for role, run in (("direct", batch.worker), ("dispatch", worker)):
        out = args.out / role
        out.mkdir(mode=0o700)
        fence = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=300)
        workers = torch.multiprocessing.spawn(run, args=(args, out, lanes, fence, token_bytes(16)), nprocs=8, join=False)
        actor.join_workers(workers, actor._ARM_TIMEOUT_S)
        if actor.hardware() != hardware:
            raise RuntimeError("GPU roster, topology or power cap changed during dispatcher parity")
        arms.append([json.loads((out / f"rank-{rank}.json").read_bytes()) for rank in range(8)])
    report = compare(*arms, lanes, args.output_tokens, args.etp, args.context, binding, split_at=args.prompt_split_at)
    report.update({"input_plan": plan, "actor_sha256": actor.digest(Path(actor.__file__)),
                   "direct_sha256": actor.digest(Path(batch.__file__)), "parity_sha256": actor.digest(Path(__file__)),
                   "dispatcher_sha256": actor.digest(Path(pipeline_dispatch.__file__)), "torch": str(torch.__version__),
                   "torch_git": torch.version.git_version, "cuda": torch.version.cuda})
    artifact = "verdict.json" if args.prompt_split_at is None else "segmentation.json"
    batch.publish(args.out / artifact, report)


if __name__ == "__main__":
    main()
