"""Compare private rank-zero PP2 dispatch with the fixed direct 8K D0 actor."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from secrets import token_bytes
import struct

import local_pipeline_batch as batch
import local_pipeline_actual as actor

_FULL_POOL_SLOTS = 16
_RESERVED_WINDOWS = 13
_FULL_WINDOW_PAGES = actor.FULL_CONTEXT // 64
_FULL_POOL_SHAPE = (_FULL_POOL_SLOTS, _FULL_WINDOW_PAGES * _FULL_POOL_SLOTS)
_SAMPLER_WIRES = {"ordered": "02", "unsorted": "04", "uint64": "0a"}


class DispatchTrace:
    """Capture frames actually run by this rank. Only rank zero selects tokens."""

    def __init__(self, count):
        self.frames, self.wires = sha256(), sha256()
        self.frontiers, self.fed = [0] * count, []

    def record(self, sequence, wire, inputs, ends):
        entries = tuple((entry.handle.slot, end - len(entry.ids), len(entry.ids))
                        for entry, end in zip(inputs, ends, strict=True))
        ids = tuple(token for entry in inputs for token in entry.ids)
        if entries[0][1] == 0:
            frame = actor.Frame(f"prefill-{entries[0][0]}", entries, ids, ((len(ids) - 1, None),))
        else:
            frame = batch.decode_frame(ids, entries[0][1])
            if frame.entries != entries:
                raise ValueError("dispatcher changed the frozen cohort's logical decode lanes")
            self.fed.append(ids)
        for slot, position, count in entries:
            if position != self.frontiers[slot]:
                raise ValueError("dispatcher changed the frozen cohort's logical frontier")
            self.frontiers[slot] += count
        batch.add_trace(self.frames, sequence, actor.logical_frame(frame))
        batch.add_trace(self.wires, sequence, wire)


def drive(leader, lanes, output_tokens, top_p, *, placement=None):
    from tensorfold.engine.exact_sampling import Sampling
    from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineInput

    policies = tuple(None if lane.seed is None else Sampling(seed=lane.seed, top_k=0, top_p=top_p) for lane in lanes)
    def reserve_windows():
        return tuple(leader.attach(slot, actor.FULL_CONTEXT) for slot in range(1, _RESERVED_WINDOWS + 1))

    reserved = reserve_windows() if placement == "high" else ()
    handles = tuple(leader.attach(slot, actor.PROMPT_ROWS + output_tokens) for slot in range(len(lanes)))
    if placement == "low":
        reserved = reserve_windows()
    choices = tuple(leader.step((PipelineInput(handle, lane.ids, policy),))[0]
                    for handle, lane, policy in zip(handles, lanes, policies, strict=True))
    scores = [tuple(choice.score for choice in choices)]
    for _ in range(1, output_tokens):
        choices = leader.step(tuple(PipelineInput(handle, (choice.token,), policy)
                                    for handle, choice, policy in zip(handles, choices, policies, strict=True)))
        scores.append(tuple(choice.score for choice in choices))
    for handle in (*handles, *reserved):
        leader.detach(handle)
    leader.stop()
    return choices, scores


def execute(rank, target, world, fence, owners, namespace, lanes, output_tokens, top_p, report,
            *, ordered_unfiltered_sampling=False, placement=None, sampler=None):
    import torch
    from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineDispatch

    trace = DispatchTrace(len(lanes))
    granted = [None] * len(lanes)
    reserved_grants, packed_hashes = {}, {}

    class TracedDispatch(PipelineDispatch):
        def _set_slot(self, handle, capacity):
            super()._set_slot(handle, capacity)
            pages = target.pool.owned[handle.slot]
            if placement is not None and handle.slot:
                first = pages[0]
                if len(pages) != _FULL_WINDOW_PAGES or any(p != first + i for i, p in enumerate(pages)):
                    raise ValueError("the inactive full-window grant is not a contiguous full window")
                reserved_grants[handle.slot] = [first, len(pages)]
            else:
                granted[handle.slot] = list(pages)

        def _forward(self, wire, inputs, prepared):
            sequence = self._step_sequence
            result = super()._forward(wire, inputs, prepared)
            trace.record(sequence, wire, inputs, prepared[2])
            if placement is not None and sequence in (0, output_tokens - 1):
                # Compare the same logical pages in grant order, after the
                # native prefill or last continuation completed locally.
                ids = torch.tensor(granted[0], dtype=torch.long, device=target.device)
                block = target.pool.cache.index_select(0, ids).detach().cpu().numpy()
                if not block.any():
                    raise ValueError("high-page witness did not write packed data")
                packed_hashes["prefill" if sequence == 0 else "decode"] = sha256(block.tobytes()).hexdigest()
            return result

    # The direct builder establishes exact target geometry and preallocates
    # the pool. Give those empty grants back, preserving the independent
    # original actor and exercising actual dispatcher attachment.
    for slot, pages in enumerate(report["slot_grants"]):
        if target.pool.owned[slot] != pages:
            raise ValueError("dispatcher setup lost its bound pool")
        target.pool.detach(slot)
    if placement is not None:
        del report["slot_grants"]

    controller = TracedDispatch(world, target, namespace, vocabulary=actor.VOCAB, timeout_s=240,
                                ordered_unfiltered_sampling=ordered_unfiltered_sampling or sampler in ("ordered", "uint64"),
                                unsorted_unfiltered_sampling=sampler == "unsorted", ordered_uint64_sort=sampler == "uint64")
    owners["dispatcher"] = controller
    terminal = scores = None
    if rank == 0:
        terminal, scores = drive(controller, lanes, output_tokens, top_p, placement=placement)
    else:
        controller.follow()
    extra_commands = 2 * _RESERVED_WINDOWS if placement is not None else 0
    if controller._sequence != 3 * len(lanes) + output_tokens + extra_commands or controller._step_sequence != len(lanes) + output_tokens - 1:
        raise ValueError("dispatcher did not complete the planned attach/prefill/decode/detach/STOP sequence")
    if placement is not None:
        active_count = -(-(actor.PROMPT_ROWS + output_tokens) // 64)
        base = _RESERVED_WINDOWS * _FULL_WINDOW_PAGES if placement == "high" else 0
        reserved_base = 0 if placement == "high" else active_count
        expected = {slot: [reserved_base + (slot - 1) * _FULL_WINDOW_PAGES, _FULL_WINDOW_PAGES]
                    for slot in range(1, _RESERVED_WINDOWS + 1)}
        if (granted != [list(range(base, base + active_count))] or reserved_grants != expected
                or packed_hashes.keys() != {"prefill", "decode"}):
            raise ValueError("the native high-page witness changed its grant or skipped packed-data evidence")
        report.update(slot_grants=granted, reserved_window_grants=reserved_grants,
                      active_first_page=base, packed_sha256=packed_hashes)
    if granted != report["slot_grants"] or target.pool.owned or len(target.pool.free) != target.pool.pages:
        raise ValueError("dispatcher changed its physical grants or STOP left live local pages")
    if sampler is not None:
        from tensorfold.families.deepseek_v4.cuda import pipeline_decode, pipeline_dispatch

        owner = controller._decode
        ids = owner._unsorted_ids
        bound = sampler != "ordered" and rank == 4
        has_ids = sampler == "unsorted" and bound
        if (owner._sampling_wire.hex() != _SAMPLER_WIRES[sampler] or owner._leader_only_sampling
                or owner._ordered_unfiltered_sampling is not (sampler in ("ordered", "uint64"))
                or owner._unsorted_unfiltered_sampling is not (sampler == "unsorted")
                or owner._ordered_uint64_sort is not (sampler == "uint64")
                or (owner._bound_sampling_thread is not None) != bound or (ids is not None) != has_ids
                or has_ids and (ids.shape != (actor.VOCAB,) or ids.flags.writeable or not ids.flags.c_contiguous)):
            raise ValueError("dispatcher did not exercise the exact private selector and compatibility owner")
        report["sampler_selector"] = {"mode": sampler, "wire": owner._sampling_wire.hex(), "runtime_bound": bound}
        report["sampler_source_sha256"] = {
            module.__name__: actor.digest(Path(module.__file__)) for module in (pipeline_decode, pipeline_dispatch)
        }
    # Every preceding result was independently observed as the next input
    # by each rank. Only the final result has no subsequent STEP to record.
    final = batch.next_ids(world, fence, f"native-dispatch/{namespace.hex()}/terminal", 0, terminal, len(lanes))
    controller.close()
    del owners["dispatcher"]
    causal = trace.frames.hexdigest()
    report.update({"tokens": [*trace.fed, final], "selected_scores": scores,
                   "trace_sha256": causal, "context_trace_sha256": batch.context_trace(target.context, causal),
                   "committed_input_frontiers": trace.frontiers, "dispatch_wire_sha256": trace.wires.hexdigest(),
                   "dispatch_completed_commands": controller._sequence, "dispatch_scored_steps": controller._step_sequence,
                   "dispatch_slots_retired": True})
    if ordered_unfiltered_sampling:
        report["ordered_unfiltered_sampling"] = True


def worker(rank, args, out, lanes, fence, namespace, placement=None, sampler=None):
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
            capacities = ((actor.PROMPT_ROWS + args.output_tokens,) * len(lanes) if placement is None
                          else (actor.FULL_CONTEXT,) * _FULL_POOL_SLOTS)
            torch.cuda.reset_peak_memory_stats(world.device)
            target, report = actor.build_target(rank, args.model, args.etp, world, stage, local, owners,
                                                "pp2-dispatch-parity", capacities=capacities, context=args.context)
            report["state"] = batch.state_receipt(target)
            report["model_config_sha256"] = actor.digest(args.model / "config.json")
            report["ready_free_bytes"] = torch.cuda.mem_get_info(world.device)[0]
            execute(rank, target, world, fence, owners, namespace, lanes, args.output_tokens, args.top_p, report,
                    ordered_unfiltered_sampling=getattr(args, "ordered_unfiltered_sampling", False),
                    placement=placement, sampler=sampler)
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


def native_paths(record):
    return {k: (v["path"], v["sha256"]) for k, v in record["native"].items()}


def require_exact_outputs(reference, actual):
    for control, observed in zip(reference["outputs"], actual["outputs"], strict=True):
        for index, (wanted, found, x, y) in enumerate(zip(control["generated_ids"], observed["generated_ids"],
                                                          control["scores"], observed["scores"], strict=True)):
            if wanted != found or struct.pack("<f", x) != struct.pack("<f", y):
                raise ValueError(f"PP2 dispatch parity failed for {control['key']} output {index}: "
                                 f"reference {wanted}/{x} versus candidate {found}/{y}")


def compare(direct, dispatch, lanes, output_tokens, degree, context, model_binding):
    def receipt(records):
        return batch.compare(records, lanes, output_tokens, degree, context=context, model_binding=model_binding)

    reference, actual = receipt(direct), receipt(dispatch)
    if any(actual[key] != reference[key] for key in
           ("checkpoint", "trace_sha256", "context_trace_sha256", "committed_input_frontiers")):
        raise ValueError("direct and dispatcher causal evidence differs")
    wires = {r["dispatch_wire_sha256"] for r in dispatch}
    if (len(wires) != 1 or any(r["dispatch_slots_retired"] is not True
                              or r["dispatch_completed_commands"] != 3 * len(lanes) + output_tokens
                              or r["dispatch_scored_steps"] != len(lanes) + output_tokens - 1
                              for r in dispatch)):
        raise ValueError("dispatcher did not commit one agreed and fully retired command sequence")
    for control, observed in zip(direct, dispatch, strict=True):
        if (native_paths(control) != native_paths(observed) or any(
                control[k] != observed[k] for k in
                ("slot_grants", "state", "source_sha256", "checkpoint_files", "model"))):
            raise ValueError("parity arms changed checkpoint, physical grants, target code, or native binaries")
    require_exact_outputs(reference, actual)
    return {**actual, "dispatch_wire_sha256": next(iter(wires)), "output_tokens_and_scores_exact": True,
            "direct_trace_sha256": reference["trace_sha256"]}


def compare_samplers(ordered, candidate, lanes, output_tokens, degree, context, model_binding, *, mode="unsorted"):
    result = compare(ordered, candidate, lanes, output_tokens, degree, context, model_binding)
    wire = result["dispatch_wire_sha256"]
    if (re.fullmatch("[a-f0-9]{64}", wire) is None or len({r["pid"] for r in (*ordered, *candidate)}) != 16
            or any(r["dispatch_wire_sha256"] != wire or r["dispatch_slots_retired"] is not True
                   or r["dispatch_completed_commands"] != 3 * len(lanes) + output_tokens
                   or r["dispatch_scored_steps"] != len(lanes) + output_tokens - 1 for r in ordered)):
        raise ValueError("sampler parity requires fresh dispatchers and one identical retired inner STEP wire")
    source = ordered[0]["sampler_source_sha256"]
    if not isinstance(source, dict) or set(source) != {
        "tensorfold.families.deepseek_v4.cuda.pipeline_decode", "tensorfold.families.deepseek_v4.cuda.pipeline_dispatch"
    } or any(type(digest) is not str or re.fullmatch("[a-f0-9]{64}", digest) is None for digest in source.values()):
        raise ValueError("sampler parity lacks complete source identity")
    visits = (("ordered", ordered), (mode, candidate))
    for selector, records in visits:
        if any(r["sampler_source_sha256"] != source or r["sampler_selector"] != {
            "mode": selector, "wire": _SAMPLER_WIRES[selector],
            "runtime_bound": selector != "ordered" and r["rank"] == 4
        } for r in records):
            raise ValueError("sampler parity changed source, agreed selector or runtime guard")
    result["ordered_trace_sha256"] = result.pop("direct_trace_sha256")
    return {**result, "sampler_source_sha256": source,
            "sampler_selectors": {selector: [r["sampler_selector"] for r in records] for selector, records in visits}}


def compare_pages(low, high, lanes, output_tokens, degree, context, model_binding):
    def receipt(records):
        return batch.compare(records, lanes, output_tokens, degree, context=context, model_binding=model_binding,
                             pool_shape=_FULL_POOL_SHAPE)

    reference, actual = receipt(low), receipt(high)
    if any(reference[key] != actual[key] for key in
           ("checkpoint", "trace_sha256", "context_trace_sha256", "committed_input_frontiers")):
        raise ValueError("high-page witness changed its logical checkpoint or sequence")
    wires = {r["dispatch_wire_sha256"] for r in (*low, *high)}
    if len(wires) != 1 or re.fullmatch("[a-f0-9]{64}", next(iter(wires))) is None:
        raise ValueError("high-page witness changed the scored wire")
    grant_size = -(-(actor.PROMPT_ROWS + output_tokens) // 64)
    upper = _RESERVED_WINDOWS * _FULL_WINDOW_PAGES
    for low_rank, high_rank in zip(low, high, strict=True):
        if upper * high_rank["page_bytes"] < 1 << 32:
            raise ValueError("high-page witness did not cross the 4 GiB boundary")
        for entry, first, reserved_base in ((low_rank, 0, grant_size), (high_rank, upper, 0)):
            expected = {str(slot): [reserved_base + (slot - 1) * _FULL_WINDOW_PAGES, _FULL_WINDOW_PAGES]
                        for slot in range(1, _RESERVED_WINDOWS + 1)}
            if (entry["active_first_page"] != first or entry["slot_grants"] != [list(range(first, first + grant_size))]
                    or entry["reserved_window_grants"] != expected
                    or entry["dispatch_slots_retired"] is not True
                    or entry["dispatch_completed_commands"] != output_tokens + 3 + 2 * _RESERVED_WINDOWS
                    or entry["dispatch_scored_steps"] != output_tokens
                    or entry["packed_sha256"].keys() != {"prefill", "decode"}
                    or any(not isinstance(digest, str) or re.fullmatch("[a-f0-9]{64}", digest) is None
                           for digest in entry["packed_sha256"].values())):
                raise ValueError("high-page witness lost its exact native grants or retirement")
        if native_paths(low_rank) != native_paths(high_rank) or any(
                low_rank[key] != high_rank[key] for key in ("state", "source_sha256", "checkpoint_files", "model",
                                                            "packed_sha256")):
            raise ValueError("high-page addressing changed native source, wire or packed data")
    require_exact_outputs(reference, actual)
    return {**actual, "low_first_page": 0, "high_first_page": upper, "packed_data_exact": True,
            "output_tokens_and_scores_exact": True}


def plan_for(args, lanes, identities, binding):
    return {**identities, **(binding or {}), "mode": args.mode, "concurrency": args.concurrency,
            "repeat": args.repeat, "output_tokens": args.output_tokens, "sampled_top_p": args.top_p,
            "target_etp": args.etp, "target_context": args.context, "workers_per_arm": 8,
            "arms": ["direct", "dispatch"], "prompt_rows": actor.PROMPT_ROWS,
            "arm_timeout_s": actor._ARM_TIMEOUT_S,
            "lanes": [{"key": lane.key, "rows": len(lane.ids), "token_sha256": batch.token_digest(lane.ids),
                       "seed": lane.seed} for lane in lanes]}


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
    parser.add_argument("--ordered-unfiltered-sampling", action="store_true",
                        help="compare the fixed-policy order-preserving sampler with direct native execution")
    parser.add_argument("--high-page-parity", action="store_true",
                        help="compare one 1M-configured request at low and above-4-GiB physical page addresses")
    sampler_options = parser.add_mutually_exclusive_group()
    sampler_options.add_argument("--sampler-parity", action="store_const", dest="sampler", const="unsorted",
                                 help="compare fresh ordered and unsorted dispatchers on the frozen sampled fixture")
    sampler_options.add_argument("--ordered-uint64-parity", action="store_const", dest="sampler", const="uint64",
                                 help="compare ordered float64 and uint64 sort on the frozen sampled fixture")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.repeat < 0 or not 5 <= args.output_tokens <= 512 or not 0 <= args.top_p <= 1.0:
        parser.error("requires a frozen repeat, 5–512 output tokens and top-p within [0, 1]")
    if args.ordered_unfiltered_sampling and (args.mode != "sampled" or args.top_p != 1.0):
        parser.error("the order-preserving sampling witness needs sampled mode with top-p 1")
    if args.high_page_parity and (args.context != actor.FULL_CONTEXT or args.concurrency != 1):
        parser.error("high-page parity requires C1 with --context 1048576")
    if args.sampler is not None and (args.mode != "sampled" or args.top_p != 1.0
                                     or args.high_page_parity or args.ordered_unfiltered_sampling):
        parser.error("sampler parity requires the ordinary sampled top-p 1 fixture without other parity options")
    lanes, identities = batch.frozen_cell(args)
    binding = (batch.model_context_receipt(args.model, args.context, identities["tokenizer_sha256"])
               if args.model is not None else None)
    plan = plan_for(args, lanes, identities, binding)
    if args.high_page_parity:
        plan.update(arms=["low", "high"], slots=_FULL_POOL_SLOTS, pages_per_rank=_FULL_POOL_SHAPE[1],
                    reserved_windows=_RESERVED_WINDOWS, high_first_page=_RESERVED_WINDOWS * _FULL_WINDOW_PAGES)
    if args.ordered_unfiltered_sampling:
        plan["ordered_unfiltered_sampling"] = True
    if args.sampler is not None:
        wires = {mode: _SAMPLER_WIRES[mode] for mode in ("ordered", args.sampler)}
        plan.update(arms=list(wires), sampler_parity=True, sampler_selector_wires=wires)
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

    if args.sampler is not None:
        from tensorfold.families.deepseek_v4.cuda import pipeline_decode

        if any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in
               (__file__, pipeline_dispatch.__file__, pipeline_decode.__file__)):
            parser.error("sampler parity requires immutable dispatcher and sampler source mounts")

    hardware = actor.hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(hardware[0])
    (args.out / "topology.txt").write_text(hardware[1])
    actor.write(args.out / "plan.json", plan)
    arms = []
    workers_by_role = (("low", worker), ("high", worker)) if args.high_page_parity else (
        (("ordered", worker), (args.sampler, worker)) if args.sampler is not None
        else (("direct", batch.worker), ("dispatch", worker)))
    for role, run in workers_by_role:
        out = args.out / role
        out.mkdir(mode=0o700)
        fence = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=300)
        extra = (role,) if args.high_page_parity else (None, role) if args.sampler is not None else ()
        workers = torch.multiprocessing.spawn(run, args=(args, out, lanes, fence, token_bytes(16), *extra), nprocs=8, join=False)
        actor.join_workers(workers, actor._ARM_TIMEOUT_S)
        if actor.hardware() != hardware:
            raise RuntimeError("GPU roster, topology or power cap changed during dispatcher parity")
        arms.append([json.loads((out / f"rank-{rank}.json").read_bytes()) for rank in range(8)])
    ordered_arms = arms if args.high_page_parity else arms[1:]
    if args.ordered_unfiltered_sampling and any(r.get("ordered_unfiltered_sampling") is not True
                                                for records in ordered_arms for r in records):
        raise ValueError("the native dispatcher did not retain ordered unfiltered sampling on every rank")
    arguments = (*arms, lanes, args.output_tokens, args.etp, args.context, binding)
    if args.sampler is not None:
        report = compare_samplers(*arguments, mode=args.sampler)
    else:
        reduce = compare_pages if args.high_page_parity else compare
        report = reduce(*arguments)
    report.update({"input_plan": plan, "actor_sha256": actor.digest(Path(actor.__file__)),
                   "direct_sha256": actor.digest(Path(batch.__file__)), "parity_sha256": actor.digest(Path(__file__)),
                   "dispatcher_sha256": actor.digest(Path(pipeline_dispatch.__file__)), "torch": str(torch.__version__),
                   "torch_git": torch.version.git_version, "cuda": torch.version.cuda})
    batch.publish(args.out / "verdict.json", report)


if __name__ == "__main__":
    main()
