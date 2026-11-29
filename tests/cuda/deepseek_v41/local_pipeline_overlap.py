"""Private native comparison of one C8, serial C4+C4, and paired C4+C4 DeepSeek PP2 decode."""

from argparse import ArgumentParser
from contextlib import ExitStack, nullcontext
from functools import partial
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from secrets import token_bytes
import shutil
from statistics import median
import struct
import sys
from time import monotonic_ns

import local_pipeline_actual as actor
import local_pipeline_batch as batch
import local_pipeline_dispatch_parity as parity


ROLES = ("c8", "serial", "pair")
WIDTH = 8
OUTPUTS = 512
WARM = 16
ARM_TIMEOUT = 1800
SHARD_BYTES = actor.VOCAB // 4 * 4
RAW_BYTES = WIDTH * OUTPUTS * SHARD_BYTES


def groups(role):
    return (tuple(range(WIDTH)),) if role == "c8" else (tuple(range(4)), tuple(range(4, WIDTH)))


def expected_frames(role, outputs):
    return [(0, [slot]) for slot in range(WIDTH)] + [
        (index, list(group)) for index in range(1, outputs) for group in groups(role)
    ]


def offset(slot, ordinal, outputs=OUTPUTS):
    if not 0 <= slot < WIDTH or not 0 <= ordinal < outputs:
        raise ValueError("PP2 score row falls outside the canonical file")
    return (ordinal * WIDTH + slot) * SHARD_BYTES


class Trace:
    def __init__(self, lanes, outputs):
        self.lanes, self.outputs = lanes, outputs
        self.frontiers = [0] * WIDTH
        self.fed = [[] for _ in lanes]
        self.frames = []
        self.wire = sha256()
        self.events = []
        self.raw_rows = set()

    def record(self, inputs, ends):
        slots = [item.handle.slot for item in inputs]
        ordinals = [end - actor.PROMPT_ROWS for end in ends]
        if len(set(ordinals)) != 1:
            raise ValueError("PP2 overlap visit mixed different generation positions")
        ordinal = ordinals[0]
        for slot, item, end in zip(slots, inputs, ends, strict=True):
            if self.frontiers[slot] + len(item.ids) != end:
                raise ValueError("PP2 overlap visit changed the request frontier")
            if ordinal == 0:
                if self.frontiers[slot] or item.ids != self.lanes[slot].ids:
                    raise ValueError("PP2 overlap visit changed the frozen prompt")
            elif self.frontiers[slot] == actor.PROMPT_ROWS + ordinal - 1 and len(item.ids) == 1:
                self.fed[slot].append(item.ids[0])
            else:
                raise ValueError("PP2 overlap visit fed an invalid continuation")
            self.frontiers[slot] = end
        self.frames.append((ordinal, slots))
        return ordinal, slots

    def scores(self, file, ordinal, slots, local):
        import torch

        if local.shape != (len(slots), actor.VOCAB // 4) or local.dtype != torch.float32:
            raise ValueError("PP2 output shard has changed shape or dtype")
        if not bool(local.isfinite().all()):
            raise ValueError("PP2 output shard has nonfinite logits")
        data = memoryview(local.contiguous().cpu().numpy()).cast("B")
        for i, slot in enumerate(slots):
            row = offset(slot, ordinal, self.outputs)
            if row in self.raw_rows:
                raise ValueError("PP2 score row was produced twice on one rank")
            if os.pwrite(file.fileno(), data[i * SHARD_BYTES:(i + 1) * SHARD_BYTES], row) != SHARD_BYTES:
                raise OSError("short native PP2 raw row write")
            self.raw_rows.add(row)


def drive(controller, lanes, outputs, top_p, role):
    from tensorfold.engine.exact_sampling import Sampling
    from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineInput

    policies = tuple(None if lane.seed is None else Sampling(seed=lane.seed, top_k=0, top_p=top_p) for lane in lanes)
    handles = tuple(controller.attach(slot, actor.PROMPT_ROWS + outputs) for slot in range(WIDTH))
    choices = tuple(controller.step((PipelineInput(handle, lane.ids, policy),))[0]
                    for handle, lane, policy in zip(handles, lanes, policies, strict=True))
    scores = [tuple(choice.score for choice in choices)]
    started = None
    for ordinal in range(1, outputs):
        if ordinal == WARM:
            started = monotonic_ns()
        inputs = tuple(PipelineInput(handle, (choice.token,), policy)
                       for handle, choice, policy in zip(handles, choices, policies, strict=True))
        cohorts = tuple(tuple(inputs[i] for i in indices) for indices in groups(role))
        rows = (controller.step_pair(*cohorts) if role == "pair" else tuple(controller.step(part) for part in cohorts))
        choices = tuple(choice for row in rows for choice in row)
        scores.append(tuple(choice.score for choice in choices))
    ended = monotonic_ns()
    for handle in handles:
        controller.detach(handle)
    controller.stop()
    return choices, scores, (started, ended)


def visit(rank, target, world, fence, owners, namespace, lanes, outputs, top_p, role, *, profile=False, raw_file=None):
    import torch
    from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineDispatch

    trace = Trace(lanes, outputs)
    grants = [None] * WIDTH

    class TracedDispatch(PipelineDispatch):
        def _set_slot(self, handle, capacity):
            super()._set_slot(handle, capacity)
            grants[handle.slot] = list(target.pool.owned[handle.slot])

        def _compute(self, inputs, ends):
            forward = super()._compute(inputs, ends)

            def observed(boundary, score_rows):
                ordinal, slots = trace.record(inputs, ends)
                if raw_file is not None and score_rows:
                    local = forward(boundary, score_rows)
                    trace.scores(raw_file, ordinal, slots, local)
                    return local
                if profile and ordinal >= WARM:
                    first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start_ns = monotonic_ns()
                    first.record()
                    result = forward(boundary, score_rows)
                    last.record()
                    trace.events.append((ordinal, slots, start_ns, monotonic_ns(), first, last))
                    return result
                return forward(boundary, score_rows)

            return observed

        def _forward(self, wire, inputs, prepared):
            batch.add_trace(trace.wire, self._sequence, wire)
            return super()._forward(wire, inputs, prepared)

        def _forward_pair(self, wire, cohorts, prepared):
            batch.add_trace(trace.wire, self._sequence, wire)
            return super()._forward_pair(wire, cohorts, prepared)

    leader = TracedDispatch(world, target, namespace, vocabulary=actor.VOCAB, timeout_s=240)
    owners["dispatcher"] = leader
    choices = scores = span = None
    if rank == 0:
        choices, scores, span = drive(leader, lanes, outputs, top_p, role)
    else:
        leader.follow()
    decode_commands = (outputs - 1) * (2 if role == "serial" else 1)
    if (leader._sequence != 3 * WIDTH + decode_commands + 1 or leader._step_sequence != WIDTH + decode_commands
            or trace.frames != expected_frames(role, outputs) or target.pool.owned
            or len(target.pool.free) != target.pool.pages):
        raise ValueError("PP2 overlap visit changed command order or left target pages live")
    token = batch.next_ids(world, fence, f"native-overlap/{namespace.hex()}/terminal", 0, choices, WIDTH)
    leader.close()
    del owners["dispatcher"]
    tokens = [list(row) for row in zip(*trace.fed, strict=True)] + [token]
    native_trace = sha256()
    frames = [*batch.prompt_frames(lanes),
              *(batch.decode_frame(row, actor.PROMPT_ROWS + i) for i, row in enumerate(tokens[:-1]))]
    for i, logical in enumerate(frames):
        batch.add_trace(native_trace, i, actor.logical_frame(logical))
    causal = native_trace.hexdigest()
    return {
        "tokens": tokens, "selected_scores": scores, "slot_grants": grants, "trace_sha256": causal,
        "context_trace_sha256": batch.context_trace(target.context, causal), "committed_input_frontiers": trace.frontiers,
        "wire_sha256": trace.wire.hexdigest(), "command_count": leader._sequence, "span_ns": span,
        "stage_events": [[i, slots, start, end, first.elapsed_time(last)]
                         for i, slots, start, end, first, last in trace.events],
        "raw_rows": len(trace.raw_rows),
    }


def execute(rank, target, world, fence, owners, namespace, lanes, outputs, top_p, report, *, out, role):
    import torch

    for slot, pages in enumerate(report["slot_grants"]):
        if target.pool.owned[slot] != pages:
            raise ValueError("PP2 overlap setup lost its bound pool")
        target.pool.detach(slot)
    torch.cuda.reset_peak_memory_stats(world.device)
    timed = visit(rank, target, world, fence, owners, namespace, lanes, outputs, top_p, role)
    report["timed_peak_bytes"] = {"allocated": torch.cuda.max_memory_allocated(world.device),
                                  "reserved": torch.cuda.max_memory_reserved(world.device)}
    profile_namespace = sha256(namespace + b"stage-profile").digest()[:16]
    profile = visit(rank, target, world, fence, owners, profile_namespace, lanes, outputs, top_p, role, profile=True)
    raw_path = out / f"rank-{rank}.f32"
    with raw_path.open("xb") if rank >= 4 else nullcontext() as raw:
        raw_namespace = sha256(namespace + b"untimed-raw").digest()[:16]
        untimed = visit(rank, target, world, fence, owners, raw_namespace, lanes, outputs, top_p, role, raw_file=raw)
    matched = ("tokens", "trace_sha256", "wire_sha256", "committed_input_frontiers", "command_count", "slot_grants")
    for observation in (profile, untimed):
        if (any(timed[key] != observation[key] for key in matched)
                or rank == 0 and bit_scores(timed["selected_scores"]) != bit_scores(observation["selected_scores"])):
            raise ValueError("untimed observation disagrees with the timed native visit")
    if report["slot_grants"] != timed["slot_grants"]:
        raise ValueError("PP2 overlap visits changed the configured physical page grants")
    if rank >= 4:
        if untimed["raw_rows"] != WIDTH * outputs or raw_path.stat().st_size != WIDTH * outputs * SHARD_BYTES:
            raise ValueError("incomplete native PP2 raw shard")
        report["raw"] = {"bytes": raw_path.stat().st_size, "sha256": actor.digest(raw_path)}
    else:
        report["raw"] = None
    report.update(timed)
    report["stage_events"] = profile["stage_events"]


def worker(rank, args, out, lanes, fence, namespace):
    overlap = partial(execute, out=out, role=args.overlap_arm)
    parity.worker(rank, args, out, lanes, fence, namespace, execute_dispatch=overlap)


def bit_scores(rows):
    return [struct.pack(f"<{WIDTH}f", *row) for row in rows]


def check_selected_score_bytes(out, tokens, scores):
    """Bind the selector's reported FP32 logit to the archived raw owner row."""
    rows = len(tokens)
    if len(scores) != rows:
        raise ValueError("selected score receipt length differs from the raw tape")
    shard = actor.VOCAB // 4
    with ExitStack() as files:
        readers = [files.enter_context((out / f"rank-{rank}.f32").open("rb")) for rank in range(4, 8)]
        for ordinal, (ids, values) in enumerate(zip(tokens, scores, strict=True)):
            for slot, (token, value) in enumerate(zip(ids, values, strict=True)):
                owner, index = divmod(token, shard)
                got = os.pread(readers[owner].fileno(), 4, offset(slot, ordinal, rows) + 4 * index)
                if got != struct.pack("<f", value):
                    raise ValueError("selected score differs from its raw vocabulary owner")


def summarize(records, lanes, args, binding, role):
    result = batch.compare(records, lanes, OUTPUTS, args.etp, context=args.context, model_binding=binding)
    if len({record["wire_sha256"] for record in records}) != 1:
        raise ValueError("PP2 overlap ranks disagree on ordered command bytes")
    if any((r["raw"] is None) != (i < 4) or (i >= 4 and r["raw"]["bytes"] != RAW_BYTES)
           for i, r in enumerate(records)):
        raise ValueError("PP2 overlap needs each output owner's complete raw score shard")
    start, end = records[0]["span_ns"]
    if not 0 < start < end:
        raise ValueError("invalid steady decode time")
    expected = expected_frames(role, OUTPUTS)[WIDTH + (WARM - 1) * len(groups(role)):]
    duration = {}
    for rank, record in enumerate(records):
        values = record["stage_events"]
        if ([(i, slots) for i, slots, _, _, _ in values] != expected
                or any(not 0 < a <= b or not isfinite(ms) or ms <= 0 for _, _, a, b, ms in values)):
            raise ValueError("invalid per-rank steady stage samples")
        duration[str(rank)] = median(row[-1] for row in values)
    result.update({"decode_span_ns": [start, end],
                   "steady_decode_tokens_per_s": WIDTH * (OUTPUTS - WARM) * 1e9 / (end - start),
                   "stage_forward_device_ms_rank_medians": duration, "raw": [record["raw"] for record in records],
                   "timed_peak_bytes_by_rank": [record["timed_peak_bytes"] for record in records]})
    return result


def parity_result(records, reports):
    serial, pair = (records[role] for role in ("serial", "pair"))
    if (serial[0]["tokens"] != pair[0]["tokens"]
            or bit_scores(serial[0]["selected_scores"]) != bit_scores(pair[0]["selected_scores"])
            or any(a["raw"] != b["raw"] for a, b in zip(serial, pair, strict=True))):
        raise ValueError("paired and serial C4+C4 differ in IDs, chosen scores, or raw vocabulary shards")
    fused = records["c8"][0]["tokens"]
    split = serial[0]["tokens"]
    first_divergence = [next((i for i, (a, b) in enumerate(zip(fused, split, strict=True))
                              if a[slot] != b[slot]), None) for slot in range(WIDTH)]
    return {
        "same_shape_pair_exact": True,
        "c8_vs_c4_first_generated_id_difference": first_divergence,
        "c8_vs_c4_raw_shard_digests_equal": [
            a["raw"] == b["raw"] for a, b in zip(records["c8"][4:], serial[4:], strict=True)
        ],
        "pair_vs_serial_tps_ratio": reports["pair"]["steady_decode_tokens_per_s"] / reports["serial"]["steady_decode_tokens_per_s"],
        "serial_vs_c8_tps_ratio": reports["serial"]["steady_decode_tokens_per_s"] / reports["c8"]["steady_decode_tokens_per_s"],
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--mode", choices=("greedy", "sampled"), required=True)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--context", type=int, choices=(actor.CONTEXT, actor.FULL_CONTEXT), default=actor.FULL_CONTEXT)
    parser.add_argument("--order", default=",".join(ROLES))
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    args.repeat, args.concurrency, args.output_tokens = 0, WIDTH, OUTPUTS
    order = args.order.split(",")
    if sorted(order) != sorted(ROLES) or not 0 <= args.top_p <= 1:
        parser.error("requires one of each arm and top-p within [0, 1]")
    lanes, identities = batch.frozen_cell(args)
    binding = batch.model_context_receipt(args.model, args.context, identities["tokenizer_sha256"]) if args.model else None
    plan = {**parity.plan_for(args, lanes, identities, binding), "arms": order, "arm_timeout_s": ARM_TIMEOUT,
            "raw_bytes_total": len(ROLES) * 4 * RAW_BYTES, "timing_starts_at_generated_ordinal": WARM,
            "visits_per_arm": ["timing", "stage-profile", "raw-scores"], "raw_scores_in_timing": False,
            "stage_events_in_timing": False}
    if args.describe:
        print(json.dumps(plan, sort_keys=True))
        return
    if (None in (args.model, args.out, args.port) or not 1024 <= args.port <= 65533 or sys.byteorder != "little"
            or os.environ.get("TRITON_INTERPRET", "0") != "0" or not args.out.is_absolute()
            or args.out.parent.resolve(strict=True) != args.out.parent or os.path.lexists(args.out)
            or any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (args.model, args.model / "config.json"))
            or shutil.disk_usage(args.out.parent).free < 2 * plan["raw_bytes_total"]):
        parser.error("native overlap needs immutable weights, fresh absolute output, three ports and raw disk budget")
    import torch

    hardware = actor.hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(hardware[0])
    (args.out / "topology.txt").write_text(hardware[1])
    actor.write(args.out / "plan.json", plan)
    records, reports = {}, {}
    for role in order:
        args.overlap_arm = role
        out = args.out / role
        out.mkdir(mode=0o700)
        fence = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=300)
        workers = torch.multiprocessing.spawn(worker, args=(args, out, lanes, fence, token_bytes(16)), nprocs=8, join=False)
        actor.join_workers(workers, ARM_TIMEOUT)
        if actor.hardware() != hardware:
            raise RuntimeError("GPU roster, topology or power cap changed during PP2 overlap comparison")
        records[role] = [json.loads((out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
        reports[role] = summarize(records[role], lanes, args, binding, role)
        check_selected_score_bytes(out, records[role][0]["tokens"], records[role][0]["selected_scores"])
    if len({record["pid"] for arm in records.values() for record in arm}) != len(ROLES) * WIDTH:
        raise ValueError("PP2 overlap arms must use separate worker cohorts")
    origins = ("checkpoint", "checkpoint_files", "source_sha256", "native", "model", "state", "slot_grants")
    for role in ROLES[1:]:
        for a, b in zip(records[ROLES[0]], records[role], strict=True):
            if any(a[key] != b[key] for key in origins if key != "native") or any(
                    (a["native"][key]["path"], a["native"][key]["sha256"])
                    != (b["native"][key]["path"], b["native"][key]["sha256"]) for key in a["native"]):
                raise ValueError("PP2 overlap arms changed target source, native kernel, model or local pages")
    verdict = {**parity_result(records, reports), "plan": plan, "arms": reports, "fresh_cohorts_per_arm": 1,
               "witness_sha256": actor.digest(Path(__file__)), "bootstrap_sha256": actor.digest(Path(parity.__file__)),
               "torch": str(torch.__version__), "torch_git": torch.version.git_version, "cuda": torch.version.cuda}
    batch.publish(args.out / "verdict.json", verdict)


if __name__ == "__main__":
    main()
