"""Private, separate diagnostic of the fixed TP4+PP2 DeepSeek stage costs."""

from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from functools import partial, wraps
import json
from math import isfinite
import os
from pathlib import Path
from secrets import token_bytes
from statistics import median
from time import monotonic_ns

import local_pipeline_actual as actor
import local_pipeline_batch as batch
import local_pipeline_dispatch_parity as parity


LANES, OUTPUTS = 8, 512
DECODE_FIRST, DECODE_COUNT = 16, 16


def expected_rows():
    prefill = [(slot, "prefill", [slot], actor.PROMPT_ROWS, [actor.PROMPT_ROWS]) for slot in range(LANES)]
    decode = [(LANES + ordinal - 1, "decode", list(range(LANES)), LANES, [actor.PROMPT_ROWS + ordinal] * LANES)
              for ordinal in range(DECODE_FIRST, DECODE_FIRST + DECODE_COUNT)]
    return prefill + decode


def expected_payload(phase):
    rows = actor.PROMPT_ROWS // 4 if phase == "prefill" else LANES
    return rows * actor.WIRE_ROW_BYTES


@contextmanager
def hook(owner, name, decorator):
    """Temporarily instrument one callable in the exclusive diagnostic worker."""
    defined = name in vars(owner)
    original = getattr(owner, name)
    setattr(owner, name, decorator(original))
    try:
        yield
    finally:
        if defined:
            setattr(owner, name, original)
        else:
            delattr(owner, name)


class StageProfile:
    def __init__(self, rank, event, clock=monotonic_ns):
        self.rank, self.event, self.clock = rank, event, clock
        self.expected = {row[0]: row for row in expected_rows()}
        self.active = None
        self.records = []

    def observe(self, sequence, inputs, prepared, forward):
        expected = self.expected.get(sequence)
        if expected is None:
            return forward()
        _, score_rows, ends, rows = prepared
        _, phase, slots, _, _ = expected
        actual = (sequence, phase, [item.handle.slot for item in inputs], rows, list(ends))
        if (actual != expected or len(score_rows) != len(slots)
                or any(len(item.ids) != (actor.PROMPT_ROWS if phase == "prefill" else 1) for item in inputs)):
            raise ValueError("PP2 profile step does not match the frozen phase shape")
        self.active = {"step": list(actual), "intervals": {}}
        try:
            start = self.clock()
            result = forward()
            self.active["dispatch_host_ns"] = [start, self.clock()]
            intervals = self.active["intervals"]
            if self.rank < 4:
                target_end = intervals["target"]["events"][1]
                send_start = intervals["boundary"]["events"][0]
                self.active["prepare_boundary"] = {
                    "device_stream_ms": target_end.elapsed_time(send_start),
                    "host_ns": [intervals["target"]["host_ns"][1], intervals["boundary"]["host_ns"][0]],
                }
            for span in intervals.values():
                first, last = span.pop("events")
                # _forward has already joined the transport's local CUDA fence.
                span["device_stream_ms"] = first.elapsed_time(last)
            self.records.append(self.active)
            return result
        finally:
            self.active = None

    def instrument(self, label, original, *, wire=False):
        @wraps(original)
        def measured(*args, **kwargs):
            if self.active is None:
                return original(*args, **kwargs)
            spans = self.active["intervals"]
            if label in spans:
                raise ValueError("PP2 profile phase ran more than once in one step")
            first, last = self.event(), self.event()
            span = {"events": (first, last)}
            spans[label] = span
            if wire:
                packet, peer = args
                span["bytes"] = packet.numel() * packet.element_size()
                span["peer"] = peer
            started = self.clock()
            first.record()
            result = original(*args, **kwargs)
            last.record()
            span["host_ns"] = [started, self.clock()]
            return result

        return measured


def execute(rank, target, world, fence, owners, namespace, lanes, output_tokens, top_p, report):
    import torch
    from tensorfold.families.deepseek_v4.cuda import pipeline_decode

    profile = StageProfile(rank, lambda: torch.cuda.Event(enable_timing=True))
    before = {"allocated_bytes": torch.cuda.memory_allocated(world.device),
              "reserved_bytes": torch.cuda.memory_reserved(world.device)}
    torch.cuda.reset_peak_memory_stats(world.device)
    with ExitStack() as scope:
        scope.enter_context(hook(target, "forward_stage", partial(profile.instrument, "target")))
        direction = "send" if rank < 4 else "recv"
        scope.enter_context(hook(world, direction, lambda fn: profile.instrument("boundary", fn, wire=True)))
        if rank >= 4:
            scope.enter_context(hook(target, "end", partial(profile.instrument, "head")))
            scope.enter_context(hook(pipeline_decode, "_choose", partial(profile.instrument, "choose")))
        parity.execute(rank, target, world, fence, owners, namespace, lanes, output_tokens, top_p, report,
                       observe_step=profile.observe)
    report["stage_profile"] = profile.records
    report["profile_memory"] = {"ready": before, "peak_allocated_bytes": torch.cuda.max_memory_allocated(world.device),
                                "peak_reserved_bytes": torch.cuda.max_memory_reserved(world.device)}


def worker(rank, args, out, lanes, fence, namespace):
    parity.worker(rank, args, out, lanes, fence, namespace, execute_dispatch=execute)


def summarize(records):
    expected = expected_rows()
    if [r["rank"] for r in records] != list(range(8)):
        raise ValueError("PP2 stage profile requires eight ordered rank receipts")
    summary = {}
    for rank, record in enumerate(records):
        observations = record["stage_profile"]
        if [tuple(item["step"]) for item in observations] != expected:
            raise ValueError(f"rank {rank} did not profile the eight prompts and selected steady rounds")
        per_phase = {}
        for item in observations:
            _, phase, _, _, _ = item["step"]
            spans = item["intervals"]
            labels = ("target", "boundary") if rank < 4 else ("boundary", "target", "head", "choose")
            if set(spans) != set(labels):
                raise ValueError(f"rank {rank} profiled a phase it does not own")
            boundary = spans["boundary"]
            if boundary["bytes"] != expected_payload(phase) or boundary["peer"] != rank ^ 4:
                raise ValueError(f"rank {rank} observed wrong PP2 boundary bytes or peer")
            dispatch_start, dispatch_end = item["dispatch_host_ns"]
            if not 0 < dispatch_start < dispatch_end:
                raise ValueError("invalid PP2 stage profile command interval")
            values = per_phase.setdefault(phase, {})
            for name, span in spans.items():
                a, b = span["host_ns"]
                ms = span["device_stream_ms"]
                if not dispatch_start <= a < b <= dispatch_end or not isfinite(ms) or ms < 0:
                    raise ValueError("invalid PP2 local stage profile interval")
                values.setdefault(name, []).append((ms, (b - a) / 1e6))
            target, boundary = (spans[name]["host_ns"] for name in ("target", "boundary"))
            if rank < 4:
                prepare = item["prepare_boundary"]
                ms = prepare["device_stream_ms"]
                if (prepare["host_ns"] != [target[1], boundary[0]] or target[1] > boundary[0]
                        or not isfinite(ms) or ms < 0):
                    raise ValueError("PP2 input stage has invalid boundary preparation timing")
                values.setdefault("prepare_boundary", []).append((ms, (boundary[0] - target[1]) / 1e6))
            if rank >= 4:
                head, choose = (spans[name]["host_ns"] for name in ("head", "choose"))
                if not boundary[1] <= target[0] <= head[0] <= head[1] <= target[1] <= choose[0]:
                    raise ValueError("PP2 output-stage head or selection is out of causal order")
                compute_ms = spans["target"]["device_stream_ms"] - spans["head"]["device_stream_ms"]
                if compute_ms < 0:
                    raise ValueError("PP2 head exceeds the inclusive target stream interval")
                compute_host_ms = ((target[1] - target[0]) - (head[1] - head[0])) / 1e6
                values.setdefault("target_excluding_head", []).append((compute_ms, compute_host_ms))
        summary[str(rank)] = {phase: {name: {"median_stream_ms": median(pair[0] for pair in timings),
                                            "median_host_ms": median(pair[1] for pair in timings),
                                            "samples": len(timings)}
                                      for name, timings in values.items()}
                              for phase, values in per_phase.items()}
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--mode", choices=("greedy", "sampled"), default="sampled")
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--context", type=int, choices=(actor.CONTEXT, actor.FULL_CONTEXT), default=actor.FULL_CONTEXT)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    args.repeat, args.concurrency, args.output_tokens = 0, LANES, OUTPUTS
    if not 0 <= args.top_p <= 1:
        parser.error("top-p must be within [0, 1]")
    lanes, identities = batch.frozen_cell(args)
    binding = batch.model_context_receipt(args.model, args.context, identities["tokenizer_sha256"]) if args.model else None
    plan = {**parity.plan_for(args, lanes, identities, binding), "arms": ["dispatch-stage-profile"],
            "diagnostic_only": True, "stage_layers": [[0, 20], [20, 40]], "profiled_steps": expected_rows(),
            "funded_lane_tokens": actor.PROMPT_ROWS + OUTPUTS, "physical_slots_per_rank": LANES + 1,
            "pages_per_rank": LANES * ((actor.PROMPT_ROWS + OUTPUTS) // 64)}
    if args.describe:
        print(json.dumps(plan, sort_keys=True))
        return
    if (None in (args.model, args.out, args.port) or not 1024 <= args.port <= 65533
            or os.environ.get("TRITON_INTERPRET", "0") != "0" or not args.out.is_absolute()
            or args.out.parent.resolve(strict=True) != args.out.parent or os.path.lexists(args.out)
            or any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (args.model, args.model / "config.json"))):
        parser.error("native profile needs immutable weights, fresh absolute output, and three rendezvous ports")
    import torch

    hardware = actor.hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(hardware[0])
    (args.out / "topology.txt").write_text(hardware[1])
    actor.write(args.out / "plan.json", plan)
    fence = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=300)
    workers = torch.multiprocessing.spawn(worker, args=(args, args.out, lanes, fence, token_bytes(16)),
                                          nprocs=8, join=False)
    actor.join_workers(workers, actor._ARM_TIMEOUT_S)
    if actor.hardware() != hardware:
        raise RuntimeError("GPU roster, topology or power cap changed during the stage profile")
    records = [json.loads((args.out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    verdict = batch.compare(records, lanes, OUTPUTS, args.etp, context=args.context, model_binding=binding)
    if len({r["dispatch_wire_sha256"] for r in records}) != 1 or not all(r["dispatch_slots_retired"] for r in records):
        raise ValueError("PP2 profile dispatch did not establish common ordered retirement")
    verdict.update({"input_plan": plan, "stage_intervals_by_rank": summarize(records),
                    "diagnostic_only": True, "profile_memory_by_rank": [r["profile_memory"] for r in records],
                    "witness_sha256": actor.digest(Path(__file__)), "bootstrap_sha256": actor.digest(Path(parity.__file__)),
                    "torch": str(torch.__version__), "torch_git": torch.version.git_version, "cuda": torch.version.cuda})
    batch.publish(args.out / "verdict.json", verdict)


if __name__ == "__main__":
    main()
