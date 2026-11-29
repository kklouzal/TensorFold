"""Untimed native PP2 control for mixed decode frontiers at the short-index boundary."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from secrets import token_bytes
import struct
from unittest.mock import patch

import local_pipeline_actual as actor
import local_pipeline_batch as batch


SHORT = 32_768
IMAGE_TOKEN = 129_264
CAPACITIES = (SHORT + 2, actor.PROMPT_ROWS + 4)
OBSERVATIONS = (((0, 1), (SHORT, actor.PROMPT_ROWS + 1)),
                ((0, 1), (SHORT + 1, actor.PROMPT_ROWS + 2)),
                ((1,), (actor.PROMPT_ROWS + 3,)))
LAYERS = ((2, 8, 14), (20, 24, 28, 32, 36))


def fixture(lanes):
    sources = lanes[:5]
    if (len(sources) != 5 or len({lane.key for lane in sources}) != 5
            or any(len(lane.ids) != actor.PROMPT_ROWS for lane in sources)):
        raise ValueError("PP2 frontier witness needs five distinct frozen 8K text lanes")
    long = tuple(item for lane in sources[:4] for item in lane.ids)[:-1]
    short = tuple(sources[4].ids)
    if len(long) != SHORT - 1 or any(type(x) is not int or not 0 <= x < actor.VOCAB or x == IMAGE_TOKEN
                                     for ids in (long, short) for x in ids):
        raise ValueError("PP2 frontier witness requires exact bounded text tokens without image positions")
    return (long, short), (sources[0].seed, sources[4].seed)


def choices_record(choices):
    if any(not math.isfinite(choice.score) for choice in choices):
        raise ValueError("PP2 boundary selected a nonfinite target score")
    return [[choice.token, struct.pack("<f", choice.score).hex()] for choice in choices]


def drive(controller, prompts, seeds, top_p):
    from tensorfold.engine.exact_sampling import Sampling
    from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineInput

    handles = [controller.attach(slot, capacity) for slot, capacity in enumerate(CAPACITIES)]
    policies = [None if seed is None else Sampling(seed=seed, top_k=0, top_p=top_p) for seed in seeds]
    long, short = prompts
    for start in range(0, 3 * actor.PROMPT_ROWS, actor.PROMPT_ROWS):
        controller.append_prompt(handles[0], long[start:start + actor.PROMPT_ROWS])
    first = [controller.step((PipelineInput(handle, ids, policy),))[0] for handle, ids, policy in
             zip(handles, (long[3 * actor.PROMPT_ROWS:], short), policies, strict=True)]
    results = [choices_record(first)]
    latest = dict(enumerate(first))
    for index, (slots, _) in enumerate(OBSERVATIONS):
        if index == 2:
            controller.detach(handles[0])
        inputs = tuple(PipelineInput(handles[slot], (latest[slot].token,), policies[slot]) for slot in slots)
        choices = controller.step(inputs)
        latest.update(zip(slots, choices, strict=True))
        results.append(choices_record(choices))
    controller.detach(handles[1])
    controller.stop()
    return results


def execute(rank, world, target, namespace, owners, prompts, seeds, top_p, report, *, bounded):
    from tensorfold.families.deepseek_v4.cuda.kernels import mu_packed
    from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineDispatch
    from tensorfold.families.deepseek_v4.cuda.target import PP2_SHORT_DECODE_CONTEXT

    if SHORT != PP2_SHORT_DECODE_CONTEXT:
        raise ValueError("PP2 comparison no longer targets the admitted short class")
    stage_layers = LAYERS[rank // 4]
    captured = []
    trace = sha256()
    original_select = mu_packed.select_positions
    original_forward = target.forward_stage

    class TracedDispatch(PipelineDispatch):
        def _forward(self, wire, inputs, prepared):
            sequence = self._step_sequence
            batch.add_trace(trace, sequence, wire)
            index = sequence - 5
            if index < 0:
                return super()._forward(wire, inputs, prepared)
            expected_slots, expected_ends = OBSERVATIONS[index]
            _, _, ends, _ = prepared
            if tuple(item.handle.slot for item in inputs) != expected_slots or ends != expected_ends:
                raise ValueError("PP2 cursor or mixed-lane order changed")
            observed = {"slots": list(expected_slots), "ends": list(ends), "selectors": []}

            def select(*args, **kwargs):
                layer = stage_layers[len(observed["selectors"])]
                expected_ratio = 2 if layer < 20 else 1
                if (kwargs["source"] != target.g.source_of(layer) or kwargs["ratio"] != expected_ratio
                        or kwargs["width"] != observed["context"] // expected_ratio):
                    raise ValueError("PP2 indexer did not use its recorded stage-local class")
                out = original_select(*args, **kwargs)
                # This is an untimed witness. Preserve the actual ordered int32 rows before losing the owner.
                indices = out.cpu().tolist()
                observed["selectors"].append({"layer": layer, "width": kwargs["width"], "indices": indices})
                return out

            def forward(step, *args, **kwargs):
                if ("context" in observed or not step.single_token_slots
                        or step.positions.tolist() != [end - 1 for end in ends]):
                    raise ValueError("PP2 staged continuation positions differ from the host proof")
                observed["context"] = step.decode_index_context or target.index_context
                with patch.object(mu_packed, "select_positions", select):
                    return original_forward(step, *args, **kwargs)

            with patch.object(target, "forward_stage", forward):
                result = super()._forward(wire, inputs, prepared)
            if len(observed["selectors"]) != len(stage_layers):
                raise ValueError("PP2 witness missed a stage-local indexer")
            captured.append(observed)
            return result

    for slot, pages in enumerate(report["slot_grants"]):
        if target.pool.owned[slot] != pages:
            raise ValueError("PP2 boundary setup changed the physical grants")
        target.pool.detach(slot)
    controller = TracedDispatch(world, target, namespace, vocabulary=actor.VOCAB, timeout_s=240,
                                short_decode_index=bounded)
    owners["dispatcher"] = controller
    results = drive(controller, prompts, seeds, top_p) if rank == 0 else controller.follow()
    if (controller._step_sequence != 8 or controller._sequence != 13 or len(captured) != len(OBSERVATIONS)
            or controller.short_decode_index_steps != (2 if bounded else 0)
            or target.pool.owned or len(target.pool.free) != target.pool.pages):
        raise ValueError("PP2 boundary worker failed to finish and retire ordered work")
    controller.close()
    del owners["dispatcher"]
    report.update(observations=captured, choices=results, wire_sha256=trace.hexdigest(),
                  commands=controller._sequence, slots_retired=True)


def worker(rank, args, out, prompts, seeds, fence, namespace, bounded):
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
            target, report = actor.build_target(rank, args.model, args.etp, world, stage, local, owners,
                                                "pp2-index-boundary", capacities=CAPACITIES, context=actor.FULL_CONTEXT)
            report["state"] = batch.state_receipt(target)
            report["model_config_sha256"] = actor.digest(args.model / "config.json")
            execute(rank, world, target, namespace, owners, prompts, seeds, args.top_p, report, bounded=bounded)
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


def compare(full, short, config_sha256):
    if len(full) != 8 or len(short) != 8 or len({row["pid"] for row in (*full, *short)}) != 16:
        raise ValueError("PP2 frontier comparison requires two independent eight-rank cohorts")
    checked = 0
    if len({row["checkpoint"] for row in (*full, *short)}) != 1:
        raise ValueError("PP2 frontier comparison did not use one bound checkpoint")
    for rank, (a, b) in enumerate(zip(full, short, strict=True)):
        for arm, row in enumerate((a, b)):
            contexts = [actor.FULL_CONTEXT] * 3 if arm == 0 else [SHORT, actor.FULL_CONTEXT, SHORT]
            if (row["rank"] != rank or row["commands"] != 13 or row["slots_retired"] is not True
                    or row["pages_retired"] is not True or row["model_config_sha256"] != config_sha256
                    or row["state"]["context"] != actor.FULL_CONTEXT
                    or row["owned_layers"] != list(range(rank // 4 * 20, rank // 4 * 20 + 20))
                    or [x["context"] for x in row["observations"]] != contexts
                    or [(tuple(x["slots"]), tuple(x["ends"])) for x in row["observations"]] != list(OBSERVATIONS)):
                raise ValueError(f"PP2 rank {rank} did not observe every prescribed index class and cursor")
            if rank and row["choices"] is not None:
                raise ValueError("PP2 followers must not publish selected scores")
        if any(a[key] != b[key] for key in ("wire_sha256", "choices", "checkpoint", "checkpoint_files", "state",
                                            "slot_grants", "source_sha256")):
            raise ValueError(f"PP2 rank {rank} changed exact wire, scores, tokens or target identity")
        native_ids = lambda row: {name: (v["path"], v["sha256"]) for name, v in row["native"].items()}
        if native_ids(a) != native_ids(b):
            raise ValueError(f"PP2 rank {rank} changed native binaries")
        if a["observations"] != full[rank // 4 * 4]["observations"]:
            raise ValueError(f"PP2 rank {rank} changed stage-local selected indices")
        for old, new in zip(a["observations"], b["observations"], strict=True):
            expected_layers = LAYERS[rank // 4]
            for record in (old, new):
                if ([entry["layer"] for entry in record["selectors"]] != list(expected_layers)
                        or any(entry["width"] != record["context"] // (2 if entry["layer"] < 20 else 1)
                               for entry in record["selectors"])):
                    raise ValueError(f"PP2 rank {rank} differs from its prescribed selector widths")
            for left, right in zip(old["selectors"], new["selectors"], strict=True):
                if (left["indices"] != right["indices"] or len(left["indices"]) != len(old["slots"])
                        or any(len(row) != 512 for row in left["indices"])):
                    raise ValueError(f"PP2 rank {rank} layer {left['layer']} changed its selected indices")
                checked += len(left["indices"])
    if (len({row["wire_sha256"] for row in full}) != 1
            or not isinstance(full[0]["choices"], list) or [len(part) for part in full[0]["choices"]] != [2, 2, 2, 1]):
        raise ValueError("PP2 comparison lacks its rank-zero token and score witnesses")
    for step in full[0]["choices"]:
        for token, score in step:
            if (type(token) is not int or not 0 <= token < actor.VOCAB or type(score) is not str
                    or len(score) != 8 or not math.isfinite(struct.unpack("<f", bytes.fromhex(score))[0])):
                raise ValueError("PP2 result has invalid raw token or FP32 score data")
    return {"exact_selected_indices": True, "exact_token_and_score_bits": True,
            "index_rows_compared": checked, "all_rank_slots_retired": True}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "corpus", "tokenizer", "model", "out"):
        parser.add_argument(f"--{name}", required=name != "out", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--mode", choices=("greedy", "sampled"), required=True)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.top_p <= 1:
        parser.error("top-p must be within [0, 1]")
    args.concurrency, args.repeat = 8, 0
    lanes, identity = batch.frozen_cell(args)
    prompts, seeds = fixture(lanes)
    model = batch.model_context_receipt(args.model, actor.FULL_CONTEXT, identity["tokenizer_sha256"])
    plan = {**identity, **model, "mode": args.mode, "etp": args.etp, "top_p": args.top_p,
            "fixture_keys": [lane.key for lane in lanes[:5]], "prompt_lengths": list(map(len, prompts)),
            "prompt_sha256": [batch.token_digest(ids) for ids in prompts], "capacities": list(CAPACITIES),
            "context": actor.FULL_CONTEXT, "observations": OBSERVATIONS, "untimed": True}
    if args.describe:
        print(json.dumps(plan, sort_keys=True))
        return
    if (None in (args.out, args.port) or not 1024 <= args.port <= 65533 or not args.out.is_absolute()
            or args.out.parent.resolve(strict=True) != args.out.parent or os.path.lexists(args.out)
            or os.environ.get("TRITON_INTERPRET", "0") != "0"
            or not os.statvfs(args.model).f_flag & os.ST_RDONLY):
        parser.error("native PP2 boundary requires CUDA, immutable model, fresh output and three rendezvous ports")
    import torch

    hardware = actor.hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    actor.write(args.out / "plan.json", plan)
    (args.out / "hardware.csv").write_text(hardware[0])
    (args.out / "topology.txt").write_text(hardware[1])
    arms = []
    for name, bounded in (("full", False), ("short", True)):
        out = args.out / name
        out.mkdir(mode=0o700)
        fence = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=300)
        actors = torch.multiprocessing.spawn(worker, args=(args, out, prompts, seeds, fence, token_bytes(16), bounded),
                                             nprocs=8, join=False)
        actor.join_workers(actors, actor._ARM_TIMEOUT_S)
        if actor.hardware() != hardware:
            raise RuntimeError("GPU roster, topology or power cap changed during PP2 boundary")
        arms.append([json.loads((out / f"rank-{rank}.json").read_bytes()) for rank in range(8)])
    report = compare(*arms, model["model_config_sha256"])
    batch.publish(args.out / "verdict.json", {**report, "input_plan": plan,
                                              "witness_sha256": actor.digest(Path(__file__))})


if __name__ == "__main__":
    main()
