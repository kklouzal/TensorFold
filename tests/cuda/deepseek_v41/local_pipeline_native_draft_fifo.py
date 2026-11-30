"""Private C1 native PP2 FIFO proposal, cancellation and slot reuse diagnostic."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
from secrets import token_bytes
import sys
from threading import Event

import local_pipeline_actual as actor
import local_pipeline_batch as batch
import local_pipeline_dispatch_parity as parity
import local_pipeline_proposal_verify as proposal


OUTPUTS = 16
# 16 outputs need at least three actual verification turns even at D5.
REQUESTS = ("complete", "cancel", "reuse")
DRAFT_PLACEMENT = {"pipeline_stage": 1, "tensor_parallel_size": 4, "expert_tensor_parallel_size": 4}


def run_requests(dispatch, lane, outputs, top_p, depth, device_binding):
    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.scheduler import Scheduler
    from tensorfold.engine.exact_sampling import Sampling
    from tensorfold.families.deepseek_v4.cuda.pipeline_scheduler import PipelineSpeculativeDecoder

    decoder = PipelineSpeculativeDecoder(dispatch, depth=depth)
    input_bytes = sys.getsizeof(list(lane.ids)) + sum(map(sys.getsizeof, lane.ids))
    scheduler = Scheduler(decoder, max_streams=1, max_pending_requests=1, admission_policy="fifo",
                          max_waiting_input_bytes=input_bytes, output_queue_tokens=depth + 1,
                          worker_prepare=device_binding)
    policy = None if lane.seed is None else Sampling(seed=lane.seed, top_k=0, top_p=top_p)
    result = {}
    primary = None
    try:
        scheduler.start()
        for role in REQUESTS:
            ids = []
            before = dispatch._draft_sequence
            if role == "cancel":
                prepared, release = dispatch.cancel_gate = (Event(), Event())
                with ThreadPoolExecutor(max_workers=1) as caller:
                    future = caller.submit(scheduler.submit, lane.ids, outputs, policy, True,
                                           ids.extend, stop_eos=False)
                    try:
                        if not prepared.wait(120):
                            raise TimeoutError("native PP2 cancellation never reached a prepared draft")
                        stream = decoder.streams[0]
                        if len(stream.out) != 1 or dispatch._generations != [2]:
                            raise RuntimeError("native PP2 cancellation did not bind the first draft of generation two")
                        scheduler._request_cancel(stream.cancel)
                    finally:
                        release.set()
                    stats = future.result(timeout=120)
                dispatch.cancel_gate = None
            else:
                stats = scheduler.submit(lane.ids, outputs, policy, True, ids.extend, stop_eos=False)
            result[role] = {"ids": ids, "stats": stats, "retired_draft_rounds": dispatch._draft_sequence - before}
    except BaseException as failure:
        primary = failure
    failures = []
    try:
        scheduler.close()
    except BaseException as failure:
        failures.append(failure)
    raise_failures(primary, failures)
    if not decoder.stopped or decoder.live() or scheduler.pending_requests:
        raise RuntimeError("native PP2 draft FIFO did not drain")
    for role in ("complete", "reuse"):
        visit = result[role]
        if (len(visit["ids"]) != outputs or visit["stats"]["committed_output_tokens"] != outputs
                or visit["retired_draft_rounds"] < 2 or visit["stats"]["drafted"] < 2):
            raise RuntimeError("native PP2 FIFO lacked two settled draft rounds and complete delivery")
    if (len(result["cancel"]["ids"]) != 1 or result["cancel"]["retired_draft_rounds"] != 1
            or result["cancel"]["stats"]["committed_output_tokens"] != 1
            or result["complete"]["ids"] != result["reuse"]["ids"]):
        raise RuntimeError("native PP2 cancellation or independent slot reuse changed delivery")
    return result


def execute(rank, target, world, fence, owners, namespace, lanes, outputs, top_p, report, *, args, ft):
    import torch
    from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineDispatch
    from tensorfold.families.deepseek_v4.cuda.pipeline_native_draft import PipelineNativeDraft

    target.pool.detach(0)  # Bootstrap grants the exact future slot; dispatch owns its live generation.
    owner = PipelineNativeDraft(world, target, namespace, vocabulary=actor.VOCAB, eos=(), timeout_s=240)
    owners["native_draft"] = owner
    target_etp = target.w.expert_tensor_parallel_size
    startup = json.dumps({"target": report["checkpoint"], "target_etp": target_etp, "ft": ft},
                         sort_keys=True, separators=(",", ":")).encode()
    weights = None if owner.input_stage else proposal.load_bound_ft(args.draft, target, target.w.stage, ft)
    owner.prepare(startup, weights)
    keeps = []

    class WitnessDispatch(PipelineDispatch):
        cancel_gate = None

        def _prepare_native_draft(self, sequence, wire, request):
            pending = super()._prepare_native_draft(sequence, wire, request)
            if self.cancel_gate is not None:
                prepared, release = self.cancel_gate
                prepared.set()
                if not release.wait(120):
                    raise TimeoutError("native PP2 cancellation observer did not retire")

            def retire(receipt):
                pending.retire(receipt)
                (_, kept), = receipt.decisions
                keeps.append([request.handle.generation, kept])

            return replace(pending, retire=retire)

    dispatch = WitnessDispatch(world, target, namespace, vocabulary=actor.VOCAB, timeout_s=240, native_draft=owner)
    owners["dispatcher"] = dispatch
    result = None
    if rank == 0:
        result = run_requests(dispatch, lanes[0], outputs, top_p, args.depth, partial(torch.cuda.set_device, target.device))
    else:
        dispatch.follow(wait_idle=True)
    if (dispatch._generations != [3] or target.pool.owned or not owner.closed or owner.pending is not None
            or [row for row in keeps if row[0] == 2] != [[2, 0]]):
        raise RuntimeError("native PP2 draft lifecycle did not retire its three slot generations")
    dispatch.close()
    del owners["dispatcher"], owners["native_draft"]
    report.update({"fifo_visits": result, "draft_rounds": dispatch._draft_sequence, "generations": dispatch._generations,
                   "settlements": keeps, "ft": ft, "target_etp": target_etp,
                   "ft_loaded_identity": None if weights is None else weights.identity,
                   "draft_placement": None if weights is None else {
                       "pipeline_stage": target.w.stage.index, "tensor_parallel_size": weights.layout.world,
                       "expert_tensor_parallel_size": weights.layout.etp}})


def worker(rank, args, out, lanes, fence, namespace, ft):
    parity.worker(rank, args, out, lanes, fence, namespace, execute_dispatch=partial(execute, args=args, ft=ft))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--mode", choices=("greedy", "sampled"), default="sampled")
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), default=4,
                        help="target routed-expert degree on each TP4 stage")
    parser.add_argument("--depth", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--context", type=int, choices=(actor.CONTEXT, actor.FULL_CONTEXT), default=actor.FULL_CONTEXT)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    args.repeat, args.concurrency, args.output_tokens = 0, 1, OUTPUTS
    if not 0 <= args.top_p <= 1:
        parser.error("top-p must be within [0, 1]")
    lanes, identities = batch.frozen_cell(args)
    binding = batch.model_context_receipt(args.model, args.context, identities["tokenizer_sha256"])
    ft = proposal.ft_metadata(args.draft)
    plan = {**parity.plan_for(args, lanes, identities, binding), "arms": ["native-draft-fifo"],
            "depth": args.depth, "visits": list(REQUESTS), "draft_files": ft,
            "draft_placement": DRAFT_PLACEMENT, "output_queue_tokens": args.depth + 1, "diagnostic_only": True}
    if args.describe:
        print(json.dumps(plan, sort_keys=True))
        return
    if (args.out is None or args.port is None or not 1024 <= args.port <= 65533
            or os.environ.get("TRITON_INTERPRET", "0") != "0" or not args.out.is_absolute()
            or args.out.parent.resolve(strict=True) != args.out.parent or os.path.lexists(args.out)
            or any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (args.model, args.model / "config.json", args.draft))):
        parser.error("native FIFO needs immutable model and FT mounts, fresh absolute output and three ports")
    import torch

    hardware = actor.hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(hardware[0])
    (args.out / "topology.txt").write_text(hardware[1])
    actor.write(args.out / "plan.json", plan)
    fence = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=300)
    cohort = torch.multiprocessing.spawn(worker, args=(args, args.out, lanes, fence, token_bytes(16), ft),
                                         nprocs=8, join=False)
    actor.join_workers(cohort, actor._ARM_TIMEOUT_S)
    records = [json.loads((args.out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    first = records[0]
    if (actor.hardware() != hardware or [record["rank"] for record in records] != list(range(8))
            or len({record["pid"] for record in records}) != 8
            or first["fifo_visits"] is None or any(record["fifo_visits"] is not None for record in records[1:])
            or any(record["checkpoint"] != first["checkpoint"] or record["ft"] != ft
                   or record["draft_rounds"] != first["draft_rounds"] or record["generations"] != [3]
                   or record["settlements"] != first["settlements"]
                   or record["pages_retired"] is not True
                   or record["state"] != batch.planned_state(args.context, 1, OUTPUTS, rank // 4)
                   or record["target_etp"] != args.etp
                   or record["local_experts"] != 384 * args.etp // 4
                   or record["compact_w576"] is not (args.etp == 4)
                   or record["draft_placement"] != (None if rank < 4 else DRAFT_PLACEMENT)
                   or record["ft_loaded_identity"] != (None if rank < 4 else ft["weights_identity"])
                   for rank, record in enumerate(records))):
        raise RuntimeError("native PP2 draft FIFO missed exact source, stage ownership or retirement")
    batch.publish(args.out / "verdict.json", {"plan": plan, "all_ranks_retired": True, "fifo_visits": first["fifo_visits"],
                                              "witness_sha256": actor.digest(Path(__file__))})


if __name__ == "__main__":
    main()
