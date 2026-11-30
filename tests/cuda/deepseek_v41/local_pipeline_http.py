"""Private loopback HTTP witness for eight-rank DeepSeek D0 FIFO serving."""

from argparse import ArgumentParser
from functools import partial
import json
import os
from pathlib import Path
from secrets import token_bytes
from struct import calcsize
import sys

import local_pipeline_actual as actor
import local_pipeline_batch as batch

_HOST = "127.0.0.1"
_SLOTS, _REPLY, _BLOCK = 32, 512, 64
_CONNECTIONS = _SLOTS + 1  # one local status connection while all generation lanes are occupied
_MODEL_NAME = "deepseek-v4.1-flash"
_MAX_LIFETIME_S = 3600


def funding(context, one_native_window=False):
    short = actor.PROMPT_ROWS + _REPLY
    if one_native_window:
        if context != actor.FULL_CONTEXT:
            raise ValueError("one native window requires --context 1048576")
        return (actor.FULL_CONTEXT,) + (short,) * (_SLOTS - 1)
    return (short,) * _SLOTS


def pool_pages(windows):
    return sum(-(-window // _BLOCK) for window in windows)


def funded_window(capacity, one_native_window=False):
    windows = funding(capacity.context, one_native_window)
    if (capacity.slots != _SLOTS or capacity.max_tokens != actor.PROMPT_ROWS or capacity.context < max(windows)
            or capacity.pages < pool_pages(windows)):
        raise ValueError("the DeepSeek PP2 HTTP witness requires all C32 planned page grants")
    return max(windows)


def funded_profiles(windows):
    return [{"context_tokens": window, "requests": windows.count(window)} for window in dict.fromkeys(windows)]


def planned_state(context, windows, stage):
    state = batch.planned_state(context, _SLOTS, _REPLY, stage)
    short_pages = pool_pages(funding(context))
    state["packed_pool_bytes"] = state["packed_pool_bytes"] // short_pages * pool_pages(windows)
    return state


class Engine:
    concurrent = True
    tp, pp, depth = 4, 2, 0

    @classmethod
    def topology(cls, etp):
        return {"tensor_parallel_size": cls.tp, "pipeline_parallel_size": cls.pp,
                "expert_tensor_parallel_size": etp, "world_size": cls.tp * cls.pp}

    def __init__(self, dispatch, eos, etp, device_binding, *, one_native_window=False,
                 leader_only_sampling=False, ordered_unfiltered_sampling=False):
        from tensorfold.cuda.scheduler import Scheduler
        from tensorfold.families.deepseek_v4 import ROTOR_KV_DTYPE
        from tensorfold.families.deepseek_v4.cuda.pipeline_scheduler import PipelineD0Decoder

        capacity = dispatch.capacity
        windows = funding(capacity.context, one_native_window)
        self.eos = eos
        self.limit = funded_window(capacity, one_native_window)
        self.model_kv_dtype = ROTOR_KV_DTYPE
        self.expert_tensor_parallel_size = etp
        self.capacity_plan = {"target_context": capacity.context,
                              "topology": self.topology(etp),
                              "session_capacity": {"resident_capacity": _SLOTS, "context_tokens": min(windows)},
                              "maximum_funded_context": self.limit, "funded_windows": funded_profiles(windows),
                              "logical_pool_pages_per_rank": capacity.pages, "page_tokens": _BLOCK,
                              "leader_only_sampling": leader_only_sampling}
        if ordered_unfiltered_sampling:
            self.capacity_plan["ordered_unfiltered_sampling"] = True
        self.decoder = PipelineD0Decoder(dispatch, eos=eos, request_context=self.limit)
        # App queues raw vocabulary IDs in lists, with one list header per
        # request. Every funding extent is an even multiple of the page size.
        input_bytes = _SLOTS * sys.getsizeof([]) + sum(windows) * (calcsize("P") + sys.getsizeof(0))
        # App installs its exact RequestLimit before the worker accepts anything.
        self.scheduler = Scheduler(self.decoder, max_streams=_SLOTS, admission_policy="fifo",
                                   max_waiting_input_bytes=input_bytes, output_queue_tokens=1,
                                   worker_prepare=device_binding)

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=False, stop_eos=True, *, progress=None):
        if draft is not False:
            raise ValueError("the private DeepSeek PP2 endpoint requires D0")
        return self.scheduler.submit(prompt, max_tokens, sampling, False, on_tokens,
                                     stop_eos=stop_eos, progress=progress)

    def close(self):
        self.scheduler.close()


def make_app(engine, model, startup_owner=None):
    from tensorfold.cuda.server import App

    class D0App(App):
        def _check_fields(self, body):
            problem = super()._check_fields(body)
            if problem is not None:
                return problem
            if "draft" in body and body["draft"] is not False:
                return "the private DeepSeek PP2 endpoint requires D0"
            if body.get("tools") or body.get("functions"):
                return "the private DeepSeek PP2 endpoint accepts text prompts without tools"
            return None

    return D0App(engine, model, _MODEL_NAME, max_tokens=_REPLY, context_window=engine.limit,
                 max_pending_requests=_SLOTS, max_http_connections=_CONNECTIONS, startup_owner=startup_owner)


def require_followers(dispatch):
    if dispatch._pipes.piped() != frozenset(range(1, Engine.tp * Engine.pp)):
        raise RuntimeError("DeepSeek PP2 HTTP cannot publish a listener without all seven local followers")


def startup_summary(out, context, windows):
    records = [json.loads((out / f"startup-rank-{rank}.json").read_bytes()) for rank in range(8)]
    pages = pool_pages(windows)
    devices = [planned_state(context, windows, stage) for stage in (0, 1)]
    if any(record["rank"] != rank or record["stage"] != rank // 4
           or record["state"] != devices[rank // 4] or record["pages"] != pages
           for rank, record in enumerate(records)):
        raise RuntimeError("DeepSeek PP2 physical startup allocations differed from the funded plan")
    summary = []
    for stage, state in enumerate(devices):
        stage_records = records[stage * 4:(stage + 1) * 4]
        summary.append({"stage": stage, "ranks": [r["rank"] for r in stage_records],
                        "pages_per_rank": pages, "packed_pool_bytes_per_rank": state["packed_pool_bytes"],
                        "minimum_free_bytes": min(r["cuda_after_target"]["free_bytes"] for r in stage_records)})
    return summary


def serve_rank(args, target, service, engine):
    from tensorfold.cli import _close_serving
    from tensorfold.cuda.server import Server, make_handler, serve

    primary = None
    owned = {"engine": engine}
    service["owners"] = owned
    try:
        require_followers(engine.decoder.dispatch)
        startup = startup_summary(args.out, args.context, funding(args.context, args.fund_one_native_window))
        app = make_app(engine, args.model, lambda partial_app: owned.update(app=partial_app))
        engine.scheduler.start()
        server = Server((_HOST, args.http_port), make_handler(app), max_connections=_CONNECTIONS)
        owned["server"] = server
        batch.publish(args.out / "ready.json", {"host": _HOST, "port": args.http_port, "pid": os.getpid(),
                                                 "target_context": target.context, "funded_context": app.max_model_len,
                                                 "model_config_sha256": actor.digest(args.model / "config.json"),
                                                 "slots": _SLOTS, "pages_per_rank": target.pool.pages,
                                                 "pending_requests": app.max_pending_requests,
                                                 "topology": engine.capacity_plan["topology"],
                                                 "funded_windows": engine.capacity_plan["funded_windows"],
                                                 "startup_by_stage": startup,
                                                 "leader_only_sampling": args.leader_only_sampling,
                                                 **({"ordered_unfiltered_sampling": True}
                                                    if args.ordered_unfiltered_sampling else {}),
                                                 "lifetime_s": args.lifetime_s})
        serve(app, _HOST, args.http_port, server=server)
    except BaseException as error:
        primary = error
        raise
    finally:
        _close_serving(owned, primary)
    if not engine.decoder.stopped or engine.decoder.live() or not server.handlers_drained:
        raise RuntimeError("DeepSeek PP2 HTTP did not drain the handler and scheduler scopes before STOP")
    service["stopped"] = True


def can_abort(service):
    owned = service.get("owners", {})
    server, engine = owned.get("server"), owned.get("engine")
    return ((server is None or server.handlers_drained)
            and (engine is None or engine.scheduler._worker_done.is_set()))


def cuda_memory(torch, device):
    free, total = torch.cuda.mem_get_info(device)
    return {"free_bytes": free, "total_bytes": total, "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device), "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def worker(rank, args, fence, namespace):
    import torch
    from tensorfold.checkpoint_metadata import read_config
    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.comm import open_comm
    from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineDispatch
    from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage
    from tensorfold.token_metadata import resolve_eos

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    local = world = primary = None
    owners, service = {}, {}
    try:
        with torch.inference_mode():
            world = open_comm(rank, 8, _HOST, args.port, backend="nccl", timeout_s=240)
            stage = LocalPipelineStage(rank // 4)
            local = open_comm(rank % 4, 4, _HOST, args.port + 1 + stage.index, backend="nccl", timeout_s=240)
            capacities = funding(args.context, args.fund_one_native_window)
            torch.cuda.reset_peak_memory_stats(world.device)
            before_target = cuda_memory(torch, world.device)
            target, report = actor.build_target(rank, args.model, args.etp, world, stage, local, owners,
                                                "pp2-d0-http", capacities=capacities, context=args.context)
            report["state"] = batch.state_receipt(target)
            report["model_config_sha256"] = actor.digest(args.model / "config.json")
            report["startup"] = {"rank": rank, "stage": stage.index, "state": report["state"], "pages": target.pool.pages,
                                 "cuda_before_target": before_target, "cuda_after_target": cuda_memory(torch, world.device)}
            batch.publish(args.out / f"startup-rank-{rank}.json", report["startup"])
            for slot in range(_SLOTS):
                target.pool.detach(slot)
            dispatch = PipelineDispatch(world, target, namespace, vocabulary=actor.VOCAB, timeout_s=240,
                                        leader_only_sampling=args.leader_only_sampling,
                                        ordered_unfiltered_sampling=args.ordered_unfiltered_sampling)
            owners["dispatch"] = dispatch
            fence.wait()  # A listener cannot publish readiness while another rank is loading the model.
            if rank == 0:
                config = read_config(args.model)
                eos = resolve_eos(args.model, config.get("eos_token_id"), vocab_size=actor.VOCAB)
                engine = Engine(dispatch, eos, args.etp, partial(torch.cuda.set_device, target.device),
                                one_native_window=args.fund_one_native_window,
                                leader_only_sampling=args.leader_only_sampling,
                                ordered_unfiltered_sampling=args.ordered_unfiltered_sampling)
                serve_rank(args, target, service, engine)
            else:
                dispatch.follow(wait_idle=True)
            if target.pool.owned or len(target.pool.free) != target.pool.pages:
                raise RuntimeError("DeepSeek PP2 HTTP STOP left owned pages")
            dispatch.close()
            del owners["dispatch"]
            actor.retire_target(target, report)
            del target
            if stage.owns_input:
                owners["engram"].close()
                del owners["engram"]
            fence.wait()
    except BaseException as error:
        primary = error
    if primary is not None and not can_abort(service):
        # The outer worker watchdog retires this process. A possibly live HTTP
        # handler or scheduler thread still borrows the device and target.
        raise primary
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
    actor.write(args.out / f"rank-{rank}.json", {"rank": rank, "pid": os.getpid(), **report,
                                                "http_stopped": service.get("stopped") if rank == 0 else None})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--context", type=int, choices=(actor.CONTEXT, actor.FULL_CONTEXT), default=actor.FULL_CONTEXT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int, help="base port for the three native rendezvous listeners")
    parser.add_argument("--http-port", type=int, help="separate loopback HTTP port")
    parser.add_argument("--lifetime-s", type=int, default=actor._ARM_TIMEOUT_S,
                        help="bound startup, service and retirement together (default 900, up to 3600)")
    parser.add_argument("--fund-one-native-window", action="store_true",
                        help="fund one 1,048,576-token request plus 31 short requests")
    parser.add_argument("--leader-only-sampling", action="store_true",
                        help="use NCCL root gather for fixed-policy sampled rows")
    parser.add_argument("--ordered-unfiltered-sampling", action="store_true",
                        help="skip unused cutoff work while preserving the fixed-policy sampler order")
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    if not 0 < args.lifetime_s <= _MAX_LIFETIME_S:
        parser.error("native HTTP lifetime must be in 1–3600 seconds")
    try:
        windows = funding(args.context, args.fund_one_native_window)
    except ValueError as error:
        parser.error(str(error))
    args.mode, args.concurrency, args.repeat = "sampled", _SLOTS, 0
    lanes, identities = batch.frozen_cell(args)
    binding = batch.model_context_receipt(args.model, args.context, identities["tokenizer_sha256"])
    expected = [planned_state(args.context, windows, stage) for stage in (0, 1)]
    manifest = {**identities, **binding, "target_context": args.context, "funded_context": max(windows),
                "funded_windows": funded_profiles(windows), "slots": _SLOTS, "reply_default": _REPLY,
                "pages_per_rank": pool_pages(windows), "planned_rank_state_by_stage": expected,
                "pending_requests": _SLOTS, "max_http_connections": _CONNECTIONS, "target_etp": args.etp,
                "host": _HOST, "prompt_tokens": actor.PROMPT_ROWS, "lifetime_s": args.lifetime_s,
                "topology": Engine.topology(args.etp), "leader_only_sampling": args.leader_only_sampling,
                **({"ordered_unfiltered_sampling": True} if args.ordered_unfiltered_sampling else {}),
                "lanes": [{"key": lane.key, "prompt_sha256": batch.token_digest(lane.ids)} for lane in lanes]}
    if args.describe:
        print(json.dumps(manifest, sort_keys=True))
        return
    if (None in (args.out, args.port, args.http_port) or not 1024 <= args.port <= 65533
            or not 1024 <= args.http_port <= 65535 or args.http_port in range(args.port, args.port + 3)):
        parser.error("native HTTP needs a fresh output directory, three rendezvous ports and a separate loopback port")
    if (os.environ.get("TRITON_INTERPRET", "0") != "0" or not args.out.is_absolute()
            or args.out.parent.resolve(strict=True) != args.out.parent or os.path.lexists(args.out)
            or any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (args.model, args.model / "config.json"))):
        parser.error("native HTTP requires CUDA, fresh output and immutable checkpoint mounts")
    import torch

    hardware = actor.hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(hardware[0])
    (args.out / "topology.txt").write_text(hardware[1])
    actor.write(args.out / "plan.json", manifest)
    fence = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=300)
    workers = torch.multiprocessing.spawn(worker, args=(args, fence, token_bytes(16)), nprocs=8, join=False)
    actor.join_workers(workers, args.lifetime_s)
    if actor.hardware() != hardware:
        raise RuntimeError("GPU roster, topology or power cap changed during PP2 HTTP")
    records = [json.loads((args.out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    startup = startup_summary(args.out, args.context, windows)
    if ([r["rank"] for r in records] != list(range(8)) or len({r["pid"] for r in records}) != 8
            or len({r["checkpoint"] for r in records}) != 1 or records[0]["http_stopped"] is not True
            or any(r["pages_retired"] is not True or r["pages"] != manifest["pages_per_rank"]
                   or r["state"] != expected[rank // 4] or r["owned_layers"] != list(range(rank // 4 * 20, rank // 4 * 20 + 20))
                   or r["model_config_sha256"] != manifest["model_config_sha256"]
                   or r["local_experts"] != 384 * args.etp // 4 for rank, r in enumerate(records))):
        raise RuntimeError("PP2 HTTP did not retire one complete eight-rank service")
    batch.publish(args.out / "verdict.json", {"input_plan": manifest, "all_ranks_retired": True,
                                              "startup_by_stage": startup,
                                              "witness_sha256": actor.digest(Path(__file__)),
                                              "actor_sha256": actor.digest(Path(actor.__file__))})


if __name__ == "__main__":
    main()
