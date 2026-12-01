"""Private loopback HTTP witness for eight-rank DeepSeek D0 FIFO serving."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
from secrets import token_bytes
from struct import calcsize, unpack
import sys
from threading import Barrier
from time import monotonic

import local_pipeline_actual as actor
import local_pipeline_batch as batch

_HOST = "127.0.0.1"
_MAX_SLOTS, _REPLY, _BLOCK = 32, 512, 64
_MODEL_NAME = "deepseek-v4.1-flash"
_MAX_LIFETIME_S = 3600


def funding(context, slots=_MAX_SLOTS, full_windows=0):
    if (type(slots) is not int or not 1 <= slots <= _MAX_SLOTS
            or type(full_windows) is not int or not 0 <= full_windows <= slots):
        raise ValueError("native HTTP funding requires 1–32 slots and at most one full window per slot")
    if full_windows and context != actor.FULL_CONTEXT:
        raise ValueError("full-window funding requires --context 1048576")
    short = actor.PROMPT_ROWS + _REPLY
    return (actor.FULL_CONTEXT,) * full_windows + (short,) * (slots - full_windows)


def pool_pages(windows):
    return sum(-(-window // _BLOCK) for window in windows)


def funded_window(capacity, windows):
    limit = max(windows)
    if (capacity.slots != len(windows) or capacity.max_tokens != actor.PROMPT_ROWS or capacity.context < limit
            or capacity.pages < pool_pages(windows)):
        raise ValueError("the DeepSeek PP2 HTTP witness requires all planned live-slot page grants")
    return limit


def funded_profiles(windows):
    return [{"context_tokens": window, "requests": windows.count(window)} for window in dict.fromkeys(windows)]


def planned_state(context, windows, stage):
    return batch.planned_state(context, len(windows), _REPLY, stage, pages=pool_pages(windows))


class OutputCreditTrace:
    """Scheduler-worker counters. Read only after the worker and handlers drain."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.plans = Counter()
        self.decode_steps = Counter()
        self.no_runnable_plans = 0
        self.last_plan = (0, 0, 0)

    def observe_plan(self, streams, runnable):
        live = granted = blocked = 0
        for stream in streams:
            if stream.done or stream.admission_status.phase != "active":
                continue
            live += 1
            granted += bool(stream.production_budget)
            blocked += stream.blocked_input == "output"
        self.last_plan = (live, granted, blocked)
        if live:
            self.plans[self.last_plan] += 1
            self.no_runnable_plans += not runnable

    def observe_decode(self, width):
        live, granted, blocked = self.last_plan
        if width != granted or width > live:
            raise RuntimeError("PP2 output credit and acknowledged decode batch differ")
        self.decode_steps[live, width, blocked] += 1

    def receipt(self):
        def rows(counter):
            return [{"live_decode": live, "granted_decode": granted, "output_blocked_decode": blocked,
                     "count": count} for (live, granted, blocked), count in sorted(counter.items())]

        return {"output_capacity_tokens": self.capacity, "credit_plans": rows(self.plans),
                "no_runnable_plans": self.no_runnable_plans, "acknowledged_decode_steps": rows(self.decode_steps),
                "acknowledged_decode_tokens": sum(width * count for (_, width, _), count in self.decode_steps.items())}


def output_credit_observers(decoder, scheduler, trace):
    from tensorfold.cleanup import finish, raise_failures

    class CreditDecoder(decoder):
        def _command(self, run, *args):
            # A one-token final prefill also calls step. Only an already
            # emitting lane represents a continuation.
            decode = run == self.dispatch.step and bool(self._active[args[0][0].handle.slot].out)
            result = super()._command(run, *args)
            if decode:
                try:
                    trace.observe_decode(len(args[0]))
                except BaseException as error:
                    # Every peer may already have committed this frame.
                    self._failure = error
                    raise
            return result

    class CreditScheduler(scheduler):
        def _production_plan(self, media):
            leases, runnable = super()._production_plan(media)
            try:
                trace.observe_plan(self.decoder.streams.values(), runnable)
            except BaseException as error:
                self.decoder._failure = error
                # The caller has not received these leases.
                try:
                    finish(tuple(lease.close for lease in leases))
                except BaseException as cleanup:
                    raise_failures(error, (cleanup,))
                raise
            return leases, runnable

    return CreditDecoder, CreditScheduler


class Engine:
    concurrent = True
    tp, pp, depth = 4, 2, 0

    @classmethod
    def topology(cls, etp):
        return {"tensor_parallel_size": cls.tp, "pipeline_parallel_size": cls.pp,
                "expert_tensor_parallel_size": etp, "world_size": cls.tp * cls.pp}

    def __init__(self, dispatch, eos, etp, device_binding, *, slots=_MAX_SLOTS, full_windows=0,
                 leader_only_sampling=False, ordered_unfiltered_sampling=False, unsorted_unfiltered_sampling=False,
                 ordered_uint64_sort=False, output_credit_diagnostic=None):
        from tensorfold.cuda.scheduler import Scheduler
        from tensorfold.families.deepseek_v4 import ROTOR_KV_DTYPE
        from tensorfold.families.deepseek_v4.cuda.pipeline_scheduler import PipelineD0Decoder

        capacity = dispatch.capacity
        windows = funding(capacity.context, slots, full_windows)
        self.eos = eos
        self.limit = funded_window(capacity, windows)
        self.model_kv_dtype = ROTOR_KV_DTYPE
        self.expert_tensor_parallel_size = etp
        self.capacity_plan = {"target_context": capacity.context,
                              "topology": self.topology(etp),
                              "session_capacity": {"resident_capacity": slots, "context_tokens": min(windows)},
                              "maximum_funded_context": self.limit, "funded_windows": funded_profiles(windows),
                              "logical_pool_pages_per_rank": capacity.pages, "page_tokens": _BLOCK,
                              "leader_only_sampling": leader_only_sampling}
        if ordered_unfiltered_sampling:
            self.capacity_plan["ordered_unfiltered_sampling"] = True
        if unsorted_unfiltered_sampling:
            self.capacity_plan["unsorted_unfiltered_sampling"] = True
        if ordered_uint64_sort:
            self.capacity_plan["ordered_uint64_sort"] = True
        self.output_credit_trace = None
        if output_credit_diagnostic is not None:
            if type(output_credit_diagnostic) is not int or output_credit_diagnostic not in (1, 2):
                raise ValueError("PP2 output credit diagnostic requires one or two tokens")
            self.output_credit_trace = OutputCreditTrace(output_credit_diagnostic)
            self.capacity_plan["output_credit_diagnostic"] = output_credit_diagnostic
            PipelineD0Decoder, Scheduler = output_credit_observers(PipelineD0Decoder, Scheduler,
                                                                   self.output_credit_trace)
        self.decoder = PipelineD0Decoder(dispatch, eos=eos, request_context=self.limit)
        # App queues raw vocabulary IDs in lists, with one list header per
        # request. Every funding extent is an even multiple of the page size.
        input_bytes = slots * sys.getsizeof([]) + sum(windows) * (calcsize("P") + sys.getsizeof(0))
        # App installs its exact RequestLimit before the worker accepts anything.
        self.scheduler = Scheduler(self.decoder, max_streams=slots, admission_policy="fifo",
                                   max_waiting_input_bytes=input_bytes, output_queue_tokens=output_credit_diagnostic or 1,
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

    slots = engine.decoder.capacity.slots
    # Leave a connection for stats while every live request slot is occupied.
    return D0App(engine, model, _MODEL_NAME, max_tokens=_REPLY, context_window=engine.limit,
                 max_pending_requests=slots, max_http_connections=slots + 1, startup_owner=startup_owner)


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


def publish_output_credit(args, service, engine):
    if engine.output_credit_trace is not None:
        receipt = args.out / "output-credit.json"
        batch.publish(receipt, engine.output_credit_trace.receipt())
        service["output_credit_sha256"] = actor.digest(receipt)


def serve_rank(args, target, service, engine, windows):
    from tensorfold.cli import _close_serving
    from tensorfold.cuda.server import Server, make_handler, serve

    primary = None
    owned = {"engine": engine}
    service["owners"] = owned
    try:
        require_followers(engine.decoder.dispatch)
        startup = startup_summary(args.out, args.context, windows)
        app = make_app(engine, args.model, lambda partial_app: owned.update(app=partial_app))
        engine.scheduler.start()
        handler = make_handler(app)
        backpressure = None
        if args.http_backpressure is not None:
            from local_pipeline_http_backpressure import Backpressure

            backpressure = Backpressure(args.http_backpressure, args.out, app, engine.scheduler)
            Server, handler = backpressure.listener(Server, handler)
        server = Server((_HOST, args.http_port), handler, max_connections=app.max_http_connections)
        owned["server"] = server
        batch.publish(args.out / "ready.json", {"host": _HOST, "port": args.http_port, "pid": os.getpid(),
                                                 "target_context": target.context, "funded_context": app.max_model_len,
                                                 "model_config_sha256": actor.digest(args.model / "config.json"),
                                                 "slots": len(windows), "pages_per_rank": target.pool.pages,
                                                 "pending_requests": app.max_pending_requests,
                                                 "topology": engine.capacity_plan["topology"],
                                                 "funded_windows": engine.capacity_plan["funded_windows"],
                                                 "startup_by_stage": startup,
                                                 "leader_only_sampling": args.leader_only_sampling,
                                                 **({"ordered_unfiltered_sampling": True}
                                                    if args.ordered_unfiltered_sampling else {}),
                                                 **({"unsorted_unfiltered_sampling": True}
                                                    if args.unsorted_unfiltered_sampling else {}),
                                                 **({"ordered_uint64_sort": True} if args.ordered_uint64_sort else {}),
                                                 **({"output_credit_diagnostic": args.output_credit_diagnostic}
                                                    if args.output_credit_diagnostic is not None else {}),
                                                 **({"decode_stage_profile": args.decode_stage_profile}
                                                    if args.decode_stage_profile is not None else {}),
                                                 **({"http_backpressure": args.http_backpressure}
                                                    if args.http_backpressure is not None else {}),
                                                 "lifetime_s": args.lifetime_s})
        serve(app, _HOST, args.http_port, server=server)
    except BaseException as error:
        primary = error
        raise
    finally:
        _close_serving(owned, primary)
    if not engine.decoder.stopped or engine.decoder.live() or not server.handlers_drained:
        raise RuntimeError("DeepSeek PP2 HTTP did not drain the handler and scheduler scopes before STOP")
    if backpressure is not None:
        backpressure.finish()
        service["socket_backpressure_sha256"] = actor.digest(args.out / "socket-backpressure.json")
    publish_output_credit(args, service, engine)
    service["stopped"] = True


def run_teacher_rank(args, service, engine, windows):
    """Drive the serving scheduler and its output mailboxes without an HTTP listener."""
    from local_pipeline_fifo_teacher import teacher_seed
    from tensorfold.cli import _close_serving
    from tensorfold.engine.exact_sampling import Sampling

    def submit(document, gate):
        sampling = None
        if args.teacher_mode == "sampled":
            sampling = Sampling(seed=teacher_seed(document.id), temperature=1.0, top_k=0, top_p=1.0, min_p=0.0)
        delivered = []
        gate.wait()
        stats = engine.generate(list(document.prompt), len(document.continuation), sampling, delivered.extend,
                                stop_eos=False)
        if tuple(delivered) != document.continuation:
            raise ValueError("the native PP2 teacher mailbox did not deliver the frozen continuation")
        return {"document": document.id, "seed": sampling.seed if sampling is not None else None,
                "generated_ids": delivered, "stats": stats}

    owned = {"engine": engine}
    service["owners"] = owned
    requests = []
    with ThreadPoolExecutor(max_workers=args.teacher_width) as pool:
        primary = None
        try:
            require_followers(engine.decoder.dispatch)
            startup_summary(args.out, args.context, windows)
            # App binds the same finite principal/request claim as the serving mode.
            make_app(engine, args.model, lambda partial_app: owned.update(app=partial_app))
            engine.scheduler.start()
            for start in range(0, len(args.teacher_documents), args.teacher_width):
                documents = args.teacher_documents[start:start + args.teacher_width]
                gate = Barrier(len(documents), timeout=30)
                futures = [pool.submit(submit, document, gate) for document in documents]
                requests.extend(future.result() for future in futures)
        except BaseException as error:
            primary = error
            raise
        finally:
            _close_serving(owned, primary)
    if not engine.decoder.stopped or engine.decoder.live() or engine.scheduler.pending_requests != 0:
        raise RuntimeError("PP2 teacher mode did not retire its FIFO scheduler and page grants")
    publish_output_credit(args, service, engine)
    service["teacher_stopped"] = True
    return requests


def check_teacher_records(args, records, *, output_credit_receipt=None):
    """Join voted rows, acknowledged raw feedback and mailbox delivery before exporting NLL inputs."""
    from local_pipeline_fifo_teacher import TOP, VOCABULARY, corpus_spec, teacher_seed

    documents = {doc.id: doc for doc in args.teacher_documents}
    receipts = [record["fifo_teacher"] for record in records]
    short64 = getattr(args, "teacher_short64", False)
    exact_8k = getattr(args, "teacher_8k_spec", None)
    spec = corpus_spec(short64) if exact_8k is None else exact_8k
    identities = {"schema": 1, "mode": args.teacher_mode, "tokens_sha256": spec.tokens_sha256,
                  "phase_counts": list(spec.phase_counts), "documents": list(documents),
                  "selector": {"leader_only": False, "ordered_unfiltered": args.ordered_unfiltered_sampling,
                               "unsorted_unfiltered": args.unsorted_unfiltered_sampling}}
    teacher_credit = getattr(args, "teacher_output_credit", None)
    if short64 and (type(teacher_credit) is not int or teacher_credit not in (1, 2)
                    or args.teacher_mode != "sampled" or args.teacher_width != 8
                    or not args.ordered_unfiltered_sampling or args.unsorted_unfiltered_sampling
                    or getattr(args, "teacher_selector_parity", False)
                    or len(documents) != spec.document_count):
        raise ValueError("PP2 FIFO short64 receipt requires the sealed sampled C8 ordered output-credit scope")
    if exact_8k is not None and (short64 or type(teacher_credit) is not int or teacher_credit not in (1, 2)
                                or not args.ordered_unfiltered_sampling or args.unsorted_unfiltered_sampling
                                or getattr(args, "teacher_selector_parity", False)
                                or len(documents) != spec.document_count or len(documents) % args.teacher_width):
        raise ValueError("PP2 FIFO exact-8K receipt requires full ordered output-credit cohorts")
    if teacher_credit is not None:
        identities["output_credit_tokens"] = teacher_credit
    common = ("step_sequence", "command_sha256", "frame_sha256", "width", "input_rows", "forced")
    for rank, receipt in enumerate(receipts):
        if (receipt["rank"] != rank or any(receipt[key] != value for key, value in identities.items())
                or len(receipt["frames"]) > spec.frame_limit
                or ("teacher_delivery" in records[rank]) != (rank == 0)):
            raise ValueError("PP2 FIFO teacher role or frozen corpus identity changed")

    scores = {doc: {"id": doc, "kind": spec.kind, "prefill": [], "decode": []} for doc, spec in documents.items()}
    offsets = dict.fromkeys(documents, 0)
    handles = {}
    widths = Counter()

    def check_score(row, position, token, origin):
        ids, values = zip(*row["top"], strict=True)
        if ((row["position"], row["id"], row.get("origin")) != (position, token, origin)
                or not isfinite(row["logprob"]) or row["logprob"] > 0 or len(ids) != TOP or len(set(ids)) != TOP
                or any(type(i) is not int or not 0 <= i < VOCABULARY for i in ids)
                or any(not isfinite(value) or value > 0 for value in values)):
            raise ValueError("PP2 FIFO teacher score differs from its exact corpus row")

    for sequence, cohort in enumerate(zip(*(receipt["frames"] for receipt in receipts), strict=True)):
        leader, owner = cohort[0], cohort[4]
        width, input_rows = leader["width"], leader["input_rows"]
        if (leader["step_sequence"] != sequence or not 1 <= width <= args.teacher_width
                or any(row[key] != leader[key] for row in cohort for key in common)
                or any(not re.fullmatch("[0-9a-f]{64}", leader[key]) for key in common[1:3])
                or leader["command_acknowledged"] is not True
                or any(("feedback" in row) != (rank == 0) or ("scores" in row) != (rank == 4)
                       or ("prompt_scores" in row) != (rank == 4) for rank, row in enumerate(cohort))
                or not len(leader["forced"]) == len(leader["feedback"]) == len(owner["scores"]) == width):
            raise ValueError("PP2 FIFO teacher requires eight matching voted frames and one ACK and score owner")
        seen_prompt = False
        for index, (forced, feedback, evidence) in enumerate(zip(leader["forced"], leader["feedback"],
                                                                 owner["scores"], strict=True)):
            name = forced["doc"]
            doc, offset = documents[name], offsets[name]
            token = doc.continuation[offset]
            seed = teacher_seed(doc.id) if args.teacher_mode == "sampled" else None
            first = offset == 0
            handle = forced["slot"], forced["generation"]
            if (not 0 <= handle[0] < args.slots or not 1 <= handle[1]
                    or (first and handle in handles.values()) or (not first and handles.get(name) != handle)
                    or (forced["index"], forced["position"], forced["id"], forced["source"])
                    != (index, len(doc.prompt) + offset, token, len(doc.prompt) - 1 if first else index)
                    or forced["seed"] != seed
                    or (feedback["index"], feedback["id"], feedback["raw_fp32"])
                    != (index, token, evidence["forced_raw_fp32"]) or evidence["row_index"] != index
                    or not 0 <= evidence["selector_token"] < VOCABULARY
                    or any(not re.fullmatch("[0-9a-f]{8}", evidence[key])
                           or not isfinite(unpack("<f", bytes.fromhex(evidence[key]))[0])
                           for key in ("selector_raw_fp32", "forced_raw_fp32"))):
                raise ValueError("PP2 FIFO teacher forced row lost exact causal or raw feedback ownership")
            score = evidence["score"]
            check_score(score, forced["position"], token, "prompt-end" if first else [0, 1])
            if first:
                if width != 1 or input_rows != len(doc.prompt) or len(owner["prompt_scores"]) != len(doc.prompt) - 1:
                    raise ValueError("PP2 FIFO teacher requires the original prompt shape and separate terminal row")
                handles[name] = handle
                for position, (prior, token) in enumerate(zip(owner["prompt_scores"], doc.prompt[1:], strict=True), 1):
                    check_score(prior, position, token, None)
                scores[name]["prefill"] = [*owner["prompt_scores"], score]
                seen_prompt = True
            else:
                scores[name]["decode"].append(score)
            offsets[name] += 1
        if not seen_prompt:
            if owner["prompt_scores"] or input_rows != width:
                raise ValueError("PP2 FIFO teacher decode frames must carry one committed input per lane")
            widths[width] += 1

    delivery = records[0]["teacher_delivery"]
    if (tuple(row["document"] for row in delivery) != tuple(documents)
            or tuple(sum(len(doc[phase]) for doc in scores.values()) for phase in ("prefill", "decode"))
               != spec.phase_counts):
        raise ValueError("PP2 FIFO teacher did not deliver and score every frozen target")
    for row, doc in zip(delivery, documents.values(), strict=True):
        count = len(doc.continuation)
        seed = teacher_seed(doc.id) if args.teacher_mode == "sampled" else None
        stats = row["stats"]
        mailbox = stats["output_ownership"]
        if (offsets[doc.id] != count or tuple(row["generated_ids"]) != doc.continuation or row["seed"] != seed
                or stats["drafts"] is not False or any(stats[key] for key in ("cached", "drafted", "accepted"))
                or (stats["committed_output_tokens"], stats["rounds"]) != (count, count - 1)
                or any(mailbox[key] != count for key in ("maximum_token_ids", "published_token_ids",
                                                         "consumer_dequeued_token_ids"))
                or mailbox["production_capacity_tokens"] != min(count, teacher_credit or 1)
                or any(mailbox[key] for key in ("queued_token_ids", "queued_chunks", "callback_inflight_tokens",
                                                 "progress_cells", "reserved_production_tokens", "terminal_cells"))):
            label = "one-token" if teacher_credit is None else "configured"
            raise ValueError(f"PP2 FIFO teacher did not retire the exact {label} mailbox delivery")
    _check_teacher_widths(args, widths, output_credit_receipt)
    return list(scores.values()), dict(sorted(widths.items()))


def _check_teacher_widths(args, widths, output_credit_receipt):
    if widths and (args.teacher_width == 1 or max(widths) > 1):
        return
    if (not widths or output_credit_receipt is None or getattr(args, "teacher_8k_spec", None) is None
            or getattr(args, "teacher_short64", False) or args.teacher_width != 2 or args.teacher_mode != "sampled"
            or getattr(args, "teacher_output_credit", None) != 1):
        raise ValueError("the offered teacher workload did not exercise a concurrent native decode frame")
    # A one-credit C2 reference can keep both requests live while every
    # acknowledged forward admits only one because the other's mailbox is full.
    check_teacher_output_credit(output_credit_receipt, 1, widths, cohort_width=2)
    if not any((row["live_decode"], row["granted_decode"], row["output_blocked_decode"]) == (2, 1, 1)
               for row in output_credit_receipt["acknowledged_decode_steps"]):
        raise ValueError("the exact sampled C2 reference lacks live overlap in its acknowledged credit trace")


def check_teacher_selector_parity(args, records):
    """Reduce a same-row diagnostic after the ordinary rank and FIFO checks."""
    from local_pipeline_fifo_teacher import VOCABULARY

    all_ranks = [record["fifo_teacher"] for record in records]
    if len(all_ranks) != 8 or any(receipt.get("selector_parity") is not True for receipt in all_ranks):
        raise ValueError("the identical-row selector diagnostic was not bound on all ranks")
    primary = "sort_free" if args.unsorted_unfiltered_sampling else "ordered"
    by_width = {}
    first_difference = None
    for frame in all_ranks[4]["frames"]:
        tally = by_width.setdefault(frame["width"], {"checked": 0, "token_exact": 0, "token_and_score_exact": 0})
        for forced, score in zip(frame["forced"], frame["scores"], strict=True):
            pair = score["selector_parity"]
            ordered, sort_free = pair["ordered"], pair["sort_free"]
            if (pair["primary_replay_exact"] is not True or pair["exact"] is not (ordered == sort_free)
                    or not re.fullmatch("[0-9a-f]{64}", pair["shared_logits_sha256"])
                    or pair[primary] != {"token": score["selector_token"], "raw_fp32": score["selector_raw_fp32"]}
                    or any(set(choice) != {"token", "raw_fp32"} or type(choice["token"]) is not int
                           or not 0 <= choice["token"] < VOCABULARY or not re.fullmatch("[0-9a-f]{8}", choice["raw_fp32"])
                           or not isfinite(unpack("<f", bytes.fromhex(choice["raw_fp32"]))[0])
                           for choice in (ordered, sort_free))):
                raise ValueError("the identical-row selector receipt does not replay the actual primary selection")
            tally["checked"] += 1
            tally["token_exact"] += ordered["token"] == sort_free["token"]
            tally["token_and_score_exact"] += ordered == sort_free
            if first_difference is None and ordered != sort_free:
                first_difference = {"doc": forced["doc"], "position": forced["position"], "width": frame["width"],
                                    "shared_logits_sha256": pair["shared_logits_sha256"],
                                    "ordered": ordered, "sort_free": sort_free}
    checked = sum(tally["checked"] for tally in by_width.values())
    if checked != sum(len(doc.continuation) for doc in args.teacher_documents):
        raise ValueError("the identical-row selector diagnostic missed a scored continuation target")
    return {"primary": primary, "checked": checked,
            "token_exact": sum(tally["token_exact"] for tally in by_width.values()),
            "token_and_score_exact": sum(tally["token_and_score_exact"] for tally in by_width.values()),
            "by_frame_width": dict(sorted(by_width.items())), "first_difference": first_difference}


def check_teacher_output_credit(receipt, capacity, widths, *, cohort_width=8):
    """Bind acknowledged native credit geometry to the teacher's replayed decode frames."""
    histograms = []
    for field in ("credit_plans", "acknowledged_decode_steps"):
        counts = {}
        for row in receipt[field]:
            live, granted, blocked, count = (row[k] for k in
                                             ("live_decode", "granted_decode", "output_blocked_decode", "count"))
            shape = (live, granted, blocked)
            if (any(type(value) is not int for value in (*shape, count)) or not 1 <= live <= cohort_width
                    or not 0 <= granted <= live or not 0 <= blocked <= live - granted
                    or count <= 0 or shape in counts):
                raise ValueError("PP2 teacher credit receipt has invalid scheduler geometry")
            counts[shape] = count
        histograms.append(counts)
    plans, acknowledged = histograms
    observed = Counter()
    for (_, granted, _), count in acknowledged.items():
        observed[granted] += count
    rounds = sum(width * count for width, count in observed.items())
    no_runnable = receipt["no_runnable_plans"]
    if (type(capacity) is not int or capacity not in (1, 2) or type(receipt["output_capacity_tokens"]) is not int
            or receipt["output_capacity_tokens"] != capacity
            or acknowledged != {shape: count for shape, count in plans.items() if shape[1]}
            or observed != widths or type(receipt["acknowledged_decode_tokens"]) is not int
            or receipt["acknowledged_decode_tokens"] != rounds
            or type(no_runnable) is not int
            or not 0 <= no_runnable <= sum(count for (_, granted, _), count in plans.items() if not granted)):
        raise ValueError("PP2 teacher credit receipt does not match the acknowledged native FIFO decode frames")
    return {"output_credit_tokens": capacity, "acknowledged_decode_rows": rounds,
            "decode_frames_by_width": dict(sorted(observed.items())),
            "output_blocked_lane_observations": sum(blocked * count for (_, _, blocked), count in plans.items()),
            "no_runnable_plans": no_runnable}


def check_teacher_head_witness(arm, documents, records):
    """Bind two complete native vocabulary projections to each output rank's voted frames."""
    from local_pipeline_fifo_teacher import LONG_PROMPT

    if arm not in ("reference", "candidate") or len(documents) != 2 or len(records) != 8:
        raise ValueError("PP2 FIFO head witness requires two documents and eight retired ranks")
    output = []
    for rank, record in enumerate(records):
        teacher = record["fifo_teacher"]
        witness = teacher["head_witness"]
        rows = witness["prompts"]
        if record["rank"] != rank or witness["arm"] != arm or len(rows) != (2 if rank >= 4 else 0):
            raise ValueError("PP2 FIFO head witness provenance or stage ownership changed")
        if rank < 4:
            continue
        prompt_frames = [frame for frame in teacher["frames"] if frame["input_rows"] == LONG_PROMPT]
        if len(prompt_frames) != 2:
            raise ValueError("PP2 FIFO head witness missed a complete voted prompt")
        shard_rows = LONG_PROMPT // 4
        for document, frame, row in zip(documents, prompt_frames, rows, strict=True):
            if ((row["document"], row["sequence"]) != (document.id, frame["step_sequence"])
                    or frame["forced"][0]["doc"] != document.id
                    or row["shard"] != [(rank - 4) * shard_rows, shard_rows, 4, 5120]
                    or any(not re.fullmatch("[0-9a-f]{64}", row[key]) for key in (
                        "hidden_fp16_sha256", "terminal_fp32_sha256", "prefill_fp32_sha256"))):
                raise ValueError("PP2 FIFO head witness differs from the exact rank and prompt geometry")
        allocated, reserved = (record[key] for key in ("peak_allocated_bytes", "peak_reserved_bytes"))
        if type(allocated) is not int or type(reserved) is not int or not 0 < allocated <= reserved:
            raise ValueError("PP2 FIFO head witness lacks valid rank-local allocator high-water marks")
        output.append({"rank": rank, "prompts": rows, "peak_allocated_bytes": allocated,
                       "peak_reserved_bytes": reserved})
    return {"arm": arm, "output_ranks": output}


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
            capacities = funding(args.context, args.slots, args.full_windows)
            torch.cuda.reset_peak_memory_stats(world.device)
            before_target = cuda_memory(torch, world.device)
            target, report = actor.build_target(rank, args.model, args.etp, world, stage, local, owners,
                                                "pp2-d0-http", capacities=capacities, context=args.context,
                                                lattice_bank_mode=args.lattice_bank_mode)
            report["state"] = batch.state_receipt(target)
            report["model_config_sha256"] = actor.digest(args.model / "config.json")
            report["startup"] = {"rank": rank, "stage": stage.index, "state": report["state"], "pages": target.pool.pages,
                                 "cuda_before_target": before_target, "cuda_after_target": cuda_memory(torch, world.device)}
            if args.lattice_bank_mode is not None:
                report["startup"]["lattice_workspace"] = report["lattice_workspace"]
            batch.publish(args.out / f"startup-rank-{rank}.json", report["startup"])
            for slot in range(len(capacities)):
                target.pool.detach(slot)
            dispatch = PipelineDispatch(world, target, namespace, vocabulary=actor.VOCAB, timeout_s=240,
                                        leader_only_sampling=args.leader_only_sampling,
                                        ordered_unfiltered_sampling=args.ordered_unfiltered_sampling,
                                        unsorted_unfiltered_sampling=args.unsorted_unfiltered_sampling,
                                        ordered_uint64_sort=args.ordered_uint64_sort)
            owners["dispatch"] = dispatch
            fence.wait()  # A listener cannot publish readiness while another rank is loading the model.
            teacher = profiler = None
            if args.teacher_corpus is not None:
                from local_pipeline_fifo_teacher import FifoTeacher

                teacher = FifoTeacher(dispatch, args.teacher_documents, mode=args.teacher_mode,
                                      selector_parity=args.teacher_selector_parity, short64=args.teacher_short64,
                                      exact_8k=args.teacher_8k_spec, head_witness=args.teacher_8k_head_witness)
            if args.decode_stage_profile is not None:
                from local_pipeline_http_profile import HttpStageProfile

                profiler = HttpStageProfile(rank, target, dispatch, world, max_width=args.decode_stage_profile,
                                            measured_prompts=args.profile_prompts,
                                            credit_capacity=args.output_credit_diagnostic)
            private = teacher if teacher is not None else profiler
            with private.install(safe_to_restore=partial(can_abort, service)) if private is not None else nullcontext():
                if rank == 0:
                    config = read_config(args.model)
                    eos = resolve_eos(args.model, config.get("eos_token_id"), vocab_size=actor.VOCAB)
                    engine = Engine(dispatch, eos, args.etp, partial(torch.cuda.set_device, target.device),
                                    slots=args.slots, full_windows=args.full_windows,
                                    leader_only_sampling=args.leader_only_sampling,
                                    ordered_unfiltered_sampling=args.ordered_unfiltered_sampling,
                                    unsorted_unfiltered_sampling=args.unsorted_unfiltered_sampling,
                                    ordered_uint64_sort=args.ordered_uint64_sort,
                                    output_credit_diagnostic=args.output_credit_diagnostic)
                    if teacher is None:
                        if profiler is not None:
                            profiler.bind_scheduler(engine.scheduler, engine.output_credit_trace)
                        serve_rank(args, target, service, engine, capacities)
                        if args.http_backpressure is not None:
                            report["socket_backpressure_sha256"] = service["socket_backpressure_sha256"]
                    else:
                        report["teacher_delivery"] = run_teacher_rank(args, service, engine, capacities)
                    if args.output_credit_diagnostic is not None:
                        report["output_credit_sha256"] = service["output_credit_sha256"]
                else:
                    dispatch.follow(wait_idle=True)
            if teacher is not None:
                report["fifo_teacher"] = teacher.receipt()
                if args.teacher_output_credit is not None:
                    report["fifo_teacher"]["output_credit_tokens"] = args.teacher_output_credit
            if profiler is not None:
                report["decode_stage_profile"] = profiler.receipt()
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
    stopped = ("http_stopped", "stopped") if args.teacher_corpus is None else ("fifo_teacher_stopped", "teacher_stopped")
    actor.write(args.out / f"rank-{rank}.json", {"rank": rank, "pid": os.getpid(), **report,
                                                stopped[0]: service.get(stopped[1]) if rank == 0 else None})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--lattice-bank-mode", choices=("separate", "shared"),
                        help="private ETP2 comparison with fixed prefill tiling and per-rank workspace receipts")
    parser.add_argument("--context", type=int, choices=(actor.CONTEXT, actor.FULL_CONTEXT), default=actor.FULL_CONTEXT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int, help="base port for the three native rendezvous listeners")
    parser.add_argument("--http-port", type=int, help="separate loopback HTTP port")
    parser.add_argument("--lifetime-s", type=int, default=actor._ARM_TIMEOUT_S,
                        help="bound startup, service and retirement together (default 900, up to 3600)")
    parser.add_argument("--slots", type=int, default=_MAX_SLOTS, help="number of live request slots, from 1 to 32")
    funding_options = parser.add_mutually_exclusive_group()
    funding_options.add_argument("--full-windows", type=int, help="number of slots funded for 1,048,576 tokens")
    funding_options.add_argument("--fund-one-native-window", dest="full_windows", action="store_const", const=1,
                                 help="fund one 1,048,576-token request and short requests in the remaining slots")
    parser.set_defaults(full_windows=0)
    parser.add_argument("--leader-only-sampling", action="store_true",
                        help="use NCCL root gather for fixed-policy sampled rows")
    unfiltered_options = parser.add_mutually_exclusive_group()
    unfiltered_options.add_argument("--ordered-unfiltered-sampling", action="store_true",
                                    help="skip unused cutoff work while preserving the fixed-policy sampler order")
    unfiltered_options.add_argument("--unsorted-unfiltered-sampling", action="store_true",
                                    help="skip sorting for fixed-policy rows on the reviewed host runtime")
    parser.add_argument("--ordered-uint64-sort", action="store_true",
                        help="use unsigned integer sorting with the ordered sampler on the reviewed host runtime")
    parser.add_argument("--output-credit-diagnostic", type=int, choices=(1, 2),
                        help="trace decode widths and mailbox credit with the selected token capacity")
    parser.add_argument("--decode-stage-profile", type=int, choices=(2, 8, 16),
                        help="private bounded stage profile for an isolated sampled 8K cohort at the offered width")
    parser.add_argument("--teacher-corpus", type=Path, help="private frozen teacher token fixture for local FIFO scoring")
    parser.add_argument("--teacher-width", type=int, choices=(1, 2, 4, 8, 12, 16))
    parser.add_argument("--teacher-mode", choices=("greedy", "sampled"))
    parser.add_argument("--teacher-selector-parity", action="store_true",
                        help="compare both unfiltered selectors on identical sampled teacher FP32 logits")
    parser.add_argument("--teacher-output-credit", type=int, choices=(1, 2),
                        help="trace one or two output credits during ordered FIFO teacher scoring")
    parser.add_argument("--teacher-short64", action="store_true",
                        help="use the exact short64 DS41 corpus for sampled C8 ordered output-credit scoring")
    parser.add_argument("--teacher-8k-sha256", help="use the exact-8K corpus with this sealed fixture SHA-256")
    parser.add_argument("--teacher-8k-head-witness", choices=("reference", "candidate"),
                        help="fingerprint the native head for two exact-8K greedy C1 documents")
    parser.add_argument("--http-backpressure-port", type=int, help="private selected stalled loopback source port")
    parser.add_argument("--http-backpressure-sibling-port", type=int, help="private healthy loopback source port")
    parser.add_argument("--http-backpressure-case", choices=("drain", "reset"))
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    if args.ordered_uint64_sort and not args.ordered_unfiltered_sampling:
        parser.error("--ordered-uint64-sort requires --ordered-unfiltered-sampling")
    if args.lattice_bank_mode is not None and args.etp != 2:
        parser.error("the private lattice-bank comparison requires ETP2")
    if not 0 < args.lifetime_s <= _MAX_LIFETIME_S:
        parser.error("native HTTP lifetime must be in 1–3600 seconds")
    try:
        windows = funding(args.context, args.slots, args.full_windows)
    except ValueError as error:
        parser.error(str(error))
    args.http_backpressure = None
    if any(value is not None for value in (args.http_backpressure_port, args.http_backpressure_sibling_port,
                                           args.http_backpressure_case)):
        from local_pipeline_http_backpressure import settings

        try:
            args.http_backpressure = settings(args)
        except ValueError as error:
            parser.error(str(error))
    if args.decode_stage_profile is not None:
        if (args.decode_stage_profile > args.slots or args.teacher_corpus is not None or args.leader_only_sampling
                or args.ordered_unfiltered_sampling == args.unsorted_unfiltered_sampling):
            parser.error("the decode stage profile requires one sampler selector with all-gather")
        if args.decode_stage_profile == 2:
            if not args.ordered_unfiltered_sampling or args.http_backpressure is not None:
                parser.error("the C2 transition profile requires ordered sampling and ordinary delivery")
        elif args.output_credit_diagnostic not in (None, 1):
            parser.error("the C8 and C16 stage profiles require standard output credit")
        if args.output_credit_diagnostic is None:
            args.output_credit_diagnostic = 1
    args.teacher_8k_spec = None
    if args.teacher_corpus is not None:
        if (args.teacher_width is None or args.teacher_width > args.slots or args.teacher_mode is None
                or args.leader_only_sampling or args.output_credit_diagnostic is not None or args.http_port is not None
                or args.ordered_unfiltered_sampling == args.unsorted_unfiltered_sampling):
            parser.error("local FIFO teacher scoring requires width, mode, and one sampler selector with all-gather")
        if args.teacher_selector_parity and args.teacher_mode != "sampled":
            parser.error("the identical-row selector diagnostic requires sampled teacher mode")
        if args.teacher_short64 and args.teacher_output_credit is None:
            parser.error("short64 requires the sampled C8 ordered teacher output-credit diagnostic")
        if args.teacher_8k_sha256 is not None and (args.teacher_short64 or args.teacher_output_credit is None):
            parser.error("exact-8K requires its own corpus and ordered teacher output-credit diagnostic")
        if args.teacher_output_credit is not None:
            if not args.ordered_unfiltered_sampling or args.teacher_selector_parity:
                parser.error("teacher output credit requires ordered FIFO scoring without selector parity")
            if args.teacher_8k_sha256 is None and (args.teacher_mode != "sampled" or args.teacher_width != 8):
                parser.error("short teacher output credit requires sampled C8")
            args.output_credit_diagnostic = args.teacher_output_credit
        from local_pipeline_fifo_teacher import corpus_spec, frozen_8k_documents, frozen_documents

        if args.teacher_8k_sha256 is None:
            args.teacher_documents = frozen_documents(args.teacher_corpus, short64=args.teacher_short64)
            teacher_spec = corpus_spec(args.teacher_short64)
        else:
            teacher_spec, args.teacher_documents = frozen_8k_documents(args.teacher_corpus, args.teacher_8k_sha256)
            if len(args.teacher_documents) % args.teacher_width:
                parser.error("exact-8K scoring requires complete offered-concurrency cohorts")
            args.teacher_8k_spec = teacher_spec
    elif (args.teacher_width is not None or args.teacher_mode is not None or args.teacher_selector_parity
          or args.teacher_output_credit is not None or args.teacher_short64 or args.teacher_8k_sha256 is not None):
        parser.error("teacher options require a frozen teacher corpus")
    if args.teacher_8k_spec is not None:
        roots = {args.model, args.tokenizer}
        if any(not os.statvfs(root / "tokenizer.json").f_flag & os.ST_RDONLY for root in roots):
            parser.error("the sealed exact-8K corpus requires immutable serving tokenizers")
        configs = {root / "tokenizer_config.json" for root in roots}
        if any(not path.is_file() or not os.statvfs(path).f_flag & os.ST_RDONLY
               or path.stat().st_size > 1 << 20 or actor.digest(path) != teacher_spec.tokenizer_config_sha256
               for path in configs):
            parser.error("the sealed exact-8K corpus must use its exact immutable tokenizer configuration")
    if args.teacher_8k_head_witness is not None and (
            args.teacher_8k_spec is None or (args.teacher_width, args.teacher_mode, args.teacher_output_credit)
            != (1, "greedy", 1) or len(args.teacher_documents) != 2
            or {doc.kind for doc in args.teacher_documents} != {"code", "prose"}):
        parser.error("the head witness requires one code and one prose document at exact-8K greedy C1, credit one")
    # Authenticate the configured sampled cohort without issuing HTTP work.
    c2_profile = args.decode_stage_profile == 2
    args.mode, args.concurrency, args.repeat = "sampled", 2 if c2_profile else args.slots, 0
    lanes, identities = batch.frozen_cell(args)
    args.profile_prompts = tuple((batch.token_digest(lane.ids), lane.seed) for lane in lanes) if c2_profile else None
    if args.teacher_8k_spec is not None:
        fields = ("tokenizer_sha256", "template_sha256", "tokenizers")
        if any(getattr(teacher_spec, key) != identities[key] for key in fields):
            parser.error("the sealed exact-8K corpus must use the frozen serving tokenizer and renderer")
    binding = batch.model_context_receipt(args.model, args.context, identities["tokenizer_sha256"])
    expected = [planned_state(args.context, windows, stage) for stage in (0, 1)]
    manifest = {**identities, **binding, "target_context": args.context, "funded_context": max(windows),
                "funded_windows": funded_profiles(windows), "slots": args.slots, "reply_default": _REPLY,
                "pages_per_rank": pool_pages(windows), "planned_rank_state_by_stage": expected,
                "pending_requests": args.slots, "max_http_connections": args.slots + 1, "target_etp": args.etp,
                "host": _HOST, "prompt_tokens": actor.PROMPT_ROWS, "lifetime_s": args.lifetime_s,
                "topology": Engine.topology(args.etp), "leader_only_sampling": args.leader_only_sampling,
                **({"lattice_bank_mode": args.lattice_bank_mode} if args.lattice_bank_mode is not None else {}),
                **({"ordered_unfiltered_sampling": True} if args.ordered_unfiltered_sampling else {}),
                **({"unsorted_unfiltered_sampling": True} if args.unsorted_unfiltered_sampling else {}),
                **({"ordered_uint64_sort": True} if args.ordered_uint64_sort else {}),
                **({"output_credit_diagnostic": args.output_credit_diagnostic}
                   if args.output_credit_diagnostic is not None else {}),
                **({"decode_stage_profile": args.decode_stage_profile} if args.decode_stage_profile is not None else {}),
                **({"http_backpressure": args.http_backpressure} if args.http_backpressure is not None else {}),
                "lanes": [{"key": lane.key, "prompt_sha256": batch.token_digest(lane.ids),
                           **({"seed": lane.seed} if c2_profile else {})} for lane in lanes]}
    if args.teacher_corpus is not None:
        del manifest["max_http_connections"]
        manifest["fifo_teacher"] = {"scope": "local FIFO scheduler and mailbox; no HTTP or timing evidence",
                                    "corpus_sha256": teacher_spec.tokens_sha256, "mode": args.teacher_mode,
                                    "cohort_width": args.teacher_width, "documents": len(args.teacher_documents)}
        if args.teacher_selector_parity:
            manifest["fifo_teacher"]["selector_parity"] = True
        if args.teacher_output_credit is not None:
            manifest["fifo_teacher"]["output_credit_tokens"] = args.teacher_output_credit
        if args.teacher_8k_head_witness is not None:
            manifest["fifo_teacher"]["head_witness"] = args.teacher_8k_head_witness
    if args.describe:
        print(json.dumps(manifest, sort_keys=True))
        return
    if None in (args.out, args.port) or not 1024 <= args.port <= 65533:
        parser.error("native PP2 needs a fresh output directory and three rendezvous ports")
    if args.teacher_corpus is None and (args.http_port is None or not 1024 <= args.http_port <= 65535
                                         or args.http_port in range(args.port, args.port + 3)):
        parser.error("native HTTP needs a separate loopback port")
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
    started = monotonic()
    workers = torch.multiprocessing.spawn(worker, args=(args, fence, token_bytes(16)), nprocs=8, join=False)
    actor.join_workers(workers, args.lifetime_s)
    if actor.hardware() != hardware:
        raise RuntimeError("GPU roster, topology or power cap changed during PP2 HTTP")
    records = [json.loads((args.out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    startup = startup_summary(args.out, args.context, windows)
    drain = "http_stopped" if args.teacher_corpus is None else "fifo_teacher_stopped"
    if ([r["rank"] for r in records] != list(range(8)) or len({r["pid"] for r in records}) != 8
            or len({r["checkpoint"] for r in records}) != 1 or records[0][drain] is not True
            or any(r["pages_retired"] is not True or r["pages"] != manifest["pages_per_rank"]
                   or r["state"] != expected[rank // 4] or r["owned_layers"] != list(range(rank // 4 * 20, rank // 4 * 20 + 20))
                   or r["model_config_sha256"] != manifest["model_config_sha256"]
                   or r["local_experts"] != 384 * args.etp // 4 for rank, r in enumerate(records))):
        raise RuntimeError("PP2 HTTP did not retire one complete eight-rank service")
    verdict = {"input_plan": manifest, "all_ranks_retired": True, "startup_by_stage": startup,
               "witness_sha256": actor.digest(Path(__file__)), "actor_sha256": actor.digest(Path(actor.__file__))}
    if args.lattice_bank_mode is not None:
        workspaces = [r["lattice_workspace"] for r in records]
        if any((v["mode"], v["tile"], v["intermediate"]) != (args.lattice_bank_mode, 192, 1152)
               for v in workspaces):
            raise RuntimeError("the native ETP2 workspace or tile computation changed")
        verdict["lattice_workspace_by_rank"] = workspaces
    credit_receipt = None
    if args.output_credit_diagnostic is not None:
        raw_credit = (args.out / "output-credit.json").read_bytes()
        credit_sha = sha256(raw_credit).hexdigest()
        credit_receipt = json.loads(raw_credit)
        if (credit_receipt["output_capacity_tokens"] != args.output_credit_diagnostic
                or records[0].get("output_credit_sha256") != credit_sha
                or any("output_credit_sha256" in record for record in records[1:])):
            raise RuntimeError("PP2 output credit receipt changed or has the wrong owner")
        verdict["output_credit_sha256"] = credit_sha
    if args.teacher_corpus is not None:
        from local_pipeline_fifo_teacher import TOP

        reference = records[0]
        native = {name: (entry["path"], entry["sha256"]) for name, entry in reference["native"].items()}
        if not native or not reference["source_sha256"] or any(
                any(record[key] != reference[key] for key in ("checkpoint_files", "model", "source_sha256"))
                or {name: (entry["path"], entry["sha256"]) for name, entry in record["native"].items()} != native
                for record in records):
            raise RuntimeError("PP2 FIFO teacher rank source or mapped runtime provenance changed")
        scores, widths = check_teacher_records(args, records, output_credit_receipt=credit_receipt)
        quality = args.out / "quality.json"
        decode_mode = "fifo-teacher-selector-parity" if args.teacher_selector_parity else "fifo-teacher-forced"
        credit_scope = {}
        if args.teacher_output_credit is not None:
            decode_mode = "fifo-teacher-output-credit"
            credit_scope = {"output_credit_tokens": args.teacher_output_credit}
        if args.teacher_8k_spec is not None:
            decode_mode = f"fifo-teacher-8k-output-credit-{args.teacher_mode}-c{args.teacher_width}"
        if args.teacher_8k_head_witness is not None:
            decode_mode += "-head-witness"
            verdict["head_witness"] = check_teacher_head_witness(args.teacher_8k_head_witness,
                                                                 args.teacher_documents, records)
        batch.publish(quality, {"schema": "tensorfold.quality-run", "version": 1, "backend": "tensorfold",
                                "label": "pp2-fifo-teacher", "top": TOP, "tokens_sha256": teacher_spec.tokens_sha256,
                                "decode_mode": decode_mode, "checkpoint": reference["checkpoint"], **credit_scope,
                                "source_sha256": reference["source_sha256"], "native": native,
                                "actor_sha256": verdict["witness_sha256"],
                                "etp": args.etp, "context": args.context,
                                "runs": [{"seconds": round(monotonic() - started, 3), "documents": scores}]})
        verdict["fifo_teacher"] = {"quality_sha256": actor.digest(quality),
                                   "phase_counts": list(teacher_spec.phase_counts),
                                   "decode_frames_by_width": widths, "release_selection_allowed": False, **credit_scope}
        if args.teacher_selector_parity:
            verdict["selector_parity"] = {"scope": "the same actual sampled FP32 rows and seed keys",
                                          "diagnostic_only": True, "release_selection_allowed": False,
                                          "summary": check_teacher_selector_parity(args, records)}
    if args.teacher_output_credit is not None:
        verdict["fifo_teacher"]["output_credit"] = check_teacher_output_credit(
            credit_receipt, args.teacher_output_credit, widths, cohort_width=args.teacher_width)
    if args.http_backpressure is not None:
        pressure_sha = actor.digest(args.out / "socket-backpressure.json")
        if (records[0].get("socket_backpressure_sha256") != pressure_sha
                or any("socket_backpressure_sha256" in record for record in records[1:])):
            raise RuntimeError("PP2 socket backpressure receipt changed or has the wrong owner")
        verdict["socket_backpressure_sha256"] = pressure_sha
    if args.decode_stage_profile is not None:
        from local_pipeline_http_profile import validate_stage_profiles

        summary = validate_stage_profiles([record["decode_stage_profile"] for record in records],
                                          args.decode_stage_profile, measured_prompts=args.profile_prompts,
                                          credit_capacity=args.output_credit_diagnostic)
        if summary["selector"] != ("sort-free" if args.unsorted_unfiltered_sampling else "ordered"):
            raise RuntimeError("all-rank stage profile selector differs from its requested actor role")
        verdict["decode_stage_profile"] = {"summary": summary, "diagnostic_only": True,
                                           "release_selection_allowed": False}
    batch.publish(args.out / "verdict.json", verdict)


if __name__ == "__main__":
    main()
