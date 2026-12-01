"""Opt-in stage observations on the unchanged native PP2 HTTP dispatch."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from math import isfinite
import re
from threading import local
from time import monotonic_ns

from local_pipeline_actual import PROMPT_ROWS, WIRE_ROW_BYTES
from local_pipeline_batch import token_digest


_FIRST_DECODE = 16
_PER_WIDTH = 16
_TP = 4
_REPLY = 512
_GEOMETRY = ("step_sequence", "command_sha256", "phase", "width", "input_rows", "live_slots", "slots", "generations",
             "positions")


@contextmanager
def _hook(owner, name, wrapper):
    defined = name in vars(owner)
    original = getattr(owner, name)
    setattr(owner, name, wrapper(original))
    try:
        yield
    finally:
        if defined:
            setattr(owner, name, original)
        else:
            delattr(owner, name)


def _sampled(policy):
    return (policy is not None and policy.temperature == 1.0 and policy.top_p == 1.0
            and policy.top_k == 0 and policy.min_p == 0.0)


def _profile_prompts(max_width, measured_prompts, credit_capacity):
    if type(max_width) is not int or type(credit_capacity) is not int:
        raise ValueError("PP2 HTTP profile requires integer width and credit settings")
    if max_width in (8, 16) and measured_prompts is None and credit_capacity == 1:
        return None
    if (max_width != 2 or credit_capacity not in (1, 2) or type(measured_prompts) is not tuple
            or len(measured_prompts) != 2 or any(type(pair) is not tuple or len(pair) != 2 for pair in measured_prompts)
            or any(type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest)
                   or type(seed) is not int or not 0 <= seed < 1 << 31 for digest, seed in measured_prompts)
            or measured_prompts[0][0] == measured_prompts[1][0]):
        raise ValueError("PP2 HTTP profile needs standard C8/C16 or two exact sampled C2 prompts and one/two credits")
    return measured_prompts


def _prompt_rows(prompts):
    return [{"token_sha256": digest, "seed": seed} for digest, seed in prompts]


class HttpStageProfile:
    """One diagnostic owner per native rank. Materialize local event durations only after STOP."""

    def __init__(self, rank, target, dispatch, world, *, max_width, measured_prompts=None, credit_capacity=1,
                 event=None, clock=monotonic_ns):
        if type(rank) is not int or not 0 <= rank < 2 * _TP or world.rank != rank:
            raise ValueError("PP2 HTTP profile requires a native rank")
        prompts = _profile_prompts(max_width, measured_prompts, credit_capacity)
        decode = dispatch._decode
        if (decode._leader_only_sampling or decode._ordered_unfiltered_sampling == decode._unsorted_unfiltered_sampling
                or prompts is not None and not decode._ordered_unfiltered_sampling):
            raise ValueError("PP2 HTTP profile requires exactly one unfiltered all-gather selector")
        if event is None:
            import torch

            event = lambda: torch.cuda.Event(enable_timing=True)
        self.rank, self.target, self.dispatch, self.world = rank, target, dispatch, world
        self.max_width, self._event, self._clock = max_width, event, clock
        self.measured_prompts, self.credit_capacity = prompts, credit_capacity
        self.selector = "sort-free" if decode._unsorted_unfiltered_sampling else "ordered"
        self._thread = local()
        self._short = {}
        self._measured = {}
        self._counts = Counter()
        self._frames = []
        self._scope = None
        self._started = False
        self._scheduler = None

    def _shape(self, inputs, prepared):
        _, rows, ends, size = prepared
        width = len(inputs)
        handles = tuple(item.handle for item in inputs)
        if (width == 1 and size == PROMPT_ROWS and not self.dispatch._live[handles[0]].prefill_done
                and len(rows) == 1 and ends == (PROMPT_ROWS,)):
            return "prefill", handles, ends
        if (0 < width <= self.max_width and size == len(rows) == width
                and all(self._short.get(slot.slot) == slot.generation and self.dispatch._live[slot].prefill_done
                        and len(item.ids) == 1 and PROMPT_ROWS + _FIRST_DECODE <= end < PROMPT_ROWS + _REPLY
                        for slot, item, end in zip(handles, inputs, ends, strict=True))):
            return "decode", handles, ends
        return None, handles, ends

    def _transition_shape(self, inputs, prepared):
        # Warmup and the post-interval tail use the original unobserved path.
        if len(self._measured) == 2:
            return None, None
        _, rows, ends, size = prepared
        if (len(inputs) == len(rows) == 1 and size == PROMPT_ROWS and ends == (PROMPT_ROWS,)
                and not self.dispatch._live[inputs[0].handle].prefill_done):
            digest = token_digest(inputs[0].ids)
            expected = next((pair for pair in self.measured_prompts if pair[0] == digest), None)
            if expected is not None:
                policy = rows[0].sampling
                if (not _sampled(policy) or policy.seed != expected[1]
                        or expected in self._measured.values() or inputs[0].handle in self._measured):
                    raise ValueError("PP2 C2 trace lost its exact measured prefill owner or sampling seed")
                return "prefill", expected
        if not self._measured:
            return None, None
        if len(inputs) == len(rows) == size == 1 and inputs[0].handle in self._measured:
            expected = self._measured[inputs[0].handle]
            policy = rows[0].sampling
            position = PROMPT_ROWS + 1 + self._counts["decode", 1]
            if (_sampled(policy) and policy.seed == expected[1] and ends == (position,)
                    and position < PROMPT_ROWS + _REPLY):
                return "decode", expected
        raise ValueError("PP2 C2 trace found an unexpected forward between its two measured prefills")

    def _forward(self, original, command, inputs, prepared):
        width = len(inputs)
        live_slots = len(self.dispatch._live)
        measured = None
        if self.measured_prompts is None:
            phase, handles, positions = self._shape(inputs, prepared)
            limit = self.max_width if phase == "prefill" else _PER_WIDTH
            if (phase is None or live_slots < 2 or self._counts[phase, width] >= limit
                    or not all(_sampled(row.sampling) for row in prepared[1])):
                result = original(command, inputs, prepared)
                if phase == "prefill":
                    self._short[handles[0].slot] = handles[0].generation
                return result
        else:
            phase, measured = self._transition_shape(inputs, prepared)
            if phase is None:
                return original(command, inputs, prepared)
            handles, positions = (inputs[0].handle,), prepared[2]
        if getattr(self._thread, "frame", None) is not None:
            raise RuntimeError("PP2 HTTP stage profile lost serialized rank ownership")
        frame = {"step_sequence": self.dispatch._step_sequence, "command_sha256": sha256(command).hexdigest(),
                 "phase": phase, "width": width, "input_rows": prepared[3], "live_slots": live_slots,
                 "slots": [slot.slot for slot in handles], "generations": [slot.generation for slot in handles],
                 "positions": list(positions), "intervals": {}}
        if measured is not None:
            frame["measured_streams"] = _prompt_rows((measured,))
        self._thread.frame = frame
        start = self._clock()
        try:
            result = original(command, inputs, prepared)
            frame["dispatch_host_ns"] = [start, self._clock()]
            if phase == "prefill":
                if measured is None:
                    self._short[handles[0].slot] = handles[0].generation
                else:
                    self._measured[handles[0]] = measured
            self._counts[phase, width] += 1
            if self.rank == 0:
                credit = getattr(self._thread, "credit", None)
                if credit is None:
                    raise RuntimeError("PP2 HTTP profile dispatch was outside the real FIFO credit plan")
                frame["credit"] = credit
                self._thread.pending = frame
            else:
                self._frames.append(frame)
            return result
        finally:
            del self._thread.frame

    def _interval(self, label, original, *, stream=False, boundary=False, only_sampler=False):
        def measured(*args, **kwargs):
            frame = getattr(self._thread, "frame", None)
            if frame is None or only_sampler and not getattr(self._thread, "in_sampler", False):
                return original(*args, **kwargs)
            intervals = frame["intervals"]
            if label in intervals:
                raise RuntimeError(f"PP2 HTTP profile repeated {label} in one frame")
            span = {}
            intervals[label] = span
            if boundary:
                packet, peer = args
                span.update(bytes=packet.numel() * packet.element_size(), peer=peer)
            start = self._clock()
            if stream:
                first, last = self._event(), self._event()
                first.record()
            result = original(*args, **kwargs)
            if stream:
                last.record()
                span["events"] = (first, last)
            span["host_ns"] = [start, self._clock()]
            return result

        return measured

    def _sampler(self, original):
        def sampled(*args, **kwargs):
            if getattr(self._thread, "frame", None) is None:
                return original(*args, **kwargs)
            self._thread.in_sampler = True
            try:
                return original(*args, **kwargs)
            finally:
                self._thread.in_sampler = False

        return self._interval("sampler", sampled)

    def _selector(self, original):
        def measured(*args, **kwargs):
            frame = getattr(self._thread, "frame", None)
            if frame is None:
                yield from original(*args, **kwargs)
                return
            # The selector is a generator. Time consumption, not construction.
            if "selector" in frame["intervals"]:
                raise RuntimeError("PP2 HTTP profile recorded duplicate selector execution")
            start = self._clock()
            yield from original(*args, **kwargs)
            frame["intervals"]["selector"] = {"host_ns": [start, self._clock()]}

        return measured

    def _acknowledge(self, original):
        def acknowledged(*args, **kwargs):
            start = self._clock()
            try:
                result = original(*args, **kwargs)
                frame = getattr(self._thread, "pending", None)
                if frame is not None:
                    frame["ack_host_ns"] = [start, self._clock()]
                    self._frames.append(frame)
                return result
            finally:
                self._thread.pending = None

        return acknowledged

    @contextmanager
    def install(self, *, safe_to_restore=None):
        from tensorfold.families.deepseek_v4.cuda import pipeline_decode

        if self._started:
            raise RuntimeError("PP2 HTTP stage profile needs a fresh rank owner")
        self._started = True
        decode = self.dispatch._decode
        direction = "send" if self.rank < _TP else "recv"
        with ExitStack() as scope:
            self._scope = scope
            scope.enter_context(_hook(self.dispatch, "_forward", lambda fn: lambda *args: self._forward(fn, *args)))
            scope.enter_context(_hook(self.target, "forward_stage", lambda fn: self._interval("target", fn, stream=True)))
            scope.enter_context(_hook(self.world, direction,
                                      lambda fn: self._interval("boundary", fn, stream=True, boundary=True)))
            scope.enter_context(_hook(decode, "_complete", lambda fn: self._interval("feedback", fn)))
            if self.rank >= _TP:
                scope.enter_context(_hook(self.target, "end", lambda fn: self._interval("head", fn, stream=True)))
                scope.enter_context(_hook(self.target.c, "gather", lambda fn: self._interval(
                    "vocab_gather", fn, stream=True, only_sampler=True)))
                scope.enter_context(_hook(pipeline_decode, "_choose", self._sampler))
                if self.rank == _TP:
                    method = "_unsorted_unfiltered_rows" if self.selector == "sort-free" else "_ordered_unfiltered_rows"
                    scope.enter_context(_hook(pipeline_decode, method, self._selector))
            if self.rank == 0:
                scope.enter_context(_hook(self.dispatch, "_exchange", self._acknowledge))
            restore = True
            try:
                yield self
            except BaseException as primary:
                if safe_to_restore is not None:
                    try:
                        restore = safe_to_restore() is True
                    except BaseException as cleanup:
                        restore = False
                        raise BaseExceptionGroup("PP2 HTTP profile could not prove hook retirement",
                                                 [primary, cleanup]) from None
                raise
            finally:
                if restore:
                    self._scope = None
                else:
                    self._scope = scope.pop_all()

    def bind_scheduler(self, scheduler, trace):
        from tensorfold.cleanup import finish, raise_failures

        if (self.rank != 0 or self._scope is None or self._scheduler is not None or trace is None
                or trace.capacity != self.credit_capacity):
            raise ValueError("PP2 HTTP stage profile needs the selected serving scheduler credit on rank zero")
        self._scheduler = scheduler

        def plan(original):
            def measured(*args, **kwargs):
                start = self._clock()
                result = original(*args, **kwargs)
                try:
                    live, granted, blocked = trace.last_plan
                    self._thread.credit = {"plan_host_ns": [start, self._clock()], "live_decode": live,
                                           "granted_decode": granted, "output_blocked_decode": blocked}
                    if self.measured_prompts is not None and len(self._measured) < 2:
                        decoder = scheduler.decoder
                        lanes = (*decoder.streams.values(), *decoder.filling)
                        self._thread.credit["lanes"] = [
                            {"slot": stream.st.handle.slot, "generation": stream.st.handle.generation,
                             "committed": len(stream.out), "granted": stream.production_budget,
                             "output_blocked": stream.blocked_input == "output"}
                            for stream in lanes if not stream.done and stream.admission_status.phase == "active"]
                except BaseException as error:
                    # The original planner has transferred these reservations
                    # to this wrapper, but its caller has not received them.
                    scheduler.decoder._failure = error
                    try:
                        finish(tuple(lease.close for lease in result[0]))
                    except BaseException as cleanup:
                        raise_failures(error, (cleanup,))
                    raise
                return result

            return measured

        def round_requests(original):
            def measured(*args, **kwargs):
                first, start = len(self._frames), self._clock()
                try:
                    result = original(*args, **kwargs)
                    if len(self._frames) > first:
                        stamp = [start, self._clock()]
                        for frame in self._frames[first:]:
                            frame["credit"]["round_host_ns"] = stamp
                    return result
                finally:
                    self._thread.credit = None

            return measured

        self._scope.enter_context(_hook(scheduler, "_production_plan", plan))
        self._scope.enter_context(_hook(scheduler, "_round_requests", round_requests))

    def receipt(self):
        if self._scope is not None or not self._started or not self.dispatch._stopped or self.dispatch._live:
            raise RuntimeError("PP2 HTTP stage profile requires a drained native dispatcher")
        rows = []
        for frame in self._frames:
            spans = frame["intervals"]
            target, boundary = spans["target"], spans["boundary"]
            if self.rank < _TP:
                name = "prepare_boundary"
                before, after = target["events"][1], boundary["events"][0]
            else:
                name = "receive_ready_to_target"
                before, after = boundary["events"][1], target["events"][0]
            intervals = {label: {key: value for key, value in span.items() if key != "events"}
                         for label, span in spans.items()}
            for label, span in spans.items():
                if "events" in span:
                    first, last = span["events"]
                    intervals[label]["device_stream_ms"] = first.elapsed_time(last)
            rows.append({**frame, "intervals": intervals, name: before.elapsed_time(after)})
        receipt = {"schema": 1, "rank": self.rank, "max_width": self.max_width, "selector": self.selector,
                   "frames": rows}
        if self.measured_prompts is not None:
            receipt.update(measured_prompts=_prompt_rows(self.measured_prompts), credit_capacity=self.credit_capacity)
        return receipt


def _validate_transition_credit(leader, expected):
    credit = leader["credit"]
    lanes = credit["lanes"]
    owners = {(row["slot"], row["generation"]): row for row in lanes}
    decode = [row for row in lanes if row["committed"]]
    scope = (leader["slots"][0], leader["generations"][0])
    selected = owners.get(scope)
    if (not 1 <= len(lanes) == len(owners) <= 2
            or any(type(row["slot"]) is not int or not 0 <= row["slot"] < 32
                   or type(row["generation"]) is not int or row["generation"] < 1
                   or type(row["committed"]) is not int or not 0 <= row["committed"] < _REPLY
                   or type(row["granted"]) is not int or row["granted"] not in (0, 1)
                   or type(row["output_blocked"]) is not bool
                   or row["granted"] and row["output_blocked"] for row in lanes)
            or (len(decode), sum(row["granted"] for row in decode), sum(row["output_blocked"] for row in decode))
            != (credit["live_decode"], credit["granted_decode"], credit["output_blocked_decode"])
            or selected is None or (selected["committed"], selected["granted"]) != (expected, 1)):
        raise ValueError("PP2 C2 trace lost its measured per-lane FIFO credit")
    return owners.keys()


def validate_stage_profiles(receipts, max_width, *, measured_prompts=None, credit_capacity=1):
    """Join all eight sampled rank tapes and the normal credit/command acknowledgment."""
    prompts = _profile_prompts(max_width, measured_prompts, credit_capacity)
    if (len(receipts) != 2 * _TP
            or [row["rank"] for row in receipts] != list(range(2 * _TP))
            or any(row["schema"] != 1 or row["max_width"] != max_width
                   or row["selector"] not in ("ordered", "sort-free")
                   or row["selector"] != receipts[0]["selector"] for row in receipts)):
        raise ValueError("PP2 HTTP stage profile requires all eight role receipts on one selector and width")
    if prompts is not None and any(row.get("measured_prompts") != _prompt_rows(prompts)
                                   or row.get("credit_capacity") != credit_capacity or row["selector"] != "ordered"
                                   or not 2 <= len(row["frames"]) <= _REPLY + 1 for row in receipts):
        raise ValueError("PP2 C2 trace lost its exact measured prompt roster or credit capacity")
    counts = Counter()
    prefills, previous = 0, -1
    rank_ends, previous_ack = [0] * (2 * _TP), 0
    owners = {}
    planned_owners = set()
    prefill_order = []
    for cohort in zip(*(row["frames"] for row in receipts), strict=True):
        leader = cohort[0]
        seq, phase, width, rows = (leader[key] for key in ("step_sequence", "phase", "width", "input_rows"))
        if (type(seq) is not int or seq <= previous or type(width) is not int or not 1 <= width <= max_width
                or not (1 if prompts is not None else max(2, width)) <= leader["live_slots"] <= (
                    2 if prompts is not None else 32)
                or any(row[key] != leader[key] for row in cohort for key in _GEOMETRY)
                or re.fullmatch("[0-9a-f]{64}", leader["command_sha256"]) is None
                or any(len(leader[key]) != width for key in ("slots", "generations", "positions"))
                or len(set(leader["slots"])) != width
                or any(type(slot) is not int or not 0 <= slot < 32 for slot in leader["slots"])
                or any(type(generation) is not int or generation < 1 for generation in leader["generations"])):
            raise ValueError("PP2 HTTP stage profile ranks disagree on joined native frame identity")
        if prompts is not None and (width != 1 or prefills == 2 or previous >= 0 and seq != previous + 1
                                    or any(row.get("measured_streams") != leader.get("measured_streams")
                                           for row in cohort)):
            raise ValueError("PP2 C2 trace requires a gap-free measured forward interval on all ranks")
        previous = seq
        if phase == "prefill" and (width, rows, leader["positions"]) == (1, PROMPT_ROWS, [PROMPT_ROWS]):
            payload = (PROMPT_ROWS // _TP) * WIRE_ROW_BYTES
            prefills += 1
        elif (phase == "decode" and rows == width
              and all(PROMPT_ROWS + (1 if prompts is not None else _FIRST_DECODE) <= pos < PROMPT_ROWS + _REPLY
                      for pos in leader["positions"])):
            payload = width * WIRE_ROW_BYTES
            counts[width] += 1
        else:
            raise ValueError("PP2 HTTP stage profile observed an unexpected or warmup decode frame")
        if prompts is not None:
            identities = leader.get("measured_streams")
            if identities not in (_prompt_rows((prompt,)) for prompt in prompts):
                raise ValueError("PP2 C2 trace frame does not name an exact measured prompt and seed")
            identity, = identities
            handle = leader["slots"][0], leader["generations"][0]
            if phase == "prefill":
                if handle in owners or identity in prefill_order:
                    raise ValueError("PP2 C2 trace repeated a measured prompt or slot generation")
                owners[handle] = identity
                prefill_order.append(identity)
                planned_owners.update(_validate_transition_credit(leader, 0))
            else:
                if (prefills != 1 or owners.get(handle) != identity
                        or leader["positions"] != [PROMPT_ROWS + counts[1]]):
                    raise ValueError("PP2 C2 trace decoded outside its first measured prompt frontier")
                planned_owners.update(_validate_transition_credit(leader, counts[1]))
        for rank, row in enumerate(cohort):
            spans = row["intervals"]
            labels = {"target", "boundary", "feedback"}
            if rank >= _TP:
                labels.update(("head", "sampler", "vocab_gather"))
                if rank == _TP:
                    labels.add("selector")
            boundary = spans["boundary"]
            readiness = row["prepare_boundary" if rank < _TP else "receive_ready_to_target"]
            dispatch_start, dispatch_end = row["dispatch_host_ns"]
            if (set(spans) != labels or (boundary["peer"], boundary["bytes"]) != (rank ^ _TP, payload)
                    or not 0 < dispatch_start < dispatch_end
                    or prompts is not None and dispatch_start < rank_ends[rank]
                    or not isfinite(readiness) or readiness < 0
                    or any(not dispatch_start <= span["host_ns"][0] <= span["host_ns"][1] <= dispatch_end
                           for span in spans.values())):
                raise ValueError("PP2 HTTP stage profile owns the wrong interval, peer or boundary bytes")
            rank_ends[rank] = dispatch_end
            for label in labels - {"feedback", "sampler", "selector"}:
                value = spans[label]["device_stream_ms"]
                if not isfinite(value) or value < 0:
                    raise ValueError("PP2 HTTP stage profile requires finite nonnegative local-stream elapsed time")
            target, boundary, feedback = (spans[key]["host_ns"] for key in ("target", "boundary", "feedback"))
            if rank < _TP:
                ordered = target[1] <= boundary[0] <= boundary[1] <= feedback[0]
            else:
                head, sampler, gather = (spans[key]["host_ns"] for key in ("head", "sampler", "vocab_gather"))
                ordered = (boundary[1] <= target[0] <= head[0] <= head[1] <= target[1]
                           <= sampler[0] <= gather[0] <= gather[1] <= sampler[1] <= feedback[0])
                if rank == _TP:
                    selection = spans["selector"]["host_ns"]
                    ordered = ordered and gather[1] <= selection[0] <= selection[1] <= sampler[1]
            if not ordered:
                raise ValueError("PP2 HTTP stage profile observed an out-of-order stage or selector interval")
        credit = leader["credit"]
        rs, re_ = credit["round_host_ns"]
        ps, pe = credit["plan_host_ns"]
        a, b = leader["ack_host_ns"]
        ds, de = leader["dispatch_host_ns"]
        live, granted, blocked = (credit[key] for key in ("live_decode", "granted_decode", "output_blocked_decode"))
        if (not rs <= ps <= pe <= a <= ds <= de <= b <= re_ or not 0 <= granted <= granted + blocked <= live
                or (phase == "decode" and width != granted) or prompts is not None and a < previous_ack):
            raise ValueError("PP2 HTTP stage profile detached a native frame from its real credit and command ACK")
        previous_ack = b
    if prompts is not None:
        if prefills != 2:
            raise ValueError("PP2 C2 trace requires both measured prefill ACKs")
        if not planned_owners <= owners.keys():
            raise ValueError("PP2 C2 trace contains a credit plan for an unrelated slot generation")
    elif not counts or prefills > max_width or any(value > _PER_WIDTH for value in counts.values()):
        raise ValueError("PP2 HTTP stage profile missed steady decode or exceeded its bounded sample budget")
    return {"selector": receipts[0]["selector"], "profiled_prefills": prefills,
            "decode_frames_by_width": dict(sorted(counts.items())), "maximum_profiled_width": max(counts, default=0),
            "requested_width_exercised": max_width in counts,
            **({"prefill_order": prefill_order, "intervening_decode_frames": counts[1],
                "credit_capacity": credit_capacity} if prompts is not None else {})}
