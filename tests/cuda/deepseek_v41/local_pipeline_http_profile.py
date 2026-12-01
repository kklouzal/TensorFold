"""Opt-in stage observations on the unchanged native PP2 HTTP dispatch."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from math import isfinite
import re
from threading import local
from time import monotonic_ns

from local_pipeline_actual import PROMPT_ROWS, WIRE_ROW_BYTES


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


class HttpStageProfile:
    """One diagnostic owner per native rank. Materialize local event durations only after STOP."""

    def __init__(self, rank, target, dispatch, world, *, max_width, event=None, clock=monotonic_ns):
        if (type(rank) is not int or not 0 <= rank < 2 * _TP or world.rank != rank
                or type(max_width) is not int or max_width not in (8, 16)):
            raise ValueError("PP2 HTTP profile requires a native rank and a C8 or C16 workload")
        decode = dispatch._decode
        if decode._leader_only_sampling or decode._ordered_unfiltered_sampling == decode._unsorted_unfiltered_sampling:
            raise ValueError("PP2 HTTP profile requires exactly one unfiltered all-gather selector")
        if event is None:
            import torch

            event = lambda: torch.cuda.Event(enable_timing=True)
        self.rank, self.target, self.dispatch, self.world = rank, target, dispatch, world
        self.max_width, self._event, self._clock = max_width, event, clock
        self.selector = "sort-free" if decode._unsorted_unfiltered_sampling else "ordered"
        self._thread = local()
        self._short = {}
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

    def _forward(self, original, command, inputs, prepared):
        phase, handles, positions = self._shape(inputs, prepared)
        width = len(inputs)
        live_slots = len(self.dispatch._live)
        key = phase, width
        limit = self.max_width if phase == "prefill" else _PER_WIDTH
        if (phase is None or live_slots < 2 or self._counts[key] >= limit
                or not all(_sampled(row.sampling) for row in prepared[1])):
            result = original(command, inputs, prepared)
            if phase == "prefill":
                self._short[handles[0].slot] = handles[0].generation
            return result
        if getattr(self._thread, "frame", None) is not None:
            raise RuntimeError("PP2 HTTP stage profile lost serialized rank ownership")
        frame = {"step_sequence": self.dispatch._step_sequence, "command_sha256": sha256(command).hexdigest(),
                 "phase": phase, "width": width, "input_rows": prepared[3], "live_slots": live_slots,
                 "slots": [slot.slot for slot in handles], "generations": [slot.generation for slot in handles],
                 "positions": list(positions), "intervals": {}}
        self._thread.frame = frame
        start = self._clock()
        try:
            result = original(command, inputs, prepared)
            frame["dispatch_host_ns"] = [start, self._clock()]
            if phase == "prefill":
                self._short[handles[0].slot] = handles[0].generation
            self._counts[key] += 1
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
        if self.rank != 0 or self._scope is None or self._scheduler is not None or trace is None or trace.capacity != 1:
            raise ValueError("PP2 HTTP stage profile needs the serving scheduler's one-token credit on rank zero")
        self._scheduler = scheduler

        def plan(original):
            def measured(*args, **kwargs):
                start = self._clock()
                result = original(*args, **kwargs)
                live, granted, blocked = trace.last_plan
                self._thread.credit = {"plan_host_ns": [start, self._clock()], "live_decode": live,
                                       "granted_decode": granted, "output_blocked_decode": blocked}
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
        return {"schema": 1, "rank": self.rank, "max_width": self.max_width, "selector": self.selector,
                "frames": rows}


def validate_stage_profiles(receipts, max_width):
    """Join all eight sampled rank tapes and the normal credit/command acknowledgment."""
    if (max_width not in (8, 16) or len(receipts) != 2 * _TP
            or [row["rank"] for row in receipts] != list(range(2 * _TP))
            or any(row["schema"] != 1 or row["max_width"] != max_width
                   or row["selector"] not in ("ordered", "sort-free")
                   or row["selector"] != receipts[0]["selector"] for row in receipts)):
        raise ValueError("PP2 HTTP stage profile requires all eight role receipts on one selector and width")
    counts = Counter()
    prefills, previous = 0, -1
    for cohort in zip(*(row["frames"] for row in receipts), strict=True):
        leader = cohort[0]
        seq, phase, width, rows = (leader[key] for key in ("step_sequence", "phase", "width", "input_rows"))
        if (type(seq) is not int or seq <= previous or type(width) is not int or not 1 <= width <= max_width
                or not max(2, width) <= leader["live_slots"] <= 32
                or any(row[key] != leader[key] for row in cohort for key in _GEOMETRY)
                or re.fullmatch("[0-9a-f]{64}", leader["command_sha256"]) is None
                or any(len(leader[key]) != width for key in ("slots", "generations", "positions"))
                or len(set(leader["slots"])) != width
                or any(type(slot) is not int or not 0 <= slot < 32 for slot in leader["slots"])
                or any(type(generation) is not int or generation < 1 for generation in leader["generations"])):
            raise ValueError("PP2 HTTP stage profile ranks disagree on joined native frame identity")
        previous = seq
        if phase == "prefill" and (width, rows, leader["positions"]) == (1, PROMPT_ROWS, [PROMPT_ROWS]):
            payload = (PROMPT_ROWS // _TP) * WIRE_ROW_BYTES
            prefills += 1
        elif (phase == "decode" and rows == width
              and all(PROMPT_ROWS + _FIRST_DECODE <= pos < PROMPT_ROWS + _REPLY for pos in leader["positions"])):
            payload = width * WIRE_ROW_BYTES
            counts[width] += 1
        else:
            raise ValueError("PP2 HTTP stage profile observed an unexpected or warmup decode frame")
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
                    or not isfinite(readiness) or readiness < 0
                    or any(not dispatch_start <= span["host_ns"][0] <= span["host_ns"][1] <= dispatch_end
                           for span in spans.values())):
                raise ValueError("PP2 HTTP stage profile owns the wrong interval, peer or boundary bytes")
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
                or (phase == "decode" and width != granted)):
            raise ValueError("PP2 HTTP stage profile detached a native frame from its real credit and command ACK")
    if not counts or prefills > max_width or any(value > _PER_WIDTH for value in counts.values()):
        raise ValueError("PP2 HTTP stage profile missed steady decode or exceeded its bounded sample budget")
    return {"selector": receipts[0]["selector"], "profiled_prefills": prefills,
            "decode_frames_by_width": dict(sorted(counts.items())), "maximum_profiled_width": max(counts),
            "requested_width_exercised": max_width in counts}
