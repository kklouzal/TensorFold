"""Strict single-rank CUDA activity attribution for the report tool's --duty mode.

A future capture owner supplies one verified trace and matching command/coverage
receipt. Commands are numbered from zero, and record_function must emit
tf-duty:<capture>:<sequence> on the stated CPU worker. The first and last
commands' assigned GPU intervals bound the window in the rank's trace clock.
All in-window activity is retained, including unassigned CUDA work. The
reducer has no capture, serving, or power-policy side effects.
"""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter, defaultdict
from decimal import Decimal, DecimalException
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from stat import S_ISREG

if __package__:
    from .v100_scheduler_diagnostic import CUDA_ACTIVITY_TYPES, require_cuda_activity
else:
    from v100_scheduler_diagnostic import CUDA_ACTIVITY_TYPES, require_cuda_activity


SCHEMA = "tensorfold.cuda-duty-rank-v1"
PREFIX = "tf-duty:"
GPU_TYPES = frozenset(("kernel", "gpu_memcpy", "gpu_memset"))
LAUNCH_TYPES = frozenset(("cuda_runtime", "cuda_driver"))
KINDS = ("decode", "prefill", "other", "unclassified")
MAX_RECEIPT_BYTES = 1 << 20
TRACE_TICK = Decimal("0.001")
GRAPH_LAUNCH = re.compile(r"(?:cu|cuda)GraphLaunch(?:_ptsz|_v[0-9]+)?")
DIRECT_LAUNCH = {
    category: tuple(prefix + call for prefix in ("cuda", "cu") for call in calls)
    for category, calls in (("kernel", ("LaunchKernel", "LaunchCooperativeKernel")),
                            ("gpu_memcpy", ("Memcpy",)), ("gpu_memset", ("Memset",)))
}


class Refusal(ValueError):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def need(ok, code, detail):
    if not ok:
        raise Refusal(code, detail)


def integer(value, floor=0):
    return type(value) is int and floor <= value < 1 << 63


def read_bytes(path, limit):
    def opener(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    with open(path, "rb", opener=opener) as stream:
        info = os.fstat(stream.fileno())
        need(S_ISREG(info.st_mode) and 0 < info.st_size <= limit, "input_extent", "input exceeds the admitted extent")
        body = stream.read(info.st_size + 1)
        need(len(body) == info.st_size, "input_extent", "input extent changed during read")
    return body


def parse(body):
    def unique(items):
        result = {}
        for key, value in items:
            need(key not in result, "duplicate_key", "duplicated JSON member")
            result[key] = value
        return result

    def nonfinite(_value):
        raise Refusal("nonfinite", "nonfinite JSON value")

    return json.loads(body, object_pairs_hook=unique, parse_float=Decimal, parse_constant=nonfinite)


def time_ns(value):
    need(type(value) in (int, Decimal), "trace_clock", "invalid CUDA trace timestamp")
    need(0 <= value <= ((1 << 63) - 1) // 1000, "trace_clock", "time is outside the native trace clock")
    if type(value) is Decimal:
        need(value.quantize(TRACE_TICK) == value, "trace_clock", "expected integral trace nanoseconds")
    return int(value * 1000)


def interval(event):
    start = time_ns(event.get("ts"))
    end = start + time_ns(event.get("dur"))
    need(integer(end), "trace_clock", "CUDA event interval end is out of range")
    return start, end


def typed(receipt, max_events):
    fields = {"schema", "capture", "rank", "device", "pid", "tid", "trace_sha256", "trace_bytes",
              "complete", "dropped_activity_records", "native_cuda_activity", "commands"}
    need(type(receipt) is dict and set(receipt) == fields and receipt["schema"] == SCHEMA,
         "receipt_schema", "expected exact single-rank duty receipt")
    need(type(receipt["capture"]) is str and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", receipt["capture"])
         and integer(receipt["rank"]) and integer(receipt["device"])
         and integer(receipt["pid"], 1) and integer(receipt["tid"], 1)
         and integer(receipt["trace_bytes"], 1)
         and type(receipt["trace_sha256"]) is str and re.fullmatch(r"[0-9a-f]{64}", receipt["trace_sha256"]),
         "receipt_identity", "invalid rank, clock-owner or raw trace identity")
    need(receipt["complete"] is True and type(receipt["dropped_activity_records"]) is int
         and receipt["dropped_activity_records"] == 0, "capture_loss", "incomplete or dropped CUDA activity")
    try:
        coverage = require_cuda_activity(receipt["native_cuda_activity"])
    except (ValueError, RuntimeError) as error:
        raise Refusal("capture_loss", str(error)) from error
    rows = receipt["commands"]
    need(type(rows) is list and 2 <= len(rows) <= max_events, "command_extent", "empty or unbounded command roster")
    commands = {}
    for seq, item in enumerate(rows):
        need(type(item) is dict and set(item) == {"sequence", "kind", "graph", "requires_activity"}
             and type(item["sequence"]) is int and item["sequence"] == seq
             and item["kind"] in KINDS[:-1] and type(item["graph"]) is bool
             and type(item["requires_activity"]) is bool
             and (item["requires_activity"] or item["kind"] == "other" and not item["graph"]),
             "command_schema", "invalid or unordered typed command")
        commands[f"{PREFIX}{receipt['capture']}:{seq}"] = item
    need({"decode", "prefill"}.issubset({row["kind"] for row in rows})
         and rows[0]["requires_activity"] and rows[-1]["requires_activity"],
         "window_coverage", "both duty classes and two required GPU window edges must be present")
    return commands, coverage


def same_worker(row, receipt):
    return all(type(row.get(key)) is int and row[key] == receipt[key] for key in ("pid", "tid"))


def activity_sets(events, receipt, commands, coverage):
    sections, launches, work = {}, defaultdict(list), []
    counts = Counter()
    marker_prefix = f"{PREFIX}{receipt['capture']}:"
    for row in events:
        need(type(row) is dict, "trace_schema", "trace event must be an object")
        phase, category = row.get("ph"), row.get("cat")
        need(type(phase) is str and ("cat" not in row or type(category) is str),
             "trace_schema", "trace phase and any category must be strings")
        if phase != "X":
            continue
        need(type(category) is str, "trace_schema", "complete trace event lacks a category")
        name = row.get("name")
        if category == "user_annotation" and type(name) is str and name.startswith(marker_prefix):
            need(name in commands and name not in sections and same_worker(row, receipt),
                 "command_range", "duplicate or foreign command annotation")
            sections[name] = interval(row)
        elif category in CUDA_ACTIVITY_TYPES:
            counts[category] += 1
            args = row.get("args")
            need(type(args) is dict, "trace_schema", "missing CUDA event arguments")
            corr = args.get("correlation")
            need(corr is None or integer(corr), "correlation_schema", "invalid CUDA correlation ID")
            if category in LAUNCH_TYPES:
                if corr:
                    need(type(name) is str, "trace_schema", "missing CUDA launch name")
                    launches[corr].append((row, interval(row)))
            else:
                need(type(args.get("device")) is int and args["device"] == receipt["device"]
                     and integer(args.get("context"), 1) and integer(args.get("stream")),
                     "device_scope", "GPU activity is outside its single physical device/context scope")
                start, end = interval(row)
                need(end > start, "trace_clock", "GPU activity must have a positive interval")
                work.append((corr, args["context"], category, start, end))

    need(all(counts[key] == coverage["counts"][key] for key in CUDA_ACTIVITY_TYPES),
         "capture_loss", "native and exported CUDA activity counts differ")
    need(len({context for _, context, _, _, _ in work}) == 1,
         "device_scope", "trace must cover one native CUDA context")
    need(sections.keys() == commands.keys(), "command_range", "one or more typed commands were not recorded")
    ordered = list(sections[tag] for tag in commands)
    need(all(start < end for start, end in ordered)
         and all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])),
         "command_range", "command annotations overlap or contradict command order")
    return ordered, launches, work


def owner_map(launches, sections, receipt):
    starts = [start for start, _ in sections]
    owners = {}
    for corr, candidates in launches.items():
        claims = set()
        calls = []
        for frame, (start, end) in candidates:
            i = bisect_right(starts, start) - 1
            claimed = same_worker(frame, receipt) and i >= 0 and start < sections[i][1] and end <= sections[i][1]
            claims.add(i if claimed else None)
            if claimed:
                calls.append((frame["name"], start))
        # A runtime and its nested driver call can describe one launch. Two
        # records in the same layer, or non-nested records, are ambiguous.
        nested = True
        if len(candidates) > 1:
            ordered = sorted(candidates, key=lambda item: (item[1][0], -item[1][1]))
            first, second = ordered[:2]
            nested = (len(ordered) == 2 and first[0]["cat"] != second[0]["cat"]
                      and second[1][1] <= first[1][1])
        owners[corr] = (claims, calls, nested)
    return owners


def union(classes, begin, end):
    marks = defaultdict(Counter)
    marks[begin]
    marks[end]
    for kind, start, finish in classes:
        start, finish = max(begin, start), min(end, finish)
        if start < finish:
            marks[start][kind] += 1
            marks[finish][kind] -= 1
    field = ("decode", "prefill", "decode_prefill_overlap", "other", "unclassified", "idle")
    partition, by_kind, active = dict.fromkeys(field, 0), dict.fromkeys(KINDS, 0), Counter()
    cursor = begin
    for point in sorted(marks):
        live = {k for k, n in active.items() if n}
        for kind in live:
            by_kind[kind] += point - cursor
        # Preserve raw independently intersecting class unions alongside this
        # exclusive, conservative partition. Unknown activity gets precedence.
        if "unclassified" in live:
            kind = "unclassified"
        elif "other" in live:
            kind = "other"
        elif len(live) == 2:
            kind = "decode_prefill_overlap"
        else:
            kind = next(iter(live), "idle")
        partition[kind] += point - cursor
        active.update(marks[point])
        cursor = point
    need(not any(active.values()) and sum(partition.values()) == end - begin,
         "interval_accounting", "GPU interval sweep did not close")
    return partition, by_kind


def reduce(events, receipt, *, max_events):
    need(integer(max_events, 2), "input_extent", "explicit event bound required")
    commands, coverage = typed(receipt, max_events)
    need(type(events) is list and 0 < len(events) <= max_events, "trace_extent", "CUDA trace event bound exceeded")
    sections, launches, work = activity_sets(events, receipt, commands, coverage)
    owners = owner_map(launches, sections, receipt)
    rows = list(commands.values())
    observed = [Counter() for _ in rows]
    extents = [[] for _ in rows]
    graph_ids = [set() for _ in rows]
    classes = []
    for corr, _context, cat, start, end in work:
        claims, calls, nested = owners.get(corr, ({None}, (), True))
        need(len(claims) == 1 and nested, "ambiguous_correlation",
             f"CUDA correlation {corr} maps to conflicting runtime launches")
        [seq] = claims
        graph, submissions = False, []
        for name, submitted_at in calls:
            graph_call = GRAPH_LAUNCH.fullmatch(name) is not None
            graph = graph or graph_call
            if graph_call or name.startswith(DIRECT_LAUNCH[cat]):
                submissions.append(submitted_at)
        if not submissions:
            seq = None
        kind = "unclassified" if seq is None else rows[seq]["kind"]
        classes.append((kind, start, end))
        if seq is not None:
            # A nested driver launch also has to start before its GPU work.
            need(start >= max(submissions), "correlation_clock", "GPU work started before its claimed launch")
            extents[seq].append((start, end))
            observed[seq][cat] += 1
            if graph and cat == "kernel":
                graph_ids[seq].add(corr)
            need(not graph or rows[seq]["graph"], "graph_coverage", "unexpected graph launch in eager command")
    for i, row in enumerate(rows):
        count = observed[i].total() if row["kind"] == "other" else observed[i]["kernel"]
        need(not row["requires_activity"] or count > 0,
             "command_coverage", f"typed command {i} has no required correlated native activity")
        need(len(graph_ids[i]) == int(row["graph"]), "graph_coverage", f"typed command {i} lacks exactly its graph")
    begin, end = min(a for a, _ in extents[0]), max(b for _, b in extents[-1])
    need(begin < end and all(begin <= a < b <= end for scope in extents for a, b in scope),
         "window_coverage", "CUDA work extends past its declared command boundaries")
    partition, used = union(classes, begin, end)
    busy = end - begin - partition["idle"]
    return {"schema": "tensorfold.cuda-duty-attribution-v1", "status": "attributed",
            "capture": receipt["capture"], "rank": receipt["rank"], "device": receipt["device"],
            "worker": [receipt["pid"], receipt["tid"]], "trace_sha256": receipt["trace_sha256"],
            "command_count": len(rows), "dropped_activity_records": receipt["dropped_activity_records"],
            "command_activity": [{"sequence": i, "kind": row["kind"], "counts": dict(counts)}
                                 for i, (row, counts) in enumerate(zip(rows, observed, strict=True))],
            "native_counts": coverage["counts"], "trace_ns": [begin, end],
            "partition_ns": partition, "class_union_ns": used, "captured_busy_ns": busy,
            "decode_busy_share_lower_bound": partition["decode"] / busy,
            "decode_majority_proven": 2 * partition["decode"] > busy,
            "scope": "one process/device trace; idle means no captured activity; no SM or performance claim"}


def command(argv):
    parser = ArgumentParser(prog="ds41_profile_report.py --duty", description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--max-trace-bytes", type=int, required=True)
    parser.add_argument("--max-events", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        need(integer(args.max_trace_bytes, 1) and integer(args.max_events, 2),
             "input_extent", "explicit positive reducer limits required")
        receipt = parse(read_bytes(args.receipt, MAX_RECEIPT_BYTES))
        typed(receipt, args.max_events)
        raw = read_bytes(args.trace, min(receipt["trace_bytes"], args.max_trace_bytes))
        need(len(raw) == receipt["trace_bytes"] and sha256(raw).hexdigest() == receipt["trace_sha256"],
             "trace_identity", "raw CUDA trace differs from its receipt")
        data = parse(raw)
        need(type(data) is dict and "traceEvents" in data, "trace_schema", "expected the Chrome trace event envelope")
        result = reduce(data["traceEvents"], receipt, max_events=args.max_events)
    except Refusal as error:
        print(json.dumps({"schema": "tensorfold.cuda-duty-attribution-v1", "status": "refused",
                          "reason": error.code, "detail": str(error)}, sort_keys=True))
        return 2
    except (OSError, ValueError, RecursionError, DecimalException) as error:
        print(json.dumps({"schema": "tensorfold.cuda-duty-attribution-v1", "status": "refused",
                          "reason": "invalid_input", "detail": str(error)}, sort_keys=True))
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0
