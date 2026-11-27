"""Private same-worker mixed-duty command capture for DeepSeek V4.1 TP8.

Install in a captured serving holder before warmup. Supply one Scope to
all eight ranks and a separate empty output directory and headroom callback
to each Kineto backend. After the original C1 warmup closes, arm the leader
with that receipt's SHA-256. The first cold newcomer STEP with all sixteen
frozen incumbents starts this short capture. This tool sends private controls
only within a holder that has installed it on every physical rank.

The raw sidecars are consensus inputs only. After owned actor retirement the
holder must authenticate the exported trace, exact physical rank/device and
positive SDK configuration plus actual loss coverage before writing any
offline cuda-duty-rank-v1 receipt. Start/stop synchronization, staging and
trace export make this unsuitable for headline timing. A cancelled split
closes as incomplete before its original cancellation frame. If the holder
reaches ordinary server close with no later observed dispatch, there is no
completed capture or positive loss receipt.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
import os
import re
import struct
import sys
from threading import Lock, get_native_id
from time import monotonic

if __package__:
    from .ds41_profile_duty import PREFIX
    from .v100_scheduler_diagnostic import TraceStorage, native_cuda_activity, profiler, require_cuda_activity
else:
    from ds41_profile_duty import PREFIX
    from v100_scheduler_diagnostic import TraceStorage, native_cuda_activity, profiler, require_cuda_activity


START, STOP, TAG = 900, 901, 905
ACK = struct.Struct("<2sBB")
NAMES = ("decode", "prefill", "other")
STOCK = "2438d9ac6984c6ccc109e86e55d424d627defb3a"
SHARE = "de69cd109f9bbf272bda5b8e1bbe52057ae6e477"
MAX_COMMANDS = 24
ENGINE_PATH = "families/deepseek_v4/cuda/engine.py"
ENGINE_SHA = {
    STOCK: "9236ee63b304b2cbe9578d8c4b9950bfdea0b81da85b83eca3c073485c7e6f75",
    SHARE: "ae6c518a8d2f7351ab26d960415895b63ee04428c21368e4bd76f766ed0516e8",
}
DEPENDENCIES = {
    "families/deepseek_v4/cuda/graphs.py": "a92b9fd6d3cb5c9e050024c50cc314eec1c8383b3253d9c82a3b7006cedeb4f7",
    "families/deepseek_v4/cuda/round_sampling.py": "bcd2bdea89d26520a551f07415f0941c9115575f5af10cca6f3b53474aaf7e32",
    "cuda/scheduler.py": "a8a90a5db01426900e09d50529dd4ae6b79d440decf1c7e9ca6a7261c2e39163",
}


def need(ok, description):
    if not ok:
        raise RuntimeError(description)


def token_sha(ids):
    return sha256(",".join(map(str, ids)).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Scope:
    capture: str
    newcomer: str
    incumbents: tuple
    commands: int
    timeout_s: int
    require_ahead: bool = False

    def __post_init__(self):
        need(type(self.capture) is str and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.capture),
             "bad duty capture identity")
        need(type(self.incumbents) is tuple and len(self.incumbents) == 16
             and all(type(v) is str and re.fullmatch(r"[0-9a-f]{64}", v)
                     for v in (self.newcomer, *self.incumbents))
             and len(set((self.newcomer, *self.incumbents))) == 17, "expected exact DeepSeek 16+1 tape hashes")
        need(type(self.commands) is int and 4 <= self.commands <= MAX_COMMANDS
             and type(self.timeout_s) is int and 1 <= self.timeout_s <= 30
             and type(self.require_ahead) is bool, "unbounded mixed duty sample")


def entries(a, b, c, ids):
    need(type(a) is int and 1 <= a <= 32 and type(b) is int and 1 <= b <= 8192
         and type(c) is int and 0 <= c <= b and len(ids) == 3 * a + b + c,
         "bad native STEP wire extent")
    data = [list(ids[j:j + 3]) for j in range(0, 3 * a, 3)]
    need(len({slot for slot, _, _ in data}) == a
         and all(0 <= slot < 64 and start >= 0 and count > 0 for slot, start, count in data)
         and sum(count for _, _, count in data) == b, "bad native STEP slots/positions")
    return data


class Kineto:
    """Owned physical implementation. Callbacks always execute on the rank owner."""

    def __init__(self, directory, grants, headroom):
        self.directory, self.grants, self.headroom = Path(directory), grants, headroom
        self.trace = self.capture = None

    def bind(self, scope, rank):
        need(self.capture is None, "native marker capture already bound")
        self.capture, self.rank = scope.capture, rank

    def start(self):
        import torch

        need(self.capture is not None, "missing physical rank capture identity")
        self.owner = get_native_id()
        self.before = self.headroom()
        self.storage = TraceStorage(self.directory, self.grants.disk_bytes)
        # Boundary fence only. Never use these times to measure production pacing.
        torch.cuda.synchronize()
        self.trace = profiler(torch, self.grants)
        self.trace.start()
        self.marker("start")

    def span(self, name):
        import torch

        need(self.owner == get_native_id() and self.trace is not None, "foreign profiling thread")
        return torch.profiler.record_function(name)

    def finish(self, report):
        import torch

        need(self.owner == get_native_id() and self.trace is not None, "foreign profiling stop")
        self.marker("stop")
        torch.cuda.synchronize()
        self.trace.stop()
        report["cuda_activity"] = require_cuda_activity(native_cuda_activity(self.trace))
        report["headroom"] = {"before": self.before, "after": self.headroom()}
        report["trace_bytes"] = self.storage.export("trace.json", self.trace)
        # Intentionally do not assert zero drops; the independent native log
        # and offline profiler coverage gates must complete after retirement.
        self.storage.write_json("commands.json", report)
        self.trace = None
        self.marker("closed", trace_bytes=report["trace_bytes"])

    def marker(self, phase, *, trace_bytes=None):
        suffix = "" if trace_bytes is None else f" trace_bytes={trace_bytes}"
        record = (f"DUTY_PROFILER_{phase.upper()} capture={self.capture} rank={self.rank} "
                  f"pid={os.getpid()} tid={self.owner}{suffix}\n").encode()
        need(os.write(2, record) == len(record), "native profiler phase receipt was not published")


class Worker:
    def __init__(self, engine, constants, scope, backend):
        self.engine, self.constants, self.scope, self.backend = engine, constants, scope, backend
        if isinstance(backend, Kineto):
            backend.bind(scope, engine.rank)
        self.original = engine._run
        self.active = self.used = False
        self.owner = self.backlog = self.warmup = self.next_tag = None
        self.rows = []

    def ack(self, op, marker):
        if self.engine.rank:
            self.engine.pipes.acknowledge(ACK.pack(b"DU", op, marker))

    def run(self, op, a, b, c, d, ids):
        if op == START:
            need(not self.active and not self.used and (a, b, c, d, ids) == (0, 0, 0, 0, []),
                 "invalid or repeated duty START")
            self.owner = get_native_id()
            self.backend.start()
            self.active = self.used = True
            self.ack(0, 0)
            return None
        if not self.active:
            need(op not in (TAG, STOP), "duty control outside its owned capture")
            return self.original(op, a, b, c, d, ids)
        need(self.owner == get_native_id(), "native duty command submitted on a foreign worker")
        if op == STOP:
            need(self.next_tag is None and (a, c, d, ids) == (len(self.rows), 0, 0, [])
                 and type(b) is int and b in (0, 1), "invalid duty STOP or missing tagged kernel command")
            need(not b or len(self.rows) == self.scope.commands, "duty STOP requested success before the command bound")
            report = self.report(bool(b))
            self.backend.finish(report)
            self.active = False
            self.ack(1, b)
            return None
        if op == TAG:
            need(self.next_tag is None and a == len(self.rows) < self.scope.commands
                 and b in range(len(NAMES)) and c not in (START, STOP, TAG)
                 and d == 0 and len(ids) == 4, "invalid or duplicate duty command tag")
            self.next_tag = (a, NAMES[b], c, *ids)
            return None
        need(self.next_tag is not None, "missing rank-zero duty command ownership tag")
        seq, kind, *expected = self.next_tag
        need(tuple(expected) == (op, a, b, c, d), "native command differs from its ordered tagged dispatch")
        self.next_tag = None
        const = self.constants
        meta = {"op": op, "header": [a, b, c, d], "kind": kind, "sequence": seq,
                "payload_sha256": token_sha(ids)}
        if op == const.OP_STEP:
            meta["entries"] = entries(a, b, c, ids)
            meta["ahead"] = bool(d & const.F_AHEAD)
            need(not meta["ahead"] or kind == "decode", "F_AHEAD outside native decode")
        if meta.get("ahead"):
            previous = self.engine.graphs.last
            need(previous is not None and previous[1] == a, "F_AHEAD lost its previous native graph")
            meta["ahead_from_key"] = [previous[0].count, previous[0].index_context]
        if op == const.OP_LAYERS:
            need(kind == "prefill" and a > 0 and self.engine.part is not None, "lost/cancelled held prefill")
        # Observe the actual graph provider call, rather than an inferred
        # shape or the old Graphs.last value from a prior operation.
        graphs = self.engine.graphs if op == const.OP_STEP else None
        called = []
        with self.graph_call(graphs, called):
            value = self.observe(f"{PREFIX}{self.scope.capture}:{seq}", op, a, b, c, d, ids)
        need(len(called) <= 1 and (kind != "decode" or len(called) == 1),
             "expected exactly the real captured decode replay")
        meta["graph_key"] = called[0] if called else None
        if op in (const.OP_STEP, const.OP_LAYERS):
            meta["paused_after"] = self.engine.part is not None
        self.rows.append(meta)
        return value

    def observe(self, label, *args):
        primary = None
        try:
            with self.backend.span(label):
                try:
                    return self.original(*args)
                except BaseException as error:
                    primary = error
                    raise
        except BaseException as error:
            if primary is not None and error is not primary:
                raise primary from error
            raise

    @contextmanager
    def graph_call(self, graphs, called):
        if graphs is None:
            yield
            return
        need("run" not in vars(graphs), "foreign native Graphs.run observer")
        original = graphs.run

        def observed(rows, *args, **kwargs):
            bucket = graphs.bucket(len(rows))
            key = (bucket, graphs.index_class(bucket, rows))
            shape = graphs.shapes[key]
            need(shape.graph is not None and "run" not in vars(shape), "native graph shape unavailable")
            run = shape.run

            def mark():
                value = run()
                called.append(list(key))
                return value

            shape.run = mark
            try:
                return original(rows, *args, **kwargs)
            finally:
                del shape.run

        graphs.run = observed
        try:
            yield
        finally:
            del graphs.run

    def report(self, requested_complete):
        report = {"schema": "tensorfold.ds41.duty-rank-raw-v1", "capture": self.scope.capture,
                "rank": self.engine.rank, "pid": os.getpid(), "tid": self.owner,
                "window_complete": requested_complete, "raw_commands": self.rows,
                "commands": [{"sequence": row["sequence"], "kind": row["kind"],
                              "graph": row["graph_key"] is not None,
                              "requires_activity": row["kind"] != "other"} for row in self.rows]}
        if self.engine.rank == 0:
            report.update(backlog=self.backlog, warmup=self.warmup)
        return report


class Leader:
    def __init__(self, engine, constants, scope, worker):
        self.engine, self.constants, self.scope, self.worker = engine, constants, scope, worker
        self.original = engine.announce
        self.lock = Lock()
        self.pending = self.deadline = self.thread = self.kind = None
        self.requested = self.active = False

    def arm(self, warmup_sha256):
        """Publish from the private holder, after its authenticated C1 warmup."""
        need(type(warmup_sha256) is str and re.fullmatch(r"[0-9a-f]{64}", warmup_sha256),
             "missing immutable original warmup receipt")

        def publish():
            with self.lock:
                need(not self.requested and self.thread is not None, "duty capture already armed or no owner warmup")
                self.pending = monotonic() + self.scope.timeout_s
                self.requested = True
                self.worker.warmup = warmup_sha256
        return self.engine.scheduler.request_runtime(publish)

    def bind(self):
        decoder = self.engine.decoder
        for name in ("_fill", "_launch", "_launch_ahead"):
            original = getattr(decoder, name)
            owner = "prefill" if name == "_fill" else "decode"
            setattr(decoder, name, self.wrap(original, owner))

    def wrap(self, original, kind):
        def run(*args, **kwargs):
            with self.lock:
                pending = self.pending is not None
            if not self.active and not (pending and kind == "prefill"):
                return original(*args, **kwargs)
            need(self.kind is None, "nested mixed scheduler command owner")
            self.kind = kind
            try:
                return original(*args, **kwargs)
            finally:
                self.kind = None
        return run

    def participants(self):
        decoder = self.engine.decoder
        live = [s for s in decoder.streams.values() if not s.done]
        filling = decoder.filling
        if decoder.split is not None:
            prompt = decoder.split[0]
        elif filling:
            prompt = next((s for s in filling if not s.background), filling[0])
        else:
            prompt = None
        return live, prompt

    def maybe_start(self, a, b, c, ids):
        with self.lock:
            pending = self.pending
            if pending is None:
                return
            if monotonic() > pending:
                self.pending = None
                return
        need(self.thread == get_native_id(), "mixed profiler intent consumed by a foreign scheduler worker")
        live, prompt = self.participants()
        if (len(live) != len(self.scope.incumbents) or prompt is None or prompt.done
                or token_sha(prompt.prompt) != self.scope.newcomer):
            return
        if a != 1 or entries(a, b, c, ids)[0][:2] != [prompt.slot, 0]:
            return
        incumbents = {token_sha(s.prompt): s for s in live}
        if incumbents.keys() != set(self.scope.incumbents):
            return
        need(len({s.slot for s in (*live, prompt)}) == 17, "shared or missing mixed slot identity")
        self.incumbents = tuple(live)
        self.newcomer = prompt
        self.worker.backlog = {"incumbents": [[key, incumbents[key].sid, incumbents[key].slot]
                                              for key in self.scope.incumbents],
                               "newcomer": [self.scope.newcomer, prompt.sid, prompt.slot]}
        with self.lock:
            self.pending = None
        self.control(START, 0, 0)
        self.active = True
        self.deadline = monotonic() + self.scope.timeout_s

    def control(self, op, count, complete):
        self.original(op, count, complete, 0, 0, ())
        reply = self.engine.pipes.acknowledgments(timeout_s=15)
        expected = ACK.pack(b"DU", int(op == STOP), complete)
        need(len(reply) == self.engine.world - 1 and all(item == expected for item in reply), "duty rank ACK mismatch")

    def owned_backlog(self):
        live, prompt = self.participants()
        return (prompt is self.newcomer and not prompt.done and len(live) == len(self.incumbents)
                and all(a is b for a, b in zip(live, self.incumbents, strict=True)))

    def announce(self, op, a=0, b=0, c=0, d=0, ids=()):
        const = self.constants
        if op == const.OP_STEP:
            if self.thread is None:
                self.thread = get_native_id()
            if not self.active and self.kind == "prefill":
                self.maybe_start(a, b, c, ids)
        if self.active:
            need(self.thread == get_native_id(), "foreign ranked dispatch during duty capture")
            # Decoder.cancel clears split before dispatching the drop;
            # the newcomer can still be filling when that command arrives.
            cancelled_split = op == const.OP_LAYERS and a < 0
            if cancelled_split or monotonic() > self.deadline or not self.owned_backlog():
                self.stop(False)
        if not self.active:
            return self.original(op, a, b, c, d, ids)
        classified = self.kind if op in (const.OP_STEP, const.OP_LAYERS) else "other"
        need(classified in NAMES and (op != const.OP_LAYERS or classified == "prefill"),
             "missing actual scheduler dispatch ownership")
        if op == const.OP_STEP:
            need(not d & (const.F_SCORE | const.F_IMAGE), "diagnostic scope excludes score and image STEP")
            valid = entries(a, b, c, ids)
            if classified == "prefill":
                need(a == 1 and valid[0][0] == self.newcomer.slot, "mixed prefill stepped a foreign slot")
            else:
                need(d & const.F_COMPACT and d & 65535 == 0 and a == b == c == len(self.incumbents)
                     and [row[0] for row in valid] == [s.slot for s in self.incumbents],
                     "mixed decode did not submit the complete original cohort in order")
        if op == const.OP_LAYERS:
            need(a > 0 and self.engine.decoder.split is not None
                 and self.engine.decoder.split[0] is self.newcomer, "foreign or cancelled split prefill")
        self.original(TAG, len(self.worker.rows), NAMES.index(classified), op, 0, (a, b, c, d))
        # A poisoned native forward prevents further profiler operations. The
        # surrounding holder retains the primary failure and retires the cohort.
        result = self.original(op, a, b, c, d, ids)
        if len(self.worker.rows) == self.scope.commands:
            rows = self.worker.rows
            complete = (rows[0]["kind"] != "other" and rows[-1]["kind"] != "other"
                        and any(row["kind"] == "decode" for row in rows)
                        and any(row["op"] == const.OP_STEP and row["kind"] == "prefill" and row["paused_after"]
                                for row in rows)
                        and any(row["op"] == const.OP_LAYERS for row in rows)
                        and (not self.scope.require_ahead or any(row.get("ahead") for row in rows)))
            self.stop(complete)
        return result

    def stop(self, complete):
        self.control(STOP, len(self.worker.rows), int(complete))
        self.active = False


def consensus(reports):
    """Confirm all eight raw worker command sidecars describe the same wire.

    This is an ownership gate. Dropped activity, export identity and graph
    correlation remain independently required by the physical holder.
    """
    need(type(reports) is list and len(reports) == 8 and all(
        type(r) is dict and type(r.get("rank")) is int and type(r.get("pid")) is int and r["pid"] > 0
        and type(r.get("tid")) is int and r["tid"] > 0 for r in reports)
         and {r["rank"] for r in reports} == set(range(8))
         and len({r["pid"] for r in reports}) == 8, "missing physical TP8 workers")
    leader, = (r for r in reports if r["rank"] == 0)
    need(leader.get("backlog") is not None and leader.get("warmup") is not None,
         "rank zero omitted scoped backlog/warmup proof")
    for row in reports:
        need(row["schema"] == "tensorfold.ds41.duty-rank-raw-v1" and row["window_complete"] is True
             and all(row.get(key) is not None and row[key] == leader.get(key)
                     for key in ("capture", "commands", "raw_commands")),
             "rank command scope is incomplete or physically differs")
    return {"capture": leader["capture"], "ranks": 8, "commands": len(leader["commands"]),
            "native_loss_verified": False}


def verify_source(root, source_revision, engine, constants):
    need(source_revision in ENGINE_SHA and Path(root).is_absolute(), "unapproved mixed duty source")
    root = Path(root)
    need(root == root.resolve(strict=True) and os.statvfs(root).f_flag & os.ST_RDONLY,
         "mixed duty requires the exact read-only mounted package root")
    need(Path(constants.__file__) == root / ENGINE_PATH, "wrong actual mixed engine module origin")
    graph_module = sys.modules[type(engine.graphs).__module__]
    need(Path(graph_module.__file__) == root / "families/deepseek_v4/cuda/graphs.py",
         "wrong actual mixed graph module origin")
    for path, digest in ({ENGINE_PATH: ENGINE_SHA[source_revision]} | DEPENDENCIES).items():
        leaf = root / path
        need(leaf.resolve(strict=True) == leaf and leaf.is_file(), "foreign owner source file")
        with leaf.open("rb") as stream:
            need(file_digest(stream, "sha256").hexdigest() == digest, f"wrong native owner source file {path}")


def install(engine, constants, scope, backend, *, source_revision, source_root):
    """Call only from the holder's exact authenticated rank launcher."""
    need(source_revision in (STOCK, SHARE) and type(engine) is constants.DS41Engine
         and engine.world == 8 and type(scope) is Scope and not hasattr(engine, "_duty_capture_owner")
         and "announce" not in vars(engine) and "_run" not in vars(engine),
         "wrong source, cohort or existing private capture binding")
    verify_source(source_root, source_revision, engine, constants)
    worker = Worker(engine, constants, scope, backend)
    engine._duty_capture_owner = worker
    engine._run = worker.run
    if engine.rank:
        return None
    leader = Leader(engine, constants, scope, worker)
    engine.announce = leader.announce
    leader.bind()
    return leader
