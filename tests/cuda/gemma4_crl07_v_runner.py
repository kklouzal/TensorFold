"""Private stock-CLI cohort adapter for the three registered crl-07 score arms."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from threading import Lock, current_thread
from types import SimpleNamespace

from gemma4_crl07_final_layer_v import (
    CONTINUATION, CONTEXT, PROMPT, PROMPT_ROWS, SELECTED, SERIAL_EXTENT, FinalLayerVProbe, _score_rows,
    compare_scores, crl07_tokens, frames,
)
from gemma4_v_only_q4_diagnostic import TAPE_SHA256

ROOT = Path(__file__).resolve().parents[2]
ROLES = ("captured-stock", "eager-stock", "raw-v")
TAPE_NAME = "corpus-v2.gemma4.long-diagnostic.tokens.json"
FRESH_EXTENT = 7680
STOCK_ARGV_SHA = "b9af4758feb8633c69fb4d4e1942daf9844206350ec37d51f895d9b3b8f78f04"
SERVE_ARGV_SHA = "f61d401dd7de68b1fd200775a1f0a331348e5f08b673f0de55c9a79e91e435aa"
SUPERVISOR_SHA = "21b3d3b6c6117a211adef29660707f3cca8d2278bc347d5e6dd047ebfb9fc922"
CONFIG_SHA = "6abb41f155e711c197e5169e162d4e1334eef265a4e38eb063a83b30a869e367"
SCORER_SHA = "470f2105ee3661dceb9b50de13eeb172bcd1596146113b0e9aa35ff8ef59c8e7"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def publish(path, value):
    data = canonical(value) + b"\n"
    with path.open("xb") as f:
        f.write(data)
    return sha256(data).hexdigest()


def capture(path, maximum, pin):
    with path.open("rb") as source:
        data = source.read(maximum + 1)
    require(0 < len(data) <= maximum and sha256(data).hexdigest() == pin, f"wrong authorized input {path.name}")
    return data


class TapeRun:
    """Pure validation of the exact stock control-pipe frames of one cold score."""

    def __init__(self, tape):
        self.tape, self.frames = tape, frames()
        self.slot = None
        self.index = 0
        self.journal = []

    @property
    def done(self):
        return self.index == len(self.frames)

    def attach(self, slot, capacity, fresh):
        require(self.slot is None and not self.index and type(slot) is int and 0 <= slot < 17
                and type(capacity) is int and capacity == FRESH_EXTENT and fresh is True,
                "crl-07 requires one actual fresh private 7680-row slot")
        self.slot = slot

    def forward(self, slot, start, rows, flags, ids, *, append, last, score):
        require(self.slot is not None and not self.done, "score prompt appeared without its cold attach")
        frame = self.frames[self.index]
        expected_flags = score | append | (last if frame.end == PROMPT else 0)
        require(frame.prompt and (slot, start, rows, flags) == (self.slot, frame.start, frame.end - frame.start,
                                                               expected_flags)
                and tuple(ids) == self.tape[frame.start:frame.end + 1], "wrong stock prompt score frame")
        return frame

    def serial(self, mode, count, live, reserved, ids, serial_mode):
        require(self.slot is not None and not self.done, "serial score outlived its owned request")
        frame = self.frames[self.index]
        require(not frame.prompt and (mode, count, live, reserved) == (serial_mode, 1, 1, 0)
                and tuple(ids) == (self.slot, frame.start, self.tape[frame.start], 0),
                "wrong frozen C1 serial score frame or full-logit route")
        return frame

    def commit(self, frame, execution):
        require(frame is self.frames[self.index], "stale crl-07 frame commit")
        self.journal.append({"first_pos": frame.start, "rows": frame.end - frame.start, "execution": execution})
        self.index += 1


def score_document(tape, sink):
    rows = _score_rows(tape, sink)

    def row(p):
        result = {"position": p, **rows[p]}
        if p >= PROMPT:
            origin = sink.where[p]
            result["origin"] = list(origin) if isinstance(origin, tuple) else origin
        return result

    return {"prefill": [row(p) for p in range(1, PROMPT + 1)],
            "decode": [row(p) for p in range(PROMPT + 1, len(tape))]}


def role_packets(role, tape, ranks, score_bytes, quality, wire):
    """Join read-once, physically authenticated holder buffers to the normal score wire."""
    require(role in ROLES and len(ranks) == 8 and 0 < len(score_bytes) <= 8 << 20, "incomplete closed score arm")
    expected = [{"first_pos": f.start, "rows": f.end - f.start,
                 "execution": "stock-prompt" if f.prompt else "captured-c1" if role == ROLES[0] else "eager-c1"}
                for f in frames()]
    pids = set()
    slot = ranks[0]["slot"]
    require(type(slot) is int and 0 <= slot < 17, "wrong cold slot receipt")
    for rank, item in enumerate(ranks):
        pid = item["pid"]
        require(type(pid) is int and pid > 0 and pid not in pids and type(item["rank"]) is int
                and (item["rank"], item["role"], item["slot"]) == (rank, role, slot)
                and canonical(item["frames"]) == canonical(expected), "wrong all-eight frame or retirement receipt")
        pids.add(pid)
        require((item["score_sha256"] == sha256(score_bytes).hexdigest()) if rank == 0 else
                (item["score_sha256"] is None and item["witnesses"] == item["memory"] == []),
                "wrong leader-only score owner")
    leader = ranks[0]
    require(len(leader["witnesses"]) == (0 if role == ROLES[0] else len(SELECTED))
            and tuple(row["first_pos"] for row in leader["memory"]) == SELECTED,
            "missing selected rank-zero witness or memory receipts")
    for frame in leader["memory"]:
        for phase in ("before", "after"):
            stats = frame[phase]
            keys = {"driver_free", "driver_total", "allocated", "reserved", "peak_allocated_since_boot", "peak_reserved_since_boot"}
            require(set(stats) == keys and all(type(v) is int and v >= 0 for v in stats.values())
                    and stats["driver_free"] <= stats["driver_total"] and stats["allocated"] <= stats["reserved"]
                    and stats["allocated"] <= stats["peak_allocated_since_boot"]
                    and stats["reserved"] <= stats["peak_reserved_since_boot"], "invalid measured allocator receipt")
    scope = (quality["schema"], quality["version"], quality["backend"], quality["top"], quality["continuation_limit"],
             quality["decode_mode"], quality["tokens_sha256"])
    require(scope == ("tensorfold.quality-run", 1, "tensorfold", 20, 32, "serial", TAPE_SHA256), "wrong original score schema")
    [run] = quality["runs"]
    [doc] = run["documents"]
    scored = {phase: doc[phase] for phase in ("prefill", "decode")}
    prompt_pin = sha256(canonical(tape[:PROMPT])).hexdigest()
    reply_pin = sha256(canonical(tape[PROMPT:])).hexdigest()
    requests = [{"id": "crl-07", "prompt_sha256": prompt_pin, "continuation_sha256": reply_pin,
                 "cached_tokens": 0, "draft": False, "drafted": 0, "accepted": 0}]
    require(doc["id"] == "crl-07" and wire["scorer_sha256"] == SCORER_SHA
            and canonical(wire["requests"]) == canonical(requests)
            and canonical(json.loads(score_bytes)) == canonical(scored), "normal score wire differs from retired score sink")
    require((len(scored["prefill"]), len(scored["decode"])) == (PROMPT, CONTINUATION - 1),
            "wrong original prefill and serial target volumes")
    rows, prompt_rows, where = {}, {}, {}
    for pos, row in enumerate([*scored["prefill"], *scored["decode"]], 1):
        require(type(row["position"]) is int and row["position"] == pos, "wrong score target order")
        value = {key: row[key] for key in ("id", "logprob", "top")}
        if pos < PROMPT:
            prompt_rows[pos] = value
        else:
            rows[pos] = value
            origin = row["origin"]
            where[pos] = tuple(origin) if isinstance(origin, list) else origin
    sink = SimpleNamespace(top=20, reuse=False, prompt=tape[:PROMPT], forced=tape[PROMPT:],
                           prompt_rows=prompt_rows, rows=rows, where=where)
    _score_rows(tape, sink)
    return SimpleNamespace(role=role, score=scored, sink=sink, witnesses=leader["witnesses"])


def stock_pair(captured, eager):
    require((captured.role, eager.role) == ROLES[:2] and canonical(captured.score) == canonical(eager.score),
            "all-packet captured versus observed eager stock parity is required before attribution")


def attribute(tape_path, captured, eager, raw):
    stock_pair(captured, eager)
    require(raw.role == ROLES[2], "missing retired raw-V arm")
    return compare_scores(tape_path, captured.sink, eager.sink, raw.sink,
                          stock_receipts=eager.witnesses, raw_receipts=raw.witnesses)


class RankArm:
    def __init__(self, engine, role, tape_path, backend, graphs, ops, teacher_type, torch):
        self.engine, self.role, self.tape_path = engine, role, tape_path
        self.backend, self.graphs, self.ops, self.teacher_type, self.torch = backend, graphs, ops, teacher_type, torch
        tape = crl07_tokens(tape_path)
        self.run = TapeRun(tape)
        self.backend_run = engine._run
        self.backend_generate = engine.generate
        self.follower_owner = current_thread()
        self.key = (graphs.MODE_SERIAL, 1)
        self.original_shape = engine.shapes[self.key]
        self.eager_shape = self.probe = self.scores = None
        self.receipts = ()
        self.memory = []
        self.lock = Lock()
        self.running = self.requested = False
        require(role in ROLES and (engine.world, engine.expert_tensor_parallel_size, engine.streams,
                                  engine.context_window, engine.prompt_rows, engine.target.alloc, engine.block,
                                  engine.host_per_rank, engine.target.pool.fmt) ==
                (8, 4, 16, CONTEXT, PROMPT_ROWS, SERIAL_EXTENT, 3, 2 << 30, 11)
                and 0 <= engine.rank < 8 and not backend.TRACE and engine.head is not None
                and engine.target.frozen and self.original_shape.graph is not None and self.original_shape.gather_all,
                "wrong stock Q4/TP8/ETP4/DFlash/captured model profile")

    def memory_sample(self):
        cuda = self.torch.cuda
        device = self.engine.target.device
        free, total = cuda.mem_get_info(device)
        return {"driver_free": free, "driver_total": total, "allocated": cuda.memory_allocated(device),
                "reserved": cuda.memory_reserved(device), "peak_allocated_since_boot": cuda.max_memory_allocated(device),
                "peak_reserved_since_boot": cuda.max_memory_reserved(device)}

    def install(self):
        # Post-boot, pre-listener/follow. The scheduler has no submitted work.
        e = self.engine
        role = ROLES.index(self.role)
        local = self.torch.tensor([e.rank, role], dtype=self.torch.int64, device=e.target.device)
        gathered = self.torch.empty((8, 2), dtype=self.torch.int64, device=e.target.device)
        e.comm.all_gather(local, gathered)
        require(gathered.tolist() == [[rank, role] for rank in range(8)], "all-eight crl-07 arm agreement failed")
        e._run = self.dispatch
        if e.rank == 0:
            e.generate = self.generate

    def generate(self, prompt, count, sampling, on_tokens, *args, **kwargs):
        sink = kwargs.get("probabilities")
        scoring = type(sink) is self.teacher_type
        with self.lock:
            require(not self.running and not self.requested, "only one exclusive cold crl-07 score is allowed")
            if scoring:
                require(not args and kwargs.get("draft") is False and kwargs.get("stop_eos") is False
                        and tuple(prompt) == self.run.tape[:PROMPT] and count == CONTINUATION
                        and tuple(sink.forced) == self.run.tape[PROMPT:] and sink.top == 20 and sink.reuse is False,
                        "wrong frozen cap32/top20 teacher-forced score request")
                self.requested = True
            self.running = True
        try:
            result = self.backend_generate(prompt, count, sampling, on_tokens, *args, **kwargs)
            if scoring:
                require(self.run.done and all(type(result.get(k)) is int and result[k] == 0
                                              for k in ("cached", "drafted", "accepted")),
                        "frozen score did not complete cold and serial")
                self.scores = score_document(self.run.tape, sink)
            return result
        finally:
            with self.lock:
                self.running = False

    def dispatch(self, op, a, b, c, d, ids):
        e, ops, control = self.engine, self.ops, self.run
        owner = e.scheduler.thread if e.rank == 0 else self.follower_owner
        require(current_thread() is owner, "crl-07 control frame escaped its normal rank owner")
        args = op, a, b, c, d, ids
        if op == ops.OP_ATTACH and b == FRESH_EXTENT:
            require(control.slot is None and not ids and (c, d) == (0, 0)
                    and 0 <= a < min(17, e.pad) and e.target.pool.capacity[a] != b,
                    "stale or reused crl-07 full history")
            result = self.backend_run(*args)
            control.attach(a, b, e.target.pool.capacity[a] == b and e.target.pool.full[a] is not None)
            if e.rank == 0 and self.role != ROLES[0]:
                self.probe = FinalLayerVProbe(e.target, self.tape_path, a, inject_raw_v=self.role == ROLES[2])
            return result
        if op == ops.OP_FORWARD and (d & self.backend.F_SCORE or control.slot is not None):
            frame = control.forward(a, b, c, d, ids, append=self.backend.F_APPEND, last=self.backend.F_LOGITS_LAST,
                                    score=self.backend.F_SCORE)
            execution = "stock-prompt"
        elif op == ops.OP_BATCH and control.slot is not None:
            frame = control.serial(a, b, c, d, ids, self.graphs.MODE_SERIAL)
            execution = "captured-c1" if self.role == ROLES[0] else "eager-c1"
        else:
            if control.slot is not None and not control.done:
                allowed = (ops.OP_SNAP, ops.OP_DROP, ops.OP_HSPILL)
                require(op in allowed, "unexpected operation while the cold score owns its slot")
            return self.backend_run(*args)

        stock_layers = e.target.layers
        require(e.shapes[self.key] is self.original_shape, "captured C1 owner changed")
        observe_memory = e.rank == 0 and frame.selected
        before = self.memory_sample() if observe_memory else None
        if self.probe is not None:
            e.target.layers = self.probe.layers
        try:
            if execution == "eager-c1":
                if self.eager_shape is None:
                    self.eager_shape = self.graphs.Shape(e, *self.key)
                    require(self.eager_shape.lay is not self.original_shape.lay and self.eager_shape.gather_all
                            and self.eager_shape.ids.data_ptr() != self.original_shape.ids.data_ptr()
                            and self.eager_shape.lay.dev.data_ptr() != self.original_shape.lay.dev.data_ptr()
                            and self.eager_shape.graph is None, "invalid independent eager C1 shape")
                e.shapes[self.key] = self.eager_shape
            result = self.backend_run(*args)
        finally:
            e.shapes[self.key] = self.original_shape
            e.target.layers = stock_layers
        control.commit(frame, execution)
        if observe_memory:
            self.memory.append({"first_pos": frame.start, "before": before, "after": self.memory_sample()})
        if control.done and self.probe is not None:
            self.receipts = self.probe.finish()
        return result

    def retire(self, directory):
        e = self.engine
        require(e._closed and e.scheduler is None and self.run.done and e.shapes[self.key] is self.original_shape,
                "crl-07 rank did not retire cleanly through the original CLI")
        score = None
        if e.rank == 0:
            require(self.scores is not None and self.requested and not self.running, "missing retired leader score")
            require(len(self.receipts) == (0 if self.role == ROLES[0] else len(SELECTED)), "wrong witness roster")
            score = publish(directory / "score.json", self.scores)
        publish(directory / f"rank-{e.rank}.json", {"role": self.role, "rank": e.rank, "pid": os.getpid(),
                "slot": self.run.slot, "frames": self.run.journal, "witnesses": self.receipts, "memory": self.memory,
                "score_sha256": score})


def rank_arguments(argv):
    require(len(argv) >= 9, "missing stock serve arguments")
    tail, suffix = argv[:-8], argv[-8:]
    rank = suffix[3]
    require(suffix == ["--tp", "8", "--rank", rank, "--master", "127.0.0.1", "--master-port", "29770"]
            and rank in tuple(map(str, range(8))) and sha256(canonical(tail)).hexdigest() == SERVE_ARGV_SHA,
            "rank did not inherit the exact stock serve vector")
    return int(rank)


def rank_main(role, tape_path, directory, argv):
    rank = rank_arguments(argv)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == str(rank) and os.environ.get("TENSORFOLD_PRIVATE_SCORE") == "1",
            "rank did not inherit the original device and private score environment")
    capture(Path(argv[0]) / "config.json", 65536, CONFIG_SHA)
    import torch
    from tensorfold import cli, cleanup
    from tensorfold.cuda.cohort import notify_failure
    from tensorfold.engine.probabilities import TeacherForcing
    from tensorfold.families import gemma4
    from tensorfold.families.gemma4.sm70 import engine, graphs, ops

    original = gemma4.cuda_engine
    controller = None

    def factory(*args, **kwargs):
        nonlocal controller
        require(controller is None, "private rank already acquired an engine")
        created = original(*args, **kwargs)
        try:
            controller = RankArm(created, role, tape_path, engine, graphs, ops, TeacherForcing, torch)
            controller.install()
        except BaseException as primary:
            try:
                notify_failure()
            except BaseException as notification:
                primary.add_note(f"cohort failure notification failed: {notification}")
            cleanup.rollback(created, primary, created.close)
        return created

    gemma4.cuda_engine = factory
    try:
        result = cli.main(["serve", *argv])
    finally:
        gemma4.cuda_engine = original
    if result == 0:
        require(controller is not None, "normal CLI did not acquire the Gemma rank")
        controller.retire(directory)
    return result


def launch(role, tape_path, directory, frozen_argv):
    """Keep the normal TP supervisor and all registered serving arguments."""
    require(role in ROLES and tape_path.name == TAPE_NAME and directory == directory.resolve(strict=True)
            and directory.is_dir() and not any(directory.iterdir()), "invalid private role or occupied writer directory")
    crl07_tokens(tape_path)
    require(sha256(canonical(frozen_argv)).hexdigest() == STOCK_ARGV_SHA, "wrong frozen TP launcher")
    path = ROOT / "tools/launch_cuda_tp.py"
    supervisor = {"__name__": "private_crl07_supervisor", "__file__": str(path)}
    exec(compile(capture(path, 65536, SUPERVISOR_SHA), str(path), "exec"), supervisor)
    return supervisor["main"](frozen_argv[2:], _command_prefix=(sys.executable, "-B", str(Path(__file__).resolve()),
                             "rank", role, str(tape_path), str(directory)))


if __name__ == "__main__":
    action, role, tape, out, *extra = sys.argv[1:]
    require(role in ROLES, "unknown registered score arm")
    if action == "rank":
        raise SystemExit(rank_main(role, Path(tape), Path(out), extra))
    require(action == "launch" and len(extra) == 2 and re.fullmatch(r"[0-9a-f]{64}", extra[1]),
            "expected sealed role plan and digest")
    raw = capture(Path(extra[0]), 65536, extra[1])
    raise SystemExit(launch(role, Path(tape), Path(out), json.loads(raw)["server_argv"]))
