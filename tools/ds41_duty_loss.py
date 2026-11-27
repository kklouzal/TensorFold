"""Verify the retired TP8 duty actor's sealed pinned-SDK loss log.

The physical holder must build and independently authenticate the authority
from its actual retired actor, inspected environment/immutable config mount,
raw trace and command artifacts, and bounded unrotated combined log. Passing a
self-authored receipt does not establish that a GPU capture occurred.
"""
from hashlib import sha256
import os
from pathlib import PurePosixPath
import re
from stat import S_ISREG

if __package__:
    from .ds41_profile_duty import MAX_RECEIPT_BYTES, integer, need, parse, read_bytes
    from .v100_scheduler_diagnostic import CHUNK, KINETO_CONFIG_TEXT, LOSS_MARKERS, SDK_GIT
else:
    from ds41_profile_duty import MAX_RECEIPT_BYTES, integer, need, parse, read_bytes
    from v100_scheduler_diagnostic import CHUNK, KINETO_CONFIG_TEXT, LOSS_MARKERS, SDK_GIT


SCHEMA = "tensorfold.ds41.duty-loss-authority-v1"
CONFIG_MESSAGE = b"Detected base config change"
CONFIG = re.compile(
    rb"VERBOSE:[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2} "
    rb"([1-9][0-9]{0,18}):[1-9][0-9]{0,18} ConfigLoader\.cpp:211\] Detected base config change\n"
)
MARKER = re.compile(
    rb"DUTY_PROFILER_(START|STOP|CLOSED) capture=([A-Za-z0-9_-]{1,64}) "
    rb"rank=([0-7]) pid=([1-9][0-9]{0,18}) tid=([1-9][0-9]{0,18})(?: trace_bytes=([1-9][0-9]{0,18}))?\n"
)
LOSS = tuple(marker.encode() for marker in LOSS_MARKERS) + (
    b"bufferCompleted called with unknown buffer",
)
PHASES = (b"START", b"STOP", b"CLOSED")


def hash_word(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def typed(value):
    need(type(value) is dict and set(value) == {"schema", "capture", "actor", "runtime", "config", "log", "ranks"}
         and value["schema"] == SCHEMA and type(value["capture"]) is str
         and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value["capture"]),
         "loss_authority", "invalid pinned duty capture authority")
    actor, runtime, config, log, ranks = (value[name] for name in ("actor", "runtime", "config", "log", "ranks"))
    need(type(actor) is dict and set(actor) == {"id", "exit", "retired", "complete_log"}
         and hash_word(actor["id"]) and type(actor["exit"]) is int and actor["exit"] == 0
         and actor["retired"] is True and actor["complete_log"] is True,
         "loss_authority", "missing actual owned successful retirement or complete log")
    need(type(runtime) is dict and runtime == {"torch_git": SDK_GIT, "cuda": "12.9"},
         "loss_authority", "native loss parser requires the pinned Kineto SDK")
    need(type(config) is dict and set(config) == {"path", "readonly", "sha256", "env"}
         and type(config["path"]) is str and config["readonly"] is True
         and config["sha256"] == sha256(KINETO_CONFIG_TEXT.encode()).hexdigest(),
         "loss_authority", "actor did not authenticate exact read-only verbosity config bytes")
    path = PurePosixPath(config["path"])
    need(path.root == "/" and str(path) == config["path"] and len(path.parts) > 1
         and ".." not in path.parts and "\0" not in config["path"]
         and type(config["env"]) is dict and config["env"] == {"KINETO_CONFIG": str(path), "KINETO_LOG_LEVEL": "0"},
         "loss_authority", "wrong actor Kineto configuration environment")
    need(type(log) is dict and set(log) == {"bytes", "sha256"} and integer(log["bytes"], 1)
         and hash_word(log["sha256"]), "loss_authority", "unsealed combined native log")
    need(type(ranks) is list and len(ranks) == 8, "loss_authority", "expected exact TP8 worker inventory")
    for rank, row in enumerate(ranks):
        need(type(row) is dict and set(row) == {"rank", "pid", "tid", "trace_bytes", "trace_sha256", "commands_sha256"}
             and type(row["rank"]) is int and row["rank"] == rank
             and integer(row["pid"], 1) and integer(row["tid"], 1) and integer(row["trace_bytes"], 1)
             and hash_word(row["trace_sha256"]) and hash_word(row["commands_sha256"]),
             "loss_authority", "invalid ordered rank process/trace inventory")
    need(len({r["pid"] for r in ranks}) == 8, "loss_authority", "overlapping native worker process identities")
    return value


def line_loses_activity(line):
    return (any(marker in line for marker in LOSS)
            or b"Dropped" in line and b"activity records" in line
            or b"failed with error" in line and (b"function cupti" in line or b" CuptiActivityApi.cpp:" in line))


def scan(stream, authority):
    workers = {row["pid"]: row for row in authority["ranks"]}
    capture = authority["capture"].encode()
    config_ready = set()
    phase_count = dict.fromkeys(workers, 0)
    whole = sha256()
    consumed = 0
    while line := stream.readline(CHUNK + 1):
        consumed += len(line)
        need(len(line) <= CHUNK and line.endswith(b"\n") and consumed <= authority["log"]["bytes"],
             "native_log_extent", "native log line is malformed, truncated, or beyond its sealed extent")
        whole.update(line)
        need(not line_loses_activity(line), "native_activity_loss", "pinned Kineto reports compromised activity coverage")
        if CONFIG_MESSAGE in line:
            match = CONFIG.fullmatch(line)
            need(match is not None, "native_config", "malformed or foreign Kineto configuration acknowledgment")
            pid = int(match[1])
            # The config loader is a different thread. Only its process ID
            # must match. The three scope markers require the real worker TID.
            need(pid in workers and pid not in config_ready and phase_count[pid] == 0,
                 "native_config", "foreign, duplicate or late configuration acknowledgment")
            config_ready.add(pid)
        if b"DUTY_PROFILER_" in line:
            match = MARKER.fullmatch(line)
            need(match is not None, "native_marker", "malformed or interleaved duty marker")
            phase, actual_capture, rank, pid, tid, count = match.groups()
            worker = workers.get(int(pid))
            need(worker is not None and actual_capture == capture and int(rank) == worker["rank"]
                 and int(tid) == worker["tid"], "native_marker", "foreign duty capture, rank or worker")
            owner = worker["pid"]
            index = phase_count[owner]
            need(owner in config_ready and index < len(PHASES) and phase == PHASES[index],
                 "native_marker", "missing config, repeated or out-of-order duty phase")
            need((count is None and phase != b"CLOSED") or
                 (phase == b"CLOSED" and count is not None and int(count) == worker["trace_bytes"]),
                 "native_marker", "CLOSED does not certify the actual sealed trace extent")
            phase_count[owner] += 1
    need(consumed == authority["log"]["bytes"] and whole.hexdigest() == authority["log"]["sha256"],
         "native_log_identity", "combined native log does not match its exact authority")
    need(config_ready == workers.keys() and all(n == len(PHASES) for n in phase_count.values()),
         "native_log_coverage", "one or more actual TP8 workers lack the full duty log lifecycle")


def verify_loss_log(log, authority_path, *, authority_sha256, max_bytes):
    """Read a retired actor's bounded merged stderr/stdout log exactly once."""
    need(hash_word(authority_sha256) and integer(max_bytes, 1),
         "loss_authority", "independent authority pin and log grant are required")
    body = read_bytes(authority_path, MAX_RECEIPT_BYTES)
    need(sha256(body).hexdigest() == authority_sha256, "loss_authority", "actor authority differs from its pin")
    authority = typed(parse(body))

    def opener(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    with open(log, "rb", opener=opener) as stream:
        info = os.fstat(stream.fileno())
        need(S_ISREG(info.st_mode) and info.st_size == authority["log"]["bytes"] <= max_bytes,
             "native_log_extent", "native log differs from its sealed extent or grant")
        scan(stream, authority)

    return {"schema": "tensorfold.ds41.duty-loss-log-v1", "capture": authority["capture"],
            "actor_id": authority["actor"]["id"], "authority_sha256": authority_sha256,
            "log_sha256": authority["log"]["sha256"], "dropped_activity_records": 0,
            "ranks": authority["ranks"], "scope": "pinned retired-actor loss log only; no trace attribution claim"}
