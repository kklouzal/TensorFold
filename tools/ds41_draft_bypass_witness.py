"""Private streamed correctness diagnostic for DeepSeek's width-eight DSpark bypass."""

import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import urllib.request
from urllib.parse import urlsplit

from . import matrix_benchmark as matrix
from . import openai_protocol as protocol
from .benchmark_output import write_json


WIDTH = 8
PROMPT_TOKENS = 8192
VOCAB_SIZE = 129_280  # DeepSeek-V4.1 CUDA target and DSpark FT bundle
INCUMBENT_TOKENS = 2048
PEER_TOKENS = 48
DEADLINE_S = 240
POLL_S = 0.075
HTTP_TIMEOUT_S = 45
DEFAULT_PROFILE = "adaptive-32"
PROFILES = {
    DEFAULT_PROFILE: (32, 5, frozenset({"1", "2", "3", "4", "5"})),
    "adaptive-16": (16, 5, frozenset({"1", "2", "3", "4", "5"})),
    "fixed-d4-16": (16, 4, frozenset({"1", "2"})),
}


def requests_for(plan_path, corpus_path, mode, model):
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    if (plan["schema"] != matrix.PLAN_SCHEMA or plan["version"] != 1
            or plan["render"] != "TensorFold DeepSeek-V4.1 native chat encoder, enable_thinking=False"):
        raise ValueError("expected the frozen DeepSeek-V4.1 matrix plan")
    corpus = matrix.load_corpus(corpus_path, plan["corpus_sha256"])
    requests = []
    for slot in range(WIDTH):
        key = matrix.prompt_key(mode, "sync", WIDTH, PROMPT_TOKENS, 0, slot)
        entry = plan["prompts"][key]
        start, end = entry["start"], entry["end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(corpus):
            raise ValueError(f"{key}: invalid frozen corpus bounds")
        text = matrix.message(key, corpus[start:end])
        if entry["tokens"] != PROMPT_TOKENS or matrix.sha256(text.encode()) != entry["sha256"]:
            raise ValueError(f"{key}: invalid frozen 8K prompt")
        cap = INCUMBENT_TOKENS if slot == 0 else PEER_TOKENS
        body = matrix.request_body(SimpleNamespace(model=model, output_tokens=cap), mode, key, text)
        body["return_token_ids"] = True
        requests.append((key, entry["sha256"], body))
    digests = {digest for _, digest, _ in requests}
    if len(digests) != WIDTH:
        raise ValueError("frozen cohort must have eight distinct prompt fingerprints")
    return {"plan_sha256": matrix.sha256(raw), "corpus_sha256": plan["corpus_sha256"]}, requests


def natural(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer")
    return value


def telemetry(payload, started, ended, *, verify_widths=PROFILES[DEFAULT_PROFILE][2]):
    load, totals, spark = payload["load"], payload["totals"], payload["dspark"]
    lanes = load["lanes"]
    widths = spark["verify_rounds_by_active"]
    if widths.keys() != verify_widths:
        raise ValueError("the DSpark verification widths differ from the expected profile")
    row = {key: natural(value) for key, value in {
        "running": load["requests_running"], "waiting": load["requests_waiting"],
        "in_flight": load["requests_in_flight"], "decode": lanes["decode"], "prefill": lanes["prefill"],
        "memory_wait": lanes["memory_wait"], "requests": totals["requests"],
        "generated_tokens_live": totals["generated_tokens_live"], "bypass": spark["bypass_rounds"],
    }.items()}
    row["verify"] = {width: natural(count) for width, count in widths.items()}
    row["stream_context_tokens"] = [natural(n) for n in load["stream_tokens"]]
    row.update(started=started, ended=ended)
    return row


def witness(samples, arrivals, phase, *, after, before=float("inf")):
    """Conservative interval bracket. Stats snapshots do not identify individual CUDA rounds."""
    left = None
    for row in samples:
        if not after < row["started"] <= row["ended"] < before:
            continue
        wanted = WIDTH if phase == "high" else 1
        if not (row["in_flight"] == row["running"] == row["decode"] + row["prefill"] == wanted
                and row["waiting"] == row["memory_wait"] == 0 and row["decode"] > 0):
            left = None
            continue
        if left is not None:
            if phase == "high":
                stable = row["verify"] == left["verify"]
                changed = row["bypass"] > left["bypass"]
            else:
                stable = (row["bypass"] == left["bypass"]
                          and all(row["verify"][width] == n for width, n in left["verify"].items() if width != "1"))
                changed = row["verify"]["1"] > left["verify"]["1"]
            if not stable:
                left = None
            else:
                at = bisect_right(arrivals, left["ended"])
                if changed and at < len(arrivals) and arrivals[at] < row["started"]:
                    return {"first_stats": left, "last_stats": row, "incumbent_piece_s": arrivals[at]}
        if left is None:
            left = row
    return None


class BoundedStream:
    def __init__(self, response, deadline, stop):
        self.response = response
        self.deadline = deadline
        self.stop = stop

    def read1(self, size):
        if self.stop.is_set() or time.monotonic() >= self.deadline:
            raise TimeoutError("stream stopped before its terminal event")
        return self.response.read1(size)


def stream(base, body, gate, deadline, stop, record, lock):
    output = []
    gate.wait(timeout=10)
    request = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with lock:
        record["sent"] = time.monotonic()
    finish, usage, runtime, completion_id = None, None, None, None
    timeout = min(HTTP_TIMEOUT_S, deadline - time.monotonic())
    if timeout <= 0:
        raise TimeoutError("request began after the witness deadline")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        protocol.response_type(response, "text/event-stream")
        bounded = BoundedStream(response, deadline, stop)
        for chunk in protocol.sse_objects(bounded):
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError("SSE event arrived after the witness deadline")
            if usage is not None:
                raise ValueError("SSE event arrived after final usage")
            identity = chunk.get("id")
            if not isinstance(identity, str) or not identity or completion_id not in (None, identity):
                raise ValueError("missing or changed SSE completion ID")
            completion_id = identity
            included, extras, pieces = protocol.chunk_fields(chunk)
            choices = chunk["choices"]
            if len(choices) > 1 or any(choice.get("index") != 0 for choice in choices):
                raise ValueError("unexpected completion choices")
            if any(pieces):
                if finish is not None:
                    raise ValueError("text arrived after the terminal choice")
                for piece in filter(None, pieces):
                    output.append(piece)
                    with lock:
                        record["pieces"].append(now)
            reasons = [choice["finish_reason"] for choice in choices if choice.get("finish_reason") is not None]
            if reasons:
                if finish is not None or reasons != ["length"] or any(pieces):
                    raise ValueError("expected exactly one length terminal choice")
                finish = now
            if included is not None:
                if finish is None or choices:
                    raise ValueError("unexpected final usage event")
                usage = included
            if extras is not None:
                if finish is None or runtime not in (None, extras):
                    raise ValueError("unexpected or changed terminal TensorFold receipt")
                runtime = extras
    ended = time.monotonic()
    cap = body["max_tokens"]
    if finish is None or usage is None or runtime is None or not output or ended >= deadline:
        raise RuntimeError("incomplete streamed completion")
    if (protocol.completion_usage(usage, cap, prompt=True) != cap
            or usage["prompt_tokens"] != PROMPT_TOKENS or usage["total_tokens"] != cap + PROMPT_TOKENS
            or natural(usage["prompt_tokens_details"]["cached_tokens"]) != 0):
        raise ValueError("request did not serve the exact cold prompt and reply budgets")
    tokens = runtime["token_ids"]
    if (type(tokens) is not list or len(tokens) != cap
            or any(type(x) is not int or not 0 <= x < VOCAB_SIZE for x in tokens)):
        raise ValueError("missing or invalid completion token IDs")
    digest = matrix.sha256(",".join(map(str, tokens)).encode())
    if (runtime["token_sha"] != digest[:12] or natural(runtime["committed_output_tokens"]) != cap
            or not isinstance(runtime["request_id"], str) or not runtime["request_id"]):
        raise ValueError("completion token IDs or request identity disagree with the engine receipt")
    record.update(ended=ended, terminal=finish, completion_id=completion_id, usage=usage,
                  output_sha256=matrix.sha256("".join(output).encode()), token_ids_sha256=digest, runtime=runtime)


def checked_stats(url, args, session, deadline):
    started = time.monotonic()
    timeout = min(5, deadline - started)
    if timeout <= 0:
        raise TimeoutError("witness deadline expired")
    with urllib.request.urlopen(url + "/stats", timeout=timeout) as response:
        protocol.response_type(response, "application/json")
        raw = response.read((1 << 20) + 1)
    ended = time.monotonic()
    if ended >= deadline or len(raw) > 1 << 20:
        raise RuntimeError("stats response exceeded its deadline or byte bound")
    data = protocol.object_json(raw)
    model, plan, spark = data["model"], data["capacity_plan"], data.get("dspark", {})
    identity = matrix.server_session(data)
    lanes, depth, widths = PROFILES[args.profile]
    if (data["object"] != "tensorfold.stats" or data["schema_version"] != 1
            or identity is None or session not in (None, identity)
            or data["server"]["source_revision"] != args.expect_revision
            or (model["id"], model["model_type"], model["expert_tensor_parallel_size"], model["context_length"])
            != (args.model, "deepseek_v41", 4, 1_048_576)
            or model["kv_dtype"] != "rotorquant-iso64-norm4-h64" or data["limits"]["lanes"] != lanes
            or plan["funded_lanes"] != lanes or model["mtp_drafts"] != depth
            or natural(spark.get("bypass_width")) != WIDTH or plan["pool_pages"] != args.expect_pool_pages):
        raise RuntimeError("server does not match the pinned width-eight serving receipt")
    return data, telemetry(data, started, ended, verify_widths=widths)


def monotonic_counters(previous, row):
    # Live generated tokens combine separate published totals and live counters.
    keys = ("bypass", "requests")
    if any(row[key] < previous[key] for key in keys) or row["verify"].keys() != previous["verify"].keys() or any(
            row["verify"][key] < n for key, n in previous["verify"].items()):
        raise RuntimeError("server counters regressed or changed schema")


def settled_counts(before, after, records):
    delta = matrix.stats_delta(before, after)
    expected = sum(record["usage"]["completion_tokens"] for record in records)
    if any(delta[key] != value for key, value in (
            ("requests", WIDTH), ("prompt_tokens", WIDTH * PROMPT_TOKENS), ("generated_tokens", expected),
            ("cached_prompt_tokens", 0), ("cancelled", 0), ("failed", 0), ("preemptions", 0),
    )) or after["totals"]["finished"]["length"] - before["totals"]["finished"]["length"] != WIDTH:
        raise RuntimeError(f"settled server totals disagree with the diagnostic cohort: {delta}")
    if (len({record["completion_id"] for record in records}) != WIDTH
            or len({record["runtime"]["request_id"] for record in records}) != WIDTH):
        raise RuntimeError("a reply identity appeared on multiple client streams")
    if natural(records[0]["runtime"]["drafted"]) < 2:
        raise RuntimeError("incumbent did not report drafting")
    return delta


def run(args, specs, receipt):
    parts = urlsplit(args.url)
    if (parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "::1")
            or parts.port is None or parts.username is not None or parts.password is not None
            or parts.path not in ("", "/") or parts.query or parts.fragment):
        raise ValueError("use the isolated diagnostic server's explicit loopback HTTP port")
    base = args.url.rstrip("/")
    deadline = time.monotonic() + DEADLINE_S
    before, baseline = checked_stats(base, args, None, deadline)
    receipt["before"] = before
    if any(baseline[key] for key in ("running", "in_flight", "waiting", "memory_wait", "stream_context_tokens")):
        raise RuntimeError("diagnostic requires an idle, exclusively owned server")
    session = matrix.server_session(before)
    samples = receipt["samples"]
    records = receipt["requests"]
    stop, lock = threading.Event(), threading.Lock()
    current = []
    with ThreadPoolExecutor(max_workers=WIDTH) as pool:
        def submit(slot, gate):
            key, _, body = specs[slot]
            future = pool.submit(stream, base, body, gate, deadline, stop, records[slot], lock)
            current.append((key, future))

        def poll():
            for key, future in current:
                if future.done():
                    try:
                        future.result()
                    except Exception as error:
                        raise RuntimeError(f"request {key} failed") from error
            state, row = checked_stats(base, args, session, deadline)
            monotonic_counters(samples[-1] if samples else baseline, row)
            samples.append(row)
            if row["in_flight"] > WIDTH or row["requests"] - baseline["requests"] > WIDTH:
                raise RuntimeError("another client contaminated the diagnostic")
            with lock:
                arrivals = records[0]["pieces"].copy()
            return state, row, arrivals

        submit(0, threading.Barrier(1))
        try:
            while True:
                _, _, arrivals = poll()
                if current[0][1].done():
                    raise RuntimeError("incumbent finished before the initial low-width evidence")
                low = witness(samples, arrivals, "low", after=baseline["ended"])
                if low is not None:
                    receipt["initial_low"] = low
                    break
                time.sleep(POLL_S)

            gate = threading.Barrier(WIDTH - 1)
            for slot in range(1, WIDTH):
                submit(slot, gate)
            while True:
                _, _, arrivals = poll()
                if all(future.done() for _, future in current[1:]):
                    for key, future in current[1:]:
                        try:
                            future.result()
                        except Exception as error:
                            raise RuntimeError(f"request {key} failed") from error
                    break
                if current[0][1].done():
                    raise RuntimeError("incumbent finished before the peers retired")
                time.sleep(POLL_S)
            burst_sent = max(record["sent"] for record in records[1:])
            first_peer_terminal = min(record["terminal"] for record in records[1:])
            last_peer_ended = max(record["ended"] for record in records[1:])
            high = witness(samples, arrivals, "high", after=burst_sent, before=first_peer_terminal)
            if high is None:
                raise RuntimeError("unobserved high-width bypass with incumbent delivery")
            receipt["high"] = high

            while True:
                state, row, arrivals = poll()
                resumed = witness(samples, arrivals, "low", after=last_peer_ended,
                                  before=records[0].get("terminal", float("inf")))
                if resumed is not None:
                    receipt["restored_low"] = resumed
                if current[0][1].done():
                    current[0][1].result()
                    if resumed is None:
                        raise RuntimeError("unobserved resumed width-one verification and incumbent delivery")
                    if not any(row[key] for key in
                               ("in_flight", "running", "waiting", "memory_wait", "stream_context_tokens")):
                        receipt["after"] = state
                        receipt["stats_delta"] = settled_counts(before, state, records)
                        return
                time.sleep(POLL_S)
        finally:
            stop.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("describe", "run"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--mode", choices=matrix.MODES, required=True)
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--url")
    parser.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE,
                        help="expected native lane count and DSpark catalogue (default: %(default)s)")
    parser.add_argument("--expect-revision")
    parser.add_argument("--expect-pool-pages", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "run" and (not args.url or not args.expect_revision
                                 or not args.expect_pool_pages or args.expect_pool_pages < 1 or args.out is None):
        parser.error("run requires --url, --expect-revision, --expect-pool-pages and --out")
    identity, specs = requests_for(args.plan, args.corpus, args.mode, args.model)
    receipt = {"schema": "tensorfold.ds41-draft-bypass-witness-v1", "mode": args.mode,
               "model": args.model, "profile": args.profile, "width": WIDTH, "tool_sha256": matrix.sha256(Path(__file__).read_bytes()), **identity,
               "requests": [{"key": key, "prompt_sha256": digest, "cap": body["max_tokens"],
                             "seed": body.get("seed"), "pieces": []} for key, digest, body in specs]}
    if args.action == "describe":
        print(json.dumps(receipt, indent=2))
        return 0
    receipt.update(samples=[], expected_revision=args.expect_revision, expected_pool_pages=args.expect_pool_pages)
    try:
        run(args, specs, receipt)
    except Exception as failed:
        receipt["verdict"] = "failed"
        receipt["failure"] = {"type": type(failed).__name__, "message": str(failed)}
        if failed.__cause__ is not None:
            receipt["failure"]["cause"] = str(failed.__cause__)
        raise
    else:
        receipt["verdict"] = "witnessed"
    finally:
        write_json(args.out, receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
