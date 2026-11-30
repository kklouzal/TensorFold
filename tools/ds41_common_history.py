#!/usr/bin/env python3
"""Replay frozen C1 histories and read the first native DSpark proposals."""
import argparse
import hashlib
from http.client import HTTPConnection
import json
import math
from pathlib import Path


MODEL = "deepseek-v4.1-flash"
VOCAB = 129_280
PROMPT = 8_192
TAPE = 512
REPLY = 9
OFFSETS = (0, 31, 79, 151, 255, TAPE - REPLY)
KEYS = {f"{mode}-c{width}" for mode in ("greedy", "sampled") for width in (1, 8, 16)}
MARKER = "[tensorfold] ds41-first-proposals "
LIMIT = 131_072
FILE_LIMIT = 524_288


def tokens(value, length):
    return (type(value) is list and len(value) == length
            and all(type(token) is int and 0 <= token < VOCAB for token in value))


def read_bounded(path):
    with path.open("rb") as stream:
        data = stream.read(FILE_LIMIT + 1)
    if len(data) > FILE_LIMIT:
        raise ValueError(f"diagnostic file exceeds {FILE_LIMIT} bytes: {path.name}")
    return data


def anchors(fixture):
    if fixture["schema"] != 1 or set(fixture["cases"]) != KEYS:
        raise ValueError("expected the six frozen DSpark singleton tapes")
    for key, record in sorted(fixture["cases"].items()):
        prompt, tape, seed = (record[field] for field in ("prompt", "output", "seed"))
        seed_ok = (type(seed) is int and 0 <= seed < 1 << 63) if key.startswith("sampled-") else seed is None
        if not tokens(prompt, PROMPT) or not tokens(tape, TAPE) or not seed_ok:
            raise ValueError(f"{key}: invalid prompt, continuation or RNG seed")
        for offset in OFFSETS:
            yield key, offset, prompt + tape[:offset], tape[offset:offset + REPLY], seed


def call(port, path, body=None):
    http = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        if body is None:
            http.request("GET", path)
        else:
            http.request("POST", path, json.dumps(body, separators=(",", ":")),
                         {"Content-Type": "application/json"})
        with http.getresponse() as response:
            raw = response.read(LIMIT + 1)
            if response.status != 200 or len(raw) > LIMIT:
                raise ValueError(f"{path}: native HTTP status {response.status} or oversized reply")
            return json.loads(raw)
    finally:
        http.close()


def profile(stats, revision, depth):
    model, server, capacity = (stats[field] for field in ("model", "server", "capacity_plan"))
    if ((model["id"], model["model_type"], model["mtp_drafts"], model["expert_tensor_parallel_size"],
         model["kv_dtype"], capacity["funded_lanes"], capacity["context_window"], server["source_revision"]) !=
            (MODEL, "deepseek_v41", depth, 4, "rotorquant-iso64-norm4-h64", 16, 1_048_576, revision)
            or stats["load"]["requests_in_flight"] or not server["instance_id"] or stats["dspark"]["bypass_width"] != 8):
        raise ValueError("the loopback server is outside the exact idle W8 diagnostic scope")
    placement = stats["expert_balance"]
    if placement["pending"]:
        raise ValueError("expert placement is not settled")
    return {"server": server, "model": model, "capacity": capacity,
            "placement": [placement["epoch"], placement["events"]["committed"]]}


def completion(response, prompt_count, draft):
    usage, runtime = response["usage"], response["tensorfold"]
    reply, = response["choices"]
    output, drafted, identity = (runtime[k] for k in ("token_ids", "drafted", "request_id"))
    if (response["object"] != "text_completion" or response["model"] != MODEL or reply["finish_reason"] != "length"
            or (usage["prompt_tokens"], usage["completion_tokens"], usage["prompt_tokens_details"]["cached_tokens"])
            != (prompt_count, REPLY, 0) or not tokens(output, REPLY) or not isinstance(identity, str) or not identity
            or type(drafted) is not int or drafted < 0 or bool(drafted) != draft
            or runtime["committed_output_tokens"] != REPLY):
        raise ValueError("a replay changed its cold usage, token output or draft mode")
    return {"tokens": output, "drafted": drafted, "identity": identity}


def replay(port, revision, depth, top_p, fixture, report):
    cases = list(anchors(fixture))
    before = call(port, "/v1/stats")
    initial = profile(before, revision, depth)
    report["profile"] = initial
    identities = set()
    for key, offset, prompt, tape, seed in cases:
        body = {"model": MODEL, "prompt": prompt, "temperature": float(key.startswith("sampled-")),
                "top_k": 0, "min_p": 0, "top_p": top_p, "ignore_eos": True,
                "max_tokens": REPLY, "return_token_ids": True}
        if seed is not None:
            body["seed"] = seed
        row = {"case": key, "offset": offset, "position": len(prompt), "archived": tape,
               "prompt_sha256": hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()}
        for name, draft in (("target_only", False), ("draft", True)):
            row[name] = completion(call(port, "/v1/completions", {**body, "draft": draft}), len(prompt), draft)
            identity = row[name]["identity"]
            if identity in identities:
                raise ValueError("replay reused a native request identity")
            identities.add(identity)
        report["rows"].append(row)
    after = call(port, "/v1/stats")
    if (profile(after, revision, depth) != initial
            or after["totals"]["requests"] - before["totals"]["requests"] != 2 * len(cases)):
        raise ValueError("server source, placement or request isolation changed during replay")


def bind_trace(report, trace, depth):
    if report["complete"] is not True or len(report["rows"]) != len(trace) or not trace:
        raise ValueError("the ordered native trace must cover all draft requests")
    previous = -1
    bound = []
    for row, entry in zip(report["rows"], trace, strict=True):
        proposed, emitted = entry["proposals"], entry["emitted"]
        serial, draft, archive = row["target_only"]["tokens"], row["draft"]["tokens"], row["archived"]
        length = len(emitted)
        if (type(entry["stream"]) is not int or entry["stream"] <= previous or entry["position"] != row["position"]
                or entry["prompt_tokens"] != row["position"] or entry["anchor"] != draft[0]
                or entry["prompt_sha256"] != row["prompt_sha256"]
                or not tokens(proposed, depth) or not 1 <= length <= depth + 1 or not tokens(emitted, length)
                or emitted != draft[1:1 + length] or entry["committed_rows"] != length
                or entry["accepted"] != prefix(proposed, emitted)):
            raise ValueError("native first-verification trace changed request or commit geometry")
        previous = entry["stream"]
        common = (serial[0] == draft[0] == archive[0])
        bound.append({"case": row["case"], "offset": row["offset"], "native": entry,
                      "archived_anchor_matches": common, "target_matches_archive": serial == archive,
                      "draft_matches_target_only": draft == serial,
                      "prefix_against_target_only": prefix(proposed, serial[1:]) if common else None})
    return bound


def prefix(left, right):
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", required=True, type=int, choices=(5, 7))
    parser.add_argument("--out", required=True, type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    probe = sub.add_parser("replay")
    probe.add_argument("--fixture", required=True, type=Path)
    probe.add_argument("--revision", required=True)
    probe.add_argument("--port", type=int, required=True)
    probe.add_argument("--top-p", type=float, required=True)
    reduction = sub.add_parser("bind-trace")
    reduction.add_argument("--replay", required=True, type=Path)
    reduction.add_argument("--server-log", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "bind-trace":
        lines = read_bounded(args.server_log).decode().splitlines()
        trace = [json.loads(line[len(MARKER):]) for line in lines if line.startswith(MARKER)]
        with args.out.open("x") as output:
            json.dump(bind_trace(json.loads(read_bounded(args.replay)), trace, args.depth), output, indent=2)
        return
    if not 0 < args.port <= 65535 or not math.isfinite(args.top_p) or not 0 < args.top_p <= 1:
        parser.error("use a valid private port and top-p in (0, 1]")
    fixture = read_bounded(args.fixture)
    report = {"complete": False, "fixture_sha256": hashlib.sha256(fixture).hexdigest(), "rows": []}
    with args.out.open("x") as output:
        try:
            replay(args.port, args.revision, args.depth, args.top_p, json.loads(fixture), report)
            report["complete"] = True
        finally:
            json.dump(report, output, indent=2)


if __name__ == "__main__":
    main()
