"""Agent-session replay: staggered multi-turn tool-calling sessions against an OpenAI-compatible server.

The serving matrix (``matrix_benchmark.py``) starts each cell's requests together from cold prompts. Agent clients
behave differently: every turn resends a long, mostly cached conversation plus a short uncached tail (the last tool
result), the sessions' turns interleave, and replies end in tool calls. Prefix resumes, short prompt fills between
decode rounds and per-turn draft admission are exercised only by this pattern (see docs/benchmarking.md,
"Agent-session replay").

Subcommands:

  run      SESSIONS sessions, each a system context of about --context-chars characters cut from the corpus, one
           tool (read_section) and TURNS turns, started --stagger-s apart. A reply that calls the tool gets the next
           corpus section as its result (600-2000 characters); a reply without a call gets a short nudge. Streams
           every turn and records send, first and last arrival, usage, the server's per-request ``providerone``
           object and /stats before and after. Standard library.
  summary  One line per result file.
  compare  Candidate/reference ratios of the summary metrics. Refuses runs that are not the same workload: both must
           have no errors, the same (session, turn) set and the same sessions, turns, context, output cap, stagger
           and mode (an errored session ends early and would compare fewer, shorter turns).

Per turn: ttft = first streamed delta (text, reasoning or tool-call arguments) - send; decode tok/s = (completion
tokens - 1) / (last delta - first delta). Turn 0 of each session is a cold fill and is excluded from the warm
metrics: warm_decode_tps = sum(completion - 1) / sum(decode seconds) over warm turns with a positive decode interval
(a turn whose output arrived in one piece has none and counts in neither sum); warm_turn_s = the summed wall time of
every warm turn; turn_decode_p10/p50 are percentiles of warm per-turn rates. Fallback counts come from the server's
per-request draft trace when it reports one (PROVIDERONE_DS41_DRAFT_TRACE=1).
"""

import argparse
import hashlib
import json
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

if __package__:
    from . import openai_protocol as protocol
    from .benchmark_output import write_json
else:
    import openai_protocol as protocol
    from benchmark_output import write_json

SCHEMA = "providerone.agent-replay"
SCHEMA_VERSION = 1
SECTION = 4000                     # corpus characters reserved per tool result
TOOL = {"type": "function", "function": {
    "name": "read_section", "description": "Read one numbered section of the working file.",
    "parameters": {"type": "object", "properties": {"index": {"type": "integer"}}, "required": ["index"]}}}
METRICS = ("warm_decode_tps", "turn_decode_p10", "turn_decode_p50", "warm_turn_s", "ttft_p50_s", "total_s")
WORKLOAD = ("sessions", "turns", "context_chars", "max_tokens", "stagger_s", "mode")


def corpus_files(root: Path) -> list[Path]:
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".md", ".py")
                   and "__pycache__" not in p.parts and not any(part.startswith(".") for part in p.parts))
    if not files:
        raise SystemExit(f"no .md/.py files under {root}")
    return files


def corpus_text(files: list[Path], start: int, chars: int) -> str:
    """``chars`` characters of the corpus read from file ``start`` on (wrapping), each file under a header."""
    out, total, i = [], 0, start
    while total < chars:
        f = files[i % len(files)]
        piece = f"=== {f.name} ===\n{f.read_text(errors='replace')}\n"
        out.append(piece)
        total += len(piece)
        i += 1
        if i - start > 4 * len(files):
            raise SystemExit("corpus too small for the requested context")
    return "".join(out)[:chars]


class Turn:
    """One streamed chat completion, its timings and the assistant message it produced."""

    def __init__(self, base, body, limits, timeout):
        request = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        self.sent = time.perf_counter()
        self.first = self.last = None
        content, reasoning, calls = [], [], {}
        usage = runtime = finish = None
        with urllib.request.urlopen(request, timeout=timeout) as response:
            protocol.response_type(response, "text/event-stream")
            for chunk in protocol.sse_objects(response, limits=limits):
                now = time.perf_counter()
                new_usage, new_runtime, _ = protocol.chunk_fields(chunk)
                usage = new_usage if new_usage is not None else usage
                runtime = new_runtime if new_runtime is not None else runtime
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta") or {}
                    finish = choice.get("finish_reason") or finish
                    arrived = False
                    if delta.get("content"):
                        content.append(delta["content"]); arrived = True
                    text = delta.get("reasoning_content") or delta.get("reasoning")
                    if text:
                        reasoning.append(text); arrived = True
                    for call in delta.get("tool_calls") or []:
                        slot = calls.setdefault(call.get("index", 0), {"id": None, "name": "", "arguments": ""})
                        slot["id"] = call.get("id") or slot["id"]
                        fn = call.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
                        arrived = True
                    if arrived:
                        self.first = self.first if self.first is not None else now - self.sent
                        self.last = now - self.sent
        self.end = time.perf_counter() - self.sent
        if usage is None:
            raise ValueError("stream ended without usage")
        self.usage, self.runtime, self.finish = usage, runtime, finish
        self.message = {"role": "assistant", "content": "".join(content)}
        if reasoning:
            self.message["reasoning_content"] = "".join(reasoning)
        self.calls = [{"id": c["id"] or f"call_{i}", "type": "function",
                       "function": {"name": c["name"], "arguments": c["arguments"]}}
                      for i, c in sorted(calls.items())]
        if self.calls:
            self.message["tool_calls"] = self.calls

    def record(self, session, turn):
        n = self.usage.get("completion_tokens") or 0
        decode_s = (self.last - self.first) if self.first is not None and self.last is not None else 0.0
        details = self.usage.get("prompt_tokens_details") or {}
        return {"session": session, "turn": turn, "sent": self.sent, "ttft_s": self.first, "end_s": self.end,
                "decode_s": decode_s, "decode_tps": (n - 1) / decode_s if n > 1 and decode_s > 0 else None,
                "prompt_tokens": self.usage.get("prompt_tokens"), "cached_tokens": details.get("cached_tokens"),
                "completion_tokens": n, "finish": self.finish, "tool_calls": len(self.calls),
                "server": self.runtime}


def run_session(k, args, files, limits, results, errors):
    start = (k * len(files)) // args.sessions
    context = corpus_text(files, start, args.context_chars + SECTION * (args.turns + 1))
    context, sections = context[:args.context_chars], context[args.context_chars:]
    messages = [{"role": "system", "content": f"Session {k}. You are a careful code reviewer. Reference material "
                 f"follows.\n\n{context}"},
                {"role": "user", "content": f"Review the working file one section at a time. Call read_section "
                 f"with index 1, then 2, and so on, exactly one call per reply, until index {args.turns}. After "
                 "each section, think briefly about one risk you notice before calling for the next section."}]
    time.sleep(k * args.stagger_s)
    for t in range(args.turns):
        body = {"model": args.model, "messages": messages, "tools": [TOOL], "max_tokens": args.max_tokens,
                "stream": True, "stream_options": {"include_usage": True}}
        if args.mode == "greedy":
            body["temperature"] = 0
        else:
            key = f"{k}:{t}".encode()
            body["seed"] = int.from_bytes(hashlib.sha256(key).digest()[:4], "big") & 0x7FFFFFFF
        try:
            turn = Turn(args.url, body, limits, args.timeout)
        except Exception as error:  # noqa: BLE001 - recorded; this session stops, the others continue
            errors.append({"session": k, "turn": t, "error": f"{type(error).__name__}: {error}"})
            return
        results.append(turn.record(k, t))
        messages.append(turn.message)
        if turn.calls:
            for i, call in enumerate(turn.calls):
                lo = (t * len(turn.calls) + i) * SECTION % max(1, len(sections) - SECTION)
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": sections[lo:lo + 600 + (t * 337) % 1400]})
        else:
            messages.append({"role": "user", "content": "Continue: call read_section for the next section."})


def stats(base):
    try:
        with urllib.request.urlopen(base + "/stats", timeout=10) as response:
            return json.load(response)
    except Exception as error:  # noqa: BLE001 - optional diagnostics
        return {"error": str(error)}


def cmd_run(args):
    files = corpus_files(args.corpus_root)
    limits = protocol.from_arguments(args)
    before = stats(args.url)
    results, errors = [], []
    t0 = time.perf_counter()
    threads = [threading.Thread(target=run_session, args=(k, args, files, limits, results, errors))
               for k in range(args.sessions)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    total = time.perf_counter() - t0
    out = {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "label": args.label,
           "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"},
           "corpus": {"root": str(args.corpus_root), "files": len(files)}, "total_s": total,
           "turns": sorted(results, key=lambda r: (r["session"], r["turn"])), "errors": errors,
           "stats_before": before, "stats_after": stats(args.url)}
    write_json(args.out, out)
    print(json.dumps(summarize(out)))
    return 1 if errors else 0


def summarize(result):
    warm = [r for r in result["turns"] if r["turn"] > 0]
    timed = [r for r in warm if r["decode_s"] > 0]
    decode_s = sum(r["decode_s"] for r in timed)
    rates = sorted(r["decode_tps"] for r in warm if r["decode_tps"] is not None)
    ttfts = sorted(r["ttft_s"] for r in warm if r["ttft_s"] is not None)
    trace = [r["server"] or {} for r in result["turns"]]

    def pct(values, q):
        return values[min(len(values) - 1, int(q * len(values)))] if values else None

    return {"label": result.get("label"), "turns": len(result["turns"]), "errors": len(result["errors"]),
            "warm_decode_tps": sum(r["completion_tokens"] - 1 for r in timed) / decode_s if decode_s else None,
            "untimed_warm_turns": len(warm) - len(timed),
            "turn_decode_p10": pct(rates, 0.1), "turn_decode_p50": pct(rates, 0.5),
            "warm_turn_s": sum(r["end_s"] for r in warm), "ttft_p50_s": pct(ttfts, 0.5),
            "total_s": result["total_s"], "completion_tokens": sum(r["completion_tokens"] for r in result["turns"]),
            "undrafted_admissions": sum(bool(t.get("dspark_admission")) for t in trace),
            "ordinary_fallbacks": sum(t.get("dspark_fallback") == "ordinary_decode" for t in trace),
            "partial_windows": sum(t.get("dspark_fallback") == "partial_window" for t in trace)}


def cmd_summary(args):
    for path in args.files:
        print(json.dumps(summarize(json.loads(Path(path).read_text()))))
    return 0


def comparability(ref: dict, cand: dict) -> list[str]:
    """Why two replay results do not measure the same workload (empty when they do)."""
    problems = [f"{name} has {len(run['errors'])} error(s)" for name, run in (("reference", ref), ("candidate", cand))
                if run["errors"]]
    turns = [{(r["session"], r["turn"]) for r in run["turns"]} for run in (ref, cand)]
    if turns[0] != turns[1]:
        problems.append(f"(session, turn) sets differ: {len(turns[0] - turns[1])} only in the reference, "
                        f"{len(turns[1] - turns[0])} only in the candidate")
    for key in WORKLOAD:
        a, b = ref.get("args", {}).get(key), cand.get("args", {}).get(key)
        if a != b:
            problems.append(f"--{key.replace('_', '-')} differs: {a} vs {b}")
    return problems


def cmd_compare(args):
    runs = [json.loads(Path(p).read_text()) for p in (args.reference, args.candidate)]
    problems = comparability(*runs)
    if problems:
        print("not comparable: " + "; ".join(problems), file=sys.stderr)
        return 2
    ref, cand = (summarize(run) for run in runs)
    for key in METRICS:
        a, b = ref[key], cand[key]
        ratio = b / a if a and b is not None else None
        print(f"{key:18s} ref {a!s:>10.10} cand {b!s:>10.10} ratio {ratio if ratio is None else round(ratio, 3)}")
    for key in ("undrafted_admissions", "ordinary_fallbacks", "partial_windows", "untimed_warm_turns"):
        print(f"{key:18s} ref {ref[key]:>10} cand {cand[key]:>10}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    run = sub.add_parser("run")
    run.add_argument("--url", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--corpus-root", type=Path, default=Path(__file__).resolve().parents[1],
                     help="directory of .md/.py files (default: this checkout)")
    run.add_argument("--sessions", type=int, default=2)
    run.add_argument("--turns", type=int, default=10)
    run.add_argument("--context-chars", type=int, default=140_000,
                     help="system context per session (~3.3 characters per token on code)")
    run.add_argument("--stagger-s", type=float, default=5.0)
    run.add_argument("--max-tokens", type=int, default=1500)
    run.add_argument("--mode", choices=("greedy", "sampled"), default="sampled",
                     help="sampled: the server's default sampling with a per-turn seed")
    run.add_argument("--timeout", type=float, default=1800.0)
    run.add_argument("--label", default="")
    run.add_argument("--out", type=Path, required=True)
    protocol.add_arguments(run)
    run.set_defaults(func=cmd_run)
    summary = sub.add_parser("summary")
    summary.add_argument("files", nargs="+")
    summary.set_defaults(func=cmd_summary)
    compare = sub.add_parser("compare")
    compare.add_argument("reference")
    compare.add_argument("candidate")
    compare.set_defaults(func=cmd_compare)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
