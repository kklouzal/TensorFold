"""Summarize a ProviderOne server log's per-request ``done`` lines, grouped by prompt length.

usage: docker logs CONTAINER 2>&1 | python3 tools/done_log_report.py [--buckets 16384,65536,131072] [-]
       python3 tools/done_log_report.py LOG [LOG...]

Per log and prompt bucket: requests, median and 10th-percentile per-request decode tok/s (the line's ``tok/s``:
the reply's ``decode_tps``, the tokens after the first over the engine's decode time from the first token taken), the token-weighted decode rate, and with PROVIDERONE_DS41_DRAFT_TRACE=1 the number of replies
that drafted not at all (``dspark_admission`` other than ``eligible``), that fell back to ordinary rounds, and that
started from a partial draft window. Compare a new deployment's log with the previous deployment's.
"""

import argparse
import re
import statistics
import sys

DONE = re.compile(r"\] done \S+ (.*)$")


def parse(lines):
    for line in lines:
        m = DONE.search(line)
        if m:
            fields = dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv)
            try:
                yield {"prompt": int(fields["prompt"]), "tokens": int(fields["tokens"]),
                       "tps": float(fields["tok/s"]), "admission": fields.get("dspark_admission"),
                       "fallback": fields.get("dspark_fallback"), "finish": fields.get("finish")}
            except (KeyError, ValueError):
                continue


def report(name, rows, edges):
    print(f"== {name}: {len(rows)} requests")
    bounds = [0, *edges, float("inf")]
    for lo, hi in zip(bounds, bounds[1:]):
        group = [r for r in rows if lo <= r["prompt"] < hi and r["tokens"] > 1 and r["tps"] > 0]
        if not group:
            continue
        rates = sorted(r["tps"] for r in group)
        seconds = sum((r["tokens"] - 1) / r["tps"] for r in group)
        weighted = sum(r["tokens"] - 1 for r in group) / seconds if seconds else 0.0
        label = f"prompt {lo}-{hi if hi != float('inf') else 'max'}"
        print(f"  {label:22s} n={len(group):4d}  tok/s p50 {statistics.median(rates):7.1f}  "
              f"p10 {rates[len(rates) // 10]:7.1f}  weighted {weighted:7.1f}  "
              f"undrafted {sum(r['admission'] not in (None, 'eligible') for r in group):3d}  "
              f"ordinary_fallback {sum(r['fallback'] == 'ordinary_decode' for r in group):3d}  "
              f"partial_window {sum(r['fallback'] == 'partial_window' for r in group):3d}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="*", default=["-"])
    p.add_argument("--buckets", default="16384,65536,131072", help="prompt-length bucket edges")
    args = p.parse_args(argv)
    edges = [int(x) for x in args.buckets.split(",") if x]
    for log in args.logs:
        if log == "-":
            report("stdin", list(parse(sys.stdin)), edges)
        else:
            with open(log, errors="replace") as f:
                report(log, list(parse(f)), edges)
    return 0


if __name__ == "__main__":
    sys.exit(main())
