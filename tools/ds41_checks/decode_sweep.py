"""How fast do N streams decode in steady state? Prompts are not part of the number.

  decode_sweep.py run LABEL OUT.json --corpus corpus.txt [--url URL] [--model NAME]
                      [--groups 1:8,2:8,3:7,4:6] [--prompt-tokens 8192] [--window 12] [--settle 1.5]
  decode_sweep.py compare REFERENCE.json CANDIDATE.json ...

--groups lists STREAMS:GROUPS. Each is run once greedy and once sampled: a group of STREAMS requests starts together.
When every prompt is done and every stream decodes, the settle time passes, and then the tokens that /stats counts
during the window give the decode rate. The next group has other texts. Drafting depends strongly on the text, so one
group says little about a width with few streams. For one long window at each of 1 to 12 streams use
``--groups 1:1,2:1,...,12:1 --settle 4 --window 40``. For long chats use --prompt-tokens 98304.

``compare`` pairs the same groups and prints, for each number of streams, the ratio of the decode rates with one
standard error, the tokens of one stream in one round, and the time of a round. A ratio within two standard errors of 1
shows nothing. A change of the tokens a round means that drafting changed, a change of the time a round that the kernels
or the rows did. There is no pass or fail. Compare two servers that started the same way, and repeat the reference to
see how much two processes differ. The default run has 58 windows, so it takes at least 13 minutes.

Prompts are cut from the corpus by their name, so this command needs no plan file. Their texts and exact lengths
therefore differ from those of sweeps recorded before this version: do not compare its numbers with older ones.

Exit code: 0 done, 1 a window was not valid (a stream ended or a prompt was still filling), 2 the server or a file could
not be used.
"""

import argparse
import math
import re
import statistics
import sys
import time
from pathlib import Path

if __package__:
    from ..matrix_benchmark import message
    from . import client
else:
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
    import client
    from matrix_benchmark import message

DEFAULT_GROUPS = "1:8,2:8,3:7,4:6"
MODES = ("greedy", "sampled")
REPLY_TOKENS = 32000            # more than any window decodes


class Sweep(client.Workload):
    def __init__(self, server: client.Server, args):
        super().__init__(server, args.corpus)
        self.args = args

    def cell(self, streams: int, mode: str, group: int) -> dict:
        """One window of ``streams`` streams. The groups of every width take the mode's texts from the first on, so the
        widths share texts."""
        live = []
        for i in range(streams):
            name = f"sweep/{mode}/s{i}"
            text = self.excerpt(f"sweep/{mode}/text{group * streams + i}", self.args.prompt_tokens)
            live.append(client.Reply(self.server, [client.user(message(name, text))], REPLY_TOKENS, name, mode))
        try:
            self.wait_until_live(live)
            time.sleep(self.args.settle)
            before, begin = self.server.stats(), time.perf_counter()
            time.sleep(self.args.window)
            after, end = self.server.stats(), time.perf_counter()
            running = all(reply.ended is None for reply in live)
        finally:
            for reply in live:
                reply.cancel()
            self.drain()
        return {"label": self.args.label, "c": streams, "mode": mode, "group": group,
                **window(before, after, end - begin, streams, running)}

    def run(self) -> int:
        results = []
        for streams, groups in self.args.groups:
            for mode in MODES:
                for group in range(groups):
                    results.append(self.cell(streams, mode, group))
                    print(" ".join(f"{name}={round(value, 2) if isinstance(value, float) else value}"
                                   for name, value in results[-1].items()), flush=True)
                    client.save(self.args.out, results)
        invalid = sum(not result["valid"] for result in results)
        print(f"{'FAILED' if invalid else 'done'}: {invalid} of {len(results)} windows were not valid")
        return client.FAILED if invalid else client.PASSED


def window(before: dict, after: dict, seconds: float, streams: int, running: bool) -> dict:
    """What two readings of /stats say of the time between them."""
    drafting, earlier = after.get("dspark") or {}, before.get("dspark") or {}
    rounds, rounds_before = (part.get("verify_rounds_by_active") or {} for part in (drafting, earlier))
    verified = {width: count - rounds_before.get(width, 0) for width, count in rounds.items()}
    tokens = after["totals"]["generated_tokens_live"] - before["totals"]["generated_tokens_live"]
    lanes, lanes_after = before["load"]["lanes"], after["load"]["lanes"]
    valid = (running and lanes.get("decode", 0) == streams and not lanes.get("prefill")
             and not lanes_after.get("prefill"))
    return {"tok_s": tokens / seconds, "tokens": tokens, "window_s": seconds,
            "rounds": after["totals"]["rounds"] - before["totals"]["rounds"], "valid": valid,
            "verify_rounds_by_active": {width: count for width, count in verified.items() if count},
            "bypass_rounds": drafting.get("bypass_rounds", 0) - earlier.get("bypass_rounds", 0),
            "ordinary_lane_rounds": drafting.get("ordinary_lane_rounds", 0) - earlier.get("ordinary_lane_rounds", 0)}


def groups_of(path) -> dict:
    """{(streams, mode, group): (tokens a second, tokens of one stream in one round, milliseconds a round)}."""
    found = {}
    for result in client.load(path):
        key = result["c"], result["mode"], result["group"]
        if not result["valid"]:
            print(f"{path}: the window of {key} is not valid and is left out")
            continue
        rounds = sum(result["verify_rounds_by_active"].values()) or result["bypass_rounds"] or result["rounds"]
        found[key] = result["tok_s"], result["tokens"] / rounds / result["c"], 1e3 * result["window_s"] / rounds
    return found


def compare(args) -> int:
    reference = groups_of(args.reference)
    for path in args.candidates:
        candidate = groups_of(path)
        print(f"{args.reference} -> {path}")
        if not set(reference) & set(candidate):
            raise client.CannotCheck("the files have no group in common")
        for streams in sorted({key[0] for key in candidate}):
            for mode in (*MODES, "both"):
                keys = [key for key in candidate if key in reference and key[0] == streams and mode in (key[1], "both")]
                if len(keys) < 2:
                    print(f"C{streams:<2} {mode:7} {len(keys)} groups in common: too few to compare")
                    continue
                logs = [math.log(candidate[key][0] / reference[key][0]) for key in keys]
                ratio, error = math.exp(statistics.mean(logs)), statistics.stdev(logs) / len(logs) ** 0.5
                (rate_a, tokens_a, ms_a), (rate_b, tokens_b, ms_b) = (
                    [statistics.mean(run[key][i] for key in keys) for i in range(3)] for run in (reference, candidate))
                print(f"C{streams:<2} {mode:7} {len(keys):2} groups: tok/s {rate_a:.1f} -> {rate_b:.1f} "
                      f"x{ratio:.3f} +-{error:.3f} | tokens a round {tokens_a:.2f} -> {tokens_b:.2f} "
                      f"x{tokens_b / tokens_a:.3f} | ms a round {ms_a:.2f} -> {ms_b:.2f} x{ms_b / ms_a:.3f}")
    return client.PASSED


def group_counts(text: str) -> list[tuple[int, int]]:
    """An argparse type: STREAMS:GROUPS,..."""
    found = []
    for part in text.split(","):
        match = re.fullmatch("([1-9][0-9]*):([1-9][0-9]*)", part)
        if not match:
            raise argparse.ArgumentTypeError(f"{part}: STREAMS:GROUPS is needed, such as 4:6")
        found.append((int(match[1]), int(match[2])))
    return found


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="measure one server")
    run.add_argument("label")
    run.add_argument("out")
    client.add_server(run)
    client.add_corpus(run)
    run.add_argument("--groups", type=group_counts, default=DEFAULT_GROUPS, help="STREAMS:GROUPS,... (%(default)s)")
    run.add_argument("--prompt-tokens", type=int, default=8192)
    run.add_argument("--window", type=float, default=12.0, help="seconds measured (default %(default)s)")
    run.add_argument("--settle", type=float, default=1.5, help="seconds before the window (default %(default)s)")
    run.set_defaults(func=lambda args: Sweep(client.Server(args.url, args.model), args).run())
    pair = commands.add_parser("compare", help="candidates against a reference, group by group")
    pair.add_argument("reference")
    pair.add_argument("candidates", nargs="+", metavar="CANDIDATE.json")
    pair.set_defaults(func=compare)
    args = parser.parse_args(argv)
    return client.run(args.func, args)


if __name__ == "__main__":
    sys.exit(main())
