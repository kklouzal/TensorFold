"""What does a new prompt cost the streams that are decoding, and what do they cost it?

  fill_grid.py run LABEL OUT.json --corpus corpus.txt [--url URL] [--model NAME] [--mode sampled|greedy]
                   [--contexts 8000,64000,256000,700000] [--live 1,2,4,8,12] [--fills 2000,20000,200000]
                   [--fill-seconds 25]
  fill_grid.py compare A1.json B1.json B2.json A2.json

For each context C (tokens):

  cold     a prompt of C tokens with nothing else running: its rate
  append   each fill size appended to that prompt, nothing else running: its rate
  greedy   64 greedy tokens after a 20,000-token append; ``compare`` prints whether the runs gave the same tokens
           (reference against reference shows how repeatable that is)
  decode   for each N of --live: N streams that continue the prompt, eight seconds alone
  beside   the same streams while another append of each fill size runs: their summed decode rate and the gaps between
           their tokens from the moment the append is sent to its first token, and the append's own rate

An append that still runs after --fill-seconds is cancelled; its rate is then taken from the server's progress events.
A cell whose requests do not fit the KV pool is skipped and listed. Nothing else may use the server. Recorded runs of
three or four contexts with two to four stream counts took 16 to 18 minutes on eight V100s.

``compare`` groups the runs by the first letter of their LABEL; A is the reference. For each cell it prints the ratio of
the means and, in brackets, each side's spread (largest run / smallest run): a ratio inside the spread shows nothing.
Run the servers in the order A B B A, each in a fresh process. There is no pass or fail. For whole-matrix speed with a
predeclared verdict use tools/matrix_benchmark.py.

Exit code: 0 done, 2 the server or a file could not be used.
"""

import statistics
import sys
import time

if __package__:
    from . import client
else:
    import client

ALONE_S, SETTLE_S = 8.0, 2.0    # the window of the streams alone, and the wait before it
LIVE_TOKENS = 16000             # the reply length of a stream that should outlast its cell


def repeats(fill: int) -> int:
    """How often a cell with this fill size runs."""
    return 6 if fill <= 4000 else 2 if fill <= 40000 else 1


def short(value) -> str:
    """A result row's value for the log, without the list of gaps."""
    if isinstance(value, dict):
        return "(" + " ".join(f"{name}={short(item)}" for name, item in value.items() if name != "gaps_ms") + ")"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


class Grid(client.Workload):
    def __init__(self, server: client.Server, args):
        super().__init__(server, args.corpus, args.mode)
        self.args, self.rows = args, []

    def record(self, **row):
        self.rows.append(row)
        print(" ".join(f"{name}={short(value)}" for name, value in row.items()), flush=True)
        client.save(self.args.out, {"label": self.args.label, "mode": self.mode, "rows": self.rows})

    @staticmethod
    def window(live: list, begin: float, end: float, before: dict, after: dict) -> dict:
        """The decoding of the ``live`` streams between two readings of /stats."""
        made = after["totals"]["generated_tokens_live"] - before["totals"]["generated_tokens_live"]
        return {"seconds": end - begin, "decode_tokens": made, **client.token_gaps(live, begin, end)}

    def beside(self, live: list, base: list, fill: int, name: str) -> tuple[dict, dict]:
        """One append beside ``live``: (their window, its own rate)."""
        before, begin = self.server.stats(), time.perf_counter()
        reply = self.reply([*base, self.user(name, fill)], 1, name)
        while reply.ended is None and time.perf_counter() - begin < self.args.fill_seconds:
            time.sleep(0.005)
        whole = reply.ended is not None
        end = reply.ended if whole else time.perf_counter()
        window = self.window(live, begin, end, before, self.server.stats())
        if whole:
            return window, client.prompt_rate(self.finished(reply, name))
        reply.cancel()
        (start, first), (stop, last) = (reply.progress[0], reply.progress[-1]) if reply.progress else ((0, 0), (0, 0))
        return window, {"new": last - first, "tok_s": (last - first) / (stop - start) if stop > start else None,
                        "cancelled_after_s": end - begin}

    def alone(self, context: int) -> list:
        """The cells of one context with nothing else running; the conversation the streams continue."""
        name = f"base {context}"
        first = self.user(name, context)
        self.record(kind="cold", context=context, fill=client.prompt_rate(self.whole([first], name)))
        base = [first, client.assistant("OK.")]
        for fill in self.args.fills:
            for k in range(repeats(fill)):
                name = f"alone {context} {fill} {k}"
                rate = client.prompt_rate(self.whole([*base, self.user(name, fill)], name))
                self.record(kind="append", context=context, size=fill, repeat=k, fill=rate)
        name = f"greedy {context}"
        reply = self.finished(client.Reply(self.server, [*base, self.user(name, 20000)], 64, name, "greedy"), name)
        self.record(kind="greedy", context=context, sha=reply.timing.get("token_sha"))
        return base

    def with_streams(self, context: int, count: int, base: list):
        """The cells of ``count`` live streams."""
        names = [f"live {context} {count} {i}" for i in range(count)]
        live = [self.reply([*base, self.user(name, 200)], LIVE_TOKENS, name) for name in names]
        try:
            self.wait_until_live(live)
            time.sleep(SETTLE_S)
            before, begin = self.server.stats(), time.perf_counter()
            time.sleep(ALONE_S)
            window = self.window(live, begin, time.perf_counter(), before, self.server.stats())
            self.record(kind="decode", context=context, live=count, window=window)
            for fill in self.args.fills:
                for k in range(repeats(fill)):
                    window, own = self.beside(live, base, fill, f"beside {context} {count} {fill} {k}")
                    time.sleep(0.5)
                    self.record(kind="beside", context=context, live=count, size=fill, repeat=k, window=window,
                                fill=own, valid=all(reply.ended is None for reply in live))
        finally:
            for reply in live:
                reply.cancel()
            self.drain()

    def run(self) -> int:
        began = time.perf_counter()
        for context in self.args.contexts:
            base = self.alone(context)
            for count in self.args.live:
                pool = self.server.stats()["kv"]["pool_tokens"]
                if count * (context + LIVE_TOKENS + 500) + 2 * context + max(self.args.fills) > pool:
                    self.record(kind="skipped", context=context, live=count,
                                reason=f"needs more than the {pool}-token pool")
                    continue
                self.with_streams(context, count, base)
        print(f"done in {(time.perf_counter() - began) / 60:.1f} min")
        return client.PASSED


def cells(rows: list[dict]) -> dict:
    """{cell: its metrics} of one run, the repeats of a cell pooled: decode tokens over seconds, all the gaps, the mean
    of the fill rates."""
    groups = {}
    for row in rows:
        if row["kind"] not in ("skipped", "greedy") and row.get("valid", True):
            groups.setdefault((row["kind"], row["context"], row.get("live", 0), row.get("size", 0)), []).append(row)
    found = {}
    for cell, group in groups.items():
        metrics = found[cell] = {}
        if "window" in group[0]:
            windows = [row["window"] for row in group]
            gaps = sorted(gap for window in windows for gap in window["gaps_ms"])
            metrics["decode_tok_s"] = (sum(window["decode_tokens"] for window in windows)
                                       / sum(window["seconds"] for window in windows))
            metrics["gap_p50_ms"], metrics["gap_p99_ms"] = (client.quantile(gaps, share) if gaps else 0
                                                            for share in (0.5, 0.99))
        if "fill" in group[0]:
            for name in ("tok_s", "gpu_tok_s", "ttft_s"):
                values = [row["fill"][name] for row in group if row["fill"].get(name)]
                if values:
                    metrics["fill_tok_s" if name == "tok_s" else name] = statistics.mean(values)
    return found


def compare(args) -> int:
    runs = [client.load(path) for path in args.runs]
    arms = {}
    for run in runs:
        arms.setdefault(run["label"][0].upper(), []).append(cells(run["rows"]))
    if "A" not in arms or len(arms) < 2:
        raise client.CannotCheck("runs of a reference (a LABEL that starts with A) and of a candidate are needed")
    tokens = [(run["label"], {row["context"]: row["sha"] for row in run["rows"] if row["kind"] == "greedy"})
              for run in runs]
    for context in tokens[0][1]:
        print(f"greedy tokens at {context}: "
              + " ".join(f"{label}={str(shas.get(context))[:8]}" for label, shas in tokens))
    reference = arms.pop("A")
    for name, candidate in sorted(arms.items()):
        print(f"{name} against A: mean A -> mean {name}, their ratio [spread of A, spread of {name}]")
        for cell in dict.fromkeys(cell for run in (*reference, *candidate) for cell in run):
            kind, context, live, fill = cell
            title = f"{kind:>7} context {context:>7} live {live:>2} fill {fill:>7}: "
            if not all(cell in run for run in (*reference, *candidate)):
                print(title + "not valid in every run")
                continue
            parts = []
            for metric in reference[0][cell]:
                a, b = ([run[cell].get(metric) for run in arm] for arm in (reference, candidate))
                if all(a) and all(b):
                    mean_a, mean_b = statistics.mean(a), statistics.mean(b)
                    parts.append(f"{metric} {mean_a:.2f}->{mean_b:.2f} x{mean_b / mean_a:.3f} "
                                 f"[{max(a) / min(a):.3f}, {max(b) / min(b):.3f}]")
            print(title + "; ".join(parts))
    return client.PASSED


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="measure one server")
    run.add_argument("label")
    run.add_argument("out")
    client.add_server(run)
    client.add_corpus(run)
    run.add_argument("--contexts", type=client.integers, default=[8000, 64000, 256000, 700000])
    run.add_argument("--live", type=client.integers, default=[1, 2, 4, 8, 12])
    run.add_argument("--fills", type=client.integers, default=[2000, 20000, 200000])
    run.add_argument("--mode", choices=("sampled", "greedy"), default="sampled")
    run.add_argument("--fill-seconds", type=float, default=25.0)
    run.set_defaults(func=lambda args: Grid(client.Server(args.url, args.model), args).run())
    group = commands.add_parser("compare", help="runs of a reference and of candidates")
    group.add_argument("runs", nargs="+")
    group.set_defaults(func=compare)
    args = parser.parse_args(argv)
    return client.run(args.func, args)


if __name__ == "__main__":
    sys.exit(main())
