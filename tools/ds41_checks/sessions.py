"""How long does the same agent-like work take, and how does each turn of it feel?

  sessions.py run LABEL OUT.json --corpus corpus.txt [--url URL] [--model NAME] [--mode sampled|greedy]
                  [--contexts 8000,64000,250000] [--sessions 2,4,8] [--turns 6] [--reply 400]
  sessions.py compare A1.json C1.json C2.json A2.json

A cell is S sessions that continue one cached conversation of C tokens. Each session runs its turns one after another: a
new message of 600 to 40,000 tokens (the sessions are at different places of the same cycle of sizes), then a reply of
exactly --reply tokens. The next turn's history holds a FIXED text in place of the reply, so every server gets the same
tokens whatever it answered. Nothing else may use the server.

Printed for each cell: the seconds until the last session ended (wall_s), the sum of all turns, the time to the first
token (mean and 90th percentile), the decode rate of a reply (mean and 10th percentile) and the 99th percentile of the
token gaps. ``wall_s`` is the one to judge by: it holds the whole trade between prompts and replies.

``compare`` groups the runs by the first letter of their LABEL; the first file's group is the reference. It prints the
ratio of the means and each side's spread (largest run / smallest run): a ratio inside the spread shows nothing. There
is no pass or fail. Contexts of 8,000 and 100,000 with 2, 4, 8 and 12 sessions of four turns took about 12 minutes on
eight V100s. The texts are cut from source code and documentation, so tool calls and thinking are not covered; use
tools/agent_replay.py for those.

Exit code: 0 done, 2 the server or a file could not be used.
"""

import statistics
import sys
import threading
import time

if __package__:
    from . import client
else:
    import client

SIZES = (600, 3000, 20000, 1200, 9000, 600, 40000, 2000)
STAGGER_S = 0.35                # between the sessions' starts, so that their turns are never in step


class Sessions(client.Workload):
    def __init__(self, server: client.Server, args):
        super().__init__(server, args.corpus, args.mode)
        self.args = args

    def cell(self, context: int, sessions: int) -> dict:
        name = f"sessions base {context}"
        first = self.user(name, context)
        self.whole([first], name)
        turns, errors = [], []          # list.append is atomic
        begin = time.perf_counter()

        def session(i):
            messages = [first, client.assistant("OK.")]
            try:
                for turn in range(self.args.turns):
                    size, name = SIZES[(3 * i + turn) % len(SIZES)], f"s {context} {sessions} {i} {turn}"
                    messages.append(self.user(name, size))
                    reply = self.finished(self.reply(list(messages), self.args.reply, name), name)
                    if len(reply.times) < 2:
                        raise client.CannotCheck(f"{name}: a reply of {self.args.reply} tokens came in one piece")
                    usage = reply.usage
                    turns.append({
                        "session": i, "turn": turn, "size": size, "tokens": usage["completion_tokens"],
                        "sent": reply.sent - begin, "first": reply.times[0] - begin, "last": reply.times[-1] - begin,
                        "cached": usage["prompt_tokens_details"]["cached_tokens"], "prompt": usage["prompt_tokens"],
                        "gaps": [round(1e3 * (b - a), 1) for a, b in zip(reply.times, reply.times[1:])]})
                    messages.append(client.assistant(self.user(f"reply {name}", 400)["content"][-1500:]))
            except Exception as error:      # noqa: BLE001 - raised below, once every session has ended
                errors.append(repr(error))

        threads = [threading.Thread(target=session, args=(i,)) for i in range(sessions)]
        for thread in threads:
            thread.start()
            time.sleep(STAGGER_S)
        for thread in threads:
            thread.join()
        if errors:
            raise client.CannotCheck("; ".join(errors))
        return {"context": context, "sessions": sessions, "wall": time.perf_counter() - begin, "turns": turns}

    def run(self) -> int:
        rows = []
        for context in self.args.contexts:
            for sessions in self.args.sessions:
                rows.append(self.cell(context, sessions))
                print(f"{context} x{sessions}: "
                      + " ".join(f"{name}={value:.2f}" for name, value in measure(rows[-1]).items()), flush=True)
                client.save(self.args.out, {"label": self.args.label, "rows": rows})
                self.drain()
        return client.PASSED


def measure(row: dict) -> dict:
    """The metrics of one cell."""
    turns = row["turns"]
    rates = sorted((turn["tokens"] - 1) / (turn["last"] - turn["first"]) for turn in turns)
    first = sorted(turn["first"] - turn["sent"] for turn in turns)
    gaps = sorted(gap for turn in turns for gap in turn["gaps"])
    return {"wall_s": row["wall"], "turn_s": sum(turn["last"] - turn["sent"] for turn in turns),
            "ttft_mean_s": statistics.mean(first), "ttft_p90_s": client.quantile(first, 0.9),
            "decode_mean": statistics.mean(rates), "decode_p10": client.quantile(rates, 0.1),
            "gap_p99_ms": client.quantile(gaps, 0.99)}


def compare(args) -> int:
    arms = {}
    for path in args.runs:
        run = client.load(path)
        arms.setdefault(run["label"][0], []).append({(row["context"], row["sessions"]): measure(row)
                                                     for row in run["rows"]})
    if len(arms) < 2:
        raise client.CannotCheck("runs with two different first letters in their LABEL are needed")
    (name_a, reference), *others = arms.items()
    for name_b, candidate in others:
        print(f"{name_b} against {name_a}: mean {name_a} -> mean {name_b}, their ratio "
              f"[spread of {name_a}, spread of {name_b}]")
        for cell in dict.fromkeys(cell for run in (*reference, *candidate) for cell in run):
            if not all(cell in run for run in (*reference, *candidate)):
                print(f"{cell[0]:>7} x{cell[1]}: not in every run")
                continue
            parts = []
            for metric in reference[0][cell]:
                a, b = ([run[cell][metric] for run in arm] for arm in (reference, candidate))
                mean_a, mean_b = statistics.mean(a), statistics.mean(b)
                parts.append(f"{metric} {mean_a:.2f}->{mean_b:.2f} x{mean_b / mean_a:.3f} "
                             f"[{max(a) / min(a):.2f}, {max(b) / min(b):.2f}]")
            print(f"{cell[0]:>7} x{cell[1]}: " + "; ".join(parts))
    return client.PASSED


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="measure one server")
    run.add_argument("label")
    run.add_argument("out")
    client.add_server(run)
    client.add_corpus(run)
    run.add_argument("--contexts", type=client.integers, default=[8000, 64000, 250000])
    run.add_argument("--sessions", type=client.integers, default=[2, 4, 8])
    run.add_argument("--turns", type=int, default=6)
    run.add_argument("--reply", type=int, default=400, help="tokens of each reply (default %(default)s)")
    run.add_argument("--mode", choices=("sampled", "greedy"), default="sampled")
    run.set_defaults(func=lambda args: Sessions(client.Server(args.url, args.model), args).run())
    group = commands.add_parser("compare", help="runs of a reference and of candidates")
    group.add_argument("runs", nargs="+")
    group.set_defaults(func=compare)
    args = parser.parse_args(argv)
    return client.run(args.func, args)


if __name__ == "__main__":
    sys.exit(main())
