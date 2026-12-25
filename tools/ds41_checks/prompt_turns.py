"""Whose prompt runs when? Prompts that meet other prompts, and replies that meet prompts.

  prompt_turns.py run LABEL OUT.json --corpus corpus.txt [--url URL] [--model NAME] [--parts PART,...]
  prompt_turns.py compare REFERENCE.json CANDIDATE.json

  alone         prompts of 300, 4,000, 30,000 and 90,000 tokens with nothing else running: first token, tokens a second
  append        a 100-token message to a cached 100,000-token chat while a 60,000-token prompt fills, sent at four
                moments of that fill; the long prompt once in the foreground, once with priority "background"
  reply_beside  a reply of 1,500 tokens while a 90,000-token prompt of either priority fills, or while a 1,500-token
                message arrives ("turn")
  short         a 60,000-token prompt beside an endless row of 2,000-token prompts, two at a time
  among         a 300-token message sent among five prompts of 24,000 tokens
  wave          eight prompts of 24,000 tokens at once
  cached        only the first line of ``append``; not run by default

Run it after a change to scheduling, priorities, prompt chunks or prompt speed. All parts together took six to ten
minutes on eight V100s. Nothing else may use the server.

``compare`` prints reference and candidate side by side for every item: the mean of its repeats, the ratio and the range
of the repeats. Many items have only one to four repeats, so a ratio inside the range shows nothing. There is no pass or
fail: a schedule trades one side for the other, so read all parts together, and use sessions.py for the whole.

Exit code: 0 done, 2 the server or a file could not be used.
"""

import argparse
import statistics
import sys
import threading
import time

if __package__:
    from . import client
else:
    import client

BACKGROUND = {"priority": "background"}
PRIORITIES = {"foreground": {}, "background": BACKGROUND}
CHAT_TOKENS, REPLY_TOKENS = 100000, 1500
APPEND_AFTER_S = (0.3, 1.2, 2.6, 4.1)       # into the long prompt's fill
SHORT_LEAD_S, AMONG_LEAD_S = 1.0, 1.5       # the other prompts' head start
UNDER_WAY = 40                              # pieces of text after which a reply counts as decoding steadily
DEFAULT_PARTS = ("alone", "append", "reply_beside", "short", "among", "wave")
PARTS = (*DEFAULT_PARTS, "cached")


class Turns(client.Workload):
    def first_token(self, messages: list, max_tokens: int, name: str, **options) -> float:
        """One request, waited for: the seconds to its first token."""
        return self.finished(self.reply(messages, max_tokens, name, **options), name).first_token_s()

    def chat(self) -> list:
        """A cached conversation of CHAT_TOKENS tokens."""
        base = [self.user("chat", CHAT_TOKENS)]
        self.whole(base, "chat")
        return [*base, client.assistant("OK.")]

    def alone(self) -> dict:
        found = {}
        for tokens, repeats in ((300, 4), (4000, 3), (30000, 3), (90000, 2)):
            replies = [self.finished(self.reply([self.user(f"alone {tokens} {i}", tokens)], 2, "alone"), "alone")
                       for i in range(repeats)]
            rates = [client.prompt_rate(reply) for reply in replies]
            found[tokens] = {"ttft_s": [reply.first_token_s() for reply in replies],
                             "tok_s": [rate["tok_s"] for rate in rates],
                             "gpu_tok_s": [rate["gpu_tok_s"] for rate in rates]}
        return found

    def appends_alone(self, base: list) -> list[float]:
        return [self.first_token([*base, self.user(f"a {i}", 100)], 8, f"a {i}") for i in range(4)]

    def cached(self) -> dict:
        return {"alone": self.appends_alone(self.chat())}

    def append(self) -> dict:
        base = self.chat()
        found = {"alone": self.appends_alone(base)}
        for kind, options in PRIORITIES.items():
            found[kind] = []
            for i, wait in enumerate(APPEND_AFTER_S):
                long = self.reply([self.user(f"long {kind} {i}", 60000)], 1, "long", **options)
                time.sleep(wait)
                name = f"{kind} {i}"
                found[kind].append(self.first_token([*base, self.user(name, 100)], 8, name))
                self.finished(long, "long")
        return found

    def reply_rate(self, reply: client.Reply) -> float:
        """Tokens a second from the first to the last text."""
        return reply.usage["completion_tokens"] / (reply.times[-1] - reply.times[0])

    def one_beside(self, base: list, kind: str, options: dict, tokens: int, i: int) -> dict:
        """A reply, and a prompt of ``tokens`` tokens sent once the reply is under way."""
        name = f"reply {kind} {tokens} {i}"
        reply = self.reply([*base, self.user(name, 200)], REPLY_TOKENS, name)
        while len(reply.times) < UNDER_WAY:
            if reply.ended is not None:
                raise client.CannotCheck(f"{name}: it ended early: {reply.error}")
            time.sleep(0.01)
        begin = time.perf_counter()
        # A short one continues the same cached chat, as the next turn of a second session would.
        messages = ([*base, self.user(f"o {kind} {i}", tokens)] if tokens < 10000 else
                    [self.user(f"beside {kind} {i}", tokens)])
        other = self.reply(messages, 1, "o", **options)
        self.finished(reply, name)
        end = time.perf_counter()
        self.finished(other, "the prompt beside it")
        gaps = client.token_gaps([reply], begin, end)
        return {"reply_events_s": sum(begin < at <= end for at in reply.times) / (end - begin),
                "reply_s": end - begin, "whole_tok_s": self.reply_rate(reply), "gap_p99_ms": gaps["gap_p99_ms"],
                "gap_max_ms": gaps["gap_max_ms"], "other_ttft_s": other.first_token_s()}

    def reply_beside(self) -> dict:
        base, found = self.chat(), {"alone": []}
        for i in range(3):
            name = f"ra {i}"
            reply = self.finished(self.reply([*base, self.user(name, 200)], REPLY_TOKENS, name), name)
            found["alone"].append(self.reply_rate(reply))
        for kind, options, tokens in (("foreground", {}, 90000), ("background", BACKGROUND, 90000),
                                      ("turn", BACKGROUND, 1500), ("foreground turn", {}, 1500)):
            found[kind] = [self.one_beside(base, kind, options, tokens, i) for i in range(2)]
        return found

    def feed(self, name: str, stop: threading.Event, sent: list, errors: list) -> None:
        """Send one 2,000-token prompt after another until ``stop``; ``sent``: the seconds to each one's first token."""
        i = 0
        try:
            while not stop.is_set():
                sent.append(self.first_token([self.user(f"short {name} {i}", 2000)], 1, "s"))
                i += 1
        except Exception as error:      # noqa: BLE001 - raised by ``short``, once both feeders have ended
            errors.append(repr(error))

    def short(self) -> dict:
        found = {}
        for kind, options in PRIORITIES.items():
            stop, sent, errors = threading.Event(), [], []
            feeders = [threading.Thread(target=self.feed, args=(f"{kind}{k}", stop, sent, errors)) for k in range(2)]
            for feeder in feeders:
                feeder.start()
            try:
                time.sleep(SHORT_LEAD_S)
                held = self.first_token([self.user(f"held {kind}", 60000)], 1, "held", **options)
            finally:
                stop.set()
                for feeder in feeders:
                    feeder.join()
            if errors:
                raise client.CannotCheck(errors[0])
            found[kind] = {"ttft_s": held, "shorts": len(sent), "short_mean_s": statistics.mean(sent),
                           "short_max_s": max(sent)}
        return found

    def among(self) -> list[dict]:
        found = []
        for i in range(3):
            others = [self.reply([self.user(f"among {i} {k}", 24000)], 1, "among") for k in range(5)]
            time.sleep(AMONG_LEAD_S)
            first = self.first_token([self.user(f"among {i} s", 300)], 1, "among s")
            found.append({"short_s": first,
                          "long_s": [self.finished(other, "among").first_token_s() for other in others]})
        return found

    def wave(self) -> list[dict]:
        replies = [self.reply([self.user(f"wave 0 {k}", 24000)], 2, "wave") for k in range(8)]
        first = sorted(self.finished(reply, "wave").first_token_s() for reply in replies)
        return [{"mean_s": statistics.mean(first), "first_s": first[0], "last_s": first[-1]}]


def measure(args) -> int:
    server = client.Server(args.url, args.model)
    turns, result = Turns(server, args.corpus), {"label": args.label}
    for part in args.parts:
        turns.drain()
        result[part] = getattr(turns, part)()
        for name, values in items(result[part], (part,)).items():
            print(f"{args.label} {name}: {' '.join(f'{value:.4g}' for value in values)}", flush=True)
        client.save(args.out, result)
    result["memory"] = (server.stats().get("kv") or {}).get("memory")
    print(f"{args.label} KV memory: {result['memory']}")
    client.save(args.out, result)
    return client.PASSED


def items(value, name: tuple = ()) -> dict[str, list[float]]:
    """{item: its values}: the numbers inside ``value`` by their path. The entries of a list are repeats of one item."""
    if isinstance(value, dict):
        parts = [items(inner, (*name, str(key))) for key, inner in value.items()]
    elif isinstance(value, list):
        parts = [items(inner, name) for inner in value]
    else:
        return {" ".join(name): [value]} if isinstance(value, (int, float)) and not isinstance(value, bool) else {}
    found = {}
    for part in parts:
        for key, values in part.items():
            found.setdefault(key, []).extend(values)
    return found


def compare(args) -> int:
    reference, candidate = (items({name: value for name, value in client.load(path).items() if name != "label"})
                            for path in (args.reference, args.candidate))
    shared = [name for name in reference if name in candidate]
    if not shared:
        raise client.CannotCheck("the files have no item in common")

    def show(values):
        text = f"{statistics.mean(values):.4g}"
        return text if len(values) == 1 else f"{text} [{min(values):.4g}..{max(values):.4g}]"

    print(f"{'item':44} {'reference':>32} {'candidate':>32}  ratio of means")
    for name in shared:
        a, b = reference[name], candidate[name]
        ratio = f"x{statistics.mean(b) / statistics.mean(a):.3f}" if statistics.mean(a) else "-"
        print(f"{name:44} {show(a):>32} {show(b):>32}  {ratio}")
    missing = sorted(set(reference) ^ set(candidate))
    if missing:
        print(f"only in one file: {', '.join(missing)}")
    return client.PASSED


def part_list(text: str) -> list[str]:
    parts = text.split(",")
    unknown = [part for part in parts if part not in PARTS]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown {', '.join(unknown)}; the parts are {', '.join(PARTS)}")
    return parts


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="measure one server")
    run.add_argument("label")
    run.add_argument("out")
    client.add_server(run)
    client.add_corpus(run)
    run.add_argument("--parts", type=part_list, default=list(DEFAULT_PARTS), help=f"from {','.join(PARTS)}")
    run.set_defaults(func=measure)
    pair = commands.add_parser("compare", help="two results side by side")
    pair.add_argument("reference")
    pair.add_argument("candidate")
    pair.set_defaults(func=compare)
    args = parser.parse_args(argv)
    return client.run(args.func, args)


if __name__ == "__main__":
    sys.exit(main())
