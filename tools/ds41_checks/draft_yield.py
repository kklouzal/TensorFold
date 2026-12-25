"""Does the drafter still start well after a prompt? Tokens per verify round in the first 64 tokens of a reply.

  draft_yield.py run OUT.json --corpus corpus.txt [--url URL] [--model NAME]
  draft_yield.py compare REFERENCE.json CANDIDATE.json

The drafter's context is the last 128 rows of the prompt. Wrong rows or positions there never change the text, because
the target checks every draft. They only make fewer drafts right, first of all just behind the prompt. So ``run`` sends
greedy requests of 64 tokens, four at a time, 24 texts for each of eight prompt lengths (380 to 16,504 tokens, some of
them just past a prompt chunk), and divides the tokens by the verify rounds that /stats counted. Nothing else may use
the server meanwhile. It took three to four minutes on eight V100s.

``compare`` prints the ratio for each length and the spread to expect from chance alone (two standard errors, at 1.8
tokens a round). There is no pass or fail: a drop larger than that spread, or a small drop at most lengths, is a reason
to look for wrong drafter rows. It cannot show a wrong target; use prompt_rows.py and forced_decode.py.

Exit code: 0 done, 1 the server counted a prompt differently from its own /v1/tokenize, 2 the server or a file could not
be used.
"""

import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from . import client
else:
    import client

LENGTHS = {"400": (380, 420), "700": (640, 760), "900": (820, 1000), "1500": (1300, 1700), "3000": (2600, 3400),
           "8192+20..120": (8212, 8312), "9000": (8900, 9400), "16384+20..120": (16404, 16504)}
TEXTS, STREAMS, REPLY_TOKENS = 24, 4, 64
ROUND_DEVIATION = 1.8           # standard deviation of the tokens of one round
CORPUS_MARGIN = 200000          # characters a text may need after its start


class DraftYield:
    def __init__(self, server: client.Server, corpus: Path):
        self.server, self.text = server, corpus.read_text(encoding="utf-8")
        if len(self.text) <= CORPUS_MARGIN:
            raise client.CannotCheck(f"the corpus needs more than {CORPUS_MARGIN} characters")

    @staticmethod
    def messages(text: str) -> list:
        return [client.user(text + "\n\nContinue this text.")]

    def tokens(self, text: str) -> int:
        """The length of the whole prompt around ``text``."""
        return self.server.call("/v1/tokenize", self.server.body(self.messages(text), False))["count"]

    def cut(self, low: int, high: int, start: int) -> tuple[str, int]:
        """(corpus text from ``start`` whose whole prompt has ``low`` to ``high`` tokens, that number)."""
        short, long = 0, high * 12
        while long - short > 1:
            length = (short + long) // 2
            count = self.tokens(self.text[start:start + length])
            if low <= count <= high:
                return self.text[start:start + length], count
            if count < low:
                short = length
            else:
                long = length
        if start + 5000 >= len(self.text):
            raise client.CannotCheck(f"no text of {low} to {high} tokens found; does /v1/tokenize count correctly?")
        return self.cut(low, high, start + 5000)

    def rounds(self) -> tuple[int, int]:
        """(verify rounds counted once for each stream in them, ordinary rounds) so far."""
        drafting = self.server.draft_stats()
        verified = sum(int(width) * rounds for width, rounds in drafting["verify_rounds_by_active"].items())
        return verified, drafting.get("bypass_rounds", 0)

    def usage(self, text: str) -> dict:
        return self.server.chat(self.messages(text), False, max_tokens=REPLY_TOKENS, temperature=0,
                                ignore_eos=True)["usage"]

    def run(self, out) -> int:
        rng, results, miscounted = random.Random(41), {}, 0
        for name, (low, high) in LENGTHS.items():
            texts = [self.cut(low, high, rng.randrange(0, len(self.text) - CORPUS_MARGIN)) for _ in range(TEXTS)]
            before = self.rounds()
            with ThreadPoolExecutor(STREAMS) as pool:
                usages = list(pool.map(self.usage, [text for text, _ in texts]))
            after = self.rounds()
            miscounted += sum(usage["prompt_tokens"] != count for usage, (_, count) in zip(usages, texts))
            tokens = sum(usage["completion_tokens"] for usage in usages)
            verified, ordinary = after[0] - before[0], after[1] - before[1]
            if not verified:
                raise client.CannotCheck(f"no verify round ran at {name} tokens: the server does not draft")
            results[name] = (tokens, verified, ordinary)
            print(f"{name:14} {tokens} tokens, {verified} verify rounds, {ordinary} ordinary rounds: "
                  f"{tokens / verified:.2f} tokens a round", flush=True)
        client.save(out, results)
        if miscounted:
            print(f"FAILED: {miscounted} prompts had another length than /v1/tokenize gave")
        return client.FAILED if miscounted else client.PASSED


def compare(args) -> int:
    reference, candidate = client.load(args.reference), client.load(args.candidate)
    for name in LENGTHS:
        if name not in reference or name not in candidate:
            raise client.CannotCheck(f"a file has no result for {name} tokens")
        (tokens_a, rounds_a, _), (tokens_b, rounds_b, _) = reference[name], candidate[name]
        a, b = tokens_a / rounds_a, tokens_b / rounds_b
        chance = 2 * 2 ** 0.5 * ROUND_DEVIATION / rounds_b ** 0.5 / a
        print(f"{name:14} tokens a round {a:.2f} -> {b:.2f}  x{b / a:.3f}  ({rounds_b} rounds; +-{100 * chance:.0f}% "
              "by chance)")
    return client.PASSED


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="measure one server")
    run.add_argument("out")
    client.add_server(run)
    client.add_corpus(run)
    run.set_defaults(func=lambda args: DraftYield(client.Server(args.url, args.model), args.corpus).run(args.out))
    pair = commands.add_parser("compare", help="two results side by side")
    pair.add_argument("reference")
    pair.add_argument("candidate")
    pair.set_defaults(func=compare)
    args = parser.parse_args(argv)
    return client.run(args.func, args)


if __name__ == "__main__":
    sys.exit(main())
