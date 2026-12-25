"""Do different kinds of requests stay correct when they decode together, at every number of streams?

  mixed_widths.py [--url URL] [--model NAME] [--label NAME] [--out RESULT.json] [--widths 1,2,3,4,6,8,12,16]

For each width, that many requests start at once: greedy text, a strict tool call, sampled text, an exact copy of a list
and an image question, in turn (width 1 runs a copy, an image, a strict call and a sampled text one after another).

What fails the run: a request that ends in an error or at its token limit, a strict tool call whose arguments do not
match the schema, and any request the server itself counts as failed. What is only reported: a copy that differs from
the list, an image reply without the list or the colour, and a very short reply. The model can make those mistakes on a
correct server, so compare their number with a reference server's.

Run it after a change to decode kernels, drafting, grammar masks or batching. It took about half a minute on eight
V100s. A pass means that no width breaks a request or a grammar. It cannot show a small numerical error
(forced_decode.py), and it does not measure speed.

Exit code: 0 passed, 1 a check failed, 2 the server could not be used.
"""

import random
import sys
import threading
import time

if __package__:
    from . import client
else:
    import client

KINDS = ("greedy", "strict", "sampled", "copy", "image")
REPORTED = ("copy", "image", "short")           # findings that start so are the model's to answer for
WORDS = ("amber", "basin", "cedar", "delta", "ember", "fjord", "grove", "haven", "inlet", "jetty", "knoll", "ledge",
         "meadow", "notch", "orchard", "pier", "quarry", "ridge", "summit", "thicket")
FIELDS = {"title": {"type": "string"}, "lines": {"type": "array", "items": {"type": "string"}},
          "count": {"type": "integer"}}
SAVE_RECORD = {"type": "function", "function": {
    "name": "save_record", "strict": True, "description": "Save one record.",
    "parameters": {"type": "object", "properties": FIELDS, "required": list(FIELDS), "additionalProperties": False}}}


def listing(rng: random.Random) -> str:
    """24 lines that cannot be guessed."""
    return "\n".join(f"{i + 1}. {rng.choice(WORDS)}-{rng.randrange(1000, 9999)} {rng.choice(WORDS)} = "
                     f"{rng.randrange(10**6)}" for i in range(24))


def request(kind: str, rng: random.Random) -> tuple[str, list, dict]:
    """(the list a request is about, its messages, its options)."""
    text = listing(rng)
    if kind == "greedy":
        content, options = "Explain how a tide table is made, in about 200 words.", {"temperature": 0}
    elif kind == "sampled":
        content, options = f"Write a short scene, about 200 words, about the number {rng.randrange(10**4)}.", {}
    elif kind == "strict":
        content = f'Save this list as a record titled "list", every line unchanged, count = number of lines:\n{text}'
        options = {"tools": [SAVE_RECORD]}
    elif kind == "copy":
        content, options = f"Repeat the following list exactly, and nothing else:\n{text}", {"temperature": 0}
    else:
        content = [{"type": "text", "text": "Repeat this list exactly, then name the color of the image in one word on "
                                            f"a last line.\n{text}\nThe image:"}, client.png((230, 20, 20))]
        options = {"temperature": 0}
    return text, [client.user(content)], {"max_tokens": 1500, "seed": rng.randrange(1 << 30), **options}


def finding(kind: str, text: str, reply: dict) -> str | None:
    """What is wrong with ``reply``; None: nothing."""
    choice, said = reply["choices"][0], client.message(reply)
    content = said.get("content") or ""
    if choice["finish_reason"] not in ("stop", "tool_calls"):
        return f"finish {choice['finish_reason']}"
    if kind == "strict":
        calls = client.call_arguments(said)
        if len(calls) != 1:
            return f"{len(calls)} calls"
        record = calls[0]
        valid = (set(record) == set(FIELDS) and isinstance(record["count"], int) and isinstance(record["lines"], list)
                 and all(isinstance(line, str) for line in record["lines"]))
        return None if valid else "schema"
    if kind == "copy" and content.strip() != text:
        return "copy differs"
    if kind == "image" and (text not in content or "red" not in content.lower()):
        return "image reply: " + content[-60:]
    return None if len(content) > 200 else "short reply"


def together(server: client.Server, kinds: list[str], rng: random.Random) -> list[str | None]:
    """Send one request of each of ``kinds`` at once; what is wrong with each reply."""
    jobs, found = [request(kind, rng) for kind in kinds], [None] * len(kinds)

    def run(i):
        text, messages, options = jobs[i]
        try:
            found[i] = finding(kinds[i], text, server.chat(messages, False, **options))
        except Exception as error:          # noqa: BLE001 - every kind of failure of one request is its finding
            found[i] = "ERROR " + repr(error)[:200]

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(kinds))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return found


def mixed_widths(args) -> int:
    server = client.Server(args.url, args.model)
    rng, rows, broken, reported = random.Random(11), [], 0, 0
    before = server.stats()
    for width in args.widths:
        rounds = ([[KINDS[i % len(KINDS)] for i in range(width)]] if width > 1 else
                  [["copy"], ["image"], ["strict"], ["sampled"]])
        for kinds in rounds:
            began = time.time()
            found = together(server, kinds, rng)
            seconds = time.time() - began
            wrong = [(kind, what) for kind, what in zip(kinds, found) if what]
            count = sum(not what.startswith(REPORTED) for _, what in wrong)
            broken, reported = broken + count, reported + len(wrong) - count
            rows.append({"width": width, "kinds": kinds, "results": found, "seconds": seconds})
            print(f"{args.label} width {width} {seconds:.1f} s {wrong or 'OK'}", flush=True)
    after = server.stats()
    failed = after["totals"]["failed"] - before["totals"]["failed"]
    drafting = after.get("dspark") or {}
    print(f"{args.label} drafted rounds by width {drafting.get('verify_rounds_by_active')}")
    if args.out:
        client.save(args.out, {"label": args.label, "rows": rows, "failed": failed, "dspark": drafting})
    print(f"{'FAILED' if broken or failed else 'PASSED'}: {broken} broken replies, {failed} requests the server counts "
          f"as failed; {reported} mistakes that may be the model's (compare with a reference server)")
    return client.FAILED if broken or failed else client.PASSED


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    client.add_server(parser)
    parser.add_argument("--label", default="run", help="a name for the printed lines and the result")
    parser.add_argument("--out", help="also write the results to this JSON file")
    parser.add_argument("--widths", type=client.integers, default=[1, 2, 3, 4, 6, 8, 12, 16])
    return client.run(mixed_widths, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
