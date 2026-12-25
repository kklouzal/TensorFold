"""Does a server give the same replies as another one, character by character?

  same_replies.py run OUT.json [--url URL] [--model NAME]
  same_replies.py compare REFERENCE.json CANDIDATE.json

``run`` sends 39 fixed requests, one at a time, so that both servers decode them in the same rounds: greedy answers
(short, code, translation, a long prompt of about 83,000 tokens), a tool call, and 30 sampled replies with fixed seeds.
It took about 70 seconds on eight V100s. ``compare`` passes only when every reply is the same: text, reasoning, tool
calls and finish reason.

Use it for a change that should not alter any number: host code, scheduling, caching, refactoring. A pass is strong
evidence, because the sampled replies turn on the last bits of many tokens. For a change that does alter numbers a
difference is expected and is no fault: judge it with forced_decode.py. It cannot show a fault that needs several
streams at once: use mixed_widths.py.

First compare the reference server with itself, in two runs with a restart between them. If those differ, this check
says nothing about the candidate.

Exit code: 0 all the same (or the run is done), 1 a reply differs, 2 the server or a file could not be used.
"""

import json
import sys
import time

if __package__:
    from . import client
else:
    import client

SAVE_NOTE = client.function_tool("save_note", "Save a text note.", {"text": {"type": "string"}})
CODE = "\n".join(f'def f{i}(x):\n    """Return x plus {i}."""\n    return x + {i}\n' for i in range(40))
RECORDS = "\n".join(f"Record {i}: station {i * 7919 % 997}, reading {i * 104729 % 10007}, status "
                    f"{'ok' if i % 7 else 'fault'}." for i in range(5000))
GREEDY = {
    "sum": "Think briefly, then answer: what is 17 * 23?",
    "primes": "List the first 40 prime numbers, separated by commas.",
    "bridge": "Explain in about 300 words how a suspension bridge carries its load.",
    "merge": "Write a Python function that merges two sorted lists, with a docstring and three tests.",
    "revolution": "Summarize the causes of the French Revolution in five sentences.",
    "german": "Übersetze ins Deutsche: The quick brown fox jumps over the lazy dog while the rain keeps falling.",
    "copy": "Repeat this code, renaming f7 to seven and changing nothing else:\n" + CODE,
    "long": RECORDS + "\n\nWhich stations have a fault among records 4100 to 4180? List record and station, then "
                      "describe the format of the records.",
}
TOOL_ORDER = 'First write one sentence containing an unmatched " mark, then save the note "done".'
STORY_ORDER = "Write a 300-word story about a lighthouse keeper."


def requests() -> dict[str, tuple[str, dict]]:
    """{name: (the user's message, the options)}."""
    made = {name: (prompt, {"temperature": 0, "max_tokens": 900}) for name, prompt in GREEDY.items()}
    made["tool"] = TOOL_ORDER, {"tools": [SAVE_NOTE], "temperature": 0, "max_tokens": 600}
    for i in range(24):
        made[f"seed{i}"] = TOOL_ORDER, {"tools": [SAVE_NOTE], "temperature": 1.0, "seed": 1000 + i, "max_tokens": 600}
    for i in range(6):
        made[f"story{i}"] = STORY_ORDER, {"temperature": 1.0, "seed": 2000 + i, "max_tokens": 700}
    return made


def record(args) -> int:
    server, replies, began = client.Server(args.url, args.model), {}, time.time()
    for name, (prompt, options) in requests().items():
        reply = server.chat([client.user(prompt)], **options)
        said = client.message(reply)
        whole = [said.get("reasoning_content"), said.get("content"),
                 [call["function"] for call in said.get("tool_calls") or []], reply["choices"][0]["finish_reason"]]
        replies[name] = {"reply": json.dumps(whole, ensure_ascii=False), "tokens": reply["usage"]["completion_tokens"],
                         "prompt_tokens": reply["usage"]["prompt_tokens"]}
    client.save(args.out, replies)
    print(f"{len(replies)} requests, {sum(reply['tokens'] for reply in replies.values())} tokens, "
          f"{time.time() - began:.0f} s; the long prompt has {replies['long']['prompt_tokens']} tokens")
    return client.PASSED


def compare(args) -> int:
    reference, candidate = client.load(args.reference), client.load(args.candidate)
    if not reference or set(reference) != set(candidate):
        raise client.CannotCheck("the files hold different requests")
    different = 0
    for name in reference:
        a, b = reference[name]["reply"], candidate[name]["reply"]
        if a == b:
            continue
        different += 1
        at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        near = slice(max(0, at - 30), at + 20)
        print(f"{name} differs at character {at} of {len(a)}: {a[near]!r} {b[near]!r}")
    tokens = sum(reply["tokens"] for reply in reference.values())
    print(f"{'FAILED' if different else 'PASSED'}: {len(reference) - different} of {len(reference)} replies the same "
          f"({tokens} tokens)")
    return client.FAILED if different else client.PASSED


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="record one server's replies")
    run.add_argument("out")
    client.add_server(run)
    run.set_defaults(func=record)
    pair = commands.add_parser("compare", help="two recordings, reply by reply")
    pair.add_argument("reference")
    pair.add_argument("candidate")
    pair.set_defaults(func=compare)
    args = parser.parse_args(argv)
    return client.run(args.func, args)


if __name__ == "__main__":
    sys.exit(main())
