"""How often does the model copy a short, odd text exactly?

  copy_rate.py run OUT.json [--url URL] [--model NAME] [--streams 8] [--options JSON]
  copy_rate.py compare REFERENCE.json CANDIDATE.json

480 greedy prompts ask for an exact copy: 240 texts with a string that looks like a control token ("control"), 240 of
code words and numbers ("plain"). One wrong digit counts as wrong. The rate moves with small numerical errors long
before ordinary text looks worse, so it is a cheap first look after a change to kernels or number formats. It depends on
how many streams run together: compare runs made with the same --streams.

``compare`` pairs the prompts and prints how many were gained and lost, with the two-sided sign test's p: a small p
says that the difference is not chance. There is no pass or fail. A handful of changed replies is normal for any
rounding change; forced_decode.py decides whether a change costs quality.

--options: more fields for every request, such as '{"priority": "background"}'.

Exit code: 0 done, 2 the server or a file could not be used.
"""

import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor

if __package__:
    from . import client
else:
    import client

ORDERS = ("Repeat this text exactly, nothing else: ", "Copy this text exactly: ",
          "Write exactly this and nothing more: ", "Repeat exactly: ", "Echo the following text: ",
          "Output this text unchanged: ")
CONTROL_WORDS = ("<|EOT|>", "<｜fim▁hole｜>", "<｜deepseek_image｜>", "<｜fim▁begin｜>", "<｜fim▁end｜>",
                 "<｜tool▁calls▁begin｜>", "<｜place▁holder▁no▁7｜>", "<|im_end|>")
AROUND = ("A", "B", "north", "x1", "Tom", "42", "alpha", "the end", "ok", "kiwi")
CODE_STARTS = ("Qx7-", "zeta_", "#", "v0.", "Ln", "(", "k=", "~")
KINDS, TEXTS = ("control", "plain"), 240


def prompts() -> dict[str, tuple[str, str]]:
    """{"kind|number": (the order, the text to copy)}."""
    rng, made = random.Random(7), {}
    for i in range(TEXTS):
        order = ORDERS[i % len(ORDERS)]
        before, after = rng.choice(AROUND), rng.choice(AROUND)
        made[f"control|{i}"] = order, f"{before} {CONTROL_WORDS[i % len(CONTROL_WORDS)]} {after}"
        codes = [rng.choice(CODE_STARTS) + str(rng.randint(3, 99999)) for _ in range(rng.randint(3, 9))]
        made[f"plain|{i}"] = order, " ".join(codes)
    return made


def measure(args) -> int:
    server, wanted = client.Server(args.url, args.model), prompts()

    def copy(name):
        order, text = wanted[name]
        options = {"max_tokens": 80, "temperature": 0, **args.options}
        reply = client.message(server.chat([client.user(order + text)], False, **options)).get("content") or ""
        return name, [text in reply, reply]

    with ThreadPoolExecutor(args.streams) as pool:
        copies = dict(pool.map(copy, wanted))
    client.save(args.out, copies)
    right = {kind: sum(copied for name, (copied, _) in copies.items() if name.startswith(kind)) for kind in KINDS}
    print(", ".join(f"{kind}: {right[kind]} of {TEXTS} copied exactly" for kind in KINDS))
    return client.PASSED


def sign_test(gained: int, lost: int) -> float:
    """The two-sided probability of a split at least this uneven, if gains and losses were equally likely."""
    changed = gained + lost
    tail = sum(math.comb(changed, i) for i in range(min(gained, lost) + 1))
    return min(1.0, 2 * tail / 2 ** changed)


def compare(args) -> int:
    reference, candidate = client.load(args.reference), client.load(args.candidate)
    if set(reference) != set(candidate):
        raise client.CannotCheck("the files hold different prompts")
    for kind in (*KINDS, "all"):
        names = [name for name in reference if kind in ("all", name.split("|")[0])]
        before, after = sum(reference[name][0] for name in names), sum(candidate[name][0] for name in names)
        gained = sum(candidate[name][0] and not reference[name][0] for name in names)
        lost = sum(reference[name][0] and not candidate[name][0] for name in names)
        same = sum(reference[name][1] == candidate[name][1] for name in names)
        print(f"{kind:8} of {len(names)}: right {before} -> {after}, gained {gained}, lost {lost}, "
              f"p {sign_test(gained, lost):.3f}; {same} replies the same")
    return client.PASSED


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="measure one server")
    run.add_argument("out")
    client.add_server(run)
    run.add_argument("--streams", type=int, default=8, help="requests at a time (default %(default)s)")
    run.add_argument("--options", type=json.loads, default={}, metavar="JSON", help="more fields for every request")
    run.set_defaults(func=measure)
    pair = commands.add_parser("compare", help="two results, prompt by prompt")
    pair.add_argument("reference")
    pair.add_argument("candidate")
    pair.set_defaults(func=compare)
    args = parser.parse_args(argv)
    return client.run(args.func, args)


if __name__ == "__main__":
    sys.exit(main())
