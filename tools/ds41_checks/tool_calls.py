"""How often does an agent's turn fail to come back as a usable tool call?

  tool_calls.py run OUT.json --corpus FILE [--url URL] [--model NAME] [--tries 6] [--streams 4] [--options JSON]
  tool_calls.py compare REFERENCE.json CANDIDATE.json

20 made-up agent conversations of four kinds (coding, operations, data, office), each with its own tools, stop where the
only sensible next step is a tool call: after a request, a tool's result, a failed command, a refused edit. Fourteen
have up to 60,000 tokens, six have 100,000 to 250,000 of files and logs cut from the corpus. Each is sampled --tries times with the
server's defaults and fixed seeds. The kinds of failure:

  no call        the reply ends in prose
  tag in text    no call, but a call's markup in the answer: the model invented a format, or broke its own
  in reasoning   no call and no answer; the markup stands in the reasoning
  unoffered      a call to a tool that was not offered
  arguments      a call whose arguments are not a JSON object of the tool's parameters (required, known, of their type)
  refused        the server answered with an HTTP error

A reply cut at --max-tokens is counted apart and is in no rate. Whether the call is a clever one is not judged.

``run`` prints the failure rate with a 95 % interval that allows for tries of one prompt failing together. ``compare``
pairs the prompts and gives the p of a sign-flip test over them: a small p says that the difference is not chance. There
is no pass or fail. 120 tries cannot tell 2 % from 4 %: raise --tries for that, in both runs.

--options: more fields for every request, such as '{"reasoning_effort": "low"}'.

Exit code: 0 done, 2 the server or a file could not be used.
"""

import json
import math
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

if __package__:
    from . import client
else:
    import client

KINDS = ("no call", "tag in text", "in reasoning", "unoffered", "arguments", "refused")
TYPES = {"string": str, "integer": int, "boolean": bool, "array": list, "object": dict}


# ---------------------------------------------------------------- the tools

def tool(name: str, description: str, required: str, optional: str = "") -> dict:
    """A function tool. A parameter is ``name:type:what it is``; several are separated by `` | ``."""
    properties = {}
    for part in filter(None, (required + " | " + optional).split(" | ")):
        key, kind, says = part.split(":", 2)
        properties[key] = {"type": kind, "description": says, **({"items": {"type": "string"}} if kind == "array" else {})}
    made = client.function_tool(name, description, properties)
    made["function"]["parameters"]["required"] = [part.split(":", 1)[0] for part in required.split(" | ")]
    return made


READ = tool("read_file", "Read a text file. Large files are cut; ask for the next part with offset.",
            "path:string:Absolute path", "offset:integer:First line | limit:integer:Number of lines")
SHELL = tool("run_command", "Run a shell command in the workspace and return its output and exit code.",
             "command:string:The command line | purpose:string:One sentence for the user",
             "timeout_s:integer:Seconds before it is stopped")
CODING = [
    READ, SHELL,
    tool("edit_file", "Replace one exact piece of text in a file. Fails unless old_text occurs exactly once.",
         "path:string:Absolute path | old_text:string:Text to replace | new_text:string:Its replacement",
         "replace_all:boolean:Replace every occurrence"),
    tool("write_file", "Create a file, or replace all of it.", "path:string:Absolute path | content:string:The whole file"),
    tool("search_code", "Search file contents with a regular expression.", "pattern:string:The expression",
         "glob:string:Files to search, such as **/*.py | max_results:integer:At most this many"),
    tool("list_files", "List a folder.", "path:string:Absolute path", "recursive:boolean:Include subfolders"),
    tool("update_plan", "Replace the task list the user sees.", "steps:array:The steps in order"),
]
OPERATIONS = [
    SHELL, READ,
    tool("query_metrics", "Evaluate a metrics expression over a period.",
         "expression:string:The expression | minutes:integer:How far back"),
    tool("search_logs", "Search the logs of one service.", "service:string:Service name | query:string:Words to find",
         "minutes:integer:How far back | level:string:info, warning or error"),
    tool("restart_service", "Restart one service on one host.", "host:string:Host name | service:string:Service name"),
    tool("open_ticket", "Open a ticket for the team on duty.",
         "title:string:Short title | body:string:What happened | urgent:boolean:Wake someone up"),
]
DATA = [
    tool("run_sql", "Run one read-only SQL statement on the warehouse.", "statement:string:The SQL",
         "row_limit:integer:At most this many rows"),
    tool("describe_table", "Columns, types and row count of a table.", "table:string:schema.table"),
    tool("run_python", "Run Python in a notebook that keeps its variables.", "code:string:The code"),
    tool("save_report", "Save a report for the user.", "title:string:Title | markdown:string:The text", "tags:array:Labels"),
]
OFFICE = [
    tool("search_mail", "Search the user's mailbox.", "query:string:Words, or from:name", "limit:integer:At most this many"),
    tool("read_mail", "Read one mail with its thread.", "mail_id:string:The id from a search"),
    tool("draft_mail", "Write a draft; the user sends it.",
         "to:array:Addresses | subject:string:Subject | body:string:Plain text"),
    tool("find_free_time", "Free times that all of the people share.",
         "people:array:Addresses | minutes:integer:Length | day:string:YYYY-MM-DD"),
    tool("create_event", "Put a meeting into the calendar.",
         "title:string:Title | start:string:YYYY-MM-DDTHH:MM | minutes:integer:Length | people:array:Addresses"),
]
SETTINGS = {
    "coding": (CODING, "You are a coding agent in the user's terminal. The workspace is /work/app. Look at the code before you "
                       "change it, keep changes small and run the tests afterwards. Act with the tools; do not ask for "
                       "permission for reading, editing or testing. Say briefly what you do."),
    "operations": (OPERATIONS, "You are the operations assistant of a small web company. You investigate alarms with the tools "
                               "and fix what is safe to fix. Never guess at a cause that a tool can show you."),
    "data": (DATA, "You are a data analyst. Answer from the warehouse only, never from memory. Check a table's columns before "
                   "you query it. Finish with a saved report."),
    "office": (OFFICE, "You are the user's office assistant. Today is Monday, 2026-03-02. Use the tools to look things up; "
                       "never invent an address, a mail or an appointment."),
}

OFFERED = "|".join(sorted({tool["function"]["name"] for tools, _ in SETTINGS.values() for tool in tools}))
MARKUP = re.compile(r"｜DSML｜|^[ \t]{0,3}</?(?:antml:)?(?:tool_calls?|tool_use|function_calls?|function|invoke|"
                    + OFFERED + r")\b", re.MULTILINE)


# ---------------------------------------------------------------- the conversations
# A turn: a string (the user), ("call", tool, arguments[, prose before it]), ("result", text, or a number of corpus
# tokens with a text behind them). Calls that follow each other are one message.

def call(name, prose="", **arguments):
    return "call", name, arguments, prose


def result(*parts):
    return "result", parts


CASES = {
    "new task": ("coding", ["The date in the page footer is a year behind. Find where it comes from and fix it."]),
    "test fails": ("coding", [
        "Run the unit tests and repair what is broken.",
        call("run_command", command="python -m pytest -q", purpose="See which tests fail"),
        result("exit code 1\nF.....\nFAILED tests/test_prices.py::test_rounding - AssertionError: assert 10.12 == 10.13\n"
               "tests/test_prices.py:18: AssertionError\n1 failed, 5 passed in 0.41s")]),
    "edit refused": ("coding", [
        "Rename the option --quiet to --silent in cli.py.",
        call("search_code", pattern="quiet", glob="**/cli.py"),
        result("/work/app/cli.py:12:    parser.add_argument(\"--quiet\", action=\"store_true\")\n"
               "/work/app/cli.py:31:    if args.quiet:\n/work/app/cli.py:47:    log.setLevel(ERROR if args.quiet else INFO)"),
        call("edit_file", "I rename the option first.", path="/work/app/cli.py", old_text="args.quiet", new_text="args.silent"),
        result("error: old_text occurs 2 times in /work/app/cli.py; give more context or set replace_all")]),
    "other markup": ("coding", [
        "Our own parser in /work/app/agent/parse.py misses calls that come without a closing tag. Fix that.",
        call("read_file", path="/work/app/agent/parse.py"),
        result('"""Reads calls such as\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n</tool_call>\nor\n'
               '<function_calls>\n<invoke name="read_file">\n<parameter name="path">a.txt</parameter>\n</invoke>\n'
               '</function_calls>"""\nimport json, re\n\nCALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)\n\n\n'
               'def calls(text):\n    return [json.loads(found) for found in CALL.findall(text)]\n')]),
    "quotes and angles": ("coding", [
        'Create /work/app/static/hello.html: a page with the heading "Tom & Jerry\'s <b>" shown literally, and a script that '
        "logs `a < b && c > \"d\"`. Escape what needs it."]),
    "русский": ("coding", [
        "Посмотри, почему скрипт /work/app/backup.sh не удаляет старые копии, и исправь его.",
        call("read_file", path="/work/app/backup.sh"),
        result("#!/bin/sh\nset -e\ntar czf /backup/$(date +%F).tgz /srv/data\nfind /backup -name '*.tar.gz' -mtime +14 -delete\n")]),
    "after small talk": ("coding", [
        "Which of the two is faster in Python, a list or a deque, for popping from the left?",
        ("say", "A deque: popleft takes constant time, while list.pop(0) moves every later element."),
        "Thanks. Then change the queue in /work/app/worker.py accordingly."]),
    "disk alarm": ("operations", [
        "Alarm: disk of web-2 is 91 % full. Please take care of it.",
        call("run_command", command="ssh web-2 df -h", purpose="Look at the disks"),
        call("query_metrics", expression="disk_used{host='web-2'}", minutes=1440),
        result("exit code 0\n/dev/sda1  80G  73G  7.0G  92% /\ntmpfs  3.9G  0  3.9G  0% /dev/shm"),
        result("00:00 61\n06:00 68\n12:00 77\n18:00 86\n24:00 91")]),
    "slow checkout": ("operations", [
        "Customers say that the checkout has been slow for half an hour. What is going on?",
        call("search_logs", service="checkout", query="timeout", minutes=40),
        result(9000, "\n[the log goes on; 212 more lines have the word timeout, all of them calling the service payments]")]),
    "sales": ("data", [
        "How much did we sell in each country last month, and which one grew most?",
        call("describe_table", table="shop.orders"),
        result("order_id bigint, country_code char(2), amount_cents bigint, ordered_at timestamp, status text\n4,120,331 rows")]),
    "query error": ("data", [
        "Give me the ten customers with the most returns this year.",
        call("run_sql", statement="select customer, count(*) from shop.returns group by 1 order by 2 desc limit 10"),
        result("error: column \"customer\" does not exist. Hint: perhaps you meant \"returns.customer_id\".")]),
    "meeting": ("office", [
        "Set up 45 minutes with Mira Olsen and Jan Peeters this Thursday about the budget.",
        call("search_mail", query="from:Mira Olsen", limit=1), call("search_mail", query="from:Jan Peeters", limit=1),
        result("m-3118 | Mira Olsen <mira@example.com> | Re: figures"), result("m-2954 | Jan Peeters <jan@example.com> | Travel")]),
    "read then edit": ("coding", [
        "Give the longest function of /work/app/core.py a docstring.",
        call("read_file", path="/work/app/core.py"), result(20000, "\n[cut at line 1800; the file has 2460 lines]")]),
    "many reads": ("coding", [
        "Find out where the configuration is loaded and add a check that the port is between 1 and 65535.",
        *(turn for i in range(8) for turn in (
            call("read_file", "Next file." if i else "", path=f"/work/app/part{i}.py"), result(7000))),
        call("search_code", pattern="def load_config"), result("/work/app/settings.py:88:def load_config(path):")]),
    "100K review": ("coding", [
        "Read the modules in /work/app/engine one after the other, then run the test suite and tell me what fails.",
        *(turn for i in range(5) for turn in (call("read_file", path=f"/work/app/engine/m{i}.py"), result(20000)))]),
    "120K log": ("operations", [
        "The nightly job failed. Here is where its log is: /var/log/nightly.log. Find the cause and open a ticket.",
        call("read_file", path="/var/log/nightly.log"),
        result(120000, "\nERROR step 14 of 20: cannot write /export/out.csv: no space left on device\njob failed\n")]),
    "110K paste": ("coding", [
        "I paste the old version of our library below.", (110000, "\n\nThat was all of it. Now compare it with what is in "
                                                                  "/work/app/lib today and list what is missing there.")]),
    "150K turns": ("coding", [
        "Replace print by logging in the whole project, file by file. The files are /work/app/mod0.py to mod19.py.",
        *(turn for i in range(15) for turn in (
            call("read_file", path=f"/work/app/mod{i}.py"), result(9800),
            call("run_command", command=f"python tools/to_logging.py mod{i}.py", purpose=f"Convert mod{i}.py"),
            result(f"exit code 0\nmod{i}.py: {3 + i % 5} calls replaced")))]),
    "180K export": ("data", [
        "Is there anything odd in the export? Check it, and save a report with what you find.",
        call("run_python", code="print(open('export.txt').read())"),
        result(180000, "\n[the output ends here]"),
        call("describe_table", table="shop.exports"), result("line_no bigint, body text, exported_at timestamp\n61,007 rows")]),
    "250K again": ("coding", [
        "Read /work/app/vendor completely.",
        *(turn for i in range(5) for turn in (call("read_file", path=f"/work/app/vendor/v{i}.py"), result(50000))),
        ("say", "I have read all five files. They hold the vendored copy of the engine and its tests."),
        "Good. Delete the unused import at the top of v3.py and run the tests."]),
}


def messages(name: str, excerpt) -> list[dict]:
    """The conversation called ``name``. ``excerpt(name, tokens)``: corpus text."""
    kind, turns = CASES[name]
    made, waiting, cut = [{"role": "system", "content": SETTINGS[kind][1]}], [], 0

    def text(parts):
        nonlocal cut
        found = ""
        for part in parts:
            if isinstance(part, int):
                part, cut = excerpt(f"{name}|{cut}", part), cut + 1
            found += part
        return found

    for number, turn in enumerate(turns):
        if isinstance(turn, str) or not isinstance(turn[0], str):
            made.append(client.user(turn if isinstance(turn, str) else text(turn)))
        elif turn[0] == "say":
            made.append(client.assistant(turn[1]))
        elif turn[0] == "result":
            made.append({"role": "tool", "tool_call_id": waiting.pop(0), "content": text(turn[1])})
        else:
            if turns[number - 1][0] != "call":
                made.append({"role": "assistant", "content": turn[3], "tool_calls": []})
            waiting.append(f"call_{number}")
            made[-1]["tool_calls"].append({"id": waiting[-1], "type": "function", "function": {
                "name": turn[1], "arguments": json.dumps(turn[2], ensure_ascii=False)}})
    return made


# ---------------------------------------------------------------- one reply

def failure(reply: dict, tools: list[dict]) -> str | None:
    """The kind of failure of a chat reply, "cut", or None for usable calls."""
    said = client.message(reply)
    if reply["choices"][0]["finish_reason"] == "length":
        return "cut"
    if not said.get("tool_calls"):
        answer = said.get("content") or ""
        if MARKUP.search(answer):
            return "tag in text"
        return "in reasoning" if not answer.strip() and MARKUP.search(said.get("reasoning_content") or "") else "no call"
    offered = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    for made in said["tool_calls"]:
        schema = offered.get(made["function"]["name"])
        if schema is None:
            return "unoffered"
        try:
            arguments = json.loads(made["function"]["arguments"])
        except (TypeError, ValueError):
            return "arguments"
        if not isinstance(arguments, dict) or not set(schema["required"]) <= set(arguments) <= set(schema["properties"]):
            return "arguments"
        for key, value in arguments.items():
            kind = schema["properties"][key]["type"]
            if not isinstance(value, TYPES[kind]) or kind == "integer" and isinstance(value, bool):
                return "arguments"
    return None


def measure(args) -> int:
    server = client.Server(args.url, args.model)
    excerpt = client.Workload(server, args.corpus).excerpt
    prompts = {name: messages(name, excerpt) for name in CASES}

    def ask(job):
        number, name = job
        tools = SETTINGS[CASES[name][0]][0]
        options = {"max_tokens": args.max_tokens, "seed": client.seed_of(f"{name}|{number}"), **args.options}
        try:
            reply = server.call("/v1/chat/completions", server.body(prompts[name], tools=tools, **options), timeout=3600)
        except client.Refused as error:
            print(f"{name}, try {number}: {error}", flush=True)
            return name, {"kind": "refused", "tokens": 0, "prompt": 0}
        kind, usage = failure(reply, tools), reply["usage"]
        if kind:
            print(f"{name}, try {number}: {kind}", flush=True)
        return name, {"kind": kind, "tokens": usage["completion_tokens"], "prompt": usage["prompt_tokens"],
                      **({"message": client.message(reply)} if kind else {})}

    tries = {name: [] for name in CASES}
    with ThreadPoolExecutor(args.streams) as pool:          # every prompt once, then again from the cache
        for name, tried in pool.map(ask, [(number, name) for number in range(args.tries) for name in CASES]):
            tries[name].append(tried)
    client.save(args.out, {"max_tokens": args.max_tokens, "options": args.options, "tries": tries})
    report(tries)
    return client.PASSED


# ---------------------------------------------------------------- the rates

def judged(tried: list[dict]) -> tuple[int, int]:
    """(failures, tries that were not cut) of one prompt."""
    return sum(t["kind"] not in (None, "cut") for t in tried), sum(t["kind"] != "cut" for t in tried)


def interval(counts: list[tuple[int, int]]) -> tuple[float, float, float]:
    """The failure rate and its 95 % interval: Wilson's, for as many independent tries as these are worth when tries of
    one prompt fail together (the variance between prompts against the binomial one)."""
    counts = [count for count in counts if count[1]]
    failures, tries = map(sum, zip(*counts))
    rate, worth = failures / tries, float(tries)
    if 0 < failures < tries and len(counts) > 1:
        between = sum((f - rate * n) ** 2 for f, n in counts) * len(counts) / (len(counts) - 1)
        worth = tries / max(1.0, between / (tries * rate * (1 - rate)))
    z2 = 1.96 ** 2
    middle = (rate + z2 / (2 * worth)) / (1 + z2 / worth)
    half = math.sqrt(z2 * (rate * (1 - rate) / worth + z2 / (4 * worth ** 2))) / (1 + z2 / worth)
    return rate, max(0.0, middle - half), min(1.0, middle + half)


def report(tries: dict[str, list[dict]]) -> None:
    for name, tried in tries.items():
        kinds = Counter(t["kind"] for t in tried if t["kind"])
        print(f"{name:18} {max(t['prompt'] for t in tried):7} tokens: {judged(tried)[0]} of {judged(tried)[1]} failed"
              + "".join(f", {count} {kind}" for kind, count in kinds.items()))
    everything = [t for tried in tries.values() for t in tried]
    counts, cut = [judged(tried) for tried in tries.values()], sum(t["kind"] == "cut" for t in everything)
    if cut == len(everything):
        raise client.CannotCheck("every reply was cut: raise --max-tokens")
    rate, low, high = interval(counts)
    kinds = Counter(t["kind"] for t in everything)
    print(f"failed: {sum(f for f, _ in counts)} of {len(everything) - cut}, {rate:.1%} (95 %: {low:.1%} to {high:.1%}); "
          + ", ".join(f"{kinds[kind]} {kind}" for kind in KINDS) + f"; {cut} cut and not judged")


def flip_test(differences: list[Fraction]) -> float:
    """The probability of a sum at least this far from 0 if each prompt's difference could as well have the other sign."""
    ways = {Fraction(0): 1}
    for difference in filter(None, differences):
        grown = Counter()
        for total, count in ways.items():
            grown[total + difference] += count
            grown[total - difference] += count
        ways = grown
    return sum(count for total, count in ways.items() if abs(total) >= abs(sum(differences))) / sum(ways.values())


def compare(args) -> int:
    reference, candidate = client.load(args.reference), client.load(args.candidate)
    before, after = reference["tries"], candidate["tries"]
    if set(before) != set(after) or any(reference[key] != candidate[key] for key in ("max_tokens", "options")):
        raise client.CannotCheck("the runs had different prompts, --max-tokens or --options")
    for label, tries in (("reference", before), ("candidate", after)):
        print(label)
        report(tries)
    pairs = [(judged(before[name]), judged(after[name])) for name in before]
    differences = [Fraction(*new) - Fraction(*old) for old, new in pairs if old[1] and new[1]]
    print(f"candidate - reference: {float(sum(differences) / len(differences)):+.1%} over {len(differences)} prompts, "
          f"p {flip_test(differences):.3f}")
    return client.PASSED


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="measure one server")
    run.add_argument("out")
    client.add_server(run)
    client.add_corpus(run)
    run.add_argument("--tries", type=int, default=6, help="replies to each prompt (default %(default)s)")
    run.add_argument("--streams", type=int, default=4, help="requests at a time (default %(default)s)")
    run.add_argument("--max-tokens", type=int, default=4000, help="with the reasoning (default %(default)s)")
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
