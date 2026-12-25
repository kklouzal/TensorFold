"""Does a freshly started DeepSeek-V4.1 server answer at all, in every way it is used?

  smoke.py [--url URL] [--model NAME] [--out RESULT.json]

One request each: a plain answer, an answer after thinking, an answer in Russian, the colour of two images, two tool
calls in one reply, and a 300-word story that must not repeat itself. Run it first on every new server, and after every
release. Its run time was not recorded; it is seven short replies, one after another.

A pass means that text, thinking, images and tool calls work and that sampled text is not broken. It cannot show a small
loss of quality or speed, and it says nothing about long prompts or many streams. The questions are easy on purpose: a
failure is almost always the server's fault, not the model's.

Exit code: 0 passed, 1 a check failed, 2 the server could not be used.
"""

import json
import sys
import time

if __package__:
    from . import client
else:
    import client

WEATHER = client.function_tool("get_weather", "Current weather for a city", {"city": {"type": "string"}})
COLORS = {"red": (230, 20, 20), "blue": (20, 40, 230)}


def repeated_share(words: list[str]) -> float:
    """The share of eight-word runs that occurred before."""
    runs = [" ".join(words[i:i + 8]) for i in range(max(0, len(words) - 7))]
    return 1 - len(set(runs)) / max(1, len(runs))


def smoke(args) -> int:
    server, check = client.Server(args.url, args.model), client.Checks()

    def ask(content, thinking=False, **options) -> dict:
        return server.chat([client.user(content)], thinking, **{"max_tokens": 512, **options})

    def text(reply) -> str:
        return client.message(reply).get("content") or ""

    answer = text(ask("What is the capital of France? Give only the city name.", temperature=0))
    check("text", "paris" in answer.lower(), answer)

    reply = ask("What is 17 * 23? Answer with the number.", thinking=True, max_tokens=2048)
    reasoning = client.message(reply).get("reasoning_content") or ""
    check("thinking", "391" in text(reply) and reasoning, {"content": text(reply), "reasoning_chars": len(reasoning)})

    answer = text(ask("Какая столица Франции? Ответь одним словом по-русски.", temperature=0))
    check("russian", "париж" in answer.lower(), answer)

    for name, rgb in COLORS.items():
        question = {"type": "text", "text": "What single color fills this image? One word."}
        answer = text(ask([client.png(rgb), question], temperature=0))
        check(f"vision_{name}", name in answer.lower(), answer)

    reply = ask("Get the current weather in Paris and in Tokyo. Call the tool for both cities at once.",
                tools=[WEATHER], temperature=0, max_tokens=1024)
    cities = sorted(str(arguments.get("city", "")) for arguments in client.call_arguments(client.message(reply)))
    check("parallel_tools", len(cities) >= 2 and all(any(city in called.lower() for called in cities)
                                                     for city in ("paris", "tokyo")), cities)

    began = time.time()
    reply = ask("Write a 300-word story about a lighthouse keeper.", max_tokens=700, temperature=1.0)
    speed = reply["usage"]["completion_tokens"] / (time.time() - began)
    words = text(reply).split()
    repeated = repeated_share(words)
    check("no_repetition", len(words) > 150 and repeated < 0.05,
          {"words": len(words), "repeat8": round(repeated, 3), "tok_s": round(speed, 1)})

    drafting = server.stats().get("dspark") or {}
    print("draft counters:", json.dumps(drafting)[:600])
    if args.out:
        client.save(args.out, {"checks": check.results, "stats_dspark": drafting})
    return check.finish()


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    client.add_server(parser)
    parser.add_argument("--out", help="also write the results to this JSON file")
    return client.run(smoke, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
