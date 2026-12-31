"""A small HTTP server that answers like a correct DeepSeek-V4.1 server, or like one with a chosen fault.

tests/test_ds41_checks.py runs the commands of tools/ds41_checks against it. It reads each question, finds the answer in
the prompt as a model would, streams with the server's own fields and keeps the counters of /stats. ``faults`` names
what is wrong with it (FAULTS): a check that still passes then is worthless."""

import base64
import hashlib
import json
import queue
import random
import re
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "stub-ds41"
EFFORTS = {"low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}
NAMES = ("amber", "birch", "cobalt", "dune", "elm", "fern", "gale", "heath", "iris", "jade", "kelp", "loam")
FAULTS = {
    "no_reasoning": "thinking is lost",
    "blind": "every image looks green",
    "one_call": "only the first of several tool calls arrives",
    "loops": "a long text repeats itself",
    "wrong_effort": "every reasoning effort puts the same number into the prompt",
    "no_schema": "a response format is not written into the prompt",
    "eats_control_words": "text that looks like a control token disappears",
    "swaps_tool_results": "tool results are read in the order in which they came",
    "cuts_arguments": "a tool call's value ends at its first quotation mark",
    "leaks_markup": "a streamed tool call leaves its markup in the text",
    "no_reuse": "nothing of an earlier turn is reused",
    "loses_the_start": "only the last 2,000 characters of a prompt are read",
    "keeps_old_rows": "a forked conversation answers from the first word it was given",
    "refuses_when_busy": "a request fails while eight others run",
    "refuses_background": "a request with a priority fails",
    "strict_breaks": "a strict tool call at four streams or more does not match its schema",
    "stops_short": "replies end at a quarter of their length",
    "counts_a_failure": "/stats counts a failed request",
    "miscounts": "a prompt has one token more than /v1/tokenize says",
    "drafts_nothing": "no verify round ever runs",
    "other_bits": "sampled replies differ in one word",
    "ends_streams": "a stream ends long before its token limit, without an error",
    "stream_error": "a stream ends with an error event",
    "invents_calls": "every third reply to an agent writes a call in a format of its own",
    "wrong_arguments": "a tool call lacks its required arguments",
    "wants_a_key": "requests without the key 'first' are refused",
}


def picture(part: dict) -> str:
    """The colour name of an inline PNG of one colour, as the tools send it."""
    data = base64.b64decode(part["image_url"]["url"].split("base64,")[1], validate=True)
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    at, chunks = 8, {}
    while at < len(data):
        size = int.from_bytes(data[at:at + 4], "big")
        kind, body = data[at + 4:at + 8], data[at + 8:at + 8 + size]
        assert int.from_bytes(data[at + 8 + size:at + 12 + size], "big") == zlib.crc32(kind + body)
        chunks[kind], at = body, at + 12 + size
    width, height = (int.from_bytes(chunks[b"IHDR"][i:i + 4], "big") for i in (0, 4))
    pixels = zlib.decompress(chunks[b"IDAT"])
    assert len(pixels) == height * (1 + 3 * width) and b"IEND" in chunks
    return ("red", "green", "blue")[max(range(3), key=pixels[1:4].__getitem__)]


def text_of(message: dict) -> str:
    content = message.get("content") or ""
    if isinstance(content, str):
        return content
    return "".join(part["text"] if part["type"] == "text" else "[image]" for part in content)


def tokens_of(text: str) -> int:
    return len(text) // 4 + 1


def words(seed, count: int) -> list[str]:
    rng = random.Random(str(seed))
    return [f"{rng.choice(NAMES)}{rng.randrange(1000)}" for _ in range(count)]


class StubServer:
    """``with StubServer(...) as stub``: serves on a free port of 127.0.0.1; ``stub.url`` is its address.

    ``round_s``: the time of one decode round of a streamed reply; each stream gets ``round_tokens`` tokens a round.
    ``prompt_tok_s``: how fast a prompt fills. ``requests`` keeps each (path, body) that came in."""

    def __init__(self, *faults: str, round_s: float = 0.002, round_tokens: int = 3, prompt_tok_s: float = 5e6):
        assert set(faults) <= set(FAULTS)
        self.faults, self.round_s, self.round_tokens, self.prompt_tok_s = faults, round_s, round_tokens, prompt_tok_s
        self.requests, self.held = [], set()
        self.lock, self.closing = threading.Lock(), threading.Event()
        self.running = self.filling = self.tokens = self.rounds = self.failed = 0
        self.verified, self.streams = {}, []

        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.answer(None)

            def do_POST(self):
                self.answer(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

            def answer(self, body):
                with stub.lock:
                    stub.requests.append((self.path, body))
                try:
                    if "wants_a_key" in stub.faults and self.headers["Authorization"] != "Bearer first":
                        self.reply(401, {"error": {"message": "invalid API key"}})
                    elif self.path == "/v1/chat/completions":
                        stub.chat(self, body)
                    else:
                        self.reply(200, stub.information(self.path, body))
                except OSError:
                    pass                    # the client went away

            def reply(self, status, value):
                data = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def event(self, value):
                self.wfile.write(b"data: " + json.dumps(value).encode() + b"\n\n")
                self.wfile.flush()

            def log_message(self, *arguments):
                pass

        class Quiet(ThreadingHTTPServer):
            daemon_threads, request_queue_size = True, 64

        self.http = Quiet(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"

    def __enter__(self):
        for work in (lambda: self.http.serve_forever(0.02), self.decode):
            threading.Thread(target=work, daemon=True).start()
        return self

    def __exit__(self, *error):
        self.closing.set()
        self.http.shutdown()
        self.http.server_close()

    # ------------------------------------------------------------ the engine

    def decode(self):
        """Decode rounds: each one gives every stream its tokens."""
        while not self.closing.wait(self.round_s):
            with self.lock:
                if self.streams:
                    self.count_round(len(self.streams), len(self.streams) * self.round_tokens)
                for stream in self.streams:
                    stream.put(self.round_tokens)
        with self.lock:
            for stream in self.streams:
                stream.put(0)

    def count_round(self, width: int, tokens: int, rounds: int = 1):
        self.rounds += rounds
        self.tokens += tokens
        if "drafts_nothing" not in self.faults:
            self.verified[str(width)] = self.verified.get(str(width), 0) + rounds

    def conversation(self, body: dict) -> list[str]:
        """The prompt, one text for the head and one for each message."""
        effort = 75 if "wrong_effort" in self.faults else EFFORTS.get(body.get("reasoning_effort"), 75)
        head = f"Reasoning Effort: {effort} of 100\n" + json.dumps(body.get("tools") or [])
        if "no_schema" not in self.faults:
            head += json.dumps(body.get("response_format") or {})
        return [head, *(self.rendered(message) for message in body["messages"])]

    @staticmethod
    def rendered(message: dict) -> str:
        return (f"<{message['role']}>{message.get('reasoning_content') or ''}|{text_of(message)}"
                f"{json.dumps(message.get('tool_calls') or [])}")

    def information(self, path: str, body: dict | None) -> dict:
        if path == "/v1/models":
            return {"data": [{"id": MODEL}]}
        if path == "/v1/tokenize":
            prompt = self.conversation(body)
            return {"count": sum(map(tokens_of, prompt)), "prompt": "".join(prompt)}
        assert path == "/stats"
        with self.lock:
            return {"load": {"lanes": {"decode": len(self.streams), "prefill": self.filling}},
                    "totals": {"generated_tokens_live": self.tokens, "rounds": self.rounds, "failed": self.failed},
                    "kv": {"pool_tokens": 200000, "memory": {"free": 1}},
                    "dspark": {"verify_rounds_by_active": dict(self.verified), "bypass_rounds": 0,
                               "ordinary_lane_rounds": 0}}

    # ------------------------------------------------------------ one request

    def chat(self, http, body: dict):
        with self.lock:
            self.running += 1
            crowd = self.running
            self.failed += "counts_a_failure" in self.faults
        try:
            if ("refuses_when_busy" in self.faults and crowd > 8
                    or "refuses_background" in self.faults and "priority" in body):
                return http.reply(500, {"error": {"message": "no slot"}})
            prompt = self.conversation(body)
            sizes = [tokens_of(part) for part in prompt]
            cached = next((sum(sizes[:n]) for n in range(len(prompt) - 1, 0, -1)
                           if "no_reuse" not in self.faults and tuple(prompt[:n]) in self.held), 0)
            total = sum(sizes) + ("miscounts" in self.faults)
            said = {"reasoning": "", "content": "", "calls": [], **self.think(body, crowd)}
            message = {"role": "assistant", "content": said["content"], "reasoning_content": said["reasoning"]}
            if said["calls"]:
                message["tool_calls"] = [
                    {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(values)}}
                    for i, (name, values) in enumerate(said["calls"])]
            written = tokens_of(self.rendered(message))
            limit = body.get("max_tokens", 1 << 20)
            cut = written > limit or body.get("ignore_eos")
            finish = "length" if cut else "tool_calls" if said["calls"] else "stop"
            size = limit if finish == "length" else written
            fill_s = (total - cached) / self.prompt_tok_s
            record = {"prefill_wall_s": fill_s, "prefill_device_s": fill_s / 2, "ttft_s": fill_s,
                      "token_sha": hashlib.sha256(json.dumps(message).encode()).hexdigest()}
            ending = {"usage": {"prompt_tokens": total, "completion_tokens": size,
                                "prompt_tokens_details": {"cached_tokens": cached}}, "providerone": record}
            if body.get("stream"):
                self.stream(http, body, message, finish, size, total, cached, fill_s, ending)
            else:
                time.sleep(fill_s)
                with self.lock:
                    self.count_round(1, size, -(-size // self.round_tokens))
                http.reply(200, {"choices": [{"message": message, "finish_reason": finish}], **ending})
            self.held |= {tuple(prompt), (*prompt, self.rendered(message))}
        finally:
            with self.lock:
                self.running -= 1

    def stream(self, http, body, message, finish, size, total, cached, fill_s, ending):
        http.send_response(200)
        http.end_headers()
        with self.lock:
            self.filling += 1
        try:
            for part in range(1, 5):
                time.sleep(fill_s / 4)
                http.event({"choices": [], "prompt_progress": {"processed": cached + (total - cached) * part // 4,
                                                               "total": total}})
        finally:
            with self.lock:
                self.filling -= 1
        if "stream_error" in self.faults:
            return http.event({"error": {"message": "the engine failed"}})
        rounds = -(-size // self.round_tokens)
        text = message["content"].split(" ")
        if body.get("ignore_eos"):
            text = [text[i % len(text)] for i in range(rounds)]
            if "ends_streams" in self.faults:
                rounds = min(rounds, 200)
        given = queue.Queue()
        with self.lock:
            self.streams.append(given)
        try:
            for i in range(rounds):
                if not given.get(timeout=30):
                    return
                piece = " ".join(text[i * len(text) // rounds:(i + 1) * len(text) // rounds])
                http.event({"choices": [{"delta": {"content": piece + " "}}]})
        finally:
            with self.lock:
                self.streams.remove(given)
        for call in message.get("tool_calls", ()):
            arguments = call["function"]["arguments"]
            for half in (arguments[:9], arguments[9:]):
                http.event({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": half}}]}}]})
        http.event({"choices": [{"delta": {}, "finish_reason": finish}]})
        http.event({"choices": [], **ending})
        http.wfile.write(b"data: [DONE]\n\n")

    # ------------------------------------------------------------ the model

    def think(self, body: dict, crowd: int) -> dict:
        """The reply to a request, found in its messages."""
        messages = body["messages"]
        question = text_of(messages[-1])
        said = self.known(body, messages, question) or self.found(messages, question) or self.long_text(body, question)
        if "no_reasoning" in self.faults:
            said["reasoning"] = ""
        if "one_call" in self.faults:
            said["calls"] = said.get("calls", [])[:1]
        if "cuts_arguments" in self.faults:
            said["calls"] = [(name, {key: value.split('"')[0] if isinstance(value, str) else value
                                     for key, value in values.items()}) for name, values in said.get("calls", ())]
        if "strict_breaks" in self.faults and crowd >= 4:
            said["calls"] = [(name, {key: value for key, value in values.items() if key != "count"})
                             for name, values in said.get("calls", ())]
        if "eats_control_words" in self.faults:
            said["content"] = re.sub(r"<[|｜][^>]*[|｜]>", "", said.get("content", ""))
        if "stops_short" in self.faults:
            said["content"] = said.get("content", "")[:len(said.get("content", "")) // 4]
        return said

    def colours(self, messages: list) -> list[str]:
        """The colour of each image, in the order of the calls when tool results hold them."""
        order = [call["id"] for message in messages for call in message.get("tool_calls") or []]
        found = []
        for message in messages:
            if isinstance(message.get("content"), list):
                found += [(message.get("tool_call_id"), "green" if "blind" in self.faults else picture(part))
                          for part in message["content"] if part["type"] == "image_url"]
        if order and "swaps_tool_results" not in self.faults:
            found.sort(key=lambda pair: order.index(pair[0]))
        return [colour for _, colour in found]

    def known(self, body: dict, messages: list, question: str) -> dict | None:
        """Questions with one right answer."""
        if len(tools := body.get("tools") or []) > 3:       # an agent's turn: any call that its schema allows
            if "invents_calls" in self.faults and body["seed"] % 3 == 0:
                return {"content": 'I look.\n<tool_call>\n{"name": "look"}\n</tool_call>'}
            tool = tools[body["seed"] % len(tools)]["function"]
            values = {"string": "x", "integer": 1, "boolean": True, "array": ["x"]}
            needed = [] if "wrong_arguments" in self.faults else tool["parameters"]["required"]
            return {"calls": [(tool["name"], {key: values[tool["parameters"]["properties"][key]["type"]] for key in needed})]}
        colours = self.colours(messages)
        if messages[-1]["role"] == "tool":
            return {"content": ", then ".join(colours)}
        if "capital of France" in question:
            return {"content": "Paris"}
        if "столица Франции" in question:
            return {"content": "Париж"}
        if "17 * 23" in question:
            return {"content": "391", "reasoning": "17 * 23 is 340 + 51."}
        if "weather in Paris and in Tokyo" in question:
            return {"calls": [("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Tokyo"})]}
        if "single color fills" in question or "Which colour fills" in question:
            return {"content": colours[0].title()}
        if "Which exact values may the verdict" in question:
            seen = [] if "no_schema" in self.faults else \
                body["response_format"]["json_schema"]["schema"]["properties"]["verdict"]["enum"]
            return {"content": json.dumps({"why": f"I may say {', '.join(seen)}", "verdict": "maple"})}
        if question.startswith("Save a note whose text"):
            return {"calls": [("save_note", {"text": question.split("\n", 1)[1]})]}
        if 'an unmatched " mark' in question:
            number = body.get("seed", 0) + ("other_bits" in self.faults and body.get("seed") == 1003)
            markup = "<｜DSML｜tool_calls>" if "leaks_markup" in self.faults else ""
            return {"content": f'It is 5" {words(number, 1)[0]}.{markup}', "calls": [("save_note", {"text": "done"})]}
        if question in ("Say one word.", "Another."):
            return {"content": "Word.", "reasoning": "One word is asked for."}
        if question.endswith("Reply with OK only."):
            return {"content": "OK"}
        return None

    def found(self, messages: list, question: str) -> dict | None:
        """Questions whose answer is a part of the prompt."""
        text = "".join(text_of(message) for message in messages)
        if kind := re.search(r"What is the (code word|\w+ password)", question):
            if "loses_the_start" in self.faults:
                text = text[-2000:]
            hidden = re.findall(rf"The {kind[1]} is (\w+)\. Remember it", text)
            if "keeps_old_rows" in self.faults:
                hidden = re.findall(r"The [a-z ]+ is (\w+)\. Remember it", text)[:1]
            return {"content": hidden[-1] if hidden else "I do not know."}
        if question.startswith("Save this list as a record"):
            lines = question.split("\n")[1:]
            return {"calls": [("save_record", {"title": "list", "lines": lines, "count": len(lines)})]}
        if question.startswith("Repeat the following list"):
            return {"content": question.split("\n", 1)[1]}
        if question.startswith("Repeat this list exactly, then"):
            return {"content": question.split("\n", 1)[1].split("\nThe image:")[0] + "\n" + self.colours(messages)[0]}
        if re.match(r"(Repeat|Copy|Write exactly|Echo|Output this)\b[^:]*: ", question):
            return {"content": question.split(": ", 1)[1]}
        return None

    def long_text(self, body: dict, question: str) -> dict:
        """Anything else: text that depends only on the question and the seed."""
        said = words((question, body.get("seed")), 300)
        return {"content": " ".join(said[:5] * 60 if "loops" in self.faults else said)}
