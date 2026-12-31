"""What the DeepSeek-V4.1 checks share: requests to one server, streamed replies and prompts cut from a corpus file.

Every command beside this file imports it. Standard library only.

  Server     one server's address and model; JSON calls, chat requests and /stats
  Reply      one streamed chat request on its own thread, with the arrival time of each piece of text
  Workload   prompts of a chosen length, cut from the corpus at a place fixed by their name
  Checks     the PASS / FAIL lines of a command

A server that wants an API key gets the first one of PROVIDERONE_API_KEY (keys separated by commas), as a bearer token.

Exit codes of every command: 0 every check passed (or a measurement or comparison was made), 1 a check failed,
2 the command could not do its work (usage, server, corpus or result file).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import socket
import struct
import sys
import threading
import time
import urllib.parse
import zlib
from pathlib import Path

PASSED, FAILED, CANNOT_CHECK = 0, 1, 2          # exit codes
START_S = 900                                   # the longest that streams may take to start


class CannotCheck(RuntimeError):
    """The server, corpus or result file cannot be used, so there is nothing to judge (exit code 2)."""


class Refused(CannotCheck):
    """The server answered a request with an HTTP error."""


# ---------------------------------------------------------------- requests

class Server:
    """One server. ``model``: the name to ask for; None takes the first one the server lists."""

    def __init__(self, url: str, model: str | None = None):
        try:
            self.address = urllib.parse.urlsplit(url)
            self.port = self.address.port
        except ValueError as error:
            raise CannotCheck(f"--url {url}: {error}") from None
        if self.address.scheme not in ("http", "https") or not self.address.hostname:
            raise CannotCheck(f"--url {url}: an address such as http://127.0.0.1:8000 is needed")
        self.headers = self._headers()
        if model is None:
            models = self.call("/v1/models").get("data")
            if not models:
                raise CannotCheck("the server lists no model; name one with --model")
            model = models[0]["id"]
        self.model = model

    @staticmethod
    def _headers() -> dict:
        keys = [key.strip() for key in os.environ.get("PROVIDERONE_API_KEY", "").split(",") if key.strip()]
        return {"Content-Type": "application/json", **({"Authorization": f"Bearer {keys[0]}"} if keys else {})}

    def connection(self, timeout: float) -> http.client.HTTPConnection:
        kind = http.client.HTTPSConnection if self.address.scheme == "https" else http.client.HTTPConnection
        return kind(self.address.hostname, self.port, timeout=timeout)

    def path(self, path: str) -> str:
        return self.address.path.rstrip("/") + path

    def call(self, path: str, body: dict | None = None, timeout: float = 600.0) -> dict:
        """The JSON answer to GET ``path``, or to POST ``path`` when there is a ``body``."""
        connection = self.connection(timeout)
        try:
            data = None if body is None else json.dumps(body).encode()
            connection.request("GET" if body is None else "POST", self.path(path), data, self.headers)
            reply = connection.getresponse()
            text = reply.read()
        except (OSError, http.client.HTTPException) as error:
            raise CannotCheck(f"{path}: {error!r}") from error
        finally:
            connection.close()
        if reply.status != 200:
            raise Refused(f"{path}: HTTP {reply.status}: {text[:500].decode(errors='replace')}")
        try:
            return json.loads(text)
        except ValueError as error:
            raise CannotCheck(f"{path}: the answer is not JSON: {error}") from None

    def body(self, messages: list, thinking: bool | None = None, **options) -> dict:
        """A chat request. ``thinking`` None leaves the switch to the server's default."""
        switch = {} if thinking is None else {"chat_template_kwargs": {"enable_thinking": thinking}}
        return {"model": self.model, "messages": messages, **switch, **options}

    def chat(self, messages: list, thinking: bool | None = None, **options) -> dict:
        """One chat reply, not streamed."""
        return self.call("/v1/chat/completions", self.body(messages, thinking, **options))

    def stats(self) -> dict:
        return self.call("/stats", timeout=60.0)

    def draft_stats(self) -> dict:
        """The DSpark counters of /stats."""
        found = self.stats().get("dspark")
        if not found:
            raise CannotCheck("/stats has no dspark section: the server does not draft with DSpark")
        return found

    def events(self, connection: http.client.HTTPConnection, body: dict):
        """Send the streamed chat request ``body`` on ``connection``; its events, each as soon as it arrives."""
        connection.request("POST", self.path("/v1/chat/completions"), json.dumps(body).encode(), self.headers)
        response = connection.getresponse()
        if response.status != 200:
            raise Refused(f"HTTP {response.status}: {response.read(500).decode(errors='replace')}")
        while line := response.readline():
            if line.startswith(b"data: {"):
                event = json.loads(line[6:])
                if event.get("error"):
                    raise CannotCheck(f"the stream ended with an error: {event['error']}")
                yield event


def user(content) -> dict:
    return {"role": "user", "content": content}


def assistant(text: str) -> dict:
    return {"role": "assistant", "content": text}


def message(reply: dict) -> dict:
    """The assistant message of a chat reply."""
    return reply["choices"][0]["message"]


def call_arguments(reply_message: dict) -> list[dict]:
    """The arguments of every tool call of an assistant message; {} for a call whose arguments are no JSON object."""
    found = []
    for call in reply_message.get("tool_calls") or []:
        try:
            arguments = json.loads(call["function"]["arguments"])
        except (TypeError, ValueError):
            arguments = {}
        found.append(arguments if isinstance(arguments, dict) else {})
    return found


def function_tool(name: str, description: str, properties: dict, **options) -> dict:
    """A function tool whose arguments are all required. ``options``: more fields of the function, such as strict."""
    parameters = {"type": "object", "properties": properties, "required": list(properties)}
    return {"type": "function", "function": {"name": name, "description": description, **options,
                                             "parameters": parameters}}


def png(rgb: tuple[int, int, int], size: int = 64) -> dict:
    """The message part of a ``size`` x ``size`` image of one colour, inline as a data URL."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)         # 8 bits a channel, RGB
    pixels = (b"\0" + bytes(rgb) * size) * size                         # each row starts with its filter byte
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels))
            + chunk(b"IEND", b""))
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}


# ---------------------------------------------------------------- streamed replies

def seed_of(name: str) -> int:
    """The sampling seed of the request called ``name``: the same in every run."""
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big") & 0x7FFFFFFF


class Reply:
    """One streamed chat request on its own thread.

    ``times``: when each piece of reply text arrived. ``progress``: (time, prompt tokens done) after each prompt
    chunk. ``usage`` and ``timing``: the last event's usage and the server's own ``providerone`` record. ``error``: why
    it failed. ``ended`` is None while it runs. The reply is exactly ``max_tokens`` long (ignore_eos) unless that is 1.
    ``mode`` "greedy" sends temperature 0; "sampled" sends a seed made from ``name``."""

    def __init__(self, server: Server, messages: list, max_tokens: int, name: str, mode: str = "sampled", **options):
        body = server.body(messages, False, max_tokens=max_tokens, stream=True,
                           stream_options={"include_usage": True}, return_progress=True, ignore_eos=max_tokens > 1)
        body |= options
        if mode == "greedy":
            body["temperature"] = 0
        else:
            body["seed"] = seed_of(name)
        self.times: list[float] = []
        self.progress: list[tuple[float, int]] = []
        self.usage, self.timing, self.error = None, {}, None
        self.sent, self.ended, self.cancelled = time.perf_counter(), None, False
        self.connection = server.connection(1800)
        try:
            self.connection.connect()
        except OSError as error:
            raise CannotCheck(f"{name}: {error!r}") from error
        self.socket = self.connection.sock      # http.client drops its reference once the reply closes the connection
        self.thread = threading.Thread(target=self._run, args=(server, body), daemon=True)
        self.thread.start()

    def _run(self, server, body):
        try:
            for event in server.events(self.connection, body):
                now = time.perf_counter()
                if any((choice.get("delta") or {}).get("content") for choice in event.get("choices", ())):
                    self.times.append(now)
                if event.get("prompt_progress"):
                    self.progress.append((now, event["prompt_progress"]["processed"]))
                if event.get("usage"):
                    self.usage, self.timing = event["usage"], event.get("providerone") or {}
        except Exception as error:          # noqa: BLE001 - kept for the caller; a cancelled request ends here too
            if not self.cancelled:
                self.error = repr(error)
        self.ended = time.perf_counter()

    def cancel(self):
        """Close the connection, as a client that goes away does, and wait for the thread."""
        self.cancelled = True
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass                            # it has already ended
        self.thread.join(timeout=60)

    def first_token_s(self) -> float:
        """Seconds to the first text, or to the end for a reply whose only token has no text."""
        return (self.times[0] if self.times else self.ended) - self.sent


def prompt_rate(reply: Reply) -> dict:
    """What a finished request says of its prompt: tokens, seconds to the first token, and new tokens a second over the
    prompt's wall time (decode rounds between its chunks included) and over its GPU time."""
    cached = reply.usage["prompt_tokens_details"]["cached_tokens"]
    new = reply.usage["prompt_tokens"] - cached
    wall, gpu = reply.timing.get("prefill_wall_s"), reply.timing.get("prefill_device_s")
    return {"prompt": reply.usage["prompt_tokens"], "cached": cached, "new": new, "ttft_s": reply.timing.get("ttft_s"),
            "tok_s": new / wall if wall else None, "gpu_tok_s": new / gpu if gpu else None}


def quantile(ordered: list, share: float):
    """The value at ``share`` of an ascending list, without interpolation."""
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def token_gaps(replies: list[Reply], begin: float, end: float) -> dict:
    """The times between successive pieces of text of each reply, for the pieces that arrived in (begin, end]: all of
    them in order of arrival, and their median, 99th percentile and maximum, in milliseconds."""
    pairs = sorted((later, earlier) for reply in replies for earlier, later in zip(reply.times, reply.times[1:])
                   if begin < later <= end)
    gaps = [1e3 * (later - earlier) for later, earlier in pairs]
    ordered = sorted(gaps)
    at = {share: quantile(ordered, share) if ordered else None for share in (0.5, 0.99, 1.0)}
    return {"gaps_ms": [round(gap, 1) for gap in gaps], "gap_p50_ms": at[0.5], "gap_p99_ms": at[0.99],
            "gap_max_ms": at[1.0]}


# ---------------------------------------------------------------- prompts from the corpus

class Workload:
    """Requests whose prompts are cut from the corpus.

    A prompt's text starts at a place taken from the SHA-256 of its name, so every run sends the same prompts and no
    two names share a prefix. The first request measures how many characters a token takes; lengths are right to
    within a few percent, not exact."""

    def __init__(self, server: Server, corpus: Path, mode: str = "sampled"):
        self.server, self.mode = server, mode
        self.text = Path(corpus).read_text(encoding="utf-8")
        self.chars = 4.0
        probe = self.whole([self.user("calibration", 20000)], "calibration")
        self.chars *= 20000 / probe.usage["prompt_tokens"]

    def excerpt(self, name: str, tokens: int) -> str:
        """About ``tokens`` tokens of corpus text for the prompt called ``name``."""
        length = int(tokens * self.chars)
        if length >= len(self.text):
            raise CannotCheck(f"the corpus has {len(self.text)} characters; {tokens} tokens need more than {length}")
        start = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") % (len(self.text) - length)
        return self.text[start:start + length]

    def user(self, name: str, tokens: int) -> dict:
        return user(f"Text {name}.\n{self.excerpt(name, tokens)}\n\nContinue this text at length.")

    def reply(self, messages: list, max_tokens: int, name: str, **options) -> Reply:
        return Reply(self.server, messages, max_tokens, name, self.mode, **options)

    @staticmethod
    def finished(reply: Reply, name: str) -> Reply:
        """``reply`` once it has ended; a failed one stops the command."""
        reply.thread.join()
        if reply.error or not reply.usage:
            raise CannotCheck(f"{name}: {reply.error or 'the stream ended without usage'}")
        return reply

    def whole(self, messages: list, name: str) -> Reply:
        """The prompt alone: one reply token, waited for."""
        return self.finished(self.reply(messages, 1, name), name)

    def wait_until_live(self, live: list[Reply]):
        """Until every stream has given text, all of them decode and no prompt fills."""
        since = time.perf_counter()
        while True:
            lanes = self.server.stats()["load"]["lanes"]
            if lanes.get("decode", 0) == len(live) and not lanes.get("prefill") and all(r.times for r in live):
                return
            if any(reply.ended is not None for reply in live) or time.perf_counter() - since > START_S:
                raise CannotCheck(f"the streams did not all start: {[reply.error or 'no error' for reply in live]}")
            time.sleep(0.1)

    def drain(self):
        """Wait until the server neither decodes nor fills a prompt."""
        for _ in range(1200):
            lanes = self.server.stats()["load"]["lanes"]
            if not lanes.get("decode") and not lanes.get("prefill"):
                return
            time.sleep(0.25)
        raise CannotCheck("the server did not finish its requests within five minutes")


# ---------------------------------------------------------------- commands

class Checks:
    """The named checks of one run, printed as they are made."""

    def __init__(self):
        self.results: list[dict] = []

    def __call__(self, name: str, passed, detail) -> None:
        self.results.append({"name": name, "pass": bool(passed), "detail": detail})
        print(f"{'PASS' if passed else 'FAIL'} {name}: {str(detail)[:300]}", flush=True)

    def finish(self) -> int:
        """The last line and the exit code."""
        failed = [result["name"] for result in self.results if not result["pass"]]
        print(f"FAILED: {len(failed)} of {len(self.results)} checks: {', '.join(failed)}" if failed else
              f"ALL {len(self.results)} CHECKS PASSED")
        return FAILED if failed else PASSED


def integers(text: str) -> list[int]:
    """An argparse type: comma-separated positive integers."""
    values = [int(part) for part in text.split(",")]
    if any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("comma-separated positive integers are needed")
    return values


def parser(doc: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)


def add_server(command: argparse.ArgumentParser) -> None:
    command.add_argument("--url", default="http://127.0.0.1:8000", help="the TEST server (default %(default)s)")
    command.add_argument("--model", help="the model's name (default: the first one of /v1/models)")


def add_corpus(command: argparse.ArgumentParser) -> None:
    command.add_argument("--corpus", type=Path, required=True,
                         help="the text file prompts are cut from: python tools/matrix_benchmark.py corpus "
                              "--commit 0913d721 --tokenizer MODEL_DIR --out corpus.txt")


def load(path) -> dict | list:
    """A result file."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as error:
        raise CannotCheck(f"{path}: not a JSON result file: {error}") from None


def save(path, value) -> None:
    Path(path).write_text(json.dumps(value) + "\n", encoding="utf-8")


def run(command, args) -> int:
    """The exit code of ``command(args)``. A server or file that cannot be used is no failed check."""
    try:
        return command(args) or PASSED
    except (CannotCheck, OSError) as error:
        print(f"cannot check: {error}", file=sys.stderr)
        return CANNOT_CHECK
