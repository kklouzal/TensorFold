"""Counts of what a chat server's log could not tell: where a conversation's next prompt stops matching what the last turn
left, whether the ids of a returned reply changed though its text did not, and tool calls written in invented markup.

Rank 0's host only, behind each finished chat reply, on a thread of its own: no reply waits for it. Only a renderer whose
prompts grow by appending has one (``continues``: DeepSeek-V4.1's). Lines and counters hold positions, counts and names of
kinds, never text of a prompt or reply, nor a tool's name.

A prompt is compared with the last ones of ``CHATS`` conversations: whole blocks of 64 tokens by their chained hashes
(``prefix_index``), then token by token through the last block and the reply. What it is compared with is the prompt of the
same first user message that it shares most with; its outcome there:

  * ``continued``: it holds that prompt and its whole reply. ``repeated``: it is that prompt, or a start of it.
  * ``reply``: it leaves the reply. ``same_text``: the text goes on as the reply's did, other ids spell it (a sampled reply
    need not be the ids the tokenizer picks); ``other_text``: the client sent something else.
  * ``prompt``: it leaves the prompt itself. ``effort``, ``system`` and ``tools`` count those that also changed one of
    these, all of which stand before the first message. (Another request about the same first message, such as one for
    its title, counts here once.)

``uncached``: it shared ``LOST`` tokens or more with some recent prompt that the cache did not have. The server lost those,
where in the other outcomes the client changed the prompt."""

from __future__ import annotations

import hashlib
import json
import queue
import re
import threading
from collections import OrderedDict
from typing import Any, NamedTuple

import numpy as np

from providerone.families.qwen4_exp.cuda.prefix_index import BLOCK, chain, compact

CHATS = 64                      # conversations remembered: 1/8 byte a prompt token and 4 a reply token each
PENDING = 16                    # finished replies waiting for the thread; more are dropped and counted
LOST = 4096                     # shared tokens past the cached ones that are worth a line

MARKUP = ("tool_call", "tool_calls", "tool_use", "function_call", "function_calls", "function", "invoke")
_TAG = re.compile(r" {0,3}<([A-Za-z_][\w.-]*)")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")


def invented_call(answer: str, names=()) -> str | None:
    """The kind of tool-call markup of no such format that ``answer`` has at a line's start outside code fences: one of
    ``MARKUP``, or ``offered_name`` for ``<`` and one of the offered tools' ``names``; None without any."""
    fence = None
    for line in answer.splitlines():
        mark = _FENCE.match(line)
        if mark is not None:
            if fence is None:
                fence = mark[1]
            elif mark[1].startswith(fence) and not line.strip().strip(fence[0]):
                fence = None
        elif fence is None and (tag := _TAG.match(line)) is not None:
            if (name := tag[1].lower()) in MARKUP:
                return name
            if tag[1] in names:
                return "offered_name"
    return None


class Finished(NamedTuple):
    """One finished chat reply. Everything is read once, on the thread, and nothing is changed."""
    request_id: str
    prompt: Any                 # its token ids, compact or not
    cached: int
    out: list[int]
    messages: list
    tools: list
    effort: Any                 # what the render took: a level, a number or None; False with thinking off
    answer: str | None          # the reply's text past its thinking when tools were offered and none was called
    names: tuple[str, ...]      # of the offered tools


class _Chat(NamedTuple):
    blocks: np.ndarray          # the prompt's chained block hashes
    tokens: int                 # the prompt's length
    rest: np.ndarray            # its ids past the last whole block, then the reply's
    asked: bytes                # digest of the first user message
    head: tuple                 # effort, digests of the system text and of the tools


def _brief(value):
    """``value`` with its long strings shortened: json.dumps of a whole image or prompt would hold the interpreter's lock, and
    with it every decode round, for its time. A data URL is told by its length and three samples, other text by its hash."""
    if isinstance(value, str):
        n = len(value)
        if n <= 4096:
            return value
        if value.startswith("data:"):
            return ["data", n, value[:256], value[n // 2:n // 2 + 256], value[-256:]]
        return ["text", n, hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()]
    if isinstance(value, dict):
        return {key: _brief(item) for key, item in value.items()}
    return [_brief(item) for item in value] if isinstance(value, (list, tuple)) else value


def _digest(value) -> bytes:
    return hashlib.sha256(json.dumps(_brief(value), ensure_ascii=True, default=repr).encode()).digest()


def _pictures(messages) -> bool:
    """Whether a message has a part that is not text. Every image has the same token ids here, not in the prefix cache."""
    return any(isinstance(part, dict) and part.get("type") not in (None, "text")
               for message in messages if isinstance(message.get("content"), list) for part in message["content"])


def _equal(a, b) -> int:
    """How many tokens (or hashes) ``a`` and ``b`` start with in common."""
    n = min(len(a), len(b))
    other = np.flatnonzero(a[:n] != b[:n])
    return int(other[0]) if len(other) else n


class ReplyAudit:
    def __init__(self, decode) -> None:
        self.decode = decode                    # ids -> text, control tokens included
        self._chats: OrderedDict[tuple, _Chat] = OrderedDict()
        self._queue: queue.Queue = queue.Queue(PENDING)
        self._thread, self._lock = None, threading.Lock()
        self.outcomes = dict.fromkeys(("new", "continued", "repeated", "reply", "prompt"), 0)
        self.changed = dict.fromkeys(("effort", "system", "tools"), 0)
        self.replies = dict.fromkeys(("same_text", "other_text"), 0)
        self.recomputed = dict.fromkeys(self.replies, 0)        # reply tokens past the first other id
        self.invented: dict[str, int] = {}
        self.uncached = self.uncached_tokens = self.dropped = self.failed = 0

    def finished(self, reply: Finished) -> None:
        """Hand ``reply`` to the thread (started here); never waits."""
        if self._thread is None:
            with self._lock:
                if self._thread is None:
                    self._thread = threading.Thread(target=self._serve, name="reply-audit", daemon=True)
                    self._thread.start()
        try:
            self._queue.put_nowait(reply)
        except queue.Full:
            self.dropped += 1

    def _serve(self) -> None:
        while True:
            reply = self._queue.get()
            try:
                for line in self.read(reply):
                    print(f"[providerone] {line}", flush=True)
            except Exception as error:  # noqa: BLE001 - a count is lost, never the server
                self.failed += 1
                print(f"[providerone] reply audit failed: {type(error).__name__}", flush=True)
            finally:
                reply = None                    # the request's body goes now, not at the next reply
                self._queue.task_done()

    def read(self, reply: Finished) -> list[str]:
        """Count ``reply`` and remember its conversation; the log lines it is worth."""
        lines = []
        kind = None if reply.answer is None else invented_call(reply.answer, reply.names)
        if kind is not None:
            self.invented[kind] = self.invented.get(kind, 0) + 1
            lines.append(f"invented_call {reply.request_id} kind={kind}")
        ids = np.frombuffer(compact(reply.prompt), dtype=np.int32)
        n, whole = len(ids), len(ids) // BLOCK
        blocks = np.array(chain(compact(reply.prompt), whole), dtype=np.uint64)
        first = next((i for i, m in enumerate(reply.messages) if m.get("role") == "user"), len(reply.messages))
        asked = _digest(reply.messages[first:first + 1])
        head = reply.effort, _digest(reply.messages[:first]), _digest(reply.tools)

        shared, before, common = 0, None, 0
        for chat in self._chats.values():
            k = _equal(blocks, chat.blocks)
            same = k * BLOCK
            if k == len(chat.blocks):
                same += _equal(ids[same:], chat.rest)
            shared = max(shared, same)
            if chat.asked == asked and (before is None or same >= common):
                before, common = chat, same
        outcome, note = "new", ""
        if before is not None:
            out = before.rest[before.tokens % BLOCK:]
            at = common - before.tokens
            if common == n:
                outcome = "repeated"
            elif at >= len(out) - 1:            # the last id may be the end token
                outcome = "continued"
            elif at >= 0:
                outcome = "reply"
                left = out[at:].tolist()
                text = "same_text" if self.decode(ids[common:common + 2 * len(left) + BLOCK].tolist()).startswith(
                    self.decode(left)) else "other_text"
                self.replies[text] += 1
                self.recomputed[text] += len(left)
                note = f" reply_at={at}/{len(out)} {text}"
            else:
                outcome = "prompt"
                # the effort is the prompt's first line; two names of one effort render alike
                changed = [name for name, a, b in zip(self.changed, head, before.head)
                           if a != b and (name != "effort" or common < BLOCK)]
                for name in changed:
                    self.changed[name] += 1
                note = f" last_prompt={before.tokens} changed={','.join(changed) or 'messages'}"
        self.outcomes[outcome] += 1
        lost = 0 if _pictures(reply.messages) else shared - reply.cached
        if lost >= LOST:
            self.uncached += 1
            self.uncached_tokens += lost
        if lost >= LOST or outcome in ("reply", "prompt"):
            lines.append(f"match {reply.request_id} {outcome} prompt={n} cached={reply.cached} common={common} "
                         f"shared={shared}{note}")

        key = asked, head
        self._chats[key] = _Chat(blocks, n, np.concatenate((ids[whole * BLOCK:], np.array(reply.out, dtype=np.int32))),
                                 asked, head)
        self._chats.move_to_end(key)
        while len(self._chats) > CHATS:
            self._chats.popitem(last=False)
        return lines

    def stats(self) -> dict:
        return {"turns": dict(self.outcomes), "changed": dict(self.changed), "returned_replies": dict(self.replies),
                "recomputed_reply_tokens": dict(self.recomputed), "uncached": self.uncached,
                "uncached_tokens": self.uncached_tokens, "invented_calls": dict(self.invented),
                "chats": len(self._chats), "dropped": self.dropped, "failed": self.failed}
