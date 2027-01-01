"""The messages of the last long chats, parsed, so a body that sends one again is read from its new end on.

A client sends its whole chat with every turn, and twice where it counts the prompt first. At 300,000 tokens (1.25 MB)
parsing takes 8 ms and the digest the prepared prompt is found by 5 (``prompt_reuse.PromptReuse.key``); past 10,000
brackets ``json_nesting`` walks the text for 20 to 30 ms more. A body whose messages start with the bytes of a kept
chat's takes that chat's message objects; only the bytes behind them are parsed, and the digest goes on from the
kept chat's.

The kept objects are shared by every request that sends them: nothing may write into a request's messages."""

from __future__ import annotations

import json
import re
import secrets
import threading
from dataclasses import dataclass
from typing import Any

from providerone import json_nesting
from providerone.server.prompts import has_images
from providerone.server.request_body import loads

CHATS = 8                       # chats kept, each its messages' bytes and the objects they parse to
HELD = 1 << 25                  # what they may cost together (``Chat.cost``): plain text holds about 2.5 times its cost, a body of
                                # tiny values up to 13 times (400 MB); a full garbage collection walks it in up to 40 ms
LEAST = 1 << 17                 # bytes of the shortest body worth it (about 1 ms to parse and digest)
MOST = 1 << 23                  # and of the longest one: about two million tokens, more than a context window holds
_MESSAGES = re.compile(rb'"messages"\s*:\s*\[')
_MARK = secrets.token_hex(16)   # stands for the messages while the rest of a body is parsed
_array = json.JSONDecoder().raw_decode


def _media(raw: bytes, start: int, end: int) -> bool:
    """Whether a string of ``raw[start:end]`` may be inline media, which ``request_body.loads`` lifts out of the parse.
    (Behind a backslash the quote stands inside a string.)"""
    at = raw.find(b'"data:', start, end)
    while at >= 0 and raw[at - 1] == 0x5C:
        at = raw.find(b'"data:', at + 6, end)
    return at >= 0


@dataclass(eq=False)
class Chat:
    raw: bytes                  # its messages as sent: from their opening bracket to the last one's end
    messages: tuple[dict[str, Any], ...]
    cost: int                   # its bytes, and 64 for each bracket in them: every list and mapping has one
    digest: Any = None          # ``PromptReuse.key``'s state behind the first messages of these, or None


class LongChats:
    """Thread-safe. A chat that grew takes the place of the one it grew from."""

    def __init__(self, chats: int = CHATS, least: int = LEAST) -> None:
        self.limit, self.least = chats, least
        self._chats: list[Chat] = []            # the newest last
        self._lock = threading.Lock()

    def loads(self, raw: bytes) -> Any:
        """``request_body.loads(raw)``: the same value, and every refusal its own."""
        found = None
        if self.least <= len(raw) <= MOST and raw.startswith(b'{"'):
            found = _MESSAGES.search(raw)
        try:
            body = None if found is None else self._parse(raw, found.end() - 1)
        except (ValueError, RecursionError):
            body = None
        return loads(raw) if body is None else body

    def _parse(self, raw: bytes, start: int) -> dict[str, Any] | None:
        """The object ``raw`` holds, if the array at ``start`` is its ``messages``; else None. An object's text ends at its
        closing brace, whatever follows: an array that starts with a kept chat's bytes starts with its messages."""
        with self._lock:
            kept = max((chat for chat in self._chats if raw.startswith(chat.raw, start)), key=lambda chat: len(chat.raw),
                       default=None)
        # a string stands for the messages before: no byte behind it can be read as more of it
        first, at = (b'["",', start + 1) if kept is None else (b'[""', start + len(kept.raw))
        if _media(raw, 0, start) or _media(raw, at, len(raw)):              # (a kept chat holds none)
            return None
        text = (first + raw[at:]).decode("utf-8", "surrogatepass")          # as ``json.loads``
        brackets = json_nesting.check("{" + text)   # as deep as in the whole body
        new, end = _array(text)
        rest = text[end:]
        # The mark comes back as the body's messages only if the array is the value of its last key of that name.
        body = json_nesting.loads(f'{raw[:start].decode("utf-8", "surrogatepass")}"{_MARK}"{rest}')
        if type(body) is not dict or body.get("messages") != _MARK:
            return None
        del new[0]
        messages = body["messages"] = [*(() if kept is None else kept.messages), *new]
        if messages and all(type(message) is dict for message in new) and not has_images(new):
            last = len(raw) - len(rest.encode("utf-8", "surrogatepass")) - 1                # the closing bracket
            more = last - at + 64 * (brackets - rest.count("[") - rest.count("{"))
            self._keep(kept, Chat(raw[start:last], tuple(messages), more + (0 if kept is None else kept.cost),
                                  None if kept is None else kept.digest))
        return body

    def _keep(self, old: Chat | None, chat: Chat) -> None:
        if old is not None and len(old.raw) == len(chat.raw):
            chat = old
        if chat.cost > HELD:
            return
        with self._lock:                        # (two requests may have parsed the same new end at once)
            kept = [*(other for other in self._chats if not chat.raw.startswith(other.raw)), chat][-self.limit:]
            while sum(other.cost for other in kept) > HELD:
                del kept[0]
            self._chats = kept

    def holding(self, messages: list[Any]) -> Chat | None:
        """The kept chat of exactly these message objects."""
        with self._lock:
            chats = self._chats[::-1]
        return next((chat for chat in chats if len(chat.messages) == len(messages)
                     and all(a is b for a, b in zip(chat.messages, messages))), None)
