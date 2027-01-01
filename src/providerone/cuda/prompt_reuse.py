"""Recently prepared chat prompts, so a chat request that follows its own ``/v1/tokenize`` (clients count a prompt,
then send it ~250 ms later) reuses the token ids instead of rendering and encoding the conversation again.

A renderer whose prompts grow by appending (``continues``: DeepSeek-V4.1's) also starts a conversation's next prompt
from the last one that ended in a user turn or tool results (``Start``): only the messages after it are rendered and
encoded. At 205K tokens that takes 23 ms instead of 78. The engine takes a prompt as a tuple: the newest starts keep
theirs too, so the next prompt adds its new ids to it instead of converting all of them again (400K tokens: 1 ms, not 9).

Only templates whose render is a pure function of its arguments plus a state token they report take part
(``render_state``: DeepSeek-V4.1's encoder and its ``ReasoningMemory`` generation; a Jinja template that reads neither
the clock nor Jinja's randomness, ``ChatTemplate``); the key digests every argument of that render. Requests with
host payload credits or canonical capture never take part, and those with images only for a renderer that ``continues``."""

from __future__ import annotations

import hashlib
import json
import marshal
import re
import threading
from array import array
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from providerone.server.long_chats import LongChats

ENTRIES = 4                     # tokenize -> chat pairs in flight at once; each keeps one prompt's ids
STARTS = 64                     # conversations that can be continued, and the tokens they may hold (4 bytes each)
START_TOKENS = 32 << 20
TUPLES = 8                      # of these, the ones whose ids are also kept as a tuple, and the tokens those may hold
TUPLE_TOKENS = 4 << 20          # (about 36 bytes each: at most 150 MB)
BOUNDED = 7 << 20               # messages of this many ``marshal`` bytes at most: ``Key.size`` is a bound, not a count
_SURROGATE = re.compile(rb"\xed[\xa0-\xbf]").search
_dumps = json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).encode


@dataclass(frozen=True)
class Prepared:
    ids: tuple[int, ...]        # immutable: each hit hands out its own list (the encoder's list where none is kept)
    conversation: bytes | None  # the render's reasoning-recall digest (``remember_reply``'s ``conversation``)
    thought_open: bool
    owners: tuple[Any, ...]     # the tokenizer, template and segment encoder that made it (identity, never ids)
    compact: Any = None         # the same ids as one array('i') (``PreparedRequest.prompt_ids``) or None; immutable


@dataclass(frozen=True)
class Start:
    """A prompt that ends where its reply begins, as the start of the conversation's later prompts."""
    ids: array
    conversation: bytes
    looked: tuple[Any, ...]     # what its render read from the reasoning recall (``ReasoningMemory.unchanged``)
    rendered: int               # the text's UTF-8 bytes
    owners: tuple[Any, ...]


@dataclass(frozen=True)
class Key:
    digest: bytes               # every argument of the render and the template's state
    marks: tuple[tuple[int, bytes], ...]    # (n, digest of the arguments with only the first n messages), n ascending
    size: int                   # at least the UTF-8 bytes of the arguments as JSON


class PromptReuse:
    """A bounded LRU of prepared chat prompts by render digest, and one of the prompts later ones start with.
    Thread-safe; hits, misses and continued prompts are counted."""

    def __init__(self, entries: int = ENTRIES) -> None:
        self._items: OrderedDict[bytes, Prepared] = OrderedDict()
        self._entries = int(entries)
        self._starts: OrderedDict[bytes, Start] = OrderedDict()
        self._held = 0
        self._tuples: OrderedDict[bytes, tuple[int, ...]] = OrderedDict()      # by the digest of a kept start
        self._lock = threading.Lock()
        self.chats = LongChats()                # the parsed messages of bodies that send a long chat again
        self.hits = self.misses = self.continued = 0

    @staticmethod
    def key(template, *, messages, tools, thinking, kwargs, add_generation_prompt, max_render_bytes, chats=None):
        """The render's ``Key``, with the template's state token; None when the template's render is not a pure
        function of these (no ``render_state``, or it reports None). ``chats`` (``long_chats.LongChats``): where
        these very messages are kept, the digest goes on behind those it was made of before, and is left there."""
        state = getattr(template, "render_state", None)
        state = state() if callable(state) else None
        if state is None:
            return None, None
        try:
            # 1, 1.0 and true stay distinct. Strict UTF-8: a string with surrogates, which no render encodes, has no key
            # (as ASCII escapes, two of them would read as the character they spell).
            # Keys in their given order: a render may iterate a mapping in order (a tool's properties through
            # ``tojson``), so the same content in another key order is another render.
            # A message is digested as its ``marshal`` bytes (version 2: no references, so equal values of equal types
            # have equal bytes), in 35 to 50% of the time its JSON takes; one that has none, as JSON.
            text = _dumps([tools, bool(thinking), kwargs, max_render_bytes]).encode()
            tasks = any(isinstance(m, dict) and m.get("task") is not None for m in messages)      # no reply prefix
            chat = None if chats is None else chats.holding(messages)
            known = None if chat is None else chat.digest
            if known is not None and known[0] == (text, tasks):
                _, done, chain, marks, size, packed, before = known
                chain, marks = chain.copy(), list(marks)
            else:
                done, chain, marks, size, packed, before = 0, hashlib.sha256(text), [], len(text), 0, None
            for n, message in enumerate(messages[done:], done):
                role = message.get("role") if isinstance(message, dict) and not tasks else None
                if role == "assistant" and before in ("user", "tool"):
                    marks.append((n, chain.digest()))
                before = role
                try:
                    data = marshal.dumps(message, 2)
                    if b"\xed" in data and _SURROGATE(data):
                        _dumps(message).encode()             # (or a length's bytes that read like one)
                    chain.update(data)           # it holds its own length
                    packed += len(data)
                except ValueError:
                    data = _dumps(message).encode()
                    chain.update(b"\n" + data)   # no JSON text holds a line break, and no marshal type is one
                    size += len(data)
            if chat is not None:
                chat.digest = (text, tasks), len(messages), chain.copy(), tuple(marks), size, packed, before
            if before in ("user", "tool"):
                marks.append((len(messages), chain.digest()))
            chain.update(_dumps([add_generation_prompt, repr(state)]).encode())
            if packed <= BOUNDED and max_render_bytes is None:
                size += 6 * packed               # JSON's longest escape: six characters for a byte
            else:
                size = len(_dumps([tools, bool(thinking), kwargs, max_render_bytes, messages]).encode())
        except (TypeError, ValueError):
            return None, None       # not plain JSON text: render it, never reuse it
        return Key(chain.digest(), tuple(marks), size), state

    def start(self, key: Key, owners: tuple[Any, ...], unchanged) -> tuple[int, Start, tuple[int, ...] | None] | None:
        """The longest kept start of ``key``'s prompt whose recall is ``unchanged``: how many messages it holds, it,
        and its ids as a tuple if they are kept so."""
        with self._lock:
            for n, digest in reversed(key.marks):
                found = self._starts.get(digest)
                if (found is not None and all(a is b for a, b in zip(found.owners, owners, strict=True))
                        and unchanged(found.looked)):
                    self._starts.move_to_end(digest)
                    return n, found, self._tuples.get(digest)
        return None

    def begin(self, key: Key, messages: int, start: Start, ids: tuple[int, ...] | None = None,
              after: Start | None = None) -> None:
        """Keep the prompt of all ``messages`` messages, its reply prefix included, if later ones start with it.
        ``ids``: its ids as a tuple; the one of ``after``, the start it continues, goes (a conversation keeps one)."""
        if not key.marks or key.marks[-1][0] != messages or self._entries == 0 or len(start.ids) > START_TOKENS:
            return
        with self._lock:
            digest = key.marks[-1][1]
            old = self._starts.pop(digest, None)
            self._held += len(start.ids) - (0 if old is None else len(old.ids))
            self._starts[digest] = start
            self._tuples.pop(digest, None)           # never another prompt's
            if after is not None:
                for _n, before in key.marks[:-1]:
                    if self._starts.get(before) is after:
                        self._tuples.pop(before, None)
            if ids is not None:
                self._tuples[digest] = ids
            while len(self._starts) > STARTS or self._held > START_TOKENS:
                gone, dropped = self._starts.popitem(last=False)
                self._held -= len(dropped.ids)
                self._tuples.pop(gone, None)
            while len(self._tuples) > TUPLES or sum(map(len, self._tuples.values())) > TUPLE_TOKENS:
                self._tuples.popitem(last=False)

    def get(self, key: Key, owners: tuple[Any, ...]) -> Prepared | None:
        key = key.digest
        with self._lock:
            found = self._items.get(key)
            if found is not None and all(a is b for a, b in zip(found.owners, owners, strict=True)):
                self._items.move_to_end(key)
                self.hits += 1
                return found
            self.misses += 1
            return None

    def put(self, key: Key, prepared: Prepared, *, continued: bool = False) -> None:
        key = key.digest
        with self._lock:
            self.continued += continued
            self._items[key] = prepared
            self._items.move_to_end(key)
            while len(self._items) > self._entries:
                self._items.popitem(last=False)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"hits": self.hits, "misses": self.misses, "entries": len(self._items),
                    "continued": self.continued, "starts": len(self._starts), "start_tokens": self._held}
