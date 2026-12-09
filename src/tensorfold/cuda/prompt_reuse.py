"""Recently prepared chat prompts, so a chat request that follows its own ``/v1/tokenize`` (clients count a prompt,
then send it ~250 ms later) reuses the token ids instead of rendering and encoding the conversation again.

Only templates whose render is a pure function of its arguments plus a state token they report take part
(``render_state``: DeepSeek-V4.1's encoder and its ``ReasoningMemory`` generation; a Jinja template that reads neither
the clock nor Jinja's randomness, ``ChatTemplate``); the key digests every argument of that render. Requests with
images, host payload credits or canonical capture never take part."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

ENTRIES = 4                     # tokenize -> chat pairs in flight at once; each keeps one prompt's ids


@dataclass(frozen=True)
class Prepared:
    ids: tuple[int, ...]        # immutable: each hit hands out its own list
    conversation: bytes | None  # the render's reasoning-recall digest (``remember_reply``'s ``conversation``)
    thought_open: bool
    owners: tuple[Any, ...]     # the tokenizer, template and segment encoder that made it (identity, never ids)
    compact: Any = None         # the same ids as one array('i') (``PreparedRequest.prompt_ids``) or None; immutable


class PromptReuse:
    """A bounded LRU of prepared chat prompts by render digest. Thread-safe; hits and misses are counted."""

    def __init__(self, entries: int = ENTRIES) -> None:
        self._items: OrderedDict[bytes, Prepared] = OrderedDict()
        self._entries = int(entries)
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def key(template, *, messages, tools, thinking, kwargs, add_generation_prompt, max_render_bytes):
        """The render's digest, with the template's state token; None when the template's render is not a pure
        function of these (no ``render_state``, or it reports None)."""
        state = getattr(template, "render_state", None)
        state = state() if callable(state) else None
        if state is None:
            return None, None
        try:
            # ensure_ascii: exact for any parsed JSON string (lone surrogates included); 1, 1.0 and true stay distinct.
            # Keys in their given order: a render may iterate a mapping in order (a tool's properties through
            # ``tojson``), so the same content in another key order is another render.
            text = json.dumps([messages, tools, bool(thinking), kwargs, add_generation_prompt, max_render_bytes,
                               repr(state)], ensure_ascii=True, separators=(",", ":"))
        except (TypeError, ValueError):
            return None, None       # not plain JSON: render it, never reuse it
        return hashlib.sha256(text.encode("ascii")).digest(), state

    def get(self, key: bytes, owners: tuple[Any, ...]) -> Prepared | None:
        with self._lock:
            found = self._items.get(key)
            if found is not None and all(a is b for a, b in zip(found.owners, owners, strict=True)):
                self._items.move_to_end(key)
                self.hits += 1
                return found
            self.misses += 1
            return None

    def put(self, key: bytes, prepared: Prepared) -> None:
        with self._lock:
            self._items[key] = prepared
            self._items.move_to_end(key)
            while len(self._items) > self._entries:
                self._items.popitem(last=False)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"hits": self.hits, "misses": self.misses, "entries": len(self._items)}
