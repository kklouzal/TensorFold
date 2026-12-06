"""Prompt resume points follow the serving template's token boundaries."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tensorfold.engine.prefill_plan import PrefillPlan, message_markers

OPEN, ASSIST = 99, 98                    # a message's first token; the role token after it in an assistant message


def _plan(step: int, min_chunk: int) -> PrefillPlan:
    return PrefillPlan(step, (OPEN,), min_chunk, (OPEN, ASSIST))


def test_candidate_points_use_assistant_messages_and_the_second_opened_message() -> None:
    tokens = [5] * 44
    for at in (0, 3, 15, 30):
        tokens[at] = OPEN                                   # messages; 0 and 3 are the first two
    for at in (10, 21, 24, 40):
        tokens[at:at + 2] = [OPEN, ASSIST]                  # assistant messages
    assert _plan(16, 4).points(np.array(tokens)) == [3, 10, 21, 24, 40]


def test_the_min_chunk_is_between_the_assistant_header_and_the_step() -> None:
    for bad in (0, 1, 17):
        with pytest.raises(ValueError):
            _plan(16, bad)


class _ChatTemplate:
    """ChatML-like rendering: ``<|im_start|>`` (1) role, content, ``<|im_end|>`` (2); ids 1 and 2 are special."""

    def __init__(self, special: bool = True, opener: int = 1) -> None:
        self.opener = opener
        self.added_tokens_decoder = {1: SimpleNamespace(special=special), 2: SimpleNamespace(special=special)}

    def encode(self, text: str, **_: Any) -> list[int]:
        return [ord(c) - 0xE000 if ord(c) >= 0xE000 else 10 + ord(c) % 50 for c in text]

    def decode(self, ids, **_: Any) -> str:
        return "".join(chr(0xE000 + token) for token in ids)

    def apply_chat_template(self, messages: list[dict[str, Any]], *, tokenize=True, **kwargs: Any):
        ids = self._ids(messages, **kwargs)
        return ids if tokenize else self.decode(ids)

    def _ids(self, messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
        ids: list[int] = []
        for m in messages:
            ids += [self.opener, *self.encode(m["role"] + "\n" + str(m.get("content", ""))), 2]
        if kwargs.get("add_generation_prompt", True):
            ids += [self.opener, *self.encode("assistant\n")]
        return ids


def test_message_markers_come_from_the_chat_template() -> None:
    # every message opens with 1; an assistant's role text begins with "a", a user's with "u" (57 and 27 here)
    assert message_markers(_ChatTemplate()) == ((1,), (1, 57))
    assert message_markers(_ChatTemplate(special=False)) == ((), ())   # plain text never splits prompts


def test_role_tokens_that_open_messages_are_openers_and_the_assistants_is_its_header() -> None:
    class RoleTokens(_ChatTemplate):
        """GLM-like: each role has its own special token (3 user, 4 assistant) and no shared one."""

        def __init__(self) -> None:
            super().__init__()
            self.added_tokens_decoder = {3: SimpleNamespace(special=True), 4: SimpleNamespace(special=True)}

        def _ids(self, messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
            ids = [5, 6]                                               # a preamble, not a message
            for m in messages:
                ids += [3 if m["role"] == "user" else 4, *self.encode(str(m.get("content", "")))]
            if kwargs.get("add_generation_prompt", True):
                ids += [4]
            return ids

    assert message_markers(RoleTokens()) == ((3, 4), (4,))


class _LastReplyThinks(_ChatTemplate):
    """Qwen3.5/3.6-like: a reply after the last user message keeps an empty think block (3), history drops it."""

    def _ids(self, messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        ids: list[int] = []
        for i, m in enumerate(messages):
            think = [3] if m["role"] == "assistant" and i > last_user else []
            ids += [self.opener, *self.encode(m["role"] + "\n"), *think, *self.encode(str(m.get("content", ""))), 2]
        if kwargs.get("add_generation_prompt", True):
            ids += [self.opener, *self.encode("assistant\n"), 3]
        return ids


def test_a_template_that_renders_the_last_reply_unlike_history_marks_messages_like_chatml() -> None:
    # [user, reply] is no prefix of [user, reply, user]: the user message is found at the one opener after they part
    assert message_markers(_LastReplyThinks()) == message_markers(_ChatTemplate()) == ((1,), (1, 57))
    assert message_markers(_LastReplyThinks(special=False)) == ((), ())


def test_openers_come_only_from_renders_that_extend_the_one_before() -> None:
    class EndsEveryRender(_ChatTemplate):
        """Phi-like: a render without the generation prompt ends in an end token (2), so none extends another."""

        def _ids(self, messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
            ids = super()._ids(messages, **kwargs)
            return ids if kwargs.get("add_generation_prompt", True) else [*ids, 2]

    assert message_markers(EndsEveryRender()) == ((), ())


def test_a_template_that_cannot_render_the_probe_gets_the_grid_alone() -> None:
    from jinja2 import TemplateError

    class Broken(_ChatTemplate):
        def _ids(self, messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
            raise TemplateError("unsupported conversation")

    assert message_markers(Broken()) == ((), ())
