"""Previous GLM template adapter used as an independent CUDA prompt-rendering reference."""

from __future__ import annotations

from typing import Any

from providerone.families.glm5_next.prompts import EFFORT_LINE, OPENED, clear_thinking, thinking_off_prompt


def thinking_off(text: str) -> str:
    """The checkpoint text as the thinking-off template renders it: no effort line, an empty think block."""

    text = text.replace(EFFORT_LINE, "", 1)
    return text + "</think>" if text.endswith(OPENED) else text


class GlmTokenizer:
    """The checkpoint's reference tokenizer, its chat template read through ``thinking_off`` when thinking is off
    and given ``clear_thinking`` (``clear_thinking()``) when the call leaves it unset."""

    def __init__(self, inner: Any, clear: bool | None = None) -> None:
        self._inner = inner
        self._clear = clear_thinking() if clear is None else clear

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def render_prompt_literals(self, messages, **kwargs):
        """Preserve the native wrapper's post-render transformation and origins."""
        from providerone.server.prompt_literals import render_hf_prompt

        kwargs.setdefault("clear_thinking", self._clear)
        rendered = render_hf_prompt(self._inner, messages, **kwargs)
        if kwargs.get("enable_thinking", True) is not False:
            return rendered
        return thinking_off_prompt(rendered)

    def apply_chat_template(self, messages: Any, *args: Any, tokenize: bool = True, **kwargs: Any) -> Any:
        kwargs.setdefault("clear_thinking", self._clear)
        if kwargs.get("enable_thinking", True) is not False:
            return self._inner.apply_chat_template(messages, *args, tokenize=tokenize, **kwargs)
        text = thinking_off(self._inner.apply_chat_template(messages, *args, tokenize=False, **kwargs))
        return list(self._inner.encode(text, add_special_tokens=False)) if tokenize else text
