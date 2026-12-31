"""Render prompts and interpret reasoning and tool markup in replies."""

from __future__ import annotations

from typing import Any

from providerone.markup_lex import CALL_MARKS as _CALLS, markup_regions, partial_call_suffix, unquoted_find
from providerone.server.messages import _normalize_tool_call_arguments, late_system_role, normalize_messages

_THINK_END = "</think>"
# (what a reply writes to open its think block, what closes it): Qwen's prompt opens the block; Gemma 4's reply does
THINK_MARKERS = ("", _THINK_END)
CHANNEL_MARKERS = ("<|channel>thought", "<channel|>")


def _partial_tag(text: str, tag: str) -> int:
    """How many characters at the end of ``text`` could be the start of ``tag``."""

    for k in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


def split_thinking(text: str, *, finished: bool, markers: tuple[str, str] = THINK_MARKERS,
                   expect_thinking: bool = False, opened: bool = False,
                   allow_tool_calls: bool = True, answer_start: int | None = None) -> tuple[str, str]:
    """(reasoning, answer) of a thinking reply; while it streams, a tail that could begin a marker is held back."""

    if markers == CHANNEL_MARKERS:
        from providerone.server.gemma_values import split_gemma_thinking
        return split_gemma_thinking(text, finished=finished, opened=opened, expect_thinking=expect_thinking,
                                    allow_tool_calls=allow_tool_calls, answer_start=answer_start)
    # THINK_MARKERS: the prompt opens the block, so the reply starts inside it
    closer = markers[1]
    end = unquoted_find(text, closer)
    if end >= 0:
        return text[:end], text[end + len(closer):].lstrip("\n")
    call = next((region.start for region in markup_regions(text) if region.kind == 'call'), -1)
    if call >= 0:
        # a call written before the block closes: held while the block may still close, the answer if the reply ends
        if not finished:
            return text[:call], ""
        if any(text.startswith(opener, call) and close in text[call:] for opener, close in _CALLS):
            return text[:call], text[call:]
        return text, ""
    held = 0 if finished else max(_partial_tag(text, tag) for tag in (closer, *(opener for opener, _ in _CALLS)))
    return text[: len(text) - held], ""


def reasoning_count(tokens: list[int], think_end: int | None) -> int:
    """A thinking reply's reasoning tokens: through its close ``think_end`` (None or -1: not thinking), else all."""

    if think_end is None or think_end < 0:
        return 0
    return tokens.index(think_end) + 1 if think_end in tokens else len(tokens)


def hide_tool_calls(text: str, *, finished: bool, openers=None) -> str:
    """Hide lexical call frames; code and quoted values remain exact visible data."""
    parts, at, last_close = [], 0, None
    for region in markup_regions(text, finished=finished):
        if region.kind == 'call' and (openers is None or region.opener.lower() in openers):
            parts.append(text[at:region.start])
            at, last_close = region.end, region.closer
    tail = text[at:]
    spans = markup_regions(tail)
    opaque = bool(spans and spans[-1].end == len(tail) and spans[-1].kind != 'call')
    if not finished and not opaque:
        if last_close is not None and last_close.lower().startswith(tail.lstrip().lower()):
            tail = ''
        else:
            held = partial_call_suffix(tail, openers)
            tail = tail[:len(tail) - held]
    parts.append(tail)
    return ''.join(parts)


def render_prompt_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = False,
    add_generation_prompt: bool = True,
    reasoning_effort: str | None = None,
    late_system: str | None = None,
    renderer: Any = None,
) -> list[int]:
    """Render chat tokens; Qwen3.8 thinking effort ``medium`` preserves the system block, while default ``xhigh`` adds an instruction."""

    if late_system is None:
        late_system = template_late_system(tokenizer)
    messages = _normalize_tool_call_arguments(normalize_messages(messages, late_system=late_system))
    kwargs: dict[str, Any] = {
        "add_generation_prompt": add_generation_prompt,
        "enable_thinking": enable_thinking,
        "thinking_mode": "thinking" if enable_thinking else "chat",   # DeepSeek-V4's templates read this switch
    }
    if enable_thinking and reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    if tools:
        kwargs["tools"] = tools
    from providerone.server.prompt_literals import encode_hf_prompt, render_hf_prompt

    # Native values enter the selected HF template unchanged; output origins
    # survive filters/slicing so newly-created request controls remain data.
    rendered = encode_hf_prompt(tokenizer, render_hf_prompt(tokenizer, messages, renderer=renderer, **kwargs))
    ids = [int(t) for t in rendered]
    if not enable_thinking and add_generation_prompt:
        ids = _close_open_think(tokenizer, ids)
    return ids


def _close_open_think(tokenizer: Any, ids: list[int]) -> list[int]:
    """Close a trailing bare ``<think>`` when thinking is off: GLM-5.3's template writes one whatever the switch."""

    if not ids:
        return ids
    try:
        if tokenizer.decode([ids[-1]]).strip() != "<think>":
            return ids
        close = tokenizer.encode("</think>", add_special_tokens=False)
    except Exception:  # noqa: BLE001 - a tokenizer without these tokens keeps the prompt as rendered
        return ids
    return ids + [int(t) for t in close] if len(close) == 1 else ids


def template_late_system(tokenizer: Any) -> str:
    """The role a later system message renders as in this tokenizer's chat template (see ``late_system_role``)."""

    return late_system_role(lambda messages: tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False))


def is_title_request(messages: list[dict[str, Any]], tools: Any) -> bool:
    """Identify short session-title requests without tools so they can yield to foreground turns."""

    if tools or not messages or messages[0].get("role") != "system":
        return False
    size = sum(len(m["content"]) if isinstance(m.get("content"), str) else 4096 for m in messages)
    text = messages[0].get("content")
    return size < 4096 and isinstance(text, str) and "title" in text.lower()
