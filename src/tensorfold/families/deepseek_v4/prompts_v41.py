"""DeepSeek-V4.1-Flash (``deepseek_v41``) chat prompts: TensorFold's version of DeepSeek's own V4.1 encoder.

V4.1 differs from V4 (prompts.py, unchanged): a leading system message and the thinking-mode
"Reasoning Effort: N (range 1-100, ...)" line open with <｜System｜>; a later system message is
its own turn; DSML tags are "<｜DSML｜ calls>" / " invoke" / " parameter". Efforts follow
1Cat-vLLM's ``deepseek_v41`` tokenizer: low/high/max or an int 1-100 as the encoder takes them,
medium 75, xhigh 100, none turns thinking off, unset is the encoder's default (high, 75).
Tools join the first system message (one is added if needed), as DeepSeek's ``load_cases`` and
the V4 wrapper attach them, and a requested reply format follows them under "## Response Format:". The text is
``literal_prompts_v41``'s, which names its differences from DeepSeek's file. Images (``images=True``, the CUDA lane's vision frontend): each image part of a user
message or tool result renders as one ``<｜deepseek_image｜>`` in block order, the message's parts joined with
"\n\n" as in the official encoder; text-only prompts render exactly as without the switch.
"""

from __future__ import annotations

import copy
from typing import Any

from .prompts import DeepSeekTokenizer
from .vendor.encoding_dsv41 import ASSISTANT_SP_TOKEN as ASSISTANT

EFFORTS = {"low": "low", "medium": 75, "high": "high", "xhigh": 100, "max": "max"}
SOURCE = "TensorFold DeepSeek-V4.1 prompt 20261223 (DeepSeek-V4.1-Flash-1214 encoder bd194ea0)"


def message_points(token_id: Any) -> Any:
    """Where a V4.1 prompt's token ids end a message (``token_id``: the tokenizer's control-token lookup) ->
    ``points(ids)``: the sorted positions p in (0, len(ids)) at which the encoder's framing starts the next one.

      * a ``<｜User｜>`` (a user turn or a group of tool results), a later ``<｜System｜>`` or a
        ``<｜latest_reminder｜>`` at p: the system prompt, the assistant reply (thinking and DSML calls through its
        EOS) or the message before it ends at p;
      * an ``<｜Assistant｜>`` at a, with its ``<think>`` / ``</think>`` at a + 1: the user turn and its generation
        header end at a + 2 (else a + 1), where the reply starts; a prompt that ends there (the generation prompt)
        ends at this point, so its next turn resumes on it when it re-renders that header unchanged (thinking
        without tools re-renders ``<think>`` as ``</think>``: ``rerendered_header``).

    Request text never encodes as a control token (``literal_prompts_v41``), so these ids are the encoder's own
    framing. Every point is a function of the ids before it and the id at it, never of the ids after it."""

    import numpy as np

    from .vendor import encoding_dsv41 as native

    def need(text: str) -> int:
        found = token_id(text)
        if found is None:
            raise ValueError(f"the tokenizer has no {text} control token")
        return int(found)

    openers = np.array([need(native.USER_SP_TOKEN), need(native.SYSTEM_SP_TOKEN),
                        need(native.LATEST_REMINDER_SP_TOKEN)], dtype=np.int64)
    assistant = need(ASSISTANT)
    thinks = np.array([need(native.thinking_start_token), need(native.thinking_end_token)], dtype=np.int64)

    def points(ids: Any) -> list[int]:
        arr = np.asarray(ids, dtype=np.int64)
        starts = np.flatnonzero(np.isin(arr, openers))
        heads = np.flatnonzero(arr[:-1] == assistant)
        ends = heads + 1 + np.isin(arr[heads + 1], thinks)
        found = np.union1d(starts, ends)
        return [int(p) for p in found if 0 < p < len(arr)]

    return points


def rerendered_header(token_id: Any) -> Any:
    """-> ``header(ids)``: n - 1 for a prompt of n ids that ends in the thinking generation header
    ``<｜Assistant｜><think>`` and carries no tools, else None. Tools join the leading system message (``_prepare``)
    and their section always frames the call syntax with ``｜DSML｜``, so a prompt carries tools exactly when that id
    comes before its first ``<｜User｜>`` (a reply's DSML calls come after it). Thinking without tools drops the
    earlier replies' reasoning (the encoder's ``drop_thinking``), so the next turn re-renders this header as
    ``<｜Assistant｜></think>``: it shares this prompt's first n - 1 ids, not n (the exact end, kept at n, does not
    serve it). With tools, or without thinking, the next turn renders the header unchanged and resumes at the exact
    end. Request text never encodes as a control token (``literal_prompts_v41``). A cost hint only: a chunk may end
    at any position exactly."""

    import numpy as np

    from .vendor import encoding_dsv41 as native

    def need(text: str) -> int:
        found = token_id(text)
        if found is None:
            raise ValueError(f"the tokenizer has no {text} control token")
        return int(found)

    assistant, think = need(ASSISTANT), need(native.thinking_start_token)
    user, dsml = need(native.USER_SP_TOKEN), need(native.dsml_token)

    def header(ids: Any) -> int | None:
        n = len(ids)
        if n < 3 or ids[-1] != think or ids[-2] != assistant:
            return None
        arr = np.asarray(ids, dtype=np.int64)
        for start in range(0, n, 1 << 15):     # only the leading system prompt is scanned, not a 500K-token prompt
            block = arr[start:start + (1 << 15)]
            users = np.flatnonzero(block == user)
            system = block[:users[0]] if len(users) else block
            if (system == dsml).any():
                return None
            if len(users):
                break
        return n - 1

    return header


# What an image part becomes for the encoder: upstream's image_url block (its source is never read; the server
# holds the decoded pixels), so the renderer places the placeholder exactly as for a checkpoint request.
IMAGE_BLOCK = {"type": "image_url", "image_url": {"url": "tensorfold-image"}}


def _blocks(value: Any, images: bool) -> Any:
    """``value`` (a content list) checked: text and tool results, and with ``images`` also the server's image parts
    (``{"type": "image"}`` from ``split_images``) as IMAGE_BLOCK copies; other values unchanged."""
    if not isinstance(value, list):
        return value
    out = []
    for block in value:
        kind = block.get("type") if isinstance(block, dict) else None
        if images and kind in ("image", "image_url"):
            out.append(copy.deepcopy(IMAGE_BLOCK))
            continue
        if kind not in ("text", "tool_result"):
            raise ValueError("DeepSeek-V4.1 prompts admit text, tool results" + (" and images" if images else
                             " only (no images)"))
        if kind == "tool_result" and isinstance(block.get("content"), list):
            block = {**block, "content": _blocks(block["content"], images)}
        out.append(block)
    return out


_SYSTEM_SHOWS = ("content", "content_blocks", "tools", "response_format", "task")


def _prepare(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, thinking: bool,
             reasoning_effort: Any, images: bool = False,
             response_format: Any = None) -> tuple[list[dict[str, Any]], bool, Any]:
    """Copied messages with tools and the reply's format attached, the thinking switch and the encoder's effort."""

    if thinking and reasoning_effort is not None:
        if reasoning_effort == "none":
            thinking, reasoning_effort = False, None
        elif type(reasoning_effort) is int:
            if not 1 <= reasoning_effort <= 100:
                raise ValueError(f"DeepSeek-V4.1 reasoning_effort {reasoning_effort} is outside 1-100")
        elif isinstance(reasoning_effort, str) and str.__str__(reasoning_effort) in EFFORTS:
            reasoning_effort = EFFORTS[str.__str__(reasoning_effort)]
        else:
            raise ValueError(f"DeepSeek-V4.1 reasoning_effort must be none, low, medium, high, xhigh, max or an "
                             f"integer 1-100, not {reasoning_effort!r}")
    effort = reasoning_effort if thinking else None
    msgs = []
    for m in messages:
        m = dict(m)         # its values are only read here; the origin view copies them (``request_values``)
        for key in ("content", "content_blocks"):
            if isinstance(m.get(key), list):
                m[key] = _blocks(m[key], images)
        if m.get("role") == "assistant" and m.get("content") is None:
            m["content"] = ""
        msgs.append(m)
    if tools or response_format is not None:
        if not msgs or msgs[0].get("role") != "system":
            msgs.insert(0, {"role": "system", "content": ""})
        if tools:
            msgs[0]["tools"] = [t if "function" in t else {"type": "function", "function": t} for t in tools]
        if response_format is not None:
            msgs[0]["response_format"] = response_format
    # an empty system message shows nothing: no bare <｜System｜> (DeepSeek's production toolkit drops it too)
    msgs = [m for m in msgs if m.get("role") != "system" or any(m.get(key) for key in _SYSTEM_SHOWS)]
    return msgs, thinking, effort


def render(messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None, thinking: bool = False,
           reasoning_effort: Any = None, response_format: Any = None) -> str:
    """The V4.1 prompt text for OpenAI-style messages. ``response_format``: what the prompt says about the reply's
    format, a JSON schema or ``{"type": "json_object"}`` (``engine.grammar.shown_format``)."""
    from tensorfold.server.prompt_origin import request_values
    from .literal_prompts_v41 import encode

    msgs, thinking, effort = _prepare(messages, tools, thinking, reasoning_effort, response_format=response_format)
    return "".join((encode(request_values(msgs), thinking_mode="thinking" if thinking else "chat",
                           reasoning_effort=effort),))


def _generation(text: Any, messages: list[dict[str, Any]], thinking: bool, add_generation_prompt: bool,
                suffix: Any) -> Any:
    """The encoder adds the reply prefix after a last user/later system turn itself; without a generation prompt it
    goes, and after a last assistant turn or a system prompt alone a generation prompt adds it."""

    prefix = ASSISTANT + ("<think>" if thinking else "</think>")
    last = messages[-1].get("role") if messages else "system"
    opened = last != "assistant" and not (last == "system" and len(messages) < 2)
    if add_generation_prompt and not opened:
        text += suffix(prefix)
    elif not add_generation_prompt and opened and text.endswith(prefix):
        text = text[:-len(prefix)]
    return text


def render_literals(messages: list[dict[str, Any]], protection: Any, *, tools: list[dict[str, Any]] | None = None,
                    thinking: bool = False, reasoning_effort: Any = None, add_generation_prompt: bool = True,
                    max_bytes: int | None = None, images: bool = False, response_format: Any = None) -> Any:
    """The V4.1 prompt as a ``RenderedPrompt``: encoder-written controls trusted, request strings data
    (``protection``: the tokenizer's ``PromptLiterals``; ``max_bytes`` bounds the request values it reads). With
    ``images`` each image part is one trusted ``<｜deepseek_image｜>`` (the vision frontend expands it).
    ``response_format`` as in ``render``."""
    from tensorfold.server.prompt_literals import RenderedPrompt
    from tensorfold.server.prompt_origin import trusted
    from .literal_prompts_v41 import encode

    msgs, thinking, effort = _prepare(messages, tools, thinking, reasoning_effort, images, response_format)
    values, _ = protection.protect(msgs, **({"max_bytes": max_bytes} if max_bytes is not None else {}))
    text = encode(values, thinking_mode="thinking" if thinking else "chat", reasoning_effort=effort)
    return RenderedPrompt(_generation(text, msgs, thinking, add_generation_prompt, trusted), protection.literals)


class DeepSeekV41Tokenizer(DeepSeekTokenizer):
    """The checkpoint's tokenizer with ``apply_chat_template`` rendered as the server renders it."""

    _literals = None        # this tokenizer's PromptLiterals, built once

    def _protection(self, renderer=None):
        import json
        from tensorfold.server.prompt_literals import PromptEncodingError, PromptLiterals, native_tokenizer
        from .literal_prompts_v41 import reserved_tokens

        if renderer is None and self._literals is not None:
            return self._literals
        backend = native_tokenizer(self._inner)
        if backend is None:
            raise PromptEncodingError("DeepSeek tokenizer does not expose ordinary literal encoding")
        source, reserved = [SOURCE], reserved_tokens(backend)
        if renderer is not None:
            return renderer.protection(backend, source, reserved)
        self._literals = PromptLiterals(json.loads(backend.to_str()), source, reserved)
        return self._literals

    def render_prompt_literals(self, messages, tools=None, add_generation_prompt=True,
                               enable_thinking=False, thinking_mode=None, reasoning_effort=None, renderer=None, **_):
        """Keep Python encoder authority while tracking semantic input origins."""
        thinking = thinking_mode == "thinking" if thinking_mode is not None else bool(enable_thinking)
        return render_literals(messages, self._protection(renderer), tools=tools, thinking=thinking,
                               reasoning_effort=reasoning_effort, add_generation_prompt=add_generation_prompt)

    def apply_chat_template(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
                            add_generation_prompt: bool = True, tokenize: bool = True, enable_thinking: bool = False,
                            thinking_mode: str | None = None, reasoning_effort: Any = None, **_: Any) -> Any:
        text = self.render_prompt_literals(messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                           enable_thinking=enable_thinking, thinking_mode=thinking_mode,
                                           reasoning_effort=reasoning_effort)
        return self._protection().encode(self._inner, text) if tokenize else "".join((text,))
