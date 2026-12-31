"""Text chat messages shared by the HTTP and template paths."""

import json
from typing import Any, Callable

from providerone.server.errors import RequestError

MESSAGE_ROLES = ("system", "developer", "user", "assistant", "tool")

_MEDIA = ("image", "images", "image_url", "input_image", "audio", "input_audio", "video", "video_url")
_IMAGE_ROLES = ("user", "tool")    # a tool result may carry images (an agent's screenshots): templates render them


def audio_capable(app: Any) -> bool:
    """Audio input is admitted only by an actual loaded audio frontend."""
    return bool(getattr(getattr(app, "vision", None), "audio", False))


def validate_modalities(body: dict[str, Any]) -> None:
    if any(body.get(k) for k in _MEDIA) or body.get("modalities") not in (None, ["text"]):
        raise RequestError("this server accepts and produces text only; image, audio and video are unsupported")


_LATE_SYSTEM_PROBES = ("tf_probe_prior_user_82a1", "tf_probe_prior_assistant_73b2",
                       "tf_probe_late_system_64c3", "tf_probe_following_user_55d4")


def late_system_role(render: Callable[[list[dict[str, Any]]], str]) -> str:
    """Keep late system only when actual rendered conversation order survives.

    Hoisting all system text into an opening header preserves marker presence
    but changes the earlier prompt. Distinct surrounding turns detect that.
    Only an explicit Jinja template refusal establishes unsupported history;
    resource exhaustion and unexpected renderer defects propagate unchanged.
    """
    from jinja2 import TemplateError

    before_user, before_assistant, late, following = _LATE_SYSTEM_PROBES
    probe = [{"role": "system", "content": "An initial instruction."},
             {"role": "user", "content": before_user}, {"role": "assistant", "content": before_assistant},
             {"role": "system", "content": late}, {"role": "user", "content": following}]
    try:
        text = render(probe)
    except TemplateError:
        return "user"
    if not isinstance(text, str):
        raise TypeError("late-system probe requires rendered text")
    if any(text.count(marker) != 1 for marker in _LATE_SYSTEM_PROBES):
        return "user"
    positions = [text.index(marker) for marker in _LATE_SYSTEM_PROBES]
    return "system" if all(left < right for left, right in zip(positions, positions[1:])) else "user"


_VISUAL = ("image_url", "image", "video_url", "video")      # a video part reaches here only where videos are on


def normalize_messages(messages: list[dict[str, Any]], *, late_system: str = "system",
                       allow_images: bool = False, allow_audio: bool = False,
                       audio_placeholders: bool = False, preserve_text_parts: bool = False,
                       merge_leading: bool = True, part_separator: str = "") -> list[dict[str, Any]]:
    """Merge leading instructions as system text and retain later instructions as ``late_system`` so earlier conversation tokens stay unchanged.

    For a model whose format has several system turns, ``merge_leading=False`` keeps each leading instruction its own
    system message. ``part_separator`` joins the text parts of a message that becomes one string."""

    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty list")
    out, instructions = [], []
    for message in messages:
        if not isinstance(message, dict):
            raise RequestError("each message must be an object")
        role = message.get("role")
        if role not in MESSAGE_ROLES:
            raise RequestError("message role must be system, developer, user, assistant or tool")
        if any(message.get(k) for k in _MEDIA):
            raise RequestError("this server accepts text only; image, audio and video inputs are unsupported")
        content = message.get("content")
        audio_types = ("input_audio", "audio") if audio_placeholders else ("input_audio",)
        allowed_media = (*(_VISUAL if allow_images else ()), *(audio_types if allow_audio else ()))
        if isinstance(content, list) and any(
                isinstance(p, dict) and p.get("type") in allowed_media for p in content):
            if role not in _IMAGE_ROLES:
                raise RequestError("images and videos are supported only in user and tool messages")
            for part in content:
                if not isinstance(part, dict) or part.get("type") not in ("text", *allowed_media):
                    raise RequestError("message contains an unsupported media content part" if allow_audio
                                       else "image messages may contain text and image_url (or video_url) parts only")
                if part["type"] in ("input_audio", "audio") and role != "user":
                    raise RequestError("input_audio parts are supported only in user messages")
                if part["type"] == "text" and not isinstance(part.get("text"), str):
                    raise RequestError("a text content part must contain a text string")
            out.append({**message, "content": list(content)})
            continue
        if isinstance(content, list):
            text = []
            for part in content:
                if (not isinstance(part, dict) or part.get("type") != "text"
                        or any(part.get(k) for k in _MEDIA)):
                    raise RequestError("this server accepts text parts only; image, audio and video inputs are unsupported")
                if not isinstance(part.get("text"), str):
                    raise RequestError("a text content part must contain a text string")
                text.append(part["text"])
            if not preserve_text_parts or role not in _IMAGE_ROLES:
                content = part_separator.join(text)
        elif content is None:
            content = ""
        elif not isinstance(content, str):
            raise RequestError("message content must be text or an array of text parts")
        item = message if content is message.get("content") else {**message, "content": content}
        if role in ("system", "developer"):
            if merge_leading and not out:
                instructions.append(item)
                continue
            if role != late_system:
                item = {**item, "role": late_system}
        out.append(item)
    if instructions:
        out.insert(0, {**instructions[0], "role": "system",
                       "content": "\n\n".join(m["content"] for m in instructions)})
    return messages if out == messages else out


def _normalize_tool_call_arguments(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy tool arguments into mappings for templates; invalid ones go under ``_invalid_arguments``, not a crash."""

    if not messages:
        return messages
    out: list[dict[str, Any]] = []
    changed = False
    for message in messages:
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        if not calls:
            out.append(message)
            continue
        new_calls = []
        touched = False
        for call in calls:
            fn = call.get("function") if isinstance(call, dict) else None
            args = fn.get("arguments") if isinstance(fn, dict) else None
            if isinstance(fn, dict) and "arguments" in fn and not isinstance(args, dict):
                parsed = args
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                    except (ValueError, TypeError):
                        parsed = None
                if not isinstance(parsed, dict):
                    parsed = {"_invalid_arguments": args}
                call = {**call, "function": {**fn, "arguments": parsed}}
                touched = True
            new_calls.append(call)
        if touched:
            out.append({**message, "tool_calls": new_calls})
            changed = True
        else:
            out.append(message)
    return out if changed else messages
