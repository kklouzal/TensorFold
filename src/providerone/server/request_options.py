"""Numeric request validation and model defaults shared by the HTTP layer and chat app."""

from __future__ import annotations

import math
import re
from typing import Any

from providerone.server.errors import RequestError
from providerone.server.stopping import stop_options


_INTEGER_FIELDS = {"seed", "top_k", "thinking_budget", "max_tokens", "max_completion_tokens"}
# OpenAI presence/frequency and vLLM repetition penalties (providerone.engine.penalties), each with its off value;
# vLLM SamplingParams' ranges
PENALTY_FIELDS = {"presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0}


def parse_logit_bias(value: Any, vocab_size: int | None = None) -> tuple[tuple[int, float], ...]:
    """Canonical global token IDs and finite additive biases; null/empty/zero are off.

    A supplied vocabulary is the actual output matrix domain, not the number
    of merely added tokenizer pieces. Unsupported backends can syntax-check
    without that geometry, then explicitly refuse active bias.
    """
    if value is None:
        return ()
    if not isinstance(value, dict):
        raise RequestError("logit_bias must be an object mapping canonical token IDs to finite numbers")
    if vocab_size is not None and len(value) > vocab_size:
        raise RequestError("logit_bias has more token IDs than the output vocabulary")
    result = []
    for key, bias in value.items():
        if not isinstance(key, str) or re.fullmatch(r"0|[1-9][0-9]*", key) is None:
            raise RequestError("logit_bias keys must be canonical nonnegative decimal token IDs")
        try:
            token = int(key)
        except ValueError:
            raise RequestError("logit_bias token ID is too large") from None
        if vocab_size is not None and not 0 <= token < vocab_size:
            raise RequestError(f"logit_bias token ID {key} is outside the output vocabulary [0, {vocab_size})")
        if (isinstance(bias, bool) or not isinstance(bias, (int, float))
                or not -100 <= bias <= 100 or not math.isfinite(bias)):
            raise RequestError("logit_bias values must be finite numbers between -100 and 100")
        if bias != 0:
            result.append((token, float(bias)))
    return tuple(sorted(result))


def drop_penalties(sampling: dict[str, Any]) -> dict[str, Any]:
    """Remove the penalty defaults from ``sampling`` (for a backend that cannot apply them); return the active ones."""

    dropped = {k: sampling.pop(k) for k in PENALTY_FIELDS if k in sampling}
    return {k: v for k, v in dropped.items() if v != PENALTY_FIELDS[k]}


def parse_numbers(fields: dict[str, Any]) -> dict[str, Any]:
    stop_options(fields)
    parsed = dict(fields)
    for name in (*sorted(_INTEGER_FIELDS), "temperature", "top_p", "min_p", *PENALTY_FIELDS):
        value = fields.get(name)
        if value is None:
            continue
        integer = name in _INTEGER_FIELDS
        try:
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise ValueError
            number = int(value) if integer else float(value)
            if integer and isinstance(value, float) and value != number:
                raise ValueError
            if not integer and not math.isfinite(number):
                raise ValueError
        except (ValueError, TypeError, OverflowError) as exc:
            kind = "an integer" if integer else "a finite number"
            raise RequestError(f"{name} must be {kind} or null") from exc
        if name in ("top_p", "min_p") and not 0.0 <= number <= 1.0:
            raise RequestError(f"{name} must be between 0 and 1, or null")
        if name in ("presence_penalty", "frequency_penalty") and not -2.0 <= number <= 2.0:
            raise RequestError(f"{name} must be between -2 and 2, or null")
        if name == "repetition_penalty" and number <= 0.0:
            raise RequestError("repetition_penalty must be greater than 0, or null")
        parsed[name] = max(0, number) if name == "top_k" else number
    return parsed


def thinking_budget(explicit: int | None, default: int = 0) -> int:
    """Absent/null inherit launch; explicit zero is unlimited, never 'unset'."""
    value = default if explicit is None else explicit
    if type(value) is not int:
        raise RequestError("thinking_budget must be an integer or null")
    return value


def thinking_loop_guard(explicit: Any, default: bool = False) -> bool:
    """A request's ``thinking_loop_guard``: absent/null inherit the launch flag (--thinking-loop-guard); a boolean
    overrides it for this reply."""
    if explicit is None:
        return bool(default)
    if type(explicit) is not bool:
        raise RequestError("thinking_loop_guard must be a boolean or null")
    return explicit


EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


_EFFORT_ORDER = ("max", "xhigh", "high", "medium", "low", "minimal")   # highest first


def nearest_named_effort(effort: str, levels: frozenset[str]) -> str:
    """The nearest named level, ties going higher; effort itself when none is named or it is off the ladder."""
    # max sits above xhigh. A template that names it keeps max; any other template hears the nearest name

    if not levels or effort not in _EFFORT_ORDER:
        return effort
    want = _EFFORT_ORDER.index(effort)
    return min(levels, key=lambda name: (abs(_EFFORT_ORDER.index(name) - want), _EFFORT_ORDER.index(name)))


def effort_levels(template: str | None) -> frozenset[str]:
    """The efforts a chat template names: Qwen3.8's low, medium and xhigh; GLM-5.3's low, high and max."""

    return frozenset(re.findall(r"""['"](minimal|low|medium|high|xhigh|max)['"]""", template or ""))


def coerce_effort(effort: str | None, levels: frozenset[str] = frozenset()) -> str | None:
    """The nearest level the template names, ties going higher. None stays None, and xhigh stays xhigh."""

    if effort is None:
        return None
    if not levels:
        if effort in ("high", "max"):
            return "xhigh"
        if effort == "minimal":
            return "low"
        return effort
    if effort in levels or effort in ("xhigh", "none"):
        return effort
    return nearest_named_effort(effort, levels)


def effort_aliases(levels: frozenset[str]) -> dict[str, str]:
    """Each canonical effort the template does not name that a request may still send, with the named level it renders
    (``coerce_effort``): advertised as ``capabilities.reasoning_effort_aliases`` beside ``reasoning_efforts``, so a
    client offers only named levels yet keeps accepting the others' spellings. Efforts that render unnamed (xhigh on a
    template without it, any effort on one that names none) have no alias."""

    return {effort: heard for effort in _EFFORT_ORDER
            if effort not in levels and (heard := coerce_effort(effort, levels)) in levels}


def heard_effort(explicit: str | None, default: str | None, levels: frozenset[str]) -> str | None:
    """A request's effort when it set one, otherwise the server default, both in the template's names."""

    return coerce_effort(default if explicit is None else explicit, levels)


def thinking_switch(value: Any) -> bool | None:
    """``chat_template_kwargs.thinking`` as a switch: a bool, or DeepSeek's ``{"type": "enabled" | "disabled"}``;
    None (the server's default) for anything else, which clients may send for their own templates."""

    if isinstance(value, bool):
        return value
    if isinstance(value, dict) and value.get("type") in ("enabled", "disabled"):
        return value["type"] == "enabled"
    return None


def thinking_fields(body: dict[str, Any], levels: frozenset[str] = frozenset(), *,
                    numeric: bool = False) -> dict[str, Any]:
    """A request's ``reasoning_effort`` and ``enable_thinking`` where it sets them; unset is the server's default.

    ``chat_template_kwargs.thinking`` (the switch DeepSeek-V4 clients such as pi send) is heard as ``enable_thinking``
    when that is absent. ``numeric``: the renderer also takes an integer effort 1-100 (DeepSeek-V4.1's budget)."""

    kwargs = body.get("chat_template_kwargs") or {}
    switch = thinking_switch(kwargs.get("thinking")) if isinstance(kwargs, dict) else None
    if switch is not None and "enable_thinking" not in kwargs:
        kwargs = {**kwargs, "enable_thinking": switch}
    fields: dict[str, Any] = {}
    effort = body.get("reasoning_effort")
    if effort is None and isinstance(kwargs, dict):
        effort = kwargs.get("reasoning_effort")           # where vLLM's clients put it
    if effort is not None:
        names = "none, minimal, low, medium, high, xhigh" + (", max or an integer 1-100" if numeric else " or max")
        if numeric and type(effort) is int and 1 <= effort <= 100:
            fields["reasoning_effort"] = effort
        elif not isinstance(effort, str) or effort not in EFFORTS:
            raise RequestError(f"reasoning_effort must be {names}")
        else:
            fields["reasoning_effort"] = coerce_effort(effort, levels)
        fields["enable_thinking"] = effort != "none"
    if isinstance(kwargs, dict) and "enable_thinking" in kwargs:          # an explicit switch wins
        fields["enable_thinking"] = bool(kwargs["enable_thinking"])
        if fields["enable_thinking"] and fields.get("reasoning_effort") == "none":
            fields.pop("reasoning_effort")
    return fields


def fixed_thinking(template: str) -> bool | None:
    """A sole unconditional constant assignment overrides the caller's switch.

    Conditional/default assignments remain controlled by the existing template
    behavior. Inspect the captured Jinja AST, never comments or substring names.
    """
    from jinja2 import Environment, nodes

    parsed = Environment(extensions=["jinja2.ext.loopcontrols"]).parse(template)
    assignments = [node for node in parsed.find_all(nodes.Assign)
                   if isinstance(node.target, nodes.Name) and node.target.name == "enable_thinking"]
    if len(assignments) == 1 and assignments[0] in parsed.body:
        value = assignments[0].node
        if isinstance(value, nodes.Const) and type(value.value) is bool:
            return value.value
    return None
