"""The linear scan stops for the Gemma 4 templates render byte-identical text (no GPU, no weights).

``providerone.cuda.chat_template.compiled_source`` stops the two forward scans of Google's 4d7ae498 template and its
Harness derivatives at their first match. Differential oracle: the same sources compiled unchanged, over a generated
corpus of conversation shapes (system/developer, text parts, images, reasoning fields, inline thought markup, tool
calls with string/mapping/malformed/missing arguments, OpenAI tool runs of any length including trailing and orphan
results, Gemma-native tool_responses, consecutive model messages) with every template switch, through both the server
render (normalization, literal protection, origin tracking) and a plain Jinja render of unnormalized messages.
"""
from __future__ import annotations

import json
import random

import pytest

from tests.test_gemma4_chat_template import ROOT, gemma_template_model_dir  # noqa: F401 - pytest fixture

jinja2 = pytest.importorskip("jinja2")

TEMPLATES = ["gemma4-chat-template-google-4d7ae498.jinja", "gemma4-chat-template-harness-20261119.jinja",
             "gemma4-chat-template-harness-20261119-t4.jinja", "gemma4-chat-template-harness-20261208.jinja",
             "gemma4-chat-template-harness-20261208-t4.jinja"]
TOOLS = [{"type": "function", "function": {
    "name": name, "description": f"{name} tool.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "n": {"type": "integer"}},
                   "required": ["city"]}}} for name in ("get_weather", "get_time", "read_file")]
WORDS = ["alpha", "beta", " gamma ", "<|channel>thought\ninner<channel|>", "x\ny", "", "  ", "<turn|>", "été",
         "{", "<|\"|>", "<channel|>", "tail"]


def _text(rng):
    return "".join(rng.choice(WORDS) for _ in range(rng.randrange(0, 4)))


def _content(rng, role, images):
    shape = rng.randrange(6)
    if shape == 0:
        return None
    if shape == 1 and role != "system":
        parts = [{"type": "text", "text": _text(rng)} for _ in range(rng.randrange(1, 3))]
        if images and role in ("user", "tool") and rng.random() < 0.5:
            parts.insert(rng.randrange(len(parts) + 1), {"type": "image_url", "image_url": {"url": "x"}})
        return parts
    return _text(rng)


def _arguments(rng, raw):
    shape = rng.randrange(6 if raw else 5)
    if shape == 0:
        return json.dumps({"city": _text(rng), "n": rng.randrange(3)})
    if shape == 1:
        return "{not json"
    if shape == 2:
        return json.dumps({"nested": {"list": [1, None, True, "s"]}, "city": "Oslo"})
    if shape == 3:
        return "[1, 2]"
    if shape == 4:
        return "{}"
    return {"city": "Oslo", "flag": False}


def _assistant(rng, ids, raw):
    message = {"role": "assistant", "content": _content(rng, "assistant", False)}
    for key in ("reasoning_content", "reasoning"):
        if rng.random() < 0.3:
            message[key] = _text(rng) or None
    if rng.random() < 0.5:
        calls = []
        for _ in range(rng.randrange(1, 4)):
            call_id = f"c{next(ids)}"
            calls.append({"id": call_id, "type": "function", "function": {
                "name": rng.choice(TOOLS)["function"]["name"], "arguments": _arguments(rng, raw)}})
        message["tool_calls"] = calls
        if rng.random() < 0.15:
            message["tool_responses"] = [{"name": c["function"]["name"], "response": rng.choice(["ok", {"t": 1}, 3])}
                                         for c in calls]
    return message


def conversation(rng, *, length, images=False, raw=False):
    ids = iter(range(10 ** 6))
    messages = []
    for _ in range(rng.randrange(0, 3)):
        messages.append({"role": rng.choice(["system", "developer"]), "content": _content(rng, "system", False)})
    last_calls = []
    while len(messages) < length:
        kind = rng.random()
        if kind < 0.25:
            messages.append({"role": "user", "content": _content(rng, "user", images)})
        elif kind < 0.6:
            message = _assistant(rng, ids, raw)
            messages.append(message)
            last_calls = message.get("tool_calls") or []
        elif kind < 0.95:
            for _ in range(rng.randrange(1, 5)):   # a run of results: by id, unknown id, missing id, orphan
                call = rng.choice(last_calls) if last_calls and rng.random() < 0.8 else None
                result = {"role": "tool", "content": _content(rng, "tool", images)}
                if call is not None:
                    result["tool_call_id"] = call["id"]
                elif rng.random() < 0.5:
                    result["tool_call_id"] = "missing"
                if rng.random() < 0.2:
                    result["name"] = "named"
                messages.append(result)
        elif messages:
            messages.append({"role": rng.choice(["system", "developer"]), "content": _text(rng)})
    if messages and all(m["role"] in ("system", "developer") for m in messages):
        messages.append({"role": "user", "content": "hi"})
    return messages


def _outcome(render):
    try:
        text = render()
    except Exception as exc:  # the same failure, same text, must come from both renders
        return type(exc).__name__, str(exc)
    origin = getattr(text, "origin", None)   # server renders: which characters are request data, and the media view
    return "ok", str.__str__(text), getattr(origin, "_mask", None), getattr(text, "encoded_text", None)


@pytest.fixture(scope="module")
def pairs(tmp_path_factory):
    from providerone.cuda import chat_template as module

    model_dir = tmp_path_factory.mktemp("model")
    (model_dir / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<bos>", "eos_token": "<eos>"}))
    (model_dir / "chat_template.jinja").write_text("CHECKPOINT TEMPLATE {{ messages }}")
    out = {}
    for name in TEMPLATES:
        path = ROOT / "deploy" / "gb10" / name
        linear = module.prepare_chat_template(model_dir, template_file=path)
        original = module.compiled_source
        module.compiled_source = lambda source: source.source
        try:
            quadratic = module.prepare_chat_template(model_dir, template_file=path)
        finally:
            module.compiled_source = original
        out[name] = linear, quadratic
    return out


@pytest.mark.parametrize("name", TEMPLATES)
def test_every_deployed_gemma_template_takes_the_linear_scans(name):
    from providerone.chat_metadata import TemplateSource
    from providerone.cuda.chat_template import LINEAR_SCAN_SOURCES, compiled_source

    source = TemplateSource("override", (ROOT / "deploy" / "gb10" / name).read_text(), "file")
    assert source.sha256 in LINEAR_SCAN_SOURCES
    assert compiled_source(source).count("{%- break -%}") == 2
    other = TemplateSource("override", source.source + " ", "file")
    assert compiled_source(other) == other.source


@pytest.mark.parametrize("name", TEMPLATES)
def test_server_render_is_byte_identical_over_generated_conversations(pairs, name):
    linear, quadratic = pairs[name]
    rng = random.Random(name)
    failures = 0
    for case in range(400):
        messages = conversation(rng, length=rng.choice([1, 2, 3, 5, 8, 13, 30]), images=case % 3 == 0)
        options = {"tools": TOOLS if rng.random() < 0.7 else None, "enable_thinking": rng.random() < 0.5,
                   "add_generation_prompt": rng.random() < 0.8, "allow_images": case % 3 == 0}
        if rng.random() < 0.3:
            options["extra"] = {"preserve_thinking": rng.random() < 0.5}
        got = _outcome(lambda: linear.render(messages, **options))
        want = _outcome(lambda: quadratic.render(messages, **options))
        assert got == want, (case, messages, options)
        failures += got[0] != "ok"
    assert failures < 200      # the corpus must mostly render, not only fail alike


@pytest.mark.parametrize("name", TEMPLATES)
def test_plain_jinja_render_is_byte_identical_over_unnormalized_messages(name):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    from providerone.chat_metadata import TemplateSource
    from providerone.cuda.chat_template import compiled_source

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda value, **kwargs: json.dumps(value)

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    env.globals["raise_exception"] = raise_exception
    source = TemplateSource("override", (ROOT / "deploy" / "gb10" / name).read_text(), "file")
    linear, quadratic = env.from_string(compiled_source(source)), env.from_string(source.source)
    rng = random.Random("plain" + name)
    for case in range(400):
        messages = conversation(rng, length=rng.choice([1, 4, 9, 20, 60]), images=True, raw=True)
        for message in messages:
            for call in message.get("tool_calls") or ():
                if isinstance(call["function"]["arguments"], str) and rng.random() < 0.7:
                    try:
                        call["function"]["arguments"] = json.loads(call["function"]["arguments"])
                    except ValueError:
                        pass
        kwargs = {"messages": messages, "tools": TOOLS if case % 2 else None, "bos_token": "<bos>",
                  "add_generation_prompt": bool(case % 3), "enable_thinking": bool(case % 5 > 1),
                  "preserve_thinking": bool(case % 7 > 3)}
        assert _outcome(lambda: linear.render(**kwargs)) == _outcome(lambda: quadratic.render(**kwargs)), case


@pytest.mark.parametrize("name", TEMPLATES)
def test_long_agent_sessions_render_identically(pairs, name):
    linear, quadratic = pairs[name]
    rng = random.Random("long" + name)
    for length in (100, 200, 400):
        messages = conversation(rng, length=length)
        for thinking in (False, True):
            options = {"tools": TOOLS, "enable_thinking": thinking}
            assert _outcome(lambda: linear.render(messages, **options)) == \
                _outcome(lambda: quadratic.render(messages, **options))
