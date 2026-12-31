"""The Harness Gemma 4 templates with T5 (no GPU, no weights): ``deploy/gb10/gemma4-chat-template-harness-20261208.jinja``
(T1-T3, T5) and ``-20261208-t4.jinja`` (T1-T5, the V100 lane's).

T5: returned reasoning renders as the model generated it, ``<|channel>thought\\n`` + reasoning + ``<channel|>`` (the
-20261119 files, like Google's, add a newline before the close). Every other render equals the -20261119 file it is
derived from: oracle = that file's render of the same messages with each rendered reasoning marked, the newline after
the mark removed. Hugging Face's ``render_jinja_template`` is the independent oracle for the server render. Reply-end
resumes with returned reasoning: ``tests/test_gemma4_sm70_resume_points.py`` (checkpoint tokenizer).
"""
from __future__ import annotations

import copy
import hashlib
import json
import random

import pytest

from tests.test_gemma4_chat_template import (
    CONVERSATIONS,
    ROOT,
    _render_hugging_face,
    gemma_template_model_dir,  # noqa: F401 - pytest fixture
)
from tests.test_gemma4_chat_template_harness import EXTRA
from tests.test_gemma4_chat_template_linear import TOOLS, conversation

jinja2 = pytest.importorskip("jinja2")

PAIRS = {   # T5 file -> (its SHA256, the -20261119 file it is derived from)
    "gemma4-chat-template-harness-20261208.jinja": (
        "1529267f0a1550ec6a3cf2bd2c75090aadc4a1284e0d16fb4388b159cf9c51e2", "gemma4-chat-template-harness-20261119.jinja"),
    "gemma4-chat-template-harness-20261208-t4.jinja": (
        "f37497217f9da60be89d28fed7d71000203c59bea770a27bcdcd08eb8082c48e",
        "gemma4-chat-template-harness-20261119-t4.jinja"),
}
CASES = {**CONVERSATIONS, **EXTRA}
MARK = "\x07"                       # never in the generated corpus


def _path(name):
    return ROOT / "deploy" / "gb10" / name


def _env():
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda value, **kwargs: json.dumps(value)

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    env.globals["raise_exception"] = raise_exception
    return env


def _marked(messages):
    """The messages with every truthy reasoning field marked at its end (the -20261119 oracle input)."""
    out = copy.deepcopy(messages)
    for message in out:
        for key in ("reasoning", "reasoning_content"):
            if isinstance(message.get(key), str) and message[key]:
                message[key] += MARK
    return out


def _outcome(render, *args, **kwargs):
    try:
        return "ok", str.__str__(render(*args, **kwargs))
    except Exception as exc:  # noqa: BLE001 - the same failure must come from both renders
        return type(exc).__name__, str(exc)


@pytest.mark.parametrize("name", sorted(PAIRS))
def test_pinned_bytes_selection_and_linear_scans(model_dir, name):
    from providerone.chat_metadata import TemplateSource
    from providerone.cuda.chat_template import LINEAR_SCAN_SOURCES, prepare_chat_template

    sha = PAIRS[name][0]
    assert hashlib.sha256(_path(name).read_bytes()).hexdigest() == sha
    ours = prepare_chat_template(model_dir, template_file=_path(name))
    expected = {"name": "override", "source": str(_path(name)), "sha256": sha}
    assert ours.provenance(tools=False) == ours.provenance(tools=True) == expected
    assert TemplateSource("override", _path(name).read_text(), "file").sha256 in LINEAR_SCAN_SOURCES


@pytest.mark.parametrize("name", sorted(PAIRS))
def test_plain_render_equals_the_source_file_but_for_the_newline_before_a_returned_reasoning_close(name):
    """Every generated conversation shape and template switch (the linear-scan corpus, unnormalized messages):
    T5's text equals its -20261119 source's for the same messages, except that a rendered reasoning ends at the
    close; with no reasoning field the two texts are identical."""
    env = _env()
    ours, source = env.from_string(_path(name).read_text()), env.from_string(_path(PAIRS[name][1]).read_text())
    rng = random.Random("t5" + name)
    rendered = differing = 0
    for case in range(600):
        messages = conversation(rng, length=rng.choice([1, 3, 6, 12, 30]), images=True, raw=True)
        for message in messages:
            for call in message.get("tool_calls") or ():
                if isinstance(call["function"]["arguments"], str):
                    try:
                        call["function"]["arguments"] = json.loads(call["function"]["arguments"])
                    except ValueError:
                        pass
        kwargs = {"tools": TOOLS if case % 2 else None, "bos_token": "<bos>", "add_generation_prompt": bool(case % 3),
                  "enable_thinking": bool(case % 5 > 1), "preserve_thinking": bool(case % 7 > 3)}
        got = _outcome(ours.render, messages=messages, **kwargs)
        want = _outcome(source.render, messages=_marked(messages), **kwargs)
        if want[0] == "ok":
            want = ("ok", want[1].replace(MARK + "\n<channel|>", "<channel|>"))
            assert MARK not in want[1], case           # every rendered reasoning is followed by its close
            rendered += 1
        assert got == want, (case, messages, kwargs)
        plain = [{k: v for k, v in m.items() if k not in ("reasoning", "reasoning_content")} for m in messages]
        same = _outcome(ours.render, messages=plain, **kwargs)
        assert same == _outcome(source.render, messages=plain, **kwargs), (case, plain, kwargs)
        differing += got != _outcome(source.render, messages=messages, **kwargs)
    assert rendered >= 300 and differing > 20      # half the corpus renders, and renders returned reasoning


@pytest.mark.parametrize("name", sorted(PAIRS))
def test_server_render_without_reasoning_is_unchanged(model_dir, name):
    from providerone.cuda.chat_template import prepare_chat_template

    ours = prepare_chat_template(model_dir, template_file=_path(name))
    source = prepare_chat_template(model_dir, template_file=_path(PAIRS[name][1]))
    rng = random.Random("t5-server" + name)
    for case in range(300):
        messages = conversation(rng, length=rng.choice([1, 2, 5, 9, 20]), images=case % 3 == 0)
        for message in messages:
            message.pop("reasoning", None)
            message.pop("reasoning_content", None)
        options = {"tools": TOOLS if rng.random() < 0.7 else None, "enable_thinking": rng.random() < 0.5,
                   "add_generation_prompt": rng.random() < 0.8, "allow_images": case % 3 == 0}
        got = _outcome(ours.render, messages, **options)
        assert got == _outcome(source.render, messages, **options), (case, messages, options)


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("name", sorted(PAIRS))
def test_server_render_equals_hugging_face_render(model_dir, name, case, thinking):
    from providerone.cuda.chat_template import prepare_chat_template

    utils = pytest.importorskip("transformers.utils.chat_template_utils")
    ours = prepare_chat_template(model_dir, template_file=_path(name))
    messages, tools = CASES[case]
    rendered = _render_hugging_face(utils, _path(name), messages, tools, thinking)
    assert ours.render(messages, tools=tools, enable_thinking=thinking) == rendered


@pytest.mark.parametrize("name", sorted(PAIRS))
def test_a_returned_tool_step_reasoning_renders_as_generated(model_dir, name):
    from providerone.cuda.chat_template import prepare_chat_template
    from providerone.families.gemma4.sm70.prefix import renders_reasoning_verbatim

    ours = prepare_chat_template(model_dir, template_file=_path(name))
    source = prepare_chat_template(model_dir, template_file=_path(PAIRS[name][1]))
    assert renders_reasoning_verbatim(ours) and not renders_reasoning_verbatim(source)
    call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}
    for reasoning in ("Check Oslo.", "Check Oslo.\n", "\n  two\n\nlines  "):
        messages = [{"role": "user", "content": "Weather in Oslo?"},
                    {"role": "assistant", "content": "", "reasoning_content": reasoning, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "c1", "content": "2 C"}]
        text = ours.render(messages, tools=TOOLS, enable_thinking=True)
        assert "<|channel>thought\n" + reasoning + "<channel|><|tool_call>call:get_weather{" in text
