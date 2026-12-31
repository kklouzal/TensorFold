"""Jinja chat templates in the CUDA server's tokenize -> chat prompt reuse and compact prompts (no GPU, no weights).

``ChatTemplate.render_state`` reports a pure render (no clock, no Jinja randomness), so a chat that follows its own
``/v1/tokenize`` reuses those ids; every reused prompt must equal a fresh render's. An engine taking ``prompt_ids``
(Gemma 4 SM70) gets chat prompts as one tuple plus the same ids compact.
"""
from __future__ import annotations

import json
from array import array

import pytest

pytest.importorskip("tokenizers")
pytest.importorskip("jinja2")

from cuda_http_fixtures import model_directory

from providerone.cuda.prompt_reuse import PromptReuse
from providerone.cuda.server import App

GOOGLE = "deploy/gb10/gemma4-chat-template-google-4d7ae498.jinja"
TOOLS = [{"type": "function", "function": {"name": "w0", "description": "w1", "parameters": {
    "type": "object", "properties": {"w2": {"type": "string"}, "w3": {"type": "integer"}}, "required": ["w2"]}}}]


class Engine:
    eos = (0,)

    def __init__(self):
        self.calls = []

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True):
        self.calls.append(prompt)
        on_tokens([1])
        return {}


class CompactEngine(Engine):
    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True, prompt_ids=None):
        self.calls.append((prompt, prompt_ids))
        on_tokens([1])
        return {}


@pytest.fixture
def model_dir(tmp_path):
    return model_directory(tmp_path)


def _apps(model_dir, engine=Engine, **options):
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    template = options.pop("template", None)
    if template is not None:
        options["chat_template_file"] = root / template
    app, fresh = App(engine(), model_dir, "test", **options), App(Engine(), model_dir, "test", **options)
    fresh._prompt_reuse = PromptReuse(0)                     # keeps nothing: every prepare renders
    return app, fresh


@pytest.mark.parametrize("template", [None, GOOGLE])
def test_a_chat_reuses_its_tokenize_prompt_only_for_the_identical_render(model_dir, template):
    app, fresh = _apps(model_dir, template=template)
    assert app.template.render_state() is not None
    body = {"messages": [{"role": "system", "content": "w4 w5"}, {"role": "user", "content": "w6"}],
            "tools": TOOLS, "max_tokens": 8}
    counted = app.tokenize({"messages": body["messages"], "tools": TOOLS})["tokens"]
    prepared = app.prepare(body, True)
    want = fresh.prepare(body, True)
    assert app._prompt_reuse.stats() == {"hits": 1, "misses": 1, "entries": 1, "continued": 0, "starts": 0,
                                         "start_tokens": 0}         # a Jinja render is never continued
    assert list(prepared.prompt) == list(counted) == list(want.prompt)
    assert prepared.thought_open == want.thought_open
    reordered = {**body, "tools": [{"type": "function", "function": {**TOOLS[0]["function"], "parameters": {
        "type": "object", "properties": {"w3": {"type": "integer"}, "w2": {"type": "string"}}, "required": ["w2"]}}}]}
    variants = [{**body, "messages": [*body["messages"], {"role": "assistant", "content": "w7"},
                                      {"role": "user", "content": "w8"}]},
                {**body, "tool_choice": "none"}, reordered,
                {**body, "chat_template_kwargs": {"enable_thinking": True}},
                {**body, "chat_template_kwargs": {"suffix": "w9"}}]
    for variant in variants:
        hits = app._prompt_reuse.hits
        assert list(app.prepare(variant, True).prompt) == list(fresh.prepare(variant, True).prompt)
        assert app._prompt_reuse.hits == hits                # each renders afresh
    no_prompt = {"messages": body["messages"], "add_generation_prompt": False}
    assert app.tokenize(no_prompt)["tokens"] == fresh.tokenize(no_prompt)["tokens"]


@pytest.mark.parametrize("use", ["{{ strftime_now('%Y') }}", "{{ lipsum(1) }}", "{{ messages | random }}",
                                 "{% filter random %}ab{% endfilter %}", "{% set f = strftime_now %}{{ f('%d') }}"])
def test_a_template_reading_the_clock_or_randomness_is_never_reused(model_dir, use):
    config = json.loads((model_dir / "tokenizer_config.json").read_text())
    config["chat_template"] = "{% for m in messages %}{{ m.content }} {% endfor %}" + use
    (model_dir / "tokenizer_config.json").write_text(json.dumps(config))
    app, _ = _apps(model_dir)
    assert app.template.render_state() is None
    body = {"messages": [{"role": "user", "content": "w1"}], "max_tokens": 8}
    app.tokenize(body)
    app.prepare(body, True)
    assert app._prompt_reuse.stats()["hits"] == 0 and app._prompt_reuse.stats()["entries"] == 0


@pytest.mark.parametrize("template", [None, GOOGLE])
def test_an_engine_taking_prompt_ids_gets_the_same_ids_compact(model_dir, template):
    app, fresh = _apps(model_dir, CompactEngine, template=template)
    assert app.compact_prompts and not fresh.compact_prompts
    body = {"messages": [{"role": "system", "content": "w4"}, {"role": "user", "content": "w6 <|turn> w7"}],
            "tools": TOOLS, "max_tokens": 8}
    want = fresh.prepare(body, True).prompt
    prepared = app.prepare(body, True)
    assert type(prepared.prompt) is tuple and list(prepared.prompt) == want
    assert type(prepared.prompt_ids) is array and prepared.prompt_ids.tolist() == want
    app.run(body, True, lambda d: True, prepared=prepared)
    ((prompt, ids),) = app.engine.calls
    assert prompt is prepared.prompt and ids is prepared.prompt_ids
