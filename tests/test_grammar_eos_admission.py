"""Incompatible EOS suppression is refused before constrained generation or SSE headers on CUDA."""

import json

import pytest

from tensorfold.engine import grammar
from tensorfold.server.errors import RequestError
from tests.test_cuda_admission import http_server, post
from tests.test_strict_tools import ScriptEngine, _app, tool
from tests.test_strict_tools import grammars as grammars


CONTROLS = [
    {"response_format": {"type": "json_object"}},
    {"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}, "strict": True}}},
    {"guided_json": {"type": "object"}},
    {"guided_regex": "a+"},
    {"guided_choice": ["a", "b"]},
    {"guided_grammar": 'root ::= "a"'},
    {"structured_outputs": {"json_object": True}},
    {"tools": [tool("strict")]},
]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("control", CONTROLS)
def test_cuda_prepare_and_http_reject_eos_suppression_before_engine(tmp_path, grammars, stream, control):
    engine = ScriptEngine("a")
    app = _app(tmp_path, engine, grammars)
    body = {"messages": [{"role": "user", "content": "Hi"}], "ignore_eos": True, "stream": stream, **control}
    with pytest.raises(RequestError, match="ignore_eos true cannot be combined"):
        app.prepare(body, True)
    with http_server(app) as port:
        status, text = post(port, body, True)
    assert status == 400
    assert "ignore_eos true cannot be combined" in json.loads(text)["error"]["message"]
    assert not text.startswith("data:") and not engine.calls


@pytest.mark.parametrize("control", [
    {}, {"response_format": {"type": "text"}}, {"tools": [tool("ordinary", strict=False)]},
    {"tools": [tool("inactive")], "tool_choice": "none"},
])
def test_ordinary_eos_suppression_survives_preparation_and_http(tmp_path, grammars, control):
    engine = ScriptEngine("Hello")
    app = _app(tmp_path, engine, grammars)
    body = {"messages": [{"role": "user", "content": "Hi"}], "ignore_eos": True, **control}
    prepared = app.prepare(body, True)
    assert prepared.ignore_eos is True and prepared.grammar is None and prepared.calls is None
    with http_server(app) as port:
        assert post(port, body, True)[0] == 200
    assert len(engine.calls) == 1 and engine.calls[0]["constraint"] is None


def test_direct_request_constraints_reject_eos_suppression_before_compiler_access():
    with pytest.raises(RequestError, match="ignore_eos true cannot be combined with tools"):
        grammar.request_constraint(object(), {"ignore_eos": True}, None, grammar.Spec("tools", "{}", "tools"))
    assert grammar.request_constraint(object(), {"ignore_eos": True}, None) is None
