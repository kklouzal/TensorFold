"""CUDA HTTP status attribution: malformed or out-of-contract requests are 400, server-side failures are 500."""

import http.client
import json

import pytest

pytest.importorskip("jinja2")

from tensorfold.markup_lex import _valid_quoted_literal
from tests.test_cuda_server_disconnect import MESSAGES, PacedEngine, app_for, post, serving

WAIT = 10


def raw(port, route, text):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=WAIT)
    try:
        connection.request("POST", route, text, {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def test_json_nested_past_the_limit_is_a_400_on_generation_and_token_routes(tmp_path):
    deep = "[" * 20000 + "]" * 20000
    with serving(app_for(tmp_path, PacedEngine())) as port:
        for route in ("/v1/chat/completions", "/v1/completions", "/tokenize"):
            status, body = raw(port, route, '{"messages": ' + deep + "}")
            assert status == 400 and body["error"]["type"] == "invalid_request_error", route


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("value", [0, -1, "0", "twelve", 4.5, True, [4]])
def test_a_reply_limit_must_be_a_positive_integer(tmp_path, field, value):
    with serving(app_for(tmp_path, PacedEngine())) as port:
        status, text = post(port, {"messages": MESSAGES, field: value})
    assert status == 400 and f"{field} must be a positive integer" in text


def test_a_valid_reply_limit_is_used_and_max_tokens_comes_first(tmp_path):
    engine = PacedEngine()
    with serving(app_for(tmp_path, engine)) as port:
        status, text = post(port, {"messages": MESSAGES, "max_tokens": 3, "max_completion_tokens": 7})
        assert status == 200 and json.loads(text)["usage"]["completion_tokens"] == 3
        status, text = post(port, {"messages": MESSAGES, "max_tokens": None, "max_completion_tokens": 2})
        assert status == 200 and json.loads(text)["usage"]["completion_tokens"] == 2
        for value in ("4", 4.0):                    # read as the other integer fields (seed, top_k) are
            status, text = post(port, {"messages": MESSAGES, "max_tokens": value})
            assert status == 200 and json.loads(text)["usage"]["completion_tokens"] == 4


def test_an_internal_prepare_or_tokenize_failure_is_a_server_error(tmp_path, monkeypatch):
    app = app_for(tmp_path, PacedEngine())

    def broken(*args, **kwargs):
        raise RuntimeError("the prompt cache is corrupt")

    monkeypatch.setattr(app, "_prepare", broken)
    with serving(app) as port:
        for route in ("/v1/chat/completions", "/tokenize"):
            status, body = raw(port, route, json.dumps({"messages": MESSAGES, "max_tokens": 2}))
            assert status == 500 and body["error"]["type"] == "server_error", route


def test_model_output_nested_past_the_parsers_is_no_valid_literal():
    for depth in (100_000, 1_000_000):
        assert _valid_quoted_literal("[" * depth + "]" * depth) is False
    assert _valid_quoted_literal('["a", {"b": 1}]') is True
