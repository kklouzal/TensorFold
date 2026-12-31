"""CUDA tokenization, prompts supplied as token IDs, and error fields on context refusals."""

from __future__ import annotations

import http.client
import json
import threading

import pytest

pytest.importorskip("jinja2")

from providerone.cuda import server
from providerone.cuda.chat_template import ChatTemplate
from providerone.server.errors import CONTEXT_LIMIT, ContextLengthError, RequestError
from tests.test_cuda_admission import http_server
from tests.test_cuda_tool_choice import EOS, THINK, Tokens

TEMPLATE = ("{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}"
            "{% if add_generation_prompt %}assistant:{% if enable_thinking %}<think>{% endif %}{% endif %}")
HI = [{"role": "user", "content": "Hi"}]


class Engine:
    eos = (EOS,)

    def __init__(self):
        self.prompts = []

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True):
        self.prompts.append(list(prompt))
        on_tokens([ord("o"), ord("k")])
        return {"rounds": 1}


class VocabTokens(Tokens):
    """The fake tokenizer with a vocabulary size and token strings, as ``tokenizers.Tokenizer`` has them."""

    def get_vocab_size(self, with_added_tokens=True):
        return 1100

    def id_to_token(self, i):
        return "<think>" if i == THINK else chr(i)


def cuda_app(tmp_path, window=0):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": TEMPLATE}))
    app = server.App.__new__(server.App)
    app.engine, app.served, app.tok = Engine(), "fake-cuda", VocabTokens()
    app.template = ChatTemplate(tmp_path)
    app._prompt_reuse = server.PromptReuse()     # as App.__init__
    app.default_thinking, app.reasoning_effort, app.thinking_budget = True, None, 0
    app.vision = None
    app.sampling, app.max_tokens = {"temperature": 0.0}, 8
    app.native_context_window, app.context_window = 64, window
    app.lock = threading.Lock()
    return app


def call(port, route, body):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request("POST", route, json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.loads(response.read().decode() or "null")
    finally:
        connection.close()


def ids(text):
    return Tokens().encode(text).ids


# -- CUDA -----------------------------------------------------------------------------------------


def test_cuda_tokenize_gives_the_chat_route_s_prompt(tmp_path):
    app = cuda_app(tmp_path, window=32)
    with http_server(app) as port:
        status, reply = call(port, "/tokenize", {"messages": HI})
        assert status == 200
        assert reply["count"] == 19 and reply["max_model_len"] == 32
        assert reply["tokens"] == ids("user:Hi;assistant:") + [THINK]
        assert reply["tokens"] == app.prepare({"messages": HI}, True).prompt
        status, off = call(port, "/v1/tokenize", {"messages": HI, "chat_template_kwargs": {"enable_thinking": False},
                                                   "add_generation_prompt": False, "return_token_strs": True})
        assert status == 200 and off["tokens"] == ids("user:Hi;") and off["token_strs"] == list("user:Hi;")
        status, text = call(port, "/v1/tokenize/", {"prompt": "a<think>b"})
        assert status == 200 and text["tokens"] == [ord("a"), THINK, ord("b")] and text["count"] == 3
        status, back = call(port, "/detokenize", {"tokens": text["tokens"]})
        assert status == 200 and back == {"prompt": "a<think>b"}           # special tokens included
        assert call(port, "/v1/detokenize", {"tokens": [[104, 105]]}) == (200, {"prompt": "hi"})
    assert not app.engine.prompts                                           # nothing ran


@pytest.mark.parametrize("route, body, words", [
    ("/tokenize", {"prompt": 3}, "prompt must be a string"),
    ("/tokenize", {"prompt": "x", "add_special_tokens": "yes"}, "add_special_tokens must be a boolean"),
    ("/tokenize", {"messages": HI, "add_generation_prompt": 1}, "add_generation_prompt must be a boolean"),
    ("/tokenize", {"messages": "Hi"}, "messages must be a list"),
    ("/tokenize", [1, 2], "must be a JSON object"),
    ("/detokenize", {"tokens": "abc"}, "tokens must be a list of integer token ids"),
    ("/detokenize", {"tokens": [1, True]}, "tokens must be a list of integer token ids"),
    ("/detokenize", {"tokens": [5, 1100]}, "range 0 to 1099"),
    ("/detokenize", {"tokens": [-1]}, "range 0 to 1099"),
])
def test_cuda_tokenizer_routes_refuse_malformed_bodies(tmp_path, route, body, words):
    with http_server(cuda_app(tmp_path)) as port:
        status, reply = call(port, route, body)
    assert status == 400 and words in reply["error"]["message"]
    assert reply["error"]["type"] == "invalid_request_error"


def test_cuda_completion_prompt_as_token_ids_is_served_as_given(tmp_path):
    app = cuda_app(tmp_path)
    prompt = [ord("a"), THINK, ord("b")]
    with http_server(app) as port:
        for given in (prompt, [prompt]):
            status, reply = call(port, "/v1/completions", {"prompt": given, "max_tokens": 2})
            assert status == 200 and reply["usage"]["prompt_tokens"] == 3
        status, reply = call(port, "/v1/completions", {"prompt": [ord("a"), 5000], "max_tokens": 2})
        assert status == 400 and "range 0 to 1099" in reply["error"]["message"]
    assert app.engine.prompts == [prompt, prompt]
    text = app.prepare({"prompt": "ab"}, False).prompt                      # text prompts as before: no specials
    assert text == [ord("a"), ord("b")]


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_cuda_context_errors_name_the_field(tmp_path, chat, stream):
    app = cuda_app(tmp_path, window=16)
    body = ({"messages": [{"role": "user", "content": "x" * 30}]} if chat else {"prompt": "x" * 30})
    with http_server(app) as port:
        status, reply = call(port, "/v1/chat/completions" if chat else "/v1/completions", {**body, "stream": stream})
    error = reply["error"]
    assert status == 400 and error["code"] == "context_length_exceeded" and error["message"].startswith(CONTEXT_LIMIT)
    assert error["param"] == ("messages" if chat else "prompt")


def test_an_error_without_a_code_has_a_null_param_and_code():
    from providerone.server.errors import error_body

    assert error_body(RequestError("bad"), "messages") == {"message": "bad", "type": "invalid_request_error",
                                                           "param": None, "code": None}
    assert error_body(ContextLengthError("long"), "prompt") == {
        "message": "long", "type": "invalid_request_error", "param": "prompt", "code": "context_length_exceeded"}


def test_glm_s_own_context_refusal_is_context_length_exceeded(tmp_path):
    from types import SimpleNamespace

    from providerone.families.glm5_next.cuda.app import GlmApp

    app = cuda_app(tmp_path)
    app.__class__ = GlmApp
    app.engine.limit = 12
    app.engine.request = SimpleNamespace(policy=None, stop_eos=True)
    with http_server(app) as port:
        status, reply = call(port, "/v1/chat/completions", {"messages": HI, "max_tokens": 4})
    error = reply["error"]
    assert status == 400 and error["code"] == "context_length_exceeded" and error["param"] == "messages"
    assert error["message"].startswith(f"{CONTEXT_LIMIT} 12 tokens: this request needs a 23-token context")
