"""top_k -1 is how vLLM-style clients say "no top-k"; it must sample, not fail the request with std::bad_cast."""

import json

import pytest

from tests.test_cuda_admission import http_server
from tests.test_cuda_request_policy import Engine, app_for
from tests.test_openai_compliance import exchange


class RecordingEngine(Engine):
    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True):
        self.resolved = sampling
        return super().generate(prompt, max_tokens, sampling, on_tokens, draft)


@pytest.fixture
def app(tmp_path):
    subject = app_for(tmp_path)
    subject.engine = RecordingEngine("Hi")
    subject.sampling = {"temperature": 0.8, "top_p": 0.9, "top_k": 20}
    return subject


def post(app, body, route="/v1/chat/completions"):
    with http_server(app) as port:
        status, _, output = exchange(port, "POST", route, body)
    return status, output


def test_http_top_k_minus_one_samples(app):
    status, body = post(app, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4,
                              "temperature": 1.0, "top_k": -1, "seed": 7})
    assert status == 200, body
    assert app.engine.resolved.top_k == 0


def test_numpy_sampler_top_k_minus_one_is_not_greedy():
    import numpy as np

    from providerone.engine.exact_sampling import Sampling, choose_rows

    values = np.array([[2.0, 1.9, 1.8, 1.7]] * 64, dtype=np.float32)
    ids = np.tile(np.arange(4, dtype=np.int64), (64, 1))
    positions = list(range(64))
    off = choose_rows(values, ids, positions, Sampling(seed=1, temperature=1.0, top_k=0, top_p=1.0))
    minus_one = choose_rows(values, ids, positions, Sampling(seed=1, temperature=1.0, top_k=-1, top_p=1.0))
    assert len(set(off)) > 1                      # top_k 0: a real draw over the four tokens
    assert minus_one == off, f"top_k -1 drew {set(minus_one)}: greedy"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/completions"])
@pytest.mark.parametrize("field", ["seed", "temperature", "top_p", "top_k", "thinking_budget",
                                   "max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("value", ["abc", [], {}, float("nan")])
def test_bad_numbers_are_refused_before_the_app(app, stream, route, field, value):
    body = {"messages": [{"role": "user", "content": "hi"}], "prompt": "hi", "stream": stream, field: value}
    status, response = post(app, body, route)
    assert status == 400, response
    assert field in json.loads(response)["error"]["message"]
    assert not app.engine.calls


@pytest.mark.parametrize("field", ["temperature", "top_p", "top_k"])
def test_null_sampling_uses_model_defaults(app, field):
    status, response = post(app, {"messages": [{"role": "user", "content": "hi"}], field: None})
    assert status == 200, response
    assert getattr(app.engine.resolved, field) == app.sampling[field]


@pytest.mark.parametrize("top_k", [-100, -1, 0])
def test_nonpositive_top_k_resolves_to_no_filter(top_k):
    from providerone.server.request_options import parse_numbers

    assert parse_numbers({"top_k": top_k})["top_k"] == 0


@pytest.mark.parametrize("field", ["seed", "top_k", "thinking_budget"])
def test_fractional_sampling_controls_are_refused_over_http(app, field):
    status, response = post(app, {"messages": [{"role": "user", "content": "hi"}], field: 1.5})
    assert status == 400 and field in response


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
def test_generic_numeric_parser_refuses_fractional_reply_limits(field):
    from providerone.server.errors import RequestError
    from providerone.server.request_options import parse_numbers

    with pytest.raises(RequestError, match=field):
        parse_numbers({field: 1.5})


def test_numeric_strings_are_parsed_and_explicit_zero_is_preserved(app):
    status, response = post(app, {"messages": [{"role": "user", "content": "hi"}], "temperature": "1",
                                 "top_k": "-1", "top_p": "0.5", "seed": "7", "max_tokens": "4"})
    assert status == 200, response
    assert (app.engine.resolved.temperature, app.engine.resolved.top_k, app.engine.resolved.top_p, app.engine.resolved.seed) == (1.0, 0, 0.5, 7)
    # an explicit top_p 0 is not the default either: it keeps only the likeliest token, so the draw is greedy
    status, response = post(app, {"messages": [{"role": "user", "content": "hi"}], "temperature": "1",
                                 "top_p": "0", "seed": "7", "max_tokens": "4"})
    assert status == 200 and app.engine.resolved is None, response


def test_invalid_sampling_is_refused_even_when_greedy(app):
    status, response = post(app, {"messages": [{"role": "user", "content": "hi"}],
                                          "temperature": 0, "seed": "abc"})
    assert status == 400 and "seed" in response
