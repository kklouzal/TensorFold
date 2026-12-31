"""A reply that is not a tool call reaches the client as content (issue #51): never an HTTP 500."""

import json

import pytest

from tests.test_cuda_admission import http_server, post
from tests.test_cuda_request_policy import app_for
from tests.cuda_http_fixtures import events
from providerone.server.tools import parse_tool_calls_from_content

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"location": {"type": "string"}}}}}]
ANSWER = '{"temp": 7, "condition": "Overcast", "humidity": 82}'


@pytest.mark.parametrize("max_calls", [None, 1])
@pytest.mark.parametrize("text", [ANSWER, '[{"temp": 7}]', '[{"name": "get_weather", "arguments": {}}, {"temp": 7}]',
                                  '```json\n{"temp": 7}\n```', '{"name": "get_weather", "arguments": "oops"}'])
def test_json_that_is_not_a_call_is_content(text, max_calls) -> None:
    if max_calls == 1 and text.startswith('[{"name"'):
        content, calls = parse_tool_calls_from_content(text, TOOLS, max_calls=max_calls)
        assert content == "" and len(calls) == 1
        assert calls[0]["function"]["name"] == "get_weather"
        assert json.loads(calls[0]["function"]["arguments"]) == {}
        return
    assert parse_tool_calls_from_content(text, TOOLS, max_calls=max_calls) == (text, None)


@pytest.mark.parametrize("block", ['<tool_call>{"temp": 7}</tool_call>', "<tool_call>not a call</tool_call>",
                                   '<tool_call>{"name": "get_weather", "arguments": [1]}</tool_call>',
                                   '<a:tool_call><tool_call>{"name": "get_weather"}</tool_call></a:tool_call>',
                                   "<|tool_call>call:get_weather{location}<tool_call|>"])
def test_a_malformed_block_stays_text_beside_real_calls(block) -> None:
    call = "<tool_call>\n<function=get_weather>\n<parameter=location>\nOslo\n</parameter>\n</function>\n</tool_call>"
    content, calls = parse_tool_calls_from_content(f"Checking.\n{block}\n{call}", TOOLS)
    assert content == f"Checking.\n{block}"
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls] == [
        ("get_weather", {"location": "Oslo"})]


@pytest.mark.parametrize("stream", [False, True])
def test_a_json_answer_with_tools_is_a_200_with_content(tmp_path, stream) -> None:
    class JsonReply:
        eos = (0,)

        def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True):
            on_tokens([*(ord(char) for char in ANSWER), self.eos[0]])
            return {}

    app = app_for(tmp_path)
    app.engine = JsonReply()
    with http_server(app) as port:
        status, body = post(port, {"messages": [{"role": "user", "content": "Weather as JSON only"}],
                                   "tools": TOOLS, "stream": stream}, True)
    assert status == 200
    if stream:
        assert '"error"' not in body
        chunks = events(body)
        assert "".join(choice["delta"].get("content", "") for item in chunks
                       for choice in item["choices"]) == ANSWER
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    else:
        choice = json.loads(body)["choices"][0]
        assert choice["message"]["content"] == ANSWER and "tool_calls" not in choice["message"]
        assert choice["finish_reason"] == "stop"
