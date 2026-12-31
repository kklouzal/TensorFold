"""A function tool whose "parameters" is null (a zero-argument tool) must not fail the request."""

import json

import pytest

from providerone.engine.tool_draft import ToolCallStreamer

from providerone.server.tools import parse_tool_calls_from_content

TOOLS = [{"type": "function", "function": {"name": "get_time", "description": "now", "parameters": None}}]


def test_parse_accepts_null_parameters():
    content, calls = parse_tool_calls_from_content("no call here", TOOLS)
    assert content == "no call here" and calls is None


@pytest.mark.parametrize("schema", [None, {}, {"properties": None}, {"properties": {"value": True}}])
def test_optional_schemas_match_streamed_and_complete_calls(schema):
    tools = [{"type": "function", "function": {"name": "get_time", "parameters": schema}}]
    text = '<tool_call><function=get_time><parameter=value>123</parameter></function></tool_call>'
    _, calls = parse_tool_calls_from_content(text, tools)
    streamer = ToolCallStreamer(tools)
    deltas = streamer.feed(text)
    args = "".join(d["tool_calls"][0]["function"].get("arguments", "") for d in deltas)
    assert json.loads(args) == json.loads(calls[0]["function"]["arguments"]) == {"value": "123"}


def test_input_schema_retains_typed_parameters():
    tools = [{"name": "get_time", "input_schema": {"properties": {"value": {"type": "integer"}}}}]
    text = '<tool_call><function=get_time><parameter=value>123</parameter></function></tool_call>'
    _, calls = parse_tool_calls_from_content(text, tools)
    deltas = ToolCallStreamer(tools).feed(text)
    args = "".join(d["tool_calls"][0]["function"].get("arguments", "") for d in deltas)
    assert json.loads(args) == json.loads(calls[0]["function"]["arguments"]) == {"value": 123}
