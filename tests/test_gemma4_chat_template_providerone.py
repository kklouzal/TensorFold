"""``deploy/gb10/gemma4-chat-template-providerone-20261218.jinja`` (T1-T9; no GPU, no weights).

T6 tool declarations: byte-identical to Google's 4d7ae498 renderer over generated schemas inside the subset it writes
correctly (differential oracle), and the declarations it wrote wrongly spelled out. T7/T8 the prefix contract: a
generated agent session's render at every step extends the previous step's render + the model's reply as it wrote it
+ its end token, within a turn (both thinking modes, reasoning returned) and, with thinking off, across user turns.
Replies are spelled by ``providerone.server.gemma_values.gemma_value`` (the server's own Gemma value writer), not by
the template. T9: the render equals the same source without its scan stops. Hugging Face's ``render_jinja_template``
is the independent oracle for the server render.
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

NAME = "gemma4-chat-template-providerone-20261218.jinja"
SHA256 = hashlib.sha256((ROOT / "deploy" / "gb10" / NAME).read_bytes()).hexdigest()
GOOGLE = "gemma4-chat-template-google-4d7ae498.jinja"
T5 = "gemma4-chat-template-harness-20261208-t4.jinja"
EMPTY = "<|channel>thought\n<channel|>"
ENDS = ("<turn|>", "<|tool_response>")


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


def _outcome(render, *args, **kwargs):
    try:
        return "ok", str.__str__(render(*args, **kwargs))
    except Exception as exc:  # noqa: BLE001 - the same failure must come from both renders
        return type(exc).__name__, str(exc)


def _declarations(template, tools):
    text = template.render(messages=[{"role": "user", "content": "hi"}], tools=tools, bos_token="<bos>",
                           add_generation_prompt=True)
    return text[text.index("<|tool>"):text.index("<turn|>")]


def _schema(rng, depth=0, in_items=False):
    """A schema inside the subset Google's renderer writes correctly."""
    kind = rng.choice(["string", "integer", "number", "boolean", "array", "object"] if depth < 3
                      else ["string", "integer", "boolean"])
    schema = {"type": kind.upper() if rng.random() < 0.1 else kind}
    description = rng.choice([None, "a description", 'two\nlines "quoted"', ""])
    if description is not None and not (in_items and description == ""):
        schema["description"] = description
    if kind == "string" and rng.random() < 0.3:
        schema["enum"] = rng.sample(["a", "b", "c d"], rng.randint(1, 3))
    if rng.random() < 0.15:
        schema["nullable"] = True
    if kind == "array":
        item = _schema(rng, depth + 1, in_items=True)
        while item["type"].lower() == "array":      # Google writes an array of arrays as raw JSON
            item = _schema(rng, depth + 1, in_items=True)
        if item["type"].lower() == "object":
            item.setdefault("properties", {})
        schema["items"] = item
    if kind == "object":
        names = rng.sample(["path", "query", "Limit", "mode", "x_y", "items2", "aBc", "value"],
                           rng.randint(int(depth == 0), 3))
        schema["properties"] = {name: _schema(rng, depth + 1) for name in names}
        if schema["properties"] and rng.random() < 0.6:
            schema["required"] = rng.sample(names, rng.randint(1, len(names)))
    return schema


def test_pinned_bytes_selection_and_native_linear_scans(model_dir):
    from providerone.chat_metadata import TemplateSource
    from providerone.cuda.chat_template import LINEAR_SCAN_SOURCES, compiled_source, prepare_chat_template

    ours = prepare_chat_template(model_dir, template_file=_path(NAME))
    expected = {"name": "override", "source": str(_path(NAME)), "sha256": SHA256}
    assert ours.provenance(tools=False) == ours.provenance(tools=True) == expected
    source = TemplateSource("override", _path(NAME).read_text(), "file")
    assert source.sha256 not in LINEAR_SCAN_SOURCES and compiled_source(source) == source.source
    assert source.source.count("{%- break -%}") == 2


def test_scan_stops_render_like_the_full_scans():
    env = _env()
    text = _path(NAME).read_text()
    linear, quadratic = env.from_string(text), env.from_string(text.replace("{%- break -%}", ""))
    rng = random.Random("t9")
    for case in range(300):
        messages = conversation(rng, length=rng.choice([1, 4, 9, 30]), images=True, raw=True)
        kwargs = {"messages": messages, "tools": TOOLS if case % 2 else None, "bos_token": "<bos>",
                  "add_generation_prompt": bool(case % 3), "enable_thinking": bool(case % 5 > 1)}
        assert _outcome(linear.render, **kwargs) == _outcome(quadratic.render, **kwargs), case


def test_declarations_equal_googles_where_googles_are_correct():
    env = _env()
    ours, google = env.from_string(_path(NAME).read_text()), env.from_string(_path(GOOGLE).read_text())
    rng = random.Random("t6")
    for case in range(500):
        names = rng.sample(["a", "b", "c", "d"], rng.randint(0, 4))
        params = {"type": "object", "properties": {k: _schema(rng, 1) for k in names}}
        if params["properties"] and rng.random() < 0.7:
            params["required"] = rng.sample(list(params["properties"]), 1)
        tools = [{"type": "function", "function": {"name": f"f{case}", "description": "tool", "parameters": params}}]
        if case % 5 == 0:
            tools[0]["function"]["response"] = {"description": "out", "type": "object"}
        assert _declarations(ours, tools) == _declarations(google, tools), (case, params)


def _one(params, description="d"):
    function = {"name": "f", "parameters": params}
    if description is not None:
        function["description"] = description
    return [{"type": "function", "function": function}]


S = '<|"|>'


def _declared(parameters):
    """``_one``'s declaration (tool f, description d) with these parameters; '"' stands for Gemma's string quote."""
    return ('declaration:f{description:"d",parameters:' + parameters + "}").replace('"', S)


DECLARED = {   # what Google's renderer wrote wrongly, and what this file writes
    "anyOf with null (pydantic Optional)": (
        {"type": "object", "properties": {"n": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None}}},
        '{properties:{n:{nullable:true,type:"INTEGER"}},type:"OBJECT"}'),
    "oneOf of two types": (
        {"type": "object", "properties": {"v": {"oneOf": [{"type": "string"}, {"type": "integer"}]}}},
        '{properties:{v:{anyOf:[{type:"STRING"},{type:"INTEGER"}]}},type:"OBJECT"}'),
    "type list": (
        {"type": "object", "properties": {"q": {"type": ["string", "null"]}}, "required": ["q"]},
        '{properties:{q:{nullable:true,type:"STRING"}},required:["q"],type:"OBJECT"}'),
    "$ref into $defs": (
        {"type": "object",
         "$defs": {"P": {"type": "object", "properties": {"age": {"type": "integer"}}, "required": ["age"]}},
         "properties": {"p": {"$ref": "#/$defs/P", "description": "who"}}},
        ('{properties:{p:{description:"who",properties:{age:{type:"INTEGER"}},required:["age"],type:"OBJECT"}},'
         'type:"OBJECT"}')),
    "recursive $ref (cut at the repeat)": (
        {"type": "object",
         "definitions": {"N": {"type": "object",
                               "properties": {"kids": {"type": "array", "items": {"$ref": "#/definitions/N"}}}}},
         "properties": {"root": {"$ref": "#/definitions/N"}}},
        '{properties:{root:{properties:{kids:{items:{type:"OBJECT"},type:"ARRAY"}},type:"OBJECT"}},type:"OBJECT"}'),
    "allOf wrapping a $ref enum": (
        {"type": "object", "$defs": {"M": {"type": "string", "enum": ["fast", "slow"]}},
         "properties": {"m": {"allOf": [{"$ref": "#/$defs/M"}], "description": "speed"}}},
        '{properties:{m:{description:"speed",enum:["fast","slow"],type:"STRING"}},type:"OBJECT"}'),
    "const, integer enum, default, format, bounds, pattern": (
        {"type": "object", "properties": {
            "k": {"const": "x"},
            "n": {"type": "integer", "enum": [1, 2], "default": 1, "minimum": 1, "maximum": 2},
            "d": {"type": "string", "format": "date", "pattern": "^[0-9-]+$", "minLength": 10, "maxLength": 10},
            "l": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 3}}},
        ('{properties:{d:{format:"date",maxLength:10,minLength:10,pattern:"^[0-9-]+$",type:"STRING"},'
         'k:{enum:["x"],type:"STRING"},l:{items:{type:"NUMBER"},maxItems:3,minItems:1,type:"ARRAY"},'
         'n:{default:1,enum:[1,2],maximum:2,minimum:1,type:"INTEGER"}},type:"OBJECT"}')),
    "free-form object values": (
        {"type": "object", "properties": {"labels": {"type": "object", "additionalProperties": {"type": "string"}}}},
        '{properties:{labels:{additionalProperties:{type:"STRING"},type:"OBJECT"}},type:"OBJECT"}'),
    "allOf of two objects (properties and required unite)": (
        {"type": "object", "properties": {"a": {"allOf": [
            {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
            {"properties": {"y": {"type": "integer"}}, "required": ["y"]}]}}},
        ('{properties:{a:{properties:{x:{type:"STRING"},y:{type:"INTEGER"}},required:["x","y"],type:"OBJECT"}},'
         'type:"OBJECT"}')),
    "a $ref to a $ref, each pointer in its own table": (
        {"type": "object", "definitions": {"A": {"type": "string"}},
         "$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"type": "integer"}},
         "properties": {"d": {"$ref": "#/$defs/A"}, "e": {"$ref": "#/definitions/A"}, "u": {"$ref": "#/$defs/A/x"}}},
        '{properties:{d:{type:"INTEGER"},e:{type:"STRING"},u:{type:"OBJECT"}},type:"OBJECT"}'),
    "anyOf with a boolean schema member": (
        {"type": "object", "properties": {"a": {"anyOf": [True, {"type": "string", "nullable": True}]}}},
        '{properties:{a:{nullable:true,type:"STRING"}},type:"OBJECT"}'),
    "no root type, strict root keys": (
        {"properties": {"x": {"type": "string", "title": "X"}}, "required": ["x"], "additionalProperties": False,
         "title": "Args"},
        '{properties:{x:{type:"STRING"}},required:["x"],type:"OBJECT"}'),
}


@pytest.mark.parametrize("case", sorted(DECLARED))
def test_declarations_google_wrote_wrongly(case):
    params, expected = DECLARED[case]
    rendered = _declarations(_env().from_string(_path(NAME).read_text()), _one(params))
    assert rendered == "<|tool>" + _declared(expected) + "<tool|>"


def test_reference_expansion_is_bounded_per_render():
    """A definition expands at every use: a few hundred bytes of chained definitions (2^20 uses here) would expand
    exponentially. Each expansion costs its characters + 256 of a 128 Ki budget per render: later uses render their
    kind, and the declarations stay under the budget."""
    ours = _env().from_string(_path(NAME).read_text())
    defs = {f"D{i}": {"type": "object", "properties": {"l": {"$ref": f"#/$defs/D{i + 1}"},
                                                       "r": {"$ref": f"#/$defs/D{i + 1}"}}} for i in range(20)}
    defs["D20"] = {"type": "string"}
    params = {"type": "object", "$defs": defs, "properties": {"root": {"$ref": "#/$defs/D0"}}}
    text = _declarations(ours, _one(params) * 3)
    assert len(text) < 131072
    assert text.endswith("<|tool>" + _declared('{properties:{root:{type:"OBJECT"}},type:"OBJECT"}') + "<tool|>")


def test_absent_tool_description_and_parameters_are_omitted():
    ours = _env().from_string(_path(NAME).read_text())
    assert _declarations(ours, _one({"type": "object", "properties": {}}, description=None)) == \
        f"<|tool>declaration:f{{parameters:{{type:{S}OBJECT{S}}}}}<tool|>"
    assert _declarations(ours, [{"type": "function", "function": {"name": "g"}}]) == "<|tool>declaration:g{}<tool|>"


def _reply(rng, step, *, thinking, calls):
    """(assistant message, the raw text the model generated for it after the prompt)."""
    from providerone.server.gemma_values import gemma_value

    prose = rng.choice(["", "", "Checking.", "Let me look.\n", "Two\nlines then a call.\n\n", " lead"])
    reasoning = rng.choice(["Plan the step.", "Two\nlines\n", "x"]) if thinking else None
    message = {"role": "assistant", "content": prose}
    raw = (reasoning + "<channel|>") if thinking else ""
    raw += prose
    if calls:
        message["tool_calls"] = []
        for k in range(rng.choice([1, 1, 2])):
            arguments = {"city": rng.choice(["Oslo", "a\nb", "é"]), "n": rng.randrange(3)}
            message["tool_calls"].append({"id": f"c{step}{k}", "type": "function", "function": {
                "name": rng.choice(["get_weather", "get_time"]), "arguments": json.dumps(arguments)}})
            raw += ("<|tool_call>call:" + message["tool_calls"][-1]["function"]["name"] + "{"
                    + ",".join(f"{key}:{gemma_value(value, null='null')}" for key, value in sorted(arguments.items()))
                    + "}<tool_call|>")
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return message, raw


@pytest.mark.parametrize("thinking", [False, True])
def test_each_step_extends_the_previous_render_and_reply(model_dir, thinking):
    """The prefix contract (T5, T7, T8 with T1-T3): every agent step's prompt is the previous prompt + the reply as
    the model generated it + its end token; with thinking off also at every new user turn."""
    from providerone.cuda.chat_template import prepare_chat_template

    ours = prepare_chat_template(model_dir, template_file=_path(NAME))
    rng = random.Random(f"t7t8-{thinking}")
    user_turn_checks = 0
    for session in range(60):
        messages = [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Start."}]
        expected = None
        for step in range(rng.randrange(2, 9)):
            prompt = ours.render(messages, tools=TOOLS, enable_thinking=thinking)
            if expected is not None:
                assert any(prompt.startswith(expected + end) for end in ENDS), (session, step, messages)
            calls = rng.random() < 0.6
            message, raw = _reply(rng, step, thinking=thinking, calls=calls)
            expected = prompt + raw
            messages.append(message)
            if calls:
                for call in message["tool_calls"]:
                    messages.append({"role": "tool", "tool_call_id": call["id"],
                                     "content": rng.choice(["2 C", "{\"t\": 1}", ""])})
            else:
                messages.append({"role": "user", "content": rng.choice(["More.", "And then?"])})
                if thinking:
                    expected = None     # earlier turns' thoughts drop (Google's contract): a new turn re-renders
                else:
                    user_turn_checks += 1
    assert thinking or user_turn_checks > 50


def _without_thoughts(text):
    """The text the template's strip_thinking keeps, stripped (so T5's trim and T7's verbatim agree)."""
    return "".join(part.split("<|channel>")[0] for part in text.split("<channel|>")).strip()


def test_thinking_off_renders_the_empty_channel_in_every_model_turn(model_dir):
    """T8 against T5: the same text once every empty thought channel is removed from both, and every model message
    without reasoning carries one (T5: only the current turn's)."""
    env = _env()
    ours, t5 = env.from_string(_path(NAME).read_text()), env.from_string(_path(T5).read_text())
    rng = random.Random("t8")
    compared = 0
    for case in range(400):
        messages = conversation(rng, length=rng.choice([2, 5, 12, 30]), raw=True)
        for message in messages:
            message.pop("reasoning", None)
            message.pop("reasoning_content", None)
            if message["role"] == "assistant":                             # T7 (no trim) is checked separately
                if isinstance(message.get("content"), str):
                    message["content"] = _without_thoughts(message["content"])
                elif isinstance(message.get("content"), list):
                    message["content"] = [dict(part, text=_without_thoughts(part["text"])) if part.get("type") == "text"
                                          else part for part in message["content"]]
            for call in message.get("tool_calls") or ():
                if isinstance(call["function"]["arguments"], str):
                    try:
                        call["function"]["arguments"] = json.loads(call["function"]["arguments"])
                    except ValueError:
                        pass
        kwargs = {"messages": messages, "tools": TOOLS if case % 2 else None, "bos_token": "<bos>",
                  "add_generation_prompt": bool(case % 3), "enable_thinking": False}
        got, want = _outcome(ours.render, **kwargs), _outcome(t5.render, **kwargs)
        assert got[0] == want[0], case
        if got[0] == "ok":
            assert got[1].replace(EMPTY, "") == want[1].replace(EMPTY, ""), case
            compared += 1
    assert compared > 200


def test_model_text_renders_verbatim(model_dir):
    from providerone.cuda.chat_template import prepare_chat_template
    from providerone.families.gemma4.sm70.prefix import renders_reasoning_verbatim

    ours = prepare_chat_template(model_dir, template_file=_path(NAME))
    assert renders_reasoning_verbatim(ours)          # the server keeps tool-step reply ends with reasoning (T5)
    call = {"id": "c", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}
    messages = [{"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": "Checking Oslo.\n", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c", "content": "2 C"}]
    for thinking in (False, True):
        text = ours.render(messages, tools=TOOLS, enable_thinking=thinking)
        assert "Checking Oslo.\n<|tool_call>call:get_weather{city:" in text


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("case", sorted({**CONVERSATIONS, **EXTRA}))
def test_server_render_equals_hugging_face_render(model_dir, case, thinking):
    from providerone.cuda.chat_template import prepare_chat_template

    utils = pytest.importorskip("transformers.utils.chat_template_utils")
    ours = prepare_chat_template(model_dir, template_file=_path(NAME))
    messages, tools = copy.deepcopy({**CONVERSATIONS, **EXTRA}[case])
    rendered = _render_hugging_face(utils, _path(NAME), messages, tools, thinking)
    assert ours.render(messages, tools=tools, enable_thinking=thinking) == rendered


def test_gemma_prose_before_calls_stays_verbatim():
    from providerone.server.tools import parse_tool_calls_from_content

    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    call = '<|tool_call>call:get_weather{city:<|"|>Oslo<|"|>}<tool_call|>'
    assert parse_tool_calls_from_content("Checking.\n" + call, tools, verbatim_prose=True)[0] == "Checking.\n"
    assert parse_tool_calls_from_content("Checking.\n" + call, tools)[0] == "Checking."
    # prose after the calls cannot re-render where it was written: the joined, stripped text as before
    assert parse_tool_calls_from_content("A.\n" + call + "\nB.", tools, verbatim_prose=True)[0] == "A.\n\nB."
    assert parse_tool_calls_from_content("A.\n" + call + "\n", tools, verbatim_prose=True)[0] == "A.\n"


@pytest.mark.parametrize("parallel", [True, False])
@pytest.mark.parametrize("stream", [False, True])
def test_cuda_reply_keeps_the_text_before_its_call_as_written(tmp_path, stream, parallel):
    """The served reply's content is the text the model wrote before its call, whitespace included, streamed or not
    (``verbatim_prose``): the template renders it back before the call, as generated (T7)."""
    from providerone.cuda.chat_template import ChatTemplate
    from tests.test_gemma4_chat_template import WEATHER, _app, _post, _tool_turn

    call = '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>'
    result = _app(tmp_path, "Paris too.\n" + call)
    result.template = ChatTemplate(tmp_path, template_file=_path(NAME))
    reasoning, content, calls, finish = _post(result, {"messages": _tool_turn(), "tools": [WEATHER], "stream": stream,
                                                       "max_tokens": 200, "parallel_tool_calls": parallel})
    assert (reasoning, content, finish) == ("", "Paris too.\n", "tool_calls")
    assert [(name, json.loads(arguments)) for name, arguments in calls] == [("get_weather", {"city": "Paris"})]
