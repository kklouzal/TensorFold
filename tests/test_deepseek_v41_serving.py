"""DeepSeek-V4.1 on the CUDA OpenAI server: prompts by DeepSeek's V4.1 encoder (not Jinja), thinking and effort
controls, and its DSML calls read by DeepSeek's parser, whole and streamed at any chunk boundary."""
import json
import re
from array import array

import pytest

from providerone.families.deepseek_v4 import serving_v41
from providerone.families.deepseek_v4.prompts_v41 import render
from providerone.families.deepseek_v4.vendor import encoding_dsv41 as native
from providerone.server.errors import RequestError

CONTROLS = [native.SYSTEM_SP_TOKEN, native.USER_SP_TOKEN, native.ASSISTANT_SP_TOKEN, native.LATEST_REMINDER_SP_TOKEN,
            native.thinking_start_token, native.thinking_end_token, *native.DS_TASK_SP_TOKENS.values(),
            native.dsml_token]
TOOLS = [{"type": "function", "function": {"name": "weather", "description": "Forecast", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}},
         {"type": "function", "function": {"name": "files::read", "parameters": {
             "type": "object", "properties": {"path": {"type": "string"}}}}}]
SHOWN = [{**tool, "function": {"name": tool["function"]["name"], "description": tool["function"].get("description", ""),
                               "parameters": tool["function"]["parameters"]}} for tool in TOOLS]   # as prompts write them
CALL = {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Paris", "days": 3}'}}
BLOCK = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="weather">\n'
         '<｜DSML｜ parameter name="city" string="true">Paris "<b>"</｜DSML｜ parameter>\n'
         '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
         '<｜DSML｜ invoke name="files::read">\n'
         '<｜DSML｜ parameter name="path" string="true">/tmp/a b.txt</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
         '</｜DSML｜ calls>')
EXPECTED = [("weather", {"city": 'Paris "<b>"', "days": 3}), ("files::read", {"path": "/tmp/a b.txt"})]


@pytest.fixture
def model_dir(tmp_path):
    pytest.importorskip("tokenizers")
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(["weather Paris city days reasoning sure checking files read path tool call think"],
                            trainers.BpeTrainer(vocab_size=320, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                special_tokens=["<unk>"]))
    tok.add_special_tokens([AddedToken(native.bos_token, special=True), AddedToken(native.eos_token, special=True)])
    tok.add_tokens([AddedToken(token, special=False) for token in CONTROLS])    # as the checkpoint marks them
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "eos_token_id": 1,
                                                      "vocab_size": tok.get_vocab_size(),
                                                      "text_config": {"max_position_embeddings": 65536}}))
    (tmp_path / "chat_template.jinja").write_text("JINJA MUST NOT RENDER {{ messages }}")
    return tmp_path


class Scripted:
    """An engine replying ``reply`` (text, then end of sentence) in rounds of ``step`` tokens."""

    def __init__(self, tok, reply="", step=1):
        self.tok, self.reply, self.step, self.prompts = tok, reply, step, []
        self.eos = (tok.token_to_id(native.eos_token),)

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True):
        self.prompts.append(list(prompt))
        ids = self.tok.encode(self.reply, add_special_tokens=False).ids if isinstance(self.reply, str) else self.reply
        ids = [*ids, *self.eos][:max_tokens]
        for at in range(0, len(ids), self.step):
            if on_tokens(ids[at:at + self.step]):
                break
        return {}


class Compact(Scripted):
    """``Scripted`` taking a prompt's compact copy too (``DS41Engine.generate``'s ``prompt_ids``)."""

    def __init__(self, tok, reply="", step=1):
        super().__init__(tok, reply, step)
        self.compact, self.received = [], []

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True, prompt_ids=None):
        self.compact.append(prompt_ids)
        self.received.append(prompt)
        return super().generate(prompt, max_tokens, sampling, on_tokens, draft)


class Structured(Scripted):
    """``Scripted`` admitting structured output; its scripted reply already follows the grammar."""

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True, constraint=None):
        return super().generate(prompt, max_tokens, sampling, on_tokens, draft)


def app_for(model_dir, reply="", step=1, **options):
    from providerone.cuda.server import App
    from providerone.token_metadata import load_tokenizer

    return App(Scripted(load_tokenizer(model_dir), reply, step), model_dir, "ds41", **options)


def prompt_text(app, body):
    ids = app.prepare_for_count({"max_tokens": 8, **body}, True).prompt
    return app.tok.decode(ids, skip_special_tokens=False)


def test_the_server_renders_v41_prompts_with_deepseeks_encoder(model_dir):
    from providerone.families.deepseek_v4.serving_v41 import V41ChatTemplate

    app = app_for(model_dir, default_thinking=True)            # the CLI's default (--thinking)
    assert isinstance(app.template, V41ChatTemplate)
    assert app.template.provenance()["source"].startswith("ProviderOne DeepSeek-V4.1 prompt")
    chat = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    line = "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
    head = native.bos_token + native.SYSTEM_SP_TOKEN
    tail = "Be brief." + native.USER_SP_TOKEN + "Hi" + native.ASSISTANT_SP_TOKEN
    assert prompt_text(app, {"messages": chat}) == head + line.format(75) + tail + "<think>"
    # the friend's client: chat_template_kwargs {"thinking": bool, "reasoning_effort": 50}
    assert prompt_text(app, {"messages": chat, "chat_template_kwargs": {"thinking": True, "reasoning_effort": 50}}) \
        == head + line.format(50) + tail + "<think>"
    assert prompt_text(app, {"messages": chat, "chat_template_kwargs": {"thinking": False, "reasoning_effort": 50}}) \
        == head + tail + "</think>"
    for effort, budget in (("low", 50), ("medium", 75), ("high", 75), ("xhigh", 75), ("max", 100), (1, 1),
                           (100, 100), ("minimal", 50)):
        assert prompt_text(app, {"messages": chat, "reasoning_effort": effort}) == \
            head + line.format(budget) + tail + "<think>"
    assert prompt_text(app, {"messages": chat, "reasoning_effort": "none"}) == head + tail + "</think>"
    assert prompt_text(app, {"messages": chat, "chat_template_kwargs": {"enable_thinking": False}}) == \
        head + tail + "</think>"
    for bad in (0, 101, True, "50", 2.5):
        with pytest.raises(RequestError, match="integer 1-100"):
            prompt_text(app, {"messages": chat, "chat_template_kwargs": {"reasoning_effort": bad}})
    assert prompt_text(app_for(model_dir), {"messages": chat}) == head + tail + "</think>"   # --no-thinking


def test_construction_warms_the_literal_codec_and_capabilities_before_any_request(model_dir, monkeypatch):
    from providerone.server import prompt_literals

    app = app_for(model_dir)
    assert "_tokenizer_capabilities" in app.__dict__
    (owner, encoder), = app.template.literals._encoders
    assert owner is prompt_literals.native_tokenizer(app.tok)
    monkeypatch.setattr(prompt_literals, "LiteralEncoder", None)   # a first-request build would now fail
    prompt_text(app, {"messages": [{"role": "user", "content": "Hi"}]})
    assert app.template.literals._encoders == [(owner, encoder)]


def test_construction_prepares_the_grammar_compiler_and_json_object_grammar(model_dir, monkeypatch):
    pytest.importorskip("xgrammar")
    from providerone.cuda.server import App
    from providerone.engine import grammar
    from providerone.token_metadata import load_tokenizer

    app = App(Structured(load_tokenizer(model_dir)), model_dir, "ds41")
    built = app.grammars
    monkeypatch.setattr(grammar.Grammars, "for_model", None)        # a first-request build would now fail
    body = {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "response_format": {"type": "json_object"}}
    spec, compiled = app.prepare(body, True).grammar
    assert spec.kind == "json" and app.grammars is built
    assert built.accepts(compiled, '{"a": 1}') and not built.accepts(compiled, "[1]")
    assert not hasattr(app_for(model_dir), "grammars")              # no constraint: structured output is not served


def _splitting(model_dir):
    """``model_dir`` with the checkpoint's normalizer and post-processor: its text may be encoded in pieces split at an
    added token (``SegmentEncoder.qualifies``)."""
    from tokenizers import normalizers, processors

    from providerone.token_metadata import load_tokenizer

    tok = load_tokenizer(model_dir)
    tok.normalizer = normalizers.Sequence([])
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    tok.save(str(model_dir / "tokenizer.json"))
    return model_dir


def test_native_segment_cache_preserves_tokens_and_request_origin(model_dir):
    from copy import deepcopy
    from importlib.metadata import version
    from tokenizers import AddedToken
    from providerone.server.prompt_literals import RenderedPrompt
    from providerone.server.prompt_origin import OriginText, trusted
    from providerone.token_metadata import load_tokenizer

    path = str(_splitting(model_dir) / "tokenizer.json")
    tok = load_tokenizer(model_dir)
    app = app_for(model_dir, default_thinking=True)
    if version("tokenizers") != "0.23.3":
        assert app.segments is None
        return

    opener = native.USER_SP_TOKEN
    assert app.segments is not None and app.segments.opener == opener
    prompt = f" \t日本語é{opener}{opener}🙂\n"
    protection = app.template.literals
    expected = []
    for value in (trusted(prompt), OriginText(prompt), trusted(prompt)):
        text = RenderedPrompt(value, protection.literals)
        whole = app.template.encode(app.tok, text)
        assert app.template.encode(app.tok, text, segments=app.segments) == whole
        for segments in (app.segments, None):                 # compact: the same ids as one array('i')
            packed = app.template.encode(app.tok, text, segments=segments, compact=True)
            assert type(packed) is array and packed.typecode == "i" and packed.tolist() == whole
        expected.append(whole)
    assert expected[0] == expected[2] != expected[1]

    body = {"messages": [{"role": "system", "content": "Read the excerpt."},
                         {"role": "user", "content": f"Literal text {opener} and a line break.\n"}],
            "tools": strict_tools(), "max_tokens": 8}
    prepared = app.prepare_for_count(body, True)
    try:
        text = app.template.render(body["messages"], tools=body["tools"], enable_thinking=True)
        assert prepared.prompt == app.template.encode(app.tok, text)
    finally:
        prepared.close()

    for crossing in (AddedToken("User", normalized=False), AddedToken(opener + "tail", normalized=True)):
        alternate = deepcopy(tok)
        alternate.add_tokens([crossing])
        alternate.save(path)
        assert app_for(model_dir).segments is None

    alternate = deepcopy(tok)
    alternate.add_special_tokens([AddedToken(opener, special=True, normalized=False)])
    alternate.save(path)
    raw = app_for(model_dir)
    assert raw.segments is not None and raw.segments.opener == opener

    tok.model.dropout = 0.25
    tok.save(path)
    assert app_for(model_dir).segments is None


def test_native_cuda_tokenize_exposes_exact_count_and_deepseek_render_metadata(model_dir):
    from http.client import HTTPConnection
    from threading import Thread

    from providerone.cuda.http import make_handler
    from providerone.server.http import Server

    app = app_for(model_dir, default_thinking=True, aliases=("alias",))
    body = {"model": "alias", "messages": [{"role": "user", "content": "Paris weather?"}],
            "chat_template_kwargs": {"enable_thinking": False}}
    prepared = app.prepare_for_count(body, True)
    try:
        result = app.tokenize({**body, "return_prompt": True})
        assert (result["count"], result["tokens"]) == (len(prepared.prompt), prepared.prompt)
        assert result["prompt"] == app.tok.decode(prepared.prompt, skip_special_tokens=False)
    finally:
        prepared.close()
    assert result["model"] == "alias"
    assert result["context_length"] == result["max_model_len"] == 65536
    assert result["harness_tokenizer_version"] == 1
    assert result["chat_template_sha256"] == app.template.provenance()["sha256"]
    assert result["capabilities"]["thinking_control"]["keyword"] == "enable_thinking"
    assert result["capabilities"]["reasoning_replay_field"] == "reasoning_content"
    assert result["capabilities"]["preserve_reasoning"] is True
    count = app.tokenize({**body, "return_tokens": False})
    assert count["count"] == result["count"] and "tokens" not in count and "prompt" not in count
    raw = app.tokenize({"prompt": "Paris"})
    assert set(raw) == {"count", "tokens", "max_model_len"}
    for flag in ("return_tokens", "return_prompt"):
        with pytest.raises(RequestError, match=f"{flag} must be a boolean"):
            app.tokenize({**body, flag: 1})
    with Server(("127.0.0.1", 0), make_handler(app)) as listener:
        server = Thread(target=listener.serve_forever)
        server.start()
        client = HTTPConnection(*listener.server_address, timeout=2)
        try:
            payload = json.dumps({**body, "return_tokens": False})
            client.request("POST", "/v1/tokenize", payload, {"Content-Type": "application/json"})
            response = client.getresponse()
            assert response.status == 200 and json.load(response) == count
        finally:
            client.close()
            listener.shutdown()
            server.join()
    assert not app.engine.prompts


def test_v41_sampling_defaults_apply_to_plain_tools_and_raw_requests(model_dir):
    from providerone.engine.exact_sampling import Sampling

    app = app_for(model_dir)
    body = {"messages": [{"role": "user", "content": "Paris weather?"}], "seed": 7}
    for fields in ({}, {"tools": []}, {"tools": TOOLS}, {"tools": TOOLS, "tool_choice": "none"},
                   {"tools": TOOLS, "temperature": None, "top_p": None}):
        prepared = app.prepare({**body, **fields}, True)       # generation: a count carries no sampling
        try:
            assert prepared.sampling == Sampling(7, 1.0, 0, 1.0)
        finally:
            prepared.close()
    prepared = app.prepare({"prompt": "Paris weather?", "seed": 7}, False)
    try:
        assert prepared.sampling == Sampling(7, 1.0, 0, 1.0)
    finally:
        prepared.close()


def test_v41_sampling_preserves_checkpoint_launch_and_request_priority(model_dir):
    from providerone.cli import _sampling_defaults, build_parser
    from providerone.engine.exact_sampling import Sampling

    body = {"messages": [{"role": "user", "content": "Paris weather?"}], "tools": TOOLS, "seed": 7}

    def configured(config, *flags):
        (model_dir / "generation_config.json").write_text(json.dumps(config))
        args = build_parser().parse_args(["serve", str(model_dir), *flags])
        return app_for(model_dir, sampling=_sampling_defaults(args, model_dir))

    def sampling(app, **overrides):
        prepared = app.prepare({**body, **overrides}, True)
        try:
            return prepared.sampling
        finally:
            prepared.close()

    assert sampling(configured({"temperature": 0.7})) == Sampling(7, 0.7, 0, 1.0)
    assert sampling(configured({"top_p": 0.82})) == Sampling(7, 1.0, 0, 0.82)
    assert sampling(configured({"do_sample": False, "temperature": 1.0, "top_p": 0.82})) is None
    launch = configured({"do_sample": False, "top_p": 0.82, "top_k": 17},
                        "--temperature", "0.6", "--top-p", "0.89")
    assert sampling(launch) == Sampling(7, 0.6, 17, 0.89)
    assert sampling(launch, temperature=0.3, top_p=1.0, top_k=0) == Sampling(7, 0.3, 0, 1.0)
    assert sampling(launch, temperature=0) is None
    assert sampling(launch, top_p=0) is None


def test_v41_replay_metadata_retains_both_routes_without_changing_official_prompts(model_dir):
    app = app_for(model_dir, default_thinking=True)
    older, current = "reasoning from the first turn", "reasoning for the current tool call"
    messages = [
        {"role": "user", "content": "First question."},
        {"role": "assistant", "content": "First answer.", "reasoning_content": older},
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [CALL], "reasoning_content": current},
        {"role": "tool", "content": "sunny", "tool_call_id": "c1"},
    ]
    for advertised in (False, True):
        body = {"messages": messages, "return_prompt": True, "return_tokens": False}
        reference = messages
        if advertised:
            body["tools"] = TOOLS
            reference = [{"role": "system", "content": "", "tools": SHOWN}, *messages]
        expected = native.encode_messages(reference, thinking_mode="thinking")
        results = app.tokenize(body)
        assert results["prompt"] == expected
        assert current in expected and (older in expected) is advertised
        assert results["capabilities"]["reasoning_replay_field"] == "reasoning_content"
        assert results["capabilities"]["preserve_reasoning"] is True
    assert not app.engine.prompts


@pytest.mark.parametrize("thinking", [False, True])
def test_tools_tool_history_and_late_system_render_as_the_encoder_does(model_dir, thinking):
    app = app_for(model_dir)
    messages = [{"role": "developer", "content": "Rules."}, {"role": "user", "content": "Weather <｜User｜>?"},
                {"role": "assistant", "content": None, "reasoning_content": "need a tool", "tool_calls": [CALL]},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
                {"role": "system", "content": "late note"}, {"role": "user", "content": "And tomorrow?"}]
    body = {"messages": messages, "tools": TOOLS, "chat_template_kwargs": {"thinking": thinking}}
    expected = render([{**messages[0], "role": "system"}, *messages[1:]], tools=TOOLS, thinking=thinking)
    assert prompt_text(app, body) == expected
    # tools join the existing first system message (DeepSeek's load_cases), not a separate one
    assert expected.startswith(native.bos_token + native.SYSTEM_SP_TOKEN + ("Reasoning Effort: 75" if thinking else
                                                                             "Rules.\n\n## Tools"))
    assert expected.count(native.SYSTEM_SP_TOKEN) == 2                       # the first system message and the late one
    # request text spelling a control token stays text: only the encoder's own controls are control ids
    ids = app.prepare_for_count(body, True).prompt
    assert ids.count(app.tok.token_to_id(native.USER_SP_TOKEN)) == expected.count(native.USER_SP_TOKEN) - 1


def test_a_requested_reply_format_is_shown_to_the_model_and_measured(model_dir):
    """The prompt states ``response_format`` as DeepSeek's encoder does; extensions that only constrain do not."""
    pytest.importorskip("xgrammar")
    from providerone.cuda.server import App
    from providerone.token_metadata import load_tokenizer

    app = App(Structured(load_tokenizer(model_dir), '{"code": "ok"}'), model_dir, "ds41")
    schema = {"type": "object", "properties": {"code": {"type": "string", "enum": ["ok", "duplicate"]}},
              "required": ["code"], "additionalProperties": False}
    chat = {"messages": [{"role": "system", "content": "Review it."}, {"role": "user", "content": "Go"}], "max_tokens": 64}
    plain = prompt_text(app, chat)
    title = "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n"
    for wanted, shown in (({"type": "json_schema", "json_schema": {"name": "r", "strict": True, "schema": schema}}, schema),
                          ({"type": "json_schema", "json_schema": {"name": "r", "schema": json.dumps(schema)}}, schema),
                          ({"type": "json_object"}, {"type": "json_object"})):
        body = {**chat, "response_format": wanted}
        expected = plain.replace("Review it.", "Review it." + title + json.dumps(shown))
        assert prompt_text(app, body) == expected
        assert app.tokenize({**body, "return_prompt": True})["prompt"] == expected
        assert json.loads(app.run(body, True, lambda d: True)["content"]) == {"code": "ok"}
        assert app.tok.decode(app.engine.prompts[-1], skip_special_tokens=False) == expected
    for same in ({"response_format": {"type": "text"}}, {"response_format": None}, {"guided_json": schema},
                 {"structured_outputs": {"json": schema}}, {"chat_template_kwargs": {"response_format": schema}}):
        assert prompt_text(app, {**chat, **same}) == plain


def test_messages_and_responses_requests_show_the_model_their_format_and_instructions(model_dir):
    """Both APIs reach the prompt a chat request does: the format on the first system message, instructions in turn."""
    pytest.importorskip("xgrammar")
    from providerone.cuda.server import App
    from providerone.server import anthropic_translate, responses_translate
    from providerone.server.responses import Store
    from providerone.token_metadata import load_tokenizer

    app = App(Structured(load_tokenizer(model_dir)), model_dir, "ds41")
    schema = {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"], "additionalProperties": False}

    def expected(*system):
        return native.encode_messages([{"role": "system", "content": text} for text in system]
                                      + [{"role": "user", "content": "Go"}], thinking_mode="chat").replace(
            system[0], system[0] + "\n\n" + native.response_format_template.format(schema=json.dumps(schema)))

    messages = anthropic_translate.translate({
        "model": "m", "max_tokens": 8, "system": [{"type": "text", "text": "One."}, {"type": "text", "text": "Two."}],
        "messages": [{"role": "user", "content": "Go"}], "output_config": {"format": {"type": "json_schema", "schema": schema}}})
    assert prompt_text(app, messages) == expected("One.\n\nTwo.")
    responses = responses_translate.translate({
        "model": "m", "instructions": "One.", "input": [{"role": "developer", "content": "Two."}, {"role": "user", "content": "Go"}],
        "text": {"format": {"type": "json_schema", "name": "r", "schema": schema}}}, Store())
    assert prompt_text(app, responses.chat) == expected("One.", "Two.")


def test_leading_instructions_stay_separate_turns_after_the_tools(model_dir):
    """A client's second, changing instruction follows the tool schemas, so the prefix before it stays reusable."""
    app = app_for(model_dir)
    def body(second):
        return {"messages": [{"role": "system", "content": [{"type": "text", "text": "One."}, {"type": "text", "text": "Two."}]},
                             {"role": "developer", "content": second}, {"role": "user", "content": "Go"}], "tools": TOOLS}
    a, b = (prompt_text(app, body(second)) for second in ("Today is Monday.", "It is Tuesday."))
    assert a == native.encode_messages([{"role": "system", "content": "One.\n\nTwo.", "tools": SHOWN},
                                        {"role": "system", "content": "Today is Monday."},
                                        {"role": "user", "content": "Go"}], thinking_mode="chat")
    shared = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    assert "You MUST strictly follow the above defined tool name" in a[:shared]


def test_images_and_template_overrides_are_refused(model_dir):
    from providerone.families.deepseek_v4 import cuda_chat_template

    app = app_for(model_dir)
    with pytest.raises(RequestError):
        prompt_text(app, {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]})
    with pytest.raises(ValueError, match="drop --chat-template"):
        cuda_chat_template(model_dir, template_file=str(model_dir / "chat_template.jinja"))


def test_dsml_blocks_parse_as_deepseeks_parser_reads_them():
    assert serving_v41.decode_block(BLOCK) == EXPECTED
    # the encoder's own rendering of a call round trips
    text = render([{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [CALL]}],
                  tools=TOOLS[:1])
    block = text[text.rindex("<｜DSML｜ calls>"):text.rindex("</｜DSML｜ calls>") + len("</｜DSML｜ calls>")]
    assert serving_v41.decode_block(block) == [("weather", {"city": "Paris", "days": 3})]
    for bad in (BLOCK.replace('string="false">3', 'string="false">three'),          # not JSON
                BLOCK.replace('parameter>\n<｜DSML｜ parameter name="days"', 'parameter> <｜DSML｜ parameter name="days"'),  # framing
                BLOCK.replace('name="days"', 'name="city"'),                       # duplicate parameter
                BLOCK.replace('string="false">3', 'string="false">NaN'),
                '<｜DSML｜ calls>\n</｜DSML｜ calls>'):
        assert serving_v41.decode_block(bad) is None
    content, calls = serving_v41.parse("Checking.\n\n" + BLOCK, TOOLS)
    assert content == "Checking." and [(c["function"]["name"], json.loads(c["function"]["arguments"]))
                                       for c in calls] == EXPECTED
    [_, read] = serving_v41.parse(BLOCK, TOOLS[:1])[1]                            # an unoffered tool is a call as written
    assert read["function"]["name"] == "files::read" and "namespace" not in read
    assert len(serving_v41.parse(BLOCK, TOOLS, max_calls=1)[1]) == 1


def reassemble(deltas):
    calls = []
    for delta in deltas:
        for part in delta.get("tool_calls", ()):
            if part["index"] == len(calls):
                calls.append({"name": part["function"]["name"], "arguments": ""})
            calls[part["index"]]["arguments"] += part["function"].get("arguments", "")
    return [(c["name"], json.loads(c["arguments"])) for c in calls]


@pytest.mark.parametrize("step", [1, 2, 3, 7, 1000])
def test_replies_split_reasoning_content_and_calls_streamed_or_not(model_dir, step):
    reply = "need the weather</think>Checking.\n\n" + BLOCK
    body = {"messages": [{"role": "user", "content": "Weather?"}], "tools": TOOLS, "max_tokens": 4096}
    finals = {}
    for stream in (False, True):
        app = app_for(model_dir, reply, step, default_thinking=True)
        deltas = []
        result = app.run({**body, "stream": stream}, True, lambda d: deltas.append(d) or True)
        assert app.engine.prompts[0][-1] == app.tok.token_to_id("<think>")
        streamed = [*deltas, result["final"]] if stream else []
        reasoning = "".join(d.get("reasoning_content", "") for d in streamed if d) if stream else result["reasoning"]
        content = "".join(d.get("content", "") for d in streamed if d) if stream else result["content"]
        assert reasoning == "need the weather" and content.strip() == "Checking."
        assert "DSML" not in content and result["finish"] == "tool_calls"
        finals[stream] = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in result["calls"]]
        if stream:
            assert reassemble(deltas) == EXPECTED and result["calls_streamed"] == 2
    assert finals[False] == finals[True] == EXPECTED


def test_a_served_reply_is_recalled_by_the_digest_its_prepare_carried(model_dir):
    from providerone.families.deepseek_v4.serving_v41 import ReasoningMemory
    from providerone.server.messages import normalize_messages

    app = app_for(model_dir, "need the weather</think>Checking.\n\n" + BLOCK, default_thinking=True)
    body = {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather?"}],
            "tools": TOOLS, "max_tokens": 4096}
    prepared = app.prepare(body, True)
    assert prepared.conversation == ReasoningMemory.conversation(
        normalize_messages(body["messages"], allow_images=True, preserve_text_parts=True))
    assert app.prepare_for_count(body, True).conversation is None             # counting remembers nothing
    result = app.run(body, True, lambda d: True, prepared=prepared)
    assert result["reasoning"] == "need the weather"
    follow = [*body["messages"], {"role": "assistant", "content": result["content"], "tool_calls": result["calls"]},
              {"role": "tool", "tool_call_id": result["calls"][0]["id"], "content": "Sunny"}]
    assert "need the weather" in prompt_text(app, {**body, "messages": follow})


def test_a_chat_reuses_its_tokenize_prompt_only_for_the_identical_render(model_dir):
    from providerone.cuda.prompt_reuse import PromptReuse

    app = app_for(model_dir, "need the weather</think>Checking.\n\n" + BLOCK, default_thinking=True)
    fresh = app_for(model_dir, default_thinking=True)
    fresh._prompt_reuse = PromptReuse(0)                                       # keeps nothing: every prepare renders
    body = {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather?"}],
            "tools": TOOLS, "max_tokens": 4096}
    counted = app.tokenize({"messages": body["messages"], "tools": TOOLS})["tokens"]
    prepared = app.prepare(body, True)
    want = fresh.prepare(body, True)
    assert app._prompt_reuse.stats() == {"hits": 1, "misses": 1, "entries": 1, "continued": 0, "starts": 0,
                                         "start_tokens": 0}        # this tokenizer does not split at the reply prefix
    assert prepared.prompt == counted == want.prompt and prepared.conversation == want.conversation is not None
    prepared.prompt.append(0)                                                   # each hit owns its list
    assert app.prepare(body, True).prompt == want.prompt
    # every input of the render is in the key: each variant renders afresh and matches an uncached prepare
    variants = [{**body, "messages": [*body["messages"], {"role": "user", "content": "And tomorrow?"}]},
                {**body, "tools": TOOLS[:1]}, {**body, "tool_choice": "none"},
                {**body, "chat_template_kwargs": {"thinking": False}}, {**body, "reasoning_effort": "max"},
                {**body, "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": 1}]}]
    for variant in variants:
        hits = app._prompt_reuse.hits
        try:
            got = app.prepare(variant, True).prompt
        except RequestError as exc:
            with pytest.raises(RequestError, match=re.escape(str(exc))):
                fresh.prepare(variant, True)
        else:
            assert got == fresh.prepare(variant, True).prompt
        assert app._prompt_reuse.hits == hits
    no_prompt = app.tokenize({"messages": body["messages"], "tools": TOOLS, "add_generation_prompt": False})
    assert no_prompt["tokens"] == fresh.tokenize({"messages": body["messages"], "tools": TOOLS,
                                                  "add_generation_prompt": False})["tokens"] != counted
    # a remembered reply changes what the next render recalls: the prompt counted before it is not reused
    result = app.run(body, True, lambda d: True, prepared=app.prepare(body, True))
    follow = {**body, "messages": [*body["messages"], {"role": "assistant", "content": result["content"],
                                                       "tool_calls": result["calls"]},
                                   {"role": "tool", "tool_call_id": result["calls"][0]["id"], "content": "Sunny"}]}
    other = app_for(model_dir, default_thinking=True)                         # has not seen that reply
    before = other.tokenize(follow)["tokens"]
    other.template.remember_reply(body["messages"], result["content"], result["calls"], "need the weather")
    hits = other._prompt_reuse.hits
    after = other.prepare(follow, True).prompt
    assert other._prompt_reuse.hits == hits and after != before
    assert after == app.prepare(follow, True).prompt                           # as the app that served the reply
    assert "need the weather" in other.tok.decode(after, skip_special_tokens=False)
    assert "need the weather" not in other.tok.decode(before, skip_special_tokens=False)
    assert other.prepare(follow, True).prompt == after and other._prompt_reuse.hits == hits + 1


def test_a_cut_or_malformed_block_is_no_call(model_dir):
    body = {"messages": [{"role": "user", "content": "Weather?"}], "tools": TOOLS, "max_tokens": 4096, "stream": True}
    cut = BLOCK[:BLOCK.index("</｜DSML｜ invoke>")]
    app = app_for(model_dir, "Checking.\n\n" + cut, 3)
    app.engine.eos = ()                                                         # the reply runs out of tokens
    deltas = []
    result = app.run({**body, "max_tokens": len(app.tok.encode("Checking.\n\n" + cut).ids)}, True,
                     lambda d: deltas.append(d) or True)
    assert not result["calls"] and not reassemble(deltas) and result["finish"] == "length"
    bad = BLOCK.replace('string="false">3', 'string="false">three')
    app = app_for(model_dir, bad, 2)
    result = app.run(body, True, lambda d: True)
    assert not result["calls"] and result["finish"] == "stop" and "invoke" in result["content"]


def test_multipart_tool_results_match_official_prompt_and_do_not_mutate_history(model_dir):
    from copy import deepcopy

    app = app_for(model_dir, default_thinking=True)
    second = {**CALL, "id": "c2"}
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "First"}, {"type": "text", "text": "Second"}]},
        {"role": "assistant", "content": "", "tool_calls": [CALL, second], "reasoning_content": "Check both."},
        {"role": "tool", "tool_call_id": "c2", "content": "Gamma"},
        {"role": "tool", "tool_call_id": "c1", "content": [
            {"type": "text", "text": "Alpha"}, {"type": "text", "text": "Beta"}]},
    ]
    original = deepcopy(messages)
    expected = native.encode_messages([{"role": "system", "content": "", "tools": SHOWN}, *messages],
                                      thinking_mode="thinking")
    assert "First\n\nSecond" in expected
    assert "<tool_result>Alpha\n\nBeta</tool_result>\n\n<tool_result>Gamma</tool_result>" in expected
    assert prompt_text(app, {"messages": messages, "tools": TOOLS}) == expected
    assert messages == original


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("prefix", ['Unclosed quote: ".', "Unclosed fence:\n```text\nexample"])
@pytest.mark.parametrize("step", [1, 19, 1000])
def test_generated_dsml_controls_survive_unmatched_prose(model_dir, thinking, prefix, step):
    reply = prefix + ("</think>" if thinking else "") + "\n\n" + BLOCK
    official = native.parse_message_from_completion_text(reply + native.eos_token, "thinking" if thinking else "chat")
    assert len(official["tool_calls"]) == len(EXPECTED)
    body = {"messages": [{"role": "user", "content": "Weather?"}], "tools": TOOLS, "max_tokens": 4096}
    for stream in (False, True):
        app = app_for(model_dir, reply, step, default_thinking=thinking)
        deltas = []
        result = app.run({**body, "stream": stream}, True, lambda d: deltas.append(d) or True)
        assert result["finish"] == "tool_calls"
        assert result["reasoning"] == official["reasoning_content"]
        assert result["content"] == official["content"]
        if stream:
            assert reassemble(deltas) == EXPECTED
            actual = [*deltas, result["final"]]
            assert "".join(d.get("reasoning_content", "") for d in actual if d) == official["reasoning_content"]
            assert "".join(d.get("content", "") for d in actual if d).strip() == official["content"]


@pytest.mark.parametrize("stream", [False, True])
def test_plain_token_spelling_cannot_become_thinking_or_dsml_control(model_dir, stream):
    from providerone.server.prompt_literals import RenderedPrompt
    from providerone.server.prompt_origin import OriginText

    app = app_for(model_dir, step=1, default_thinking=True)
    literal = 'The text says </think>, and this is literal:\n\n' + BLOCK
    ids = app.template.encode(app.tok, RenderedPrompt(OriginText(literal), app.template.literals.literals))
    assert app.tok.decode(ids, skip_special_tokens=False) == literal
    assert not set(ids).intersection(app.tok.token_to_id(text) for text in ("</think>", native.dsml_token))
    app.engine.reply = [*ids, *app.tok.encode("</think>Finished.", add_special_tokens=False).ids]
    deltas = []
    result = app.run({"messages": [{"role": "user", "content": "Show literal text."}], "tools": TOOLS,
                      "max_tokens": 4096, "stream": stream}, True, lambda d: deltas.append(d) or True)
    assert (result["reasoning"], result["content"], result["calls"], result["finish"]) == (literal, "Finished.", None, "stop")
    assert not reassemble(deltas)


@pytest.mark.parametrize("explicit", ["tool", "function"])
def test_explicit_namespaces_keep_offered_identity_and_replay(model_dir, explicit):
    from copy import deepcopy

    tool = {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
    (tool if explicit == "tool" else tool["function"])["namespace"] = "files"
    block = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="files::read">\n\n'
             '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
    reference = native.parse_message_from_completion_text("\n\n" + block + native.eos_token, "chat")
    [expected] = reference["tool_calls"]
    body = {"messages": [{"role": "user", "content": "Read."}], "tools": [tool], "max_tokens": 4096}
    for stream in (False, True):
        app = app_for(model_dir, block, step=1)
        counted = app.prepare_for_count({**body, "tool_choice": {
            "type": "function", "function": {"name": "files::read"}}}, True)
        try:
            assert counted.tools == [tool]
        finally:
            counted.close()
        deltas = []
        result = app.run({**body, "stream": stream}, True, lambda d: deltas.append(d) or True)
        [call] = result["calls"]
        assert call["namespace"] == expected["namespace"] and call["function"]["name"] == expected["function"]["name"]
        assert json.loads(call["function"]["arguments"]) == json.loads(expected["function"]["arguments"])
        if stream:
            [head] = [part for delta in deltas if delta for part in delta.get("tool_calls", ()) if "id" in part]
            assert (head["namespace"], head["function"]["name"]) == ("files", "read")
        history = [*body["messages"], {"role": "assistant", "content": "", "tool_calls": [call]},
                   {"role": "tool", "tool_call_id": call["id"], "content": "Found."}]
        assert block in prompt_text(app, {**body, "messages": history})
    wrong = deepcopy(tool)
    (wrong if explicit == "tool" else wrong["function"])["namespace"] = "other"
    [other] = serving_v41.parse(block, [wrong])[1]            # another namespace's tool is not this one: as written
    assert other["function"]["name"] == "files::read" and "namespace" not in other
    assert serving_v41.unoffered([other], [wrong]) == 1 and serving_v41.unoffered([other], [tool]) == 0


def test_strict_tool_plan_compiles_and_reads_qualified_invocations():
    from providerone.families.deepseek_v4.strict_tools_v41 import Plan

    tool = {"type": "function", "namespace": {"name": "files"}, "function": {"name": "read", "strict": True,
            "parameters": {"type": "object", "additionalProperties": False}}}
    plan = Plan([tool], required=True, parallel=False)
    assert any('name="files::read"' in head for head in plan.thinking_headers)
    block = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="files::read">\n\n'
             '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
    _, calls, complete = plan.parse_finished(block)
    assert complete and len(calls) == 1
    assert calls[0]["namespace"] == "files" and calls[0]["function"]["name"] == "read"
    [head] = [part for delta in plan.reader().feed(block) for part in delta["tool_calls"] if "id" in part]
    assert (head["namespace"], head["function"]["name"]) == ("files", "read")


def test_plain_dsml_spelling_is_visible_and_never_calls_tools(model_dir):
    from providerone.server.prompt_literals import RenderedPrompt
    from providerone.server.prompt_origin import OriginText

    app = app_for(model_dir, step=1)
    literal = "Here is the notation.\n\n" + BLOCK
    app.engine.reply = app.template.encode(app.tok, RenderedPrompt(OriginText(literal), app.template.literals.literals))
    assert app.tok.token_to_id(native.dsml_token) not in app.engine.reply
    streamed = []
    result = app.run({"messages": [{"role": "user", "content": "Show literal text."}], "tools": TOOLS,
                      "max_tokens": 4096, "stream": True}, True, lambda d: streamed.append(d) or True)
    assert (result["content"], result["calls"], result["finish"]) == (literal, None, "stop")
    assert "".join(d.get("content", "") for d in [*streamed, result["final"]] if d) == literal
    assert not reassemble(streamed)


def test_ordinary_spelling_of_dsml_closer_cannot_complete_a_call(model_dir):
    from providerone.server.prompt_literals import RenderedPrompt
    from providerone.server.prompt_origin import OriginText

    app = app_for(model_dir, step=1)
    head = app.tok.encode(BLOCK[:-len(serving_v41.CLOSER)], add_special_tokens=False).ids
    close = app.template.encode(app.tok, RenderedPrompt(OriginText(serving_v41.CLOSER), app.template.literals.literals))
    assert app.tok.token_to_id(native.dsml_token) in head and app.tok.token_to_id(native.dsml_token) not in close
    app.engine.reply = [*head, *close]
    seen = []
    result = app.run({"messages": [{"role": "user", "content": "Check the closer."}], "tools": TOOLS,
                      "max_tokens": 4096, "stream": True}, True, lambda d: seen.append(d) or True)
    assert not result["calls"] and result["finish"] == "stop"
    assert not reassemble(seen)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("index", [1, 2, 3, 6])
def test_dsml_inner_delimiters_require_generated_tokens(model_dir, stream, index):
    from providerone.server.prompt_literals import RenderedPrompt
    from providerone.server.prompt_origin import OriginText

    app = app_for(model_dir, step=1)
    marker = native.dsml_token
    parts = BLOCK.split(marker)
    prefix, suffix = marker.join(parts[:index + 1]), marker.join(parts[index + 1:])
    literal = app.template.encode(app.tok, RenderedPrompt(OriginText(marker), app.template.literals.literals))
    ids = [*app.tok.encode(prefix, add_special_tokens=False).ids, *literal,
           *app.tok.encode(suffix, add_special_tokens=False).ids]
    assert app.tok.decode(ids, skip_special_tokens=False) == BLOCK
    marker_id = app.tok.token_to_id(marker)
    assert marker_id not in literal and ids.count(marker_id) == BLOCK.count(marker) - 1
    app.engine.reply = ids
    seen = []
    result = app.run({"messages": [{"role": "user", "content": "Show the tool notation."}], "tools": TOOLS,
                      "max_tokens": 4096, "stream": stream}, True, lambda d: seen.append(d) or True)
    assert (result["content"], result["calls"], result["finish"]) == (BLOCK, None, "stop")
    assert not reassemble(seen)


@pytest.mark.parametrize("stream", [False, True])
def test_plain_inner_delimiter_spellings_remain_exact_argument_data(model_dir, stream):
    from providerone.server.prompt_literals import RenderedPrompt
    from providerone.server.prompt_origin import OriginText

    value = "Literal </｜DSML｜ parameter> and <｜DSML｜ invoke> examples."
    app = app_for(model_dir, step=1)
    prefix, suffix = BLOCK.split('Paris "<b>"')
    literal = app.template.encode(app.tok, RenderedPrompt(OriginText(value), app.template.literals.literals))
    assert app.tok.token_to_id(native.dsml_token) not in literal
    app.engine.reply = [*app.tok.encode(prefix, add_special_tokens=False).ids, *literal,
                        *app.tok.encode(suffix, add_special_tokens=False).ids]
    seen = []
    result = app.run({"messages": [{"role": "user", "content": "Look up a literal."}], "tools": TOOLS,
                      "max_tokens": 4096, "stream": stream}, True, lambda d: seen.append(d) or True)
    expected = [("weather", {"city": value, "days": 3}), EXPECTED[1]]
    assert result["finish"] == "tool_calls"
    assert [(call["function"]["name"], json.loads(call["function"]["arguments"])) for call in result["calls"]] == expected
    if stream:
        assert reassemble(seen) == expected


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("value", [BLOCK, "Docs:\n```\n" + BLOCK + "\n", "</｜DSML｜ calls>", 'an "open <｜DSML｜ calls> quote'])
def test_a_value_spelling_a_whole_block_does_not_end_the_call(model_dir, stream, value):
    """A call that writes DSML documentation: its value's tags are ordinary tokens, its own are generated."""
    from providerone.server.prompt_literals import RenderedPrompt
    from providerone.server.prompt_origin import OriginText

    app = app_for(model_dir, step=1)
    prefix, suffix = BLOCK.split('Paris "<b>"')
    literal = app.template.encode(app.tok, RenderedPrompt(OriginText(value), app.template.literals.literals))
    app.engine.reply = [*app.tok.encode("Writing.\n\n" + prefix, add_special_tokens=False).ids, *literal,
                        *app.tok.encode(suffix, add_special_tokens=False).ids]
    seen = []
    result = app.run({"messages": [{"role": "user", "content": "Document the format."}], "tools": TOOLS,
                      "max_tokens": 4096, "stream": stream}, True, lambda d: seen.append(d) or True)
    expected = [("weather", {"city": value, "days": 3}), EXPECTED[1]]
    assert (result["finish"], result["content"]) == ("tool_calls", "Writing.")
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in result["calls"]] == expected
    if stream:
        assert reassemble(seen) == expected
        assert "".join(d.get("content", "") for d in [*seen, result["final"]] if d).strip() == "Writing."


@pytest.mark.parametrize("stream", [False, True])
def test_completed_fenced_example_with_real_token_ids_remains_text(model_dir, stream):
    example = "Example:\n```text\n\n" + BLOCK + "\n```"
    app = app_for(model_dir, example, step=1)
    assert app.tok.token_to_id(native.dsml_token) in app.tok.encode(example, add_special_tokens=False).ids
    deltas = []
    result = app.run({"messages": [{"role": "user", "content": "Show a DSML example."}], "tools": TOOLS,
                      "max_tokens": 4096, "stream": stream}, True, lambda d: deltas.append(d) or True)
    assert (result["content"], result["calls"], result["finish"]) == (example, None, "stop")
    assert not reassemble(deltas)
    if stream:
        assert "".join(d.get("content", "") for d in [*deltas, result["final"]] if d) == example


@pytest.mark.parametrize("blanks", [" ", "", "\n\n", "\n  ", " \n", "\r\n"])
@pytest.mark.parametrize("step", [1, 1000])
def test_blanks_between_generated_tags_do_not_lose_a_call(model_dir, blanks, step):
    """A sampled reply may write other blanks than the one newline DeepSeek's parser reads between two tags."""
    reply = re.sub(r">\n+(?=</?｜DSML｜ )", lambda _: ">" + blanks, BLOCK)
    assert reply != BLOCK
    for stream in (False, True):
        app = app_for(model_dir, reply, step)
        deltas = []
        result = app.run({"messages": [{"role": "user", "content": "Weather?"}], "tools": TOOLS, "max_tokens": 4096,
                          "stream": stream}, True, lambda d: deltas.append(d) or True)
        assert (result["finish"], result["content"]) == ("tool_calls", "")
        assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in result["calls"]] == EXPECTED
        if stream:
            assert reassemble(deltas) == EXPECTED


def test_generated_calls_keep_every_byte_of_their_values_under_any_framing():
    import random

    rng = random.Random(3)
    # \0DSML\0 stands for the marker spelled with ordinary tokens (same length, no generated position)
    spelled = BLOCK.replace("｜DSML｜", "\0DSML\0")
    bits = ['"', "'", "`", "```\n", "{", "[", "(", "\n", "  ", "> \n <", "it's", "\\", '\\"', "</parameter>", "~~~\n", "é",
            spelled, spelled[:60], "</\0DSML\0 calls>", "</\0DSML\0 parameter>"]
    prose = ["", "Now.\n", "The <｜DSML｜ calls> tag opens it.\n", "Fix `np.dstack( here.\n", 'The "weights call.\n', 'The "weights call.', "```python\nx\n"]
    tools = [{"type": "function", "function": {"name": "edit", "parameters": {"type": "object"}}}]
    for _ in range(400):
        values = {key: "".join(rng.choice(bits) for _ in range(rng.randrange(8))) for key in ("path", "old", "new")}
        def blank():
            return rng.choice(["\n", "\n", " ", "", "\n\n", "\n  "])
        lead = rng.choice(prose)
        text = (lead + "<｜DSML｜ calls>" + blank() + '<｜DSML｜ invoke name="edit">' + blank()
                + "".join(f'<｜DSML｜ parameter name="{key}" string="true">{value}</｜DSML｜ parameter>' + blank()
                          for key, value in values.items())
                + "</｜DSML｜ invoke>" + blank() + "</｜DSML｜ calls>")
        positions = tuple(m.start() for m in re.finditer(re.escape(native.dsml_token), text))
        content, calls = serving_v41.parse(text.replace("\0", "｜"), tools, positions=positions)
        assert content == lead.strip()
        assert [json.loads(c["function"]["arguments"]) for c in calls] == [
            {key: value.replace("\0", "｜") for key, value in values.items()}]


def test_a_value_with_a_generated_tag_inside_is_refused_not_reframed():
    """A closer spelled with ordinary tokens after that tag must not carry it, or the blanks around it, into a value."""
    text = BLOCK.replace('Paris "<b>"', "</｜DSML｜ invoke>  </｜DSML｜ parameter>  ")
    marks = [m.start() for m in re.finditer(re.escape(native.dsml_token), text)]
    del marks[4]                                       # the value's second tag
    assert serving_v41.parse(text, TOOLS, positions=tuple(marks)) == (text, None)


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("prefix", ['Unclosed quote: "x.', "Fix `np.dstack( here.", "```python\nx = 1"])
@pytest.mark.parametrize("gap", ["\n", ""])
def test_a_call_ending_the_reply_survives_unmatched_prose_without_a_blank_line(model_dir, thinking, prefix, gap):
    reply = ("Check.</think>" if thinking else "") + prefix + gap + BLOCK
    for stream in (False, True):
        app = app_for(model_dir, reply, 3, default_thinking=thinking)
        deltas = []
        result = app.run({"messages": [{"role": "user", "content": "Weather?"}], "tools": TOOLS, "max_tokens": 4096,
                          "stream": stream}, True, lambda d: deltas.append(d) or True)
        assert (result["finish"], result["content"]) == ("tool_calls", prefix)
        if stream:
            assert reassemble(deltas) == EXPECTED
            assert "".join(d.get("content", "") for d in [*deltas, result["final"]] if d).strip() == prefix


@pytest.mark.parametrize("example", ["Example:\n```text\n" + BLOCK + "\n```\n", "The `<｜DSML｜ calls>` tag "])
def test_quoted_examples_and_mentions_stay_text_and_stream_on(model_dir, example, capsys):
    """Generated tags in closed code are no call, and the words after them stream before the reply ends."""
    reply = example + "and then more prose follows here."
    app = app_for(model_dir, reply, step=1)
    assert app.tok.token_to_id(native.dsml_token) in app.tok.encode(reply, add_special_tokens=False).ids
    deltas = []
    result = app.run({"messages": [{"role": "user", "content": "Show the format."}], "tools": TOOLS,
                      "max_tokens": 4096, "stream": True}, True, lambda d: deltas.append(d) or True)
    assert (result["content"], result["calls"], result["finish"]) == (reply, None, "stop")
    streamed = "".join(d.get("content", "") for d in deltas if d)
    assert len(streamed) > len(example) and streamed + (result["final"] or {}).get("content", "") == reply
    assert "kept a tool-call block as text: quoted" in capsys.readouterr().out


OPENED = '<｜DSML｜ calls>\n<｜DSML｜ invoke name="weather">'


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("prefix", [f"A call starts with `{OPENED}`.\n\n", f"A call starts with `{OPENED}\n",
                                    "The tag `<｜DSML｜ calls>` opens \"one.\n"])
def test_a_quoted_start_of_a_block_does_not_swallow_the_call_after_it(model_dir, stream, prefix):
    app = app_for(model_dir, prefix + BLOCK, step=1)
    deltas = []
    result = app.run({"messages": [{"role": "user", "content": "Weather?"}], "tools": TOOLS, "max_tokens": 4096,
                      "stream": stream}, True, lambda d: deltas.append(d) or True)
    assert (result["finish"], result["content"]) == ("tool_calls", prefix.strip())
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in result["calls"]] == EXPECTED
    if stream:
        assert reassemble(deltas) == EXPECTED
        assert "".join(d.get("content", "") for d in [*deltas, result["final"]] if d).strip() == prefix.strip()


def test_a_quoted_start_of_a_block_after_a_call_leaves_the_reply_complete(model_dir):
    app = app_for(model_dir, BLOCK + f"\n\nThat was `{OPENED}` and its end.")
    result = app.run({"messages": [{"role": "user", "content": "Weather?"}], "tools": TOOLS, "max_tokens": 4096},
                     True, lambda d: True)
    assert (result["finish"], len(result["calls"])) == ("tool_calls", 2)


def test_a_quoted_mention_or_open_example_is_read_without_scanning_the_reply_after_it(monkeypatch):
    """``_call_end`` reads character by character: over long reasoning it would cost every streamed round."""
    monkeypatch.setattr("providerone.markup_lex._call_end", lambda *args, **kwargs: pytest.fail("scanned"))
    for quoted in ("`<｜DSML｜ calls>`", f"`{OPENED}`"):
        text = f"The tag {quoted} opens one. " + "More words. " * 20
        positions = tuple(m.start() for m in re.finditer(re.escape(native.dsml_token), text))
        controls = {native.dsml_token: positions, native.thinking_end_token: ()}
        held = serving_v41.reply_parts(text, thinking=True, finished=False, controls=controls)
        assert held == (text if quoted.endswith("calls>`") else text[:positions[0] - 1], "", ())
        assert serving_v41.parse(text, TOOLS, positions=positions) == (text.strip(), None)


def test_the_log_names_why_a_call_block_stayed_text_without_its_words(model_dir, capsys):
    def reason(text, *, tools=TOOLS, finished=True, literal=()):
        marks = [m.start() for m in re.finditer(re.escape(native.dsml_token), text)]
        return serving_v41.text_reason(text, tools, tuple(m for i, m in enumerate(marks) if i not in literal),
                                       finished=finished)

    assert reason(BLOCK, literal=range(99)) == "literal"
    assert reason(BLOCK[:-len(serving_v41.CLOSER)]) == "cut"
    assert reason("Fix `a.\n" + BLOCK[:-len(serving_v41.CLOSER)]) == "cut"
    assert reason("Fix `a.\n" + BLOCK, finished=False) == "cut"
    assert reason(BLOCK, literal=(1,)) == "malformed"
    assert reason(BLOCK, literal=(BLOCK.count(native.dsml_token) - 1,)) == "literal"
    assert reason("The <｜DSML｜ calls> tag. " + BLOCK, literal=(0,)) == "literal"
    assert reason("The `<｜DSML｜ calls>` tag. " + BLOCK) == "quoted"
    assert reason(BLOCK.replace("weather", "$SECRET")) == "placeholder"
    app = app_for(model_dir, BLOCK.replace("weather", "$SECRET"))
    app.run({"messages": [{"role": "user", "content": "Weather?"}], "tools": TOOLS, "max_tokens": 4096}, True,
            lambda d: True)
    [line] = [line for line in capsys.readouterr().out.splitlines() if "as text" in line]
    assert line.endswith("kept a tool-call block as text: placeholder") and "SECRET" not in line


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("parallel", [True, False])
def test_a_call_to_an_unoffered_tool_reaches_the_client_which_can_answer_it(model_dir, capsys, stream, parallel):
    """A model that writes ``create_file`` for ``file_create`` gets the client's error, not the end of its turn."""
    block = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="create_file">\n'
             '<｜DSML｜ parameter name="path" string="true">a.py</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>')
    app = app_for(model_dir, "write it</think>Writing.\n\n" + block, default_thinking=True)
    body = {"messages": [{"role": "user", "content": "Write a.py"}], "tools": TOOLS, "max_tokens": 4096}
    deltas = []
    result = app.run({**body, "stream": stream, "parallel_tool_calls": parallel}, True, lambda d: deltas.append(d) or True)
    [call] = result["calls"]
    assert (result["finish"], call["function"]["name"]) == ("tool_calls", "create_file")
    assert json.loads(call["function"]["arguments"]) == {"path": "a.py"}
    if stream and parallel:
        assert reassemble(deltas) == [("create_file", {"path": "a.py"})]
    else:
        assert result["content"] == "Writing."
    assert "DSML" not in "".join(d.get("content", "") for d in [*deltas, result["final"]] if d)
    [line] = [line for line in capsys.readouterr().out.splitlines() if "not offer" in line]
    assert line.endswith("called tools the request does not offer: 1") and "create_file" not in line
    # the client's answer: the next prompt continues the reply's own tokens
    app.run({**body, "messages": [*body["messages"], {"role": "assistant", "content": "Writing.",
                                                      "reasoning_content": "write it", "tool_calls": [call]},
                                  {"role": "tool", "tool_call_id": call["id"], "content": "unknown tool"}]},
            True, lambda d: True)
    first, second = app.engine.prompts
    replied = [*first, *app.tok.encode(app.engine.reply, add_special_tokens=False).ids]
    assert second[:len(replied)] == replied


@pytest.mark.parametrize("name", ["create_file", "files.create", "disk::create-file", "x" * 128])
def test_an_unoffered_name_a_client_could_define_streams_and_renders_back_as_written(model_dir, name):
    block = BLOCK.replace("weather", name)               # beside a call to an offered tool
    expected = [(name, EXPECTED[0][1]), EXPECTED[1]]
    marks = tuple(m.start() for m in re.finditer(re.escape(native.dsml_token), block))
    content, calls = serving_v41.parse(block, TOOLS, positions=marks)
    assert not content
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls] == expected
    assert reassemble(serving_v41.CallStreamer(TOOLS).feed(block, finished=True, positions=marks)) == expected
    history = [{"role": "user", "content": "Go"}, {"role": "assistant", "content": "", "tool_calls": calls},
               *({"role": "tool", "tool_call_id": call["id"], "content": "unknown tool"} for call in calls)]
    assert block in prompt_text(app_for(model_dir), {"messages": history, "tools": TOOLS})


@pytest.mark.parametrize("name", ["$TOOL_NAME", "...", "tool name", "a::b::c", "::read", "", "x" * 129, "outil\u00e9"])
def test_a_placeholder_name_is_not_a_call(name):
    block = BLOCK.replace("weather", name)
    marks = tuple(m.start() for m in re.finditer(re.escape(native.dsml_token), block))
    assert serving_v41.parse(block, TOOLS, positions=marks) == (block, None)
    assert not serving_v41.CallStreamer(TOOLS).feed(block, finished=True, positions=marks)


@pytest.mark.parametrize("stream", [False, True])
def test_a_tool_the_request_forbids_stays_text(model_dir, capsys, stream):
    """Responses ``allowed_tools``: the client has the tool it leaves out, so a call could run it."""
    from providerone.server.responses_translate import translate

    tools = [{"type": "function", "name": name, "parameters": {"type": "object"}} for name in ("look", "Delete_all")]
    chat = translate({"input": "Look.", "tools": tools, "stream": stream, "max_output_tokens": 4096, "tool_choice": {
        "type": "allowed_tools", "tools": [{"type": "function", "name": "look"}]}}, None).chat
    block = '<｜DSML｜ calls>\n<｜DSML｜ invoke name="{}">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'
    for name, calls in (("delete_all", False), ("look", True), ("remove_all", True)):
        app, deltas = app_for(model_dir, block.format(name)), []
        result = app.run(chat, True, lambda d: deltas.append(d) or True)
        shown = "".join(d.get("content", "") for d in [*deltas, result["final"]] if d) if stream else result["content"]
        assert (bool(result["calls"]), result["finish"]) == (calls, "tool_calls" if calls else "stop")
        assert shown == ("" if calls else block.format(name)) and bool(reassemble(deltas)) == (calls and stream)
    assert [line.rpartition(": ")[2] for line in capsys.readouterr().out.splitlines() if "as text" in line] == ["withheld"]


def test_a_quoted_example_with_an_unoffered_name_stays_text():
    text = "Write:\n\n```\n" + BLOCK.replace("weather", "tool_name") + "\n```"
    marks = tuple(m.start() for m in re.finditer(re.escape(native.dsml_token), text))
    assert serving_v41.parse(text, TOOLS, positions=marks) == (text, None)


def test_prose_recovery_waits_for_normal_end(model_dir):
    reply = 'Unclosed quote: ".\n\n' + BLOCK
    app = app_for(model_dir, reply, step=1, default_thinking=True)
    app.engine.eos = ()
    deltas = []
    result = app.run({"messages": [{"role": "user", "content": "Check the closer."}], "tools": TOOLS,
                      "max_tokens": len(app.tok.encode(reply, add_special_tokens=False).ids), "stream": True},
                     True, lambda d: deltas.append(d) or True)
    assert not result["calls"] and result["finish"] == "length"
    assert not reassemble(deltas)


@pytest.mark.parametrize("stream", [False, True])
def test_thinking_without_tools_does_not_recover_dsml_as_answer(model_dir, stream):
    thought = 'An unmatched quote: ".\n\n' + BLOCK
    app = app_for(model_dir, thought, step=1, default_thinking=True)
    assert app.tok.token_to_id(native.dsml_token) in app.tok.encode(thought, add_special_tokens=False).ids
    seen = []
    result = app.run({"messages": [{"role": "user", "content": "Think about the example."}],
                      "max_tokens": 4096, "stream": stream}, True, lambda d: seen.append(d) or True)
    assert (result["reasoning"], result["content"], result["calls"]) == (thought, "", None)
    assert not reassemble(seen)
    if stream:
        assert "".join(d.get("reasoning_content", "") for d in [*seen, result["final"]] if d) == thought

def strict_tools():
    weather, files = TOOLS
    function = weather["function"]
    parameters = {**function["parameters"], "required": ["city", "days"], "additionalProperties": False}
    return [{**weather, "function": {**function, "strict": True, "parameters": parameters}}, files]


def test_strict_dsml_grammar_keeps_parameter_types_and_call_choice():
    pytest.importorskip("xgrammar")
    from xgrammar import Grammar
    from xgrammar.testing import _is_grammar_accept_string

    from providerone.families.deepseek_v4.strict_tools_v41 import Plan

    def accepts(plan, text):
        return _is_grammar_accept_string(Grammar.from_structural_tag(plan.spec.text), text)

    tools = strict_tools()
    block = BLOCK[:BLOCK.index('<｜DSML｜ invoke name="files::read">')] + serving_v41.CLOSER
    plan = Plan(tools, required=True, parallel=False)
    assert accepts(plan, block)
    assert not accepts(plan, BLOCK)
    assert not accepts(plan, "A normal answer")
    assert not accepts(plan, block.replace('string="false">3', 'string="true">3'))
    assert not accepts(plan, block.replace('name="days"', 'name="unknown"'))
    assert not accepts(plan, block.replace('name="weather"', 'name="unoffered"'))
    assert not accepts(plan, "\n".join(line for line in block.splitlines() if 'name="days"' not in line))
    auto = Plan(tools, required=False, parallel=True)
    assert accepts(auto, "A normal answer")
    assert accepts(auto, "Checking.\n\n" + BLOCK)
    assert not accepts(Plan(tools, required=False, parallel=False), BLOCK + "\n" + block)


def test_strict_dsml_reader_preserves_json_source_and_holds_a_partial_block():
    pytest.importorskip("xgrammar")
    from xgrammar import Grammar
    from xgrammar.testing import _is_grammar_accept_string

    from providerone.families.deepseek_v4.strict_tools_v41 import Plan

    tools = strict_tools()
    loose = tools[1]["function"]["name"]
    value = '{"number":1.000000000000000000001,"huge":1e309,"marker":"</｜DSML｜ parameter>"}'
    block = BLOCK.replace('string="true">/tmp/a b.txt', 'string="false">' + value)
    plan = Plan(tools, required=False, parallel=True)
    assert _is_grammar_accept_string(Grammar.from_structural_tag(plan.spec.text), block)
    reader = plan.reader()
    prefix = block.removesuffix(serving_v41.CLOSER)
    for end in range(len(prefix) + 1):
        assert not reader.feed(prefix[:end])
    assert plan.parse_finished(prefix) == (prefix.strip(), None, False)
    deltas = reader.feed(block)
    assert [d["tool_calls"][0]["index"] for d in deltas] == [0, 0, 1, 1]
    assert reader.index == 1 and reader.streamed and reader.feed(block) == []
    content, calls, complete = plan.parse_finished(block)
    assert complete and content == ""
    assert calls[1]["function"] == {"name": loose, "arguments": '{"path":' + value + "}"}
    assert deltas[-1]["tool_calls"][0]["function"]["arguments"] == calls[1]["function"]["arguments"]


@pytest.mark.parametrize("stream", [False, True])
def test_strict_dsml_token_count_and_completion_use_same_native_prompt(model_dir, stream):
    pytest.importorskip("xgrammar")
    from http.client import HTTPConnection

    from tests.test_cuda_admission import http_server, post
    from tests.test_strict_tools import _reply

    class ConstrainedScripted(Scripted):
        def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True, constraint=None):
            assert constraint.spec.kind == "tools"

            def send(tokens):
                constraint.advance(tokens)
                return on_tokens(tokens)

            return super().generate(prompt, max_tokens, sampling, send, draft)

    app = app_for(model_dir, default_thinking=True)
    app.engine = ConstrainedScripted(app.tok, "check</think>Checking.\n\n" + BLOCK, step=3)
    tools = strict_tools()
    body = {"model": "ds41", "messages": [{"role": "user", "content": "Weather?"}],
            "tools": tools, "stream": stream, "max_tokens": 1024}
    with http_server(app) as port:
        conn = HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            conn.request("POST", "/v1/tokenize", json.dumps(body), {"Content-Type": "application/json"})
            reply = conn.getresponse()
            counted = json.load(reply)
            assert reply.status == 200, counted
            assert not app.engine.prompts
        finally:
            conn.close()
        status, text = post(port, body, True)
    assert status == 200, text
    assert counted["count"] == len(app.engine.prompts[0])
    content, calls, finish = _reply(stream, text)
    assert content.strip() == "Checking." and finish == "tool_calls"
    assert [(name, json.loads(args)) for name, args in calls] == EXPECTED


class Greedy(Scripted):
    """Writes ``reply`` where the request's grammar allows it, else the lowest token it allows."""

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True, constraint=None):
        import torch

        self.prompts.append(list(prompt))
        wanted = [*self.tok.encode(self.reply, add_special_tokens=False).ids, *self.eos]
        for at in range(max_tokens):
            row = torch.zeros(self.tok.get_vocab_size())
            if at < len(wanted):
                row[wanted[at]] = 1.0
            if constraint is not None:
                constraint.mask(row)
            token = int(row.argmax())
            if constraint is not None:
                constraint.advance([token])
            if on_tokens([token]) or token in self.eos:
                break
        return {}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "weather"}}])
def test_a_required_call_without_strict_tools_follows_the_native_grammar(model_dir, stream, choice):
    """It was HTTP 400: only strict tools had a grammar, and the gate of the other templates cannot write DSML."""
    pytest.importorskip("xgrammar")
    from tests.test_cuda_admission import http_server, post
    from tests.test_strict_tools import _reply

    app = app_for(model_dir, default_thinking=True)
    body = {"messages": [{"role": "user", "content": "Weather?"}], "tools": TOOLS, "tool_choice": choice,
            "stream": stream, "max_tokens": 400}
    assert not any("strict" in tool["function"] for tool in TOOLS)
    # a named function is the only tool offered: the block's second call, of another one, is left out
    block = BLOCK if choice == "required" else BLOCK.split('<｜DSML｜ invoke name="files')[0] + "</｜DSML｜ calls>"
    app.engine = Greedy(app.tok, "check</think>\n\n" + block)
    with http_server(app) as port:
        status, text = post(port, body, True)
        assert status == 200, text
        content, calls, finish = _reply(stream, text)
        assert not (content or "").strip() and finish == "tool_calls"
        assert [(name, json.loads(args)) for name, args in calls] == EXPECTED[:len(TOOLS) if choice == "required" else 1]
        # prose is not a call: the grammar holds the reply to the opener of one
        app.engine = Greedy(app.tok, "check</think>It is sunny.")
        status, text = post(port, {**body, "stream": False, "max_tokens": 24}, True)
        assert status == 200 and "sunny" not in text
        app.engine = Greedy(app.tok, "check</think>It is sunny.")           # auto stays free, and without a grammar
        status, text = post(port, {**body, "stream": False, "tool_choice": "auto"}, True)
        assert status == 200 and "It is sunny." in text
        status, text = post(port, {**body, "response_format": {"type": "json_object"}}, True)
        assert status == 400 and "cannot be combined with tool_choice" in text
    assert app.prepare({**body, "tool_choice": "auto"}, True).calls is None


@pytest.mark.parametrize("stream", [False, True])
def test_a_required_call_that_repeats_a_parameter_keeps_its_last_value(model_dir, stream):
    """The grammar of a tool without ``strict`` cannot forbid it, and the finished reply was lost as a server error."""
    pytest.importorskip("xgrammar")
    from providerone.families.deepseek_v4.strict_tools_v41 import INVOKE, INVOKE_END, PARAM, PARAM_END, Plan
    from tests.test_cuda_admission import http_server, post
    from tests.test_strict_tools import _reply

    value = lambda text: f'{PARAM}city" string="true">{text}{PARAM_END}\n'
    block = f'{Plan.opener}\n{INVOKE}weather">\n{value("Rome")}{value("Oslo")}{INVOKE_END}\n</｜DSML｜ calls>'
    app = app_for(model_dir, default_thinking=True)
    app.engine = Greedy(app.tok, "check</think>\n\n" + block)
    with http_server(app) as port:
        status, text = post(port, {"messages": [{"role": "user", "content": "Weather?"}], "tools": TOOLS,
                                   "tool_choice": "required", "stream": stream, "max_tokens": 400}, True)
    assert status == 200, text
    content, calls, finish = _reply(stream, text)
    assert finish == "tool_calls" and [(name, json.loads(args)) for name, args in calls] == [("weather", {"city": "Oslo"})]


def test_image_parts_expand_through_the_vision_frontend(model_dir, monkeypatch):
    """--vision: each image part renders as one trusted placeholder (request text spelling it stays text) and the
    frontend expands it to the image's span; the prompt-cache ids of a span follow the image's pixels."""
    pytest.importorskip("PIL")
    import base64
    import io

    from PIL import Image
    from tokenizers import AddedToken, Tokenizer

    from providerone.cuda.server import App
    from providerone.families.deepseek_v4.cuda import vision as V
    from providerone.token_metadata import load_tokenizer

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.add_tokens([AddedToken(native.IMAGE_PLACEHOLDER, special=False)])
    tok.save(str(model_dir / "tokenizer.json"))
    image_id = tok.token_to_id(native.IMAGE_PLACEHOLDER)
    monkeypatch.setattr(V, "IMAGE_TOKEN_ID", image_id)
    engine = Scripted(load_tokenizer(model_dir))
    engine.vision = V.Frontend(context_window=1_048_576)
    app = App(engine, model_dir, "ds41")

    def url(color):
        buf = io.BytesIO()
        Image.new("RGB", (600, 400), color).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def prepared(*colors, text="What is it?"):
        parts = [{"type": "text", "text": text}, *({"type": "image_url", "image_url": {"url": url(c)}} for c in colors)]
        return app.prepare_for_count({"max_tokens": 8, "messages": [{"role": "user", "content": parts}]}, True)

    red = prepared("red")
    vision = red.vision
    n_llm_h, n_llm_w, _, _ = V.plan_image_grid(600, 400)
    span = V.num_image_tokens(n_llm_h, n_llm_w)
    assert len(vision.blocks) == 1 and vision.blocks[0][1] - vision.blocks[0][0] == span
    assert red.prompt is vision.token_ids and red.prompt.count(image_id) == span       # never copied
    a, b = vision.blocks[0]
    text = app.tok.decode(list(red.prompt[:a]) + [image_id] + list(red.prompt[b:]), skip_special_tokens=False)
    assert text == (native.bos_token + native.USER_SP_TOKEN + "What is it?\n\n" + native.IMAGE_PLACEHOLDER +
                    native.ASSISTANT_SP_TOKEN + native.thinking_end_token)
    spelled = prepared("red", text="What is " + native.IMAGE_PLACEHOLDER + "?")       # its text, not a second image
    assert len(spelled.vision.blocks) == 1 and spelled.prompt.count(image_id) == span
    vocab = 1000
    keys = V.prefix_ids(vision, vocab)
    assert list(keys[:a]) == list(red.prompt[:a]) and list(keys[b:]) == list(red.prompt[b:])
    assert all(vocab <= k < 1 << 31 for k in keys[a:b]) and len(set(keys[a:b])) == 8
    assert keys == V.prefix_ids(prepared("red").vision, vocab)
    assert keys[a:b] != V.prefix_ids(prepared("blue").vision, vocab)[a:b]
    two = prepared("red", "blue").vision
    assert len(two.blocks) == 2 and two.token_ids.count(image_id) == 2 * span


def _image_conversation():
    """Earlier turns with images, a tool call and its result, then a new user turn with two images (PNGs made here,
    one larger than its patch plan so preprocessing resizes it)."""
    import base64
    import io

    from PIL import Image

    def part(color, size):
        buf = io.BytesIO()
        image = Image.new("RGB", size, color)
        for x in range(0, size[0], 5):
            image.putpixel((x, x % size[1]), (x % 251, 7, 11))
        image.save(buf, format="PNG")
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}

    call = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}
    return [{"role": "system", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "What is this?"}, part("red", (40, 30))]},
            {"role": "assistant", "content": "A red rectangle.", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": "weather days"},
            {"role": "user", "content": [part("blue", (30, 50)), {"type": "text", "text": "And these?"},
                                         part("green", (3000, 2000))]}]


def _vision_app(model_dir, monkeypatch, *, real):
    from tokenizers import AddedToken, Tokenizer

    from providerone.cuda.server import App
    from providerone.families.deepseek_v4.cuda import vision as V
    from providerone.token_metadata import load_tokenizer

    if not real:
        tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        tok.add_tokens([AddedToken(native.IMAGE_PLACEHOLDER, special=False)])
        tok.save(str(model_dir / "tokenizer.json"))
        monkeypatch.setattr(V, "IMAGE_TOKEN_ID", tok.token_to_id(native.IMAGE_PLACEHOLDER))
    engine = Scripted(load_tokenizer(model_dir))
    engine.vision = V.Frontend(context_window=1_048_576)
    return App(engine, model_dir, "ds41"), V


@pytest.mark.parametrize("real", [False, True])
def test_image_prompts_encode_as_the_apps_text_prompts_do(model_dir, monkeypatch, real):
    """The vision frontend encodes with the App's renderer, tokenizer and segment cache: the same ids (spans
    expanded) as encoding the rendered prompt whole, from a cold and a warm cache; a count gives the same ids
    without resizing or patchifying its images."""
    pytest.importorskip("PIL")
    from providerone.vision.images import ImageCache

    if real:
        from tests.test_ds41_reasoning_replay import MODEL

        if not (MODEL / "tokenizer.json").exists():
            pytest.skip("the DeepSeek-V4.1 tokenizer is not present")
        model_dir = MODEL
    app, V = _vision_app(model_dir, monkeypatch, real=real)
    frontend = app.vision
    assert (frontend.template, frontend.tokenizer, frontend.segments) == (app.template, app.tok, app.segments)
    if real:
        assert app.segments is not None
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}}}}]
    body = {"messages": _image_conversation(), "tools": tools, "max_tokens": 8}
    cold = app.prepare(body, True)
    warm = app.prepare(body, True)
    assert frontend.image_cache.stats()["misses"] == 3 and frontend.image_cache.stats()["hits"] == 3
    assert all(a is b for a, b in zip(cold.vision.frames, warm.vision.frames, strict=True))
    frontend.image_cache = ImageCache(0)                 # each prepared anew
    counted = app.prepare_for_count(body, True)
    frontend.segments = None                             # the rendered prompt encoded whole
    whole = app.prepare(body, True)
    frontend.segments = app.segments
    assert list(cold.prompt) == list(warm.prompt) == list(counted.prompt) == list(whole.prompt)
    assert cold.vision.token_ids == whole.vision.token_ids == tuple(whole.prompt)
    assert cold.vision.blocks == counted.vision.blocks == whole.vision.blocks and len(whole.vision.blocks) == 3
    image_id = V.IMAGE_TOKEN_ID
    for frame, (a, b) in zip(whole.vision.frames, whole.vision.blocks):
        assert whole.prompt[a - 1] != image_id and list(whole.prompt[a:b]) == [image_id] * frame.tokens
    assert list(whole.prompt).count(image_id) == sum(frame.tokens for frame in whole.vision.frames)
    import numpy as np

    from providerone.vision.images import ImageInput

    assert isinstance(whole.vision.frames[2].pixels, np.ndarray)     # the large image: resized and patchified
    assert all(isinstance(frame.pixels, ImageInput) for frame in counted.vision.frames)
    for kept, made in zip(counted.vision.frames, whole.vision.frames):
        assert (kept.n_vit_h, kept.n_vit_w, kept.content_hash) == (made.n_vit_h, made.n_vit_w, made.content_hash)
        assert np.array_equal(kept.patches, made.patches)
    assert V.prefix_ids(counted.vision, 1000) == V.prefix_ids(whole.vision, 1000)
    with pytest.raises(ValueError, match="another App"):
        frontend.bind_encoder(app.template, app.tok, object())


def test_a_conversations_images_are_prepared_once(model_dir, monkeypatch):
    """A count prepares only what it reads and the request after it makes the patches; later requests and counts, in
    longer conversations too, decode and resize nothing and get the same frames as a server that never saw them."""
    pytest.importorskip("PIL")
    import numpy as np

    from providerone.vision import images

    app, V = _vision_app(model_dir, monkeypatch, real=False)
    decoded, resized = [], []
    decode, patch = images._decode, V._patch_pixels
    monkeypatch.setattr(images, "_decode", lambda *args: decoded.append(1) or decode(*args))
    monkeypatch.setattr(V, "_patch_pixels", lambda *args: resized.append(1) or patch(*args))
    body = {"messages": _image_conversation(), "max_tokens": 8}
    counted = app.prepare_for_count(body, True)
    assert (len(decoded), len(resized)) == (3, 0)
    first = app.prepare(body, True)
    assert (len(decoded), len(resized)) == (3, 1)             # the two small ones stay images, as ever (``compact``)
    longer = {**body, "messages": [*body["messages"], {"role": "assistant", "content": "A blue one and a green one."},
                                   {"role": "user", "content": "Thanks."}]}
    again, counted_again = app.prepare(longer, True), app.prepare_for_count(longer, True)
    assert (len(decoded), len(resized)) == (3, 1)
    assert list(counted.prompt) == list(first.prompt) and list(again.prompt) == list(counted_again.prompt)
    fresh, _ = _vision_app(model_dir, monkeypatch, real=False)
    for a, b in zip(again.vision.frames, fresh.prepare(longer, True).vision.frames, strict=True):
        assert (a.n_vit_h, a.n_vit_w, a.content_hash) == (b.n_vit_h, b.n_vit_w, b.content_hash)
        assert type(a.pixels) is type(b.pixels) and np.array_equal(a.patches, b.patches)


def _grow(rng, messages, serial):
    """``messages`` and a few more: a reply (with or without calls) and what follows it."""
    text = lambda: "".join(rng.choice(  # noqa: E731
        ("Checking. ", "\n\n", " ", "weather", "<think>", "</think>", "<｜User｜>", "<｜Assistant｜>", "é漢", "<", "｜DSML｜",
         "<｜end▁of▁sentence｜>", "\u0301", "1 < 2", "a.txt", "")) for _ in range(rng.randrange(6)))
    reply = {"role": "assistant", "content": rng.choice((text(), text(), None, ""))}
    if rng.random() < 0.6:
        reply[rng.choice(("reasoning_content", "reasoning"))] = text()
    if rng.random() < 0.7:
        calls = [{"id": f"c{serial}-{i}", "type": "function", "function": {"name": "read_file", "arguments": rng.choice((
            json.dumps({"path": text(), "n": rng.choice((1, 1.0, True, None, [1, "x"]))}), "{}", '"{\\"path\\": \\"b\\"}"', "[1]"))}}
                 for i in range(rng.randrange(1, 4))]
        reply["tool_calls"] = calls
        results = [{"role": "tool", "tool_call_id": c["id"], "content": rng.choice(
            (text(), [{"type": "text", "text": text()}, {"type": "text", "text": "two"}]))} for c in calls]
        rng.shuffle(results)
        out = [reply, *results]
        if rng.random() < 0.2:
            out.append({"role": "user", "content": text() or "Go on."})
    else:
        out = [reply, {"role": "user", "content": rng.choice((text() or "Next.", [{"type": "text", "text": text()}]))}]
    if rng.random() < 0.15:
        out.append({"role": "system", "content": rng.choice(("Be careful.", ""))})
    return [*messages, *out]


@pytest.mark.parametrize("real", [False, True])
def test_a_growing_conversations_prompts_are_those_of_a_whole_render(model_dir, real):
    """Each turn's prompt starts from the last one's ids and renders only what follows; ids, recall digest and refusals
    are those of a server that renders every prompt whole, whatever the options and whatever is recalled."""
    import random
    from copy import deepcopy

    from providerone.cuda.prompt_reuse import PromptReuse

    if real:
        from tests.test_ds41_reasoning_replay import MODEL

        if not (MODEL / "tokenizer.json").exists():
            pytest.skip("the DeepSeek-V4.1 tokenizer is not present")
        model_dir = MODEL
    app, fresh = (app_for(one, default_thinking=True) for one in [model_dir if real else _splitting(model_dir)] * 2)
    if app.segments is None:
        pytest.skip("this tokenizers version is not qualified")
    app.engine.context_window = fresh.engine.context_window = 1 << 20
    fresh._prompt_reuse = PromptReuse(0)
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}}}}]
    rng, turns = random.Random(5), 0
    for conversation in range(60):
        options = {"max_tokens": 8, **rng.choice(({"tools": tools}, {"tools": tools}, {"tools": tools}, {},
                                                  {"tools": tools, "chat_template_kwargs": {"thinking": False}},
                                                  {"chat_template_kwargs": {"thinking": False}},
                                                  {"tools": tools, "reasoning_effort": "none"},
                                                  {"tools": tools, "reasoning_effort": 40}))}
        messages = [{"role": "system", "content": "Be brief."}] * rng.randrange(2) + [
            {"role": "user", "content": f"Question {conversation}?"}]
        for serial in range(rng.randrange(2, 9)):
            body = {"messages": messages, **options}
            before = deepcopy(body)
            for path in rng.choice((("count", "chat"), ("chat",), ("count", "plain", "chat"), ("chat", "chat"))):
                if path == "chat":
                    got, want = app.prepare(body, True), fresh.prepare(body, True)
                    assert got.conversation == want.conversation is not None
                    assert got.prompt == want.prompt and got.prompt_ids == want.prompt_ids
                else:
                    count = {**{k: v for k, v in body.items() if k != "max_tokens"}, "add_generation_prompt": path == "count"}
                    assert app.tokenize(count) == fresh.tokenize(count)
                turns += 1
            assert body == before
            seen = got.conversation
            messages = _grow(rng, messages, serial)
            reply = next(m for m in messages[len(body["messages"]):] if m["role"] == "assistant")
            if rng.random() < 0.5:                      # the server remembers a reasoning the client dropped
                for one in (app, fresh):
                    one.template.remember_reply(None, reply.get("content"), reply.get("tool_calls"), f"thought {serial}",
                                                conversation=seen)
                [reply.pop(k, None) for k in ("reasoning_content", "reasoning")]
    stats = app._prompt_reuse.stats()
    assert stats["continued"] > turns * 0.3 and stats["starts"] == 64
    assert stats["start_tokens"] == sum(len(s.ids) for s in app._prompt_reuse._starts.values())


def test_the_next_turn_adds_to_the_last_prompts_tuple(model_dir):
    """The ids the engine takes are the last turn's tuple and the new ones; a conversation keeps one such tuple."""
    app = app_for(_splitting(model_dir), default_thinking=True)
    if app.segments is None:
        pytest.skip("this tokenizers version is not qualified")
    app.compact_prompts = True
    store, messages = app._prompt_reuse, [{"role": "user", "content": "Weather?"}]
    options = {"tools": TOOLS, "max_tokens": 8}
    first = app.prepare({"messages": messages, **options}, True)
    (digest, kept), = store._tuples.items()
    assert kept is first.prompt and kept == tuple(first.prompt_ids)
    store._tuples[digest] = marked = (-7, *kept[1:])                    # no other path makes this id
    longer = [*messages, {"role": "assistant", "content": "Sunny."}, {"role": "user", "content": "And tomorrow?"}]
    second = app.prepare({"messages": longer, **options}, True)
    assert second.prompt[:len(kept)] == marked and second.prompt[1:] == tuple(second.prompt_ids[1:])
    assert list(store._tuples.values()) == [second.prompt] and len(store._starts) == 2
    # another reply to the first question: its start is still kept, its tuple is not
    other = [*messages, {"role": "assistant", "content": "Rain."}, {"role": "user", "content": "And tomorrow?"}]
    third = app.prepare({"messages": other, **options}, True)
    assert third.prompt == tuple(third.prompt_ids) and store.stats()["continued"] == 2
    assert len(store._tuples) == 2


def test_the_server_counts_returned_replies_in_other_ids_and_invented_calls(model_dir, capfd):
    """Finished chats reach ``cuda.reply_audit`` with what they were rendered from; its lines hold no text."""
    app = app_for(_splitting(model_dir), default_thinking=True)
    letters = [app.tok.token_to_id(c) for c in "weather"]
    assert None not in letters and len(app.tok.encode("weather", add_special_tokens=False).ids) < len(letters)
    thought = app.tok.encode("sure</think>", add_special_tokens=False).ids
    ask = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather? " * 60}]

    def reply(ids, messages, **options):
        app.engine.reply = ids
        result = app.run({"messages": messages, "tools": TOOLS, "max_tokens": 64, **options}, True, lambda delta: True)
        app._reply_audit._queue.join()
        return [*messages, {"role": "assistant", "content": result["content"], "reasoning_content": result["reasoning"]},
                {"role": "user", "content": "Go on."}]

    then = reply([*thought, *letters], ask)
    then = reply([*thought, *app.tok.encode("\n<tool_call>days", add_special_tokens=False).ids], then)
    stats = app._reply_audit.stats()
    assert stats["turns"] == {"new": 1, "continued": 0, "repeated": 0, "reply": 1, "prompt": 0}
    assert stats["returned_replies"] == {"same_text": 1, "other_text": 0}
    assert stats["invented_calls"] == {"tool_call": 1} and stats["failed"] == stats["dropped"] == 0
    reply(thought, then, reasoning_effort="max")
    assert app._reply_audit.stats()["changed"] == {"effort": 1, "system": 0, "tools": 0}
    lines = [line for line in capfd.readouterr().out.splitlines() if " match " in line or " invented_call " in line]
    assert len(lines) == 3 and not any(word in line for line in lines for word in ("eather", "days", "sure"))


def test_the_kept_tuples_are_bounded(monkeypatch):
    from array import array

    from providerone.cuda import prompt_reuse
    from providerone.cuda.prompt_reuse import Key, PromptReuse, Start

    def keep(store, name, size, tupled=True):
        ids = array("i", range(size))
        store.begin(Key(name, ((1, name),), 0), 1, Start(ids, b"", (), 0, ()), tuple(ids) if tupled else None)

    store = PromptReuse()
    for name in range(prompt_reuse.TUPLES + 3):
        keep(store, b"%d" % name, 10)
    assert list(store._tuples) == [b"%d" % name for name in range(3, prompt_reuse.TUPLES + 3)]
    keep(store, b"5", 12, tupled=False)                 # the same messages, another prompt: not the old one's tuple
    assert store.start(Key(b"", ((1, b"5"),), 0), (), lambda looked: True)[2] is None
    monkeypatch.setattr(prompt_reuse, "TUPLE_TOKENS", 25)
    keep(store, b"new", 10)
    assert list(store._tuples) == [b"%d" % (prompt_reuse.TUPLES + 2), b"new"]
    monkeypatch.setattr(prompt_reuse, "STARTS", 1)
    keep(store, b"last", 10)
    assert list(store._starts) == list(store._tuples) == [b"last"]


@pytest.mark.parametrize("real", [False, True])
def test_a_growing_conversation_with_images_too(model_dir, monkeypatch, real):
    """As above with images in user messages and tool results: the same ids, spans and frames."""
    pytest.importorskip("PIL")
    from providerone.cuda.prompt_reuse import PromptReuse

    if real:
        from tests.test_ds41_reasoning_replay import MODEL

        if not (MODEL / "tokenizer.json").exists():
            pytest.skip("the DeepSeek-V4.1 tokenizer is not present")
        model_dir = MODEL
    app, _ = _vision_app(model_dir if real else _splitting(model_dir), monkeypatch, real=real)
    fresh, _ = _vision_app(model_dir, monkeypatch, real=real)
    if app.segments is None:
        pytest.skip("this tokenizers version is not qualified")
    fresh._prompt_reuse = PromptReuse(0)
    options = {"tools": [{"type": "function", "function": {"name": "read_file"}}], "max_tokens": 8,
               "chat_template_kwargs": {"thinking": True}}
    start = _image_conversation()
    image = start[1]["content"][1]
    more = [{"role": "assistant", "content": "Two.", "tool_calls": [
                {"id": c, "type": "function", "function": {"name": "read_file", "arguments": "{}"}} for c in ("x", "y")]},
            {"role": "tool", "tool_call_id": "y", "content": [{"type": "text", "text": "second"}, image]},
            {"role": "tool", "tool_call_id": "x", "content": [start[-1]["content"][0]]},
            {"role": "assistant", "content": "Done."}, {"role": "user", "content": "Thanks."},
            {"role": "assistant", "content": "Bye."}, {"role": "user", "content": [image, {"type": "text", "text": "One more."}]}]
    for n, end in enumerate((0, 3, 5, 7)):
        body = {"messages": [*start, *more[:end]], **options}
        counted = app.tokenize({k: v for k, v in body.items() if k != "max_tokens"})
        got, want = app.prepare(body, True), fresh.prepare(body, True)
        assert list(counted["tokens"]) == list(got.prompt) == list(want.prompt)
        assert got.vision.blocks == want.vision.blocks and got.conversation == want.conversation
        assert [f.content_hash for f in got.vision.frames] == [f.content_hash for f in want.vision.frames]
        stats = app._prompt_reuse.stats()
        assert (stats["continued"], stats["hits"]) == (n, n + 1)
        for one in (app, fresh):
            one.template.remember_reply(None, "Done.", None, "all seen", conversation=got.conversation)


def test_a_changed_recall_or_a_refusal_goes_through_the_whole_render(model_dir):
    from providerone.cuda.prompt_reuse import PromptReuse

    app, fresh = (app_for(one, default_thinking=True) for one in [_splitting(model_dir)] * 2)
    if app.segments is None:
        pytest.skip("this tokenizers version is not qualified")
    fresh._prompt_reuse = PromptReuse(0)
    ask = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather?"}]
    options = {"tools": TOOLS, "max_tokens": 64}
    first = app.prepare({"messages": ask, **options}, True)
    turn = [*ask, {"role": "assistant", "content": "Sunny."}, {"role": "user", "content": "And tomorrow?"}]
    longer = [*turn, {"role": "assistant", "content": "Rain."}, {"role": "user", "content": "Thanks."}]
    app.prepare({"messages": turn, **options}, True)                    # nothing was remembered for "Sunny." yet
    assert app._prompt_reuse.stats()["continued"] == 1
    for one in (app, fresh):
        one.template.remember_reply(None, "Sunny.", None, "looked outside", conversation=first.conversation)
    assert app.prepare({"messages": longer, **options}, True).prompt == fresh.prepare({"messages": longer, **options}, True).prompt
    assert app._prompt_reuse.stats()["continued"] == 2                  # from the first prompt, not the second
    bad = [*longer[:-1], {"role": "narrator", "content": "x"}]
    for messages in (bad, [*longer, {"role": "assistant", "content": 3}, {"role": "user", "content": "x"}],
                     [*longer, {"role": "assistant", "content": "x", "tool_calls": [{"function": {}}]}, {"role": "user", "content": "x"}]):
        with pytest.raises(RequestError) as whole:
            fresh.prepare({"messages": messages, **options}, True)
        with pytest.raises(RequestError, match=re.escape(str(whole.value))):
            app.prepare({"messages": messages, **options}, True)


def test_what_a_reply_and_what_follows_it_do_not_tell_takes_the_whole_render(model_dir):
    """The order of results after a reply without calls, a string no render encodes, and the budget of request values."""
    from providerone.cuda.prompt_reuse import PromptReuse
    from providerone.server.request_body import loads

    app, fresh = (app_for(one, default_thinking=True) for one in [_splitting(model_dir)] * 2)
    if app.segments is None:
        pytest.skip("this tokenizers version is not qualified")
    fresh._prompt_reuse = PromptReuse(0)

    def outcome(server, messages, **options):
        try:
            return server.prepare({"messages": messages, "tools": TOOLS, "max_tokens": 64, **options}, True).prompt
        except (RequestError, UnicodeEncodeError) as exc:
            return type(exc), str(exc)

    def results(*ids):
        return [{"role": "tool", "tool_call_id": one, "content": f"Result {one}"} for one in ids]

    ask = [{"role": "user", "content": "Weather \U0001f600?"}]
    start = [*ask, {"role": "assistant", "content": "", "tool_calls": [CALL, {**CALL, "id": "c2"}]}, *results("c1", "c2")]
    assert outcome(app, start) == outcome(fresh, start)
    for more, continued in (([{"role": "assistant", "content": "Again."}, *results("c2", "c1")], 0),
                            ([{"role": "assistant", "content": "Again."}, *results("c2")], 1),
                            ([{"role": "assistant", "content": "", "tool_calls": [CALL]}, *results("c2", "c1")], 1)):
        before = app._prompt_reuse.continued
        assert outcome(app, [*start, *more]) == outcome(fresh, [*start, *more])
        assert app._prompt_reuse.continued - before == continued
    # two raw surrogates are not the character their JSON escapes would spell
    raw = json.dumps(ask, ensure_ascii=False).encode()
    split = loads(raw.replace("\U0001f600".encode(), "\ud83d\ude00".encode("utf-8", "surrogatepass")))
    assert type(outcome(app, ask)) is list
    for messages in (split, [*split, {"role": "assistant", "content": "Sunny."}, {"role": "user", "content": "Thanks."}]):
        assert outcome(app, messages) == outcome(fresh, messages) and outcome(app, messages)[0] is UnicodeEncodeError
    # reasoning that the prompt does not show counts too, sent under another field's name or recalled
    app.render_budget_bytes = fresh.render_budget_bytes = 6000
    for sent in ({"reasoning": "r" * 700}, {}):
        messages, refused = ask, []
        for turn in range(9):
            options = {"chat_template_kwargs": {"thinking": False}}
            got = outcome(app, messages, **options)
            assert got == outcome(fresh, messages, **options)
            refused.append(type(got) is tuple)
            reply = {"role": "assistant", "content": f"Reply {turn}", **sent}
            if not sent:
                for server in (app, fresh):
                    server.template.remember_reply(messages, reply["content"], None, "r" * 700)
            messages = [*messages, reply, {"role": "user", "content": "More."}]
        assert not refused[0] and refused[-1]


def test_a_chat_with_images_recalls_its_replies_reasoning(model_dir, monkeypatch):
    """A client that sends a reply back without its reasoning gets the same prompt as one that kept it, so the next
    turn extends the last one; the same words about another image are another conversation."""
    pytest.importorskip("PIL")
    app, _ = _vision_app(model_dir, monkeypatch, real=False)
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}}}}]
    options = {"tools": tools, "max_tokens": 8, "chat_template_kwargs": {"thinking": True}}
    asked = _image_conversation()
    prepared = app.prepare({"messages": asked, **options}, True)
    assert prepared.conversation is not None
    app.template.remember_reply(asked, "Blue and green.", None, "two images", conversation=prepared.conversation)
    turn = {"role": "user", "content": "Thanks."}

    def prompt(messages, **reply):
        return list(app.prepare({"messages": [*messages, {"role": "assistant", "content": "Blue and green.", **reply},
                                              turn], **options}, True).prompt)

    assert prompt(asked) == prompt(asked, reasoning_content="two images") != prompt(asked, reasoning_content="none")
    parts = asked[-1]["content"]
    swapped = [*asked[:-1], {**asked[-1], "content": [parts[2], parts[1], parts[0]]}]
    assert prompt(swapped) != prompt(swapped, reasoning_content="two images")


def test_each_image_stays_in_its_own_tool_result_whatever_order_the_results_come_in(model_dir, monkeypatch):
    """The encoder writes a turn's results in the order of its calls; their images move with them."""
    pytest.importorskip("PIL")
    import base64
    import io
    from copy import deepcopy
    from itertools import permutations

    from PIL import Image

    app, _ = _vision_app(model_dir, monkeypatch, real=False)
    sizes = {"a": (100, 300), "b": (300, 100), "c": (500, 400)}

    def result(name):
        buf = io.BytesIO()
        Image.new("RGB", sizes[name], "red").save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        return {"role": "tool", "tool_call_id": name, "content": [{"type": "text", "text": f"file {name}"},
                                                                  {"type": "image_url", "image_url": {"url": url}}]}

    def body(results):
        calls = [{**CALL, "id": name} for name in sizes]
        return {"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": "", "tool_calls": calls},
                             *results, {"role": "user", "content": "And?"}], "tools": TOOLS, "max_tokens": 8}

    in_order = app.prepare(body([result(name) for name in sizes]), True)
    hashes = in_order.vision.image_hashes
    assert len(set(hashes)) == 3
    for order in permutations(sizes):
        request = body([result(name) for name in order])
        before = deepcopy(request)
        got = app.prepare(request, True)
        assert list(got.prompt) == list(in_order.prompt) and got.vision.image_hashes == hashes and request == before
    # a steering message between two results keeps its place, as in the encoder
    mixed = body([result("c"), {"role": "user", "content": "Wait"}, result("a"), result("b")])
    assert app.prepare(mixed, True).vision.image_hashes == hashes


def test_image_frontend_refuses_a_tokenizer_with_another_placeholder_id(model_dir):
    from providerone.families.deepseek_v4.cuda import vision as V
    from providerone.token_metadata import load_tokenizer

    frontend = V.Frontend(context_window=4096)
    with pytest.raises(RuntimeError, match="no bound prompt encoder"):
        frontend.prepare_image_stream("", iter(()), 1)
    with pytest.raises(ValueError, match="is not id"):
        frontend.bind_encoder(None, load_tokenizer(model_dir), None)


def _grown(pieces, seed):
    """A reply assembled from ``pieces`` ((text, generated DSML) pairs) and its rounds: random cuts of it, each
    with the generated DSML offsets inside it (as ``reply_parts`` gives them)."""
    import random

    rng = random.Random(seed)
    text, generated = "", []
    for piece, authentic in pieces:
        if authentic:
            generated += [len(text) + at for at in range(len(piece)) if piece.startswith(native.dsml_token, at)]
        text += piece
    cut, rounds = 0, []
    while cut < len(text):
        cut = min(len(text), cut + rng.choice((1, 1, 2, 3, 5, 8, 17, 40)))
        rounds.append((text[:cut], tuple(p for p in generated if p < cut)))
    return rounds


_PIECES = [(f"`{OPENED}` ", True), ("\n", False), ("open ` tick ", False), ("<｜DSML｜ calls>", True), ("<｜DSML｜ calls>  ", True),
           ("Some prose ", False), ('"a quoted <｜DSML｜ calls> example" ', False), ("`code` ", False),
           ("```\nfenced <｜DSML｜ calls>\n```\n", False), ("~~~\nx\n~~~ y\n", False), ("\n\n", False),
           ('<|"|>g<|"|> ', False), ("<tool_call>x</tool_call> ", False), ("\\\" ", False),
           ("<｜DSML｜ calls>\n", True), ('<｜DSML｜ invoke name="weather">\n', True),
           ('<｜DSML｜ parameter name="city" string="true">Paris "<b>" `x`', True), ("</｜DSML｜ parameter>\n", True),
           ('<｜DSML｜ parameter name="days" string="false">{"a": [1, "</｜DSML｜ parameter>", "q\\"', True),
           ('"]}', False), ("</｜DSML｜ invoke>\n", True), ("</｜DSML｜ calls>", True),
           ("</｜DSML｜ calls>", False), ("<｜DSML｜ calls>", False), ("<｜DSML｜ ca", True)]


@pytest.mark.parametrize("seed", range(40))
def test_incremental_frames_read_each_round_as_the_whole_answer(seed):
    """``Frames`` (each round reads what the last left open) gives ``_blocks``' frames of every round's answer:
    generated and literal DSML, quoted/fenced/code examples, open and complete blocks, partial openers."""
    import random

    rng = random.Random(seed)
    pieces = [rng.choice(_PIECES) for _ in range(rng.randrange(4, 40))]
    if rng.random() < 0.5:                             # a well-formed generated block somewhere
        pieces.insert(rng.randrange(len(pieces) + 1), (BLOCK, True))
    frames = serving_v41.Frames()
    for text, positions in _grown(pieces, seed):
        expected = list(serving_v41._blocks(text, False, positions))
        assert frames(text, False, positions) == expected
        assert frames(text, False, positions) == expected          # the round's second reader (the call stream)
    other = rng.choice(_grown(pieces, seed + 1000))                 # an answer that does not extend: read whole
    assert frames(other[0], False, other[1]) == list(serving_v41._blocks(other[0], False, other[1]))


def test_streamed_hide_and_calls_match_whole_reads_across_rounds():
    """The reply's hide and call stream with one ``Frames`` give, round by round, what whole reads give."""
    pieces = [("I'll check.\n\n", False), (BLOCK.replace("Paris", "Paris " + '{"k": "v"} ' * 300), True),
              ("\n\nThen `<｜DSML｜ calls>` text \"q\" ", False), (BLOCK, True)]
    frames, incremental, whole = serving_v41.Frames(), serving_v41.CallStreamer(TOOLS), serving_v41.CallStreamer(TOOLS)
    for text, positions in _grown(pieces, 7):
        assert (serving_v41.hide(text, finished=False, positions=positions, frames=frames)
                == serving_v41.hide(text, finished=False, positions=positions))
        got = incremental.feed(text, positions=positions, frames=frames)
        want = whole.feed(text, positions=positions)
        for delta in (*got, *want):
            for call in delta["tool_calls"]:
                call.pop("id", None)
        assert got == want
    assert incremental.index == whole.index == 3


def test_stop_strings_searched_in_new_text_match_whole_searches():
    """``StopStrings.visible(extends=True)`` over a growing stream text: a stop split across rounds, a held
    partial stop that turns out not to be one, and the earliest of several stops, as whole searches give."""
    import random

    from providerone.cuda.reply_text import StopStrings
    from providerone.server.stopping import visible_before_stop

    for seed in range(30):
        rng = random.Random(seed)
        strings = tuple(rng.sample(["STOP", "ST", "<end>", "数学", "aXa"], rng.randrange(1, 4)))
        text = "".join(rng.choice(["a", "X", "S", "T", "STO", "<en", "d>", "数", "学", " ", "\n"]) for _ in range(200))
        stops, cut = StopStrings(strings, None), 0
        while cut < len(text):
            cut = min(len(text), cut + rng.choice((1, 2, 3, 7)))
            assert stops.visible(text[:cut], partial=True, extends=True) == \
                visible_before_stop(text[:cut], strings, partial=True)


@pytest.mark.parametrize("stop", [None, ["never-matches"], ["Paris"]])
@pytest.mark.parametrize("step", [1, 3])
def test_streamed_tool_replies_are_the_same_with_incremental_reads(model_dir, monkeypatch, stop, step):
    """A long thinking reply with DSML calls streams the same deltas, content and calls whether its rounds are
    read incrementally or whole (``Frames`` and ``StopStrings`` stand-ins that read every round whole)."""
    from providerone.cuda.reply_text import StopStrings
    from providerone.server.stopping import visible_before_stop

    long_block = BLOCK.replace("/tmp/a b.txt", "/tmp/" + 'x"y`z ' * 400)
    reply = "check " * 50 + "</think>Checking.\n\n" + long_block + "\n\nand \"<b>\" `c`\n\n" + BLOCK

    def streamed():
        app = app_for(model_dir, reply, step=step, default_thinking=True)
        deltas = []
        body = {"messages": [{"role": "user", "content": "Weather?"}], "tools": TOOLS, "stream": True,
                "max_tokens": 60000, **({"stop": stop} if stop else {})}
        result = app.run(body, True, lambda d: deltas.append(d) or True)
        for delta in deltas:
            for call in (delta or {}).get("tool_calls") or ():
                call.pop("id", None)
        calls = [(c["function"]["name"], c["function"]["arguments"]) for c in result["calls"] or ()]
        return [d for d in deltas if d is not None], result["finish"], result["content"], calls

    incremental = streamed()
    monkeypatch.setattr(serving_v41.Frames, "__call__",
                        lambda self, text, finished, positions: list(serving_v41._blocks(text, finished, positions)))
    monkeypatch.setattr(StopStrings, "visible",
                        lambda self, text, partial=False, extends=False: visible_before_stop(text, self.strings,
                                                                                             partial=partial))
    whole = streamed()
    assert incremental == whole
    assert any("tool_calls" in d for d in whole[0]) == (stop != ["Paris"])


def test_an_image_prompt_reaches_such_an_engine_uncopied_with_its_compact_ids(model_dir, monkeypatch):
    pytest.importorskip("PIL")
    from array import array

    from providerone.cuda.server import App

    app, _ = _vision_app(model_dir, monkeypatch, real=False)
    seen = []

    class Images(Compact):
        def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True, *, vision=None, prompt_ids=None):
            seen.append((prompt, vision, prompt_ids))
            return super().generate(prompt, max_tokens, sampling, on_tokens, draft)

    engine = Images(app.tok, "Red.")
    engine.vision = type(app.vision)(context_window=1_048_576)
    app = App(engine, model_dir, "ds41")
    prepared = app.prepare({"messages": _image_conversation(), "max_tokens": 8}, True)
    app.run({"messages": []}, True, lambda delta: True, prepared=prepared)
    (prompt, vision, ids), = seen
    assert vision is prepared.vision and prompt is vision.token_ids is prepared.prompt and ids is vision.compact
    assert type(ids) is array and tuple(ids) == prompt


def test_chat_prompts_reach_an_engine_taking_prompt_ids_compact_with_the_same_ids(model_dir):
    import gc

    from providerone.cuda.server import App
    from providerone.token_metadata import load_tokenizer

    engine = Compact(load_tokenizer(model_dir), "Sure.")
    app, plain = App(engine, model_dir, "ds41", default_thinking=True), app_for(model_dir, default_thinking=True)
    assert app.compact_prompts and not plain.compact_prompts
    body = {"messages": [{"role": "system", "content": "Be brief."},
                         {"role": "user", "content": f"Weather in Paris? {native.USER_SP_TOKEN} literal"}],
            "tools": TOOLS, "max_tokens": 8}
    want = plain.prepare(body, True).prompt
    prepared = app.prepare(body, True)                                   # rendered and encoded: no prompt list
    assert type(prepared.prompt) is tuple and list(prepared.prompt) == want
    assert not gc.is_tracked(prepared.prompt)                            # ints only: the collector never walks it
    assert type(prepared.prompt_ids) is array and prepared.prompt_ids.typecode == "i"
    assert prepared.prompt_ids.tolist() == want
    hits = app._prompt_reuse.hits
    again = app.prepare(body, True)                                      # the reused render: the same immutables
    assert app._prompt_reuse.hits == hits + 1
    assert again.prompt is prepared.prompt and again.prompt_ids is prepared.prompt_ids
    counted = app.tokenize(body)                          # its tuple serializes as the list does, byte for byte
    assert list(counted["tokens"]) == want and json.dumps(counted) == json.dumps(plain.tokenize(body))
    app.run(body, True, lambda d: True, prepared=again)
    assert engine.prompts == [want] and engine.compact == [again.prompt_ids]
    assert engine.received == [again.prompt]                             # generate_gated did not copy it
    raw = app.prepare({"prompt": want, "max_tokens": 8}, False)          # token ids as given: no compact copy
    assert raw.prompt == want and raw.prompt_ids is None


def test_a_misspelled_parameter_end_is_no_text_of_a_required_call(model_dir):
    """With a second blank or a Chinese name the end was text of the value: the reply ran to its token limit without a call."""
    pytest.importorskip("xgrammar")
    from providerone.engine.grammar import matcher
    from providerone.families.deepseek_v4 import strict_tools_v41

    app = app_for(model_dir)
    grammars, plan = app._grammars(), strict_tools_v41.Plan(TOOLS[:1], required=True, parallel=False)
    compiled, end = grammars.compile(plan.spec), strict_tools_v41.PARAM_END

    def written(value):
        call = (f'{strict_tools_v41.OPEN}\n{strict_tools_v41.INVOKE}weather">\n{strict_tools_v41.PARAM}city" string="true">'
                f'{value}{end}\n{strict_tools_v41.INVOKE_END}\n{strict_tools_v41.CLOSE}')
        m = matcher(grammars.xgr, compiled)
        return all(m.accept_token(i) for i in app.tok.encode(call, add_special_tokens=False).ids)

    assert all(written(value) for value in ("Oslo", "", "a </b>  c </", "a <｜DSML｜ b"))
    assert not any(written(slip) for slip in (end.replace(" ", "  "), end.replace(" ", ""), end.replace("parameter", "参数")))


def test_a_closing_mark_stays_text_of_an_ordinary_tool_beside_a_strict_one(model_dir):
    """Only a forced call gives up the mark in its values; elsewhere the value was cut at it, with HTTP 200."""
    pytest.importorskip("xgrammar")
    from providerone.engine.grammar import matcher
    from providerone.families.deepseek_v4 import strict_tools_v41 as v41

    app = app_for(model_dir)
    strict = {"type": "function", "function": {"name": "st", "strict": True, "parameters": {
        "type": "object", "properties": {}, "additionalProperties": False}}}
    call = (f'{v41.OPEN}\n{v41.INVOKE}weather">\n{v41.PARAM}city" string="true">doc: {v41.CLOSING} note> end{v41.PARAM_END}\n'
            f'{v41.INVOKE_END}\n{v41.CLOSE}')
    ids = app.tok.encode(call, add_special_tokens=False).ids
    for required in (False, True):
        grammars, plan = app._grammars(), v41.Plan([strict, TOOLS[0]], required=required, parallel=False)
        m = matcher(grammars.xgr, grammars.compile(plan.spec))
        assert all(m.accept_token(i) for i in ids) is not required


@pytest.mark.parametrize("value", ['" string="true">x {} y', '" string="false">"x {} y"'])
def test_a_block_end_inside_a_value_does_not_end_the_reading(value):
    """The reader starts at the first block end it sees. There the real end can be cut anywhere: that is no error yet."""
    from providerone.families.deepseek_v4 import strict_tools_v41 as v41

    plan = v41.Plan(TOOLS[:1], required=False, parallel=False)
    call = (f'{v41.OPEN}\n{v41.INVOKE}weather">\n{v41.PARAM}city{value.format(v41.CLOSE)}{v41.PARAM_END}\n'
            f'{v41.PARAM}note" string="true">z{v41.PARAM_END}\n\n{v41.INVOKE_END}\n{v41.CLOSE}')
    for end in range(call.index(v41.CLOSE) + len(v41.CLOSE), len(call)):         # a finished reply may end inside a character
        assert plan.content(call[:end] + "\ufffd", finished=True) == call[:end] + "\ufffd"
    reader = plan.reader()
    parts = [part for i in range(1, len(call) + 1) for delta in reader.feed(call[:i]) for part in delta["tool_calls"]]
    assert "".join(p["function"].get("arguments", "") for p in parts) == json.dumps(
        {"city": f"x {v41.CLOSE} y", "note": "z"}, ensure_ascii=False, separators=(",", ":"))
