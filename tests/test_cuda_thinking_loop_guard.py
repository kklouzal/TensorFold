"""The CUDA server's thinking loop guard: off unless the launch flag or the request enables it, closes a looping
thought as the thinking budget closes it, reports the close on the reply, in the log, /stats and /metrics, and
never touches a reply that answers without a thought. Synthetic text only."""

import json
import threading

import pytest

from providerone.cuda import server
from providerone.cuda.chat_template import ChatTemplate
from providerone.server import metrics, stats
from tests.test_cuda_thinking_controls import app_for, ask
from tests.test_cuda_tool_choice import END, EOS, THINK, Tokens

LOOP = "Actually, 'hello there friend' is the line. Final.\n"
CLOSE = [10, END, 10, 10]                  # the budget's close: newline, </think>, blank line
FIRED = 5 * len(LOOP) - 1                  # the reply index of the token the detector fires at (the fifth newline)


def chars(text):
    return [ord(c) for c in text]


class LoopEngine:
    """Thinks ``thought`` (from a prompt that opened the think block), closes it and answers "ok"; a continuation
    after a forced close answers "Answer."; ``width`` tokens a round."""

    eos = (EOS,)

    def __init__(self, width=3, thought=LOOP * 40):
        self.width, self.thought, self.prompts = width, thought, []

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True):
        self.prompts.append(list(prompt))
        reply = ([*chars(self.thought), END, *chars("\n\nok"), EOS] if prompt[-1] == THINK
                 else [*chars("Answer."), EOS])
        reply = reply[:max_tokens]
        for at in range(0, len(reply), self.width):
            if on_tokens(reply[at:at + self.width]):
                break
        return {"rounds": 1}


def guarded(tmp_path, engine, flag=False, thinking=True):
    app = app_for(tmp_path, engine, thinking=thinking)
    app.thinking_loop_guard, app.max_tokens = flag, 4000
    return app


def parts(body, stream):
    if stream:
        return body["reasoning"], body["content"], body["providerone"]
    message = body["choices"][0]["message"]
    return message.get("reasoning_content"), message["content"], body["providerone"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("width", [1, 3, 8])
def test_the_launch_flag_closes_a_looping_thought_and_the_reply_says_so(tmp_path, capsys, stream, width):
    engine = LoopEngine(width)
    app = guarded(tmp_path, engine, flag=True)
    status, body = ask(app, stream, max_tokens=4000)
    reasoning, content, block = parts(body, stream)
    ids = block["token_ids"]
    cut = (FIRED // width + 1) * width                       # the next round's first token became the close
    assert status == 200 and ids[:cut] == chars(LOOP * 40)[:cut] and ids[cut:cut + 4] == CLOSE
    assert block["thinking_loop"] == {"closed": True, "rule": "single", "at": cut + 1}
    assert content == "Answer." and reasoning == Tokens().decode(ids).split("</think>")[0]
    assert len(engine.prompts) == 2 and engine.prompts[1][-4:] == CLOSE
    line = [entry for entry in capsys.readouterr().out.splitlines() if "thinking loop guard" in entry]
    assert len(line) == 1 and block["request_id"] in line[0] and f"reply token {cut + 1}" in line[0]
    assert "rule single" in line[0]


@pytest.mark.parametrize("flag, field, cut", [(False, None, False), (False, True, True), (True, False, False),
                                              (True, None, True), (False, False, False)])
def test_the_request_overrides_the_launch_flag(tmp_path, flag, field, cut):
    engine = LoopEngine()
    fields = {} if field is None else {"thinking_loop_guard": field}
    status, body = ask(guarded(tmp_path, engine, flag=flag), max_tokens=4000, **fields)
    assert status == 200 and ("thinking_loop" in body["providerone"]) is cut and len(engine.prompts) == 1 + cut
    if not cut:                                              # the model's own reply, untouched
        assert body["providerone"]["token_ids"] == [*chars(LOOP * 40), END, *chars("\n\nok"), EOS]


def test_a_null_request_field_inherits_the_launch_flag(tmp_path):
    app = guarded(tmp_path, LoopEngine(), flag=True)
    body = {"messages": [{"role": "user", "content": "Hi"}]}
    assert app.prepare(body, True).thinking_loop_guard is True
    assert app.prepare({**body, "thinking_loop_guard": None}, True).thinking_loop_guard is True
    assert app.prepare({**body, "thinking_loop_guard": False}, True).thinking_loop_guard is False
    assert app.prepare({**body, "chat_template_kwargs": {"enable_thinking": False}}, True).thinking_loop_guard is False


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("value", ["yes", 1, 0, [], {}])
def test_a_bad_request_field_is_refused_before_generation(tmp_path, stream, value):
    engine = LoopEngine()
    status, body = ask(guarded(tmp_path, engine), stream, thinking_loop_guard=value)
    assert status == 400 and body["error"]["message"] == "thinking_loop_guard must be a boolean or null"
    assert not engine.prompts


def test_no_guard_without_thinking_or_for_an_ordinary_thought(tmp_path):
    engine = LoopEngine()
    status, body = ask(guarded(tmp_path, engine, flag=True), max_tokens=4000,
                       chat_template_kwargs={"enable_thinking": False})
    assert status == 200 and len(engine.prompts) == 1 and "thinking_loop" not in body["providerone"]
    ordinary = "".join(f"step {i}: weigh option {i * 7919 % 1009} against the plan\n" for i in range(300))
    engine = LoopEngine(thought=ordinary)
    status, body = ask(guarded(tmp_path, engine, flag=True), max_tokens=20000)
    assert status == 200 and len(engine.prompts) == 1 and "thinking_loop" not in body["providerone"]


def test_the_guard_and_a_budget_close_once_whichever_comes_first(tmp_path):
    engine = LoopEngine()
    status, body = ask(guarded(tmp_path, engine, flag=True), max_tokens=4000, thinking_budget=40)
    ids = body["providerone"]["token_ids"]
    assert status == 200 and ids[39:43] == CLOSE and "thinking_loop" not in body["providerone"]
    assert len(engine.prompts) == 2
    engine = LoopEngine()
    status, body = ask(guarded(tmp_path, engine, flag=True), max_tokens=4000, thinking_budget=3000)
    assert status == 200 and body["providerone"]["thinking_loop"]["rule"] == "single" and len(engine.prompts) == 2


def test_a_stop_string_that_ends_the_reply_inside_the_forced_close_is_not_reported_as_a_close(tmp_path, capsys):
    engine = LoopEngine(width=4, thought="the " * 2000)        # no newline: the close's newline is the first one
    app = guarded(tmp_path, engine, flag=True)
    status, body = ask(app, max_tokens=4000, stop=["\n"])
    ids = body["providerone"]["token_ids"]
    assert status == 200 and len(engine.prompts) == 1 and ids[-1] == 10 and END not in ids
    assert "thinking_loop" not in body["providerone"] and stats.snapshot(app)["thinking_loop_guard"]["closed"] == 0
    assert "thinking loop guard" not in capsys.readouterr().out


def test_stats_and_metrics_count_closes_by_rule(tmp_path):
    app = guarded(tmp_path, LoopEngine(), flag=False)
    idle = stats.snapshot(app)["thinking_loop_guard"]
    assert idle == {"enabled": False, "closed": 0, "by_rule": {"single": 0, "pair": 0, "triple": 0}}
    for _ in range(2):
        assert ask(app, max_tokens=4000, thinking_loop_guard=True)[0] == 200
    assert ask(app, max_tokens=4000)[0] == 200                # off by the launch default: not counted
    app.thinking_loop_guard = True
    section = stats.snapshot(app)["thinking_loop_guard"]
    assert section == {"enabled": True, "closed": 2, "by_rule": {"single": 2, "pair": 0, "triple": 0}}
    text = metrics.render(app)
    assert "providerone:thinking_loop_guard_enabled 1\n" in text
    assert 'providerone:thinking_loop_closes_total{rule="single"} 2\n' in text
    assert 'providerone:thinking_loop_closes_total{rule="triple"} 0\n' in text


@pytest.mark.parametrize("flag, want", [([], False), (["--thinking-loop-guard"], True)])
def test_the_cli_flag_is_off_by_default_and_reaches_the_app(tmp_path, monkeypatch, request, flag, want):
    from types import SimpleNamespace

    from providerone import cli
    from tests.cli_server_fixture import cuda_cli_app, cuda_cli_engine, install_cli_server
    made = []
    family = SimpleNamespace(title="Test family", model_type="test",
                             package=SimpleNamespace(cuda_engine=lambda *a, **k: cuda_cli_engine(max_len=8192)))
    monkeypatch.setattr(server, "App", lambda *a, **k: made.append(k) or cuda_cli_app(effective_context_window=8192))
    install_cli_server(monkeypatch, request, server)
    args = cli.build_parser().parse_args(["serve", str(tmp_path), "--backend", "cuda", "--no-drafts", *flag])
    assert args.thinking_loop_guard is want
    assert cli._serve_cuda(args, family, tmp_path, 8192) == 0 and made[0]["thinking_loop_guard"] is want


# --- Gemma's channel markers: the intent decides where the thought is -----------------------------------------

CHANNEL, CHANNEL_END = 1004, 1005
GEMMA_SPECIAL = {"<|channel>": CHANNEL, "<channel|>": CHANNEL_END}


class GemmaTokens(Tokens):
    """Characters as code points; Gemma's channel markers as single tokens."""

    def encode(self, text, **kwargs):
        ids, at = [], 0
        while at < len(text):
            special = next((s for s in GEMMA_SPECIAL if text.startswith(s, at)), None)
            ids.append(GEMMA_SPECIAL[special] if special else ord(text[at]))
            at += len(special) if special else 1
        return type("Encoding", (), {"ids": ids})()

    def decode(self, ids, **kwargs):
        names = {v: k for k, v in GEMMA_SPECIAL.items()}
        return "".join(names.get(i, "" if i == EOS else chr(i)) for i in ids)

    def token_to_id(self, text):
        return GEMMA_SPECIAL.get(text)


class GemmaLoopEngine:
    """A first run writes ``reply``; a continuation (after a forced close) answers "Answer."."""

    eos = (EOS,)

    def __init__(self, reply, width=3):
        self.reply, self.width, self.prompts = reply, width, []

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True):
        self.prompts.append(list(prompt))
        reply = (self.reply if len(self.prompts) == 1 else [*chars("Answer."), EOS])[:max_tokens]
        for at in range(0, len(reply), self.width):
            if on_tokens(reply[at:at + self.width]):
                break
        return {"rounds": 1}


def gemma_app(tmp_path, engine, opened):
    template = ("{% for m in messages %}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{% endfor %}<|turn>model\n"
                + ("{% if enable_thinking %}<|channel>thought\n{% endif %}" if opened else ""))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    app = server.App.__new__(server.App)
    app.engine, app.served, app.tok, app.model_dir = engine, "fake-gemma", GemmaTokens(), tmp_path
    app.template = ChatTemplate(tmp_path)
    app._prompt_reuse = server.PromptReuse()
    app.default_thinking, app.reasoning_effort, app.thinking_budget, app.thinking_loop_guard = True, None, 0, True
    app.sampling, app.max_tokens = {"temperature": 0.0}, 4000
    app.native_context_window = app.context_window = 0
    app.lock = threading.Lock()
    app.vision = None
    return app


GEMMA_CLOSE = [10, CHANNEL_END, 10, 10]


@pytest.mark.parametrize("stream", [False, True])
def test_gemma_prompt_opened_thought_is_guarded_from_the_first_token(tmp_path, stream):
    engine = GemmaLoopEngine([*chars(LOOP * 40), CHANNEL_END, *chars("ok"), EOS])
    status, body = ask(gemma_app(tmp_path, engine, opened=True), stream, max_tokens=4000)
    reasoning, content, block = parts(body, stream)
    ids, cut = block["token_ids"], (FIRED // 3 + 1) * 3
    assert status == 200 and ids[cut:cut + 4] == GEMMA_CLOSE and block["thinking_loop"]["at"] == cut + 1
    assert content == "Answer." and reasoning.rstrip("\n") == GemmaTokens().decode(ids[:cut]).rstrip("\n")


@pytest.mark.parametrize("stream", [False, True])
def test_gemma_reply_opened_thought_is_guarded_after_its_opener(tmp_path, stream):
    reply = [CHANNEL, *chars("thought\n"), *chars(LOOP * 40), CHANNEL_END, *chars("ok"), EOS]
    engine = GemmaLoopEngine(reply)
    status, body = ask(gemma_app(tmp_path, engine, opened=False), stream, max_tokens=4000)
    reasoning, content, block = parts(body, stream)
    ids = block["token_ids"]
    at = block["thinking_loop"]["at"]
    assert status == 200 and ids[at - 1:at + 3] == GEMMA_CLOSE and at > 9 + FIRED
    assert content == "Answer." and "Actually" in reasoning and "Actually" not in content


@pytest.mark.parametrize("stream", [False, True])
def test_gemma_reply_without_a_thought_is_never_cut(tmp_path, stream):
    reply = [*chars(LOOP * 40), EOS]                          # a direct answer repeating itself
    engine = GemmaLoopEngine(reply)
    status, body = ask(gemma_app(tmp_path, engine, opened=False), stream, max_tokens=4000)
    reasoning, content, block = parts(body, stream)
    assert status == 200 and len(engine.prompts) == 1 and "thinking_loop" not in block
    assert block["token_ids"] == reply and content == LOOP * 40 and not reasoning
