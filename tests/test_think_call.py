"""A tool call written inside a think block that never closes reaches tool_calls (#60), on the CUDA server,
streamed and not; a call only mentioned before the block closes stays reasoning."""

from __future__ import annotations

import json
import threading
from typing import Any

import pytest

from tensorfold.cuda.chat_template import ChatTemplate
from tensorfold.server.text import CHANNEL_MARKERS, split_thinking

CALL = "<tool_call>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
REASONING = "The user wants the files listed. I will run ls.\n"
TOOLS = [{"type": "function", "function": {"name": "terminal", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}}}}]


def test_a_call_in_an_unclosed_block_is_the_answer_and_never_streams_as_reasoning():
    reply = REASONING + CALL
    sent = ""
    for n in range(1, len(reply) + 1):
        reasoning, answer = split_thinking(reply[:n], finished=False)
        assert reasoning.startswith(sent) and "<tool" not in reasoning and answer == ""
        sent = reasoning
    assert split_thinking(reply, finished=True) == (REASONING, CALL)
    assert sent == REASONING


def test_a_mention_before_the_block_closes_stays_reasoning():
    reply = REASONING + CALL + "\nNo, first check the path.\n</think>\n\nDone."
    assert split_thinking(reply, finished=True) == (REASONING + CALL + "\nNo, first check the path.\n", "Done.")
    assert split_thinking(REASONING + CALL[:-5], finished=True) == (REASONING + CALL[:-5], "")    # an unfinished call


def test_gemma_calls_inside_its_open_thought_channel():
    call = '<|tool_call>call:terminal{command:<|"|>ls<|"|>}<tool_call|>'
    reply = CHANNEL_MARKERS[0] + "\nList files.\n" + call
    assert split_thinking(reply, finished=True, markers=CHANNEL_MARKERS) == ("List files.\n", call)


# -- the Mac server: scripted tokens through ChatApp and the HTTP handler --------------------------------------------

PIECES = ["<p>", "<q>", "<a>", "<|im_end|>", REASONING, "<tool_call>", "\n<function=terminal>\n",
          "<parameter=command>\n", "ls\n</parameter>\n", "</function>\n", "</tool_call>"]
EOS = 3
SCRIPT = [4, 5, 6, 7, 8, 9, 10, EOS]


def events(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]


# -- the CUDA server: an engine that writes the same reply ------------------------------------------------------------

# the call as written, and missing only its final closer (the end parser closes it): either way the reasoning ends
# where the call starts, and its markup is never reasoning_content
@pytest.mark.parametrize("call", [CALL, CALL[:-len("</tool_call>")]], ids=["closed", "closer_missing"])
def test_the_cuda_server_returns_the_call(tmp_path, call):
    import re

    from tensorfold.cuda import server
    from tests.test_cuda_admission import http_server, post as cuda_post

    special = {"<tool_call>": 1000, "</tool_call>": 1001}

    class Tokens:
        def encode(self, text, **kwargs):
            parts = re.split("(<tool_call>|</tool_call>)", text)
            return type("Encoding", (), {"ids": [i for p in parts for i in ([special[p]] if p in special
                                                                             else [ord(c) for c in p])]})()

        def decode(self, ids, **kwargs):
            names = {v: k for k, v in special.items()}
            return "".join(names.get(i, "" if i == 0 else chr(i)) for i in ids)

        def token_to_id(self, text):
            return special.get(text)

    class Engine:
        eos = (0,)

        def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True):
            reply = Tokens().encode(REASONING + call).ids + [0]
            for at in range(0, len(reply), 4):
                on_tokens(reply[at:at + 4])
            return {"rounds": 1}

    def app_for(tmp_path, engine):
        template = "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}assistant:<think>"
        (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
        app = server.App.__new__(server.App)
        app.engine, app.served, app.tok = engine, "fake-cuda", Tokens()
        app.template = ChatTemplate(tmp_path)
        app.default_thinking, app.sampling, app.max_tokens = True, {"temperature": 0.0}, 256
        app.native_context_window = app.context_window = 0
        app.lock = threading.Lock()
        return app

    app = app_for(tmp_path, Engine())
    for stream in (False, True):
        with http_server(app) as port:
            status, body = cuda_post(port, {"messages": [{"role": "user", "content": "List files"}], "tools": TOOLS,
                                            "chat_template_kwargs": {"enable_thinking": True}, "stream": stream}, True)
        assert status == 200
        if stream:
            chunks = events(body)
            deltas = [c["choices"][0]["delta"] for c in chunks if c.get("choices")]
            assert "".join(d.get("reasoning_content", "") for d in deltas) == REASONING
            functions = [call["function"] for delta in deltas for call in delta.get("tool_calls", ())]
            assert [function["name"] for function in functions if "name" in function] == ["terminal"]
            assert json.loads("".join(function.get("arguments", "") for function in functions)) == {"command": "ls"}
            assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls" and "<tool_call>" not in body
        else:
            choice = json.loads(body)["choices"][0]
            assert choice["finish_reason"] == "tool_calls" and choice["message"]["reasoning_content"] == REASONING
            assert choice["message"]["tool_calls"][0]["function"]["name"] == "terminal" and "<tool_call>" not in body
    assert server.split_thinking is split_thinking


def test_a_stream_ends_with_what_the_final_reply_adds():
    from tensorfold.server.stopping import StopPolicy

    sent = []
    policy = StopPolicy({}, None, threading.Lock(), frozenset())
    policy.flush(sent.append, "Done <too", "thinking </thi", "Done ", "thinking ", tools=False)
    assert sent == [{"reasoning_content": "</thi"}, "<too"]
