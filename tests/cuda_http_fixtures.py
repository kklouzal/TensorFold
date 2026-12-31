"""Shared CPU-only checkpoint files for real CUDA HTTP preparation/admission tests, and their streams' events."""
import http.client
import json

from tokenizers import Tokenizer, models, pre_tokenizers


def model_directory(directory):
    words = ["[UNK]", "answer", "header", "thinking", "tools", "extra"] + [f"w{i}" for i in range(40)]
    tok = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(directory / "tokenizer.json"))
    template = ("{% for m in messages %}{{ m.content }} {% endfor %}header"
                "{% if enable_thinking %} thinking{% endif %}{% if tools %} tools{% endif %}"
                "{% if suffix %} {{ suffix }}{% endif %}")
    (directory / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    return directory


def events(text):
    """A streamed reply's JSON ``data:`` events, in order."""
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]


def post_json(server, path, payload):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    conn.request(
        "POST",
        path,
        body=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    response = conn.getresponse()
    body = response.read().decode("utf-8")
    conn.close()
    return response.status, body


TOOLS = [{"type": "function", "function": {"name": "measure", "parameters": {
    "type": "object", "properties": {"value": {"type": "integer"}}}}}]
CALL = '<tool_call><function=measure><parameter=value>{}</parameter></function></tool_call>'


def stream_calls(body):
    calls = {}
    for line in body.splitlines():
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        chunk = json.loads(line[5:])
        assert "providerone_error" not in chunk and "error" not in chunk
        for choice in chunk.get("choices", []):
            for call in choice["delta"].get("tool_calls", []):
                target = calls.setdefault(call["index"], {"name": "", "arguments": ""})
                target["name"] += call.get("function", {}).get("name", "")
                target["arguments"] += call.get("function", {}).get("arguments", "")
    return calls
