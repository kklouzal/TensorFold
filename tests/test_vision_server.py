"""Image prompt and cache boundaries exercised without accelerator imports or model weights."""

from __future__ import annotations

import base64
import io
import sys
import threading
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

from providerone.cuda.prompt_reuse import PromptReuse
from providerone.cuda.server import App
from providerone.cuda.streams import PrefixCache
from providerone.families.qwen3_5.cuda.engine import Qwen27Engine
from providerone.server.errors import RequestError
from providerone.server.messages import normalize_messages
from providerone.server.prompts import prepare_images
from tests.cli_server_fixture import prepared_chat_template


@pytest.fixture(autouse=True)
def block_accelerators(monkeypatch):
    for name in ("mlx", "mlx.core", "mlx.nn", "mlx_lm", "mlx_vlm", "torch", "triton"):
        monkeypatch.setitem(sys.modules, name, None)


def image_messages(color="red"):
    image = pytest.importorskip("PIL.Image")
    output = io.BytesIO()
    image.new("RGB", (2, 2), color).save(output, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(output.getvalue()).decode()
    return [{"role": "user", "content": [
        {"type": "text", "text": "before"}, {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "after"},
    ]}]


class Frontend:
    def __init__(self, tokens=(10, 11, 12, 13)):
        self.tokens = tokens
        self.calls = []

    def prepare(self, rendered, images, *, max_prompt_tokens):
        self.calls.append((rendered, images, max_prompt_tokens))
        if max_prompt_tokens is not None and len(self.tokens) > max_prompt_tokens:
            raise ValueError("expanded image prompt exceeds the context limit")
        return NS(token_ids=self.tokens, image_hashes=tuple(image.content_hash for image in images))


class Tokenizer:
    def __init__(self):
        self.calls = []

    def token_to_id(self, token):
        return None

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return "rendered with image markers"

    def encode(self, text, **kwargs):
        return [21, 22] if not kwargs else NS(ids=[21, 22])

    def decode(self, tokens, **kwargs):
        return "".join(chr(token) for token in tokens)


def cuda_app(frontend, tmp_path):
    app = App.__new__(App)
    app.sampling = {}
    app.tok, app.vision = Tokenizer(), frontend
    app.context_window, app.native_context_window = 32, 64
    app.max_tokens, app.default_thinking = 8, False
    app.lock, app.served = threading.Lock(), "test-model"
    app.template_calls = []
    app.engine_calls = []

    app.template = prepared_chat_template(tmp_path, "rendered prompt")
    app._prompt_reuse = PromptReuse()                   # as App.__init__
    original_render = app.template.render

    def render(messages, **kwargs):
        normalized = normalize_messages(messages, allow_images=kwargs.get("allow_images", False))
        app.template_calls.append((normalized, kwargs))
        return original_render(messages, **kwargs)

    def generate(prompt, max_tokens, sampling, on_tokens, draft=True, **kwargs):
        app.engine_calls.append((prompt, max_tokens, sampling, draft, kwargs))
        on_tokens([65])
        return {"cached": 0}

    app.template.render = render
    app.engine = NS(generate=generate, eos=(0,), context_window=32)
    app.sampling_for = lambda *args, **kwargs: None
    return app


def test_normalize_images_preserves_parts_and_instruction_order():
    messages = [{"role": "developer", "content": "first"}, {"role": "system", "content": "second"},
                *image_messages(), {"role": "developer", "content": "later"}]
    result = normalize_messages(messages, allow_images=True, late_system="user")
    assert result[0] == {"role": "system", "content": "first\n\nsecond"}
    assert result[1] == messages[2] and isinstance(result[1]["content"], list)
    assert result[2] == {"role": "user", "content": "later"}
    assert messages[0]["role"] == "developer"


@pytest.mark.parametrize("role", ["system", "developer", "assistant"])
def test_normalize_rejects_images_outside_user_and_tool_roles(role):
    messages = image_messages()
    messages[0]["role"] = role
    with pytest.raises(RequestError, match="only in user and tool"):
        normalize_messages(messages, allow_images=True)


def tool_result_messages():
    """An agent's history: a call, its screenshot as the tool result, and the next user turn."""
    shot = image_messages("blue")[0]["content"][1]
    call = {"id": "call_1", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}
    return [{"role": "user", "content": "open the page"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "the page"}, shot]},
            {"role": "user", "content": "what does it say?"}]


def test_normalize_keeps_a_tool_result_s_images_and_refuses_them_without_vision():
    messages = tool_result_messages()
    result = normalize_messages(messages, allow_images=True)
    assert result[2] == messages[2] and isinstance(result[2]["content"], list)
    with pytest.raises(RequestError, match="text parts only"):
        normalize_messages(messages)               # a text-only server still says so


def test_cuda_prepare_accepts_a_tool_result_s_image(tmp_path):
    app = cuda_app(Frontend(), tmp_path)
    prepared = app.prepare({"messages": tool_result_messages(), "max_tokens": 2}, True)
    assert prepared.prompt == [10, 11, 12, 13] and prepared.vision is not None
    rendered, kwargs = app.template_calls[0]
    assert kwargs["allow_images"] is True and rendered[2]["content"][1] == {"type": "image", "detail": "auto"}


def test_normalize_images_are_opt_in_and_audio_remains_unsupported():
    with pytest.raises(RequestError, match="text parts only"):
        normalize_messages(image_messages())
    messages = image_messages()
    messages[0]["content"].append({"type": "input_audio", "input_audio": {"data": "x"}})
    with pytest.raises(RequestError, match="text and image_url"):
        normalize_messages(messages, allow_images=True)
    assert normalize_messages([{"role": "user", "content": [{"type": "text", "text": "a"},
                                                               {"type": "text", "text": "b"}]}],
                              allow_images=True)[0]["content"] == "ab"


def test_prepare_images_decodes_cpu_and_passes_expanded_tokens():
    frontend, templates = Frontend(), []
    prepared = prepare_images(frontend, image_messages(), lambda value: templates.append(value) or "rendered",
                              context_limit=8)
    assert prepared.tokens == [10, 11, 12, 13]
    assert prepared.vision.image_hashes == (frontend.calls[0][1][0].content_hash,)
    assert templates[0][0]["content"][1] == {"type": "image", "detail": "auto"}
    assert frontend.calls[0][2] == 8 and frontend.calls[0][1][0].pixels == bytes([255, 0, 0]) * 4


def test_prepare_images_preserves_zero_capacity():
    with pytest.raises(RequestError, match="context limit"):
        prepare_images(Frontend(), image_messages(), str, context_limit=0)


def test_prepare_images_errors_are_request_refusals():
    with pytest.raises(RequestError, match="--vision"):
        prepare_images(None, image_messages(), str)
    messages = image_messages()
    messages[0]["content"][1]["image_url"]["url"] = "data:image/png;base64,aW52YWxpZA=="
    with pytest.raises(RequestError, match="invalid or unsupported"):
        prepare_images(Frontend(), messages, str)
    with pytest.raises(RequestError, match="context limit"):
        prepare_images(Frontend(), image_messages(), str, context_limit=3)


def test_an_image_prompt_past_the_window_is_context_length_exceeded():
    from providerone.server.errors import CONTEXT_LIMIT, ContextLengthError

    class Long(Frontend):
        def prepare(self, rendered, images, *, max_prompt_tokens):
            raise ValueError(f"{CONTEXT_LIMIT} {max_prompt_tokens} tokens: the expanded image prompt has 40 tokens")

    with pytest.raises(ContextLengthError, match="maximum context length is 8 tokens") as caught:
        prepare_images(Long(), image_messages(), str, context_limit=8)
    assert caught.value.code == "context_length_exceeded"
    with pytest.raises(RequestError) as other:                        # other image refusals carry no code
        prepare_images(Frontend(), image_messages(), str, context_limit=3)
    assert not isinstance(other.value, ContextLengthError)


def test_cuda_prepare_forwards_images_and_checks_expanded_context(tmp_path):
    app = cuda_app(Frontend(), tmp_path)
    body = {"messages": image_messages(), "max_tokens": 2, "chat_template_kwargs": {"enable_thinking": True}}
    prepared = app.prepare(body, True)
    assert prepared.prompt == [10, 11, 12, 13] and prepared.vision is not None and prepared.thinking
    assert app.template_calls[0][1]["allow_images"] is True
    app.engine.context_window = 5
    with pytest.raises(RequestError, match="4 tokens.*2 reply tokens"):
        app.prepare(body, True)
    assert not app.engine_calls


def test_cuda_prepare_rejects_expanded_prompt_before_engine_submission(tmp_path):
    app = cuda_app(Frontend(tuple(range(40))), tmp_path)
    with pytest.raises(RequestError, match="expanded image prompt"):
        app.prepare({"messages": image_messages()}, True)
    assert not app.engine_calls


@pytest.mark.parametrize("image", [False, True])
@pytest.mark.parametrize("draft", [False, True])
def test_cuda_run_forwards_vision_without_changing_text_call_options(image, draft, tmp_path):
    app = cuda_app(Frontend(), tmp_path)
    messages = image_messages() if image else [{"role": "user", "content": "text"}]
    body = {"messages": messages, "draft": draft, "max_tokens": 2}
    prepared = app.prepare(body, True)
    deltas = []
    result = app.run(body, True, lambda chunk: deltas.append(chunk) or True, prepared=prepared)
    prompt, count, sampling, received_draft, options = app.engine_calls[0]
    assert prompt == prepared.prompt and count == 2 and sampling is None and received_draft is draft
    assert options == ({"vision": prepared.vision} if image else {})
    assert result["content"] == "A" and deltas == [{"content": "A"}]


def fake_decode(monkeypatch):
    module = ModuleType("providerone.families.qwen3_5.cuda.decode")
    calls = []

    def prefill(weights, prompt, sampling, drafter, *, state=None, vision=None, keep_at=None, **_):
        calls.append((list(prompt), state, vision))
        st = NS(pos=len(prompt))
        return (st, 65) if keep_at is None else (st, 65, (NS(pos=keep_at), None))

    module.prefill = prefill
    module.draft_decode = lambda *args, **kwargs: NS(seconds=0, rounds=1, widths=[2], drafted_rows=1, accepted_drafts=0)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    engine = Qwen27Engine.__new__(Qwen27Engine)
    engine.context_window, engine.scheduler, engine.tp = 32, None, 1
    engine.w, engine.draft, engine.max_rows, engine.allow_copy = NS(), None, 4, True
    engine.cache, engine.points = PrefixCache(8), None
    engine.cache.add([1, 2], NS(pos=2), None)
    engine.vision = NS(encode=lambda prepared, prompt: NS(identity=prepared, tokens=tuple(prompt)))
    return engine, calls


def test_cuda_different_images_always_prefill_fresh_and_preserve_text_cache(monkeypatch):
    engine, calls = fake_decode(monkeypatch)
    old_cache = engine.cache.entries[:]
    first, second = object(), object()
    one = engine.generate([1, 2, 3], 2, None, lambda ids: False, vision=first)
    two = engine.generate([1, 2, 3], 2, None, lambda ids: False, vision=second)
    assert calls[0][1] is None and calls[1][1] is None
    assert calls[0][2].identity is first and calls[1][2].identity is second
    assert one["cached"] == two["cached"] == 0 and engine.cache.entries == old_cache
    text = engine.generate([1, 2, 3, 4], 2, None, lambda ids: False)
    assert calls[2][1] is old_cache[0][1] and calls[2][2] is None and text["cached"] == 2
    assert engine.cache.entries[-1][0] == [1, 2, 3]            # a text prompt's entry ends one token early


def test_cuda_concurrent_submission_receives_prepared_vision(monkeypatch):
    engine, _ = fake_decode(monkeypatch)
    submissions = []
    engine.scheduler = NS(submit=lambda *args, **kwargs: submissions.append((args, kwargs)))
    vision = object()
    engine.generate([1, 2, 3], 2, None, lambda ids: False, vision=vision)
    engine.generate([1, 2, 3], 2, None, lambda ids: False)
    assert submissions[0][1] == {"stop_eos": True, "vision": vision} and submissions[1][1] == {"stop_eos": True}


def test_prepare_images_fetches_urls_only_when_the_frontend_allows(monkeypatch):
    from providerone.vision import images

    messages = image_messages()
    part = messages[0]["content"][1]
    data = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
    part["image_url"] = {"url": "https://example.com/image.png"}
    monkeypatch.setattr(images, "fetch_image", lambda *args, **kwargs: (data, "image/png"))
    with pytest.raises(RequestError, match="--vision-urls"):
        prepare_images(Frontend(), messages, str)
    frontend = Frontend()
    frontend.allow_urls = True
    assert prepare_images(frontend, messages, str).tokens == [10, 11, 12, 13]


def test_image_preparation_is_bounded_and_refuses_with_capacity_errors(monkeypatch):
    import threading

    from providerone.server import prompts
    from providerone.server.errors import CapacityError

    monkeypatch.setattr(prompts, "IMAGE_SLOTS", threading.BoundedSemaphore(1))
    monkeypatch.setattr(prompts, "IMAGE_WAITERS", threading.BoundedSemaphore(1))
    monkeypatch.setattr(prompts, "IMAGE_WAIT_S", 0.01)
    held = prompts.image_slot()
    with pytest.raises(CapacityError, match="busy"):          # a slot never frees within the wait
        prompts.image_slot()
    assert prompts.IMAGE_WAITERS.acquire(blocking=False)      # the waiter it took was given back
    with pytest.raises(CapacityError, match="queue is full"):  # every waiter place taken: refused at once
        prompts.image_slot()
    prompts.IMAGE_WAITERS.release()
    held.release()
    prompts.image_slot().release()


def test_a_streaming_frontend_decodes_many_images_alone_but_renders_and_encodes_beside_others(monkeypatch):
    """MANY_IMAGES bounds one multi-image request's decoded images at a time: a streaming frontend takes it at its
    first image and gives it back after its last, so its prompt text renders and encodes outside it; an early stop
    gives it back; a wait that runs out is a capacity refusal; a count reaches the frontend."""
    import threading

    from providerone.server import prompts
    from providerone.server.errors import CapacityError
    from providerone.vision.images import ImageCache, ImageLimits

    lock = threading.BoundedSemaphore(1)
    monkeypatch.setattr(prompts, "MANY_IMAGES", lock)
    monkeypatch.setattr(prompts, "IMAGE_SLOTS", threading.BoundedSemaphore(1))

    def free():
        if lock.acquire(blocking=False):
            lock.release()
            return True
        return False

    class Stream:
        image_limits = ImageLimits(max_images=None)

        def __init__(self, stop_after=None):
            self.seen, self.stop_after = [], stop_after
            self.image_cache = ImageCache(0)

        def prepare_image_stream(self, rendered, images, count, *, max_prompt_tokens=None, count_only=False):
            self.seen.append(("encode", free(), count, count_only))
            for index, image in enumerate(images):
                self.seen.append(("image", free()))
                if index == self.stop_after:
                    raise ValueError("expanded image prompt exceeds the context")
            self.seen.append(("expand", free()))
            return NS(token_ids=(1, 2))

    def render(_messages):
        stream.seen.append(("render", free()))
        return "rendered"

    two = [{"role": "user", "content": [*image_messages()[0]["content"], image_messages("blue")[0]["content"][1]]}]
    stream = Stream()
    assert prepare_images(stream, two, render, count_only=True).tokens == [1, 2]
    assert stream.seen == [("render", True), ("encode", True, 2, True), ("image", False), ("image", False),
                           ("expand", True)]
    stream = Stream()
    prepare_images(stream, image_messages(), render)             # one image: never takes it
    assert stream.seen == [("render", True), ("encode", True, 1, False), ("image", True), ("expand", True)]
    stream = Stream(stop_after=0)
    with pytest.raises(RequestError, match="context") as refused:
        prepare_images(stream, two, render)
    assert not isinstance(refused.value, CapacityError) and free()
    monkeypatch.setattr(prompts, "IMAGE_WAIT_S", 0.01)
    stream = Stream()
    lock.acquire()
    try:
        with pytest.raises(CapacityError, match="busy"):
            prepare_images(stream, two, render)
    finally:
        lock.release()
    assert stream.seen[-1] == ("encode", False, 2, False) and free()
    assert prompts.IMAGE_SLOTS.acquire(blocking=False)           # the slot was given back
    prompts.IMAGE_SLOTS.release()


def test_request_log_redacts_every_image_part():
    from providerone.server.failure_capture import redact_media

    body = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "low"}}]}]}
    logged = redact_media(body)
    assert logged["messages"][0]["content"][1] == {"type": "image_url", "image_url": {"url": "<redacted>"}}
    assert logged["messages"][0]["content"][0] == body["messages"][0]["content"][0] and logged["model"] == "m"
    assert body["messages"][0]["content"][1]["image_url"]["url"].startswith("data:")    # the request is untouched


def test_cuda_required_call_continuation_keeps_the_images(monkeypatch, tmp_path):
    from providerone.vision import qwen_processing

    app = cuda_app(Frontend(), tmp_path)
    app.vision.frontend = NS(config={"image_token_id": 7})
    grown = []
    monkeypatch.setattr(qwen_processing, "continued",
                        lambda prepared, ids, config: grown.append((prepared, list(ids), config)) or NS(ids=list(ids)))
    cuts = iter([(0, [1000])])
    app._call_gate = lambda prompt, tools, *, thinking=False: NS(cut=lambda new: next(cuts, None), observe=lambda token: None)
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
    body = {"messages": image_messages(), "max_tokens": 4, "tools": tools, "tool_choice": "required"}
    prepared = app.prepare(body, True)
    app.run(body, True, lambda chunk: True, prepared=prepared)
    first, second = app.engine_calls[0], app.engine_calls[1]
    assert first[0] == prepared.prompt and first[4] == {"vision": prepared.vision}
    assert second[0] == [*prepared.prompt, 1000] and second[4] == {"vision": NS(ids=second[0])}
    assert grown == [(prepared.vision, second[0], {"image_token_id": 7})]
