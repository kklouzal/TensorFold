"""Harness token counting uses native CPU preparation and preserves admission limits."""

import base64
import hashlib
import importlib.util
from http.client import HTTPMessage
from io import BytesIO
import json
import marshal
from pathlib import Path
import socket
import sys
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("tokenizers")
pytest.importorskip("jinja2")

from tokenizers import Tokenizer, models, pre_tokenizers

from providerone.cuda.server import App
from providerone.server.cancellation import RequestCancelled
from providerone.server.errors import CapacityError, RequestError
from providerone.vision.images import ImageLimits


@pytest.fixture(scope="module")
def bridge():
    path = Path(__file__).resolve().parents[1] / "deploy" / "gb10" / "providerone_harness.py"
    spec = importlib.util.spec_from_file_location("test_providerone_harness", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NoGenerationEngine:
    eos = (0,)
    context_window = 8
    vision = None

    def generate(self, *args, draft=True, constraint=None, **kwargs):
        raise AssertionError("token counting must not generate")

    def prefill(self, *args, **kwargs):
        raise AssertionError("token counting must not prefill")


TEMPLATE = ("{% for m in messages %}{{ m.content }} {% endfor %}header"
            "{% if enable_thinking %} thinking{% endif %}{% if tools %} tools{% endif %}")


def served_app(directory, template=TEMPLATE, *, separate_template=None, **options):
    """A real App over a small tokenizer; ``separate_template`` writes chat_template.jinja."""
    vocabulary = {"[UNK]": 0, "header": 1, "thinking": 2, "tools": 3, "w": 4}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    if separate_template is not None:
        (directory / "chat_template.jinja").write_text(separate_template)
    (directory / "config.json").write_text(json.dumps({"max_position_embeddings": 8}))
    return App(NoGenerationEngine(), directory, "served", aliases=("alias",),
               context_window=8, max_tokens=2, thinking_budget=0,
               sampling={"temperature": 0}, **options)


@pytest.fixture
def app(tmp_path):
    return served_app(tmp_path)


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def request(count=3, **options):
    return {"model": "served", "messages": [{"role": "user", "content": " ".join(["w"] * count)}],
            **options}


def test_native_template_count_and_inspection_without_generation(bridge, app):
    body = request(model="alias", return_tokens=True, return_prompt=True,
                   chat_template_kwargs={"enable_thinking": True},
                   tools=[{"type": "function", "function": {"name": "lookup", "parameters": {
                       "type": "object", "properties": {}}}}])
    capabilities = {"structured_output": True, "vision": False, "video": False}
    result = bridge.count_request(app, body, RequestError, capabilities)
    assert result == {"count": 6, "model": "alias", "context_length": 8,
                      "harness_tokenizer_version": bridge.BRIDGE_VERSION,
                      "tokens": [4, 4, 4, 1, 2, 3], "prompt": "w w w header thinking tools",
                      "capabilities": capabilities}


def test_oversized_history_count_preserves_generation_admission(bridge, app):
    body = request(20, max_tokens=2)
    assert bridge.count_request(app, body, RequestError)["count"] == 21
    assert app.effective_context_window == 8
    with pytest.raises(RequestError, match="context"):
        app.prepare(body, True)


def test_exported_fixed_padding_and_truncation_cannot_change_counting_or_generation(bridge, tmp_path):
    served_app(tmp_path)
    path = tmp_path / "tokenizer.json"
    exported = Tokenizer.from_file(str(path))
    exported.enable_padding(direction="left", length=4096)
    exported.enable_truncation(max_length=8)
    exported.save(str(path))
    original = path.read_bytes()
    app = App(NoGenerationEngine(), tmp_path, "served", context_window=8, max_tokens=2,
              thinking_budget=0, sampling={"temperature": 0})

    short = request(3, max_tokens=2, return_tokens=True)
    counted = bridge.count_request(app, short, RequestError)
    assert counted["count"] == 4 and counted["tokens"] == [4, 4, 4, 1]
    assert app.prepare(short, True).prompt == counted["tokens"]
    assert app.tokenize({"prompt": "w w w"})["tokens"] == [4, 4, 4]
    # ids that are not exact ints (a bool, a numpy integer) are sent as JSON ints
    np = pytest.importorskip("numpy")
    encode = app.tok.encode
    app.tok.encode = lambda *args, **kwargs: type("Encoded", (), {"ids": [np.int64(4), True]})()
    try:
        tokens = app.tokenize({"prompt": "w"})["tokens"]
    finally:
        app.tok.encode = encode
    assert tokens == [4, 1] and [type(t) for t in tokens] == [int, int] and json.dumps(tokens) == "[4, 1]"
    long = request(20, max_tokens=2, return_tokens=True)
    counted = bridge.count_request(app, long, RequestError)
    assert counted["count"] == 21 and counted["tokens"] == [4] * 20 + [1]
    with pytest.raises(RequestError, match="context"):
        app.prepare(long, True)
    assert path.read_bytes() == original


@pytest.mark.parametrize("body, problem", [
    ([], "JSON object"),
    ({}, "model"),
    (request(model="unknown"), "model"),
    (request(model=False), "model"),
    (request(return_tokens=1), "boolean"),
    (request(return_prompt=None), "boolean"),
    (request(messages={}), "messages must be a list"),
    (request(messages=[{"role": "unknown", "content": "w"}]), "role"),
    (request(chat_template_kwargs=[]), "chat_template_kwargs"),
    (request(top_p="invalid"), "top_p"),
    (request(max_tokens="invalid"), "max_tokens"),
    (request(reasoning_effort="unknown"), "reasoning_effort"),
    (request(response_format={"type": "unknown"}), "response_format"),
])
def test_native_validation_is_retained(bridge, app, body, problem):
    with pytest.raises(RequestError, match=problem):
        bridge.count_request(app, body, RequestError)


@pytest.mark.parametrize("inspection", ["return_tokens", "return_prompt"])
def test_inspection_budget_is_serialized_bytes_not_an_arbitrary_token_limit(bridge, app, inspection, monkeypatch):
    body = request(20_000, **{inspection: True})
    assert bridge.count_request(app, body, RequestError)["count"] == 20_001
    monkeypatch.setattr(bridge, "MAX_RETURN_BYTES", 100)
    with pytest.raises(RequestError, match="response exceeds 100 bytes"):
        bridge.count_request(app, request(100, **{inspection: True}), RequestError)
    assert bridge.count_request(app, request(20_000), RequestError)["count"] == 20_001


class CpuVision:
    allow_urls = False
    videos = False

    def __init__(self):
        self.calls = []

    def prepare(self, text, images, *, max_prompt_tokens):
        self.calls.append((text, images, max_prompt_tokens))
        if max_prompt_tokens is not None and max_prompt_tokens < 24:
            raise ValueError("expanded image prompt exceeds context")
        return SimpleNamespace(token_ids=[4] * 23 + [1])


@pytest.fixture
def image_body():
    Image = pytest.importorskip("PIL.Image")

    data = BytesIO()
    Image.new("RGB", (2, 2), (11, 22, 33)).save(data, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")
    return {"model": "served", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "w"}, {"type": "image_url", "image_url": {"url": url}}
    ]}]}


def test_image_expansion_uses_native_preparation_without_context_admission(bridge, app, image_body):
    app.vision = CpuVision()
    result = bridge.count_request(app, image_body, RequestError)
    assert result["count"] == 24 and result["context_length"] == 8
    assert app.vision.calls[0][2] is None
    image = app.vision.calls[0][1][0]
    assert (image.width, image.height, image.pixels) == (2, 2, bytes((11, 22, 33)) * 4)
    assert app.effective_context_window == 8
    with pytest.raises(RequestError, match="context"):
        app.prepare(image_body, True)
    assert app.vision.calls[-1][2] == 8


def test_counting_retains_image_count_and_pixel_safety_limits(bridge, app, image_body):
    app.vision = CpuVision()
    app.image_limits = ImageLimits(max_images=1)
    parts = image_body["messages"][0]["content"]
    parts.append(parts[-1])
    with pytest.raises(RequestError, match="at most 1 images"):
        bridge.count_request(app, image_body, RequestError)
    assert not app.vision.calls
    parts.pop()
    app.image_limits = ImageLimits(max_pixels=3)
    with pytest.raises(RequestError, match="pixel"):
        bridge.count_request(app, image_body, RequestError)
    assert not app.vision.calls


def assert_gate_resources_released(gate):
    held = []
    try:
        for _ in range(16):
            assert gate._waiters.acquire(blocking=False)
            held.append(True)
        assert not gate._waiters.acquire(blocking=False)
    finally:
        for _ in held:
            gate._waiters.release()
    assert gate._slot.acquire(blocking=False)
    gate._slot.release()


@pytest.mark.parametrize("phase", ["before_acquire", "after_acquire", "body"])
def test_preparation_gate_releases_resources_on_cancellation_and_failure(bridge, phase):
    gate = bridge.PreparationGate()
    answers = iter([phase == "before_acquire", phase == "after_acquire"])
    with pytest.raises(RequestCancelled if phase != "body" else RuntimeError):
        with gate.enter(lambda: next(answers), CapacityError, RequestCancelled):
            raise RuntimeError("preparation failed")
    assert_gate_resources_released(gate)


def test_preparation_gate_timeout_and_full_queue_release_resources(bridge, monkeypatch):
    gate = bridge.PreparationGate()
    gate._slot.acquire()
    clock = iter((0.0, bridge.PREPARATION_TIMEOUT_S + 1))
    with monkeypatch.context() as patch:
        patch.setattr(bridge.time, "monotonic", lambda: next(clock))
        with pytest.raises(CapacityError, match="busy"):
            with gate.enter(lambda: False, CapacityError, RequestCancelled):
                pytest.fail("busy preparation must not enter")
    gate._slot.release()
    assert_gate_resources_released(gate)
    for _ in range(16):
        gate._waiters.acquire()
    try:
        with pytest.raises(CapacityError, match="queue is full"):
            with gate.enter(lambda: False, CapacityError, RequestCancelled):
                pytest.fail("full queue must not enter")
    finally:
        for _ in range(16):
            gate._waiters.release()
    assert_gate_resources_released(gate)


def test_preparation_gate_serializes_concurrent_preparation(bridge):
    gate = bridge.PreparationGate()
    waiting, entered = threading.Event(), threading.Event()
    errors = []

    def cancelled():
        waiting.set()
        return False

    def worker():
        try:
            with gate.enter(cancelled, CapacityError, RequestCancelled):
                entered.set()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=worker)
    with gate.enter(lambda: False, CapacityError, RequestCancelled):
        thread.start()
        assert waiting.wait(2)
        assert not entered.is_set()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert not errors and entered.is_set()
    assert_gate_resources_released(gate)


def test_metadata_identifies_the_active_template_and_canonical_efforts(bridge, tmp_path):
    template = TEMPLATE + ("{% if reasoning_effort in ['low', 'medium'] %} brief"
                           "{% elif reasoning_effort == 'xhigh' %} deep{% endif %}")
    app = served_app(tmp_path, template, reasoning_effort="high")
    capabilities, fingerprint, provenance = bridge.capability_metadata(app)
    # Both actual render routes consume the switch; neither consumes replayed reasoning.
    assert capabilities == {
        "structured_output": importlib.util.find_spec("xgrammar") is not None,
        "vision": False, "video": False,
        "reasoning_efforts": ["low", "medium", "xhigh"],
        # the other canonical efforts render as these named levels (nearest, ties upward)
        "reasoning_effort_aliases": {"max": "xhigh", "high": "xhigh", "minimal": "low"},
        "default_reasoning_effort": "xhigh",            # the template's nearest named level, ties upward
        "thinking_control": {"keyword": "enable_thinking", "on_value": True, "off_value": False, "top_level": False},
        "default_thinking": False,
    }
    assert fingerprint == sha256(template)

    def code_sha256(function):
        return hashlib.sha256(marshal.dumps(function.__code__)).hexdigest()

    evidence = provenance.pop("capability_discovery")
    assert evidence["method"] == "stable_model_render_probes_v1" and len(evidence["routes"]) == 2
    assert all(route["thinking_control"] for route in evidence["routes"])
    assert provenance == {
        "server_version": "0.6.6", "bridge_version": bridge.BRIDGE_VERSION,
        "server_type": "providerone.cuda.server.App",
        "engine_type": f"{NoGenerationEngine.__module__}.NoGenerationEngine",
        "tokenizer_type": f"{Tokenizer.__module__}.{Tokenizer.__qualname__}",
        "server_prepare_sha256": code_sha256(App._prepare),
        "server_check_fields_sha256": code_sha256(app._check_fields),
        "engine_generate_sha256": code_sha256(NoGenerationEngine.generate),
        "code_identity": "python_runtime_bytecode",
        "python_version": sys.version.split()[0], "marshal_version": marshal.version,
        "tokenizer_sha256": sha256(app.tok.to_str()), "tokenizer_identity": "runtime_serialization",
        "template_source": "tokenizer_config.chat_template",
        "template_identity": "equivalent_active_compilation",
    }


@pytest.mark.parametrize("template, effort, efforts", [
    (TEMPLATE, None, []),
    (TEMPLATE, "high", []),                                             # no named levels: high resolves to xhigh
    (TEMPLATE + "{% if reasoning_effort == 'low' %} brief{% endif %}", "xhigh", ["low"]),  # xhigh stays xhigh
    (TEMPLATE + "{% if reasoning_effort == 'low' %} brief{% endif %}", "none", ["low"]),   # none is never canonical
])
def test_default_effort_is_omitted_when_unset_or_not_named_by_the_template(bridge, tmp_path, template, effort, efforts):
    capabilities, _, _ = bridge.capability_metadata(served_app(tmp_path, template, reasoning_effort=effort))
    assert capabilities["reasoning_efforts"] == efforts


@pytest.mark.parametrize("levels, aliases", [
    ((), {}),                                                           # names none: every effort renders as sent
    (("low",), {"max": "low", "high": "low", "medium": "low", "minimal": "low"}),  # xhigh stays xhigh: no alias
    (("low", "high", "max"), {"medium": "high", "minimal": "low"}),     # GLM-5.3: xhigh renders unnamed
])
def test_effort_aliases_are_what_coercion_renders(bridge, tmp_path, levels, aliases):
    from providerone.server.request_options import coerce_effort

    template = TEMPLATE + "".join(f"{{% if reasoning_effort == '{level}' %}} {level}{{% endif %}}" for level in levels)
    capabilities, _, _ = bridge.capability_metadata(served_app(tmp_path, template))
    assert capabilities["reasoning_efforts"] == sorted(levels)
    assert capabilities["reasoning_effort_aliases"] == aliases
    assert all(coerce_effort(effort, frozenset(levels)) == level for effort, level in aliases.items())
    assert "default_reasoning_effort" not in capabilities


def test_separate_template_file_takes_precedence_and_exact_source_is_hashed(bridge, tmp_path):
    source = "  café {{ messages }}\n"
    app = served_app(tmp_path, "different {{ messages }}", separate_template=source)
    _, fingerprint, provenance = bridge.capability_metadata(app)
    assert fingerprint == sha256(source)
    assert provenance["template_source"] == "chat_template.jinja"



@pytest.mark.parametrize("name", ["gemma4-chat-template-harness-20261119-t4.jinja",
                                  "gemma4-chat-template-harness-20261208-t4.jinja"])
def test_linear_scan_template_reports_its_source_file_fingerprint(bridge, tmp_path, name):
    # The server compiles the pinned GB10 templates with render-equivalent scan stops (compiled_source); the bridge
    # must still recognize that compilation as the file's and report the file's own SHA-256, the identity Harness pins.
    from providerone.cuda.chat_template import LINEAR_SCAN_SOURCES
    source = (Path(__file__).resolve().parents[1] / "deploy" / "gb10" / name).read_text(encoding="utf-8")
    assert sha256(source) in LINEAR_SCAN_SOURCES
    app = served_app(tmp_path, "different {{ messages }}", separate_template=source)
    for tools in (False, True):
        assert bridge._template_fingerprint(app, tools=tools) == (sha256(source), "chat_template.jinja")

@pytest.mark.parametrize("config", [
    json.dumps({"chat_template": "changed {{ messages }}{% if reasoning_effort == 'low' %} brief{% endif %}"}),
    json.dumps({"chat_template": "{% if"}),
    json.dumps({"chat_template": [{"name": "default", "template": TEMPLATE}]}),
    json.dumps({}), "[]", "{", b"\xff", None,
], ids=["changed", "invalid_jinja", "template_list", "no_template", "json_array", "malformed_json", "undecodable",
        "missing"])
def test_captured_active_source_survives_changed_or_unusable_later_files(bridge, tmp_path, config):
    active_source = TEMPLATE + "{% if reasoning_effort == 'medium' %} more{% endif %}"
    app = served_app(tmp_path, active_source)
    path = tmp_path / "tokenizer_config.json"
    if config is None:
        path.unlink()
    elif isinstance(config, bytes):
        path.write_bytes(config)
    else:
        path.write_text(config)
    capabilities, fingerprint, provenance = bridge.capability_metadata(app)
    assert fingerprint == sha256(active_source)
    assert provenance["template_identity"] == "equivalent_active_compilation"
    assert provenance["template_source"] == "tokenizer_config.chat_template"
    assert capabilities["reasoning_efforts"] == ["medium"]                  # the initialized template's, not the file's


def test_changed_block_is_rejected_even_when_root_code_is_unchanged(bridge, tmp_path):
    app = served_app(tmp_path, "{% block result %}active{% endblock %}")
    replacement = "{% block result %}changed{% endblock %}"
    candidate = app.template.template.environment.from_string(replacement)
    assert candidate.root_render_func.__code__ == app.template.template.root_render_func.__code__
    app.template.template.blocks["result"] = candidate.blocks["result"]  # actual active executable mutation
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": replacement}))
    assert bridge.capability_metadata(app)[1] is None


def test_changed_generated_binding_or_default_is_not_equivalent(bridge, tmp_path):
    app = served_app(tmp_path)
    root = app.template.template.root_render_func
    name = next(name for name in root.__code__.co_names if name in root.__globals__)
    root.__globals__[name] = object()
    assert bridge.capability_metadata(app)[1] is None
    app = served_app(tmp_path)
    root = app.template.template.root_render_func
    root.__defaults__ = (*root.__defaults__[:-1], object())
    assert bridge.capability_metadata(app)[1] is None


def test_changed_active_root_is_not_claimed_as_the_captured_source(bridge, tmp_path):
    app = served_app(tmp_path)
    replacement = app.template.template.environment.from_string("changed root {{ messages }}")
    app.template.template.root_render_func = replacement.root_render_func
    assert bridge.capability_metadata(app)[1] is None


def test_loaded_code_provenance_distinguishes_implementations_and_omits_unknown_code(bridge, app):
    initial = bridge.capability_metadata(app)[2]
    app.engine.generate = lambda *args, constraint=None, **kwargs: None
    changed = bridge.capability_metadata(app)[2]
    assert changed["engine_generate_sha256"] != initial["engine_generate_sha256"]
    assert changed["server_prepare_sha256"] == initial["server_prepare_sha256"]
    app.engine.generate = len
    assert "engine_generate_sha256" not in bridge.capability_metadata(app)[2]


class NativeHandler:
    def do_POST(self):
        return "native route"

    def _json(self, status, result, *, encoded=None):
        if encoded is not None:
            assert type(encoded) is bytes and json.loads(encoded) == result
        return status, result


def handler_post(bridge, app, payload, headers, path="/v1/tokenize", handler_type=None):
    handler_type = handler_type or bridge.make_handler_factory(lambda ignored: NativeHandler)(app)
    handler = handler_type()
    parsed_headers = HTTPMessage()
    for name, value in headers.items():
        parsed_headers[name] = value
    handler.path, handler.headers, handler.rfile = path, parsed_headers, BytesIO(payload)
    handler.close_connection = False
    handler.server = SimpleNamespace(stopping=threading.Event())
    connected, peer = socket.socketpair()
    try:
        connected.settimeout(7)
        handler.connection = connected
        result = handler.do_POST()
        assert connected.gettimeout() == 7
        return result
    finally:
        connected.close()
        peer.close()


def test_tokenize_route_and_native_route_delegation(bridge, app):
    payload = json.dumps(request()).encode()
    status, result = handler_post(bridge, app, payload, {"Content-Length": str(len(payload))},
                                 "/v1/tokenize/?probe=1")
    assert status == 200 and result["count"] == 4
    assert result["capabilities"]["vision"] is False
    assert result["capabilities"]["reasoning_efforts"] == []
    assert result["chat_template_sha256"] == sha256(TEMPLATE)
    assert result["provenance"]["template_identity"] == "equivalent_active_compilation"
    assert handler_post(bridge, app, payload, {}, "/v1/chat/completions") == "native route"


def test_tokenize_metadata_keeps_the_initialized_template_identity_after_file_changes(bridge, app):
    handler_type = bridge.make_handler_factory(lambda ignored: NativeHandler)(app)
    (app.model_dir / "tokenizer_config.json").write_text(json.dumps({"chat_template": "changed"}))
    payload = json.dumps(request()).encode()
    status, result = handler_post(bridge, app, payload, {"Content-Length": str(len(payload))},
                                  handler_type=handler_type)
    assert status == 200
    assert result["chat_template_sha256"] == sha256(TEMPLATE)


def test_tool_use_route_renders_counts_and_fingerprints_the_same_captured_source(bridge, tmp_path):
    tool_source = "tools " + TEMPLATE + "{% if reasoning_effort == 'low' %} thinking{% endif %}"
    app = served_app(tmp_path, {"default": TEMPLATE, "tool_use": tool_source})
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}]
    body = request(count=1, tools=tools, return_tokens=True)
    payload = json.dumps(body).encode()
    status, result = handler_post(bridge, app, payload, {"Content-Length": str(len(payload))})
    assert status == 200 and result["tokens"] == [3, 4, 1, 3]
    assert result["chat_template_sha256"] == sha256(tool_source)
    assert result["provenance"]["template_source"] == "tokenizer_config.chat_template[tool_use]"
    assert result["capabilities"]["reasoning_efforts"] == ["low"]
    disabled = json.dumps({**body, "tool_choice": "none"}).encode()
    status, result = handler_post(bridge, app, disabled, {"Content-Length": str(len(disabled))})
    assert status == 200 and result["tokens"] == [4, 1]
    assert result["chat_template_sha256"] == sha256(TEMPLATE)


def test_app_reuses_engine_template_snapshot_after_files_change(tmp_path):
    app = served_app(tmp_path)
    captured = app.template
    engine = NoGenerationEngine()
    engine.chat_template = captured
    # Change only the captured template; tokenizer metadata remains independently valid.
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": "changed after capture"}))
    reused = App(engine, tmp_path, "served")
    assert reused.template is captured
    assert reused._prepare(request(count=1), True).prompt == [4, 1]


def test_captured_template_does_not_authorize_invalid_tokenizer_metadata(tmp_path):
    app = served_app(tmp_path)
    engine = NoGenerationEngine()
    engine.chat_template = app.template
    (tmp_path / "tokenizer_config.json").write_text("invalid after capture")
    with pytest.raises(json.JSONDecodeError):
        App(engine, tmp_path, "served")


@pytest.mark.parametrize("payload, headers, problem", [
    (b"{}", {}, "body must be nonempty"),
    (b"", {"Content-Length": "0"}, "body must be nonempty"),
    (b"{}", {"Content-Length": "invalid"}, "Content-Length must contain a decimal byte count"),
    (b"{}", {"Content-Length": str(96 * 1024**2 + 1)}, "exceeds the 96 MiB limit"),
    (b"{}", {"Content-Length": "3"}, "ended before Content-Length"),
    (b"{}", {"Content-Length": "2", "Transfer-Encoding": "chunked"}, "Content-Length and Transfer-Encoding cannot be combined"),
    (b"[}", {"Content-Length": "2"}, "valid UTF-8 JSON"),
    (b"\xff", {"Content-Length": "1"}, "valid UTF-8 JSON"),
    (b"{\"x\":NaN}", {"Content-Length": "9"}, "valid UTF-8 JSON"),
    (b"[]", {"Content-Length": "2"}, "JSON object"),
])
def test_tokenize_http_boundary_refusals(bridge, app, payload, headers, problem):
    status, result = handler_post(bridge, app, payload, headers)
    assert status == 400
    assert problem in result["error"]["message"]


def test_harness_factory_accepts_positive_launch_defaults(bridge, app):
    app.thinking_budget = 2048
    factory = bridge.make_handler_factory(lambda ignored: NativeHandler)
    payload = json.dumps(request()).encode()
    status, result = handler_post(bridge, app, payload, {"Content-Length": str(len(payload))}, handler_type=factory(app))
    assert status == 200 and result["count"] == 4


def test_launcher_pin_matches_owned_package_source(bridge):
    import providerone
    assert bridge.PROVIDERONE_VERSION == providerone.__version__ == '0.6.6'


@pytest.fixture
def matching_install(bridge):
    import providerone
    from importlib import metadata
    try:
        installed = metadata.version('providerone')
    except metadata.PackageNotFoundError:
        pytest.skip('launcher qualification needs an installed owned ProviderOne distribution')
    if installed != bridge.PROVIDERONE_VERSION or providerone.__version__ != bridge.PROVIDERONE_VERSION:
        pytest.skip('launcher qualification needs matching installed/module ProviderOne 0.6.6')
    return installed


@pytest.mark.parametrize('module_version,installed_version', [('0.6.1', '0.6.6'), ('0.6.6', '0.6.1'),
                                                              ('0.6.7', '0.6.7')])
def test_launcher_refuses_inexact_versions_before_cli_loading(bridge, monkeypatch, capsys,
                                                              module_version, installed_version):
    import providerone
    from importlib import metadata
    from providerone import cli
    calls = []
    monkeypatch.setattr(providerone, '__version__', module_version)
    monkeypatch.setattr(metadata, 'version', lambda name: installed_version)
    monkeypatch.setattr(cli, 'main', lambda args: calls.append(args))
    assert bridge.main(['serve', 'controlled-model', '--backend', 'cuda', '--thinking-budget', '0']) == 2
    assert calls == []
    assert 'requires owned ProviderOne 0.6.6' in capsys.readouterr().err


def test_launcher_refuses_missing_installed_distribution(bridge, monkeypatch, capsys):
    from importlib import metadata
    def absent(name):
        raise metadata.PackageNotFoundError(name)
    monkeypatch.setattr(metadata, 'version', absent)
    assert bridge.main(['serve', 'controlled-model']) == 2
    assert 'requires installed ProviderOne 0.6.6' in capsys.readouterr().err


@pytest.mark.parametrize('fail', [False, True])
def test_launcher_binds_both_preimported_cli_factory_surfaces_and_restores_after_dispatch(
        bridge, matching_install, app, monkeypatch, fail):
    from providerone import cli
    from providerone.cuda import http, server
    native = http.make_handler
    assert server.make_handler is native
    primary = KeyboardInterrupt('controlled launcher dispatch interruption')
    called = []
    def dispatch(arguments):
        called.append(arguments)
        assert http.make_handler is server.make_handler
        assert http.make_handler is not native
        # Use the actual CLI import surface and patched handler, with generation forbidden.
        patched = server.make_handler(app)
        base = native(app)
        assert patched.do_POST is not base.do_POST
        if fail:
            raise primary
        return 17
    monkeypatch.setattr(cli, 'main', dispatch)
    arguments = ['serve', 'controlled-model', '--backend', 'cuda', '--thinking-budget', '0']
    if fail:
        with pytest.raises(KeyboardInterrupt) as caught:
            bridge.main(arguments)
        assert caught.value is primary
    else:
        assert bridge.main(arguments) == 17
    assert called == [arguments]
    assert http.make_handler is server.make_handler is native


@pytest.mark.parametrize('boundary', ['framing', 'cancellation', 'exports'])
def test_launcher_refuses_incoherent_owned_interfaces_before_dispatch(
        bridge, matching_install, monkeypatch, capsys, boundary):
    from providerone import cli
    from providerone.cuda import server
    from providerone.server import request_body, cancellation
    if boundary == 'framing':
        monkeypatch.setattr(request_body, 'read_body', lambda handler, limit: b'{}')
    elif boundary == 'cancellation':
        monkeypatch.setattr(cancellation, 'socket_cancellation', lambda connection: None)
    else:
        monkeypatch.setattr(server, 'make_handler', lambda app: None)
    calls = []
    monkeypatch.setattr(cli, 'main', lambda arguments: calls.append(arguments))
    assert bridge.main(['serve', 'controlled-model', '--backend', 'cuda']) == 2
    assert calls == []
    assert 'requires' in capsys.readouterr().err


def test_exact_installed_launcher_accepts_only_serve(bridge, matching_install, monkeypatch, capsys):
    from providerone import cli
    calls = []
    monkeypatch.setattr(cli, 'main', lambda arguments: calls.append(arguments))
    assert bridge.main(["models"]) == 2
    assert calls == []
    assert "usage:" in capsys.readouterr().err


def test_launcher_refuses_backend_selected_by_an_older_same_version_parser(bridge, matching_install, monkeypatch, capsys):
    from providerone import cli
    from providerone.cuda import http, server

    native = http.make_handler
    parser = SimpleNamespace(parse_args=lambda arguments: SimpleNamespace(backend="mlx"))
    monkeypatch.setattr(cli, "build_parser", lambda: parser)
    monkeypatch.setattr(cli, "main", lambda arguments: pytest.fail("retired backend reached dispatch"))
    assert bridge.main(["serve", "controlled-model", "--backend", "mlx"]) == 2
    assert http.make_handler is server.make_handler is native
    assert "CUDA" in capsys.readouterr().err


def test_launcher_refuses_non_linux_hosts_before_package_checks(bridge, monkeypatch, capsys):
    from importlib import metadata

    monkeypatch.setattr(bridge, "sys", SimpleNamespace(platform="darwin", stderr=sys.stderr))
    monkeypatch.setattr(metadata, "version", lambda package: pytest.fail("distribution inspected before host refusal"))
    assert bridge.main(["serve", "controlled-model"]) == 2
    assert "Linux" in capsys.readouterr().err


def test_real_harness_token_route_keeps_authentication_rotation_and_reply_counts(bridge, app, tmp_path):
    import http.client
    from providerone.cuda.http import make_handler
    from providerone.server.authentication import KeyStore
    from providerone.server.http import Server
    from providerone.server import metrics
    key_file = tmp_path / 'keys'
    key_file.write_text('first: controlled-first\n')
    key_file.chmod(0o600)
    app.auth = KeyStore(key_file=key_file)
    from providerone.server.auth_http import Authenticated
    selected = bridge.make_handler_factory(make_handler)(app)
    assert issubclass(selected, Authenticated)
    assert selected.auth is app.auth
    server = Server(('127.0.0.1', 0), selected)
    worker = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
    worker.start()
    body = json.dumps(request(20)).encode()
    def post(key=None):
        client = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=3)
        try:
            headers = {'Content-Type': 'application/json'}
            if key:
                headers['Authorization'] = 'Bearer ' + key
            client.request('POST', '/v1/tokenize', body, headers)
            response = client.getresponse()
            return response.status, json.loads(response.read())
        finally:
            client.close()
    try:
        assert post()[0] == 401
        assert post('controlled-wrong')[0] == 401
        status, counted = post('controlled-first')
        assert status == 200 and counted['count'] == 21 and counted['context_length'] == 8
        assert metrics.of(app).http_requests == {('unauthenticated', 401): 2, ('first', 200): 1}
        key_file.write_text('second: controlled-second\n')
        app.auth.request_reload()
        assert post('controlled-first')[0] == 401
        assert post('controlled-second')[0] == 200
        assert metrics.of(app).http_requests == {('unauthenticated', 401): 3, ('second', 200): 1}
        assert metrics.of(app).http_replies == {401: 3, 200: 2}
        key_file.write_text('')
        app.auth.request_reload()
        assert post('controlled-second')[0] == 401
        assert app.auth.enabled
        assert metrics.of(app).http_requests == {('unauthenticated', 401): 4}
        assert metrics.of(app).http_replies == {401: 4, 200: 2}
        with pytest.raises(RequestError, match='context'):
            app.prepare(request(20), True)
    finally:
        server.shutdown()
        server.server_close()
        worker.join(3)
    assert not worker.is_alive()


def test_a_count_checks_sampling_without_drawing_a_seed(bridge, app, monkeypatch):
    """Counting samples nothing: the native checks run, but no seed is drawn."""
    from providerone.engine import exact_sampling

    drawn = []
    monkeypatch.setattr(exact_sampling, "fresh_seed", lambda: drawn.append(1) or 1)
    assert bridge.count_request(app, request(20, temperature=0.7), RequestError)["count"] == 21
    assert drawn == []
    with pytest.raises(RequestError, match="top_p"):
        bridge.count_request(app, request(temperature=0.7, top_p=1.5), RequestError)


def test_a_failed_preparation_is_a_spec_server_error_without_request_data(bridge, app, monkeypatch):
    from tests.openai_spec import check_error

    monkeypatch.setattr(bridge, "count_request", lambda *a, **k: (_ for _ in ()).throw(KeyError("private-prompt")))
    payload = json.dumps(request()).encode()
    status, result = handler_post(bridge, app, payload, {"Content-Length": str(len(payload))})
    check_error(result)
    assert status == 500 and result["error"]["type"] == "server_error" and "private-prompt" not in json.dumps(result)


def test_chunked_token_counting_uses_same_envelope_and_bounded_shared_framing(bridge, app):
    payload = json.dumps(request(return_tokens=True)).encode()
    wire = f'{len(payload):x};fact=valid\r\n'.encode() + payload + b'\r\n0\r\nX-Fact: yes\r\n\r\n'
    status, result = handler_post(bridge, app, wire, {'Transfer-Encoding': 'chunked'})
    assert status == 200 and result['tokens'] == [4, 4, 4, 1]
    assert result['harness_tokenizer_version'] == 1 and result['model'] == 'served'
    assert result['context_length'] == 8


def test_inspection_escaping_bound_precedes_giant_json_fragment_and_encoded_matches(bridge, monkeypatch):
    monkeypatch.setattr(bridge, 'MAX_RETURN_BYTES', 100)
    with pytest.raises(RequestError, match='response exceeds'):
        bridge._encode_count_response({'prompt': '💡' * 20}, RequestError)
    value = {'tokens': [0, 262143], 'prompt': 'café\n"\\', 'model': 'served'}
    encoded = bridge._encode_count_response(value, RequestError)
    assert type(encoded) is bytes and encoded == json.dumps(value).encode()
    assert len(encoded) <= 100


def test_prepared_owner_closed_and_native_id_list_reused(bridge, app, monkeypatch):
    from providerone.cuda.server import PreparedRequest
    prepared, closed = [], []
    original, close = App._prepare, PreparedRequest.close
    def prepare(view, body, chat, **kwargs):
        assert kwargs == {'for_generation': False}
        result = original(view, body, chat, **kwargs)
        prepared.append(result)
        return result
    def retire(value):
        closed.append(value)
        close(value)
    monkeypatch.setattr(App, '_prepare', prepare)
    monkeypatch.setattr(PreparedRequest, 'close', retire)
    result, encoded = bridge.count_request(app, request(return_tokens=True), RequestError, _encoded=True)
    assert result['tokens'] is prepared[0].prompt and closed == prepared
    assert json.loads(encoded) == result
    monkeypatch.setattr(bridge, 'MAX_RETURN_BYTES', 1)
    with pytest.raises(RequestError, match='response exceeds'):
        bridge.count_request(app, request(return_tokens=True), RequestError)
    assert closed == prepared


def test_discovery_uses_both_real_routes_and_current_tool_turn_reasoning(bridge, tmp_path):
    source = ("{% if enable_thinking %}thinking{% endif %}"
              "{% set ns = namespace(last=-1) %}{% for m in messages %}{% if m.role == 'user' %}"
              "{% set ns.last = loop.index0 %}{% endif %}{% endfor %}"
              "{% for m in messages %}{{ m.content }}{% if m.reasoning_content is defined and loop.index0 > ns.last %}"
              "{{ m.reasoning_content }}{% endif %}{% endfor %}")
    app = served_app(tmp_path, {'default': source, 'tool_use': 'tools ' + source})
    for tools in (False, True):
        caps = bridge.capability_metadata(app, tools=tools)[0]
        assert caps['thinking_control']['keyword'] == 'enable_thinking'
        assert caps['reasoning_replay_field'] == 'reasoning_content' and caps['preserve_reasoning'] is False
    app.engine.refuses_structured_output = 'unqualified model region'
    assert bridge.capability_metadata(app)[0]['structured_output'] is False


def test_positive_launch_budget_dispatch_stays_default_not_prohibition(bridge, matching_install, monkeypatch):
    from providerone import cli
    calls = []
    monkeypatch.setattr(cli, 'main', lambda args: calls.append(args) or 17)
    arguments = ['serve', 'controlled-model', '--backend', 'cuda', '--thinking-budget', '2048']
    assert bridge.main(arguments) == 17 and calls == [arguments]


def test_count_and_metadata_do_not_wait_for_busy_engine_lane(bridge, app):
    lock = threading.Lock()
    done, failures, results = threading.Event(), [], []
    app.engine._run_lock = lock
    def count():
        try:
            results.append(bridge.count_request(app, request(), RequestError))
            bridge.capability_metadata(app)
        except BaseException as error:
            failures.append(error)
        finally:
            done.set()
    worker = threading.Thread(target=count)
    with lock:
        worker.start()
        assert done.wait(2), 'CPU counting/discovery waited for the engine lane'
    worker.join(2)
    assert not worker.is_alive() and failures == [] and results[0]['count'] == 4


def test_response_timeout_never_appends_second_http_json_reply(bridge, app):
    calls = []
    class Failing(NativeHandler):
        def _json(self, status, result, *, encoded=None):
            calls.append(status)
            raise socket.timeout('controlled response write timeout')
    factory = bridge.make_handler_factory(lambda ignored: Failing)
    payload = json.dumps(request()).encode()
    assert handler_post(bridge, app, payload, {'Content-Length': str(len(payload))}, handler_type=factory(app)) is None
    assert calls == [200]


def test_count_failure_preserves_primary_and_prepared_owner_if_close_fails(bridge, app, monkeypatch):
    from providerone.cuda.server import PreparedRequest
    primary, cleanup = RequestError('inspection validation'), OSError('prepared close')
    def encode(*args, **kwargs):
        raise primary
    def close(value):
        raise cleanup
    monkeypatch.setattr(bridge, '_encode_count_response', encode)
    monkeypatch.setattr(PreparedRequest, 'close', close)
    with pytest.raises(RequestError) as caught:
        bridge.count_request(app, request(return_tokens=True), RequestError)
    assert caught.value is primary and primary.__cause__ is cleanup
    assert primary._providerone_retained_owners


def test_count_validates_schema_without_compiling_generation_grammar(bridge, app, monkeypatch):
    calls = []
    def forbidden():
        calls.append('compile')
        raise AssertionError('count entered generation grammar compiler')
    monkeypatch.setattr(app, '_grammars', forbidden)
    body = request(response_format={'type': 'json_object'})
    assert bridge.count_request(app, body, RequestError)['count'] == 4
    assert calls == []
