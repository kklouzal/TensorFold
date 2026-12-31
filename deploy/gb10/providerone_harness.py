#!/usr/bin/env python3
"""Run pinned ProviderOne CUDA with exact, generation-free Harness token counting.

Invocation: python3 providerone_harness.py serve MODEL [native ProviderOne flags]
Requires installed owned ProviderOne 0.6.6. Launch values are request-overridable defaults. Installed packages are unchanged.
The additional POST /v1/tokenize route accepts a native chat request and optional
boolean return_tokens / return_prompt fields. It counts the generation prompt,
including image expansion, even when that prompt exceeds the served context.
Native image size, count, pixel and visual-token safety limits remain in force.
Successful counting replies also carry the facts Harness discovers models from:
canonical reasoning efforts, the active chat template's fingerprint and
loaded-code provenance, resolved once when the handler is built.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import marshal
import socket
import sys
import threading
import time
from contextlib import contextmanager
from types import CodeType
from typing import Any, Callable

PROVIDERONE_VERSION = "0.6.6"
BRIDGE_VERSION = 1
MAX_BODY_BYTES = 96 * 1024**2
MAX_RETURN_BYTES = MAX_BODY_BYTES
PREPARATION_TIMEOUT_S = 60.0
BODY_TIMEOUT_S = 30.0


class _PreparationView:
    """Native _prepare policy view; context admission belongs to generation.

All state and helpers retain the initialized App's ownership. In the pinned
CUDA _prepare method (and the _prepare_impl body it delegates to, which runs
on this view), the only context lookup is the direct image preparation limit.
Removing it here permits oversized history counts without changing App, its
tokenizer, its engine, or any independent image safety limit.
"""

    render_budget_bytes = MAX_BODY_BYTES

    def __init__(self, app: Any):
        self._app = app

    def __getattr__(self, name: str) -> Any:
        return getattr(self._app, name)

    def _prepare_impl(self, *args: Any, **kwargs: Any) -> Any:
        # App._prepare delegates its policy body to _prepare_impl; __getattr__
        # would bind that to the App and bypass every override of this view.
        return type(self._app)._prepare_impl(self, *args, **kwargs)

    def _context_limit(self) -> None:
        return None


class PreparationGate:
    """One preparation at a time, sixteen bounded waiters, owned by one App."""

    def __init__(self):
        self._slot = threading.BoundedSemaphore(1)
        self._waiters = threading.BoundedSemaphore(16)

    @contextmanager
    def enter(self, cancelled: Callable[[], bool], capacity_error: type[Exception],
              cancelled_error: type[Exception]):
        if not self._waiters.acquire(blocking=False):
            raise capacity_error("Harness token counting queue is full; retry shortly")
        acquired = False
        try:
            deadline = time.monotonic() + PREPARATION_TIMEOUT_S
            while not acquired:
                if cancelled():
                    raise cancelled_error("token counting client disconnected")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise capacity_error("Harness token counting capacity is busy; retry shortly")
                acquired = self._slot.acquire(timeout=min(0.1, remaining))
        finally:
            self._waiters.release()
        try:
            if cancelled():
                raise cancelled_error("token counting client disconnected")
            yield
        finally:
            self._slot.release()


def count_request(app: Any, body: Any, request_error: type[Exception],
                  capabilities: dict[str, Any] | None = None, *,
                  chat_template_sha256: str | None = None,
                  provenance: dict[str, Any] | None = None, metadata_by_route=None,
                  _encoded=False) -> dict[str, Any] | tuple[dict[str, Any], bytes]:
    """Native prompt preparation only: never call run, generate, or engine prefill."""
    if not isinstance(body, dict):
        raise request_error("token counting request body must be a JSON object")
    model = body.get("model")
    if not isinstance(model, str) or model not in app.model_ids:
        raise request_error("model must identify a model served by this ProviderOne endpoint")
    for key in ("return_tokens", "return_prompt"):
        if key in body and type(body[key]) is not bool:
            raise request_error(f"{key} must be a boolean")
    # Validate generation options exactly as native preparation does, but omit
    # the subsequent prompt-plus-reply admission check needed by App.prepare.
    problem = app._check_fields(body)
    if problem:
        raise request_error(problem)
    from providerone.cleanup import finish, rollback

    prepared = None
    def close():
        if prepared is not None:
            prepared.close()
    operations = (close,)  # allocated before acquiring prepared media/profile owners
    try:
        prepared = type(app)._prepare(_PreparationView(app), body, True, for_generation=False)
        if metadata_by_route is not None:
            capabilities, chat_template_sha256, provenance = metadata_by_route[int(bool(prepared.tools))]
        response: dict[str, Any] = {
            "count": len(prepared.prompt),
            "model": model,
            "context_length": app.effective_context_window,
            "harness_tokenizer_version": BRIDGE_VERSION,
        }
        if capabilities is not None:
            response["capabilities"] = capabilities
        if chat_template_sha256 is not None:
            response["chat_template_sha256"] = chat_template_sha256
        if provenance is not None:
            response["provenance"] = provenance
        # Reuse native IDs; never copy a second list for inspection. Count-only
        # does not decode a prompt or attach/serialize the token array.
        if body.get("return_tokens"):
            response["tokens"] = prepared.prompt
        if body.get("return_prompt"):
            response["prompt"] = app.tok.decode(prepared.prompt, skip_special_tokens=False)
        encoded = (_encode_count_response(response, request_error)
                   if _encoded or body.get("return_tokens") or body.get("return_prompt") else None)
    except BaseException as primary:
        _native_cause = BaseException.__cause__.__get__(primary)
        _native_context = BaseException.__context__.__get__(primary)
        try:
            rollback(prepared, primary, close)
        except BaseException as error:
            if error is not primary:
                raise primary from error
            raise
        raise
    finish(operations)
    return (response, encoded) if _encoded else response


def _encode_count_response(response, request_error):
    """Exact default-JSON byte budget, before any headers/partial response.

    ASCII escaping matches native _json. Check prompt escaping in bounded 4Ki
    chunks BEFORE iterencode can materialize one giant escaped string. Token
    IDs are native integers: iterencode emits small pieces without another list.
    """
    tokens = response.get("tokens")
    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from strings(item)
        elif isinstance(value, (list, tuple)) and value is not tokens:
            for item in value:
                yield from strings(item)
    for text in strings(response):
        escaped = 2
        for start in range(0, len(text), 4096):
            escaped += len(json.dumps(text[start:start + 4096], ensure_ascii=True)) - 2
            if escaped > MAX_RETURN_BYTES:
                raise request_error(f"prompt inspection response exceeds {MAX_RETURN_BYTES} bytes; request count only")
    data = bytearray()
    for piece in json.JSONEncoder(ensure_ascii=True, allow_nan=False).iterencode(response):
        # Each string fragment was bounded above; integer/list fragments stay
        # small. Check cumulative bytes BEFORE extending the sole output buffer.
        if len(piece) > MAX_RETURN_BYTES - len(data):
            raise request_error(f"prompt inspection response exceeds {MAX_RETURN_BYTES} bytes; request count only")
        data.extend(piece.encode("ascii"))
    return bytes(data)


def _capability_discovery(app):
    from providerone.chat_capabilities import discover_chat_capabilities

    fingerprints = tuple(_template_fingerprint(app, tools=route) for route in (False, True))
    if any(fingerprint is None for fingerprint, _ in fingerprints):
        return {}, {"method": "stable_model_render_probes_v1", "status": "unverified_active_compilation"}, fingerprints
    fixed = tuple(app._fixed_thinking(route) for route in (False, True))
    common, evidence = discover_chat_capabilities(app.template.render, fixed=fixed)
    return common, evidence, fingerprints


def capability_metadata(app: Any, *, tools=False, discovery=None) -> tuple[dict[str, Any], str | None, dict[str, Any]]:
    """Resolve native facts and common verified render capabilities at startup.

No model name or pinned template hash establishes support. Actual captured
text/tool render routes must agree before a control/replay fact is advertised.
The evidence describes rendering, not whether a model obeys its prompt.
"""
    from providerone.server.request_options import effort_aliases, heard_effort

    common, evidence, fingerprints = _capability_discovery(app) if discovery is None else discovery
    efforts = app.template.selected(tools=tools).efforts
    capabilities: dict[str, Any] = {
        "structured_output": importlib.util.find_spec("xgrammar") is not None
        and "constraint" in inspect.signature(app.engine.generate).parameters
        and not getattr(app.engine, "refuses_structured_output", None),
        "vision": app.vision is not None,
        "video": bool(getattr(app.vision, "videos", False)),
        "reasoning_efforts": sorted(efforts),
        "reasoning_effort_aliases": effort_aliases(efforts),
    }
    capabilities.update(common)
    if "thinking_control" in common:
        capabilities["default_thinking"] = app.default_thinking
    if bool(getattr(app.vision, "audio", False)):
        capabilities["audio"] = True
    if app.reasoning_effort is not None:
        # Resolution can return a name the template lacks (xhigh, none, or any
        # name when it names no levels); only a level it names is canonical.
        heard = heard_effort(None, app.reasoning_effort, efforts)
        if heard in efforts:
            capabilities["default_reasoning_effort"] = heard
    provenance: dict[str, Any] = {
        "server_version": PROVIDERONE_VERSION,
        "bridge_version": BRIDGE_VERSION,
        "server_type": _qualified_type(app),
        "engine_type": _qualified_type(app.engine),
        "tokenizer_type": _qualified_type(app.tok),
        "capability_discovery": evidence,
    }
    # These identify loaded Python code, not current files or captured engine
    # state. Marshal identities are scoped to the recorded Python/format build.
    for key, operation in (
        ("server_prepare_sha256", type(app)._prepare),
        ("server_check_fields_sha256", app._check_fields),
        ("engine_generate_sha256", app.engine.generate),
    ):
        code = getattr(operation, "__code__", None)
        if isinstance(code, CodeType):
            provenance[key] = hashlib.sha256(marshal.dumps(code)).hexdigest()
    provenance["code_identity"] = "python_runtime_bytecode"
    provenance["python_version"] = sys.version.split()[0]
    provenance["marshal_version"] = marshal.version
    provenance["tokenizer_sha256"] = hashlib.sha256(app.tok.to_str().encode("utf-8")).hexdigest()
    provenance["tokenizer_identity"] = "runtime_serialization"
    fingerprint, source_name = fingerprints[int(bool(tools))]
    if fingerprint is not None:
        provenance["template_source"] = source_name
        provenance["template_identity"] = "equivalent_active_compilation"
    return capabilities, fingerprint, provenance


def _qualified_type(value: Any) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _template_fingerprint(app: Any, *, tools=False) -> tuple[str | None, str | None]:
    """Identify source only when it compiles to the active root and block code.

Use the captured source of the selected default/tool route. Reusing its Jinja
environment preserves compiler settings, filters and globals; structural code
equality rejects modified executable state. Later checkpoint-file mutation
cannot replace the source of an already compiled active template. The source
is compiled the way the server compiled it (``compiled_source``: the SHA-keyed,
render-equivalent scan stops for the pinned GB10/Google Gemma templates), and
the fingerprint stays the SHA-256 of the source file's own text, the identity
Harness pins.
"""
    from providerone.cuda.chat_template import compiled_source

    selected = app.template.selected(tools=tools)
    active, source, source_name = selected.template, selected.source.source, selected.source.origin
    from jinja2 import TemplateError
    try:
        candidate = active.environment.from_string(compiled_source(selected.source))
    except TemplateError:
        return None, None
    if (not _template_function_matches(active.root_render_func, candidate.root_render_func)
            or candidate.globals != active.globals
            or candidate.blocks.keys() != active.blocks.keys()
            or any(not _template_function_matches(block, candidate.blocks[name])
                   for name, block in active.blocks.items())):
        return None, None
    return hashlib.sha256(source.encode("utf-8")).hexdigest(), source_name


def _template_function_matches(active: Any, candidate: Any) -> bool:
    """Compare the pinned Jinja module's code and its execution bindings."""
    if (active.__code__ != candidate.__code__
            or active.__closure__ is not None or candidate.__closure__ is not None):
        return False
    active_defaults, candidate_defaults = active.__defaults__ or (), candidate.__defaults__ or ()
    if (len(active_defaults) != len(candidate_defaults)
            or any(left is not right for left, right in zip(active_defaults, candidate_defaults))):
        return False
    active_keywords, candidate_keywords = active.__kwdefaults__ or {}, candidate.__kwdefaults__ or {}
    if (active_keywords.keys() != candidate_keywords.keys()
            or any(value is not candidate_keywords[key] for key, value in active_keywords.items())):
        return False

    def referenced_names(code: CodeType):
        yield from code.co_names
        for constant in code.co_consts:
            if isinstance(constant, CodeType):
                yield from referenced_names(constant)

    # Template.globals does not cover imported Jinja runtime helpers or the
    # generated functions' builtins. Compare only referenced bindings: root and
    # block functions in separate compiled modules have distinct unused objects.
    missing = object()
    for name in referenced_names(active.__code__):
        active_value = active.__globals__.get(name, missing)
        candidate_value = candidate.__globals__.get(name, missing)
        if active_value is not candidate_value:
            return False
        if active_value is missing and (active.__builtins__.get(name, missing)
                                       is not candidate.__builtins__.get(name, missing)):
            return False
    return True


def make_handler_factory(native_factory: Callable[[Any], type]) -> Callable[[Any], type]:
    """Add one route to the native factory; every other route stays native."""
    def make_handler(app: Any) -> type:
        from providerone.server import request_body
        from providerone.server.cancellation import RequestCancelled, socket_cancellation
        from providerone.server.errors import CapacityError, RequestError, error_body, server_error

        native_handler = native_factory(app)
        inspect.signature(native_handler._json).bind(None, 200, {}, encoded=b"{}")
        gate = PreparationGate()
        discovery = _capability_discovery(app)
        metadata_by_route = (capability_metadata(app, discovery=discovery),
                             capability_metadata(app, tools=True, discovery=discovery))

        class Handler(native_handler):
            def do_POST(self):
                route = self.path.split("?", 1)[0].rstrip("/")
                if route != "/v1/tokenize":
                    return super().do_POST()
                gone = socket_cancellation(self.connection, stopping=getattr(self.server, "stopping", None))
                response_started = False
                try:
                    with gate.enter(lambda: gone.cancelled, CapacityError, RequestCancelled):
                        payload = request_body.read_body(
                            self, limit=MAX_BODY_BYTES, deadline=time.monotonic() + BODY_TIMEOUT_S,
                            cancelled=lambda: gone.cancelled,
                        )
                        if not payload:
                            raise RequestError("token counting request body must be nonempty")
                        try:
                            body = json.loads(payload, parse_constant=_invalid_json_number)
                        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
                            raise RequestError("token counting request body must be valid UTF-8 JSON") from exc
                        if gone.cancelled:
                            raise RequestCancelled("token counting client disconnected")
                        result, encoded = count_request(app, body, RequestError, metadata_by_route=metadata_by_route,
                                                        _encoded=True)
                        if gone.cancelled:
                            raise RequestCancelled("token counting client disconnected")
                        # Retain the sole preparation/inspection slot through
                        # serialization/write; slow readers cannot create many
                        # concurrent96MiB response owners outside the gate.
                        previous_timeout = self.connection.gettimeout()
                        self.connection.settimeout(BODY_TIMEOUT_S)
                        primary = _native_cause = _native_context = None
                        try:
                            response_started = True  # no second HTTP reply after an ambiguous write
                            return self._json(200, result, encoded=encoded)
                        except BaseException as error:
                            primary = error
                            _native_cause = BaseException.__cause__.__get__(error)
                            _native_context = BaseException.__context__.__get__(error)
                            raise
                        finally:
                            try:
                                self.connection.settimeout(previous_timeout)
                            except BaseException as cleanup:
                                if primary is not None:
                                    raise primary from cleanup
                                raise
                except RequestCancelled:
                    self.close_connection = True
                except (RequestError, socket.timeout) as exc:
                    self.close_connection = True
                    if response_started:
                        return  # the response write owns failure; never append another JSON frame
                    error = RequestError("token counting request body timed out") if isinstance(exc, socket.timeout) else exc
                    return self._json(503 if isinstance(error, CapacityError) else 400, {"error": error_body(error)})
                except Exception:
                    self.close_connection = True
                    # Do not expose request data or the private server state.
                    import traceback
                    print(f"ProviderOne token preparation failed: {type(sys.exception()).__name__}", file=sys.stderr)
                    traceback.print_list(traceback.extract_tb(sys.exc_info()[2]), file=sys.stderr)
                    if response_started:
                        return
                    return self._json(500, {"error": server_error("ProviderOne token preparation failed")})

        return Handler
    return make_handler


def _invalid_json_number(value: str) -> None:
    raise ValueError(f"invalid JSON number: {value}")


def main(argv: list[str] | None = None) -> int:
    if sys.platform != "linux":
        print("Harness tokenizer requires Linux with CUDA", file=sys.stderr)
        return 2
    import providerone
    from importlib import metadata

    try:
        installed_version = metadata.version("providerone")
    except metadata.PackageNotFoundError:
        print(f"Harness tokenizer requires installed ProviderOne {PROVIDERONE_VERSION}", file=sys.stderr)
        return 2
    if providerone.__version__ != PROVIDERONE_VERSION or installed_version != PROVIDERONE_VERSION:
        print(f"Harness tokenizer requires owned ProviderOne {PROVIDERONE_VERSION}; "
              f"found module {providerone.__version__}, installed {installed_version}", file=sys.stderr)
        return 2
    from providerone import cli
    from providerone.cuda import http, server
    from providerone.server import request_body
    from providerone.server.cancellation import socket_cancellation

    try:
        inspect.signature(request_body.read_body).bind(None, limit=MAX_BODY_BYTES, deadline=0.0, cancelled=None)
        inspect.signature(socket_cancellation).bind(None, stopping=None)
        inspect.signature(server.App._prepare).bind(None, {}, True, for_generation=False)
    except (AttributeError, TypeError, ValueError):
        print("Harness tokenizer requires the owned ProviderOne request preparation/framing interfaces", file=sys.stderr)
        return 2
    if server.make_handler is not http.make_handler:
        print("Harness tokenizer requires coherent native CUDA HTTP handler exports", file=sys.stderr)
        return 2
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] != "serve":
        print("usage: providerone_harness.py serve MODEL [ProviderOne CUDA flags]", file=sys.stderr)
        return 2
    # The package version alone does not guarantee that a separately installed
    # CLI selects the HTTP handler this launcher wraps.
    args = cli.build_parser().parse_args(arguments)
    if args.backend not in ("auto", "cuda"):
        print("Harness tokenizer requires the CUDA serving backend", file=sys.stderr)
        return 2
    from providerone.cleanup import raise_failures

    # CLI imports the server's reexport; bind both supported surfaces even if
    # cuda.server was already imported. Export restoration changes future
    # construction only; existing listeners retain their constructed handlers.
    native_factory = http.make_handler
    wrapped_factory = make_handler_factory(native_factory)
    primary = None
    try:
        http.make_handler = server.make_handler = wrapped_factory
        return cli.main(arguments)
    except BaseException as error:
        primary = error
        raise
    finally:
        failures = []
        for module in (http, server):
            try:
                module.make_handler = native_factory
            except BaseException as cleanup:
                failures.append(cleanup)
        if failures:
            raise_failures(primary, failures)


if __name__ == "__main__":
    raise SystemExit(main())
