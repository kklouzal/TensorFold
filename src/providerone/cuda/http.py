"""The CUDA server's HTTP side: OpenAI routes over ``App`` (providerone.cuda.server), streamed or not."""
from __future__ import annotations

import json
import math
import os
import threading
import time
import traceback
import uuid
from typing import TYPE_CHECKING, Any

from providerone.cuda import health
from providerone import json_nesting
from providerone.server import anthropic, conversations, json_output, metrics, request_body, responses, runtime, stats, token_routes
from providerone.server.cancellation import RequestCancelled, socket_cancellation
from providerone.server.decisions import DecisionError
from providerone.server.anthropic_translate import error as anthropic_error
from providerone.server.errors import (CapacityError, RequestError, error_body, invalid_request, retry_headers, server_error, status_of,
                                     unknown_route)
from providerone.server import companion_routes
from providerone.server.http import Server, model_route, models_reply, requested_model, wants_usage_chunk
from providerone.server.request_body import loads, read_body
from providerone.server.request_ids import RequestIds
from providerone.server.stacks import Rearming
from providerone.server.token_routes import flag

if TYPE_CHECKING:
    from providerone.cuda.server import App

GENERATION_BODY_LIMIT = 96 << 20            # a count's too: clients count the request they will send, images included
DETOKENIZE_BODY_LIMIT = 32 << 20            # token ids only; Flash Next's host admission funds the reply's text by it
DRAIN_S = 45.0              # --shutdown-drain-s default: how long SIGTERM waits for in-flight generation
DRAIN_ABORT_S = 5.0         # after the deadline, how long aborted handlers get to write their terminal event
DRAIN_MESSAGE = "the server is shutting down; retry shortly"


def usage_of(result: dict[str, Any]) -> dict[str, Any]:
    """A reply's token usage, including the prompt tokens restored from cache."""

    return {"prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
            "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
            "prompt_tokens_details": {"cached_tokens": result.get("cached_tokens", 0)},
            "completion_tokens_details": {"reasoning_tokens": result.get("reasoning_tokens", 0)},
            # the shared KV pool when the engine reports it (DeepSeek-V4.1: App._kv_reading)
            **({"kv": result["kv"]} if result.get("kv") is not None else {})}


def _error_message(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


def _log_error(exc: BaseException) -> None:
    print(f"[providerone] request error: {type(exc).__name__}: {exc}", flush=True)
    traceback.print_exception(exc)


def make_handler(app: App):
    defer_headers = getattr(app, "max_pending_requests", None) is not None
    class Handler(RequestIds, Rearming):              # USR1's stack dump armed again after each request
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print(f"[providerone] {self.address_string()} {fmt % args}", flush=True)

        def _json(self, code: int, payload: dict[str, Any], *, encoded: bytes | None = None,
                  retry_after: int | None = None) -> bool:
            # Owned serializers may supply a complete immutable JSON snapshot,
            # encoded AFTER all payload augmentation. Headers/auth/metrics and
            # write failure handling remain exactly the native path below.
            if encoded is not None and type(encoded) is not bytes:
                raise TypeError("preencoded JSON must be owned bytes")
            data = json_output.dumps(self, payload, as_bytes=True) if encoded is None else encoded
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for name, value in (retry_headers(code) if retry_after is None
                                    else (("Retry-After", str(retry_after)),)):   # a capacity refusal: when to retry
                    self.send_header(name, value)
                if self.close_connection:                # so a pooling client does not reuse the socket
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):          # the client has gone
                self.close_connection = True
                return False
            return True

        def _discard_body(self) -> bool:
            """Read a refused request's body, so it cannot reach the next request on this connection."""

            try:
                request_body.discard(self)
            except RequestError as error:
                self._json(400, {"error": error_body(error)})
                return False
            return True

        def _refuse(self, exc: RequestError, field: str | None = None) -> None:
            """A refusal before any reply: 400, 404 for an unknown model, 503 (Retry-After) for capacity."""

            self._json(status_of(exc), {"error": error_body(exc, field)})

        def _stream_error(self, error: dict[str, Any]) -> None:
            """End an open stream with an error event and ``[DONE]``."""

            try:
                self.wfile.write(json_output.dumps(self, {"error": error}, prefix="data: ", suffix="\n\ndata: [DONE]\n\n", as_bytes=True))
                self.wfile.flush()
            except OSError:
                pass
            self.close_connection = True

        def do_GET(self):
            if not self._discard_body():
                return
            if conversations.dispatch(self, app, "GET"):
                return
            route = self.path.split("?", 1)[0].rstrip("/")
            if route in ("/metrics", "/v1/metrics"):
                return metrics.send(self, app)
            if route in stats.ROUTES:
                return stats.send(self, app)
            if route == runtime.ROUTE:
                reading = runtime.snapshot(app)
                if reading is None:
                    return self._json(404, {"error": unknown_route("GET", self.path)})
                return self._json(200, reading)
            model_id = model_route(route)
            if model_id is not None:
                self._json(*models_reply(app, model_id, getattr(app, "max_model_len", None)))
            elif route in ("/health", "/v1/health"):
                if getattr(getattr(app, "auth", None), "enabled", False):
                    return self._json(200, {"status": "ok"})
                snapshot = health.of(app).snapshot(app)
                capacities = metrics.capacity_snapshot(app, server=self.server)
                if capacities:
                    snapshot["admission"] = capacities
                self._json(200, snapshot)
            elif responses.route(self.path):
                responses.get(self, app, responses.route(self.path))
            else:
                self._json(404, {"error": unknown_route("GET", self.path)})

        def do_DELETE(self):
            if not self._discard_body():
                return
            if conversations.dispatch(self, app, "DELETE"):
                return
            rid = responses.route(self.path)
            if rid is None:
                return self._json(404, {"error": unknown_route("DELETE", self.path)})
            responses.delete(self, app, rid)

        def _drain_retry_after(self) -> int:
            """Whole seconds until the drain deadline, at least 1 (the server is gone after it)."""
            deadline = getattr(self.server, "drain_deadline", None)
            return max(1, math.ceil(deadline - time.monotonic())) if deadline is not None else 1

        def _drain_refusal(self, anthropic_route: bool) -> None:
            self.close_connection = True
            payload = (anthropic_error(DRAIN_MESSAGE, 503) if anthropic_route
                       else {"error": error_body(CapacityError(DRAIN_MESSAGE))})
            self._json(503, payload, retry_after=self._drain_retry_after())

        def do_POST(self):
            """Count generation requests for the shutdown drain; refuse new ones (503) once it began."""
            if getattr(self, "_generation_admitted", False):    # a translated route's inner chat run
                return self._post()
            path = self.path.split("?", 1)[0].rstrip("/")
            anthropic_route = anthropic.route(self.path) and not path.endswith("/count_tokens")
            begin = getattr(self.server, "begin_generation", None)
            if begin is None or not (anthropic_route or responses.route(self.path) == ""
                                     or path.endswith("/completions") or path in companion_routes.ROUTES):
                return self._post()
            if not begin():
                if self._discard_body():
                    self._drain_refusal(anthropic_route)
                return None
            self._generation_admitted = True
            try:
                return self._post()
            finally:
                self._generation_admitted = False
                self.server.end_generation()

        def _post(self):
            if conversations.dispatch(self, app, "POST"):
                return
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == runtime.ROUTE:
                try:
                    body = json_nesting.loads(read_body(self, limit=runtime.MAX_BODY_BYTES) or b"{}")
                    reply = runtime.request(app, body)
                except RequestError as error:
                    return self._refuse(error)
                except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
                    return self._json(400, {"error": invalid_request("the request body is not JSON")})
                except Exception as error:
                    json_output.allocation_failed(self, error)
                    _log_error(error)
                    return self._json(500, {"error": server_error(_error_message(error))})
                return self._json(200, reply)
            if path in companion_routes.ROUTES:
                return companion_routes.post(self, app, path, limit=GENERATION_BODY_LIMIT, failed=_log_error)
            if path.endswith("/decisions"):
                return self._post_decisions()
            if path == "/v1/providerone/score" and os.environ.get("PROVIDERONE_PRIVATE_SCORE") == "1":
                return self._post_decisions("teacher_score")    # private teacher scoring, off unless enabled
            if anthropic.route(self.path):
                return anthropic.post(self, app)
            if responses.route(self.path) == "":         # a Response: this handler's chat completion, translated
                return responses.post(self, app)
            if responses.route(self.path) == "input_tokens":
                return responses.input_tokens(self, app)
            chat = path.endswith("/chat/completions")
            tokenizer = path in token_routes.ROUTES
            if not chat and not tokenizer and not path.endswith("/completions"):
                if not self._discard_body():
                    return
                return self._json(404, {"error": unknown_route("POST", self.path)})
            try:
                limit = DETOKENIZE_BODY_LIMIT if path.endswith("/detokenize") else GENERATION_BODY_LIMIT
                body = getattr(app, "chat_body", loads)(read_body(self, limit=limit) or b"{}")
                model = requested_model(app, body)          # an id this endpoint does not serve: 404
                session = self.headers.get("X-Session-Id")
                if session and isinstance(body, dict):      # the session the prefix cache pins (``user``'s role)
                    body["user"] = session
                # llama.cpp's opt-in prefill progress frames, on a stream
                progress = isinstance(body, dict) and flag(body, "return_progress", False) and bool(body.get("stream"))
            except RequestError as error:
                return self._refuse(error)
            except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):    # nested past json_nesting's limit
                return self._json(400, {"error": invalid_request("the request body is not JSON")})
            if tokenizer:                                   # vLLM's /tokenize and /detokenize
                try:
                    reply = app.detokenize(body) if path.endswith("/detokenize") else app.tokenize(body, model=model)
                except RequestError as exc:
                    return self._refuse(exc)
                except Exception as exc:            # client errors are RequestErrors: this one is the server's
                    json_output.allocation_failed(self, exc)
                    _log_error(exc)
                    return self._json(500, {"error": server_error(_error_message(exc))})
                return self._json(200, reply)
            projection = getattr(self, "_canonical_projection", None)
            field = "messages" if chat else "prompt"            # the field an error's code names (OpenAI's param)
            try:
                if defer_headers:
                    if not isinstance(body, dict):
                        raise RequestError("the request body must be a JSON object")
                    prepared = None  # the configured App.run owner admits before preparation
                else:
                    prepared = app.prepare(body, chat,
                        **({"_canonical_projection": projection} if projection is not None else {}))
            except RequestError as exc:
                return self._refuse(exc, field)
            except Exception as exc:                # client errors are RequestErrors: this one is the server's
                json_output.allocation_failed(self, exc)
                _log_error(exc)
                return self._json(500, {"error": server_error(_error_message(exc))})
            rid = f"chatcmpl-{uuid.uuid4().hex[:24]}" if chat else f"cmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            stream = bool(body.get("stream"))
            separate_usage = wants_usage_chunk(body)          # usage then rides its own chunk before [DONE]
            kind = "chat.completion.chunk" if chat else "text_completion"
            gone = socket_cancellation(self.connection, stopping=getattr(self.server, "stopping", None))
            abort = getattr(self.server, "drain_abort", None) or threading.Event()   # the drain deadline passed
            cancelled = lambda: gone.cancelled or abort.is_set()

            def drain_aborted() -> bool:
                return abort.is_set() and not self.server.stopping.is_set()

            def by_client() -> bool:
                """A cancelled request's client left (not the drain deadline or the server's stop)."""
                stopping = getattr(self.server, "stopping", None)
                return not abort.is_set() and not (stopping is not None and stopping.is_set())

            def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
                choice = ({"index": 0, "delta": delta, "finish_reason": finish} if chat else
                          {"index": 0, "text": delta.get("content", ""), "logprobs": None, "finish_reason": finish})
                frame = {"id": rid, "object": kind, "created": created, "model": model, "choices": [choice]}
                if separate_usage:                  # the spec: every chunk but the usage chunk has a null usage
                    frame["usage"] = None
                return frame

            with health.of(app).delivering() as delivery:     # counted once its reply is written (S7)
                if stream:
                    opened = False
                    said_role = not chat                # a chat stream's reply opens with the assistant's role chunk

                    def open_stream() -> None:
                        nonlocal opened
                        if not opened:
                            responses.open_event_stream(self)
                            opened = True

                    def write(frame: dict[str, Any] | None) -> None:
                        """Open the stream if it is not, write the role chunk if it is not out yet, then ``frame``."""
                        nonlocal said_role
                        open_stream()
                        if not said_role:
                            said_role = True
                            self.wfile.write(json_output.dumps(self, chunk({"role": "assistant"}), prefix="data: ", suffix="\n\n", as_bytes=True))
                        if frame is not None:
                            self.wfile.write(json_output.dumps(self, frame, prefix="data: ", suffix="\n\n", as_bytes=True))
                        self.wfile.flush()

                    if not defer_headers:
                        try:
                            write(None)
                        except OSError:                 # the client has gone: the run notices at its first write
                            pass

                    def emit(delta: dict[str, Any] | None) -> bool:
                        """Write output or accepted activity (None opens SSE and writes a keepalive comment)."""
                        try:
                            if delta is None:
                                # App emits accepted queue/prefill activity only
                                # after preparation/admission. Open deferred SSE
                                # here; later failures use the existing SSE error
                                # +DONE path rather than a contradictory late 503.
                                write(None)
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                return True
                            write(chunk(delta))
                            return True
                        except OSError:             # reset, broken pipe, timed out, host unreachable: the client has gone
                            return False

                    def show_progress(progress: dict[str, Any]) -> bool:
                        """llama.cpp's ``prompt_progress`` frame, which carries no output; False: the client has gone."""
                        frame = chunk({"role": "assistant", "content": None} if chat else {})
                        frame["prompt_progress"] = progress
                        try:
                            open_stream()
                            self.wfile.write(json_output.dumps(self, frame, prefix="data: ", suffix="\n\n", as_bytes=True))
                            self.wfile.flush()
                            return True
                        except OSError:
                            return False

                    try:
                        result = app.run(body, chat, emit, prepared=prepared, cancelled=cancelled,
                                         **({"_canonical_projection": projection} if projection is not None else {}),
                                         request_id=self.request_id, arrived=self.arrived,
                                         **({"progress": show_progress} if progress else {}),
                                         delivery=delivery)
                    except RequestCancelled:
                        self.close_connection = True
                        delivery.left(client=by_client())
                        if drain_aborted():             # a terminal error event and [DONE], not a cut stream
                            if not opened:
                                return self._drain_refusal(False)
                            return self._stream_error(error_body(CapacityError(DRAIN_MESSAGE)))
                        return
                    except RequestError as exc:
                        delivery.failed(exc)
                        if not opened:
                            return self._refuse(exc, field)
                        return self._stream_error(error_body(exc, field))
                    except Exception as exc:
                        delivery.failed(exc)
                        json_output.allocation_failed(self, exc)
                        _log_error(exc)
                        if not opened:
                            return self._json(500, {"error": server_error(_error_message(exc))})
                        return self._stream_error(server_error(_error_message(exc)))
                    delivered = True                    # every final frame reached the socket
                    try:
                        write(None)                         # a reply with no token yet: its headers and role now
                    except OSError:
                        delivered = False
                    if result["final"]:
                        delivered = emit(result["final"]) and delivered
                    if result["calls"]:
                        for i, call in enumerate(result["calls"]):
                            if i < result.get("calls_streamed", 0):      # sent as deltas already
                                continue
                            delivered = emit({"tool_calls": [{"index": i, "id": call["id"], "type": "function",
                                                  "function": {"name": call["function"]["name"],
                                                               "arguments": call["function"]["arguments"]}}]}) and delivered
                    end = chunk({}, result["finish"])
                    if result.get("stop_sequence") is not None:
                        end["stop_sequence"] = result["stop_sequence"]
                    end["providerone"] = result["stats"]
                    frames = [end]
                    if separate_usage:                              # the spec: usage rides its own chunk before [DONE]
                        # with the stats too, so a client pairs usage with the timings on one frame (llama.cpp's place)
                        frames.append({"id": rid, "object": kind, "created": created, "model": model,
                                       "choices": [], "usage": usage_of(result), "providerone": result["stats"]})
                    else:
                        end["usage"] = usage_of(result)
                    try:
                        self.wfile.write("".join(json_output.dumps(self, frame, prefix="data: ", suffix="\n\n") for frame in frames).encode()
                                         + b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:                             # reset, broken pipe, timed out: the client has gone
                        delivered = False
                    if not delivered:
                        delivery.left(client=by_client())
                    self.close_connection = True
                    return
                try:
                    result = app.run(body, chat, lambda delta: True, prepared=prepared, cancelled=cancelled,
                                     **({"_canonical_projection": projection} if projection is not None else {}),
                                     request_id=self.request_id, arrived=self.arrived, delivery=delivery)
                except RequestCancelled:
                    self.close_connection = True
                    delivery.left(client=by_client())
                    if drain_aborted():
                        return self._drain_refusal(False)
                    return
                except RequestError as exc:
                    delivery.failed(exc)
                    return self._refuse(exc, field)
                except Exception as exc:
                    delivery.failed(exc)
                    json_output.allocation_failed(self, exc)
                    _log_error(exc)
                    try:
                        self._json(500, {"error": server_error(_error_message(exc))})
                    except OSError:
                        pass
                    return
                usage = usage_of(result)
                if chat:
                    message: dict[str, Any] = {"role": "assistant", "content": result["content"] or None}
                    if result["reasoning"]:
                        message["reasoning_content"] = result["reasoning"]
                    if result["calls"]:
                        message["tool_calls"] = result["calls"]
                    payload = {"id": rid, "object": "chat.completion", "created": created, "model": model,
                               "choices": [{"index": 0, "message": message, "logprobs": result.get("logprobs"),
                                            "finish_reason": result["finish"]}],
                               "usage": usage, "providerone": result["stats"]}
                else:
                    payload = {"id": rid, "object": "text_completion", "created": created, "model": model,
                               "choices": [{"index": 0, "text": result["content"], "logprobs": None,
                                            "finish_reason": result["finish"]}],
                               "usage": usage, "providerone": result["stats"]}
                if result.get("stop_sequence") is not None:
                    payload["stop_sequence"] = result["stop_sequence"]
                if not self._json(200, payload):
                    delivery.left(client=by_client())

        def _post_decisions(self, method: str = "decisions") -> None:
            decide = getattr(app, method, None)
            if decide is None:
                if not self._discard_body():
                    return
                return self._json(404, {"error": unknown_route("POST", self.path)})
            try:
                body = json_nesting.loads(read_body(self) or b"{}")
                if not isinstance(body, dict):
                    raise RequestError("request body must be an object")
                requested_model(app, body)
            except RequestError as exc:
                return self._refuse(exc)
            except Exception as exc:        # noqa: BLE001 - a bad body is a client error
                json_output.allocation_failed(self, exc)
                return self._json(400, {"error": invalid_request(_error_message(exc))})
            try:
                payload = decide(body)
            except RequestError as exc:
                return self._refuse(exc)
            except DecisionError as exc:
                return self._json(400, {"error": invalid_request(_error_message(exc))})
            except Exception as exc:        # a scoring failure is the server's, not a bad body
                json_output.allocation_failed(self, exc)
                _log_error(exc)
                try:
                    return self._json(500, {"error": server_error(_error_message(exc))})
                except OSError:
                    return
            self._json(200, payload)

    engine = getattr(app, "engine", None)
    if (getattr(engine, "execution_provider", None) == "sm70"
            and (getattr(engine, "adaptive_sessions", False)
                 or (getattr(engine, "capacity_plan", None) or {}).get("session_capacity") is not None)):
        Handler.requires_finite_limits = True
        Handler.pending_request_limit = app.max_pending_requests
    if getattr(engine, "serving_profiles", None) is not None:
        from providerone.cuda.profile_app import bind_http

        bind_http(Handler, app)
    from providerone.server.auth_http import handler
    return handler(json_output.bind_handler(Handler, app), app)


def _drain(server: Server, drain_s: float) -> None:
    """Wait for admitted generation to finish or the deadline, abort the rest, then stop serving."""

    try:
        at = time.monotonic()
        print(f"[providerone] draining: {server.generations()} generation request(s) in flight, "
              f"deadline {drain_s:g}s", flush=True)
        while server.generations() and time.monotonic() < at + drain_s:
            time.sleep(0.05)
        aborted = server.generations()
        if aborted:
            server.drain_abort.set()               # handlers end their streams with an error event and [DONE]
            until = time.monotonic() + DRAIN_ABORT_S
            while server.generations() and time.monotonic() < until:
                time.sleep(0.05)
            print(f"[providerone] drain deadline: aborted {aborted} generation request(s)", flush=True)
        else:
            print(f"[providerone] drained in {time.monotonic() - at:.1f}s", flush=True)
    finally:
        server.shutdown()


def serve(app: App, host: str, port: int, *, server: Server | None = None, drain_s: float = DRAIN_S) -> None:
    """Serve until interrupted. The first SIGTERM drains (new generation gets 503, admitted generation runs up to
    ``drain_s`` seconds, then is aborted); a second SIGTERM or SIGINT closes at once."""

    import signal

    if isinstance(drain_s, bool) or not isinstance(drain_s, (int, float)) or not math.isfinite(drain_s) or drain_s < 0:
        raise ValueError("the shutdown drain must be a finite nonnegative number of seconds")
    drainer: list[threading.Thread] = []

    def _terminate(signum: int, frame: Any) -> None:
        owner = server
        if drainer or not hasattr(owner, "draining"):
            raise KeyboardInterrupt                 # a second signal (or no drain support): close now
        owner.drain_deadline = time.monotonic() + drain_s
        owner.draining.set()
        drainer.append(threading.Thread(target=_drain, args=(owner, drain_s),
                                        name="providerone-drain", daemon=True))
        drainer[0].start()

    signal.signal(signal.SIGTERM, _terminate)
    server = server if server is not None else Server((host, port), make_handler(app),
                                                     max_connections=getattr(app, "max_http_connections", None))
    json_output.validate_server(server, app)
    primary = None
    try:
        from contextlib import nullcontext
        auth = getattr(app, "auth", None)
        with auth.signals() if auth is not None else nullcontext():
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            server.server_close()
        except BaseException as cleanup:
            if primary is not None and primary is not cleanup:
                raise primary from cleanup
            raise
