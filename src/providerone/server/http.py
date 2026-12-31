"""Owned HTTP transport and common OpenAI model-response helpers."""

from __future__ import annotations

import errno
import math
import selectors
import socket
import threading
from http.server import ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote

from providerone.cleanup import raise_failures
from providerone.server import json_output, stats
from providerone.server.errors import ModelNotFound, RequestError, error_body


class Server(ThreadingHTTPServer):
    """Own accepted sockets and join their handlers before model teardown.

    Closing stops admission, cancels request work and interrupts socket IO. A
    failed or interrupted drain retains the journal for an explicit retry.
    Callers must retain the application until ``handlers_drained`` is true.
    There is no implicit timeout or worker-count limit. ``max_connections``
    optionally pauses acceptance while that many handler owners are retained;
    unaccepted connections wait in the existing bounded listen backlog.
    """

    request_queue_size = 128
    daemon_threads = False

    def __init__(self, *args: Any, max_connections: int | None = None, **kwargs: Any) -> None:
        if max_connections is not None and (type(max_connections) is not int or max_connections <= 0):
            raise ValueError("max_connections must be a positive integer or None")
        handler = args[1] if len(args) > 1 else kwargs.get("RequestHandlerClass")
        json_output.validate_connections(handler, max_connections)
        if getattr(handler, "requires_finite_limits", False):
            from providerone.server.request_limits import require_finite_endpoint_limits

            require_finite_endpoint_limits(max_pending_requests=handler.pending_request_limit,
                                           max_http_connections=max_connections)
        self.max_connections = max_connections
        self._capacity_changed = threading.Event() if max_connections is not None else None
        self._capacity_poll = 0.5
        if max_connections is not None:
            self._accept_gate = threading.Lock()
            self._accept_without_limit = self._handle_request_noblock
            self._handle_request_noblock = self._handle_request_with_capacity
            self.service_actions = self._service_actions_bounded
        self._connections: dict[Any, dict[str, Any]] = {}
        self._connection_lock = threading.RLock()
        self._close_lock = threading.Lock()
        self.stopping = threading.Event()
        self._serve_stop = threading.Event()
        self._serving_thread = None
        self._handler_failure = None
        self.handlers_drained = False
        # Graceful shutdown drain (providerone.cuda.http.serve): while draining,
        # new generation requests are refused with 503; drain_abort cancels the
        # admitted ones at the deadline. ``drain_deadline`` is a monotonic time.
        self.draining = threading.Event()
        self.drain_abort = threading.Event()
        self.drain_deadline: float | None = None
        self._generations = 0
        super().__init__(*args, **kwargs)

    def begin_generation(self) -> bool:
        """Count one admitted generation request; False (nothing counted) once draining."""
        with self._connection_lock:
            if self.draining.is_set():
                return False
            self._generations += 1
            return True

    def end_generation(self) -> None:
        with self._connection_lock:
            self._generations -= 1

    def generations(self) -> int:
        """Admitted generation requests whose handlers have not yet returned."""
        with self._connection_lock:
            return self._generations

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        if self.max_connections is not None:
            if type(poll_interval) not in (int, float) or not math.isfinite(poll_interval) or poll_interval <= 0:
                raise ValueError("bounded HTTP acceptance requires a positive finite poll_interval")
            self._capacity_poll = float(poll_interval)
        lease = threading.Lock()
        with lease:
            try:
                with self._connection_lock:
                    serving = self._serving_thread
                    if serving is not None and not serving[1].locked():
                        self._serving_thread = None
                    if self.stopping.is_set() or self._serving_thread is not None:
                        raise RuntimeError("this server has closed or is already serving")
                    self._serve_stop.clear()
                    self._serving_thread = threading.current_thread(), lease
                # Match socketserver's one-descriptor polling strategy while
                # owning the loop scope before any interruptible startup.
                selector_type = getattr(selectors, "PollSelector", selectors.SelectSelector)
                with selector_type() as selector:
                    selector.register(self, selectors.EVENT_READ)
                    while not self._serve_stop.is_set():
                        ready = selector.select(poll_interval)
                        if self._serve_stop.is_set():
                            break
                        if ready:
                            self._handle_request_noblock()
                        self.service_actions()
            finally:
                with self._connection_lock:
                    serving = self._serving_thread
                    if serving is not None and serving[1] is lease:
                        self._serving_thread = None

    def shutdown(self) -> None:
        """Stop a distinct serving scope, including interrupted startup."""
        with self._connection_lock:
            serving = self._serving_thread
            if serving is not None and serving[0] is threading.current_thread() and serving[1].locked():
                raise RuntimeError("the server loop cannot join itself")
            self._serve_stop.set()
            if self._capacity_changed is not None:
                self._capacity_changed.set()
        if serving is not None:
            # Native with cleanup releases this even if Python finalization
            # was interrupted before it could publish loop completion.
            with serving[1]:
                pass

    def handle_request(self) -> None:
        """Retain stdlib's single-request path and its completed-worker reclamation."""
        primary = None
        try:
            super().handle_request()
        except BaseException as error:
            primary = error
            raise
        finally:
            try:
                self.service_actions()
            except BaseException as cleanup:
                if primary is not None and primary is not cleanup:
                    raise primary from cleanup
                raise

    def _handle_request_with_capacity(self) -> None:
        """Wait without accepting at capacity; reselect after an owner retires.

        The connection lock linearizes full-state observation and clearing the
        notification against handler completion and shutdown. The existing
        poll interval also observes failed native handler/socket retirement.
        Reselecting avoids accepting from stale readiness after this wait.
        """
        with self._accept_gate:
            with self._connection_lock:
                if self.stopping.is_set() or self._serve_stop.is_set():
                    return
                # Pool retirement sets this event without taking the socket
                # lock. Clear BEFORE observing either capacity predicate.
                self._capacity_changed.clear()
                full = len(self._connections) >= self.max_connections
                payload_pool = getattr(self.RequestHandlerClass, "_host_payload_pool", None)
                if payload_pool is not None:
                    full = full or payload_pool.fixed_slots_full()
                retired = full and any(j["closed"] or "close_error" in j for j in self._connections.values())
            if full:
                if not retired:
                    self._capacity_changed.wait(self._capacity_poll)
                self.service_actions()
                return
            self._accept_without_limit()

    def connection_snapshot(self) -> dict[str, int | None]:
        """Handler owners include sockets whose fallible retirement is pending."""
        with self._connection_lock:
            return {"in_use": len(self._connections), "limit": self.max_connections}

    @staticmethod
    def _interrupt(request: socket.socket) -> None:
        try:
            request.shutdown(socket.SHUT_RDWR)
        except OSError as error:
            # An already disconnected/closed socket has no outstanding IO.
            if error.errno not in (errno.ENOTCONN, errno.EBADF):
                raise

    def process_request(self, request: socket.socket, client_address: Any) -> None:
        with self._connection_lock:
            if self.stopping.is_set():
                super().shutdown_request(request)
                return
            journal = {"entered": False, "start_error": None, "thread": None, "closed": False,
                       "start_attempted": False, "lease": None, "entry": None}
            self._connections[request] = journal
            try:
                journal["lease"] = threading.Lock()
                journal["entry"] = threading.Event()
                worker = threading.Thread(target=self.process_request_thread,
                                          args=(request, client_address), daemon=False)
                journal["thread"] = worker
                journal["start_attempted"] = True
                worker.start()
                journal["entry"].wait()         # entry publishes before the worker asks for this connection lock
            except BaseException as error:
                # start() can be interrupted after spawning but before return.
                # Do not assume absence of an ident means absence of a worker.
                journal["start_error"] = error
                self.stopping.set()
                raise

    def shutdown_request(self, request: socket.socket) -> None:
        with self._connection_lock:
            owned = request in self._connections
        if owned:
            self._interrupt(request)             # the worker alone closes its IO
        else:
            super().shutdown_request(request)

    def process_request_thread(self, request: socket.socket, client_address: Any) -> None:
        journal = self._connections[request]
        with journal["lease"]:
            try:
                journal["entry"].set()
                with self._connection_lock:
                    journal["entered"] = True
                if not self.stopping.is_set():
                    try:
                        self.finish_request(request, client_address)
                    except Exception:
                        self.handle_error(request, client_address)
            except BaseException as error:
                with self._connection_lock:
                    if self._handler_failure is not error:
                        try:
                            raise_failures(self._handler_failure, [error])
                        except BaseException as failure:
                            self._handler_failure = failure
                    self.stopping.set()
            finally:
                try:
                    super().shutdown_request(request)
                except BaseException as error:
                    with self._connection_lock:
                        journal["close_error"] = error
                else:
                    with self._connection_lock:
                        journal["closed"] = True
                finally:
                    if self._capacity_changed is not None:
                        try:
                            self._capacity_changed.set()
                        except BaseException as error:
                            with self._connection_lock:
                                try:
                                    raise_failures(self._handler_failure, [error])
                                except BaseException as failure:
                                    self._handler_failure = failure
                                self.stopping.set()

    def begin_json_encoding(self, handler) -> None:
        """Admit one existing handler's encode, never after fatal publication."""
        with self._connection_lock:
            failure = self._handler_failure
            if failure is not None:
                handler.close_connection = True
                raise failure

    def fail_json_encoding(self, handler, primary) -> None:
        # The proven native tuple-ENOMEM branch can retain its writer. Poison
        # before any broad HTTP exception handler can try another C encoding.
        notify = False
        with self._connection_lock:
            if self._handler_failure is None:
                self._handler_failure = primary
                notify = True
            self.stopping.set()
            handler.close_connection = True
        if notify:
            try:
                handler.notify_json_failure(primary)
            except BaseException as secondary:
                raise_failures(primary, [secondary])

    def service_actions(self) -> None:
        # Reap completed handlers at the server-loop control point. Retiring
        # from inside a handler would lose its join ownership before exit.
        with self._connection_lock:
            for request, journal in tuple(self._connections.items()):
                worker = journal["thread"]
                if journal["closed"] and not worker.is_alive():
                    with journal["lease"]:
                        pass
                    worker.join()
                    self._connections.pop(request)
            failure = self._handler_failure
        if failure is not None:
            raise failure

    def _service_actions_bounded(self) -> None:
        # Closed socket publication precedes the wakeup. Wait for the native
        # target scope outside the journal lock, including failed wakeup handling.
        with self._connection_lock:
            retired = [(request, journal) for request, journal in self._connections.items() if journal["closed"]]
        for request, journal in retired:
            with journal["lease"]:
                pass
            journal["thread"].join()
            with self._connection_lock:
                if self._connections.get(request) is journal:
                    self._connections.pop(request)
        with self._connection_lock:
            failure = self._handler_failure
            if failure is None:
                failure = next((j["close_error"] for j in self._connections.values() if "close_error" in j), None)
        if failure is not None:
            raise failure

    def server_close(self) -> None:
        with self._connection_lock:
            current = threading.current_thread()
            serving = self._serving_thread
            if ((serving is not None and serving[0] is current and serving[1].locked())
                    or any(j["thread"] is current for j in self._connections.values())):
                raise RuntimeError("the server loop or a connection handler cannot join itself")
        with self._close_lock:
            with self._connection_lock:
                self.stopping.set()
                if self._capacity_changed is not None:
                    self._capacity_changed.set()
                serving = self._serving_thread
                journals = tuple(self._connections.items())
            if serving is not None:
                self.shutdown()                  # only a distinct serving thread
            super().server_close()               # no inherited worker registry
            for request, _ in journals:
                self._interrupt(request)
            for request, journal in journals:
                if not journal["start_attempted"]:
                    # Construction cannot publish a native actor. Its socket
                    # was journaled first and remains owned through cleanup.
                    super().shutdown_request(request)
                    with self._connection_lock:
                        self._connections.pop(request)
                    continue
                if not journal["entry"].is_set():
                    raise RuntimeError("connection start did not settle; its owners remain retained") from journal["start_error"]
                # Thread.join can mark an active target stopped after SIGINT
                # on CPython. The native handler/socket scope retires first.
                with journal["lease"]:
                    pass
                journal["thread"].join()
                with self._connection_lock:
                    if request in self._connections:  # failed worker socket cleanup
                        if not journal["closed"]:
                            super().shutdown_request(request)
                        self._connections.pop(request)
            with self._connection_lock:
                if self._connections:
                    raise RuntimeError("accepted connection owners remain after shutdown")
                self.handlers_drained = True
                failure = self._handler_failure
            if failure is not None:
                raise failure


def requested_model(app: Any, body: Any) -> str:
    """The id a reply names: the request's ``model`` when this endpoint answers to it (``--name`` or an alias), the
    served name when the request omits it or sends null. Any other id is ModelNotFound (HTTP 404); a model that is
    not a string is a RequestError."""

    name = str(getattr(app, "served_name", "") or getattr(app, "served", "") or "")
    asked = body.get("model") if isinstance(body, dict) else None
    if asked is None:
        return name
    if not isinstance(asked, str):
        raise RequestError("model must be a string naming a served model")
    if getattr(app, "model_policies", False):       # GLM: ``ID@POLICY`` names a served id and a draft policy
        asked = asked.split("@", 1)[0]
    ids = getattr(app, "model_ids", None) or [name]
    if asked not in ids:
        raise ModelNotFound(f"The model `{_shown(asked)}` does not exist on this server, which serves "
                            f"{', '.join(ids)} (GET /v1/models)")
    return asked


SHOWN_ID = 256          # characters of an unknown model id its 404 repeats: an error stays small whatever is sent


def _shown(model: str) -> str:
    return model if len(model) <= SHOWN_ID else f"{model[:SHOWN_ID]}... ({len(model)} characters)"


def model_route(path: str) -> str | None:
    """A models path's model id ("" for the list), else None. An id may hold slashes (``org/name``) and %-escapes."""

    path = path.split("?", 1)[0].rstrip("/")
    for prefix in ("/v1/models", "/models"):
        if path == prefix:
            return ""
        if path.startswith(prefix + "/"):
            return unquote(path[len(prefix) + 1:])
    return None


def models_reply(app: Any, model_id: str, max_model_len: int | None) -> tuple[int, dict[str, Any]]:
    """(status, body) of GET /v1/models (``model_id`` "") or GET /v1/models/{model}: OpenAI's Model, plus vLLM's
    ``max_model_len`` (the served context length, null where none is known); ``created`` is this server's start, so a
    listing is stable while it runs. An id this endpoint does not serve is 404 ``model_not_found``."""

    beside = getattr(app, "companions", None)
    lengths = {**({} if beside is None else beside.models()), **{name: max_model_len for name in app.model_ids}}

    def entry(name: str) -> dict[str, Any]:
        return {"id": name, "object": "model", "created": int(stats.STARTED_UNIX_S), "owned_by": "providerone",
                "max_model_len": lengths[name]}

    if not model_id:
        return 200, {"object": "list", "data": [entry(name) for name in (*app.model_ids, *(n for n in lengths if n not in app.model_ids))]}
    if model_id not in lengths:
        return 404, {"error": error_body(ModelNotFound(f"The model `{_shown(model_id)}` does not exist on this "
                                                       "server (GET /v1/models)"))}
    return 200, entry(model_id)


def wants_usage_chunk(body: Any) -> bool:
    """Whether the request asked for the spec's usage-only chunk before [DONE] (stream_options.include_usage)."""

    options = body.get("stream_options") if isinstance(body, dict) else None
    return bool(isinstance(options, dict) and options.get("include_usage"))
