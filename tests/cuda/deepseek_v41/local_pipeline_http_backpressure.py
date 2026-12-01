"""Opt-in loopback witness for a real PP2 HTTP writer and its FIFO mailbox."""

from dataclasses import dataclass
import json
import os
import select
import socket
from socketserver import _SocketWriter
from struct import unpack_from
import sys
from threading import Lock, get_ident, local
from time import monotonic, monotonic_ns

import local_pipeline_batch as batch


# Linux tcp_info UAPI, through tcpi_snd_wnd (peer's advertised window).
_TCP_SND_WND_OFFSET = 228
_TCP_INFO_BYTES = _TCP_SND_WND_OFFSET + 4
_SEND_BUFFER = 2048
_PHASE_LIMIT_S = 240
_PROMPT_TOKENS = 8192
_REPLY_TOKENS = 512


def settings(args):
    options = (args.http_backpressure_port, args.http_backpressure_sibling_port, args.http_backpressure_case)
    if options == (None, None, None):
        return None
    slow, sibling, case = options
    if (any(port is None or not 1024 <= port <= 65535 for port in (slow, sibling))
            or slow == sibling or case is None or args.slots < 2 or args.leader_only_sampling
            or not args.ordered_unfiltered_sampling or args.teacher_corpus is not None
            or args.output_credit_diagnostic not in (1, 2) or args.decode_stage_profile is not None):
        raise ValueError("HTTP pressure needs two distinct loopback client ports, a drain/reset case, ordered sampling and explicit output credit")
    if {slow, sibling} & ({args.http_port} | (set(range(args.port, args.port + 3)) if args.port is not None else set())):
        raise ValueError("HTTP pressure client ports must differ from listens and rendezvous")
    return {"schema": 1, "slow_source_port": slow, "sibling_source_port": sibling, "case": case,
            "output_capacity_tokens": args.output_credit_diagnostic, "requested_send_buffer_bytes": _SEND_BUFFER,
            "phase_limit_s": _PHASE_LIMIT_S, "diagnostic_only": True, "release_selection_allowed": False}


def peer_window(connection):
    info = connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, _TCP_INFO_BYTES)
    if len(info) != _TCP_INFO_BYTES:
        raise RuntimeError("Linux TCP_INFO does not expose the peer receive window")
    return unpack_from("=I", info, _TCP_SND_WND_OFFSET)[0]


def writer_owner(thread_id, connection, submit_code, scheduler):
    frame = sys._current_frames().get(thread_id)
    writer = False
    while frame is not None:
        if frame.f_code is _SocketWriter.write.__code__:
            writer = frame.f_locals["self"]._sock is connection
        elif writer and frame.f_code is submit_code:
            state = frame.f_locals
            if state.get("self") is scheduler and state.get("kind") == "tokens":
                return state["stream"], state["box"], state["value"]
            return None
        frame = frame.f_back
    return None


def full_callback(ownership, capacity, callback):
    return (ownership["maximum_token_ids"] == _REPLY_TOKENS
            and ownership["production_capacity_tokens"] == capacity
            and ownership["callback_inflight_tokens"] == len(callback) == 1
            and ownership["queued_token_ids"] + len(callback) == capacity
            and ownership["published_token_ids"] - ownership["consumer_dequeued_token_ids"] == ownership["queued_token_ids"]
            and not ownership["reserved_production_tokens"] and not ownership["terminal_cells"]
            and ownership["published_token_ids"] < _REPLY_TOKENS)


def terminal_box(ownership, capacity, count):
    return (ownership["maximum_token_ids"] == _REPLY_TOKENS
            and ownership["production_capacity_tokens"] == capacity
            and ownership["published_token_ids"] == ownership["consumer_dequeued_token_ids"] == count
            and not any(ownership[key] for key in ("queued_token_ids", "queued_chunks", "progress_cells",
                                                   "callback_inflight_tokens", "reserved_production_tokens", "terminal_cells")))


@dataclass
class Request:
    connection: object
    thread: int
    request_id: str | None = None
    prompt_sha256: str | None = None
    seed: int | None = None
    write_refused_ns: int | None = None
    cancelled: bool = False
    reply: dict | None = None
    handler_returned: bool = False


class Backpressure:
    """The server loop observes two handler owners, with no additional worker or reader."""

    def __init__(self, config, out, app, scheduler):
        from tensorfold.cuda.output_mailbox import OutputMailbox
        from tensorfold.cuda.scheduler import Scheduler
        from tensorfold.server.cancellation import RequestCancelled

        if (sys.platform != "linux" or sys.implementation.name != "cpython"
                or not getattr(sys, "_is_gil_enabled", lambda: True)() or not hasattr(socket, "TCP_INFO")):
            raise RuntimeError("the private PP2 HTTP pressure witness requires Linux CPython with the GIL and TCP_INFO")
        self.config, self.out, self.app, self.scheduler = config, out, app, scheduler
        self.submit_code, self.mailbox_type, self.cancelled_error = Scheduler.submit.__code__, OutputMailbox, RequestCancelled
        self.slow_port, self.sibling_port = config["slow_source_port"], config["sibling_source_port"]
        self.capacity = config["output_capacity_tokens"]
        self.requests, self.lock, self.thread = {}, Lock(), local()
        self.deadline = monotonic() + _PHASE_LIMIT_S
        self.owner = self.before = self.after = self.receipt = self.selected_terminal = self.after_ns = None
        self.run, self.generate = app.run, app.engine.generate
        app.run, app.engine.generate = self.run_request, self.generate_request

    def listener(self, server_class, handler_class):
        probe = self

        class Server(server_class):
            def get_request(self):
                connection, peer = super().get_request()
                if peer == ("127.0.0.1", probe.slow_port):
                    try:
                        connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, _SEND_BUFFER)
                        peer_window(connection)
                    except BaseException:
                        connection.close()
                        raise
                return connection, peer

            def _service_actions_bounded(self):
                super()._service_actions_bounded()
                probe.sample(self)

        class Handler(handler_class):
            def do_POST(self):
                port = self.client_address[1]
                if self.client_address[0] != "127.0.0.1" or port not in (probe.slow_port, probe.sibling_port):
                    return super().do_POST()
                with probe.lock:
                    if (port in probe.requests or self.path != "/v1/chat/completions"
                            or (port == probe.sibling_port and probe.before is None)):
                        raise RuntimeError("unexpected request in the private PP2 HTTP pressure witness")
                    request = Request(self.connection, get_ident())
                    probe.requests[port] = request
                probe.thread.request = request
                try:
                    super().do_POST()
                finally:
                    del probe.thread.request
                    with probe.lock:
                        request.handler_returned = True

        return Server, Handler

    def run_request(self, body, chat, emit, **kwargs):
        request = getattr(self.thread, "request", None)
        if request is None:
            raise RuntimeError("only the two scoped loopback clients may generate during the HTTP pressure witness")
        if (not chat or body.get("stream") is not True or body.get("max_tokens") != _REPLY_TOKENS
                or body.get("ignore_eos") is not True or body.get("return_token_ids") is not True
                or body.get("draft") is not False or type(body.get("seed")) is not int
                or not isinstance(kwargs.get("request_id"), str)):
            raise ValueError("the HTTP pressure witness needs a seeded 8K/512 sampled D0 chat SSE request")
        with self.lock:
            request.request_id = kwargs["request_id"]
            request.seed = body["seed"]

        def real_emit(delta):
            written = emit(delta)
            if not written:
                with self.lock:
                    if request.write_refused_ns is None:
                        request.write_refused_ns = monotonic_ns()
            return written

        try:
            reply = self.run(body, chat, real_emit, **kwargs)
        except self.cancelled_error:
            with self.lock:
                request.cancelled = True
            raise
        stats = reply["stats"]
        ids = stats.get("token_ids")
        if (reply["prompt_tokens"] != _PROMPT_TOKENS or reply["completion_tokens"] != _REPLY_TOKENS
                or reply["finish"] != "length" or reply["cached_tokens"] != 0
                or not isinstance(ids, list) or len(ids) != _REPLY_TOKENS
                or stats["drafts"] is not False or stats["drafted"] != 0 or stats["rounds"] != _REPLY_TOKENS - 1
                or stats["request_id"] != request.request_id or stats["committed_output_tokens"] != _REPLY_TOKENS
                or not terminal_box(stats["output_ownership"], self.capacity, _REPLY_TOKENS)):
            raise RuntimeError("HTTP pressure sibling or drained reply lacks full native D0 completion")
        with self.lock:
            request.reply = {"prompt_tokens": _PROMPT_TOKENS, "completion_tokens": _REPLY_TOKENS,
                             "rounds": stats["rounds"], "token_ids_sha256": batch.token_digest(ids),
                             "mailbox": stats["output_ownership"]}
        return reply

    def generate_request(self, prompt, max_tokens, sampling, on_tokens, draft=False, stop_eos=True, *, progress=None):
        request = self.thread.request
        if (len(prompt) != _PROMPT_TOKENS or max_tokens != _REPLY_TOKENS or draft or stop_eos
                or sampling is None or (sampling.temperature, sampling.top_k, sampling.top_p, sampling.min_p)
                != (1, 0, 1, 0) or sampling.seed != request.seed):
            raise ValueError("HTTP pressure needs the actual 8K/512 unfiltered sampled D0 engine call")
        with self.lock:
            if request.prompt_sha256 is not None:
                raise RuntimeError("HTTP pressure needs exactly one native sequence per client")
            request.prompt_sha256 = batch.token_digest(prompt)
        return self.generate(prompt, max_tokens, sampling, on_tokens, draft=draft, stop_eos=stop_eos, progress=progress)

    def pressure(self, request):
        sock = request.connection
        if request.handler_returned:
            return None
        try:
            poll = select.poll()
            poll.register(sock, select.POLLOUT)
            if peer_window(sock) != 0 or poll.poll(0):
                return None
            state = writer_owner(request.thread, sock, self.submit_code, self.scheduler)
            if state is None:
                return None
            stream, box, callback = state
            if (not isinstance(box, self.mailbox_type) or stream.delivery_owner.mailbox is not box
                    or not isinstance(callback, list) or stream.cancel.is_set()):
                return None
            with box._changed:
                # The callback object from the HTTP stack must be the exact live
                # mailbox item. The data and counters are observed under its lock.
                if box._inflight is None or box._inflight[0] is not callback:
                    return None
                ownership = box.record()
            if not full_callback(ownership, self.capacity, callback):
                return None
            check = writer_owner(request.thread, sock, self.submit_code, self.scheduler)
            if check is None or any(a is not b for a, b in zip(state, check)) or peer_window(sock) != 0:
                return None
            send_buffer = sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
        except (OSError, ValueError):
            # A disconnected socket can race the read-only observation.
            return None
        sampling = stream.sampling
        if (len(stream.prompt) != _PROMPT_TOKENS or stream.draft or stream.stop_eos or stream.cached != 0
                or stream.count != _REPLY_TOKENS or (sampling.temperature, sampling.top_k, sampling.top_p, sampling.min_p)
                != (1, 0, 1, 0) or sampling.seed != request.seed
                or batch.token_digest(stream.prompt) != request.prompt_sha256):
            raise RuntimeError("the blocked SocketWriter does not own the selected native sampled D0 request")
        return state, {"callback_token_ids": list(callback), "mailbox": ownership, "server_send_buffer_bytes": send_buffer,
                       "peer_advertised_receive_window_bytes": 0, "poll_writable": False,
                       "native_socket_writer_frame": True, "native_scheduler_submit_frame": True}

    def publish(self, phase, **data):
        marker = self.out.parent / "backpressure-state.json"
        temporary = marker.with_suffix(".tmp")
        stamp = monotonic_ns()
        with temporary.open("x") as stream:
            os.fchmod(stream.fileno(), 0o644)  # only the private parent mount is traversable by the host owner
            json.dump({"phase": phase, "phase_monotonic_ns": stamp, **self.config, **data}, stream, indent=2, allow_nan=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(marker)
        return stamp

    def sample(self, server):
        if self.receipt is not None:
            return
        if monotonic() >= self.deadline:
            raise TimeoutError("native PP2 HTTP pressure did not establish both blocked phases and reclaim")
        with self.lock:
            slow, sibling = self.requests.get(self.slow_port), self.requests.get(self.sibling_port)
            if slow is None:
                return
            if self.before is None:
                observation = self.pressure(slow)
                if observation is not None:
                    self.owner, self.before = observation
                    self.publish("before_sibling", before_sibling=self.before)
                elif slow.handler_returned:
                    raise RuntimeError("selected request retired without reaching native TCP zero-window pressure")
                return
            if self.after is None:
                if slow.handler_returned:
                    raise RuntimeError("selected writer retired before the healthy sibling")
                if sibling is not None and sibling.handler_returned:
                    observation = self.pressure(slow)
                    if (sibling.reply is None or sibling.cancelled or sibling.write_refused_ns is not None
                            or observation is None or observation[1] != self.before
                            or any(a is not b for a, b in zip(observation[0], self.owner))):
                        raise RuntimeError("healthy sibling did not retire under the same native zero-window callback")
                    self.after = observation[1]
                    self.after_ns = self.publish("after_sibling", before_sibling=self.before, after_sibling=self.after,
                                                 sibling=self.request_record(sibling))
                return
            if not slow.handler_returned:
                return
            if self.selected_terminal is None:
                self.selected_terminal = self.retire_selected(slow)
                # Stream and mailbox share the real HTTP payload loan. Drop the
                # observation aliases before testing the live endpoint's reclaim.
                self.owner = None
            reclaimed = {"scheduler_pending_requests": self.scheduler.pending_requests,
                         "app_pending_requests": self.app.pending_requests,
                         "fifo_charged_input_claims": len(self.scheduler.waiting.requests(include_reserved=True)[1]),
                         "live_decoder_requests": self.scheduler.decoder.live(),
                         "reserved_kv_tokens": self.scheduler.decoder.kv_usage()["reserved_tokens"],
                         "http_generations": server.generations()}
            with self.scheduler._state_lock:
                reclaimed["scheduler_owned_mailboxes"] = len(self.scheduler._request_boxes)
            # Join the two server-owned socket lifetimes without depending on unrelated stats GET connections.
            with server._connection_lock:
                reclaimed["scoped_http_connections"] = sum(req.connection in server._connections for req in (slow, sibling))
            if any(reclaimed.values()):
                return
            self.receipt = {**self.config, "before_sibling": self.before, "after_sibling": self.after,
                            "same_socket_stream_mailbox_callback": True, "reclaimed": reclaimed,
                            "selected": self.selected_terminal, "sibling": self.request_record(sibling)}
            batch.publish(self.out / "socket-backpressure.json", self.receipt)
            self.publish("reclaimed", **{key: self.receipt[key] for key in ("selected", "sibling", "reclaimed")})
            self.requests.clear()

    def retire_selected(self, request):
        stream, box, _callback = self.owner
        count, mailbox = stream.committed_output_tokens, box.record()
        reset = self.config["case"] == "reset"
        refused = request.write_refused_ns
        if (stream.cancel.is_set() != reset or request.cancelled != reset or (request.reply is None) != reset
                or not (refused is not None and refused > self.after_ns if reset else refused is None)
                or not (self.before["mailbox"]["published_token_ids"] <= count < _REPLY_TOKENS
                        if reset else count == _REPLY_TOKENS)
                or not terminal_box(mailbox, self.capacity, count)):
            raise RuntimeError("native selected writer termination did not match the requested drain/reset case")
        return {**self.request_record(request), "committed_tokens": count,
                "mailbox": mailbox, "scheduler_cancel_requested": reset}

    @staticmethod
    def request_record(request):
        return {"request_id": request.request_id, "prompt_sha256": request.prompt_sha256, "seed": request.seed,
                "handler_returned": request.handler_returned, "app_cancelled": request.cancelled,
                "write_refused_monotonic_ns": request.write_refused_ns, "reply": request.reply}

    def finish(self):
        if self.receipt is None:
            raise RuntimeError("PP2 HTTP stopped before native zero-window, sibling, and reclaim evidence")
