"""SIGTERM drains CUDA generation: refuse new work, finish or cleanly abort admitted work, then close."""

import http.client
import json
import signal
import threading
import time
from unittest.mock import patch

import pytest

pytest.importorskip("tokenizers")
pytest.importorskip("jinja2")

from cuda_http_fixtures import model_directory

from providerone.cuda import http as cuda_http
from providerone.cuda import server
from providerone.server.http import Server


class Engine:
    """Emits one token, then polls the App every 10 ms until released or told to stop (cancelled)."""

    eos = (0,)

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True):
        self.started.set()
        if on_tokens([1]):
            return {}
        for _ in range(3000):
            if self.release.is_set() or on_tokens([]):
                break
            time.sleep(0.01)
        return {}


@pytest.fixture
def served(tmp_path):
    engine = Engine()
    app = engine.app = server.App(engine, model_directory(tmp_path), "test")
    httpd = Server(("127.0.0.1", 0), cuda_http.make_handler(app))
    handlers = []
    done = threading.Event()

    def run():
        with patch.object(signal, "signal", lambda signum, handler: handlers.append(handler)):
            try:
                cuda_http.serve(app, "127.0.0.1", 0, server=httpd, drain_s=DRAIN[0])
            finally:
                done.set()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    while not handlers:
        time.sleep(0.01)
    yield engine, httpd, handlers[0], done
    engine.release.set()
    if not done.is_set():
        httpd.shutdown()
    worker.join(10)


DRAIN = [5.0]


def post(port, stream, route="/v1/chat/completions"):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4000, "stream": stream}
    if route == "/v1/messages":
        body["model"] = "test"
    connection.request("POST", route, json.dumps(body), {"Content-Type": "application/json"})
    response = connection.getresponse()
    return response.status, dict(response.getheaders()), response.read().decode()


def background(port, stream):
    out = []
    thread = threading.Thread(target=lambda: out.append(post(port, stream)), daemon=True)
    thread.start()
    return thread, out


def get(port, route):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request("GET", route)
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def test_draining_refuses_new_generation_and_inflight_request_completes(served):
    engine, httpd, terminate, done = served
    port = httpd.server_port
    thread, out = background(port, True)
    assert engine.started.wait(10)
    terminate(signal.SIGTERM, None)
    for route in ("/v1/chat/completions", "/v1/completions", "/v1/messages"):
        status, headers, payload = post(port, False, route)
        assert status == 503 and 1 <= int(headers["Retry-After"]) <= 5
        assert "shutting down" in json.dumps(json.loads(payload)["error"])
    status, stats = get(port, "/stats")
    assert status == 200 and stats["load"]["draining"] is True
    assert get(port, "/v1/models")[0] == 200
    engine.release.set()
    thread.join(10)
    status, _, payload = out[0]
    assert status == 200 and payload.rstrip().endswith("data: [DONE]") and '"error"' not in payload
    assert done.wait(10)
    assert httpd.handlers_drained


def test_deadline_aborts_stream_with_error_event_and_done(served):
    DRAIN[0] = 0.3
    try:
        engine, httpd, terminate, done = served
        port = httpd.server_port
        streaming, streamed = background(port, True)
        whole, replied = background(port, False)
        assert engine.started.wait(10)
        time.sleep(0.1)
        terminate(signal.SIGTERM, None)
        streaming.join(10)
        whole.join(10)
        status, _, payload = streamed[0]
        assert status == 200 and payload.rstrip().endswith("data: [DONE]")
        assert "shutting down" in payload
        status, headers, payload = replied[0]
        assert status == 503 and "Retry-After" in headers
        assert done.wait(10)
        from providerone.server import metrics
        counters = metrics.of(engine.app)          # aborted by the drain deadline: no client left
        assert counters.outcomes["abort"] == 2 and counters.disconnects == 0
    finally:
        DRAIN[0] = 5.0


def test_second_signal_closes_immediately(served):
    engine, httpd, terminate, done = served
    background(httpd.server_port, True)
    assert engine.started.wait(10)
    terminate(signal.SIGTERM, None)
    assert httpd.draining.is_set() and not done.is_set()
    with pytest.raises(KeyboardInterrupt):     # in the main thread this ends serve_forever: the close path runs
        terminate(signal.SIGTERM, None)
