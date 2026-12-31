"""Exercise platform-dependent diagnostics and CUDA guards without a Windows host."""

import os
import socket
import sys
import types
from unittest import mock

import pytest


def test_windows_dumps_stacks_through_a_python_handler(monkeypatch):
    from providerone.server import stacks

    seen = {}
    monkeypatch.setattr(stacks, "faulthandler", types.SimpleNamespace(dump_traceback=lambda **kw: seen.update(kw)))
    monkeypatch.setattr(stacks.signal, "signal", lambda signum, handler: seen.update(armed=(signum, handler)))
    monkeypatch.setattr(stacks, "_started", True)
    stacks.arm()
    signum, handler = seen["armed"]
    handler(signum, None)
    assert signum == stacks.DUMP and seen["all_threads"] is True


def test_a_hung_up_client_reads_as_cancelled():
    from providerone.server.cancellation import socket_cancellation

    listen, other = socket.socketpair()
    other.close()                              # the client hung up: the next peek says so, on either OS
    try:
        assert socket_cancellation(listen).cancelled
    finally:
        listen.close()


def test_a_live_connection_never_reads_as_cancelled():
    from providerone.server.cancellation import socket_cancellation

    listen, other = socket.socketpair()
    with listen, other:                        # a byte to peek is not a hang-up, and either answer must not block
        other.sendall(b"e")
        assert not socket_cancellation(listen).cancelled


def test_a_windows_read_stages_through_a_pinned_block(tmp_path):
    torch = pytest.importorskip("torch")
    from providerone.cuda import direct_read

    data = bytes(range(256)) * 4
    path = tmp_path / "weights.bin"
    path.write_bytes(data)
    reader = direct_read.Reader()
    reader.direct, reader.staged = False, True  # a Windows Reader: no O_DIRECT to use, so reads stage

    raw = reader.read(path, 256, 512, "cuda" if torch.cuda.is_available() else "cpu", pinned=True)
    assert raw.cpu().tolist() == list(data[256:768])


def test_tensor_parallel_is_refused_on_windows_by_name():
    pytest.importorskip("torch")
    from providerone.cuda import comm

    with mock.patch.object(os, "name", "nt"):
        with pytest.raises(RuntimeError, match="does not run tensor-parallel"):
            comm._library()


def test_an_sm75_card_is_refused_by_name_at_startup():
    from providerone.cuda import build

    gpu = types.SimpleNamespace(
        version=types.SimpleNamespace(cuda="13.2"),
        cuda=types.SimpleNamespace(is_available=lambda: True,
                                   get_device_capability=lambda: (7, 5),
                                   get_device_name=lambda: "NVIDIA GeForce RTX 2080 Ti"),
    )
    with mock.patch.dict(sys.modules, {"torch": gpu}):
        with pytest.raises(ValueError, match="2080 Ti"):
            build.refuse_old_gpu(build.MIN_CAPABILITY)
