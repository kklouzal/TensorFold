"""ds41_fork: what a captured fork's first launch follows, and the results of the graph's replays."""

import ctypes

import pytest
import torch

from providerone.cuda.sm70 import ds41_fork
from providerone.families.deepseek_v4.cuda import ab    # experiment only

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 CUDA required")


def followed(stream):
    """How many launches the captured stream's next one will follow."""
    status, count = ctypes.c_int(), ctypes.c_size_t()
    assert ctypes.CDLL("libcudart.so.12").cudaStreamGetCaptureInfo_v2(
        ctypes.c_void_p(stream.cuda_stream), ctypes.byref(status), None, None, None, ctypes.byref(count)) == 0
    return count.value


def captured(fork, joined, body):
    """(launches that each fork's first one follows, result) of four layers: a launch, then two of a second stream beside one
    of the main line, joined in every layer or in the last one only. ``body``: in a conditional node, as a verify frame of
    several row counts is (``dspark_graph.SpecShape._menu``)."""
    x = torch.arange(1 << 20, dtype=torch.float32, device="cuda")
    out, flag = torch.empty_like(x), torch.ones((), dtype=torch.bool, device="cuda")
    graph, outer, work, side = torch.cuda.CUDAGraph(), torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
    follows = []

    def layers():
        y, branches, read = x + 1, [], []       # read: what the branches read, kept until they are joined
        for layer in range(4):
            y = y * 3
            fork(side, work)
            follows.append(followed(side))
            with torch.cuda.stream(side):
                branches.append((y + layer) * 2)
            read.append(y)
            y = y - 1
            if joined or layer == 3:
                work.wait_stream(side)
                for z in branches:
                    y = y + z
                branches, read = [], []
        out.copy_(y)

    with torch.cuda.graph(graph, stream=outer if body else work):
        if body:
            graph.begin_capture_to_if_node(flag)
            inner = torch.cuda.current_stream()
            work.wait_stream(inner)
            with torch.cuda.stream(work):
                layers()
            inner.wait_stream(work)
            graph.end_capture_to_conditional_node()
        else:
            layers()
    for _ in range(3):
        out.zero_()
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
    return follows, out


@pytest.mark.parametrize("body", (False, True))
@pytest.mark.parametrize("joined", (True, False))
def test_a_fork_follows_no_launch_that_the_main_line_has_joined(monkeypatch, joined, body):
    plain, expected = captured(lambda side, main: side.wait_stream(main), joined, body)
    unchanged, same = captured(ds41_fork.fork, joined, body)        # experiment only: every variant but edges
    assert unchanged == plain and torch.equal(same, expected)
    monkeypatch.setattr(ab, "current", "edges")
    follows, got = captured(ds41_fork.fork, joined, body)
    assert plain == [1, 2, 2, 2]                            # the first fork has no earlier launch of the second stream
    assert follows == ([1] * 4 if joined else plain)
    assert expected.any() and torch.equal(got, expected)
