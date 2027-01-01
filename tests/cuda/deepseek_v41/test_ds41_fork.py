"""ds41_fork: the edges of a captured fork, and the results of the graph's replays."""

import ctypes

import pytest
import torch

from providerone.cuda.sm70 import ds41_fork

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 CUDA required")


def captured(fork, joined):
    """(edges, result) of four layers, each a launch, then two of a second stream beside one of the main line. They are
    joined in every layer, or in the last one only."""
    x = torch.arange(1 << 20, dtype=torch.float32, device="cuda")
    graph, work, side = torch.cuda.CUDAGraph(keep_graph=True), torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=work):
        y, branches = x + 1, []
        for layer in range(4):
            y = y * 3
            fork(side, work)
            with torch.cuda.stream(side):
                branches.append((y + layer) * 2)
            y = y - 1
            if joined or layer == 3:
                work.wait_stream(side)
                for z in branches:
                    y = y + z
                branches = []
    edges = ctypes.c_size_t()
    assert ctypes.CDLL("libcudart.so.12").cudaGraphGetEdges(ctypes.c_void_p(graph.raw_cuda_graph()), None, None,
                                                            ctypes.byref(edges)) == 0
    graph.instantiate()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    return edges.value, y.clone()


@pytest.mark.parametrize("joined", (True, False))
def test_a_fork_has_no_edge_from_a_launch_that_the_main_line_has_joined(joined):
    plain, expected = captured(lambda side, main: side.wait_stream(main), joined)
    edges, got = captured(ds41_fork.fork, joined)
    assert edges == plain - (3 if joined else 0)        # the first fork has no earlier launch of the second stream
    assert torch.equal(got, expected)
