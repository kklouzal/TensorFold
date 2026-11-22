# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from 1Cat-vLLM 4d57473db67eb77a13018d179e4d95169e82044f benchmarks/deepseek_v41/tests/test_topk_par.py (blob 1f0b6191a5215e5e27b333279462f11724c2f922).
# TensorFold changes: imports; the script body is one pytest function asserting its own "ALL OK" criterion;
# its CUDA-event timing loop is dropped (benchmark output, not a check).
import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels.index_topk import index_topk, index_topk_parallel

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_index_topk_parallel_equals_single():
    torch.manual_seed(0)
    ok = True
    for rows, width, start in ((6, 524288, 400000), (6, 524288, 300), (3, 131072, 100000), (6, 65536, 65000)):
        sc = torch.randn(rows, width, device="cuda").half()
        sc[:, ::7] = 0.5  # ties
        pos = torch.arange(start, start + rows, device="cuda")
        valid = torch.ones(rows, dtype=torch.bool, device="cuda")
        a = torch.empty(rows, 512, dtype=torch.int32, device="cuda")
        b = torch.empty_like(a)
        index_topk(a, sc, pos, valid, 1, 512)
        index_topk_parallel(b, sc, pos, valid, 1, 512)
        same = torch.equal(a, b)
        ok &= same
        print(f"rows {rows} width {width} start {start} equal={same}")
    assert ok


@pytest.mark.parametrize("width,ratio", [(16385, 1), (32768, 2), (32769, 1)])
def test_segmented_counts_match_serial_when_active_segments_change(width, ratio):
    rows, k = 8, 512
    generator = torch.Generator(device="cuda").manual_seed(width)
    scores = torch.randn(rows, width + 29, generator=generator, device="cuda", dtype=torch.float16)[:, :width]
    scores[:, ::7] = 0.5
    scores.view(torch.int16)[:, :6] = torch.tensor([0, -32768, 31744, -1024, 32257, -511],
                                                  dtype=torch.int16, device="cuda")
    scores[0].fill_(1.0)  # The sum of four full segments does not fit a signed int16.
    valid = torch.ones(rows, dtype=torch.bool, device="cuda")
    expected = torch.empty(rows, k, dtype=torch.int32, device="cuda")
    storage = torch.empty(rows, k + 8, dtype=torch.int32, device="cuda")
    actual = storage[:, :k]
    positions = torch.full((rows,), width * ratio - 1, dtype=torch.long, device="cuda")

    def segmented():
        index_topk_parallel(actual, scores, positions, valid, ratio, k, graph_histogram=True)

    graph = None
    if width >= 32768:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            segmented()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            segmented()

    for visible in ([width, 8193, 8192, 513, 512, 1, 0, 16384],
                    [512, 1, 8193, 16385, width, 513, 16384, 0]):
        positions.copy_(torch.tensor(visible, device="cuda") * ratio - 1)
        valid.logical_not_()
        valid[::2] = True
        storage.fill_(-1234)
        index_topk(expected, scores, positions, valid, ratio, k)
        if graph is None:
            segmented()
        else:
            graph.replay()
        assert torch.equal(actual, expected)
        assert bool((storage[:, k:] == -1234).all())
        # Legacy eager calls and graph replays reuse the same scratch storage.
        storage[:, :k].fill_(-1234)
        index_topk_parallel(actual, scores, positions, valid, ratio, k)
        assert torch.equal(actual, expected)
