# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from 1Cat-vLLM 4d57473db67eb77a13018d179e4d95169e82044f benchmarks/deepseek_v41/tests/test_topk_par.py (blob 1f0b6191a5215e5e27b333279462f11724c2f922).
# TensorFold changes: imports; the script body is one pytest function asserting its own "ALL OK" criterion;
# its CUDA-event timing loop is dropped (benchmark output, not a check).
import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels.index_topk import (
    index_topk,
    index_topk_parallel,
    segmented_workspace,
)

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


def test_segmented_topk_reuses_prefill_workspace_through_native_context():
    rows, max_width = 32, 1 << 20
    scores = torch.zeros(rows, max_width, dtype=torch.float16, device="cuda")
    scores[:, ::3] = -0.0
    scores[:, 257::251] = 1.0
    positions = torch.empty(rows, dtype=torch.int32, device="cuda")
    valid = torch.ones(rows, dtype=torch.bool, device="cuda")
    valid[2] = False
    expected = torch.empty(rows, 512, dtype=torch.int32, device="cuda")
    result = torch.empty_like(expected)
    workspace = segmented_workspace(rows, max_width, scores.device)

    for width, ratio in ((max_width, 1), (262_145, 2), (524_288, 2)):
        positions.fill_(width * ratio - 1)
        positions[0] = 510 * ratio - 1
        positions[1] = 513 * ratio - 1
        positions[3] = (width - 17) * ratio - 1
        view = scores[:, :width]
        index_topk(expected, view, positions, valid, ratio)
        result.fill_(-2)
        index_topk_parallel(result, view, positions, valid, ratio, workspace=workspace)
        assert torch.equal(result, expected)
