# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from 1Cat-vLLM 4d57473db67eb77a13018d179e4d95169e82044f benchmarks/deepseek_v41/tests/test_window_ring.py (blob 39a73b301495729defe144d136f2e2566c2de2f9).
# TensorFold changes: imports; the script body is one pytest function asserting its own "ALL OK" criterion;
# its CUDA-event timing loop is dropped (benchmark output, not a check).
"""G4 window ring vs paged window cache: identical attention over chunked prefill + decode."""

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels.attention_ops import (
    WINDOW_RING,
    attend_paged_latents,
    insert_latents,
    insert_window_ring,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_window_ring_matches_paged_window():
    torch.manual_seed(0)
    dev = "cuda"
    H, BS = 16, 64
    total = 1200
    cache = torch.zeros(total // BS + 2, BS, 512, dtype=torch.float16, device=dev)
    table = torch.arange(cache.shape[0], dtype=torch.int32, device=dev)[None]
    ring = torch.zeros(WINDOW_RING, 512, dtype=torch.float16, device=dev)
    sink = torch.randn(H, device=dev)
    ok, start = True, 0
    for T in (300, 200, 6, 6, 3, 400, 1, 5):
        pos = torch.arange(start, start + T, device=dev)
        valid = torch.ones(T, dtype=torch.bool, device=dev)
        values = (torch.randn(T, 512, device=dev) * 0.3).half()
        q = (torch.randn(T, H, 512, device=dev) * 0.3).half()
        insert_latents(cache, values, pos, valid, table, block_size=BS)
        old = attend_paged_latents(q, pos, valid, cache, table, sink, window_block=BS)
        new = attend_paged_latents(
            q, pos, valid, None, table, sink, window_block=BS, window_ring=ring, window_values=values
        )
        insert_window_ring(ring, values, pos, valid)
        same = torch.equal(old, new)
        ok &= same
        print(f"chunk T={T} start={start} equal={same} maxdiff={(old.float() - new.float()).abs().max().item():.3g}")
        start += T
    assert ok


@pytest.mark.parametrize("early", [False, True])
def test_q4_window_ring_matches_pack_after_rounded_rope(early):
    from tensorfold.families.deepseek_v4.cuda.kernels.kv_pack import C_ROW, pack_rows
    from tensorfold.families.deepseek_v4.cuda.kernels.mu_packed import RING, insert_ring
    from tensorfold.families.deepseek_v4.cuda.kernels.norm import rms_norm
    from tensorfold.families.deepseek_v4.cuda.kernels.quant_rope import apply_rope, rope_table
    from tensorfold.families.deepseek_v4.cuda.kernels.rope_qdq import rope_qdq

    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(610)
    chunks = ([0], [RING - 1], [RING], [-1]) if early else (
        list(range(RING - 3, 2 * RING + 2)), list(range(RING - 1, RING + 3)))
    slots = (1, 2, 0, 3) if early else (1, 2)
    cuts = [0]
    for chunk in chunks:
        cuts.append(cuts[-1] + len(chunk))
    positions = torch.tensor([p for chunk in chunks for p in chunk], device=dev)
    valid = torch.ones(cuts[-1], dtype=torch.bool, device=dev)
    padding = cuts[-1] - 1 if early else RING - 1
    valid[padding] = False
    req_slot = torch.tensor(slots, dtype=torch.int32, device=dev)
    table = rope_table().to(dev)
    inputs = torch.randn(cuts[-1], 512, generator=g, device=dev).half()
    weight = torch.randn(512, generator=g, device=dev).abs()
    eps = 1e-6
    normalized = rms_norm(inputs, weight, eps)
    expected = pack_rows(apply_rope(normalized, positions.clamp_min(0), table), compressed=True)
    ring = torch.full((4, RING, C_ROW), 0xA5, dtype=torch.uint8, device=dev)
    reference = ring.clone()
    if early:
        result = rope_qdq(inputs, positions, table, pack_window=True,
                          decode_ring=(ring, req_slot, valid), decode_norm=(weight, eps))
    else:
        result = rope_qdq(normalized, positions, table, pack_window=True)
        assert torch.equal(ring, reference)
        qsl = torch.tensor(cuts, dtype=torch.int32, device=dev)
        token_req = torch.tensor([r for r, chunk in enumerate(chunks) for _ in chunk], dtype=torch.int32, device=dev)
        insert_ring(ring, result, positions, valid, token_req, qsl, req_slot)
    assert result.shape == (cuts[-1], C_ROW) and result.dtype == torch.uint8 and result.is_contiguous()
    assert torch.equal(result, expected)
    for r, chunk in enumerate(chunks):
        for i, pos in enumerate(chunk, start=cuts[r]):
            if i != padding and pos >= 0 and pos > chunk[-1] - RING:
                reference[slots[r], pos % RING].copy_(expected[i])
    assert torch.equal(ring, reference)
