# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from 1Cat-vLLM 4d57473db67eb77a13018d179e4d95169e82044f benchmarks/deepseek_v41/tests/test_index_packed.py
# (blob aaf0a25c759ec59d3cecb58d0390d8d30a2af47c).
# TensorFold changes: imports; the VLLM_V41K_LIB native-library default is dropped (that CUDA decode-scores path is
# not vendored, so the Triton kernel always runs); timing is dropped. Upstream prints the top-512 overlap of the
# packed path against the FP16 gather + mm path and states no pass threshold, so this port asserts only the
# output contract (shape, ascending valid indices below each row's live length, -1 padding) and prints the
# overlap; an agreement threshold remains unspecified.
"""Packed fused indexer vs the gather + mm path: top-512 agreement."""

from types import SimpleNamespace

import pytest
import torch

import tensorfold.families.deepseek_v4.cuda.kernels.attention_ops as ops
import tensorfold.families.deepseek_v4.cuda.kernels.mu_packed as pk
from tensorfold.families.deepseek_v4.cuda.kernels.kv_pack import pack_rows
from tensorfold.families.deepseek_v4.cuda.kernels.quant_rope import attention_qdq

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("counts,width,split", [
    ((1,), 32768, False), ((3, 2, 1), 8192, False), ((17,), 8192, False),
    ((17, 9), 8192, False), ((3, 17, 1, 9, 2), 8192, False), ((257,), 8192, True),
])
def test_packed_selector_writes_every_row(counts, width, split):
    ratio, block = 2, 64
    starts = [1250, 25, -1, 1400, 311]
    if width == 32768:
        starts[0] = 16550
    positions, decode, prefill, request = [], [], [], []
    for r, (start, count) in enumerate(zip(starts[:len(counts)], counts, strict=True)):
        first = len(positions)
        positions.extend(range(start, start + count))
        request.extend([r] * count)
        if count > 8:
            prefill.append((r, first, len(positions), start + count - 1))
        else:
            decode.extend(range(first, len(positions)))
    device = "cuda"
    valid = torch.ones(len(positions), dtype=torch.bool, device=device)
    if len(positions) > 1:
        valid[1::9] = False
    step = SimpleNamespace(prefill=prefill, valid=valid, token_req=torch.tensor(request, dtype=torch.int32, device=device),
                           decode_index=torch.tensor(decode, dtype=torch.long, device=device) if prefill else None)
    layout = pk.PackedLayout({2: ratio}, block)
    pages = max(positions) // block + 1
    cache = torch.zeros((pages, layout.page_bytes), dtype=torch.uint8, device=device)
    table = torch.arange(pages, dtype=torch.int32, device=device).repeat(len(counts), 1)
    query = torch.zeros((len(positions), 4, 128), dtype=torch.float16, device=device)
    weights = torch.ones(query.shape[:2], dtype=query.dtype, device=device)
    pos = torch.tensor(positions, device=device)

    # All live scores tie. Expect the lowest visible indexes in ascending order and every unused slot -1.
    lanes = torch.arange(512, dtype=torch.int32, device=device)
    visible = ((pos + 1) // ratio).clamp(max=width)
    expected = torch.where(valid[:, None] & (lanes < visible[:, None]), lanes, -1)
    row_split = None
    if split:
        rank, world, group = 7, 8, 32
        unit = world * group
        padded = ((len(positions) + unit - 1) // unit) * unit
        all_picks = expected.new_full((padded, 512), -1)
        all_picks[:len(positions)].copy_(expected)
        packets = all_picks.reshape(-1, world, group, 512).transpose(0, 1).reshape(world, -1, 512)

        def all_gather(send, recv):
            if send.dtype == torch.int32:
                assert torch.equal(send, packets[rank])
                recv.copy_(packets)
            else:
                # The fixture gives every rank identical queries and weights.
                recv.copy_(send.expand_as(recv))

        row_split = (rank, world, all_gather)
    got = pk.select_positions(query, weights, pos, step, cache, table, layout=layout, source=2, ratio=ratio,
                              width=width, all_reduce=lambda scores: scores, score_dtype=torch.float32,
                              row_split=row_split)
    assert got.dtype == torch.int32 and got.is_contiguous()
    assert torch.equal(got, expected)


def test_packed_indexer_contract_and_overlap():
    torch.manual_seed(0)
    H = 8
    ident = lambda x: x
    for T, start, ratio, rows in (
        (6, 9000, 2, 8192),
        (6, 15000, 1, 16384),
        (512, 3000, 2, 8192),
        (2048, 12000, 1, 16384),
        (6, 400000, 1, 524288),
    ):
        raw = (torch.randn(rows, 128, device="cuda") * 0.5).half()
        ref_keys = attention_qdq(raw, fp4=True, group=32)
        packed = pack_rows(raw, False)
        q = attention_qdq(
            (torch.randn(T, H, 128, device="cuda") * 0.5).half().reshape(T * H, 128).contiguous(),
            fp4=True,
            group=32,
        ).view(T, H, 128)
        w = (torch.randn(T, H, device="cuda") * 0.2).half()
        pos = torch.arange(start, start + T, device="cuda")
        valid = torch.ones(T, dtype=torch.bool, device="cuda")
        old = ops.select_compressed_positions(q, w, ref_keys, pos, valid, ratio, ident) if rows <= 16384 else None
        new = ops.select_packed_positions(q, w, packed, pos, valid, ratio, ident)
        assert new.shape == (T, 512) and new.dtype == torch.int32
        n = torch.clamp((pos + 1) // ratio, max=rows)
        for r in range(T):
            live = new[r][new[r] >= 0]
            assert int(live.numel()) == min(512, int(n[r]))
            assert bool((live < n[r]).all()) and bool((live[1:] > live[:-1]).all())
        if old is not None:
            agree = []
            for r in range(T):
                a, b = set(old[r].tolist()) - {-1}, set(new[r].tolist()) - {-1}
                agree.append(len(a & b) / max(1, len(a)))
            exact = sum(1 for x in agree if x == 1.0)
            print(
                f"T={T} start={start} ratio={ratio}: top-512 overlap min {min(agree):.4f} "
                f"mean {sum(agree) / T:.5f} exact rows {exact}/{T}"
            )
