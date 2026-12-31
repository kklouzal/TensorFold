# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prompt index scan before ``cuda/sm70/ds41_index_scan.cu``: torch.mm into FP16 [rows, 32 heads, keys] tiles, a
Triton head combine and a top-k over whole score rows (``attention_ops`` until 2026-12-22; ``_pf_term`` /
``_pf_combine`` are the friend's overlay patch 180, moved here verbatim).

``full_scores`` is the oracle of the SM70 tests, ``former_select`` the baseline of ``ds41_index_scan_bench``. The CPU
interpreter has no SM70 kernels: ``install`` puts ``plain_scores`` (torch arithmetic, no Triton) in their place."""

import torch

from providerone.families.deepseek_v4.cuda.kernels import mu_reindex
from providerone.families.deepseek_v4.cuda.kernels.index_topk import candidate_topk, index_topk
from providerone.families.deepseek_v4.cuda.kernels.triton_utils import jit, tl, triton

TILE_BYTES = 64 << 20        # FP16 [rows, 32 heads, keys] tile of the former scan
POOL_RANK_MIN = 49_152       # visible keys from which the publishing layer ranked inside its pool


@jit
def _pf_term(base, wb, HEAD: tl.constexpr, L, c, m):
    x = tl.load(base + HEAD * L + c, mask=m, other=0.0)
    x = tl.where(x > 0, x, 0.0).to(tl.float16)                                   # relu_
    w = tl.load(wb + HEAD)
    return (x.to(tl.float32) * w.to(tl.float32)).to(tl.float16).to(tl.float32)  # mul_ (FP16 product)


@jit
def _pf_combine(scores, weights, out, L, OUT_STRIDE, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    """out[r, c] = rank-ordered FP32 sum over g of fp16(sum_h fp16(relu(s[r, g, h, c]) * w[r, g, h])), 4 heads
    per group (one TP8 rank's heads), rounded once to FP16."""
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < L
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for g in tl.static_range(GROUPS):
        base = scores + ((r * GROUPS + g) * 4) * L
        wb = weights + (r * GROUPS + g) * 4
        y0 = _pf_term(base, wb, 0, L, c, m)
        y1 = _pf_term(base, wb, 1, L, c, m)
        y2 = _pf_term(base, wb, 2, L, c, m)
        y3 = _pf_term(base, wb, 3, L, c, m)
        # Tensor.sum(1) over one rank's 4 heads: an FP32 accumulator from +0 (-0 maps to +0), head order
        p = (((tl.where(y0 == 0, 0.0, y0) + y1) + y2) + y3).to(tl.float16).to(tl.float32)
        # the cross-rank FP32 sum of the FP16 partials in rank order (Collectives' rank-ordered paths)
        if g == 0:
            total = p
        else:
            total = total + p
    tl.store(out + r * OUT_STRIDE + c, total.to(tl.float16), mask=m)


def _tile_scores(q, weights, keys, width):
    """FP16 [n, width] of ``q`` [n, heads, 128], per-head scores in tiles of at most TILE_BYTES."""
    n, heads = q.shape[:2]
    combined = torch.empty(n, width, dtype=torch.float16, device=q.device)
    key_tile = TILE_BYTES // (n * heads * 2)
    for start in range(0, width, key_tile):
        stop = min(start + key_tile, width)
        scores = torch.mm(q.reshape(-1, 128), keys[start:stop].T).view(n, heads, stop - start)
        _pf_combine[(n, triton.cdiv(stop - start, 1024))](
            scores, weights, combined[:, start:stop], stop - start, width, GROUPS=heads // 4, BLOCK=1024, num_warps=4)
        del scores
    return combined


def full_scores(q, weights, keys, width=None):
    """FP16 [rows, width]: every key's score, visible or not."""
    width = keys.shape[0] if width is None else width
    return torch.cat([_tile_scores(q[r:r + 32].contiguous(), weights[r:r + 32].contiguous(), keys, width)
                      for r in range(0, q.shape[0], 32)])


def former_select(picked, q, weights, keys, positions, valid, lengths, ratio, hierarchy=None):
    """One rank's part of the former ``select_rows_split`` between its collectives. ``lengths``: each row's visible
    keys (host); ``hierarchy``: (the rank's candidate rows, block, True) for the publishing layer."""
    rows, heads, k = q.shape[0], q.shape[1], picked.shape[1]
    within_pool = hierarchy is not None and max(lengths) >= POOL_RANK_MIN
    first = 0
    while first < rows:
        last = min(first + 1024, rows)
        width = min(keys.shape[0], max(k, max(lengths[first:last])))
        span = max(32, TILE_BYTES // (heads * width * 2) // 32 * 32)
        if span < last - first:
            last = first + span
            width = min(keys.shape[0], max(k, max(lengths[first:last])))
        tile = slice(first, last)
        scores = _tile_scores(q[tile], weights[tile], keys, width)
        operands = positions[tile], valid[tile], ratio
        if hierarchy is None:
            index_topk(picked[tile], scores, *operands, k)
        elif not within_pool:
            mu_reindex.select_ranked(picked[tile], scores, *operands, index_topk, candidates=hierarchy[0][tile],
                                     block=hierarchy[1], publish=True)
        else:
            _publish_and_rank_inside(picked[tile], scores, *operands, hierarchy[0][tile], hierarchy[1])
        first = last


def _publish_and_rank_inside(out, scores, positions, valid, ratio, candidates, block):
    rows, width = scores.shape
    lengths = torch.where(valid, ((positions + 1) // ratio).clamp(min=0, max=width), 0)
    count, capacity = triton.cdiv(width, block), candidates.shape[1] * block
    maxima = scores.new_empty((rows, count))
    mu_reindex._reachable_block_scores[(rows, triton.cdiv(count, 128))](
        scores, lengths, maxima, width, width, 0, count, block, 128, 1, 1)
    index_topk(candidates, maxima, (lengths + block - 1) // block - 1, valid, 1, candidates.shape[1])
    compact = scores.new_empty((rows, capacity))
    mu_reindex._compact_live_scores[(rows, triton.cdiv(capacity, 256))](
        scores, lengths, candidates, compact, width, width, 0, candidates.stride(0), capacity, block, 256, 1, 1)
    candidate_topk(out, compact, positions, valid, ratio, width, candidates, block)


# ------------------------------------------------------------------------------------------- torch stand-ins (CPU)
def plain_scores(q, weights, keys):
    """The kernels' arithmetic in torch: FP16 [rows, keys] for any number of 4-head groups."""
    dots = torch.einsum("rhd,nd->rhn", q.float(), keys.float()).half().float()
    y = (torch.where(dots > 0, dots, 0.0) * weights.float()[:, :, None]).half().float()
    total = None
    for g in range(0, q.shape[1], 4):
        part = torch.where(y[:, g] == 0, 0.0, y[:, g])
        for h in range(g + 1, g + 4):
            part = part + y[:, h]
        part = part.half().float()
        total = part if total is None else total + part
    return total.half()


def orderable(x):
    """The top-k's order of FP16 values as integers (``index_topk._orderable``)."""
    bits = x.view(torch.int16).int() & 0xFFFF
    return torch.where(bits >= 0x8000, 0xFFFF - bits, bits | 0x8000)


def block_maxima(scores, lengths, block=8):
    """FP16 [rows, ceil(keys / block)] of ``scores`` over each row's first ``lengths[r]`` keys, NaN poison elsewhere."""
    rows, n = scores.shape
    count = -(-n // block)
    padded = torch.cat((scores, scores.new_zeros(rows, count * block - n)), 1).view(rows, count, block)
    at = torch.arange(count * block, device=scores.device).view(count, block)
    live = at[None] < lengths[:, None, None]
    best = torch.where(live, orderable(padded.contiguous()), -1).argmax(-1, keepdim=True)
    return torch.where(live[..., 0], padded.gather(2, best)[..., 0], torch.nan)


def _scan_scores(q, weights, keys, lengths, width):
    live = torch.arange(width, device=q.device)[None] < lengths[:, None]
    return torch.where(live, plain_scores(q, weights, keys[:width]), torch.nan)


def _scan_blocks(q, weights, keys, lengths, width):
    return block_maxima(plain_scores(q, weights, keys[:width]), lengths)


def _pool_scores(q, weights, keys, candidates, block, positions, ratio):
    slot = torch.arange(candidates.shape[1] * block, device=q.device)
    owner = candidates.long()[:, slot // block]
    at = owner * block + slot % block
    live = (owner >= 0) & (at < ((positions + 1) // ratio)[:, None])
    return torch.where(live, plain_scores(q, weights, keys).gather(1, at.clamp(0, keys.shape[0] - 1)), torch.nan)


def install():
    """Put the torch stand-ins in the SM70 extensions' place (the CPU interpreter); what the kernels leave
    uninitialized is NaN."""
    from providerone.cuda.sm70 import ds41_index_scan, ds41_pool_scores

    ds41_index_scan.scores, ds41_index_scan.block_maxima = _scan_scores, _scan_blocks
    ds41_pool_scores.scores = _pool_scores
