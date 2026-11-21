"""Distributed DeepSeek-V4.1 sparse indexer over owner-sharded KV (``kv_owner``): exact top-k merge, the candidate-block
(patch 170 source) and Reindex owner pieces, and the per-forward Full / source / Reindex / Reuse plan.

Selection rule being distributed (1Cat ``index_topk`` / patch 171 ``index_topk_parallel``, the replicated M1 path):
for a token with n visible rows and FP16 scores s[0..n), map each score to the 16-bit key
``u = orderable(s)`` (sign-magnitude FP16 bits -> unsigned order: -0 < +0, NaN above +inf as the kernel does), find
the threshold ``t`` (the K-th largest key), take every row with ``u > t`` and the ``want`` lowest-index rows with
``u == t``; write them ascending, -1 padded (n <= K: rows 0..n-1). Equivalently: the selected set is the first K rows
under the total order (u descending, row ascending), output ascending.

Merge theorem (exactness): partition the rows among ranks; let each rank take its local top-K under the same total
order, then take the top-K of the union. Any row x in the global top-K is in its rank's local top-K: every row ranked
before x on its rank is ranked before x globally, and fewer than K rows precede x globally. Hence global top-K is a
subset of the union, and top-K of the union is exactly the global top-K (the order is total: rows are distinct, so
there are no residual ties). The local kernel must rank ties by GLOBAL row ascending; ``kv_owner``'s compact columns
ascend with global rows, so ``index_topk`` over compact columns (its tie rule: lowest column) does. -1 local padding
(a rank with fewer than K owned rows, or an invalid token) carries no row and is dropped; n <= K yields every row.
The same argument covers the 170 source's block top-2048 (blocks of 8 rows never cross a 64-token page, so a block's
max is owner-local; the newest block's +inf pin is set by its owner) and Reindex's candidate slots (compact slot order
ascends with rows, and the replicated top-k ranks ties by lowest slot).

Scope of the exactness claim: the merge reproduces a single-rank selection over the SAME FP16 scores bit for bit. The
owner's scores (one launch over all 32 index heads: per-head FP16 rounding as patch 87, a 32-row FP32 tl.sum, one
FP16 store) are not provably bit-identical to M1's (per-rank FP32 4-head sum, NCCL ring FP32 all-reduce in a
chunk-dependent association, one FP16 rounding): both are FP32-accumulated with a single FP16 rounding; they can
differ only where an FP32 last-ulp difference crosses an FP16 rounding boundary.

Torch only (CPU tests; the same ops run on CUDA tensors, graph-safe: fixed shapes, no host reads).
"""

from __future__ import annotations

import torch

from . import kv_owner

TOP_K = 512
_ROW_BITS = 32
_ROW_MAX = (1 << 31) - 1


def orderable(scores: torch.Tensor) -> torch.Tensor:
    """``index_topk._orderable``: FP16 bits -> int64 keys in [0, 65535] ordered like the values (-0 < +0)."""
    if scores.dtype != torch.float16:
        raise ValueError("indexer scores must be FP16")
    bits = scores.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    return torch.where(bits >= 0x8000, 0xFFFF - bits, bits | 0x8000)


def topk_reference(scores: torch.Tensor, lengths: torch.Tensor, k: int = TOP_K) -> torch.Tensor:
    """Single-rank ``index_topk`` semantics: [T, k] int32 ascending rows of the top-k of scores[t, :lengths[t]] under
    (orderable desc, row asc), -1 padded. lengths int64 [T] (0 for invalid tokens)."""
    tokens, width = scores.shape
    rows = torch.arange(width, device=scores.device)[None].expand(tokens, width)
    live = rows < lengths.to(torch.int64)[:, None]
    key = torch.where(live, (orderable(scores) << _ROW_BITS) | (_ROW_MAX - rows), torch.full_like(rows, -1))
    return _finish(key, k)


def _finish(key: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k of composite keys (score << 32 | (ROW_MAX - row); -1 = empty) -> ascending rows, -1 padded."""
    if key.shape[1] < k:
        key = torch.nn.functional.pad(key, (0, k - key.shape[1]), value=-1)
    top = key.topk(k, dim=1).values
    row = torch.where(top >= 0, _ROW_MAX - (top & 0xFFFFFFFF), torch.full_like(top, _ROW_MAX + 1))
    row = row.sort(dim=1).values
    return torch.where(row <= _ROW_MAX, row, torch.full_like(row, -1)).to(torch.int32)


def candidates(scores: torch.Tensor, picked: torch.Tensor, rows: torch.Tensor):
    """A rank's merge contribution: (FP16 scores [T, K], global rows [T, K] int32, -1 padded) of its local top-k.

    scores [T, W] local (compact) FP16 scores; picked [T, K] local columns from ``index_topk`` (ascending, -1
    padded); rows: the picked columns' global rows (``kv_owner.compact_to_global``, or candidate slots ->
    positions for Reindex)."""
    safe = picked.to(torch.int64).clamp_min(0)
    value = scores.gather(1, safe)
    return torch.where(picked >= 0, value, torch.zeros_like(value)), torch.where(picked >= 0, rows, -1).to(torch.int32)


def merge(scores: torch.Tensor, rows: torch.Tensor, k: int = TOP_K) -> torch.Tensor:
    """Exact merge of every rank's local top-k: scores [ranks, T, K] FP16, rows [ranks, T, K] int32 global rows (-1
    empty; rows distinct per token across ranks) -> [T, k] int32 ascending, -1 padded (the module's theorem)."""
    if scores.shape != rows.shape or scores.ndim != 3:
        raise ValueError("merge takes [ranks, T, K] scores and rows")
    r = rows.to(torch.int64)
    key = torch.where(r >= 0, (orderable(scores) << _ROW_BITS) | (_ROW_MAX - r), torch.full_like(r, -1))
    return _finish(key.permute(1, 0, 2).reshape(scores.shape[1], -1), k)


# --------------------------------------------------------------------- patch 170 source: candidate blocks per owner
def local_block_scores(scores: torch.Tensor, local: torch.Tensor, visible: torch.Tensor, *, rank: int,
                       rows_per_page: int, block: int, world: int = kv_owner.WORLD):
    """The 170 source's block scores over a rank's compact columns: (bscores [T, W / block] FP16, global block ids
    [T, W / block] int64, live block count [T]).

    Block score = max of the block's FP16 scores (exact); the block holding the newest visible row (visible - 1) is
    pinned to +inf by its owner, as ``mu_reindex.decode_candidates``; blocks past the token's owned rows are not
    live. scores [T, W] (W a multiple of ``block``; columns >= local rows are never read except inside the pinned
    block, whose value is replaced); local = ``kv_owner.local_rows``; visible = all visible rows of the token."""
    if rows_per_page % block or scores.shape[1] % block:
        raise ValueError("candidate blocks must tile the pages and the score row")
    tokens, width = scores.shape
    b = scores.view(tokens, width // block, block).amax(-1)
    column = torch.arange(width // block, device=scores.device) * block
    ids = torch.div(kv_owner.compact_to_global(column, rank, rows_per_page, world), block, rounding_mode="floor")
    ids = ids[None].expand(tokens, -1)
    newest = torch.div(visible.to(torch.int64) - 1, block, rounding_mode="floor")
    live = torch.div(local.to(torch.int64) + block - 1, block, rounding_mode="floor")
    pin = (ids == newest[:, None]) & (visible[:, None] > 0) & (torch.arange(width // block, device=scores.device)[None]
                                                               < live[:, None])
    b = torch.where(pin, torch.full_like(b, float("inf")), b)
    return b, ids, live


def merge_blocks(bscores: torch.Tensor, ids: torch.Tensor, blocks: int) -> torch.Tensor:
    """Exact merge of the ranks' local block top-``blocks``: [ranks, T, K] FP16 block scores and int64/int32 global
    block ids (-1 empty) -> [T, blocks] int32 ascending block ids, -1 padded (``decode_candidates``' output)."""
    return merge(bscores, ids.to(torch.int32), blocks)


# --------------------------------------------------------------------------------- patch 170 Reindex per owner
def local_candidates(cand: torch.Tensor, visible: torch.Tensor, *, rank: int, rows_per_page: int, block: int,
                     world: int = kv_owner.WORLD):
    """A rank's share of a Reindex layer's candidate blocks: (owned blocks [T, B] int32 ascending, -1 padded; live
    compact slots [T]).

    cand [T, B] int32 ascending candidate blocks (-1 padded, the merged source result; the newest block pinned in,
    so it is the last live one); the owner scores its blocks' slots (``mu_reindex._rx_scores`` with this table) and
    takes ``index_topk`` over the live prefix; ``mu_reindex.compact_to_positions`` with this table maps slots back to
    positions for the merge."""
    c = cand.to(torch.int64)
    blocks_per_page = rows_per_page // block
    mine = (c >= 0) & (torch.div(c.clamp_min(0), blocks_per_page, rounding_mode="floor") % world == rank)
    # stable compaction: owned blocks keep their ascending order
    order = torch.where(mine, torch.arange(c.shape[1], device=c.device)[None], c.shape[1]).sort(dim=1).values
    take = order < c.shape[1]
    owned = torch.where(take, c.gather(1, order.clamp(max=c.shape[1] - 1)), torch.full_like(c, -1))
    count = take.sum(1)
    v = visible.to(torch.int64)
    newest = torch.div(v - 1, block, rounding_mode="floor")
    tail = v - newest * block                       # rows of the newest block: 1..block
    has_newest = (owned == newest[:, None]).any(1) & (v > 0)
    live = torch.where(has_newest, (count - 1) * block + tail, count * block)
    return owned.to(torch.int32), torch.where(count > 0, live, torch.zeros_like(live))


def slots_to_rows(picked: torch.Tensor, owned: torch.Tensor, block: int) -> torch.Tensor:
    """Compact candidate slots (ascending, -1 padded) -> global rows (``mu_reindex.compact_to_positions``)."""
    j = picked.to(torch.int64)
    safe = j.clamp_min(0)
    blk = owned.to(torch.int64).gather(1, torch.div(safe, block, rounding_mode="floor"))
    row = blk * block + safe % block
    return torch.where(j >= 0, row, torch.full_like(row, -1)).to(torch.int32)


# ----------------------------------------------------------------------------------- the per-forward layer plan
def plan(compress_ratios, index_sources, kv_sources, candidate_source: int):
    """Patch 170's per-layer roles for one forward: [(layer, role, kv source, selection layer)], role in 'window'
    (ratio 0: no compressed keys), 'full', 'source', 'reindex', 'reuse'. The selection layer is the index layer whose
    top-k the layer attends with (itself for index layers); 'reindex' layers consume the candidate source's blocks
    of the same forward. A reuse layer must read the same kv source as its selection layer: the owner-sharded path
    gathers the selected rows once per index layer and every following layer up to the next index layer reuses
    them. Raises for a geometry violating that (the gather would be wrong) or a reindex layer before its source."""
    out, select, select_source, seen_source = [], None, None, False
    for layer, ratio in enumerate(compress_ratios):
        if not ratio:
            out.append((layer, "window", -1, -1))
            continue
        source = max((s for s in kv_sources if s <= layer), default=-1)
        if source < 0:
            raise ValueError(f"layer {layer}: compressed keys without a kv source")
        if layer in index_sources:
            if candidate_source >= 0 and layer == candidate_source:
                role, seen_source = "source", True
            elif 0 <= candidate_source < layer:
                if not seen_source:
                    raise ValueError(f"layer {layer}: reindex before candidate source {candidate_source}")
                role = "reindex"
            else:
                role = "full"
            select, select_source = layer, source
            out.append((layer, role, source, layer))
        else:
            if select is None or select_source != source:
                raise ValueError(f"layer {layer}: reuses selection of layer {select} on a different kv source")
            out.append((layer, "reuse", source, select))
    return out
