"""CPU checks of the DeepSeek-V4.1 owner-sharded KV pieces: page placement/bookkeeping, the exact distributed top-k
merge (against single-rank index_topk semantics, ties and -1 padding included), the patch-170 source/Reindex owner
pieces, the layer plan, and the prefix snapshot store."""

from __future__ import annotations

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda import indexer_dist as dist
from tensorfold.families.deepseek_v4.cuda import kv_owner

W = kv_owner.WORLD


def _index_topk_semantics(scores, lengths, k):
    """Independent restatement of 1Cat index_topk (threshold + lowest-index ties, ascending), loop by loop."""
    out = torch.full((scores.shape[0], k), -1, dtype=torch.int32)
    keys = dist.orderable(scores)
    for t in range(scores.shape[0]):
        n = int(lengths[t])
        if n <= k:
            out[t, :n] = torch.arange(n, dtype=torch.int32)
            continue
        u = keys[t, :n].tolist()
        threshold = sorted(u, reverse=True)[k - 1]
        want = k - sum(1 for x in u if x > threshold)
        taken = []
        for i, x in enumerate(u):
            if x > threshold or (x == threshold and want > 0):
                if x == threshold:
                    want -= 1
                taken.append(i)
        out[t] = torch.tensor(taken, dtype=torch.int32)
    return out


def _scores(tokens, width, generator, levels=None):
    values = torch.randn(tokens, width, generator=generator) * 4
    if levels:                                      # heavy ties
        values = torch.round(values * levels) / levels
    s = values.half()
    s[0, :7] = -0.0                                 # -0 / +0 order
    s[0, 7:14] = 0.0
    return s


@pytest.mark.parametrize("levels", [None, 2])
def test_reference_matches_index_topk_semantics(levels):
    g = torch.Generator().manual_seed(1)
    s = _scores(6, 300, g, levels)
    lengths = torch.tensor([300, 0, 64, 65, 299, 1])
    assert torch.equal(dist.topk_reference(s, lengths, 64), _index_topk_semantics(s, lengths, 64))


def test_local_rows_and_compact_columns():
    for ratio in (1, 2):
        rpp = kv_owner.BLOCK // ratio
        for visible in (0, 1, rpp - 1, rpp, rpp + 1, 7 * rpp + 3, 8 * rpp, 21 * rpp + 5):
            owner = [kv_owner.row_owner(torch.tensor([r]), rpp).item() for r in range(visible)]
            for rank in range(W):
                n = int(kv_owner.local_rows(torch.tensor([visible]), rank, rpp)[0])
                mine = [r for r in range(visible) if owner[r] == rank]
                assert n == len(mine)
                cols = kv_owner.compact_to_global(torch.arange(n), rank, rpp)
                assert cols.tolist() == mine              # ascending, the merge's precondition


def _distributed(scores, visible, ratio, k):
    """Every rank's compact scores -> local top-k -> exact merge."""
    rpp = kv_owner.BLOCK // ratio
    tokens, width = scores.shape
    owner = kv_owner.row_owner(torch.arange(width), rpp)
    parts_s, parts_r = [], []
    for rank in range(W):
        cols = torch.nonzero(owner == rank).flatten()
        local = scores[:, cols] if len(cols) else scores[:, :0]
        lengths = kv_owner.local_rows(visible, rank, rpp)
        picked = dist.topk_reference(local, lengths, k)
        rows = kv_owner.compact_to_global(picked, rank, rpp).to(torch.int32)
        s, r = dist.candidates(local if local.shape[1] else torch.zeros(tokens, 1, dtype=torch.float16), picked, rows)
        parts_s.append(s)
        parts_r.append(r)
    return dist.merge(torch.stack(parts_s), torch.stack(parts_r), k)


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("levels", [None, 1, 8])
def test_distributed_topk_equals_single_rank(ratio, levels):
    g = torch.Generator().manual_seed(7 + ratio)
    k = 512
    width = 64 * 40 // ratio
    s = _scores(9, width, g, levels)
    visible = torch.tensor([width, 0, 1, 511, 512, 513, 1000 // ratio, width - 3, 64 // ratio * 9 + 1])
    single = dist.topk_reference(s, visible, k)
    assert torch.equal(_distributed(s, visible, ratio, k), single)
    assert torch.equal(single, _index_topk_semantics(s, visible, k))


def test_all_equal_scores_take_lowest_rows():
    s = torch.zeros(2, 4096, dtype=torch.float16)
    visible = torch.tensor([4096, 2048])
    got = _distributed(s, visible, 1, 512)
    assert torch.equal(got, torch.arange(512, dtype=torch.int32).expand(2, -1))


def _decode_candidates_reference(scores, n, blocks, block):
    """mu_reindex.decode_candidates with index_topk semantics (torch restatement)."""
    tokens = scores.shape[0]
    b = scores.view(tokens, -1, block).amax(-1)
    last = torch.div(n - 1, block, rounding_mode="floor").clamp_min(0)
    b.scatter_(1, last[:, None], torch.full((tokens, 1), float("inf"), dtype=b.dtype))
    reachable = torch.where(n > 0, torch.div(n + block - 1, block, rounding_mode="floor"), 0)
    return dist.topk_reference(b, reachable, blocks)


def test_candidate_blocks_and_reindex_distributed():
    g = torch.Generator().manual_seed(3)
    block, blocks, ratio = 8, 64, 1                 # 64 blocks of 8 (production 2048 x 8): exercises the cap
    rpp = kv_owner.BLOCK // ratio
    width = rpp * 24
    s = _scores(5, width, g, 2)
    visible = torch.tensor([width, 1, 9, 600, width - 5])
    want = _decode_candidates_reference(s.clone(), visible, blocks, block)
    owner = kv_owner.row_owner(torch.arange(width), rpp)
    bs, ids = [], []
    for rank in range(W):
        cols = torch.nonzero(owner == rank).flatten()
        local = kv_owner.local_rows(visible, rank, rpp)
        b, gid, live = dist.local_block_scores(s[:, cols].clone(), local, visible, rank=rank, rows_per_page=rpp,
                                               block=block)
        picked = dist.topk_reference(b, live, blocks)
        v, r = dist.candidates(b, picked, gid.gather(1, picked.long().clamp_min(0)).to(torch.int32))
        bs.append(v)
        ids.append(r)
    cand = dist.merge_blocks(torch.stack(bs), torch.stack(ids), blocks)
    assert torch.equal(cand, want)

    # Reindex over the merged candidates: replicated compact-slot top-k vs owners + merge
    s2 = _scores(5, width, g, 4)
    count = (cand >= 0).sum(1)
    newest = torch.div(visible - 1, block, rounding_mode="floor")
    lengths = torch.where(count > 0, (count - 1) * block + (visible - newest * block), 0)
    slot = torch.arange(blocks * block)
    blk = cand.long().gather(1, (slot // block)[None].expand(5, -1)).clamp_min(0)
    compact = s2.gather(1, (blk * block + slot % block).clamp(max=width - 1))
    single = dist.slots_to_rows(dist.topk_reference(compact, lengths, 512), cand, block)
    ps, pr = [], []
    for rank in range(W):
        owned, live = dist.local_candidates(cand, visible, rank=rank, rows_per_page=rpp, block=block)
        oblk = owned.long().gather(1, (slot // block)[None].expand(5, -1)).clamp_min(0)
        local = s2.gather(1, (oblk * block + slot % block).clamp(max=width - 1))
        picked = dist.topk_reference(local, live, 512)
        v, r = dist.candidates(local, picked, dist.slots_to_rows(picked, owned, block))
        ps.append(v)
        pr.append(r)
    assert torch.equal(dist.merge(torch.stack(ps), torch.stack(pr), 512), single)


def test_plan_roles():
    ratios = [0, 0] + [2] * 18 + [1] * 20
    roles = dist.plan(ratios, (2, 8, 14, 20, 24, 28, 32, 36), (2, 8, 14, 20), 20)
    by = {layer: (role, src, sel) for layer, role, src, sel in roles}
    assert by[0] == ("window", -1, -1) and by[2] == ("full", 2, 2) and by[7] == ("reuse", 2, 2)
    assert by[20] == ("source", 20, 20) and by[23] == ("reuse", 20, 20) and by[24] == ("reindex", 20, 24)
    assert by[39] == ("reuse", 20, 36)
    gathers = sum(1 for _l, role, _s, _x in roles if role in ("full", "source", "reindex"))
    assert gathers == 8
    with pytest.raises(ValueError):
        dist.plan([0, 2, 2], (1,), (1, 2), -1)       # layer 2 would reuse layer 1's selection on another source


def test_owner_pages_and_ledger():
    pages = [kv_owner.OwnerPages(r, 8, 4, 40, "cpu") for r in range(W)]
    ledger = kv_owner.Ledger(8)

    def attach(slot, tokens):
        ledger.attach(slot, tokens)
        for p in pages:
            p.attach(slot, tokens)

    for slot, tokens in ((0, 64 * 9 + 1), (1, 64), (2, 64 * 40)):
        attach(slot, tokens)
    for p in pages:                                   # rank 0 holds the most pages of every slot
        assert len(p.free) >= len(pages[0].free)
    assert ledger.used == 8 - len(pages[0].free) == 8
    assert not ledger.fits(3, 64)
    with pytest.raises(MemoryError):
        pages[0].attach(3, 64)
    assert 3 not in pages[0].logical and not pages[0].physical.get(3)   # all-or-nothing
    blk = pages[3].block[0]
    assert all(bool(blk[j] >= 0) == (j % W == 3 and j < 10) for j in range(40))
    assert pages[3].compact[0, 0] == blk[3] and pages[3].compact[0, 1] == -1
    for p in pages:
        p.detach(2)
    ledger.detach(2)
    assert ledger.used == 8 - len(pages[0].free) == 3
    attach(1, 64 * 9)                                 # grow keeps the held page
    assert pages[0].block[1, 0] >= 0 and pages[0].block[1, 8] >= 0
    assert ledger.used == 8 - len(pages[0].free) == 4
    attach(3, 64 * 9)
    plan = pages[1].copy_plan(0, 3, 64 * 9)
    assert plan == [(int(pages[1].block[0, 1]), int(pages[1].block[3, 1]))]


def test_gather_owned_rows_sum_is_exact():
    rpp, row_bytes, offset, page_bytes = 32, 288, 100, 100 + 32 * 288 + 50
    caches, tables = [], []
    for rank in range(W):
        cache = torch.zeros(12, page_bytes, dtype=torch.uint8)
        p = kv_owner.OwnerPages(rank, 12, 2, 40, "cpu")
        p.attach(0, 64 * 30)
        for j in range(30):                          # bytes = f(global row, byte): the owner's copy only
            if j % W == rank:
                page = int(p.block[0, j])
                rows = torch.arange(j * rpp, (j + 1) * rpp)[:, None] * 7 + torch.arange(row_bytes)
                cache[page, offset:offset + rpp * row_bytes] = (rows % 251 + 1).to(torch.uint8).reshape(-1)
        caches.append(cache)
        tables.append(p.block)
    topk = torch.tensor([[0, 5, 33, 900, 959, -1], [1, 2, 3, -1, -1, -1]], dtype=torch.int32)
    slots = torch.tensor([0, -1])
    total = torch.zeros(2, 6, row_bytes, dtype=torch.int64)
    for rank in range(W):
        out = torch.empty(2, 6, row_bytes, dtype=torch.uint8)
        kv_owner.gather_owned_rows(out, caches[rank], topk, slots, tables[rank], rank=rank, rows_per_page=rpp,
                                   offset=offset, row_bytes=row_bytes)
        total += out.to(torch.int64)
    assert total.max() <= 255                         # one contributor per byte: the uint8 sum is exact
    for i, r in enumerate(topk[0].tolist()):
        want = (torch.arange(row_bytes) + r * 7) % 251 + 1 if r >= 0 else torch.zeros(row_bytes, dtype=torch.int64)
        assert torch.equal(total[0, i], want)
    assert not total[1].any()                         # padding token


def test_prefix_snapshots_roundtrip():
    from types import SimpleNamespace

    from tensorfold.families.deepseek_v4.cuda import prefix

    slots = 3
    rings = [torch.randn(slots + 1, 128, 512).half() for _ in range(4)]
    c2 = [SimpleNamespace(partial=torch.randn(slots + 1, 2, 512), committed=torch.arange(slots + 1)) for _ in range(2)]
    history = torch.randint(0, 99, (slots + 1, 4))
    store = prefix.SlotSnapshots(rings, c2, history)
    assert store.bytes() == 4 * 128 * 512 * 2 + 2 * (4096 + 8) + 32
    want = ([r[1].clone() for r in rings], [(s.partial[1].clone(), s.committed[1].clone()) for s in c2],
            history[1].clone())
    store.snap(1, 777, sid=5)
    for r in rings:
        r[1].zero_()
    history[1].zero_()
    assert store.restore(2, 5) == 777                 # a fork into another slot
    assert all(torch.equal(r[2], w) for r, w in zip(rings, want[0]))
    assert all(torch.equal(s.partial[2], p) and torch.equal(s.committed[2], c) for s, (p, c) in zip(c2, want[1]))
    assert torch.equal(history[2], want[2])
    store.drop(5)
    with pytest.raises(KeyError):
        store.restore(2, 5)
    assert prefix.slot_bytes(64 * 17, 56960, sharded=True) == 3 * 56960
    assert prefix.slot_bytes(64 * 17, 56960, sharded=False) == 17 * 56960
