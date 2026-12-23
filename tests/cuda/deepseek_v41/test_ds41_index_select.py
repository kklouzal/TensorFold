"""The indexer's selection launches (ds41_index_select) against a sort: whole rows, a rank's share, the pool's slots and
block maxima, and the merge of every rank's candidates, with ties, infinities, NaN and lengths around every edge; rows
split over CTAs; graph replays with changing scores.

``python test_ds41_index_select.py OUTPUT.json``: us in CUDA graphs behind weight reads, these launches and the Triton
chains they replace."""

import json
import statistics
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70")
WORLD, KEYS, BLOCK, POOL = 8, 64, 8, 2048


@pytest.fixture(scope="module")
def selection():
    from tensorfold.cuda.sm70.ds41_index_select import Selection

    made = Selection("cuda")
    yield made
    torch.cuda.synchronize()
    assert not made.scratch[4 * 160:4 * 160 + 2 * 160 * 512].any(), "histograms are zero between launches"
    assert not (made.scratch[:4 * 160].view(torch.int64) % 1024).any(), "every meeting ended"


def ordered(scores):
    bits = scores.view(torch.int16).long() & 0xFFFF
    return torch.where(bits >= 0x8000, 0xFFFF - bits, bits | 0x8000)


def best(values, lengths, k):
    """[rows, k]: the top k of the first lengths[r] of ``values`` by (value descending, index ascending), ascending."""
    rows, width = values.shape
    index = torch.arange(width, device=values.device)
    key = torch.where(index < lengths[:, None], (values << 21) + (1 << 21) - 1 - index, -1)
    top = key.topk(min(k, width), 1)
    picked = torch.where(top.values >= 0, top.indices, width).sort(1).values
    picked = torch.nn.functional.pad(picked, (0, k - picked.shape[1]), value=width)
    return torch.where(picked < width, picked, -1).int()


def make(rows, width, kind, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if kind == "smooth":        # index scores: sums of 32 rectified, weighted dots
        x = torch.randn(rows, width, generator=g, device="cuda").relu() * 3 + torch.rand(rows, 1, generator=g, device="cuda")
        return x.half()
    if kind == "ties":          # few values, over every rank's blocks
        return torch.randint(-2, 4, (rows, width), generator=g, device="cuda").half() * 0.5
    if kind == "zeros":
        return torch.zeros(rows, width, dtype=torch.float16, device="cuda")
    return torch.randint(-(1 << 15), 1 << 15, (rows, width), generator=g, device="cuda").short().view(torch.float16)  # any bits


def lengths_of(rows, width, k, seed):
    edges = [0, 1, k - 1, k, k + 1, 63, 64, 65, 511, 513, width // 3, width // 2 + 5, width - 1, width, width + 100]
    g = torch.Generator().manual_seed(seed)
    drawn = torch.randint(0, width + 1, (rows,), generator=g)
    return torch.tensor([min(edges[(seed + r) % len(edges)], width + 100) if r % 2 else int(drawn[r]) for r in range(rows)])


def frame(lengths, ratio):
    rows = len(lengths)
    positions = (lengths * ratio - 1 + torch.arange(rows) % ratio).cuda()
    valid = (torch.arange(rows) % 7 != 5).cuda()
    return positions, valid


def shards_of(rows, group=KEYS):
    """[ranks, rows, width / ranks]: key block b on rank b % 8."""
    return rows.view(len(rows), -1, WORLD, group).permute(2, 0, 1, 3).reshape(WORLD, len(rows), -1).contiguous()


def expected(scores, positions, valid, ratio, k):
    width = scores.shape[1]
    lengths = torch.where(valid, ((positions + 1) // ratio).clamp(0, width), 0)
    values = ordered(scores)
    maxima = torch.where(torch.arange(width, device="cuda") < lengths[:, None], values, 0).view(len(scores), -1, BLOCK).amax(2)
    newest = (lengths - 1).clamp(min=0) // BLOCK
    maxima.scatter_(1, newest[:, None], 0xFC00)
    return lengths, best(values, lengths, k), best(maxima, (lengths + BLOCK - 1) // BLOCK, POOL)


@pytest.mark.parametrize("least", [256, 4096])
@pytest.mark.parametrize("kind", ["smooth", "ties", "zeros", "bits"])
@pytest.mark.parametrize("width", [1024, 16384, 32768, 131072])
def test_whole_rows_and_their_blocks(selection, width, kind, least):
    for rows, ratio in ((1, 1), (6, 2), (16, 1), (33, 4), (80, 1)):
        scores = make(rows, width, kind, rows + width)
        positions, valid = frame(lengths_of(rows, width, 512, rows), ratio)
        _, want, pool = expected(scores, positions, valid, ratio, 512)
        for layout in (scores, shards_of(scores)):
            got, blocks = torch.full_like(want, -9), torch.full_like(pool, -9)
            selection.rank(got, layout, positions, valid, ratio, width, blocks=blocks, least=least)
            assert torch.equal(got, want) and torch.equal(blocks, pool), (rows, layout.ndim)
            got.fill_(-9)
            selection.rank(got, layout, positions, valid, ratio, width, least=least)
            assert torch.equal(got, want), rows


@pytest.mark.parametrize("least", [256, 4096])
@pytest.mark.parametrize("kind", ["smooth", "ties", "zeros", "bits"])
@pytest.mark.parametrize("width", [8192, 1 << 16, 1 << 19, 1 << 20])
def test_ranks_shares_and_their_merge(selection, width, kind, least):
    from tensorfold.cuda.sm70.ds41_index_select import merge

    part = width // WORLD
    for rows, ratio in ((1, 1), (6, 2), (13, 1), (32, 2)):
        scores = make(rows, width, kind, rows + width)
        positions, valid = frame(lengths_of(rows, width, 512, 3 * rows), ratio)
        lengths, want, pool = expected(scores, positions, valid, ratio, 512)
        shards = shards_of(scores)
        dtype, shift = (torch.int32, 16) if part <= 1 << 16 else (torch.int64, 32)
        lists = torch.full((WORLD, rows, 512), -9, dtype=dtype, device="cuda")
        blocks = torch.full((WORLD, rows, min(POOL, part // BLOCK)), -9, dtype=torch.int32, device="cuda")
        mine = torch.arange(width, device="cuda").view(-1, WORLD, KEYS)
        for r in range(WORLD):
            selection.rank(lists[r], shards[r], positions, valid, ratio, width, world=WORLD, rank=r, blocks=blocks[r],
                           least=least)
            share = (mine[:, r].reshape(-1) < lengths[:, None]).sum(1)
            top = best(ordered(shards[r]), share, 512).long()
            packed = torch.where(top >= 0, (ordered(shards[r]).gather(1, top.clamp(min=0)) << shift) | top, -1)
            assert torch.equal(lists[r], packed.to(dtype) if shift == 32 else packed.int()), (rows, r)
        got, merged = torch.full_like(want, -9), torch.full_like(pool, -9)
        merge(got, lists, positions, valid, ratio, width, blocks=blocks, blocks_out=merged)
        assert torch.equal(got, want) and torch.equal(merged, pool), rows
        got.fill_(-9)
        merge(got, lists, positions, valid, ratio, width)
        assert torch.equal(got, want), rows


@pytest.mark.parametrize("least", [256, 4096])
@pytest.mark.parametrize("kind", ["smooth", "ties", "zeros", "bits"])
def test_pool_slots(selection, kind, least):
    width = 1 << 20
    for rows in (1, 6, 17, 64):
        positions, valid = frame(lengths_of(rows, width, 512, rows), 1)
        lengths = torch.where(valid, (positions + 1).clamp(0, width), 0)
        g = torch.Generator().manual_seed(rows)
        pool = torch.full((rows, POOL), -1, dtype=torch.int32)
        for r, n in enumerate(lengths.tolist()):
            visible = (n + BLOCK - 1) // BLOCK
            some = torch.randperm(max(visible - 1, 0), generator=g)[:min(POOL, visible) - 1] if visible else torch.empty(0)
            ids = torch.cat([some, torch.tensor([visible - 1] if visible else [])]).sort().values
            pool[r, :len(ids)] = ids.int()
        pool = pool.cuda()
        slots = make(rows, POOL * BLOCK, kind, rows)
        count = (pool >= 0).sum(1)
        ranked = torch.where(count > 0, (count - 1) * BLOCK + (lengths - 1) % BLOCK + 1, 0)
        want = best(ordered(slots), ranked, 512).long()
        want = torch.where(want >= 0, pool.gather(1, want.clamp(min=0) // BLOCK) * BLOCK + want % BLOCK, -1).int()
        for layout in (slots, shards_of(slots, BLOCK)):
            got = torch.full_like(want, -9)
            selection.rank(got, layout, positions, valid, 1, width, group=BLOCK, pool=pool, least=least)
            assert torch.equal(got, want), rows


def test_graph_replays_follow_the_scores(selection):
    from tensorfold.cuda.sm70.ds41_index_select import merge

    width, rows = 1 << 19, 6
    shards = shards_of(make(rows, width, "smooth", 1))
    positions, valid = frame(torch.tensor([400000, 700, 512, 90000, 524288, 30]), 1)
    lists = torch.empty(WORLD, rows, 512, dtype=torch.int32, device="cuda")
    blocks = torch.empty(WORLD, rows, POOL, dtype=torch.int32, device="cuda")
    got, pool = torch.empty(rows, 512, dtype=torch.int32, device="cuda"), torch.empty(rows, POOL, dtype=torch.int32, device="cuda")

    def body():
        for r in range(WORLD):
            selection.rank(lists[r], shards[r], positions, valid, 1, width, world=WORLD, rank=r, blocks=blocks[r], least=256)
        merge(got, lists, positions, valid, 1, width, blocks=blocks, blocks_out=pool)
    body()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(4):
            body()
    for seed in range(40):
        fresh = make(rows, width, ("smooth", "ties", "bits")[seed % 3], seed)
        shards.copy_(shards_of(fresh))
        positions.copy_(torch.randint(0, width, (rows,), generator=torch.Generator().manual_seed(seed)))
        graph.replay()
        _, want, blocks_want = expected(fresh, positions, valid, 1, 512)
        assert torch.equal(got, want) and torch.equal(pool, blocks_want), seed


def main(output):
    from test_ds41_dense_spread import planes

    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.cuda.sm70.ds41_index_select import Selection, merge
    from tensorfold.families.deepseek_v4.cuda.kernels import index_topk as itk
    from tensorfold.families.deepseek_v4.cuda.kernels import mu_reindex, mu_topk

    select, found = Selection("cuda"), []
    reader = dense.Group([planes(dense.Q8, n, 5120, n) for n in (1280, 512)], dense.Scratch("cuda", 0))
    small = torch.randn(1, 5120, device="cuda").half()

    def timed(*calls):
        for _ in range(2):
            for fn in calls:
                fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(20):
                for fn in calls:
                    fn()
        times = []
        for _ in range(15):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) * 1e3 / 20)
        return statistics.median(times)

    def reads():
        reader(small)
        reader(small)
    base = timed(reads)

    def compare(name, rows, forms):
        row = {"case": name, "rows": rows}
        for form in (*forms, *reversed(forms)):
            us = round(timed(reads, forms[form]) - base, 1)
            row[form] = min(row.get(form, us), us)
        found.append(row)
        print(json.dumps(row), flush=True)
    leasts = (1024, 2048, 4096, 1 << 20)
    for rows in (1, 6, 22, 44, 64):
        valid = torch.ones(rows, dtype=torch.bool, device="cuda")
        out = torch.empty(rows, 512, dtype=torch.int32, device="cuda")
        at = lambda n, rows=rows: torch.full((rows,), n - 1, dtype=torch.int64, device="cuda") - torch.arange(rows, device="cuda")
        slots, pool = shards_of(make(rows, POOL * BLOCK, "smooth", 1), BLOCK), torch.arange(POOL, dtype=torch.int32, device="cuda").repeat(rows, 1)
        full = at(POOL * BLOCK)
        compare("pool slots", rows, {
            "old": lambda: itk.candidate_topk(out, slots, full, valid, 1, 1 << 20, pool, BLOCK, group=BLOCK),
            **{f"new {k}": lambda k=k: select.rank(out, slots, full, valid, 1, 1 << 20, group=BLOCK, pool=pool, least=k) for k in leasts}})
        for n, width in ((8000, 32768), (30000, 32768)):
            whole, p = shards_of(make(rows, width, "smooth", 2)), at(n)
            compare(f"whole rows, {n} of {width}", rows, {
                "old": lambda: mu_topk.topk(out, whole, p, valid, 1, 512, group=KEYS),
                **{f"new {k}": lambda k=k: select.rank(out, whole, p, valid, 1, width, least=k) for k in leasts}})
        published = torch.empty(rows, POOL, dtype=torch.int32, device="cuda")
        for tokens, ratio in ((128000, 2), (128000, 1), (500000, 2), (500000, 1), (1000000, 1)):
            width = (1 << 20) // ratio
            whole, p = shards_of(make(rows, width, "smooth", 3)), at(tokens)
            part = width // WORLD
            lists = torch.empty(WORLD, rows, 512, dtype=itk.candidate_dtype(part), device="cuda")
            blocks = torch.empty(WORLD, rows, POOL, dtype=torch.int32, device="cuda")
            for r in range(WORLD):
                select.rank(lists[r], whole[r], p, valid, ratio, width, world=WORLD, rank=r, blocks=blocks[r])
            mine, shares = torch.empty_like(lists[0]), torch.empty_like(blocks[0])
            local = dict(world=WORLD, rank=0)
            compare(f"share, {tokens} at ratio {ratio}", rows, {
                "old": lambda: itk.index_topk_rows(mine, whole[0], p, valid, ratio, 512, local=(0, WORLD, KEYS, width)),
                **{f"new {k}": lambda k=k: select.rank(mine, whole[0], p, valid, ratio, width, least=k, **local) for k in leasts}})
            compare(f"merge, {tokens} at ratio {ratio}", rows, {
                "old": lambda: itk.merge_topk(out, lists, p, valid, ratio, width, group=KEYS),
                "new": lambda: merge(out, lists, p, valid, ratio, width)})
            if ratio > 1:
                continue

            def old_blocks():
                itk.index_topk_rows(mine, whole[0], p, valid, 1, 512, local=(0, WORLD, KEYS, width))
                maxima, reach = mu_reindex.local_block_scores(whole[0], p, valid, 1, width, 0, BLOCK, world=WORLD, group=KEYS)
                itk.index_topk_rows(shares, maxima, reach, valid, 1, POOL, local=(0, WORLD, KEYS // BLOCK, width // BLOCK))
                return reach
            reach = old_blocks()
            compare(f"share and pool, {tokens}", rows, {
                "old": old_blocks,
                **{f"new {k}": lambda k=k: select.rank(mine, whole[0], p, valid, 1, width, blocks=shares, least=k, **local) for k in leasts}})

            def old_merge():
                itk.merge_topk(out, lists, p, valid, 1, width, group=KEYS)
                itk.merge_topk(published, blocks, reach, valid, 1, width // BLOCK, group=KEYS // BLOCK)
            compare(f"merge and pool, {tokens}", rows, {
                "old": old_merge, "new": lambda: merge(out, lists, p, valid, 1, width, blocks=blocks, blocks_out=published)})
    Path(output).write_text(json.dumps(found, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
