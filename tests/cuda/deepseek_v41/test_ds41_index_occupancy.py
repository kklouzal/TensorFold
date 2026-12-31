"""Bit-exactness of the decode index pipeline's occupancy changes (2026-12-05) against the replaced kernels, kept
verbatim in ``ds41_index_oracle`` (CUDA; a small subset under TRITON_INTERPRET=1):

- ``index_shard.shard_scores`` (``cuda/sm70/ds41_index_scores``) equals the 4-blocks-per-program Triton kernel on
  every rank, bitwise, including which slots stay unwritten;
- ``mu_reindex.candidate_scores`` (all heads with the -inf fill: the same extension; 4 heads: ``_rx_scores``) equals the
  former kernel bitwise (FP16 with the -inf fill, FP32 without it), and a rank's interleaved candidate columns
  score exactly the former kernel's slots of those candidates;
- ``index_topk_rows`` (``mu_topk.topk`` and ``candidate_topk`` up to ROWS_MAX rows) and the refactored
  ``index_topk`` select exactly what the former kernels select on adverse FP16 rows: ties, all-equal rows, +-0,
  +-inf, NaN of both signs, subnormals, live lengths around K, the segment size and the width, positions past the
  width, invalid rows, plain and rank-major layouts, K 512 and 2048, every frame of 1..32 rows and the ROWS_MAX edge;
- ``index_shard.select_decode`` for plain, publishing and consuming layers at the 8K, 32K and 1M index classes
  (8 ranks simulated, every rank's collective operands recorded and replayed) returns the former pipeline's
  selection and candidates on every rank, with the same collectives (count, order, shapes) on every rank;
- the selection replays from a CUDA graph with changed inputs, repeatedly (the scratch counters reset).
"""

import ds41_index_oracle as oracle
import pytest
import torch
from test_ds41_indexer_glue import candidate_rows, gather_operands, written_shards

from providerone.cuda.sm70.ds41_index_select import Selection
from providerone.families.deepseek_v4.cuda.kernels import index_shard as ish
from providerone.families.deepseek_v4.cuda.kernels import index_topk as itk
from providerone.families.deepseek_v4.cuda.kernels import mu_packed as pk
from providerone.families.deepseek_v4.cuda.kernels import mu_reindex, mu_topk
from providerone.families.deepseek_v4.cuda.kernels.quant_rope import attention_qdq
from providerone.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET

DEVICE = "cpu" if INTERPRET else "cuda"
pytestmark = pytest.mark.skipif(not INTERPRET and not torch.cuda.is_available(), reason="CUDA or TRITON_INTERPRET")
WORLD, BN, PAGE = ish.WORLD, ish.BN, 64
POOL, CB = 2048, 8                       # the checkpoint's decoder candidate pool: 2048 blocks of 8 positions
CLASSES = (2048,) if INTERPRET else (8192, 32768, 1 << 20)
FRAMES = (1, 3) if INTERPRET else tuple(range(1, 33))
SENTINEL = 0x7E5A                        # an FP16 NaN payload no kernel writes: marks unwritten slots


def bits(x):
    return x.view(torch.int16) if x.dtype == torch.float16 else x.view(torch.int32)


def generator(seed):
    return torch.Generator().manual_seed(seed)


# ------------------------------------------------------------------------------------------------- inputs
def key_cache(ratio, pages, seed, mode):
    """A packed index cache of ``pages`` pages of random E2M1 keys. mode 'ties': every row one of 3 templates (equal
    scores); 'poison': ~3% of rows with an infinite, zero or huge group scale (inf / NaN / 0 scores)."""
    layout = pk.PackedLayout({0: ratio}, PAGE)
    _, rows, _, offset = layout.regions[0]
    g = generator(seed)
    keys = torch.randint(0, 256, (pages, rows, 68), generator=g, dtype=torch.uint8)
    keys[..., 64:] = torch.randint(122, 131, (pages, rows, 4), generator=g, dtype=torch.uint8)
    if mode == "ties":
        keys = keys.view(-1, 68)[:3].clone()[torch.randint(0, 3, (pages, rows), generator=g)]
    elif mode == "poison":
        flat = keys.view(-1, 68)
        pick = torch.rand(flat.shape[0], generator=g)
        flat[pick < 0.01, 64] = 255
        flat[(pick >= 0.01) & (pick < 0.02), 65] = 0
        flat[(pick >= 0.02) & (pick < 0.03), 66] = 160
    cache = torch.zeros(pages, layout.page_bytes, dtype=torch.uint8)
    cache[:, offset:offset + rows * 68] = keys.view(pages, rows * 68)
    return layout, cache.to(DEVICE)


def frame_lengths(rows, index_class, ratio, seed):
    """Per-row positions + 1 (<= the class): the class edge, the rank cycle and pool capacity edges, K edges, 1."""
    width = index_class // ratio
    edges = [index_class, index_class - 1, 1, 2, ratio * 512, ratio * 513, ratio * 511, ratio * 4096 + 1,
             ratio * WORLD * BN * 3 - 1, ratio * (POOL * CB), ratio * (POOL * CB + 1), ratio * (POOL * CB - 1),
             ratio * 1025, ratio * 2048, ratio * 2049, ratio * (width - 64) + 3]
    edges = [e for e in edges if 1 <= e <= index_class]
    g = generator(seed)
    lengths = [edges[(seed + i) % len(edges)] for i in range(rows)]
    for i in range(rows):
        if i % 3 == 2:
            lengths[i] = int(torch.randint(1, index_class + 1, (1,), generator=g))
    return lengths


def frame(rows, index_class, ratio, seed, mode="random"):
    """(layout, cache, table, q [T, 32, 128], w [T, 32], positions, valid, req) for one decode frame; rows share
    a pool of physical pages through rotated tables (bounded memory at the 1M class), one row has an unmapped page,
    one is invalid and one is padding (frames of 4+ rows)."""
    lengths = frame_lengths(rows, index_class, ratio, seed)
    logical = index_class // PAGE
    pages = min(logical * rows, max(4096 if not INTERPRET else 64, logical)) + 1
    layout, cache = key_cache(ratio, pages, seed, mode)
    g = generator(seed + 1)
    row = torch.arange(rows)[:, None]
    table = ((torch.arange(logical)[None, :] * 7 + row * logical + row * 13) % (pages - 1)).to(torch.int32)
    q = attention_qdq((torch.randn(rows * 32, 128, generator=g) * 0.5).half().to(DEVICE), fp4=True,
                      group=32).view(rows, 32, 128)
    w = (torch.randn(rows, 32, generator=g) * 0.2).half().to(DEVICE)
    positions = torch.tensor([n - 1 for n in lengths], dtype=torch.int64)
    valid = torch.ones(rows, dtype=torch.bool)
    req = torch.arange(rows, dtype=torch.int32)
    if rows >= 4:
        table[0, min(3, logical - 1)] = -1
        valid[1] = False
        req[2] = -1
    return layout, cache, table.to(DEVICE), q, w, positions.to(DEVICE), valid.to(DEVICE), req.to(DEVICE)


def adverse_scores(rows, width, seed):
    """FP16 rows rich in ties and special values; row 0 all equal, row 1 all -inf after a few finite values."""
    g = generator(seed)
    scores = torch.randint(-24, 24, (rows, width), generator=g).half() * 0.125
    special = torch.tensor([b - (b >> 15) * 65536 for b in (0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x0001,
                                                             0x8001, 0x7BFF, 0xFBFF)],
                           dtype=torch.int16).view(torch.float16)        # +-0, +-inf, +-NaN, +-subnormal, +-max
    pick = torch.rand(rows, width, generator=g)
    scores = torch.where(pick < 0.08, special[torch.randint(0, len(special), (rows, width), generator=g)], scores)
    scores[0] = 0.5
    if rows > 1:
        scores[1, 600:] = float("-inf")
    return scores.to(DEVICE)


def adverse_lengths(rows, width, k, seed):
    """Live lengths per row: 0, 1, around K, around the 1024-score blocks and the per-program segments of
    index_topk_rows (whole blocks per program, all programs full), the width and past it."""
    full = itk.rows_programs(rows, width, torch.device(DEVICE)) * 1024
    edges = [0, 1, k - 1, k, k + 1, 1023, 1024, 1025, 2 * 1024 + 5, full - 1, full, full + 1, width - 1, width,
             width + 7, 3 * k + 11]
    g = generator(seed)
    return [edges[(seed + i) % len(edges)] if i % 2 == 0 else int(torch.randint(0, width + 1, (1,), generator=g))
            for i in range(rows)]


# ------------------------------------------------------------------------------------------------- scores
@pytest.mark.parametrize("index_class", CLASSES)
@pytest.mark.parametrize("ratio,mode", [(1, "random"), (2, "ties"), (4, "poison"), (1, "poison")])
def test_shard_scores_equal_the_former_kernel(index_class, ratio, mode):
    width = index_class // ratio
    if width % (WORLD * BN):
        pytest.skip("not a position-sharded width")
    for rows in (FRAMES if index_class <= 32768 else (1, 6, 8, 16, 24, 32)):
        layout, cache, table, q, w, pos, valid, req = frame(rows, index_class, ratio, rows + ratio, mode)
        for rank in range(WORLD):
            want = torch.full((rows, width // WORLD), SENTINEL, dtype=torch.int16, device=DEVICE).view(torch.float16)
            got = want.clone()
            oracle.shard_scores(q, w, cache, table, pos, valid, req, want, layout=layout, source=0, rank=rank)
            ish.shard_scores(q, w, cache, table, pos, valid, req, got, layout=layout, source=0, rank=rank)
            want[unowned_slots(pos, valid, req, ratio, width)[rank]] = float("-inf")    # the former kernel left them
            assert torch.equal(bits(got), bits(want)), (rows, rank)


def unowned_slots(pos, valid, req, ratio, width):
    """[WORLD, T, width / WORLD]: the slots the selection ranks of valid rows without a request (token_req < 0),
    which shard_scores sets to -inf."""
    return written_shards(pos, valid & (req < 0), torch.zeros_like(req), ratio, width)


@pytest.mark.parametrize("ratio", (1, 4))
def test_a_valid_row_without_a_request_ranks_minus_infinity_and_leaves_the_other_rows(ratio):
    """A valid padding row (token_req -1) reads no keys; the slots the selection ranks for it ((position + 1) //
    ratio, read through ``valid`` and ``positions``) hold -inf, its other slots stay unwritten, and every other row
    has the bits it has when that row is invalid instead, which are the former kernel's."""
    index_class = 2048
    width = index_class // ratio
    if width % (WORLD * BN):
        pytest.skip("not a position-sharded width")
    layout, cache, table, q, w, pos, valid, req = frame(6, index_class, ratio, 11, "random")
    assert bool(valid[2]) and int(req[2]) == -1                          # frame(): row 2 is the padding row
    pos[2] = index_class - 1                                             # it ranks every slot of every shard
    dead = valid.clone()
    dead[2] = False
    others = torch.arange(6, device=pos.device) != 2
    for rank in range(WORLD):
        fresh = lambda: torch.full((6, width // WORLD), SENTINEL, dtype=torch.int16, device=DEVICE).view(torch.float16)
        padded, invalid, former = fresh(), fresh(), fresh()
        ish.shard_scores(q, w, cache, table, pos, valid, req, padded, layout=layout, source=0, rank=rank)
        ish.shard_scores(q, w, cache, table, pos, dead, req, invalid, layout=layout, source=0, rank=rank)
        oracle.shard_scores(q, w, cache, table, pos, valid, req, former, layout=layout, source=0, rank=rank)
        assert torch.equal(bits(padded[others]), bits(invalid[others])), rank
        assert torch.equal(bits(padded[others]), bits(former[others])), rank
        assert bool((padded[2] == float("-inf")).all()), rank
        assert bool((bits(invalid[2]) == SENTINEL).all()) and bool((bits(former[2]) == SENTINEL).all()), rank


@pytest.mark.parametrize("mode", ["random", "poison"])
def test_candidate_scores_equal_the_former_kernel(mode):
    index_class = 2048 if INTERPRET else 32768
    blocks = 64 if INTERPRET else POOL
    for rows in ((1, 4) if INTERPRET else (1, 2, 5, 6, 8, 13, 16, 24, 31, 32)):
        layout, cache, table, q, w, pos, valid, req = frame(rows, index_class, 1, rows, mode)
        cand = candidate_rows(blocks, CB, [int(p) + 1 for p in pos.tolist()], rows)
        if rows > 1:
            cand[1, 5] = index_class // CB + 40     # a block past the row's end
        # the whole pool, FP16 with the fill and FP32 without (unwritten slots kept)
        for dtype, fill in ((torch.float16, True), (torch.float32, False)):
            init = SENTINEL if dtype == torch.float16 else 0x7FC0A5A5
            want = torch.full((rows, blocks * CB), init, dtype=torch.int16 if fill else torch.int32, device=DEVICE)
            want = want.view(dtype)
            got = want.clone()
            heads = (q, w) if fill else (q[:, :4].contiguous(), w[:, :4].contiguous())
            oracle.candidate_scores(*heads, cache, table, pos, valid, req, cand, layout=layout, layer=0, block=CB,
                                    out=want, fill=fill)
            mu_reindex.candidate_scores(*heads, cache, table, pos, valid, req, cand, layout=layout, layer=0, block=CB,
                                        out=got, fill=fill)
            assert torch.equal(bits(got), bits(want)), (rows, dtype)
            if fill:
                pool = want
        # a rank's interleaved candidate columns: exactly the former kernel's slots of those candidates
        per = blocks // WORLD
        for rank in range(WORLD):
            got = torch.empty(rows, per * CB, dtype=torch.float16, device=DEVICE)
            mu_reindex.candidate_scores(q, w, cache, table, pos, valid, req, cand[:, rank::WORLD], layout=layout,
                                        layer=0, block=CB, out=got, fill=True)
            mine = pool.view(rows, per, WORLD, CB)[:, :, rank].reshape(rows, per * CB)
            assert torch.equal(bits(got), bits(mine.contiguous())), (rows, rank)


# -------------------------------------------------------------------------------------------------- top-k
def topk_widths():
    return (2048, 4096) if INTERPRET else (4096, 8192, 16384, 32768, 131072, 1 << 19, 1 << 20)


@pytest.mark.parametrize("width", topk_widths())
def test_rows_topk_equals_the_former_selection(width):
    frames = FRAMES if width <= 32768 else (1, 2, 6, 8, 16, 24, 32)
    for rows in frames + (() if INTERPRET or width > 32768 else (itk.ROWS_MAX, itk.ROWS_MAX + 1)):
        scores = adverse_scores(rows, width, rows)
        for k in ((512, 2048) if width >= 4096 else (512,)):
            for ratio in (1, 2, 4):
                lengths = adverse_lengths(rows, width, k, rows + ratio)
                jitter = torch.arange(rows) % ratio
                positions = (torch.tensor(lengths) * ratio - 1 + jitter).to(DEVICE)
                positions[rows // 2] = -1 - ratio
                valid = (torch.arange(rows) % 5 != 3).to(DEVICE)
                for layout in ("plain", "ranks"):
                    operand = scores if layout == "plain" else \
                        scores.view(rows, -1, WORLD, BN).permute(2, 0, 1, 3).contiguous().view(WORLD, rows, -1)
                    group = None if layout == "plain" else BN
                    want = torch.full((rows, k), -7, dtype=torch.int32, device=DEVICE)
                    oracle.topk(want, operand, positions, valid, ratio, k, group=group)
                    got = torch.full_like(want, -9)
                    mu_topk.topk(got, operand, positions, valid, ratio, k, group=group)
                    assert torch.equal(got, want), (rows, k, ratio, layout)
                    if width <= 32768:
                        got.fill_(-9)
                        itk.index_topk(got, operand, positions, valid, ratio, k, group=group)
                        assert torch.equal(got, want), ("index_topk", rows, k, ratio, layout)


@pytest.mark.parametrize("limit", (2048, 4096) if INTERPRET else (16384, 32768, 1 << 20))
def test_candidate_topk_equals_the_former_selection(limit):
    blocks = 64 if INTERPRET else POOL
    capacity = blocks * CB
    frames = FRAMES + (() if INTERPRET else (itk.ROWS_MAX, itk.ROWS_MAX + 1))
    for rows in frames:
        lengths = [n for n in adverse_lengths(rows, min(limit, capacity + 9), 512, rows)]
        cand = candidate_rows(blocks, CB, [max(1, n) for n in lengths], rows + 3)
        compact = adverse_scores(rows, capacity, rows + 5)
        for ratio in (1, 2):
            positions = (torch.tensor(lengths) * ratio - 1).to(DEVICE)
            valid = (torch.arange(rows) % 4 != 1).to(DEVICE)
            want = torch.full((rows, 512), -7, dtype=torch.int32, device=DEVICE)
            oracle.candidate_topk(want, compact, positions, valid, ratio, limit, cand, CB)
            per = capacity // WORLD
            layouts = ((compact, None),
                       (compact.view(rows, WORLD, per).permute(1, 0, 2).contiguous(), per),          # former chunks
                       (compact.view(rows, -1, WORLD, CB).permute(2, 0, 1, 3).contiguous().view(WORLD, rows, -1), CB))
            for operand, group in layouts:
                got = torch.full_like(want, -9)
                itk.candidate_topk(got, operand, positions, valid, ratio, limit, cand, CB, group=group)
                assert torch.equal(got, want), (rows, ratio, group)


# ---------------------------------------------------------------------------------------------- end to end
class Recorder:
    """One rank's collectives: phase 1 records the rank's score all-gather operand (that gather returns zeros; the
    query gather's operands are known up front), phase 2 checks every operand against the record and returns every
    rank's recorded operands. ``gather_bytes``: the communicator's mailbox. What a row's ``used`` bytes leave out of the
    gather arrives as infinities, which no selection may read."""

    gather_bytes = 256 * 1024

    def __init__(self, rank, record, calls, written):
        self.rank, self.record, self.calls, self.count, self.written = rank, record, calls, 0, written

    def all_gather(self, send, recv, used=None):
        i = self.count
        self.count += 1
        self.calls.append((self.rank, i, tuple(send.shape), send.dtype))
        stack = self.record.setdefault(i, [None] * WORLD)
        if stack[self.rank] is None:
            stack[self.rank] = send.clone()
            recv.zero_()
            return
        written = i == 1 and self.written is not None      # the shard slots shard_scores leaves unwritten
        mask = self.written[self.rank] if written else torch.ones_like(send, dtype=torch.bool)
        assert torch.equal(torch.where(mask, bits(send), 0), torch.where(mask, bits(stack[self.rank]), 0)), \
            (self.rank, i)
        recv.copy_(torch.stack(stack))
        if used is not None:
            unread = 2 * torch.arange(send.shape[1], device=send.device) >= used[:, None]
            assert not (mask & unread).any()
            recv.masked_fill_(unread, float("inf"))


def run_select_decode(q, w, pos, valid, req, cache, table, *, layout, ratio, width, hierarchy, former_rows):
    """index_shard.select_decode on all 8 ranks: (per-rank results, per-rank candidates, the gathered rows,
    the collective call log). The shard slots shard_scores does not score (past a row's end; every slot of a
    padding row, which the top-k still ranks over its position's length: the former pipeline left those unset,
    shard_scores sets them to -inf) take the former pipeline's values (``former_rows``), so both rank identical
    bits."""
    packed, _ = gather_operands(q, w)
    record, calls = {0: list(packed)}, []
    written = None if hierarchy is not None and not hierarchy[2] else written_shards(pos, valid, req, ratio, width)
    for phase in range(2):
        if phase == 1 and written is not None:
            record[1] = [torch.where(written[r], record[1][r], former_rows[r]) for r in range(WORLD)]
        results, pools = [], []
        for rank in range(WORLD):
            mine = None if hierarchy is None else (hierarchy[0].clone(), hierarchy[1], hierarchy[2])
            got = ish.select_decode(packed[rank], pos, valid, req, cache, table, layout=layout, source=0,
                                    ratio=ratio, width=width, rank=rank, comm=Recorder(rank, record, calls, written),
                                    selection=Selection(DEVICE), hierarchy=mine)
            results.append(got)
            pools.append(None if mine is None else mine[0])
    return results, pools, torch.stack(record[1]), calls


@pytest.mark.skipif(INTERPRET, reason="the selection is a CUDA kernel")
@pytest.mark.parametrize("index_class", CLASSES)
@pytest.mark.parametrize("ratio", [2, 1])
def test_select_decode_equals_the_former_pipeline(monkeypatch, index_class, ratio):
    monkeypatch.setattr(ish, "RANK_LOCAL_MIN", 1 << 62)     # the gathered-rows path (rank-local: its own test)
    width = index_class // ratio
    hierarchical = width > POOL * CB
    frames = FRAMES if index_class <= 32768 else (1, 6, 8, 16, 24, 32)
    for rows in frames:
        layout, cache, table, q, w, pos, valid, req = frame(rows, index_class, ratio, 100 + rows)
        layers = [(q, w, None)]
        if hierarchical:      # the source layer publishes the pool, a later layer (other queries) consumes it
            g = generator(rows)
            q2 = attention_qdq((torch.randn(rows * 32, 128, generator=g) * 0.5).half().to(DEVICE), fp4=True,
                               group=32).view(rows, 32, 128)
            w2 = (torch.randn(rows, 32, generator=g) * 0.2).half().to(DEVICE)
            layers = [(q, w, True), (q2, w2, False)]
        pool_old = torch.full((rows, POOL), -3, dtype=torch.int32, device=DEVICE)
        pool_new = pool_old.clone()
        for lq, lw, publish in layers:
            hier_old = None if publish is None else (pool_old, CB, publish)
            want, old_rows = oracle.select_decode(lq.view(rows, WORLD, 4, 128), lw.view(rows, WORLD, 4), pos, valid,
                                                  req, cache, table, layout=layout, source=0, ratio=ratio,
                                                  width=width, hierarchy=hier_old)
            hier_new = None if publish is None else (pool_new, CB, publish)
            results, pools, new_rows, calls = run_select_decode(lq, lw, pos, valid, req, cache, table, layout=layout,
                                                                ratio=ratio, width=width, hierarchy=hier_new,
                                                                former_rows=old_rows)
            for rank in range(WORLD):
                assert torch.equal(results[rank], want), (rows, publish, rank)
            if publish:
                for rank in range(WORLD):
                    assert torch.equal(pools[rank], pool_old), (rows, rank)
                pool_new.copy_(pools[0])
            # every rank: the same collectives in the same order
            per_rank = [[c[1:] for c in calls if c[0] == r] for r in range(WORLD)]
            assert all(log == per_rank[0] for log in per_rank) and len(per_rank[0]) == 4
            if publish is False:
                # the gathered compact slots: candidate block c at shard c % 8 (former: shard c // (pool / 8))
                per = POOL // WORLD
                former = old_rows.permute(1, 0, 2).reshape(rows, POOL, CB)
                now = new_rows.view(WORLD, rows, per, CB).permute(1, 2, 0, 3).reshape(rows, POOL, CB)
                assert torch.equal(bits(now), bits(former))
            else:      # the gathered shards: the same slots written, with the same bits
                written = written_shards(pos, valid, req, ratio, width)
                assert torch.equal(torch.where(written, bits(new_rows), 0), torch.where(written, bits(old_rows), 0))


# ------------------------------------------------------------------------------------------------ graphs
@pytest.mark.skipif(INTERPRET, reason="CUDA graphs")
def test_rows_topk_replays_from_a_graph():
    rows, width, k = 16, 32768, 512
    scores = adverse_scores(rows, width, 3)
    shards = scores.view(rows, -1, WORLD, BN).permute(2, 0, 1, 3).contiguous().view(WORLD, rows, -1)
    cand = candidate_rows(POOL, CB, [16384 + 9 * i for i in range(rows)], 4)
    compact = adverse_scores(rows, POOL * CB, 5)
    positions = torch.full((rows,), width - 1, device=DEVICE)
    valid = torch.ones(rows, dtype=torch.bool, device=DEVICE)
    out = torch.empty(rows, k, dtype=torch.int32, device=DEVICE)
    out_c = torch.empty_like(out)

    def select():
        mu_topk.topk(out, shards, positions, valid, 1, k, group=BN)
        itk.candidate_topk(out_c, compact, positions, valid, 1, width, cand, CB)

    select()          # eager first: compiles and allocates the scratch
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select()
    for trial in range(6):
        g = generator(50 + trial)
        positions.copy_(torch.randint(-3, width + 40, (rows,), generator=g))
        valid.copy_(torch.rand(rows, generator=g) < 0.85)
        shards.copy_(adverse_scores(rows, width, 60 + trial).view(rows, -1, WORLD, BN).permute(2, 0, 1, 3)
                     .reshape(WORLD, rows, -1))
        compact.copy_(adverse_scores(rows, POOL * CB, 70 + trial))
        graph.replay()
        want = torch.empty_like(out)
        oracle.topk(want, shards, positions, valid, 1, k, group=BN)
        want_c = torch.empty_like(out)
        oracle.candidate_topk(want_c, compact, positions, valid, 1, width, cand, CB)
        torch.cuda.synchronize()
        assert torch.equal(out, want) and torch.equal(out_c, want_c), trial
    # the counters and row histograms are zero again after every call
    for row_hist, _seg, _prefix, _meta, arrive in itk._ROWS_WORK[scores.device].sets:
        assert int(row_hist.abs().sum()) == 0 and int(arrive.abs().sum()) == 0
