"""Production DS41 indexer score kernels vs an independent torch reference (CUDA, or CPU under TRITON_INTERPRET=1).

Why: Triton 3.2 on SM70 silently miscompiles FP16 ``tl.dot`` with ``tl.trans(B)`` at BK >= 64 and every BF16
``tl.dot`` (ledger 2026-12-04; ``tests/cuda/test_sm70_triton32_mmav1.py``). The serving path's Triton dots are all
``fma_dot(qv, tl.trans(kv))``: FP32 operands, ``input_precision="ieee"`` (FMA lowering, no MMAv1), one K = 32 dot
per 32-wide group, so neither hazard applies. Their other GPU tests compare them only with kernels of the same
``fma_dot(q, tl.trans(k))`` form (``ds41_index_oracle``, ``attention_ops._index_scores_decode``, each other), which
a common-mode code-generation fault would pass. Here the packed key rows are written and decoded in torch.

Kernels at the production geometry (TP8: 4 indexer heads per rank, 32 all-gathered heads; KV page 64 tokens;
candidate block 8; ratios 1 and 2): ``mu_packed.index_scores`` (prefill / non-sharded rows, FP32 and FP16 out),
``index_shard.shard_scores`` (decode, 32 heads read in place from the all-gather layout, every rank) and
``mu_reindex.candidate_scores`` (decoder candidate pool: 32 gathered heads with a rank's strided candidate share
and FILL, and 4 contiguous heads into FP32).

Exactness: queries are E2M1 x 2^k per 32-group and the kernels' keys unscaled E2M1, so every product and every
32-term group dot is exact in FP32 in any order (< 24 significant bits); the power-of-two key scale is exact; the
kernels add the four group terms in order g = 0..3 in FP32, reproduced here, so the per-head FP16 roundings are
identical. Only the FP32 head sum's order differs (``tl.sum`` tree): a result must lie within
(H - 1) * 2^-24 * sum |terms| of the FP64 head sum, plus the FP16 output rounding. A miscompiled dot errs by O(1).
"""

import pytest
import torch

from providerone.families.deepseek_v4.cuda.kernels import index_shard as ish
from providerone.families.deepseek_v4.cuda.kernels import mu_packed as pk
from providerone.families.deepseek_v4.cuda.kernels import mu_reindex as rx
from providerone.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET

DEVICE = "cpu" if INTERPRET else "cuda"
pytestmark = pytest.mark.skipif(not INTERPRET and not torch.cuda.is_available(), reason="CUDA or TRITON_INTERPRET")
PAGE_TOKENS = 64                                   # target.BLOCK
WORLD, HEADS, PER_RANK = 8, 32, 4                  # TP8 indexer heads
CAND_BLOCK = 8                                     # checkpoint candidate_block_size
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def e2m1(codes):
    """FP64 values of 4-bit E2M1 codes (bit 3 = sign)."""
    return E2M1[codes & 7] * (1 - 2 * ((codes >> 3) & 1)).double()


def build(ends, ratio, width, seed):
    """Paged packed index rows of len(ends) requests (request r: rows 0..ends[r]-1, pages shuffled), queries
    [T, 32, 128] (E2M1 x 2^k per 32-group), head weights [T, 32]; T = requests, one row each at the last position."""
    g = torch.Generator().manual_seed(seed)
    layout = pk.PackedLayout({0: ratio}, PAGE_TOKENS)
    _, rows_per_page, _, offset = layout.regions[0]
    pages = -(-width // rows_per_page)
    tokens = len(ends)
    order = torch.randperm(tokens * pages, generator=g).to(torch.int32)
    table = order.view(tokens, pages).contiguous()
    cache = torch.zeros(tokens * pages, layout.page_bytes, dtype=torch.uint8)
    keys = torch.zeros(tokens, width, 128, dtype=torch.float64)     # unscaled E2M1 key values
    scales = torch.ones(tokens, width, 4, dtype=torch.float64)
    for r, end in enumerate(ends):
        codes = torch.randint(0, 16, (end, 128), generator=g)
        exponents = torch.randint(122, 131, (end, 4), generator=g)
        rows = torch.cat([(codes[:, 0::2] | (codes[:, 1::2] << 4)), exponents], 1).to(torch.uint8)   # [end, 68]
        n = torch.arange(end)
        flat = cache.view(-1)
        start = table[r, n // rows_per_page].long() * layout.page_bytes + offset + (n % rows_per_page) * 68
        flat[start[:, None] + torch.arange(68)] = rows
        keys[r, :end] = e2m1(codes)
        scales[r, :end] = 2.0 ** (exponents.double() - 127)
    q = e2m1(torch.randint(0, 16, (tokens, HEADS, 128), generator=g))
    group_exponents = torch.randint(-3, 1, (tokens, HEADS, 4), generator=g).double()
    q = q * 2.0 ** group_exponents.repeat_interleave(32, 2)          # one power-of-two scale per 32-group
    w = (torch.randn(tokens, HEADS, generator=g) * 0.2).half()
    positions = torch.tensor([end * ratio - 1 for end in ends], dtype=torch.int64)
    put = lambda x: x.to(DEVICE)
    return (layout, put(cache), put(table), put(q.half()), put(w), put(positions),
            put(torch.ones(tokens, dtype=torch.bool)), put(torch.arange(tokens, dtype=torch.int32)), keys, scales)


def reference(q, w, keys, scales, heads):
    """(FP64 head sums [T, width], FP64 sum |terms|) over ``heads`` (a list of head ids) with the kernels' per-head
    arithmetic: exact group dots, FP32 in-order group accumulation, FP16 round, ReLU, x weight, FP16 round."""
    q, w = q.cpu().double()[:, heads], w.cpu()[:, heads].float()
    acc = torch.zeros(q.shape[0], len(heads), keys.shape[1], dtype=torch.float32)
    for g in range(4):
        piece = torch.einsum("thd,tnd->thn", q[..., 32 * g:32 * g + 32], keys[..., 32 * g:32 * g + 32])
        acc = acc + piece.float() * scales[:, None, :, g].float()
    terms = (acc.half().float().clamp_min(0.0) * w[:, :, None]).half().double()
    return terms.sum(1), terms.abs().sum(1)


def check(got, ref, magnitude, heads, fp16_out, what):
    """``got`` (kernel, live slots) vs the FP64 head sums ``ref``; returns the number of slots compared."""
    bound = (heads - 1) * 2.0**-24 * magnitude
    if fp16_out:
        bound = bound + (ref.abs() + bound) * 2.0**-11 + 2.0**-24
    err = (got.cpu().double() - ref).abs()
    assert bool((err <= bound).all()), f"{what}: max error {err.max().item():.3e} (bound {bound.max().item():.3e})"
    return ref.numel(), int((ref != 0).sum())


def nondegenerate(counts):
    """At least 1000 compared slots, most of them nonzero (the ReLU and weights leave real sums)."""
    compared, nonzero = map(sum, zip(*counts))
    assert compared >= 1000 and nonzero > 0.3 * compared, (compared, nonzero)


CASES = [((1, 63, 64, 65, 700, 2049), 1, 4096), ((5, 64, 129, 1000, 1500), 2, 2048)]


@pytest.mark.parametrize("ends,ratio,width", CASES)
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.float16])
def test_packed_index_scores(ends, ratio, width, out_dtype):
    layout, cache, table, q, w, positions, valid, req, keys, scales = build(ends, ratio, width, 1)
    counts = []
    for rank in (0, 5):
        heads = list(range(PER_RANK * rank, PER_RANK * rank + PER_RANK))
        out = torch.full((len(ends), width), float("nan"), dtype=out_dtype, device=DEVICE)
        pk.index_scores(q[:, heads].contiguous(), w[:, heads].contiguous(), cache, table, positions, valid, req,
                        layout=layout, layer=0, out=out)
        ref, magnitude = reference(q, w, keys, scales, heads)
        counts += [check(out[t, :end], ref[t, :end], magnitude[t, :end], PER_RANK, out_dtype == torch.float16,
                         f"index_scores rank {rank} row {t}") for t, end in enumerate(ends)]
    nondegenerate(counts)


def gathered_heads(q, w):
    """All 32 heads as select_decode reads them: views [T, 8, 4, 128] / [T, 8, 4] of the all-gather buffer."""
    tokens = q.shape[0]
    packed = torch.empty(WORLD, tokens, PER_RANK * 129, dtype=torch.float16, device=DEVICE)
    for r in range(WORLD):
        packed[r, :, :PER_RANK * 128] = q[:, PER_RANK * r:PER_RANK * r + PER_RANK].reshape(tokens, -1)
        packed[r, :, PER_RANK * 128:] = w[:, PER_RANK * r:PER_RANK * r + PER_RANK]
    q_all = packed[:, :, :PER_RANK * 128].unflatten(2, (PER_RANK, 128)).permute(1, 0, 2, 3)
    return q_all, packed[:, :, PER_RANK * 128:].permute(1, 0, 2)


@pytest.mark.parametrize("ends,ratio,width", CASES)
def test_shard_scores(ends, ratio, width):
    layout, cache, table, q, w, positions, valid, req, keys, scales = build(ends, ratio, width, 2)
    q_all, w_all = gathered_heads(q, w)
    ref, magnitude = reference(q, w, keys, scales, list(range(HEADS)))
    part = width // WORLD
    counts = []
    for rank in range(WORLD):
        out = torch.full((len(ends), part), float("nan"), dtype=torch.float16, device=DEVICE)
        ish.shard_scores(q_all, w_all, cache, table, positions, valid, req, out, layout=layout, source=0, rank=rank)
        slot = torch.arange(part)
        n = (slot // ish.BN * WORLD + rank) * ish.BN + slot % ish.BN          # key of shard slot
        for t, end in enumerate(ends):
            live = n < end
            counts.append(check(out[t, live], ref[t, n[live]], magnitude[t, n[live]], HEADS, True,
                                f"shard rank {rank} row {t}"))
    nondegenerate(counts)


@pytest.mark.parametrize("ends,ratio,width", CASES)
def test_candidate_scores(ends, ratio, width):
    layout, cache, table, q, w, positions, valid, req, keys, scales = build(ends, ratio, width, 3)
    g = torch.Generator().manual_seed(4)
    blocks = 64                                                     # pool slots per row (multiple of WORLD)
    cand = torch.full((len(ends), blocks), -1, dtype=torch.int32)
    for t, end in enumerate(ends):                                  # ascending live prefix, -1 padded
        reachable = -(-end // CAND_BLOCK)
        pick = torch.randperm(reachable, generator=g)[:blocks].sort().values
        cand[t, :pick.numel()] = pick.to(torch.int32)
    cand = cand.to(DEVICE)
    q_all, w_all = gathered_heads(q, w)
    full, full_magnitude = reference(q, w, keys, scales, list(range(HEADS)))
    per = blocks // WORLD
    counts = []
    for rank in (0, 3, 7):                                          # decode pool: a rank's strided share, FILL
        share = cand[:, rank::WORLD]
        out = torch.empty(len(ends), per * CAND_BLOCK, dtype=torch.float16, device=DEVICE)
        rx.candidate_scores(q_all, w_all, cache, table, positions, valid, req, share, layout=layout, layer=0,
                            block=CAND_BLOCK, out=out, fill=True)
        counts += _compare_slots(out, share.cpu(), ends, full, full_magnitude, HEADS, True, f"pool rank {rank}")
    heads = list(range(8, 12))                                      # one rank's 4 heads, FP32 head sums
    out = torch.empty(len(ends), blocks * CAND_BLOCK, dtype=torch.float32, device=DEVICE)
    rx.candidate_scores(q[:, heads].contiguous(), w[:, heads].contiguous(), cache, table, positions, valid, req,
                        cand, layout=layout, layer=0, block=CAND_BLOCK, out=out)
    ref, magnitude = reference(q, w, keys, scales, heads)
    counts += _compare_slots(out, cand.cpu(), ends, ref, magnitude, PER_RANK, False, "candidates 4 heads", fill=False)
    nondegenerate(counts)


def _compare_slots(out, cand, ends, ref, magnitude, heads, fp16_out, what, fill=True):
    slot = torch.arange(out.shape[1])
    block = cand[:, slot // CAND_BLOCK].long()
    n = block * CAND_BLOCK + slot % CAND_BLOCK
    counts = []
    for t, end in enumerate(ends):
        live = (block[t] >= 0) & (n[t] < end)
        counts.append(check(out[t, live], ref[t, n[t, live]], magnitude[t, n[t, live]], heads, fp16_out,
                            f"{what} row {t}"))
        if fill:
            assert bool(torch.isneginf(out[t, ~live].cpu()).all()), f"{what} row {t}: uncovered slot not -inf"
    return counts
