"""Test reference: the Triton kernels that ``cuda/sm70/ds41_index_scores`` replaced (2026-12-21), verbatim from
ProviderOne b652c57a: ``index_shard._shard_scores`` with its launch sizing, and ``mu_reindex._rx_scores`` as
``candidate_scores(fill=True)`` launched it. ``shard`` / ``candidates`` have ``ds41_index_scores``' signatures.

They are the baseline of ``ds41_index_scores_bench`` and, under TRITON_INTERPRET=1 (``v41_interpreter.install``), stand
in for the extension, which only runs on SM70: the interpreter tests then cover everything around the scores.
"""

from providerone.families.deepseek_v4.cuda.kernels.attention_ops import _e2m1_bits
from providerone.families.deepseek_v4.cuda.kernels.triton_utils import fma_dot, jit, multiprocessors, tl, triton

WORLD, BN, HEADS = 8, 64, 32


# ---------------------------------------------------------------------------------------------- index_shard
@jit(do_not_specialize=["N_OUT", "SHARD_BLOCKS", "TABLE_STRIDE", "Q_ROW", "Q_GROUP", "W_ROW", "W_GROUP"])
def _shard_scores(q, w, cache, block_table, positions, valid_tokens, token_req, out, N_OUT, SHARD_BLOCKS,
                  TABLE_STRIDE, RANK, Q_ROW, Q_GROUP, W_ROW, W_GROUP,
                  PAGE: tl.constexpr, BLOCK_SIZE: tl.constexpr, RATIO: tl.constexpr, OFFSET: tl.constexpr,
                  H: tl.constexpr, HR: tl.constexpr, BN_: tl.constexpr, WORLD_: tl.constexpr):
    """Scores of token t over its request's key blocks RANK, RANK + WORLD, ... into out[t, j * BN + i] (block j of
    this rank); _pk_index_scores' per-block arithmetic over H heads. Head h's query row is
    q + t * Q_ROW + (h // HR) * Q_GROUP + (h % HR) * 128, its weight likewise in w (``mu_reindex.query_heads``).
    The row's P = num_programs(1) programs stride over its live blocks (j = part, part + P, ...: the blocks whose
    first position is before the row's end, at most SHARD_BLOCKS), so live work spreads over every program whatever
    the row's length; programs past the live blocks only read the row's coordinates.
    A valid row without a request (token_req < 0: padding under the Step contract) reads no keys, but the
    selection ranks its (position + 1) // RATIO slots like any valid row's (it reads ``valid`` and ``positions``,
    not token_req): those slots are set to -inf (the dead-slot value of ``mu_reindex.candidate_scores``) in a
    loop of their own, so no slot the selection reads is left unwritten. ProviderOne's Step builders give every
    row a request (decode-graph padding rows are position 0 of the scratch slot: no slot to rank), so the fill
    loop runs no iteration in serving."""
    t, part = tl.program_id(0), tl.program_id(1)
    r = tl.load(token_req + t).to(tl.int64)
    position = tl.load(positions + t).to(tl.int64)
    valid = tl.load(valid_tokens + t) != 0
    end = tl.where(valid & (r >= 0), (position + 1) // RATIO, 0)
    unowned = tl.where(valid & (r < 0), (position + 1) // RATIO, 0)
    unowned_blocks = tl.minimum(tl.maximum(unowned - RANK * BN_ + WORLD_ * BN_ - 1, 0) // (WORLD_ * BN_), SHARD_BLOCKS)
    for j in range(part, unowned_blocks, tl.num_programs(1)):
        n = (j * WORLD_ + RANK) * BN_ + tl.arange(0, BN_)
        tl.store(out + t.to(tl.int64) * N_OUT + j * BN_ + tl.arange(0, BN_),
                 tl.full((BN_,), float("-inf"), tl.float16), n < unowned)
    ROWS: tl.constexpr = BLOCK_SIZE // RATIO
    # live blocks j: (j * WORLD + RANK) * BN < end, j < SHARD_BLOCKS
    blocks = tl.minimum(tl.maximum(end - RANK * BN_ + WORLD_ * BN_ - 1, 0) // (WORLD_ * BN_), SHARD_BLOCKS)
    for _ in range((part < blocks).to(tl.int32)):      # 0/1-trip loop around the dots (sm70 codegen, as upstream)
        h = tl.arange(0, H)
        d = tl.arange(0, 32)
        row = (t.to(tl.int64) * Q_ROW + (h // HR) * Q_GROUP + (h % HR) * 128)[:, None]
        qv0 = tl.load(q + row + d[None, :])
        qv1 = tl.load(q + row + 32 + d[None, :])
        qv2 = tl.load(q + row + 64 + d[None, :])
        qv3 = tl.load(q + row + 96 + d[None, :])
        wv = tl.load(w + t.to(tl.int64) * W_ROW + (h // HR) * W_GROUP + h % HR).to(tl.float32)
        for j in range(part, blocks, tl.num_programs(1)):
            n = (j * WORLD_ + RANK) * BN_ + tl.arange(0, BN_)
            inside = n < end
            page = tl.load(block_table + r * TABLE_STRIDE + n // ROWS, inside, -1).to(tl.int64)
            inside &= page >= 0
            base = cache + page * PAGE + OFFSET + (n % ROWS).to(tl.int64) * 68
            b16 = tl.arange(0, 16)
            acc = tl.zeros((H, BN_), tl.float32)
            for g in tl.static_range(4):
                qv = qv0 if g == 0 else (qv1 if g == 1 else (qv2 if g == 2 else qv3))
                byte = tl.load(base[:, None] + g * 16 + b16[None, :], inside[:, None], 0).to(tl.int32)
                lo = _e2m1_bits(byte & 7) | (((byte >> 3) & 1).to(tl.uint32) << 31)
                hi = _e2m1_bits((byte >> 4) & 7) | (((byte >> 7) & 1).to(tl.uint32) << 31)
                pair = tl.join(lo.to(tl.float32, bitcast=True), hi.to(tl.float32, bitcast=True))
                kv = tl.reshape(pair, (BN_, 32)).to(tl.float16)  # unscaled E2M1, exact
                piece = fma_dot(qv, tl.trans(kv))
                exponent = tl.load(base + 64 + g, inside, 127).to(tl.int32)
                acc += piece * (exponent << 23).to(tl.float32, bitcast=True)[None, :]
            score = tl.maximum(acc.to(tl.float16).to(tl.float32), 0.0)
            score = (score * wv[:, None]).to(tl.float16).to(tl.float32)
            total = tl.sum(score, 0)
            tl.store(out + t.to(tl.int64) * N_OUT + j * BN_ + tl.arange(0, BN_), total.to(tl.float16), n < end)


SHARD_WAVE = 16     # programs per SM a launch aims for (rows x programs per row)


def shard_programs(tokens, blocks, device):
    """Programs per row of ``_shard_scores``: one per key block of the shard while rows x blocks fit SHARD_WAVE
    programs per SM, else that many programs in all, each striding over the row's live blocks. The kernel holds one
    8-warp program per V100 SM (255 registers) and a block takes ~15 us, so long rows want many programs to even
    out the last wave, while programs past every row's live blocks still cost a launch slot each (measured
    2026-12-05, 8x V100 bench: 16 per SM beat 4 and 8 at 175K-640K positions and equalled them at 8K; one program per
    block of the 1M class was 2-3x slower at 8K)."""
    return max(1, min(blocks, triton.cdiv(SHARD_WAVE * multiprocessors(device), tokens)))


# ----------------------------------------------------------------------------------------------- mu_reindex
@jit(do_not_specialize=["N_OUT", "TABLE_STRIDE", "CAND_STRIDE", "CAND_STEP", "Q_ROW", "Q_GROUP", "W_ROW", "W_GROUP"])
def _rx_scores(
    q,
    w,
    cache,
    block_table,
    positions,
    valid_tokens,
    token_req,
    cand,
    out,
    N_OUT,
    TABLE_STRIDE,
    CAND_STRIDE,
    CAND_STEP,
    Q_ROW,
    Q_GROUP,
    W_ROW,
    W_GROUP,
    PAGE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    OFFSET: tl.constexpr,
    H: tl.constexpr,
    HB: tl.constexpr,
    HR: tl.constexpr,
    BN: tl.constexpr,
    CB: tl.constexpr,
    FILL: tl.constexpr,
):
    """Reindex scores of token t at its candidate slots j: position cand[t, (j // CB) * CAND_STEP]
    * CB + j % CB. Per key block: local_mu_packed._pk_index_scores' arithmetic
    verbatim (unscaled E2M1 FP16 keys, one dot per 32-group, FP32 power-of-two
    scaling, FP16 round, ReLU, x weight, FP16 round, head sum, FP16 store).
    ProviderOne: head h's query row is q + t * Q_ROW + (h // HR) * Q_GROUP + (h % HR) * 128 (its weight likewise
    in w), so the all-gathered per-rank head groups are read in place; FILL stores -inf at every slot the
    scores do not cover (dead slots and dead rows) instead of leaving it unset. One program per BN slots; a
    tile without a covered slot skips the dots (2026-12-05; the covered slots' arithmetic is unchanged)."""
    t, part = tl.program_id(0), tl.program_id(1)
    r = tl.load(token_req + t).to(tl.int64)
    position = tl.load(positions + t).to(tl.int64)
    live = (tl.load(valid_tokens + t) != 0) & (r >= 0)
    end = tl.where(live, (position + 1) // RATIO, 0)
    ROWS: tl.constexpr = BLOCK_SIZE // RATIO
    j = part * BN + tl.arange(0, BN)
    blk = tl.load(cand + t.to(tl.int64) * CAND_STRIDE + (j // CB).to(tl.int64) * CAND_STEP, j < N_OUT, -1).to(tl.int64)
    n = blk * CB + j % CB
    inside = (blk >= 0) & (n < end)
    page = tl.load(
        block_table + r * TABLE_STRIDE + n // ROWS, inside, -1
    ).to(tl.int64)
    inside &= page >= 0
    covered = tl.max(inside.to(tl.int32), 0)
    # 0/1-trip loop instead of a branch around the dots (sm70 codegen).
    for _ in range(covered):
        h = tl.arange(0, HB)
        d = tl.arange(0, 32)
        head = (h < H)[:, None]
        row = (t.to(tl.int64) * Q_ROW + (h // HR) * Q_GROUP + (h % HR) * 128)[:, None]
        qv0 = tl.load(q + row + d[None, :], head, 0.0)
        qv1 = tl.load(q + row + 32 + d[None, :], head, 0.0)
        qv2 = tl.load(q + row + 64 + d[None, :], head, 0.0)
        qv3 = tl.load(q + row + 96 + d[None, :], head, 0.0)
        wv = tl.load(w + t.to(tl.int64) * W_ROW + (h // HR) * W_GROUP + h % HR, h < H, 0.0).to(tl.float32)
        base = cache + page * PAGE + OFFSET + (n % ROWS).to(tl.int64) * 68
        b16 = tl.arange(0, 16)
        acc = tl.zeros((HB, BN), tl.float32)
        for g in tl.static_range(4):
            qv = qv0 if g == 0 else (qv1 if g == 1 else (qv2 if g == 2 else qv3))
            byte = tl.load(
                base[:, None] + g * 16 + b16[None, :], inside[:, None], 0
            ).to(tl.int32)
            lo = _e2m1_bits(byte & 7) | (((byte >> 3) & 1).to(tl.uint32) << 31)
            hi = _e2m1_bits((byte >> 4) & 7) | (((byte >> 7) & 1).to(tl.uint32) << 31)
            pair = tl.join(
                lo.to(tl.float32, bitcast=True), hi.to(tl.float32, bitcast=True)
            )
            kv = tl.reshape(pair, (BN, 32)).to(tl.float16)  # unscaled E2M1, exact
            piece = fma_dot(qv, tl.trans(kv))
            exponent = tl.load(base + 64 + g, inside, 127).to(tl.int32)
            acc += piece * (exponent << 23).to(tl.float32, bitcast=True)[None, :]
        score = tl.maximum(acc.to(tl.float16).to(tl.float32), 0.0)
        score = (score * wv[:, None]).to(tl.float16).to(tl.float32)
        total = tl.sum(tl.where(head, score, 0.0), 0)
        # FP16 out: the overlay's FP16 store; FP32 out (TP8): the unrounded head sum (see mu_packed).
        if FILL:
            tl.store(out + t.to(tl.int64) * N_OUT + j,
                     tl.where(inside, total, float("-inf")).to(out.dtype.element_ty), j < N_OUT)
        else:
            tl.store(out + t.to(tl.int64) * N_OUT + j, total.to(out.dtype.element_ty), inside)
    if FILL:
        for _ in range(1 - covered):
            tl.store(out + t.to(tl.int64) * N_OUT + j,
                     tl.full((BN,), float("-inf"), tl.float32).to(out.dtype.element_ty), j < N_OUT)


def _heads(q, w):
    """The launch's strides of ``mu_reindex.query_heads``' operands: q [T, G, per, 128], w [T, G, per]."""
    return q.stride(0), q.stride(1), w.stride(0), w.stride(1)


def shard(q, w, cache, table, positions, valid, token_req, out, *, ratio, block_size, offset, rank):
    tokens, part = out.shape
    if tokens:
        _shard_scores[(tokens, shard_programs(tokens, part // BN, out.device))](
            q, w, cache, table, positions, valid, token_req, out, out.stride(0), part // BN, table.stride(0), rank,
            *_heads(q, w), PAGE=cache.shape[1], BLOCK_SIZE=block_size, RATIO=ratio, OFFSET=offset, H=HEADS,
            HR=q.shape[2], BN_=BN, WORLD_=WORLD, num_warps=8)
    return out


def candidates(q, w, cache, table, positions, valid, token_req, cand, out, *, ratio, block_size, offset, block):
    tokens, width = out.shape
    if tokens:
        _rx_scores[(tokens, triton.cdiv(width, BN))](
            q, w, cache, table, positions, valid, token_req, cand, out, out.stride(0), table.stride(0),
            cand.stride(0), cand.stride(1), *_heads(q, w), PAGE=cache.shape[1], BLOCK_SIZE=block_size, RATIO=ratio,
            OFFSET=offset, H=HEADS, HB=HEADS, HR=q.shape[2], BN=BN, CB=block, FILL=True, num_warps=8)
    return out


def install():
    """Put these kernels in the extension's place (the CPU interpreter)."""
    from providerone.cuda.sm70 import ds41_index_scores

    ds41_index_scores.shard, ds41_index_scores.candidates = shard, candidates
