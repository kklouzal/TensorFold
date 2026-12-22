"""Batched DSpark Markov greedy steps over a vocabulary shard (TP8: the target head's rows of this rank).

One step for B requests: ``value[b, v] = logits[b, v] + W_bf16[v] . embed(prev_b)`` over this rank's rows v, the
local maximum with its lowest index (block maxima, then one reduce), then the ranks' (maximum, global index) pairs
are all-gathered and the first rank holding the global maximum gives the token: exactly ``argmax`` of the
concatenated row (shards are contiguous in rank order; lowest index on ties), as upstream ``MarkovGreedy``
(1Cat-vLLM 4d57473d ``vllm/models/deepseek_v41/markov_fused.py``), whose per-row bias arithmetic (BF16 bits shifted
to FP32, ``tl.sum`` over the 256 rank columns) is kept verbatim. Graph-capturable (no host reads).
"""

from __future__ import annotations

import torch

from tensorfold.cuda.device_sampling import _mix64  # the seeded draw hash, one definition

from .kernels.triton_utils import jit, tl, triton

ROWS = 128
CONFIDENCE_CHUNK = 512


@jit
def _markov_rows(weight, embed, prev, prev_stride, logits, stride, best_val, best_idx, V: tl.constexpr,
                 K: tl.constexpr, ROWS: tl.constexpr, BLOCKS: tl.constexpr):
    b, pid = tl.program_id(0), tl.program_id(1)     # request-major grid (ShardedMarkov.local_packet)
    v = pid * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, K)
    valid = v < V
    raw = tl.load(weight + v[:, None] * K + k[None, :], valid[:, None], 0)
    w = (raw.to(tl.int32) << 16).to(tl.float32, bitcast=True)
    row = tl.load(prev + b * prev_stride)
    e = (tl.load(embed + row * K + k).to(tl.int32) << 16).to(tl.float32, bitcast=True)   # BF16 bits (SM70)
    bias = tl.sum(w * e[None, :], 1)
    value = tl.where(valid, tl.load(logits + b * stride + v, valid, float("-inf")) + bias, float("-inf"))
    m = tl.max(value, 0)
    idx = tl.min(tl.where(value == m, v, 2147483647), 0)
    tl.store(best_val + b * BLOCKS + pid, m)
    tl.store(best_idx + b * BLOCKS + pid, idx)


@jit(do_not_specialize=["offset"])
def _markov_rows_keyed(weight, embed, prev, prev_stride, logits, stride, best_val, best_idx, seeds, inverse,
                       positions, offset, first, V: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
                       BLOCKS: tl.constexpr):
    """``_markov_rows`` scoring ``value * inverse + Gumbel(uniform(seed, position + offset, global id))`` for rows
    with a positive inverse temperature (the target sampler's keyed noise at this draft row's position); others keep
    ``value``, so greedy rows choose exactly as ``_markov_rows``."""
    b, pid = tl.program_id(0), tl.program_id(1)
    v = pid * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, K)
    valid = v < V
    raw = tl.load(weight + v[:, None] * K + k[None, :], valid[:, None], 0)
    w = (raw.to(tl.int32) << 16).to(tl.float32, bitcast=True)
    row = tl.load(prev + b * prev_stride)
    e = (tl.load(embed + row * K + k).to(tl.int32) << 16).to(tl.float32, bitcast=True)   # BF16 bits (SM70)
    bias = tl.sum(w * e[None, :], 1)
    value = tl.where(valid, tl.load(logits + b * stride + v, valid, float("-inf")) + bias, float("-inf"))
    inv = tl.load(inverse + b)
    seed = tl.load(seeds + b).to(tl.uint64, bitcast=True)
    pos = (tl.load(positions + b) + offset).to(tl.uint64, bitcast=True)
    x = _mix64(seed + 0x9E3779B97F4A7C15)
    x = _mix64(x ^ (pos * 0xD1B54A32D192ED03))
    x = _mix64(x ^ (v + first).to(tl.uint64))
    u = (x >> 12).to(tl.float64) * (2.0 ** -52) + (2.0 ** -53)
    noisy = (value.to(tl.float64) * inv - tl.log(-tl.log(u))).to(tl.float32)
    value = tl.where(inv > 0, tl.where(valid, noisy, float("-inf")), value)
    m = tl.max(value, 0)
    idx = tl.min(tl.where(value == m, v, 2147483647), 0)
    tl.store(best_val + b * BLOCKS + pid, m)
    tl.store(best_idx + b * BLOCKS + pid, idx)


@jit
def _confidence_rows(hidden, weight, embed, anchors, tokens, token_stride, packet, WORDS: tl.constexpr,
                     ROWS: tl.constexpr, D: tl.constexpr, K: tl.constexpr, CHUNK: tl.constexpr):
    """Draft row j's confidence logit for request b into ``packet[b, 2 + j]``: DeepSeek's DSparkConfidenceHead,
    ``weight . cat(h_j, embed(prev_j))`` in FP32 without a bias, over the unnormalized block output ``h_j`` and the
    Markov embedding of the token before the draft (the anchor for j = 0)."""
    b, j = tl.program_id(0), tl.program_id(1)
    row = hidden + (b * ROWS + j) * D
    c = tl.arange(0, CHUNK)
    total = 0.0
    for at in range(0, D, CHUNK):
        total += tl.sum(tl.load(row + at + c) * tl.load(weight + at + c), 0)
    prev = tl.load(anchors + b)
    if j > 0:
        prev = tl.load(tokens + b * token_stride + j - 1)
    k = tl.arange(0, K)
    e = (tl.load(embed + prev * K + k).to(tl.int32) << 16).to(tl.float32, bitcast=True)     # BF16 bits (SM70)
    total += tl.sum(e * tl.load(weight + D + k), 0)
    tl.store(packet + b * WORDS + 2 + j, total)


@jit
def _confidence_streams(residual, pre, weight, embed, anchors, tokens, token_stride, packet, WORDS: tl.constexpr,
                        ROWS: tl.constexpr, D: tl.constexpr, K: tl.constexpr, CHUNK: tl.constexpr):
    """``_confidence_rows`` of ``h_j`` = the pre-weighted sum of the residual's four streams."""
    b, j = tl.program_id(0), tl.program_id(1)
    row = b * ROWS + j
    s = tl.arange(0, 4)[:, None]
    c = tl.arange(0, CHUNK)[None, :]
    mix = tl.load(pre + row * 4 + s)
    total = 0.0
    for at in range(0, D, CHUNK):
        total += tl.sum(tl.sum(tl.load(residual + (row * 4 + s) * D + at + c) * mix, 0)
                        * tl.load(weight + at + tl.arange(0, CHUNK)), 0)
    prev = tl.load(anchors + b)
    if j > 0:
        prev = tl.load(tokens + b * token_stride + j - 1)
    k = tl.arange(0, K)
    e = (tl.load(embed + prev * K + k).to(tl.int32) << 16).to(tl.float32, bitcast=True)     # BF16 bits (SM70)
    total += tl.sum(e * tl.load(weight + D + k), 0)
    tl.store(packet + b * WORDS + 2 + j, total)


@jit
def _markov_local(best_val, best_idx, first, packet, V: tl.constexpr, BLOCKS: tl.constexpr, PB: tl.constexpr,
                  WORDS: tl.constexpr):
    b = tl.program_id(0)
    i = tl.arange(0, PB)
    valid = i < BLOCKS
    val = tl.load(best_val + b * BLOCKS + i, valid, float("-inf"))
    idx = tl.load(best_idx + b * BLOCKS + i, valid, 2147483647)
    m = tl.max(val, 0)
    token = tl.min(tl.where(val == m, idx, 2147483647), 0)
    # Only NaN scores leave no row of the shard equal to the maximum (a GPU's maximum skips NaN: the last tile's padding
    # rows match then). The shard's first token stands in: the next draft step and the verify frame read embedding rows
    # at this id, and the target verifies the draft like any other.
    token = tl.where(token < V, token, 0)
    tl.store(packet + b * WORDS, m)
    tl.store(packet + b * WORDS + 1, (token + first).to(tl.float32))     # global ids < 2^24: exact in FP32


@jit
def _markov_tp8(every, tokens, out_stride, B: tl.constexpr, WORDS: tl.constexpr):
    b = tl.program_id(0)
    rank = tl.arange(0, 8)
    value = tl.load(every + WORDS * (rank * B + b))
    nan = value != value
    maximum = tl.max(tl.where(nan, float("-inf"), value), 0)
    first = tl.min(tl.where(value == maximum, rank, 8), 0)
    # Torch max propagates NaN, so the old equality mask is all false and
    # its argmax selects rank zero, even when the NaN belongs to another rank.
    owner = tl.where(tl.sum(nan.to(tl.int32), 0) != 0, 0, first)
    token = tl.load(every + WORDS * (owner * B + b) + 1)
    tl.store(tokens + b * out_stride, token.to(tl.int64))


def merge_rank_major(every, out=None):
    """Select one int64 ID per request from contiguous FP32 [8, B, 2 or more] packets, whose first two words are the
    (maximum, global ID) (into ``out`` int64 [B], any stride)."""
    b = every.shape[1]
    tokens = torch.empty(b, dtype=torch.int64, device=every.device) if out is None else out
    _markov_tp8[(b,)](every, tokens, tokens.stride(0), B=b, WORDS=every.shape[2], num_warps=1)
    return tokens


class ShardedMarkov:
    """Greedy Markov steps per shard. For TP8, gather [B, 2] packets into contiguous [8, B, 2]."""

    def __init__(self, weight_bf16, embed_bf16, first: int, gather_rank_major, world: int):
        self.weight = weight_bf16.contiguous().view(torch.int16)
        # BF16 bits as int16: SM70 PTX has no BF16 conversion, so kernels widen by a 16-bit shift (exact)
        self.embed = embed_bf16.contiguous().view(torch.int16)
        self.vocab, self.rank = self.weight.shape
        self.first, self.gather_rank_major, self.world = first, gather_rank_major, world
        self.blocks = triton.cdiv(self.vocab, ROWS)

    def local_packet(self, logits, prev, noise=None, offset=0, extra=0):
        """This rank's FP32 [B, 2] (local maximum, its lowest global index) of logits FP32 [B, V_local] (row stride
        ``logits.stride(0)``) plus the Markov bias of prev int64 [B] (any stride; the kernels read its embedding
        rows). ``noise``: (seeds int64 [B], inverse temperatures FP64 [B], positions int64 [B]): rows with a positive
        inverse take the keyed Gumbel maximum at position + ``offset``. ``extra``: unwritten words after the two."""
        b = prev.shape[0]
        dev = logits.device
        best_val = torch.empty(b, self.blocks, dtype=torch.float32, device=dev)
        best_idx = torch.empty(b, self.blocks, dtype=torch.int32, device=dev)
        # Request-major grid: a weight tile's programs for every request launch together and share its L2 lines
        # (each program is unchanged, so are the bits). One V100, L2 flushed between calls, keyed rows, us per call,
        # block- vs request-major: B2 22.0 vs 21.0, B4 33.4 vs 25.3, B8 56 vs 44, B12 79 vs 63 (B1 equal; mk_bench
        # 2026-12-21). A loop over the requests inside one program was no faster (B8 47, B12 61; B1 22.4).
        if noise is None:
            _markov_rows[(b, self.blocks)](self.weight, self.embed, prev, prev.stride(0), logits, logits.stride(0),
                                           best_val, best_idx, V=self.vocab, K=self.rank, ROWS=ROWS,
                                           BLOCKS=self.blocks, num_warps=4)
        else:
            seeds, inverse, positions = noise
            _markov_rows_keyed[(b, self.blocks)](self.weight, self.embed, prev, prev.stride(0), logits,
                                                 logits.stride(0), best_val, best_idx, seeds, inverse, positions,
                                                 offset, self.first, V=self.vocab, K=self.rank, ROWS=ROWS,
                                                 BLOCKS=self.blocks, num_warps=4)
        packet = torch.empty(b, 2 + extra, dtype=torch.float32, device=dev)
        _markov_local[(b,)](best_val, best_idx, self.first, packet, V=self.vocab, BLOCKS=self.blocks,
                            PB=triton.next_power_of_2(self.blocks), WORDS=2 + extra, num_warps=4)
        return packet

    def step(self, logits, prev, noise=None, offset=0, out=None):
        """logits FP32 [B, V_local], prev int64 [B] -> int64 [B] tokens (identical on every rank), written into
        ``out`` (int64 [B], any stride) when given."""
        packet = self.local_packet(logits, prev, noise, offset)
        if self.world == 1:
            return packet[:, 1].long() if out is None else out.copy_(packet[:, 1])
        return merge_rank_major(self.gather_rank_major(packet), out)

    def last_step(self, logits, prev, noise, offset, out, hidden, weight, anchors, tokens, pre=None):
        """``step`` for a block's last draft row, whose gather also carries the block's confidence logits (one more
        launch, no more collectives): -> FP32 [B, rows], a view of rank 0's on every rank, so a choice made from them
        is the same everywhere. ``hidden``: FP32 [B * BLOCK, D] (``DSparkHead.forward``), or with ``pre`` FP32
        [B * BLOCK, 4] the residual [B * BLOCK, 4, D] whose pre-weighted sum that is; ``weight``: FP32 [1, D + K];
        ``tokens``: int64 [B, rows], whose earlier columns hold the drafts before this one."""
        b, rows = tokens.shape
        width = hidden.shape[-1]
        if (hidden.dtype != torch.float32 or not hidden.is_contiguous() or weight.dtype != torch.float32
                or weight.shape != (1, width + self.rank) or width % CONFIDENCE_CHUNK or tokens.stride(1) != 1
                or not anchors.is_contiguous()):
            raise ValueError("DSpark confidences need the contiguous FP32 block output and their head")
        packet = self.local_packet(logits, prev, noise, offset, extra=rows)
        kernel, operands = (_confidence_rows, (hidden,)) if pre is None else (_confidence_streams, (hidden, pre))
        kernel[(b, rows)](*operands, weight, self.embed, anchors, tokens, tokens.stride(0), packet, WORDS=2 + rows,
                          ROWS=hidden.shape[0] // b, D=width, K=self.rank, CHUNK=CONFIDENCE_CHUNK, num_warps=4)
        if self.world == 1:
            out.copy_(packet[:, 1])
            return packet[:, 2:]
        every = self.gather_rank_major(packet)
        merge_rank_major(every, out)
        return every[0, :, 2:]

    def bias(self, prev):
        """FP32 [B, V_local] Markov bias rows of prev int64 [B] (the sampling path)."""
        rows = torch.index_select(self.embed, 0, prev).contiguous()
        out = torch.empty(rows.shape[0], self.vocab, dtype=torch.float32, device=rows.device)
        if rows.shape[0]:
            _markov_bias_bits[(self.blocks, rows.shape[0])](self.weight, rows, out, V=self.vocab, K=self.rank,
                                                            ROWS=ROWS, num_warps=4)
        return out


@jit
def _markov_bias_bits(weight, embed_rows, out, V: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr):
    """upstream ``_markov_bias`` with BF16-bit embedding rows."""
    pid, n = tl.program_id(0), tl.program_id(1)
    v = pid * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, K)
    valid = v < V
    raw = tl.load(weight + v[:, None] * K + k[None, :], valid[:, None], 0)
    w = (raw.to(tl.int32) << 16).to(tl.float32, bitcast=True)
    e = (tl.load(embed_rows + n * K + k).to(tl.int32) << 16).to(tl.float32, bitcast=True)
    tl.store(out + n * V + v, tl.sum(w * e[None, :], 1), valid)
