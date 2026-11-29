"""Isolated bounded gather of the TP8 RotorQuant publisher's two shortlists.

Inputs are existing rank-local K4 FP16 scores in every-eighth 64-key chunk
order. Token records have true global IDs. Block records encode local IDs
because eight-key blocks fit wholly inside one chunk. Both carry the exact
ordered FP16 score key and use a zero sentinel outside the legal key space.
The two offers share one byte all-gather, with no full score reorder.
"""

import torch

from . import mu_topk
from .index_shard import BN, WORLD
from .index_topk import _orderable, index_topk_parallel, segment_workspace
from .triton_utils import jit, tl, triton

_BLOCK = 8
_TOKENS = 512
_BLOCKS = 2048
_GLOBAL_BITS = 20
_BLOCK_LOCAL_BITS = 14
_PAD = 1 << _GLOBAL_BITS


@jit
def _positions(positions, valid, token_positions, block_positions, WIDTH: tl.constexpr, RANK: tl.constexpr,
               UNIT: tl.constexpr, WORLD_: tl.constexpr, GROUP: tl.constexpr):
    row = tl.program_id(0)
    visible = tl.load(positions + row).to(tl.int32) + 1
    n = tl.where(tl.load(valid + row), tl.minimum(tl.maximum(visible, 0), WIDTH), 0)
    chunk = UNIT * WORLD_
    local = n // chunk * UNIT + tl.minimum(UNIT, tl.maximum(0, n % chunk - RANK * UNIT))
    tl.store(token_positions + row, local - 1)
    tl.store(block_positions + row, (local + GROUP - 1) // GROUP - 1)


@jit
def _block_scores(scores, positions, local_positions, out, WIDTH: tl.constexpr, PART: tl.constexpr,
                  RANK: tl.constexpr, UNIT_B: tl.constexpr, WORLD_: tl.constexpr, GROUP: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1) * TILE + tl.arange(0, TILE)
    offset = block[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    local = tl.load(local_positions + row) + 1
    values = tl.load(scores + row * PART + offset, (offset < PART) & (offset < local), float("-inf"))
    # Preserve the native publisher's FP16 inputs, axis, tile and max.
    value = tl.max(values, axis=1)
    absolute = (block // UNIT_B * WORLD_ + RANK) * UNIT_B + block % UNIT_B
    n = tl.minimum(tl.load(positions + row).to(tl.int32) + 1, WIDTH)
    value = tl.where((block * GROUP < local) & (absolute == (n - 1) // GROUP), float("inf"), value)
    tl.store(out + row * (PART // GROUP) + block, value, block < PART // GROUP)


@jit
def _pack(scores, chosen, offer, OFFER_STRIDE: tl.constexpr, SCORE_STRIDE: tl.constexpr,
          QUOTA: tl.constexpr, RANK: tl.constexpr, UNIT: tl.constexpr, WORLD_: tl.constexpr,
          LOCAL_ID: tl.constexpr, ID_BITS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1) * TILE + tl.arange(0, TILE)
    local = tl.load(chosen + row * QUOTA + i, i < QUOTA, -1)
    value = tl.load(scores + row * SCORE_STRIDE + local, local >= 0, 0)
    score_key = _orderable(value)
    position = local if LOCAL_ID else (local // UNIT * WORLD_ + RANK) * UNIT + local % UNIT
    key = ((score_key.to(tl.int64) << ID_BITS) | (((1 << ID_BITS) - 1) - position)) + 1
    tl.store(offer + row * OFFER_STRIDE + i, tl.where(local >= 0, key, 0), i < QUOTA)


@jit
def _unpack(offers, keys, ROWS: tl.constexpr, OFFER_STRIDE: tl.constexpr, QUOTA: tl.constexpr,
            UNIT: tl.constexpr, WORLD_: tl.constexpr, LOCAL_ID: tl.constexpr, LOCAL_BITS: tl.constexpr,
            GLOBAL_BITS: tl.constexpr, KEY_STRIDE: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1) * TILE + tl.arange(0, TILE)
    rank, entry = i // QUOTA, i % QUOTA
    key = tl.load(offers + (rank * ROWS + row) * OFFER_STRIDE + entry, rank < WORLD_, 0).to(tl.int64)
    if LOCAL_ID:
        data = tl.maximum(key - 1, 0)
        local = ((1 << LOCAL_BITS) - 1) - (data & ((1 << LOCAL_BITS) - 1))
        absolute = (local // UNIT * WORLD_ + rank) * UNIT + local % UNIT
        score_key = data >> LOCAL_BITS
        key = tl.where(key != 0, ((score_key << GLOBAL_BITS) | (((1 << GLOBAL_BITS) - 1) - absolute)) + 1, 0)
    tl.store(keys + row * KEY_STRIDE + i, key, rank < WORLD_)


@jit
def _decode(keys, out, STRIDE: tl.constexpr, QUOTA: tl.constexpr, ID_BITS: tl.constexpr,
            PAD: tl.constexpr, TILE: tl.constexpr, RESTORE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1) * TILE + tl.arange(0, TILE)
    value = tl.load(keys + row * STRIDE + i, i < QUOTA, 0)
    if RESTORE:
        position = tl.where(value == PAD, -1, value)
    else:
        mask = (1 << ID_BITS) - 1
        position = tl.where(value != 0, mask - ((value - 1) & mask), PAD)
    tl.store(out + row * STRIDE + i, position, i < QUOTA)


class PublisherShortlist:
    """Explicit stream-ordered workspace for one isolated publisher component.

    A caller owns each workspace through its last enqueued use. Borrowed
    result views expire at the next merge. No buffer is shared across streams
    or ranks. This prototype excludes input score storage and PyTorch CUDA
    selection/sort internal scratch from its named ``nbytes``.
    """

    def __init__(self, rows, width, device):
        if (type(rows) is not int or not 1 <= rows <= 32 or type(width) is not int
                or not 32768 <= width <= 1 << _GLOBAL_BITS or width & (width - 1)):
            raise ValueError("publisher shortlist prototype requires 1..32 rows and W32K..W1M power-of-two width")
        self.rows, self.width, self.device = rows, width, torch.device(device)
        self.part = width // WORLD
        self.block_offers = min(self.part // _BLOCK, _BLOCKS)
        self.offer_bytes = _TOKENS * 8 + self.block_offers * 4
        self.key_stride = WORLD * max(_TOKENS, self.block_offers)

        def alloc(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=self.device)

        self.token_positions = alloc((rows,), torch.int64)
        self.block_positions = alloc((rows,), torch.int64)
        self.block_scores = alloc((rows, self.part // _BLOCK), torch.float16)
        self.token_local = alloc((rows, _TOKENS), torch.int32)
        self.block_local = alloc((rows, self.block_offers), torch.int32)
        self.send = alloc((rows, self.offer_bytes), torch.uint8)
        self.receive = alloc((WORLD, rows, self.offer_bytes), torch.uint8)
        self.keys = alloc((rows, self.key_stride), torch.int64)
        self.top_keys = alloc((rows, _BLOCKS), torch.int64)
        self.indices = alloc((rows, _BLOCKS), torch.int64)
        self.picks = alloc((rows, _BLOCKS), torch.int32)
        self.tokens = alloc((rows, _TOKENS), torch.int32)
        self.blocks = alloc((rows, _BLOCKS), torch.int32)
        self.seg = segment_workspace(rows, self.part, self.device) if self.part > mu_topk.SEG_MIN else ()

    @property
    def nbytes(self):
        persistent = (self.token_positions, self.block_positions, self.block_scores, self.token_local, self.block_local,
                      self.send, self.receive, self.keys, self.top_keys, self.indices, self.picks, self.tokens, self.blocks)
        return sum(tensor.nbytes for tensor in (*persistent, *self.seg))

    def prepare_offer(self, shard, positions, valid, rank):
        if (type(rank) is not int or not 0 <= rank < WORLD or shard.shape != (self.rows, self.part)
                or shard.device != self.device or shard.dtype != torch.float16 or not shard.is_contiguous()
                or positions.shape != (self.rows,) or positions.device != self.device or positions.dtype != torch.int64
                or not positions.is_contiguous() or valid.shape != positions.shape or valid.device != self.device
                or valid.dtype != torch.bool or not valid.is_contiguous()):
            raise ValueError("publisher requires a contiguous TP8 FP16 score shard and bound row coordinates")
        _positions[(self.rows,)](positions, valid, self.token_positions, self.block_positions,
                                 self.width, rank, BN, WORLD, _BLOCK, num_warps=1)
        _block_scores[(self.rows, triton.cdiv(self.block_scores.shape[1], 128))](
            shard, positions, self.token_positions, self.block_scores, self.width, self.part,
            rank, BN // _BLOCK, WORLD, _BLOCK, 128,
        )
        if self.seg:
            index_topk_parallel(self.token_local, shard, self.token_positions, valid, 1, _TOKENS, workspace=self.seg)
        else:
            mu_topk.topk(self.token_local, shard, self.token_positions, valid, 1, _TOKENS)
        mu_topk.topk(self.block_local, self.block_scores, self.block_positions, valid, 1, self.block_offers)
        self._pack(shard, self.token_local, self.send[:, :8 * _TOKENS].view(torch.int64), rank, local_id=False)
        self._pack(self.block_scores, self.block_local, self.send[:, 8 * _TOKENS:].view(torch.int32), rank,
                   local_id=True)
        return self.send

    def _pack(self, scores, chosen, offer, rank, *, local_id):
        quota = chosen.shape[1]
        _pack[(self.rows, triton.cdiv(quota, 128))](
            scores, chosen, offer, offer.stride(0), scores.stride(0), quota, rank, BN, WORLD,
            local_id, _BLOCK_LOCAL_BITS if local_id else _GLOBAL_BITS, 128, num_warps=4,
        )

    def _merge(self, offers, out, *, local_id):
        offered = offers.shape[-1]
        _unpack[(self.rows, triton.cdiv(WORLD * offered, 256))](
            offers, self.keys, self.rows, offers.stride(1), offered, BN // _BLOCK, WORLD,
            local_id, _BLOCK_LOCAL_BITS, _GLOBAL_BITS, self.key_stride, 256, num_warps=4,
        )
        k = out.shape[-1]
        top, scratch, picks = self.top_keys[:, :k], self.indices[:, :k], self.picks[:, :k]
        torch.topk(self.keys[:, :WORLD * offered], k, dim=1, sorted=False, out=(top, scratch))
        grid = (self.rows, triton.cdiv(k, 256))
        _decode[grid](top, picks, _BLOCKS, k, _GLOBAL_BITS, _PAD, 256, False, num_warps=4)
        torch.sort(picks, dim=1, out=(out, scratch))
        _decode[grid](out, out, k, k, _GLOBAL_BITS, _PAD, 256, True, num_warps=4)

    def merge(self):
        """Read the already populated rank-major receive storage in stream order."""
        self._merge(self.receive[..., :8 * _TOKENS].view(torch.int64), self.tokens, local_id=False)
        self._merge(self.receive[..., 8 * _TOKENS:].view(torch.int32), self.blocks, local_id=True)
        return self.tokens, self.blocks

    def select(self, shard, positions, valid, comm):
        if comm.world != WORLD or comm.device != self.device:
            raise ValueError("publisher shortlist requires the bound eight-position-rank communicator")
        send = self.prepare_offer(shard, positions, valid, comm.rank)
        comm.all_gather(send, self.receive)
        return self.merge()
