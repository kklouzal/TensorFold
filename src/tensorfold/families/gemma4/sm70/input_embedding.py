"""Private Gemma pipeline input shard and capture-stable stage-local packet."""

import torch
import triton
import triton.language as tl

from tensorfold.cuda.sm70.triton_options import COMPILER_OPTIONS


@triton.jit
def _pack_embedding(table, ids, packet, first: tl.constexpr, extent: tl.constexpr, width: tl.constexpr,
                    tile: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, tile)
    token = tl.load(ids + row)
    owned = (token >= first) & (token < first + extent)
    # Bound the subtraction even if a malformed signed ID reaches this private kernel.
    local = tl.where(owned, token, first) - first
    value = tl.load(table + local * width + col, mask=owned & (col < width), other=0)
    tl.store(packet + row * width + col, value, mask=col < width)


class ShardedInputEmbedding:
    """One stage's borrowed BF16 weight view and owned INT32 exchange rows."""

    def __init__(self, table, comm, extent, hidden, rows):
        if (comm.world != 4 or not 0 <= comm.rank < 4 or comm.device != table.device
                or table.device.type != "cuda" or table.dtype != torch.bfloat16
                or tuple(table.shape) != (extent, hidden) or not table.is_contiguous() or hidden % 2):
            raise ValueError("Gemma 4 sharded embedding requires exact local TP4 BF16 weights")
        self._sum = comm.all_reduce_int32
        self.first, self.extent, self.hidden = comm.rank * extent, extent, hidden
        # The table is borrowed from RankWeights. All graphs borrow the same
        # pre-sized packet and row IDs until they retire with the target.
        self.table = table.view(torch.int32)
        self.packet = torch.empty((rows, hidden // 2), dtype=torch.int32, device=table.device)
        self.row_ids = torch.arange(rows, dtype=torch.int64, device=table.device)

    def __call__(self, ids, ext, out, scale):
        """IDs come from the validated private cohort tape in the same order on every rank."""
        rows = ids.numel()
        if not 0 < rows <= self.row_ids.numel():
            raise ValueError("Gemma 4 sharded embedding exceeded its prepared rows")
        packet, words = self.packet[:rows], self.packet.shape[1]
        _pack_embedding[(rows,)](self.table, ids, packet, self.first, self.extent, words,
                                 triton.next_power_of_2(words), **COMPILER_OPTIONS)
        # One rank contributes each signed word and the others contribute zero.
        # The integer sum cannot overflow and preserves every BF16 bit. The
        # original embed kernel performs the same BF16-to-FP32 conversion and
        # scale on this stream before another forward may overwrite the packet.
        self._sum(packet)
        ext.embed(self.row_ids, rows, packet.view(torch.bfloat16), self.hidden, scale, out)
