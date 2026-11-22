"""Rank-split raw Engram rows must decode to the original FP16 values."""
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.engram import HEADS, HostEngram, ROW_BYTES, ROW_VALUES
from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET

DEVICE = 'cpu' if INTERPRET else 'cuda'
pytestmark = pytest.mark.skipif(not INTERPRET and not torch.cuda.is_available(), reason='CUDA or Triton interpreter')


def build(rows, seed, device):
    rng = torch.Generator(device=device).manual_seed(seed)
    table = torch.randint(0, 256, (sum(rows), 8, 18), generator=rng, device=device, dtype=torch.uint8)
    scales = torch.tensor([0.0, -0.0, 0.125, -0.25, 2**-24, -2**-24, 1.5, 1.0], dtype=torch.float16, device=device)
    table[:, :, :2] = scales.view(torch.uint8).reshape(1, 8, 2)
    return table.view(sum(rows), ROW_BYTES)


@pytest.mark.parametrize('rank,tokens', [(0, 9), (7, 19)])
@pytest.mark.parametrize('channel', [0, 1])
def test_packed_lookup_bitwise_equal(rank, tokens, channel):
    rows = (17, 19)
    table = build(rows, 43, DEVICE)
    engram = object.__new__(HostEngram)
    engram.rows, engram.pointer = rows, table
    size = -(-tokens // 8)
    hashes = torch.arange(tokens * 2 * HEADS, dtype=torch.int64, device=DEVICE).reshape(tokens, 2, HEADS)
    hashes %= max(rows) + 2
    hashes[0, :, 0] = -1
    ids = torch.full((size * 8, HEADS), -1, dtype=torch.int64, device=DEVICE)
    ids[:tokens] = hashes[:, channel]
    valid = (ids >= 0) & (ids < rows[channel])
    base = rows[0] if channel else 0
    expected_wire = torch.where(valid.unsqueeze(-1), table[ids.clamp(0, rows[channel] - 1) + base], 0)
    expected_wire = expected_wire.reshape(8, size, HEADS, ROW_BYTES)

    def gather(send, recv):
        assert send.data_ptr() == recv[rank].data_ptr()
        assert torch.equal(send, expected_wire[rank])
        recv.copy_(expected_wire)

    standard = torch.empty((tokens, HEADS * ROW_VALUES), dtype=torch.float16, device=DEVICE)
    trial = torch.empty_like(standard)
    engram.lookup(hashes, channel, standard)
    engram.lookup(hashes, channel, trial, comm=SimpleNamespace(world=8, rank=rank, all_gather=gather))
    assert torch.equal(standard.view(torch.int16), trial.view(torch.int16))
