"""tp_rows_triton.row_packet == tp_rows.compact_packet's torch expression bit for bit (first maximum, first NaN, ties
of -0.0/0.0 by column, +inf flag, all -inf rows, ties across the kernel's column blocks, a row stride). CUDA, or CPU
under TRITON_INTERPRET=1."""

import pytest
import torch

from tensorfold.cuda.triton_launch import INTERPRET

DEVICE = "cpu" if INTERPRET else "cuda"
pytestmark = pytest.mark.skipif(not INTERPRET and not torch.cuda.is_available(), reason="CUDA or TRITON_INTERPRET")


def _torch_packet(local, rank):
    values, index = local.max(dim=-1)
    bad = (torch.isnan(local) | torch.isposinf(local)).any(dim=-1)
    return torch.stack([values, (index + rank * local.shape[1]).float(), bad.float()], -1)


@pytest.mark.parametrize("n", [16160, 300, 4096, 8193])
def test_row_packet_is_the_torch_packet(n):
    from tensorfold.cuda.tp_rows_triton import row_packet

    g = torch.Generator().manual_seed(n)
    x = (torch.randn((10, n + 7), generator=g) * 3).half().float()       # FP16-rounded: many equal maxima
    x[1, 7] = float("nan"); x[1, 3] = float("nan")
    x[2, n // 2] = float("inf")
    x[3] = float("-inf")
    x[4] = 0.0; x[4, 1::2] = -0.0
    x[5, n - 1] = x[5].max() + 1
    x[6, 100] = float("nan"); x[6, 5] = float("inf")
    x[7, :] = -1.0; x[7, n - 1] = 2.0; x[7, 1] = 2.0                     # equal maxima in different column blocks
    x[8, :] = -0.0; x[8, n - 2] = 0.0
    x[9, n - 1] = float("nan")
    local = x.to(DEVICE)[:, :n]                                            # row stride n + 7
    got, want = row_packet(local, 5), _torch_packet(local, 5)
    assert torch.equal(got[:, 1:], want[:, 1:]), (got, want)
    nan = want[:, 0].isnan()
    assert torch.equal(got[:, 0].isnan(), nan)
    assert torch.equal(got[:, 0].view(torch.int32)[~nan], want[:, 0].view(torch.int32)[~nan])


def test_row_packet_writes_where_it_is_told():
    from tensorfold.cuda.tp_rows_triton import row_packet

    local = torch.randn(5, 700, device=DEVICE)
    whole = torch.full((7, 3), -9.0, device=DEVICE)
    assert row_packet(local, 2, whole[1:6]).data_ptr() == whole[1:].data_ptr()
    assert torch.equal(whole[1:6], _torch_packet(local, 2)) and bool((whole[[0, 6]] == -9.0).all())
    with pytest.raises(ValueError):
        row_packet(local, 2, whole)


@pytest.mark.parametrize("states", [0, 1, 3])
def test_status_words_are_the_status_row(states):
    from types import SimpleNamespace

    from tensorfold.families.deepseek_v4.cuda.dspark_graph import SpecShape, _status_words

    for values in ((0, 0, 0, 0), (3, 0, 7, 2), (0, 5, 5, 0), (1, 0, 0, 9), (-1, -2, -3, -4)):
        words = tuple(torch.tensor([v], dtype=torch.int32, device=DEVICE) for v in values[:1 + states])
        out = torch.full((5,), -9.0, device=DEVICE)
        _status_words[(1,)](*words, *(None,) * (3 - states), out[1:])
        assert out.tolist() == [-9.0, *SpecShape._status_row(SimpleNamespace(_status=words)).tolist(), -9.0]
