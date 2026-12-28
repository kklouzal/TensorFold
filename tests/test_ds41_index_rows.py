"""Which prompt chunks split their index scan over the ranks, and how (no kernels: ``tests/cuda/deepseek_v41`` has those)."""

from types import SimpleNamespace

import pytest
import torch

import tensorfold.families.deepseek_v4.cuda.kernels.attention_ops as ops

WORLD = 8


def test_every_chunk_length_splits_into_groups_that_hold_it():
    """A rank never waits for one with more than 32 rows a group, and an 8,192-row chunk keeps groups of 32."""
    for tokens in range(1, 8193):
        groups, group = ops.split_groups(tokens, WORLD)
        assert 1 <= group <= 32 and (groups - 1) * 256 < tokens <= groups * group * WORLD < tokens + groups * WORLD
    assert [ops.split_groups(n, WORLD) for n in (9, 65, 128, 129, 256, 257, 8192)] == [
        (1, 2), (1, 9), (1, 16), (1, 17), (1, 32), (2, 17), (32, 32)]


def test_the_ranking_scratch_grows_in_few_steps():
    """Chunks of every length up to 8,192 rows leave two sets of ``index_topk_rows``' scratch, not one for each row count."""
    from tensorfold.families.deepseek_v4.cuda.kernels import index_topk

    work = index_topk._RowsWork()
    for tokens in range(9, 8193):
        groups, group = ops.split_groups(tokens, WORLD)
        for rows in {groups * group % 1024} & set(range(1, ops.ROWS_MAX + 1)):
            segments = max(16, -(-4 * 80 // rows))            # ``rows_programs`` of the longest rows on 80 SMs
            row_hist, seg_hist, *_ = work.get("cpu", rows, min(128, segments))
            assert row_hist.numel() >= rows * 256 and seg_hist.numel() >= rows * min(128, segments) * 257
    assert len(work.sets) == 2


@pytest.mark.parametrize("rows,split", [(8, False), (9, True), (64, True), (128, True)])
def test_which_prompt_chunks_are_split(monkeypatch, rows, split):
    from tensorfold.families.deepseek_v4.cuda.kernels import mu_packed
    from tensorfold.families.deepseek_v4.cuda.target import DECODE_MAX

    assert ops.ROW_SPLIT_MIN == DECODE_MAX + 1       # no request of a step's ``prefill`` list is left out
    ways = []
    picks = lambda name: lambda q, *_, **__: (ways.append(name), torch.zeros(len(q), 512, dtype=torch.int32, device=q.device))[1]
    monkeypatch.setattr(mu_packed, "unpack_request_index", lambda *_, **__: None)
    monkeypatch.setattr(mu_packed, "select_rows_split", picks("rows"))
    monkeypatch.setattr(mu_packed, "select_compressed_positions", picks("heads"))
    query, weights = torch.empty(rows, 4, 128), torch.empty(rows, 4)
    mu_packed.select_positions(query, weights, torch.arange(rows),
                               SimpleNamespace(prefill=[(0, 0, rows, rows - 1)], valid=torch.ones(rows)), None,
                               [None], layout=None, source=2, ratio=2, width=4096, all_reduce=None, row_split=(0, WORLD, None))
    assert ways == ["rows" if split else "heads"]
