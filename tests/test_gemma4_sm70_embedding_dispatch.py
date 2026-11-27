"""Host dispatch and capture-scratch contracts for the Gemma tied-table candidate."""

from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("gather_available,capacity,vocabulary,gather_rows", [
    (False, 256 << 10, 262144, 0),
    (True, 5631, 262144, 0),
    (True, 5632 * 4 + 128, 262144, 4),
    (True, 256 << 10, 262144, 16),
    (True, 256 << 10, 262152, 0),
])
def test_embedding_collective_uses_fixed_rank_major_receive_storage(
        monkeypatch, gather_available, capacity, vocabulary, gather_rows):
    torch = pytest.importorskip("torch")
    from tensorfold.families.gemma4.sm70 import target as module

    hidden, world = 2816, 8
    seen = []

    def all_gather(send, receive):
        assert send.dtype == receive.dtype == torch.int32
        assert send.is_contiguous() and receive.is_contiguous() and receive.numel() == world * send.numel()
        seen.append(("gather", receive.data_ptr()))

    def fused(ids, received, scale, out):
        rows = ids.numel()
        assert ids.dtype == torch.int64 and received.dtype == torch.bfloat16 and out.dtype == torch.float32
        assert received.is_contiguous() and received.shape == (world, rows, hidden)
        assert out.shape == (rows, hidden) and scale == 1.0
        seen.append(("fused", received.data_ptr()))

    def convert(sequence, rows, packet, width, scale, out):
        assert sequence.dtype == torch.int64 and packet.dtype == torch.bfloat16 and out.dtype == torch.float32
        assert width == hidden and packet.shape == out.shape == (rows, hidden) and scale == 1.0
        seen.append(("convert", rows))

    class Pack:
        def __getitem__(self, grid):
            def launch(table, ids, packet, rank, shard, words, tile, **_):
                assert grid == (ids.numel(),) and rank == 0 and shard == vocabulary // world
                assert table.dtype == packet.dtype == torch.int32
                assert packet.shape == (ids.numel(), hidden // 2) and words == hidden // 2 and tile >= words
                seen.append(("pack", ids.numel()))

            return launch

    def sum_int32(packet):
        assert packet.dtype == torch.int32
        seen.append(("sum", packet.shape[0]))

    weights = SimpleNamespace(rank=0, world=world, layers=(), head=torch.empty((1, hidden), dtype=torch.bfloat16),
        config=SimpleNamespace(vocab=vocabulary, hidden=hidden, layers=0, window=1024, head_dim=256, global_head_dim=512,
                               rope_theta=10000.0, global_rope_theta=10000.0, global_rotary_fraction=1.0))
    comm = SimpleNamespace(rank=0, world=world, small_gather=object() if gather_available else None,
                           small_gather_bytes=capacity, all_gather=all_gather, all_reduce_int32=sum_int32)
    monkeypatch.setattr(module, "extension", lambda: SimpleNamespace(embed=convert, _embed_gathered=fused))
    monkeypatch.setattr(module, "AllReduce", lambda _: None)
    monkeypatch.setattr(module, "Pool", lambda *_: None)
    monkeypatch.setattr(module, "_pack_embedding", Pack())
    target = module.Target(weights, comm, context=4096, slots=16)
    assert target._embedding_gather_rows == gather_rows
    receive = target._embedding_gathered
    if gather_rows:
        assert receive.numel() == world * gather_rows * (hidden // 2)
    else:
        assert receive is None

    # Warm the shared input packet as in the engine, then simulate smaller, mixed graph captures.
    target.embed_tokens(torch.arange(1024), torch.empty((1024, hidden)), 1.0)
    target.frozen = True
    for rows in (1, 4, 8, 16, 17):
        seen.clear()
        # Token 32768 belongs to rank 0 at vocabulary 262152, but rank 1 with 262144 rows.
        target.embed_tokens(torch.arange(32768, 32768 + rows), torch.empty((rows, hidden)), 1.0)
        if rows <= gather_rows:
            assert seen == [("pack", rows), ("gather", receive.data_ptr()), ("fused", receive.data_ptr())]
        else:
            assert seen == [("pack", rows), ("sum", rows), ("convert", rows)]
