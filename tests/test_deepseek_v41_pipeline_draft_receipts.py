"""Host tests for the bounded PP2 Store publication and retirement authority."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from tensorfold.families.deepseek_v4.cuda.pipeline_commit import PipelineCommitReceipt
from tensorfold.families.deepseek_v4.cuda.pipeline_draft_receipts import PipelineDraftReceipts

from test_deepseek_v41_pipeline_dispatch import Store


def owners(store=None, timeout_s=1):
    store = Store() if store is None else store
    worlds = [SimpleNamespace(rank=rank, world=8, retired=False, store=store) for rank in range(8)]
    return worlds, [PipelineDraftReceipts(world, bytes(16), slots=1, vocabulary=64, timeout_s=timeout_s)
                    for world in worlds]


def submit_proposals(pool, peers, *, depth=5, command=b"slot generation 2, cursor 8192", rank7=None):
    proposed = tuple(range(1, depth + 1))
    return [pool.submit(peer.proposals, 0, command, slot=0, depth=depth, room=depth + 1,
                        local=(rank7 if rank == 7 and rank7 is not None else proposed) if rank >= 4 else None)
            for rank, peer in enumerate(peers)]


def test_stage_leader_verdict_and_actual_slot_commit_reap_bounded_keys():
    worlds, peers = owners()
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert [f.result() for f in submit_proposals(pool, peers)] == [(1, 2, 3, 4, 5)] * 8
        with pytest.raises(ValueError, match="pending proposal"):
            peers[0].verdict(1)
        results = [pool.submit(peer.verdict, 0, (1, 2, 41) if rank == 4 else None)
                   for rank, peer in enumerate(peers)]
        assert [f.result() for f in results] == [(1, 2, 41)] * 8
    assert len(worlds[0].store.values) == 2  # one proposal and one verdict, no secondary ACK keys
    with pytest.raises(ValueError, match="same-slot"):
        peers[4].retire(PipelineCommitReceipt(0, ((1, 3),)))
    with pytest.raises(ValueError, match="fenced commit"):
        peers[4].retire(PipelineCommitReceipt(0, ((0, 1),)))
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        peers[4].close()
    for peer in peers:
        peer.retire(PipelineCommitReceipt(0, ((0, 0),)))
    assert not worlds[0].store.values
    with pytest.raises(ValueError, match="next bounded command"):
        peers[0].proposals(0, b"stale", slot=0, depth=1, room=2)
    for peer in peers:
        peer.close()


def test_output_peer_disagreement_delivers_rejection_and_defers_aborted_cleanup():
    worlds, peers = owners()
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = submit_proposals(pool, peers, rank7=(1, 2, 3, 4, 7))
        for rank, f in enumerate(futures):
            match = "disagree" if rank == 4 else "leader rejected"
            with pytest.raises(ValueError, match=match):
                f.result()
    assert len(worlds[0].store.values) == 4
    for world, peer in zip(worlds, peers, strict=True):
        with pytest.raises(RuntimeError, match="aborted and fenced"):
            peer.close()
        world.retired, world.store = True, None
        peer.close()


def test_ambiguous_delivery_is_not_overwritten_by_rejection():
    class AmbiguousStore(Store):
        def set(self, key, value):
            super().set(key, value)
            if key.endswith("/1/result"):
                raise RuntimeError("delivered proposal followed by simulated transport failure")

    store = AmbiguousStore()
    worlds, peers = owners(store)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = submit_proposals(pool, peers, depth=1)
        for rank, f in enumerate(futures):
            if rank == 4:
                with pytest.raises(RuntimeError, match="delivered proposal"):
                    f.result()
            else:
                assert f.result() == (1,)
    with pytest.raises(RuntimeError, match="poisoned"):
        peers[4].verdict(0, (1,))
    assert len(store.values) == 1
    for world, peer in zip(worlds, peers, strict=True):
        world.retired, world.store = True, None
        peer.close()


def test_truncated_success_packet_never_becomes_a_verdict():
    class TruncatedStore(Store):
        def get(self, key):
            actual = super().get(key)
            return actual[:-1] if key.endswith("/1/result") else actual

    worlds, peers = owners(TruncatedStore())
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = submit_proposals(pool, peers, depth=2)
        for rank, f in enumerate(futures):
            if rank == 4:
                assert f.result() == (1, 2)
            else:
                with pytest.raises(ValueError, match="another command or phase"):
                    f.result()
    for world, peer in zip(worlds, peers, strict=True):
        world.retired, world.store = True, None
        peer.close()


def test_missing_output_peer_times_out_with_one_bounded_pending_frame():
    worlds, peers = owners(timeout_s=0.10)
    with ThreadPoolExecutor(max_workers=7) as pool:
        futures = submit_proposals(pool, peers[:7], depth=2)
        with pytest.raises(TimeoutError, match="timed out"):
            futures[4].result()
        for rank, future in enumerate(futures):
            if rank != 4:
                with pytest.raises((TimeoutError, ValueError)):
                    future.result()
    assert len(worlds[0].store.values) <= 3
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        peers[4].close()
    for world, peer in zip(worlds, peers, strict=True):
        world.retired, world.store = True, None
        peer.close()


def test_foreign_generation_command_cannot_use_the_leaders_proposal():
    worlds, peers = owners()
    with ThreadPoolExecutor(max_workers=8) as pool:
        local = pool.submit(peers[0].proposals, 0, b"stale generation", slot=0, depth=1, room=2)
        rest = [pool.submit(peer.proposals, 0, b"admitted generation", slot=0, depth=1, room=2,
                            local=(1,) if rank >= 4 else None) for rank, peer in enumerate(peers) if rank]
        with pytest.raises(ValueError, match="another command or phase"):
            local.result()
        assert [future.result() for future in rest] == [(1,)] * 7
    for world, peer in zip(worlds, peers, strict=True):
        world.retired, world.store = True, None
        peer.close()
