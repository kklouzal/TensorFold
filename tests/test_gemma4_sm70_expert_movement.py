"""Host fault and pairing cases for held packed expert movement."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Condition
from types import SimpleNamespace

import pytest
import torch

from tensorfold.cuda.expert_transfer import plan_expert_transfers
from tensorfold.families.gemma4.sm70.expert_movement import ExpertMover
from tests.gemma4_expert_movement_fixture import assert_placement, carrier_planes, placements, weights_for


class Exchange:
    """Complete a pair exchange before either rank can reuse its receive buffers."""

    def __init__(self, etp):
        self.etp = etp
        self.condition = Condition()
        self.pending = {}
        self.calls = [[] for _ in range(8)]
        self.scratch = {}

    def comm(self, rank):
        def exchange(sends, receives, peer):
            assert rank % self.etp == peer % self.etp
            assert len(sends) == len(receives) == 6
            assert [tensor.numel() for tensor in sends] == [tensor.numel() for tensor in receives]
            assert all(tensor.dtype == torch.uint8 and tensor.is_contiguous() for tensor in (*sends, *receives))
            addresses = [tensor.data_ptr() for tensor in receives]
            assert all(address + tensor.numel() == end for address, tensor, end in
                       zip(addresses[:-1], receives[:-1], addresses[1:], strict=True))
            peers = self.calls[rank]
            key = (min(rank, peer), max(rank, peer), peers.count(peer))
            peers.append(peer)
            with self.condition:
                assert self.scratch.setdefault(rank, addresses) == addresses
                pair = self.pending.setdefault(key, [])
                pair.append((sends, receives))
                if len(pair) == 2:
                    (left_s, left_r), (right_s, right_r) = pair
                    for lsrc, ldst, rsrc, rdst in zip(left_s, left_r, right_s, right_r, strict=True):
                        ldst.copy_(rsrc)
                        rdst.copy_(lsrc)
                    del self.pending[key]
                    self.condition.notify_all()
                elif not self.condition.wait_for(lambda: key not in self.pending, timeout=5):
                    raise TimeoutError(f"unmatched simulated exchange {key}")

        return SimpleNamespace(rank=rank, world=8, device=torch.device("cpu"), exchange=exchange,
                               check=lambda: None)


@pytest.mark.parametrize("etp", [1, 2, 4])
def test_move_cycles_preserve_all_carrier_bytes_and_restore_identity(etp):
    start, moved = placements(etp)
    network = Exchange(etp)
    weights = [weights_for(rank, etp, start, "cpu") for rank in range(8)]
    movers = [ExpertMover(rank_weights, network.comm(rank), etp=etp, placement=start)
              for rank, rank_weights in enumerate(weights)]
    addresses = [plane.data_ptr() for rank in weights for layer in rank.layers for plane in carrier_planes(layer)]
    mappings = [tuple(layer.expert_to_local for layer in rank.layers) for rank in weights]
    map_addresses = [mapping.data_ptr() for rank in mappings for mapping in rank]
    plan = plan_expert_transfers(start, moved, etp=etp)
    pending = [mover.prepare(plan) for mover in movers]
    for rank in range(8):
        assert_placement(weights[rank], start, etp)
        with pytest.raises(RuntimeError, match="already owns"):
            movers[rank].prepare(plan)
        movers[rank].abort(pending[rank])
        with pytest.raises(RuntimeError, match="current prepared"):
            movers[rank].apply(pending[rank])
    assert not network.pending and not any(network.calls)

    def apply(rank, plan):
        mover = movers[rank]
        mover.apply(mover.prepare(plan))
        assert mover.placement == plan.proposed
        assert_placement(weights[rank], plan.proposed, etp)
        assert all(layer.expert_to_local is mapping for layer, mapping in
                   zip(weights[rank].layers, mappings[rank], strict=True))

    with ThreadPoolExecutor(max_workers=8) as workers:
        for step in (plan, plan_expert_transfers(moved, start, etp=etp)):
            futures = [workers.submit(apply, rank, step) for rank in range(8)]
            for future in futures:
                future.result(timeout=15)
    assert any(network.calls) and not network.pending
    assert addresses == [plane.data_ptr() for rank in weights for layer in rank.layers for plane in carrier_planes(layer)]
    assert map_addresses == [layer.expert_to_local.data_ptr() for rank in weights for layer in rank.layers]


def test_preflight_refuses_forged_schedule_and_overlapping_carriers():
    etp = 4
    start, moved = placements(etp)
    weights = weights_for(0, etp, start, "cpu")
    comm = Exchange(etp).comm(0)
    mover = ExpertMover(weights, comm, etp=etp, placement=start)
    plan = plan_expert_transfers(start, moved, etp=etp)
    with pytest.raises(ValueError, match="canonical schedule"):
        mover.prepare(replace(plan, rounds=()))
    assert_placement(weights, start, etp)
    layer = weights.layers[0]
    down = layer.experts_down
    down.codes = layer.experts_gate_up.codes.view(-1)[:down.codes.numel()].view_as(down.codes)
    with pytest.raises(ValueError, match="disjoint"):
        ExpertMover(weights, comm, etp=etp, placement=start)


def test_mover_rejects_a_mixed_down_multiplier_layout():
    etp = 4
    start, _ = placements(etp)
    weights = weights_for(0, etp, start, "cpu")
    down = weights.layers[1].experts_down
    down.rowmul = down.rowmul.expand(-1, weights.config.hidden).contiguous()
    with pytest.raises(ValueError, match="loaded contiguous NVFP4 carrier layout"):
        ExpertMover(weights, Exchange(etp).comm(0), etp=etp, placement=start)


@pytest.mark.parametrize("corruption", ["missing", "alias", "bank", "stale"])
def test_mover_requires_valid_disjoint_resident_maps(corruption):
    etp = 4
    start, _ = placements(etp)
    weights = weights_for(0, etp, start, "cpu")
    first, second = weights.layers
    if corruption == "alias":
        second.expert_to_local = first.expert_to_local
    elif corruption == "bank":
        saved = first.expert_to_local
        borrowed = first.experts_gate_up.codes.view(-1)[:saved.numel() * saved.element_size()].view(torch.int32)
        borrowed.copy_(saved)
        first.expert_to_local = borrowed
    elif corruption == "missing":
        second.expert_to_local = None
    else:
        second.expert_to_local[0] = -1
    error = "disjoint" if corruption in ("alias", "bank") else "loaded inverse route map"
    with pytest.raises(ValueError, match=error):
        ExpertMover(weights, Exchange(etp).comm(0), etp=etp, placement=start)


def test_failed_post_transfer_check_does_not_publish_map_or_allow_retry():
    etp = 4
    start, _ = placements(etp)
    moved = ((1, 0, *start[0][2:]), start[1])
    weights = weights_for(0, etp, start, "cpu")
    comm = Exchange(etp).comm(0)
    stable = weights.layers[0].expert_to_local
    original = stable.clone()

    def check():
        assert weights.layers[0].expert_to_local is stable and torch.equal(stable, original)
        raise RuntimeError("simulated communicator failure")

    comm.check = check
    mover = ExpertMover(weights, comm, etp=etp, placement=start)
    plan = plan_expert_transfers(start, moved, etp=etp)
    prepared = mover.prepare(plan)
    with pytest.raises(RuntimeError, match="simulated"):
        mover.apply(prepared)
    assert weights.layers[0].expert_to_local is stable and torch.equal(stable, original)
    with pytest.raises(RuntimeError, match="failed transfer"):
        _ = mover.placement
    with pytest.raises(RuntimeError, match="failed transfer"):
        mover.prepare(plan)
    with pytest.raises(RuntimeError, match="current prepared"):
        mover.abort(prepared)
