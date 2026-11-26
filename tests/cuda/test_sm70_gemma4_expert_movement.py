"""Native TP8 carrier movement and replay of the same captured route-map reader."""
import os
import socket

import pytest
import torch

from tensorfold.cuda.expert_transfer import plan_expert_transfers
from tensorfold.families.gemma4.sm70.expert_movement import ExpertMover
from tensorfold.families.gemma4.sm70.target import remap_expert_routes
from tests.gemma4_expert_movement_fixture import assert_placement, carrier_planes, placements, weights_for


def _worker(rank, port):
    from tensorfold.cuda.comm import open_comm

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    comm = open_comm(rank, 8, "127.0.0.1", port, backend="nccl", timeout_s=45)
    try:
        for etp in (1, 2, 4):
            start, moved = placements(etp)
            start, moved = start[:1], moved[:1]
            weights = weights_for(rank, etp, start, device, hidden=2816)
            mover = ExpertMover(weights, comm, etp=etp, placement=start)
            layer = weights.layers[0]
            mapping = layer.expert_to_local
            address = mapping.data_ptr()
            banks = [tensor.data_ptr() for tensor in carrier_planes(layer)]
            experts = weights.config.experts
            logical = torch.arange(experts, dtype=torch.int32, device=device).view(1, -1)
            routed = torch.empty_like(logical)
            remap_expert_routes(mapping, logical, routed)
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                remap_expert_routes(mapping, logical, routed)

            def prove_replay(placement):
                graph.replay()
                first = weights.expert_first
                selected = placement[0][first:first + weights.expert_count]
                expected = [selected.index(i) if i in selected else -1 for i in range(experts)]
                assert layer.expert_to_local is mapping and mapping.data_ptr() == address
                assert [tensor.data_ptr() for tensor in carrier_planes(layer)] == banks
                assert routed.tolist() == [expected]

            prove_replay(start)
            for before, after in ((start, moved), (moved, start)):
                prepared = mover.prepare(plan_expert_transfers(before, after, etp=etp))
                comm.barrier()
                mover.apply(prepared)
                comm.barrier()
                assert mover.placement == after
                assert_placement(weights, after, etp)
                prove_replay(after)
    except BaseException as primary:
        try:
            comm.close(abort=True)
        except BaseException as cleanup:
            raise primary from cleanup
        raise
    else:
        comm.close()


def test_packed_expert_movement_and_reverse_over_real_tp8_nccl():
    if os.environ.get("TENSORFOLD_TEST_NCCL") != "1":
        pytest.skip("set TENSORFOLD_TEST_NCCL=1 to run the NCCL process test")
    if torch.cuda.device_count() != 8 or any(torch.cuda.get_device_capability(rank) != (7, 0) for rank in range(8)):
        pytest.skip("requires eight visible SM70 devices")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    torch.multiprocessing.spawn(_worker, args=(port,), nprocs=8)
