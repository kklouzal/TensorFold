"""Second copies of a layer's busiest experts at ETP4, for shorter decode rounds.

A layer's experts are split between two EP groups, and a round waits for the group that has more to compute. With few rows
that is chance, which no placement evens out. So each rank holds, behind its own experts, copies of the ``COPIES`` busiest
ones of its partner, the rank of the other group with the same slice of every expert, and ``ds41_experts`` gives each expert
that both groups hold to one of them, anew for each batch. The function is the same, but the order in which a token's
experts are added up, and so the rounding, depends on the rows beside it and on the copies. Forwards of more than 64 rows
and sums that NCCL makes use the groups' own experts only.
"""

from itertools import chain

COPIES = 2


def busiest(shares, placement, *, group_slots: int):
    """[layer][group] the experts that a group gets copies of: the other's with the largest ``shares`` [layer][expert]."""
    return tuple(tuple(tuple(sorted(row[start:start + group_slots], key=lambda expert: (-load[expert], expert))[:COPIES])
                       for start in (group_slots, 0)) for load, row in zip(shares, placement, strict=True))


def renew(engine, placement) -> None:
    """Choose, exchange and publish the copies for ``placement``. Every rank calls it at the same point, while nothing that
    reads the banks or their maps is under way; captures read both in place and stay valid."""
    import torch
    from tensorfold.cuda.sm70.ds41_experts import placed

    weights, comm = engine.w, engine.comm
    group, slots, etp = weights.group, len(weights.local_experts), weights.expert_tensor_parallel_size
    peer = (1 - group) * etp + weights.rank % etp
    chosen = [0] * (len(placement) * 2 * COPIES)
    if weights.rank == 0:       # decode routes, which only rank 0 keeps
        (_, shares), _ = engine.expert_observer.history.snapshot()
        chosen = list(chain.from_iterable(chain.from_iterable(busiest(shares, placement, group_slots=slots))))
    chosen = engine._gather_ints(chosen)[0]
    for layer in weights.layers:
        start = layer.index * 2 * COPIES
        copies = chosen[start:start + COPIES], chosen[start + COPIES:start + 2 * COPIES]
        own = placement[layer.index][group * slots:(group + 1) * slots]
        comm.exchange([bank[own.index(expert)] for expert in copies[1 - group] for bank in layer.exp_banks],
                      [bank[slots + k] for k in range(COPIES) for bank in layer.exp_banks], peer)
        held = {expert: slot for slot, expert in enumerate((*own, *copies[group]))}
        layer.exp_place.copy_(placed(held, twice=(*copies[0], *copies[1])))
    torch.cuda.current_stream(comm.device).synchronize()
    comm.check()
