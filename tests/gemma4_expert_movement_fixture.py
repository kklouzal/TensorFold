"""Byte-exact packed Gemma expert transfer fixtures shared by CPU and TP8 tests."""
from math import prod
from types import SimpleNamespace

import torch

from tensorfold.cuda.expert_transfer import local_expert_layout
from tensorfold.families.gemma4.sm70.weights import Packed, expert_slice


def placements(etp):
    experts = 128
    slots = experts // (8 // etp)
    identity = tuple(range(experts))
    moved = list(identity)
    # A cycle contains a cross-group and a local turn. Other owner pairs can
    # move in the same round when the degree has at least four owners.
    moved[0], moved[1], moved[slots] = moved[slots], moved[0], moved[1]
    if etp <= 2:
        moved[2 * slots], moved[3 * slots + 1] = moved[3 * slots + 1], moved[2 * slots]
    second = list(identity)
    second[0], second[experts - 1] = second[experts - 1], second[0]
    return (identity, identity), (tuple(moved), tuple(second))


def carrier_planes(layer):
    gate, down = layer.experts_gate_up, layer.experts_down
    return (gate.codes, gate.scales, gate.rowmul, down.codes, down.scales, down.rowmul)


def weights_for(rank, etp, placement, device, *, hidden=32):
    config = SimpleNamespace(hidden=hidden, moe_width=704, experts=128, layers=len(placement))
    first, slots, _, width = expert_slice(config.experts, config.moe_width, rank, etp)
    owner, lane = divmod(rank, etp)

    def packed(experts, layer, projection, n, k):
        tags = torch.tensor(experts, dtype=torch.int32) * 17 + lane * 23 + layer * 19 + projection * 31

        def bank(shape, span, dtype):
            stride = torch.arange(prod(shape), dtype=torch.int32).reshape(shape)
            values = tags.view(len(tags), *([1] * len(shape))) + stride * span
            if dtype == torch.float32:
                return (values.float() / 97).to(device)
            return (values & 255).to(dtype).to(device)

        return Packed(bank((n, k // 2), 5, torch.uint8), bank((n, k // 16), 3, torch.uint8),
                      bank((n,), 7, torch.float32))

    layers = []
    for i, row in enumerate(placement):
        selected = row[first:first + slots]
        layout = local_expert_layout(row, owner=owner, group_slots=slots)
        mapping = None if layout is None else torch.tensor(layout[1], dtype=torch.int32, device=device)
        layers.append(SimpleNamespace(experts_gate_up=packed(selected, i, 0, 2 * width, config.hidden),
                                      experts_down=packed(selected, i, 1, config.hidden, width),
                                      expert_to_local=mapping))
    return SimpleNamespace(rank=rank, world=8, config=config, layers=layers, expert_first=first,
                           expert_count=slots, expert_width=width)


def assert_placement(weights, placement, etp):
    device = weights.layers[0].experts_gate_up.codes.device
    oracle = weights_for(weights.rank, etp, placement, device, hidden=weights.config.hidden)
    for actual, expected in zip(weights.layers, oracle.layers, strict=True):
        for got, want in zip(carrier_planes(actual), carrier_planes(expected), strict=True):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
        if expected.expert_to_local is None:
            assert actual.expert_to_local is None
        else:
            assert torch.equal(actual.expert_to_local, expected.expert_to_local)
