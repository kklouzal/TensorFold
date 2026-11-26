"""Held in-place movement of Gemma 4's packed expert banks across matching ETP lanes."""

from dataclasses import dataclass

import torch

from tensorfold.cuda.expert_transfer import (
    ExpertTransferPlan,
    Placement,
    local_expert_layout,
    plan_expert_transfers,
    validate_expert_placement,
)

from .weights import WORLD, expert_slice


@dataclass(frozen=True, slots=True)
class _Move:
    layer: int
    slot: int
    other: int
    peer: int | None


@dataclass(frozen=True, slots=True)
class _Prepared:
    placement: Placement
    moves: tuple[_Move, ...]
    maps: tuple[tuple[int, torch.Tensor | None], ...]


def _banks(layer, hidden, width, slots, device):
    """All carriers are immutable in shape and storage for the mover's lifetime."""
    gate_up, down = layer.experts_gate_up, layer.experts_down
    planes = (gate_up.codes, gate_up.scales, gate_up.rowmul, down.codes, down.scales, down.rowmul)
    specs = (
        ((slots, 2 * width, hidden // 2), torch.uint8),
        ((slots, 2 * width, hidden // 16), torch.uint8),
        ((slots, 2 * width), torch.float32),
        ((slots, hidden, width // 2), torch.uint8),
        ((slots, hidden, width // 16), torch.uint8),
        ((slots, hidden), torch.float32),
    )
    for plane, (shape, dtype) in zip(planes, specs, strict=True):
        if (not isinstance(plane, torch.Tensor) or plane.shape != shape or plane.dtype != dtype
                or plane.device != device or not plane.is_contiguous()):
            raise ValueError("Gemma 4 expert movement requires the loaded contiguous NVFP4 carrier layout")
    return tuple(plane.view(torch.uint8).view(slots, -1) for plane in planes)


class ExpertMover:
    """Hold one preflighted plan and one bounded scratch bank on the rank actor.

    Prepare does not mutate loaded state. Before apply, the caller drains all
    requests, retires every borrower of the old maps and obtains matching all-rank
    readiness. Apply uses the actor's current stream. The caller must observe that
    all ranks applied successfully before recapturing graphs or publishing the
    placement durably. Any failed apply requires retiring the owning cohort.
    """

    def __init__(self, weights, comm, *, etp: int, placement: Placement):
        rank, device = comm.rank, comm.device
        if (comm.world != WORLD or weights.world != WORLD or not 0 <= rank < WORLD or rank != weights.rank
                or not callable(getattr(comm, "exchange", None)) or not callable(getattr(comm, "check", None))):
            raise ValueError("Gemma 4 expert movement requires an owned TP8 communicator and matching rank")
        config = weights.config
        first, slots, _, width = expert_slice(config.experts, config.moe_width, rank, etp)
        if (not 0 < config.hidden or config.hidden % 16 or config.layers < 1 or len(weights.layers) != config.layers
                or (weights.expert_first, weights.expert_count, weights.expert_width) != (first, slots, width)):
            raise ValueError("Gemma 4 expert movement must match the loaded rank's expert geometry")
        validate_expert_placement(placement, label="Gemma 4", layers=config.layers, experts=config.experts)
        owner, lane = divmod(rank, etp)
        for layer, row in zip(weights.layers, placement, strict=True):
            layout = local_expert_layout(row, owner=owner, group_slots=slots)
            mapping = layer.expert_to_local
            if layout is None:
                if mapping is not None:
                    raise ValueError("Gemma 4 expert movement disagrees with the loaded contiguous route map")
            elif (not isinstance(mapping, torch.Tensor) or mapping.shape != (config.experts,)
                  or mapping.device != device or mapping.dtype != torch.int32 or not mapping.is_contiguous()
                  or mapping.tolist() != layout[1]):
                raise ValueError("Gemma 4 expert movement disagrees with the loaded inverse route map")

        banks = tuple(_banks(layer, config.hidden, width, slots, device) for layer in weights.layers)
        spans = sorted((bank.data_ptr(), bank.data_ptr() + bank.numel()) for planes in banks for bank in planes)
        if any(end > first for (_, end), (first, _) in zip(spans, spans[1:])):
            raise ValueError("Gemma 4 expert movement requires disjoint packed carrier storage")
        sizes = [plane.shape[1] for plane in banks[0]]
        scratch = torch.empty(sum(sizes), dtype=torch.uint8, device=device)
        self._receive = list(scratch.split(sizes))
        self._comm, self._weights, self._banks = comm, weights, banks
        self._owner, self._lane, self._slots, self._etp = owner, lane, slots, etp
        self._placement = placement
        self._pending = None
        self._poisoned = False

    @property
    def placement(self) -> Placement:
        if self._poisoned:
            raise RuntimeError("Gemma 4 expert placement is unavailable after a failed transfer")
        return self._placement

    def prepare(self, plan: ExpertTransferPlan) -> _Prepared:
        if self._poisoned or self._pending is not None:
            raise RuntimeError("Gemma 4 expert mover already owns a plan or a failed transfer")
        if (not isinstance(plan, ExpertTransferPlan) or plan.etp != self._etp
                or plan.current != self._placement
                or plan != plan_expert_transfers(self._placement, plan.proposed, etp=self._etp)):
            raise ValueError("Gemma 4 expert movement requires a canonical schedule for the active placement")
        owner, lane, slots, etp = self._owner, self._lane, self._slots, self._etp
        moves, maps = [], []
        for step in plan.rounds:
            for swap in step:
                left_owner, left = divmod(swap.left, slots)
                right_owner, right = divmod(swap.right, slots)
                if owner == left_owner:
                    peer = None if owner == right_owner else right_owner * etp + lane
                    moves.append(_Move(swap.layer, left, right, peer))
                elif owner == right_owner:
                    moves.append(_Move(swap.layer, right, left, left_owner * etp + lane))
        start = owner * slots
        stop = start + slots
        for layer, (before, after) in enumerate(zip(plan.current, plan.proposed, strict=True)):
            if before[start:stop] != after[start:stop]:
                layout = local_expert_layout(after, owner=owner, group_slots=slots)
                mapping = (None if layout is None else
                           torch.tensor(layout[1], dtype=torch.int32, device=self._comm.device))
                maps.append((layer, mapping))
        self._pending = _Prepared(plan.proposed, tuple(moves), tuple(maps))
        return self._pending

    def _require_pending(self, prepared: _Prepared) -> None:
        if self._poisoned or self._pending is None or prepared is not self._pending:
            raise RuntimeError("Gemma 4 expert movement requires its current prepared plan")

    def abort(self, prepared: _Prepared) -> None:
        self._require_pending(prepared)
        self._pending = None

    @torch.inference_mode()
    def apply(self, prepared: _Prepared) -> None:
        self._require_pending(prepared)
        self._poisoned = True
        for move in prepared.moves:
            banks = self._banks[move.layer]
            send = [bank[move.slot] for bank in banks]
            if move.peer is None:
                for bank, row, scratch in zip(banks, send, self._receive, strict=True):
                    other = bank[move.other]
                    scratch.copy_(row)
                    row.copy_(other)
                    other.copy_(scratch)
            else:
                self._comm.exchange(send, self._receive, move.peer)
                for row, scratch in zip(send, self._receive, strict=True):
                    row.copy_(scratch)

        if self._comm.device.type == "cuda":
            torch.cuda.current_stream(self._comm.device).synchronize()
        self._comm.check()
        for layer, mapping in prepared.maps:
            self._weights.layers[layer].expert_to_local = mapping
        self._placement = prepared.placement
        self._pending = None
        self._poisoned = False
