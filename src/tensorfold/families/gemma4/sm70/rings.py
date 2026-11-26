"""Physical sliding KV rings and their logical CUDA-graph pointer tables."""

import torch


class RingLeases:
    """One physical bank per admitted request, with a permanently reserved pad bank."""

    def __init__(self, live_slots: int, pad: int) -> None:
        self.pad = pad
        self.lanes = [None] * (pad + 1)
        self.lanes[pad] = live_slots
        self.free = list(reversed(range(live_slots)))

    def bind(self, slot: int) -> int:
        if not 0 <= slot < self.pad or self.lanes[slot] is not None or not self.free:
            raise RuntimeError("Gemma 4 cannot acquire a sliding KV bank for this logical slot")
        lane = self.free.pop()
        self.lanes[slot] = lane
        return lane

    def physical(self, slot: int) -> int:
        if not 0 <= slot <= self.pad or (lane := self.lanes[slot]) is None:
            raise RuntimeError("Gemma 4 logical slot has no active sliding KV bank")
        return lane

    def release(self, slot: int) -> int:
        if slot == self.pad:
            raise RuntimeError("Gemma 4 cannot release the graph padding bank")
        lane = self.physical(slot)
        self.lanes[slot] = None
        self.free.append(lane)
        return lane


class SlidingRings:
    """Own FP16 backing; captures borrow the stable logical pointer tables.

    The caller publishes, clears and reuses physical banks in serving-stream
    order. Full-attention layers can use the same tables with independent
    pointers; only the sliding rows are written here.
    """

    def __init__(self, sliding, layers, slots, ring, dim, device, *, physical_slots=None):
        physical = slots if physical_slots is None else physical_slots
        shape = (len(sliding), physical) if physical_slots is None else (physical, len(sliding))
        self.keys = torch.zeros((*shape, ring, dim), dtype=torch.float16, device=device)
        self.values = torch.zeros_like(self.keys)
        self.positions = torch.full((*shape, ring), -1, dtype=torch.int32, device=device)
        if physical_slots is not None:
            # The serving owner scrubs or snapshots one bank across all layers.
            # Keep that bank contiguous and expose the existing [layer, lane]
            # views; each native pointer still spans contiguous ring rows.
            self.keys = self.keys.transpose(0, 1)
            self.values = self.values.transpose(0, 1)
            self.positions = self.positions.transpose(0, 1)
        sliding_indices = None if len(sliding) == layers else torch.tensor(sliding, dtype=torch.long, device=device)
        addresses = tuple(torch.tensor([[plane[layer, lane].data_ptr() for lane in range(physical)]
                                        for layer in range(len(sliding))], dtype=torch.int64,
                                       device=device).reshape(len(sliding), physical)
                          for plane in (self.keys, self.values, self.positions))
        self._addresses = addresses if physical_slots is not None else None
        self._sliding = sliding_indices if physical_slots is not None else None
        if physical_slots is None and sliding_indices is None:
            self.tables = addresses
        else:
            self.tables = tuple(torch.zeros((layers, slots), dtype=torch.int64, device=device) for _ in range(3))
            if physical_slots is None:
                for table, pointers in zip(self.tables, addresses, strict=True):
                    table.index_copy_(0, sliding_indices, pointers)

    def bind(self, slot, lane):
        for table, addresses in zip(self.tables, self._addresses, strict=True):
            column = table[:, slot]
            if self._sliding is None:
                column.copy_(addresses[:, lane])
            else:
                column.index_copy_(0, self._sliding, addresses[:, lane])

    def clear(self, lane):
        self.positions[:, lane].fill_(-1)

    def retire(self, slot, lane):
        for table in self.tables:
            column = table[:, slot]
            if self._sliding is None:
                column.zero_()
            else:
                column.index_fill_(0, self._sliding, 0)
        self.clear(lane)
        # The attention kernel reads complete tiles. A retired request's masked
        # payload must not be borrowed by a different logical slot.
        self.keys[:, lane].zero_()
        self.values[:, lane].zero_()
