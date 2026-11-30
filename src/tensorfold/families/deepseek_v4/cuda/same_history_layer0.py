"""Bounded graph-owned layer-zero operands for the private same-history witness."""

import json
import sys

from .same_history import ANCHOR, TARGET
from .same_history_state import _fingerprint


MARKER = "[ds41 same-history layer0] "


class LayerZeroTrace:
    def __init__(self, role):
        self.role = role
        self.rows = 1 if role == "serial" else TARGET - ANCHOR
        self.buffers = {}
        self.emitted = 0

    def save(self, **values):
        # The warm-up references are replaced by capture's allocations. Retaining
        # these clones on the shape keeps their addresses live through graph replay.
        self.buffers.update((name, value[:self.rows].clone()) for name, value in values.items())

    def emit(self, rank, slot, positions, ids):
        if self.emitted >= TARGET - ANCHOR:
            return
        slot = int(slot)
        actual_rows = zip(positions[:self.rows].tolist(), ids[:self.rows].tolist(), strict=True)
        fields = {name: [_fingerprint(row) for row in tensor.cpu()] for name, tensor in self.buffers.items()}
        for index, (position, token) in enumerate(actual_rows):
            record = {
                "schema": 1, "role": self.role, "rank": rank, "slot": slot,
                "positions": [position], "input_ids": [token],
                "fields": {name: [rows[index]] for name, rows in fields.items()},
            }
            # Write the complete line once so the eight ranks can share a pipe.
            sys.stdout.write(MARKER + json.dumps(record, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        self.emitted += self.rows
