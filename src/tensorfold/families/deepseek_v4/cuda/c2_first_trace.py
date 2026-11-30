"""Graph-owned C2 operands for the first row of the private state sweep."""

import json
import sys

from .same_history_state import _fingerprint


MARKER = "[ds41 c2 first] "


class C2FirstTrace:
    def __init__(self, role):
        self.role = role
        self.buffers = {}
        self.emitted = False

    def save(self, source, inputs, values, scores):
        # Capture owns these rows. The captured references replace those from warm-up.
        self.buffers[source] = {"input": inputs[0].clone(), "values": values[0].clone(), "scores": scores[0].clone()}

    def emit(self, rank, slot, position, token):
        if self.emitted:
            return
        record = {"schema": 1, "rank": rank, "role": self.role, "slot": int(slot),
                  "position": int(position), "input_id": int(token),
                  "fields": {source: {name: _fingerprint(tensor) for name, tensor in operands.items()}
                             for source, operands in self.buffers.items()}}
        sys.stdout.write(MARKER + json.dumps(record, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        self.emitted = True
