"""Private target-state cuts on the frozen natural sampled FastRUA D7 request."""

import json

from .same_history_state import SWEEP_FIRST, SWEEP_LAST, capture_sweep_state
from .verify_row_trace import frozen_request


FRAME_MARKER = "[ds41 state sweep frame] "


class StateSweep:
    def __init__(self, role):
        self.role = role
        self.admitted = False
        self.slot = None
        self.next_frontier = SWEEP_FIRST
        self.next_sequence = 0
        self.pending = None

    def check_request(self, stream, live):
        if (self.admitted or live or stream.vision is not None or stream.background or stream.carry is not None
                or (stream.penalties is not None and stream.penalties.active)):
            raise ValueError("state sweep admits only one frozen cold foreground text request")
        # This probe validates before the decoder's usual post-placement initialization.
        stream.forced = getattr(stream.probabilities, "forced", None)
        frozen_request("sampled", stream)

    def before_ordinary(self, engine, entries, *, compact, sampled, full):
        if not any(SWEEP_FIRST <= position <= SWEEP_LAST for _, position, _ in entries):
            return
        if self.role != "serial" or len(entries) != 1 or not compact or not sampled or full:
            raise ValueError("state sweep ordinary path must be the serial C1 keyed decode graph")
        [(slot, frontier, count)] = entries
        if frontier != self.next_frontier or count != 1 or (self.slot is not None and self.slot != slot):
            raise ValueError("state sweep ordinary frontier skipped, repeated or changed slot")
        capture_sweep_state(engine, slot, self.role, frontier)
        self.slot = slot
        self.next_frontier += 1

    def before_verify(self, engine, sequence, rows, *, sampled, full, depth):
        if self.next_frontier > SWEEP_LAST:
            return
        if (self.role != "draft" or self.pending is not None or len(rows) != 1
                or sampled != 1 or full or depth != 7 or sequence != self.next_sequence):
            raise ValueError("state sweep expected one natural keyed D7 verification frame")
        [(slot, anchor, _)] = rows
        if anchor != self.next_frontier or (self.slot is not None and self.slot != slot):
            raise ValueError("state sweep draft frontier skipped, repeated or changed slot")
        if self.slot is None:
            capture_sweep_state(engine, slot, self.role, anchor, sequence=sequence, anchor=anchor)
            self.slot = slot
        self.pending = sequence, anchor

    def after_commit(self, engine, sequence, rows):
        if self.next_frontier > SWEEP_LAST:
            return
        if self.pending is None or sequence != self.pending[0] or len(rows) != 1:
            raise ValueError("state sweep commit must settle the expected draft frame")
        [(slot, keep)] = rows
        if slot != self.slot or not 1 <= keep <= 8:
            raise ValueError("state sweep commit must keep one to eight rows on the same slot")
        anchor = self.pending[1]
        frontier = anchor + keep
        if frontier <= SWEEP_LAST:
            capture_sweep_state(engine, slot, self.role, frontier, sequence=sequence, anchor=anchor, keep=keep)
        self.pending = None
        self.next_sequence += 1
        self.next_frontier = frontier

    def published(self, sequence, entry, drafts, chosen):
        slot, anchor, anchor_id = entry
        if not SWEEP_FIRST <= anchor <= SWEEP_LAST:
            return
        keep = len(chosen)
        frontier = anchor + keep
        if (self.role != "draft" or sequence + 1 != self.next_sequence or frontier != self.next_frontier
                or slot != self.slot or len(drafts) != 7 or chosen[:-1] != drafts[:keep - 1]):
            raise ValueError("state sweep emitted tokens differ from its natural commit frame")
        print(FRAME_MARKER + json.dumps({
            "sequence": sequence, "slot": slot, "anchor": anchor, "anchor_id": anchor_id,
            "proposals": drafts, "choices": chosen, "frontier": frontier, "keep": keep,
        }, separators=(",", ":")), flush=True)
