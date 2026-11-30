"""Private one-block sampled FastRUA witness at the sealed shared history."""

import json

from .verify_row_trace import PROMPT_TOKENS, frozen_request


ANCHOR = 8223
TARGET = 8226
ORDINARY_CHOICE = 26740
PREFIX = (
    5, 23595, 15239, 294, 270, 51887, 271, 372, 37352, 271, 2337, 37437, 344, 260, 2619, 27965,
    19067, 305, 4933, 86508, 666, 362, 260, 80410, 126633, 17, 20283, 6111, 34788, 122234, 1487, 343,
)
PROPOSALS = (1827, 41400, 721, 58, 14, 469, 4032)
TARGETS = {"sampled": ((TARGET, (260, ORDINARY_CHOICE)),)}


class SameHistory:
    def __init__(self, role):
        self.role = role
        self.request = None
        self.pivoted = False
        self.anchor_slot = None
        self.serial_row_captured = False
        self.serial_choice = None
        self.committed_captured = False

    def admit(self, stream, live):
        if self.request is not None or live:
            raise ValueError("same-history witness accepts exactly one cold request")
        frozen_request("sampled", stream)
        self.request = stream.sid

    def at_pivot(self, inflight):
        return not self.pivoted and inflight is not None and ANCHOR in inflight[1]

    def pivot(self, stream):
        if (self.pivoted or self.anchor_slot is not None or self.request != stream.sid
                or tuple(stream.out) != PREFIX or stream.fed != ANCHOR or stream.draft_seed):
            raise ValueError("same-history witness did not reach the sealed anchor through ordinary decode")
        self.pivoted = True
        print("[ds41 same-history prefix] " + json.dumps({
            "role": self.role, "slot": stream.slot, "anchor": ANCHOR, "fed": stream.fed,
            "prompt_tokens": PROMPT_TOKENS, "ordinary_output_ids": stream.out,
        }, separators=(",", ":")), flush=True)
        if self.role == "grouped":
            # The grouped graph uses the sealed proposals, never the stale draft ring.
            stream.draft_seed = True
            stream.draft_stale = False

    def before_forward(self, engine, entries, ids, *, serial, sampled, full=False):
        expected_role = "serial" if serial else "grouped"
        if (self.anchor_slot is not None or (engine.rank == 0 and not self.pivoted)
                or self.role != expected_role or len(entries) != 1 or not sampled or full):
            raise ValueError("unexpected target ownership at the same-history anchor")
        slot, position, count_or_anchor = entries[0]
        if position != ANCHOR or (
            (count_or_anchor, list(ids)) != (1, [PREFIX[-1]]) if serial else count_or_anchor != PREFIX[-1]
        ):
            raise ValueError("same-history target frame differs from the sealed sampled anchor")
        from .same_history_state import capture_state

        capture_state(engine, slot, self.role)
        self.anchor_slot = slot

    def observe_serial(self, engine, entries, shape, *, compact, full, sampled):
        if self.role != "serial" or not any(position == TARGET - 1 for _, position, _ in entries):
            return
        if (self.serial_row_captured or self.anchor_slot is None or len(entries) != 1
                or entries[0][0] != self.anchor_slot or not compact or full or not sampled):
            raise ValueError("same-history serial row requires the actual isolated keyed replay")
        from .same_history_state import capture_logits

        # Run-ahead stages its actual input from the previous CUDA draw, not the host placeholder.
        slot = entries[0][0]
        self.serial_choice = int(shape.next_ids[0])
        capture_logits(engine, shape.local[0], engine.w.embed_first, self.role,
                       input_id=int(shape.staged[0, 0]), choice=self.serial_choice, slot=slot)
        self.serial_row_captured = True

    def after_serial_prefix(self, engine, entries, ids):
        # An ahead replay consumes the prior graph's device choice, observed by observe_serial.
        # Its host placeholder is deliberately omitted. The reducer verifies the actual choice.
        if (self.role != "serial" or not self.serial_row_captured
                or len(entries) != 1 or entries[0] != (self.anchor_slot, TARGET, 1)
                or (ids is not None and list(ids) != [self.serial_choice])):
            raise ValueError("same-history serial frontier needs the sealed next input")
        self._capture_committed(engine)

    def after_grouped_commit(self, engine, sequence, rows):
        if self.role != "grouped" or sequence != 0 or rows != ((self.anchor_slot, TARGET - ANCHOR),):
            raise ValueError("same-history grouped frontier needs the exact three-row commit")
        self._capture_committed(engine)

    def _capture_committed(self, engine):
        if self.anchor_slot is None or self.committed_captured:
            raise ValueError("same-history committed frontier requires one prior anchor capture")
        from .same_history_state import capture_state

        capture_state(engine, self.anchor_slot, self.role, frontier=TARGET)
        self.committed_captured = True
