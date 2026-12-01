"""CPU checks for the PP2 native stage profile evidence join."""

from copy import deepcopy
import unittest

from local_pipeline_actual import PROMPT_ROWS, WIRE_ROW_BYTES
from local_pipeline_http_profile import validate_stage_profiles


def raw_sample(width):
    def span(start, end, device=True):
        return {"host_ns": [start, end], **({"device_stream_ms": 1.5} if device else {})}

    geometry = {"step_sequence": 20, "command_sha256": "1" * 64, "phase": "decode", "width": width,
                "input_rows": width, "live_slots": 8, "slots": list(range(width)),
                "generations": [1] * width, "positions": [PROMPT_ROWS + 32] * width,
                "dispatch_host_ns": [20, 100]}
    rows = []
    for rank in range(8):
        frame = deepcopy(geometry)
        if rank < 4:
            frame["intervals"] = {"target": span(25, 50), "feedback": span(90, 95, device=False),
                                  "boundary": {**span(55, 65), "peer": rank ^ 4, "bytes": width * WIRE_ROW_BYTES}}
            frame["prepare_boundary"] = 0.25
        else:
            frame["intervals"] = {"boundary": {**span(25, 35), "peer": rank ^ 4, "bytes": width * WIRE_ROW_BYTES},
                                  "target": span(40, 70), "head": span(60, 68),
                                  "sampler": span(71, 88, device=False), "vocab_gather": span(72, 74),
                                  "feedback": span(91, 99, device=False)}
            if rank == 4:
                frame["intervals"]["selector"] = span(75, 87, device=False)
            frame["receive_ready_to_target"] = 0.25
        if rank == 0:
            frame["ack_host_ns"] = [19, 105]
            frame["credit"] = {"round_host_ns": [9, 110], "plan_host_ns": [10, 18],
                               "live_decode": 8, "granted_decode": width, "output_blocked_decode": 8 - width}
        rows.append({"schema": 1, "rank": rank, "max_width": 8, "selector": "sort-free", "frames": [frame]})
    return rows


class ProfileEvidence(unittest.TestCase):
    def test_only_claims_the_actual_observed_width(self):
        partial = validate_stage_profiles(raw_sample(4), 8)
        self.assertEqual(partial["decode_frames_by_width"], {4: 1})
        self.assertFalse(partial["requested_width_exercised"])
        self.assertTrue(validate_stage_profiles(raw_sample(8), 8)["requested_width_exercised"])

    def test_rejects_disagreed_frame_and_unacknowledged_credit(self):
        rows = raw_sample(4)
        rows[7]["frames"][0]["command_sha256"] = "2" * 64
        with self.assertRaisesRegex(ValueError, "frame identity"):
            validate_stage_profiles(rows, 8)
        rows = raw_sample(4)
        rows[0]["frames"][0]["credit"]["granted_decode"] = 3
        with self.assertRaisesRegex(ValueError, "credit and command ACK"):
            validate_stage_profiles(rows, 8)

    def test_rejects_boundary_and_misordered_profile_spans(self):
        rows = raw_sample(4)
        rows[4]["frames"][0]["intervals"]["boundary"]["bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "boundary bytes"):
            validate_stage_profiles(rows, 8)
        rows = raw_sample(4)
        rows[4]["frames"][0]["intervals"]["selector"]["host_ns"] = [65, 68]
        with self.assertRaises(ValueError):
            validate_stage_profiles(rows, 8)


if __name__ == "__main__":
    unittest.main()
