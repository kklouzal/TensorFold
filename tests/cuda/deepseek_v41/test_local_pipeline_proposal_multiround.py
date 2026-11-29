"""Dependency-free host checks for the two-round PP2 diagnostic tape."""

import json
from types import SimpleNamespace
import unittest

import local_pipeline_proposal_multiround as trial


class TrialTape(unittest.TestCase):
    def test_full_prefix_keeps_bonus_anchor_across_both_rounds(self):
        for depth in range(1, 6):
            with self.subTest(depth=depth):
                position, anchor = 127, 1
                drafts = tuple(range(2, 2 + depth))
                for sequence in range(trial.ROUNDS):
                    frame = trial.packed_frame(sequence, position, anchor, drafts)
                    bonus = 100 + sequence
                    natural = trial.reference_choices(frame, [*drafts, bonus])
                    decision = trial.verdict_receipt(frame, natural, False)
                    self.assertEqual(natural, (*drafts, bonus))
                    self.assertFalse(decision["natural_rejection"])
                    self.assertFalse(decision["forced_suffix_discard"])
                    self.assertEqual(decision["keep"], depth + 1)
                    self.assertEqual(decision["next_position"], position + depth + 1)
                    position, anchor = decision["next_position"], decision["next_anchor"]
                    self.assertEqual(anchor, bonus)
                    self.assertLess(position, trial.capacity(depth))

    def test_natural_first_or_late_mismatch_remains_distinct_from_discard(self):
        frame = trial.packed_frame(0, 127, 101, (201, 202, 203))
        reject_first = trial.reference_choices(frame, (999, 202, 203, 99))
        reject_late = trial.reference_choices(frame, (201, 999, 203, 99))
        first = trial.verdict_receipt(frame, reject_first, False)
        late = trial.verdict_receipt(frame, reject_late, False)
        self.assertEqual((first["emitted"], first["keep"], first["next_anchor"]), ((999,), 1, 999))
        self.assertEqual((late["emitted"], late["keep"], late["next_position"]), ((201, 999), 2, 129))
        self.assertTrue(first["natural_rejection"] and late["natural_rejection"])

        full = trial.reference_choices(frame, (201, 202, 203, 987))
        forced = trial.verdict_receipt(frame, full, True)
        self.assertEqual(forced["natural"], (201, 202, 203, 987))
        self.assertEqual(forced["emitted"], (201,))
        self.assertEqual((forced["next_position"], forced["next_anchor"]), (128, 201))
        self.assertTrue(forced["forced_suffix_discard"])
        self.assertFalse(forced["natural_rejection"])

    def test_submitted_verdict_must_match_an_actual_packed_prefix(self):
        frame = trial.packed_frame(0, 127, 101, (201, 202, 203))
        with self.assertRaisesRegex(ValueError, "may keep only the anchor"):
            trial.verdict_receipt(frame, (999, 203), False)
        with self.assertRaisesRegex(ValueError, "stopped without rejection"):
            trial.verdict_receipt(frame, (201, 202), False)
        with self.assertRaisesRegex(ValueError, "draw for every packed row"):
            trial.reference_choices(frame, [201, 202])
        with self.assertRaisesRegex(ValueError, "invalid same-lane"):
            trial.packed_frame(0, 128, 1, (True,))

    def test_wire_binds_position_key_depth_and_discard_policy(self):
        frame = trial.packed_frame(0, 127, 11, (21,))
        key = SimpleNamespace(seed=20261129, temperature=1.0, top_k=0, top_p=.95, min_p=0.0)
        scored = trial.frame_wire(0, frame, key, False)
        manifest = json.loads(scored)
        self.assertEqual(manifest["sampling"], [20261129, 1.0, 0, .95, 0.0])
        self.assertEqual(manifest["frame"]["entries"], [[0, 127, 2]])
        self.assertNotEqual(scored, trial.frame_wire(0, frame, None, False))
        self.assertNotEqual(scored, trial.frame_wire(0, frame, key, True))
        after = trial.packed_frame(1, 129, 22, (31,))
        self.assertNotEqual(scored, trial.frame_wire(1, after, key, False))


if __name__ == "__main__":
    unittest.main()
