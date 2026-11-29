"""Host checks of full-prefix tap and sampling authority."""

from types import SimpleNamespace
from unittest.mock import patch
import unittest

import local_pipeline_multiround_8k as prefix
import local_pipeline_proposal_multiround as trial


class FrozenTail(unittest.TestCase):
    def test_last_tp4_stripe_receipt(self):
        rows = list(range(8064, 8192))
        self.assertEqual(prefix.tail(8192), tuple(rows))
        record = {"rows": rows, "positions": rows, "owner": 7, "stripe": [6144, 8192], "taps_sha256": "owner-bytes"}
        oracle = [None] * 7 + ["owner-bytes"]
        prefix.check_tail_owner(record, oracle)
        for field, value in (("positions", rows[:-1] + [8192]), ("owner", 4), ("stripe", [0, 2048])):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "independent last TP4 sequence owner"):
                prefix.check_tail_owner({**record, field: value}, oracle)
        with self.assertRaisesRegex(ValueError, "independent last TP4 sequence owner"):
            prefix.check_tail_owner(record, [None] * 6 + ["owner-bytes", None])
        with self.assertRaisesRegex(ValueError, "exactly 8192"):
            prefix.tail(8191)

    def test_packed_rounds_start_after_real_final_prefix_row(self):
        for depth in range(1, 6):
            with self.subTest(depth=depth):
                start = 8192
                drafts = tuple(range(2, depth + 2))
                first = trial.packed_frame(0, start, 1, drafts)
                decision = trial.verdict_receipt(first, (*drafts, 50), False)
                second = trial.packed_frame(1, decision["next_position"], decision["next_anchor"], drafts)
                self.assertEqual(second.ids[0], 50)
                self.assertEqual(second.entries[0][1], start + depth + 1)
                self.assertLessEqual(start + 2 * (depth + 1) + 1, trial.capacity(depth, start))
                self.assertEqual(trial.capacity(depth, start) - start, trial.capacity(depth) - 127)

    def test_frozen_sampling_policy_uses_matrix_seed_and_configured_top_p(self):
        original = SimpleNamespace(seed=11, top_p=0.95)
        with patch.object(trial.proposal, "policies", return_value=(original,)), patch.object(
                trial, "replace", side_effect=lambda obj, **kw: SimpleNamespace(**{**vars(obj), **kw})):
            self.assertIs(trial.policy_for(SimpleNamespace(policy="sampled")), original)
            bound = trial.policy_for(SimpleNamespace(policy="sampled", frozen_8k={"seed": 222}, top_p=1.0))
            self.assertEqual((bound.seed, bound.top_p), (222, 1.0))


if __name__ == "__main__":
    unittest.main()
