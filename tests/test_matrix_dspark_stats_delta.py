"""Host-only evidence checks for optional matrix DSpark deltas."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import matrix_benchmark as matrix


def snapshots():
    server = {"instance_id": "engine", "started_unix_s": 1.0}
    before = {"server": server, "dspark": {"bypass_width": 8, "bypass_rounds": 10,
                                          "verify_rounds_by_active": {"1": 7, "2": 3},
                                          "accepted_by_active": {"1": [2, 5], "2": [1, 5]}}}
    after = {"server": server, "dspark": {"bypass_width": 8, "bypass_rounds": 30,
                                         "verify_rounds_by_active": {"1": 9, "2": 3},
                                         "accepted_by_active": {"1": [2, 7], "2": [1, 5]}}}
    return before, after


class DSparkStatsDeltaTest(unittest.TestCase):
    def test_stable_width_and_exact_ordinal_deltas(self):
        self.assertEqual(matrix.dspark_stats_delta(*snapshots()), {
            "status": "available",
            "bypass_width": {"status": "available", "value": 8},
            "bypass_rounds": {"status": "available", "delta": 20},
            "verify_rounds_by_active": {"status": "available", "delta": {"1": 2, "2": 0}},
            "accepted_by_active": {"status": "available", "delta": {"1": [0, 2], "2": [0, 0]}},
        })

    def test_unavailable_absent_null_and_partially_present_evidence(self):
        delta = matrix.dspark_stats_delta
        self.assertEqual(delta({}, None), {"status": "unavailable", "missing_snapshots": ["after"]})
        self.assertEqual(delta({}, {}), {"status": "absent", "before": "absent", "after": "absent"})
        self.assertEqual(delta({"dspark": None}, {"dspark": None}),
                         {"status": "null", "before": "null", "after": "null"})
        self.assertEqual(delta({}, {"dspark": None}),
                         {"status": "mismatched", "before": "absent", "after": "null"})
        a, b = snapshots()
        for snapshot in (a, b):
            for key in ("bypass_width", "bypass_rounds", "accepted_by_active"):
                del snapshot["dspark"][key]
        observed = delta(a, b)
        self.assertEqual(observed["verify_rounds_by_active"]["delta"], {"1": 2, "2": 0})
        self.assertEqual(observed["bypass_rounds"]["status"], "absent")
        self.assertEqual(observed["accepted_by_active"]["status"], "absent")

    def test_shape_changes_do_not_produce_deltas(self):
        a, b = snapshots()
        b["dspark"]["bypass_width"] = 7
        del b["dspark"]["verify_rounds_by_active"]["2"]
        b["dspark"]["accepted_by_active"]["2"].append(0)
        observed = matrix.dspark_stats_delta(a, b)
        self.assertEqual(observed["bypass_width"], {"status": "mismatched", "before": 8, "after": 7})
        for key, reason in (("bypass_rounds", "bypass_width"), ("verify_rounds_by_active", "widths"),
                            ("accepted_by_active", "histogram_lengths")):
            self.assertEqual(observed[key], {"status": "mismatched", "reason": reason})

        clean_a, clean_b = snapshots()
        for snapshot in (clean_a, clean_b):
            del snapshot["dspark"]["accepted_by_active"]["1"]
        self.assertEqual(matrix.dspark_stats_delta(clean_a, clean_b)["accepted_by_active"],
                         {"status": "mismatched", "reason": "verify_widths"})
        clean_b["server"] = {"instance_id": "replacement", "started_unix_s": 2.0}
        self.assertEqual(matrix.dspark_stats_delta(clean_a, clean_b),
                         {"status": "mismatched", "reason": "server_session"})

    def test_numeric_evidence_requires_two_known_server_sessions(self):
        a, b = snapshots()
        del a["server"]
        self.assertEqual(matrix.dspark_stats_delta(a, b), {"status": "unavailable", "reason": "server_session"})
        del b["server"]
        self.assertEqual(matrix.dspark_stats_delta(a, b), {"status": "unavailable", "reason": "server_session"})
        a["server"] = b["server"] = {"instance_id": 123}
        self.assertEqual(matrix.dspark_stats_delta(a, b), {"status": "unavailable", "reason": "server_session"})

    def test_malformed_and_regressed_sections_remain_visibly_invalid(self):
        a, b = snapshots()
        b["dspark"].update(bypass_rounds=-1, verify_rounds_by_active={"01": 9},
                           accepted_by_active={"1": [True]})
        observed = matrix.dspark_stats_delta(a, b)
        for key in ("bypass_rounds", "verify_rounds_by_active", "accepted_by_active"):
            self.assertEqual(observed[key], {"status": "malformed", "before": "available", "after": "malformed"})
        b["dspark"].update(bypass_rounds=9, verify_rounds_by_active={"1": 6, "2": 3},
                           accepted_by_active={"1": [1, 7], "2": [1, 5]})
        observed = matrix.dspark_stats_delta(a, b)
        for key in ("bypass_rounds", "verify_rounds_by_active", "accepted_by_active"):
            self.assertEqual(observed[key], {"status": "regressed"})

    def test_run_cell_reuses_exact_stats_reads_without_gating_metrics(self):
        args = SimpleNamespace(model="fixture", output_tokens=2, allow_prompt_token_drift=False)
        key = matrix.prompt_key("greedy", "sync", 1, 8192, 0, 0)
        text = matrix.message(key, "x")
        plan = {"prompts": {key: {"start": 0, "end": 1, "tokens": 8192, "sha256": matrix.sha256(text.encode())}}}
        before, after = snapshots()
        for snap, count in ((before, 0), (after, 1)):
            snap["totals"] = {"requests": count, "prompt_tokens": 8192 * count, "generated_tokens": 2 * count}
            snap["load"] = {"requests_in_flight": 0}
        after["dspark"]["bypass_rounds"] = False
        record = {"sent": 20.0, "end_s": 3.0, "arrivals_s": [1.0, 2.0],
                  "usage": {"prompt_tokens": 8192, "completion_tokens": 2}}
        with (patch.object(matrix, "server_stats", side_effect=(before, after)) as stats,
              patch.object(matrix, "stream_request", return_value=record) as stream):
            result = matrix.run_cell("http://fixture", args, plan, "x", "greedy", "sync", 0, 1, 8192, 0, None,
                                     matrix.server_session(before))
        self.assertEqual(stats.call_count, 2)
        self.assertEqual(stream.call_count, 1)
        self.assertEqual(result["status"], "measured")
        self.assertEqual(result["metrics"]["decode_agg_tps"], 1.0)
        self.assertEqual(result["server_totals_delta"]["generated_tokens"], 2)
        self.assertEqual(result["server_dspark_delta"]["bypass_rounds"]["status"], "malformed")


if __name__ == "__main__":
    unittest.main()
