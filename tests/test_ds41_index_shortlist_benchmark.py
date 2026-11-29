from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import ds41_index_shortlist_benchmark as probe

_CASE = "k4-8k-b1"
_MODE = "graph"


def _receipts(directory):
    phases = ("inputs", "constructed", "eager_warmed", "capture", "timing_start", "timing_end")
    for epoch, label in enumerate(probe.ORDER, start=1):
        out = directory / label
        out.mkdir()
        for rank in range(probe.WORLD):
            output_sha = {}
            for kind, length in (("tokens", probe.TOKENS), ("blocks", probe.BLOCKS)):
                payload = bytes(length * 4)
                (out / f"rank{rank}.{kind}.i32").write_bytes(payload)
                output_sha[kind] = sha256(payload).hexdigest()
            timing = 5.0 if label.startswith("b") else 10.0
            timing += rank
            memory = {phase: {"allocated": 64, "reserved": 128, "peak_allocated": 80,
                              "peak_reserved": 144, "device_free": 512, "device_total": 640} for phase in phases}
            item = {"schema": probe.SCHEMA, "rank": rank, "label": label, "pid": rank + 100,
                    "start_ticks": epoch * 100 + rank, "finish_ticks": epoch * 100 + rank + 20,
                    "cpu_affinity": [rank],
                    "plan": probe.plan(_CASE, _MODE), "identity": {"source": "fixture"},
                    "device": f"GPU-{rank}, fixture", "input_sha256": f"{rank:064x}",
                    "output_sha256": output_sha, "times": {name: [timing] * probe.SAMPLES for name in probe.METRICS},
                    "memory": memory, "named_workspace_bytes": 12 if label.startswith("b") else None,
                    "named_input_bytes": 6, "gather_bytes_per_rank": 8}
            (out / f"rank{rank}.json").write_text(json.dumps(item))


class TestShortlistBenchmark(unittest.TestCase):
    def test_plan_preserves_fixed_1m_capture_at_short_and_long_visibility(self):
        self.assertEqual(probe.plan("k4-8k-b1", "graph")["visible"], [8192])
        self.assertEqual(probe.plan("k4-long-b1", "graph")["visible"], [1040630])
        self.assertEqual(probe.plan("raw-long-b8", "eager")["width"], 1 << 20)
        self.assertEqual(len(probe.plan("raw-long-b8", "eager")["visible"]), 8)

    def test_exact_report_uses_fresh_sessions_worst_rank_and_lower_latency(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            _receipts(directory)
            result = probe.compare(directory, _CASE, _MODE)
        self.assertTrue(result["all_ranks_and_arms_exact"])
        self.assertEqual(result["order"], probe.ORDER)
        self.assertEqual(result["sessions"]["a1"]["worst_rank_per_sample"]["gpu_us"], [17.0] * probe.SAMPLES)
        self.assertAlmostEqual(result["ratios_b_over_a"]["gpu_us"]["ratio"], 12 / 17)
        self.assertEqual(result["ratios_b_over_a"]["gpu_us"]["sessions"], [2, 2])
        self.assertEqual(result["ratios_b_over_a"]["gpu_us"]["class"], "gain")
        self.assertEqual(result["sessions"]["b1"]["combined_workspace_and_transient_bytes"][
            "timing_peak_allocated_minus_start"], [16] * probe.WORLD)

    def test_well_hashed_but_different_raw_ids_are_rejected(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            _receipts(directory)
            out = directory / "b2"
            path = out / "rank2.blocks.i32"
            payload = bytearray(path.read_bytes())
            payload[0] = 1
            path.write_bytes(payload)
            receipt = out / "rank2.json"
            data = json.loads(receipt.read_text())
            data["output_sha256"]["blocks"] = sha256(payload).hexdigest()
            receipt.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "changed exact blocks IDs"):
                probe.compare(directory, _CASE, _MODE)

    def test_report_refuses_reused_worker_start(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            _receipts(directory)
            receipt = directory / "b1" / "rank0.json"
            data = json.loads(receipt.read_text())
            data["start_ticks"] = 115
            receipt.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "without overlapping worker epochs"):
                probe.compare(directory, _CASE, _MODE)


if __name__ == "__main__":
    unittest.main()
