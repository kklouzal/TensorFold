"""Host-only checks of the private native PP2 overlap receipt."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

ACTORS = Path(__file__).resolve().parent / "cuda" / "deepseek_v41"
sys.path.insert(0, str(ACTORS))
try:
    spec = spec_from_file_location("local_pipeline_overlap", ACTORS / "local_pipeline_overlap.py")
    overlap = module_from_spec(spec)
    spec.loader.exec_module(overlap)
finally:
    sys.path.pop(0)


class NativeOverlapReceiptTest(unittest.TestCase):
    def test_causal_frames_are_canonical_in_both_partitioned_arms(self):
        lanes = tuple(SimpleNamespace(ids=(slot,) * overlap.actor.PROMPT_ROWS) for slot in range(overlap.WIDTH))
        for role in overlap.ROLES:
            trace = overlap.Trace(lanes, 3)
            for ordinal, slots in overlap.expected_frames(role, 3):
                trace.record(tuple(SimpleNamespace(handle=SimpleNamespace(slot=slot),
                                                   ids=lanes[slot].ids if ordinal == 0 else (slot + ordinal,))
                                   for slot in slots), [overlap.actor.PROMPT_ROWS + ordinal] * len(slots))
            self.assertEqual(trace.frames, overlap.expected_frames(role, 3))
            self.assertEqual(trace.fed, [[slot + 1, slot + 2] for slot in range(overlap.WIDTH)])
            with self.assertRaisesRegex(ValueError, "frontier"):
                trace.record((SimpleNamespace(handle=SimpleNamespace(slot=0), ids=(5,)),),
                             [overlap.actor.PROMPT_ROWS + 2])

    def test_raw_owner_corresponds_to_the_required_selected_float_bits(self):
        with TemporaryDirectory() as path:
            directory = Path(path)
            for rank in range(4, 8):
                (directory / f"rank-{rank}.f32").touch()
            ids = [[(slot % 4) * (overlap.actor.VOCAB // 4) + slot for slot in range(overlap.WIDTH)]]
            scores = [[-0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]]
            for slot in range(overlap.WIDTH):
                with (directory / f"rank-{slot % 4 + 4}.f32").open("r+b") as raw:
                    raw.seek(overlap.offset(slot, 0, 1) + 4 * slot)
                    raw.write(struct.pack("<f", scores[0][slot]))
            overlap.check_selected_score_bytes(directory, ids, scores)
            scores[0][0] = 0.0
            with self.assertRaisesRegex(ValueError, "raw vocabulary owner"):
                overlap.check_selected_score_bytes(directory, ids, scores)
            with self.assertRaisesRegex(ValueError, "outside"):
                overlap.offset(0, 2, 2)

    def test_same_shape_raw_mismatch_is_fatal_but_c8_divergence_is_reported(self):
        def arm(first):
            return [{"tokens": [[first] * overlap.WIDTH], "selected_scores": [[0.0] * overlap.WIDTH],
                     "raw": None if rank < 4 else {"bytes": 8, "sha256": str(rank)}}
                    for rank in range(8)]

        records = {"c8": arm(4), "serial": arm(5), "pair": arm(5)}
        reports = {role: {"steady_decode_tokens_per_s": tps}
                   for role, tps in zip(overlap.ROLES, (100, 80, 120), strict=True)}
        receipt = overlap.parity_result(records, reports)
        self.assertEqual(receipt["pair_vs_serial_tps_ratio"], 1.5)
        self.assertEqual(receipt["serial_vs_c8_tps_ratio"], 0.8)
        self.assertEqual(receipt["c8_vs_c4_first_generated_id_difference"], [0] * overlap.WIDTH)
        records["pair"][6]["raw"]["sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "raw vocabulary shards"):
            overlap.parity_result(records, reports)


if __name__ == "__main__":
    unittest.main()
