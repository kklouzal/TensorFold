"""Host-only phase and ownership checks for the private PP2 stage profile."""

from importlib.util import module_from_spec, spec_from_file_location
from itertools import count
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


ACTORS = Path(__file__).resolve().parent / "cuda" / "deepseek_v41"
sys.path.insert(0, str(ACTORS))
try:
    spec = spec_from_file_location("local_pipeline_stage_profile", ACTORS / "local_pipeline_stage_profile.py")
    profile = module_from_spec(spec)
    spec.loader.exec_module(profile)
finally:
    sys.path.pop(0)


class NativeStageProfileTest(unittest.TestCase):
    def test_phase_shape_and_geometry(self):
        expected = profile.expected_rows()
        self.assertEqual(len(expected), 24)
        self.assertEqual(expected[0], (0, "prefill", [0], 8192, [8192]))
        self.assertEqual(expected[8], (23, "decode", list(range(8)), 8, [8208] * 8))
        self.assertEqual(profile.expected_payload("prefill"), 188_940_288)
        self.assertEqual(profile.expected_payload("decode"), 738_048)

    def test_measured_calls_retain_exact_result_and_restore_bound_method(self):
        ticks = count(10, 100)

        class Event:
            def record(self):
                self.stamp = next(ticks)

            def elapsed_time(self, other):
                return (other.stamp - self.stamp) / 100

        class Target:
            def stage(self, selected):
                return selected

        stage = Target()
        witness = profile.StageProfile(0, Event, lambda: next(ticks))
        choice = object()
        packet = SimpleNamespace(numel=lambda: profile.expected_payload("prefill"), element_size=lambda: 1)
        send = witness.instrument("boundary", lambda *_: None, wire=True)
        instructions = (SimpleNamespace(handle=SimpleNamespace(slot=0), ids=(1,) * 8192),)
        with profile.hook(stage, "stage", lambda fn: witness.instrument("target", fn)):
            self.assertIs(stage.stage(choice), choice)
            self.assertEqual(witness.records, [])

            def forward():
                result = stage.stage(choice)
                send(packet, 4)
                return result

            self.assertIs(witness.observe(0, instructions, (b"wire", (0,), (8192,), 8192), forward), choice)
            self.assertEqual(witness.records[0]["intervals"]["boundary"]["peer"], 4)
            self.assertGreater(witness.records[0]["prepare_boundary"]["device_stream_ms"], 0)
        self.assertNotIn("stage", vars(stage))
        self.assertIs(stage.stage(choice), choice)

    def test_summary_requires_every_owned_phase_and_exact_boundary(self):
        records = []
        for rank in range(8):
            rows = []
            for step in profile.expected_rows():
                send = rank < 4
                spans = {"target": {"host_ns": [10, 60] if send else [40, 76], "device_stream_ms": 4.0},
                         "boundary": {"host_ns": [65, 84] if send else [10, 31], "device_stream_ms": 2.0,
                                      "bytes": profile.expected_payload(step[1]), "peer": rank ^ 4}}
                item = {"step": list(step), "dispatch_host_ns": [5, 95], "intervals": spans}
                if send:
                    item["prepare_boundary"] = {"host_ns": [60, 65], "device_stream_ms": 1.0}
                else:
                    spans.update(head={"host_ns": [55, 70], "device_stream_ms": 1.0},
                                 choose={"host_ns": [80, 91], "device_stream_ms": 0.5})
                rows.append(item)
            records.append({"rank": rank, "stage_profile": rows})
        summaries = profile.summarize(records)
        self.assertEqual(summaries["0"]["decode"]["prepare_boundary"]["median_stream_ms"], 1.0)
        self.assertEqual(summaries["7"]["prefill"]["target_excluding_head"]["median_stream_ms"], 3.0)
        records[-1]["stage_profile"][-1]["intervals"]["boundary"]["bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "boundary bytes"):
            profile.summarize(records)


if __name__ == "__main__":
    unittest.main()
