"""Small host controls for typed command ownership and complete interval accounting."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.ds41_profile_duty import Refusal, SCHEMA, reduce
from tools.v100_scheduler_diagnostic import CUDA_ACTIVITY_SCHEMA, CUDA_ACTIVITY_TYPES


def event(cat, name, start, end, *, correlation=0, gpu=False):
    value = {"ph": "X", "cat": cat, "name": name, "ts": start, "dur": end - start,
             "pid": 0 if gpu else 98, "tid": 7 if gpu else 98, "args": {"correlation": correlation}}
    if gpu:
        value["args"].update(device=0, context=1, stream=7)
    return value


def fixture():
    events, commands = [], []
    for seq, kind in enumerate(("decode", "prefill", "other", "decode")):
        graph = kind == "decode"
        t = 100 + seq * 10
        events.append(event("user_annotation", f"tf-duty:wave:{seq}", t, t + 5))
        commands.append({"sequence": seq, "kind": kind, "graph": graph, "requires_activity": True})
        events.append(event("cuda_runtime", "cudaGraphLaunch" if graph else "cudaLaunchKernel", t + 1, t + 4,
                            correlation=seq + 1))
    events += [
        event("cuda_driver", "cuGraphLaunch", 102, 103, correlation=1),
        event("cuda_runtime", "cudaMemcpyAsync", 113, 114, correlation=5),
        event("kernel", "a", 200, 205, correlation=1, gpu=True),
        event("gpu_memset", "a-set", 200, 201, correlation=1, gpu=True),
        event("kernel", "b", 204, 208, correlation=2, gpu=True),
        event("gpu_memcpy", "b-copy", 208, 209, correlation=5, gpu=True),
        event("kernel", "c", 208, 210, correlation=3, gpu=True),
        event("kernel", "unassigned", 210, 212, correlation=999, gpu=True),
        event("kernel", "d", 230, 234, correlation=4, gpu=True),
    ]
    receipt = {"schema": SCHEMA, "capture": "wave", "rank": 0, "device": 0, "pid": 98, "tid": 98,
               "trace_bytes": 1, "trace_sha256": "0" * 64, "complete": True, "dropped_activity_records": 0,
               "commands": commands}
    cover(events, receipt)
    return events, receipt


def cover(events, receipt):
    counts = Counter(row["cat"] for row in events)
    receipt["native_cuda_activity"] = {"schema": CUDA_ACTIVITY_SCHEMA, "native_event_count": len(events),
                                        "counts": {category: counts[category] for category in CUDA_ACTIVITY_TYPES}}


class DutyTest(unittest.TestCase):
    def test_native_interval_unions_include_copies_overlap_and_unknown(self):
        events, receipt = fixture()
        result = reduce(events, receipt, max_events=64)
        self.assertEqual(result["partition_ns"], {
            "decode": 8000, "prefill": 3000, "decode_prefill_overlap": 1000, "other": 2000,
            "unclassified": 2000, "idle": 18000,
        })
        self.assertEqual(result["class_union_ns"], {"decode": 9000, "prefill": 5000,
                                                 "other": 2000, "unclassified": 2000})
        self.assertEqual(result["decode_busy_share_lower_bound"], 0.5)
        self.assertFalse(result["decode_majority_proven"])
        events = [row for row in events if row["name"] != "unassigned"]
        cover(events, receipt)
        self.assertTrue(reduce(events, receipt, max_events=64)["decode_majority_proven"])


    def test_rejects_correlations_coverage_clock_and_drops(self):
        events, receipt = fixture()
        for code, mutation, update in (
            ("ambiguous_correlation", lambda e, r: e.append(event(
                "cuda_runtime", "cudaLaunchKernel", 111, 114, correlation=1)), True),
            ("ambiguous_correlation", lambda e, r: e.append(event(
                "cuda_driver", "cuLaunchKernel", 101, 102, correlation=1)), True),
            ("graph_coverage", lambda e, r: (e[1].update(name="cudaLaunchKernel"),
                                              e[8].update(name="cuLaunchKernel")), True),
            ("command_range", lambda e, r: e[2].update(ts=102), False),
            ("capture_loss", lambda e, r: e.pop(), False),
            ("capture_loss", lambda e, r: r.update(dropped_activity_records=1), False),
            ("trace_clock", lambda e, r: e[-1].update(dur=0), False),
            ("device_scope", lambda e, r: e[-1]["args"].update(device=2), False),
            ("correlation_clock", lambda e, r: e[-1].update(ts=40), False),
            ("correlation_clock", lambda e, r: e[10].update(ts=100, dur=105), False),
            ("correlation_clock", lambda e, r: e[10].update(ts=101, dur=104), False),
            ("trace_schema", lambda e, r: e[0].update(ph={}), False),
            ("trace_schema", lambda e, r: e[10].update(cat=[]), False),
            ("trace_schema", lambda e, r: e.append({"ph": "X", "cat": {}}), False),
            ("trace_schema", lambda e, r: e.append({"ph": "X"}), False),
            ("correlation_schema", lambda e, r: e[10]["args"].update(correlation=[]), False),
            ("command_schema", lambda e, r: r["commands"][0].update(kind={}), False),
            ("window_coverage", lambda e, r: e[-4].update(dur=40), False),
        ):
            with self.subTest(code=code, mutation=mutation):
                changed, claims = deepcopy((events, receipt))
                mutation(changed, claims)
                if update:
                    cover(changed, claims)
                with self.assertRaises(Refusal) as context:
                    reduce(changed, claims, max_events=64)
                self.assertEqual(context.exception.code, code)

    def test_same_tick_launch_and_ordinary_metadata_are_valid(self):
        events, receipt = fixture()
        events[10].update(ts=102, dur=103)
        events.append({"ph": "M", "name": "process_name"})
        self.assertEqual(reduce(events, receipt, max_events=64)["trace_ns"][0], 102000)

    def test_graph_copy_metadata_cannot_own_device_activity(self):
        events, receipt = fixture()
        events[9]["name"] = "cudaGraphMemcpyNodeSetParams"
        result = reduce(events, receipt, max_events=64)
        self.assertNotIn("gpu_memcpy", result["command_activity"][1]["counts"])
        self.assertEqual(result["class_union_ns"]["unclassified"], 3000)

    def test_cli_valid_receipt_and_strict_input_limits(self):
        events, receipt = fixture()
        executable = Path(__file__).resolve().parents[1] / "tools/ds41_profile_report.py"
        with TemporaryDirectory() as temp:
            trace, proof = (Path(temp) / name for name in ("trace.json", "receipt.json"))
            raw = json.dumps({"traceEvents": events}).encode()
            receipt.update(trace_bytes=len(raw), trace_sha256=sha256(raw).hexdigest())
            proof.write_text(json.dumps(receipt))
            trace.write_bytes(raw)
            command = (sys.executable, "-B", str(executable), "--duty", str(trace), str(proof),
                       "--max-trace-bytes", str(len(raw)), "--max-events")
            for limit, status in (("64", 0), ("2", 2)):
                run = subprocess.run((*command, limit), text=True, capture_output=True, timeout=5)
                self.assertEqual(run.returncode, status, run.stderr)
                self.assertEqual(json.loads(run.stdout)["status"], "attributed" if status == 0 else "refused")
            trace.write_bytes(raw.replace(b"cudaGraph", b"cuDnGraph", 1))
            run = subprocess.run((*command, "64"), text=True, capture_output=True, timeout=5)
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertEqual(json.loads(run.stdout)["reason"], "trace_identity")
            events.append({"ph": "X", "cat": []})
            malformed = json.dumps({"traceEvents": events}).encode()
            receipt.update(trace_bytes=len(malformed), trace_sha256=sha256(malformed).hexdigest())
            trace.write_bytes(malformed)
            proof.write_text(json.dumps(receipt))
            run = subprocess.run((*command[:-3], "--max-trace-bytes", str(len(malformed)), "--max-events", "64"),
                                 text=True, capture_output=True, timeout=5)
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertEqual(json.loads(run.stdout)["reason"], "trace_schema")
            proof.write_bytes(b'{"oversized":' + b'1' * 5000 + b'}')
            run = subprocess.run((*command, "64"), text=True, capture_output=True, timeout=5,
                                 env={**os.environ, "PYTHONINTMAXSTRDIGITS": "4300"})
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertEqual(json.loads(run.stdout)["reason"], "invalid_input")


if __name__ == "__main__":
    unittest.main()
