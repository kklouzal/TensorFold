"""Host fixtures for the native pinned loss-log boundary and export order."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.ds41_duty_capture import Kineto
from tools.ds41_duty_loss import SCHEMA, verify_loss_log
from tools.ds41_profile_duty import Refusal
from tools.v100_scheduler_diagnostic import KINETO_CONFIG_TEXT, SDK_GIT


def fixture():
    author = {"schema": SCHEMA, "capture": "first",
              "actor": {"id": "a" * 64, "exit": 0, "retired": True, "complete_log": True},
              "runtime": {"torch_git": SDK_GIT, "cuda": "12.9"},
              "config": {"path": "/fixture/kineto.conf", "readonly": True,
                         "sha256": sha256(KINETO_CONFIG_TEXT.encode()).hexdigest(),
                         "env": {"KINETO_CONFIG": "/fixture/kineto.conf", "KINETO_LOG_LEVEL": "0"}},
              "ranks": [{"rank": rank, "pid": 1000 + rank, "tid": 2000 + rank, "trace_bytes": 1234 + rank,
                         "trace_sha256": "b" * 64, "commands_sha256": "c" * 64} for rank in range(8)]}
    lines = [f"VERBOSE:2026-11-27 05:15:00 {1000 + r}:{4000 + r} ConfigLoader.cpp:211] "
             "Detected base config change\n" for r in range(8)]
    for phase in ("START", "STOP", "CLOSED"):
        for row in author["ranks"]:
            line = (f"DUTY_PROFILER_{phase} capture=first rank={row['rank']} "
                    f"pid={row['pid']} tid={row['tid']}")
            if phase == "CLOSED":
                line += f" trace_bytes={row['trace_bytes']}"
            lines.append(line + "\n")
    return author, lines


def prepare(folder, author, lines):
    log, proof = folder / "log.txt", folder / "authority.json"
    body = "".join(lines).encode()
    author["log"] = {"bytes": len(body), "sha256": sha256(body).hexdigest()}
    log.write_bytes(body)
    evidence = json.dumps(author, sort_keys=True).encode()
    proof.write_bytes(evidence)
    return log, proof, sha256(evidence).hexdigest(), len(body)


def qualify(folder, authority, lines):
    log, proof, pin, limit = prepare(folder, authority, lines)
    return verify_loss_log(log, proof, authority_sha256=pin, max_bytes=limit)


class LossTest(unittest.TestCase):
    def test_pinned_configuration_before_same_worker_lifecycle(self):
        author, lines = fixture()
        with TemporaryDirectory() as temp:
            value = qualify(Path(temp), author, lines)
        self.assertEqual(value["capture"], "first")
        self.assertEqual(value["ranks"], author["ranks"])
        self.assertIn("no trace attribution", value["scope"])

    def test_missing_foreign_reordered_and_actual_source_loss_shapes(self):
        author, lines = fixture()
        cases = (
            ("native_log_coverage", lines[:-1]),
            ("native_marker", lines[:8] + lines[16:24] + lines[8:16] + lines[24:]),
            ("native_marker", [line.replace("tid=2000", "tid=3000") for line in lines]),
            ("native_marker", [line.replace("capture=first", "capture=elsewhere", 1) for line in lines]),
            ("native_marker", [line.replace("trace_bytes=1234", "trace_bytes=1235") for line in lines]),
            ("native_marker", lines + ["prefix " + lines[-1]]),
            ("native_marker", lines + [lines[-1]]),
            ("native_config", ["VERBOSE:2026-11-27 05:15:00 7000:8 ConfigLoader.cpp:211] "
                               "Detected base config change\n", *lines]),
            ("native_config", [lines[0].replace("cpp:211", "cpp:212"), *lines[1:]]),
            ("native_config", lines + [lines[0]]),
            ("native_log_extent", [*lines[:-1], lines[-1].removesuffix("\n")]),
            ("native_activity_loss", lines + ["WARNING:2026-11-27 05:15:00 1001:2700 CuptiActivityApi.cpp:325] "
                                             "Dropped 1 activity records\n"]),
            ("native_activity_loss", lines + ["ERROR:2026-11-27 05:15:00 1001:2700 CuptiActivityApi.cpp:293] "
                                             "bufferCompleted called with unknown buffer: 0x1\n"]),
            ("native_activity_loss", lines + ["WARNING:2026-11-27 05:15:00 1001:2700 CuptiActivityApi.cpp:323] "
                                             "function cuptiActivityGetNumDroppedRecords(ctx, streamId, &dropped) "
                                             "failed with error unknown (1)\n"]),
            ("native_activity_loss", lines + ["WARNING:2026-11-27 05:15:00 1001:2700 CuptiActivityApi.cpp:109] "
                                             "function status failed with error unknown (1)\n"]),
        )
        with TemporaryDirectory() as temp:
            for expected, log in cases:
                with self.subTest(expected=expected, length=len(log)):
                    with self.assertRaises(Refusal) as result:
                        qualify(Path(temp), deepcopy(author), log)
                    self.assertEqual(result.exception.code, expected)

    def test_exact_external_authority_and_byte_grant(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            author, lines = fixture()
            log, receipt, pin, limit = prepare(directory, author, lines)
            for name, path, authority_pin, max_log in (
                ("loss_authority", log, "0" * 64, limit),
                ("native_log_extent", log, pin, limit - 1),
            ):
                with self.assertRaises(Refusal) as result:
                    verify_loss_log(path, receipt, authority_sha256=authority_pin, max_bytes=max_log)
                self.assertEqual(result.exception.code, name)
            log.write_bytes(log.read_bytes().replace(b"05:15:00", b"05:16:00", 1))
            with self.assertRaises(Refusal) as result:
                verify_loss_log(log, receipt, authority_sha256=pin, max_bytes=limit)
            self.assertEqual(result.exception.code, "native_log_identity")
            author["config"]["env"]["KINETO_LOG_LEVEL"] = "1"
            with self.assertRaises(Refusal) as result:
                qualify(directory, author, lines)
            self.assertEqual(result.exception.code, "loss_authority")

    def test_closed_marker_only_after_trace_and_command_artifacts(self):
        for fail in (None, "trace", "commands"):
            with self.subTest(fail=fail):
                steps = []
                backend = Kineto(Path("/unused"), None, lambda: 0)
                backend.bind(SimpleNamespace(capture="first"), 2)
                def export(_name, _trace):
                    steps.append("trace")
                    if fail == "trace":
                        raise OSError("mock trace publication")
                    return 1234
                def save(_name, report):
                    steps.append("commands")
                    self.assertEqual(report["trace_bytes"], 1234)
                    if fail == "commands":
                        raise OSError("mock command receipt")
                backend.storage = SimpleNamespace(export=export, write_json=save)
                backend.before = 0
                backend.owner = 123
                backend.trace = SimpleNamespace(stop=lambda: steps.append("torch-stop"))
                fake = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: steps.append("fence")))
                with patch.dict(sys.modules, {"torch": fake}), \
                     patch("tools.ds41_duty_capture.get_native_id", return_value=123), \
                     patch("tools.ds41_duty_capture.native_cuda_activity", return_value={}), \
                     patch("tools.ds41_duty_capture.require_cuda_activity", side_effect=lambda r: r), \
                     patch("tools.ds41_duty_capture.os.write", side_effect=lambda fd, data: (
                        steps.append(data.decode()), len(data))[1]):
                    if fail:
                        with self.assertRaises(OSError):
                            backend.finish({})
                        self.assertTrue(all("DUTY_PROFILER_CLOSED" not in step for step in steps))
                    else:
                        backend.finish({})
                        self.assertIn("DUTY_PROFILER_STOP capture=first rank=2", steps[0])
                        self.assertEqual(steps[1:5], ["fence", "torch-stop", "trace", "commands"])
                        self.assertIn("tid=123 trace_bytes=1234", steps[5])


if __name__ == "__main__":
    unittest.main()
