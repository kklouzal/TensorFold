"""Exercise the native benchmark's timing and write gates with inert device calls."""

from collections import Counter
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch


BENCH = Path(__file__).parent / "cuda/deepseek_v41/ds41_prefill_topk_bench.py"


class Tensor:
    def __init__(self, probe, value=None):
        self.probe = probe
        self.value = value

    def fill_(self, value):
        self.probe.note("poison")
        self.value = value

    def clone(self):
        return Tensor(self.probe, self.value)

    def tolist(self):
        return self.value


class Event:
    def __init__(self, probe, start):
        self.probe = probe
        self.start = start

    def record(self, _stream):
        self.probe.note("begin" if self.start else "end")
        if self.start and self.probe.primed:
            self.probe.timed = True

    def synchronize(self):
        self.probe.note("wait")
        self.probe.primed = True
        self.probe.timed = False

    def elapsed_time(self, _end):
        return 1.0


class Probe:
    def __init__(self, namespace, fault):
        self.trace = []
        self.calls = Counter()
        self.timed_calls = Counter()
        self.timed_writes = Counter()
        self.clock_ns = 0
        self.event_count = 0
        self.primed = False
        self.timed = False
        self.workspace = None
        self.fault = fault
        width = 262145
        _, _, lengths, directed = namespace["controls"](width, 2, "directed")
        k = namespace["K"]
        self.ids = [directed.get(row, list(range(min(n, k))) + [-1] * max(0, k - n))
                    for row, n in enumerate(lengths)]
        scores = SimpleNamespace(device="inert", numel=lambda: width * len(lengths), element_size=lambda: 2)
        self.inputs = (scores, None, None, lengths, directed, 9141)

    def note(self, name):
        if self.primed:
            self.trace.append(name)

    def clock(self):
        self.note("clock")
        self.clock_ns += 1000
        return self.clock_ns

    def create_event(self, *, enable_timing):
        assert enable_timing
        self.event_count += 1
        return Event(self, self.event_count == 1)

    def equal(self, left, right):
        self.note("verify")
        return left.value == right.value

    def segmented_workspace(self, *_args):
        workspace = (SimpleNamespace(numel=lambda: 1, element_size=lambda: 4),)
        if self.workspace is None:
            self.workspace = workspace
        return workspace

    def write(self, out, role):
        self.note("invoke")
        self.calls[role] += 1
        if self.timed:
            self.timed_calls[role] += 1
        skip_all = self.fault == "after-first" and self.calls[role] > 1
        skip_one = self.timed and self.fault == (role, self.timed_calls[role])
        if not (skip_all or skip_one):
            out.value = self.ids
            if self.timed:
                self.timed_writes[role] += 1

    def index_topk(self, out, *_args):
        self.write(out, "stock")

    def index_topk_parallel(self, out, *_args, workspace):
        self.write(out, "segmented_reuse" if workspace is self.workspace else "segmented_first")


def exercise(namespace, fault=None, *, blocks=2):
    run = namespace["run_panel"]
    probe = Probe(namespace, fault)
    torch = SimpleNamespace(empty=lambda *_a, **_kw: Tensor(probe), int32=object(), equal=probe.equal,
                            cuda=SimpleNamespace(Event=probe.create_event))
    stream = SimpleNamespace(device="inert", synchronize=lambda: probe.note("fence"))
    with patch.dict(run.__globals__, inputs=lambda *_args: probe.inputs, perf_counter_ns=probe.clock,
                    BLOCKS=blocks, WARMUPS=1):
        result = run(torch, probe, stream, 262145, 2, "directed")
    return probe, result


class TimedWriteTests(unittest.TestCase):
    def test_all_visits_fence_before_host_clock_and_verify_after(self):
        probe, result = exercise(runpy.run_path(BENCH))
        visits = sum(len(row["samples"]) for row in result["comparisons"].values())
        self.assertEqual(visits, 16)
        self.assertEqual(probe.timed_calls, probe.timed_writes)
        interval = ["poison", "fence", "clock", "begin", "clock", "invoke", "clock", "end", "wait", "clock", "verify"]
        self.assertEqual(probe.trace, interval * visits + ["verify"] * 3)

    def test_no_op_after_initial_parity_is_rejected(self):
        with self.assertRaisesRegex(ValueError, r"stock did not write exact stock IDs .* block 0, slot 0"):
            exercise(runpy.run_path(BENCH), "after-first")

    def test_middle_destination_no_op_is_rejected_in_each_segmented_arm(self):
        for role in ("segmented_first", "segmented_reuse"):
            with self.subTest(role=role), self.assertRaisesRegex(
                ValueError, rf"{role} did not write exact stock IDs .* block 0, slot 2"
            ):
                exercise(runpy.run_path(BENCH), (role, 2))


if __name__ == "__main__":
    unittest.main()
