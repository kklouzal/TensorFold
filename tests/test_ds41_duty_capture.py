"""Host-only controls for the private real-command owner hook."""
import ast
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import time
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

from tools.ds41_duty_capture import (Leader, Scope, Worker, START, STOP, TAG, consensus,
                                    token_sha)

C = SimpleNamespace(OP_STEP=3, OP_LAYERS=4, F_AHEAD=1 << 18, F_COMPACT=1 << 19,
                    F_SCORE=1 << 20, F_IMAGE=1 << 22)
OTHER = 8


class Backend:
    def __init__(self):
        self.opened = self.stopped = False
        self.labels = []
        self.report = None

    def start(self):
        assert not self.opened
        self.opened = True

    @contextmanager
    def span(self, label):
        assert self.opened and not self.stopped
        self.labels.append(label)
        yield

    def finish(self, report):
        assert self.opened and not self.stopped
        self.report = deepcopy(report)
        self.stopped = True


class Shape:
    def __init__(self, count):
        self.count = count
        self.index_context = 32768
        self.graph = object()

    def run(self):
        return "captured"


class Graphs:
    def __init__(self):
        self.last = None
        self.shapes = {(n, 32768): Shape(n) for n in (1, 15, 16)}

    def bucket(self, rows):
        return rows

    def index_class(self, _bucket, _rows):
        return 32768

    def run(self, rows):
        shape = self.shapes[(len(rows), 32768)]
        value = shape.run()
        self.last = (shape, len(rows))
        return value


class Engine:
    def __init__(self, rank, cohort):
        self.rank, self.world, self.cohort = rank, 8, cohort
        self.graphs = Graphs()
        self.part = None
        self.executed = []
        self.pipes = SimpleNamespace(acknowledge=cohort.ack.append, acknowledgments=cohort.responses)
        self.scheduler = SimpleNamespace(request_runtime=lambda publish: publish())

    def announce(self, op, a=0, b=0, c=0, d=0, ids=()):
        self.cohort.wire.append(op)
        for follower in self.cohort.engines[1:]:
            follower._run(op, a, b, c, d, list(ids))
        return self._run(op, a, b, c, d, list(ids))

    def _run(self, op, a, b, c, d, ids):
        self.executed.append(op)
        if self.cohort.fail == op:
            raise ValueError("original native failure")
        if op == C.OP_STEP and d & 65535:
            self.part = object()
        elif op == C.OP_LAYERS:
            self.part = None
        elif op == C.OP_STEP and a == b == c:
            return self.graphs.run([ids[i:i + 3] for i in range(0, 3 * a, 3)])
        return "ordinary"

    def step(self, rows, flags):
        entries = [item for row in rows for item in row]
        tokens = [10] * sum(row[2] for row in rows)
        logits = [j for j in range(len(rows))]
        return self.announce(C.OP_STEP, len(rows), len(tokens), len(logits), flags, entries + tokens + logits)


class Decoder:
    def __init__(self, engine):
        self.e = engine
        self.streams = {i: SimpleNamespace(prompt=[i], sid=i, slot=i, done=False) for i in range(16)}
        self.new = SimpleNamespace(prompt=[100], sid=20, slot=20, done=False, background=False)
        self.filling, self.split = [], None

    def _fill(self):
        if not self.split:
            self.e.announce(OTHER)  # Unrelated cleanup before the real first cold STEP.
            result = self.e.step([(20, 0, 2)], 1)
            self.split = (self.new, None, 1)
            return result
        return self.e.announce(C.OP_LAYERS, 2)

    def _launch(self, live, pending):
        return self.e.step([(s.slot, 8192, 1) for s in live], C.F_COMPACT)

    def _launch_ahead(self):
        return self.e.step([(s.slot, 8193, 1) for s in self.streams.values()], C.F_COMPACT | C.F_AHEAD)


class Cohort:
    def __init__(self, *, require_ahead=True):
        self.ack, self.wire = [], []
        self.fail = None
        self.engines = [Engine(i, self) for i in range(8)]
        e = self.engines[0]
        self.decoder = e.decoder = Decoder(e)
        self.scope = Scope("mixed", token_sha([100]), tuple(token_sha([i]) for i in range(16)),
                           4, 10, require_ahead=require_ahead)
        self.backends = [Backend() for _ in self.engines]
        self.workers = [Worker(engine, C, self.scope, backend)
                        for engine, backend in zip(self.engines, self.backends, strict=True)]
        for engine, worker in zip(self.engines, self.workers, strict=True):
            engine._run = worker.run
        self.leader = Leader(e, C, self.scope, self.workers[0])
        e.announce = self.leader.announce
        self.leader.bind()

    def responses(self, *, timeout_s):
        assert timeout_s == 15
        responses = self.ack[:]
        self.ack.clear()
        return responses

    def open(self):
        assert self.engines[0].step([(0, 0, 1)], 0) == "captured"
        assert not any(backend.opened for backend in self.backends)
        self.leader.arm("0" * 64)
        self.decoder.filling = [self.decoder.new]
        self.decoder._fill()

    def reports(self):
        return [backend.report | {"pid": i + 1, "tid": i + 1} for i, backend in enumerate(self.backends)]


class CaptureTest(unittest.TestCase):
    def test_ordinary_then_real_typed_split_and_ahead_wire(self):
        cohort = Cohort()
        cohort.open()
        self.assertEqual(cohort.wire[:5], [C.OP_STEP, OTHER, START, TAG, C.OP_STEP])
        d = cohort.decoder
        self.assertEqual(d._launch(list(d.streams.values()), {}), "captured")
        d._fill()
        self.assertEqual(d._launch_ahead(), "captured")
        reports = cohort.reports()
        rows = reports[0]["raw_commands"]
        self.assertEqual([row["kind"] for row in rows], ["prefill", "decode", "prefill", "decode"])
        self.assertEqual(rows[1]["graph_key"], [16, 32768])
        self.assertTrue(rows[3]["ahead"])
        self.assertEqual(rows[3]["ahead_from_key"], [16, 32768])
        self.assertEqual(consensus(reports)["commands"], 4)
        self.assertFalse(consensus(reports)["native_loss_verified"])
        self.assertTrue(all(b.labels == [f"tf-duty:mixed:{j}" for j in range(4)] for b in cohort.backends))
        self.assertEqual(cohort.wire[-1], STOP)
        self.assertEqual(d._launch_ahead(), "captured")
        self.assertTrue(all(len(b.labels) == 4 for b in cohort.backends))
        reports[7]["raw_commands"][0]["kind"] = "decode"
        with self.assertRaisesRegex(RuntimeError, "physically differs"):
            consensus(reports)

    def test_prefill_can_be_a_real_one_row_graph(self):
        cohort = Cohort(require_ahead=False)
        worker = cohort.workers[1]
        worker.run(START, 0, 0, 0, 0, [])
        worker.run(TAG, 0, 1, C.OP_STEP, 0, [1, 1, 1, 0])
        worker.run(C.OP_STEP, 1, 1, 1, 0, [20, 0, 1, 10, 0])
        self.assertEqual(worker.rows[0]["kind"], "prefill")
        self.assertEqual(worker.rows[0]["graph_key"], [1, 32768])

    def test_untagged_foreign_worker_and_native_failure(self):
        cohort = Cohort()
        cohort.open()
        with patch("tools.ds41_duty_capture.get_native_id", return_value=0):
            with self.assertRaisesRegex(RuntimeError, "foreign ranked dispatch"):
                cohort.decoder._launch(list(cohort.decoder.streams.values()), {})
        with self.assertRaisesRegex(RuntimeError, "missing rank-zero"):
            cohort.workers[1].run(OTHER, 0, 0, 0, 0, [])
        cohort.fail = C.OP_STEP
        with self.assertRaisesRegex(ValueError, "original native failure"):
            cohort.decoder._launch(list(cohort.decoder.streams.values()), {})
        self.assertNotIn(STOP, cohort.wire)
        self.assertTrue(all(not b.stopped for b in cohort.backends))

    def test_actual_split_cancel_closes_incomplete_before_stock_drop(self):
        # Compile the exact inspected decoder method without importing CUDA.
        engine = Path(__file__).resolve().parents[1] / "src/tensorfold/families/deepseek_v4/cuda/engine.py"
        tree = ast.parse(engine.read_bytes())
        decoder = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Decoder")
        methods = [node for node in decoder.body if isinstance(node, ast.FunctionDef)
                   and node.name in ("cancel", "_release_tower_handles")]
        env = {"OP_LAYERS": C.OP_LAYERS, "time": time}
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(engine), "exec"), env)

        cohort = Cohort()
        cohort.open()
        d = cohort.decoder
        d.finishing = d.timing = d.e.layer_marks = None
        d._release_tower_handles = MethodType(env["_release_tower_handles"], d)
        other = SimpleNamespace(done=False)
        d.filling.append(other)
        seen = []

        def probe(run, rank):
            def wrapped(op, a, b, c, flags, ids):
                if op == C.OP_LAYERS:
                    self.assertEqual((a, b, c, flags, ids), (-1, 0, 0, 0, []))
                    self.assertIsNone(d.split)
                    self.assertIn(d.new, d.filling)  # Actual cancel retires it later.
                    self.assertTrue(cohort.backends[rank].stopped)
                    seen.append(rank)
                return run(op, a, b, c, flags, ids)
            return wrapped

        for rank, worker in enumerate(cohort.workers):
            worker.original = probe(worker.original, rank)
        self.assertEqual(env["cancel"](d, [d.new]), [d.new])
        self.assertTrue(d.new.done)
        self.assertEqual(d.filling, [other])
        self.assertFalse(other.done)
        self.assertEqual(cohort.wire[-2:], [STOP, C.OP_LAYERS])
        self.assertEqual(sorted(seen), list(range(8)))
        self.assertTrue(all(engine.part is None for engine in cohort.engines))
        self.assertTrue(all(not row["window_complete"] for row in cohort.reports()))
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            consensus(cohort.reports())

    def test_cut_window_if_actual_incumbent_leaves(self):
        cohort = Cohort()
        cohort.open()
        cohort.decoder.streams[0].done = True
        cohort.decoder._launch(list(cohort.decoder.streams.values())[1:], {})
        self.assertTrue(all(not row["window_complete"] for row in cohort.reports()))
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            consensus(cohort.reports())


if __name__ == "__main__":
    unittest.main()
