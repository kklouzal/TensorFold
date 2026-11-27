"""Host-only coverage of the optional Gemma pressure witness."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from tools import gemma4_pressure_allocator as probe


def segment(pool, size, allocated, active, blocks):
    row = {"device": 0, "segment_pool_id": pool, "total_size": size,
           "allocated_size": allocated, "active_size": active}
    if blocks is not None:
        row["blocks"] = [{"state": state, "size": count} for state, count in blocks]
    return row


class Cuda:
    def __init__(self, *, backend="native", snapshot=True, pending=True):
        self.backend = backend
        self.snapshot = snapshot
        self.pending = pending
        self.memory = self

    @staticmethod
    def mem_get_info(_):
        return 300, 800

    @staticmethod
    def memory_reserved(_):
        return 270

    @staticmethod
    def memory_allocated(_):
        return 160

    def get_allocator_backend(self):
        return self.backend

    @staticmethod
    def memory_stats(_):
        return {"allocated_bytes.all.peak": 190, "reserved_bytes.all.peak": 350,
                "active_bytes.all.current": 170, "inactive_split_bytes.all.current": 30,
                "num_alloc_retries": 2, "num_ooms": 0}

    @staticmethod
    def memory_stats_as_nested_dict(_):
        return {"reserved_bytes_by_private_pools": {
            (5, 0): {"all": {"current": 120, "peak": 180}}, (6, 0): {"all": {"current": 0, "peak": 50}},
        }}

    def memory_snapshot(self, *, include_traces):
        assert include_traces is False
        if not self.snapshot:
            raise TypeError("allocator snapshot unavailable")
        blocks = [("active_allocated", 60), ("active_awaiting_free", 10), ("inactive", 30)]
        return [segment((0, 0), 100, 60, 70, blocks if self.pending else None),
                segment((0, 0), 50, 0, 0, [("inactive", 50)]),
                segment((5, 0), 120, 100, 100, [("active_allocated", 100), ("inactive", 20)])]


def torch_with(**settings):
    return SimpleNamespace(cuda=Cuda(**settings), version=SimpleNamespace(git_version=probe.TORCH_GIT, cuda="12.9"))


def engine_fields():
    graph = SimpleNamespace(pool=lambda: (5, 0))
    return {"rank": 0, "target": SimpleNamespace(device=SimpleNamespace(index=0)),
            "shapes": {1: SimpleNamespace(graph=graph)}, "_ring_witness": {}}


def actor():
    class Engine:
        def __init__(self):
            vars(self).update(engine_fields())
            self.ops = []

        def _run(self, op, a, b, c, d, ids):
            if d == -4:
                raise RuntimeError("stock pressure failure")
            self.ops.append((op, a, b, c, d, ids))
            if op == 1:
                self._ring_witness["last_batch"] = [(slot, 14) for slot in range(15)]
            if op == 2 and b == probe.LATE_START:
                self._ring_witness["late_slot"] = a
            return (op, a, b, c)

    return Engine


OPS = SimpleNamespace(OP_BATCH=1, OP_FORWARD=2, OP_ATTACH=3)


class AllocatorPressureTest(unittest.TestCase):
    def test_native_segments_private_peaks_and_pending_state(self):
        report = probe.observe_allocator(torch_with(), SimpleNamespace(**engine_fields()))
        ordinary, graph = report["segments_by_pool"]
        self.assertEqual(report["allocated_bytes"], 160)
        self.assertEqual(report["reserved_bytes"], 270)
        self.assertEqual(report["graph_pool_ids"], [[5, 0]])
        self.assertEqual(report["counters"]["inactive_split_bytes"], 30)
        self.assertEqual(ordinary["wholly_inactive_segment_bytes"], 50)
        self.assertEqual(ordinary["inactive_in_live_segment_bytes"], 30)
        self.assertEqual(ordinary["pending_free_bytes"], 10)
        self.assertEqual(graph["pending_free_bytes"], 0)
        self.assertEqual(report["private_pool_peaks"], [
            {"pool_id": [5, 0], "reserved_bytes": 120, "peak_reserved_bytes": 180},
            {"pool_id": [6, 0], "reserved_bytes": 0, "peak_reserved_bytes": 50},
        ])

    def test_unsupported_api_or_pending_state_is_not_inferred(self):
        engine = SimpleNamespace(**engine_fields())
        report = probe.observe_allocator(torch_with(snapshot=False), engine)
        self.assertEqual(report["reserved_bytes"], 270)
        self.assertIsNone(report["segments_by_pool"])
        self.assertIsNone(report["private_pool_peaks"])
        report = probe.observe_allocator(torch_with(pending=False), engine)
        self.assertEqual(report["segments_by_pool"][0]["active_bytes"], 70)
        self.assertIsNone(report["segments_by_pool"][0]["pending_free_bytes"])
        report = probe.observe_allocator(torch_with(backend="cudaMallocAsync"), engine)
        self.assertIsNone(report["segments_by_pool"])
        self.assertIsNone(report["counters"]["inactive_split_bytes"])
        self.assertEqual(report["allocated_bytes"], 160)

    def test_workload_and_four_observed_rank_boundaries(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            marks = output / "owners"
            marks.mkdir()
            cls = actor()
            probe.install_rank_probe(cls, OPS, torch_with(), marks, output)
            engine = cls()
            actions = []
            tokens = object()

            def reserved(tape):
                self.assertIs(tape, tokens)
                actions.append("stock-reservations-retired")
                return "first"

            def prefix(tape):
                self.assertIs(tape, tokens)
                self.assertTrue((marks / "post_reservation_retirement.ready").is_file())
                engine._run(OPS.OP_ATTACH, 0, 1280, 0, 0, [])
                actions.append("stock-prefix-complete")
                return "second"

            def idle():
                actions.append("actual-idle-confirmed")

            def mixed(witness, tape):
                self.assertIs(witness, driver)
                self.assertIs(tape, tokens)
                self.assertTrue((marks / "post_prefix.ready").is_file())
                engine._run(OPS.OP_ATTACH, 0, 262400, 0, 0, [])
                engine._run(OPS.OP_FORWARD, 0, 0, 40, 0, [])
                engine._run(OPS.OP_BATCH, 0, 0, 15, 0, [])
                engine._run(OPS.OP_ATTACH, 15, 262400, 0, 0, [])
                engine._run(OPS.OP_FORWARD, 15, 0, 1024, 0, [])
                engine._run(OPS.OP_FORWARD, 15, probe.LATE_START - 1024, 1024, 0, [])
                engine._run(OPS.OP_FORWARD, 15, probe.LATE_START, 1024, 0, [])
                actions.append("stock-mixed-complete")
                return "third"

            driver = SimpleNamespace(reserved=reserved, prefix=prefix, idle=idle)
            self.assertEqual(probe.drive(driver, tokens, mixed, marks),
                             {"reserved": "first", "prefix": "second", "late": "third"})
            self.assertEqual(actions, ["stock-reservations-retired", "stock-prefix-complete",
                                       "actual-idle-confirmed", "stock-mixed-complete"])
            result = probe.collect(output, (0,))
            self.assertTrue(result["complete"])
            self.assertEqual(tuple(r["phase"] for r in result["readpoints"]), probe.PHASES)
            self.assertEqual([r["operator"] for r in result["readpoints"]],
                             ["OP_ATTACH", "OP_ATTACH", "OP_FORWARD", "OP_FORWARD"])
            self.assertEqual([r["command_args"][1] for r in result["readpoints"]], [1280, 262400, 0, probe.LATE_START])
            self.assertEqual([r["side"] for r in result["readpoints"]], ["before", "before", "before", "after"])
            self.assertEqual([r["last_decode_peers"] for r in result["readpoints"]], [None, None, 15, 15])

    def test_missed_boundary_preserves_workload_and_reports_missing(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            cls = actor()
            probe.install_rank_probe(cls, OPS, torch_with(), output, output)
            engine = cls()
            # Both signals existed before the first command, so no reservation
            # sample can genuinely be tied to the earlier boundary.
            for phase in probe.BOUNDARIES:
                probe.mark_boundary(output, phase)
            want = (OPS.OP_FORWARD, 15, 0, 1024)
            self.assertEqual(engine._run(*want, 0, []), want)
            with self.assertRaisesRegex(RuntimeError, "stock pressure failure"):
                engine._run(*want, -4, [])
            result = probe.collect(output, (0,))
            self.assertFalse(result["complete"])
            self.assertEqual(result["readpoints"], [])
            self.assertEqual(len(result["unavailable_readpoints"]), 4)
