import io
import json
from contextlib import redirect_stdout
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from tensorfold.families.deepseek_v4.cuda import same_history, same_history_layer0, same_history_state


class SameHistoryTests(unittest.TestCase):
    def test_pivot_routes_exact_same_ordinary_prefix_once(self):
        for role in ("serial", "grouped"):
            with self.subTest(role=role):
                probe = same_history.SameHistory(role)
                probe.request = 4
                stream = SimpleNamespace(sid=4, out=list(same_history.PREFIX), fed=8223, draft_seed=False, slot=0)
                self.assertFalse(probe.at_pivot((None, [8222])))
                self.assertTrue(probe.at_pivot((None, [8223])))
                with redirect_stdout(io.StringIO()):
                    probe.pivot(stream)
                self.assertEqual(stream.draft_seed, role == "grouped")
                self.assertFalse(probe.at_pivot((None, [8223])))
                with self.assertRaisesRegex(ValueError, "sealed anchor"):
                    probe.pivot(stream)

    def test_state_capture_requires_exact_role_frame_and_current_cuda_observation(self):
        engine = SimpleNamespace(rank=0, w=SimpleNamespace(embed_first=16_160))
        probe = same_history.SameHistory("serial")
        shape = SimpleNamespace(local=[object()], staged={(0, 0): 41400}, next_ids=[26740])
        with patch.object(same_history_state, "capture_state") as state:
            with self.assertRaisesRegex(ValueError, "unexpected target ownership"):
                probe.before_forward(engine, [(0, 8223, 1)], [343], serial=True, sampled=True)
            probe.pivoted = True
            with self.assertRaisesRegex(ValueError, "sealed sampled anchor"):
                probe.before_forward(engine, [(0, 8223, 1)], [1], serial=True, sampled=True)
            probe.before_forward(engine, [(0, 8223, 1)], [343], serial=True, sampled=True)
            state.assert_called_once_with(engine, 0, "serial")
        with patch.object(same_history_state, "capture_logits") as logits:
            probe.observe_serial(engine, [(0, 8224, 1)], shape, compact=True, full=False, sampled=True)
            self.assertFalse(logits.called)
            probe.observe_serial(engine, [(0, 8225, 1)], shape, compact=True, full=False, sampled=True)
            logits.assert_called_once_with(engine, shape.local[0], 16_160, "serial", input_id=41400,
                                           choice=26740, slot=0)
        with self.assertRaisesRegex(ValueError, "actual isolated keyed replay"):
            probe.observe_serial(engine, [(0, 8225, 1)], shape, compact=True, full=False, sampled=True)
        with patch.object(same_history_state, "capture_state") as state:
            with self.assertRaisesRegex(ValueError, "sealed next input"):
                probe.after_serial_prefix(engine, [(1, 8226, 1)], None)
            with self.assertRaisesRegex(ValueError, "sealed next input"):
                probe.after_serial_prefix(engine, [(0, 8226, 1)], [0])
            probe.after_serial_prefix(engine, [(0, 8226, 1)], None)
            with self.assertRaisesRegex(ValueError, "prior anchor capture"):
                probe.after_serial_prefix(engine, [(0, 8226, 1)], None)
            state.assert_called_once_with(engine, 0, "serial", frontier=8226)

    def test_grouped_commit_captures_only_exact_settled_slot_and_frame(self):
        engine = SimpleNamespace(rank=1)
        probe = same_history.SameHistory("grouped")
        with patch.object(same_history_state, "capture_state") as state:
            with self.assertRaisesRegex(ValueError, "exact three-row commit"):
                probe.after_grouped_commit(engine, 0, ((0, 3),))
            probe.before_forward(engine, ((0, 8223, 343),), (), serial=False, sampled=True)
            for sequence, rows in ((1, ((0, 3),)), (0, ((1, 3),)), (0, ((0, 2),))):
                with self.assertRaisesRegex(ValueError, "exact three-row commit"):
                    probe.after_grouped_commit(engine, sequence, rows)
            probe.after_grouped_commit(engine, 0, ((0, 3),))
            with self.assertRaisesRegex(ValueError, "prior anchor capture"):
                probe.after_grouped_commit(engine, 0, ((0, 3),))
            self.assertEqual(state.call_count, 2)
            state.assert_called_with(engine, 0, "grouped", frontier=8226)

    def test_layer_zero_receipt_uses_the_latest_capture_owned_rows_once(self):
        trace = same_history_layer0.LayerZeroTrace("grouped")
        operand = MagicMock()
        warm_rows, graph_rows = Mock(), Mock()
        operand.__getitem__.return_value.clone.side_effect = [warm_rows, graph_rows]
        graph_rows.cpu.return_value = [[1], [2], [3]]
        trace.save(attn_input=operand)
        trace.save(attn_input=operand)
        operand.__getitem__.assert_called_with(slice(None, 3))
        positions, ids = MagicMock(), MagicMock()
        positions.__getitem__.return_value.tolist.return_value = [8223, 8224, 8225]
        ids.__getitem__.return_value.tolist.return_value = [343, 1827, 41400]
        capture = io.StringIO()
        with patch.object(same_history_layer0, "_fingerprint", side_effect=lambda row: row):
            with redirect_stdout(capture):
                trace.emit(1, 0, positions, ids)
                trace.emit(1, 0, positions, ids)
        actual = [json.loads(line.removeprefix(same_history_layer0.MARKER)) for line in capture.getvalue().splitlines()]
        self.assertEqual(actual, [
            {"schema": 1, "role": "grouped", "rank": 1, "slot": 0, "positions": [position],
             "input_ids": [token], "fields": {"attn_input": [[row]]}}
            for position, token, row in ((8223, 343, 1), (8224, 1827, 2), (8225, 41400, 3))
        ])
        warm_rows.cpu.assert_not_called()
