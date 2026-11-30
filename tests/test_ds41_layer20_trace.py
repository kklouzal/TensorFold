import io
import json
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

from tensorfold.families.deepseek_v4.cuda import layer20_trace as trace


class Row:
    def __init__(self, values):
        self.values = list(values)
        self.shape = (len(values),)

    def clone(self):
        return Row(self.values)

    def cpu(self):
        return self

    def sort(self):
        return SimpleNamespace(values=Row(sorted(self.values)))


def fingerprint(row):
    return {"shape": list(row.shape), "dtype": "int32", "sha256": sha256(repr(row.values).encode()).hexdigest()}


def read_record(output):
    line, = output.getvalue().splitlines()
    assert line.startswith(trace.MARKER)
    return json.loads(line.removeprefix(trace.MARKER))


class Layer20TraceTests(unittest.TestCase):
    @patch.object(trace, "_fingerprint", fingerprint)
    def test_graph_uses_single_identified_row_and_retains_its_clone(self):
        for role, anchor, row, sequence in (("serial", 8196, 0, None), ("draft", 8193, 3, 1)):
            with self.subTest(role=role):
                owner = trace.Layer20Trace(role)
                width = 1 if role == "serial" else 8
                projections = [Row([index]) for index in range(width)]
                ranked = [Row(range(511, -1, -1)) for _ in range(width)]
                owner.save(**{name: ranked if name == "top512" else projections for name in trace.FIELDS})
                projections[row].values[0] = -1  # replay scratch may be reused after this boundary
                ids = [9] * width
                ids[row] = trace.INPUT_ID
                output = io.StringIO()
                with redirect_stdout(output):
                    owner.emit(3, 2, range(anchor, anchor + width), ids, sequence=sequence)
                    owner.emit(3, 2, range(anchor, anchor + width), ids, sequence=sequence)
                record = read_record(output)
                self.assertEqual((record["layer"], record["role"], record["rank"], record["slot"]), (20, role, 3, 2))
                self.assertEqual((record["anchor"], record["row"], record["position"], record["input_id"],
                                  record["sequence"]), (anchor, row, 8196, 270, sequence))
                self.assertEqual(record["fields"]["q_low"], fingerprint(Row([row])))
                self.assertNotEqual(record["fields"]["top512"], record["fields"]["top512_sorted"])

    def test_rejects_wrong_native_id_position_or_draft_sequence(self):
        actual_positions = list(range(8193, 8201))
        actual_ids = [343, 1, 2, trace.INPUT_ID, 4, 5, 6, 7]
        wrong_position = actual_positions.copy()
        wrong_position[3] -= 1
        wrong_ids = actual_ids.copy()
        wrong_ids[3] = 0
        for positions, ids, sequence in ((actual_positions, actual_ids, 0), (wrong_position, actual_ids, 1),
                                          (actual_positions, wrong_ids, 1)):
            output = io.StringIO()
            with redirect_stdout(output):
                trace.Layer20Trace("draft").emit(0, 0, positions, ids, sequence=sequence)
            record = read_record(output)
            self.assertIn("actual staged", record["error"])
            self.assertNotIn("fields", record)

    def test_rejects_a_valid_target_without_captured_fields(self):
        output = io.StringIO()
        with redirect_stdout(output):
            trace.Layer20Trace("serial").emit(0, 0, [8196], [270])
        self.assertIn("field coverage", read_record(output)["error"])
