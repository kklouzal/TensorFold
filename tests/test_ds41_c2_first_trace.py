import io
import json
from contextlib import redirect_stdout
import unittest
from unittest.mock import MagicMock, patch

from tensorfold.families.deepseek_v4.cuda import c2_first_trace


class C2FirstTraceTests(unittest.TestCase):
    def test_receipt_reads_only_the_graph_owned_first_row(self):
        probe = c2_first_trace.C2FirstTrace("draft")
        operands = [MagicMock() for _ in range(3)]
        snapshots = [object() for _ in range(3)]
        for operand, snapshot in zip(operands, snapshots, strict=True):
            operand.__getitem__.return_value.clone.side_effect = [object(), snapshot]
        probe.save(2, *operands)
        probe.save(2, *operands)
        for operand in operands:
            self.assertEqual([item.args for item in operand.__getitem__.call_args_list], [(0,), (0,)])
        output = io.StringIO()
        with (redirect_stdout(output), patch.object(c2_first_trace, "_fingerprint",
                                                   side_effect=lambda tensor: snapshots.index(tensor))):
            probe.emit(7, 0, 8192, 5)
            probe.emit(7, 0, 8192, 5)
        line, = output.getvalue().splitlines()
        self.assertEqual(json.loads(line.removeprefix(c2_first_trace.MARKER)), {
            "schema": 1, "rank": 7, "role": "draft", "slot": 0, "position": 8192, "input_id": 5,
            "fields": {"2": {"input": 0, "values": 1, "scores": 2}},
        })
