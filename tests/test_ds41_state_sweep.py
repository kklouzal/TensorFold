import io
import json
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

from tensorfold.cuda.streams import Stream
from tensorfold.families.deepseek_v4.cuda import state_sweep, verify_row_trace


class StateSweepTests(unittest.TestCase):
    def test_frozen_sweep_accepts_a_real_unplaced_stream(self):
        prompt = [0] * 8192
        sampling = SimpleNamespace(seed=verify_row_trace.SAMPLED_SEED, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0)
        stream = Stream(prompt, 512, sampling=sampling, stop_eos=False)
        self.assertFalse(hasattr(stream, "forced"))
        checksum = sha256(",".join(map(str, prompt)).encode()).hexdigest()
        with patch.dict(verify_row_trace.PROMPT_SHA256, {"sampled": checksum}):
            state_sweep.StateSweep("serial").check_request(stream, 0)
        self.assertIsNone(stream.forced)

    @patch.object(state_sweep, "capture_sweep_state")
    def test_serial_cuts_are_contiguous_bounded_and_require_keyed_graph(self, capture):
        probe = state_sweep.StateSweep("serial")
        engine = object()

        def take(frontier, slot=0, sampled=True):
            probe.before_ordinary(engine, [(slot, frontier, 1)], compact=True, sampled=sampled, full=False)

        take(8191)
        with self.assertRaisesRegex(ValueError, "keyed decode graph"):
            take(8192, sampled=False)
        with self.assertRaisesRegex(ValueError, "skipped"):
            take(8193)
        last = state_sweep.SWEEP_LAST
        for frontier in range(8192, last + 1):
            take(frontier)
        with self.assertRaisesRegex(ValueError, "repeated"):
            take(last)
        take(last + 1)
        self.assertEqual([c.args for c in capture.call_args_list],
                         [(engine, 0, "serial", frontier) for frontier in range(8192, last + 1)])

    @patch.object(state_sweep, "capture_sweep_state")
    def test_draft_captures_initial_and_only_committed_in_range_states(self, capture):
        probe = state_sweep.StateSweep("draft")
        engine = object()
        output = io.StringIO()
        anchors = list(range(8192, state_sweep.SWEEP_LAST + 1, 8))
        with redirect_stdout(output):
            for sequence, anchor in enumerate(anchors):
                entry = (0, anchor, 343)
                probe.before_verify(engine, sequence, (entry,), sampled=1, full=False, depth=7)
                with self.assertRaisesRegex(ValueError, "expected draft frame"):
                    probe.after_commit(engine, sequence + 1, ((0, 8),))
                probe.after_commit(engine, sequence, ((0, 8),))
                drafts = list(range(7))
                probe.published(sequence, entry, drafts, [*drafts, 343])
        self.assertEqual([c.args[-1] for c in capture.call_args_list], anchors)
        self.assertEqual(capture.call_args_list[0].kwargs, {"sequence": 0, "anchor": 8192})
        self.assertEqual(capture.call_args_list[4].kwargs, {"sequence": 3, "anchor": 8216, "keep": 8})
        frames = [json.loads(line.removeprefix(state_sweep.FRAME_MARKER)) for line in output.getvalue().splitlines()]
        self.assertEqual(len(frames), len(anchors))
        self.assertEqual((frames[-1]["anchor"], frames[-1]["frontier"], frames[-1]["keep"]),
                         (anchors[-1], anchors[-1] + 8, 8))
        probe.before_verify(engine, len(anchors), ((0, anchors[-1] + 8, 343),), sampled=1, full=False, depth=7)
        probe.after_commit(engine, len(anchors), ((0, 8),))
        self.assertEqual(capture.call_count, len(anchors))
