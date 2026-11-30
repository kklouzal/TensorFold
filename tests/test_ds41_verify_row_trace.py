import hashlib
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tensorfold.families.deepseek_v4.cuda import verify_row_trace as trace


class VerifyRowTraceTests(unittest.TestCase):
    def test_binds_frozen_request_and_accepts_one_identity_per_mode(self):
        prompt = [1] * trace.PROMPT_TOKENS
        digest = hashlib.sha256(",".join(map(str, prompt)).encode()).hexdigest()
        recorder = trace.VerifyRowTrace(0, 129_280, 7)
        sample = SimpleNamespace(seed=trace.SAMPLED_SEED, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0)
        stream = SimpleNamespace(sampling=sample, count=512, prompt=prompt, draft=True, stop_eos=False,
                                 owed=(), token_limit=None, constraint=None, history=None, probabilities=None,
                                 forced=None, cached=0, sid=1)
        with patch.dict(trace.PROMPT_SHA256, sampled=digest):
            recorder.check_request("sampled", stream, 8192)
            recorder.check_request("sampled", stream, 8193)
            stream.sid = 2
            with self.assertRaisesRegex(ValueError, "one frozen request"):
                recorder.check_request("sampled", stream, 8192)
            sample.seed += 1
            with self.assertRaisesRegex(ValueError, "exact cold C1"):
                recorder.check_request("sampled", stream, 8192)

    def test_records_candidate_overlap_shard_word_and_post_ack_reach(self):
        events = []

        class Logits:
            dtype, shape = "f32", (8, 16_160)

            def __getitem__(self, row):
                assert row == 5
                return self

            def view(self, dtype):
                assert dtype == "i32"
                return {4524: -1082130432}

        recorder = trace.VerifyRowTrace(0, 129_280, 7)
        choices = [(value, None) for value in range(100, 108)]
        with (patch.object(trace, "_emit", events.append),
              patch.dict(sys.modules, torch=SimpleNamespace(float32="f32", int32="i32"))):
            recorder.shards(1, 1, 0, 0, [(0, 8192, 1)], None, 0)
            # Token 8203 is candidate row 5 after anchor 8197, but only one row was committed.
            recorder.shards(2, 1, 0, 0, [(0, 8197, 9)], Logits(), 0)
            recorder.decision(2, "greedy", 0, 8197, 9, list(range(7)), choices, [100], [100])
        shard, decision = events
        self.assertEqual((shard["target_position"], shard["verify_row"], shard["logit_words"]),
                         (8203, 5, [[4524, -1082130432]]))
        self.assertEqual((decision["sequence"], decision["slot"], decision["reached"], decision["commit_keep_count"]),
                         (2, 0, False, 1))
        self.assertEqual(decision["target_choices"], list(range(100, 108)))
        with self.assertRaisesRegex(ValueError, "repeated or non-progressing"):
            recorder.shards(3, 1, 0, 0, [(0, 8197, 9)], None, 0)
        with self.assertRaisesRegex(ValueError, "unmasked C1"):
            recorder.shards(3, 1, 1, 0, [(0, 8198, 9)], None, 0)
