"""CPU checks for the private FIFO teacher evidence join."""

from collections import namedtuple
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import local_pipeline_fifo_teacher as teacher
from local_pipeline_http import check_teacher_output_credit, check_teacher_records, check_teacher_selector_parity


class FifoTeacherReceipts(unittest.TestCase):
    def test_official_corpus_is_complete(self):
        tokens = Path(__file__).resolve().parents[3] / "tools/quality_eval/corpus-v1.ds41.tokens.json"
        documents = teacher.frozen_documents(tokens)
        self.assertEqual(len(documents), 16)
        self.assertEqual(sum(len(doc.prompt) for doc in documents), 4522)
        self.assertEqual(sum(len(doc.continuation) - 1 for doc in documents), 2645)

    def test_short64_has_its_own_bounded_corpus_contract(self):
        tokens = Path(__file__).resolve().parents[3] / "tools/quality_eval/corpus-v1.ds41.tokens.json"
        spec = teacher.corpus_spec(True)
        self.assertEqual((spec.document_count, spec.file_limit, spec.phase_counts, spec.frame_limit, spec.minimum_reply),
                         (64, 159336, (9984, 22764), 22828, 2))
        self.assertNotEqual(spec.tokens_sha256, teacher.corpus_spec().tokens_sha256)
        with self.assertRaisesRegex(ValueError, "exact official DS41 tokens"):
            teacher.frozen_documents(tokens, short64=True)

    def test_follower_checks_the_actual_sampled_frame_seed(self):
        tokens = Path(__file__).resolve().parents[3] / "tools/quality_eval/corpus-v1.ds41.tokens.json"
        documents = teacher.frozen_documents(tokens)
        doc = documents[0]

        class Dispatch:
            _vocabulary, _slot_count, _max_tokens, _step_sequence = teacher.VOCABULARY, 32, 8192, 0

            @property
            def capacity(self):
                raise RuntimeError("follower has no scheduler capacity authority")

        dispatch = Dispatch()
        handle = namedtuple("Handle", "slot generation")(0, 1)
        dispatch._live = {handle: SimpleNamespace(cursor=0, prefill_done=False,
                                                 capacity=len(doc.prompt) + len(doc.continuation))}
        item = SimpleNamespace(handle=handle, ids=doc.prompt)
        seed = teacher.teacher_seed(doc.id)
        policy = SimpleNamespace(seed=seed ^ 1, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0)
        row = SimpleNamespace(position=len(doc.prompt), source=len(doc.prompt) - 1, sampling=policy)
        prepared = b"", (row,), (len(doc.prompt),), len(doc.prompt)
        with self.assertRaisesRegex(ValueError, "frozen seed"):
            teacher.FifoTeacher(dispatch, documents, mode="sampled")._teacher_frame(b"offer", (item,), prepared)
        policy.seed = seed
        frame = teacher.FifoTeacher(dispatch, documents, mode="sampled")._teacher_frame(b"offer", (item,), prepared)
        self.assertEqual(frame.forced[0].seed, seed)
        self.assertEqual(frame.seal, b"\x00PP2FIFO-TEACHER\x01" + bytes.fromhex(teacher.TOKENS_SHA256)
                         + b"sampled\x01\x00" + frame.forced[0].packed())

    def records(self):
        docs = (teacher.Document("alpha", "text", (1, 2), (3, 4)),
                teacher.Document("beta", "text", (5, 6), (7, 8)))
        args = SimpleNamespace(teacher_documents=docs, teacher_mode="sampled", teacher_width=2, slots=2,
                               ordered_unfiltered_sampling=False, unsorted_unfiltered_sampling=True)
        identity = {"schema": 1, "mode": "sampled", "tokens_sha256": teacher.TOKENS_SHA256,
                    "phase_counts": [4, 2], "documents": [doc.id for doc in docs],
                    "selector": {"leader_only": False, "ordered_unfiltered": False, "unsorted_unfiltered": True}}
        records = [{"fifo_teacher": {**identity, "rank": rank, "frames": []}} for rank in range(8)]

        def score(position, token, origin=None):
            return {"position": position, "id": token, "logprob": -2.0,
                    "top": [[idx, -2.0 - idx] for idx in range(teacher.TOP)],
                    **({"origin": origin} if origin is not None else {})}

        for sequence, (members, offset) in enumerate((((0,), 0), ((1,), 0), ((0, 1), 1))):
            forced, feedback, normalized = [], [], []
            for index, slot in enumerate(members):
                doc = docs[slot]
                token = doc.continuation[offset]
                forced.append({"index": index, "doc": doc.id, "slot": slot, "generation": 1,
                               "source": index if offset else 1, "position": 2 + offset, "id": token,
                               "seed": teacher.teacher_seed(doc.id)})
                feedback.append({"index": index, "id": token, "raw_fp32": "0000803f"})
                normalized.append({"row_index": index, "selector_token": 100,
                                   "selector_raw_fp32": "00000040", "forced_raw_fp32": "0000803f",
                                   "score": score(2 + offset, token, [0, 1] if offset else "prompt-end")})
            common = {"step_sequence": sequence, "command_sha256": f"{sequence:064x}",
                      "frame_sha256": f"{sequence + 10:064x}", "width": len(members),
                      "input_rows": 2, "forced": forced}
            for rank, record in enumerate(records):
                row = deepcopy(common)
                if rank == 0:
                    row.update(feedback=feedback, command_acknowledged=True)
                if rank == 4:
                    row.update(scores=normalized, prompt_scores=[] if offset else [score(1, docs[members[0]].prompt[1])])
                record["fifo_teacher"]["frames"].append(row)
        stats = {"drafts": False, "cached": 0, "drafted": 0, "accepted": 0, "committed_output_tokens": 2,
                 "rounds": 1, "output_ownership": {"maximum_token_ids": 2, "published_token_ids": 2,
                 "consumer_dequeued_token_ids": 2, "production_capacity_tokens": 1, "queued_token_ids": 0,
                 "queued_chunks": 0, "callback_inflight_tokens": 0, "progress_cells": 0,
                 "reserved_production_tokens": 0, "terminal_cells": 0}}
        records[0]["teacher_delivery"] = [{"document": doc.id, "generated_ids": list(doc.continuation),
                                          "seed": teacher.teacher_seed(doc.id), "stats": deepcopy(stats)} for doc in docs]
        return args, records

    @patch.object(teacher, "PHASE_COUNTS", (4, 2))
    def test_join_scores_only_matching_voted_and_delivered_rows(self):
        args, evidence = self.records()
        scores, widths = check_teacher_records(args, evidence)
        self.assertEqual(widths, {2: 1})
        self.assertEqual([[row["id"] for row in doc["prefill"]] for doc in scores], [[2, 3], [6, 7]])
        self.assertEqual([[row["id"] for row in doc["decode"]] for doc in scores], [[4], [8]])

    @patch.object(teacher, "PHASE_COUNTS", (4, 2))
    def test_explicit_credit_binds_all_ranks_and_retired_mailboxes(self):
        for capacity in (1, 2):
            with self.subTest(capacity=capacity):
                args, records = self.records()
                args.teacher_output_credit = capacity
                for record in records:
                    record["fifo_teacher"]["output_credit_tokens"] = capacity
                for row in records[0]["teacher_delivery"]:
                    row["stats"]["output_ownership"]["production_capacity_tokens"] = capacity
                self.assertEqual(check_teacher_records(args, records)[1], {2: 1})
                corrupt = deepcopy(records)
                corrupt[5]["fifo_teacher"]["output_credit_tokens"] = 3 - capacity
                with self.assertRaisesRegex(ValueError, "corpus identity changed"):
                    check_teacher_records(args, corrupt)
                records[0]["teacher_delivery"][0]["stats"]["output_ownership"]["production_capacity_tokens"] = 3 - capacity
                with self.assertRaisesRegex(ValueError, "configured mailbox"):
                    check_teacher_records(args, records)

    def test_teacher_credit_steps_match_replayed_native_widths(self):
        step = {"live_decode": 2, "granted_decode": 2, "output_blocked_decode": 0, "count": 1}
        waiting = {"live_decode": 2, "granted_decode": 0, "output_blocked_decode": 2, "count": 1}
        receipt = {"output_capacity_tokens": 2, "acknowledged_decode_steps": [step.copy()],
                   "credit_plans": [step, waiting], "acknowledged_decode_tokens": 2, "no_runnable_plans": 1}
        self.assertEqual(check_teacher_output_credit(receipt, 2, {2: 1}), {
            "output_credit_tokens": 2, "acknowledged_decode_rows": 2, "decode_frames_by_width": {2: 1},
            "output_blocked_lane_observations": 2, "no_runnable_plans": 1})
        with self.assertRaisesRegex(ValueError, "acknowledged native FIFO"):
            check_teacher_output_credit(receipt, 2, {1: 2})
        with self.assertRaisesRegex(ValueError, "acknowledged native FIFO"):
            check_teacher_output_credit(receipt, 1, {2: 1})
        receipt["acknowledged_decode_steps"][0]["count"] = 2
        with self.assertRaisesRegex(ValueError, "acknowledged native FIFO"):
            check_teacher_output_credit(receipt, 2, {2: 1})

    @patch.object(teacher, "PHASE_COUNTS", (4, 2))
    def test_wrong_frame_ack_raw_bits_or_mailbox_is_rejected(self):
        for rank, field, change in ((7, "frame_sha256", "f" * 64), (0, "command_acknowledged", False),
                                    (0, "feedback", [{"index": 0, "id": 3, "raw_fp32": "00000040"}])):
            with self.subTest(rank=rank, field=field):
                args, evidence = self.records()
                evidence[rank]["fifo_teacher"]["frames"][0][field] = change
                with self.assertRaises(ValueError):
                    check_teacher_records(args, evidence)
        args, evidence = self.records()
        evidence[0]["teacher_delivery"][1]["stats"]["output_ownership"]["reserved_production_tokens"] = 1
        with self.assertRaisesRegex(ValueError, "one-token mailbox"):
            check_teacher_records(args, evidence)
        args, evidence = self.records()
        for record in evidence:
            record["fifo_teacher"]["frames"][0]["forced"][0]["seed"] = 99
        with self.assertRaisesRegex(ValueError, "exact causal"):
            check_teacher_records(args, evidence)

    def selector_receipts(self):
        args, evidence = self.records()
        for record in evidence:
            record["fifo_teacher"]["selector_parity"] = True
        frames = evidence[4]["fifo_teacher"]["frames"]
        for frame in frames:
            for choice in frame["scores"]:
                primary = {"token": choice["selector_token"], "raw_fp32": choice["selector_raw_fp32"]}
                choice["selector_parity"] = {"shared_logits_sha256": "b" * 64, "ordered": primary.copy(),
                                             "sort_free": primary.copy(), "primary_replay_exact": True,
                                             "exact": True}
        return args, evidence, frames

    def test_same_row_diagnostic_counts_an_actual_selector_difference(self):
        args, evidence, frames = self.selector_receipts()
        exact = check_teacher_selector_parity(args, evidence)
        self.assertEqual(exact["checked"], 4)
        self.assertIsNone(exact["first_difference"])
        first = frames[-1]["scores"][0]["selector_parity"]
        first["ordered"]["token"] += 1
        first["exact"] = False
        changed = check_teacher_selector_parity(args, evidence)
        self.assertEqual(changed["token_exact"], 3)
        self.assertEqual(changed["token_and_score_exact"], 3)
        self.assertEqual(changed["first_difference"]["width"], 2)

    def test_same_row_diagnostic_rejects_unbound_primary_choice(self):
        args, evidence, frames = self.selector_receipts()
        first = frames[0]["scores"][0]["selector_parity"]
        first["sort_free"]["raw_fp32"] = "0000803f"
        first["exact"] = False
        with self.assertRaisesRegex(ValueError, "actual primary selection"):
            check_teacher_selector_parity(args, evidence)


if __name__ == "__main__":
    unittest.main()
