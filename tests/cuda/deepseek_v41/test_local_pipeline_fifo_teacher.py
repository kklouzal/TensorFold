"""CPU checks for the private FIFO teacher evidence join."""

from collections import namedtuple
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import local_pipeline_fifo_teacher as teacher
import local_pipeline_http as endpoint
from local_pipeline_http import (
    check_teacher_head_witness, check_teacher_output_credit, check_teacher_records, check_teacher_selector_parity,
)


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

    def test_frozen_8k_corpus_binds_the_exact_length_and_counts(self):
        documents = [{"id": name, "kind": name, "prompt": [i] * 8192, "continuation": [7, 8]}
                     for i, name in enumerate(("code", "prose"), 1)]
        raw = {"schema": "tensorfold.quality-corpus-tokens", "version": 1, "tokenizer_sha256": "a" * 64,
               "tokenizer_config_sha256": "b" * 64, "template_sha256": "c" * 64, "documents": documents,
               "provenance": {"selection": "exact8k-long-s1", "native_tokenizers": "pinned",
                              "phase_rows": {"prefill": 16384, "decode": 2}}}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tokens.json"

            def publish():
                data = json.dumps(raw).encode()
                path.write_bytes(data)
                return sha256(data).hexdigest()

            digest = publish()
            spec, read = teacher.frozen_8k_documents(path, digest)
            self.assertEqual((spec.exact_prompt_tokens, spec.phase_counts, spec.tokenizer_sha256),
                             (8192, (16384, 2), "a" * 64))
            self.assertEqual(tuple(len(doc.prompt) for doc in read), (8192, 8192))
            with self.assertRaisesRegex(ValueError, "exact official DS41"):
                teacher.frozen_documents(path)
            with self.assertRaisesRegex(ValueError, "exact official DS41"):
                teacher.frozen_8k_documents(path, "b" * 64)
            documents[0]["prompt"].pop()
            raw["provenance"]["phase_rows"]["prefill"] -= 1
            with self.assertRaisesRegex(ValueError, "full exact corpus"):
                teacher.frozen_8k_documents(path, publish())

    def test_long_prompt_heads_share_gather_without_replacing_terminal_projection(self):
        local = object()
        shard = SimpleNamespace(tokens=8192, world=4, rows=2048, size=2048, first=2048)
        state = {"next": 40, "result": local, "shard": shard}
        gathered = SimpleNamespace(shape=(8192, 5120), is_contiguous=lambda: True)
        weight, terminal, fp32_scores, terminal_row = (object() for _ in range(4))
        gather_rows = Mock(return_value=gathered)
        linear = Mock(return_value=SimpleNamespace(float=lambda: fp32_scores))
        target = SimpleNamespace(units=40, c=SimpleNamespace(size=4, gather_rows=gather_rows),
                                 g=SimpleNamespace(hidden=5120), w=SimpleNamespace(rank=1, head=weight), _linear=linear)
        original = Mock(return_value=terminal)
        self.assertEqual(teacher.FifoTeacher._long_prompt_heads(original, target, state, terminal_row, 8192),
                         (terminal, fp32_scores))
        self.assertEqual(state, {"next": 40, "result": local, "shard": shard})
        gather_rows.assert_called_once_with(local, shard)
        original.assert_called_once_with({"next": 40, "result": gathered, "shard": None}, terminal_row)
        linear.assert_called_once_with(gathered, weight)
        with self.assertRaisesRegex(ValueError, "complete unpadded"):
            teacher.FifoTeacher._long_prompt_heads(original, target, state, terminal_row, 8191)
        gather_rows.assert_called_once()

    def test_exact_8k_cli_binds_the_frozen_tokenizer_and_offered_width(self):
        with TemporaryDirectory() as directory:
            tokenizer = Path(directory)
            config = b"{}"
            (tokenizer / "tokenizer.json").write_bytes(config)
            (tokenizer / "tokenizer_config.json").write_bytes(config)
            documents = tuple(teacher.Document(name, name, (i,) * 8192, (7, 8))
                              for i, name in enumerate(("code", "prose"), 1))
            spec = teacher.CorpusSpec("a" * 64, 8192, 2, (16384, 2), 2, 8192, "b" * 64,
                                      sha256(config).hexdigest(), "c" * 64, "pinned")
            identities = {"tokenizer_sha256": spec.tokenizer_sha256, "template_sha256": spec.template_sha256,
                          "tokenizers": spec.tokenizers}
            arguments = ["native", "--plan", "/fixture/plan.json", "--plan-sha256", "d" * 64,
                         "--corpus", "/fixture/timing.txt", "--model", directory, "--tokenizer", directory,
                         "--teacher-corpus", "/fixture/quality.json", "--teacher-8k-sha256", spec.tokens_sha256,
                         "--teacher-output-credit", "2", "--teacher-mode", "greedy", "--teacher-width", "2",
                         "--ordered-unfiltered-sampling", "--describe"]
            output = StringIO()
            with (patch("sys.argv", arguments),
                  patch.object(endpoint.os, "statvfs", return_value=SimpleNamespace(f_flag=endpoint.os.ST_RDONLY)),
                  patch.object(teacher, "frozen_8k_documents", return_value=(spec, documents)),
                  patch.object(endpoint.batch, "frozen_cell", return_value=([], identities)),
                  patch.object(endpoint.batch, "model_context_receipt", return_value={}),
                  patch.object(endpoint, "planned_state", return_value={}),
                  redirect_stdout(output), redirect_stderr(StringIO())):
                endpoint.main()
                manifest = json.loads(output.getvalue())["fifo_teacher"]
                self.assertEqual((manifest["mode"], manifest["cohort_width"], manifest["output_credit_tokens"]),
                                 ("greedy", 2, 2))
                arguments.extend(("--teacher-8k-head-witness", "reference"))
                with self.assertRaises(SystemExit):
                    endpoint.main()
                arguments[arguments.index("--teacher-width") + 1] = "1"
                arguments[arguments.index("--teacher-output-credit") + 1] = "1"
                output.seek(0)
                output.truncate()
                endpoint.main()
                self.assertEqual(json.loads(output.getvalue())["fifo_teacher"]["head_witness"], "reference")
                identities["template_sha256"] = "e" * 64
                with self.assertRaises(SystemExit):
                    endpoint.main()
                arguments[arguments.index("--teacher-width") + 1] = "4"
                with self.assertRaises(SystemExit):
                    endpoint.main()

    def test_head_witness_joins_only_the_four_exact_output_ranks(self):
        names = ("code/file.py", "prose/file.md")
        docs = tuple(SimpleNamespace(id=name) for name in names)
        frames = [{"input_rows": 8192, "step_sequence": i, "forced": [{"doc": name}]}
                  for i, name in enumerate(names)]
        records = []
        for rank in range(8):
            rows = [{"document": name, "sequence": i, "shard": [(rank - 4) * 2048, 2048, 4, 5120],
                     "hidden_fp16_sha256": "a" * 64, "terminal_fp32_sha256": "b" * 64,
                     "prefill_fp32_sha256": "c" * 64} for i, name in enumerate(names)] if rank >= 4 else []
            records.append({"rank": rank, "peak_allocated_bytes": 2048, "peak_reserved_bytes": 4096,
                            "fifo_teacher": {"frames": frames, "head_witness": {"arm": "reference", "prompts": rows}}})
        valid = check_teacher_head_witness("reference", docs, records)
        self.assertEqual([row["rank"] for row in valid["output_ranks"]], [4, 5, 6, 7])
        last = records[7]["fifo_teacher"]["head_witness"]["prompts"][0]
        last["shard"][0] = 0
        with self.assertRaisesRegex(ValueError, "exact rank and prompt geometry"):
            check_teacher_head_witness("reference", docs, records)
        records[3]["fifo_teacher"]["head_witness"]["prompts"].append(last)
        with self.assertRaisesRegex(ValueError, "stage ownership changed"):
            check_teacher_head_witness("reference", docs, records)

    def test_head_digest_covers_every_row_with_bounded_host_copies(self):
        device, dtype, byte_dtype = object(), object(), object()
        data = b"".join(i.to_bytes(4, "little") for i in range(258))
        copied = []

        class Tensor:
            shape = (129, 2)

            def is_contiguous(self):
                return True

            def __getitem__(self, rows):
                copied.append(rows.start)
                payload = data[rows.start * 8:rows.stop * 8]

                def view(actual_dtype):
                    self_test.assertIs(actual_dtype, byte_dtype)
                    return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: payload))

                return SimpleNamespace(view=view)

        self_test = self
        tensor = Tensor()
        tensor.device, tensor.dtype = device, dtype
        torch = SimpleNamespace(uint8=byte_dtype)
        actual = teacher.FifoTeacher._head_digest(torch, tensor, tensor.shape, dtype, device)
        self.assertEqual(actual, sha256(data).hexdigest())
        self.assertEqual(copied, [0, 64, 128])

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

    def test_sampled_c2_reference_accepts_singletons_only_with_acknowledged_overlap(self):
        args = SimpleNamespace(teacher_8k_spec=object(), teacher_width=2, teacher_mode="sampled",
                               teacher_output_credit=1)
        live = {"live_decode": 2, "granted_decode": 1, "output_blocked_decode": 1, "count": 2}
        receipt = {"output_capacity_tokens": 1, "credit_plans": [live], "no_runnable_plans": 0,
                   "acknowledged_decode_steps": [live], "acknowledged_decode_tokens": 2}
        endpoint._check_teacher_widths(args, {1: 2}, receipt)
        with self.assertRaisesRegex(ValueError, "concurrent native decode"):
            endpoint._check_teacher_widths(args, {1: 2}, None)
        with self.assertRaisesRegex(ValueError, "acknowledged native FIFO decode"):
            endpoint._check_teacher_widths(args, {1: 3}, receipt)
        serial = {**live, "live_decode": 1, "output_blocked_decode": 0}
        with self.assertRaisesRegex(ValueError, "lacks live overlap"):
            endpoint._check_teacher_widths(
                args, {1: 2}, {**receipt, "credit_plans": [serial], "acknowledged_decode_steps": [serial]})
        for other in ({"teacher_8k_spec": None}, {"teacher_output_credit": 2}, {"teacher_mode": "greedy"},
                      {"teacher_short64": True}):
            wrong = SimpleNamespace(**(vars(args) | other))
            with self.assertRaisesRegex(ValueError, "concurrent native decode"):
                endpoint._check_teacher_widths(wrong, {1: 2}, receipt)

    def test_credit_receipt_accepts_width_sixteen_only_in_the_matching_cohort(self):
        step = {"live_decode": 16, "granted_decode": 16, "output_blocked_decode": 0, "count": 2}
        receipt = {"output_capacity_tokens": 2, "acknowledged_decode_steps": [step],
                   "credit_plans": [step], "acknowledged_decode_tokens": 32, "no_runnable_plans": 0}
        actual = check_teacher_output_credit(receipt, 2, {16: 2}, cohort_width=16)
        self.assertEqual(actual["decode_frames_by_width"], {16: 2})
        for width in (8, 12):
            with self.assertRaisesRegex(ValueError, "invalid scheduler geometry"):
                check_teacher_output_credit(receipt, 2, {16: 2}, cohort_width=width)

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
