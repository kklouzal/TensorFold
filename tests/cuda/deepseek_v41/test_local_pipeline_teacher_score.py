"""Host-only checks of the private teacher-forced corpus and publication contract."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import local_pipeline_teacher_score as teacher


TOKENS = Path(__file__).resolve().parents[3] / "tools/quality_eval/corpus-v1.ds41.tokens.json"


class TeacherCorpus(unittest.TestCase):
    def setUp(self):
        self.docs = teacher.frozen_documents(TOKENS)

    def test_corpus_frames_score_the_exact_next_tokens(self):
        plan = teacher.describe(self.docs, "pp2", 4, teacher.actor.FULL_CONTEXT)
        self.assertEqual(plan["phase_counts"], [4522, 2645])
        self.assertEqual(plan["frames"], 2661)
        self.assertEqual(plan["max_tokens"], 496)
        self.assertEqual(plan["causal_sha256"], "5d728434d0d74aa09a220718f2e864fca90e0f4cec62b1e4f98827250d018453")
        for doc in self.docs:
            frames = list(doc.frames())
            prompt, decode = frames[0], frames[1:]
            self.assertEqual(prompt.ids, doc.prompt)
            self.assertEqual(prompt.probes, tuple(enumerate(doc.prompt[1:] + doc.continuation[:1])))
            self.assertEqual(tuple(frame.ids[0] for frame in decode), doc.continuation[:-1])
            self.assertEqual(tuple(frame.probes[0][1] for frame in decode), doc.continuation[1:])
            self.assertEqual(tuple(frame.entries[0][1] for frame in decode),
                             tuple(range(len(doc.prompt), len(doc.prompt) + len(doc.continuation) - 1)))

    def test_corpus_rejects_mutation_before_use(self):
        with TemporaryDirectory() as work:
            copied = Path(work) / "tokens.json"
            raw = json.loads(TOKENS.read_bytes())
            raw["documents"][0]["prompt"][1] += 1
            copied.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "exact DeepSeek v1"):
                teacher.frozen_documents(copied)

    def test_publication_needs_exact_rows_and_all_eight_rank_receipts(self):
        plan = teacher.describe(self.docs, "pp2", 2, teacher.actor.FULL_CONTEXT)
        plan["actor_sha256"] = "actor-source"
        with TemporaryDirectory() as work:
            out = Path(work)
            args = SimpleNamespace(out=out, tokens=TOKENS)
            scores = []
            for doc in self.docs:
                prefill, decode = [], []
                for idx, token in enumerate(doc.prompt[1:] + doc.continuation):
                    pos = idx + 1
                    row = {"position": pos, "id": token, "logprob": -2.0, "top": [[25, -1.0]]}
                    if pos == len(doc.prompt):
                        row["origin"] = "prompt-end"
                    elif pos > len(doc.prompt):
                        row["origin"] = [0, 1]
                    (prefill if pos <= len(doc.prompt) else decode).append(row)
                scores.append({"id": doc.id, "kind": doc.kind, "prefill": prefill, "decode": decode,
                               "stats": {"drafted": 0}})
            teacher.actor.write(out / "score-owner.json", scores)
            score_sha = teacher.actor.digest(out / "score-owner.json")
            for rank in range(8):
                first = rank // 4 * 20
                record = {"rank": rank, "pid": 1000 + rank, "checkpoint": "bound-model", "checkpoint_files": [],
                          "model": {"identity": "bound"}, "actor_sha256": plan["actor_sha256"], "pages_retired": True,
                          "source_sha256": {"transport": "source"},
                          "native": {"dense": {"path": "/ext/dense", "sha256": "binary",
                                               "segments": [f"exec-{rank}"]}},
                          "owned_layers": list(range(first, first + 20)), "engram_owner": rank < 4,
                          "page_bytes": 32640 if rank < 4 else 21760, "local_experts": 192, "compact_w576": False,
                          "pages": 11, "slot_grants": [list(range(11))],
                          "frames": plan["frames"], "causal_sha256": plan["causal_sha256"],
                          "tokens_sha256": teacher.TOKENS_SHA256, "score_owner": rank == 4,
                          "score_sha256": score_sha if rank == 4 else None}
                teacher.actor.write(out / f"rank-{rank}.json", record)
            broken = out / "rank-7.json"
            valid = broken.read_text()
            for field, value in (("causal_sha256", "foreign"), ("owned_layers", [0]),
                                 ("source_sha256", {"transport": "foreign"}),
                                 ("native", {"dense": {"path": "/ext/dense", "sha256": "different", "segments": ["x"]}})):
                witness = json.loads(valid)
                witness[field] = value
                broken.write_text(json.dumps(witness))
                with self.assertRaisesRegex(ValueError, "all eight matching rank"):
                    teacher.publish(args, plan, self.docs, 42)
                self.assertFalse((out / "quality.json").exists())

            broken.write_text(valid)
            teacher.publish(args, plan, self.docs, 42)
            reported = json.loads((out / "quality.json").read_bytes())
            self.assertEqual(reported["score_sha256"], score_sha)
            self.assertEqual(reported["decode_mode"], "serial")
            self.assertEqual(reported["runs"][0]["documents"], scores)

            scores[2]["decode"][0]["id"] += 1
            with self.assertRaisesRegex(ValueError, "row identity or phase"):
                teacher.check_docs(self.docs, scores)

    def test_score_rows_require_finite_normalized_values(self):
        ids = list(range(teacher.TOP))
        packet = ([-0.5], [[-float(i + 1) for i in ids]], [ids])
        row, = teacher.score_records((25,), 2, packet, [0, 1])
        self.assertEqual((row["position"], row["id"], row["origin"]), (2, 25, [0, 1]))
        with self.assertRaisesRegex(ValueError, "malformed normalized"):
            teacher.score_records((25,), 2, ([float("nan")], packet[1], packet[2]))


if __name__ == "__main__":
    unittest.main()
