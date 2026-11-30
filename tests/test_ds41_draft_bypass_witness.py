"""CPU contracts for the private width-eight streaming witness."""

import io
import json
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import ds41_draft_bypass_witness as diagnostic


def sample(at, *, width, bypass, verifies, waiting=0):
    return {"started": at, "ended": at + 0.1, "running": width, "in_flight": width, "decode": 1,
            "prefill": width - 1, "waiting": waiting, "memory_wait": 0, "bypass": bypass,
            "verify": {"1": verifies, "2": 0}}


class Response(io.BytesIO):
    status = 200

    def __init__(self, raw, content_type="text/event-stream"):
        super().__init__(raw)
        self.content_type = content_type

    def getheader(self, key, default=None):
        return self.content_type if key == "Content-Type" else default


class BypassWitnessTest(unittest.TestCase):
    def test_stats_bind_effective_lanes_and_draft_catalogue(self):
        payload = {
            "object": "tensorfold.stats", "schema_version": 1,
            "server": {"instance_id": "isolated-test", "started_unix_s": 1.0, "source_revision": "fixed-source"},
            "model": {"id": "deepseek-v4.1-flash", "model_type": "deepseek_v41",
                      "expert_tensor_parallel_size": 4, "context_length": 1_048_576,
                      "kv_dtype": "rotorquant-iso64-norm4-h64", "mtp_drafts": 4},
            "limits": {"lanes": 16}, "capacity_plan": {"pool_pages": 124_157, "funded_lanes": 16},
            "load": {"requests_running": 0, "requests_waiting": 0, "requests_in_flight": 0,
                     "lanes": {"decode": 0, "prefill": 0, "memory_wait": 0}, "stream_tokens": []},
            "totals": {"requests": 0, "generated_tokens_live": 0},
            "dspark": {"bypass_width": 8, "bypass_rounds": 0, "verify_rounds_by_active": {"1": 0, "2": 0}},
        }
        args = SimpleNamespace(model=payload["model"]["id"], expect_revision="fixed-source",
                               expect_pool_pages=124_157, profile="fixed-d4-16")

        def response(*_args, **_kwargs):
            return Response(json.dumps(payload).encode(), "application/json")
        with patch.object(diagnostic.urllib.request, "urlopen", side_effect=response):
            _, row = diagnostic.checked_stats("http://127.0.0.1:18080/v1", args, None, time.monotonic() + 5)
            self.assertEqual(row["verify"], {"1": 0, "2": 0})
            payload["dspark"]["verify_rounds_by_active"]["3"] = 0
            with self.assertRaisesRegex(ValueError, "verification widths"):
                diagnostic.checked_stats("http://127.0.0.1:18080/v1", args, None, time.monotonic() + 5)
            del payload["dspark"]["verify_rounds_by_active"]["3"]
            payload["capacity_plan"]["funded_lanes"] = 32
            with self.assertRaisesRegex(RuntimeError, "serving receipt"):
                diagnostic.checked_stats("http://127.0.0.1:18080/v1", args, None, time.monotonic() + 5)
            payload["capacity_plan"]["funded_lanes"] = 16
            payload["model"]["mtp_drafts"] = 5
            with self.assertRaisesRegex(RuntimeError, "serving receipt"):
                diagnostic.checked_stats("http://127.0.0.1:18080/v1", args, None, time.monotonic() + 5)

    def test_only_bracketed_delivery_with_matching_phase_counters_qualifies(self):
        low1, low2 = sample(1, width=1, bypass=0, verifies=3), sample(3, width=1, bypass=0, verifies=4)
        high1, high2 = sample(5, width=8, bypass=2, verifies=5), sample(7, width=8, bypass=3, verifies=5)
        tail1, tail2 = sample(9, width=1, bypass=4, verifies=5), sample(11, width=1, bypass=4, verifies=6)
        samples = [low1, low2, high1, high2, tail1, tail2]
        pieces = [2, 6, 10]
        self.assertEqual(diagnostic.witness(samples, pieces, "low", after=0, before=4)["first_stats"], low1)
        self.assertEqual(diagnostic.witness(samples, pieces, "high", after=4, before=8)["incumbent_piece_s"], 6)
        self.assertEqual(diagnostic.witness(samples, pieces, "low", after=8, before=12)["last_stats"], tail2)
        self.assertIsNone(diagnostic.witness(samples, [4.9, 7.05], "high", after=4, before=8))
        self.assertIsNone(diagnostic.witness(samples, pieces, "high", after=4, before=7.05))
        self.assertIsNone(diagnostic.witness([high1, sample(6, width=8, bypass=2, verifies=5, waiting=1), high2],
                                             pieces, "high", after=4, before=8))
        self.assertIsNone(diagnostic.witness([high1, sample(7, width=8, bypass=3, verifies=6)],
                                             pieces, "high", after=4, before=8))
        self.assertIsNone(diagnostic.witness(samples, pieces, "low", after=9.05, before=12))

    def read_stream(self, mutate=None):
        tokens = [42, 7]
        digest = diagnostic.matrix.sha256(b"42,7")
        runtime = {"request_id": "tf1", "token_ids": tokens, "token_sha": digest[:12],
                   "committed_output_tokens": 2}
        events = [
            {"id": "r1", "choices": [{"index": 0, "delta": {"content": "an answer"}}], "usage": None},
            {"id": "r1", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}], "tensorfold": runtime},
            {"id": "r1", "choices": [], "tensorfold": runtime,
             "usage": {"prompt_tokens": 8192, "completion_tokens": 2, "total_tokens": 8194,
                       "prompt_tokens_details": {"cached_tokens": 0}}},
        ]
        if mutate is not None:
            mutate(events)
        data = "".join(f"data: {json.dumps(frame)}\n\n" for frame in events).encode() + b"data: [DONE]\n\n"
        record = {"pieces": []}
        with patch.object(diagnostic.urllib.request, "urlopen", return_value=Response(data)):
            diagnostic.stream("http://127.0.0.1:1", {"max_tokens": 2}, threading.Barrier(1),
                              time.monotonic() + 5, threading.Event(), record, threading.Lock())
        return record, digest

    def test_stream_binds_finished_token_ids_to_one_response(self):
        record, digest = self.read_stream()
        self.assertEqual(record["runtime"]["token_ids"], [42, 7])
        self.assertEqual(record["token_ids_sha256"], digest)
        self.assertLess(record["pieces"][0], record["terminal"])

    def test_stream_rejects_cross_request_and_extra_terminal_text(self):
        with self.assertRaisesRegex(ValueError, "changed SSE completion ID"):
            self.read_stream(lambda events: events[-1].update(id="other"))
        with self.assertRaisesRegex(ValueError, "text arrived after"):
            self.read_stream(lambda events: events.insert(2, events[0]))
        with self.assertRaisesRegex(ValueError, "event arrived after final usage"):
            self.read_stream(lambda events: events.append({"id": "r1", "choices": []}))
        with self.assertRaisesRegex(ValueError, "exact cold"):
            self.read_stream(lambda events: events[-1]["usage"]["prompt_tokens_details"].update(cached_tokens=64))
        with self.assertRaisesRegex(ValueError, "completion token IDs"):
            self.read_stream(lambda events: events[1]["tensorfold"].update(token_ids=[42, 8]))
        with self.assertRaisesRegex(ValueError, "invalid completion token IDs"):
            self.read_stream(lambda events: events[1]["tensorfold"].update(
                token_ids=[42, diagnostic.VOCAB_SIZE], token_sha=diagnostic.matrix.sha256(b"42,129280")[:12]))

    def test_coordinator_releases_burst_and_retains_three_distinct_phases(self):
        records = [{"pieces": []} for _ in range(8)]
        receipt = {"samples": [], "requests": records}
        specs = [(f"request-{i}", "", {"slot": i}) for i in range(8)]
        submitted = [threading.Event() for _ in specs]
        ended = [threading.Event() for _ in specs]
        release_incumbent, release_peers = threading.Event(), threading.Event()

        def fake_stream(_base, body, gate, _deadline, _stop, record, lock):
            slot = body["slot"]
            gate.wait(2)
            with lock:
                record["sent"] = time.monotonic()
            submitted[slot].set()
            event = release_incumbent if slot == 0 else release_peers
            if not event.wait(2):
                raise RuntimeError("test transport did not retire")
            terminal = time.monotonic()
            record.update(terminal=terminal, ended=time.monotonic(), completion_id=f"reply-{slot}",
                          usage={"completion_tokens": 2}, runtime={"request_id": f"id-{slot}", "drafted": 2})
            ended[slot].set()

        def state(width, bypass, verifies, done):
            now = time.monotonic()
            row = sample(now, width=max(1, width), bypass=bypass, verifies=verifies)
            row.update(ended=now, requests=done, stream_context_tokens=[8192] * width)
            if not width:
                row.update(running=0, in_flight=0, decode=0, prefill=0)
            totals = {"requests": done, "prompt_tokens": 8192 * done, "generated_tokens": 2 * done,
                      "cached_prompt_tokens": 0, "cancelled": 0, "failed": 0, "preemptions": 0,
                      "finished": {"length": done}}
            payload = {"server": {"instance_id": "one"}, "totals": totals}
            return payload, row

        def fake_stats(*_):
            if "before" not in receipt:
                return state(0, 0, 0, 0)
            if "initial_low" not in receipt:
                self.assertTrue(submitted[0].wait(2))
                if not receipt["samples"]:
                    return state(1, 0, 0, 0)
                records[0]["pieces"].append(time.monotonic())
                return state(1, 0, 1, 0)
            if "high" not in receipt:
                for event in submitted[1:]:
                    self.assertTrue(event.wait(2))
                high_count = sum(row["running"] == 8 for row in receipt["samples"])
                if high_count < 2:
                    if high_count:
                        records[0]["pieces"].append(time.monotonic())
                    return state(8, high_count + 1, 1, 0)
                release_peers.set()
                for event in ended[1:]:
                    self.assertTrue(event.wait(2))
                return state(1, 2, 1, 7)
            if "restored_low" not in receipt:
                records[0]["pieces"].append(time.monotonic())
                return state(1, 2, 2, 7)
            release_incumbent.set()
            self.assertTrue(ended[0].wait(2))
            return state(0, 2, 2, 8)

        args = SimpleNamespace(url="http://127.0.0.1:1")
        with (patch.object(diagnostic, "stream", fake_stream),
              patch.object(diagnostic, "checked_stats", fake_stats),
              patch.object(diagnostic, "POLL_S", 0.005)):
            diagnostic.run(args, specs, receipt)
        self.assertLess(receipt["initial_low"]["incumbent_piece_s"], records[1]["sent"])
        self.assertLess(receipt["high"]["incumbent_piece_s"], records[1]["terminal"])
        self.assertLess(records[1]["ended"], receipt["restored_low"]["incumbent_piece_s"])
        self.assertEqual(receipt["stats_delta"]["requests"], 8)


if __name__ == "__main__":
    unittest.main()
