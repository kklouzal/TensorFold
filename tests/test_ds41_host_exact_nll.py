from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tensorfold.families.deepseek_v4.cuda import host_exact_nll as nll


def fixture(mode="greedy"):
    return {
        "schema": nll.SCHEMA,
        "mode": mode,
        "documents": [{"id": "same-history", "prompt": [1] * nll.PROMPT,
                       "continuation": [2 + i % 23 for i in range(nll.REPLY)], "seed": 27}],
    }


def stream(data, *, sampling=None):
    item, = data["documents"]
    return SimpleNamespace(prompt=item["prompt"], count=nll.REPLY, draft=True, stop_eos=False,
                           vision=None, constraint=None, penalties=None, probabilities=None, token_limit=None,
                           background=False, owed=[], sampling=sampling, out=[], slot=6, fed=nll.PROMPT,
                           rounds=0, drafted=0, accepted=0, cached=nll.PROMPT, prefill_s=0.0,
                           error=None, cancel=None)


class HostExactNLLTests(unittest.TestCase):
    def test_exact_readonly_fixture_and_native_mode(self):
        data = fixture("sampled")
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "tapes.json"
        raw = json.dumps(data).encode()
        path.write_bytes(raw)
        digest = sha256(raw).hexdigest()
        checked, value = nll.load_fixture(f"{digest}:{path}", 32, retain=True)
        assert checked == digest
        assert nll.load_fixture(f"{digest}:{path}", 32, retain=False) == (digest, None)
        owner = nll.HostExactNLL(checked, value, 32)
        actual = stream(data, sampling=SimpleNamespace(seed=27, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0))
        owner.authorize(actual)
        actual.sampling.seed += 1
        with self.assertRaisesRegex(ValueError, "sampling scope"):
            owner.authorize(actual)
        path.write_bytes(raw + b" ")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            nll.load_fixture(f"{digest}:{path}", 32, retain=True)
        data["documents"][0]["continuation"][0] = True
        with self.assertRaisesRegex(ValueError, "invalid token IDs"):
            nll.parse_fixture(json.dumps(data), 32)


    def test_every_gold_row_has_its_true_native_origin(self):
        for native_tail in (False, True):
            with self.subTest(native_tail=native_tail):
                self._assert_native_origins(native_tail)

    def _assert_native_origins(self, native_tail):
        scorer = patch.object(nll, "_logprobs", lambda logits, labels, vocab, rows: [-float(i + 1) for i in labels])
        scorer.start()
        self.addCleanup(scorer.stop)
        data = fixture()
        owner = nll.HostExactNLL("digest", nll.parse_fixture(json.dumps(data), 32), 32)
        actual = stream(data)
        owner.authorize(actual)  # HTTP greedy resolves to no sampling policy.
        owner.attach(actual)
        target = data["documents"][0]["continuation"]
        actual.out.append(owner.single(actual, nll.PROMPT, None, "prompt-end"))

        next_position = nll.PROMPT + 1
        expected = ["prompt-end"]
        sequence = 0
        while len(actual.out) < len(target):
            remaining = target[len(actual.out):]
            if native_tail and len(remaining) <= 4:
                # Exact native page coverage can no longer hold all six
                # verifier rows. The ordinary graph scores these once.
                actual.out.append(owner.single(actual, next_position, None, "ordinary"))
                expected.append("ordinary")
                actual.rounds += 1
                next_position += 1
                continue
            matches = 0 if native_tail else (sequence % (nll.DEPTH + 1))
            if len(remaining) <= 5 and not native_tail:
                matches = len(remaining)  # terminal all-matching block
            proposals = (remaining[:matches] + [0] * nll.DEPTH)[:nll.DEPTH]
            choice = owner.verify(actual, sequence, (actual.slot, actual.fed, actual.out[-1]),
                                  proposals, [(0, None)] * 6, None)
            expected_count = min(matches + 1, len(remaining))
            assert choice == remaining[:expected_count]
            assert len(owner.rows) == len(actual.out)  # uncommitted observations are not published
            owner.settle(sequence, choice)
            actual.out.extend(choice)
            actual.rounds += 1
            actual.drafted += nll.DEPTH
            actual.accepted += min(matches, expected_count)
            actual.fed += len(choice)
            sequence += 1
            expected.extend([i, 6] for i in range(expected_count))
            next_position += expected_count

        result = owner.complete(actual)
        assert [row["origin"] for row in result["continuation"]] == expected
        assert [row["id"] for row in result["continuation"]] == target
        assert [row["position"] for row in result["continuation"]] == list(range(8192, 8704))
        assert result["ordinary_rows"] == (4 if native_tail else 0)
        assert result["cached_tokens"] == 8192
        assert all(row["logprob"] == -float(row["id"] + 1) for row in result["continuation"])


    def test_invalid_native_row_then_zero_commit_produces_no_receipt(self):
        scorer = patch.object(nll, "_logprobs", lambda logits, labels, vocab, rows: [-0.5] * len(labels))
        scorer.start()
        self.addCleanup(scorer.stop)
        data = fixture()
        owner = nll.HostExactNLL("digest", nll.parse_fixture(json.dumps(data), 32), 32)
        actual = stream(data)
        owner.authorize(actual)
        owner.attach(actual)
        actual.out.append(owner.single(actual, nll.PROMPT, None, "prompt-end"))
        with self.assertRaisesRegex(RuntimeError, "nonfinite row"):
            owner.verify(actual, 0, (actual.slot, actual.fed, actual.out[-1]), [0] * 5,
                         [(0, RuntimeError("nonfinite row"))] + [(0, None)] * 5, None)
        owner.settle(0, None)
        with self.assertRaisesRegex(ValueError, "every declared label"):
            owner.complete(actual)
        assert owner.next_document == 0 and owner.stream is None and not owner.rows and not owner.frames

    @unittest.skipUnless(find_spec("torch") is not None, "decoder import requires pinned PyTorch")
    def test_wrong_cache_tier_retires_once_without_entering_fill(self):
        from tensorfold.families.deepseek_v4.cuda.engine import HostExactNLLDecoder, LoadAdaptiveDraftDecoder

        data = fixture()
        actual = stream(data)
        owner = nll.HostExactNLL("digest", nll.parse_fixture(json.dumps(data), 32), 32)
        decoder = object.__new__(HostExactNLLDecoder)
        decoder._nll, decoder.filling, decoder.streams = owner, [], {}

        def admitted(decoder, stream):
            decoder.filling.append(stream)
            decoder._counted = "resume"
            stream.draft_seed = True

        with patch.object(LoadAdaptiveDraftDecoder, "admit", admitted):
            decoder.admit(actual)
        assert actual.done and actual.error is not None and not decoder.filling
        with patch.object(LoadAdaptiveDraftDecoder, "finish", autospec=True) as finish:
            decoder.finish([actual])
            finish.assert_called_once_with(decoder, [actual])
        assert owner.stream is None and owner.next_document == 0

    @unittest.skipUnless(find_spec("torch") is not None, "decoder import requires pinned PyTorch")
    def test_final_ordinary_launch_accepts_the_owned_pending_gold(self):
        from tensorfold.families.deepseek_v4.cuda.engine import Decoder, HostExactNLLDecoder

        data = fixture()
        actual = stream(data)
        actual.draft_seed = False
        labels = data["documents"][0]["continuation"]
        actual.out = labels[:508]
        decoder = object.__new__(HostExactNLLDecoder)
        decoder._nll = SimpleNamespace(stream=actual, rows=[{"id": t} for t in labels[:509]])
        pending = {id(actual): [labels[508]]}
        with patch.object(HostExactNLLDecoder, "_draft_entry", return_value=None), \
                patch.object(Decoder, "_launch", autospec=True) as launch:
            decoder._launch([actual], pending)
            launch.assert_called_once_with(decoder, [actual], pending, capture_full=True)
            with self.assertRaisesRegex(ValueError, "page-boundary tail"):
                decoder._launch([actual], {id(actual): [0]})
        assert decoder._can_run_ahead() is False
