import hashlib
import json
from pathlib import Path

import pytest

from tools.quality_eval import build_corpora, quality_eval


@pytest.mark.parametrize("serial,drafted", [(False, 2), (True, 0), (True, 2)])
def test_teacher_decoding_mode(tmp_path, monkeypatch, serial, drafted):
    corpus = tmp_path / "tokens.json"
    corpus.write_text(json.dumps({
        "schema": quality_eval.SCHEMA_TOKENS,
        "documents": [{"id": "sample", "kind": "text", "prompt": [1, 2], "continuation": [3, 4]}],
    }))
    out = tmp_path / "scores.json"
    calls = []

    def fake_post(url, body):
        calls.append((url, body))
        return {
            "prompt": [{"id": 2, "position": 1, "logprob": -1.0, "top": []}],
            "continuation": [
                {"id": 3, "position": 2, "logprob": -1.0, "top": [], "origin": "prompt-end"},
                {"id": 4, "position": 3, "logprob": -2.0, "top": [], "origin": [0, 1]},
            ],
            "stats": {"drafted": drafted},
        }

    monkeypatch.setattr(quality_eval, "_post", fake_post)
    args = ["score", "--tokens", str(corpus), "--out", str(out)]
    if serial:
        args += ["--serial-decode"]
    if serial and drafted:
        with pytest.raises(SystemExit, match="reported drafts during serial scoring"):
            quality_eval.main(args)
        assert not out.exists()
    else:
        quality_eval.main(args)
        report = json.loads(out.read_text())
        assert report.get("decode_mode") == ("serial" if serial else None)
        doc, = report["runs"][0]["documents"]
        assert [row["id"] for row in doc["prefill"]] == [2, 3]
        assert [row["id"] for row in doc["decode"]] == [4]
    _, body = calls[0]
    assert ("draft" in body) == serial
    if serial:
        assert body["draft"] is False


def test_serial_quality_rejects_backend_without_draft_control(tmp_path):
    with pytest.raises(SystemExit, match="requires the ProviderOne scoring backend"):
        quality_eval.main(["score", "--backend", "vllm", "--serial-decode",
                           "--tokens", str(tmp_path / "unused.json"), "--out", str(tmp_path / "scores.json")])


def test_quality_compare_requires_matching_decode_modes(tmp_path):
    ref, candidate = tmp_path / "ref.json", tmp_path / "candidate.json"
    metadata = {"tokens_sha256": "same-corpus", "continuation_limit": 32}
    ref.write_text(json.dumps(metadata))
    candidate.write_text(json.dumps({**metadata, "decode_mode": "serial"}))
    with pytest.raises(SystemExit, match="different decoding modes"):
        quality_eval.main(["compare", str(ref), str(candidate)])


@pytest.mark.parametrize("df,quantile", [(1, 12.7062), (2, 4.3027), (5, 2.5706), (15, 2.1314), (30, 2.0423)])
def test_student_t_quantile_matches_tables(df, quantile):
    assert quality_eval._t_quantile(0.95, df) == pytest.approx(quantile, abs=1e-4)


def test_cluster_t_interval_and_conservative_verdict():
    # Two documents: sums 0.3 over 2 tokens and 0.1 over 2 tokens, mean d = 0.1 per token.
    diffs, groups = [0.1, 0.2, 0.0, 0.1], ["a", "a", "b", "b"]
    stats = quality_eval._paired(diffs, quality_eval.random.Random(0), groups, 200)
    se = (2 * ((0.3 - 0.2) ** 2 + (0.1 - 0.2) ** 2)) ** 0.5 / 4
    assert stats["cluster_se"] == pytest.approx(se)
    assert stats["ci95_cluster_t"] == pytest.approx([0.1 - 12.7062 * se, 0.1 + 12.7062 * se], abs=1e-4)
    # The bootstrap alone would establish a loss within the margin; the wider cluster t interval would call it
    # equivalent. The more conservative verdict is kept.
    assert quality_eval._verdict([0.0001, 0.004], 0.005, False) == "worse-within-margin"
    assert quality_eval._verdict([-0.0003, 0.004], 0.005, False) == "equivalent"
    assert max(("equivalent", "worse-within-margin"), key=quality_eval.VERDICTS.index) == "worse-within-margin"


def test_the_stored_texts_are_accepted_and_the_built_ones_keep_their_pinned_names():
    stored = sorted(Path(quality_eval.__file__).parent.glob("corpus-*.tokens.json"))
    assert stored and all(json.loads(path.read_text())["schema"] == quality_eval.SCHEMA_TOKENS for path in stored)
    assert json.loads(build_corpora.corpus_bytes(""))["schema"] == "tensorfold.quality-corpus"
    built = stored[0].parent / "corpus-long2.json"
    if built.exists():
        assert hashlib.sha256(built.read_bytes()).hexdigest() == build_corpora.CORPUS_SHA256
