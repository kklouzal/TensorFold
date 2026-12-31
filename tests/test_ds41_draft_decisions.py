"""tools/ds41_checks/draft_decisions.py: the verdict and error of each idea, from counters whose answer is known."""

import base64
import json
import math
import random

import numpy as np
import pytest
from ds41_record_reference import frame, record

from providerone.cuda.sm70.ds41_reject import BONUSES, FACTORS, RECORD_SHAPE
from providerone.families.deepseek_v4.cuda.draft_detail import GROUP_FIELDS, GROUPS, DraftDetail
from tools.ds41_checks import client
from tools.ds41_checks import draft_decisions as tool


def packed(sums):
    return {"every": 8, "frames": 4096, "factors": list(FACTORS), "bonuses": list(BONUSES), "shape": list(RECORD_SHAPE),
            "sums": base64.b64encode(np.asarray(sums, "<f4").tobytes()).decode()}


def detail(**row):
    """Counters of one stream in which every group has about ``row``."""
    rng = random.Random(3)
    steps = {"steps": [90] * 5, "held": [80] * 5, "left": [9] * 5, "left_right": [8] * 5}
    groups = [[row.get(name, 0) * scale for name in GROUP_FIELDS] for scale in (rng.uniform(.8, 1.2) for _ in range(GROUPS))]
    return {"by_choice": {"1": {"rejection": {"copies_kept": 780.0}}},
            "copies": {"1": {"rejection": {"steps": {"short": steps, "long": steps}, "head_by_text": [], "groups": groups,
                                           "group_fields": list(GROUP_FIELDS)}}}}


def test_the_jackknife_of_a_ratio_is_its_spread():
    rng = np.random.default_rng(1)
    size = rng.integers(50, 150, 32).astype(float)
    rows = [[n * r, n, 0.0] for n, r in zip(size, rng.normal(0.5, 0.05, 32))]
    value, error, n = tool.jackknife([*rows, [0.0] * 3], lambda s: s[0] / s[1])
    assert n == 32 and value == pytest.approx(0.5, abs=0.03) and error == pytest.approx(2 * 0.05 / math.sqrt(32), rel=0.3)
    assert tool.verdict(0.5, 0.1, 7, 0.1, "yes", "no").startswith("OPEN: 7 groups")
    assert [tool.verdict(v, 0.1, 32, 0.5, "yes", "no") for v in (0.7, 0.55, 0.3)] == ["yes", "OPEN", "no"]


def test_copy_first_is_judged_by_the_time_of_the_rounds_it_replaces(capsys):
    base = {"rounds": 1000, "tokens": 3900, "extended": 40, "long": 80}
    # a trial for three short rounds saves 3 * 10 - 20 ms of 960 * 10 + 40 * 20
    good = detail(**base, long_five=40, trials=20, replaced=60)
    assert tool.copy_first(good, 10, 20) == "BUILD"
    assert f"tokens/s +{100 * (10400 / 10200 - 1):.2f} % +- 0.00" in capsys.readouterr().out
    assert tool.copy_first(detail(**base, long_five=40, trials=20, replaced=42), 10, 20) == "DROP"
    assert tool.copy_first(detail(**base, long_five=76, trials=20, replaced=60), 10, 20).startswith("DROP: the drafter follows")
    assert tool.copy_first(detail(**base), 10, 20).startswith("OPEN")
    assert "where the copy was right, 9.1 % left it" in capsys.readouterr().out


def laws(gain, lanes=1000.0, more=False):
    """A record of the token rule in which factor .85 keeps ``gain`` more of the four drafts, and its confidences are right."""
    sums = np.zeros(RECORD_SHAPE)
    for g, scale in enumerate(np.random.default_rng(2).uniform(.8, 1.2, RECORD_SHAPE[0])):
        for j in range(5):
            at = j * tool.LAW_SUMS
            sums[g, int(more), at:at + 6] = np.r_[1, .8, .8 * (1 + gain), .8, .8, .8] * lanes * scale
    return sums


def test_a_temperature_is_changed_only_past_the_limit(capsys):
    assert tool.temperature(packed(laws(.05))) == "one stream, one by one: CHANGE"
    assert "factor 0.85: tokens a round +4.00 %" in capsys.readouterr().out
    assert tool.temperature(packed(laws(.001))) == "one stream, one by one: KEEP"
    assert tool.temperature(packed(laws(0, more=True))) == "more streams, one by one: KEEP"


@pytest.mark.parametrize("stretch,want", [(1.0, "KEEP"), (1.43, "CHANGE: fit a scale"), (0.7, "KEEP")])
def test_a_flat_head_is_told_from_a_right_one(stretch, want, capsys):
    sums = np.zeros(RECORD_SHAPE)
    rng = np.random.default_rng(4)
    for g in range(RECORD_SHAPE[0]):
        for j in range(5):
            for n in range(tool.BINS):
                logit = (n - 6 + .5) / 2
                w, at = 100 * rng.uniform(.5, 1.5), tool.BINS_AT + (j * tool.BINS + n) * 3
                sums[g, 1, at:at + 3] = w, w / (1 + math.exp(-logit)), w / (1 + math.exp(-stretch * logit))
    assert tool.confidence(packed(sums)) == want
    assert f"confidence logits: {stretch:.3f}" in capsys.readouterr().out


def test_steering_pays_where_the_drafts_leave_a_copy_that_goes_on(capsys):
    def copies(step, steered):
        sums = laws(0)
        for g in range(RECORD_SHAPE[0]):
            lanes = 100 * (1 + g % 3 / 10)
            for j in range(5):
                at = tool.COPY_AT + j * tool.COPY_SUMS
                sums[g, 0, at] = lanes
                for b, s in enumerate((step, steered, steered, steered)):
                    sums[g, 0, at + 1 + b] = sums[g, 0, at + 8 + b] = lanes * s ** (j + 1)
        return packed(sums)

    assert tool.steer(copies(.80, .95), detail(extended=1), 11.42, 17.19) == "BUILD"
    assert "a draft is the copy's and kept with 80.00 %" in capsys.readouterr().out
    assert tool.steer(copies(.80, .80), detail(extended=1), 11.42, 17.19) == "DROP"
    assert tool.steer(copies(.96, .99), {}, 11.42, 17.19).startswith("DROP: the drafts follow")
    assert tool.steer(packed(laws(0)), {}, 11.42, 17.19).startswith("OPEN")


def test_it_reads_what_the_server_writes(tmp_path, capsys):
    """The real counters' forms: the host's, and the record's through its reference."""
    from test_ds41_draft_detail import _Text

    counted, text = DraftDetail(), list(range(100, 140))
    for _ in range(40):
        t = _Text([7, *text[:30]], text, detail=counted)
        t.round([1, 1, 1, 1, 1])
        while not t.s.done:
            t.round(text[len(t.s.out) - 1:][:5])
    sums = sum(record(frame(seed, 1 + seed % 2, 30)) for seed in range(80))
    path = tmp_path / "stats.json"
    client.save(path, {"dspark": {"detail": counted.record(), "record": packed(sums)}})
    assert tool.main(["show", str(path)]) == client.PASSED
    out = capsys.readouterr().out
    assert out.count("  -> ") == 4 and "4096 recorded frames, every 8th" in out and "->   " not in out
    path.write_text(json.dumps({"dspark": {}}))
    assert tool.main(["show", str(path)]) == client.CANNOT_CHECK


def test_its_layout_is_the_kernels():
    import re
    from pathlib import Path

    header = (Path(__file__).resolve().parents[1] / "src/providerone/cuda/sm70/ds41_reject_launch.h").read_text()
    value = lambda name: int(re.search(rf"\b{name} = (\d+)", header)[1])
    factors, bonuses, drafts, bins = (value(name) for name in ("kFactors", "kBonuses", "kDrafts", "kBins"))
    assert (factors, bonuses) == (len(FACTORS), len(BONUSES)) and (drafts, bins) == (tool.DRAFTS, tool.BINS)
    assert tool.LAW_SUMS == 1 + factors and tool.COPY_SUMS == 2 * (bonuses + 1) + 4
    assert RECORD_SHAPE == (value("kGroups"), 2, tool.COPY_AT + tool.DRAFTS * tool.COPY_SUMS)
