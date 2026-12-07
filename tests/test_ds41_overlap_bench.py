"""tools/ds41_overlap_bench.py analysis: co-run metrics (eta, n_eff, s_d) and the predeclared D-CS decision rule on
synthetic event timelines. No model or GPU."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("ds41_overlap_bench", ROOT / "tools" / "ds41_overlap_bench.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


B = load()


def rounds(start, count, ms):
    return [[start + i * ms, start + (i + 1) * ms] for i in range(count)]


def block(width, *, prompt=1600.0, prompt2=None, r=20.0, chunk=2000.0, corun=40.0, normal_chunk=None):
    """Solo P (twice), solo D (twice), and three PD runs per priority whose chunk takes ``chunk`` ms while decode
    rounds of ``corun`` ms run back to back from 10 ms before the chunk until past its end."""
    recs = []
    for p in (prompt, prompt if prompt2 is None else prompt2):
        recs.append({"mode": B.MODE_P, "width": width, "high": True, "prompt": [5.0, 5.0 + p], "rounds": []})
        recs.append({"mode": B.MODE_D, "width": width, "high": True, "prompt": None,
                     "rounds": rounds(0.0, B.SKIP_ROUNDS + 30, r)})
    for high in (True, False):
        c = chunk if high or normal_chunk is None else normal_chunk
        count = int((c + 40) // corun) + 2
        for _ in range(3):
            recs.append({"mode": B.MODE_PD, "width": width, "high": high, "prompt": [10.0, 10.0 + c],
                         "rounds": rounds(0.0, count, corun)})
    return recs


def test_corun_metrics_counts_fractional_edge_rounds():
    record = {"prompt": [10.0, 110.0], "rounds": [[0.0, 40.0], [40.0, 80.0], [80.0, 120.0]]}
    m = B.corun_metrics(record, prompt_solo_ms=80.0, round_solo_ms=10.0)
    assert m["chunk_ms"] == 100.0
    assert m["n_eff"] == pytest.approx(30 / 40 + 1 + 30 / 40)
    assert m["eta"] == pytest.approx(20.0 / (2.5 * 10.0))
    assert m["inside"] == [40.0]


def test_width_summary_eta_and_slowdown():
    s = B.width_summary(block(8, chunk=2000.0, corun=40.0), 8)
    assert s["prompt_solo_ms"] == 1600.0 and s["round_solo_ms"] == 20.0 and s["drift"] == 0.0
    high = s["arms"]["high"]
    # chunk 2000 ms over 50 overlapped rounds of 20 solo ms: (2000 - 1600) / (50 x 20) = 0.4
    assert high["eta_median"] == pytest.approx(0.4)
    assert high["s_d"] == pytest.approx(2.0)
    assert high["corun_round_p90_ms"] == pytest.approx(40.0)
    assert high["equal_prefill_cadence_ms"] == pytest.approx(0.4 * B.GAP_MS)


def test_decide_proceed_rule_out_uncertain():
    # eta 0.4 everywhere, rounds 40 ms: PROCEED
    widths = [B.width_summary(block(w), w) for w in (2, 8, 15)]
    assert B.decide(widths)[0] == "PROCEED"
    # co-run rounds of 40 ms overlap C / 40 rounds of 20 solo ms: eta = 2 (C - 1600) / C, 1.0 at C = 3200 ms
    widths = [B.width_summary(block(2), 2), B.width_summary(block(8, chunk=3200.0, corun=40.0), 8)]
    verdict, reasons = B.decide(widths)
    assert verdict == "RULE OUT" and any("W8" in r for r in reasons)
    # eta 1.0 only at width 2 (below the rule-out widths): not PROCEED, not RULE OUT
    widths = [B.width_summary(block(2, chunk=3200.0, corun=40.0), 2), B.width_summary(block(8), 8)]
    assert B.decide(widths)[0] == "UNCERTAIN"
    # co-run rounds of 170 ms: no stall gain over the 160 ms gap -> RULE OUT
    widths = [B.width_summary(block(8, chunk=1800.0, corun=170.0), 8)]
    assert B.decide(widths)[0] == "RULE OUT"
    # eta 0.9 (between the thresholds: C = 3200 / 1.1) -> UNCERTAIN
    widths = [B.width_summary(block(8, chunk=3200.0 / 1.1, corun=40.0), 8)]
    assert widths[0]["arms"]["high"]["eta_median"] == pytest.approx(0.9, abs=0.01)
    assert B.decide(widths)[0] == "UNCERTAIN"
    # a hang rules out whatever was measured
    assert B.decide([B.width_summary(block(8), 8)], hung=True)[0] == "RULE OUT"


def test_decide_baseline_drift_makes_a_borderline_verdict_uncertain():
    # solo chunks 1600 / 1700 ms (6% drift): eta = 2 (2750 - P) / 2750 spans 0.764..0.836 across the baselines
    s = B.width_summary(block(8, prompt=1600.0, prompt2=1700.0, chunk=2750.0, corun=40.0), 8)
    lo, hi = s["arms"]["high"]["eta_drift_bounds"]
    assert lo < B.ETA_PROCEED < hi
    verdict, reasons = B.decide([s])
    assert verdict == "UNCERTAIN" and any("depends on the solo baseline" in r for r in reasons)


def test_normal_priority_arm_is_reported_not_decided():
    s = B.width_summary(block(8, normal_chunk=3200.0), 8)
    assert s["arms"]["normal"]["eta_median"] > B.ETA_RULE_OUT
    assert B.decide([s])[0] == "PROCEED"
    assert "normal" in B.report([s])
