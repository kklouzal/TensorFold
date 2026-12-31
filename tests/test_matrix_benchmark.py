"""Serving-matrix benchmark contracts against a local fake OpenAI server; no GPU or model is needed."""
import hashlib
import importlib.util
import json
import math
import statistics
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from test_deepseek_v41_serving import app_for, model_dir as deepseek_model_dir  # noqa: F401

TOOLS = Path(__file__).resolve().parents[1] / "tools"


@pytest.fixture(scope="module")
def mb():
    spec = importlib.util.spec_from_file_location("matrix_benchmark_under_test", TOOLS / "matrix_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(TOOLS))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


CORPUS = "".join(f"line {i} of the frozen corpus\n" for i in range(2000))


def make_plan(mb, tmp_path, lengths, levels, reps):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(CORPUS, encoding="utf-8")
    prompts = {}
    for mode, arrival, c, length, rep, slot in mb.plan_keys(["greedy", "sampled"], ["sync"], levels, lengths, reps,
                                                            True):
        key = mb.prompt_key(mode, arrival, c, length, rep, slot)
        start = (int(hashlib.sha256(key.encode()).hexdigest(), 16) % 1000) * 10
        text = mb.message(key, CORPUS[start:start + length])
        prompts[key] = {"start": start, "end": start + length, "tokens": len(text),
                        "sha256": mb.sha256(text.encode("utf-8"))}
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"schema": mb.PLAN_SCHEMA, "version": 1, "corpus_sha256": mb.sha256(CORPUS.encode()),
                                "prompts": prompts}))
    return plan, corpus


class Fake(BaseHTTPRequestHandler):
    """Prompt tokens = message characters; one SSE piece per token; optional prefix-cache report."""
    cached = 0
    seen: ClassVar[list] = []
    piece_hook = None
    refuse = None

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "m", "max_model_len": 4096}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append(request)
        if Fake.refuse is not None and Fake.refuse(request):
            self.send_error(503)
            return
        prompt = len(request["messages"][0]["content"])
        n = request["max_tokens"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(n):
            if Fake.piece_hook is not None:
                Fake.piece_hook(request, i)
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": f"t{i} "}}]}).encode() +
                             b"\n\n")
            self.wfile.flush()
        usage = {"prompt_tokens": prompt, "completion_tokens": n,
                 "prompt_tokens_details": {"cached_tokens": Fake.cached}}
        self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\ndata: [DONE]\n\n")


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    Fake.cached, Fake.seen = 0, []
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def run_args(mb, url, plan, corpus, out, *extra):
    argv = ["matrix_benchmark.py", "run", "--url", url, "--model", "m", "--plan", str(plan), "--corpus", str(corpus),
            "--out", str(out), "--label", "test", "--lanes", "2", "--concurrency", "1,2,4", "--lengths", "100,4090",
            "--reps", "2", "--output-tokens", "8", "--warmup-lengths", "100", *extra]
    old = sys.argv
    sys.argv = argv
    try:
        return mb.main()
    finally:
        sys.argv = old


def test_newcomer_waits_for_every_incumbent_without_blocking_their_streams(mb, server, tmp_path, monkeypatch):
    plan, corpus = make_plan(mb, tmp_path, [100], [3], 1)
    out = tmp_path / "overlap.json"
    newcomer_started = threading.Event()

    def hold_after_two_pieces(body, piece):
        text = body["messages"][0]["content"]
        if "/sync/c3/l100/r0/s2" in text:
            newcomer_started.set()
        elif "/sync/c3/l100/r0/" in text and piece == 2:
            assert newcomer_started.wait(5)

    monkeypatch.setattr(Fake, "piece_hook", hold_after_two_pieces)
    assert run_args(mb, server, plan, corpus, out, "--modes", "greedy", "--lengths", "100",
                    "--concurrency", "3", "--lanes", "3", "--reps", "1",
                    "--newcomer-after-pieces", "2", "--deadline", "5") == 0
    artifact = json.loads(out.read_text())
    cell, = artifact["cells"]
    assert cell["status"] == "measured" and cell["key"] == "v1/greedy/after2pieces/c3/l100"
    assert cell["newcomer"]["request_key"] == "v1/greedy/sync/c3/l100/r0/s2"
    assert cell["newcomer"]["first_text_s"] > cell["newcomer"]["sent_s"]
    assert artifact["warmup"][0]["arrival"] == "warmup"


def test_newcomer_is_never_sent_when_an_incumbent_ends_before_the_milestone(mb, server, tmp_path):
    plan, corpus = make_plan(mb, tmp_path, [100], [2], 1)
    out = tmp_path / "incomplete.json"
    assert run_args(mb, server, plan, corpus, out, "--modes", "greedy", "--lengths", "100",
                    "--concurrency", "2", "--reps", "1", "--newcomer-after-pieces", "9", "--deadline", "5") == 1
    cell, = json.loads(out.read_text())["cells"]
    assert cell["status"] == "failed"
    assert any("ended before the text-piece milestone" in p for p in cell["problems"])
    assert cell["requests"][0]["usage"]["completion_tokens"] == 8
    assert not any("/sync/c2/l100/r0/s1" in b["messages"][0]["content"] for b in Fake.seen)


def test_newcomer_is_never_sent_after_a_ready_incumbent_finishes(mb, server, tmp_path, monkeypatch):
    plan, corpus = make_plan(mb, tmp_path, [100], [3], 1)
    out = tmp_path / "finished.json"

    def wait_for_first_incumbent(body, piece):
        if piece == 0 and "/sync/c3/l100/r0/s1" in body["messages"][0]["content"]:
            first = next((t for t in threading.enumerate() if t.name == "matrix-0"), None)
            if first is not None:
                first.join(5)
                assert not first.is_alive()

    monkeypatch.setattr(Fake, "piece_hook", wait_for_first_incumbent)
    assert run_args(mb, server, plan, corpus, out, "--modes", "greedy", "--lengths", "100",
                    "--concurrency", "3", "--lanes", "3", "--reps", "1",
                    "--newcomer-after-pieces", "2", "--deadline", "5") == 1
    cell, = json.loads(out.read_text())["cells"]
    assert cell["status"] == "failed" and "incumbent ended before the newcomer was sent" in cell["problems"][0]
    assert all(r["usage"]["completion_tokens"] == 8 for r in cell["requests"][:2])
    assert not any("/sync/c3/l100/r0/s2" in b["messages"][0]["content"] for b in Fake.seen)


def test_newcomer_refusal_is_a_failed_cell_and_cannot_be_retried(mb, server, tmp_path, monkeypatch):
    plan, corpus = make_plan(mb, tmp_path, [100], [2], 1)
    out = tmp_path / "refused.json"
    newcomer_started = threading.Event()

    def refuse_newcomer(body):
        if "/sync/c2/l100/r0/s1" in body["messages"][0]["content"]:
            newcomer_started.set()
            return True
        return False

    def hold_after_two_pieces(body, piece):
        if piece == 2 and "/sync/c2/l100/r0/s0" in body["messages"][0]["content"]:
            assert newcomer_started.wait(5)

    monkeypatch.setattr(Fake, "refuse", refuse_newcomer)
    monkeypatch.setattr(Fake, "piece_hook", hold_after_two_pieces)
    args = ("--modes", "greedy", "--lengths", "100", "--concurrency", "2", "--reps", "1",
            "--newcomer-after-pieces", "2", "--deadline", "5")
    with pytest.raises(SystemExit) as error:
        run_args(mb, server, plan, corpus, out, *args, "--retry-overloaded", "1")
    assert error.value.code == 2 and not Fake.seen
    assert run_args(mb, server, plan, corpus, out, *args) == 1
    cell, = json.loads(out.read_text())["cells"]
    assert cell["status"] == "failed" and "HTTP Error 503" in cell["problems"][0]
    assert sum("/sync/c2/l100/r0/s1" in b["messages"][0]["content"] for b in Fake.seen) == 1


@pytest.mark.parametrize(("command", "arguments"), [
    ("plan", ["--tokenizer", "model-dir", "--template", "chat.jinja"]),
    ("run", ["--plan", "plan.json", "--model", "m", "--label", "candidate"]),
])
@pytest.mark.parametrize("override", [False, True])
def test_plan_and_run_share_default_matrix_and_allow_explicit_overrides(mb, monkeypatch, command, arguments, override):
    argv = ["matrix_benchmark.py", command, "--corpus", "corpus.txt", "--out", "out.json", *arguments]
    if override:
        argv.extend(["--concurrency", "1,32", "--lengths", "4096,65536"])
    monkeypatch.setattr(sys, "argv", argv)
    parsed = []
    monkeypatch.setattr(mb, "build_plan" if command == "plan" else "run", parsed.append)
    mb.main()
    args, = parsed
    assert args.concurrency == ([1, 32] if override else [1, 2, 4, 8, 16])
    assert args.lengths == ([4096, 65536] if override else [8192])
    assert args.modes == ["greedy", "sampled"]


def test_deepseek_plan_counts_the_standard_cuda_render(mb, deepseek_model_dir):
    model_dir = deepseek_model_dir
    app = app_for(model_dir, default_thinking=True)
    text = "Keep literal text <｜DSML｜ calls> in a quoted example.\nSummarize the rest."
    args = SimpleNamespace(deepseek_v41=True, tokenizer=model_dir)
    count, offsets, metadata = mb._plan_tokenization(args, text)
    expected = app.tokenize({"messages": [{"role": "user", "content": text}],
                             "chat_template_kwargs": {"enable_thinking": False}})
    assert count(text) == expected["count"]
    assert offsets == [start for start, _ in app.tok.encode(text, add_special_tokens=False).offsets]
    assert metadata["template_sha256"] == expected["chat_template_sha256"]


def test_run_measures_supported_cells_and_records_gated_ones(mb, server, tmp_path):
    plan, corpus = make_plan(mb, tmp_path, [100, 4090], [1, 2, 4], 2)
    out = tmp_path / "result.json"
    assert run_args(mb, server, plan, corpus, out) == 0
    data = json.loads(out.read_text())
    measured = {(c["mode"], c["c"], c["length"], c["rep"]) for c in data["cells"]}
    assert measured == {(m, c, 100, r) for m in ("greedy", "sampled") for c in (1, 2) for r in (0, 1)}
    reasons = {(g["c"], g["length"]): g["status"] for g in data["gated"] if g["mode"] == "greedy"}
    assert reasons == {(1, 4090): "infeasible", (2, 4090): "infeasible", (4, 100): "pending",
                       (4, 4090): "pending"}
    for cell in data["cells"]:
        assert cell["status"] == "measured" and cell["metrics"]["requests"] == cell["c"]
        assert cell["metrics"]["prefill_agg_tps"] > 0 and cell["metrics"]["decode_median_tps"] > 0
        assert cell["metrics"]["decode_agg_tps"] > 0
    keys = [r["key"] for c in data["cells"] + data["warmup"] for r in c["requests"]]
    assert len(keys) == len(set(keys))  # every request has its own prompt
    greedy = [r for r in Fake.seen if r.get("temperature") == 0]
    sampled = [r for r in Fake.seen if "temperature" not in r]
    assert greedy and sampled and all("seed" in r and "top_p" not in r for r in sampled)


def test_prefix_cache_hits_invalidate_the_cell(mb, server, tmp_path):
    plan, corpus = make_plan(mb, tmp_path, [100, 4090], [1, 2, 4], 2)
    Fake.cached = 3
    out = tmp_path / "result.json"
    assert run_args(mb, server, plan, corpus, out, "--modes", "greedy") == 1
    data = json.loads(out.read_text())
    assert all(c["status"] == "invalid" for c in data["cells"])
    assert "prefix cache" in data["cells"][0]["problems"][0]


def arm(tmp_path, mb, name, values, session=None, plan="p"):
    """values: {(c, length): [(prefill, decode) per repeat]}; ``session``: the server instance id (else none)."""
    cells = []
    for (c, length), reps in values.items():
        for rep, (prefill, decode) in enumerate(reps):
            cells.append({"mode": "greedy", "arrival": "sync", "c": c, "length": length, "rep": rep,
                          "status": "measured", "problems": [],
                          "metrics": {"prefill_agg_tps": prefill, "decode_median_tps": decode}})
    path = tmp_path / name
    path.write_text(json.dumps({"schema": mb.SCHEMA, "label": name, "plan_sha256": plan, "output_tokens": 512,
                                "session": session and {"instance_id": session}, "cells": cells, "gated": []}))
    return str(path)


def compare(mb, tmp_path, ref, cand, *calibration, aggregate=False):
    out = tmp_path / "cmp.json"
    old = sys.argv
    sys.argv = ["matrix_benchmark.py", "compare", ref, cand, "--json", str(out)]
    if aggregate:
        sys.argv.append("--aggregate-decode")
    for group in calibration:
        sys.argv += ["--calibration", group]
    try:
        assert mb.main() == 0
    finally:
        sys.argv = old
    return json.loads(out.read_text())


def test_aggregate_decode_uses_the_whole_cohort_interval(mb):
    requests = [
        {"sent": 100.0, "arrivals_s": [1, 2, 3], "usage": {"completion_tokens": 13}},
        {"sent": 103.0, "arrivals_s": [1, 2, 3], "usage": {"completion_tokens": 19}},
    ]
    assert mb.aggregate_decode_tps(requests) == 6.0  # 30 tokens over 101–106, including the gap
    assert mb.aggregate_decode_tps(requests[:1]) == 6.0
    assert mb.aggregate_decode_tps([]) is None


def test_tail_decode_excludes_the_prompt_fill_span(mb):
    """Request 2's first piece (its prompt fill) ends at t=4; request 1 decoded through that span. Only pieces after
    t=4 count, each request's decode tokens apportioned evenly over its pieces after the first."""
    requests = [
        {"sent": 100.0, "arrivals_s": [1, 2, 3, 5, 6], "usage": {"completion_tokens": 9}},  # 8 tokens over 4 pieces
        {"sent": 100.0, "arrivals_s": [4, 5, 6], "usage": {"completion_tokens": 5}},  # 4 tokens over 2 pieces
    ]
    assert mb.tail_decode_tps(requests) == pytest.approx((8 * 2 / 4 + 4) / 2)
    assert mb.aggregate_decode_tps(requests) == pytest.approx(12 / 5)
    assert mb.tail_decode_tps(requests[:1]) == mb.aggregate_decode_tps(requests[:1]) == pytest.approx(8 / 5)
    assert mb.tail_decode_tps(requests[:1] + [{}]) is None
    rounds = [{"usage": {"completion_tokens": 9}, "server": {"decode_s": 0.4, "rounds": 4}},
              {"usage": {"completion_tokens": 5}, "server": {"decode_s": 0.2, "rounds": 1}}]
    assert mb.server_round_metrics(rounds) == pytest.approx({"server_ms_per_round": 120.0,
                                                            "server_tokens_per_round": 12 / 5})
    assert mb.server_round_metrics(rounds + [{"usage": {"completion_tokens": 9}, "server": {}}]) == {}


@pytest.mark.parametrize("record", [
    {},
    {"sent": "100", "arrivals_s": [1, 2], "usage": {"completion_tokens": 2}},
    {"sent": 100, "arrivals_s": [1, 3, 2], "usage": {"completion_tokens": 2}},
    {"sent": 100, "arrivals_s": [1, 2], "usage": {"completion_tokens": True}},
    {"sent": 100, "arrivals_s": [1, float("nan"), 2], "usage": {"completion_tokens": 2}},
])
def test_aggregate_decode_requires_complete_ordered_arrivals_and_usage(mb, record):
    complete = {"sent": 100.0, "arrivals_s": [1, 2, 3], "usage": {"completion_tokens": 13}}
    assert mb.aggregate_decode_tps([complete, record]) is None


def test_piece_gap_diagnostics_keep_session_phases_and_empty_suffixes(mb):
    cell = {"c": 2, "requests": [{"sent": 100, "arrivals_s": [1, 2, 10, 11]},
                                 {"sent": 104, "arrivals_s": [1, 3]}]}
    assert mb.text_piece_gap_diagnostics(cell) == {
        "all": {"n": 4, "p99_ms": 8000, "max_ms": 8000},
        "after_all_first_pieces": {"n": 2, "p99_ms": 2000, "max_ms": 2000},
    }
    cell["requests"][1]["arrivals_s"] = [10]
    assert mb.text_piece_gap_diagnostics(cell)["after_all_first_pieces"] == {
        "n": 0, "p99_ms": None, "max_ms": None,
    }
    assert mb.text_piece_gap_diagnostics({**cell, "c": 3}) is None
    cell["requests"][1]["arrivals_s"] = [10, 9]
    assert mb.text_piece_gap_diagnostics(cell) is None


def test_summary_can_archive_per_repeat_piece_gaps(mb, tmp_path, monkeypatch):
    result = Path(arm(tmp_path, mb, "input.json", {(1, 8192): [(5000, 230)]}, session="first"))
    data = json.loads(result.read_text())
    data["cells"][0]["requests"] = [{"sent": 100, "arrivals_s": [1, 2, 4]}]
    result.write_text(json.dumps(data))
    out = tmp_path / "summary.json"
    monkeypatch.setattr(sys, "argv", ["matrix_benchmark.py", "summary", str(result), "--gaps", "--json", str(out)])
    assert mb.main() == 0
    row, = json.loads(out.read_text())["rows"]
    assert row["prefill_agg_tps"]["ci95"][1] is None
    diagnostics, = row["text_piece_gaps"]
    assert diagnostics["session"] == "first" and diagnostics["repeat"] == 0
    assert diagnostics["gaps"]["after_all_first_pieces"]["p99_ms"] == 2000


def test_opt_in_comparison_recovers_raw_aggregate_decode_and_requires_coverage(mb, tmp_path):
    ref = arm(tmp_path, mb, "ref.json", {(1, 4096): [(5000, 230)]})
    cand = arm(tmp_path, mb, "cand.json", {(1, 4096): [(5000, 240)]})
    key = "v1/greedy/sync/c1/l4096"
    missing = compare(mb, tmp_path, ref, cand, aggregate=True)
    assert missing["coverage"]["missing_aggregate_decode"] == [key]
    assert missing["verdict"].startswith("incomplete")

    for path, span in ((ref, 4.0), (cand, 2.0)):
        file = Path(path)
        data = json.loads(file.read_text())
        data["cells"][0]["requests"] = [
            {"sent": 10.0, "arrivals_s": [1, 1 + span], "usage": {"completion_tokens": 512}}
        ]
        file.write_text(json.dumps(data))
    result = compare(mb, tmp_path, ref, cand, aggregate=True)
    aggregate = result["aggregate"]["decode_agg_tps"]
    assert aggregate["geomean_ratio"] == pytest.approx(2.0) and aggregate["df"] == 0
    assert result["aggregate"]["decode_tail_tps"]["geomean_ratio"] == pytest.approx(2.0)
    assert result["coverage"]["missing_aggregate_decode"] == []
    assert result["verdict"].startswith("uncertain")


def test_aggregate_comparison_refuses_partial_cohorts_and_disjoint_metric_repeats(mb, tmp_path):
    values = {(2, 4096): [(5000, 230), (5100, 240)]}
    ref = arm(tmp_path, mb, "ref.json", values)
    cand = arm(tmp_path, mb, "cand.json", values)
    complete = [{"sent": 10.0, "arrivals_s": [1, 2], "usage": {"completion_tokens": 512}}] * 2
    for path, valid_repeat in ((ref, 0), (cand, 1)):
        file = Path(path)
        data = json.loads(file.read_text())
        for cell in data["cells"]:
            cell["requests"] = complete if cell["rep"] == valid_repeat else complete[:1]
        file.write_text(json.dumps(data))
    result = compare(mb, tmp_path, ref, cand, aggregate=True)
    row, = result["rows"]
    assert row["decode_median_tps"]["repeats"] == [0, 1]
    assert row["decode_agg_tps"] is None and "decode_agg_tps" not in result["aggregate"]
    assert result["coverage"]["missing_aggregate_decode"] == ["v1/greedy/sync/c2/l4096"]
    assert result["verdict"].startswith("incomplete")


BASE = {(1, 4096): [(5000, 230), (5010, 200), (4990, 250)], (1, 65536): [(3800, 180), (3900, 170), (3850, 190)]}


def sessions(tmp_path, mb, prefix, values, shifts):
    """One result file per server session; session i scales every value by shifts[i] (between-process shift)."""
    return ",".join(arm(tmp_path, mb, f"{prefix}{i}.json", {key: [(p * f, d * f) for p, d in reps]
                                                              for key, reps in values.items()}, f"{prefix}{i}")
                    for i, f in enumerate(shifts))


def scaled(values, prefill, decode, cell=None):
    return {key: [(p * prefill, d * decode) for p, d in reps] if cell in (None, key) else reps
            for key, reps in values.items()}


def test_one_regressed_cell_rejects_despite_aggregate_gain(mb, tmp_path):
    ref = sessions(tmp_path, mb, "ref", BASE, (1.0, 1.002, 0.999))
    better = scaled(scaled(BASE, 1.2, 1.2), 0.98 / 1.2, 1.0, (1, 65536))
    result = compare(mb, tmp_path, ref, sessions(tmp_path, mb, "cand", better, (1.001, 0.999, 1.0)))
    assert result["verdict"].startswith("regression")
    assert result["aggregate"]["prefill_agg_tps"]["geomean_ratio"] > 1
    row = next(r for r in result["rows"] if r["cell"].endswith("l65536"))
    assert row["prefill_agg_tps"]["design"] == "session" and row["prefill_agg_tps"]["class"] == "regression"
    assert row["prefill_agg_tps"]["sessions"] == [3, 3] and row["prefill_agg_tps"]["df"] == 4


def test_session_is_the_unit_and_missing_cells_are_incomplete(mb, tmp_path):
    ref = sessions(tmp_path, mb, "ref", BASE, (1.0, 1.002))
    gain = scaled(BASE, 1.01, 1.01)
    assert compare(mb, tmp_path, ref, sessions(tmp_path, mb, "cand", gain, (1.0, 0.999)))["verdict"].startswith(
        "superior")
    # One session per arm without calibration: repeat noise alone cannot bound process-to-process variation.
    single = compare(mb, tmp_path, arm(tmp_path, mb, "r.json", BASE, "x"), arm(tmp_path, mb, "c.json", gain, "y"))
    assert single["verdict"].startswith("uncertain") and "no replicated server sessions" in single["verdict"]
    # The same single sessions with an A/A calibration group become decidable.
    calibrated = compare(mb, tmp_path, arm(tmp_path, mb, "r.json", BASE, "x"), arm(tmp_path, mb, "c.json", gain, "y"),
                         sessions(tmp_path, mb, "aa", BASE, (1.0, 1.001, 0.999)))
    assert calibrated["verdict"].startswith("superior") and calibrated["aggregate"]["decode_median_tps"]["df"] == 2
    partial = sessions(tmp_path, mb, "part", {(1, 4096): gain[(1, 4096)]}, (1.0, 0.999))
    result = compare(mb, tmp_path, ref, partial)
    assert result["verdict"].startswith("incomplete")
    assert result["coverage"]["missing_in_candidate"] == ["v1/greedy/sync/c1/l65536"]


def test_files_of_one_server_process_merge_and_a_session_cannot_be_reused(mb, tmp_path):
    first = {key: reps[:2] for key, reps in BASE.items()}
    arm_files = arm(tmp_path, mb, "a.json", first, "same") + "," + arm(tmp_path, mb, "b.json", first, "same")
    with pytest.raises(ValueError, match="duplicate repeat"):
        mb.load_arm(arm_files)
    former = Path(arm(tmp_path, mb, "former.json", BASE, "one"))
    former.write_text(former.read_text().replace(mb.SCHEMA, "tensorfold.matrix-benchmark"))      # from before 2026-12-31
    assert mb.load_arm(str(former))["plan"]
    assert len(mb.load_arm(arm(tmp_path, mb, "a.json", BASE, "one") + "," +
                           arm(tmp_path, mb, "b.json", BASE, "two"))["sessions"]) == 2
    ref = sessions(tmp_path, mb, "ref", BASE, (1.0, 1.001))
    with pytest.raises(ValueError, match="appears in two"):
        compare(mb, tmp_path, ref, sessions(tmp_path, mb, "cand", BASE, (1.0, 1.0)), ref)


def test_cross_process_aa_is_not_a_regression(mb, tmp_path):
    """Regression test: two server processes of one identical Gemma 4 SM70 configuration (rows-5 sessions s and r)
    differ by about 1% in prefill. Repeat-paired intervals inside one process called that a familywise regression
    (aggregate 0.989, 95% 0.981-0.997); with the session as the unit and the other identical-configuration session
    groups as calibration it is uncertain, while the real decode gain of 4 draft rows over 5 stays established."""
    data = json.loads((Path(__file__).parent / "fixtures" / "matrix_draft_rows_sessions.json").read_text())

    def files(*names):
        return ",".join(arm(tmp_path, mb, name + ".json",
                            {(1, int(length)): [tuple(r) for r in reps]
                             for length, reps in data["sessions"][name]["cells"].items()},
                            data["sessions"][name]["instance_id"], data["plan_sha256"]) for name in names)

    s, r = data["sessions"]["s"]["cells"], data["sessions"]["r"]["cells"]
    # The former repeat-paired aggregate on this pair excluded 1: the fixture still holds the false positive.
    diffs = [[math.log(b[0] / a[0]) for a, b in zip(s[length], r[length])] for length in s]
    mean = statistics.fmean(statistics.fmean(d) for d in diffs)
    se = math.sqrt(sum(statistics.variance(d) / len(d) for d in diffs)) / len(diffs)
    assert math.exp(mean + mb.t_half(0.95, 20) * se) < 1

    result = compare(mb, tmp_path, files("s"), files("r"), files("baseline", "aa"), files("rows4-s", "rows4-r"),
                     files("rows3-s", "rows3-r"))
    prefill = result["aggregate"]["prefill_agg_tps"]
    assert 0.985 < prefill["geomean_ratio"] < 0.993 and prefill["ci95"][0] < 1 < prefill["ci95"][1]
    assert prefill["df"] == 3 and prefill["regressions"] == 0 and result["verdict"].startswith("uncertain")

    gain = compare(mb, tmp_path, files("s", "r"), files("rows4-s", "rows4-r"), files("baseline", "aa"),
                   files("rows3-s", "rows3-r"))
    assert gain["aggregate"]["decode_median_tps"]["ci95"][0] > 1
    assert gain["aggregate"]["decode_median_tps"]["gains"] == 5


def with_outputs(path, outputs, rounds):
    """Give every measured cell of a result file one request per repeat: output hash ``outputs[rep]`` and engine
    statistics of 511 decode tokens over ``rounds`` rounds at 20 ms each."""
    file = Path(path)
    data = json.loads(file.read_text())
    for cell in data["cells"]:
        prompt = f"v1/greedy/sync/c{cell['c']}/l{cell['length']}/r{cell['rep']}/s0"
        cell["requests"] = [{"key": prompt, "output_sha256": outputs[cell["rep"]], "usage": {"completion_tokens": 512},
                             "server": {"decode_s": rounds * 0.02, "rounds": rounds, "token_sha": outputs[cell["rep"]]}}]
    file.write_text(json.dumps(data))
    return path


def test_trajectory_changed_cells_report_rounds_and_leave_the_decode_verdict(mb, tmp_path):
    """Regression test (P9 ETP4): C1 outputs repeat bit-identically within each arm but differ between them, so the
    candidate's lower decode is draft acceptance on one fixed trajectory, not speed. Its decode must not reject the
    candidate; prefill is still judged and engine ms/round and tokens/round are reported."""
    values = {(1, 8192): [(4400, 145), (4410, 146)]}
    ref = ",".join(with_outputs(arm(tmp_path, mb, f"r{i}.json", values, f"r{i}"), ["a0", "a1"], 177) for i in range(2))
    slower = {(1, 8192): [(4700 + i, 131 + i) for i in range(2)]}
    cand = ",".join(with_outputs(arm(tmp_path, mb, f"c{i}.json", {k: [(p * (1 + i / 1000), d) for p, d in v]
                                                                    for k, v in slower.items()}, f"c{i}"),
                                 ["b0", "b1"], 198) for i in range(2))
    result = compare(mb, tmp_path, ref, cand)
    row, = result["rows"]
    assert row["trajectory"] == {"status": "changed", "prompts": 2, "repeatable_changed": 2, "varying": 0}
    assert result["trajectory_changed"] == [row["cell"]]
    assert row["decode_median_tps"]["excluded"] == "trajectory-changed" and row["decode_median_tps"]["ratio"] < 0.95
    assert "decode_median_tps" not in result["aggregate"] and result["family_size"] == 1
    assert row["prefill_agg_tps"]["class"] == "gain" and result["verdict"].startswith("superior")
    assert "not judged" in result["verdict"] and "paired multi-prompt" in result["verdict"]
    rounds = row["rounds"]
    assert rounds["reference"] == pytest.approx({"ms_per_round": 20.0, "tokens_per_round": 511 / 177})
    assert rounds["tokens_per_round_ratio"] == pytest.approx(177 / 198)
    assert rounds["paired_tokens_per_round"]["prompts"] == 2

    # Outputs that vary inside an arm carry trajectory noise in the session variance: judged as before.
    with_outputs(ref.split(",")[1], ["x0", "x1"], 177)
    varied = compare(mb, tmp_path, ref, cand)
    assert varied["rows"][0]["trajectory"]["status"] == "varies" and varied["verdict"].startswith("regression")
