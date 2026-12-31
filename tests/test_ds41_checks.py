"""tools/ds41_checks against a stub server: every check passes on a right server and fails on a wrong one."""

import json
import math
import shutil
import subprocess
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
from ds41_stub_server import FAULTS, MODEL, StubServer, words

from tools.ds41_checks import (
    client,
    copy_rate,
    decode_sweep,
    draft_yield,
    fill_grid,
    mixed_widths,
    prompt_features,
    prompt_rows,
    prompt_turns,
    same_replies,
    sessions,
    smoke,
    tool_calls,
)

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "tools/ds41_checks/in_server_ab.patch"
PATCH_BASE = "9fcee292"


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    path = tmp_path_factory.mktemp("corpus") / "corpus.txt"
    path.write_text(" ".join(words("corpus", 100000)), encoding="utf-8")
    return str(path)


@pytest.fixture(autouse=True)
def short_waits(monkeypatch):
    """The commands wait for a real server's pace; no wait here is longer than 20 ms, and a hang ends soon."""
    clock = SimpleNamespace(time=time.time, perf_counter=time.perf_counter, sleep=lambda s: time.sleep(min(s, 0.02)))
    for module in (client, decode_sweep, fill_grid, prompt_rows, prompt_turns, sessions):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(client, "START_S", 10)
    monkeypatch.delenv("PROVIDERONE_API_KEY", raising=False)


@pytest.fixture
def failed(monkeypatch):
    """The names of the failed checks, in order."""
    names, finish = [], client.Checks.finish

    def recorded(self):
        names.extend(result["name"] for result in self.results if not result["pass"])
        return finish(self)

    monkeypatch.setattr(client.Checks, "finish", recorded)
    return names


# ---------------------------------------------------------------- pass on a right server, fail on a wrong one

@pytest.mark.parametrize("command", [smoke, prompt_features, prompt_rows, mixed_widths])
def test_a_right_server_passes(command, failed, capsys):
    with StubServer(prompt_tok_s=1e6) as stub:              # 150,000 tokens still fill when prompt_rows cancels them
        assert command.main(["--url", stub.url]) == 0
    assert not failed and "PASSED" in capsys.readouterr().out
    assert all(body is None or body["model"] == MODEL for _, body in stub.requests)


@pytest.mark.parametrize(("command", "fault", "wanted"), [
    (smoke, "no_reasoning", {"thinking"}),
    (smoke, "blind", {"vision_red", "vision_blue"}),
    (smoke, "one_call", {"parallel_tools"}),
    (smoke, "loops", {"no_repetition"}),
    (smoke, "stops_short", {"text", "thinking", "russian", "vision_red", "vision_blue", "no_repetition"}),
    (prompt_features, "wrong_effort", {"effort low", "effort max"}),
    (prompt_features, "no_schema", {"schema in the prompt", "the model reads the schema"}),
    (prompt_features, "eats_control_words", {f"text {word}" for word in prompt_features.CONTROL_WORDS}),
    (prompt_features, "swaps_tool_results", {"images follow their calls"}),
    (prompt_features, "cuts_arguments", {"call with unmatched marks"}),
    (prompt_features, "leaks_markup", {"streamed call after prose"}),
    (prompt_features, "no_reuse", {"follow-up reuses the last turn"}),
    (prompt_rows, "keeps_old_rows", {"turn: new word", "fork: another word"}),
    (prompt_rows, "blind", {f"image {sizes}" for sizes in ("500+7000", "9000+200", "9000+9000")}),
    (prompt_rows, "refuses_background", {"every request together was answered"}),
])
def test_a_wrong_server_fails_the_check_that_looks_there(command, fault, wanted, failed):
    with StubServer(fault, prompt_tok_s=1e6) as stub:
        assert command.main(["--url", stub.url]) == 1
    assert set(failed) == wanted


def test_a_lost_part_of_the_prompt_is_found(failed):
    """Every cold question fails unless its word is near the end of the prompt."""
    with StubServer("loses_the_start") as stub:
        assert prompt_rows.main(["--url", stub.url]) == 1
    lost = {f"cold {tokens} at {share}" for tokens in (2700, 6000, 9000, 20000, 60000) for share in (0.02, 0.5)}
    assert lost <= set(failed)
    assert "cold 400 at 0.97" not in failed and {"cancelled, sent again", "exact repeat"} <= set(failed)


def test_a_prompt_that_was_not_cancelled_in_time_is_no_pass(failed, monkeypatch):
    monkeypatch.setattr(prompt_rows, "time", SimpleNamespace(time=time.time, sleep=lambda s: time.sleep(min(s, 0.5))))
    with StubServer() as stub:                              # 150,000 tokens fill in 30 ms
        rows = prompt_rows.PromptRows(client.Server(stub.url), 11.0)
        rows.cancelled()
    assert rows.check.finish() == 1 and failed == ["cancelled while it filled"]


@pytest.mark.parametrize(("fault", "said"), [
    ("strict_breaks", "schema"), ("stops_short", None), ("refuses_when_busy", "ERROR"), ("counts_a_failure", None)])
def test_mixed_widths_fails_a_broken_width(fault, said, capsys, tmp_path):
    out = tmp_path / "out.json"
    with StubServer(fault, prompt_tok_s=3000) as stub:      # slow enough for all requests of a width to meet
        code = mixed_widths.main(["--url", stub.url, "--widths", "1,8,16", "--out", str(out)])
    printed = capsys.readouterr().out
    if fault == "stops_short":                              # only mistakes that a model can make: they are reported
        assert code == 0 and "copy differs" in printed and "0 broken replies" in printed
        return
    assert code == 1 and "FAILED" in printed and (said is None or said in printed)
    assert json.loads(out.read_text())["failed"] == (28 if fault == "counts_a_failure" else 0)
    if said:
        assert "width 1 " in printed and all("OK" in line for line in printed.splitlines() if "width 1 " in line)


def test_same_replies_finds_one_changed_reply(tmp_path, capsys):
    files = [str(tmp_path / name) for name in ("a", "b", "c")]
    for path, faults in zip(files, ((), (), ("other_bits",))):
        with StubServer(*faults) as stub:
            assert same_replies.main(["run", path, "--url", stub.url]) == 0
    assert len(json.loads(Path(files[0]).read_text())) == 39
    assert same_replies.main(["compare", files[0], files[1]]) == 0
    capsys.readouterr()
    assert same_replies.main(["compare", files[0], files[2]]) == 1
    printed = capsys.readouterr().out
    assert printed.startswith("seed3 differs at character ") and "38 of 39 replies the same" in printed


def test_draft_yield_measures_the_rounds_and_checks_the_prompt_length(corpus, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(draft_yield, "TEXTS", 4)
    files = [str(tmp_path / name) for name in ("a", "b", "c")]
    with StubServer(round_tokens=4) as stub:
        assert draft_yield.main(["run", files[0], "--url", stub.url, "--corpus", corpus]) == 0
    with StubServer(round_tokens=2) as stub:            # half of the drafts are lost
        assert draft_yield.main(["run", files[1], "--url", stub.url, "--corpus", corpus]) == 0
    assert json.loads(Path(files[0]).read_text())["400"] == [4 * 64, 4 * 16, 0]
    lengths = [body["messages"] for path, body in stub.requests if path == "/v1/chat/completions"]
    assert len(lengths) == 4 * len(draft_yield.LENGTHS)
    capsys.readouterr()
    assert draft_yield.main(["compare", files[0], files[1]]) == 0
    printed = capsys.readouterr().out
    assert printed.count("4.00 -> 2.00  x0.500") == len(draft_yield.LENGTHS)
    with StubServer("miscounts") as stub:
        assert draft_yield.main(["run", files[2], "--url", stub.url, "--corpus", corpus]) == 1
    with StubServer("drafts_nothing") as stub:
        assert draft_yield.main(["run", files[2], "--url", stub.url, "--corpus", corpus]) == 2


def test_copy_rate_counts_and_pairs_the_copies(tmp_path, capsys):
    files = [str(tmp_path / name) for name in ("a", "b")]
    for path, faults in zip(files, ((), ("eats_control_words",))):
        with StubServer(*faults) as stub:
            assert copy_rate.main(["run", path, "--url", stub.url, "--options", '{"priority": "background"}']) == 0
        assert all(body["priority"] == "background" for path, body in stub.requests if body)
    assert "control: 240 of 240 copied exactly, plain: 240 of 240" in capsys.readouterr().out
    assert copy_rate.main(["compare", *files]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("control  of 240: right 240 -> 0, gained 0, lost 240, p 0.000")
    assert printed[1].startswith("plain    of 240: right 240 -> 240, gained 0, lost 0, p 1.000")
    assert copy_rate.sign_test(1, 9) == pytest.approx(2 * 11 / 1024) and copy_rate.sign_test(5, 5) == 1.0


def test_tool_calls_measures_and_pairs_the_failures(corpus, tmp_path, capsys):
    files = [str(tmp_path / name) for name in ("a", "b", "c", "d")]
    printed = []
    for path, faults in zip(files, ((), ("invents_calls",), ("wrong_arguments",))):
        with StubServer(*faults) as stub:
            assert tool_calls.main(["run", path, "--url", stub.url, "--corpus", corpus, "--tries", "3"]) == 0
        printed.append(capsys.readouterr().out.splitlines())
    asked = [body for path, body in stub.requests if body and "tools" in body]
    seeds = [body["seed"] for body in asked]
    assert len(seeds) == len(set(seeds)) == 60 and all(body["max_tokens"] == 4000 for body in asked)
    invented = sum(seed % 3 == 0 for seed in seeds)
    assert printed[0][-1].startswith("failed: 0 of 60, 0.0% (95 %: 0.0% to 6.0%); ")
    assert printed[1][-1].startswith(f"failed: {invented} of 60, ") and f"{invented} tag in text" in printed[1][-1]
    assert printed[2][-1].startswith("failed: 60 of 60, 100.0%") and "60 arguments" in printed[2][-1]
    assert sum(tried[0]["prompt"] > 95000 for tried in json.loads(Path(files[0]).read_text())["tries"].values()) == 6
    for other, said in ((0, "+0.0% over 20 prompts, p 1.000"), (2, "+100.0% over 20 prompts, p 0.000")):
        assert tool_calls.main(["compare", files[0], files[other]]) == 0 and said in capsys.readouterr().out
    with StubServer() as stub:              # another limit is another question; a run of cut replies says nothing
        short = ["--tries", "1", "--max-tokens", "2"]
        assert tool_calls.main(["run", files[3], "--url", stub.url, "--corpus", corpus, *short]) == 2
    assert tool_calls.main(["compare", files[0], files[3]]) == 2


def test_tool_calls_conversations_are_well_formed():
    from providerone.families.deepseek_v4.prompts_v41 import render

    for name, (kind, _) in tool_calls.CASES.items():
        tools, made = tool_calls.SETTINGS[kind][0], tool_calls.messages(name, lambda part, tokens: f"[{part} {tokens}]")
        waiting = []
        for said in made:
            for call in said.get("tool_calls", ()):
                waiting.append(call["id"])
                reply = {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [call]}}]}
                assert tool_calls.failure(reply, tools) is None, (name, call)
            if said["role"] == "tool":
                assert waiting.pop(0) == said["tool_call_id"]
        assert not waiting and made[-1]["role"] in ("user", "tool")
        assert render(messages=made, tools=tools, thinking=True)


@pytest.mark.parametrize(("message", "kind"), [
    ({"content": "I would read it."}, "no call"), ({"content": "", "reasoning_content": "Hm."}, "no call"),
    ({"content": "Now:\n<invoke name=\"read_file\">"}, "tag in text"), ({"content": "<｜DSML｜ calls>"}, "tag in text"),
    ({"content": "<run_command>ls"}, "tag in text"),
    ({"content": None, "reasoning_content": "So\n<tool_call>"}, "in reasoning"), (("find", "{}"), "unoffered"),
    (("read_file", '{"path": '), "arguments"), (("read_file", "[]"), "arguments"), (("read_file", '{"path": 3}'), "arguments"),
    (("read_file", '{"path": "a", "line": 1}'), "arguments"), (("read_file", '{"path": "a", "limit": true}'), "arguments"),
    (("read_file", '{"path": "a", "limit": 9}'), None)])
def test_tool_calls_names_the_failure(message, kind):
    if isinstance(message, tuple):
        message = {"content": None, "tool_calls": [{"function": dict(zip(("name", "arguments"), message))}]}
    reply = {"choices": [{"message": message, "finish_reason": "stop"}]}
    assert tool_calls.failure(reply, tool_calls.CODING) == kind
    reply["choices"][0]["finish_reason"] = "length"
    assert tool_calls.failure(reply, tool_calls.CODING) == "cut"


def test_tool_calls_interval_widens_when_the_tries_of_a_prompt_fail_together():
    spread, together = [(1, 10)] * 10, [(10, 10)] + [(0, 10)] * 9
    assert tool_calls.interval(spread) == pytest.approx((0.1, 0.0552, 0.1744), abs=1e-3)        # Wilson, 10 of 100
    rate, low, high = tool_calls.interval(together)
    assert rate == 0.1 and low < 0.03 and high > 0.35
    assert tool_calls.flip_test([Fraction(1, 6)] * 5 + [Fraction(0)] * 15) == 2 / 32
    assert tool_calls.flip_test([Fraction(1, 6), Fraction(-1, 6)]) == 1.0


# ---------------------------------------------------------------- measurements

def test_fill_grid_measures_a_server(corpus, tmp_path, capsys):
    out = tmp_path / "grid.json"
    with StubServer(prompt_tok_s=1e6) as stub:
        assert fill_grid.main(["run", "A1", str(out), "--url", stub.url, "--corpus", corpus, "--contexts", "8000,90000",
                               "--live", "1,3", "--fills", "2000,20000"]) == 0
    rows = json.loads(out.read_text())["rows"]
    kinds = [(row["kind"], row["context"]) for row in rows]
    assert kinds.count(("append", 8000)) == 6 + 2 and kinds.count(("beside", 8000)) == 2 * (6 + 2)
    assert kinds.count(("skipped", 90000)) == 2             # the stub's pool holds 200,000 tokens
    assert all(row["valid"] for row in rows if row["kind"] == "beside")
    cells = fill_grid.cells(rows)
    # The stub says how fast it filled: 1e6 tokens a second by its wall clock, twice that by its GPU time.
    assert cells["append", 8000, 0, 20000]["fill_tok_s"] == pytest.approx(1e6)
    assert cells["append", 8000, 0, 20000]["gpu_tok_s"] == pytest.approx(2e6)
    assert cells["decode", 8000, 3, 0]["decode_tok_s"] > 0 and cells["decode", 8000, 3, 0]["gap_p50_ms"] > 0
    first = next(row["fill"] for row in rows if row["kind"] == "append" and row["size"] == 20000)
    assert first["cached"] == pytest.approx(8000, rel=0.1) and first["new"] == pytest.approx(20000, rel=0.1)


def test_fill_grid_cancels_a_long_append(corpus, tmp_path):
    out = tmp_path / "grid.json"
    with StubServer(prompt_tok_s=2e5) as stub:              # 20,000 tokens: 100 ms in four chunks
        assert fill_grid.main(["run", "A1", str(out), "--url", stub.url, "--corpus", corpus, "--contexts", "2000",
                               "--live", "1", "--fills", "20000", "--fill-seconds", "0.07"]) == 0
    fills = [row["fill"] for row in json.loads(out.read_text())["rows"] if row["kind"] == "beside"]
    assert len(fills) == 2 and all(fill["cancelled_after_s"] >= 0.07 and fill["new"] > 0 for fill in fills)


def grid_file(path, label, *, decode, fill, gaps, sha):
    row = {"context": 8000}
    path.write_text(json.dumps({"label": label, "rows": [
        {**row, "kind": "cold", "fill": {"tok_s": fill, "gpu_tok_s": 2 * fill, "ttft_s": 8000 / fill}},
        {**row, "kind": "greedy", "sha": sha},
        {**row, "kind": "skipped", "live": 9, "reason": "too large"},
        *({**row, "kind": "beside", "live": 2, "size": 2000, "repeat": k, "valid": valid, "fill": {"tok_s": fill},
           "window": {"seconds": 2.0, "decode_tokens": tokens, "gaps_ms": gaps}}
          for k, (valid, tokens) in enumerate(((True, 2 * decode - 20), (True, 2 * decode + 20), (False, 1))))]}))
    return str(path)


def test_fill_grid_compare_shows_known_ratios(tmp_path, capsys):
    gaps = list(range(1, 101))
    runs = [grid_file(tmp_path / "a1", "A1", decode=100, fill=1000, gaps=gaps, sha="same"),
            grid_file(tmp_path / "b1", "B1", decode=90, fill=2100, gaps=gaps, sha="other"),
            grid_file(tmp_path / "a2", "A2", decode=100, fill=1100, gaps=gaps, sha="same")]
    assert fill_grid.main(["compare", *runs]) == 0
    printed = capsys.readouterr().out
    assert "A1=same B1=other A2=same" in printed
    assert "decode_tok_s 100.00->90.00 x0.900 [1.000, 1.000]" in printed        # the invalid repeat is left out
    assert "gap_p50_ms 51.00->51.00 x1.000" in printed and "gap_p99_ms 100.00->100.00" in printed
    assert "fill_tok_s 1050.00->2100.00 x2.000 [1.100, 1.000]" in printed
    more = json.loads(Path(runs[1]).read_text())
    more["rows"].append({**more["rows"][0], "context": 64000})
    Path(runs[1]).write_text(json.dumps(more))
    assert fill_grid.main(["compare", *runs]) == 0
    assert "cold context   64000 live  0 fill       0: not valid in every run" in capsys.readouterr().out
    assert fill_grid.main(["compare", runs[0], runs[2]]) == 2 and fill_grid.main(["compare", runs[1]]) == 2


def test_sessions_run_and_compare(corpus, tmp_path, capsys):
    out = tmp_path / "sessions.json"
    with StubServer() as stub:
        assert sessions.main(["run", "A1", str(out), "--url", stub.url, "--corpus", corpus, "--contexts", "8000",
                              "--sessions", "2", "--turns", "2", "--reply", "30"]) == 0
    result = json.loads(out.read_text())
    turns = result["rows"][0]["turns"]
    assert sorted((turn["session"], turn["turn"], turn["size"]) for turn in turns) == [
        (0, 0, 600), (0, 1, 3000), (1, 0, 1200), (1, 1, 9000)]
    assert all(turn["tokens"] == 30 and len(turn["gaps"]) == 9 for turn in turns)
    assert min(turn["cached"] for turn in turns) > 7000     # every turn continues the cached conversation
    slow = json.loads(out.read_text())
    slow["label"] = "C1"
    slow["rows"][0]["wall"] *= 2
    (tmp_path / "slow.json").write_text(json.dumps(slow))
    capsys.readouterr()
    assert sessions.main(["compare", str(out), str(tmp_path / "slow.json")]) == 0
    printed = capsys.readouterr().out
    assert "C against A" in printed and "x2.000" in printed and printed.count("x1.000") == 6
    assert sessions.main(["compare", str(out), str(out)]) == 2
    with StubServer("stream_error") as stub:
        assert sessions.main(["run", "A1", str(out), "--url", stub.url, "--corpus", corpus]) == 2


def test_prompt_turns_run_every_part(corpus, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(prompt_turns, "CHAT_TOKENS", 5000)
    monkeypatch.setattr(prompt_turns, "REPLY_TOKENS", 90)
    monkeypatch.setattr(prompt_turns, "UNDER_WAY", 3)
    out = tmp_path / "turns.json"
    with StubServer(prompt_tok_s=1e6) as stub:
        assert prompt_turns.main(["run", "A", str(out), "--url", stub.url, "--corpus", corpus, "--parts",
                                  ",".join(prompt_turns.PARTS)]) == 0
    found = prompt_turns.items(json.loads(out.read_text()))
    assert {name.split()[0] for name in found} == {*prompt_turns.PARTS, "memory"}
    assert found["alone 90000 tok_s"] == pytest.approx([1e6, 1e6])
    assert len(found["append background"]) == len(prompt_turns.APPEND_AFTER_S)
    assert len(found["reply_beside turn other_ttft_s"]) == 2 and found["short foreground shorts"][0] >= 2
    background = [body for _, body in stub.requests if body and body.get("priority") == "background"]
    assert len(background) == 4 + 2 + 2 + 1
    capsys.readouterr()
    assert prompt_turns.main(["compare", str(out), str(out)]) == 0
    assert "x1.000" in capsys.readouterr().out
    monkeypatch.setattr(prompt_turns, "UNDER_WAY", 1000)            # a reply that ends too early must not hang the run
    with StubServer() as stub:
        assert prompt_turns.main(["run", "A", str(out), "--url", stub.url, "--corpus", corpus, "--parts",
                                  "reply_beside"]) == 2


def test_prompt_turns_compare_pairs_the_items(tmp_path, capsys):
    a = {"label": "A", "alone": {"300": {"ttft_s": [1.0, 3.0]}}, "wave": [{"mean_s": 4.0}], "cached": {"alone": [1.0]}}
    b = {"label": "B", "alone": {"300": {"ttft_s": [1.0, 1.0]}}, "wave": [{"mean_s": 6.0}]}
    files = [tmp_path / "a", tmp_path / "b"]
    for path, result in zip(files, (a, b)):
        path.write_text(json.dumps(result))
    assert prompt_turns.main(["compare", *map(str, files)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split() == ["alone", "300", "ttft_s", "2", "[1..3]", "1", "[1..1]", "x0.500"]
    assert lines[2].split() == ["wave", "mean_s", "4", "6", "x1.500"]
    assert lines[3] == "only in one file: cached alone"


def test_decode_sweep_counts_the_window(corpus, tmp_path, monkeypatch, capsys):
    out = tmp_path / "sweep.json"
    monkeypatch.setattr(decode_sweep, "time", SimpleNamespace(perf_counter=time.perf_counter, sleep=time.sleep))
    options = ["--corpus", corpus, "--prompt-tokens", "500", "--window", "0.3", "--settle", "0.01"]
    with StubServer(round_tokens=4) as stub:
        assert decode_sweep.main(["run", "A", str(out), "--url", stub.url, *options, "--groups", "1:2,3:1"]) == 0
    results = json.loads(out.read_text())
    assert [(row["c"], row["mode"], row["group"]) for row in results] == [
        (1, "greedy", 0), (1, "greedy", 1), (1, "sampled", 0), (1, "sampled", 1), (3, "greedy", 0), (3, "sampled", 0)]
    for row in results:
        assert row["valid"] and row["tokens"] == 4 * row["c"] * row["verify_rounds_by_active"][str(row["c"])]
    chats = [body for path, body in stub.requests if path == "/v1/chat/completions" and body["max_tokens"] > 1]
    assert [body.get("temperature") for body in chats] == [0, 0, None, None, 0, 0, 0, None, None, None]
    with StubServer("ends_streams", round_s=0.001) as stub:             # 200 rounds: gone before the window ends
        assert decode_sweep.main(["run", "A", str(out), "--url", stub.url, *options, "--groups", "1:1"]) in (1, 2)
    with StubServer("stream_error") as stub:
        assert decode_sweep.main(["run", "A", str(out), "--url", stub.url, *options, "--groups", "1:1"]) == 2


def test_decode_sweep_window_is_invalid_when_the_load_changed():
    def stats(tokens, rounds, decode=2, prefill=0):
        return {"load": {"lanes": {"decode": decode, "prefill": prefill}},
                "totals": {"generated_tokens_live": tokens, "rounds": rounds},
                "dspark": {"verify_rounds_by_active": {"1": 5, "2": rounds}, "bypass_rounds": 1}}

    found = decode_sweep.window(stats(100, 10), stats(400, 60), 2.0, 2, True)
    assert found["valid"] and found["tok_s"] == 150 and found["verify_rounds_by_active"] == {"2": 50}
    for before, after, running in ((stats(100, 10, decode=1), stats(400, 60), True),
                                   (stats(100, 10, prefill=1), stats(400, 60), True),
                                   (stats(100, 10), stats(400, 60, prefill=1), True),
                                   (stats(100, 10), stats(400, 60), False)):
        assert not decode_sweep.window(before, after, 2.0, 2, running)["valid"]


def test_decode_sweep_compare_separates_drafting_from_round_time(tmp_path, capsys):
    def file(name, factor, ms, spread=0.0, valid=True):
        rows = [{"c": 2, "mode": mode, "group": group, "valid": valid or group, "window_s": 10.0,
                 "tokens": 2 * factor * (10000 / ms) * math.exp(spread * (-1) ** group),
                 "bypass_rounds": 0, "rounds": 0,
                 "verify_rounds_by_active": {"2": 10000 / ms},
                 "tok_s": 2 * factor * 1000 / ms * math.exp(spread * (-1) ** group)}
                for mode in decode_sweep.MODES for group in range(2)]
        (tmp_path / name).write_text(json.dumps(rows))
        return str(tmp_path / name)

    a = file("a", 2.0, 20.0)
    assert decode_sweep.main(["compare", a, file("b", 2.0, 16.0), file("c", 1.5, 20.0, 0.01),
                              file("d", 2.0, 20.0, valid=False)]) == 0
    printed = capsys.readouterr().out
    assert "4 groups: tok/s 200.0 -> 250.0 x1.250 +-0.000 | tokens a round 2.00 -> 2.00 x1.000 | " \
           "ms a round 20.00 -> 16.00 x0.800" in printed
    assert "x0.750 +-0.006 | tokens a round 2.00 -> 1.50 x0.750 | ms a round 20.00 -> 20.00 x1.000" in printed
    assert "the window of (2, 'greedy', 0) is not valid and is left out" in printed
    assert "1 groups in common: too few" in printed


# ---------------------------------------------------------------- the judge of the experiment in one server

def ab_log(path, names, effect, *, widths=(2, 4), frames=16000, block=8, noise=0.02):
    """A log in which each factor changes the time of a frame by ``effect[factor]``; one frame in a hundred has a prompt
    beside it and takes three times as long, and the time drifts with the text."""
    np = pytest.importorskip("numpy")
    rng, lines, sequence = np.random.default_rng(3), [], 0
    for width in widths:
        for _ in range(frames):
            variant = sequence // block % len(names)
            rows = int(rng.choice([4, 6])) * width
            ms = (5 + rows / 4) * (1 + 0.05 * math.sin(sequence / 900)) * math.exp(rng.normal(0, noise))
            ms *= math.exp(sum(effect.get(factor, 0) for factor in names[variant].split("+")))
            ms *= 3 if rng.random() < 0.01 else 1
            tokens = int(width * (3 if names[variant] == "rows:8" else 2))
            lines.append(f"{sequence},{variant},{width},{rows},{int(rng.random() > 0.02)},{ms:.4f},{tokens}")
            sequence += 1
        sequence += 100                                     # a pause between two loads
    path.write_text("\n".join(lines) + "\n12,3")            # the server is still writing the last line
    return str(path)


def test_ab_judge_recovers_planted_effects(tmp_path, capsys):
    pytest.importorskip("numpy")
    from tools.ds41_checks import ab_judge

    names = ["base", "fast", "none", "fast+none"]
    log = ab_log(tmp_path / "ab.csv", names, {"fast": -0.004})
    found = ab_judge.judge(ab_judge.Frames(log), names, 8)
    assert [len(found[factor]) for factor in ("fast", "none")] == [2, 2]
    for effect, error in found["fast"]:
        assert abs(effect + 0.004) < 3 * error and effect < -5 * error and error < 0.0006
    for effect, error in found["none"]:                     # the control
        assert abs(effect) < 3 * error
    capsys.readouterr()
    assert ab_judge.main([log, "~".join(names)]) == 0
    assert "all widths alike: fast -0.4" in capsys.readouterr().out
    assert ab_judge.main([log, "base~fast"]) == 2           # the log has more variants than that
    assert ab_judge.main([str(tmp_path / "absent.csv"), "base"]) == 2


def test_ab_judge_prints_the_token_rates_of_row_tables(tmp_path, capsys):
    pytest.importorskip("numpy")
    from tools.ds41_checks import ab_judge

    log = ab_log(tmp_path / "ab.csv", ["base", "rows:8"], {}, widths=(2,), frames=4000)
    assert ab_judge.main([log, "base~rows:8"]) == 0
    printed = capsys.readouterr().out
    assert "4.000 tokens a frame" in printed and "6.000 tokens a frame" in printed


# ---------------------------------------------------------------- the experiment's patch

def test_the_patch_applies_to_its_commit_and_compiles(tmp_path):
    """Only against the commit that the patch names, so that later engine changes do not touch this test."""
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    paths = [line[6:] for line in PATCH.read_text(encoding="utf-8").splitlines() if line.startswith("+++ b/")]
    assert len(paths) == 4
    if subprocess.run([git, "-C", str(ROOT), "cat-file", "-e", PATCH_BASE], check=False, capture_output=True).returncode:
        pytest.skip(f"commit {PATCH_BASE} is not in this checkout")
    (tmp_path / "tree").mkdir()
    for path in paths:
        shown = subprocess.run([git, "-C", str(ROOT), "show", f"{PATCH_BASE}:{path}"], check=False, capture_output=True)
        if shown.returncode and path.endswith("/ab.py"):
            continue                                        # the patch adds this one
        assert shown.returncode == 0, shown.stderr
        (tmp_path / "tree" / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "tree" / path).write_bytes(shown.stdout)
    # Outside a repository ``git apply`` works on plain files.
    applied = subprocess.run([git, "apply", "--verbose", str(PATCH)], check=False, cwd=tmp_path / "tree",
                             env={"GIT_CEILING_DIRECTORIES": str(tmp_path), "PATH": "/usr/bin:/bin"},
                             capture_output=True, text=True)
    assert applied.returncode == 0 and "Skipped" not in applied.stderr, applied.stderr
    for path in paths:
        source = (tmp_path / "tree" / path).read_text(encoding="utf-8")
        compile(source, path, "exec")
        assert "ab." in source or path.endswith("/ab.py")


# ---------------------------------------------------------------- the shared client

def test_a_server_that_cannot_be_used_is_not_a_failed_check(capsys):
    with StubServer() as stub:
        url = stub.url
    assert smoke.main(["--url", url]) == 2                  # nobody listens any more
    assert smoke.main(["--url", "127.0.0.1:8000"]) == 2 and smoke.main(["--url", "http://127.0.0.1:none"]) == 2
    assert capsys.readouterr().err.count("cannot check: ") == 3


def test_the_first_api_key_of_the_environment_is_sent(monkeypatch):
    with StubServer("wants_a_key") as stub:
        assert smoke.main(["--url", stub.url]) == 2
        monkeypatch.setenv("PROVIDERONE_API_KEY", " , first,second")
        assert smoke.main(["--url", stub.url]) == 0
        assert prompt_features.main(["--url", stub.url]) == 0       # one of its requests is streamed
        monkeypatch.setenv("PROVIDERONE_API_KEY", "second,first")
        assert smoke.main(["--url", stub.url]) == 2


def test_commands_need_their_arguments():
    for command, arguments in ((draft_yield, ["run", "out"]), (fill_grid, ["run", "A"]), (sessions, []),
                               (prompt_turns, ["run", "A", "out", "--corpus", "c", "--parts", "none"]),
                               (decode_sweep, ["run", "A", "out", "--corpus", "c", "--groups", "4x6"]),
                               (mixed_widths, ["--widths", "0"])):
        with pytest.raises(SystemExit) as stopped:
            command.main(arguments)
        assert stopped.value.code == 2


def test_prompts_are_cut_by_name_and_length(corpus):
    with StubServer() as stub:
        work = client.Workload(client.Server(stub.url), corpus)
        again = client.Workload(client.Server(stub.url, "named"), corpus)
        assert work.excerpt("one", 3000) == again.excerpt("one", 3000) != work.excerpt("two", 3000)
        reply = work.whole([work.user("one", 30000)], "one")
        assert reply.usage["prompt_tokens"] == pytest.approx(30000, rel=0.02)
        with pytest.raises(client.CannotCheck, match="the corpus has"):
            work.excerpt("one", 10 ** 6)
    assert stub.requests[-1][1]["model"] == "named" or MODEL in {body["model"] for _, body in stub.requests if body}


def test_every_fault_of_the_stub_is_used():
    text = Path(__file__).read_text(encoding="utf-8")
    assert not [fault for fault in FAULTS if f'"{fault}"' not in text]
