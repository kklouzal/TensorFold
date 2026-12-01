"""CPU parity orchestration and result publication checks."""

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import sys

import pytest

import local_pipeline_dispatch_parity as parity
from tensorfold.families.deepseek_v4.cuda.pipeline_decode import DecodeChoice
from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineInput, PipelineSlot


def test_dispatch_drive_feeds_only_each_committed_choice_then_releases_all_slots(monkeypatch):
    monkeypatch.setattr(parity.actor, "PROMPT_ROWS", 4)
    lanes = (parity.batch.Lane("greedy", (1, 2, 3, 4), None),
             parity.batch.Lane("sampled", (7, 8, 9, 10), 37))
    calls, round_by_slot = [], defaultdict(int)

    class Controller:
        def attach(self, slot, capacity):
            calls.append(("attach", slot, capacity))
            return PipelineSlot(slot, 1)

        def step(self, inputs):
            for item in inputs:
                slot = item.handle.slot
                count = round_by_slot[slot]
                assert item.ids == (lanes[slot].ids if count == 0 else (10 * slot + count,))
                assert (item.sampling.seed if item.sampling else None) == lanes[slot].seed
                if item.sampling:
                    assert item.sampling.top_p == 0.9
                round_by_slot[slot] += 1
            calls.append(("step", tuple(row.handle.slot for row in inputs)))
            return tuple(DecodeChoice(10 * item.handle.slot + round_by_slot[item.handle.slot], 1.5) for item in inputs)

        def detach(self, handle):
            calls.append(("detach", handle.slot))

        def stop(self):
            calls.append(("stop",))

    final, scores = parity.drive(Controller(), lanes, 5, 0.9)
    assert [choice.token for choice in final] == [5, 15]
    assert scores == [(1.5, 1.5)] * 5
    assert calls == [("attach", 0, 9), ("attach", 1, 9), ("step", (0,)), ("step", (1,)),
                     *([("step", (0, 1))] * 4), ("detach", 0), ("detach", 1), ("stop",)]


def test_trace_is_reconstructed_from_rank_local_rows_and_agreed_wire(monkeypatch):
    monkeypatch.setattr(parity.actor, "PROMPT_ROWS", 4)
    lanes = (parity.batch.Lane("left", (1, 2, 3, 4), None), parity.batch.Lane("right", (5, 6, 7, 8), 7))
    handles = (PipelineSlot(0, 1), PipelineSlot(1, 1))
    trace, expected = parity.DispatchTrace(2), sha256()
    for slot, frame in enumerate(parity.batch.prompt_frames(lanes)):
        trace.record(slot, bytes([slot]), (PipelineInput(handles[slot], frame.ids),), (4,))
        parity.batch.add_trace(expected, slot, parity.actor.logical_frame(frame))
    frame = parity.batch.decode_frame((27, 28), 4)
    inputs = tuple(PipelineInput(handle, (token,)) for handle, token in zip(handles, frame.ids, strict=True))
    trace.record(2, b"wire", inputs, (5, 5))
    parity.batch.add_trace(expected, 2, parity.actor.logical_frame(frame))
    assert trace.frontiers == [5, 5] and trace.fed == [(27, 28)]
    assert trace.frames.digest() == expected.digest() != trace.wires.digest()
    with pytest.raises(ValueError, match="logical decode lanes"):
        trace.record(3, b"different", inputs[::-1], (6, 6))


@pytest.mark.parametrize("change", [None, "score", "wire", "grant", "frontier"])
def test_parity_certifies_exact_scores_and_requires_independent_complete_rank_evidence(monkeypatch, change):
    ranks = [{"native": {"extension": {"path": "native.so", "sha256": "a" * 64}},
              "slot_grants": [[0]], "state": {"context": parity.actor.FULL_CONTEXT}, "model": {},
              "source_sha256": "b", "checkpoint_files": ["model"], "dispatch_wire_sha256": "c" * 64,
              "dispatch_slots_retired": True, "dispatch_completed_commands": 8, "dispatch_scored_steps": 5}
             for _ in range(8)]
    direct, dispatch = deepcopy(ranks), deepcopy(ranks)
    reference = {"checkpoint": "model", "trace_sha256": "trace", "context_trace_sha256": "context",
                 "committed_input_frontiers": [8196],
                 "outputs": [{"key": "left", "generated_ids": [1, 2, 3, 4, 5], "scores": [0.0] * 5}]}
    actual = deepcopy(reference)
    if change == "score":
        actual["outputs"][0]["scores"][-1] = -0.0
    elif change == "wire":
        dispatch[-1]["dispatch_wire_sha256"] = "d" * 64
    elif change == "grant":
        dispatch[-1]["slot_grants"] = [[1]]
    elif change == "frontier":
        actual["committed_input_frontiers"][0] -= 1

    def compare_arm(records, lanes, output_tokens, degree, *, context, model_binding):
        assert len(lanes) == 1
        assert (output_tokens, degree, context, model_binding) == (5, 2, parity.actor.FULL_CONTEXT, {"bound": True})
        return reference if records is direct else actual

    monkeypatch.setattr(parity.batch, "compare", compare_arm)
    args = (direct, dispatch, [object()], 5, 2, parity.actor.FULL_CONTEXT, {"bound": True})
    if change is None:
        verdict = parity.compare(*args)
        assert verdict["output_tokens_and_scores_exact"] is True
        assert verdict["dispatch_wire_sha256"] == "c" * 64
    else:
        with pytest.raises(ValueError, match="parity failed|command sequence|physical grants|causal evidence"):
            parity.compare(*args)


@pytest.mark.parametrize("high", [False, True])
def test_parity_describe_is_opt_in_and_defaults_to_512(monkeypatch, capsys, high):
    def binding(model, context, tokenizer):
        assert context == parity.actor.FULL_CONTEXT and tokenizer == "pinned"
        return {"bound": True}

    monkeypatch.setattr(parity.batch, "frozen_cell",
                        lambda args: ((parity.batch.Lane("frozen", (31,) * 8192, 7),), {"tokenizer_sha256": "pinned"}))
    monkeypatch.setattr(parity.batch, "model_context_receipt", binding)
    monkeypatch.setattr(parity.actor, "hardware", lambda: pytest.fail("describe cannot inspect GPUs"))
    argv = ["local_pipeline_dispatch_parity.py", "--plan", "plan", "--plan-sha256", "digest",
            "--corpus", "corpus", "--tokenizer", "tokenizer", "--model", "model",
            "--mode", "sampled", "--concurrency", "1", "--etp", "1", "--context", "1048576", "--describe"]
    if high:
        argv.extend(("--high-page-parity", "--ordered-unfiltered-sampling"))
    monkeypatch.setattr(sys, "argv", argv)
    parity.main()
    result = json.loads(capsys.readouterr().out)
    assert result["output_tokens"] == 512 and result["workers_per_arm"] == 8
    assert result["arms"] == (["low", "high"] if high else ["direct", "dispatch"])
    assert result["target_etp"] == 1 and result["bound"]
    assert result["lanes"][0]["rows"] == 8192 and result["lanes"][0]["seed"] == 7
    if high:
        assert (result["slots"], result["pages_per_rank"], result["reserved_windows"], result["high_first_page"]) == (
            16, 262144, 13, 212992)
        assert result["ordered_unfiltered_sampling"] is True


@pytest.mark.parametrize("bad", [(), ("--top-p", "0.9"), ("--mode", "greedy"), ("--ordered-unfiltered-sampling",),
                                ("--high-page-parity", "--context", "1048576")])
@pytest.mark.parametrize("mode, option, wire", [("unsorted", "--sampler-parity", "04"),
                                               ("uint64", "--ordered-uint64-parity", "0a")])
def test_sampler_parity_describe_only_admits_the_ordinary_sampled_fixture(monkeypatch, capsys, bad, mode, option, wire):
    monkeypatch.setattr(parity.batch, "frozen_cell",
                        lambda args: ((parity.batch.Lane("frozen", (31,) * 8192, 7),), {"tokenizer_sha256": "pinned"}))
    monkeypatch.setattr(parity.actor, "hardware", lambda: pytest.fail("describe cannot inspect GPUs"))
    argv = ["local_pipeline_dispatch_parity.py", "--plan", "plan", "--plan-sha256", "digest",
            "--corpus", "corpus", "--tokenizer", "tokenizer", "--mode", "sampled", "--concurrency", "1",
            option, "--describe", *bad]
    monkeypatch.setattr(sys, "argv", argv)
    if bad:
        with pytest.raises(SystemExit, match="2"):
            parity.main()
        assert "sampler parity requires" in capsys.readouterr().err
    else:
        parity.main()
        result = json.loads(capsys.readouterr().out)
        assert result["arms"] == ["ordered", mode] and result["sampler_parity"] is True
        assert result["sampler_selector_wires"] == {"ordered": "02", mode: wire}
        assert result["sampled_top_p"] == 1.0 and result["target_context"] == parity.actor.CONTEXT


@pytest.mark.parametrize("change", [None, "score", "wire", "retirement", "pid", "selector", "guard", "source"])
@pytest.mark.parametrize("mode", ["unsorted", "uint64"])
def test_sampler_parity_requires_fresh_arms_exact_scores_and_the_actual_rank_guards(monkeypatch, change, mode):
    source = {f"tensorfold.families.deepseek_v4.cuda.pipeline_{kind}": "a" * 64
              for kind in ("decode", "dispatch")}

    def reports(mode):
        return [{"rank": rank, "pid": (100 if mode == "ordered" else 200) + rank,
                 "native": {"extension": {"path": "native.so", "sha256": "b" * 64}},
                 "slot_grants": [[0]], "state": {}, "model": {}, "source_sha256": "source",
                 "checkpoint_files": ["model"], "dispatch_wire_sha256": "c" * 64,
                 "dispatch_slots_retired": True, "dispatch_completed_commands": 8, "dispatch_scored_steps": 5,
                 "sampler_selector": {"mode": mode, "wire": parity._SAMPLER_WIRES[mode],
                                      "runtime_bound": mode != "ordered" and rank == 4},
                 "sampler_source_sha256": dict(source)} for rank in range(8)]

    ordered, candidate = reports("ordered"), reports(mode)
    reference = {"checkpoint": "model", "trace_sha256": "trace", "context_trace_sha256": "context",
                 "committed_input_frontiers": [8196],
                 "outputs": [{"key": "lane", "generated_ids": [1, 2, 3, 4, 5], "scores": [0.0] * 5}]}
    actual = deepcopy(reference)
    if change == "score":
        actual["outputs"][0]["scores"][2] = -0.0
    elif change == "wire":
        for row in ordered:
            row["dispatch_wire_sha256"] = "d" * 64
    elif change == "retirement":
        ordered[0]["dispatch_slots_retired"] = False
    elif change == "pid":
        candidate[-1]["pid"] = ordered[0]["pid"]
    elif change == "selector":
        candidate[-1]["sampler_selector"]["wire"] = "02"
    elif change == "guard":
        candidate[4]["sampler_selector"]["runtime_bound"] = False
    elif change == "source":
        candidate[4]["sampler_source_sha256"]["tensorfold.families.deepseek_v4.cuda.pipeline_decode"] = "d" * 64

    monkeypatch.setattr(parity.batch, "compare", lambda records, *_args, **_kwargs:
                        reference if records is ordered else actual)
    args = (ordered, candidate, [object()], 5, 4, parity.actor.CONTEXT, {"bound": True})
    if change:
        with pytest.raises(ValueError, match="parity failed|STEP wire|selector or runtime guard"):
            parity.compare_samplers(*args, mode=mode)
    else:
        verdict = parity.compare_samplers(*args, mode=mode)
        assert verdict["output_tokens_and_scores_exact"] is True
        assert verdict["ordered_trace_sha256"] == "trace" and verdict["dispatch_wire_sha256"] == "c" * 64
        assert verdict["sampler_selectors"][mode][4]["runtime_bound"] is True


@pytest.mark.parametrize("change", [None, "page", "packed", "score", "wire"])
def test_high_page_parity_binds_actual_grant_wire_and_packed_bytes(monkeypatch, change):
    def reports(first, reserve, mapping):
        return [{"native": {"extension": {"path": "native.so", "sha256": "a" * 64, "segments": [mapping]}},
                 "slot_grants": [list(range(first, first + 129))], "active_first_page": first,
                 "reserved_window_grants": {str(i): [reserve + (i - 1) * 16384, 16384] for i in range(1, 14)},
                 "packed_sha256": {"prefill": "a" * 64, "decode": "b" * 64},
                 "state": {"physical_slots": 17}, "model": {}, "source_sha256": "source",
                 "checkpoint_files": ["model"], "dispatch_wire_sha256": "c" * 64,
                 "dispatch_slots_retired": True, "dispatch_completed_commands": 34, "dispatch_scored_steps": 5,
                 "page_bytes": 32640 if rank < 4 else 21760}
                for rank in range(8)]

    low, high = reports(0, 129, "address-one"), reports(212992, 0, "address-two")
    left = {"checkpoint": "model", "trace_sha256": "trace", "context_trace_sha256": "context",
            "committed_input_frontiers": [8196],
            "outputs": [{"key": "lane", "generated_ids": [1, 2, 3, 4, 5], "scores": [0.0] * 5}]}
    right = deepcopy(left)
    if change == "page":
        high[-1]["active_first_page"] -= 1
    elif change == "packed":
        high[-1]["packed_sha256"]["decode"] = "d" * 64
    elif change == "score":
        right["outputs"][0]["scores"][0] = -0.0
    elif change == "wire":
        for arm in (low, high):
            arm[-1]["dispatch_wire_sha256"] = "d" * 64

    def receipt(records, *_args, **kwargs):
        assert kwargs["pool_shape"] == (16, 262144)
        return left if records is low else right

    monkeypatch.setattr(parity.batch, "compare", receipt)
    args = (low, high, [object()], 5, 4, parity.actor.FULL_CONTEXT, {"bound": True})
    if change is None:
        verdict = parity.compare_pages(*args)
        assert verdict["packed_data_exact"] is True and verdict["output_tokens_and_scores_exact"] is True
    else:
        with pytest.raises(ValueError, match="grants|packed data|parity failed|scored wire"):
            parity.compare_pages(*args)
