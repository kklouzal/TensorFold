"""CPU parity orchestration and result publication checks."""

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import pytest

import local_pipeline_dispatch_parity as parity
from tensorfold.families.deepseek_v4.cuda.pipeline_decode import DecodeChoice, DecodeRow
from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineDispatch, PipelineInput, PipelineSlot


@pytest.mark.parametrize("split_at", [None, 3])
def test_dispatch_drive_feeds_only_each_committed_choice_then_releases_all_slots(monkeypatch, split_at):
    monkeypatch.setattr(parity.actor, "PROMPT_ROWS", 4)
    lanes = (parity.batch.Lane("greedy", (1, 2, 3, 4), None),
             parity.batch.Lane("sampled", (7, 8, 9, 10), 37))
    calls, round_by_slot = [], defaultdict(int)

    class Controller:
        def attach(self, slot, capacity):
            calls.append(("attach", slot, capacity))
            return PipelineSlot(slot, 1)

        def append_prompt(self, handle, ids):
            assert ids == lanes[handle.slot].ids[:split_at]
            calls.append(("append", handle.slot))

        def step(self, inputs):
            for item in inputs:
                slot = item.handle.slot
                count = round_by_slot[slot]
                assert item.ids == (lanes[slot].ids[split_at:] if count == 0 else (10 * slot + count,))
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

    final, scores = parity.drive(Controller(), lanes, 5, 0.9, split_at=split_at)
    assert [choice.token for choice in final] == [5, 15]
    assert scores == [(1.5, 1.5)] * 5
    prompt_ops = [("step", (0,)), ("step", (1,))] if split_at is None else [
        ("append", 0), ("step", (0,)), ("append", 1), ("step", (1,))]
    assert calls == [("attach", 0, 9), ("attach", 1, 9), *prompt_ops,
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


def test_one_token_terminal_prompt_is_scored_at_8192_and_keeps_prompt_layout():
    handle = PipelineSlot(0, 1)
    pages = list(range(136))
    target = SimpleNamespace(device="cpu", slots=2, pool=SimpleNamespace(owned={0: pages}))
    controller = SimpleNamespace(_target=target, _live={handle: SimpleNamespace(prefill_done=False)})
    trace = parity.DispatchTrace(1)
    prefix = PipelineInput(handle, (7,) * 8191)
    terminal = PipelineInput(handle, (9,))
    for sequence, (item, end, rows) in enumerate(((prefix, 8191, ()), (terminal, 8192, (DecodeRow(0, 8192),)))):
        step = PipelineDispatch._materialize(controller, (item,), (end,))
        parity.check_prompt_layout(step, item, end, pages, 1)
        trace.record(sequence, bytes([sequence]), (item,), (end,), rows)
    assert trace.frontiers == [8192] and trace.unscored == 1 and trace.fed == []
    step.positions[0] = 0
    with pytest.raises(ValueError, match="stage-local positions"):
        parity.check_prompt_layout(step, terminal, 8192, pages, 1)
    bad = parity.DispatchTrace(1)
    bad.record(0, b"prefix", (prefix,), (8191,), ())
    with pytest.raises(ValueError, match="keyed positions"):
        bad.record(1, b"terminal", (terminal,), (8192,), (DecodeRow(0, 8191),))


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


def test_split_verdict_distinguishes_retirement_from_output_differences(monkeypatch):
    lanes = (parity.batch.Lane("lane", (7,) * 8191 + (8,), 9),)
    ranks = [{"native": {}, "slot_grants": [[0]], "state": {}, "model": {}, "source_sha256": "same",
              "checkpoint_files": ["model"], "dispatch_wire_sha256": "c" * 64, "dispatch_slots_retired": True,
              "dispatch_completed_commands": 516, "dispatch_scored_steps": 512,
              "dispatch_unscored_steps": 1, "dispatch_prompt_layout_checks": 2} for _ in range(8)]
    direct, dispatch = deepcopy(ranks), deepcopy(ranks)
    reference = {"all_ranks_retired": True, "checkpoint": "model", "trace_sha256": "whole", "context_trace_sha256": "whole",
                 "committed_input_frontiers": [8703],
                 "outputs": [{"key": "lane", "generated_ids": [1] * 512, "scores": [0.0] * 512}]}
    actual = deepcopy(reference)
    actual.update(trace_sha256="split", context_trace_sha256="split")
    actual["outputs"][0]["generated_ids"][17] = 4
    actual["outputs"][0]["scores"][0] = -0.0

    def compare_arm(records, received, output_tokens, degree, *, context, model_binding, expected_prompt_frames=None):
        assert received == lanes and output_tokens == 512 and degree == 4
        assert context == parity.actor.FULL_CONTEXT and model_binding is None
        if records is direct:
            assert expected_prompt_frames is None
            return reference
        prefix, terminal = expected_prompt_frames
        assert prefix.entries == ((0, 0, 8191),) and not prefix.probes and prefix.ids == lanes[0].ids[:-1]
        assert terminal.entries == ((0, 8191, 1),) and terminal.probes == ((0, None),) and terminal.ids == (8,)
        return actual

    monkeypatch.setattr(parity.batch, "compare", compare_arm)
    args = (direct, dispatch, lanes, 512, 4, parity.actor.FULL_CONTEXT, None)
    report = parity.compare(*args, split_at=8191)
    assert report["all_ranks_retired"] and not report["output_tokens_and_scores_exact"]
    assert report["direct"]["outputs"] == reference["outputs"] and report["outputs"] == actual["outputs"]
    assert report["differences"] == [{"key": "lane", "first_output_id_difference": 17,
                                       "first_selected_logit_bit_difference": 0}]
    dispatch[-1]["dispatch_prompt_layout_checks"] = 1
    with pytest.raises(ValueError, match="fully retired command sequence"):
        parity.compare(*args, split_at=8191)


@pytest.mark.parametrize("split", [None, 8191])
def test_parity_describe_is_opt_in_and_defaults_to_512(monkeypatch, capsys, split):
    def binding(model, context, tokenizer):
        assert context == parity.actor.FULL_CONTEXT and tokenizer == "pinned"
        return {"bound": True}

    monkeypatch.setattr(parity.batch, "frozen_cell",
                        lambda args: ((parity.batch.Lane("frozen", (31,) * 8192, 7),), {"tokenizer_sha256": "pinned"}))
    monkeypatch.setattr(parity.batch, "model_context_receipt", binding)
    monkeypatch.setattr(parity.actor, "hardware", lambda: pytest.fail("describe cannot inspect GPUs"))
    split_args = ["--prompt-split-at", str(split)] if split is not None else []
    monkeypatch.setattr(sys, "argv", ["local_pipeline_dispatch_parity.py", "--plan", "plan", "--plan-sha256", "digest",
                                      "--corpus", "corpus", "--tokenizer", "tokenizer", "--model", "model",
                                      "--mode", "sampled", "--concurrency", "1", "--etp", "1",
                                      "--context", "1048576", "--describe", *split_args])
    parity.main()
    result = json.loads(capsys.readouterr().out)
    assert result["output_tokens"] == 512 and result["workers_per_arm"] == 8
    assert result["arms"] == ["direct", "dispatch"] and result["target_etp"] == 1 and result["bound"]
    assert result["lanes"][0]["rows"] == 8192 and result["lanes"][0]["seed"] == 7
    assert result.get("dispatch_prompt_chunk_rows") == ([8191, 1] if split is not None else None)


@pytest.mark.parametrize("split, outputs", [(0, 512), (8192, 512), (8191, 16)])
def test_split_refuses_out_of_contract_before_rendering(monkeypatch, capsys, split, outputs):
    monkeypatch.setattr(parity.batch, "frozen_cell", lambda _: pytest.fail("invalid geometry reached rendering"))
    monkeypatch.setattr(sys, "argv", ["local_pipeline_dispatch_parity.py", "--plan", "plan", "--plan-sha256", "digest",
                                      "--corpus", "corpus", "--tokenizer", "tokenizer", "--mode", "greedy",
                                      "--concurrency", "1", "--describe", "--prompt-split-at", str(split),
                                      "--output-tokens", str(outputs)])
    with pytest.raises(SystemExit) as error:
        parity.main()
    assert error.value.code == 2 and "exactly 512 outputs" in capsys.readouterr().err
