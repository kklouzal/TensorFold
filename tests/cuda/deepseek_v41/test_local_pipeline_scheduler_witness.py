"""CPU checks for frozen FIFO witness callback, causal, and comparison evidence."""

from copy import deepcopy
import json
import sys

import pytest

import local_pipeline_scheduler_witness as witness
from tests.test_deepseek_v41_pipeline_dispatch import expected_choice, open_cohort
from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineInput, PipelineSlot


def test_trace_derives_logical_lane_from_prompt_and_keeps_actual_shape(monkeypatch):
    monkeypatch.setattr(witness.actor, "PROMPT_ROWS", 4)
    lanes = (witness.batch.Lane("left", (1, 2, 3, 4), None), witness.batch.Lane("right", (4, 3, 2, 1), 17))
    trace = witness.Trace(lanes, 3)
    right, left = PipelineSlot(0, 1), PipelineSlot(1, 1)
    trace.record(0, b"right prefill", (PipelineInput(right, lanes[1].ids),), (4,))
    trace.record(1, b"right decode", (PipelineInput(right, (11,)),), (5,))
    trace.record(2, b"left prefill", (PipelineInput(left, lanes[0].ids),), (4,))
    trace.record(3, b"two decodes", (PipelineInput(left, (31,)), PipelineInput(right, (12,))), (5, 6))
    trace.record(4, b"left decode", (PipelineInput(left, (32,)),), (6,))
    assert trace.bindings == {right: 1, left: 0}
    assert trace.frontiers == [6, 6] and trace.fed == [[31, 32], [11, 12]]
    assert trace.frames == [[(1, 4)], [(1, 5)], [(0, 4)], [(0, 5), (1, 6)], [(0, 6)]]
    with pytest.raises(ValueError, match="distinct frozen prompts"):
        witness.Trace((lanes[0], lanes[0]), 3)
    with pytest.raises(ValueError, match="noncausal"):
        trace.record(5, b"late", (PipelineInput(left, (33,)),), (7,))


def test_witness_ingress_runs_actual_fifo_and_pins_results_to_request_identity(open_cohort):
    owners, _, _, followers, errors = open_cohort(2, 2, wait_idle=True)
    lanes = (witness.batch.Lane("left", (1, 2, 3, 4), None), witness.batch.Lane("right", (4, 3, 2, 1), 17))
    bound = []
    results = witness.run_requests(owners[0], lanes, 5, 0.9, lambda: bound.append(True))
    for lane, output in zip(lanes, results, strict=True):
        previous = lane.ids[-1]
        expected = []
        for i in range(5):
            previous = expected_choice(previous, len(lane.ids) + i, lane.seed)
            expected.append(previous)
        assert output["generated_ids"] == expected
        assert output["stats"]["committed_output_tokens"] == 5
    for thread in followers:
        thread.join(4)
        assert not thread.is_alive()
    for owner in owners:
        owner.close()
    assert not errors and bound == [True]


@pytest.mark.parametrize("mode", ["exact", "different", "foreign", "wrong_callback"])
def test_comparison_preserves_raw_differences_but_rejects_invalid_ownership(monkeypatch, mode):
    monkeypatch.setattr(witness.actor, "PROMPT_ROWS", 4)
    lanes = (witness.batch.Lane("left", (1, 2, 3, 4), None), witness.batch.Lane("right", (4, 3, 2, 1), 12))
    reference = {"checkpoint": "model", "trace_sha256": "control-trace",
                 "outputs": [{"key": lane.key, "generated_ids": [5 + i, 7 + i, 9 + i], "scores": [1.0, 0.0, 3.0]}
                             for i, lane in enumerate(lanes)]}
    neutral = dict.fromkeys(("checkpoint", "checkpoint_files", "state", "model", "model_config_sha256",
                             "owned_layers", "page_bytes", "sources", "local_experts", "compact_w576",
                             "engram_owner", "source_sha256"))
    direct = [{**neutral, "pages": 2, "slot_grants": [[0], [1]],
               "native": {"module": {"path": "p", "sha256": "c"}}} for _ in range(8)]
    outputs = [{"generated_ids": row["generated_ids"][:], "scores": row["scores"][:],
                "stats": {"committed_output_tokens": 3}} for row in reference["outputs"]]
    scheduled = []
    for rank, original in enumerate(direct):
        scheduled.append({**original, "rank": rank, "pid": rank + 70, "pages_retired": True,
                          "scheduler": {"ordered_step_sha256": "ordered", "committed_input_frontiers": [6, 6],
                                        "fed_ids": [[5, 7], [6, 8]], "step_count": 5, "command_count": 10,
                                        "grants": [[0, 1, 0, [0]], [1, 1, 1, [1]]], "stopped_and_retired": True,
                                        "frames": None if rank else [[(0, 4)], [(0, 5)], [(1, 4)], [(0, 6), (1, 5)], [(1, 6)]],
                                        "outputs": None if rank else deepcopy(outputs)}})

    def direct_compare(records, prompts, tokens, etp, *, context, model_binding):
        assert records is direct and prompts is lanes
        assert (tokens, etp, context, model_binding) == (3, 2, witness.actor.FULL_CONTEXT, {"bound": True})
        return reference

    monkeypatch.setattr(witness.batch, "compare", direct_compare)
    args = (direct, scheduled, lanes, 3, 2, witness.actor.FULL_CONTEXT, {"bound": True})
    if mode == "different":
        scheduled[0]["scheduler"]["outputs"][0]["scores"][1] = -0.0
        scheduled[0]["scheduler"]["outputs"][0]["generated_ids"][-1] = 21
    elif mode == "foreign":
        scheduled[-1]["scheduler"]["ordered_step_sha256"] = "foreign"
    elif mode == "wrong_callback":
        scheduled[0]["scheduler"]["outputs"][0]["generated_ids"][0] = 17

    if mode in ("foreign", "wrong_callback"):
        with pytest.raises(ValueError, match="disagreed on execution|invalid FIFO callback"):
            witness.compare(*args)
    else:
        result = witness.compare(*args)
        assert result["all_ranks_retired"] and result["scheduler_step_sha256"] == "ordered"
        assert result["all_ids_and_score_bits_match"] is (mode == "exact")
        if mode == "different":
            left = result["outputs"][0]
            assert left["matching_ids"] == left["bit_exact_selected_scores"] == 2
            assert left["first_difference"] == {"output_index": 1, "scheduler_frame": 1, "scheduler_frame_lanes": 1,
                                                "direct_frame_lanes": 2, "direct_id": 7, "scheduler_id": 7,
                                                "direct_score": 0.0, "scheduler_score": -0.0}
            assert left["scheduler"]["generated_ids"][-1] == 21


def test_describe_is_cpu_only_and_defaults_to_full_512_output(monkeypatch, capsys):
    monkeypatch.setattr(witness.batch, "frozen_cell",
                        lambda args: ((witness.batch.Lane("known", (1,) * 8192, 7),), {"tokenizer_sha256": "bound"}))
    monkeypatch.setattr(witness.actor, "hardware", lambda: pytest.fail("describe cannot inspect GPUs"))
    monkeypatch.setattr(sys, "argv", ["local_pipeline_scheduler_witness.py", "--plan", "plan", "--plan-sha256", "sha",
                                      "--corpus", "corpus", "--tokenizer", "tokenizer", "--describe",
                                      "--mode", "sampled", "--concurrency", "1", "--etp", "1", "--context", "1048576"])
    witness.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["arms"] == ["direct", "scheduler"] and plan["workers_per_arm"] == 8
    assert plan["output_tokens"] == 512 and plan["prompt_rows"] == 8192 and plan["output_queue_tokens"] == 1
