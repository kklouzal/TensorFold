"""Host checks for frozen PP2 batch ingress, ownership and committed feedback."""

from hashlib import sha256
import json
from types import SimpleNamespace

import pytest
import torch

import local_pipeline_batch as batch
from tools import matrix_benchmark as bench


def test_exact_renderer_binds_matrix_key_span_hash_and_seed(monkeypatch):
    monkeypatch.setattr(batch.actor, "PROMPT_ROWS", 4)
    corpus = "a selected body other"
    key = bench.prompt_key("sampled", "sync", 1, 4, 0, 0)
    text = bench.message(key, "selected")
    plan = {"prompts": {key: {"start": 2, "end": 10, "tokens": 4, "sha256": sha256(text.encode()).hexdigest()}}}

    def encode(messages):
        assert messages == [{"role": "user", "content": text}]
        return [7, 8, 9, 10]

    lane, = batch.render_lanes(plan, corpus, "sampled", 1, 0, encode)
    seed = int.from_bytes(sha256(key.encode()).digest()[:4], "big") & 0x7fffffff
    assert lane == batch.Lane(key, (7, 8, 9, 10), seed)
    with pytest.raises(ValueError, match="is not exactly"):
        batch.render_lanes(plan, corpus, "sampled", 1, 0, lambda _: [1, 2, 3])
    with pytest.raises(ValueError, match="changed its bytes"):
        batch.render_lanes(plan, corpus.replace("selected", "intended"), "sampled", 1, 0, encode)


def test_native_model_must_use_the_frozen_readonly_tokenizer(tmp_path, monkeypatch):
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_bytes(b"pinned matrix tokenizer")
    want = sha256(tokenizer.read_bytes()).hexdigest()
    flags = 0

    def statvfs(path):
        assert path == tokenizer
        return SimpleNamespace(f_flag=flags)

    monkeypatch.setattr(batch.os, "statvfs", statvfs)
    with pytest.raises(ValueError, match="immutable model tokenizer"):
        batch.bind_model_tokenizer(tmp_path, want)
    flags = batch.os.ST_RDONLY
    assert batch.bind_model_tokenizer(tmp_path, want) == want
    tokenizer.write_bytes(b"other tokenizer with the same vocabulary size")
    with pytest.raises(ValueError, match="differs from the frozen matrix plan"):
        batch.bind_model_tokenizer(tmp_path, want)


def test_feedback_rounds_use_each_prior_committed_token_and_distinct_pages(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import pipeline_decode

    monkeypatch.setattr(batch.actor, "PROMPT_ROWS", 4)
    lanes = (batch.Lane("greedy", (1, 2, 3, 4), None), batch.Lane("sampled", (6, 7, 8, 9), 37))
    data, calls, actual_steps = {}, [], []

    class Decode:
        def __init__(self, *_args, **_kwargs):
            pass

        def execute(self, sequence, tokens, frame, rows, compute):
            calls.append((sequence, tokens, rows))
            assert compute(None, ()) == "input boundary"
            return tuple(SimpleNamespace(token=10 * (sequence + 1) + i, score=float(i)) for i in range(len(rows)))

        def close(self):
            pass

    def forward(step):
        actual_steps.append(step)
        return "input boundary"

    monkeypatch.setattr(pipeline_decode, "PipelineDecode", Decode)
    world = SimpleNamespace(rank=0, store=SimpleNamespace(set=data.__setitem__, get=data.__getitem__,
                                                         delete_key=data.__delitem__))
    target = SimpleNamespace(device=torch.device("cpu"), slots=3, forward_stage=forward,
                             context=batch.actor.FULL_CONTEXT, pool=SimpleNamespace(owned={0: [4], 1: [7]}))
    owners = {}
    report = batch.execute_batch(0, target, SimpleNamespace(owns_input=True, owns_output=False), world,
                                 SimpleNamespace(wait=lambda: None), owners, b"a" * 16, lanes, 5, 1.0)
    assert len(actual_steps) == 6 and not owners and not data
    assert report["tokens"] == [(10, 20), (30, 31), (40, 41), (50, 51), (60, 61)]
    assert [step.ids.tolist() for step in actual_steps[2:]] == [list(row) for row in report["tokens"][:-1]]
    assert [step.positions.tolist() for step in actual_steps[2:]] == [[4, 4], [5, 5], [6, 6], [7, 7]]
    assert all(step.single_token_slots and step.block_table.tolist() == [[4], [7]] for step in actual_steps[2:])
    assert [row.position for row in calls[-1][2]] == [8, 8]
    assert calls[-1][2][1].sampling.seed == 37 and report["committed_input_frontiers"] == [8, 8]
    assert report["context_trace_sha256"] == batch.context_trace(batch.actor.FULL_CONTEXT, report["trace_sha256"])


@pytest.mark.parametrize("count", [1, 8, 16, 32])
@pytest.mark.parametrize("context", [batch.actor.CONTEXT, batch.actor.FULL_CONTEXT])
def test_only_complete_cohort_publishes_exact_frame_trace(count, context, monkeypatch):
    monkeypatch.setattr(batch.actor, "PROMPT_ROWS", 4)
    lanes = tuple(batch.Lane(str(slot), (1, 2, 3, 4), None) for slot in range(count))
    tokens = [[step + slot for slot in range(count)] for step in range(5)]
    trace = sha256()
    for slot, frame in enumerate(batch.prompt_frames(lanes)):
        batch.add_trace(trace, slot, batch.actor.logical_frame(frame))
    for i, row in enumerate(tokens[:-1]):
        batch.add_trace(trace, count + i, batch.actor.logical_frame(batch.decode_frame(tuple(row), 4 + i)))
    records = [{"rank": rank, "pid": rank + 100, "native": {}, "checkpoint": "same", "source_sha256": {},
                "model": {"rope": {"context_limit": batch.actor.FULL_CONTEXT, "factor": 16.0}},
                "model_config_sha256": "same config",
                "checkpoint_files": [], "pages_retired": True,
                "owned_layers": list(range(20 * (rank // 4), 20 * (rank // 4) + 20)), "engram_owner": rank < 4,
                "local_experts": 384, "compact_w576": True, "page_bytes": 32640 if rank < 4 else 21760,
                "sources": {"2": 2, "8": 2, "14": 2} if rank < 4 else {"20": 1},
                "pages": count, "slot_grants": [[slot] for slot in range(count)], "tokens": tokens,
                "state": batch.planned_state(context, count, 5, rank // 4),
                "context_trace_sha256": batch.context_trace(context, trace.hexdigest()),
                "trace_sha256": trace.hexdigest(), "committed_input_frontiers": [8] * count,
                "selected_scores": [[0.0] * count for _ in tokens] if rank == 0 else None}
               for rank in range(8)]
    binding = {"model_context_limit": batch.actor.FULL_CONTEXT, "rope_factor": 16.0, "model_config_sha256": "same config"}
    report = batch.compare(records, lanes, 5, 4, context=context, model_binding=binding)
    assert len(report["outputs"]) == count and report["all_ranks_retired"]
    assert report["target_context"] == context
    assert report["outputs"][-1]["generated_ids"] == [row[-1] for row in tokens]
    other_context = batch.actor.FULL_CONTEXT if context == batch.actor.CONTEXT else batch.actor.CONTEXT
    records[7]["context_trace_sha256"] = batch.context_trace(other_context, trace.hexdigest())
    with pytest.raises(ValueError, match="committed frontier"):
        batch.compare(records, lanes, 5, 4, context=context, model_binding=binding)


def test_same_positions_have_a_distinct_context_trace_and_cannot_escape_context():
    trace = sha256(b"same causal frames").hexdigest()
    assert batch.context_trace(batch.actor.CONTEXT, trace) != batch.context_trace(batch.actor.FULL_CONTEXT, trace)
    target = SimpleNamespace(device=torch.device("cpu"), slots=2, context=8, pool=SimpleNamespace(owned={0: [0]}))
    with pytest.raises(ValueError, match="unowned KV row"):
        batch.actor.step_for(target, batch.decode_frame((17,), 8), [8])


def test_checkpoint_native_rope_limit_can_refuse_explicit_1m(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.weights import Geometry

    monkeypatch.setattr(Geometry, "from_config", classmethod(lambda _cls, raw: Geometry(max_positions=raw["limit"])))
    _, rope = batch.actor.context_profile({"limit": batch.actor.FULL_CONTEXT}, batch.actor.FULL_CONTEXT)
    assert rope.context_limit == 1_048_576
    with pytest.raises(ValueError, match="checkpoint/RoPE profile"):
        batch.actor.context_profile({"limit": batch.actor.CONTEXT}, batch.actor.FULL_CONTEXT)


@pytest.mark.parametrize("stage", [0, 1])
def test_configured_1m_receipts_report_actual_tensors_and_8k_grants(stage):
    slots, output_tokens = 8, 512
    physical, pages = 9, 1088
    rope = torch.empty(16385, 64, dtype=torch.float32, device="meta")
    rings = [torch.empty(physical, 128, 272, dtype=torch.uint8, device="meta") for _ in range(20)]
    context = batch.actor.FULL_CONTEXT
    history = SimpleNamespace(max_context=context, history=torch.empty(physical, 4, dtype=torch.int64, device="meta"))
    c2 = SimpleNamespace(partial=torch.empty(physical, 2, 512, device="meta"),
                         committed=torch.empty(physical, dtype=torch.int64, device="meta"))
    target = SimpleNamespace(context=context, index_context=context, max_tokens=8192, slots=physical,
                             window_rope=rope, compressed_rope=rope,
                             hash_state=history if stage == 0 else None,
                             c2={i: c2 for i in (2, 8, 14)} if stage == 0 else {},
                             pool=SimpleNamespace(layout=SimpleNamespace(block_size=64),
                                                  cache=torch.empty(pages, 32640 if stage == 0 else 21760,
                                                                    device="meta", dtype=torch.uint8),
                                                  rings=rings if stage == 0 else [None] * 20 + rings))
    state = batch.state_receipt(target)
    assert state == batch.planned_state(context, slots, output_tokens, stage)
    assert state["packed_pool_bytes"] == (35_512_320 if stage == 0 else 23_674_880)
    assert state["window_rope"]["bytes"] == 4_194_560


def test_atomic_publication_leaves_no_verdict_on_serialization_failure(tmp_path):
    output = tmp_path / "verdict.json"
    with pytest.raises(ValueError):
        batch.publish(output, {"score": float("nan")})
    assert not output.exists()
    output.with_suffix(".tmp").unlink()
    batch.publish(output, {"tokens": [1, 2]})
    assert json.loads(output.read_text()) == {"tokens": [1, 2]}
    assert not output.with_suffix(".tmp").exists()
