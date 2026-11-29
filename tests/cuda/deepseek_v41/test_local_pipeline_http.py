"""Use the real CUDA App with CPU-owned PipelineDispatch and no listener."""

from dataclasses import replace
from types import SimpleNamespace
from threading import Event
import json
import sys

import pytest

import local_pipeline_http as endpoint
from tests.test_deepseek_v41_pipeline_dispatch import open_cohort
from tests.test_deepseek_v41_serving import model_dir
from tensorfold.cuda.streams import Stream
from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineCapacity, PipelineSlot
from tensorfold.server.errors import RequestError
from tensorfold.server.stats import snapshot


def test_funded_context_requires_all_32_exact_page_grants():
    capacity = PipelineCapacity(32, 4352, 1_048_576, 8192, 129280)
    assert endpoint.funded_window(capacity) == 8704
    for invalid in (replace(capacity, pages=4351), replace(capacity, slots=31),
                    replace(capacity, context=8703), replace(capacity, max_tokens=8191)):
        with pytest.raises(ValueError, match="all C32"):
            endpoint.funded_window(invalid)


def test_shared_app_admits_plain_text_through_its_own_fifo_limit(open_cohort, model_dir):
    controllers, ranks, _, followers, errors = open_cohort(32, 4352, wait_idle=True)
    engine = endpoint.Engine(controllers[0], (), 4, lambda: None)
    assert engine.scheduler._request_limit is None
    endpoint.require_followers(controllers[0])
    app = endpoint.make_app(engine, model_dir)
    assert engine.scheduler._request_limit is app._request_limit
    assert app.max_model_len == 8704 and app.max_tokens == 512
    assert app.max_pending_requests == 32 and app.max_http_connections == 33
    engine.scheduler.start()
    body = {"prompt": [8, 9, 10], "max_tokens": 5, "temperature": 0.0, "ignore_eos": True}
    deltas = []
    try:
        result = app.run(body, False, lambda delta: deltas.append(delta) or True)
        assert result["prompt_tokens"] == 3 and result["completion_tokens"] == 5
        assert result["kv"]["pool_tokens"] == 278528
        assert result["kv"]["max_request_tokens"] == 8704
        assert app.pending_requests == 0 and engine.scheduler.pending_requests == 0
        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        for extra, message in (({"draft": True}, "requires D0"), ({"tools": tools}, "without tools")):
            with pytest.raises(RequestError, match=message):
                app.prepare({**body, **extra}, False)
        with pytest.raises(RequestError, match="8704"):
            app.prepare({"prompt": [8] * 8192, "max_tokens": 513, "temperature": 0}, False)
    finally:
        engine.close()
    assert engine.decoder.stopped and not errors
    for follower in followers:
        follower.join(5)
        assert not follower.is_alive()
    for controller, (_, target) in zip(controllers, ranks, strict=True):
        assert len(target.pool.free) == 4352 and not target.pool.owned
        controller.close()


def test_stats_split_prefill_and_decode_and_report_exact_funded_pool(model_dir):
    class Dispatch:
        capacity = PipelineCapacity(32, 4352, 1_048_576, 8192, 129280)

        def attach(self, slot, capacity):
            assert capacity == 65
            return PipelineSlot(slot, 1)

        def detach(self, _slot):
            pass

    engine = endpoint.Engine(Dispatch(), (), 2, lambda: None)
    app = endpoint.make_app(engine, model_dir)
    stream = Stream([1] * 64, 1, draft=False)
    engine.decoder.admit(stream)
    stats = snapshot(app)
    assert stats["model"]["context_length"] == 8704
    assert stats["capacity_plan"]["target_context"] == 1_048_576
    assert stats["capacity_plan"]["topology"] == {"tensor_parallel_size": 4, "pipeline_parallel_size": 2,
                                                    "expert_tensor_parallel_size": 2, "world_size": 8}
    assert stats["load"]["lanes"] == {"decode": 0, "prefill": 1, "memory_wait": 0}
    assert stats["kv"]["reserved_tokens"] == 128 and stats["kv"]["available_tokens"] == 278400
    stream.take([11])
    assert snapshot(app)["load"]["lanes"] == {"decode": 1, "prefill": 0, "memory_wait": 0}
    engine.decoder.finish([stream])
    assert snapshot(app)["kv"]["reserved_tokens"] == 0
    engine.close()


def test_abort_needs_released_handler_and_worker_scopes():
    worker = Event()
    server = SimpleNamespace(handlers_drained=False)
    state = {"owners": {"server": server, "engine": SimpleNamespace(scheduler=SimpleNamespace(_worker_done=worker))}}
    assert not endpoint.can_abort(state)
    worker.set()
    assert not endpoint.can_abort(state)
    worker.clear()
    server.handlers_drained = True
    assert not endpoint.can_abort(state)
    worker.set()
    assert endpoint.can_abort(state) and endpoint.can_abort({})


def test_prelisten_check_refuses_a_missing_eager_follower():
    dispatch = SimpleNamespace(_pipes=SimpleNamespace(piped=lambda: frozenset(range(1, 7))))
    with pytest.raises(RuntimeError, match="all seven"):
        endpoint.require_followers(dispatch)


@pytest.mark.parametrize("requested, expected, fifo", [(None, 900, False), (3600, 3600, False),
                                                        (3601, None, False), (None, 900, True)])
def test_describe_binds_funded_profile_without_opening_a_listener(monkeypatch, capsys, requested, expected, fifo):
    def cell(args):
        assert (args.mode, args.concurrency, args.repeat) == ("sampled", 32, 0)
        return [endpoint.batch.Lane(str(i), (i,) * 8192, 37 + i) for i in range(32)], {"tokenizer_sha256": "tok"}

    monkeypatch.setattr(endpoint.batch, "frozen_cell", cell)
    monkeypatch.setattr(endpoint.batch, "model_context_receipt", lambda *_args: {"model_bound": True})
    monkeypatch.setattr(endpoint.actor, "hardware", lambda: pytest.fail("describe cannot inspect GPUs"))
    argv = ["local_pipeline_http.py", "--plan", "plan", "--plan-sha256", "digest",
            "--corpus", "corpus", "--tokenizer", "tok", "--model", "model", "--describe"]
    if requested is not None:
        argv += ["--lifetime-s", str(requested)]
    if fifo:
        argv += ["--fifo-score-feedback"]
    monkeypatch.setattr(sys, "argv", argv)
    if expected is None:
        with pytest.raises(SystemExit) as error:
            endpoint.main()
        assert error.value.code == 2
        assert "lifetime" in capsys.readouterr().err
        return
    endpoint.main()
    output = json.loads(capsys.readouterr().out)
    assert output["target_context"] == 1_048_576 and output["funded_context"] == 8704
    assert output["slots"] == 32 and output["pages_per_rank"] == 4352 and output["reply_default"] == 512
    assert output["max_http_connections"] == 33 and output["host"] == "127.0.0.1" and len(output["lanes"]) == 32
    assert output["lifetime_s"] == expected and output["topology"] == endpoint.Engine.topology(4)
    assert ("fifo_score_feedback" in output) is fifo
    if fifo:
        assert output["fifo_score_feedback"] is True
