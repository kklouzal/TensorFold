"""Use the real CUDA App with CPU-owned PipelineDispatch and no listener."""

from concurrent.futures import ThreadPoolExecutor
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
from tensorfold.families.deepseek_v4.cuda.pipeline_decode import DecodeChoice
from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineCapacity, PipelineSlot
from tensorfold.server.errors import RequestError
from tensorfold.server.stats import snapshot


def test_funded_context_requires_all_32_exact_page_grants():
    capacity = PipelineCapacity(32, 4352, 1_048_576, 8192, 129280)
    windows = endpoint.funding(capacity.context)
    assert endpoint.funded_window(capacity, windows) == 8704
    for invalid in (replace(capacity, pages=4351), replace(capacity, slots=31),
                    replace(capacity, context=8703), replace(capacity, max_tokens=8191)):
        with pytest.raises(ValueError, match="live-slot page grants"):
            endpoint.funded_window(invalid, windows)


def test_mixed_funding_accepts_exact_native_boundary_in_real_app(model_dir):
    config = model_dir / "config.json"
    raw = json.loads(config.read_text())
    raw["text_config"]["max_position_embeddings"] = 1_048_576
    config.write_text(json.dumps(raw))
    capacity = PipelineCapacity(32, 20600, 1_048_576, 8192, 129280)
    engine = endpoint.Engine(SimpleNamespace(capacity=capacity), (), 4, lambda: None, full_windows=1)
    app = endpoint.make_app(engine, model_dir)
    assert app.max_model_len == engine.decoder.request_context == 1_048_576
    assert engine.capacity_plan["session_capacity"] == {"resident_capacity": 32, "context_tokens": 8704}
    assert engine.capacity_plan["funded_windows"] == [{"context_tokens": 1_048_576, "requests": 1},
                                                      {"context_tokens": 8704, "requests": 31}]
    assert engine.decoder.kv_usage()["pool_tokens"] == 1_318_400
    prompt = [8] * (1_048_576 - 512)
    prepared = app.prepare({"prompt": prompt, "max_tokens": 512}, False)
    assert len(prepared.prompt) + prepared.max_tokens == 1_048_576
    with pytest.raises(RequestError, match="1048576"):
        app.prepare({"prompt": prompt, "max_tokens": 513}, False)
    with pytest.raises(ValueError, match="live-slot page grants"):
        endpoint.funded_window(replace(capacity, pages=20599), endpoint.funding(capacity.context, full_windows=1))
    with pytest.raises(ValueError, match="requires --context"):
        endpoint.funding(131072, full_windows=1)
    engine.close()


@pytest.mark.parametrize("slots,full,pages", [(32, 1, 20600), (16, 2, 34672)])
def test_mixed_funding_keeps_all_full_and_short_grants_on_every_rank(open_cohort, slots, full, pages):
    from tensorfold.cuda.memory_gate import NoRoom

    controllers, ranks, _, followers, errors = open_cohort(slots, pages, wait_idle=True)
    engine = endpoint.Engine(controllers[0], (), 2, lambda: None, slots=slots, full_windows=full)
    short = [Stream([8] * 8192, 512, draft=False) for _ in range(slots - full)]
    prompt = [8] * (1_048_576 - 512)
    long = [Stream(prompt, 512, draft=False) for _ in range(full)]
    for stream in short:
        engine.decoder.admit(stream)
    assert engine.decoder.kv_usage()["max_request_tokens"] == 1_048_576
    for stream in long:
        engine.decoder.admit(stream)
    assert engine.decoder.kv_usage()["available_tokens"] == 0
    with pytest.raises(NoRoom):
        engine.decoder.admit(Stream([8], 1, draft=False))
    for _, target in ranks:
        assert [len(target.pool.owned[slot]) for slot in range(slots)] == [136] * (slots - full) + [16384] * full
        assert len({page for grant in target.pool.owned.values() for page in grant}) == pages
    engine.decoder.finish([*long, *short])
    engine.decoder.retention_boundary(idle=True, needs_slot=False, shutdown=True)
    for follower in followers:
        follower.join(5)
        assert not follower.is_alive()
    for controller, (_, target) in zip(controllers, ranks, strict=True):
        assert len(target.pool.free) == pages and not target.pool.owned
        controller.close()
    assert not errors
    engine.close()


@pytest.mark.parametrize("slots,full,pages", [(32, 1, 20600), (16, 2, 34672), (16, 16, 262144)])
def test_stage_startup_summary_checks_actual_allocation_geometry(tmp_path, slots, full, pages):
    windows = endpoint.funding(1_048_576, slots=slots, full_windows=full)
    assert endpoint.pool_pages(windows) == pages
    states = [endpoint.planned_state(1_048_576, windows, stage) for stage in (0, 1)]
    assert [state["packed_pool_bytes"] for state in states] == [pages * stride for stride in (32640, 21760)]
    assert all(state["physical_slots"] == slots + 1 and state["window_ring_bytes"] == (slots + 1) * 696320
               for state in states)
    for rank in range(8):
        record = {"rank": rank, "stage": rank // 4, "state": states[rank // 4], "pages": pages,
                  "cuda_after_target": {"free_bytes": 700 - rank}}
        (tmp_path / f"startup-rank-{rank}.json").write_text(json.dumps(record))
    summary = endpoint.startup_summary(tmp_path, 1_048_576, windows)
    assert [r["minimum_free_bytes"] for r in summary] == [697, 693]
    record["pages"] -= 1
    (tmp_path / "startup-rank-7.json").write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="physical startup allocations"):
        endpoint.startup_summary(tmp_path, 1_048_576, windows)


def test_all_full_windows_publish_the_uniform_native_limit(model_dir):
    config = model_dir / "config.json"
    raw = json.loads(config.read_text())
    raw["text_config"]["max_position_embeddings"] = 1_048_576
    config.write_text(json.dumps(raw))
    capacity = PipelineCapacity(16, 262144, 1_048_576, 8192, 129280)
    engine = endpoint.Engine(SimpleNamespace(capacity=capacity), (), 4, lambda: None, slots=16, full_windows=16)
    app = endpoint.make_app(engine, model_dir)
    stats = snapshot(app)
    assert stats["model"]["context_length"] == 1_048_576
    assert stats["capacity_plan"]["session_capacity"] == {"resident_capacity": 16, "context_tokens": 1_048_576}
    assert stats["limits"]["lanes"] == stats["limits"]["pending_requests"] == 16
    assert app.max_http_connections == 17
    assert stats["capacity_plan"]["funded_windows"] == [{"context_tokens": 1_048_576, "requests": 16}]
    assert stats["kv"]["pool_tokens"] == 16_777_216
    engine.close()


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


@pytest.mark.parametrize("capacity", [1, 2])
def test_output_credit_diagnostic_counts_only_acknowledged_continuations(monkeypatch, model_dir, capacity):
    class Dispatch:
        capacity = PipelineCapacity(32, 4352, 1_048_576, 8192, 129280)

        def __init__(self):
            self.steps = 0

        def attach(self, slot, requested):
            assert requested == 4
            return PipelineSlot(slot, 1)

        def step(self, inputs):
            (row,) = inputs
            assert len(row.ids) == 1
            self.steps += 1
            return (DecodeChoice(8 + self.steps, 1.0),)

        def detach(self, _slot):
            pass

        def stop(self):
            pass

    dispatch = Dispatch()
    engine = endpoint.Engine(dispatch, (), 4, lambda: None, output_credit_diagnostic=capacity)
    app = endpoint.make_app(engine, model_dir)
    assert snapshot(app)["capacity_plan"]["output_credit_diagnostic"] == capacity
    entered, blocked, release = Event(), Event(), Event()
    recovered = []
    trace = engine.output_credit_trace
    observe = trace.observe_plan

    def record(streams, runnable):
        observe(streams, runnable)
        if trace.last_plan == (1, 0, 1):
            blocked.set()

    def receive(ids):
        if ids:
            recovered.extend(ids)
            if recovered == [9]:
                entered.set()
                assert release.wait(5)
        return False

    monkeypatch.setattr(trace, "observe_plan", record)
    with ThreadPoolExecutor(max_workers=1) as callers:
        engine.scheduler.start()
        try:
            reply = callers.submit(engine.scheduler.submit, [8], 3, None, False, receive)
            try:
                assert entered.wait(5) and blocked.wait(5)
                assert dispatch.steps == capacity
            finally:
                release.set()
            status = reply.result(timeout=5)
        finally:
            engine.close()
    assert recovered == [9, 10, 11]
    assert status["output_ownership"]["production_capacity_tokens"] == capacity
    receipt = trace.receipt()
    assert receipt["acknowledged_decode_tokens"] == 2
    assert receipt["no_runnable_plans"] > 0
    assert receipt["acknowledged_decode_steps"] == [
        {"live_decode": 1, "granted_decode": 1, "output_blocked_decode": 0, "count": 2}]


def test_credit_observer_failure_retires_credit_and_poisons_decoder():
    error = RuntimeError("cannot preserve profile")
    closed = []

    def fail(*_args):
        raise error

    class Scheduler:
        def __init__(self):
            self.decoder = SimpleNamespace(streams={})

        def _production_plan(self, _media):
            return [SimpleNamespace(close=lambda: closed.append(1))], True

    trace = SimpleNamespace(observe_plan=fail)
    _, traced_scheduler = endpoint.output_credit_observers(object, Scheduler, trace)
    scheduler = traced_scheduler()
    with pytest.raises(RuntimeError, match="cannot preserve profile") as failure:
        scheduler._production_plan({})
    assert failure.value is error and scheduler.decoder._failure is error and closed == [1]


def test_prelisten_check_refuses_a_missing_eager_follower():
    dispatch = SimpleNamespace(_pipes=SimpleNamespace(piped=lambda: frozenset(range(1, 7))))
    with pytest.raises(RuntimeError, match="all seven"):
        endpoint.require_followers(dispatch)


@pytest.mark.parametrize("options, message", [
    (["--slots", "16", "--full-windows", "17"], "at most one full window per slot"),
    (["--context", "131072", "--full-windows", "2"], "requires --context 1048576"),
    (["--fund-one-native-window", "--full-windows", "2"], "not allowed with argument"),
    (["--ordered-unfiltered-sampling", "--unsorted-unfiltered-sampling"], "not allowed with argument"),
    (["--ordered-uint64-sort"], "requires --ordered-unfiltered-sampling"),
    (["--ordered-uint64-sort", "--unsorted-unfiltered-sampling"], "requires --ordered-unfiltered-sampling"),
    (["--decode-stage-profile", "2", "--unsorted-unfiltered-sampling"], "requires ordered sampling"),
    (["--decode-stage-profile", "8", "--ordered-unfiltered-sampling", "--output-credit-diagnostic", "2"],
     "require standard output credit"),
])
def test_cli_rejects_invalid_options_before_loading_inputs(monkeypatch, capsys, options, message):
    monkeypatch.setattr(endpoint.batch, "frozen_cell", lambda _args: pytest.fail("invalid options touched the plan"))
    argv = ["local_pipeline_http.py", "--plan", "plan", "--plan-sha256", "digest",
            "--corpus", "corpus", "--tokenizer", "tok", "--model", "model", "--describe", *options]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as error:
        endpoint.main()
    assert error.value.code == 2 and message in capsys.readouterr().err


@pytest.mark.parametrize("requested, expected, slots, windows, credit, sampling", [
    (None, 900, 32, 0, None, None), (3600, 3600, 32, 0, None, "ordered"),
    (3601, None, 32, 0, None, "ordered"), (3600, 3600, 32, 1, 2, "ordered"),
    (None, 900, 16, 2, None, None), (None, 900, 16, 16, None, None),
    (3600, 3600, 16, 1, None, "unsorted"), (3600, 3600, 16, 1, None, "uint64")])
def test_describe_binds_funded_profile_without_opening_a_listener(monkeypatch, capsys, requested, expected, slots,
                                                                 windows, credit, sampling):
    def cell(args):
        assert (args.mode, args.concurrency, args.repeat) == ("sampled", slots, 0)
        return [endpoint.batch.Lane(str(i), (i,) * 8192, 37 + i) for i in range(slots)], {"tokenizer_sha256": "tok"}

    monkeypatch.setattr(endpoint.batch, "frozen_cell", cell)
    monkeypatch.setattr(endpoint.batch, "model_context_receipt", lambda *_args: {"model_bound": True})
    monkeypatch.setattr(endpoint.actor, "hardware", lambda: pytest.fail("describe cannot inspect GPUs"))
    argv = ["local_pipeline_http.py", "--plan", "plan", "--plan-sha256", "digest",
            "--corpus", "corpus", "--tokenizer", "tok", "--model", "model", "--describe"]
    if requested is not None:
        argv += ["--lifetime-s", str(requested), "--leader-only-sampling"]
    if sampling == "uint64":
        argv += ["--ordered-unfiltered-sampling", "--ordered-uint64-sort"]
    elif sampling is not None:
        argv += [f"--{sampling}-unfiltered-sampling"]
    if slots != 32:
        argv += ["--slots", str(slots)]
    if windows == 1:
        argv += ["--fund-one-native-window"]
    elif windows:
        argv += ["--full-windows", str(windows)]
    if credit is not None:
        argv += ["--output-credit-diagnostic", str(credit)]
    monkeypatch.setattr(sys, "argv", argv)
    if expected is None:
        with pytest.raises(SystemExit) as error:
            endpoint.main()
        assert error.value.code == 2
        assert "lifetime" in capsys.readouterr().err
        return
    endpoint.main()
    output = json.loads(capsys.readouterr().out)
    assert output["target_context"] == 1_048_576 and output["funded_context"] == (1_048_576 if windows else 8704)
    assert output["slots"] == slots and output["pages_per_rank"] == 16384 * windows + 136 * (slots - windows)
    assert all(state["physical_slots"] == slots + 1 for state in output["planned_rank_state_by_stage"])
    assert output["reply_default"] == 512
    assert output["max_http_connections"] == slots + 1 and output["host"] == "127.0.0.1" and len(output["lanes"]) == slots
    assert output["lifetime_s"] == expected and output["topology"] == endpoint.Engine.topology(4)
    assert output["leader_only_sampling"] is (requested is not None)
    assert output.get("ordered_unfiltered_sampling", False) is (sampling in ("ordered", "uint64"))
    assert output.get("unsorted_unfiltered_sampling", False) is (sampling == "unsorted")
    assert output.get("ordered_uint64_sort", False) is (sampling == "uint64")
    assert output.get("output_credit_diagnostic") == credit


@pytest.mark.parametrize("credit", [1, 2])
def test_c2_stage_profile_describes_the_exact_two_measured_prompts(monkeypatch, capsys, credit):
    lanes = [endpoint.batch.Lane(f"sampled-c2-{i}", (i,) * 8192, 47 + i) for i in range(2)]

    def cell(args):
        assert (args.mode, args.concurrency, args.repeat) == ("sampled", 2, 0)
        return lanes, {"tokenizer_sha256": "tok"}

    monkeypatch.setattr(endpoint.batch, "frozen_cell", cell)
    monkeypatch.setattr(endpoint.batch, "model_context_receipt", lambda *_args: {})
    monkeypatch.setattr(endpoint, "planned_state", lambda *_args: {})
    monkeypatch.setattr(sys, "argv", ["native", "--plan", "plan", "--plan-sha256", "digest",
                                    "--corpus", "corpus", "--tokenizer", "tok", "--model", "model",
                                    "--describe", "--decode-stage-profile", "2", "--ordered-unfiltered-sampling",
                                    "--output-credit-diagnostic", str(credit)])
    endpoint.main()
    desc = json.loads(capsys.readouterr().out)
    assert desc["slots"] == 32 and desc["decode_stage_profile"] == 2
    assert desc["output_credit_diagnostic"] == credit
    assert desc["lanes"] == [
        {"key": lane.key, "prompt_sha256": endpoint.batch.token_digest(lane.ids), "seed": lane.seed}
        for lane in lanes
    ]
