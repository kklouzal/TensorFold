"""GET /stats (schema v1), the /metrics families rendered from the same snapshot, the reply's ``providerone`` block v2
and llama.cpp-shaped prefill progress: what Harness reads for load gating and per-call timings. CPU only."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Mapping
from types import SimpleNamespace

import pytest

pytest.importorskip("jinja2")

from providerone.cuda import health
from providerone.server import metrics, stats
from providerone.server.cancellation import RequestCancelled
from tests.test_cuda_admission import http_server
from tests.test_cuda_server_errors import HI, app_for
from tests.test_openai_compliance import exchange, frames
from providerone.families.qwen4_exp.cuda.prefix_index import PrefixIndex
from providerone.families.qwen4_exp.cuda.prefix_pins import OFF as PINS_OFF

SECTIONS = {"object", "schema_version", "time", "server", "model", "limits", "load", "kv", "prefix_cache", "totals", "capacity_plan",
            "prompt_reuse", "thinking_loop_guard"}
LOAD = {"requests_in_flight", "requests_running", "requests_waiting", "lanes", "held_for_memory",
        "http_connections_in_use", "draining", "stream_tokens"}
TOTALS = {"requests", "finished", "cancelled", "failed", "prompt_tokens", "cached_prompt_tokens", "generated_tokens",
          "generated_tokens_live", "queue_seconds", "prefill_seconds", "decode_seconds", "rounds", "drafted",
          "accepted", "preemptions", "memory_waits", "memory_stops"}
SAMPLE = re.compile(r'[a-zA-Z_:][a-zA-Z0-9_:]*(\{([a-zA-Z_][a-zA-Z0-9_]*="([^"\\]|\\.)*",?)*\})? -?[0-9.e+]+')


def test_serial_engine_publishes_its_prefix_cache_without_a_decoder(tmp_path):
    app = app_for(tmp_path)
    cache = {'entries': 2, 'capacity': 4, 'tokens': 123, 'max_entries': 4,
             'bytes': 4096, 'byte_budget': 8192}
    app.engine.prefix_cache_stats = lambda: dict(cache)
    reading = stats.snapshot(app)
    assert reading['prefix_cache'] == cache
    assert reading['limits']['prefix_cache_entries'] == 4
    scrape = metrics.render(app)
    assert f'{metrics.PREFIX}prefix_cache_entries 2' in scrape
    assert f'{metrics.PREFIX}prefix_cache_capacity 4' in scrape
    assert f'{metrics.PREFIX}prefix_cache_tokens 123' in scrape
    cache['entries'] = 3
    assert reading['prefix_cache']['entries'] == 2  # published reading remains a snapshot


def test_serial_evictions_are_visible_on_v1_stats(tmp_path):
    app = app_for(tmp_path)
    cache = {'entries': 11, 'capacity': 256, 'tokens': 80000, 'max_entries': 256,
             'bytes': 4096, 'byte_budget': 8192, 'evictions': 2,
             'last_evicted_tokens': 2200, 'recent_evicted_tokens': [5800, 2200],
             'evictions_by_reason': {'byte_budget': 2, 'entry_cap': 0}}
    app.engine.prefix_cache_stats = lambda: dict(cache)
    with http_server(app) as port:
        status, _, body = get_json(port, '/v1/stats')
    assert status == 200
    assert body['limits']['prefix_cache_entries'] == 256
    assert body['prefix_cache']['evictions'] == 2
    assert body['prefix_cache']['last_evicted_tokens'] == 2200
    assert body['prefix_cache']['recent_evicted_tokens'] == [5800, 2200]
    assert body['prefix_cache']['evictions_by_reason'] == {'byte_budget': 2, 'entry_cap': 0}



def test_byte_budget_archive_omits_unknown_legacy_metrics_and_reports_real_units(tmp_path):
    app = app_for(tmp_path)
    cache = {"entries": None, "capacity": None, "tokens": None, "max_entries": None,
             "chunks": 7, "indexed_tokens": 50000, "bytes": 4096,
             "reserved_payload_bytes": 1024, "charged_bytes": 6144, "byte_budget": 8192,
             "evictions": 2, "store_schema": "gemma-canonical-block-archive-v1",
             "last_lookup": {"requested_tokens": 50000, "matched_tokens": 20000,
                             "materialized_tokens": 50000},
             "eviction_history": [{"component": "target_window", "start": 0, "stop": 1024,
                                    "bytes": 2048, "reason": "byte_budget"}]}
    app.engine.prefix_cache_stats = lambda: dict(cache)
    reading = stats.snapshot(app)
    assert reading["limits"]["prefix_cache_entries"] is None
    assert reading["prefix_cache"]["last_lookup"]["matched_tokens"] == 20000
    scrape = metrics.render(app)
    families = prometheus_families(scrape)
    for legacy in ("prefix_cache_entries", "prefix_cache_capacity", "prefix_cache_tokens"):
        assert metrics.PREFIX + legacy not in families
    expected = {"prefix_cache_blocks": 7, "prefix_cache_indexed_tokens": 50000,
                "prefix_cache_payload_bytes": 4096, "prefix_cache_reserved_payload_bytes": 1024,
                "prefix_cache_charged_bytes": 6144, "prefix_cache_byte_budget": 8192,
                "prefix_cache_evictions_total": 2}
    for name, amount in expected.items():
        assert f"{metrics.PREFIX}{name} {amount}" in scrape
        assert families[metrics.PREFIX + name] == ("counter" if name.endswith("_total") else "gauge")


def test_byte_budget_archive_zero_values_are_reported_as_zero_not_missing(tmp_path):
    app = app_for(tmp_path)
    cache = {"entries": None, "capacity": None, "tokens": None, "max_entries": None,
             "chunks": 0, "indexed_tokens": 0, "bytes": 0, "reserved_payload_bytes": 0,
             "charged_bytes": 0, "byte_budget": 0, "evictions": 0}
    app.engine.prefix_cache_stats = lambda: dict(cache)
    scrape = metrics.render(app)
    families = prometheus_families(scrape)
    assert f"{metrics.PREFIX}prefix_cache_payload_bytes 0" in scrape
    assert f"{metrics.PREFIX}prefix_cache_blocks 0" in scrape
    assert f"{metrics.PREFIX}prefix_cache_byte_budget 0" in scrape
    assert f"{metrics.PREFIX}prefix_cache_evictions_total 0" in scrape
    assert metrics.PREFIX + "prefix_cache_tokens" not in families

def test_serial_prefix_cache_read_failure_is_not_silently_reported_as_no_cache(tmp_path):
    app = app_for(tmp_path)
    def failed():
        raise RuntimeError('prefix snapshot unavailable')
    app.engine.prefix_cache_stats = failed
    with pytest.raises(RuntimeError, match='prefix snapshot unavailable'):
        stats.snapshot(app)


def get_json(port, path):
    status, headers, text = exchange(port, "GET", path)
    return status, headers, json.loads(text)


def prometheus_families(text):
    """Every family's TYPE, after checking the text is valid exposition (HELP and TYPE once each before samples)."""

    types, helped = {}, set()
    for line in text.splitlines():
        if line.startswith("# HELP "):
            name = line.split()[2]
            assert name not in helped, f"HELP twice for {name}"
            helped.add(name)
        elif line.startswith("# TYPE "):
            _, _, name, kind = line.split()
            assert name not in types and name in helped, f"TYPE out of order for {name}"
            types[name] = kind
        else:
            assert SAMPLE.fullmatch(line), f"not a sample line: {line!r}"
            base = re.sub(r"(_bucket|_sum|_count)$", "", line.split("{")[0].split()[0])
            assert line.split("{")[0].split()[0] in types or base in types, f"sample before its TYPE: {line!r}"
    return types


def test_cuda_stats_is_schema_v1_and_counts_what_health_and_metrics_count(tmp_path):
    app = app_for(tmp_path)
    app.aliases = ("alias",)
    app.context_window = 4096
    with http_server(app) as port:
        status, _, idle = get_json(port, "/stats")
        assert status == 200 and set(idle) == SECTIONS and set(idle["load"]) == LOAD and set(idle["totals"]) == TOTALS
        assert (idle["object"], idle["schema_version"]) == ("providerone.stats", 1)
        assert idle["server"]["backend"] == "cuda" and idle["server"]["instance_id"] == stats.INSTANCE_ID
        assert idle["server"]["started_unix_s"] == round(stats.STARTED_UNIX_S, 3) and idle["time"]["uptime_s"] >= 0
        assert idle["model"]["id"] == "fake-cuda" and idle["model"]["aliases"] == ["alias"]
        assert idle["model"]["context_length"] == 4096 and idle["limits"]["lanes"] == 1   # one request at a time
        assert idle["kv"] is None and idle["prefix_cache"] is None and idle["load"]["lanes"] is None
        assert idle["totals"]["requests"] == 0 and idle["totals"]["generated_tokens_live"] == 0
        assert get_json(port, "/v1/stats")[2]["server"] == idle["server"]
        status, headers, text = exchange(port, "POST", "/v1/chat/completions", {"messages": HI, "max_tokens": 8})
        usage = json.loads(text)["usage"]
        after = get_json(port, "/stats")[2]
        healthy = get_json(port, "/health")[2]
        scrape = exchange(port, "GET", "/metrics")[2]
    totals = after["totals"]
    assert totals["requests"] == 1 and totals["finished"] == {"stop": 1, "length": 0, "tool_calls": 0}
    assert totals["prompt_tokens"] == usage["prompt_tokens"] == healthy["prompt_tokens_total"]
    assert totals["generated_tokens"] == usage["completion_tokens"] == healthy["completion_tokens_total"]
    assert totals["cancelled"] == totals["failed"] == 0 and totals["queue_seconds"] >= 0
    assert f"{metrics.PREFIX}prompt_tokens_total {totals['prompt_tokens']}" in scrape
    assert f'{metrics.PREFIX}request_success_total{{finished_reason="stop"}} 1' in scrape


@pytest.mark.parametrize("path", ["/stats", "/v1/stats"])
def test_json_stats_needs_no_histogram_or_http_series_copy(tmp_path, monkeypatch, path):
    """JSON retains all its counter fields without materializing Prometheus-only data."""

    class UnreadSeries(Mapping):
        def __iter__(self):
            raise AssertionError("JSON copied HTTP series")

        def __len__(self):
            raise AssertionError("JSON inspected HTTP series")

        def __getitem__(self, key):
            raise AssertionError("JSON read HTTP series")

    def histogram_copy(_self):
        raise AssertionError("JSON copied a histogram")

    app = app_for(tmp_path)
    metrics.of(app).add(prompt=7, generation=3, cached=2, drafted=5, accepted=1, rounds=2,
                 queue=0.25, prefill=0.5, decode=0.75, latency=1.0, ttft=0.125, outcome="length")
    counters = metrics.of(app)
    counters.http_requests = counters.http_replies = UnreadSeries()
    monkeypatch.setattr(metrics.Histogram, "copy", histogram_copy)
    with http_server(app) as port:
        status, _, body = get_json(port, path)
    assert status == 200 and set(body["totals"]) == TOTALS
    assert body["totals"] == {
        "requests": 1, "finished": {"stop": 0, "length": 1, "tool_calls": 0}, "cancelled": 0, "failed": 0,
        "prompt_tokens": 7, "cached_prompt_tokens": 2, "generated_tokens": 3,
        "generated_tokens_live": 3,
        "queue_seconds": 0.25, "prefill_seconds": 0.5, "decode_seconds": 0.75,
        "rounds": 2, "drafted": 5, "accepted": 1, "preemptions": None,
        "memory_waits": None, "memory_stops": None,
    }


def test_stats_and_full_readings_own_their_counters_and_full_histograms():
    app = SimpleNamespace()
    metrics.of(app).add(prompt=7, generation=3, cached=2, drafted=5, accepted=1, rounds=2,
                 queue=0.25, prefill=0.5, decode=0.75, latency=1.0, ttft=0.125, outcome="length")
    counters = metrics.of(app)
    # Health's live owners are hashable identity objects with a mutable output list.
    class Live:
        def __init__(self):
            self.out = [1, 2]

    request = Live()
    counters.live.add(request)
    scalar = metrics.counters_now(app, stats_only=True)
    full = metrics.counters_now(app)
    for name in metrics.StatsReading.__dataclass_fields__:
        assert getattr(scalar, name) == getattr(full, name), name
    metrics.of(app).add(prompt=11, generation=5, queue=0.5, decode=1.25, outcome="stop")
    request.out.append(3)
    assert scalar.requests == full.requests == 1 and scalar.outcomes["stop"] == full.outcomes["stop"] == 0
    assert scalar.live_requests == full.live_requests == 1 and scalar.live_tokens == full.live_tokens == 2
    assert full.decode.n == 1 and full.decode.total == 0.75 and sum(full.decode.counts) == 1
    assert metrics.counters_now(app).decode.n == 2
    text = metrics.render(app)
    assert f"{metrics.PREFIX}request_decode_seconds_count 2\n" in text
    assert f"{metrics.PREFIX}request_decode_seconds_sum 2\n" in text
    scalar.outcomes["length"] = 9
    full.outcomes["length"] = 8
    assert counters.outcomes["length"] == 1


def test_stats_scalar_reading_waits_for_the_counter_commit():
    app = SimpleNamespace()
    counters = metrics.of(app)
    started, finished = threading.Event(), threading.Event()
    result, errors = [], []

    def read():
        started.set()
        try:
            result.append(metrics.counters_now(app, stats_only=True))
        except BaseException as error:  # noqa: BLE001 -- the joining test reports every worker failure
            errors.append(error)
        finally:
            finished.set()

    with counters.lock:
        worker = threading.Thread(target=read)
        worker.start()
        assert started.wait(5)
        assert not finished.is_set()
        counters.add_locked(prompt=7, generation=3, rounds=2, outcome="length")
    worker.join(5)
    assert not worker.is_alive() and not errors and finished.is_set()
    reading, = result
    assert (reading.requests, reading.prompt, reading.generation, reading.rounds, reading.outcomes["length"]) == \
           (1, 7, 3, 2, 1)


def test_stats_is_gated_like_metrics():
    from providerone.server.authentication import KeyStore
    from tests.test_api_keys_http import request, serving

    with serving(KeyStore(["fixture-key"])) as (_, port):
        assert request(port, "/stats")[0] == request(port, "/v1/stats")[0] == 401
        assert request(port, "/stats", {"Authorization": "Bearer fixture-key"})[0] == 200
        assert request(port, "/v1/models/fixture")[0] == 401
    with serving(KeyStore(["fixture-key"], metrics_open=True)) as (_, port):
        assert request(port, "/stats")[0] == request(port, "/v1/stats")[0] == request(port, "/metrics")[0] == 200


class Decoder:
    """A concurrent decoder's tables as /stats reads them, with qwen4_exp's ``usage`` report."""

    keep = 8

    def __init__(self):
        self.streams = {0: SimpleNamespace(waiting=False, out=[2] * 10, prompt=[1] * 20),
                        1: SimpleNamespace(waiting=True, out=[], prompt=[1] * 10)}
        self.filling = [SimpleNamespace(out=[], prompt=[1] * 50)]

    def live(self):
        return len(self.streams) + len(self.filling)

    def usage(self):
        return {"kv": {"budget_bytes": 1000, "held_bytes": 600, "active_bytes": 400, "usage_ratio": 0.4,
                       "bytes_per_token": 10, "free_tokens_estimate": 60},
                "prefix_cache": {"entries": 3, "capacity": 8, "slots": 2, "tokens": 70, **PrefixIndex().record(),
                                 **PINS_OFF},
                "memory_waits": 5, "memory_stops": 1}


class Waiting:
    def qsize(self):
        return 1


def concurrent_app(tmp_path):
    app = app_for(tmp_path)
    app.engine.scheduler = SimpleNamespace(decoder=Decoder(), waiting=Waiting(), held=object(), max_streams=4,
                                           yields=2)
    app.engine.kv_pair = SimpleNamespace(key_dtype="rotorquant8-norm", value_dtype="rotorquant8-norm")
    app.engine.depth = 4
    return app


def test_dspark_stats_include_committed_rounds_by_active_count(tmp_path):
    app = concurrent_app(tmp_path)
    assert "dspark" not in stats.snapshot(app)
    counts = app.engine.scheduler.decoder.verify_rounds_by_active = [0, 9, 6, 3]
    reading = stats.snapshot(app)
    counts[3] += 1
    assert reading["dspark"]["verify_rounds_by_active"] == {"1": 9, "2": 6, "3": 3}
    assert stats.snapshot(app)["dspark"]["verify_rounds_by_active"]["3"] == 4
    assert "accepted_by_active" not in reading["dspark"]
    assert "bypass_width" not in reading["dspark"] and "bypass_rounds" not in reading["dspark"]
    app.engine.scheduler.decoder.accepted_by_active = [[], [1, 0, 2, 0, 0, 5], [0, 1, 0, 0, 3]]
    assert stats.snapshot(app)["dspark"]["accepted_by_active"] == {"1": [1, 0, 2, 0, 0, 5], "2": [0, 1, 0, 0, 3]}
    decoder = app.engine.scheduler.decoder
    decoder.draft_bypass_width, decoder.draft_bypass_rounds = 8, 2
    bypass = stats.snapshot(app)["dspark"]
    assert bypass["bypass_width"] == 8 and bypass["bypass_rounds"] == 2
    assert "admitted_full" not in bypass
    decoder.draft_counts = {"admitted_full": 5, "admitted_partial_window": 2, "admitted_undrafted": 1,
                            "ordinary_lane_rounds": 40, "window_restarts": 3}
    reading = stats.snapshot(app)["dspark"]
    decoder.draft_counts["window_restarts"] += 1                   # a snapshot keeps its own values
    assert reading["admitted_partial_window"] == 2 and reading["ordinary_lane_rounds"] == 40
    assert reading["window_restarts"] == 3


def test_a_metrics_scrape_reads_only_the_sections_it_renders(tmp_path, monkeypatch):
    app = concurrent_app(tmp_path)
    app.engine.capacity_plan = {"policy": "fixed", "lanes": [1, 2]}
    app.engine.scheduler.decoder.verify_rounds_by_active = [0, 9]
    app.engine.expert_balance_stats = lambda: {"epoch": 3}
    full = stats.snapshot(app)
    assert full["capacity_plan"] == app.engine.capacity_plan and full["capacity_plan"] is not app.engine.capacity_plan
    assert full["dspark"] and full["expert_balance"] == {"epoch": 3}
    text = metrics.render(app)
    app.engine.expert_balance_stats = lambda: pytest.fail("a scrape built the expert-balance report")
    monkeypatch.setattr(stats.runtime, "snapshot", lambda _app: pytest.fail("a scrape read the runtime section"))
    scrape = stats.snapshot(app, scrape=True)
    assert scrape["capacity_plan"] is None and not {"dspark", "expert_balance", "runtime", "host_payload"} & set(scrape)
    for section in ("server", "model", "limits", "load", "kv", "prefix_cache", "totals"):
        assert scrape[section] == full[section], section
    assert metrics.render(app) == text


def test_a_concurrent_engine_s_load_memory_and_prefix_cache(tmp_path):
    app = concurrent_app(tmp_path)
    body = stats.snapshot(app)
    assert body["limits"]["lanes"] == 4 and body["limits"]["prefix_cache_entries"] == 8
    assert body["model"]["kv_dtype"] == "rotorquant8-norm" and body["model"]["mtp_drafts"] == 4
    assert body["load"]["lanes"] == {"decode": 1, "prefill": 1, "memory_wait": 1}
    assert (body["load"]["requests_running"], body["load"]["requests_waiting"]) == (3, 2)   # queued + held
    assert body["load"]["held_for_memory"] is True and body["load"]["stream_tokens"] == [30, 10, 50]
    assert body["kv"]["usage_ratio"] == 0.4 and body["prefix_cache"]["tokens"] == 70
    assert (body["totals"]["memory_waits"], body["totals"]["memory_stops"], body["totals"]["preemptions"]) == (5, 1, 2)
    text = metrics.render(app)
    types = prometheus_families(text)
    for name, kind in (("kv_cache_usage_perc", "gauge"), ("kv_memory_budget_bytes", "gauge"),
                       ("kv_memory_held_bytes", "gauge"), ("kv_memory_active_bytes", "gauge"),
                       ("prefix_cache_entries", "gauge"), ("prefix_cache_capacity", "gauge"),
                       ("prefix_cache_tokens", "gauge"), ("prefix_cache_queries_total", "counter"),
                       ("prefix_cache_hits_total", "counter"), ("lanes", "gauge"), ("lanes_max", "gauge"),
                       ("requests_held_for_memory", "gauge"), ("memory_waits_total", "counter"),
                       ("memory_stops_total", "counter"), ("num_preemptions_total", "counter"),
                       ("request_success_total", "counter"), ("client_disconnections_total", "counter"),
                       ("request_queue_time_seconds", "histogram"), ("request_prefill_time_seconds", "histogram"),
                       ("request_time_per_output_token_seconds", "histogram"), ("process_start_time_seconds", "gauge"),
                       ("build_info", "gauge")):
        assert types.get(metrics.PREFIX + name) == kind, name
    assert f"{metrics.PREFIX}kv_cache_usage_perc 0.4\n" in text          # vLLM's meaning: one unlabeled fraction
    assert f'{metrics.PREFIX}lanes{{phase="memory_wait"}} 1' in text
    build_info, = (line for line in text.splitlines() if line.startswith(metrics.PREFIX + "build_info{"))
    assert build_info.endswith("} 1")
    pairs = re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', build_info)
    labels = {key: json.loads('"' + value + '"') for key, value in pairs}
    expected = {"version": body["server"]["version"], "backend": "cuda", "instance": stats.INSTANCE_ID,
                "model": "fake-cuda", "kv_dtype": "rotorquant8-norm", "mtp_drafts": "4", "lanes": "4"}
    revision = os.environ.get(stats.SOURCE_REVISION_ENV) or None
    assert body["server"]["source_revision"] == revision
    if revision is not None:
        expected["source_revision"] = revision
    assert len(pairs) == len(labels)                    # duplicate labels are invalid exposition
    assert labels == expected                         # the source label is present exactly when configured
    assert labels["version"] and re.fullmatch(r"[0-9a-f]{32}", labels["instance"])


def test_an_idle_bare_app_still_renders_valid_exposition():
    prometheus_families(metrics.render(SimpleNamespace()))
    prometheus_families(metrics.render(SimpleNamespace(served='x"y\\z')))     # an id needing escapes in build_info


def test_outcomes_count_how_each_request_ended(tmp_path):
    app = app_for(tmp_path)
    with health.of(app).running(3, [1, 2]) as request:
        request.outcome = "length"
    with pytest.raises(RequestCancelled), health.of(app).running(4, []):
        raise RequestCancelled("the client left")
    with pytest.raises(RuntimeError), health.of(app).running(5, [9]):
        raise RuntimeError("the engine failed")
    totals = stats.snapshot(app)["totals"]
    assert totals["requests"] == 3 and totals["finished"]["length"] == 1
    assert (totals["cancelled"], totals["failed"]) == (1, 1) and totals["prompt_tokens"] == 12
    text = metrics.render(app)
    assert f"{metrics.PREFIX}client_disconnections_total 1" in text
    assert f'{metrics.PREFIX}request_success_total{{finished_reason="error"}} 1' in text


def test_a_cuda_request_whose_client_left_while_it_waited_is_an_abort(tmp_path):
    app = app_for(tmp_path)
    with pytest.raises(RequestCancelled):
        app.run({"messages": HI, "max_tokens": 4}, True, lambda delta: True, cancelled=lambda: True)
    assert stats.snapshot(app)["totals"]["cancelled"] == 1 and not app.engine.calls


class Timed:
    """An engine that reports its own timings, a lane engine's."""

    eos = (0,)

    def __init__(self, tokens=4):
        self.tokens = tokens

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True):
        on_tokens([ord("a")])
        time.sleep(0.02)
        on_tokens([ord("b")] * (self.tokens - 2) + [0])
        return {"prefill_s": 0.01, "decode_s": 0.5, "rounds": 2, "drafted": 3, "accepted": 1, "cached": 0,
                "queue_s": 0.25}


def test_the_reply_block_names_the_request_and_times_it_from_arrival(tmp_path, capsys):
    app = app_for(tmp_path)
    app.engine = Timed(tokens=4)
    prepare = app.prepare

    def slow_prepare(body, chat):
        time.sleep(0.1)                     # template, tokens and images: before the old clocks started
        return prepare(body, chat)

    app.prepare = slow_prepare
    with http_server(app) as port:
        status, headers, text = exchange(port, "POST", "/v1/chat/completions", {"messages": HI, "max_tokens": 8},
                                         {"X-Client-Request-Id": "harness-turn-7"})
        block = json.loads(text)["providerone"]
        streamed = exchange(port, "POST", "/v1/chat/completions",
                            {"messages": HI, "max_tokens": 8, "stream": True,
                             "stream_options": {"include_usage": True}})[2]
    assert status == 200 and headers["x-request-id"] == block["request_id"] == "harness-turn-7"
    assert block["stats_version"] == 3 and block["prepare_s"] >= 0.1
    assert block["ttft_s"] >= block["prepare_s"]                     # from arrival, preparation included (F4)
    assert block["queue_s"] >= 0.25                                   # the engine's queue, plus any turn wait
    assert block["decode_tps"] == round(3 / 0.5, 2)                   # tokens after the first over decode_s
    assert "done harness-turn-7 " in capsys.readouterr().out          # the server's done line names it too
    events = frames(streamed)
    finish, usage_frame = events[-2], events[-1]
    assert usage_frame["choices"] == [] and usage_frame["usage"] is not None
    assert usage_frame["providerone"] == finish["providerone"] and finish["usage"] is None   # F3: on the usage frame
    snapshot = stats.snapshot(app)["totals"]
    assert snapshot["prefill_seconds"] == 0.02 and snapshot["decode_seconds"] == 1.0 and snapshot["rounds"] == 4


def test_a_reply_without_tokens_or_decode_time_leaves_those_timings_out(tmp_path):
    app = app_for(tmp_path)

    class Silent:
        eos = (0,)

        def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True):
            return {}

    app.engine = Silent()
    result = app.run({"messages": HI, "max_tokens": 4}, True, lambda delta: True)
    block = result["stats"]
    assert "ttft_s" not in block and "decode_tps" not in block and block["request_id"].startswith("req-")
    assert set(block) >= {"stats_version", "request_id", "queue_s", "prepare_s", "token_sha"}


# -- llama.cpp's prompt_progress (opt-in ``return_progress``) -------------------------------------------------------


def harness_accepts(events):
    """Harness's llama.cpp-dialect checks (OpenAiChatStreamParser.ParsePromptProgress and its frame rules)."""

    previous = None
    for event in events:
        progress = event.get("prompt_progress")
        if progress is None:
            continue
        choice, = event["choices"]
        delta = choice["delta"]
        assert choice["index"] == 0 and choice["finish_reason"] is None and delta.get("role") == "assistant"
        assert all(delta.get(key) is None for key in ("content", "reasoning_content", "reasoning"))
        assert "tool_calls" not in delta
        for key in ("total", "cache", "processed"):
            assert isinstance(progress[key], int) and progress[key] >= 0
        assert isinstance(progress["time_ms"], (int, float)) and progress["time_ms"] >= 0
        assert progress["cache"] <= progress["processed"] <= progress["total"]
        if previous is not None:
            assert progress["total"] == previous["total"]
            assert all(progress[key] >= previous[key] for key in ("cache", "processed", "time_ms"))
        previous = progress
    return previous


class Prefilling:
    """A concurrent engine that reports its prompt's prefill as it goes, as Flash Next's scheduler does."""

    eos = (0,)
    concurrent = True

    def __init__(self):
        self.progressed = []

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True, progress=None):
        self.progressed.append(progress is not None)
        if progress is not None:
            total = len(prompt)
            for step, processed in enumerate((min(2, total), min(5, total), total), start=1):
                if progress(total, min(2, total), processed, step * 10.0):
                    return {}
        on_tokens([ord("o"), ord("k"), 0])
        return {}


@pytest.mark.parametrize("chat", [True, False])
def test_return_progress_streams_llamacpp_prompt_progress_before_the_reply(tmp_path, chat):
    app = app_for(tmp_path)
    app.engine = Prefilling()
    body = {"messages": HI} if chat else {"prompt": "Hi"}
    with http_server(app) as port:
        status, _, text = exchange(port, "POST", "/v1/chat/completions" if chat else "/v1/completions",
                                   {**body, "max_tokens": 8, "stream": True, "return_progress": True,
                                    "stream_options": {"include_usage": True}})
        plain = exchange(port, "POST", "/v1/chat/completions", {"messages": HI, "max_tokens": 8, "stream": True})[2]
        unasked = exchange(port, "POST", "/v1/chat/completions",
                           {"messages": HI, "max_tokens": 8, "return_progress": True})[0]
        malformed = exchange(port, "POST", "/v1/chat/completions",
                             {"messages": HI, "max_tokens": 8, "stream": True, "return_progress": "yes"})[0]
    events = frames(text)
    marked = [i for i, event in enumerate(events) if "prompt_progress" in event]
    assert status == 200 and len(marked) == 3
    if chat:
        last = harness_accepts(events)
        assert last["processed"] == last["total"] and last["cache"] == 2
        first_text = next(i for i, e in enumerate(events) if e["choices"] and e["choices"][0]["delta"].get("content"))
    else:
        assert all(events[i]["choices"][0]["text"] == "" for i in marked)
        first_text = next(i for i, e in enumerate(events) if e["choices"] and e["choices"][0].get("text"))
    assert max(marked) < first_text
    statuses = [events[i]["prompt_progress"] for i in marked]
    for state in statuses:
        assert all(type(state[key]) is int for key in ("total", "cache", "processed"))
        assert 0 <= state["cache"] <= state["processed"] <= state["total"]
        assert state["time_ms"] >= 0
    assert all(state["total"] == statuses[0]["total"] for state in statuses)
    assert all(all(after[key] >= before[key] for key in ("cache", "processed", "time_ms"))
               for before, after in zip(statuses, statuses[1:]))
    assert statuses[-1]["processed"] == statuses[-1]["total"]
    assert all(events[i]["usage"] is None for i in marked)
    assert "prompt_progress" not in plain and unasked == 200 and malformed == 400
    # Internal supported callbacks also poll disconnects/keepalive; only the
    # requested writer emits SSE progress, as checked above.
    assert app.engine.progressed == [True, True, True]


def test_an_engine_without_progress_sends_no_progress_frames(tmp_path):
    app = app_for(tmp_path)                 # a serial engine: no progress parameter
    with http_server(app) as port:
        text = exchange(port, "POST", "/v1/chat/completions",
                        {"messages": HI, "max_tokens": 8, "stream": True, "return_progress": True})[2]
    assert "prompt_progress" not in text and frames(text)[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("slow", [False, True], ids=["normal-consumer", "stalled-consumer"])
def test_the_scheduler_reports_admission_and_each_reported_pass(slow):
    from providerone.cleanup import finish
    from providerone.cuda.scheduler import Scheduler

    class Passes:
        """Fills a prompt 3 rows a round, reporting each pass, then decodes one token."""

        def __init__(self):
            self.streams, self.filling = {}, []
            self.published = []
            self.first_heard, self.completed = threading.Event(), threading.Event()

        def live(self):
            return len(self.streams) + len(self.filling)

        def admit(self, s):
            s.cached, s.rows = 1, 1
            on_fill = s.on_fill
            def publish(rows):
                self.published.append((len(s.prompt), s.cached, rows))
                on_fill(rows)
            s.on_fill = publish
            self.filling.append(s)

        def round(self):
            done = []
            for s in list(self.filling):
                if slow and s.rows == 1:
                    if not self.first_heard.wait(5):
                        raise AssertionError("admission status was not consumed before later publications")
                s.rows = min(len(s.prompt), s.rows + 3)
                if s.on_fill is not None:
                    s.on_fill(s.rows)
                if s.rows == len(s.prompt):
                    self.filling.remove(s)
                    s.take([7], eos=(7,))
                    self.completed.set()
                    done.append(s)
            return done

        def cancel(self, streams):
            return []

        def finish(self, done):
            pass

        def drop(self):
            return []

    decoder = Passes()
    scheduler = Scheduler(decoder, max_streams=2).start()
    heard, out, delivery = [], [], []
    def progress(*values):
        heard.append(values)
        delivery.append(("progress", values[2]))
        if slow and values[2] == 1:
            decoder.first_heard.set()
            if not decoder.completed.wait(5):
                raise AssertionError("coordinator stalled while the caller held its progress callback")
        return False
    def emit(new):
        out.extend(new)
        if new:
            delivery.append(("tokens", tuple(new)))
    try:
        stats_ = scheduler.submit(list(range(8)), 4, None, True, emit, progress=progress)
    finally:
        finish([scheduler.close])
    published = [(8, 1, 1), (8, 1, 4), (8, 1, 7), (8, 1, 8)]
    assert decoder.published == published
    observed = [(total, cached, rows) for total, cached, rows, _ in heard]
    assert observed and observed[-1] == published[-1]
    assert all(value in published for value in observed)
    assert all(after[2] >= before[2] and after[3] >= before[3] for before, after in zip(heard, heard[1:]))
    assert all(total == 8 and cache == 1 and cache <= rows <= total and ms >= 0 for total, cache, rows, ms in heard)
    assert delivery[-1] == ("tokens", (7,)) and delivery[-2] == ("progress", 8)
    if slow:
        assert observed == [published[0], published[-1]]
    assert out == [7] and stats_["queue_s"] >= 0


def test_a_replayed_stream_sums_its_queue_time():
    from providerone.cuda.streams import Stream

    first = Stream([1, 2], 4, None)
    first.queue_s = 0.5
    again = first.continued()
    again.queue_s = 0.25
    assert again.stats()["queue_s"] == 0.75 and again.on_fill is None      # a replay reports no progress


def test_keeping_a_prefix_publishes_a_new_list():
    """A /stats scrape on another thread reads ``kept`` whole: a store publishes a new list, never mutates it."""
    from providerone.families.qwen4_exp.cuda import prefixes
    from providerone.families.qwen4_exp.cuda.prefix_index import PrefixIndex

    slot_a, slot_b = object(), object()
    owner = SimpleNamespace(prefix_index=PrefixIndex(), keep=4, free=[], _busy=set,
                            kept=[([1, 2, 3], slot_a, None, None)])
    before = owner.kept
    prefixes.remember(owner, [1], slot_b, None, None)
    assert owner.kept is not before and before == [([1, 2, 3], slot_a, None, None)]
    assert [k[0] for k in owner.kept] == [[1, 2, 3], [1]]


def test_a_scrape_stays_the_same_size_however_many_requests_finished(tmp_path):
    """The O(1) contract (owner bound 2026-10-15): nothing a scrape reads or writes grows with traffic."""

    app = concurrent_app(tmp_path)
    sizes = []
    for _ in range(2):
        for _ in range(500):
            metrics.of(app).add(prompt=10, generation=5, decode=0.1, latency=0.2, ttft=0.05, queue=0.01, prefill=0.02,
                         outcome="stop")
        sizes.append((len(json.dumps(stats.snapshot(app))), len(metrics.render(app).splitlines())))
    assert sizes[0][1] == sizes[1][1] and abs(sizes[0][0] - sizes[1][0]) < 64 and sizes[1][0] < 4096


def test_in_flight_counts_requests_waiting_for_a_one_at_a_time_turn(tmp_path):
    app = app_for(tmp_path)                   # no concurrent scheduler: requests take turns
    app.turns = SimpleNamespace(parked=2)
    with health.of(app).running(3, []):
        load = stats.snapshot(app)["load"]
    assert (load["requests_running"], load["requests_waiting"], load["requests_in_flight"]) == (1, 2, 3)


def test_serial_turn_wait_and_engine_queue_reach_the_same_reply_and_totals(tmp_path, monkeypatch):
    """Server-owned waits must be folded before Health ends the request, beside the engine's own queue time."""
    from providerone.cuda import server

    app = app_for(tmp_path)
    body = {"messages": HI, "max_tokens": 8}
    prepared = app.prepare(body, True)
    clock = [100.0]
    monkeypatch.setattr(server.time, "perf_counter", lambda: clock[0])

    class Turns:
        def take(self, background, cancelled=None):
            clock[0] += 0.125

        def give(self):
            pass

    app.turns = Turns()
    generate = app.engine.generate
    app.engine.generate = lambda *a, **kw: {**(generate(*a, **kw) or {}), "queue_s": 0.25}
    result = app.run(body, True, lambda delta: True, prepared=prepared)
    reading = metrics.counters_now(app)
    assert result["stats"]["queue_s"] == 0.375
    assert reading.queue_s == reading.queue.total == result["stats"]["queue_s"]
    assert reading.queue.n == reading.requests == 1


def test_admission_wait_is_queue_time_and_preparation_is_reported_separately(tmp_path, monkeypatch):
    from providerone.cuda import server

    app = app_for(tmp_path)
    clock = [100.0]
    monkeypatch.setattr(server.time, "perf_counter", lambda: clock[0])
    prepare = app.prepare

    def preparing(body, chat):
        clock[0] += 0.125
        return prepare(body, chat)

    app.prepare = preparing
    result = app.run({"messages": HI, "max_tokens": 8}, True, lambda delta: True, arrived=99.625)
    totals = stats.snapshot(app)["totals"]
    assert result["stats"]["prepare_s"] == 0.125
    assert totals["queue_seconds"] == result["stats"]["queue_s"] == 0.375
    assert metrics.counters_now(app).queue.total == 0.375


def test_a_cancelled_serial_wait_is_counted_without_releasing_another_requests_turn(tmp_path, monkeypatch):
    from providerone.cuda.turns import Turns

    app = app_for(tmp_path)
    turns = app.turns = Turns()
    turns.take(False)                         # another request owns the engine for this whole test
    waiting, cancelled = threading.Event(), threading.Event()
    failures, released = [], []
    real_wait, real_give = turns.cv.wait, turns.give

    def wait(timeout=None):
        waiting.set()
        return real_wait(timeout)

    def give():
        released.append(True)
        real_give()

    monkeypatch.setattr(turns.cv, "wait", wait)
    monkeypatch.setattr(turns, "give", give)

    def run():
        try:
            app.run({"messages": HI, "max_tokens": 8}, True, lambda delta: True, cancelled=cancelled.is_set)
        except BaseException as exc:
            failures.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert waiting.wait(5), "the request did not reach the engine's condition wait"
        cancelled.set()
        with turns.cv:
            turns.cv.notify_all()             # wake for cancellation, without giving up the actual owner's turn
        worker.join(5)
        assert not worker.is_alive()
        assert len(failures) == 1 and isinstance(failures[0], RequestCancelled)
        totals = stats.snapshot(app)["totals"]
        assert totals["requests"] == totals["cancelled"] == 1
        assert totals["queue_seconds"] >= 0 and metrics.counters_now(app).queue.n == 1
        assert not app.engine.calls and not released and turns.busy
        assert turns.parked == turns.waiting == 0
    finally:
        cancelled.set()
        real_give()
        worker.join(5)


def test_cancelling_a_yielded_background_request_keeps_the_foreground_turn(tmp_path, monkeypatch):
    """Once a background run gives its turn away, cancellation cannot release the foreground owner's turn."""
    from providerone.cuda import server

    app = app_for(tmp_path)
    clock = [100.0]
    monkeypatch.setattr(server.time, "perf_counter", lambda: clock[0])

    class Turns:
        owner = None
        takes = 0
        gives = 0

        def take(self, background, cancelled=None):
            assert background
            self.takes += 1
            if self.takes == 1:
                assert self.owner is None
                self.owner = "background"
                clock[0] += 0.125
            else:
                assert self.owner == "foreground"
                clock[0] += 0.5
                raise RequestCancelled("the background client left while the foreground request ran")

        def wanted(self):
            return True

        def give(self):
            self.gives += 1
            assert self.owner == "background", "released another request's turn"
            self.owner = "foreground"         # a queued foreground request immediately takes the released turn

    turns = app.turns = Turns()
    with pytest.raises(RequestCancelled):
        app.run({"messages": HI, "max_tokens": 64, "priority": "background"}, True, lambda delta: True)
    assert (turns.takes, turns.gives, turns.owner) == (2, 1, "foreground")
    assert len(app.engine.calls) == 1
    totals = stats.snapshot(app)["totals"]
    assert totals["requests"] == totals["cancelled"] == 1
    assert totals["queue_seconds"] == metrics.counters_now(app).queue.total == 0.625


def test_repeated_lane_yields_sum_decode_segments_and_preserve_prior_counters(monkeypatch):
    from providerone.cuda import scheduler as scheduling
    from providerone.cuda.streams import Stream

    clock = [102.0]                          # decode segments run from each one's first token taken (first_taken)
    monkeypatch.setattr(scheduling.time, "perf_counter", lambda: clock[0])
    prior = Stream([1], 8, first_taken=90.0, finished=91.0, queue_s=0.125, prefill_s=0.125,
                   rounds=1, drafted=2, accepted=1, min_rows=2)
    first = Stream([1], 8, background=True, out=[2], first_taken=100.0, queue_s=0.25, prefill_s=0.25,
                   rounds=2, drafted=3, accepted=1, min_rows=3, carry=prior.stats())

    class Decoder:
        def __init__(self):
            self.streams = {0: first}

        def live(self):
            return len(self.streams)

        def finish(self, streams):
            for stream in streams:
                assert stream.finished == clock[0]       # publication must follow this segment's closing clock
                self.streams.pop(stream.sid)

    decoder = Decoder()
    scheduler = scheduling.Scheduler(decoder, max_streams=1)
    box = object()
    scheduler.boxes[id(first)] = box
    foreground = (Stream([9], 1), object())
    scheduler.waiting.put(foreground)

    def yield_lane():
        scheduler._yield()
        assert scheduler.waiting.get_nowait() == foreground
        continued, owner = scheduler.waiting.get_nowait()
        assert owner is box and not scheduler.boxes and not decoder.streams
        scheduler.waiting.put(foreground)
        return continued

    second = yield_lane()
    assert second.carry["decode_s"] == 3.0 and second.carry["queue_s"] == 0.375
    second.first_taken, second.queue_s, second.prefill_s = 103.0, 0.5, 0.375
    assert second.prompt == [1, 2] and second.count == 7     # it continues after the token already sent
    second.take([3])
    second.rounds, second.drafted, second.accepted, second.min_rows = 3, 4, 2, 4
    decoder.streams[second.sid] = second
    scheduler.boxes[id(second)] = box
    clock[0] = 106.0
    third = yield_lane()
    assert third.carry["decode_s"] == 6.0 and third.carry["queue_s"] == 0.875
    third.first_taken, third.finished, third.queue_s, third.prefill_s = 108.0, 112.0, 0.125, 0.5
    third.rounds, third.drafted, third.accepted, third.min_rows = 4, 6, 4, 5
    combined = third.stats()
    assert {key: combined[key] for key in ("decode_s", "queue_s", "prefill_s", "rounds", "drafted", "accepted",
                                           "min_rows")} == {
        "decode_s": 10.0, "queue_s": 1.0, "prefill_s": 1.25, "rounds": 10, "drafted": 15, "accepted": 8,
        "min_rows": 2}
    assert scheduler.yields == 2


def documented_fields():
    """docs/api.md's /stats table, its shorthand expanded: ``.x`` continues the previous field's section and
    ``{a,b}`` lists siblings."""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "docs" / "api.md").read_text()
    table = text.split("\n## Statistics\n", 1)[1].split("\n## ", 1)[0]
    fields, last = set(), ""
    for line in table.splitlines():
        if not line.startswith("| `"):
            continue
        for name in re.findall(r"`([^`]+)`", line.split("|")[1]):
            name = last.rsplit(".", 1)[0] + name if name.startswith(".") else name
            last = name
            head, _, siblings = name.partition("{")
            fields.update([head + part for part in siblings.rstrip("}").split(",")] if siblings else [name])
    return fields


def field_paths(value, prefix=""):
    """{dotted path: value} of every field of a /stats body, sections and their fields alike."""

    found = {}
    for key, item in value.items():
        found[prefix + key] = item
        if isinstance(item, dict):
            found.update(field_paths(item, prefix + key + "."))
    return found


def test_the_api_reference_documents_every_stats_field_and_no_other(tmp_path, request):
    concurrent = concurrent_app(tmp_path)
    cuda = field_paths(stats.snapshot(concurrent))     # kv and prefix_cache filled (usage's keys)
    from providerone.families.qwen4_exp.cuda.adaptive_controller import AdaptiveController

    decoder = concurrent.engine.scheduler.decoder
    decoder.controller = AdaptiveController(slots=4, row_budget=16, proposal_limit=3, prefill_tokens=512)
    for stream in [*decoder.streams.values(), *decoder.filling]:
        stream.st = object()
    adaptive = field_paths(stats.snapshot(concurrent))
    from providerone.families.gemma4.cuda.engine import Gemma4Engine
    native = Gemma4Engine.__new__(Gemma4Engine)
    from test_gemma_prefix_archive import archive
    _, native._prefix_archive = archive()  # real CPU archive schema, no model or CUDA
    request.addfinalizer(native._prefix_archive.close)
    native.context_window = 262144
    serial = app_for(tmp_path)
    serial.engine.prefix_cache_stats = native.prefix_cache_stats
    gemma = field_paths(stats.snapshot(serial))
    deepseek = concurrent_app(tmp_path)
    deepseek.model_dir = tmp_path / "deepseek"
    deepseek.model_dir.mkdir()
    (deepseek.model_dir / "config.json").write_text('{"model_type":"deepseek_v41"}')
    deepseek.engine.kv_pair = None
    deepseek.engine.model_kv_dtype = "rotorquant-iso64-norm4-h64"
    deepseek.engine.yarn_factor = 2.0
    deepseek.engine.expert_tensor_parallel_size = 2
    from providerone.cuda.prompt_reuse import PromptReuse
    deepseek._prompt_reuse = PromptReuse()      # App.__init__ makes it (this fixture bypasses __init__)
    from providerone.cuda.reply_audit import ReplyAudit
    deepseek._reply_audit = ReplyAudit(None)
    from providerone.vision.images import ImageCache
    deepseek.vision = SimpleNamespace(image_cache=ImageCache(1))      # --vision's frontend
    from providerone.server.gc_pauses import GcPauses
    deepseek.gc_pauses = GcPauses()             # the CLI attaches it on the serving rank
    from providerone.companions.worker import EMBED, RERANK, Work
    deepseek.companions = SimpleNamespace(work=Work(SimpleNamespace(parts=(EMBED, RERANK), run=None)))    # both models
    reading = Decoder().usage()                 # DeepSeek-V4.1's shared-pool token figures (``Decoder.usage``)
    reading["kv"].update(pool_tokens=100, reserved_tokens=40, context_tokens=30, prefix_cache_tokens=20,
                         free_tokens=40, available_tokens=60, max_request_tokens=60, pauses=0,
                         memory={"graph_measured_bytes": 1, "draft_graph_measured_bytes": 2,
                                 "startup_spare_bytes": 3,
                                 "device_free_min_bytes": 4})
    deepseek.engine.scheduler.decoder.usage = lambda: reading
    deepseek_stats = stats.snapshot(deepseek)
    assert (deepseek_stats["model"]["kv_dtype"], deepseek_stats["model"]["yarn_factor"]) == ("rotorquant-iso64-norm4-h64", 2.0)
    assert deepseek_stats["model"]["expert_tensor_parallel_size"] == 2
    documented = documented_fields()
    observed = set(cuda) | set(adaptive) | set(gemma) | set(field_paths(deepseek_stats))
    assert documented <= observed, documented - observed
    assert "runtime" not in cuda and "runtime" in adaptive
    for path in (*cuda, *adaptive, *gemma):  # capability sections retain the same documentation oracle
        assert any(path == name or path.startswith(name + ".") or name.startswith(path + ".")
                   for name in documented), f"/stats field {path} is not in docs/api.md"


def test_gc_pauses_are_timed_by_generation_logged_when_slow_and_scraped(tmp_path):
    import gc

    from providerone.server.gc_pauses import GcPauses

    now, logged = [0.0], []
    pauses = GcPauses(clock=lambda: now[0], log=logged.append)
    pauses._callback("stop", {"generation": 0})                 # installed mid-collection: not counted
    for generation, seconds, collected in ((0, 0.002, 5), (2, 0.25, 70000), (0, 0.004, 1), (1, 0.01, 0)):
        pauses._callback("start", {"generation": generation})
        now[0] += seconds
        pauses._callback("stop", {"generation": generation, "collected": collected, "uncollectable": 0})
    record = pauses.record()
    assert record["collections"] == 4 and record["slow"] == 1 and record["recent_samples"] == 4
    assert record["max_seconds"] == 0.25 and record["recent_p99_seconds"] == 0.25
    assert abs(record["seconds_total"] - 0.266) < 1e-9
    assert record["by_generation"]["0"] == {"collections": 2, "seconds_total": 0.006, "max_seconds": 0.004}
    assert logged == ["[providerone] GC pause 0.250 s: generation 2, collected 70000, uncollectable 0"]
    app = app_for(tmp_path)
    app.gc_pauses = pauses
    assert stats.snapshot(app)["gc"] == stats.snapshot(app, scrape=True)["gc"] == record
    text = metrics.render(app)
    assert 'providerone:gc_collections_total{generation="2"} 1' in text
    assert 'providerone:gc_pause_max_seconds{generation="2"} 0.25' in text
    assert "providerone:gc_pause_recent_p99_seconds 0.25" in text
    live = GcPauses(log=logged.append).install()
    try:
        gc.collect()
        assert live.record()["by_generation"]["2"]["collections"] >= 1
    finally:
        live.close()
    assert live._callback not in gc.callbacks
    follower = GcPauses(clock=lambda: now[0], log=logged.append, label="rank 3 ")   # a follower's own log line
    follower._callback("start", {"generation": 1})
    now[0] += 0.5
    follower._callback("stop", {"generation": 1, "collected": 2, "uncollectable": 0})
    assert logged[-1] == "[providerone] rank 3 GC pause 0.500 s: generation 1, collected 2, uncollectable 0"


def test_startup_freeze_moves_the_startup_heap_out_of_later_collections():
    """``freeze_startup`` (every serving rank, after startup): startup's survivors go to the permanent generation
    (``/stats`` ``gc.frozen_objects``), so a later full collection no longer walks them."""
    import gc

    from providerone.server.gc_pauses import GcPauses, freeze_startup

    held = [[i] for i in range(50_000)]                      # startup state that lives until exit
    try:
        freeze_startup()
        frozen = gc.get_freeze_count()
        assert frozen >= len(held) and GcPauses().record()["frozen_objects"] == frozen
        gc.collect()
        assert gc.get_freeze_count() == frozen               # a collection leaves the frozen generation alone
    finally:
        gc.unfreeze()
    assert GcPauses().record()["frozen_objects"] == 0
