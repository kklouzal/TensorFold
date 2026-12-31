"""GET /stats and /v1/stats: one JSON snapshot of the server, model, limits, load, KV memory, prefix cache and totals.

Schema ``providerone.stats`` version 1 (docs/api.md lists every field). A field the server
cannot read is null, never a fabricated zero. A scrape reads Python scalars and ``len()``s of the tables the engine's
worker already keeps (a few dozen loads, O(lanes) and O(kept prefix points)); it makes no GPU call, takes no engine
lock and adds no work to a round. Each reading is taken on its own, as /metrics' are: the snapshot is not atomic
across sections, and its load and memory readings are advisory, never an admission promise.

A table the worker changes in place (a decoder's ``streams`` dict, its ``filling`` list) is copied whole by one
``list()`` call before anything iterates it: under CPython's GIL (the CUDA image's 3.15 default build) that copy is one
C loop no other thread interleaves with, so a scrape never iterates a table mid-change. Lists the worker replaces
rather than changes (``kept``) are read as published.

The process's identity is fixed when this module first loads (before the model): ``INSTANCE_ID`` and the start time
name the serving process, whose prefix cache and counters a restart empties.
"""

from __future__ import annotations

import hashlib
import json

from providerone.server import json_output
from copy import deepcopy
import os
import time
import uuid
from pathlib import Path
from typing import Any

from providerone import __version__
from providerone.server import metrics, runtime

SCHEMA_VERSION = 1
INSTANCE_ID = uuid.uuid4().hex
STARTED_UNIX_S = time.time()            # wall clock, for display and Prometheus's process_start_time_seconds
STARTED_MONOTONIC = time.monotonic()    # uptime runs on the monotonic clock
SOURCE_REVISION_ENV = "PROVIDERONE_SOURCE_REVISION"      # the container build's source commit (a label: not a proof)
ROUTES = ("/stats", "/v1/stats")


def snapshot(app: Any, *, server: Any = None, reading: metrics.Metrics | metrics.StatsReading | None = None,
             scrape: bool = False) -> dict[str, Any]:
    """The /stats body. ``reading`` is a scrape's copy of the counters (``metrics.counters_now``), else one is taken.
    ``scrape``: only the sections /metrics renders (``metrics.render``): no ``capacity_plan`` copy (null), and no
    runtime, DSpark, expert-balance or host-payload sections."""

    if reading is None:
        reading = metrics.counters_now(app, stats_only=True)
    fixed = _fixed(app)
    credit = None
    if getattr(app, "host_payload_pool", None) is not None:
        from .host_payload import current
        owner = current()
        if owner is not None and owner.pool is not app.host_payload_pool:
            raise ValueError("HTTP stats belong to a different host payload pool")
        credit = None if owner is None else owner.snapshot
        if credit is not None:
            credit(fixed)
    engine = getattr(app, "engine", None)
    plan = None if scrape else getattr(engine, "capacity_plan", None)
    if credit is not None and not scrape:
        credit(plan)  # Immutable published model plan, before its first copy.
    sched = getattr(engine, "scheduler", None) if engine is not None else None     # a CUDA concurrent engine's
    decoder = getattr(sched, "decoder", None) if sched is not None else None
    usage = decoder.usage() if callable(getattr(decoder, "usage", None)) else None
    running, waiting = metrics.requests_now(app)
    if decoder is not None:
        streams = list(getattr(decoder, "streams", {}).values())
        held = sum(1 for s in streams if getattr(s, "waiting", False))
        # Decoders whose streams sit out rounds mark them waiting; a scheduler that holds requests before
        # admission (reservation at admit) counts its memory-blocked queue instead.
        queued = sched.memory_waiting() if callable(getattr(sched, "memory_waiting", None)) else 0
        lanes = {"decode": len(streams) - held, "prefill": len(getattr(decoder, "filling", ()) or ()),
                 "memory_wait": held + queued}
    else:
        lanes = None
    transport = server.connection_snapshot() if server is not None and hasattr(server, "connection_snapshot") else None
    cuda = engine is not None
    limits = dict(fixed["limits"])
    limits["http_connections"] = transport["limit"] if transport is not None else None
    memory = usage or {}
    prefix_cache = memory.get("prefix_cache")
    prefix_reading = getattr(engine, "prefix_cache_stats", None)
    if prefix_cache is None and callable(prefix_reading):
        prefix_cache = prefix_reading()
        limits["prefix_cache_entries"] = prefix_cache["max_entries"]
    result = {
        "object": "providerone.stats", "schema_version": SCHEMA_VERSION,
        "time": {"unix_s": round(time.time(), 3), "uptime_s": round(time.monotonic() - STARTED_MONOTONIC, 3)},
        "server": fixed["server"], "model": fixed["model"], "limits": limits,
        # CUDA: requests in its run (a concurrent engine's queue included) and those waiting for a one-at-a-time turn
        "load": {"requests_in_flight": reading.live_requests + (waiting if decoder is None else 0) if cuda
                 else running + waiting,
                 "requests_running": running, "requests_waiting": waiting, "lanes": lanes,
                 "held_for_memory": (sched.held_for_memory() if callable(getattr(sched, "held_for_memory", None))
                                     else getattr(sched, "held", None) is not None) if decoder is not None else None,
                 "http_connections_in_use": transport["in_use"] if transport is not None else None,
                 "draining": bool(getattr(getattr(server, "draining", None), "is_set", lambda: False)()),
                 "stream_tokens": metrics.stream_tokens(app)},
        "capacity_plan": deepcopy(plan),
        "kv": memory.get("kv"),
        "prefix_cache": prefix_cache,
        "totals": {"requests": reading.requests,
                   "finished": {reason: reading.outcomes[reason] for reason in ("stop", "length", "tool_calls")},
                   "cancelled": reading.outcomes["abort"], "failed": reading.outcomes["error"],
                   "prompt_tokens": reading.prompt, "cached_prompt_tokens": reading.cached,
                   "generated_tokens": reading.generation,
                   "generated_tokens_live": reading.generation + reading.live_tokens if cuda else None,
                   "queue_seconds": round(reading.queue_s, 6), "prefill_seconds": round(reading.prefill_s, 6),
                   "decode_seconds": round(reading.decode_s, 6), "rounds": reading.rounds,
                   "drafted": reading.drafted, "accepted": reading.accepted,
                   "preemptions": metrics.preemptions(app),
                   "memory_waits": memory.get("memory_waits"), "memory_stops": memory.get("memory_stops")},
    }
    closes = reading.thinking_loop_closes
    # requests may enable the guard when the launch default leaves it off: its counts are kept either way
    result["thinking_loop_guard"] = {"enabled": bool(getattr(app, "thinking_loop_guard", False)),
                                     "closed": sum(closes.values()), "by_rule": dict(closes)}
    if getattr(app, "companions", None) is not None:
        result["companions"] = app.companions.work.snapshot()
    pauses = getattr(app, "gc_pauses", None)
    if pauses is not None:
        result["gc"] = pauses.record()             # rank 0's Python collections (``gc_pauses``)
    if scrape:
        return result
    adaptive = runtime.snapshot(app)
    if adaptive is not None:
        result["runtime"] = adaptive
    verify_rounds = getattr(decoder, "verify_rounds_by_active", None)
    if verify_rounds is not None:
        draft_stats = {"verify_rounds_by_active": {
            str(active): rounds for active, rounds in enumerate(verify_rounds[1:], start=1)
        }}
        accepted = getattr(decoder, "accepted_by_active", None)
        if accepted is not None:
            draft_stats["accepted_by_active"] = {
                str(active): list(counts) for active, counts in enumerate(accepted[1:], start=1)}
        if (counts := getattr(decoder, "draft_counts", None)) is not None:
            draft_stats.update(counts)
        if (detail := getattr(decoder, "draft_detail", None)) is not None:
            draft_stats["detail"] = detail.record()
        if (recorder := getattr(decoder, "draft_record", None)) is not None:
            draft_stats["record"] = recorder.record()
        # DeepSeek-V4.1: steady and fill widths; Gemma 4 SM70: the fill width alone (its steady width is None)
        bypass_width = getattr(decoder, "draft_bypass_width", None)
        fill_width = getattr(decoder, "draft_fill_bypass_width", bypass_width)
        if fill_width is not None:
            draft_stats.update(bypass_width=bypass_width, bypass_rounds=decoder.draft_bypass_rounds,
                               fill_bypass_width=fill_width)
        if credit is not None:
            credit(draft_stats)
        result[getattr(decoder, "draft_stats_key", "dspark")] = draft_stats   # Gemma 4 SM70: dflash
    reuse = getattr(app, "_prompt_reuse", None)
    if reuse is not None:
        result["prompt_reuse"] = reuse.stats()     # chat prompts reused from a /v1/tokenize of the same render
    audit = getattr(app, "_reply_audit", None)
    if audit is not None:
        result["reply_audit"] = audit.stats()      # where prompts stop matching the last turn; invented tool calls
    images = getattr(getattr(app, "vision", None), "image_cache", None)
    if images is not None:
        result["image_cache"] = images.stats()     # inline images whose decoded, resized form was kept
    balance = getattr(engine, "expert_balance_stats", None)
    if balance is not None and (record := balance()) is not None:
        result["expert_balance"] = record
    pool = getattr(app, "host_payload_pool", None)
    if pool is not None:
        # Bounded scalar record: capacity, reserved/high-water bytes, owners and both wait queues.
        record = pool.record()
        if credit is not None:
            credit(record)
        result["host_payload"] = record
    return result


def send(handler: Any, app: Any) -> None:
    """Write the statistics snapshot as JSON."""

    body = snapshot(app, server=getattr(handler, "server", None))
    data = json_output.dumps(handler, body, as_bytes=True)
    try:
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)
    except ConnectionError:                 # the scraper has gone
        handler.close_connection = True


def _fixed(app: Any) -> dict[str, Any]:
    """The sections that never change while the server runs, read once per app (on its first scrape)."""

    counters = metrics.of(app)
    fixed = counters.fixed
    if fixed is None:
        fixed = counters.fixed = _describe(app)       # two first scrapes at once make the same value; either is kept
    return fixed


def _describe(app: Any) -> dict[str, Any]:
    engine = getattr(app, "engine", None)
    cuda = engine is not None
    sched = getattr(engine, "scheduler", None) if cuda else None
    decoder = getattr(sched, "decoder", None) if sched is not None else None
    name = str(getattr(app, "served_name", "") or getattr(app, "served", "") or "")
    ids = list(getattr(app, "model_ids", None) or ([name] if name else []))
    context = getattr(app, "max_model_len", None) if cuda else int(getattr(app, "context_window", 0) or 0) or None
    lanes = getattr(sched, "max_streams", None) if sched is not None else (1 if cuda else None)
    default_max, thinking = getattr(app, "max_tokens", None), getattr(app, "default_thinking", None)
    pair = getattr(engine, "kv_pair", None)
    kv_dtype = getattr(engine, "model_kv_dtype", None)
    if pair is not None and getattr(pair, "key_dtype", None):
        kv_dtype = pair.key_dtype if pair.key_dtype == pair.value_dtype else f"{pair.key_dtype}/{pair.value_dtype}"
    depth = getattr(engine, "depth", None)
    yarn_factor = getattr(engine, "yarn_factor", None)
    positions = {"yarn_factor": yarn_factor} if yarn_factor is not None else {}
    model_type = _model_type(getattr(app, "model_dir", None))
    etp = getattr(engine, "expert_tensor_parallel_size", None)
    partition = {"expert_tensor_parallel_size": etp} if model_type == "deepseek_v41" and etp is not None else {}
    return {
        "server": {"version": __version__, "backend": "cuda" if cuda else None,
                   "instance_id": INSTANCE_ID, "started_unix_s": round(STARTED_UNIX_S, 3),
                   "source_revision": os.environ.get(SOURCE_REVISION_ENV) or None},
        "model": {"id": name or None, "aliases": ids[1:], "model_type": model_type,
                  "context_length": context, "default_max_tokens": default_max,
                  "kv_dtype": kv_dtype, "mtp_drafts": depth if isinstance(depth, int) else None,
                  "vision": getattr(app, "vision", None) is not None,
                  "thinking_default": thinking if isinstance(thinking, bool) else None, **positions, **partition},
        "limits": {"lanes": lanes, "pending_requests": getattr(app, "max_pending_requests", None),
                   # Keep the retired engine-call field nullable in the existing stats schema.
                   "engine_calls": None, "http_connections": None,
                   "prefix_cache_entries": getattr(decoder, "keep", None) if decoder is not None else None},
    }


def _model_type(model_dir: Any) -> str | None:
    """The checkpoint's ``model_type`` (config.json), or None where it has none or cannot be read."""

    if model_dir is None:
        return None
    try:
        config = json.loads((Path(model_dir) / "config.json").read_text())
    except (OSError, ValueError, TypeError):
        return None
    kind = config.get("model_type") if isinstance(config, dict) else None
    return kind if isinstance(kind, str) else None


__all__ = ["INSTANCE_ID", "ROUTES", "SCHEMA_VERSION", "SOURCE_REVISION_ENV", "STARTED_MONOTONIC", "STARTED_UNIX_S",
           "send", "snapshot"]


def token_sha(tokens: list[int]) -> str:
    """A short fingerprint of a reply's token ids: two runs (drafted and
    ``"draft": false`` replies included) match byte for byte iff these match."""

    return hashlib.sha256(",".join(str(int(t)) for t in tokens).encode()).hexdigest()[:12]
