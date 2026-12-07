"""DeepSeek-V4.1 SM70 D-CS feasibility bench: decode graphs replayed on a second CUDA stream, over a second
communicator, while an eager 8192-row prompt chunk runs on the default stream (development tool; no production
change; one model load serves every case).

usage: ds41_overlap_bench.py MODEL_DIR OUT_DIR --corpus TEXT_FILE [--widths 2,8,15] [--reps 3] [--group-units 4]
       [--kv-dtype rotorquant-iso64-norm4-h64] [--yarn-factor 2] [--etp 4] [--hang-s 180]

D-CS (task-artifacts/dcs-20261207/NOTES.md) would keep decoding streams going while a prompt fills by replaying the
decode graphs on a high-priority stream beside the prompt's layer groups, instead of interleaving them on one stream
(today: one decode round per ~160 ms gap, the prompt paused meanwhile). Whether that can beat today's interleaving
depends on how much prompt time a concurrent decode round costs. This bench measures that cost.

Eight rank processes are placed as in tools/ds41_profile.py (CUDA_VISIBLE_DEVICES=r, the RANK_NUMA_EXEC prefix) and
build DS41Engine (serve=False, --parallel 16, 65536 context, RotorQuant Q4 KV, ETP4, graphs on, host prefix tier
off). Rank 0 drives through the control pipes. The bench's own operations (codes >= 910) are handled by a
driver-side ``_run`` wrapper on every rank:

1. setup: an 8192-token corpus prompt fills the source slot (the last slot before the scratch slot); its KV pages,
   window rings, Engram history and C2 partials are copied to decode slots 0..W-1 (``OP_CLONE``/``OP_SAVE``), which
   then continue at position 8192 (the 8K matrix prompts' decode rows; index class 32768 as in production);
2. ``OP_OPEN_B``: every rank opens a second NCCL communicator (its own small-gather LL mailbox and generation state,
   key ``tf_dcs_bench_uid``) and captures decode graphs of each width on it (own graph pool and capture stream).
   During those captures the target's collectives, the engine's communicator, the Engram working rows and the dmv13
   split-K workspace/counters (``Scratch.ws``/``cnt``) are swapped for private ones, so the captured decode graphs
   share no mutable buffer or communicator with the prompt path (NOTES.md audit items 1-6). Device free memory is
   recorded before and after (the second communicator's cost);
3. ``OP_RUN`` (every rank, identical work): prompt chunk alone (P), decode rounds alone (D), or both (PD). The prompt
   chunk is the cold [0, 8192) chunk of the source prompt on the source slot (re-attached, so each run starts from
   an empty slot), launched in groups of ``--group-units`` units (``DS41Engine._step`` with a pause, then
   ``_layers``), at most two groups enqueued ahead (a bounded launch backlog, as a D-CS scheduler would keep it; an
   unbounded enqueue blocks the host in the CUDA launch queue). Decode rounds replay the width's graph on stream B,
   back to back with at most two rounds in flight, each round's token ids and positions advanced on the device
   (the production run-ahead rule: greedy next_ids of the previous replay, position + 1), rank 0 copying the compact
   packet to pinned host memory per round as production does. A host loop alternates the two launch queues on
   every rank. Each communicator sees the same operation sequence on every rank (the prompt's on the default
   communicator, the decode graphs' on the second); the interleaving between the two may differ per rank.
   CUDA events on both streams, relative to one origin event, time the chunk and every round. Stream B is created
   at high priority (``torch.cuda.Stream(priority=-1)``; graph kernels take the launch stream's priority) and, as a
   diagnostic arm, at normal priority.

Per width the sequence is P, D, (PD high, PD normal) x reps, D, P. ``summary.json`` and the printed table give, per
width and priority (rank 0's events; every rank's raw events are in rank-<r>.json):

- r: median solo decode round (ms);  P: mean solo prompt chunk (ms), and its drift between the two solo runs;
- s_d: median co-run round inside the chunk window / r;  co-run round p90 and max (ms);
- eta = (co-run chunk - P) / (n_eff x r): the prompt time one co-running decode round costs, as a fraction of the
  round's own solo time; n_eff = decode rounds overlapping the chunk window (fractional at its edges).
  Today's interleaving costs a full round (eta = 1); D-CS gains only where eta < 1.

Predeclared decision rule (``decide``; high-priority arm, medians over reps; 2026-12-07, before any measurement):
- PROCEED (implement D-CS behind an experiment switch) iff every width has eta <= ETA_PROCEED (0.80) and co-run
  round p90 <= P90_PROCEED_MS (100 ms), and no run hung;
- RULE OUT iff a hang (the watchdog ends a run after --hang-s), or any width >= 8 has eta >= ETA_RULE_OUT (0.95), or
  any width has co-run round p90 > P90_RULE_OUT_MS (160 ms: no stall gain over today's gap);
- otherwise UNCERTAIN (report eta, s_d and the equal-prefill cadence eta x 160 ms to the user).
A run whose two solo chunks differ by more than DRIFT_MAX (1.5%) is flagged; the verdict then holds only if it is
unchanged with P set to either solo value.

Not represented: production's 1M context and graph classes (65536 context; decode rows use the same 32768 class),
the expert placement from the balance state (stock placement, the same in every arm), DSpark (fill bypass width 2
makes rounds during long fills ordinary), sampling (greedy compact packets), host decisions between rounds
(run-ahead rounds only).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time

if __package__:
    from .launch_cuda_tp import RANK_NUMA_EXEC
else:
    from launch_cuda_tp import RANK_NUMA_EXEC

OP_CLONE, OP_SAVE, OP_SETPOS, OP_OPEN_B, OP_RUN, OP_CLOSE_B = 910, 911, 912, 913, 914, 915
PROMPT = 8192                    # the matrix prompts' length: one cold chunk
DECODE_POS = PROMPT              # decode rows continue the cloned 8K context
MAX_ROUNDS = 960                 # decode rounds per run (the decode slots' attached span past DECODE_POS)
SOLO_ROUNDS = 40
SKIP_ROUNDS = 2                  # warm-in rounds of each solo decode run left out of r
COVER = 1.3                      # co-run rounds = COVER x solo chunk / solo round (decode outlasts the chunk)
GAP_MS = 160.0                   # today's decode gap (tensorfold.cuda.geometry.DECODE_GAP_MS)
MODE_P, MODE_D = 1, 2
MODE_PD = MODE_P | MODE_D
F_HIGH = 1

ETA_PROCEED, ETA_RULE_OUT = 0.80, 0.95
P90_PROCEED_MS, P90_RULE_OUT_MS = 100.0, 160.0
DRIFT_MAX = 0.015
RULE_OUT_WIDTH_MIN = 8

DEADLINE = [None]                # the watchdog's deadline (time.monotonic) of the op in progress


def watchdog(rank: int) -> None:
    """End this rank (exit 3) when an op exceeds its deadline: a co-run deadlock otherwise spins until the small
    gather's one-hour trap. The launcher then stops every rank."""
    while True:
        time.sleep(1.0)
        deadline = DEADLINE[0]
        if deadline is not None and time.monotonic() > deadline:
            print(f"[dcs] rank {rank}: HANG (an op exceeded its deadline)", flush=True)
            os._exit(3)


# ------------------------------------------------------------------------------------------------- analysis
def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def corun_metrics(record: dict, prompt_solo_ms: float, round_solo_ms: float) -> dict:
    """One PD run: the chunk window [start, end] (ms from the origin), every round's [start, end]. A round counts in
    n_eff by the fraction of it inside the window; 'inside' rounds lie wholly inside it."""
    c0, c1 = record["prompt"]
    chunk_ms = c1 - c0
    n_eff, inside = 0.0, []
    for r0, r1 in record["rounds"]:
        if r1 > r0:
            n_eff += _overlap(c0, c1, r0, r1) / (r1 - r0)
        if c0 <= r0 and r1 <= c1:
            inside.append(r1 - r0)
    delta = chunk_ms - prompt_solo_ms
    eta = delta / (n_eff * round_solo_ms) if n_eff > 0 and round_solo_ms > 0 else None
    return {"chunk_ms": chunk_ms, "delta_ms": delta, "n_eff": n_eff, "eta": eta,
            "inside": inside, "round_median_ms": statistics.median(inside) if inside else None}


def width_summary(records: list[dict], width: int) -> dict:
    """Rank 0's records of one width block -> solo baselines and per-priority co-run metrics."""
    block = [r for r in records if r["width"] == width and not r.get("warm")]
    solo_p = [r["prompt"][1] - r["prompt"][0] for r in block if r["mode"] == MODE_P]
    solo_rounds = []
    for r in block:
        if r["mode"] == MODE_D:
            solo_rounds += [e - s for s, e in r["rounds"][SKIP_ROUNDS:]]
    if not solo_p or not solo_rounds:
        raise ValueError(f"width {width}: solo prompt and solo decode runs are both required")
    prompt_ms = statistics.fmean(solo_p)
    round_ms = statistics.median(solo_rounds)
    drift = (max(solo_p) - min(solo_p)) / prompt_ms
    out = {"width": width, "prompt_solo_ms": prompt_ms, "prompt_solo_runs_ms": solo_p, "drift": drift,
           "round_solo_ms": round_ms, "round_solo_p90_ms": _quantile(solo_rounds, 0.9), "arms": {}}
    for high in (True, False):
        runs = [r for r in block if r["mode"] == MODE_PD and r["high"] == high]
        if not runs:
            continue
        metrics = [corun_metrics(r, prompt_ms, round_ms) for r in runs]
        # eta under either solo chunk (the drift check: the verdict must not depend on which one is the baseline)
        bounds = [corun_metrics(r, p, round_ms)["eta"] for r in runs for p in (min(solo_p), max(solo_p))]
        pooled = [d for m in metrics for d in m["inside"]]
        etas = [m["eta"] for m in metrics if m["eta"] is not None]
        out["arms"]["high" if high else "normal"] = {
            "eta_median": statistics.median(etas) if etas else None,
            "eta_runs": etas,
            "eta_drift_bounds": [min(b for b in bounds if b is not None), max(b for b in bounds if b is not None)]
            if any(b is not None for b in bounds) else None,
            "s_d": statistics.median(pooled) / round_ms if pooled else None,
            "corun_round_median_ms": statistics.median(pooled) if pooled else None,
            "corun_round_p90_ms": _quantile(pooled, 0.9),
            "corun_round_max_ms": max(pooled) if pooled else None,
            "chunk_slowdown": statistics.fmean(m["chunk_ms"] for m in metrics) / prompt_ms,
            "n_eff_mean": statistics.fmean(m["n_eff"] for m in metrics),
            "equal_prefill_cadence_ms": statistics.median(etas) * GAP_MS if etas else None,
        }
    return out


def decide(widths: list[dict], hung: bool = False) -> tuple[str, list[str]]:
    """The predeclared rule (module docstring) over the high-priority arm of every width summary."""
    reasons = []
    if hung:
        return "RULE OUT", ["a run hung (watchdog)"]
    proceed = True
    rule_out = False
    for w in widths:
        arm = w["arms"].get("high")
        if arm is None or arm["eta_median"] is None or arm["corun_round_p90_ms"] is None:
            reasons.append(f"W{w['width']}: no co-run measurement")
            proceed = False
            continue
        eta, p90 = arm["eta_median"], arm["corun_round_p90_ms"]
        if eta > ETA_PROCEED or p90 > P90_PROCEED_MS:
            proceed = False
        if w["width"] >= RULE_OUT_WIDTH_MIN and eta >= ETA_RULE_OUT:
            rule_out = True
            reasons.append(f"W{w['width']}: eta {eta:.3f} >= {ETA_RULE_OUT}")
        if p90 > P90_RULE_OUT_MS:
            rule_out = True
            reasons.append(f"W{w['width']}: co-run round p90 {p90:.1f} ms > {P90_RULE_OUT_MS} ms")
        if w["drift"] > DRIFT_MAX:
            reasons.append(f"W{w['width']}: solo chunk drift {100 * w['drift']:.2f}% > {100 * DRIFT_MAX}%")
            lo, hi = arm["eta_drift_bounds"] or (eta, eta)
            if (lo <= ETA_PROCEED) != (hi <= ETA_PROCEED) or (lo >= ETA_RULE_OUT) != (hi >= ETA_RULE_OUT):
                proceed = rule_out = False
                reasons.append(f"W{w['width']}: verdict depends on the solo baseline (eta {lo:.3f}..{hi:.3f})")
    if rule_out:
        return "RULE OUT", reasons
    if proceed:
        return "PROCEED", reasons
    return "UNCERTAIN", reasons


def report(summaries: list[dict]) -> str:
    lines = ["width  arm     r_solo  P_solo   drift  eta(med)  eta runs              s_d   co p90   co max  "
             "chunk x  cadence@eq-prefill"]
    for w in summaries:
        for name, arm in w["arms"].items():
            runs = ",".join(f"{e:.2f}" for e in arm["eta_runs"])
            fmt = lambda v, f: "-" if v is None else format(v, f)
            lines.append(f"{w['width']:>5}  {name:<6} {w['round_solo_ms']:7.2f} {w['prompt_solo_ms']:7.1f} "
                         f"{100 * w['drift']:5.2f}%  {fmt(arm['eta_median'], '8.3f')}  {runs:<20} "
                         f"{fmt(arm['s_d'], '5.2f')} {fmt(arm['corun_round_p90_ms'], '7.1f')} "
                         f"{fmt(arm['corun_round_max_ms'], '7.1f')}  {arm['chunk_slowdown']:7.3f}  "
                         f"{fmt(arm['equal_prefill_cadence_ms'], '6.1f')} ms")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------- ranks
class Bench:
    """Every rank's handler of the bench operations (identical work on every rank)."""

    def __init__(self, engine, out, prompt):
        import torch
        self.e, self.out, self.prompt = engine, out, prompt
        self.records = []
        self.saved = None
        self.comm_b = None
        self.shapes = {}
        self.source = engine.slots - 2          # the last slot before the scratch slot: source, then prompt slot
        if self.source < engine.streams:
            raise RuntimeError("the bench needs a keep slot beside the stream slots for the prompt chunk")
        self.high = torch.cuda.Stream(priority=-1)
        self.normal = torch.cuda.Stream(priority=0)
        self.memory = {}

    def run(self, op, a, b, c, d, ids):
        DEADLINE[0] = time.monotonic() + HANG_S[0]
        try:
            if op == OP_CLONE:
                return self._clone(a, b, c)
            if op == OP_SAVE:
                return self._save(a)
            if op == OP_SETPOS:
                return self._setpos(a, b)
            if op == OP_OPEN_B:
                return self._open_b(list(ids))
            if op == OP_RUN:
                return self._measure(a, b, c, d, list(ids))
            if op == OP_CLOSE_B:
                return self._close()
            raise RuntimeError(f"unknown bench op {op}")
        finally:
            DEADLINE[0] = None

    def _clone(self, a, b, tokens):          # slot a's first ``tokens`` KV pages and every window ring -> slot b
        import torch
        pool = self.e.target.pool
        n = -(-tokens // 64)
        src = torch.tensor(pool.owned[a][:n], dtype=torch.long, device=self.e.target.device)
        dst = torch.tensor(pool.owned[b][:n], dtype=torch.long, device=self.e.target.device)
        pool.cache.index_copy_(0, dst, pool.cache.index_select(0, src))
        for ring in pool.rings:
            ring[b].copy_(ring[a])

    def _save(self, slot):                   # the source slot's continuation state (it is re-attached later)
        t = self.e.target
        self.saved = {"history": t.hash_state.history[slot].clone(),
                      "rings": [ring[slot].clone() for ring in t.pool.rings],
                      "c2": [(state.partial[slot].clone(), int(state.committed[slot])) for state in t.c2.values()]}

    def _setpos(self, count, position):      # slots [0, count) continue at ``position`` from the saved state
        t = self.e.target
        hist = t.hash_state.history
        for slot in range(count):
            hist[slot].copy_(self.saved["history"])
            hist[slot, 3] = position
            for ring, saved in zip(t.pool.rings, self.saved["rings"]):
                ring[slot].copy_(saved)
            for state, (partial, _) in zip(t.c2.values(), self.saved["c2"]):
                state.partial[slot].copy_(partial)
                state.committed[slot] = position

    def _open_b(self, widths):
        import torch
        from tensorfold.cuda.comm import NCCL
        from tensorfold.families.deepseek_v4.cuda.collectives import Collectives
        from tensorfold.families.deepseek_v4.cuda.graphs import Shape, smallest_class
        e, t = self.e, self.e.target
        torch.cuda.synchronize()
        free0 = torch.cuda.mem_get_info()[0]
        comm = NCCL()
        comm.open(e.rank, e.world, "127.0.0.1", 0, key="tf_dcs_bench_uid", store=e.comm.store)
        self.comm_b = comm
        coll = Collectives(comm)
        coll.ll_max = e.coll.ll_max
        if (coll.small, coll.reduce, comm.small_gather_bytes) != (e.coll.small, e.coll.reduce, e.comm.small_gather_bytes):
            raise RuntimeError("the second communicator's small collectives differ from the engine's")
        torch.cuda.synchronize()
        free1 = torch.cuda.mem_get_info()[0]
        scratch = e.w.dense_scratch
        saved = (t.c, e.comm, e.coll, t.engram_rows, scratch.ws, scratch.cnt)
        pool = torch.cuda.graph_pool_handle()
        capture = torch.cuda.Stream()
        try:
            t.c, e.comm, e.coll = coll, comm, coll
            t.engram_rows = torch.empty(max(e.graphs.sizes), t.engram_rows.shape[1], dtype=t.engram_rows.dtype,
                                        device=t.device)
            scratch.ws, scratch.cnt = torch.zeros_like(scratch.ws), torch.zeros_like(scratch.cnt)
            with torch.inference_mode():
                for width in sorted(widths, reverse=True):
                    bucket = e.graphs.bucket(width)
                    if bucket != width:
                        raise ValueError(f"width {width} has no graph bucket of its own")
                    shape = Shape(e, bucket, smallest_class(e.graphs.classes[bucket], DECODE_POS + MAX_ROUNDS + 1))
                    shape.stage([], [])
                    shape.capture(pool, capture)
                    torch.cuda.synchronize()
                    self.shapes[width] = shape
        finally:
            t.c, e.comm, e.coll, t.engram_rows, scratch.ws, scratch.cnt = saved
        torch.cuda.synchronize()
        free2 = torch.cuda.mem_get_info()[0]
        self.memory = {"comm_b_bytes": free0 - free1, "graphs_b_bytes": free1 - free2, "free_after": free2,
                       "classes": {w: s.index_context for w, s in self.shapes.items()},
                       "priorities": {"high": self.high.priority, "normal": self.normal.priority}}
        return self.memory

    def _measure(self, mode, width, rounds, flags, ids):
        import torch
        e = self.e
        warm, first_token, group_units = ids[0], ids[1], ids[2]
        prompt_on, decode_on = bool(mode & MODE_P), bool(mode & MODE_D)
        if decode_on and not 0 < rounds <= MAX_ROUNDS:
            raise ValueError(f"decode rounds must be 1..{MAX_ROUNDS}")
        if e.part is not None:
            raise RuntimeError("a paused prompt forward is pending")
        stream = self.high if flags & F_HIGH else self.normal
        shape = self.shapes.get(width)
        if decode_on:
            self._setpos(width, DECODE_POS)
        if prompt_on:
            e._attach(self.source, PROMPT + 64)
        torch.cuda.synchronize()
        units = e.units
        stops = list(range(group_units, units, group_units)) + [units]
        entries = [(slot, DECODE_POS, 1) for slot in range(width)]
        timed = lambda: torch.cuda.Event(enable_timing=True)
        current = torch.cuda.current_stream()
        origin = timed()
        origin.record(current)
        stream.wait_event(origin)
        prompt_start = timed() if prompt_on else None
        group_ends, round_marks = [], []
        next_group, left, done = 0, rounds if decode_on else 0, 0
        flip = 0
        with torch.inference_mode():
            while (prompt_on and next_group < len(stops)) or left:
                progressed = False
                if prompt_on and next_group < len(stops) and (len(group_ends) < 2 or group_ends[-2].query()):
                    stop = stops[next_group]
                    if next_group == 0:
                        prompt_start.record(current)
                        e._step([(self.source, 0, PROMPT)], self.prompt, [PROMPT - 1], 0 if stop == units else stop)
                    else:
                        e._layers(stop)
                    mark = timed()
                    mark.record(current)
                    group_ends.append(mark)
                    next_group += 1
                    progressed = True
                if left and (len(round_marks) < 2 or round_marks[-2][1].query()):
                    with torch.cuda.stream(stream):
                        n = width
                        if done == 0:
                            shape.stage(entries, [first_token] * n)
                        else:                 # run-ahead: the previous replay's greedy tokens, one position on
                            shape.staged[0, :n].copy_(shape.next_ids[:n])
                            shape.staged[1, :n].add_(1)
                        start, end = timed(), timed()
                        start.record(stream)
                        shape.graph.replay()
                        end.record(stream)
                        if e.rank == 0:       # production copies the compact packet behind every replay
                            shape.host_compact[flip].copy_(shape.out, non_blocking=True)
                            shape.host_ids[flip].copy_(shape.next_ids, non_blocking=True)
                            flip ^= 1
                    round_marks.append((start, end))
                    left -= 1
                    done += 1
                    progressed = True
                if not progressed:
                    time.sleep(1e-4)
        torch.cuda.synchronize()
        record = {"mode": mode, "width": width, "high": bool(flags & F_HIGH), "warm": bool(warm),
                  "group_units": group_units,
                  "prompt": [origin.elapsed_time(prompt_start), origin.elapsed_time(group_ends[-1])] if prompt_on else None,
                  "rounds": [[origin.elapsed_time(s), origin.elapsed_time(t)] for s, t in round_marks]}
        self.records.append(record)
        return record

    def _close(self):
        path = os.path.join(self.out, f"rank-{self.e.rank}.json")
        with open(path, "w") as f:
            json.dump({"memory": {k: v for k, v in self.memory.items()}, "records": self.records}, f)
        if self.comm_b is not None:
            for shape in self.shapes.values():
                shape.graph = None          # graph replays end before the communicator they captured
            self.shapes.clear()
            import torch
            torch.cuda.synchronize()
            self.comm_b.close()
            self.comm_b = None


HANG_S = [180.0]


def rank_main(rank, model, out, port, widths, reps, group_units, kv_dtype, yarn_factor, etp):
    from tensorfold.families.deepseek_v4.cuda import engine as EN
    threading.Thread(target=watchdog, args=(rank,), daemon=True).start()
    prompt = json.load(open(os.path.join(out, "prompt-ids.json")))
    holder = {}
    original_run = EN.DS41Engine._run

    def run(self, op, a, b, c, d, ids):
        if op >= 900:
            return holder["bench"].run(op, a, b, c, d, ids)
        return original_run(self, op, a, b, c, d, ids)
    EN.DS41Engine._run = run
    t0 = time.perf_counter()
    e = EN.DS41Engine(model, rank=rank, tp=8, master="127.0.0.1", master_port=port, context=65536, parallel=16,
                      serve=False, prefix_host_bytes=0, kv_dtype=kv_dtype, yarn_factor=yarn_factor,
                      expert_tensor_parallel_size=etp)
    holder["bench"] = Bench(e, out, prompt)
    if rank:
        e.follow()
        e.close()
        return
    summary = {"engine_init_s": time.perf_counter() - t0, "widths": widths, "reps": reps,
               "group_units": group_units, "kv_dtype": kv_dtype, "yarn_factor": yarn_factor, "etp": etp,
               "units": e.units, "rule": {"eta_proceed": ETA_PROCEED, "eta_rule_out": ETA_RULE_OUT,
                                          "p90_proceed_ms": P90_PROCEED_MS, "p90_rule_out_ms": P90_RULE_OUT_MS,
                                          "drift_max": DRIFT_MAX, "rule_out_width_min": RULE_OUT_WIDTH_MIN}}
    print(f"[dcs] engine up in {summary['engine_init_s']:.1f} s; units {e.units}", flush=True)
    try:
        drive(e, holder["bench"], widths, reps, group_units, summary)
    finally:
        json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
        e.close()


def drive(e, bench, widths, reps, group_units, summary):
    import torch
    from tensorfold.families.gemma4.sm70.ops import OP_ATTACH
    prompt = bench.prompt
    source = bench.source
    with torch.inference_mode():
        e.announce(OP_ATTACH, source, PROMPT + 64)
        logits = e.step([(source, 0, PROMPT)], prompt, [PROMPT - 1])
        first = int(logits[-1].argmax())
        for slot in range(max(widths)):
            e.announce(OP_ATTACH, slot, DECODE_POS + MAX_ROUNDS + 64)
            e.announce(OP_CLONE, source, slot, PROMPT)
        e.announce(OP_SAVE, source)
        summary["memory_b"] = e.announce(OP_OPEN_B, ids=list(widths))
        print(f"[dcs] second communicator + graphs: {summary['memory_b']}", flush=True)

        def run(mode, width, rounds=0, high=True, warm=False):
            record = e.announce(OP_RUN, mode, width, rounds, F_HIGH if high else 0, [int(warm), first, group_units])
            tag = {MODE_P: "P", MODE_D: "D", MODE_PD: "PD"}[mode]
            chunk = f" chunk {record['prompt'][1] - record['prompt'][0]:.1f} ms" if record["prompt"] else ""
            rounds_ms = [t - s for s, t in record["rounds"]]
            med = f" rounds {len(rounds_ms)} median {statistics.median(rounds_ms):.2f} ms" if rounds_ms else ""
            print(f"[dcs] W{width} {tag}{'' if high else ' normal'}{' warm' if warm else ''}:{chunk}{med}", flush=True)
            return record

        run(MODE_P, widths[0], warm=True)
        for width in widths:
            run(MODE_D, width, 8, warm=True)
        for width in widths:
            p = run(MODE_P, width)
            d = run(MODE_D, width, SOLO_ROUNDS)
            r = statistics.median(t - s for s, t in d["rounds"][SKIP_ROUNDS:])
            cover = min(MAX_ROUNDS, math.ceil(COVER * (p["prompt"][1] - p["prompt"][0]) / r))
            for _ in range(reps):
                run(MODE_PD, width, cover, high=True)
                run(MODE_PD, width, cover, high=False)
            run(MODE_D, width, SOLO_ROUNDS)
            run(MODE_P, width)
        e.announce(OP_CLOSE_B)
    records = bench.records
    summaries = [width_summary(records, w) for w in widths]
    verdict, reasons = decide(summaries)
    summary.update(widths_summary=summaries, verdict=verdict, reasons=reasons)
    print(report(summaries), flush=True)
    print(f"[dcs] VERDICT {verdict}" + (f": {'; '.join(reasons)}" if reasons else ""), flush=True)


def rank_launch(rank, argv):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank))
    return [*RANK_NUMA_EXEC, sys.executable, __file__, "--rank", str(rank), *argv], env


def tokenize(model, corpus, count):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
    ids = tok.encode(open(corpus, encoding="utf-8").read(400_000), add_special_tokens=False).ids
    if len(ids) < count:
        raise ValueError("corpus slice too short")
    return ids[:count]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--widths", default="2,8,15")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--group-units", type=int, default=4)
    parser.add_argument("--kv-dtype", choices=("rotorquant-iso64-norm4-h64", "bf16"), default="rotorquant-iso64-norm4-h64")
    parser.add_argument("--yarn-factor", type=float, default=2.0)
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--hang-s", type=float, default=180.0)
    parser.add_argument("--port", type=int, default=29710)
    args = parser.parse_args(argv)
    widths = [int(w) for w in args.widths.split(",")]
    if not widths or any(not 1 <= w <= 16 for w in widths) or args.reps < 1 or args.group_units < 1:
        parser.error("widths 1..16, reps >= 1, group units >= 1")
    os.makedirs(args.out, exist_ok=True)
    json.dump(tokenize(args.model, args.corpus, PROMPT), open(os.path.join(args.out, "prompt-ids.json"), "w"))
    procs = []
    t0 = time.perf_counter()
    for r in range(8):
        cmd, env = rank_launch(r, [args.model, args.out, str(args.port), args.widths, str(args.reps),
                                   str(args.group_units), args.kv_dtype, str(args.yarn_factor), str(args.etp),
                                   str(args.hang_s)])
        procs.append(subprocess.Popen(cmd, env=env))
    while any(p.poll() is None for p in procs):
        if any(p.returncode not in (None, 0) for p in procs):
            time.sleep(20)
            for p in procs:
                if p.poll() is None:
                    p.kill()
            break
        time.sleep(2)
    codes = [p.wait() for p in procs]
    print(f"[dcs] exit codes {codes}, wall {time.perf_counter() - t0:.1f} s", flush=True)
    if 3 in codes:
        print("[dcs] VERDICT RULE OUT: a run hung (watchdog)", flush=True)
    return 1 if any(codes) else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--rank"]:
        (_, _, rank, model, out, port, widths, reps, group_units, kv_dtype, yarn_factor, etp, hang_s) = sys.argv
        HANG_S[0] = float(hang_s)
        rank_main(int(rank), model, out, int(port), [int(w) for w in widths.split(",")], int(reps), int(group_units),
                  kv_dtype, float(yarn_factor), int(etp))
        sys.exit(0)
    sys.exit(main())
