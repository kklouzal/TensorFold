"""Decode MoE schedule sweep on compact ETP4 down fragments (production's storage) for the loaded checkpoint.

    TF_DS41_GGUF=...-00001-of-0000N.gguf python bench_ds41_decode_moe_fragments.py DECODE_STATE.json OUT.json \
        [ALTERNATE_STATE.json]

The state files are expert_balance_state.py's serving state for the checkpoint. DECODE_STATE's decode loads (phase
index 1) are the per-layer routing marginals and its committed ETP4 placement says which global experts each EP2
half holds, in which local slot (weights.py expert_bank with expert_ids). ALTERNATE_STATE's prefill loads (phase 0)
and placement drive an extra robustness comparison. Banks are production's: the ETP slice of gate/up and the down
rows packed by the extension's pack_down_fragments (compact, start group 18 * slice). Routing per row: 6 distinct
global experts by randomized systematic sampling with inclusion probabilities 6 * share, capped at 1 (exact
marginals where no cap binds, rows independent), then one half's view (other-half routes -> id 0, probability 0:
Target.moe's form).

Timing: CUDA-graph replays of REPS consecutive calls, each with its own routing (different experts, so small-M
calls do not replay out of a warm L2), after WARM replays; per call. A stage's time is the median of 7 replays of
its graph minus the graph of what it needs before it (prep; prep + one fused gate/up for down), that baseline
taken before and after. Whole-call comparisons capture both schedules' graphs and interleave their replays
(paired_us), medians of PAIRED_ROUNDS each.

Phase sweep: per weight type, two representative layers (median-ish decode concentration of that type's layers,
EP halves 0 and 1), every M, plan chunk c in 4/8/16, every gate/up variant (incl. the SwiGLU launch of
non-fused ones) and every fragment down variant. Per M the schedule is a coordinate descent from the current
SCHEDULE's choice on the layer-count-weighted sum over the checkpoint's (gate, down) type pairs.
Phase decide: all 40 layers (half 0, slice 0 = rank 0), every M: whole experts_fragments calls with the current
SCHEDULE vs the swept one (paired_us), outputs bit-compared per call; an M keeps the current choice unless the
swept one is faster on the 40-layer sum. Phase confirm: the same on half 1, slice 3 (rank 7) with fresh routing
seeds, final schedule vs current; phase alternate (with ALTERNATE_STATE): half 0, slice 0, its prefill marginals.
Prints SCHEDULE / per-M tables and writes JSON. BENCH_SMOKE=1 runs every phase briefly (two M, two layers);
BENCH_REUSE_SWEEP=EARLIER_OUT.json takes the stage tables from an earlier run instead of sweeping.
"""

import json
import os
import sys
import time
from functools import partial

import numpy as np
import torch

HERE = __file__.rsplit("/", 1)[0]
sys.path[:0] = [HERE, HERE.rsplit("/", 1)[0]]  # tests/cuda (the GGUF fixtures), tests
from test_sm70_onecat_ds41 import MODEL, bank, checkpoint

from tensorfold.cuda.sm70 import ds41_decode_moe as em

E, LOCAL, TOP, REPS, REPLAYS, WARM, PAIRED_ROUNDS = 384, 192, 6, 12, 7, 3, 12
MS = (1, 2, 3, 4, 6, 8, 10, 12, 15, 16, 20, 24, 27, 30, 32, 36, 40, 44, 48, 56, 64)
VERIFY = (6, 10, 15, 16, 20, 24, 27, 30, 32, 36, 40, 44, 48)  # weight 2 in the summary (verify frames), others 1
CHUNKS = (4, 8, 16)
SMOKE = os.environ.get("BENCH_SMOKE") == "1"  # a fast end-to-end run of every phase: two M, two layers
if SMOKE:
    MS, REPLAYS = (1, 16), 3
LAYERS = range(2) if SMOKE else range(40)
CURRENT = {key: list(steps) for key, steps in em.SCHEDULE.items()}
STATE, OUT = sys.argv[1], sys.argv[2]
ALT_STATE = sys.argv[3] if len(sys.argv) > 3 else None
REUSE_SWEEP = os.environ.get("BENCH_REUSE_SWEEP")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ---- checkpoint, marginals, placement
TENSORS = checkpoint().tensors
TYPES = {layer: tuple(TENSORS[f"blk.{layer}.ffn_{p}_exps.weight"].ggml_type for p in ("gate", "down"))
         for layer in range(40)}
PAIRS = {}
for pair in TYPES.values():
    PAIRS[pair] = PAIRS.get(pair, 0) + 1


def marginals(path, phase):
    """Per-layer route shares of one phase (0 prefill, 1 decode) and the committed ETP4 placement of a state file."""
    with open(path) as file:
        state = json.load(file)
    if (state["layers"], state["experts"]) != (40, E):
        raise SystemExit(f"{path}: expert balance state shape")
    shares = np.asarray(state["loads"][phase], dtype=np.float64)
    if (shares.sum(1) <= 0).any():
        raise SystemExit(f"{path}: a layer has no phase-{phase} loads")
    shares /= shares.sum(1, keepdims=True)
    inclusion = []  # per layer: inclusion probabilities summing to 6, each <= 1 (distinct experts per row)
    for row in shares:
        pi = TOP * row
        while pi.max() > 1 + 1e-12:
            capped = pi >= 1
            pi = np.where(capped, 1.0, pi * (TOP - capped.sum()) / pi[~capped].sum())
        inclusion.append(pi)
    entry = state.get("placements", {}).get("4")
    place = np.asarray(entry["placement"] if entry else [list(range(E))] * 40, dtype=np.int64)
    owner, slot = np.empty((40, E), np.int64), np.empty((40, E), np.int64)
    for layer in range(40):
        owner[layer, place[layer]] = np.arange(E) // LOCAL
        slot[layer, place[layer]] = np.arange(E) % LOCAL
    log(f"{path}: checkpoint {state.get('checkpoint')}, phase {phase} exposures {state['exposures'][phase][0]}, "
        f"placement epoch {entry and entry.get('epoch')}, identity layers "
        f"{sum(bool((row == np.arange(E)).all()) for row in place)}")
    return {"shares": shares, "pi": np.asarray(inclusion), "place": place, "owner": owner, "slot": slot}


DECODE = marginals(STATE, 1)
ALTERNATE = marginals(ALT_STATE, 0) if ALT_STATE else None
log("type pairs (gate, down): layers", PAIRS)

EXT = em.extension()
WS = em.Workspace("cuda")
TABLE = EXT.variants()
GU = {v: row[1] for v, row in enumerate(r for r in TABLE if r[0] == 0)}
DN = {v: row[1] for v, row in enumerate(r for r in TABLE if r[0] == 1)}


def banks(layer, half, s, source=DECODE):
    """Production's rank (EP half, ETP slice s) bank: gate/up slice rows and compact down fragments."""
    tensors = [TENSORS[f"blk.{layer}.ffn_{p}_exps.weight"] for p in ("gate", "up", "down")]
    ids = source["place"][layer, half * LOCAL:(half + 1) * LOCAL]
    gate, up = (torch.from_numpy(np.ascontiguousarray(bank(t)[ids, s * 576:(s + 1) * 576])).cuda()
                for t in tensors[:2])
    kind = tensors[2].ggml_type
    rows = torch.from_numpy(np.ascontiguousarray(bank(tensors[2])[ids])).view(-1)
    width = EXT.compact_down_row_bytes(kind)
    packed = torch.empty(LOCAL * 5120 * width, dtype=torch.uint8)
    EXT.pack_down_fragments(rows, packed, kind, 18 * s)
    down = packed.view(LOCAL, 5120, width).cuda()
    return (gate, up, down), tensors[0].ggml_type, kind, s * 576 - 256 * (s * 576 // 256)


def routing(layer, m, half, rng, source):
    pi = source["pi"][layer]
    ids = np.empty((m, TOP), dtype=np.int64)
    for t in range(m):
        perm = rng.permutation(E)
        c = np.cumsum(pi[perm])
        ids[t] = perm[np.searchsorted(c, rng.random() + np.arange(TOP), side="right").clip(0, E - 1)]
    probs = rng.random((m, TOP)).astype(np.float32) + 0.05
    probs /= probs.sum(-1, keepdims=True)
    mine = source["owner"][layer, ids] == half
    local = np.where(mine, source["slot"][layer, ids], 0).astype(np.int32)
    probs = np.where(mine, probs, 0).astype(np.float32)
    x = (rng.standard_normal((m, 5120)) * 0.5).astype(np.float16)
    return torch.from_numpy(x).cuda(), torch.from_numpy(local).cuda(), torch.from_numpy(probs).cuda()


def inputs(layer, m, half, seed, source=DECODE):
    rng = np.random.default_rng(seed)
    return [routing(layer, m, half, rng, source) for _ in range(REPS)]


def capture(fn):
    """One CUDA graph of fn(r), r = 0..REPS-1 (warmed eagerly on a side stream first)."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for r in range(REPS):
            fn(r)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for r in range(REPS):
            fn(r)
    for _ in range(WARM):
        graph.replay()
    return graph


def replay_us(graph):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1e3 / REPS


def graph_us(fn):
    """Per-call microseconds of fn(r), r = 0..REPS-1, captured in one CUDA graph: median of REPLAYS replays."""
    graph = capture(fn)
    samples = sorted(replay_us(graph) for _ in range(REPLAYS))
    del graph
    return samples[REPLAYS // 2]


def paired_us(fns):
    """Per-call microseconds of several captured graphs whose replays interleave (A B B A A B ...): the clock and
    power state under the GPU's power cap drifts within a comparison; consecutive whole-graph measurements of
    identical schedules differed by up to 3 % (first measured faster), interleaved replays share the drift."""
    graphs = {name: capture(fn) for name, fn in fns.items()}
    names = list(graphs)
    samples = {name: [] for name in names}
    for index in range(PAIRED_ROUNDS):
        for name in names if index % 2 == 0 else names[::-1]:
            samples[name].append(replay_us(graphs[name]))
    del graphs
    return {name: float(np.median(values)) for name, values in samples.items()}


def representatives(position):
    """Two layers per weight type at `position` (0 gate, 1 down): near the 1/3 and 2/3 quantiles of the
    type's layers ordered by decode routing entropy (concentration drives units per expert)."""
    shares = DECODE["shares"]
    entropy = {layer: float(-(shares[layer] * np.log(np.maximum(shares[layer], 1e-30))).sum()) for layer in range(40)}
    out = {}
    for t in sorted({pair[position] for pair in TYPES.values()}):
        layers = sorted((layer for layer in range(40) if TYPES[layer][position] == t), key=entropy.get)
        picks = [layers[len(layers) // 3], layers[(2 * len(layers)) // 3]]
        out[t] = picks if picks[0] != picks[1] and not SMOKE else picks[:1]
    return out, entropy


results = {"model": str(MODEL), "pairs": {f"{g},{d}": n for (g, d), n in PAIRS.items()}, "current": CURRENT,
           "ms": MS, "verify": VERIFY, "reps": REPS, "sweep": {}, "decide": [], "confirm": [],
           "alternate": []}

# ---- sweep
rep_gate, entropy = representatives(0)
rep_down, _ = representatives(1)
log("representative layers gate", rep_gate, "down", rep_down)
results["representatives"] = {"gate": rep_gate, "down": rep_down}
gu_t, dn_t = {}, {}  # (type, m) -> {(v, c): us}, averaged over the representative layers


def stages(r, sets, c, ops):
    """Call r: prep (plan chunk c) then each (op, *args) stage op as op(workspace, probabilities, *args)."""
    x, ids, p = sets[r]
    EXT.prep(WS.buffer, x, ids, p, LOCAL, c)
    for op, *args in ops:
        op(WS.buffer, p, *args)


if REUSE_SWEEP:  # the stage tables of an earlier run's OUT.json (same checkpoint, marginals and source)
    with open(REUSE_SWEEP) as file:
        earlier = json.load(file)
    if earlier["representatives"] != json.loads(json.dumps(results["representatives"])):
        raise SystemExit("reused sweep has other representative layers")
    for key, table in earlier["sweep"].items():
        kind, (t, m) = key[0], map(int, key[1:].split("@"))
        if m in MS:
            target = gu_t if kind == "g" else dn_t
            target[(t, m)] = {tuple(map(int, vc.split("@"))): us for vc, us in table.items()}
    results["sweep"] = earlier["sweep"]
    results["sweep_from"] = REUSE_SWEEP
    log("reused the stage tables of", REUSE_SWEEP)
else:
    for kind, reps in (("g", rep_gate), ("d", rep_down)):
        for t, layers in reps.items():
            acc = {}
            for index, layer in enumerate(layers):
                half = index % 2
                (gate, up, down), gt, dt, left = banks(layer, half, 0)
                fused = (EXT.gate_up, gate, up, gt, 9)  # a valid down input: chunk 16 covers every plan chunk
                for m in MS:
                    sets = inputs(layer, m, half, 10_000 * layer + 10 * m + half)
                    for c in CHUNKS:
                        needs = [] if kind == "g" else [fused]
                        base = graph_us(partial(stages, sets=sets, c=c, ops=needs))
                        times = {}
                        for v, chunk in (GU if kind == "g" else DN).items():
                            if chunk >= c:
                                op = (EXT.gate_up, gate, up, gt, v) if kind == "g" else (EXT.down_fragments, down, dt,
                                                                                          left, v)
                                times[v] = graph_us(partial(stages, sets=sets, c=c, ops=[*needs, op]))
                        base = (base + graph_us(partial(stages, sets=sets, c=c, ops=needs))) / 2
                        for v, us in times.items():
                            acc.setdefault((m, v, c), []).append(us - base)
                log(f"{kind}{t}: layer {layer} half {half} swept")
                gate = up = down = fused = None  # release the banks
                torch.cuda.empty_cache()
            for (m, v, c), values in acc.items():
                (gu_t if kind == "g" else dn_t).setdefault((t, m), {})[(v, c)] = float(np.mean(values))
    for kind, reps in (("g", rep_gate), ("d", rep_down)):
        for t in reps:
            for m in MS:
                table = (gu_t if kind == "g" else dn_t)[(t, m)]
                results["sweep"][f"{kind}{t}@{m}"] = {f"{v}@{c}": us for (v, c), us in table.items()}
                best = min(table.items(), key=lambda kv: kv[1])
                log(f"{kind}{t} M{m}: best {best[0]} {best[1]:.1f} us")


def cost(m, choice):
    total = 0.0
    for (g, d), n in PAIRS.items():
        gv, dv = choice[f"g{g}"], choice[f"d{d}"]
        c = min(GU[gv], DN[dv])
        total += n * (gu_t[(g, m)][(gv, c)] + dn_t[(d, m)][(dv, c)])
    return total


def steps_of(choices):
    schedule = {}
    for m in MS:
        for key, v in choices[m].items():
            steps = schedule.setdefault(key, [])
            if not steps or steps[-1][1] != v:
                steps.append((m, v))
    return schedule


keys = sorted({f"g{g}" for g, _ in PAIRS} | {f"d{d}" for _, d in PAIRS})
current = {m: {key: em.pick(key[0], int(key[1:]), m, CURRENT) for key in keys} for m in MS}
swept = {}
for m in MS:
    choice = dict(current[m])
    for _ in range(8):
        prior = dict(choice)
        for key in keys:
            pool = GU if key[0] == "g" else DN
            choice[key] = min(pool, key=lambda v: cost(m, {**choice, key: v}))
        if choice == prior:
            break
    swept[m] = choice
    log(f"M{m}: current {current[m]} {cost(m, current[m]):.1f} us | swept {choice} {cost(m, choice):.1f} us "
        f"(40-layer stage model)")
results["model_cost"] = {m: {"current": cost(m, current[m]), "swept": cost(m, swept[m])} for m in MS}
SWEPT = steps_of(swept)
print("SWEPT", json.dumps(SWEPT), flush=True)
results["swept"] = SWEPT
with open(OUT, "w") as file:  # the sweep alone, kept if a later phase fails
    json.dump(results, file, indent=1, default=str)


# ---- whole-call comparison over all 40 layers
def whole(r, sets, operands, outs, schedule):
    x, ids, p = sets[r]
    WS.experts(x, ids, p, *operands, out=outs[r], schedule=schedule, fragment_down=True)


def compare(phase, half, s, schedules, seed0, source=DECODE):
    """Per M: 40-layer sums of whole experts_fragments calls per schedule (A B B A); outputs bit-compared."""
    names = list(schedules)
    sums = {m: dict.fromkeys(names, 0.0) for m in MS}
    unequal = 0
    for layer in LAYERS:
        (gate, up, down), gt, dt, left = banks(layer, half, s, source)
        for m in MS:
            sets = inputs(layer, m, half, seed0 + 10_000 * layer + 10 * m, source)
            outs = {name: [torch.empty_like(x) for x, _, _ in sets] for name in names}
            calls = {name: partial(whole, sets=sets, operands=(gate, up, down, gt, dt, left), outs=outs[name],
                                   schedule=schedules[name]) for name in names}
            row = {"layer": layer, "types": [gt, dt], "m": m}
            for name in names:
                for r in range(REPS):
                    calls[name](r)
            torch.cuda.synchronize()
            same = all(torch.equal(outs[names[0]][r].view(torch.int16), outs[name][r].view(torch.int16))
                       for name in names[1:] for r in range(REPS))
            unequal += not same
            times = paired_us(calls)
            for name in names:
                row[name] = times[name]
                sums[m][name] += row[name]
            row["bit_equal"] = same
            results[phase].append(row)
        log(f"{phase} layer {layer} {gt}/{dt}: " + " ".join(
            f"M{r['m']} {r[names[0]]:.0f}/{r[names[1]]:.0f}" for r in results[phase][-len(MS):]))
        gate = up = down = None
        torch.cuda.empty_cache()
    return sums, unequal


def summary(sums, a, b):
    weight = {m: 2 if m in VERIFY else 1 for m in MS}
    wa = sum(weight[m] * sums[m][a] for m in MS)
    wb = sum(weight[m] * sums[m][b] for m in MS)
    for m in MS:
        log(f"  M{m:2d}: {a} {sums[m][a]:8.1f} us  {b} {sums[m][b]:8.1f} us  "
            f"{100 * (sums[m][b] / sums[m][a] - 1):+.2f} %")
    log(f"  weighted (verify frames x2): {a} {wa:.1f} us  {b} {wb:.1f} us  {100 * (wb / wa - 1):+.2f} %")
    return {"per_m": {m: sums[m] for m in MS}, "weighted": {a: wa, b: wb}}


sums, bad = compare("decide", 0, 0, {"current": CURRENT, "swept": SWEPT}, 500_000)
log(f"decide (half 0, slice 0): unequal calls {bad}")
results["decide_summary"] = summary(sums, "current", "swept")
final = {m: swept[m] if sums[m]["swept"] < sums[m]["current"] else current[m] for m in MS}
FINAL = steps_of(final)
print("SCHEDULE", json.dumps(FINAL), flush=True)
results["schedule"] = FINAL
sums, bad2 = compare("confirm", 1, 3, {"current": CURRENT, "final": FINAL}, 900_000)
log(f"confirm (half 1, slice 3, fresh seeds): unequal calls {bad2}")
results["confirm_summary"] = summary(sums, "current", "final")
if ALTERNATE is not None:
    sums, bad3 = compare("alternate", 0, 0, {"current": CURRENT, "final": FINAL}, 1_300_000, ALTERNATE)
    log(f"alternate marginals (phase 0 of {ALT_STATE}; half 0, slice 0, fresh seeds): unequal calls {bad3}")
    results["alternate_summary"] = summary(sums, "current", "final")
    bad2 += bad3
with open(OUT, "w") as file:
    json.dump(results, file, indent=1, default=str)
print("BENCH DONE" if not bad and not bad2 else f"BENCH FAIL {bad + bad2} unequal calls", flush=True)
