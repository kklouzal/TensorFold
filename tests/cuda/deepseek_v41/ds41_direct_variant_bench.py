"""EXF follow-up (H12 item 3, one SM70 GPU): tile variant (CTA_M) / swizzle of the GGUF-direct expert GEMMs and the
per-type ETP4 compact-down ("dn") direct limit, on real rank-0 ETP4 banks, full layer (ds41_lattice_moe.experts).

The direct GEMMs take ``pick``'s variant, i.e. the friend's patch-340 rule measured for the transcoded canonical path;
a direct GEMM re-decodes the GGUF bytes for every M tile of an expert, so a larger CTA_M may pay off there. Arms:

  gu-v{V}s{S}   gate|up direct with variant V (6 / 7) and swizzle S (0..3) forced; at every row count where the
                production policy already takes gate|up direct (IQ1_M always; IQ2_XXS / IQ2_XS <= 3072 rows).
  dn-v{V}s{S}   compact-fragment down direct with variant V (3 / 6 / 7) and swizzle S forced, down limit lifted
                (rows 2048: production is direct there; 2560 / 3072 / 4096: production transcodes -> limit question).
  cur           production policy (DIRECT_ROUTES, pick) - the reference of every ratio.

Every arm's output is compared bitwise with the transcoded oracle (``transcoded=True``) first (the tilings share one
K order: equal by construction, checked). Timing: ROUNDS rotated mirrored rounds over all arms of a (layer, rows) cell,
CUDA events, REPS calls per sample.

PREDECLARED DECISION RULE (per projection, GGUF type and row bucket): ratio = arm / cur per round (paired), median
over rounds. A variant / limit change is adopted only if (1) every arm compared is bitwise equal to the oracle, (2)
its median ratio <= 0.990 on EVERY measured layer of that type (>= 2 layers where the data has them) and no single
round ratio > 1.000, (3) it is then confirmed in serving: changes that touch 8192-row chunks (IQ1_M gate|up, the
only direct GEMM at 8192 rows) by the m12 A B B A matrix (prefill_agg gain, no regression); changes below 8192 rows
by the greedy 175K / 40K replays' incremental-turn TTFT (window X1 procedure). Median ratios in (0.990, 1.010) keep
the current choice (P5). Anything slower is rejected.

  python ds41_direct_variant_bench.py DATA OUT_JSON      (DATA: prefill2-data with etp4e0/L{20,22,23,24,27}; env
  BENCH_ROUNDS (3), BENCH_REPS (6), BENCH_LAYERS (20,22,23,24,27))
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))     # this checkout's source, not an installed copy
from tensorfold.cuda.sm70 import ds41_lattice_moe as lat
from tensorfold.cuda.sm70.ds41_expert_planes import store

DEV = torch.device("cuda")
ROUNDS = int(os.environ.get("BENCH_ROUNDS", "3"))
REPS = int(os.environ.get("BENCH_REPS", "6"))
LAYERS = [int(v) for v in os.environ.get("BENCH_LAYERS", "20,22,23,24,27").split(",")]
GU_ROWS = {16: (2048, 3072), 17: (2048, 3072), 29: (2048, 4096, 8192)}
DN_ROWS = (2048, 2560, 3072, 4096)
GU_VARIANTS = [(v, s) for v in (6, 7) for s in range(4)]
DN_VARIANTS = [(v, s) for v in (3, 6, 7) for s in range(4)]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def pack_down_fragments(down, kind, left):
    """Compact, unpadded ETP4 fragments of 3-block rows (tests/cuda/test_sm70_ds41_decode_moe.pack_down_fragments)."""
    blocks = down.reshape(*down.shape[:-1], 3, down.shape[-1] // 3)
    low, high = [], []
    for ordinal in range(left // 32, left // 32 + 18):
        block, sub = divmod(ordinal, 8)
        row = blocks[:, :, block]
        if kind == 29:
            low.append(row[:, :, 4 * sub:4 * sub + 4])
            high.append(row[:, :, 32 + 2 * sub:34 + 2 * sub])
        else:
            low.append(row[:, :, 2 + 8 * sub:10 + 8 * sub])
            if kind == 17:
                high.append(row[:, :, 66 + sub:67 + sub])
    if kind == 29:
        fields = [blocks[..., 48:56].flatten(-2), *low, *high]
    else:
        fields = [*low, blocks[..., :2].flatten(-2), *high]
    return torch.cat(fields, dim=-1).contiguous()


def banks(data, layer):
    d = f"{data}/etp4e0/L{layer}"
    with open(f"{d}/meta.json") as f:
        meta = json.load(f)
    local, share, left = meta.get("local", 192), meta.get("share", 576), meta.get("left", 0)
    out = []
    for part in ("gate", "up", "down"):
        rows = share if part != "down" else 5120
        raw = np.fromfile(f"{d}/{part}.bin", dtype=np.uint8).reshape(local, rows, meta[part]["out_row_bytes"])
        out.append(torch.from_numpy(raw).to(DEV))
    return out, meta["gate"]["type"], meta["down"]["type"], local, left


def routes(m, local, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.rand(m, 384, generator=g).argsort(-1)[:, :6]
    p = torch.softmax(torch.randn(m, 6, generator=g), -1).float()
    mine = ids < local
    x = (torch.randn(m, 5120, generator=g) * 0.5).half()
    return x.to(DEV), torch.where(mine, ids, 0).to(torch.int32).to(DEV), torch.where(mine, p, 0).to(DEV)


def gpu_ms(fn, reps):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / reps


class Policy:
    """Context: DIRECT_ROUTES overrides plus a forced (variant, swizzle) for gate|up (n = 1152) or down (n = 5120)."""

    def __init__(self, limits=None, gu=None, dn=None):
        self.limits, self.forced = limits or {}, {1152: gu, 5120: dn}

    def __enter__(self):
        self.saved, self.pick = dict(lat.DIRECT_ROUTES), lat.pick
        lat.DIRECT_ROUTES.update(self.limits)
        pick = self.pick

        def forced(decoder, n, k, routes):
            choice = self.forced.get(n)
            if choice is None:
                return pick(decoder, n, k, routes)
            variant, swizzle = choice
            return lat.EXACT[n][variant], swizzle
        lat.pick = forced

    def __exit__(self, *a):
        lat.pick = self.pick
        lat.DIRECT_ROUTES.clear()
        lat.DIRECT_ROUTES.update(self.saved)


def cell(arms, run, want):
    """Bitwise check of every arm, then ROUNDS rotated mirrored rounds; returns {arm: {"equal", "ms"}}."""
    out = {}
    for name, policy in arms.items():
        with policy:
            out[name] = {"equal": bool(torch.equal(run().view(torch.int16), want.view(torch.int16))), "ms": []}
    names = list(arms)

    def timed(name):
        with arms[name]:
            return gpu_ms(run, REPS)
    for name in names:
        timed(name)
    for r in range(ROUNDS):
        k = r % len(names)
        order = names[k:] + names[:k]
        for name in order + order[::-1]:
            out[name]["ms"].append(timed(name))
    for name in names:   # each round contributes its two mirrored samples' mean
        ms = out[name]["ms"]
        out[name]["round_ms"] = [(a + b) / 2 for a, b in zip(ms[0::2], ms[1::2])]
    return out


def save(results, out_path):
    with open(out_path, "w") as f:
        json.dump(results, f, indent=1)


def layer_call(x, ids, p, gate, up, frag, gt, dt, left, ws, out):
    """The full layer's routed experts on one input (production call shape: down fragments, caller output)."""
    def run(transcoded=False):
        return lat.experts(x, ids, p, gate, up, frag, gt, dt, left, ws, out=out, transcoded=transcoded)
    return run


def main(data, out_path):
    lat.prepare()
    results = {"direct_routes": {str(k): v for k, v in lat.DIRECT_ROUTES.items()}, "rounds": ROUNDS, "reps": REPS,
               "device": torch.cuda.get_device_name(), "cells": {}}
    for layer in LAYERS:
        torch.cuda.empty_cache()
        (gate, up, down), gt, dt, local, left = banks(data, layer)
        gate, up, frag = store(gate, gt), store(up, gt), store(pack_down_fragments(down, dt, left), dt, down=True)
        ws = lat.Workspace(DEV)
        lat.check_banks(gate_up=[(gate, up, gt)], fragments=[(frag, dt, left)])
        sizes = sorted(set(GU_ROWS[gt]) | set(DN_ROWS))
        for m in sizes:
            x, ids, p = routes(m, local, 1000 * layer + m)
            run = layer_call(x, ids, p, gate, up, frag, gt, dt, left, ws, torch.empty_like(x))
            want = run(True).clone()
            arms = {"cur": Policy()}
            gu_direct = lat.DIRECT_ROUTES[("gu", gt)] is None or m * lat.TOP <= lat.DIRECT_ROUTES[("gu", gt)]
            if m in GU_ROWS[gt] and gu_direct:
                arms.update({f"gu-v{v}s{s}": Policy(gu=(v, s)) for v, s in GU_VARIANTS})
            if m in DN_ROWS:
                arms.update({f"dn-v{v}s{s}": Policy(limits={("dn", dt): None}, dn=(v, s)) for v, s in DN_VARIANTS})
            rec = cell(arms, run, want)
            results["cells"][f"L{layer}:{gt}/{dt}:M{m}"] = rec
            cur = np.array(rec["cur"]["round_ms"])
            best = sorted((float(np.median(np.array(r["round_ms"]) / cur)), name) for name, r in rec.items()
                          if name != "cur")
            bad = [name for name, r in rec.items() if not r["equal"]]
            log(f"L{layer} ({gt}/{dt}) M{m}: cur {np.median(cur):.3f} ms; best {best[:3]}; not bitwise: {bad}")
            save(results, out_path)
        ws.check()
    save(results, out_path)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
