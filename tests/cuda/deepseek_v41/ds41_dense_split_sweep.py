"""dense_rows launch shapes (K split, warps per tile, tiles per CTA) on real DeepSeek-V4.1 rank-0 projections.

The GPU steps need no checkpoint mount:

  python ds41_dense_split_sweep.py extract OUT_DIR             (CPU; reads the model directory PROVIDERONE_DS41_MODEL)
  python ds41_dense_split_sweep.py sweep OUT_DIR OUT.json [GROUP ...]  (one V100)
  python ds41_dense_split_sweep.py ab OUT_DIR OUT.json [ROUNDS]        (one V100)
  python ds41_dense_split_sweep.py synth OUT.json                      (one V100; random codes)
  python ds41_dense_split_sweep.py tiles OUT.json [ROUNDS]             (one V100; random codes)

``extract`` copies the original GGUF row bytes of rank 0's slice of every dmv13 group (layers 0..5 for the per-layer
groups, the two Engram layers, the head) to OUT_DIR (uint8 .npy files plus meta.json). ``sweep`` packs them to planes
and times every instantiated (split, warps, tp) of every group at the decode row counts under CUDA-graph replay, the
layers' copies cycled so the weights stream from HBM (each group's copy exceeds or nearly fills the 6 MiB L2;
replays of one graph run back to back). Each candidate's 16-row accuracy is recorded against the FP64 product of the
weights dense_rows multiplies and of the ggml FP32 weights (rel L2, max abs and the count of outputs that are not
the correctly rounded FP16 value). ``ab`` times the Group's launch shape against commit 83d6126a's (legacy_shape) in
A B B A rounds and checks rows of shapes differing only in tp for bit equality. ``synth`` times tp 1 / 2 and warps
4 / 8 at split 1 over a range of tile counts (random Q5_K / Q8_0 codes) to test the rule's tile thresholds. ``tiles``
times the row plans of 17..64 rows (3 against 4 row tiles, 32 rows and the rest against paired halves of 3 or 4) on
the TP8 decode groups' shapes in mirrored rounds, checks that every plan gives the same bits, and sums one layer.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

RANK = 0
TP = 8
MODEL = Path(os.environ.get("PROVIDERONE_DS41_MODEL", "")) / "config.json"       # the served model directory
LAYERS = tuple(range(6))
# group -> (tensors, slice kind, layers)
SPECS = {
    "qa_kv": (("attn_q_a", "attn_kv"), None, LAYERS),
    "wq_b": (("attn_q_b",), "column", LAYERS),
    "wo_a": (("attn_output_a",), "wo_a", LAYERS),
    "wo_b": (("attn_output_b",), "row", LAYERS),
    "sh_gu": (("ffn_gate_shexp", "ffn_up_shexp"), "column", LAYERS),
    "sh_down": (("ffn_down_shexp",), "row", LAYERS),
    "engram_wkv": (("engram_kv",), "column", (1, 14)),
    "head": (("output",), "column", (None,)),
}
ROWS = (1, 6, 8, 16, 24, 32)
SHAPES = ((4, 1), (8, 1), (4, 2))       # instantiated (warps = K slots per tile, tp = tiles per CTA)
SPLITS = (1, 2, 3, 4, 5, 6, 8)


def tensor(name, layer):
    return f"{name}.weight" if layer is None else f"blk.{layer}.{name}.weight"


def extract(out_dir):
    from providerone.families.deepseek_v4.cuda.weights import Shards
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(MODEL.read_text())
    shards = Shards(Path(config["gguf_file"]), Path(config["engram_file"]))
    meta = {}
    for op, (names, kind, layers) in SPECS.items():
        for layer in layers:
            for name in names:
                full = tensor(name, layer)
                t, data = shards.rows(full)
                rows, k, first_step = (0, t.rows), t.shape[-1], 0
                if kind in ("column",):
                    n = t.rows // TP
                    rows = (RANK * n, n)
                elif kind == "wo_a":
                    rows = (RANK * 1024, 1024)
                elif kind == "row":
                    k = t.shape[-1] // TP
                    first_step = RANK * k // 32
                raw = np.array(data[rows[0]:rows[0] + rows[1]])
                if kind == "row":          # keep only the super-blocks of the column window (Q5_K)
                    if t.ggml_type != 13:
                        raise ValueError(f"{full}: row slices expected Q5_K")
                    b0, b1 = first_step // 8, (first_step + k // 32 + 7) // 8
                    raw = np.ascontiguousarray(raw[:, 176 * b0:176 * b1])
                    first_step -= 8 * b0
                elif k != t.shape[-1]:
                    raise ValueError(full)
                path = f"{full}.npy"
                np.save(out / path, raw)
                meta[full] = {"path": path, "ggml_type": int(t.ggml_type), "k": int(k), "first_step": int(first_step)}
                print(full, raw.shape, t.ggml_type, k, first_step, flush=True)
    (out / "meta.json").write_text(json.dumps({"rank": RANK, "tensors": meta}, indent=1))


def legacy_shape(tiles, k):
    """The launch shape of commit 83d6126a's Group (TARGET_CTAS = 80): (split, warps, tp)."""
    groups = -(-(k // 32) // 4)
    split = max(1, min(8, round(80 / tiles), groups // 4))
    split = max(c for c in (1, 2, 3, 4, 6, 8) if c <= split)
    return (split, 8, 1) if split > 1 else (1, 4, 1)


def shape_of(group):
    return group.split, group.warps, dict(group.tp)


def timed(fn, reps=15, calls=24):
    """(median, min, max) microseconds per call of ``fn(i)`` replayed from one CUDA graph of ``calls`` calls."""
    import torch
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(2):
            fn(i)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(calls):
            fn(i)
    graph.replay()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / calls)
    del graph
    return float(np.median(times)), float(np.min(times)), float(np.max(times))


def build_groups(data_dir, op, scratch):
    """(groups per layer copy, FP16 dmv13 weights of the first copy, ggml FP32 weights of the first copy)."""
    import torch
    from providerone.cuda.sm70 import ds41_dense as dense
    from test_ds41_dense import dmv13_weights, ggml_fp32
    meta = json.loads((Path(data_dir) / "meta.json").read_text())["tensors"]
    names, _, layers = SPECS[op]
    groups, w16, w32 = [], [], []
    for li, layer in enumerate(layers):
        members = []
        for name in names:
            m = meta[tensor(name, layer)]
            raw = np.load(Path(data_dir) / m["path"])
            planes = dense.Planes(dense.FORMAT[m["ggml_type"]], raw.shape[0], m["k"], "cuda")
            planes.pack(torch.from_numpy(raw).cuda(), m["ggml_type"], m["first_step"])
            members.append(planes)
            if li == 0:
                total = raw.shape[1] // (34 if m["ggml_type"] == 8 else 176) * (32 if m["ggml_type"] == 8 else 256)
                c0 = 32 * m["first_step"]
                w16.append(torch.from_numpy(dmv13_weights(raw, m["ggml_type"], total)[:, c0:c0 + m["k"]].copy()))
                w32.append(torch.from_numpy(ggml_fp32(raw, m["ggml_type"], total)[:, c0:c0 + m["k"]].copy()))
        groups.append(dense.Group(members, scratch))
    return groups, w16, w32


def set_shape(groups, scratch, split, warps, tp):
    """Override the launch shape; ``tp`` an int (every pass) or {mt: tp}."""
    tp = tp if isinstance(tp, dict) else {1: tp, 2: tp, 3: tp, 4: tp}
    for g in groups:
        g.split, g.warps, g.tp = split, warps, dict(tp)
    g = groups[0]
    scratch.reserve(g.tiles * split * max(tp.values()) * 256 * 4 if split > 1 else 0, g.tiles)


def accuracy(group, x, refs):
    """rel L2 / max abs vs the FP64 product and the count of outputs that are not fp16(exact)."""
    import torch
    outs = group(x)
    num = den = 0.0
    worst, wrong, total = 0.0, 0, 0
    for got, ref in zip(outs, refs):
        diff = got.double() - ref
        num += float((diff ** 2).sum())
        den += float((ref ** 2).sum())
        worst = max(worst, float(diff.abs().max()))
        wrong += int((got != ref.half()).sum())
        total += got.numel()
    return {"rel_l2": (num / den) ** 0.5, "max_abs": worst, "not_rounded": wrong, "outputs": total}


def sweep(data_dir, out_path, only=()):
    import torch
    from providerone.cuda.sm70 import ds41_dense as dense
    dense.prepare()
    device = torch.device("cuda")
    report = {"device": torch.cuda.get_device_name(), "rows": ROWS, "ops": {}}
    out_file = Path(out_path)
    for op in SPECS:
        if only and op not in only:
            continue
        t0 = time.time()
        scratch = dense.Scratch(device, restore_bytes=1 << 20)
        groups, w16, w32 = build_groups(data_dir, op, scratch)
        copies, g0 = len(groups), groups[0]
        k, tiles = g0.k, g0.tiles
        G = -(-(k // 32) // 4)
        legacy = legacy_shape(tiles, k)
        torch.manual_seed(0)
        xa = torch.randn(16, k, dtype=torch.float16, device=device)
        ref16 = [xa.double() @ w.to(device).double().t() for w in w16]
        ref32 = [xa.double() @ w.to(device).double().t() for w in w32]
        xs = {m: torch.randn(m, k, dtype=torch.float16, device=device) for m in ROWS}
        outs = {m: [[torch.empty(m, n, dtype=torch.float16, device=device) for n in g0.widths]
                    for _ in range(copies)] for m in ROWS}
        entry = {"k": k, "n": g0.widths, "tiles": tiles, "k_groups": G, "legacy": legacy, "bytes": g0.nbytes,
                 "copies": copies, "cands": []}
        for warps, tp in SHAPES:
            for split in SPLITS:
                if split > G:
                    continue
                set_shape(groups, scratch, split, warps, tp)
                cand = {"split": split, "warps": warps, "tp": tp,
                        "acc_dmv13": accuracy(g0, xa, ref16), "acc_ggml": accuracy(g0, xa, ref32), "us": {}}
                for m in ROWS:
                    x = xs[m]
                    cand["us"][m] = timed(lambda i: groups[i % copies](x, outs[m][i % copies]))
                entry["cands"].append(cand)
                print(op, (split, warps, tp), " ".join(f"{m}:{cand['us'][m][0]:.1f}" for m in ROWS),
                      f"relL2 {cand['acc_dmv13']['rel_l2']:.3e} nr {cand['acc_dmv13']['not_rounded']}", flush=True)
        entry["seconds"] = time.time() - t0
        report["ops"][op] = entry
        out_file.write_text(json.dumps(report, indent=1))
        groups = g0 = w16 = w32 = ref16 = ref32 = None
        torch.cuda.empty_cache()
    out_file.write_text(json.dumps(report, indent=1))


def ab(data_dir, out_path, rounds=2):
    """Legacy vs the Group's own shape (and that shape with tp 1 for 1-tile passes), A B C C B A per round."""
    import torch
    from providerone.cuda.sm70 import ds41_dense as dense
    dense.prepare()
    device = torch.device("cuda")
    report = {"device": torch.cuda.get_device_name(), "rows": ROWS, "rounds": rounds, "ops": {}}
    for op in SPECS:
        scratch = dense.Scratch(device, restore_bytes=1 << 20)
        groups, w16, w32 = build_groups(data_dir, op, scratch)
        copies, g0 = len(groups), groups[0]
        k = g0.k
        new = shape_of(g0)
        legacy = legacy_shape(g0.tiles, k)
        variants = {"legacy": legacy, "new": new, "new_tp1_mt1": (new[0], new[1], {**new[2], 1: 1})}
        torch.manual_seed(1)
        xa = torch.randn(64, k, dtype=torch.float16, device=device)
        ref16 = [xa[:16].double() @ w.to(device).double().t() for w in w16]
        ref32 = [xa[:16].double() @ w.to(device).double().t() for w in w32]
        entry = {"k": k, "n": g0.widths, "tiles": g0.tiles, "shapes": {a: str(b) for a, b in variants.items()},
                 "acc": {}, "us": {a: {m: [] for m in ROWS} for a in variants}}
        outs_by = {}
        for name, (split, warps, tp) in variants.items():
            set_shape(groups, scratch, split, warps, tp)
            entry["acc"][name] = {"dmv13": accuracy(g0, xa[:16], ref16), "ggml": accuracy(g0, xa[:16], ref32)}
            outs_by[name] = {m: [o.clone() for o in g0(xa[:m].clone())] for m in (1, 6, 8, 16, 24, 32, 48, 64)}
        # rows equal across row counts (batch invariance) and across tp-only differences
        entry["batch_invariant"] = all(torch.equal(outs_by[n][m][i], outs_by[n][64][i][:m]) for n in variants
                                       for m in outs_by[n] for i in range(len(g0.widths)))
        entry["new_equals_tp1_variant"] = all(torch.equal(a, b) for m in outs_by["new"]
                                              for a, b in zip(outs_by["new"][m], outs_by["new_tp1_mt1"][m]))
        entry["new_equals_legacy"] = all(torch.equal(a, b) for m in outs_by["new"]
                                         for a, b in zip(outs_by["new"][m], outs_by["legacy"][m]))
        xs = {m: torch.randn(m, k, dtype=torch.float16, device=device) for m in ROWS}
        outs = {m: [[torch.empty(m, n, dtype=torch.float16, device=device) for n in g0.widths]
                    for _ in range(copies)] for m in ROWS}
        order = ["legacy", "new", "new_tp1_mt1", "new_tp1_mt1", "new", "legacy"] * rounds
        for name in order:
            set_shape(groups, scratch, *variants[name])
            for m in ROWS:
                x = xs[m]
                entry["us"][name][m].append(timed(lambda i: groups[i % copies](x, outs[m][i % copies]))[0])
        entry["median_us"] = {a: {m: float(np.median(v)) for m, v in d.items()} for a, d in entry["us"].items()}
        report["ops"][op] = entry
        print(op, entry["shapes"], "invariant", entry["batch_invariant"], "tp-equal", entry["new_equals_tp1_variant"],
              "legacy-equal", entry["new_equals_legacy"], flush=True)
        for a in variants:
            print(f"  {a:12s}", " ".join(f"{m}:{entry['median_us'][a][m]:6.1f}" for m in ROWS),
                  f"nr {entry['acc'][a]['dmv13']['not_rounded']} relL2 {entry['acc'][a]['dmv13']['rel_l2']:.5e}",
                  f"nr32 {entry['acc'][a]['ggml']['not_rounded']}", flush=True)
        Path(out_path).write_text(json.dumps(report, indent=1))
        groups = g0 = w16 = w32 = ref16 = ref32 = outs_by = None
        torch.cuda.empty_cache()


def synth(out_path):
    """tp 1 vs 2 and warps 4 vs 8 at split 1 over tile counts (random codes; copies cycled past the L2)."""
    import torch
    from providerone.cuda.sm70 import ds41_dense as dense
    from test_ds41_dense import _q5k_rows, _q8_rows
    dense.prepare()
    rng = np.random.default_rng(0)
    report = {"device": torch.cuda.get_device_name(), "cases": []}
    rows = (1, 6, 8, 16, 32)
    for gtype, k in ((13, 1280), (13, 5120), (8, 5120)):
        for tiles in (40, 56, 64, 72, 90, 110, 128, 150, 170, 200, 300):
            n = 32 * tiles
            raw = torch.from_numpy((_q8_rows if gtype == 8 else _q5k_rows)(rng, n, k)).cuda()
            scratch = dense.Scratch("cuda", restore_bytes=1 << 20)
            planes = dense.Planes(dense.FORMAT[gtype], n, k, "cuda")
            planes.pack(raw, gtype, 0)
            copies = max(2, -(-(48 << 20) // planes.nbytes))
            groups = [dense.Group([planes], scratch)]
            for _ in range(copies - 1):
                other = dense.Planes(dense.FORMAT[gtype], n, k, "cuda")
                for a, b in ((other.codes, planes.codes), (other.high, planes.high), (other.scale, planes.scale)):
                    a.copy_(b)
                groups.append(dense.Group([other], scratch))
            rule = shape_of(groups[0])
            case = {"gtype": gtype, "k": k, "tiles": tiles, "rule": str(rule), "us": {}}
            xs = {m: torch.randn(m, k, dtype=torch.float16, device="cuda") for m in rows}
            outs = {m: [[torch.empty(m, n, dtype=torch.float16, device="cuda")] for _ in range(copies)] for m in rows}
            if rule[0] == 1:
                for warps, tp in ((4, 1), (4, 2), (8, 1)):
                    set_shape(groups, scratch, 1, warps, tp)
                    case["us"][f"w{warps}t{tp}"] = {
                        m: timed(lambda i: groups[i % copies](xs[m], outs[m][i % copies]))[0] for m in rows}
            report["cases"].append(case)
            print(gtype, k, tiles, case["rule"], " | ".join(
                f"{a} " + " ".join(f"{v:6.1f}" for v in d.values()) for a, d in case["us"].items()), flush=True)
            groups = planes = raw = None
            torch.cuda.empty_cache()
    Path(out_path).write_text(json.dumps(report, indent=1))


# One decode layer's dense groups of a TP8 rank: (GGUF type, n, k) per projection; each runs once a layer.
LAYER = {
    "qa_kv": ((8, 1280, 5120), (8, 512, 5120)), "wq_b": ((13, 4096, 1280),), "wo_a": ((13, 1024, 4096),),
    "wo_b": ((13, 5120, 1024),), "sh_gu": ((13, 288, 5120), (13, 288, 5120)), "sh_down": ((13, 5120, 288),),
}


def row_plans(rows, tp):
    """{name: launches (first row, rows, row tiles, halves, weight tiles per CTA)} of ``rows`` rows; ``tp``: the
    group's per row tile count."""
    if rows <= 24:
        plans = {"4 tiles": ((0, rows, 4, 1, tp[4]),), "3 tiles": ((0, rows, 3, 1, tp[4]),)}
        if tp[4] == 2:
            plans["3 tiles tp1"] = ((0, rows, 3, 1, 1),)
        return plans
    if rows <= 32:
        return {"4 tiles": ((0, rows, 4, 1, tp[4]),)}
    rest = -(-(rows - 32) // 8)
    plans = {"two passes": ((0, 32, 4, 1, tp[4]), (32, rows - 32, rest, 1, tp[rest])),
             "pair of 4": ((0, rows, 4, 2, tp[4]),)}
    if rows <= 48:
        plans["pair of 3"] = ((0, rows, 3, 2, tp[4]),)
    return plans


def tiles(out_path, rounds=2):
    import torch
    from providerone.cuda.sm70 import ds41_dense as dense
    from test_ds41_dense import _q5k_rows, _q8_rows
    native = dense.prepare()
    rng = np.random.default_rng(0)
    grid = (17, 20, 24, 32, 33, 34, 36, 40, 41, 44, 48, 52, 64)
    report = {"device": torch.cuda.get_device_name(), "rounds": rounds, "us": {}}
    total = {}
    for op, specs in LAYER.items():
        scratch = dense.Scratch("cuda", restore_bytes=1 << 20)
        raws = [torch.from_numpy((_q8_rows if gtype == 8 else _q5k_rows)(rng, n, -(-k // 256) * 256)).cuda()
                for gtype, n, k in specs]
        groups = []
        while not groups or len(groups) * groups[0].nbytes < 48 << 20:     # copies cycled past the L2
            members = []
            for (gtype, n, k), raw in zip(specs, raws):
                members.append(dense.Planes(dense.FORMAT[gtype], n, k, "cuda"))
                members[-1].pack(raw, gtype, 0)
            groups.append(dense.Group(members, scratch))

        def run(group, x, outs, plan):
            for first, count, mt, halves, tp in plan:
                native.dense_rows(x[first:first + count], group._codes, group._high, group._scale,
                                  [o[first:first + count] for o in outs], group._fmts, group.widths, group.k,
                                  group.split, group.warps, scratch.ws, scratch.cnt, tp, mt, halves)

        group = groups[0]
        for rows in grid:
            x = torch.randn(rows, group.k, dtype=torch.float16, device="cuda")
            plans = row_plans(rows, group.tp)
            got = {}
            for name, plan in plans.items():
                got[name] = [torch.empty(rows, n, dtype=torch.float16, device="cuda") for n in group.widths]
                run(group, x, got[name], plan)
            first = next(iter(got.values()))
            assert all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                       for outs in got.values() for a, b in zip(outs, first)), (op, rows)
            times = {name: [] for name in plans}
            for name in (*plans, *reversed(plans)) * rounds:
                times[name].append(timed(lambda i: run(groups[i % len(groups)], x, got[name], plans[name]))[0])
            times = {name: float(np.median(v)) for name, v in times.items()}
            report["us"].setdefault(op, {})[rows] = times
            for name, us in times.items():
                if name != "3 tiles tp1":
                    total.setdefault(rows, {}).setdefault(name, 0.0)
                    total[rows][name] += us
            print(op, group.split, group.warps, group.tp, rows, " | ".join(f"{a} {b:.1f}" for a, b in times.items()),
                  flush=True)
        groups = group = raws = members = None
        torch.cuda.empty_cache()
    report["layer_us"] = total
    for rows, times in total.items():
        print("layer", rows, " | ".join(f"{a} {b:.1f}" for a, b in times.items()), flush=True)
    Path(out_path).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    sys.path.insert(0, str(Path(__file__).parent))
    if sys.argv[1] == "extract":
        extract(sys.argv[2])
    elif sys.argv[1] == "sweep":
        sweep(sys.argv[2], sys.argv[3], tuple(sys.argv[4:]))
    elif sys.argv[1] == "ab":
        ab(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 2)
    elif sys.argv[1] == "tiles":
        tiles(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    else:
        synth(sys.argv[2])
