"""Per-rank VRAM candidates on real DeepSeek-V4.1 rank-0 weights: the ratio-2 compressor's BF16 coefficients and the
compact Q8_0 dmv13 scale plane, each against its former form.

  python ds41_minor_vram_bench.py extract OUT_DIR              (CPU; reads the model directory PROVIDERONE_DS41_MODEL)
  python ds41_minor_vram_bench.py compressor OUT_DIR OUT.json  (one V100)
  python ds41_minor_vram_bench.py q8 OUT_DIR BASE_DIR OUT.json (one V100; BASE_DIR: the former ds41_dense.py/.cpp/.cu
                                                                and onecat_dmv13_core.cuh)

``extract`` copies the ratio-2 compressor kv/gate coefficients and attn_norm of COMPRESSOR_LAYERS, the original Q8_0
row bytes of qa_kv (attn_q_a, attn_kv) of layers 0..5, and the GGUF type of every dmv13 projection of every layer.

``compressor`` times one layer's two projections (FP16 rows -> FP32 [rows, 512] values and scores), the three layers
cycled in one CUDA graph so the coefficients stream from HBM: ``fp32`` (the former path: rows widened, cuBLAS SGEMM
on the FP32 coefficients), ``prod`` (Target._fp32_linear on the BF16 coefficients, the serving dispatch) and its
parts ``rows`` (``ds41_gate.rows``), ``gate`` (``ds41_gate.projection``, <= 64 rows), ``grid`` (the row grid, <= 8 rows)
and ``widen`` (cuBLAS SGEMM on coefficients widened per call, >= 64 rows). Mirrored rounds (A..F F..A).
Accuracy: rel L2 and max abs error vs the FP64 product of the same operands, over Gaussian and outlier-channel
hidden rows passed through the layer's RMS norm.

``q8`` packs qa_kv with the former (duplicated FP16 word) and compact scale planes, checks every output and the
restore for bit equality, and times both in A B B A rounds (six layer copies cycled past the L2).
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
COMPRESSOR_LAYERS = (2, 8, 14)
QA_KV_LAYERS = tuple(range(6))
DECODE_ROWS = (1, 2, 4, 6, 8, 9, 12, 16, 24, 32, 48, 64)
PREFILL_ROWS = (65, 96, 128, 256, 512, 2048)
Q8_ROWS = (1, 6, 8, 12, 16, 24, 32, 48, 64)
# dmv13 projections per layer -> slice kind (weights.load: planes / column_planes / row_planes)
PLANES = {"attn_q_a": None, "attn_kv": None, "attn_q_b": "column", "attn_output_a": "wo_a",
          "attn_output_b": "row", "ffn_gate_shexp": "column", "ffn_up_shexp": "column",
          "ffn_down_shexp": "row", "engram_kv": "column"}


def extract(out_dir):
    from providerone.families.deepseek_v4.cuda.weights import Shards
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(MODEL.read_text())
    shards = Shards(Path(config["gguf_file"]), Path(config["engram_file"]))
    meta = {"rank": RANK, "compressor": {}, "qa_kv": {}, "inventory": []}
    for layer in COMPRESSOR_LAYERS:
        entry = {}
        for part in ("kv", "gate"):
            name = f"blk.{layer}.attn_compressor_{part}.weight"
            t, data = shards.rows(name)
            if t.ggml_type != 30 or tuple(t.shape) != (512, 5120):
                raise ValueError(f"{name}: expected BF16 [512, 5120], found type {t.ggml_type} {t.shape}")
            np.save(out / f"{name}.npy", np.array(data).view(np.uint16).reshape(512, 5120))
            entry[part] = f"{name}.npy"
        name = f"blk.{layer}.attn_norm.weight"
        t, data = shards.raw(name)
        if t.ggml_type != 0:
            raise ValueError(f"{name}: expected F32")
        np.save(out / f"{name}.npy", np.frombuffer(data, np.float32).copy())
        entry["norm"] = f"{name}.npy"
        meta["compressor"][layer] = entry
    for layer in QA_KV_LAYERS:
        meta["qa_kv"][layer] = {}
        for part in ("attn_q_a", "attn_kv"):
            name = f"blk.{layer}.{part}.weight"
            t, data = shards.rows(name)
            if t.ggml_type != 8:
                raise ValueError(f"{name}: expected Q8_0")
            np.save(out / f"{name}.npy", np.array(data))
            meta["qa_kv"][layer][part] = {"path": f"{name}.npy", "k": int(t.shape[-1])}
    for name, t in shards.tensors.items():
        parts = name.split(".")
        kind = None
        if name == "output.weight":
            kind = "column"
        elif len(parts) == 4 and parts[0] == "blk" and parts[2] in PLANES and parts[3] == "weight":
            kind = PLANES[parts[2]]
        else:
            continue
        n, k = t.rows, t.shape[-1]
        if kind == "column":
            n //= TP
        elif kind == "wo_a":
            n = 1024
        elif kind == "row":
            k //= TP
        meta["inventory"].append({"name": name, "ggml_type": int(t.ggml_type), "n": int(n), "k": int(k)})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    types = {}
    for e in meta["inventory"]:
        types[e["ggml_type"]] = types.get(e["ggml_type"], 0) + 1
    print("dmv13 projection GGUF types:", types, flush=True)


def _rms_rows(torch, rows, norm, outliers, seed):
    """FP16 attention-norm rows: RMS-normalized hidden rows (Gaussian, optionally 16 channels x 30) times the
    layer's attn_norm."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    h = torch.randn(rows, norm.numel(), device="cuda", generator=g)
    if outliers:
        h[:, torch.arange(16, device="cuda") * 311] *= 30
    h = h * torch.rsqrt(h.square().mean(-1, keepdim=True))
    return (h * norm).half().contiguous()


def _errors(got, ref):
    diff = got.double() - ref
    return {"rel_l2": float(diff.norm() / ref.norm()), "max_abs": float(diff.abs().max()),
            "max_rel_to_ref_scale": float((diff.abs().amax(1) / ref.abs().amax(1)).max())}


def compressor(data_dir, out_path, rounds=2):
    import torch
    from providerone.cuda.sm70 import ds41_gate
    from providerone.families.deepseek_v4.cuda.kernels.mhc import fp32_projection
    from providerone.families.deepseek_v4.cuda.target import Target
    from ds41_dense_split_sweep import timed
    ds41_gate.prepare()
    root = Path(data_dir)
    meta = json.loads((root / "meta.json").read_text())["compressor"]
    layers = []
    for layer in COMPRESSOR_LAYERS:
        e = meta[str(layer)]
        bf = [torch.from_numpy(np.load(root / e[p]).view(np.int16)).view(torch.bfloat16).cuda().contiguous()
              for p in ("kv", "gate")]
        layers.append({"bf16": bf, "fp32": [w.float().contiguous() for w in bf],
                       "norm": torch.from_numpy(np.load(root / e["norm"])).cuda()})
    report = {"device": torch.cuda.get_device_name(), "layers": COMPRESSOR_LAYERS,
              "bytes": {v: sum(w.numel() * w.element_size() for ly in layers for w in ly[v]) for v in ("fp32", "bf16")}}

    def fp32(ly, x):
        xf = x.float()
        return torch.matmul(xf, ly["fp32"][0].t()), torch.matmul(xf, ly["fp32"][1].t())

    def rows(ly, x):
        return ds41_gate.rows(x, ly["bf16"])

    def widen(ly, x):
        xf = x.float()
        return torch.matmul(xf, ly["bf16"][0].float().t()), torch.matmul(xf, ly["bf16"][1].float().t())

    def grid(ly, x):
        return [fp32_projection(x, w) for w in ly["bf16"]]

    def gate(ly, x):
        return [ds41_gate.projection(x, w) for w in ly["bf16"]]

    def prod(ly, x):
        return Target._fp32_linear(x, *ly["bf16"])

    variants = {"fp32": fp32, "prod": prod, "rows": rows, "gate": gate, "grid": grid, "widen": widen}
    bands = {"grid": (1, 8), "gate": (1, 64), "widen": (64, 1 << 30)}

    # accuracy vs FP64, bit relations between paths, row-count independence of rows()
    acc, relations = {}, {}
    for outliers in (False, True):
        kind = "outlier" if outliers else "gauss"
        for li, ly in enumerate(layers):
            x = _rms_rows(torch, 512, ly["norm"], outliers, seed=100 * li + 1)
            full = rows(ly, x)
            for m in (1, 2, 8, 16, 24, 32, 64, 512):
                refs = [x[:m].double() @ w.double().t() for w in ly["fp32"]]
                for name in ("fp32", "prod", "rows"):
                    outs = variants[name](ly, x[:m].contiguous())
                    acc[f"{name}/{kind}/m{m}/L{COMPRESSOR_LAYERS[li]}"] = [_errors(o, r) for o, r in zip(outs, refs)]
                got = rows(ly, x[:m].contiguous())
                relations[f"{kind}/m{m}/L{COMPRESSOR_LAYERS[li]}"] = {
                    "rows_row_invariant": all(torch.equal(a, b[:m]) for a, b in zip(got, full)),
                    "widen_equals_fp32": all(torch.equal(a, b) for a, b in zip(widen(ly, x[:m].contiguous()),
                                                                              fp32(ly, x[:m].contiguous())))}
    report["accuracy"], report["relations"] = acc, relations
    summary = {}
    for key, errs in acc.items():
        name, kind, m = key.split("/")[:3]
        s = summary.setdefault(f"{name}/{kind}/{m}", {"rel_l2": [], "max_abs": 0.0, "max_rel_to_ref_scale": 0.0})
        for e in errs:
            s["rel_l2"].append(e["rel_l2"])
            s["max_abs"] = max(s["max_abs"], e["max_abs"])
            s["max_rel_to_ref_scale"] = max(s["max_rel_to_ref_scale"], e["max_rel_to_ref_scale"])
    for key, s in summary.items():
        s["rel_l2_mean"], s["rel_l2_max"] = float(np.mean(s["rel_l2"])), float(np.max(s.pop("rel_l2")))
        print(f"{key:22s} relL2 mean {s['rel_l2_mean']:.3e} max {s['rel_l2_max']:.3e} max_abs {s['max_abs']:.3e} "
              f"max_rel {s['max_rel_to_ref_scale']:.3e}", flush=True)
    report["accuracy_summary"] = summary
    print("relations all true:", {k: all(r[k] for r in relations.values())
                                  for k in ("rows_row_invariant", "widen_equals_fp32")}, flush=True)

    # timing: us per layer call (both projections), the three layers cycled
    sizes = DECODE_ROWS + PREFILL_ROWS
    xs = {m: [_rms_rows(torch, m, ly["norm"], True, seed=7 + m) for ly in layers] for m in sizes}
    us = {name: {m: [] for m in sizes} for name in variants}
    order = list(variants) + list(variants)[::-1]
    for name in order * rounds:
        for m in sizes:
            lo, hi = bands.get(name, (1, 1 << 30))
            if not lo <= m <= hi:
                continue
            calls = 24 if m <= 512 else 6
            us[name][m].append(timed(lambda i: variants[name](layers[i % 3], xs[m][i % 3]), calls=calls)[0])
    report["us_rounds"] = us
    report["us_median"] = {n: {m: float(np.median(v)) for m, v in d.items() if v} for n, d in us.items()}
    for m in sizes:
        print(f"rows {m:5d}: " + "  ".join(f"{n} {report['us_median'][n][m]:8.2f}" for n in variants
                                            if m in report["us_median"][n]), flush=True)
    Path(out_path).write_text(json.dumps(report, indent=1))


def _base_dense(base_dir):
    """The former ds41_dense module (BASE_DIR sources) under its own extension identity."""
    import hashlib
    import importlib.util
    from providerone.cuda import build
    from providerone.cuda.sm70.source_cache import stage_sources, update_source_digest
    base = Path(base_dir).resolve()
    spec = importlib.util.spec_from_file_location("providerone.cuda.sm70._ds41_dense_base", base / "ds41_dense.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sources, headers = [base / "ds41_dense.cpp", base / "ds41_dense.cu"], [base / "onecat_dmv13_core.cuh"]
    identity = hashlib.sha256(repr(["-O3"]).encode())
    update_source_digest(identity, [*sources, *headers])
    staged = stage_sources(sources, headers=headers, source_root=base)
    ext = build.load("p1_ds41_dense_" + identity.hexdigest()[:20], staged, need=(7, 0), extra_cflags=["-O3"],
                     extra_cuda_cflags=["-O3"])
    module.extension = lambda: ext
    return module


def q8(data_dir, base_dir, out_path, rounds=3):
    import torch
    from providerone.cuda.sm70 import ds41_dense as new
    from ds41_dense_split_sweep import timed
    old = _base_dense(base_dir)
    new.prepare()
    root = Path(data_dir)
    meta = json.loads((root / "meta.json").read_text())
    modules = {"old": old, "new": new}
    groups = {a: [] for a in modules}
    scratch = {a: m.Scratch("cuda", restore_bytes=1 << 20) for a, m in modules.items()}
    for layer in QA_KV_LAYERS:
        e = meta["qa_kv"][str(layer)]
        raws = [torch.from_numpy(np.load(root / e[p]["path"])).cuda() for p in ("attn_q_a", "attn_kv")]
        for a, mod in modules.items():
            members = []
            for raw in raws:
                planes = mod.Planes(mod.Q8, raw.shape[0], 5120, "cuda")
                planes.pack(raw, 8, 0)
                members.append(planes)
            groups[a].append(mod.Group(members, scratch[a]))
    g_old, g_new = groups["old"][0], groups["new"][0]
    report = {"device": torch.cuda.get_device_name(), "shape": (g_new.split, g_new.warps, dict(g_new.tp)),
              "same_shape": (g_old.split, g_old.warps, g_old.tp) == (g_new.split, g_new.warps, g_new.tp),
              "group_bytes": {"old": g_old.nbytes, "new": g_new.nbytes}}
    # the whole model: every Q8_0 dmv13 projection of rank 0
    saved = 0
    for e in meta["inventory"]:
        if e["ggml_type"] == 8:
            saved += sum(old.plane_bytes(old.Q8, e["n"], e["k"])) - sum(new.plane_bytes(new.Q8, e["n"], e["k"]))
    report["q8_projections"] = sum(e["ggml_type"] == 8 for e in meta["inventory"])
    report["model_bytes_saved_per_rank"] = saved
    # bits: every row count, every layer; restore
    torch.manual_seed(3)
    x = torch.randn(64, 5120, dtype=torch.float16, device="cuda")
    equal = True
    for go, gn in zip(groups["old"], groups["new"]):
        for m in range(1, 65):
            equal &= all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                         for a, b in zip(go(x[:m].clone()), gn(x[:m].clone())))
        for po, pn in zip(go.members, gn.members):
            ro = po.restore(torch.empty(po.n, po.k, dtype=torch.float16, device="cuda"))
            rn = pn.restore(torch.empty(pn.n, pn.k, dtype=torch.float16, device="cuda"))
            equal &= torch.equal(ro.view(torch.int16), rn.view(torch.int16))
    big = torch.randn(200, 5120, dtype=torch.float16, device="cuda")     # GEMM band (restore + cuBLAS)
    equal &= all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                 for a, b in zip(groups["old"][0](big), groups["new"][0](big)))
    report["bit_identical"] = bool(equal)
    print("bit identical:", report["bit_identical"], "bytes", report["group_bytes"], "model saved MiB",
          saved / 2 ** 20, flush=True)
    copies = len(QA_KV_LAYERS)
    xs = {m: torch.randn(m, 5120, dtype=torch.float16, device="cuda") for m in Q8_ROWS}
    outs = {m: [[torch.empty(m, n, dtype=torch.float16, device="cuda") for n in g_new.widths]
                for _ in range(copies)] for m in Q8_ROWS}
    us = {a: {m: [] for m in Q8_ROWS} for a in modules}
    for a in ["old", "new", "new", "old"] * rounds:
        for m in Q8_ROWS:
            us[a][m].append(timed(lambda i: groups[a][i % copies](xs[m], outs[m][i % copies]))[0])
    report["us_rounds"] = us
    report["us_median"] = {a: {m: float(np.median(v)) for m, v in d.items()} for a, d in us.items()}
    for m in Q8_ROWS:
        o, n = report["us_median"]["old"][m], report["us_median"]["new"][m]
        print(f"rows {m:3d}: old {o:7.2f} new {n:7.2f} ({100 * (n / o - 1):+.1f} %)", flush=True)
    Path(out_path).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    sys.path.insert(0, str(Path(__file__).parent))
    t0 = time.time()
    if sys.argv[1] == "extract":
        extract(sys.argv[2])
    elif sys.argv[1] == "compressor":
        compressor(sys.argv[2], sys.argv[3])
    else:
        q8(sys.argv[2], sys.argv[3], sys.argv[4])
    print(f"done in {time.time() - t0:.0f} s", flush=True)
