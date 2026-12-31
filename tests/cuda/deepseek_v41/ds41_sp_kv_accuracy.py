"""One V100: is D-SPQ's kv projection (cuBLAS at M = shard rows) at least as accurate as the full-row GEMM?

ds41_sp_rows_check.py found the qa_kv group's kv output (restore + torch.matmul, FP16 [rows, 5120] x [512, 5120]^T)
not bit-identical when M is a rank's sequence shard instead of all T prompt rows: cuBLAS picks its kernel per
shape. This script measures both against FP64. For every T and source it runs

  old   the production path: ``Group(x[:T])`` (M = T), every rank's shard rows taken from it;
  new   D-SPQ: ``Group(shard rows)`` (M = shard rows) per rank;

then the kv_norm RMS kernel (``rms_norm``, engine eps) on each, and compares all T rows with
  kv:      ref = x.double() @ W.double().T (W: the FP16 weights the GEMM multiplies, ``Planes.restore``);
  kv_norm: ref * rsqrt(mean(ref^2) + eps) * w in FP64 (from the unrounded ref).
Metrics: rel L2, max abs and mean abs error vs the unrounded FP64 value, and ``not_rounded``: FP16 outputs that are
not the correctly rounded (nearest-even) FP64 value. Outputs whose rounding the FP64 error bound (gamma_K * |x||W|,
propagated through the norm) cannot decide are excluded from ``not_rounded`` and counted in ``undecided``.
``fp16_floor`` is the correctly rounded reference itself (the best any FP16 output can do); ``kv_norm.exact_input``
is the RMS kernel applied to the correctly rounded kv (the norm's own error).

Sources: ``real`` = the checkpoint's layer-0 attn_kv (replicated on every rank, so rank 0's is every rank's) and the
real layer-0 attention input of the longest prompt of a tokenized corpus (embedding rows through collapse_hc with
pre = e0 and attn_norm, as Target.begin/layers build it); ``--layers`` adds deeper layers' attn_kv / attn_norm on the
same embedding rows (a stand-in input: their true inputs need the whole model). ``synthetic`` = the random Q8_0
planes and RMS-normalized rows of ds41_sp_rows_check.py (same seeds and draw order, so the same operands as its
recorded mismatch).

cuBLAS path: the kernels torch.matmul launches at each M (torch.profiler, CUDA activity; empty list = the profiler
recorded none), with the matmul settings. ``--backends`` also runs the existing dense_backends candidates
(cublaslt: zero-workspace heuristic per geometry; cutlass: fixed 128x128x32 tile, no split-K) at both M sizes.
Pinning the full-M cuBLAS algorithm for shard M is not available in the codebase (dense_backends selects
cublasLtMatmulAlgoGetHeuristic per prepared geometry and exposes no algorithm handle); none is implemented here.

Verdict ``new_not_less_accurate``: on every source, T, stage (kv, kv_norm), new <= old for rel_l2, max_abs and
mean_abs (no noise allowance: both paths are deterministic), and new not_rounded <= 1.01 * old not_rounded.

  python ds41_sp_kv_accuracy.py OUT.json --config CONFIG.json --tokens-file TOKENS.json [--layers 0,1,..]
                                         [--backends]
"""

import argparse
import json
import os

import numpy as np
import torch

TOKENS = (576, 577, 1023, 1024, 1025, 2048, 4100, 6000, 8192)
HIDDEN = 5120
WORLD = 8
METRICS = ("rel_l2", "max_abs", "mean_abs", "not_rounded")
COUNT_TOLERANCE = 0.01       # not_rounded: new <= old * (1 + COUNT_TOLERANCE)
U64 = 2.0 ** -53


def _round16(v, bound):
    """(correctly rounded FP16 of FP64 ``v`` as FP64, mask of outputs whose rounding ``bound`` cannot decide)."""
    a = v.abs()
    if float(a.max()) >= 65520.0:
        raise ValueError("reference exceeds the FP16 range")
    base = a.half().view(torch.int16).int()          # within one FP16 step of the nearest value; a >= 0

    def value(bits):
        return bits.clamp(0, 0x7BFF).short().view(torch.float16).double()

    c0 = value(base)
    below = c0 <= a
    lo = torch.where(below, c0, value(base - 1))
    hi = torch.where(c0 >= a, c0, value(base + 1))
    lo_bits = torch.where(below, base, base - 1).clamp(0, 0x7BFF)
    d_lo, d_hi = a - lo, hi - a
    pick_lo = (d_lo < d_hi) | ((d_lo == d_hi) & (lo_bits % 2 == 0))
    r = torch.where(pick_lo, lo, hi)
    undecided = (lo != hi) & ((a - (lo + hi) / 2).abs() <= bound)
    return torch.where(v < 0, -r, r), undecided


def _metrics(got, ref, rounded, undecided):
    g = got.double()
    d = g - ref
    return {"rel_l2": float(d.norm() / ref.norm()), "max_abs": float(d.abs().max()),
            "mean_abs": float(d.abs().mean()), "not_rounded": int(((g != rounded) & ~undecided).sum())}


def _kernels(fn):
    """CUDA kernel names launched by ``fn`` (one warm call first)."""
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sorted({e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA})


class _Backends:
    """dense_backends candidates at one geometry per plan (``--backends``)."""

    def __init__(self, names):
        from providerone.cuda.sm70 import dense_backends
        self.mod, self.names = dense_backends, names

    def run(self, name, xs, weight):
        """FP16 outputs for each input of ``xs`` (one Context per call; plans retire with it)."""
        index = torch.cuda.current_device()
        outs = []
        with self.mod.Context(index, backend=name, max_plans=len(xs)) as context:
            for x in xs:
                out = torch.empty(x.shape[0], weight.shape[0], dtype=torch.float16, device=x.device)
                self.mod.prepare(context, x, weight, out).run(x, weight, out)
                outs.append(out)
            torch.cuda.synchronize()
        return outs


def evaluate(label, qa_kv, kv_member, kv_norm_w, x_all, eps, backends):
    from providerone.families.deepseek_v4.cuda.kernels.norm import rms_norm
    from providerone.families.deepseek_v4.cuda.target import SP_MIN, Shard

    k = x_all.shape[1]
    weight = kv_member.restore(torch.empty(kv_member.n, k, dtype=torch.float16, device=x_all.device))
    xd, wd = x_all.double(), weight.double()
    ref = xd @ wd.t()
    gemm_bound = (k * U64 / (1 - k * U64)) * (xd.abs() @ wd.abs().t())
    del xd, wd
    rnd, und = _round16(ref, gemm_bound)
    w = kv_norm_w.double()
    scale = torch.rsqrt(ref.square().mean(-1, keepdim=True) + eps)
    ref_n = ref * scale * w
    rho = gemm_bound.norm(dim=-1, keepdim=True) / ref.norm(dim=-1, keepdim=True)
    norm_bound = 2 * (w.abs() * scale * (gemm_bound + ref.abs() * rho)) + 1e-14 * ref_n.abs()
    rnd_n, und_n = _round16(ref_n, norm_bound)
    out = {}
    for tokens in TOKENS:
        if tokens < SP_MIN or tokens > x_all.shape[0]:
            raise ValueError(f"{tokens} rows: outside the sequence-parallel path or the source's rows")
        x = x_all[:tokens].contiguous()
        shards = [Shard.of(tokens, r, WORLD) for r in range(WORLD)]
        old = qa_kv(x)[1]
        new = torch.cat([qa_kv(s.take(x).contiguous())[1] for s in shards])
        direct = torch.matmul(x, weight.t())
        sizes = sorted({s.rows for s in shards})
        r, u, rn, un = ref[:tokens], und[:tokens], ref_n[:tokens], und_n[:tokens]
        kv_arms = {"old": old, "new": new}
        norm_arms = {name: rms_norm(v, kv_norm_w, eps) for name, v in kv_arms.items()}
        norm_arms["exact_input"] = rms_norm(rnd[:tokens].half(), kv_norm_w, eps)
        entry = {
            "shard_rows": sizes,
            "kv_bits_equal": bool(torch.equal(old.view(torch.int16), new.view(torch.int16))),
            "group_is_matmul": bool(torch.equal(old.view(torch.int16), direct.view(torch.int16))),
            "undecided": {"kv": int(u.sum()), "kv_norm": int(un.sum())},
            "outputs": old.numel(),
            "kv": {"fp16_floor": _metrics(rnd[:tokens].half(), r, rnd[:tokens], u),
                   **{n: _metrics(v, r, rnd[:tokens], u) for n, v in kv_arms.items()}},
            "kv_norm": {"fp16_floor": _metrics(rnd_n[:tokens].half(), rn, rnd_n[:tokens], un),
                        **{n: _metrics(v, rn, rnd_n[:tokens], un) for n, v in norm_arms.items()}},
            "cublas_kernels": {str(m): _kernels(lambda m=m: torch.matmul(x[:m], weight.t()))
                               for m in (tokens, *sizes)},
        }
        if backends is not None:
            entry["backends"] = {}
            for name in backends.names:
                try:
                    full, *parts = backends.run(name, [x, *(s.take(x).contiguous() for s in shards)], weight)
                except RuntimeError as error:      # reported, not hidden: the candidate is unavailable in this image
                    entry["backends"][name] = {"error": str(error)}
                    continue
                part = torch.cat(parts)
                entry["backends"][name] = {
                    "row_invariant": bool(torch.equal(full.view(torch.int16), part.view(torch.int16))),
                    "full_m": _metrics(full, r, rnd[:tokens], u), "shard_m": _metrics(part, r, rnd[:tokens], u),
                    "full_m_norm": _metrics(rms_norm(full, kv_norm_w, eps), rn, rnd_n[:tokens], un),
                    "shard_m_norm": _metrics(rms_norm(part, kv_norm_w, eps), rn, rnd_n[:tokens], un)}
        out[str(tokens)] = entry
        print(label, tokens, "kv old/new rel_l2 %.6e / %.6e not_rounded %d / %d" % (
            entry["kv"]["old"]["rel_l2"], entry["kv"]["new"]["rel_l2"], entry["kv"]["old"]["not_rounded"],
            entry["kv"]["new"]["not_rounded"]), flush=True)
    return out


def synthetic():
    """ds41_sp_rows_check.py's operands: the same seeds and draw order (unused draws kept to align the streams)."""
    from providerone.cuda.sm70 import ds41_dense
    from providerone.families.deepseek_v4.cuda.kernels.norm import rms_norm
    from ds41_sp_rows_check import EPS, _q8_rows

    rng = np.random.default_rng(5)
    torch.manual_seed(5)
    members = []
    for n in (1280, 512):
        planes = ds41_dense.Planes(ds41_dense.Q8, n, HIDDEN, "cuda")
        planes.pack(_q8_rows(n, HIDDEN, rng), 8, 0)
        members.append(planes)
    qa_kv = ds41_dense.Group(members, ds41_dense.Scratch("cuda"))
    norms = {name: torch.rand(n, device="cuda") + 0.5 for name, n in
             (("q", 1280), ("kv", 512), ("comp", 512), ("attn", HIDDEN))}
    torch.randn(32, HIDDEN, device="cuda")
    torch.randn(512, HIDDEN, device="cuda")
    for _ in range(2):
        torch.randint(-127, 128, (512, HIDDEN), device="cuda")
    x = rms_norm((torch.randn(max(TOKENS), HIDDEN, device="cuda") * 3).half(), norms["attn"], EPS)
    return qa_kv, members[1], norms["kv"], x, EPS


def real(config_path, tokens_path, layers):
    """Yield (layer, qa_kv group, kv planes, kv_norm weight, attention input rows, eps) from the checkpoint."""
    from pathlib import Path

    from providerone.cuda.sm70 import ds41_dense
    from providerone.families.deepseek_v4.cuda.kernels.mhc import collapse_hc
    from providerone.families.deepseek_v4.cuda.staging import Staging
    from providerone.families.deepseek_v4.cuda.weights import Geometry, Loader, Shards

    raw = json.loads(Path(config_path).read_text())
    g = Geometry.from_config(raw)
    docs = json.loads(Path(tokens_path).read_text())["documents"]
    doc = max(docs, key=lambda d: len(d["prompt"]))
    if len(doc["prompt"]) < max(TOKENS):
        raise ValueError(f"the longest prompt has {len(doc['prompt'])} tokens, fewer than {max(TOKENS)}")
    ids = np.asarray(doc["prompt"][:max(TOKENS)], dtype=np.int64)
    device = torch.device("cuda", torch.cuda.current_device())
    shards = Shards(Path(raw["gguf_file"]), Path(raw["engram_file"]))
    staging = Staging()
    try:
        loader = Loader(shards, 0, device, staging)
        t, table = shards.rows("token_embd.weight")
        if t.ggml_type != 13:
            raise ValueError("token_embd must be Q5_K")
        uniq, local = np.unique(ids, return_inverse=True)
        rows = torch.empty(len(ids), g.hidden, dtype=torch.float16, device=device)
        ds41_dense.q5k_rows(torch.from_numpy(np.ascontiguousarray(table[uniq])).to(device),
                            torch.from_numpy(local.astype(np.int64)).to(device), 0, rows)
        # Target.begin: FP32 HC stream of hc copies, pre = e0; Target.layers: collapse_hc(hidden, pre, attn_norm)
        hidden = rows.float()[:, None].expand(-1, g.hc, -1).contiguous()
        pre = torch.zeros(len(ids), g.hc, device=device, dtype=torch.float32)
        pre[:, 0] = 1
        scratch = ds41_dense.Scratch(device)
        for i in layers:
            p = f"blk.{i}."
            wq_a, wkv = loader.planes(p + "attn_q_a.weight"), loader.planes(p + "attn_kv.weight")
            x = collapse_hc(hidden, pre, loader.floating(p + "attn_norm.weight", torch.float32))
            yield (i, ds41_dense.Group([wq_a, wkv], scratch), wkv,
                   loader.floating(p + "attn_kv_a_norm.weight", torch.float32), x, g.eps, doc["id"])
    finally:
        staging.close()
        shards.close()


def _verdict(results):
    failures = []
    for source, per_tokens in results.items():
        for tokens, entry in per_tokens.items():
            for stage in ("kv", "kv_norm"):
                old, new = entry[stage]["old"], entry[stage]["new"]
                for m in METRICS:
                    limit = old[m] * (1 + COUNT_TOLERANCE) if m == "not_rounded" else old[m]
                    if new[m] > limit:
                        failures.append({"source": source, "tokens": int(tokens), "stage": stage, "metric": m,
                                         "old": old[m], "new": new[m]})
    return not failures, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out")
    parser.add_argument("--config", required=True, help="config.json of the served model directory")
    parser.add_argument("--tokens-file", required=True,
                        help="corpus-long2.ds41.tokens.json of tools/quality_eval/build_corpora.py")
    parser.add_argument("--layers", default="0", help="comma-separated layers (only 0 has its true input rows)")
    parser.add_argument("--backends", action="store_true", help="also run dense_backends cublaslt and cutlass")
    args = parser.parse_args()

    from providerone.cuda.sm70 import ds41_dense
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False       # as engine.py sets it
    ds41_dense.prepare()
    backends = _Backends(("cublaslt", "cutlass")) if args.backends else None
    results, inputs = {}, {}
    with torch.no_grad():
        qa_kv, member, norm_w, x, eps = synthetic()
        results["synthetic"] = evaluate("synthetic", qa_kv, member, norm_w, x, eps, backends)
        del qa_kv, member, norm_w, x
        torch.cuda.empty_cache()
        for layer, qa_kv, member, norm_w, x, eps, doc in real(args.config, args.tokens_file,
                                                             [int(v) for v in args.layers.split(",")]):
            name = f"real_layer{layer}"
            inputs[name] = {"document": doc, "true_attention_input": layer == 0}
            results[name] = evaluate(name, qa_kv, member, norm_w, x, eps, backends)
            del qa_kv, member, norm_w, x
            torch.cuda.empty_cache()
    ok, failures = _verdict(results)
    blas = getattr(torch.backends.cuda, "preferred_blas_library", None)
    report = {
        "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "matmul": {"allow_fp16_reduced_precision_reduction":
                   torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                   "preferred_blas_library": str(blas()) if blas else None,
                   "env": {k: v for k, v in os.environ.items() if k.startswith(("CUBLAS", "CUBLASLT", "TORCH_BLAS"))}},
        "pin_full_m_algorithm": "not available: dense_backends.cublaslt takes cublasLtMatmulAlgoGetHeuristic per "
                                "prepared geometry and exposes no algorithm handle; no new wrapper implemented",
        "tokens": TOKENS, "inputs": inputs, "count_tolerance": COUNT_TOLERANCE,
        "new_not_less_accurate": ok, "failures": failures, "results": results}
    text = json.dumps(report, indent=1)
    with open(args.out, "w") as f:
        f.write(text + "\n")
    print(json.dumps({k: report[k] for k in ("new_not_less_accurate", "failures", "matmul")}, indent=1))


if __name__ == "__main__":
    main()
