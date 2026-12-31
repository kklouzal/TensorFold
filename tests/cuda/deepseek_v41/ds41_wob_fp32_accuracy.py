"""One V100: D-WOB, the prompt wo_b partial written FP32 by cuBLAS (``Group.gemm``) instead of FP16 then widened.

Target.attention's GEMM band (rows > ds41_dense.ROWS_BAND: every prompt chunk, sequence-parallel from SP_MIN rows)
formerly ran ``wo_b`` as restore + torch.matmul (FP16 output: the FP32 accumulator rounded to FP16), then widened
that partial into the cross-rank sum's FP32 send (``Shard.padded`` / ``Collectives.sum``'s ``partial.float()``).
Now cuBLAS writes the FP32 accumulator into the send itself. This script simulates the 8 TP ranks of one layer on
one GPU with each rank's real wo_b column slice ([5120, 1024], Q5_K planes, ``Loader.row_planes``) and its real
wo_a output group (``Loader.planes`` rows [1024 r, +1024)), and compares

  old   per rank fp16 partial = wo_b(wo_a(o_r)) (the former path); sum = fp16(sum_r float(partial_r));
  new   per rank fp32 partial = wo_b.gemm(wo_a(o_r));                 sum = fp16(sum_r partial_r);

against FP64: ref_r = p_r.double() @ W_r.double().T (p_r: the FP16 wo_a output both arms multiply; W_r: the FP16
weights the GEMM multiplies, ``Planes.restore``), total = sum_r ref_r. The cross-rank sum is taken in rank order
in FP32 (NCCL's own order differs; it is the same for both arms). Inputs o_r: seeded N(0, 1) FP16 rows of the
attention output width (4096 per rank; a stand-in, the true rows need the whole model). Metrics as
ds41_sp_kv_accuracy.py (rel L2, max abs, mean abs, ``not_rounded`` of the FP16 sum vs the correctly rounded
total; outputs whose rounding the error bound cannot decide are excluded and counted in ``undecided``).

Verdict ``new_not_less_accurate``: every T, both stages (partial, sum), new <= old for rel_l2, max_abs, mean_abs, and
new not_rounded <= old not_rounded (both deterministic; no allowance).

Timing (``--reps``): per T, CUDA-event medians of the former and new tail of one rank's attention after wo_a, in
alternating rounds (A B B A): sequence-parallel (T >= SP_MIN: send buffer, zero tail) or ordinary (T < SP_MIN:
the FP32 copy Collectives.sum makes); the collective itself is outside both (identical). Peak allocated bytes and the
CUDA kernels of each arm are reported. Single-GPU evidence only: adoption needs the serving A/B.

  python ds41_wob_fp32_accuracy.py OUT.json --config CONFIG.json [--layer 3] [--reps 50]
"""

import argparse
import json
import statistics

import torch
from ds41_sp_kv_accuracy import U64, _kernels, _metrics, _round16

TOKENS = (65, 256, 1023, 1024, 1025, 4100, 8192)
WORLD = 8
O_WIDTH = 4096                  # one output group's attention rows per rank (8 heads x 512)
METRICS = ("rel_l2", "max_abs", "mean_abs", "not_rounded")


def load(config_path, layer):
    """Every rank's (wo_a Group, wo_b Group, wo_b planes) of ``layer`` (one Scratch: one stream order)."""
    from pathlib import Path

    from providerone.cuda.sm70 import ds41_dense
    from providerone.families.deepseek_v4.cuda.staging import Staging
    from providerone.families.deepseek_v4.cuda.weights import Geometry, Loader, Shards

    raw = json.loads(Path(config_path).read_text())
    g = Geometry.from_config(raw)
    device = torch.device("cuda", torch.cuda.current_device())
    shards = Shards(Path(raw["gguf_file"]), Path(raw["engram_file"]))
    staging = Staging()
    scratch = ds41_dense.Scratch(device)
    ranks = []
    try:
        p = f"blk.{layer}."
        for rank in range(WORLD):
            loader = Loader(shards, rank, device, staging)
            wo_a = loader.planes(p + "attn_output_a.weight", rows=(rank * g.o_lora, g.o_lora))
            wo_b = loader.row_planes(p + "attn_output_b.weight")
            ranks.append((ds41_dense.Group([wo_a], scratch), ds41_dense.Group([wo_b], scratch), wo_b))
    finally:
        staging.close()
        shards.close()
    return ranks


class _Partial:
    """rel L2 / max abs / mean abs of every rank's partial vs its FP64 product, accumulated rank by rank."""

    def __init__(self):
        self.num, self.den, self.max, self.abs, self.count = 0.0, 0.0, 0.0, 0.0, 0

    def add(self, got, ref):
        d = got.double() - ref
        self.num += float(d.square().sum())
        self.den += float(ref.square().sum())
        self.max = max(self.max, float(d.abs().max()))
        self.abs += float(d.abs().sum())
        self.count += d.numel()

    def result(self):
        return {"rel_l2": (self.num / self.den) ** 0.5, "max_abs": self.max, "mean_abs": self.abs / self.count,
                "not_rounded": 0}       # FP32 partials have no FP16 rounding to count; see the sum stage


def accuracy(ranks, tokens):
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    partial = {"old": _Partial(), "new": _Partial()}
    total = bound = magnitude = old_sum = new_sum = None
    for wo_a, wo_b, planes in ranks:
        o = torch.randn(tokens, O_WIDTH, generator=gen, device="cuda").half()
        p = wo_a(o)[0]
        old = wo_b(p)[0]
        new = wo_b.gemm(p, [torch.empty(tokens, planes.n, dtype=torch.float32, device="cuda")])[0]
        w = planes.restore(torch.empty(planes.n, planes.k, dtype=torch.float16, device="cuda")).double()
        pd = p.double()
        ref = pd @ w.t()
        product_bound = (planes.k * U64 / (1 - planes.k * U64)) * (pd.abs() @ w.abs().t())
        del w, pd
        partial["old"].add(old, ref)
        partial["new"].add(new, ref)
        if total is None:       # the cross-rank sum in rank order, FP32 (both arms)
            total, bound, magnitude, old_sum, new_sum = ref, product_bound, ref.abs(), old.float(), new.clone()
        else:
            total += ref
            bound += product_bound
            magnitude += ref.abs()
            old_sum += old.float()
            new_sum += new
        del ref, product_bound
    # the FP64 reference's own error (the 8 rank products) plus the 8-term FP32 sum's (gamma_7 * sum |partial|)
    bound += 7 * 2.0 ** -24 / (1 - 7 * 2.0 ** -24) * 1.0001 * magnitude
    del magnitude
    rounded, undecided = _round16(total, bound)
    arms = {"old": old_sum.half(), "new": new_sum.half(), "fp16_floor": rounded.half()}
    return {
        "partial": {name: acc.result() for name, acc in partial.items()},
        "sum": {name: _metrics(v, total, rounded, undecided) for name, v in arms.items()},
        "undecided": int(undecided.sum()), "outputs": total.numel(),
        "partial_kernels": {"old": _kernels(lambda: ranks[0][1](p)), "new": _kernels(
            lambda: ranks[0][1].gemm(p, [torch.empty(tokens, ranks[0][2].n, dtype=torch.float32,
                                                      device="cuda")]))},
    }


def timing(ranks, tokens, reps):
    """(old ms, new ms, old peak bytes, new peak bytes) of rank 0's tail after wo_a."""
    from providerone.families.deepseek_v4.cuda.target import SP_MIN, Shard

    wo_b, n = ranks[0][1], ranks[0][2].n
    p = torch.randn(tokens, ranks[0][2].k, device="cuda").half()
    shard = Shard.of(tokens, 0, WORLD) if tokens >= SP_MIN else None

    def old():
        partial = wo_b(p)[0]
        if shard is not None:            # the former Shard.padded
            out = torch.empty(shard.size * WORLD, n, dtype=torch.float32, device="cuda")
            out[:tokens].copy_(partial)
            out[tokens:].zero_()
            return out
        return partial.float().contiguous()      # Collectives.sum's NCCL-path widening

    def new():
        if shard is not None:
            send = shard.send(n, p.device)
            wo_b.gemm(p, [send[:tokens]])
            return send
        return wo_b.gemm(p, [torch.empty(tokens, n, dtype=torch.float32, device="cuda")])[0]

    def peak(fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = fn()
        torch.cuda.synchronize()
        result = torch.cuda.max_memory_allocated() - base
        del out
        return result

    def run(fn):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / reps

    for fn in (old, new, old, new):
        fn()
    times = {"old": [], "new": []}
    for round_ in range(8):            # A B B A pairs
        order = ("old", "new") if round_ % 2 == 0 else ("new", "old")
        for name in order:
            times[name].append(run(old if name == "old" else new))
    return {"ms_old": statistics.median(times["old"]), "ms_new": statistics.median(times["new"]),
            "rounds_ms": times, "peak_bytes_old": peak(old), "peak_bytes_new": peak(new),
            "path": "sequence-parallel" if shard is not None else "ordinary",
            "kernels": {"old": _kernels(old), "new": _kernels(new)}}


def _verdict(results):
    failures = []
    for tokens, entry in results.items():
        for stage in ("partial", "sum"):
            old, new = entry[stage]["old"], entry[stage]["new"]
            for m in METRICS:
                if new[m] > old[m]:
                    failures.append({"tokens": int(tokens), "stage": stage, "metric": m, "old": old[m],
                                     "new": new[m]})
    return not failures, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out")
    parser.add_argument("--config", required=True, help="config.json of the served model directory")
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--reps", type=int, default=50, help="calls per timed round (0: accuracy only)")
    args = parser.parse_args()

    from providerone.cuda.sm70 import ds41_dense
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False       # as engine.py sets it
    ds41_dense.prepare()
    results, timings = {}, {}
    with torch.no_grad():
        ranks = load(args.config, args.layer)
        for tokens in TOKENS:
            results[str(tokens)] = entry = accuracy(ranks, tokens)
            old, new = entry["sum"]["old"], entry["sum"]["new"]
            print(tokens, f"sum rel_l2 old/new {old['rel_l2']:.6e} / {new['rel_l2']:.6e} "
                          f"not_rounded {old['not_rounded']} / {new['not_rounded']}", flush=True)
            torch.cuda.empty_cache()
            if args.reps:
                timings[str(tokens)] = t = timing(ranks, tokens, args.reps)
                print(tokens, t["path"], f"ms old/new {t['ms_old']:.4f} / {t['ms_new']:.4f} peak MiB "
                      f"{t['peak_bytes_old'] / 2**20:.1f} / {t['peak_bytes_new'] / 2**20:.1f}", flush=True)
    ok, failures = _verdict(results)
    blas = getattr(torch.backends.cuda, "preferred_blas_library", None)
    report = {
        "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "layer": args.layer, "tokens": TOKENS, "reps": args.reps,
        "matmul": {"allow_fp16_reduced_precision_reduction":
                   torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                   "preferred_blas_library": str(blas()) if blas else None},
        "new_not_less_accurate": ok, "failures": failures, "results": results, "timing": timings}
    with open(args.out, "w") as f:
        f.write(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("new_not_less_accurate", "failures")}, indent=1))


if __name__ == "__main__":
    main()
