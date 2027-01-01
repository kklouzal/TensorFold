"""One V100: how much less exact a prompt's attention sum is with FP16 partials than with FP32 ones.

Target.attention's GEMM band (rows > ds41_dense.ROWS_BAND) writes this rank's ``wo_b`` partial into the cross-rank sum's
operand (``Group.gemm``). That operand is FP16 on the NCCL paths, and NCCL's running sums are FP16 too; before, both were
FP32 and the total was rounded once. This script simulates the 8 TP ranks of one layer on one GPU with each rank's real
wo_b column slice ([5120, 1024], Q5_K planes, ``Loader.row_planes``) and its real wo_a output group (``Loader.planes``
rows [1024 r, +1024)), and compares

  fp32   per rank FP32 partial = wo_b.gemm(wo_a(o_r));  sum = fp16(sum_r partial_r), FP32 running sums;
  fp16   per rank FP16 partial = wo_b.gemm(wo_a(o_r));  sum = the same with every running sum rounded to FP16;

against FP64: ref_r = p_r.double() @ W_r.double().T (p_r: the FP16 wo_a output both arms multiply; W_r: the FP16
weights the GEMM multiplies, ``Planes.restore``), total = sum_r ref_r. The cross-rank sum is taken in rank order
(NCCL's rings start each part of the operand at another rank). Inputs o_r: seeded N(0, 1) FP16 rows of the attention
output width (4096 per rank; a stand-in, the true rows need the whole model). Metrics as ds41_sp_kv_accuracy.py (rel L2,
max abs, mean abs, ``not_rounded`` of the FP16 sum vs the correctly rounded total; outputs whose rounding the error
bound cannot decide are excluded and counted in ``undecided``), and ``largest``: the largest absolute partial or
running sum, to be held against FP16's 65,504.

Timing (``--reps``): per T, CUDA-event medians of the two tails of one rank's attention after wo_a, in alternating
rounds (A B B A): sequence-parallel (T >= SP_MIN: send buffer, zero tail) or ordinary; the collective itself is outside
both. Peak allocated bytes and the CUDA kernels of each arm are reported. The gain on the links and the effect on the
model's loss need the eight GPUs.

  python ds41_wob_sum_accuracy.py OUT.json --config CONFIG.json [--layer 3] [--reps 50]
"""

import argparse
import json
import statistics

import torch
from ds41_sp_kv_accuracy import U64, _kernels, _metrics, _round16

TOKENS = (65, 256, 1023, 1024, 1025, 4100, 8192)
WORLD = 8
O_WIDTH = 4096                  # one output group's attention rows per rank (8 heads x 512)
ARMS = {"fp32": torch.float32, "fp16": torch.float16}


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
        return {"rel_l2": (self.num / self.den) ** 0.5, "max_abs": self.max, "mean_abs": self.abs / self.count}


def _partial(group, p, width, dtype):
    return group.gemm(p, [torch.empty(p.shape[0], width, dtype=dtype, device="cuda")])[0]


def accuracy(ranks, tokens):
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    partial, sums, largest = {arm: _Partial() for arm in ARMS}, {}, dict.fromkeys(ARMS, 0.0)
    total = bound = magnitude = None
    for wo_a, wo_b, planes in ranks:
        o = torch.randn(tokens, O_WIDTH, generator=gen, device="cuda").half()
        p = wo_a(o)[0]
        w = planes.restore(torch.empty(planes.n, planes.k, dtype=torch.float16, device="cuda")).double()
        pd = p.double()
        ref = pd @ w.t()
        product_bound = (planes.k * U64 / (1 - planes.k * U64)) * (pd.abs() @ w.abs().t())
        del w, pd
        for arm, dtype in ARMS.items():
            part = _partial(wo_b, p, planes.n, dtype)
            partial[arm].add(part, ref)
            sums[arm] = part if arm not in sums else sums[arm] + part       # rounded in the arm's dtype
            largest[arm] = max(largest[arm], float(part.abs().max()), float(sums[arm].abs().max()))
        if total is None:
            total, bound, magnitude = ref, product_bound, ref.abs()
        else:
            total += ref
            bound += product_bound
            magnitude += ref.abs()
        del ref, product_bound
    # the FP64 reference's own error (the 8 rank products) plus the 8-term FP32 sum's (gamma_7 * sum |partial|)
    bound += 7 * 2.0 ** -24 / (1 - 7 * 2.0 ** -24) * 1.0001 * magnitude
    del magnitude
    rounded, undecided = _round16(total, bound)
    results = {**{arm: value.half() for arm, value in sums.items()}, "fp16_floor": rounded.half()}
    return {
        "partial": {arm: acc.result() for arm, acc in partial.items()},
        "sum": {arm: _metrics(v, total, rounded, undecided) for arm, v in results.items()},
        "largest": largest, "undecided": int(undecided.sum()), "outputs": total.numel(),
    }


def timing(ranks, tokens, reps):
    """Per arm: the median ms and the peak bytes of rank 0's tail after wo_a, and its kernels."""
    from providerone.families.deepseek_v4.cuda.target import SP_MIN, Shard

    wo_b, n = ranks[0][1], ranks[0][2].n
    p = torch.randn(tokens, ranks[0][2].k, device="cuda").half()
    rows = Shard.of(tokens, 0, WORLD).size * WORLD if tokens >= SP_MIN else tokens

    def tail(dtype):        # Shard.send and the GEMM into its head
        send = torch.empty(rows, n, dtype=dtype, device="cuda")
        send[tokens:].zero_()
        wo_b.gemm(p, [send[:tokens]])
        return send

    def peak(dtype):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = tail(dtype)
        torch.cuda.synchronize()
        result = torch.cuda.max_memory_allocated() - base
        del out
        return result

    def run(dtype):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            tail(dtype)
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / reps

    for dtype in (*ARMS.values(), *ARMS.values()):
        tail(dtype)
    times = {arm: [] for arm in ARMS}
    for round_ in range(8):            # A B B A pairs
        for arm in (list(ARMS) if round_ % 2 == 0 else reversed(ARMS)):
            times[arm].append(run(ARMS[arm]))
    return {arm: {"ms": statistics.median(times[arm]), "rounds_ms": times[arm], "peak_bytes": peak(dtype),
                  "kernels": _kernels(lambda dtype=dtype: tail(dtype))} for arm, dtype in ARMS.items()}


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
            old, new = entry["sum"]["fp32"], entry["sum"]["fp16"]
            print(tokens, f"sum rel_l2 fp32/fp16 {old['rel_l2']:.6e} / {new['rel_l2']:.6e} "
                          f"(x{new['rel_l2'] / old['rel_l2']:.2f}) largest {entry['largest']['fp16']:.1f}", flush=True)
            torch.cuda.empty_cache()
            if args.reps:
                timings[str(tokens)] = t = timing(ranks, tokens, args.reps)
                print(tokens, f"ms fp32/fp16 {t['fp32']['ms']:.4f} / {t['fp16']['ms']:.4f} peak MiB "
                      f"{t['fp32']['peak_bytes'] / 2**20:.1f} / {t['fp16']['peak_bytes'] / 2**20:.1f}", flush=True)
    blas = getattr(torch.backends.cuda, "preferred_blas_library", None)
    report = {
        "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "layer": args.layer, "tokens": TOKENS, "reps": args.reps,
        "matmul": {"allow_fp16_reduced_precision_reduction":
                   torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                   "preferred_blas_library": str(blas()) if blas else None},
        "results": results, "timing": timings}
    with open(args.out, "w") as f:
        f.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
