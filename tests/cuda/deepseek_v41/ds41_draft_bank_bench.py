"""DSpark requestwise attention projections (DW16): FP16 banks with FP32 arithmetic against the former FP32 SGEMM over
widened banks, on the served drafter's TP8 rank-0 weights (one V100).

  python ds41_draft_bank_bench.py DRAFTER_ROOT BASE_DIR OUT.json

DRAFTER_ROOT holds ``ft/``, ``official/config.json`` and ``embed/`` (the target's BF16 ``embed.weight`` shard).
BASE_DIR holds the former ``dspark_stage0.py`` and ``dspark_stage0_kernels.py`` (imported inside the package as
``_base_*``): the incumbent path, run in the same process on FP32-widened copies of the banks (wkv widened per call).

Realistic operands: each of 8 slots gets a 128-row window built like the serving context rows (taps of target
embedding rows of random tokens -> main_proj -> main_norm -> per-stage wkv / kv_norm / RoPE / QDQ, the oracle's
``dspark_reference`` functions), and proposals embed [anchor, NOISE x 4] with the target embedding. The incumbent
head forward is run eagerly for B = 1, 4, 8 requests (M = 5, 20, 40 rows) and every bank GEMM operand is recorded
(two independent contexts, seeds 0 and 1).

GEMM options (FP16 rows, FP16 bank [N, K] -> FP32 [M, N]):
  base     FP32 rows @ widened FP32 bank (cuBLAS SGEMM; wkv widened per call): the incumbent
  k16      dense_small.matmul_k16 through dspark_stage0._bank (the serving path): WMMA, fresh 16-K partials summed
           round-to-nearest per 64/128-K chunk, chunks added to the running sum
  chain    dense_small.matmul (WMMA accumulator chained through the tensor core; passes of <= 32 rows)
  tc       torch.mm(x, w.T, out_dtype=FP32): cuBLAS FP16 GEMM, CUBLAS_COMPUTE_32F (tensor cores)
  ped      cublasGemmEx FP16 inputs, CUBLAS_COMPUTE_32F_PEDANTIC (no tensor cores), FP32 output (ctypes, bench only)
  tri_fma  Triton split-K, FP16 loads widened to FP32, FP32 IEEE dot (FMA), splits summed by ATen
  tri_mma  Triton split-K, FP16 tl.dot (Triton 3.2 MMAv1 m8n8k4, FP32 accumulator), splits summed by ATen

Outputs: accuracy against the FP64 product per (bank, M, option); CUDA-graph microbench of the 15 bank GEMMs of a
draft forward and of each bank over the 3 stages; the head forward (B = 1..8) in CUDA graphs per option; the
forward's output rows against the forward with FP64 bank products. Timing rounds alternate the option order.
"""


import ctypes
import dataclasses
import importlib.util
import json
import math
import statistics
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import fma_dot_acc, jit, tl

PKG = "tensorfold.families.deepseek_v4.cuda"
DEV = torch.device("cuda", 0)
BANKS = ("wq_a", "wkv", "wq_b", "wo_a", "wo_b")
SHAPE_BANK = {(5120, 1280): "wq_a", (5120, 512): "wkv", (1280, 4096): "wq_b", (4096, 1024): "wo_a",
              (1024, 5120): "wo_b"}          # base _shared's matrix (K, N) -> bank
OPTIONS = ("base", "k16", "chain", "tc", "ped", "tri_fma", "tri_mma")
ROW_SETS = (1, 4, 8)
T0 = time.time()


def log(*args):
    print(f"[{time.time() - T0:7.1f}s]", *args, flush=True)


# ------------------------------------------------------------------------------------------------ setup
def load_base(base_dir: Path):
    def load(name, path, fix=None):
        source = path.read_text()
        if fix:
            source = fix(source)
        spec = importlib.util.spec_from_loader(f"{PKG}.{name}", loader=None)
        module = importlib.util.module_from_spec(spec)
        module.__package__, module.__file__ = PKG, str(path)
        sys.modules[spec.name] = module
        exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)  # noqa: S102 -- the former source
        return module

    load("_base_stage0_kernels", base_dir / "dspark_stage0_kernels.py")
    return load("_base_stage0", base_dir / "dspark_stage0.py",
                lambda s: s.replace("from . import dspark_stage0_kernels as k", "from . import _base_stage0_kernels as k"))


def embed_rows(path: Path, ids):
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    meta = header["embed.weight"]
    rows, cols = meta["shape"]
    data = np.memmap(path, dtype=np.uint16, mode="r", offset=8 + size + meta["data_offsets"][0], shape=(rows, cols))
    bits = np.asarray(data[np.asarray(ids)]).astype(np.uint32) << 16
    return torch.from_numpy(bits.view(np.float32)).to(DEV).half()


# --------------------------------------------------------------------------------------------- options
_CUBLAS = ctypes.CDLL("libcublas.so.12")
_CUBLAS.cublasGemmEx.restype = ctypes.c_int
_CUBLAS.cublasGemmEx.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 5 + [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_ONE, _ZERO = ctypes.c_float(1.0), ctypes.c_float(0.0)


def _rows2d(rows):
    return rows.reshape(-1, rows.shape[-1])


def opt_ped(rows, weight, workspace=None):
    x = _rows2d(rows)
    m, k = x.shape
    n = weight.shape[0]
    assert x.stride(1) == 1 and weight.is_contiguous()
    out = torch.empty(m, n, dtype=torch.float32, device=x.device)
    status = _CUBLAS.cublasGemmEx(torch.cuda.current_blas_handle(), 1, 0, n, m, k, ctypes.byref(_ONE),
                                  weight.data_ptr(), 2, k, x.data_ptr(), 2, x.stride(0), ctypes.byref(_ZERO),
                                  out.data_ptr(), 0, n, 69, -1)      # CUDA_R_16F=2, R_32F=0, COMPUTE_32F_PEDANTIC=69
    assert status == 0, status
    return out.view(*rows.shape[:-1], n)


def opt_tc(rows, weight, workspace=None):
    return torch.mm(_rows2d(rows), weight.t(), out_dtype=torch.float32).view(*rows.shape[:-1], weight.shape[0])


def opt_chain(rows, weight, workspace):
    from tensorfold.cuda.sm70 import dense_small
    x = _rows2d(rows)
    out = torch.empty(x.shape[0], weight.shape[0], dtype=torch.float32, device=x.device)
    for first in range(0, x.shape[0], 32):
        dense_small.matmul(x[first:first + 32], weight, out[first:first + 32], workspace)
    return out.view(*rows.shape[:-1], weight.shape[0])


@jit
def _split_parts(x, w, parts, M, N, K, ldx, KS, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 FMA: tl.constexpr):
    pn = tl.program_id(0)
    ps = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(ps * KS, ps * KS + KS, BK):
        a = tl.load(x + rm[:, None] * ldx + k0 + rk[None, :], mask=rm[:, None] < M, other=0.0)
        b = tl.load(w + rn[None, :] * K + k0 + rk[:, None])
        if FMA:
            acc = fma_dot_acc(a, b, acc)
        else:
            acc = tl.dot(a, b, acc)
    tl.store(parts + ps * M * N + rm[:, None] * N + rn[None, :], acc, mask=rm[:, None] < M)


def _triton(rows, weight, fma):
    x = _rows2d(rows)
    m, k = x.shape
    n = weight.shape[0]
    bm, bn, bk = (16 if m <= 16 else 32 if m <= 32 else 64), 64, 32
    tiles = n // bn
    splits = max(1, min(k // bk, 240 // tiles))
    while k % (splits * bk):
        splits -= 1
    parts = torch.empty(splits, m, n, dtype=torch.float32, device=x.device)
    _split_parts[(tiles, splits)](x, weight, parts, m, n, k, x.stride(0), k // splits, BM=bm, BN=bn, BK=bk, FMA=fma,
                            num_warps=4)
    out = parts.sum(0) if splits > 1 else parts[0]
    return out.view(*rows.shape[:-1], n)


def opt_tri_fma(rows, weight, workspace=None):
    return _triton(rows, weight, True)


def opt_tri_mma(rows, weight, workspace=None):
    return _triton(rows, weight, False)


def new_options():
    from tensorfold.families.deepseek_v4.cuda import dspark_stage0 as stage0
    return {"k16": stage0._bank, "chain": opt_chain, "tc": opt_tc, "ped": opt_ped, "tri_fma": opt_tri_fma,
            "tri_mma": opt_tri_mma}


# ------------------------------------------------------------------------------------------------ context
class Bench:
    def __init__(self, root: Path, base_dir: Path):
        from tensorfold.families.deepseek_v4.cuda import dspark_stage0 as stage0
        from tensorfold.families.deepseek_v4.cuda import dspark_weights as dw
        from tensorfold.families.deepseek_v4.cuda.dspark_head import DSparkHead, LocalComm

        self.dw, self.stage0 = dw, stage0
        self.base = load_base(base_dir)
        log("loading rank-0 TP8 drafter")
        self.w = dw.load(root / "ft", layout=dw.Layout(0, 8, 4), device=DEV, config_dir=root / "official")
        for s in self.w.stages:
            for name in BANKS:
                assert getattr(s, name).dtype == torch.float16, name
        self.fp32 = [dataclasses.replace(s, wq_a=s.wq_a.float(), wq_b=s.wq_b.float(), wo_a=s.wo_a.float(),
                                         wo_b=s.wo_b.float()) for s in self.w.stages]
        self.head = DSparkHead(self.w, slots=8, comm=LocalComm(), device=DEV)
        self.workspace = self.head._bank_workspace
        assert self.workspace is not None
        ck = dw.Checkpoint(root / "ft")
        codes, scales = dw._dense_fp8_arrays(ck, "mtp.0.main_proj", dw._DENSE_SHAPES["main_proj"], None, None)
        self.main_proj = dw.fp8_block_decode(codes, scales, DEV).half()
        self.embed_path = root / "embed" / "model-00002-of-00048.safetensors"
        self.record = None          # list collecting (stage, bank, rows) of the base path's bank GEMMs
        self.fp64 = False
        self._stage = 0
        original = self.base._shared

        def shared(rows, matrix):
            bank = SHAPE_BANK.get(tuple(matrix.shape))
            if bank is not None and self.record is not None:
                self.record.append((self._stage, bank, rows.reshape(-1, rows.shape[-1]).clone()))
            if bank is not None and self.fp64:
                flat = rows.reshape(-1, rows.shape[-1]).double() @ matrix.double()
                return flat.float().view(*rows.shape[:-1], matrix.shape[-1])
            return original(rows, matrix)

        self.base._shared = shared

    def context(self, seed):
        """Fill the 8 slots' windows and return (anchors, anchor_pos, slots, embed)."""
        from tensorfold.families.deepseek_v4.cuda import dspark_reference as ref
        dw = self.dw
        rng = np.random.default_rng(seed)
        tokens = rng.integers(1000, 120000, size=(8, 130))
        anchors = rng.integers(1000, 120000, size=8)
        ids = np.unique(np.concatenate([tokens.ravel(), anchors, [dw.NOISE]]))
        table = embed_rows(self.embed_path, ids)
        remap = torch.zeros(dw.VOCAB, dtype=torch.int64, device=DEV)
        remap[torch.from_numpy(ids).to(DEV)] = torch.arange(len(ids), device=DEV)
        anchor_pos = torch.tensor([4096 + 977 * s + 131 * seed for s in range(8)], dtype=torch.int64, device=DEV)
        with torch.inference_mode():
            for s in range(8):
                rows = table[remap[torch.from_numpy(tokens[s]).to(DEV)]]
                taps = torch.cat((rows[1:-1], rows[:-2], rows[2:]), 1).contiguous()          # [128, 15360]
                positions = anchor_pos[s] - 128 + torch.arange(128, device=DEV)
                states = ref.rms(ref.linear(taps, self.main_proj), self.w.main_norm)
                for i, st in enumerate(self.w.stages):
                    kv = ref.qdq_fp8(ref.rope(ref.rms(ref.linear(states, st.wkv), st.kv_norm), positions))
                    self.head.ring[s, i, positions % dw.RING] = kv
            self.head.window_start.zero_()

        def embed(ids_):
            return table[remap[ids_]]

        anchors_t = torch.from_numpy(anchors).to(DEV)
        return anchors_t, anchor_pos, torch.arange(8, dtype=torch.int64, device=DEV), embed

    # ---------------------------------------------------------------------------------------- head modes
    def set_mode(self, option):
        head = self.head
        head.__dict__.pop("_requestwise_attention", None)
        if option == "base":
            bench = self

            def base_attention(s, inputs, positions, slots, anchor_pos):
                bench._stage = s.index
                partial = bench.base.attention_partials(bench.fp32[s.index], inputs, positions.view(-1, 5),
                                                        head.ring[:, s.index], slots, anchor_pos, head.window_start,
                                                        head.stage0_frequencies)
                return head.comm.sum(partial.view(-1, partial.shape[-1]), torch.float16)

            head._requestwise_attention = base_attention
        else:
            self.stage0._bank = self.options[option]

    def forward(self, ctx, b):
        anchors, anchor_pos, slots, embed = ctx
        return self.head.forward(anchors[:b], anchor_pos[:b], slots[:b], embed)


# ---------------------------------------------------------------------------------------------- metrics
def errors(out, ref):
    out = out.double()
    err = out - ref
    mag = ref.abs()
    rms = ref.square().mean().sqrt()
    big = mag >= 1e-3 * rms
    rel = err.abs()[big] / mag[big]
    return {
        "n": ref.numel(),
        "sum_abs": float(err.abs().sum()), "max_abs": float(err.abs().max()),
        "sum_rel": float(rel.sum()), "n_rel": int(big.sum()), "max_rel": float(rel.max()),
        "sum_signed": float((err * ref.sign()).sum()),
        "norm_err2": float(err.square().sum()), "norm_ref2": float(ref.square().sum()),
        "fp16_cut_mismatch": int((out.float().half() != ref.half()).sum()),
    }


def merge(items):
    out = {}
    for item in items:
        for key, value in item.items():
            out[key] = max(out.get(key, 0.0), value) if key.startswith("max") else out.get(key, 0) + value
    return {"elements": out["n"], "max_abs": out["max_abs"], "mean_abs": out["sum_abs"] / out["n"],
            "max_rel": out["max_rel"], "mean_rel": out["sum_rel"] / out["n_rel"],
            "norm_rel": math.sqrt(out["norm_err2"] / out["norm_ref2"]),
            "toward_ref_sign": out["sum_signed"] / out["sum_abs"],
            "fp16_cut_mismatch_frac": out["fp16_cut_mismatch"] / out["n"]}


def time_graph(graph, reps):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / reps


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        keep = fn()
    torch.cuda.synchronize()
    return graph, keep


def rounds_timing(graphs, rounds, reps):
    """graphs {key: graph}; alternating order rounds -> {key: [us per replay per round]}."""
    keys = list(graphs)
    for key in keys:                    # warm
        time_graph(graphs[key], 3)
    out = {key: [] for key in keys}
    for r in range(rounds):
        for key in (keys if r % 2 == 0 else keys[::-1]):
            out[key].append(time_graph(graphs[key], reps))
    return out


def summary(samples):
    return {"median_us": statistics.median(samples), "min_us": min(samples), "max_us": max(samples), "rounds": samples}


class _Torch32:
    """``torch`` for dspark_reference with the wo_a einsum accumulated in FP32 (the oracle before 2026-12-05)."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def einsum(equation, *operands):
        return torch.einsum(equation, *(o.float() for o in operands))


def reference_spread(bench, options):
    """tests/cuda/deepseek_v41/test_dspark_reference.py's teacher-forced stages (same cases and inputs): the per-row
    stage update rel L2 of each head option against the oracle with FP32 GEMM accumulation (its form before
    2026-12-05, which shared the former SGEMM's order) and against the FP64-accumulating oracle (the current
    ``dspark_reference``), and of the two oracles against each other (the spread a pure GEMM-order change produces).
    Teacher forcing advances on the FP32 oracle's states."""
    from tensorfold.families.deepseek_v4.cuda import dspark_reference as ref
    head, dw = bench.head, bench.dw
    linear64, torch64 = ref.linear, ref.torch

    def oracle(fp64, *args):
        if not fp64:
            ref.linear = lambda x, w: (x.float() @ w.float().t()).half()
            ref.torch = _Torch32()
        try:
            return ref.stage(*args)
        finally:
            ref.linear, ref.torch = linear64, torch64

    def update(got, out, hidden):
        return ((got - out).flatten(1).norm(dim=-1) / (out - hidden).flatten(1).norm(dim=-1)).tolist()

    rows = {}
    with torch.inference_mode():
        for anchor_pos, seed in ((4096, 1), (130, 2), (40, 3), (20000, 4)):
            g = torch.Generator(device=DEV).manual_seed(seed)
            slot = seed % 4
            head.reset_slot(slot)
            at = torch.arange(anchor_pos - 128, anchor_pos, device=DEV)
            valid = at >= 0
            windows = []
            for i in range(dw.STAGES):
                r = (torch.randn(128, 512, generator=g, device=DEV) * 0.5).half()
                r = torch.where(valid[:, None], r, torch.zeros_like(r))
                head.ring[slot, i, at[valid] % dw.RING] = r[valid]
                windows.append(r)
            table = (torch.randn(dw.BLOCK, dw.HIDDEN, generator=g, device=DEV) * 0.02).half()
            positions = anchor_pos + torch.arange(dw.BLOCK, device=DEV)
            slots, starts = torch.tensor([slot], device=DEV), torch.tensor([anchor_pos], device=DEV)
            hidden, pre = ref.initial(table)
            for s, window in zip(bench.w.stages, windows):
                out, next_pre, _ = oracle(False, bench.w, s, hidden, pre, positions, window, valid)
                out64, _, _ = oracle(True, bench.w, s, hidden, pre, positions, window, valid)
                key = f"p{anchor_pos} stage{s.index}"
                rows.setdefault("oracle64 vs oracle32", {})[key] = update(out64, out, hidden)
                for option in options:
                    bench.set_mode(option)
                    got, _ = head._stage(s, hidden.contiguous(), positions, pre, slots, starts)
                    rows.setdefault(f"{option} vs oracle32", {})[key] = update(got, out, hidden)
                    rows.setdefault(f"{option} vs oracle64", {})[key] = update(got, out64, hidden)
                hidden, pre = out, next_pre
    summary_ = {name: {"max": max(v for r in d.values() for v in r),
                       "mean": statistics.fmean(v for r in d.values() for v in r)} for name, d in rows.items()}
    return {"rows": rows, "summary": summary_}


# ------------------------------------------------------------------------------------------------- main
def main():
    root, base_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    torch.backends.cuda.matmul.allow_tf32 = False
    result = {"device": torch.cuda.get_device_name(DEV), "torch": torch.__version__}
    bench = Bench(root, base_dir)
    bench.options = new_options()
    w = bench.w
    sizes = {name: sum(getattr(s, name).numel() for s in w.stages) for name in BANKS}
    result["bank_elements_3_stages"] = sizes
    result["widened_fp32_bytes_removed"] = 2 * sum(sizes[n] for n in ("wq_a", "wq_b", "wo_a", "wo_b"))

    def save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=1))

    result["reference_spread"] = reference_spread(bench, OPTIONS)
    log("reference spread done", json.dumps(result["reference_spread"]["summary"]))
    save()

    # --- operand capture and end-to-end rows (eager)
    operands = {}         # (seed, b) -> list of (stage, bank, rows FP16)
    e2e = {}
    contexts = {}
    with torch.inference_mode():
        for seed in (0, 1):
            ctx = contexts[seed] = bench.context(seed)
            for b in ROW_SETS:
                bench.set_mode("base")
                bench.record = []
                h_base = bench.forward(ctx, b)
                rec = bench.record
                bench.record = None
                for stage, bank, rows in rec:
                    assert torch.equal(rows.half().float(), rows.float()), (stage, bank, "operand not FP16-exact")
                operands[seed, b] = [(stage, bank, rows.half().contiguous()) for stage, bank, rows in rec]
                assert len(rec) == 15, len(rec)
                bench.fp64 = True
                h64 = bench.forward(ctx, b)
                bench.fp64 = False
                rows_e2e = {"base": h_base}
                for option in bench.options:
                    bench.set_mode(option)
                    rows_e2e[option] = bench.forward(ctx, b)
                for option, h in rows_e2e.items():
                    rel = ((h.double() - h64.double()).norm(dim=-1) / h64.double().norm(dim=-1)).tolist()
                    e2e.setdefault(f"M{5 * b}", {}).setdefault(option, []).extend(rel)
            log("captured seed", seed)
    result["e2e_rel_l2_vs_fp64_banks"] = {
        m: {o: {"median": statistics.median(v), "max": max(v), "mean": statistics.fmean(v), "rows": len(v)}
            for o, v in d.items()} for m, d in e2e.items()}

    # --- accuracy per bank / M / option against FP64
    weights = {(i, name): getattr(s, name) if name != "wo_a" else s.wo_a[0] for i, s in enumerate(w.stages)
               for name in BANKS}
    acc = {}
    with torch.inference_mode():
        for (seed, b), recs in operands.items():
            for stage, bank, rows in recs:
                weight = weights[stage, bank]
                ref64 = rows.double() @ weight.double().t()
                outs = {"base": rows.float() @ weight.float().t()}
                for option, fn in bench.options.items():
                    outs[option] = fn(rows, weight, bench.workspace)
                for option, out in outs.items():
                    acc.setdefault((bank, 5 * b, option), []).append(errors(out, ref64))
    result["accuracy_vs_fp64"] = {f"{bank} M{m} {option}": merge(items) for (bank, m, option), items in acc.items()}
    overall = {}
    for (bank, m, option), items in acc.items():
        overall.setdefault((m, option), []).extend(items)
        overall.setdefault((0, option), []).extend(items)
    result["accuracy_vs_fp64_all_banks"] = {f"{'all M' if m == 0 else f'M{m}'} {option}": merge(items)
                                            for (m, option), items in overall.items()}
    save()
    log("accuracy done")

    # --- microbench: the 15 bank GEMMs of a forward, and each bank over the 3 stages, in CUDA graphs
    micro = {}
    with torch.inference_mode():
        for b in ROW_SETS:
            recs = operands[0, b]
            graphs = {}
            for option in OPTIONS:
                for scope in ("all",) + BANKS:
                    chosen = [(st, bk, rows) for st, bk, rows in recs if scope in ("all", bk)]
                    if option == "base":
                        inputs = [(st, bk, rows.float()) for st, bk, rows in chosen]
                        w32 = {(st, bk): (bench.fp32[st].wo_a[0] if bk == "wo_a" else getattr(bench.fp32[st], bk))
                               for st, bk, _ in chosen}

                        def fn(inputs=inputs, w32=w32):
                            return [rows @ w32[st, bk].float().t() for st, bk, rows in inputs]
                    else:
                        gemm = bench.options[option]

                        def fn(chosen=chosen, gemm=gemm):
                            return [gemm(rows, weights[st, bk], bench.workspace) for st, bk, rows in chosen]
                    graphs[option, scope] = capture(fn)[0]
            timing = rounds_timing(graphs, rounds=6, reps=40)
            for (option, scope), samples in timing.items():
                micro[f"M{5 * b} {scope} {option}"] = summary(samples)
            del graphs
            log("micro done M", 5 * b)
    result["microbench_graph_us"] = micro
    save()

    # --- head forward in CUDA graphs per option, B = 1..8
    head_graphs = {}
    ctx = contexts[0]
    with torch.inference_mode():
        for option in OPTIONS:
            bench.set_mode(option)
            for b in range(1, 9):
                head_graphs[option, b] = capture(lambda b=b: bench.forward(ctx, b))
        timing = rounds_timing({key: g for key, (g, _) in head_graphs.items()}, rounds=4, reps=20)
    result["head_forward_graph_us"] = {f"B{b} M{5 * b} {option}": summary(samples)
                                       for (option, b), samples in timing.items()}
    save()
    log("head timing done; wrote", out_path)


if __name__ == "__main__":
    main()
