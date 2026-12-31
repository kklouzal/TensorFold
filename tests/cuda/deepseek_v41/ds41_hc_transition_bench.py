"""DeepSeek-V4.1 fused HC transition on one V100: per-kernel CUDA-graph timings of the pre-2026-12-04 kernels
(v41_hc_transition_oracle) and kernels.mhc_fused, with a bitwise check of every timed configuration (development bench).

Usage: python ds41_hc_transition_bench.py [out.json] [sweep|final]. Shapes are the lane's (hidden 5120, HC 4 x 5120,
mHC fn [24, 20480]). Each graph holds 40 calls with distinct fn and residual tensors (the 40 x 2 MiB of fn exceed
the 6 MiB L2, as 43 layers' weights do). us per call: median of REPS graph timings (20 replays each).
sweep: every _transition_parts3 split (fn-row groups, tokens per program, hoisted fn rows) and finish3 at num_warps
  4/2/1, then the old kernels vs the fastest split A B B A.
final: the dispatch table (_V3_SPLIT, finish3's launch) against the old kernels, A B B A, and whole hc_transition calls
  against the oracle's (above 16 tokens the oracle took the windowed per-token kernels).
"""

import functools
import json
import statistics
import sys

import torch
import v41_hc_transition_oracle as oracle

from providerone.families.deepseek_v4.cuda.kernels import mhc_fused as new

dev = torch.device("cuda")
H, CHUNKS, COLS = 5120, 20, 256
CALLS, REPLAYS, REPS = 40, 20, 3
MODE = sys.argv[2] if len(sys.argv) > 2 else "sweep"
torch.manual_seed(0)
fns = [torch.randn(24, 4 * H, device=dev) * 0.01 for _ in range(CALLS)]
nw = torch.rand(H, device=dev) + 0.5
scale = torch.rand(3, device=dev)
base = torch.randn(24, device=dev) * 0.1
out = {"us": {}, "exact": {}, "config": {"calls": CALLS, "replays": REPLAYS, "reps": REPS, "mode": MODE}}


def graph_us(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(2):
            fn(i)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(CALLS):
            fn(i)
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(REPLAYS):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / (REPLAYS * CALLS)


def median_us(fn):
    return round(statistics.median(graph_us(fn) for _ in range(REPS)), 2)


def word(x):
    return x.view(torch.int16 if x.element_size() == 2 else torch.int32)


class Case:
    """One token count: 40 residuals, shared y/post/comb/pre, and the kernels' scratch buffers."""

    def __init__(self, m):
        self.m = m
        self.res = [torch.randn(m, 4, H, device=dev) for _ in range(CALLS)]
        self.y = torch.randn(m, H, device=dev).half()
        self.post = torch.rand(m, 4, device=dev) * 0.5
        self.comb = torch.rand(m, 4, 4, device=dev) * 0.25   # bounded residual over repeated in-place updates
        self.pre = torch.rand(m, 4, device=dev)
        e = functools.partial(torch.empty, dtype=torch.float32, device=dev)
        self.cbuf, self.csq, self.dots, self.sq = e(m, H), e(m, CHUNKS), e(m, CHUNKS, 24), e(m, CHUNKS)
        self.pre_n, self.post_n, self.comb_n = e(m, 4), e(m, 4), e(m, 4, 4)
        self.o = torch.empty(m, H, dtype=torch.float16, device=dev)

    def parts_old(self, i):
        oracle._transition_parts3[(self.m, CHUNKS, 8)](
            self.res[i], self.y, self.post, self.comb, fns[i], self.pre, self.cbuf, self.dots, self.sq, self.csq,
            MIX=True, H=H, COLS=COLS, CHUNKS=CHUNKS, ROWS=3, num_warps=4, enable_fp_fusion=False)

    def finish_old(self, i, mix=True):
        mixes = (scale, base, self.pre_n, self.post_n, self.comb_n) if mix else (self.csq,) * 5
        oracle._transition_finish3[(self.m, CHUNKS)](
            self.res[i], self.y, self.post, self.comb, self.dots, self.sq, self.csq, self.cbuf, nw, self.o, *mixes,
            MIX=mix, H=H, COLS=COLS, CHUNKS=CHUNKS, NORM_EPS=1e-20, HC_EPS=1e-6, ITERS=20, num_warps=4,
            enable_fp_fusion=False)

    def parts_new(self, i, split):
        groups, tpp, hoist = split
        new._transition_parts3[(-(-self.m // tpp), CHUNKS, groups)](
            self.res[i], self.y, self.post, self.comb, fns[i], self.pre, self.cbuf, self.dots, self.sq, self.csq,
            self.m, MIX=True, H=H, COLS=COLS, CHUNKS=CHUNKS, ROWS=24 // groups, TPP=tpp, HOIST=hoist,
            num_warps=4, enable_fp_fusion=False)

    def finish_new(self, i, warps=None):
        new._transition_finish3[(self.m, CHUNKS + 1)](
            self.res[i], self.y, self.post, self.comb, self.dots, self.sq, self.csq, self.cbuf, nw, self.o, scale,
            base, self.pre_n, self.post_n, self.comb_n, MIX=True, H=H, COLS=COLS, CHUNKS=CHUNKS, NORM_EPS=1e-20,
            HC_EPS=1e-6, ITERS=20, num_warps=warps or new._FINISH_WARPS, enable_fp_fusion=False)

    def outputs(self):
        return [x.clone() for x in (self.cbuf, self.csq, self.dots, self.sq, self.o, self.pre_n, self.post_n,
                                    self.comb_n, self.res[0])]

    def adverse(self):
        r = self.res[0]
        r.mul_(torch.pow(10.0, (torch.rand_like(r) * 60 - 30).floor()))
        r[..., ::7] = -0.0
        fns[0][::5] *= 1e4

    def same_bits(self, parts, finish):
        """Old and new kernel pairs on call 0's inputs (restored between), every buffer compared as words."""
        keep = self.res[0].clone()
        self.parts_old(0)
        self.finish_old(0)
        want = self.outputs()
        self.res[0].copy_(keep)
        parts(0)
        finish(0)
        got = self.outputs()
        self.res[0].copy_(keep)
        return all(torch.equal(word(a), word(b)) for a, b in zip(got, want))


def splits(m):
    for groups in new._V3_GROUPS:
        for tpp in (1, 2, 3, 4, 6, 8, 16):
            if tpp <= m and (tpp < 16 or m >= 16):
                yield from ((groups, tpp, h) for h in ((True, False) if tpp == 1 else (True,)))


def abba(c, a, b):
    runs = {"old": [], "new": []}
    for name, fn in (("old", a), ("new", b), ("new", b), ("old", a)):
        runs[name].append(median_us(fn))
    return runs


fn0 = fns[0].clone()
def measure(m):
    c = Case(m)
    row = {}
    candidates = list(splits(m)) if MODE == "sweep" else [new._V3_SPLIT[m]]
    warps = (4, 2, 1) if MODE == "sweep" else (None,)
    exact = True
    for kind in ("random", "adverse"):
        if kind == "adverse":
            c.adverse()
        for split in candidates:
            exact &= c.same_bits(functools.partial(c.parts_new, split=split), c.finish_new)
        for w in warps:
            exact &= c.same_bits(functools.partial(c.parts_new, split=candidates[0]),
                                 functools.partial(c.finish_new, warps=w))
    fns[0].copy_(fn0)
    c = Case(m)
    if MODE == "sweep":
        row["parts_old"] = median_us(c.parts_old)
        for split in candidates:
            row[f"parts_g{split[0]}_t{split[1]}{'' if split[2] else 'u'}"] = median_us(
                functools.partial(c.parts_new, split=split))
        row["finish_old"] = median_us(c.finish_old)
        row["finish_old_nomix"] = median_us(functools.partial(c.finish_old, mix=False))  # the mixes chain's share
        for w in warps:
            row[f"finish_w{w}"] = median_us(functools.partial(c.finish_new, warps=w))
        best = min(range(len(candidates)), key=lambda k: row[list(row)[1 + k]])
        split = candidates[best]
        row["best"] = list(split)
    else:
        split = candidates[0]
        row["split"] = list(split)
    parts_new = functools.partial(c.parts_new, split=split)
    row["parts"] = abba(c, c.parts_old, parts_new)
    row["finish"] = abba(c, c.finish_old, c.finish_new)
    row["both"] = abba(c, lambda i: (c.parts_old(i), c.finish_old(i)), lambda i: (parts_new(i), c.finish_new(i)))
    if MODE == "final":   # whole calls, scratch allocation included
        def call(module, i):
            return module.hc_transition(c.res[i], c.y, c.post, c.comb, c.pre, nw, fns[i], scale, base)
        row["call"] = abba(c, functools.partial(call, oracle), functools.partial(call, new))
    out["exact"][m] = bool(exact)
    out["us"][m] = row
    print(m, "exact" if exact else "MISMATCH", json.dumps(row), flush=True)


for m in range(1, new.HC_ROWS + 1):
    measure(m)

if len(sys.argv) > 1:
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=1)
