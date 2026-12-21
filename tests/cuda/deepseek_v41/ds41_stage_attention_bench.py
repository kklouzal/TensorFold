"""DSpark stage attention: the fused ``stage_attention`` launch against the former chain (two FP32 cuBLAS batched
GEMMs around the masked sink softmax glue), on a V100.

Accuracy: both against an FP64 evaluation of the same expression (FP64 products and sums, the same FP16 probability
cut, taken from the FP64 probabilities), over requests whose windows are fully, partly and not live, at score scales
from flat to peaked. Reported per scale: FP16 output mismatches against the FP64 result's FP16 cut, mean / max abs
error of the FP16 outputs, and probability cut mismatches (old chain only exposes them; new: inferred from outputs).
Speed: CUDA-graph replays (20 calls per graph, 6 alternating rounds) at 1, 2, 4, 8 and 12 requests.

    python3 ds41_stage_attention_bench.py OUT.json
"""

from __future__ import annotations

import json
import sys

import torch

from tensorfold.families.deepseek_v4.cuda import dspark_stage0_kernels as k
from tensorfold.families.deepseek_v4.cuda.dspark_stage0_kernels import _div, _isnan, _launch, jit, tl, triton

N, HEADS, WINDOW, RING = 5, 8, 128, 256
SCALE = 512 ** -0.5


# ------------------------------------------------------------------ the former chain (verbatim, c3cf61b1)
@jit
def _scores(raw, sink, slots, anchor, start, out, ROWS, N: tl.constexpr, HEADS: tl.constexpr,
            WINDOW: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    b = r // (N * HEADS)
    cols = WINDOW + N
    j = tl.arange(0, BLOCK)
    inside = j < cols
    s = tl.load(raw + r * cols + j, inside, 0.0) * SCALE
    slot = tl.load(slots + b)
    live = (tl.load(anchor + b) - WINDOW + j) >= tl.load(start + slot)
    s = tl.where((j >= WINDOW) | live, s, float("-inf"))
    s = tl.where(inside, s, float("-inf"))
    m = tl.max(s, 0)
    m = tl.where(tl.max(_isnan(s).to(tl.int32), 0) > 0, float("nan"), m)
    k = tl.load(sink + r % HEADS)
    m = tl.where(_isnan(m), m, tl.where(_isnan(k), k, tl.where(m > k, m, k)))
    tl.store(out + r * cols + j, s - m, inside)
    tl.store(out + ROWS * cols + r, k - m)


@jit
def _probabilities(buffer, sums, ROWS, COLS: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    inside = j < COLS
    numerator = tl.load(buffer + r * COLS + j, inside, 0.0)
    denominator = tl.load(sums + r) + tl.load(buffer + ROWS * COLS + r)
    p = _div(numerator, tl.broadcast_to(denominator, numerator.shape))
    tl.store(buffer + r * COLS + j, p.to(tl.float16).to(tl.float32), inside)


def _softmax_probabilities(raw, sink, slots, anchor_pos, window_start, *, n, window, scale):
    b, rows_per, cols = raw.shape
    heads = rows_per // n
    rows = b * rows_per
    buffer = torch.empty(rows * cols + rows, dtype=torch.float32, device=raw.device)
    block = triton.next_power_of_2(cols)
    _launch(_scores, (rows,), raw, sink, slots, anchor_pos, window_start, buffer, rows, N=n, HEADS=heads,
            WINDOW=window, SCALE=scale, BLOCK=block, num_warps=4)
    torch.exp(buffer, out=buffer)
    numerators = buffer[:rows * cols].view(b, n, heads, cols)
    sums = numerators.sum(-1, keepdim=True)
    _launch(_probabilities, (rows,), buffer, sums, rows, COLS=cols, BLOCK=block, num_warps=4)
    return buffer[:rows * cols].view(b, rows_per, cols)


def old_chain(q32, k32, sink, slots, anchor, start):
    raw = torch.bmm(q32, k32.transpose(1, 2))
    p = _softmax_probabilities(raw, sink, slots, anchor, start, n=N, window=WINDOW, scale=SCALE)
    return torch.bmm(p, k32), p


def new_chain(q16, k16, sink, slots, anchor, start, quarters=None, split=None):
    if quarters is not None:
        k._STAGE_QUARTERS = quarters
    if split is not None:
        k._STAGE_SPLIT = split
    return k.stage_attention(q16, k16, sink, slots, anchor, start, n=N, window=WINDOW, scale=SCALE)


# ------------------------------------------------------------------ inputs and the FP64 evaluation
def inputs(b, sigma, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(b, N * HEADS, 512, generator=g) * sigma).half()
    keys = (torch.randn(b, WINDOW + N, 512, generator=g) * sigma).half()
    sink = torch.randn(HEADS, generator=g).float()
    slots = torch.arange(b, dtype=torch.int64)
    anchor = torch.full((b,), 1000, dtype=torch.int64)
    # window starts: all live, a third live, none live (anchor - WINDOW .. anchor - 1)
    start = torch.tensor([[0, 1000 - WINDOW // 3, 1000][i % 3] for i in range(b)], dtype=torch.int64)
    at = anchor[:, None] - WINDOW + torch.arange(WINDOW)
    live = at >= start[slots][:, None]
    keys[:, :WINDOW] = torch.where(live[..., None], keys[:, :WINDOW], torch.zeros((), dtype=torch.float16))
    dev = "cuda"
    return [t.to(dev) for t in (q, keys, sink, slots, anchor, start)] + [live.to(dev)]


def fp64(q16, k16, sink, live):
    b = q16.shape[0]
    q, kk = q16.double(), k16.double()
    s = torch.bmm(q, kk.transpose(1, 2)) * SCALE
    valid = torch.cat((live, torch.ones(b, N, dtype=torch.bool, device=live.device)), 1)
    s = s.masked_fill(~valid[:, None], float("-inf"))
    z = sink.double().repeat(N)[None, :, None]
    m = torch.maximum(s.amax(-1, keepdim=True), z)
    e = torch.exp(s - m)
    p = (e / (e.sum(-1, keepdim=True) + torch.exp(z - m))).half()
    return torch.bmm(p.double(), kk), p


def accuracy():
    out = []
    for sigma in (0.35, 0.6, 0.9, 1.3):
        q16, k16, sink, slots, anchor, start, live = inputs(12, sigma, seed=int(sigma * 100))
        want, p64 = fp64(q16, k16, sink, live)
        old, p_old = old_chain(q16.float(), k16.float(), sink, slots, anchor, start)
        new = new_chain(q16, k16, sink, slots, anchor, start, 4)
        assert all(torch.equal(new, new_chain(q16, k16, sink, slots, anchor, start, qq)) for qq in (2, 1))
        cut = want.half()
        row = {"sigma": sigma, "score_std": float((torch.bmm(q16.float(), k16.float().transpose(1, 2)) * SCALE).std())}
        newsplit = new_chain(q16, k16, sink, slots, anchor, start, 4, True)
        k._STAGE_SPLIT = False
        for name, got in (("old", old.half()), ("new", new), ("newsplit", newsplit)):
            err = (got.double() - want).abs()
            row[name] = {"mismatch": float((got != cut).double().mean()), "mean_abs": float(err.mean()),
                         "max_abs": float(err.max()), "rel_to_cut": float(err.mean() / (cut.double() - want).abs().mean())}
        row["old_p_cut_mismatch"] = float((p_old.half() != p64).double().mean())
        row["new_vs_old_mismatch"] = float((new != old.half()).double().mean())
        out.append(row)
        print(json.dumps(row))
    return out


def speed():
    res = {}
    for b in (1, 2, 4, 8, 12):
        q16, k16, sink, slots, anchor, start, _ = inputs(b, 0.6, seed=b)
        q32, k32 = q16.float(), k16.float()
        graphs = {}
        variants = [("old", lambda: old_chain(q32, k32, sink, slots, anchor, start))]
        for quarters in (4, 2, 1):
            for split in (False, True):
                variants.append((f"new{quarters}{'s' if split else ''}",
                                 lambda quarters=quarters, split=split: new_chain(q16, k16, sink, slots, anchor, start,
                                                                                  quarters, split)))
        for name, fn in variants:
            fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(20):
                    fn()
            graphs[name] = g
        names = [n for n, _ in variants]
        times = {n: [] for n in names}
        for rnd in range(6):
            for name in (names if rnd % 2 == 0 else names[::-1]):
                g = graphs[name]
                g.replay()
                torch.cuda.synchronize()
                a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(10):
                    g.replay()
                z.record()
                torch.cuda.synchronize()
                times[name].append(a.elapsed_time(z) * 1e3 / 200)
        res[b] = {n: sorted(t)[len(t) // 2] for n, t in times.items()}
        print(f"B={b:2d}: " + "  ".join(f"{n} {res[b][n]:6.2f} us ({res[b][n] / res[b]['old']:.2f}x)" for n in names))
    return res


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), torch.__version__, triton.__version__)
    result = {"accuracy": accuracy(), "speed": speed()}
    with open(sys.argv[1], "w") as f:
        json.dump(result, f, indent=1)
