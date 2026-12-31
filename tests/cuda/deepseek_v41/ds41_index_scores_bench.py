"""One-GPU CUDA-graph timing of the tensor-core index scores (``cuda/sm70/ds41_index_scores``) against the Triton
kernels they replaced (``ds41_index_scores_triton``), over a synthetic grid chosen for coverage, not for a workload.

Grid: both index classes (32K, 1M positions); ``src1`` (ratio 1, the pool source) and ``full2`` (ratio 2, the full
layers), rank 0's key blocks; 1, 5, 6, 10, 15, 16, 24, 32, 48, 64 rows; rows at 4K-1M positions (each 37 positions
apart), one row at the class limit beside 4K rows (``long1``), and a halving ladder of lengths (``ladder``). ``rx``: a
pool consumer's candidate slots (rank 0's strided share of 2048 x 8). Keys are random, pages distinct up to a memory
budget. Times are microseconds per call from graph replays, old / new in A B B A order; both arms' bits are compared
on every cell. A second pass sweeps ``ds41_index_scores.WAVE`` (programs per SM) over the same cells, up and down.

Usage: python ds41_index_scores_bench.py [json_out], or under pytest (``-s``): the JSON then goes beside
TORCH_EXTENSIONS_DIR.
"""
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import ds41_index_scores_triton as former

from providerone.cuda.sm70 import ds41_index_scores as native
from providerone.families.deepseek_v4.cuda.kernels import mu_packed as pk
from providerone.families.deepseek_v4.cuda.kernels.quant_rope import attention_qdq

K, WORLD, PAGE, POOL, CB = 1024, 8, 64, 2048, 8
ROWS = (1, 5, 6, 10, 15, 16, 24, 32, 48, 64)
CONTEXTS = (4, 8, 32, 128, 256, 512, 1024)
WAVES = (3, 6, 9, 12, 18, 24)
CACHE_BUDGET = 6 << 30


def timed(fn, target_ms, replays):
    """(median, min, max) us per call of fn replayed from a CUDA graph."""
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    reps = int(max(1, min(50, target_ms / 1e3 / max(time.perf_counter() - start, 1e-5))))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            fn()
    graph.replay()
    out = []
    for _ in range(replays):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / reps)
    out.sort()
    return out[len(out) // 2], out[0], out[-1]


def ab(old, new):
    """A B B A: ((old median, min, max), (new median, min, max))."""
    a1, b1, b2, a2 = (timed(f, 12.0, 5) for f in (old, new, new, old))
    merge = lambda x, y: ((x[0] + y[0]) / 2, min(x[1], y[1]), max(x[2], y[2]))
    return merge(a1, a2), merge(b1, b2)


def make_cache(ratio):
    layout = pk.PackedLayout({0: ratio}, PAGE)
    pages = CACHE_BUDGET // layout.page_bytes
    cache = torch.randint(0, 256, (pages, layout.page_bytes), dtype=torch.uint8, device="cuda")
    _, rows, _, offset = layout.regions[0]
    cache[:, offset:offset + rows * 68].view(pages, rows, 68)[..., 64:] = \
        torch.randint(122, 131, (pages, rows, 4), dtype=torch.uint8, device="cuda")
    return cache, {"ratio": ratio, "block_size": PAGE, "offset": offset}


def frame(rows, index_class, lengths, pages):
    q = attention_qdq((torch.randn(rows * 32, 128, device="cuda") * 0.5).half(), fp4=True, group=32)
    packed = torch.empty(WORLD, rows, 4 * 129, dtype=torch.float16, device="cuda")       # the all-gather's operand
    packed[:, :, :512] = q.view(rows, WORLD, 512).transpose(0, 1)
    packed[:, :, 512:] = torch.randn(WORLD, rows, 4, device="cuda") * 0.2
    logical = index_class // PAGE
    table = ((torch.arange(rows * logical, device="cuda") * 7) % pages).int().view(rows, logical)
    return (packed[:, :, :512].unflatten(2, (4, 128)).permute(1, 0, 2, 3), packed[:, :, 512:].permute(1, 0, 2), table,
            torch.tensor([n - 1 for n in lengths], device="cuda"),
            torch.ones(rows, dtype=torch.bool, device="cuda"), torch.arange(rows, dtype=torch.int32, device="cuda"))


def shapes(index_class, rows):
    for context in CONTEXTS:
        if context * K <= index_class:
            yield f"{context}K", [context * K - 37 * i for i in range(rows)]
    if rows > 1:
        yield "long1", [index_class] + [4 * K] * (rows - 1)
        yield "ladder", [index_class >> (i % 9) for i in range(rows)]


def cells(caches):
    """(kind, class, shape, rows, old call, new call, output) of every grid cell."""
    for index_class in (32 * K, 1024 * K):
        for kind, ratio in (("src1", 1), ("full2", 2)):
            cache, geometry = caches[ratio]
            for rows in ROWS:
                for name, lengths in shapes(index_class, rows):
                    q, w, table, pos, valid, req = frame(rows, index_class, lengths, cache.shape[0])
                    out = torch.empty(rows, index_class // ratio // WORLD, dtype=torch.float16, device="cuda")
                    args = (q, w, cache, table, pos, valid, req, out)
                    yield (kind, index_class, name, rows,
                           lambda a=args, g=geometry: former.shard(*a, **g, rank=0),
                           lambda a=args, g=geometry: native.shard(*a, **g, rank=0), out)
    cache, geometry = caches[1]
    for name, context in (("8K", 8), ("1024K", 1024)):             # half the pool live; every slot live
        for rows in ROWS:
            q, w, table, pos, valid, req = frame(rows, 1024 * K, [context * K] * rows, cache.shape[0])
            reach = context * K // CB
            pool = torch.full((rows, POOL), -1, dtype=torch.int32, device="cuda")
            for row in range(rows):
                live = torch.randperm(reach, device="cuda")[:POOL].sort().values
                pool[row, :live.numel()] = live.int()
            out = torch.empty(rows, POOL // WORLD * CB, dtype=torch.float16, device="cuda")
            args = (q, w, cache, table, pos, valid, req, pool[:, ::WORLD], out)
            yield ("rx", 1024 * K, name, rows, lambda a=args: former.candidates(*a, **geometry, block=CB),
                   lambda a=args: native.candidates(*a, **geometry, block=CB), out)


def same_bits(old, new, out):
    raw = out.view(torch.int16)
    raw.fill_(0x7E5A)
    old()
    want = raw.clone()
    raw.fill_(0x7E5A)
    new()
    return torch.equal(raw, want)


def report(results):
    grid = results["cells"]
    lines = {}
    for c in grid:
        lines.setdefault((c["kind"], c["class"] // K, c["shape"]), []).append(c)
    print("\nrows: old > new us (new / old)", flush=True)
    for (kind, cls, shape), row in lines.items():
        print(f"{kind:5s} {cls:4d}K {shape:>6s} " + "  ".join(
            f"{c['rows']}:{c['old'][0]:.0f}>{c['new'][0]:.0f} ({c['new'][0] / c['old'][0]:.2f})" for c in row))
    slower = [c for c in grid if c["new"][0] > c["old"][0]]
    print(f"cells {len(grid)}, bits differ in {sum(not c['same'] for c in grid)}, new slower in {len(slower)}: "
          + ", ".join(f"{c['kind']} {c['class'] // K}K {c['shape']} r{c['rows']} {c['old'][0]:.1f}>{c['new'][0]:.1f}"
                      for c in sorted(slower, key=lambda c: c["old"][0] / c["new"][0])[:12]))
    ratio = sorted(c["new"][0] / c["old"][0] for c in grid)
    print(f"new / old: geometric mean {math.exp(sum(map(math.log, ratio)) / len(ratio)):.3f}, median "
          f"{ratio[len(ratio) // 2]:.3f}, worst {ratio[-1]:.3f}")
    swept = [c for c in grid if "waves" in c]
    for i, wave in enumerate(WAVES):
        loss = [(c["waves"][i] / min(c["waves"]), c) for c in swept]
        worst = max(loss, key=lambda x: x[0])
        print(f"WAVE {wave:3d}: against each cell's best, mean {sum(x for x, _ in loss) / len(loss):.3f}, over 10% in "
              f"{sum(x > 1.1 for x, _ in loss)}, worst {worst[0]:.2f} ({worst[1]['kind']} {worst[1]['class'] // K}K "
              f"{worst[1]['shape']} r{worst[1]['rows']}), summed {sum(c['waves'][i] for c in swept) / 1e3:.2f} ms")


def main(path):
    torch.manual_seed(0)
    native.prepare()
    properties = torch.cuda.get_device_properties(0)
    results = {"device": properties.name, "sms": properties.multi_processor_count, "torch": torch.__version__,
               "default_wave": native.WAVE, "waves": WAVES, "cells": []}
    caches = {ratio: make_cache(ratio) for ratio in (1, 2)}
    start, default = time.perf_counter(), native.WAVE
    try:
        for kind, index_class, shape, rows, old, new, out in cells(caches):
            cell = {"kind": kind, "class": index_class, "shape": shape, "rows": rows, "same": same_bits(old, new, out)}
            cell["old"], cell["new"] = ab(old, new)
            sweep = {wave: [] for wave in WAVES}
            for wave in WAVES + WAVES[::-1]:
                native.WAVE = wave
                sweep[wave].append(timed(new, 4.0, 3)[0])
            native.WAVE = default
            cell["waves"] = [sum(sweep[wave]) / 2 for wave in WAVES]
            results["cells"].append(cell)
    finally:
        native.WAVE = default
        with open(path, "w") as fh:
            json.dump(results, fh, indent=1)
    report(results)
    print(f"{time.perf_counter() - start:.0f} s, {path}", flush=True)
    return results


def test_bench():
    """The bench as a pytest item (runners that only start pytest); fails on differing bits, not on a time."""
    extensions = os.environ.get("TORCH_EXTENSIONS_DIR")
    out = Path(extensions).parent if extensions else Path(tempfile.gettempdir())
    results = main(str(out / "ds41_index_scores_bench.json"))
    assert all(cell["same"] for cell in results["cells"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ds41_index_scores_bench.json")
