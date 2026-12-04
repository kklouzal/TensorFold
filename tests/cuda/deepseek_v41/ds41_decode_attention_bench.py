"""Decode sparse attention on gathered keys (one V100): cuBLAS bmm + _sink_softmax + bmm (_attend_fused, with the
scores buffer mu_packed.attend allocates) vs the split-key Triton kernels (_attend_split).

Usage: python ds41_decode_attention_bench.py [out.json]. Per T and key width: median / min / max microseconds per call
from CUDA-graph replay of CALLS calls (a decode step's 38 attention layers), cycling SETS distinct operand sets
("cold": the sets exceed L2 from T = 4 on) or reusing one ("hot": keys L2-resident up to T = 8, as right after the
gather), after a 3 s GPU warmup. The reference is timed before and after the split path (drift check). Error vs
FP64 (max / mean abs) of both on the large-score case (q x 8).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tensorfold.families.deepseek_v4.cuda.kernels import attention_ops as ops

sys.path.insert(0, str(Path(__file__).parent))
from test_fused_decode_attention import SCALE, errors, fused, operands, oracle, split

CALLS, REPS, SETS = 38, 30, 6
SHAPES = [(1, 640), (1, 128), (2, 640), (4, 640), (5, 640), (6, 640), (8, 640), (12, 640), (16, 640), (24, 640),
          (32, 640), (64, 640)]


def timed(fn, sets):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(2):
            fn(i % sets)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(CALLS):
            fn(i % sets)
    times = []
    for _ in range(REPS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / CALLS)
    del graph
    return [round(float(np.median(times)), 2), round(float(np.min(times)), 2), round(float(np.max(times)), 2)]


def main(out_path):
    print(torch.cuda.get_device_name(), torch.__version__, "fp16 reduced-precision reduction:",
          torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction, flush=True)
    warm = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)    # clocks up before the first timing
    start = time.monotonic()
    while time.monotonic() - start < 3:
        warm @ warm
    torch.cuda.synchronize()
    results = []
    for tokens, width in SHAPES:
        data = [operands(tokens, width, qscale=2.0, seed=s, window_only_rows=(0,)) for s in range(SETS)]
        outs = [torch.empty_like(d[0]) for d in data]

        def old(i, data=data, outs=outs, tokens=tokens, width=width):
            q, keys, unused, sink = data[i]
            scores = torch.empty(tokens, q.shape[1], width, dtype=torch.float32, device=q.device)
            ops._attend_fused(q, keys, unused, SCALE, sink, outs[i], scores)

        def new(i, data=data, outs=outs):
            q, keys, unused, sink = data[i]
            ops._attend_split(q, keys, unused, SCALE, sink, outs[i])

        q, keys, unused, sink = operands(tokens, width, qscale=8.0, seed=99, window_only_rows=(0,))
        exact = oracle(q, keys, unused, sink)
        row = {"T": tokens, "width": width, "old_err": errors(fused(q, keys, unused, sink), exact),
               "new_err": errors(split(q, keys, unused, sink), exact)}
        for name, fn in (("old", old), ("new", new), ("old_after", old)):
            for mode, sets in (("cold", SETS), ("hot", 1)):
                row[f"{name}_{mode}"] = timed(fn, sets)
        print(f"T={tokens:2d} W={width}: cold old {row['old_cold'][0]:7.2f} / {row['old_after_cold'][0]:7.2f} "
              f"new {row['new_cold'][0]:7.2f} ({row['new_cold'][0] / row['old_cold'][0]:.2f}x) | hot old "
              f"{row['old_hot'][0]:7.2f} new {row['new_hot'][0]:7.2f} | err old {row['old_err'][0]:.2e}/"
              f"{row['old_err'][1]:.2e} new {row['new_err'][0]:.2e}/{row['new_err'][1]:.2e}", flush=True)
        results.append(row)
    if out_path:
        Path(out_path).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
