"""One rank's index selection of a prompt chunk (attention_ops.select_rows_steps) by visible keys, with and without the
candidate pool bounding it: the pool consumer (layers 24-36) and the publishing layer (20).

  python ds41_prefill_pool_bench.py [OUT.json]        (one V100, nothing else on it; about a minute)

Synthetic FP4 operands; the all-gathers are local copies, so the times are the kernels' alone. Median ms of mirrored
rounds (A B B A). The publishing layer's break-even is ``attention_ops.POOL_RANK_MIN``."""

import json
import statistics
import sys

import torch

from tensorfold.families.deepseek_v4.cuda.kernels import attention_ops as ops

WORLD, HEADS, BLOCKS, BLOCK = 8, 32, 2048, 8
KEYS = (17_000, 24_576, 32_768, 49_152, 65_536, 131_072, 262_144, 524_288, 786_432)
ROWS = (256, 2048, 8192)
ROUNDS = 3


def fp4(*shape):
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    out = torch.empty(shape, dtype=torch.float16, device="cuda")
    for part in out.split(65_536):
        values = grid[torch.randint(0, 8, part.shape, device="cuda")]
        part.copy_(values * (torch.randint(0, 2, part.shape, device="cuda") * 2 - 1) / 8)
    return out


def bench(tokens, keys, publish):
    n, first = keys.shape[0], keys.shape[0] - tokens
    q, w = fp4(tokens, HEADS // WORLD, 128), (torch.randn(tokens, HEADS // WORLD, device="cuda") * 0.3).half()
    positions = torch.arange(first, n, device="cuda")
    valid = torch.ones(tokens, dtype=torch.bool, device="cuda")
    pool = torch.empty(tokens, BLOCKS, dtype=torch.int32, device="cuda")
    gather = lambda send, recv: recv.copy_(send.expand_as(recv))

    def run(pool_min, publish):
        return ops.select_rows_split(q, w, keys, positions, valid, 1, first_position=first, rank=0, world=WORLD,
                                     all_gather=gather, hierarchy=(pool, BLOCK, publish), pool_min=pool_min)

    scan, pooled = n + 1, 0                      # select_rows_split's ``pool_min``: never, always
    run(scan, True)                              # the pool a consumer reads
    results, times = {}, {scan: [], pooled: []}
    for pool_min in (scan, pooled):
        results[pool_min] = run(pool_min, publish)
    assert torch.equal(results[scan], results[pooled]), (tokens, n, publish)
    for order in ((scan, pooled), (pooled, scan)) * ROUNDS:
        for pool_min in order:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            run(pool_min, publish)
            end.record()
            end.synchronize()
            times[pool_min].append(start.elapsed_time(end))
    return statistics.median(times[scan]), statistics.median(times[pooled])


def main():
    torch.manual_seed(0)
    rows = []
    with torch.inference_mode():
        for n in KEYS:
            keys = fp4(n, 128)
            for tokens in ROWS:
                for publish in (False, True):
                    scan, pooled = bench(tokens, keys, publish)
                    layer = "publish" if publish else "consume"
                    rows.append({"keys": n, "rows": tokens, "layer": layer, "scan_ms": scan, "pool_ms": pooled})
                    print(f"{n:>8} keys {tokens:>5} rows {layer}: scan {scan:8.2f} ms, pool {pooled:8.2f} ms, "
                          f"x{scan / pooled:.2f}", flush=True)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump({"device": torch.cuda.get_device_name(0), "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
