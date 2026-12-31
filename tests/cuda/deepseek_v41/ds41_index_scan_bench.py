"""One rank's index selection of a prompt chunk by visible keys: the former torch.mm scan (``ds41_index_scan_torch``)
against ``attention_ops.select_rows_split`` on ``ds41_index_scan``, for a full layer (2, 8, 14) and the publishing
layer (20).

  python ds41_index_scan_bench.py [OUT.json] [--quick]        (one V100, nothing else on it; a few minutes)

Synthetic FP4 operands, one rank without communication. The new side is the whole ``select_rows_split`` with copies for
collectives; ``packing`` is that without its scan and ranking, which the former scan needed too: ``former`` is its scan
and ranking plus ``packing``. Median ms of mirrored rounds (former, packing, scores, blocks and back): ``scores`` ranks
whole score rows, ``blocks`` block maxima, ``shipped`` is the one ``block_rank_min`` picks. MiB: the peak a call
allocates. Every selection and pool is compared with the former's. Then the scan kernel alone by keys, rows and
``rounds``."""

import argparse
import json
import statistics

import torch

from ds41_index_scan_torch import former_select
from providerone.cuda.sm70 import ds41_index_scan
from providerone.families.deepseek_v4.cuda.kernels import attention_ops as ops

HEADS, BLOCKS, BLOCK = 32, 2048, 8
ARMS = "former", "packing", "scores", "blocks"
block_rank_min, rank_in_blocks = ops.block_rank_min, ops._rank_in_blocks        # what ships; ``select`` replaces them
KEYS = (2_048, 8_192, 16_384, 24_576, 32_768, 49_152, 65_536, 131_072, 262_144, 524_288, 786_432, 1_048_576)
ROWS = (32, 64, 256, 1024)           # a rank's rows of a 256-, 512-, 2,048- and 8,192-row chunk
ROUNDS = 3


def fp4(*shape):
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    out = torch.empty(shape, dtype=torch.float16, device="cuda")
    for part in out.split(65_536):
        values = grid[torch.randint(0, 8, part.shape, device="cuda")]
        part.copy_(values * (torch.randint(0, 2, part.shape, device="cuda") * 2 - 1) / 8)
    return out


def timed(run, *args):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    run(*args)
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def select(picked, q, w, keys, positions, valid, lengths, pool, route):
    """The rank's part of ``select_rows_split``: a world of one rank whose collectives are copies."""
    gather = lambda send, recv: recv[0].copy_(send)
    ops.block_rank_min = lambda rows: 1 << 30 if route == "scores" else 0
    ops._rank_in_blocks = (lambda *args: None) if route == "packing" else rank_in_blocks
    hierarchy = None if pool is None else (pool, BLOCK, True)
    picked.copy_(ops.select_rows_split(q, w, keys, positions, valid, 1, first_position=int(lengths[0]) - 1, rank=0,
                                       world=1, all_gather=gather, hierarchy=hierarchy))


def bench(rows, keys, publish):
    n = keys.shape[0]
    q, w = fp4(rows, HEADS, 128), (torch.randn(rows, HEADS, device="cuda") * 0.3).half()
    positions = torch.arange(n - rows, n, device="cuda")
    valid = torch.ones(rows, dtype=torch.bool, device="cuda")
    lengths = list(range(n - rows + 1, n + 1))
    picked = {arm: torch.empty(rows, 512, dtype=torch.int32, device="cuda") for arm in ARMS}
    pools = {arm: torch.empty(rows, BLOCKS, dtype=torch.int32, device="cuda") if publish else None for arm in picked}

    def run(arm):
        operands = picked[arm], q, w, keys, positions, valid, lengths
        if arm == "former":
            former_select(*operands, 1, (pools[arm], BLOCK, True) if publish else None)
        else:
            select(*operands, pools[arm], arm)

    peak, times = {}, {arm: [] for arm in picked}
    for arm in picked:                           # compiles, and measures the memory a call takes
        run(arm)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        run(arm)
        peak[arm] = (torch.cuda.max_memory_allocated() - before) / 2**20
        if arm != "packing":
            assert torch.equal(picked[arm], picked["former"]), (arm, rows, n, publish)
            assert not publish or torch.equal(pools[arm], pools["former"]), (arm, rows, n)
    for order in (ARMS, ARMS[::-1]) * ROUNDS:
        for arm in order:
            times[arm].append(timed(run, arm))
    ms = {arm: statistics.median(t) for arm, t in times.items()}
    ms["former"] += ms["packing"]
    return ms, peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", nargs="?")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    sizes = KEYS[::3] if args.quick else KEYS
    result = {"device": torch.cuda.get_device_name(0), "select": [], "kernel": []}
    with torch.inference_mode():
        for n in sizes:
            keys = fp4(n, 128)
            for rows in ROWS:
                for publish in (False, True):
                    ms, peak = bench(rows, keys, publish)
                    shipped = "blocks" if n > block_rank_min(rows) else "scores"
                    layer = "publish" if publish else "full"
                    result["select"].append({"keys": n, "rows": rows, "layer": layer, "ms": ms, "peak_mib": peak})
                    print(f"{n:>8} keys {rows:>5} rows {layer:>7}: former {ms['former']:8.3f} ms, scores "
                          f"{ms['scores']:8.3f}, blocks {ms['blocks']:8.3f} (packing {ms['packing']:.3f}); shipped {shipped} "
                          f"x{ms['former'] / ms[shipped]:.2f}{'' if ms[shipped] <= ms['former'] else ' SLOWER'}, "
                          f"MiB {peak['former']:.0f} -> {peak[shipped]:.0f}", flush=True)
        for n, rows in ((16_384, 32), (16_384, 1024), (262_144, 32), (262_144, 320), (786_432, 320)):
            keys, q = fp4(n, 128), fp4(rows, HEADS, 128)
            w = (torch.randn(rows, HEADS, device="cuda") * 0.3).half()
            lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
            out = torch.empty(rows, n // 8, dtype=torch.float16, device="cuda")
            line = {}
            for order in ((1, 2, 4, 8, 16), (16, 8, 4, 2, 1)) * ROUNDS:
                for rounds in order:
                    line.setdefault(rounds, []).append(timed(ds41_index_scan.extension().scan, q, w, keys, lengths, n,
                                                             True, rounds, out))
            line = {rounds: statistics.median(t[1:]) for rounds, t in line.items()}
            sms = torch.cuda.get_device_properties(0).multi_processor_count
            picked = ds41_index_scan.rounds(rows, n, sms)
            unit = line[picked] * 1000 * sms / (rows * n / 64)
            result["kernel"].append({"keys": n, "rows": rows, "ms": line, "rounds": picked, "us_per_unit_sm": unit})
            print(f"kernel {n:>8} keys {rows:>5} rows: " + ", ".join(f"rounds {r} {t:.3f} ms" for r, t in line.items())
                  + f"; shipped {picked}: {unit:.3f} us per row x 64 keys on an SM", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
