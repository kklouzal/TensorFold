"""One-GPU CUDA-graph timing of the decode index pipeline's per-rank kernels, the 2026-12-05 occupancy changes vs
the replaced kernels (``ds41_index_oracle``), at decode shapes: rows 1, 6, 8, 16, 24, 32; positions 8K (32K and 1M
index classes), 40K, 175K, 640K (1M class).

Per configuration and rank-local piece (collectives excluded; one GPU stands in for every rank):
- ``full2``: a ratio-2 full layer (2 / 8 / 14): _shard_scores (rank 0) and the top-512 of the gathered rows;
- ``src1``: the ratio-1 pool source (layer 20): _shard_scores (rank 0) and select_ranked's publish (block maxima,
  top-2048 blocks, top-512);
- ``rx``: a pool consumer (24 .. 36): _rx_scores on each rank's candidates (former: contiguous eighths; new: every
  8th block); the slowest rank is reported, since the all-gather waits for it;
- ``ctk``: the consumer's candidate top-512 of the gathered compact slots.
Rows sit at the given position (each row 37 positions apart), keys are random, rows read distinct pages up to a
memory budget. Times are microseconds per call: median of 5 graph replays of ``reps`` calls (min-max in brackets),
old / new measured in A B B A order. Also sweeps index_shard.SHARD_WAVE, index_topk.ROWS_WAVE and a one-program
top-k with larger blocks on a subset, and reports the scoring kernels' registers / shared memory. Usage: python ds41_index_occupancy_bench.py [json_out]
"""
import json
import sys
import time

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ds41_index_oracle as oracle

from tensorfold.families.deepseek_v4.cuda.kernels import index_shard as ish
from tensorfold.families.deepseek_v4.cuda.kernels import index_topk as itk
from tensorfold.families.deepseek_v4.cuda.kernels import mu_packed as pk
from tensorfold.families.deepseek_v4.cuda.kernels import mu_reindex, mu_topk
from tensorfold.families.deepseek_v4.cuda.kernels.quant_rope import attention_qdq

DEV = "cuda"
WORLD, BN, PAGE, POOL, CB = 8, 64, 64, 2048, 8
CACHE_BUDGET = 3 << 30


def timed(fn, target_ms=15.0):
    """(median, min, max) us per call of fn replayed from a CUDA graph."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    once = max(time.perf_counter() - t0, 1e-5)
    reps = int(max(1, min(50, target_ms / 1e3 / once)))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    out = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / reps)
    del g
    out.sort()
    return out[2], out[0], out[-1]


def sweep_timed(entry, name, fn):
    try:
        entry[name] = timed(fn)
    except Exception as exc:  # noqa: BLE001 (a variant that does not compile is reported, not fatal)
        print(f"!! sweep {name}: {exc!r}"[:300], flush=True)


def kernel_info(compiled):
    return f"regs {compiled.n_regs} spills {compiled.n_spills} shared {compiled.metadata.shared}"


def shard_launch(q, w, cache, table, pos, valid, req, out, layout, rank, **options):
    """index_shard.shard_scores' launch with extra launch options (num_stages)."""
    qq, ww, q_row, q_group, w_row, w_group, _heads, per = mu_reindex.query_heads(q, w)
    tokens, part = out.shape
    ratio, _r, _c, offset = layout.regions[0]
    return ish._shard_scores[(tokens, ish.shard_programs(tokens, part // BN, out.device))](
        qq, ww, cache, table, pos, valid, req, out, out.stride(0), part // BN, table.stride(0), rank, q_row, q_group,
        w_row, w_group, PAGE=layout.page_bytes, BLOCK_SIZE=layout.block_size, RATIO=ratio, OFFSET=offset, H=32,
        HR=per, BN_=BN, WORLD_=WORLD, num_warps=8, **options)


def rx_launch(q, w, cache, table, pos, valid, req, cand, out, layout, **options):
    """mu_reindex.candidate_scores' launch (FP16, fill) with extra launch options."""
    qq, ww, q_row, q_group, w_row, w_group, heads, per = mu_reindex.query_heads(q, w)
    ratio, _r, _c, offset = layout.regions[0]
    return mu_reindex._rx_scores[(q.shape[0], out.shape[1] // 64)](
        qq, ww, cache, table, pos, valid, req, cand, out, out.stride(0), table.stride(0), cand.stride(0),
        cand.stride(1), q_row, q_group, w_row, w_group, PAGE=layout.page_bytes, BLOCK_SIZE=layout.block_size,
        RATIO=ratio, OFFSET=offset, H=heads, HB=32, HR=per, BN=64, CB=CB, FILL=True, num_warps=8, **options)


def kernel_report(rows, q, w, cache, table, pos, valid, req, layout, width):
    """Registers / spills / shared memory of the scoring kernels (num_stages 1, 2 and 4 measured equal in time and
    bits on 2026-12-05: 255 registers, so one 8-warp program per SM)."""
    out = torch.empty(rows, width // WORLD, dtype=torch.float16, device=DEV)
    print(f"   _shard_scores: {kernel_info(shard_launch(q, w, cache, table, pos, valid, req, out, layout, 0))}",
          flush=True)
    cand = torch.arange(POOL, dtype=torch.int32, device=DEV).expand(rows, -1).contiguous()
    part = torch.empty(rows, POOL // WORLD * CB, dtype=torch.float16, device=DEV)
    print(f"   _rx_scores: {kernel_info(rx_launch(q, w, cache, table, pos, valid, req, cand[:, ::WORLD], part, layout))}",
          flush=True)

def ab(old, new):
    """A B B A: (old median, new median, old (min, max), new (min, max))."""
    a1, b1, b2, a2 = timed(old), timed(new), timed(new), timed(old)
    old_m, new_m = (a1[0] + a2[0]) / 2, (b1[0] + b2[0]) / 2
    return old_m, new_m, (min(a1[1], a2[1]), max(a1[2], a2[2])), (min(b1[1], b2[1]), max(b1[2], b2[2]))


def cache_for(ratio, rows, positions):
    layout = pk.PackedLayout({0: ratio}, PAGE)
    logical = -(-positions // PAGE) + 1
    pages = max(logical, min(rows * logical, CACHE_BUDGET // layout.page_bytes)) + 1
    cache = torch.randint(0, 256, (pages, layout.page_bytes), dtype=torch.uint8, device=DEV)
    _, prow, _, offset = layout.regions[0]
    idx = cache[:, offset:offset + prow * 68].view(pages, prow, 68)
    idx[..., 64:] = torch.randint(122, 131, (pages, prow, 4), dtype=torch.uint8, device=DEV)
    return layout, cache, pages


def frame(rows, index_class, positions, ratio):
    layout, cache, pages = cache_for(ratio, rows, positions)
    logical = index_class // PAGE
    row = torch.arange(rows, device=DEV)[:, None]
    span = -(-positions // PAGE) + 1
    table = ((torch.arange(logical, device=DEV)[None, :] + row * span) % (pages - 1)).to(torch.int32)
    q = attention_qdq((torch.randn(rows * 32, 128, device=DEV) * 0.5).half(), fp4=True, group=32).view(rows, 32, 128)
    w = (torch.randn(rows, 32, device=DEV) * 0.2).half()
    pos = (positions - 1 - 37 * torch.arange(rows, device=DEV)).clamp_min(0)
    valid = torch.ones(rows, dtype=torch.bool, device=DEV)
    req = torch.arange(rows, dtype=torch.int32, device=DEV)
    return layout, cache, table, q, w, pos, valid, req


def fmt(r):
    o, n, (omin, omax), (nmin, nmax) = r
    return f"{o:8.1f} [{omin:.1f}-{omax:.1f}] -> {n:8.1f} [{nmin:.1f}-{nmax:.1f}]  x{o / n:5.2f}"


def bench_config(rows, index_class, positions, results, sweep):
    key = f"rows{rows}_class{index_class}_pos{positions}"
    entry = results.setdefault(key, {})
    k = 512
    # ---- ratio-2 full layer
    width = index_class // 2
    f = frame(rows, index_class, positions, 2)
    layout, cache, table, q, w, pos, valid, req = f
    shard = torch.empty(rows, width // WORLD, dtype=torch.float16, device=DEV)
    entry["full2_scores"] = ab(
        lambda: oracle.shard_scores(q, w, cache, table, pos, valid, req, shard, layout=layout, source=0, rank=0),
        lambda: ish.shard_scores(q, w, cache, table, pos, valid, req, shard, layout=layout, source=0, rank=0))
    gathered = torch.empty(WORLD, rows, width // WORLD, dtype=torch.float16, device=DEV)
    for r in range(WORLD):
        ish.shard_scores(q, w, cache, table, pos, valid, req, gathered[r], layout=layout, source=0, rank=r)
    out = torch.empty(rows, k, dtype=torch.int32, device=DEV)
    entry["full2_topk"] = ab(lambda: oracle.topk(out, gathered, pos, valid, 2, k, group=BN),
                             lambda: mu_topk.topk(out, gathered, pos, valid, 2, k, group=BN))
    if sweep:
        for variant, (block, warps) in {"one_prog_b4096_w16": (4096, 16), "one_prog_b2048_w8": (2048, 8),
                                        "one_prog_b4096_w32": (4096, 32)}.items():
            if width <= 32768:
                sweep_timed(entry, f"full2_topk_{variant}", lambda block=block, warps=warps: oracle._index_topk[(rows,)](
                    gathered, out, pos, valid, width, gathered.stride(1), out.stride(0), gathered.stride(0), None, 0,
                    0, 0, RATIO=2, K=k, BLOCK=block, RANKS=WORLD, GROUP=BN, CB=0, num_warps=warps))
    del f, layout, cache, table, gathered
    # ---- ratio-1 source layer and consumer
    width = index_class
    layout, cache, table, q, w, pos, valid, req = frame(rows, index_class, positions, 1)
    shard = torch.empty(rows, width // WORLD, dtype=torch.float16, device=DEV)
    entry["src1_scores"] = ab(
        lambda: oracle.shard_scores(q, w, cache, table, pos, valid, req, shard, layout=layout, source=0, rank=0),
        lambda: ish.shard_scores(q, w, cache, table, pos, valid, req, shard, layout=layout, source=0, rank=0))
    if sweep:
        default = ish.SHARD_WAVE
        for wave in (4, 8, 32, 1 << 20):
            ish.SHARD_WAVE = wave
            sweep_timed(entry, f"src1_scores_wave{wave}", lambda: ish.shard_scores(
                q, w, cache, table, pos, valid, req, shard, layout=layout, source=0, rank=0))
        ish.SHARD_WAVE = default
        kernel_report(rows, q, w, cache, table, pos, valid, req, layout, width)
    gathered = torch.empty(WORLD, rows, width // WORLD, dtype=torch.float16, device=DEV)
    for r in range(WORLD):
        ish.shard_scores(q, w, cache, table, pos, valid, req, gathered[r], layout=layout, source=0, rank=r)
    cand = torch.empty(rows, POOL, dtype=torch.int32, device=DEV)
    entry["src1_select"] = ab(
        lambda: mu_reindex.select_ranked(out, gathered, pos, valid, 1, oracle.topk, candidates=cand, block=CB,
                                         publish=True, group=BN),
        lambda: mu_reindex.select_ranked(out, gathered, pos, valid, 1, mu_topk.topk, candidates=cand, block=CB,
                                         publish=True, group=BN))
    if sweep:
        default = itk.ROWS_WAVE
        for wave in (2, 8):
            itk.ROWS_WAVE = wave
            sweep_timed(entry, f"src1_select_rowswave{wave}", lambda: mu_reindex.select_ranked(
                out, gathered, pos, valid, 1, mu_topk.topk, candidates=cand, block=CB, publish=True, group=BN))
        itk.ROWS_WAVE = default
    q2 = attention_qdq((torch.randn(rows * 32, 128, device=DEV) * 0.5).half(), fp4=True, group=32).view(rows, 32, 128)
    per = POOL // WORLD
    part = torch.empty(rows, per * CB, dtype=torch.float16, device=DEV)
    rx = []
    for r in range(WORLD):
        rx.append(ab(
            lambda r=r: oracle.candidate_scores(q2, w, cache, table, pos, valid, req, cand[:, r * per:(r + 1) * per],
                                            layout=layout, layer=0, block=CB, out=part, fill=True),
            lambda r=r: mu_reindex.candidate_scores(q2, w, cache, table, pos, valid, req, cand[:, r::WORLD],
                                                layout=layout, layer=0, block=CB, out=part, fill=True)))
    entry["rx_scores_slowest_rank"] = (max(x[0] for x in rx), max(x[1] for x in rx),
                                       (min(x[2][0] for x in rx), max(x[2][1] for x in rx)),
                                       (min(x[3][0] for x in rx), max(x[3][1] for x in rx)))
    entry["rx_scores_per_rank_old"] = [x[0] for x in rx]
    entry["rx_scores_per_rank_new"] = [x[1] for x in rx]
    old_rows = torch.empty(WORLD, rows, per * CB, dtype=torch.float16, device=DEV)
    new_rows = torch.empty_like(old_rows)
    for r in range(WORLD):
        oracle.candidate_scores(q2, w, cache, table, pos, valid, req, cand[:, r * per:(r + 1) * per].contiguous(),
                                layout=layout, layer=0, block=CB, out=old_rows[r], fill=True)
        mu_reindex.candidate_scores(q2, w, cache, table, pos, valid, req, cand[:, r::WORLD], layout=layout, layer=0,
                                    block=CB, out=new_rows[r], fill=True)
    entry["ctk"] = ab(lambda: oracle.candidate_topk(out, old_rows, pos, valid, 1, width, cand, CB, group=per * CB),
                      lambda: itk.candidate_topk(out, new_rows, pos, valid, 1, width, cand, CB, group=CB))
    if sweep:
        sweep_timed(entry, "ctk_one_prog_b4096_w16", lambda: oracle._index_topk[(rows,)](
            new_rows, out, pos, valid, width, new_rows.stride(1), out.stride(0), new_rows.stride(0), cand,
            cand.stride(0), cand.shape[1], width, RATIO=1, K=k, BLOCK=4096, RANKS=WORLD, GROUP=CB, CB=CB,
            num_warps=16))
    old_sum = sum(entry[p][0] for p in ("full2_scores", "full2_topk", "src1_scores", "src1_select",
                                        "rx_scores_slowest_rank", "ctk"))
    new_sum = sum(entry[p][1] for p in ("full2_scores", "full2_topk", "src1_scores", "src1_select",
                                        "rx_scores_slowest_rank", "ctk"))
    # a 32K/1M-class round: 3 ratio-2 full layers, the source, 4 consumers
    round_old = 3 * (entry["full2_scores"][0] + entry["full2_topk"][0]) + entry["src1_scores"][0] + \
        entry["src1_select"][0] + 4 * (entry["rx_scores_slowest_rank"][0] + entry["ctk"][0])
    round_new = 3 * (entry["full2_scores"][1] + entry["full2_topk"][1]) + entry["src1_scores"][1] + \
        entry["src1_select"][1] + 4 * (entry["rx_scores_slowest_rank"][1] + entry["ctk"][1])
    entry["round_index_kernels_us"] = (round_old, round_new)
    print(f"== {key}: per-layer pieces old {old_sum:.1f} us -> new {new_sum:.1f} us; 8-layer round (rank-local "
          f"kernels) {round_old:.1f} -> {round_new:.1f} us", flush=True)
    for p in ("full2_scores", "full2_topk", "src1_scores", "src1_select", "rx_scores_slowest_rank", "ctk"):
        print(f"   {p:24s} {fmt(entry[p])}", flush=True)
    for p, v in entry.items():
        if any(t in p for t in ("one_prog", "wave")):
            print(f"   sweep {p:28s} {v[0]:8.1f} [{v[1]:.1f}-{v[2]:.1f}]", flush=True)
    print(f"   rx per rank old {[round(x, 1) for x in entry['rx_scores_per_rank_old']]}", flush=True)
    print(f"   rx per rank new {[round(x, 1) for x in entry['rx_scores_per_rank_new']]}", flush=True)


def main():
    results = {"device": torch.cuda.get_device_name(), "torch": torch.__version__}
    import triton
    results["triton"] = triton.__version__
    torch.manual_seed(0)
    for index_class, positions in ((32768, 8192), (1 << 20, 8192), (1 << 20, 40960), (1 << 20, 175000),
                                   (1 << 20, 640000)):
        for rows in (1, 6, 8, 16, 24, 32):
            sweep = rows in (6, 16, 24, 32) and positions in (8192, 175000)
            try:
                bench_config(rows, index_class, positions, results, sweep)
            except Exception as exc:  # noqa: BLE001 (report and continue with the next shape)
                print(f"!! rows {rows} class {index_class} positions {positions}: {exc!r}", flush=True)
            torch.cuda.empty_cache()
        if len(sys.argv) > 1:
            with open(sys.argv[1], "w") as fh:
                json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
