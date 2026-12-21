"""One-GPU CUDA-graph timing of the rank-local decode top-k (index_shard.select_rank_local, 2026-12-05) against the
selection over all-gathered rows (select_gathered), per rank, at decode shapes: rows 1, 6, 16, 32; positions 8K and
30K (32K and 1M index classes), 40K, 175K, 640K (1M class).

Per configuration, measured in A B B A order (old / new; ``ds41_index_occupancy_bench.ab``):
- ``full2``: a ratio-2 full layer (2 / 8 / 14). Old: mu_topk.topk over the gathered rows. New: rank 0's local top-k
  + merge_topk of the 8 ranks' candidates (the slowest rank is not modelled: every rank's local top-k has the same
  shape, and rank 0 holds the row's first block);
- ``src1``: the ratio-1 pool source (layer 20; plain top-k when the class has no pool). Old: select_ranked's publish
  (block maxima, top-2048 blocks, top-512) over the gathered rows. New: local top-512, local block maxima, local
  top-2048 blocks, both merges.
The all-gather needs 8 GPUs and is not run: its payload per rank is reported (old: rows x width / 8 FP16; new:
rows x candidates) with an estimate from the 8x V100 measurements in docs/fork-reference.md (small all-gather 4.0 us
at 8 B, 16.1 at 50 KiB, 35.4 at 128 KiB, 58.7 at 256 KiB; NCCL above, fitted to the fresh review's 102 us mean over
the 1M class's four C1 gathers of 768 KiB x 3 and 1.5 MiB), uncertain by tens of percent.
Also per configuration (new kernels only, unchanged by this change): shard_scores of both layers, a consumer
layer's candidate_scores (rank 0) and candidate top-k, for an 8-layer round (3 full + source + 4 consumers) of
rank-local index kernels plus estimated gathers. Usage: python ds41_rank_local_topk_bench.py [json_out]
"""
import itertools
import json
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from ds41_index_occupancy_bench import ab, fmt, frame, timed

from tensorfold.families.deepseek_v4.cuda.kernels import index_shard as ish
from tensorfold.families.deepseek_v4.cuda.kernels import index_topk as itk
from tensorfold.families.deepseek_v4.cuda.kernels import mu_reindex, mu_topk

DEV = "cuda"
WORLD, BN, POOL, CB, K = 8, 64, 2048, 8, 512


def gather_us(payload):
    """Estimated in-graph all-gather time (us) of ``payload`` bytes per rank (see the module docstring)."""
    points = ((8, 4.0), (50 << 10, 16.1), (128 << 10, 35.4), (256 << 10, 58.7))
    if payload <= points[-1][0]:
        for (b0, t0), (b1, t1) in itertools.pairwise(points):
            if payload <= b1:
                return t0 + (max(payload, b0) - b0) * (t1 - t0) / (b1 - b0)
    return 58.7 + (payload - (256 << 10)) / 1024 * 0.0615


def merge_sweep(entry, name, out, cand, pos, valid, ratio, width, group, variants):
    """merge_topk's launch at other (num_warps, LISTS): integer-only arithmetic, so equal output (checked) and only
    the time changes."""
    world, rows, kc = cand.shape
    cells = torch.empty(rows, width // group, dtype=torch.int32, device=DEV)
    want = out.clone()
    for warps, lists in variants:
        def launch(warps=warps, lists=lists):
            itk._merge_candidates[(rows,)](
                cand, out, pos, valid, cells, width, cand.stride(0), cand.stride(1), out.stride(0), cells.stride(0),
                RATIO=ratio, K=out.shape[1], KC=kc, LISTS=lists, GROUP=group, WORLD=world,
                PACK=16 if cand.dtype == torch.int32 else 32, CT=128, num_warps=warps)
        try:
            out.fill_(-5)
            launch()
            assert torch.equal(out, want), "merge variant output differs"
            entry[f"{name}_merge_w{warps}_l{lists}"] = timed(launch)
        except Exception as exc:  # noqa: BLE001 (a variant that does not compile is reported, not fatal)
            print(f"!! sweep {name} w{warps} l{lists}: {exc!r}"[:300], flush=True)
    out.copy_(want)


def shards(rows, width, f):
    layout, cache, table, q, w, pos, valid, req = f
    out = torch.empty(WORLD, rows, width // WORLD, dtype=torch.float16, device=DEV)
    for r in range(WORLD):
        ish.shard_scores(q, w, cache, table, pos, valid, req, out[r], layout=layout, source=0, rank=r)
    return out


def bench_config(rows, index_class, positions, results):
    key = f"rows{rows}_class{index_class}_pos{positions}"
    entry = results.setdefault(key, {})
    # ---- ratio-2 full layer
    width = index_class // 2
    f = frame(rows, index_class, positions, 2)
    layout, cache, table, q, w, pos, valid, req = f
    gathered = shards(rows, width, f)
    part = width // WORLD
    columns, dtype = itk.candidate_columns(K, part), itk.candidate_dtype(part)
    cand = torch.empty(WORLD, rows, columns, dtype=dtype, device=DEV)
    for r in range(WORLD):
        itk.index_topk_rows(cand[r], gathered[r], pos, valid, 2, columns, local=(r, WORLD, BN, width))
    out = torch.empty(rows, K, dtype=torch.int32, device=DEV)
    want = mu_topk.topk(torch.empty_like(out), gathered, pos, valid, 2, K, group=BN).clone()
    itk.merge_topk(out, cand, pos, valid, 2, width, group=BN)
    assert torch.equal(out, want), "full2 selection differs"

    def full_new():
        itk.index_topk_rows(cand[0], gathered[0], pos, valid, 2, columns, local=(0, WORLD, BN, width))
        itk.merge_topk(out, cand, pos, valid, 2, width, group=BN)

    entry["full2"] = ab(lambda: mu_topk.topk(out, gathered, pos, valid, 2, K, group=BN), full_new)
    entry["full2_local"] = timed(lambda: itk.index_topk_rows(cand[0], gathered[0], pos, valid, 2, columns,
                                                             local=(0, WORLD, BN, width)))
    entry["full2_merge"] = timed(lambda: itk.merge_topk(out, cand, pos, valid, 2, width, group=BN))
    sweep = index_class > 32768 and positions in (8192, 175000) and rows in (1, 6, 32)
    if sweep:
        merge_sweep(entry, "full2", out, cand, pos, valid, 2, width, BN, ((4, 8), (16, 8), (8, 4), (16, 4)))
    shard = torch.empty(rows, part, dtype=torch.float16, device=DEV)
    entry["full2_scores"] = timed(lambda: ish.shard_scores(q, w, cache, table, pos, valid, req, shard, layout=layout,
                                                           source=0, rank=0))
    entry["full2_bytes"] = (rows * part * 2, rows * columns * cand.element_size())
    f = layout = cache = table = gathered = cand = None   # free the full layer before the source layer
    torch.cuda.empty_cache()
    # ---- ratio-1 source layer (+ consumer pieces)
    width = index_class
    f = frame(rows, index_class, positions, 1)
    layout, cache, table, q, w, pos, valid, req = f
    gathered = shards(rows, width, f)
    part = width // WORLD
    columns, dtype = itk.candidate_columns(K, part), itk.candidate_dtype(part)
    publish = width > POOL * CB
    bcols = itk.candidate_columns(POOL, part // CB)
    words = 2 if dtype == torch.int64 else 1
    send = torch.empty(WORLD, rows, columns * words + (bcols if publish else 0), dtype=torch.int32, device=DEV)
    pos_view = send[:, :, :columns * words].view(dtype)
    blk_view = send[:, :, columns * words:]
    pool = torch.empty(rows, POOL, dtype=torch.int32, device=DEV)
    reach = None

    def local(r):
        nonlocal reach
        itk.index_topk_rows(pos_view[r], gathered[r], pos, valid, 1, columns, local=(r, WORLD, BN, width))
        if publish:
            bscores, reach = mu_reindex.local_block_scores(gathered[r], pos, valid, 1, width, r, CB, world=WORLD,
                                                           group=BN)
            itk.index_topk_rows(blk_view[r], bscores, reach, valid, 1, bcols,
                                local=(r, WORLD, BN // CB, width // CB))

    def merge():
        itk.merge_topk(out, pos_view, pos, valid, 1, width, group=BN)
        if publish:
            itk.merge_topk(pool, blk_view, reach, valid, 1, width // CB, group=BN // CB)

    def src_old():
        if publish:
            mu_reindex.select_ranked(out, gathered, pos, valid, 1, mu_topk.topk, candidates=pool, block=CB,
                                     publish=True, group=BN)
        else:
            mu_topk.topk(out, gathered, pos, valid, 1, K, group=BN)

    for r in range(WORLD):
        local(r)
    merge()
    got, got_pool = out.clone(), pool.clone()
    src_old()
    assert torch.equal(got, out) and (not publish or torch.equal(got_pool, pool)), "src1 selection differs"
    entry["src1"] = ab(src_old, lambda: (local(0), merge()))
    if sweep and publish:
        merge_sweep(entry, "pool", pool, blk_view, reach, valid, 1, width // CB, BN // CB,
                    ((4, 2), (16, 2), (16, 4), (32, 4), (32, 8)))
    entry["src1_local"] = timed(lambda: local(0))
    entry["src1_merge"] = timed(merge)
    shard = torch.empty(rows, part, dtype=torch.float16, device=DEV)
    entry["src1_scores"] = timed(lambda: ish.shard_scores(q, w, cache, table, pos, valid, req, shard, layout=layout,
                                                          source=0, rank=0))
    entry["src1_bytes"] = (rows * part * 2, rows * send.shape[2] * 4)
    if publish:
        per = POOL // WORLD
        part_c = torch.empty(rows, per * CB, dtype=torch.float16, device=DEV)
        entry["rx"] = timed(lambda: mu_reindex.candidate_scores(q, w, cache, table, pos, valid, req, pool[:, 0::WORLD],
                                                                layout=layout, layer=0, block=CB, out=part_c,
                                                                fill=True))
        compact = torch.empty(WORLD, rows, per * CB, dtype=torch.float16, device=DEV)
        for r in range(WORLD):
            mu_reindex.candidate_scores(q, w, cache, table, pos, valid, req, pool[:, r::WORLD], layout=layout,
                                        layer=0, block=CB, out=compact[r], fill=True)
        entry["ctk"] = timed(lambda: itk.candidate_topk(out, compact, pos, valid, 1, width, pool, CB, group=CB))
        entry["consumer_bytes"] = rows * per * CB * 2
    # ---- totals: rank-local kernels + estimated gathers (old / new)
    g_full = [gather_us(b) for b in entry["full2_bytes"]]
    g_src = [gather_us(b) for b in entry["src1_bytes"]]
    entry["gather_est_us"] = {"full2": g_full, "src1": g_src}
    pick = {"old": 0, "new": 1}
    rounds = {}
    for name, i in pick.items():
        total = 3 * (entry["full2_scores"][0] + entry["full2"][i] + g_full[i]) + entry["src1_scores"][0] + \
            entry["src1"][i] + g_src[i]
        if publish:
            total += 4 * (entry["rx"][0] + entry["ctk"][0] + gather_us(entry["consumer_bytes"]))
        rounds[name] = total
    entry["layers_round_us"] = rounds
    print(f"== {key}: index round (3 full + source{' + 4 consumers' if publish else ''}; kernels + est. gathers) "
          f"old {rounds['old']:.0f} us -> new {rounds['new']:.0f} us", flush=True)
    for p in ("full2", "src1"):
        print(f"   {p:6s} select {fmt(entry[p])}   local {entry[p + '_local'][0]:.1f} merge {entry[p + '_merge'][0]:.1f}"
              f"   gather bytes/rank {entry[p + '_bytes'][0]} -> {entry[p + '_bytes'][1]}  est "
              f"{entry['gather_est_us'][p][0]:.1f} -> {entry['gather_est_us'][p][1]:.1f} us   scores "
              f"{entry[p + '_scores'][0]:.1f}", flush=True)
    for p, v in entry.items():
        if "_merge_w" in p:
            print(f"   sweep {p:24s} {v[0]:8.1f} [{v[1]:.1f}-{v[2]:.1f}]", flush=True)
    if publish:
        print(f"   consumer rx {entry['rx'][0]:.1f} ctk {entry['ctk'][0]:.1f}", flush=True)


def main():
    results = {"device": torch.cuda.get_device_name(), "torch": torch.__version__}
    import triton
    results["triton"] = triton.__version__
    torch.manual_seed(0)
    for index_class, positions in ((32768, 8192), (32768, 30000), (1 << 20, 8192), (1 << 20, 30000),
                                   (1 << 20, 40960), (1 << 20, 175000), (1 << 20, 640000)):
        for rows in (1, 6, 16, 32):
            try:
                bench_config(rows, index_class, positions, results)
            except Exception as exc:  # noqa: BLE001 (report and continue with the next shape)
                print(f"!! rows {rows} class {index_class} positions {positions}: {exc!r}", flush=True)
            torch.cuda.empty_cache()
        if len(sys.argv) > 1:
            with open(sys.argv[1], "w") as fh:
                json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
