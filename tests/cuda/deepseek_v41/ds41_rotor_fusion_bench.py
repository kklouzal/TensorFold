"""H64 attention-chain fusion (kernels/rotor_rope.py, Speculation.backup_insert_rings) on one V100: CUDA-graph
timings of the former separate launches against the one-launch chains (development bench).

Usage: python ds41_rotor_fusion_bench.py OUT.json BASE_SRC
  Runs itself twice: this tree (fused chains) and, in a child with PYTHONPATH=BASE_SRC, the former source tree
  (separate launches: apply_rope + rotate_h64, rotate_h64 + rope_qdq, verify-frame window rms + apply_rope +
  pack_h64 (now decode_window_rope + pack_h64), _ring_backup + insert_ring).
Shapes: the TP8 DS41 attention layer (8 local heads x 512, window rows 512, H64 rows 272), rows 1/6/8/16/32, plus
prompt-sized rows 256/2048 for the query and output chains. Each chain is captured 40 times in one graph (40
layers); us per chain = graph time / 40, median of 7 replays of 20. ``layer_*``: a whole layer's chains back to
back (drafted: query, window, ring, output; ordinary: query, ring-writing window, output), gaps included.
``query_w*`` / ``output_w*``: the fused kernels at a fixed warp count (rotor_rope.WARPS sweep).
"""

import json
import os
import statistics
import subprocess
import sys

import torch

ROWS = (1, 6, 8, 16, 32)
PROMPT_ROWS = (256, 2048)
REPS = 40
LAYERS = 40         # "rings": one verify forward's launch for all layers; "ring": the same launch for one layer
dev = torch.device("cuda")


def graph_us(fn, reps=REPS, iters=20, trials=7):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(trials):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            graph.replay()
        stop.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(stop) * 1e3 / (iters * reps))
    return round(statistics.median(times), 2)


def chains(rows, fused):
    from tensorfold.families.deepseek_v4.cuda import speculation as sp
    from tensorfold.families.deepseek_v4.cuda.kernels import mu_packed as pk
    from tensorfold.families.deepseek_v4.cuda.kernels.norm import rms_norm
    from tensorfold.families.deepseek_v4.cuda.kernels.quant_rope import apply_rope, rope_table
    from tensorfold.families.deepseek_v4.cuda.kernels.rope_qdq import decode_window_rope, rope_qdq
    from tensorfold.families.deepseek_v4.cuda.rotor_cache import RotorCache

    torch.manual_seed(rows)
    owner = RotorCache(dev)
    table = rope_table(16384, device=dev)
    positions = torch.arange(8000, 8000 + rows, dtype=torch.int64, device=dev)
    valid = torch.ones(rows, dtype=torch.bool, device=dev)
    query = torch.randn(rows, 8, 512, device=dev).half()
    output = torch.randn(rows, 8, 512, device=dev).half()
    window = torch.randn(rows, 512, device=dev).half()
    weight = torch.rand(512, device=dev) + 0.5
    scratch = max(64, rows)
    slots = torch.arange(rows, dtype=torch.int32, device=dev)
    ring = torch.zeros(scratch + 1, pk.RING, 272, dtype=torch.uint8, device=dev)
    words = ring.view(torch.int32)
    backup = torch.zeros(LAYERS, scratch + 1, sp.MAX_ROWS, 68, dtype=torch.int32, device=dev)
    rings = torch.zeros(LAYERS, *words.shape, dtype=torch.int32, device=dev)
    addresses = torch.tensor([r.data_ptr() for r in rings], dtype=torch.int64, device=dev)
    windows = torch.zeros(LAYERS, rows, 68, dtype=torch.int32, device=dev)
    saved = torch.zeros(scratch + 1, sp.MAX_ROWS, dtype=torch.int64, device=dev)
    # Verify frame layout: requests of up to 6 rows.
    per = 6
    token_req = (torch.arange(rows, device=dev) // per).to(torch.int32)
    requests = (rows + per - 1) // per
    qsl = torch.tensor([min(r * per, rows) for r in range(requests + 1)], dtype=torch.int32, device=dev)
    req_slot = torch.arange(requests, dtype=torch.int32, device=dev)
    packed = torch.zeros(rows, 272, dtype=torch.uint8, device=dev)
    ring_args = {"S": scratch, "REQUESTS": requests, "K": sp.MAX_ROWS, "RING_ROWS": pk.RING, "ROW_WORDS": 68,
                 "BLOCK": 128}

    def window_ring():
        return owner.pack(decode_window_rope(window, positions, table, weight, 1e-6), valid, 3,
                          decode_ring=(ring, positions, slots))

    if fused:
        out = {
            "query": lambda: owner.rope_rotate(query, positions, table, valid, 3),
            "output": lambda: owner.unrotate_rope_qdq(output, positions, table, valid, 3),
            "window": lambda: owner.pack(decode_window_rope(window, positions, table, weight, 1e-6), valid, 3),
            # keep: `addresses` holds rings' pointers, not references
            "ring": lambda keep=rings: sp._ring_backup_insert[(rows, 1)](addresses, backup, saved, windows, positions, valid,
                                                              valid, token_req, qsl, req_slot, rows, **ring_args),
            "rings": lambda keep=rings: sp._ring_backup_insert[(rows, LAYERS)](addresses, backup, saved, windows, positions,
                                                                    valid, valid, token_req, qsl, req_slot, rows,
                                                                    **ring_args),
        }
    else:
        out = {
            "query": lambda: owner.rotate(apply_rope(query, positions, table), valid, 3),
            "output": lambda: rope_qdq(owner.rotate(output, valid, 3, inverse=True), positions, table,
                                       inverse=True, group=32),
            "window": lambda: owner.pack(apply_rope(rms_norm(window, weight, 1e-6), positions, table), valid, 3),
            "ring": lambda: (sp._ring_backup[(rows,)](words, backup[0], saved, positions, valid, token_req, qsl,
                                                       req_slot, **ring_args),
                             pk.insert_ring(ring, packed, positions, valid, token_req, qsl, req_slot)),
        }
    if rows > 64:
        return {name: out[name] for name in ("query", "output")}
    out["layer_drafted"] = lambda: (out["query"](), out["window"](), out["ring"](), out["output"]())
    out["layer_ordinary"] = lambda: (out["query"](), window_ring(), out["output"]())
    return out


def measure(fused):
    result = {}
    for rows in ROWS + PROMPT_ROWS:
        for name, fn in chains(rows, fused).items():
            result.setdefault(name, {})[rows] = graph_us(fn)
    if fused:
        from tensorfold.families.deepseek_v4.cuda.kernels import rotor_rope

        chosen = dict(rotor_rope.WARPS)
        for warps in (1, 2, 4):
            rotor_rope.WARPS = {name: (warps, warps) for name in chosen}
            for rows in ROWS + PROMPT_ROWS:
                table = chains(rows, True)
                for name in ("query", "output"):
                    result.setdefault(f"{name}_w{warps}", {})[rows] = graph_us(table[name])
        rotor_rope.WARPS = chosen
    return result


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        print(json.dumps(measure(False)))
        sys.exit(0)
    out_path, base = sys.argv[1], sys.argv[2]
    env = dict(os.environ, PYTHONPATH=base)
    child = subprocess.run([sys.executable, __file__, "--child"], env=env, check=False, capture_output=True,
                           text=True, timeout=900)
    if child.returncode:
        raise SystemExit(child.stdout + child.stderr)
    former = json.loads(child.stdout.strip().splitlines()[-1])
    fused = measure(True)
    report = {"former": former, "fused": fused, "ratio": {}}
    for name, per_rows in former.items():
        report["ratio"][name] = {rows: round(fused[name][int(rows)] / us, 3) for rows, us in per_rows.items()}
    print(json.dumps(report, indent=1))
    with open(out_path, "w") as handle:
        json.dump(report, handle, indent=1)
