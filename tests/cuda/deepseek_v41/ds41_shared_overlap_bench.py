"""DeepSeek-V4.1 decode MoE on one V100: the shared expert on a forked graph branch vs inline (development bench).

    python ds41_shared_overlap_bench.py PLANES_DIR OUT.json                   (kernel sequence)
    python ds41_shared_overlap_bench.py layer PLANES_DIR BASE_TARGET OUT.json (Target.moe: this source vs BASE_TARGET)

PLANES_DIR: rank 0's shared-expert rows of layers 0..5 (ffn_{gate,up,down}_shexp .npy + meta.json, as written by
ds41_dense_split_sweep.py extract). One layer's decode MoE as Target.moe runs it below the lattice threshold
(shard None): the FP32 router projection (BF16 [384, 5120], random), route_local to this EP group's 192 local
experts, ds41_decode_moe with ETP4 compact down fragments (synthetic IQ2_XXS banks, finite block scales), the shared
expert (real Q5_K rows: dense_rows gate/up, shared_swiglu, dense_rows down) and add_halves. A CUDA graph holds
LAYERS such layers (weights cycled so they stream from HBM; each layer's input is the previous output in FP16).

Variants (graph replay, us per layer; rounds A B C C B A):
  seq     one stream, Target.moe's order (router, routed experts, shared expert, add_halves);
  fork    the shared expert on a second stream forked before the router and joined before add_halves;
  fork_hi the same with a high-priority side stream.
Components alone (router / routed / shared) give the overlap bound. Every variant's output is compared bit for bit
with seq's (same kernels, same summation).

``layer`` times the production method itself: Target.moe of this source ("new") against Target.moe of another
target.py (BASE_TARGET, e.g. ``git show BASE:src/.../target.py``; "base"), on the same weights with the
production placement form (expert_to_local) and the cross-rank sum stubbed to the identity; "forced" is this
source with SHARED_FORK_MIN = 1 (the fork below the threshold). Rounds A B C C B A; outputs compared bit for bit.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

LOCAL, EXPERTS, TOP, HIDDEN, INTER = 192, 384, 6, 5120, 576
LAYERS, BANKS = 12, 4
MS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def shared_groups(planes_dir, scratch):
    from providerone.cuda.sm70 import ds41_dense as dense
    meta = json.loads((Path(planes_dir) / "meta.json").read_text())["tensors"]

    def planes(name):
        m = meta[name]
        raw = np.load(Path(planes_dir) / m["path"])
        p = dense.Planes(dense.FORMAT[m["ggml_type"]], raw.shape[0], m["k"], "cuda")
        p.pack(torch.from_numpy(raw).cuda(), m["ggml_type"], m["first_step"])
        return p

    out = []
    for layer in range(6):
        gu = dense.Group([planes(f"blk.{layer}.ffn_gate_shexp.weight"), planes(f"blk.{layer}.ffn_up_shexp.weight")],
                         scratch)
        down = dense.Group([planes(f"blk.{layer}.ffn_down_shexp.weight")], scratch)
        out.append((gu, down))
    return out


def iq2_xxs(shape, generator, device="cuda"):
    """Random IQ2_XXS blocks (66 bytes) with FP16 block scale 2**-10."""
    raw = torch.randint(256, (*shape, 66), dtype=torch.uint8, generator=generator, device=device)
    raw[..., 0] = 0
    raw[..., 1] = 0x14
    return raw.flatten(-2)


def routed_bank(generator, cpu_generator):
    from providerone.cuda.sm70 import ds41_decode_moe as em
    from providerone.cuda.sm70.ds41_expert_planes import store
    ext = em.extension()
    gate = iq2_xxs((LOCAL, INTER, HIDDEN // 256), generator)
    up = iq2_xxs((LOCAL, INTER, HIDDEN // 256), generator)
    width = ext.compact_down_row_bytes(16)
    down = torch.empty((LOCAL, HIDDEN, width), dtype=torch.uint8)
    for e in range(0, LOCAL, 16):       # whole source rows (9 blocks of the 2304 inputs), ETP slice 0
        source = iq2_xxs((16, HIDDEN, 2304 // 256), cpu_generator, "cpu").contiguous()
        ext.pack_down_fragments(source.view(-1), down[e:e + 16].view(-1), 16, 0)
    return store(gate, 16), store(up, 16), store(down.cuda(), 16, down=True)


def graph_us(graph, reps=7):
    graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 1e3 / LAYERS)
    return float(np.median(samples))


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    return graph, out


def main(planes_dir, out_path):
    from providerone.cuda.sm70 import ds41_decode_moe as em
    from providerone.cuda.sm70 import ds41_dense as dense
    from providerone.cuda.sm70 import ds41_gate
    from providerone.cuda.sm70 import onecat_ds41 as native
    from providerone.families.deepseek_v4.cuda.kernels.band import add_halves, route_local
    from providerone.families.deepseek_v4.cuda.kernels.mhc import fp32_projection

    dense.prepare()
    native.prepare()
    ds41_gate.prepare()
    generator = torch.Generator(device="cuda").manual_seed(0)
    scratch = dense.Scratch("cuda")
    shared = shared_groups(planes_dir, scratch)
    cpu_generator = torch.Generator().manual_seed(1)
    banks = [routed_bank(generator, cpu_generator) for _ in range(BANKS)]
    gates = [(torch.randn(EXPERTS, HIDDEN, generator=generator, device="cuda") * 0.02).bfloat16()
             for _ in range(6)]
    biases = [torch.randn(EXPERTS, generator=generator, device="cuda") * 0.01 for _ in range(6)]
    ws = em.Workspace("cuda")
    sides = {"fork": torch.cuda.Stream(), "fork_hi": torch.cuda.Stream(priority=-1)}
    log("weights ready", torch.cuda.memory_allocated() >> 20, "MiB")

    def shared_expert(i, x):
        gu, down = shared[i % 6]
        return down(native.shared_swiglu(*gu(x)))[0]

    def router(i, x):
        return route_local(fp32_projection(x, gates[i % 6]), biases[i % 6], TOP, 1.5, 0, LOCAL)

    def routed(i, x, local, weights):
        return ws.experts(x, local, weights, *banks[i % BANKS], 16, 16, 0)

    def layer(i, x, side):
        if side is not None:
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                sh = shared_expert(i, x)
        local, weights = router(i, x)
        out = routed(i, x, local, weights)
        if side is None:
            sh = shared_expert(i, x)
        else:
            torch.cuda.current_stream().wait_stream(side)
        return add_halves(out, sh)

    def forward(x0, side):
        x = x0
        for i in range(LAYERS):
            y = layer(i, x, side)
            x = y.half()
        return y

    report = {"device": torch.cuda.get_device_name(), "layers_per_graph": LAYERS, "ms": {}}
    for m in MS:
        x0 = (torch.randn(m, HIDDEN, generator=generator, device="cuda") * 0.5).half()
        graphs, outs = {}, {}
        for name in ("seq", "fork", "fork_hi"):
            graphs[name], outs[name] = capture(lambda name=name, x0=x0: forward(x0, sides.get(name)))
        # components alone (each a graph of LAYERS calls on the same rows)
        rl = [router(i, x0) for i in range(LAYERS)]
        comp = {
            "router": capture(lambda x0=x0: [router(i, x0) for i in range(LAYERS)])[0],
            "routed": capture(lambda x0=x0, rl=rl: [routed(i, x0, *rl[i]) for i in range(LAYERS)])[0],
            "shared": capture(lambda x0=x0: [shared_expert(i, x0) for i in range(LAYERS)])[0],
            "add": capture(lambda x0=x0: [add_halves(x0, x0).half() for _ in range(LAYERS)])[0],
        }
        samples = {name: [] for name in graphs}
        for _ in range(3):
            for name in ("seq", "fork", "fork_hi", "fork_hi", "fork", "seq"):
                samples[name].append(graph_us(graphs[name]))
        for g in graphs.values():
            g.replay()
        torch.cuda.synchronize()
        exact = {name: bool(torch.equal(outs[name], outs["seq"])) for name in ("fork", "fork_hi")}
        finite = bool(torch.isfinite(outs["seq"]).all())
        entry = {"us": {n: float(np.median(v)) for n, v in samples.items()}, "samples": samples,
                 "components_us": {n: graph_us(g) for n, g in comp.items()}, "exact_vs_seq": exact,
                 "finite": finite,
                 "local_routes": int((rl[0][1] > 0).sum()), "distinct_local": int(rl[0][0][rl[0][1] > 0].unique().numel())}
        u = entry["us"]
        entry["fork_saving_us"] = u["seq"] - u["fork"]
        report["ms"][m] = entry
        log(f"M{m:3d} seq {u['seq']:7.2f} fork {u['fork']:7.2f} fork_hi {u['fork_hi']:7.2f} us/layer "
            f"(saving {entry['fork_saving_us']:+6.2f}); components "
            + " ".join(f"{k} {v:6.2f}" for k, v in entry["components_us"].items())
            + f"; exact {exact} finite {finite} routes {entry['local_routes']} distinct {entry['distinct_local']}")
        del graphs, comp
        torch.cuda.synchronize()
        Path(out_path).write_text(json.dumps(report, indent=1))


def layer_mode(planes_dir, base_path, out_path):
    import importlib.util
    from types import SimpleNamespace

    from providerone.cuda.sm70 import ds41_decode_moe as em
    from providerone.cuda.sm70 import ds41_dense as dense
    from providerone.cuda.sm70 import ds41_gate
    from providerone.cuda.sm70 import onecat_ds41 as native
    from providerone.families.deepseek_v4.cuda import target as new
    from providerone.families.deepseek_v4.cuda.kernels.band import add_halves

    spec = importlib.util.spec_from_file_location("providerone.families.deepseek_v4.cuda._target_base", base_path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    dense.prepare()
    native.prepare()
    ds41_gate.prepare()
    generator = torch.Generator(device="cuda").manual_seed(0)
    cpu_generator = torch.Generator().manual_seed(1)
    scratch = dense.Scratch("cuda")
    shared = shared_groups(planes_dir, scratch)
    banks = [routed_bank(generator, cpu_generator) for _ in range(BANKS)]
    layers = []
    for i in range(6):
        placement = torch.full((EXPERTS,), -1, dtype=torch.int32)
        placement[torch.randperm(EXPERTS, generator=cpu_generator)[:LOCAL]] = torch.arange(LOCAL, dtype=torch.int32)
        gate, up, down = banks[i % BANKS]
        layers.append(SimpleNamespace(
            index=i, gate=(torch.randn(EXPERTS, HIDDEN, generator=generator, device="cuda") * 0.02).bfloat16(),
            gate_bias=torch.randn(EXPERTS, generator=generator, device="cuda") * 0.01,
            expert_to_local=placement.cuda(), exp_gate=gate, exp_up=up, exp_down=down, gate_up_type=16,
            down_type=16, down_left=0, sh_gu=shared[i][0], sh_down=shared[i][1], expert_groups_changed=False))
    owner = SimpleNamespace(g=SimpleNamespace(top_k=6, routed_scale=1.5), local=range(LOCAL),
                            decode_moe=em.Workspace("cuda"), w=SimpleNamespace(compact_expert_down=True),
                            c=SimpleNamespace(sum=lambda y, dtype: y.to(dtype), sum_half=lambda y: y.half(),
                                              sums_terms=lambda *_: False, sum_half_pair=add_halves,
                                              sum_parts_pair=add_halves),
                            _linear=new.Target._linear,
                            shared_stream=torch.cuda.Stream(), lattice=None, fp32_sp=False)
    log("weights ready", torch.cuda.memory_allocated() >> 20, "MiB; fork threshold", new.SHARED_FORK_MIN)
    minimum = new.SHARED_FORK_MIN

    def forward(x0, moe):
        x = x0
        for i in range(LAYERS):
            x = moe(owner, layers[i % 6], x)
        return x

    def run(name, x0):
        new.SHARED_FORK_MIN = 1 if name == "forced" else minimum
        try:
            return forward(x0, base.Target.moe if name == "base" else new.Target.moe)
        finally:
            new.SHARED_FORK_MIN = minimum

    report = {"device": torch.cuda.get_device_name(), "layers_per_graph": LAYERS, "fork_min": minimum, "ms": {}}
    for m in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96):
        x0 = (torch.randn(m, HIDDEN, generator=generator, device="cuda") * 0.5).half()
        names = ("base", "new", "forced")
        graphs, outs = {}, {}
        for name in names:
            graphs[name], outs[name] = capture(lambda name=name, x0=x0: run(name, x0))
        samples = {name: [] for name in names}
        for _ in range(3):
            for name in (*names, *reversed(names)):
                samples[name].append(graph_us(graphs[name]))
        for g in graphs.values():
            g.replay()
        torch.cuda.synchronize()
        eager = run("new", x0)
        exact = {name: bool(torch.equal(outs[name], outs["base"])) for name in ("new", "forced")}
        exact["eager_new"] = bool(torch.equal(eager, outs["base"]))
        entry = {"us": {n: float(np.median(v)) for n, v in samples.items()}, "samples": samples,
                 "exact_vs_base": exact, "finite": bool(torch.isfinite(outs["base"]).all())}
        u = entry["us"]
        report["ms"][m] = entry
        log(f"M{m:3d} base {u['base']:7.2f} new {u['new']:7.2f} forced {u['forced']:7.2f} us/layer "
            f"(new saves {u['base'] - u['new']:+6.2f}, {100 * (u['base'] - u['new']) / u['base']:+.1f}%); "
            f"exact {exact} finite {entry['finite']}")
        del graphs
        torch.cuda.synchronize()
        Path(out_path).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    if sys.argv[1] == "layer":
        layer_mode(*sys.argv[2:5])
    else:
        main(sys.argv[1], sys.argv[2])
