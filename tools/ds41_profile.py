"""DeepSeek-V4.1 SM70 per-kernel profile driver (development tool; one model load serves every case).

usage: ds41_profile.py MODEL_DIR OUT_DIR [--cases 16384x32,16384x8,...] [--corpus TEXT_FILE]

Eight rank processes (CUDA_VISIBLE_DEVICES=r, as tools/launch_cuda_tp.py and harness/m2.py) build DS41Engine
(serve=False, --parallel 32 --context 65536 graphs on: the matrix server's configuration, host prefix tier off).
Rank 0 drives through the control pipes; profiler / clone / eager-twin control frames use operation codes >= 900
handled by a driver-side ``_run`` wrapper on every rank (no production change).

Phases (rank 0 ``summary.json`` records each one's wall time):
  1. warm prefill: one unprofiled 8192-row chunk on slot 1 (allocator / cuBLAS first-use costs);
  2. prefill profiles (eager, annotated): slot 0 chunk [0, 8192) ("pf8k") then [8192, 16384) ("pf16k", the second
     chunk of a 16K prompt, last row's logits gathered) of real corpus text;
  3. each decode case prefills distinct corpus slices from position zero into its active slots. This keeps the
     KV window, C2 and Engram history consistent with the live decode positions and lets routing diverge by stream;
  4. per decode case (context x streams): 3 warm rounds, 10 timed rounds (no profiler), 5 profiled rounds of the
     startup graph replays, then one profiled eager twin (``Shape.body`` of the same bucket: the captured code,
     annotated) and one timed unannotated eager twin. A round is the Decoder's greedy round: replay with the
     compact packet (F_COMPACT), one wait, ``greedy_tokens``, next launch.
Each profile writes trace-<case>-r<rank>.json (Chrome trace) and comm-<case>-r<rank>.json (collective calls of
annotated phases: label stack, kind, dtype, elements). tools/ds41_profile_report.py turns them into tables.
"""

from __future__ import annotations

import argparse
import functools
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

OP_PROF_START, OP_PROF_STOP, OP_TWIN, OP_EXPORT_FENCE = 900, 901, 903, 904
HOST_PREFIX_BYTES = 16 << 30

ANNOTATE = [False]          # wrappers annotate (record_function + collective log) only inside annotated profiles
STACK: list[str] = []
COMM: list = []


def _wrap(owner, name, label):
    import torch
    raw = owner.__dict__.get(name) if isinstance(owner, type) else None
    original = raw if raw is not None else getattr(owner, name)
    if isinstance(original, staticmethod):
        original = original.__func__
        static = True
    else:
        static = False

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        if not ANNOTATE[0]:
            return original(*args, **kwargs)
        STACK.append(label)
        try:
            with torch.profiler.record_function("ds41:" + label):
                return original(*args, **kwargs)
        finally:
            STACK.pop()

    setattr(owner, name, staticmethod(wrapper) if static else wrapper)


def _comm_logger(kind, fn):
    def wrapper(tensor, *rest, **kwargs):
        if ANNOTATE[0]:
            COMM.append({"stack": list(STACK), "kind": kind, "dtype": str(tensor.dtype), "numel": tensor.numel(),
                         "bytes": tensor.numel() * tensor.element_size()})
            STACK.append("AG")
            try:
                with __import__("torch").profiler.record_function("ds41:AG"):
                    return fn(tensor, *rest, **kwargs)
            finally:
                STACK.pop()
        return fn(tensor, *rest, **kwargs)
    return wrapper


def install_wrappers():
    from tensorfold.families.deepseek_v4.cuda import target as T, engram as E
    from tensorfold.families.deepseek_v4.cuda.kernels import (band, mu_packed, quant_rope, mhc, mhc_fused, router,
                                                              mu_state, norm, rope_qdq, engram as kengram)
    from tensorfold.cuda.sm70 import onecat_ds41, ds41_dense, ds41_decode_moe, ds41_lattice_moe
    for name, label in [("begin", "begin"), ("end", "head"), ("attention", "attn"), ("_compress", "compress"),
                        ("_select", "indexer"), ("_attend", "attn.core"), ("moe", "moe"),
                        ("engram_layer", "engram"), ("embed", "embed"), ("_norm", "norm"), ("_linear", "linear")]:
        _wrap(T.Target, name, label)
    for name, label in [("insert_rows", "kv_insert"), ("insert_ring", "ring_insert"),
                        ("select_positions", "idx.select"), ("index_scores", "idx.scores"), ("_topk", "idx.topk"),
                        ("select_compressed_positions", "idx.prefill"), ("unpack_request_index", "idx.unpack"),
                        ("gather_attention", "attn.gather"), ("_attend_fused", "attn.fused")]:
        _wrap(mu_packed, name, label)
    _wrap(quant_rope, "apply_rope", "rope")
    _wrap(quant_rope, "attention_qdq", "qdq")
    _wrap(rope_qdq, "rope_qdq", "qdq")
    for name in ("hc_mixes", "collapse_hc", "expand_hc"):
        _wrap(mhc, name, "hc")
    _wrap(mhc, "fp32_projection", "router.proj")
    _wrap(mhc_fused, "hc_transition", "hc")
    _wrap(router, "route_topk", "router.topk")
    _wrap(band, "route_local", "router.topk")
    _wrap(norm, "rms_norm", "norm")
    _wrap(onecat_ds41, "v41_experts", "routed")
    _wrap(onecat_ds41, "shared_swiglu", "shared.act")
    _wrap(ds41_decode_moe.Workspace, "experts", "routed")
    _wrap(ds41_lattice_moe, "experts", "routed")
    _wrap(ds41_dense.Group, "__call__", "linear")
    _wrap(E.HostEngram, "lookup", "engram.gather")
    _wrap(kengram, "apply_engram_gate", "engram.gate")
    _wrap(mu_state.MuEngramHashState, "__call__", "hash")
    _wrap(mu_state.MuEngramHashState, "commit_all", "hash")
    _wrap(mu_state.MuC2State, "__call__", "c2")
    _wrap(mu_state.MuC2State, "commit_all", "c2")
    _wrap(T.Collectives, "_all_reduce", "AR")
    _wrap(T.Collectives, "_reduce_half", "comm")
    _wrap(T.Collectives, "scatter_sum", "comm")
    _wrap(T.Collectives, "gather", "AGcat")
    original = T.Collectives._all_reduce

    def logged(self, tensor):
        if ANNOTATE[0]:
            COMM.append({"stack": list(STACK), "kind": "all_reduce", "dtype": str(tensor.dtype),
                         "numel": tensor.numel(), "bytes": tensor.numel() * tensor.element_size()})
        return original(self, tensor)
    T.Collectives._all_reduce = logged


class Prof:
    def __init__(self, engine, out):
        self.e, self.out, self.p, self.case = engine, out, None, None

    def run(self, op, a, b, c, d, ids):
        import torch
        e = self.e
        if op == OP_PROF_START:
            self.case = CASES_BY_ID[a]
            ANNOTATE[0] = bool(b)
            COMM.clear()
            torch.cuda.synchronize()
            self.p = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            self.p.start()
            return None
        if op == OP_PROF_STOP:
            torch.cuda.synchronize()
            self.p.stop()
            ANNOTATE[0] = False
            self.p.export_chrome_trace(os.path.join(self.out, f"trace-{self.case}-r{e.rank}.json"))
            Path(self.out, f"comm-{self.case}-r{e.rank}.json").write_text(json.dumps(COMM))
            COMM.clear()
            self.p = None
            return None
        if op == OP_EXPORT_FENCE:
            e._barrier()
            return None
        if op == OP_TWIN:                   # eager Shape.body of bucket a for entries/ids in the payload
            n = 3 * c
            entries = [tuple(ids[i:i + 3]) for i in range(0, n, 3)]
            shape = e.graphs.shapes[(a, e.graphs.index_class(a, entries))]
            shape.stage(entries, ids[n:n + c])
            local, next_ids = shape.local, shape.next_ids
            try:
                packet = shape.body()
                return packet if e.rank == 0 else None
            finally:
                shape.local, shape.next_ids = local, next_ids
        raise RuntimeError(f"unknown profile op {op}")


CASES_BY_ID = {}


def decode_name(ctx, streams):
    length = f"{ctx // 1024}k" if ctx % 1024 == 0 else str(ctx)
    return f"d{length}-c{streams}"


def parse_cases(cases):
    spec = [tuple(int(v) for v in item.split("x")) for item in cases.split(",") if item]
    for ctx, streams in spec:
        if not 1 <= ctx <= 65536 - 64 or not 1 <= streams <= 32:
            raise ValueError(f"invalid profile decode case {ctx}x{streams}")
        if ctx == 1 and streams > 1:
            raise ValueError("a one-token BOS prompt cannot provide distinct histories for multiple rows")
    if len(set(spec)) != len(spec):
        raise ValueError("duplicate profile decode case")
    return spec


def case_names(spec):
    names = ["pf8k", "pf16k"]
    for ctx, streams in spec:
        name = decode_name(ctx, streams)
        names += [name, name + "-eager"]
    return names


def rank_main(rank, model, out, master, port, spec):
    import torch
    from tensorfold.families.deepseek_v4.cuda import engine as EN
    install_wrappers()
    for i, name in enumerate(case_names(spec)):
        CASES_BY_ID[i] = name
    holder = {}
    original_run = EN.DS41Engine._run

    def run(self, op, a, b, c, d, ids):
        if op >= 900:
            return holder["prof"].run(op, a, b, c, d, ids)
        return original_run(self, op, a, b, c, d, ids)
    EN.DS41Engine._run = run
    t_start = time.perf_counter()
    e = EN.DS41Engine(model, rank=rank, tp=8, master=master, master_port=port, context=65536, parallel=32,
                      serve=False, prefix_host_bytes=HOST_PREFIX_BYTES)
    holder["prof"] = Prof(e, out)
    e.comm.all_gather = _comm_logger("all_gather", e.comm.all_gather)   # Collectives.world is this object
    if rank:
        e.follow()
        e.close()
        return
    assert e.graphs is not None and len(e.graphs.keys) == 48 and e.layer_count == e.geometry.layers
    assert e.streams == 32 and e.context == 65536
    assert e.host_slab is not None and e.host_per_rank * e.world == HOST_PREFIX_BYTES
    phases = {"engine_init_s": time.perf_counter() - t_start, "load_seconds": e.load_seconds,
              "graph_capture_s": e.graphs.seconds, "graph_bytes": e.graphs.bytes, "graph_count": len(e.graphs.keys),
              "context": e.context, "lanes": e.streams, "prefix_host_bytes": e.host_per_rank * e.world,
              "kv_tokens": e.target.pool.pages * 64}
    print(f"[prof] engine up in {phases['engine_init_s']:.1f} s", flush=True)
    try:
        drive(e, out, spec, phases)
    finally:
        Path(out, "summary.json").write_text(json.dumps(phases, indent=1))
        e.close()


def drive(e, out, spec, phases):
    import torch
    from tensorfold.families.deepseek_v4.cuda.engine import F_COMPACT
    from tensorfold.families.deepseek_v4.cuda.round_sampling import greedy_tokens
    from tensorfold.families.gemma4.sm70.ops import OP_ATTACH
    ids_all = json.loads(Path(out, "prompt-ids.json").read_text())
    names = {v: k for k, v in CASES_BY_ID.items()}
    prompt = [e.geometry.bos, *ids_all[:16383]]

    def timed(label, fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        phases[label] = time.perf_counter() - t0
        print(f"[prof] {label}: {phases[label]:.3f} s", flush=True)
        return result

    def profiled(name, annotate, fn):
        e.announce(OP_PROF_START, names[name], int(annotate))
        t0 = time.perf_counter()
        try:
            return fn()
        finally:
            torch.cuda.synchronize()
            phases[f"{name}_profiled_s"] = time.perf_counter() - t0
            t1 = time.perf_counter()
            e.announce(OP_PROF_STOP)
            # A peer can still be exporting its trace after rank zero has returned.
            e.announce(OP_EXPORT_FENCE)
            phases[f"{name}_export_s"] = time.perf_counter() - t1

    with torch.inference_mode():
        # 1. warm prefill (slot 1)
        e.announce(OP_ATTACH, 1, 8192 + 64)
        timed("warm_pf8k_s", lambda: e.step([(1, 0, 8192)], prompt[:8192], []))
        # 2. prefill profiles on slot 0
        e.announce(OP_ATTACH, 0, 16384 + 64)
        profiled("pf8k", True, lambda: e.step([(0, 0, 8192)], prompt[:8192], []))
        profiled("pf16k", True, lambda: e.step([(0, 8192, 8192)], prompt[8192:16384], [8191]))

        def histories(ctx, streams):
            tokens, tape_hashes = [], []
            for slot in range(streams):
                e.announce(OP_ATTACH, slot, ctx + 64)
                prompt_start = slot * ctx
                tape = [e.geometry.bos, *ids_all[prompt_start:prompt_start + ctx - 1]]
                assert len(tape) == ctx
                tape_hashes.append(sha256(json.dumps(tape, separators=(",", ":")).encode()).hexdigest())
                for start in range(0, ctx, 8192):
                    stop = min(start + 8192, ctx)
                    rows = [stop - start - 1] if stop == ctx else []
                    logits = e.step([(slot, start, stop - start)], tape[start:stop], rows)
                tokens.append(int(logits[-1].argmax()))
            assert len(set(tape_hashes)) == streams
            return tokens, tape_hashes

        # 3–4. Build each case's actual history, then record its decode rounds.
        rounds = {}
        for ctx, streams in spec:
            name = decode_name(ctx, streams)
            pos = [ctx] * streams
            tokens, tape_hashes = timed(f"{name}_history_s", lambda: histories(ctx, streams))
            landed = torch.cuda.Event()

            def choose(packet):
                for g, (token, error) in enumerate(greedy_tokens(packet, streams)):
                    if error is not None:
                        raise error
                    tokens[g] = token
                    pos[g] += 1

            def one_round():                # the Decoder's greedy round (K9): compact packet, one host wait
                entries = [(s, pos[s], 1) for s in range(streams)]
                compact, _ = e.step(entries, tokens, list(range(streams)), F_COMPACT)
                landed.record()
                landed.synchronize()
                choose(compact)

            for _ in range(3):
                one_round()
            walls = []
            for _ in range(10):
                t0 = time.perf_counter()
                one_round()
                walls.append(time.perf_counter() - t0)

            def prof_rounds():
                w, contexts = [], []
                for _ in range(5):
                    t0 = time.perf_counter()
                    one_round()
                    w.append(time.perf_counter() - t0)
                    contexts.append(e.graphs.last[0].index_context)
                return w, contexts
            pwalls, profiled_contexts = profiled(name, False, prof_rounds)
            bucket = e.graphs.bucket(streams)
            shape, active = e.graphs.last
            assert (shape.count, active) == (bucket, streams)
            twin_context = e.graphs.index_class(bucket, [(slot, pos[slot], 1) for slot in range(streams)])

            def twin():
                entries = [(s, pos[s], 1) for s in range(streams)]
                payload = [v for x in entries for v in x] + list(tokens)
                return e.announce(OP_TWIN, bucket, 0, streams, 0, payload)

            choose(profiled(name + "-eager", True, twin).cpu())
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            packet = twin()
            torch.cuda.synchronize()
            twin_s = time.perf_counter() - t0
            choose(packet.cpu())
            typical = median(walls)
            rounds[name] = {"ctx": ctx, "streams": streams, "bucket": bucket, "round_wall_s": walls,
                            "profiled_index_contexts": profiled_contexts, "twin_index_context": twin_context,
                            "tape_sha256s": tape_hashes,
                            "profiled_round_wall_s": pwalls, "eager_twin_s": twin_s,
                            "median_round_ms": typical * 1e3, "decode_tok_s": streams / typical}
            print(f"[prof] {name}: median round {rounds[name]['median_round_ms']:.2f} ms "
                  f"({rounds[name]['decode_tok_s']:.1f} tok/s), eager twin {rounds[name]['eager_twin_s']*1e3:.1f} ms",
                  flush=True)
            phases["rounds"] = rounds


def tokenize(model, corpus, count):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
    with open(corpus, encoding="utf-8") as stream:
        text = stream.read()
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) < count:
        raise ValueError("corpus slice too short")
    return ids[:count]


def worker():
    import torch
    from tensorfold.cuda.cohort import notify_failure

    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("cases", type=parse_cases)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--master", required=True)
    parser.add_argument("--master-port", type=int, required=True)
    args = parser.parse_args(sys.argv[2:])
    try:
        assert args.tp == 8 and torch.cuda.get_device_capability() == (7, 0)
        rank_main(args.rank, args.model, args.out, args.master, args.master_port, args.cases)
    except BaseException:
        notify_failure()
        raise
    return 0


def main():
    if sys.argv[1:2] == ["worker"]:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    parser.add_argument("--cases", default="16384x32,16384x8,16384x1,4096x32,4096x8,4096x1")
    parser.add_argument("--corpus", default="/home/kklouzal/build-cache/matrix-ds41/corpus-0913d721-ds41.txt")
    parser.add_argument("--master-port", type=int, default=29700)
    args = parser.parse_args()
    spec = parse_cases(args.cases)
    args.out.mkdir(parents=True, exist_ok=True)
    count = max([16384, *(ctx * streams for ctx, streams in spec)])
    (args.out / "prompt-ids.json").write_text(json.dumps(tokenize(args.model, args.corpus, count)))
    from launch_cuda_tp import main as launch

    return launch(["--gpus", "0,1,2,3,4,5,6,7", "--master-port", str(args.master_port), "--",
                   args.model, str(args.out), args.cases], _command_prefix=[sys.executable, __file__, "worker"])


if __name__ == "__main__":
    raise SystemExit(main())
