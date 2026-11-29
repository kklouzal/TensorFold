"""Private physical TP8 benchmark for the DeepSeek K4 producer selection.

The timed inputs are finished FP16 score shards. Score generation is shared
setup. Time one complete bulk-or-shortlist selection in eager or graph mode.
Run each arm in a fresh eight-process cohort and compare exact raw outputs.
"""

import argparse
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
from time import CLOCK_BOOTTIME, clock_gettime_ns, perf_counter_ns

from .benchmark_output import write_json
from .matrix_benchmark import json_safe, session_ratio

WORLD = 8
WIDTH = 1 << 20
TOKENS, BLOCKS = 512, 2048
WARMUP, CALLS, SAMPLES = 6, 8, 13
SCHEMA = "tensorfold.ds41.publisher-component.v1"
ORDER = ("a1", "b1", "b2", "a2")
METRICS = ("gpu_us", "wall_us")
_BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


@dataclass(frozen=True, slots=True)
class Case:
    lengths: tuple[int, ...]
    real_scores: bool


CASES = {
    "k4-8k-b1": Case((8192,), True),
    "k4-long-b1": Case((1040630,), True),
    "raw-8k-b8": Case(tuple(8192 - i for i in range(8)), False),
    "raw-long-b8": Case(tuple(1040630 - 3 * i for i in range(8)), False),
}


def plan(case, mode):
    problem = CASES[case]
    return {"case": case, "mode": mode, "width": WIDTH, "visible": list(problem.lengths),
            "real_scores": problem.real_scores, "world": WORLD, "warmup_calls": WARMUP,
            "calls_per_sample": CALLS, "samples": SAMPLES, "token_quota": TOKENS, "block_quota": BLOCKS}


def _digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _process_start():
    # Linux /proc stat field 22. Process names are allowed to contain spaces.
    return int(Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()[19])


def _process_finish():
    return clock_gettime_ns(CLOCK_BOOTTIME) * os.sysconf("SC_CLK_TCK") // 1_000_000_000


def _cpu_governor():
    path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        return None


def _score_inputs(case, rank, device):
    import torch

    from tensorfold.families.deepseek_v4.cuda.kernels import index_shard as ish
    from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import triton

    rows, part = len(case.lengths), WIDTH // WORLD
    if not case.real_scores:
        rng = torch.Generator(device=device).manual_seed(123971 + rank)
        shard = torch.randn((rows, part), dtype=torch.float16, device=device, generator=rng)
        # Finite payload with ties and both zero signs, without exceptional
        # values distorting the normal-workload timing distribution.
        shard[:, ::7] = -0.0
        shard[:, 1::7] = 0.0
        positions = torch.tensor(case.lengths, dtype=torch.int64, device=device) - 1
        return shard, positions, torch.ones(rows, dtype=torch.bool, device=device)

    # The same model-free packed K4 source and retile used by the native
    # shortlist oracle. Score preparation is outside both timed arms.
    fixtures = Path(__file__).resolve().parents[1] / "tests" / "cuda" / "deepseek_v41"
    sys.path.insert(0, str(fixtures))
    from test_ds41_index_shard import build

    layout, cache, table, q, w, positions, valid, requests = build(case.lengths, WIDTH, 41, 1, rotorquant=True)
    # Define invisible suffix bytes for the bulk transport. Neither selector
    # may observe them as score data.
    shard = torch.zeros((rows, part), dtype=torch.float16, device=device)
    ish._shard_scores[(rows, triton.cdiv(part // ish.SCORE_TILE, ish.TILES_PER_CTA))](
        q, w, cache, table, positions, valid, requests, shard, part, table.stride(0), rank,
        PAGE=layout.page_bytes, BLOCK_SIZE=layout.block_size, RATIO=1, OFFSET=layout.regions[0][3],
        H=ish.HEADS, BN_=ish.BN, BLOCKS=ish.TILES_PER_CTA, WORLD_=ish.WORLD, SCORE_TILE_=ish.SCORE_TILE,
        num_warps=8,
    )
    torch.cuda.synchronize(device)  # Retire cache/queries while the scoring borrowers are still owned.
    return shard, positions, valid


def _memory(device):
    import torch

    free, total = torch.cuda.mem_get_info(device)
    return {"allocated": torch.cuda.memory_allocated(device), "reserved": torch.cuda.memory_reserved(device),
            "peak_allocated": torch.cuda.max_memory_allocated(device),
            "peak_reserved": torch.cuda.max_memory_reserved(device), "device_free": free, "device_total": total}


def _bytes(tensor, dtype):
    return tensor.cpu().contiguous().numpy().astype(dtype, copy=False).tobytes()


def _hardware(device):
    import torch

    uuid = "GPU-" + str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
    query = "uuid,name,compute_cap,driver_version,power.limit,clocks.max.sm"
    result = subprocess.check_output(("nvidia-smi", f"--id={uuid}", f"--query-gpu={query}",
                                      "--format=csv,noheader"), text=True, timeout=5).strip()
    if not result.startswith(uuid + ",") or "\n" in result:
        raise ValueError("benchmark GPU UUID did not agree with the driver query")
    return result


def _measure(args, comm):
    import torch

    from tensorfold.families.deepseek_v4.cuda.kernels import index_shard as ish, index_shortlist as trial

    device = comm.device
    case = CASES[args.case]
    rows = len(case.lengths)
    shard, positions, valid = _score_inputs(case, comm.rank, device)
    inputs = sha256(_bytes(shard, "<f2") + _bytes(positions, "<i8") + _bytes(valid, "u1")).hexdigest()
    torch.cuda.empty_cache()
    memory = {"inputs": _memory(device)}
    workspace = None

    if args.arm == "a":
        def select():
            bulk = torch.empty((WORLD, *shard.shape), dtype=shard.dtype, device=device)
            blocks = torch.empty((rows, BLOCKS), dtype=torch.int32, device=device)
            comm.all_gather(shard, bulk)
            tokens = ish.select_gathered(bulk, positions, valid, 1, hierarchy=(blocks, 8, True))
            return tokens, blocks
    else:
        workspace = trial.PublisherShortlist(rows, WIDTH, device)

        def select():
            return workspace.select(shard, positions, valid, comm)

    memory["constructed"] = _memory(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream), torch.inference_mode():
        comm.ready("publisher-initialized", every=2, timeout=120)
        warm = select()
        torch.cuda.synchronize(device)
        expected = tuple(_bytes(tensor, "<i4") for tensor in warm)
        del warm
        # Warm eager kernels and the existing bulk selector cache for both
        # modes. In graph mode the same warmed operator is then captured once.
        for _ in range(WARMUP):
            select()
        torch.cuda.synchronize(device)
        comm.check()
        memory["eager_warmed"] = _memory(device)

        if args.mode == "graph":
            torch.cuda.reset_peak_memory_stats(device)
            comm.ready("publisher-capture", every=2, timeout=120)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                graph_out = select()
            torch.cuda.synchronize(device)
            memory["capture"] = _memory(device)

            def operation():
                graph.replay()
                return graph_out

            for _ in range(WARMUP):
                operation()
            torch.cuda.synchronize(device)
        else:
            operation = select

        before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        memory["timing_start"] = _memory(device)
        torch.cuda.reset_peak_memory_stats(device)
        times = {key: [] for key in METRICS}
        for sample in range(SAMPLES):
            comm.ready(f"publisher-sample-{sample}", every=2, timeout=60)
            start = perf_counter_ns()
            before.record(stream)
            for _ in range(CALLS - 1):
                operation()
            returned = operation()
            after.record(stream)
            after.synchronize()
            times["wall_us"].append((perf_counter_ns() - start) / (1000 * CALLS))
            times["gpu_us"].append(before.elapsed_time(after) * 1000 / CALLS)
            comm.check()
            if tuple(_bytes(tensor, "<i4") for tensor in returned) != expected:
                raise ValueError("publisher changed its own exact raw IDs")
            del returned
        memory["timing_end"] = _memory(device)

    return {"input_sha256": inputs, "times": times, "memory": memory,
            "named_workspace_bytes": None if workspace is None else workspace.nbytes,
            "named_input_bytes": sum(value.nbytes for value in (shard, positions, valid)),
            "gather_bytes_per_rank": WIDTH * 2 * rows if workspace is None else workspace.receive.nbytes}, expected


def worker(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", choices=ORDER, required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--mode", choices=("eager", "graph"), required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--master", required=True)
    parser.add_argument("--master-port", type=int, required=True)
    args = parser.parse_args(argv)
    if (args.tp != WORLD or not 0 <= args.rank < WORLD or not args.out.is_dir() or args.out.is_symlink()
            or not re.fullmatch(r"[0-9a-f]{40}", args.source_sha)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image)):
        parser.error("a precreated ordinary output directory, pinned source/image and eight ordered ranks are required")
    if any((args.out / f"rank{args.rank}.{kind}").exists() for kind in ("json", "tokens.i32", "blocks.i32")):
        parser.error("fresh worker receipts are required")
    args.arm = args.label[0]

    import torch

    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda import small_gather
    from tensorfold.cuda.cohort import notify_failure
    from tensorfold.cuda.comm import open_comm
    from tensorfold.families.deepseek_v4.cuda.kernels import index_shard, index_shortlist, index_topk, mu_reindex
    from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET

    if INTERPRET or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise ValueError("publisher timing requires one native V100 per visible worker")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    os.environ[small_gather.ENV] = "0"
    comm, primary, failures = None, None, []
    try:
        comm = open_comm(args.rank, args.tp, args.master, args.master_port, backend="nccl", timeout_s=120)
        if comm.small_gather is not None:
            raise ValueError("publisher comparison requires NCCL rather than the mailbox gather")
        hardware = _hardware(comm.device)
        observed, outputs = _measure(args, comm)
        if _hardware(comm.device) != hardware:
            raise ValueError("device identity, clocks or power cap changed during this process")
    except BaseException as error:
        primary = error
        try:
            notify_failure()
        except BaseException as cleanup:
            failures.append(cleanup)
    if comm is not None:
        try:
            comm.close(abort=primary is not None)
        except BaseException as cleanup:
            failures.append(cleanup)
    raise_failures(primary, failures)

    output_sha = {}
    for kind, payload in zip(("tokens", "blocks"), outputs, strict=True):
        path = args.out / f"rank{args.rank}.{kind}.i32"
        with path.open("xb") as stream:
            stream.write(payload)
        output_sha[kind] = _digest(path)
    identity = {"source": args.source_sha, "image": args.image, "kernel": platform.release(),
                "boot_id": _BOOT_ID.read_text().strip(), "cpu_governor": _cpu_governor(),
                "torch": str(torch.__version__), "torch_git": torch.version.git_version, "cuda": torch.version.cuda,
                "source_bytes": {module.__name__: _digest(module.__file__) for module in
                                 (index_shard, index_shortlist, index_topk, mu_reindex)},
                "tool_sha256": _digest(__file__)}
    write_json(args.out / f"rank{args.rank}.json", {"schema": SCHEMA, "rank": args.rank, "pid": os.getpid(),
               "start_ticks": _process_start(), "finish_ticks": _process_finish(),
               "cpu_affinity": sorted(os.sched_getaffinity(0)),
               "label": args.label, "plan": plan(args.case, args.mode), "identity": identity,
               "device": hardware, "output_sha256": output_sha, **observed})


def _pctl(values, q):
    return sorted(values)[math.ceil(len(values) * q) - 1]


def compare(directory, case, mode):
    expected_plan = plan(case, mode)
    rows = len(CASES[case].lengths)
    sessions = {}
    identity = None
    devices, affinities, inputs, raw_outputs, starts = {}, {}, {}, {}, set()
    previous_end = 0
    for label in ORDER:
        directory_arm = Path(directory) / label
        ranks = [json.loads((directory_arm / f"rank{rank}.json").read_bytes()) for rank in range(WORLD)]
        if len({data["pid"] for data in ranks}) != WORLD:
            raise ValueError(f"{label}: all ranks must own separate processes")
        if len({data["device"].split(",", 1)[0] for data in ranks}) != WORLD:
            raise ValueError(f"{label}: all ranks must own separate devices")
        if any(type(data["start_ticks"]) is not int or type(data["finish_ticks"]) is not int
               or data["start_ticks"] <= previous_end or data["finish_ticks"] < data["start_ticks"] for data in ranks):
            raise ValueError(f"{label}: benchmark starts must follow a1,b1,b2,a2 without overlapping worker epochs")
        previous_end = max(data["finish_ticks"] for data in ranks)
        for rank, data in enumerate(ranks):
            if (data["schema"] != SCHEMA or data["rank"] != rank or data["label"] != label
                    or data["plan"] != expected_plan):
                raise ValueError(f"{label}/rank{rank}: mismatched measurement identity")
            if identity is None:
                identity = data["identity"]
            if (identity != data["identity"] or devices.setdefault(rank, data["device"]) != data["device"]
                    or affinities.setdefault(rank, data["cpu_affinity"]) != data["cpu_affinity"]):
                raise ValueError(f"{label}/rank{rank}: mismatched source, runtime or device identity")
            process = (data["pid"], data["start_ticks"])
            if process in starts:
                raise ValueError(f"{label}/rank{rank}: benchmark arms must have fresh worker starts")
            starts.add(process)
            digest = data["input_sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", digest) or inputs.setdefault(rank, digest) != digest:
                raise ValueError(f"{label}/rank{rank}: mismatched exact score input")
            for kind, count in (("tokens", TOKENS), ("blocks", BLOCKS)):
                path = directory_arm / f"rank{rank}.{kind}.i32"
                if path.is_symlink() or not path.is_file() or path.stat().st_size != rows * count * 4:
                    raise ValueError(f"{label}/rank{rank}: malformed raw {kind} bytes")
                value = path.read_bytes()
                if (sha256(value).hexdigest() != data["output_sha256"][kind]
                        or raw_outputs.setdefault(kind, value) != value):
                    raise ValueError(f"{label}/rank{rank}: changed exact {kind} IDs")
            for metric in METRICS:
                values = data["times"][metric]
                if len(values) != SAMPLES or any(type(value) not in (int, float) or not math.isfinite(value)
                                                 or value <= 0 for value in values):
                    raise ValueError(f"{label}/rank{rank}: invalid {metric} samples")
        worst = {metric: [max(data["times"][metric][i] for data in ranks) for i in range(SAMPLES)]
                 for metric in METRICS}
        phases = ("inputs", "constructed", "eager_warmed", "timing_start", "timing_end")
        if mode == "graph":
            phases = (*phases, "capture")
        memory = {phase: {field: (min if field == "device_free" else max)(
            data["memory"][phase][field] for data in ranks) for field in
                          ("allocated", "reserved", "peak_allocated", "peak_reserved", "device_free", "device_total")}
                  for phase in phases}
        increments = {"timing_peak_allocated_minus_start": [data["memory"]["timing_end"]["peak_allocated"]
                                                            - data["memory"]["timing_start"]["allocated"] for data in ranks],
                      "timing_peak_reserved_minus_start": [data["memory"]["timing_end"]["peak_reserved"]
                                                           - data["memory"]["timing_start"]["reserved"] for data in ranks]}
        if mode == "graph":
            increments["capture_peak_allocated_minus_eager_warmed"] = [data["memory"]["capture"]["peak_allocated"]
                                                                        - data["memory"]["eager_warmed"]["allocated"]
                                                                        for data in ranks]
        sessions[label] = {"worst_rank_per_sample": worst, "memory_envelope": memory,
                           "combined_workspace_and_transient_bytes": increments,
                           "named_workspace_bytes": [data["named_workspace_bytes"] for data in ranks],
                           "named_input_bytes": [data["named_input_bytes"] for data in ranks],
                           "gather_bytes_per_rank": [data["gather_bytes_per_rank"] for data in ranks],
                           "sample_tails": {metric: {"p50": _pctl(values, 0.50), "p95": _pctl(values, 0.95),
                                                     "max": max(values)} for metric, values in worst.items()}}
    ratios = {}
    for metric in METRICS:
        means = {label: statistics.fmean(math.log(value) for value in session["worst_rank_per_sample"][metric])
                 for label, session in sessions.items()}
        ratios[metric] = session_ratio([[means["a1"], means["a2"]], [means["b1"], means["b2"]]], len(METRICS))
        # The shared helper classifies throughput. Here a smaller time wins.
        for verdict in ("class", "screen"):
            ratios[metric][verdict] = {"gain": "regression", "regression": "gain", "uncertain": "uncertain"}[
                ratios[metric][verdict]]
        ratios[metric]["chronological_pair_ratios"] = [math.exp(means["b1"] - means["a1"]),
                                                       math.exp(means["b2"] - means["a2"])]
    return {"schema": SCHEMA + ".comparison", "plan": expected_plan, "order": ORDER, "identity": identity,
            "rank_devices": devices, "rank_cpu_affinities": affinities, "rank_input_sha256": inputs,
            "all_ranks_and_arms_exact": True,
            "scope": "complete index selection operator only", "sessions": sessions, "ratios_b_over_a": ratios}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["worker"]:
        return worker(argv[1:])
    if argv[:1] == ["launch"]:
        from .launch_cuda_tp import main as launch

        return launch(argv[1:], _command_prefix=[sys.executable, "-m", "tools.ds41_index_shortlist_benchmark", "worker"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("describe", "compare"))
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--mode", choices=("eager", "graph"), required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "describe":
        print(json.dumps({"plan": plan(args.case, args.mode), "order": ORDER}, indent=2))
    else:
        if args.input is None or args.out is None:
            parser.error("compare needs --input and --out")
        write_json(args.out, json_safe(compare(args.input, args.case, args.mode)))


if __name__ == "__main__":
    raise SystemExit(main())
