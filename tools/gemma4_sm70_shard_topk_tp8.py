"""Private same-input TP8 Gemma K64 post-logit benchmark.

An exclusive dispatcher capsule must bind the exact source, model-free SM70
runtime and original single-device native receipt. No serving code is selected.
"""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import statistics
from subprocess import check_output, run
from time import perf_counter_ns
from unittest.mock import patch


PIN = "8cf29aa4765aa5d6392794adca0bf3b9c4538cb1"
COMPONENT = "baa366129c8f699929c3ecb0e759d4f3ea7bbd88721d2ba2c57440308c6d47f4"
ORACLE = "ebe1c305028c3d02a9739cfe529a97303a953f9f39ab32d980e2cd8683a1690a"
VERDICT = "847cefcbfdbe764b84c0141710cfcc102ff6963d42363b0e058e0b8cf110d575"
INPUTS = "6273d248367ae62c7b11375e3c3b3e9222f819fb48c7ee990fbadb101c3c8190"
ROOT = Path(__file__).resolve().parents[1]
WORLD, WIDTH, WORDS, MAILBOX = 8, 32768, 129, 262144
BLOCKS, PANELS, WARMUP = 12, 3, 2
ORDER = ("full", "shortlist", "shortlist", "full")


@dataclass(frozen=True, slots=True)
class Cell:
    concurrency: int
    width: int

    @property
    def rows(self):
        return self.concurrency * self.width

    @property
    def captured(self):
        return self.width == 1

    @property
    def name(self):
        return f"c{self.concurrency}-{'serial1' if self.captured else 'verify3'}"


def cells():
    return tuple(Cell(c, w) for c in (1, 2, 4, 8, 16) for w in (1, 3))


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def authorize(proof):
    base = proof / "native-component"
    oracle = base / "oracle"
    paths = ((base / "results.sha256", COMPONENT), (oracle / "results.sha256", ORACLE),
             (base / "verdict.json", VERDICT), (oracle / "inputs.sha256", INPUTS))
    if any(not path.is_file() or path.is_symlink() or digest(path) != want for path, want in paths):
        raise ValueError("requires the exact successful native shortlist receipt")
    for directory in (base, oracle):
        run(("sha256sum", "--quiet", "--strict", "-c", "results.sha256"), cwd=directory, check=True)
    if any(path.read_bytes() != b"0\n"
           for path in (proof / "rc", base / "result.rc", oracle / "native.rc", oracle / "container-exit.txt")):
        raise ValueError("single-V100 native predecessor has not completed successfully")
    verdict = json.loads((base / "verdict.json").read_bytes())
    expected = {("test_canonical_eight_rank_union_and_absolute_sampling", c, w)
                for c in (1, 4, 8, 16) for w in (1, 3)}
    expected.add(("test_full_row_invalid_flags_and_entire_vocabulary_mask", 0, 0))
    cases = verdict["passed_cases"]
    if (verdict["source"] != PIN or verdict["actual_tp8_transport_observed"] is not False
            or verdict["release_authorized"] is not False or len(cases) != 9
            or {tuple(row["case"]) for row in cases} != expected):
        raise ValueError("single-device source, scope or native roster disagrees")
    for name, want in verdict["native"]["files"].items():
        if digest(ROOT / name) != want:
            raise ValueError(f"benchmark no longer imports the original oracle source {name}")
    return verdict["native"]


def bytes_of(value):
    return memoryview(value.detach().cpu().contiguous().numpy()).cast("B")


def position_policies(cell, panel):
    from tensorfold.engine.exact_sampling import Sampling

    return tuple((tuple(4096 + 1321 * member + 19 * panel + r for r in range(cell.width)),
                  Sampling(806 + 997 * member + panel, 0.8 + 0.1 * (member % 3), 64, 0.92, 0.02))
                 for member in range(cell.concurrency))


def memory():
    import torch

    return {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved()}


def peak(before):
    import torch

    return {"before": before, "peak": {"allocated": torch.cuda.max_memory_allocated(),
                                      "reserved": torch.cuda.max_memory_reserved()}, "after": memory()}


def stages(rank, comm, cell, scores, shared, role, mark):
    import torch

    from tools.gemma4_sm70_shard_topk import rank_packet

    if role == "shortlist":
        mark("packet_begin")
        packet = rank_packet(scores, rank)
        mark("packet_end")
        recv = torch.empty((WORLD, cell.rows, WORDS), dtype=torch.int64, device=comm.device)
        mark("collective_begin")
        comm.all_gather(packet, recv)
        mark("collective_end")
        return recv
    # Match the original graph-owned receive or the eager engine's shared <=16 row receive.
    if not cell.captured and cell.rows <= 16:
        recv = shared.view(-1)[:WORLD * cell.rows * WIDTH].view(WORLD, cell.rows, WIDTH)
    else:
        recv = torch.empty((WORLD, cell.rows, WIDTH), dtype=torch.float32, device=comm.device)
    mark("collective_begin")
    comm.all_gather(scores, recv)
    mark("collective_end")
    out = recv.permute(1, 0, 2).reshape(cell.rows, WORLD * WIDTH)
    if not cell.captured and out.data_ptr() == recv.data_ptr():
        out = out.clone()
    mark("reassembly_end")
    return out


def no_mark(_):
    pass


def select(role, value, policies, width, mark_request=no_mark):
    from tensorfold.cuda.sampling import sample_rows
    from tools.gemma4_sm70_shard_topk import sample_packets

    if role == "shortlist":
        packets = value.cpu().numpy()
        return [sample_packets(packets[:, index * width:(index + 1) * width], pos, policy)
                for index, (pos, policy) in enumerate(policies)]
    selected = []
    for index, (pos, policy) in enumerate(policies):
        mark_request(index)
        selected.append(sample_rows(value[index * width:(index + 1) * width], pos, policy))
    return selected


def make_graph(body, barrier):
    import torch

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    barrier.wait()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        value = body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    return graph, value


def diagnose(run_body, role, policies, width, rank):
    import torch
    from tensorfold.cuda import sampling
    from tools import gemma4_sm70_shard_topk as shortlist

    events, copies, choices = {}, [], []
    request = None

    def mark(name):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events[name] = event

    value = run_body(mark)
    torch.cuda.current_stream().synchronize()
    begin = perf_counter_ns()
    if rank == 0:
        cpu, choose, packet_choose = torch.Tensor.cpu, sampling.repaired_choose, shortlist.sample_packets

        def start_request(index):
            nonlocal request
            request = index
            mark(f"sample_{request}_begin")

        def readback(tensor, *args, **kwargs):
            if not tensor.is_cuda:
                return cpu(tensor, *args, **kwargs)
            if request is not None and f"sample_{request}_first_copy" not in events:
                mark(f"sample_{request}_first_copy")
            start = perf_counter_ns()
            result = cpu(tensor, *args, **kwargs)
            copies.append({"ns": perf_counter_ns() - start, "bytes": tensor.numel() * tensor.element_size()})
            return result

        def choice(*args, **kwargs):
            prior = len(copies)
            start = perf_counter_ns()
            result = choose(*args, **kwargs)
            elapsed = perf_counter_ns() - start
            choices.append({"ns": elapsed, "nested_readback_ns": sum(row["ns"] for row in copies[prior:])})
            return result

        def choose_packet(*args, **kwargs):
            start = perf_counter_ns()
            result = packet_choose(*args, **kwargs)
            choices.append({"ns": perf_counter_ns() - start, "nested_readback_ns": 0})
            return result

        with (patch.object(torch.Tensor, "cpu", readback), patch.object(sampling, "repaired_choose", choice),
              patch.object(shortlist, "sample_packets", choose_packet)):
            selected = select(role, value, policies, width, start_request)
        if not copies or len(choices) != len(policies):
            raise ValueError("the staged sampler did not traverse the documented readback/choice seam")
    else:
        selected = None
    sampler_wall = perf_counter_ns() - begin if rank == 0 else None
    pairs = {"collective_ms": ("collective_begin", "collective_end")}
    if role == "full":
        pairs["reassembly_ms"] = ("collective_end", "reassembly_end")
    else:
        pairs["packet_ms"] = ("packet_begin", "packet_end")
    if rank == 0 and role == "full":
        for index in range(len(policies)):
            pairs[f"stock_sampler_gpu_prefix_{index}_ms"] = (f"sample_{index}_begin", f"sample_{index}_first_copy")
    return selected, {"device": {name: events[a].elapsed_time(events[b]) for name, (a, b) in pairs.items()},
                      "readbacks": copies, "choice_with_nested_readback": choices,
                      "sampler_wall_ns": sampler_wall}


def controls(rank, comm, barrier):
    import numpy as np
    import torch
    from tensorfold.cuda.sampling import sample_rows
    from tensorfold.engine.exact_sampling import Sampling
    from tools.gemma4_sm70_shard_topk import packet_fields, rank_packet, sample_packets

    scores = torch.full((5, WIDTH), -torch.inf, device=comm.device)
    scores[0].fill_(-1)
    scores[0, :12:2], scores[0, 1:12:2] = -0.0, 0.0
    if rank == 0:
        scores[0, 12] = 24
    if rank == 7:
        scores[0, 12], scores[4, 19] = 2.0 ** -149, -1
    if rank == 3:
        scores[2, :64] = 0.5
        scores[2].view(torch.int32)[-1] = -(1 << 22) + 1
    if rank == 6:
        scores[3, 7] = torch.inf
    full = torch.empty((WORLD, 5, WIDTH), device=comm.device)
    packets = torch.empty((WORLD, 5, WORDS), device=comm.device, dtype=torch.int64)
    comm.all_gather(scores, full)
    comm.all_gather(rank_packet(scores, rank), packets)
    torch.cuda.synchronize()
    result = None
    if rank == 0:
        complete = full.permute(1, 0, 2).reshape(5, -1)
        raw = packets.cpu().numpy()
        values, ids, bad = packet_fields(raw)
        legacy = complete[0].cpu().numpy()
        expected = np.lexsort((np.arange(WORLD * WIDTH), -legacy))[:64]
        kept = np.lexsort((ids[0], -values[0]))[:64]
        if (bad.tolist() != [False, False, True, True, False] or not np.array_equal(ids[0, kept], expected)
                or not np.array_equal(values[0, kept].view(np.int32), legacy[expected].view(np.int32))):
            raise ValueError("distributed cutoff tie, score bits or invalid indicators differ")
        policy = Sampling(731, .9, 64, .88, .01)
        chosen = {}
        for row, label in enumerate(("tie", "masked", "negative_nan", "positive_inf", "single_finite")):
            for arm in ("full", "shortlist"):
                try:
                    observed = (sample_rows(complete[row:row + 1], [2**64 - 1], policy) if arm == "full"
                                else sample_packets(raw[:, row:row + 1], [2**64 - 1], policy))
                except ValueError as error:
                    expected_error = "finite scores or -inf masks" if row == 1 else "NaN or positive infinity"
                    if row not in (1, 2, 3) or expected_error not in str(error):
                        raise
                    observed = expected_error
                else:
                    if row in (1, 2, 3):
                        raise ValueError("an invalid distributed row yielded a token")
                if arm == "full":
                    chosen[label] = observed
                elif observed != chosen[label]:
                    raise ValueError("distributed shortlist control differs from stock")
        if chosen["single_finite"] != [7 * WIDTH + 19]:
            raise ValueError("failed sparse valid-row control")
        result = chosen
    barrier.wait()
    return result


def panel_values(rank, cell, panel, device):
    import torch

    seed = 806 + 65537 * rank + 997 * cell.rows + 19 * panel
    generator = torch.Generator(device=device).manual_seed(seed)
    value = torch.randn((cell.rows, WIDTH), device=device, dtype=torch.float32, generator=generator)
    # Vary each synthetic row's spread, then use Gemma's softcap. No captured model logits are implied.
    spread = 2.5 + 0.5 * (torch.arange(cell.rows, device=device) % 4)
    value.mul_(spread[:, None]).div_(30).tanh_().mul_(30)
    return value, seed


def measure(rank, comm, barrier, cell):
    import torch

    scores = torch.empty((cell.rows, WIDTH), dtype=torch.float32, device=comm.device)
    shared = None if cell.captured else torch.empty((WORLD, 16, WIDTH), dtype=torch.float32, device=comm.device)
    panels = [panel_values(rank, cell, panel, comm.device) for panel in range(PANELS)]
    fingerprints = [{"seed": seed, "sha256": sha256(bytes_of(x)).hexdigest()} for x, seed in panels]
    policies = [position_policies(cell, panel) for panel in range(PANELS)]
    graphs, graph_memory = {}, {}
    start, ready = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def eager(role, mark=no_mark):
        return stages(rank, comm, cell, scores, shared, role, mark)

    def setup(panel):
        scores.copy_(panels[panel][0])
        torch.cuda.synchronize()
        barrier.wait()

    def call(role):
        if role in graphs:
            graph, value = graphs[role]
            graph.replay()
            return value
        return eager(role)

    def read(role, value, panel):
        return select(role, value, policies[panel], cell.width) if rank == 0 else None

    setup(0)
    if cell.captured:
        for role in ("full", "shortlist"):
            before = memory()
            torch.cuda.reset_peak_memory_stats()
            graphs[role] = make_graph(lambda: eager(role), barrier)
            graph_memory[role] = peak(before)
    expected = []
    for panel in range(PANELS):
        setup(panel)
        # The independent authoritative choice is the ordinary eager implementation of the same body.
        value = eager("full")
        torch.cuda.synchronize()
        expected.append(read("full", value, panel))
        del value
        for _ in range(WARMUP):
            for role in ("full", "shortlist"):
                barrier.wait()
                value = call(role)
                torch.cuda.synchronize()
                if read(role, value, panel) != expected[panel]:
                    raise ValueError(f"{cell.name} warm shortlist or captured choice disagrees")
                del value
    start.record()
    ready.record()
    ready.synchronize()
    samples = []
    for block in range(BLOCKS):
        panel = block % PANELS
        setup(panel)
        for occurrence, role in enumerate(ORDER):
            before = memory()
            torch.cuda.reset_peak_memory_stats()
            barrier.wait()
            host_start = perf_counter_ns()
            start.record()
            value = call(role)
            ready.record()
            submitted = perf_counter_ns()
            ready.synchronize()
            arrived = perf_counter_ns()
            choice = read(role, value, panel)
            finished = perf_counter_ns()
            if choice != expected[panel]:
                raise ValueError(f"{cell.name} timed choice differs from the independent same-panel stock result")
            del value
            samples.append({"block": block, "visit": occurrence, "panel": panel, "role": role,
                            "gpu_post_logit_ms": start.elapsed_time(ready),
                            "submit_ns": submitted - host_start, "gpu_ready_ns": arrived - host_start,
                            "rank0_sampler_ns": finished - arrived if rank == 0 else None,
                            "rank0_complete_ns": finished - host_start if rank == 0 else None,
                            "torch_bytes": peak(before)})
    diagnostics = []
    for panel in range(PANELS):
        setup(panel)
        for role in ("full", "shortlist"):
            barrier.wait()
            choice, values = diagnose(lambda mark: eager(role, mark), role, policies[panel], cell.width, rank)
            if choice != expected[panel]:
                raise ValueError(f"{cell.name} diagnostic choice disagrees")
            diagnostics.append({"panel": panel, "role": role, **values})
    torch.cuda.synchronize()
    roles = {}
    for role, nbytes in (("full", cell.rows * WIDTH * 4), ("shortlist", cell.rows * WORDS * 8)):
        # The exact open_comm dispatcher branches on this admitted mailbox and byte extent.
        roles[role] = {"bytes_per_rank": nbytes,
                       "transport": "small-gather" if comm.small_gather is not None
                       and nbytes <= comm.small_gather_bytes else "nccl"}
    return {"cell": cell.name, "concurrency": cell.concurrency, "rows_per_request": cell.width, "roles": roles,
            "submission": "captured" if cell.captured else "eager-after-logit",
            "diagnostic_submission": "eager-with-events-and-readback-observers",
            "inputs": fingerprints, "rank0_tokens": expected if rank == 0 else None,
            "policies": [[{"positions": pos, **asdict(policy)} for pos, policy in request] for request in policies]
            if rank == 0 else None, "samples": samples,
            "diagnostics": diagnostics, "capture_allocations_coexisting": graph_memory}


def write(path, value):
    with path.open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def worker(rank, directory, port, barrier):
    import torch
    from tensorfold.cuda.comm import open_comm
    from tensorfold.cleanup import raise_failures

    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    comm = primary = None
    failures = []
    try:
        with torch.inference_mode():
            comm = open_comm(rank, WORLD, "127.0.0.1", port, backend="nccl", timeout_s=120,
                             row_reduce=True, fp32_rows=True)
            control = controls(rank, comm, barrier)
            results = [measure(rank, comm, barrier, cell) for cell in cells()]
            torch.cuda.synchronize()
            barrier.wait()
    except BaseException as error:
        primary = error
    if comm is not None:
        try:
            comm.close(abort=primary is not None)
        except BaseException as error:
            failures.append(error)
    raise_failures(primary, failures)
    write(directory / f"rank-{rank}.json", {"rank": rank, "controls": control, "cells": results})


def report(directory):
    ranks = [json.loads((directory / f"rank-{rank}.json").read_bytes()) for rank in range(WORLD)]
    roster = [cell.name for cell in cells()]
    if any(record["rank"] != rank or [row["cell"] for row in record["cells"]] != roster
           for rank, record in enumerate(ranks)) or ranks[0]["controls"] is None:
        raise ValueError("rank roster or distributed correctness controls are incomplete")
    expected_order = [(block, visit, block % PANELS, role)
                      for block in range(BLOCKS) for visit, role in enumerate(ORDER)]
    output = {}
    for index, name in enumerate(roster):
        family = [rank["cells"][index] for rank in ranks]
        if any([(m["block"], m["visit"], m["panel"], m["role"]) for m in record["samples"]] != expected_order
               for record in family):
            raise ValueError("raw samples differ from the frozen ABBA design")
        if any(record["roles"] != family[0]["roles"] for record in family[1:]):
            raise ValueError("ranks report different collective selections")
        arms = {}
        for role in ("full", "shortlist"):
            visits = [n for n, row in enumerate(family[0]["samples"]) if row["role"] == role]
            wall = sorted(family[0]["samples"][n]["rank0_complete_ns"] for n in visits)
            gpu = sorted(max(peer["samples"][n]["gpu_post_logit_ms"] for peer in family) for n in visits)
            p95 = (95 * len(visits) + 99) // 100 - 1
            arms[role] = {"rank0_complete_ns_p50": statistics.median(wall), "rank0_complete_ns_p95": wall[p95],
                          "worst_rank_device_ms_p50": statistics.median(gpu), "worst_rank_device_ms_p95": gpu[p95]}
        blocks = []
        for block in range(BLOCKS):
            values = family[0]["samples"][block * 4:(block + 1) * 4]
            full = statistics.mean(row["rank0_complete_ns"] for row in values if row["role"] == "full")
            shortlist = statistics.mean(row["rank0_complete_ns"] for row in values if row["role"] == "shortlist")
            blocks.append({"block": block, "panel": block % PANELS, "full_ns": full, "shortlist_ns": shortlist,
                           "shortlist_over_full": shortlist / full})
        output[name] = {"submission": family[0]["submission"], "transport": family[0]["roles"], "arms": arms,
                        "paired_blocks": blocks, "median_shortlist_over_full": statistics.median(
                            row["shortlist_over_full"] for row in blocks)}
    return {"source": PIN, "native_predecessor": COMPONENT, "cells": output,
            "scope": "eight-rank K64 post-logit component timing, no serving or VRAM qualification",
            "packet_int32": {"bytes_per_row_and_rank": 516, "current_int64_bytes": 1032,
                             "status": "counterfactual deferred until this int64 timing"}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--proof", required=True, type=Path, help="read-only original single-V100 physical run directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--verify", action="store_true", help="read-only host preflight, no CUDA")
    args = parser.parse_args()
    native = authorize(args.proof)
    if args.verify:
        print(f"Verified single-V100 native {PIN}, receipt {COMPONENT}, ten TP8 timing cells")
        return
    if args.output is None or args.port is None or not 1024 <= args.port <= 65535:
        raise ValueError("native run requires a fresh output directory and reserved loopback port")

    import torch
    from tensorfold.cuda import sampling
    from tensorfold.engine import exact_sampling
    from tools import gemma4_sm70_shard_topk as shortlist

    if ((str(torch.__version__), torch.version.git_version, torch.version.cuda) !=
            (native["torch"], native["torch_git"], native["cuda"])):
        raise ValueError("benchmark runtime disagrees with the native prerequisite")
    for module, name in ((sampling, "src/tensorfold/cuda/sampling.py"),
                         (exact_sampling, "src/tensorfold/engine/exact_sampling.py"),
                         (shortlist, "tools/gemma4_sm70_shard_topk.py")):
        if Path(module.__file__).resolve(strict=True) != ROOT / name:
            raise ValueError(f"wrong imported sampler source {name}")
    library = Path(torch.__file__).resolve(strict=True).parent / "lib/libtorch_cuda.so"
    if digest(library) != native["cuda_elf_sha256"]:
        raise ValueError("runtime file is not the single-device prerequisite's Torch CUDA ELF")
    if torch.cuda.device_count() != WORLD or any(torch.cuda.get_device_capability(i) != (7, 0) for i in range(WORLD)):
        raise ValueError("requires eight actual SM70 devices")
    inode = library.stat().st_ino
    if not any(row.endswith(" " + str(library)) and "x" in row.split()[1] and int(row.split()[4]) == inode
               for row in Path("/proc/self/maps").read_text().splitlines()):
        raise ValueError("pinned Torch CUDA file is not the actual executable mapping")
    args.output.mkdir(mode=0o700)
    write(args.output / "inputs.json", {"source": PIN, "fixture": digest(Path(__file__)), "native": COMPONENT,
                                       "hardware": check_output(("nvidia-smi", "topo", "-m"), text=True, timeout=5),
                                       "cuda_devices": [str(torch.cuda.get_device_properties(i).uuid) for i in range(WORLD)],
                                       "torch": native["torch"], "torch_git": native["torch_git"], "cuda": native["cuda"],
                                       "torch_cuda_elf_sha256": native["cuda_elf_sha256"],
                                       "blocks": BLOCKS, "warmup_per_panel": WARMUP, "panels": PANELS, "order": ORDER})
    os.environ.setdefault("TF_SMALL_GATHER_BYTES", str(MAILBOX))
    if os.environ["TF_SMALL_GATHER_BYTES"] != str(MAILBOX):
        raise ValueError("requires the original Gemma rank mailbox limit")
    context = torch.multiprocessing.get_context("spawn")
    barrier = context.Barrier(WORLD, timeout=120)
    torch.multiprocessing.spawn(worker, (args.output, args.port, barrier), nprocs=WORLD)
    write(args.output / "report.json", report(args.output))


if __name__ == "__main__":
    main()
