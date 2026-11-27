"""Time DeepSeek rank-local page ownership and CUDA table publication without model weights."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from heapq import heappop, heappush
import json
from pathlib import Path
from statistics import median, quantiles
import sys
from time import perf_counter_ns
from types import SimpleNamespace


BLOCK_ROWS = 64
NATIVE_ROWS = 1048576
ORDINARY_ROWS = 131072
REQUEST_ROWS = 8192 + 512
ARENA_PAGES = (8 * NATIVE_ROWS) // BLOCK_ROWS + 512
REVISIONS = {
    "c34fb5a50dd7bca2b7df66c31ad201e6b3f26bef": "d828a8a524bc97bb42d5759539790675e6b7bcd50c11642be793502a6dc59b15",
    "8bbfddde8290ffaa754986f4249ba9ab0a9e0ec3": "aecb62185462eecec350ac1fa6aca5059634eb6864b0f8dd449be9db46d1b753",
    "9ed91a422249ec2e8628d7f0b653f5fa54edafec": "a303e1e747de2b8b142331814758e520932eac584b78f7a36b28586eba018550",
}
COMMON_FILES = {
    "engine": "60b6645e0dcfda1acca723caeadeed4c4341341478de37e2b2d68275b39df490",
    "graphs": "a92b9fd6d3cb5c9e050024c50cc314eec1c8383b3253d9c82a3b7006cedeb4f7",
    "prefix": "66bd84ef807226b73f926084cf10ff1e7ac180d041ba778e5154ab11058b62ad",
}
CHECK_TAIL = (
    ("detach", 0, 0), ("admit", 0, BLOCK_ROWS + 1), ("grow", 0, 3 * BLOCK_ROWS),
    ("admit", 0, BLOCK_ROWS), ("detach", 0, 0),
)


@dataclass(frozen=True)
class Case:
    name: str
    rows: int
    slots: int
    setup: tuple
    measured: tuple

    @property
    def width(self):
        return self.rows // BLOCK_ROWS


def cases():
    held = tuple(("admit", slot, NATIVE_ROWS) for slot in range(7))
    short = tuple(("admit", slot, REQUEST_ROWS) for slot in range(16))
    churn = tuple(op for slot in tuple(range(16)) * 4
                  for op in (("detach", slot, 0), ("admit", slot, REQUEST_ROWS)))
    # Assemble two widely spread pages through valid production operations.
    # Then free the middle so short-return interval ordering must fall back.
    hold = tuple(("admit", slot, ORDINARY_ROWS) for slot in range(1, 11))
    gap = tuple(("detach", slot, 0) for slot in range(1, 11))
    sparse = (("admit", 0, BLOCK_ROWS), *hold, ("grow", 0, 2 * BLOCK_ROWS), *gap)
    return (
        Case("cold-1m-admit", NATIVE_ROWS, 9, (), (("admit", 0, NATIVE_ROWS),)),
        Case("held-1m-grow", NATIVE_ROWS, 9, (*held, ("admit", 7, REQUEST_ROWS)),
             (("grow", 7, NATIVE_ROWS),)),
        Case("held-1m-detach", NATIVE_ROWS, 9, (*held, ("admit", 7, NATIVE_ROWS)),
             (("detach", 7, 0),)),
        Case("c16-8k512-churn", ORDINARY_ROWS, 33, short, churn),
        Case("sparse-short-detach", ORDINARY_ROWS, 33, sparse, (("detach", 0, 0),)),
    )


class Oracle:
    """Independent lowest-free-page reference, using an ascending minimum heap."""

    def __init__(self):
        self.available = list(range(ARENA_PAGES))
        self.owned = {}

    def apply(self, kind, slot, rows):
        if kind in ("admit", "detach"):
            for page in self.owned.pop(slot, ()):
                heappush(self.available, page)
        if kind != "detach":
            held = self.owned.setdefault(slot, [])
            needed = (rows + BLOCK_ROWS - 1) // BLOCK_ROWS
            held.extend(heappop(self.available) for _ in range(max(0, needed - len(held))))
        return self.owned.get(slot, ())


def read_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources(root, revision):
    top = root.resolve(strict=True) / "src/tensorfold/families/deepseek_v4/cuda"
    expected = COMMON_FILES | {"target": REVISIONS[revision]}
    return {name: (top / (name + ".py"), pin) for name, pin in expected.items()}


def bind_runtime(root, revision):
    from tensorfold.families.deepseek_v4.cuda import engine, graphs, prefix, target

    expected = sources(root, revision)
    report = {}
    for module in (engine, graphs, prefix, target):
        name = module.__name__.rsplit(".", 1)[-1]
        path, pin = expected[name]
        if Path(module.__file__).resolve(strict=True) != path or read_digest(path) != pin:
            raise ValueError(f"loaded {name} differs from pinned native fixture source")
        report[name] = {"path": str(path), "sha256": pin}
    if target.BLOCK != BLOCK_ROWS:
        raise ValueError("fixture and runtime disagree on physical block size")
    return engine, graphs, prefix, target, report


def rank_local(case, cuda, runtime):
    engine, graphs, prefix, target, _ = runtime
    # Geometry is deliberately hollow. The real Pool constructor owns a
    # one-byte placeholder per physical page, and its scheduling logic and
    # exact-size production int32 device page table are used without change.
    layout = SimpleNamespace(page_bytes=1, rotorquant=True)
    pool = target.Pool(SimpleNamespace(layers=0), ARENA_PAGES, case.slots, cuda, layout=layout)
    state = SimpleNamespace(pool=pool, c2={}, reset_slot=pool.reset_ring)
    rank = engine.DS41Engine.__new__(engine.DS41Engine)
    rank.target = state
    rank.slot_pages = graphs.SlotPages(case.slots, case.width, cuda)
    rank.prefix = prefix.SlotState(state)
    dispatch = {"admit": engine.OP_ATTACH, "grow": engine.OP_GROW, "detach": engine.OP_DETACH}
    return rank, dispatch


def verify_cuda(case, torch, np, cuda, stream, runtime):
    oracle = Oracle()
    with torch.cuda.stream(stream):
        rank, dispatch = rank_local(case, cuda, runtime)
        table = rank.slot_pages.table
        for chunk in (case.setup, case.measured, CHECK_TAIL):
            if not chunk:
                continue
            snapshots = []
            expected = np.full((len(chunk), case.width), -1, dtype=np.int32)
            for index, (kind, slot, rows) in enumerate(chunk):
                rank._run(dispatch[kind], slot, rows, 0, 0, ())
                held = oracle.apply(kind, slot, rows)
                actual = rank.target.pool.owned.get(slot, ())
                if list(actual) != list(held):
                    raise AssertionError(f"{case.name}: wrong physical order after {(kind, slot, rows)}")
                snapshots.append(table[slot].clone())
                expected[index, :len(held)] = held
            # Reads and row overwrites are in the same stream. Several
            # publications share the original pageable upload staging row.
            np.testing.assert_array_equal(torch.stack(snapshots).cpu().numpy(), expected)
            contents = np.full((case.slots, case.width), -1, dtype=np.int32)
            for slot, pages in oracle.owned.items():
                contents[slot, :len(pages)] = pages
            # The real decode graph's table read is an index_select over
            # SlotPages. Reverse indices also exercise the all-minus-one pad.
            indices = torch.arange(case.slots - 1, -1, -1, device=cuda)
            gathered = torch.index_select(table, 0, indices)
            np.testing.assert_array_equal(gathered.cpu().numpy(), contents[::-1])
        if (rank.target.pool.owned != oracle.owned
                or rank.target.pool.free != sorted(oracle.available, reverse=True)):
            raise AssertionError(f"{case.name}: wrong full ownership/return state")
    stream.synchronize()


def measure(case, torch, cuda, stream, runtime):
    with torch.cuda.stream(stream):
        begin = perf_counter_ns()
        state, dispatch = rank_local(case, cuda, runtime)
        for kind, slot, rows in case.setup:
            state._run(dispatch[kind], slot, rows, 0, 0, ())
        stream.synchronize()
        prepared = perf_counter_ns()
        for kind, slot, rows in case.measured:
            state._run(dispatch[kind], slot, rows, 0, 0, ())
        submitted = perf_counter_ns()
        stream.synchronize()
        completed = perf_counter_ns()
    return {"setup_ns": prepared - begin, "submit_ns": submitted - prepared, "complete_ns": completed - prepared}


def spread(rows):
    result = {}
    for key in ("setup_ns", "submit_ns", "complete_ns"):
        times = [row[key] for row in rows]
        result[key] = {"median": median(times), "p95": quantiles(times, n=20, method="inclusive")[-1],
                       "maximum": max(times)}
    return result


def describe():
    plan = []
    for case in cases():
        raw = asdict(case)
        digest = sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        plan.append({"case": case.name, "context": case.rows, "slots_including_pad": case.slots,
                     "setup_operations": len(case.setup), "measured_operations": len(case.measured),
                     "upload_bytes": 4 * case.width * len(case.measured), "trace_sha256": digest})
    return {"block_rows": BLOCK_ROWS, "pool_pages": ARENA_PAGES, "cases": plan}


def execute(args):
    import numpy as np
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("the native page-table experiment requires one selected CUDA device")
    cuda = torch.device("cuda:0")
    device = torch.cuda.get_device_properties(cuda)
    if (device.major, device.minor) != (7, 0) or "V100" not in device.name:
        raise RuntimeError("this matched experiment is scoped to a V100")
    torch.set_num_threads(1)
    runtime = bind_runtime(args.source_root, args.source)
    stream = torch.cuda.Stream(device=cuda)
    for case in cases():
        verify_cuda(case, torch, np, cuda, stream, runtime)
    report = []
    for case in cases():
        for _ in range(2):
            measure(case, torch, cuda, stream, runtime)
        rows = [measure(case, torch, cuda, stream, runtime) for _ in range(args.reps)]
        report.append({"case": case.name, "raw_ns": rows, "summary_ns": spread(rows)})
    return {"schema": "ds41.kv-pool-lifecycle.v1", "source": args.source,
            "runtime": runtime[-1], "harness_sha256": read_digest(Path(__file__)), "device": device.name,
            "capability": [device.major, device.minor], "device_bytes": device.total_memory,
            "torch": str(torch.__version__), "torch_git": torch.version.git_version, "python": sys.version,
            "cuda": torch.version.cuda, "plan": describe(), "exact_table_parity": True, "warmups_per_case": 2,
            "native_result_scope": "single-rank metadata and CUDA table publication", "samples": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--source", choices=REVISIONS)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(describe(), indent=2, sort_keys=True))
        return
    if args.source is None or args.source_root is None or args.out is None or not 5 <= args.reps <= 50:
        parser.error("native measurement requires --source, --source-root, --out, and 5 to 50 repeats")
    if args.out.exists():
        parser.error("the output receipt must be fresh")
    report = execute(args)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
