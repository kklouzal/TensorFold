"""One eager SM70 score-plane selector comparison. Use --describe for the device-free plan."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import struct
from time import perf_counter_ns


STOCK = "b0e59bd770870e5704aa76ee2e7b004464071ef6"
CANDIDATE = "1ba7303991f680344f6284df2c7418b14f6c1f30"
KERNEL_SHA = "3f0ec2d817294562529a680c98b981decfcafb38f158ec9366105d0a62d36d2a"
TEST_SHA = "52e4fabde57b4ba0562d74c15a50aaa10b0a6f19454af34abf0712de925257dd"
PANELS = ((262144, 2), (262145, 2), (524288, 2), (1048576, 1))
ROWS, K = 32, 512
UNWRITTEN_ID = -2
BLOCKS, WARMUPS = 50, 5
PATTERNS = ("late", "directed")
METRICS = ("event_us", "host_submit_us", "host_complete_us")
ROLE_SCOPES = {
    "stock": "unchanged parent index_topk on the shared score plane",
    "segmented_first": "allocate and zero three call-local arrays, then select including hist.zero_",
    "segmented_reuse": "select on the same-stream call-local arrays, including hist.zero_",
}


def plan():
    return {
        "schema": 1, "stock_revision": STOCK, "candidate_revision": CANDIDATE,
        "kernel_sha256": KERNEL_SHA, "existing_oracle_sha256": TEST_SHA, "rows": ROWS, "k": K,
        "cases": [{"width": width, "ratio": ratio, "pattern": pattern}
                  for width, ratio in PANELS for pattern in PATTERNS],
        "warmups_per_role": WARMUPS, "blocks_per_contrast": BLOCKS, "samples_per_role_per_contrast": 2 * BLOCKS,
        "ordering": "ABBA and BAAB blocks alternate, first/reuse contrasts reverse order on alternating blocks",
        "percentiles": "median p50, nearest-rank p95 and p99",
        "roles": ROLE_SCOPES,
        "event_us": "current stream event span around the complete selector, including launch gaps",
        "host_submit_us": "perf_counter around the Python selector call and its dispatch",
        "host_complete_us": "perf_counter from initial event record through final event synchronize",
        "timed_output_check": "poison and fence before each visit, compare all IDs with independent stock storage after timing",
        "scope": "synthetic initialized FP16 scores, warm allocator, eager serialized single V100",
    }


def controls(width, ratio, pattern):
    positions = list(range(width * ratio - ROWS, width * ratio))
    valid = [True] * ROWS
    directed = {}
    if pattern == "directed":
        positions[:3] = [n * ratio - 1 for n in (K - 2, K, K + 1)]
        valid[3] = False
        positions[5] = (width - 17) * ratio - 1
        directed = {
            0: list(range(K - 2)) + [-1, -1],
            1: list(range(K)), 2: list(range(K)), 3: [-1] * K,
            # The native radix order ranks +0 above -0, even at the cutoff.
            4: list(range(1, 1 + 3 * K, 3)),
            5: list(range(K)),
        }
    lengths = [min(width, (position + 1) // ratio) if live else 0
               for position, live in zip(positions, valid, strict=True)]
    return positions, valid, lengths, directed


def inputs(torch, device, width, ratio, pattern):
    seed = 9141 + width * 2 + (pattern == "directed")
    generator = torch.Generator(device=device).manual_seed(seed)
    scores = torch.randn((ROWS, width), device=device, dtype=torch.float16, generator=generator).relu_()
    positions, valid, lengths, directed = controls(width, ratio, pattern)
    if directed:
        scores[2].fill_(0.5)
        scores[4].fill_(-0.0)
        scores[4, 1::3] = 0.0
        if scores[4, :6].view(torch.int16).tolist() != [-32768, 0, -32768, -32768, 0, -32768]:
            raise ValueError("signed-zero fixture bits were not retained")
        scores[5].fill_(0.5)
        scores[5, lengths[5]:].fill_(2.0)
    pos = torch.tensor(positions, dtype=torch.int32, device=device)
    mask = torch.tensor(valid, dtype=torch.bool, device=device)
    return scores, pos, mask, lengths, directed, seed


def exact_ids(torch, outputs, lengths, directed):
    expect = outputs["stock"]
    rows = expect.tolist()
    for i, (row, length) in enumerate(zip(rows, lengths, strict=True)):
        if i in directed and row != directed[i]:
            raise ValueError(f"stock selector failed directed ID control in row {i}")
        if length <= K:
            wanted = list(range(length)) + [-1] * (K - length)
            if row != wanted:
                raise ValueError(f"stock selector failed short-prefix/invalid ID control in row {i}")
        elif row[0] < 0 or row[-1] >= length or any(a >= b for a, b in zip(row, row[1:])):
            raise ValueError(f"stock selector emitted noncausal or nonascending IDs in row {i}")
    for arm, actual in outputs.items():
        if not torch.equal(expect, actual):
            raise ValueError(f"{arm} did not reproduce every stock ID")
    return sha256(b"".join(struct.pack(f"<{K}i", *row) for row in rows)).hexdigest()


def order(block, arm):
    first, second = ("stock", arm) if block % 2 == 0 else (arm, "stock")
    return first, second, second, first


def summary(samples):
    result = {}
    for metric in METRICS:
        values = sorted(row[metric] for row in samples)
        result[metric] = {"p50": median(values), "p95": values[-(-len(values) * 95 // 100) - 1],
                          "p99": values[-(-len(values) * 99 // 100) - 1], "max": values[-1]}
    return result


def run_panel(torch, topk, stream, width, ratio, pattern):
    scores, positions, valid, lengths, directed, seed = inputs(torch, stream.device, width, ratio, pattern)
    out = {role: torch.empty((ROWS, K), device=scores.device, dtype=torch.int32) for role in ROLE_SCOPES}
    workspace = topk.segmented_workspace(ROWS, width, scores.device)

    def invoke(role):
        if role == "stock":
            topk.index_topk(out[role], scores, positions, valid, ratio, K)
        else:
            scratch = (topk.segmented_workspace(ROWS, width, scores.device)
                       if role == "segmented_first" else workspace)
            topk.index_topk_parallel(out[role], scores, positions, valid, ratio, K, workspace=scratch)

    for role in ROLE_SCOPES:
        out[role].fill_(UNWRITTEN_ID)
        invoke(role)
    expected = exact_ids(torch, out, lengths, directed)
    reference = out["stock"].clone()
    for warm in range(WARMUPS):
        for role in tuple(ROLE_SCOPES)[::(-1 if warm % 2 else 1)]:
            invoke(role)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record(stream)
    end.record(stream)
    end.synchronize()

    contrasts = ("segmented_first", "segmented_reuse")
    rows = {arm: [] for arm in contrasts}
    for block in range(BLOCKS):
        for arm in contrasts[::(-1 if block % 2 else 1)]:
            for slot, role in enumerate(order(block, arm)):
                destination = out[role]
                destination.fill_(UNWRITTEN_ID)
                stream.synchronize()
                start = perf_counter_ns()
                begin.record(stream)
                submit = perf_counter_ns()
                invoke(role)
                submitted = perf_counter_ns()
                end.record(stream)
                end.synchronize()
                finished = perf_counter_ns()
                if not torch.equal(destination, reference):
                    raise ValueError(f"{role} did not write exact stock IDs at width {width}, pattern {pattern}, "
                                     f"contrast {arm}, block {block}, slot {slot}")
                rows[arm].append(dict(block=block, slot=slot, role=role, event_us=begin.elapsed_time(end) * 1000,
                                      host_submit_us=(submitted - submit) / 1000,
                                      host_complete_us=(finished - start) / 1000))
    if exact_ids(torch, out, lengths, directed) != expected:
        raise ValueError("ID output changed during timing")
    return {
        "width": width, "ratio": ratio, "pattern": pattern, "seed": seed, "causal_lengths": lengths,
        "signed_zero_and_causal_controls": sorted(directed), "ids_sha256_i32le": expected,
        "score_bytes": scores.numel() * scores.element_size(),
        "workspace_bytes": sum(t.numel() * t.element_size() for t in workspace),
        "comparisons": {arm: {"samples": raw,
                              "summary": {role: summary([s for s in raw if s["role"] == role])
                                          for role in ("stock", arm)}} for arm, raw in rows.items()},
    }


def run():
    if (os.environ.get("TRITON_INTERPRET", "0") != "0"
            or os.environ.get("TENSORFOLD_SM70_TRITON_PROFILE") != "sm70-triton32-v1"):
        raise RuntimeError("requires compiled execution with the pinned SM70 Triton 3.2 profile")
    import torch
    import triton
    from tensorfold.families.deepseek_v4.cuda.kernels import index_topk as topk

    kernel = Path(topk.__file__).resolve(strict=True)
    oracle = Path(__file__).resolve().with_name("test_topk_par.py")
    if sha256(kernel.read_bytes()).hexdigest() != KERNEL_SHA or sha256(oracle.read_bytes()).hexdigest() != TEST_SHA:
        raise RuntimeError("loaded selector or existing oracle differs from the exact candidate")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("requires one isolated visible CUDA device")
    properties = torch.cuda.get_device_properties(0)
    if (properties.major, properties.minor) != (7, 0) or "V100" not in properties.name:
        raise RuntimeError("requires a real V100 (SM70)")
    stream = torch.cuda.Stream(device=0)
    order_ = [(width, ratio, pattern) for width, ratio in PANELS for pattern in PATTERNS]
    with torch.inference_mode(), torch.cuda.stream(stream):
        cases = [run_panel(torch, topk, stream, *args) for args in order_]
    return {"plan": plan(), "runtime": {"torch": str(torch.__version__), "torch_git": torch.version.git_version,
                                         "cuda": torch.version.cuda, "triton": triton.__version__,
                                         "device": properties.name, "capability": [properties.major, properties.minor],
                                         "selector_origin": str(kernel)}, "cases": cases}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true", help="emit the fixed native plan without CUDA imports")
    args = parser.parse_args()
    print(json.dumps(plan() if args.describe else run(), allow_nan=False, sort_keys=True))
