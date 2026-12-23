"""dense_spread (ds41_dense.cu) on random planes of the lane's shapes: against the FP64 product of the restored weights,
dense_rows, itself at other row counts and in graphs. As a script: us per call in CUDA graphs beside dense_rows, and what
reading the same bytes alone takes."""

import json
import statistics
import sys

import pytest
import torch

from tensorfold.cuda.sm70 import ds41_dense as dense

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 required")
# name -> (output widths, input width, formats) of one TP8 rank
SHAPES = {"qa_kv": ((1280, 512), 5120), "wq_b": ((4096,), 1280), "wo_a": ((1024,), 4096), "wo_b": ((5120,), 1024),
          "sh_gu": ((288, 288), 5120), "sh_down": ((5120,), 288), "engram_wkv": ((3200,), 6144)}


def planes(fmt, n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    p = dense.Planes(fmt, n, k, "cuda")
    p.codes.random_(0, 256, generator=g)
    scale = p.scale.view(torch.float16)
    if fmt == dense.Q8:
        scale.copy_((torch.rand(scale.shape, generator=g, device="cuda") + 0.1) * 4e-4)
    else:
        p.high.random_(0, 256, generator=g)
        s = (torch.rand(scale.numel() // 2, generator=g, device="cuda") + 0.1) * 3e-3
        scale.copy_(torch.stack((s, -16 * s), 1).flatten())       # a step's FP16 scale and minus its min
    return p


def group(name, fmt, scratch, seed=0):
    widths, k = SHAPES[name]
    return dense.Group([planes(fmt if isinstance(fmt, int) else fmt[i], n, k, seed + i) for i, n in enumerate(widths)],
                       scratch)


def reserve(g, gc, rows=64):
    mt = next(m for m in dense.SPREAD_PASSES if 8 * m >= rows)
    g.scratch.reserve(-(-(g.k // 128 + (g.k % 128 > 0)) // gc) * g.tiles * mt * 256, 0)


def outputs(g, rows, dtype=torch.float16):
    return [torch.full((rows, n), 7.0, dtype=dtype, device="cuda") for n in g.widths]


def weights(g):
    """FP64 weights as dense_rows multiplies them: dense_rows of the identity."""
    parts = []
    for first in range(0, g.k, 32):
        eye = torch.zeros(32, g.k, dtype=torch.float16, device="cuda")
        eye[torch.arange(32), first + torch.arange(32)] = 1
        parts.append([o.double() for o in g(eye)])
    return [torch.cat(p) for p in zip(*parts)]        # [k, n]


def activations(rows, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, k, generator=g, device="cuda") * torch.exp(torch.randn(k, generator=g, device="cuda"))
    return x.half()


@pytest.mark.parametrize("fmt", [dense.Q8, dense.Q5K, (dense.Q5K, dense.Q8)], ids=["q8", "q5k", "mixed"])
@pytest.mark.parametrize("name", list(SHAPES))
def test_spread_is_as_accurate_as_dense_rows_and_row_wise(name, fmt):
    if not isinstance(fmt, int) and len(SHAPES[name][0]) == 1:
        pytest.skip("one projection")
    g = group(name, fmt, dense.Scratch("cuda", 0))
    gc = g.spread_groups()
    reserve(g, gc)
    w = weights(g)
    most = min(64, (95 << 10) // (2048 * gc) // 2 * 2 * 8)       # shared memory: 2 KiB per row tile and K-group
    x = activations(most, g.k, 1)
    whole = g.spread(x, outputs(g, most), gc)
    old = g(x)
    for got, ref, weight in zip(whole, old, w):
        exact = x.double() @ weight
        error = lambda v: float((v.double() - exact).norm() / exact.norm())
        print(name, fmt, gc, f"{error(ref):.4e} {error(got):.4e}")
        assert error(got) <= 1.01 * error(ref)
    for rows in (1, 6, 8, 9, 17, 25, 33, 48):
        if rows <= most:
            part = g.spread(x[most - rows:].contiguous(), outputs(g, rows), gc)
            wide = g.spread(x[most - rows:].contiguous(), outputs(g, rows, torch.float32), gc)
            for p, f, all_rows in zip(part, wide, whole):
                assert torch.equal(p.view(torch.int16), all_rows[most - rows:].contiguous().view(torch.int16)), rows
                assert torch.equal(f, p.float())
    assert g.scratch.meeting.item() % 1024 == 0


def test_graph_replays_with_new_rows():
    g = group("qa_kv", dense.Q8, dense.Scratch("cuda", 0))
    gc = g.spread_groups()
    reserve(g, gc)
    x, out = activations(6, g.k, 2), outputs(g, 6)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g.spread(x, out, gc)
    for seed in range(30):
        x.copy_(activations(6, g.k, seed))
        want = g.spread(x, outputs(g, 6), gc)
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        assert all(torch.equal(a, b) for a, b in zip(out, want))


READ = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void read_launch(const uint4* at, long long vecs, int blocks, int* sink, cudaStream_t s);
void read_all(torch::Tensor x, torch::Tensor sink, int64_t blocks) {
  read_launch(reinterpret_cast<const uint4*>(x.data_ptr()), x.numel() / 16, int(blocks), sink.data_ptr<int>(),
              at::cuda::getCurrentCUDAStream());
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("read_all", &read_all); }
'''
READ_CU = r'''
#include <cuda_runtime.h>
#include <cstdint>
__global__ __launch_bounds__(256) void read_kernel(const uint4* __restrict__ at, long long vecs, int* sink) {
  uint32_t v = 0;
  const long long step = 256ll * gridDim.x;
  for (long long i = blockIdx.x * 256ll + threadIdx.x; i < vecs; i += 8 * step) {
    uint4 q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) q[j] = i + j * step < vecs ? __ldcs(at + i + j * step) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int j = 0; j < 8; ++j) v ^= q[j].x + q[j].y + q[j].z + q[j].w;
  }
  if (v == 0x12345678u) *sink = 1;
}
void read_launch(const uint4* at, long long vecs, int blocks, int* sink, cudaStream_t s) {
  read_kernel<<<blocks, 256, 0, s>>>(at, vecs, sink);
}
'''


def reader(folder):
    from pathlib import Path
    from torch.utils.cpp_extension import load
    folder = Path(folder)
    (folder / "read.cpp").write_text(READ)
    (folder / "read.cu").write_text(READ_CU)
    return load("tf_bench_read", [str(folder / "read.cpp"), str(folder / "read.cu")], extra_cuda_cflags=["-O3"],
                build_directory=str(folder))


def bench(path):
    calls, rows, scratch = 40, [], dense.Scratch("cuda", 0)

    def per_call(fn):
        for i in range(2):
            fn(i)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(calls):
                fn(i)
        times = []
        for _ in range(11):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) * 1e3 / calls)
        return round(statistics.median(times), 2)

    import tempfile
    native, sink = reader(tempfile.mkdtemp()), torch.zeros(1, dtype=torch.int32, device="cuda")
    for mb in (0.01, 1, 2.5, 4.5, 6.7, 9.7, 20, 40):
        data = [torch.zeros(int(mb * 1e6) // 16 * 16, dtype=torch.uint8, device="cuda") for _ in range(calls)]
        print(json.dumps({"read_mb": mb, **{str(b): per_call(lambda i: native.read_all(data[i], sink, b))
                                             for b in (80, 160, 320)}}), flush=True)
        del data
    for name, fmts in (("qa_kv", (dense.Q8,)), ("wq_b", (dense.Q8,)), ("wo_a", (dense.Q8,)), ("wo_b", (dense.Q8,)),
                       ("sh_gu", (dense.Q8, dense.Q5K)), ("sh_down", (dense.Q8, dense.Q5K))):
        for fmt in fmts:
            groups = [group(name, fmt, scratch, 10 * i) for i in range(calls)]
            base = groups[0].spread_groups()
            for gc in sorted({base, base + 1, max(1, base - 1)}):
                reserve(groups[0], gc)
            for m in (1, 6, 8, 16, 24, 32, 48, 64):
                x, out = activations(m, groups[0].k, m), outputs(groups[0], m)
                row = {"op": name, "fmt": fmt, "mb": round(groups[0].nbytes / 1e6, 2), "m": m}
                row["dense_rows"] = per_call(lambda i: groups[i]._rows(x, out))
                for gc in sorted({base, base + 1, max(1, base - 1)}):
                    try:
                        row[f"spread{gc}"] = per_call(lambda i: groups[i].spread(x, out, gc))
                    except RuntimeError as e:
                        row[f"spread{gc}"] = str(e).split("\n")[0][:60]
                print(json.dumps(row), flush=True)
                rows.append(row)
            del groups
    with open(path, "w") as f:
        json.dump({"device": torch.cuda.get_device_name(), "us": rows}, f, indent=1)


if __name__ == "__main__":
    bench(sys.argv[1])
