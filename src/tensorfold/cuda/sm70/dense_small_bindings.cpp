// Bindings, plans and tensor checks of the SM70 small-row weight-streaming dense GEMM (kernel: dense_small.cu).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "dense_small_launch.h"

using namespace tensorfold::dense_small;

namespace {
// Tuned on V100-SXM2 (80 SMs) over the Flash Next TP8 projection shapes with
// cold-L2 weights: about two CTAs per SM, narrow tiles for long K.
Plan plan_for(int rows, int64_t n, int64_t k) {
    Plan p{};
    p.mt = rows <= 16 ? 16 : rows <= 32 ? 32 : rows <= 48 ? 48 : 64;
    if (p.mt == 16) {
        p.warps = k <= 512 ? 4 : 2;
        p.bk = k <= 512 ? 64 : 128;
    } else if (p.mt == 32) {
        p.warps = n >= 8192 ? 4 : 2;
        p.bk = 64;
    } else {
        p.warps = 2;
        p.bk = 64;
    }
    const int bn = p.warps * 16;
    p.tiles = int((n + bn - 1) / bn);
    const int chunks = int((k + p.bk - 1) / p.bk);
    const int target = TARGET_CTAS;
    int splits = std::max(1, std::min(chunks, (target + p.tiles - 1) / p.tiles));
    p.chunks_per_split = (chunks + splits - 1) / splits;
    p.splits = (chunks + p.chunks_per_split - 1) / p.chunks_per_split;
    if (p.splits > 1) {
        p.workspace = int64_t(p.tiles) * p.splits * SLAB;
        p.counters = p.tiles;
    }
    return p;
}
} // namespace

// (workspace floats, counter ints) the fixed plan needs for this shape.
std::vector<int64_t> dense_small_requirement(int64_t rows, int64_t n, int64_t k) {
    TORCH_CHECK(rows >= 1 && rows <= MAX_ROWS && n >= 1 && n <= std::numeric_limits<int>::max()
                && k >= 8 && k % 8 == 0 && k <= std::numeric_limits<int>::max(),
                "small dense GEMM plans need 1..64 rows, positive N and K a multiple of 8");
    const Plan p = plan_for(int(rows), n, k);
    return {p.workspace, p.counters, p.tiles, p.splits, p.mt, p.warps * 16, p.bk};
}

namespace {
void run(const at::Tensor& x, const at::Tensor& w, at::Tensor out, const at::Tensor& workspace,
         const at::Tensor& counters, bool k16) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 && x.stride(1) == 1
                && x.size(0) >= 1 && x.size(0) <= MAX_ROWS && x.size(1) >= 8 && x.size(1) % 8 == 0
                && x.size(1) <= std::numeric_limits<int>::max()
                && x.stride(0) >= x.size(1) && x.stride(0) % 8 == 0
                && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                "small dense input must be 1..64 FP16 rows, contiguous 16-byte-aligned columns, K%8==0");
    TORCH_CHECK(k16 || x.size(0) <= 32, "the chained small dense GEMM serves 1..32 rows");
    const auto* prop = at::cuda::getDeviceProperties(x.get_device());
    TORCH_CHECK(prop->major == 7 && prop->minor == 0, "small dense GEMM requires SM70");
    TORCH_CHECK(w.device() == x.device() && w.scalar_type() == at::kHalf && w.dim() == 2 && w.is_contiguous()
                && w.size(1) == x.size(1) && w.size(0) >= 1 && w.size(0) <= std::numeric_limits<int>::max()
                && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
                "small dense weight must be contiguous 16-byte-aligned FP16 [N, K]");
    TORCH_CHECK(out.device() == x.device() && out.dim() == 2 && out.size(0) == x.size(0)
                && out.size(1) == w.size(0) && out.stride(1) == 1 && out.stride(0) >= out.size(1)
                && (out.scalar_type() == at::kHalf || out.scalar_type() == at::kFloat),
                "small dense output must be FP16/FP32 rows with contiguous columns and disjoint row strides");
    const int rows = int(x.size(0));
    const Plan p = plan_for(rows, w.size(0), w.size(1));
    float* scratch = nullptr;
    unsigned* arrivals = nullptr;
    if (p.splits > 1) {
        TORCH_CHECK(workspace.device() == x.device() && workspace.scalar_type() == at::kFloat
                    && workspace.is_contiguous() && workspace.numel() >= p.workspace,
                    "small dense split-K workspace is missing or too small");
        TORCH_CHECK(counters.device() == x.device() && counters.scalar_type() == at::kInt
                    && counters.is_contiguous() && counters.numel() >= p.counters,
                    "small dense split-K counters are missing or too small");
        scratch = workspace.data_ptr<float>();
        arrivals = reinterpret_cast<unsigned*>(counters.data_ptr<int>());
    }
    c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(!k16 || out.scalar_type() == at::kFloat, "the k16 small dense GEMM writes FP32 sums");
    launch(p, out.scalar_type() == at::kFloat, k16, reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
           x.stride(0), reinterpret_cast<const __half*>(w.data_ptr<at::Half>()), out.data_ptr(), out.stride(0),
           scratch, arrivals, int(x.size(0)), int(w.size(0)), int(w.size(1)), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace

void dense_small(const at::Tensor& x, const at::Tensor& w, at::Tensor out,
                 const at::Tensor& workspace, const at::Tensor& counters) {
    run(x, w, out, workspace, counters, false);
}

void dense_small_k16(const at::Tensor& x, const at::Tensor& w, at::Tensor out,
                     const at::Tensor& workspace, const at::Tensor& counters) {
    run(x, w, out, workspace, counters, true);
}

// Workspace (floats, counters) sufficient for every plan.
std::vector<int64_t> dense_small_bound() {
    return {int64_t(2) * TARGET_CTAS * SLAB, TARGET_CTAS};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("requirement", &dense_small_requirement);
    m.def("dense_small", &dense_small);
    m.def("dense_small_k16", &dense_small_k16);
    m.def("bound", &dense_small_bound);
}
