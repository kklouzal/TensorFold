// Binding of the DeepSeek-V4.1 prompt index scan (ds41_index_scan.cu): tensor contracts, device guard and stream; the
// kernel launches on raw pointers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include "ds41_index_scan_launch.h"

using ds41_index_scan::kBlock;
using ds41_index_scan::kDim;
using ds41_index_scan::kHeads;

namespace {

bool aligned(const at::Tensor& x, uintptr_t bytes) { return reinterpret_cast<uintptr_t>(x.data_ptr()) % bytes == 0; }

// out [R, width], or with ``blocks`` [R, ceil(width / 8)].
void scan(const at::Tensor& q, const at::Tensor& weights, const at::Tensor& keys, const at::Tensor& lengths,
          int64_t width, bool blocks, int64_t rounds, at::Tensor out) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 3 && q.size(1) == kHeads &&
                    q.size(2) == kDim && q.is_contiguous() && aligned(q, 16),
                "ds41_index_scan: q must be contiguous 16-byte aligned CUDA FP16 [R, 32, 128]");
    const int64_t rows = q.size(0);
    TORCH_CHECK(weights.device() == q.device() && weights.scalar_type() == at::kHalf && weights.dim() == 2 &&
                    weights.size(0) == rows && weights.size(1) == kHeads && weights.is_contiguous(),
                "ds41_index_scan: weights must be contiguous FP16 [R, 32]");
    TORCH_CHECK(keys.device() == q.device() && keys.scalar_type() == at::kHalf && keys.dim() == 2 &&
                    keys.size(1) == kDim && keys.is_contiguous() && aligned(keys, 16),
                "ds41_index_scan: keys must be contiguous 16-byte aligned FP16 [N, 128]");
    TORCH_CHECK(lengths.device() == q.device() && lengths.scalar_type() == at::kInt && lengths.dim() == 1 &&
                    lengths.size(0) == rows && lengths.is_contiguous(),
                "ds41_index_scan: lengths must be contiguous int32 [R]");
    TORCH_CHECK(rows <= 65535 && width >= 0 && width <= keys.size(0) && width <= (int64_t(1) << 24) && rounds >= 1 &&
                    rounds <= 1024,
                "ds41_index_scan: row count, width or rounds out of range");
    TORCH_CHECK(out.device() == q.device() && out.scalar_type() == at::kHalf && out.dim() == 2 && out.size(0) == rows &&
                    out.size(1) == (blocks ? (width + kBlock - 1) / kBlock : width) && out.stride(1) == 1,
                "ds41_index_scan: out must be FP16 [R, width] (block maxima: [R, ceil(width / 8)]) with unit column "
                "stride");
    if (rows == 0 || width == 0) return;
    const c10::cuda::CUDAGuard guard(q.device());
    const auto half_data = [](const at::Tensor& x) { return reinterpret_cast<__half*>(x.data_ptr<at::Half>()); };
    C10_CUDA_CHECK(ds41_index_scan::launch(
        {half_data(q), half_data(weights), half_data(keys), lengths.data_ptr<int32_t>(), half_data(out), out.stride(0),
         int(rows), int(width), int(rounds)},
        blocks, at::cuda::getCurrentCUDAStream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("scan", &scan); }
