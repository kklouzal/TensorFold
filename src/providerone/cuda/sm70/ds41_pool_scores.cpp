// Binding of the DeepSeek-V4.1 candidate-pool prompt scores (ds41_pool_scores.cu): tensor contracts, device guard
// and stream; the kernel launches on raw pointers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include "ds41_pool_scores_launch.h"

using ds41_pool_scores::kBlock;
using ds41_pool_scores::kDim;
using ds41_pool_scores::kHeads;

namespace {

bool aligned(const at::Tensor& x, uintptr_t bytes) { return reinterpret_cast<uintptr_t>(x.data_ptr()) % bytes == 0; }

void scores(const at::Tensor& q, const at::Tensor& weights, const at::Tensor& keys, const at::Tensor& candidates,
            int64_t block, const at::Tensor& positions, int64_t ratio, int64_t rounds, at::Tensor out) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 3 && q.size(1) == kHeads &&
                    q.size(2) == kDim && q.is_contiguous() && aligned(q, 16),
                "ds41_pool_scores: q must be contiguous 16-byte aligned CUDA FP16 [R, 32, 128]");
    const int64_t rows = q.size(0);
    TORCH_CHECK(weights.device() == q.device() && weights.scalar_type() == at::kHalf && weights.dim() == 2 &&
                    weights.size(0) == rows && weights.size(1) == kHeads && weights.is_contiguous(),
                "ds41_pool_scores: weights must be contiguous FP16 [R, 32]");
    TORCH_CHECK(keys.device() == q.device() && keys.scalar_type() == at::kHalf && keys.dim() == 2 &&
                    keys.size(1) == kDim && keys.is_contiguous() && aligned(keys, 16),
                "ds41_pool_scores: keys must be contiguous 16-byte aligned FP16 [N, 128]");
    TORCH_CHECK(candidates.device() == q.device() && candidates.scalar_type() == at::kInt && candidates.dim() == 2 &&
                    candidates.size(0) == rows && candidates.stride(1) == 1,
                "ds41_pool_scores: candidates must be int32 [R, C] with unit column stride");
    TORCH_CHECK(positions.device() == q.device() && positions.scalar_type() == at::kLong && positions.dim() == 1 &&
                    positions.size(0) == rows && positions.is_contiguous(),
                "ds41_pool_scores: positions must be contiguous int64 [R]");
    TORCH_CHECK(block == kBlock, "ds41_pool_scores: blocks must be of 8 keys, got ", block);
    TORCH_CHECK(ratio >= 1 && ratio <= 1024 && rows <= 65535 && candidates.size(1) <= (int64_t(1) << 20) / block &&
                    rounds >= 1 && rounds <= 1024,
                "ds41_pool_scores: ratio, row count, slot count or rounds out of range");
    const int64_t slots = candidates.size(1) * block;
    TORCH_CHECK(out.device() == q.device() && out.scalar_type() == at::kHalf && out.dim() == 2 && out.size(0) == rows &&
                    out.size(1) == slots && out.stride(1) == 1,
                "ds41_pool_scores: out must be FP16 [R, C * block] with unit column stride");
    if (rows == 0 || slots == 0) return;
    const c10::cuda::CUDAGuard guard(q.device());
    const auto half_data = [](const at::Tensor& x) { return reinterpret_cast<__half*>(x.data_ptr<at::Half>()); };
    C10_CUDA_CHECK(ds41_pool_scores::launch(
        {half_data(q), half_data(weights), half_data(keys), candidates.data_ptr<int32_t>(), positions.data_ptr<int64_t>(),
         half_data(out), keys.size(0), candidates.stride(0), out.stride(0), int(rows), int(candidates.size(1)), int(ratio),
         int(rounds)},
        at::cuda::getCurrentCUDAStream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("scores", &scores); }
