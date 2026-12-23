// Binding of the DeepSeek-V4.1 Engram row lookup (ds41_engram.cu): tensor contracts, device guard and stream; the kernel
// launches on raw pointers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include "ds41_engram_launch.h"

using ds41_engram::kHeads;
using ds41_engram::kRowBytes;
using ds41_engram::kRowValues;

namespace {

// ``table``: the address of row 0 (host memory mapped for the device; the caller owns it and its registration).
void lookup(const at::Tensor& ids, int64_t table, int64_t rows, at::Tensor out) {
    TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == at::kLong && ids.dim() == 2 && ids.size(1) == kHeads &&
                    ids.stride(1) == 1 && ids.stride(0) >= kHeads,
                "ds41_engram: ids must be CUDA int64 [T, 24] with unit column stride");
    TORCH_CHECK(table != 0 && table % 16 == 0 && rows > 0 && rows <= INT64_MAX / kRowBytes,
                "ds41_engram: the table must be 16-byte aligned with a positive row count");
    TORCH_CHECK(out.device() == ids.device() && out.scalar_type() == at::kHalf && out.dim() == 2 &&
                    out.size(0) == ids.size(0) && out.size(1) == kHeads * kRowValues && out.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
                "ds41_engram: out must be contiguous 16-byte aligned FP16 [T, 6144] on the ids' device");
    TORCH_CHECK(ids.size(0) <= INT32_MAX, "ds41_engram: too many tokens");
    if (ids.size(0) == 0) return;
    const c10::cuda::CUDAGuard guard(ids.device());
    C10_CUDA_CHECK(ds41_engram::launch({ids.data_ptr<int64_t>(), reinterpret_cast<const uint8_t*>(table),
                                        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), rows, ids.stride(0),
                                        static_cast<int>(ids.size(0))},
                                       at::cuda::getCurrentCUDAStream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("lookup", &lookup); }
