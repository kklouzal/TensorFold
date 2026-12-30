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

using ds41_engram::Work;

bool aligned(const at::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0; }

// uint8 [T, 24, 144]: rows' own bytes on the device of ``ids``.
void check_raw(const at::Tensor& raw, const at::Tensor& ids) {
    TORCH_CHECK(raw.device() == ids.device() && raw.scalar_type() == at::kByte && raw.dim() == 3 &&
                    raw.size(0) == ids.size(0) && raw.size(1) == kHeads && raw.size(2) == kRowBytes && raw.is_contiguous() &&
                    aligned(raw),
                "ds41_engram: raw rows must be contiguous 16-byte aligned uint8 [T, 24, 144] on the ids' device");
}

void check_values(const at::Tensor& out, const at::Tensor& ids) {
    TORCH_CHECK(out.device() == ids.device() && out.scalar_type() == at::kHalf && out.dim() == 2 &&
                    out.size(0) == ids.size(0) && out.size(1) == kHeads * kRowValues && out.is_contiguous() && aligned(out),
                "ds41_engram: out must be contiguous 16-byte aligned FP16 [T, 6144] on the ids' device");
}

// ``table``: the address of row 0 (host memory mapped for the device; the caller owns it and its registration), or of raw rows.
void run(Work work, const at::Tensor& ids, int64_t table, int64_t rows, void* out) {
    TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == at::kLong && ids.dim() == 2 && ids.size(1) == kHeads &&
                    ids.stride(1) == 1 && ids.stride(0) >= kHeads,
                "ds41_engram: ids must be CUDA int64 [T, 24] with unit column stride");
    TORCH_CHECK(table != 0 && table % 16 == 0 && rows > 0 && rows <= INT64_MAX / kRowBytes,
                "ds41_engram: the table must be 16-byte aligned with a positive row count");
    TORCH_CHECK(ids.size(0) <= INT32_MAX, "ds41_engram: too many tokens");
    if (ids.size(0) == 0) return;
    const c10::cuda::CUDAGuard guard(ids.device());
    C10_CUDA_CHECK(ds41_engram::launch(work, {ids.data_ptr<int64_t>(), reinterpret_cast<const uint8_t*>(table), out, rows,
                                              ids.stride(0), static_cast<int>(ids.size(0))},
                                       at::cuda::getCurrentCUDAStream()));
}

void lookup(const at::Tensor& ids, int64_t table, int64_t rows, at::Tensor out) {
    check_values(out, ids);
    run(Work::lookup, ids, table, rows, out.data_ptr());
}

void fetch(const at::Tensor& ids, int64_t table, int64_t rows, at::Tensor out) {
    check_raw(out, ids);
    run(Work::fetch, ids, table, rows, out.data_ptr());
}

void decode(const at::Tensor& ids, const at::Tensor& raw, int64_t rows, at::Tensor out) {
    check_raw(raw, ids);
    check_values(out, ids);
    run(Work::decode, ids, reinterpret_cast<int64_t>(raw.data_ptr()), rows, out.data_ptr());
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("lookup", &lookup);
    m.def("fetch", &fetch);
    m.def("decode", &decode);
}
