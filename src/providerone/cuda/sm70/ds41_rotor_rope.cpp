// Bindings and tensor checks for the DeepSeek-V4.1 H64 attention chains at prompt rows (ds41_rotor_rope.cu).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <climits>
#include "ds41_rotor_rope_launch.h"

using namespace ds41_rotor;

// x FP16 [T, H, 512] (any strides), cs FP32 [T, 64] contiguous, valid bool [>= T], out contiguous FP16 [T, H, 512],
// status int32 [2]. load: 1 staged (needs 16-byte rows: unit column stride, 8-value-aligned strides and base),
// 0 scalar (any strides).
void ds41_rotor_rows(const at::Tensor& x, const at::Tensor& cs, const at::Tensor& valid, at::Tensor out,
                     at::Tensor status, bool output, int64_t layer, int64_t load) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 3 && x.size(2) == 512 && x.size(1) >= 1,
                "ds41_rotor_rows: x must be CUDA FP16 [T, H, 512]");
    const int64_t rows = x.size(0), blocks = rows * x.size(1) * 8;
    // The grid's last thread index (blocks rounded up to whole CTAs) and the launch's rounding must fit in int.
    TORCH_CHECK(blocks <= INT_MAX - WARPS * 32, "ds41_rotor_rows: too many rows");
    TORCH_CHECK(cs.device() == x.device() && cs.scalar_type() == at::kFloat && cs.dim() == 2 && cs.size(0) == rows &&
                cs.size(1) == 64 && cs.is_contiguous() && reinterpret_cast<uintptr_t>(cs.data_ptr()) % 16 == 0,
                "ds41_rotor_rows: cs must be contiguous FP32 [T, 64]");
    TORCH_CHECK(valid.device() == x.device() && valid.scalar_type() == at::kBool && valid.dim() == 1 &&
                valid.size(0) >= rows, "ds41_rotor_rows: valid must be bool [>= T]");
    TORCH_CHECK(out.device() == x.device() && out.scalar_type() == at::kHalf && out.sizes() == x.sizes() &&
                out.is_contiguous() && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
                "ds41_rotor_rows: out must be contiguous FP16 like x");
    TORCH_CHECK(status.device() == x.device() && status.scalar_type() == at::kInt && status.numel() >= 2 &&
                status.is_contiguous(), "ds41_rotor_rows: status must be int32 [2]");
    const bool rows16 = x.stride(2) == 1 && x.stride(1) % 8 == 0 && x.stride(0) % 8 == 0 &&
                        reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0;
    TORCH_CHECK(load == kScalar || rows16, "ds41_rotor_rows: vector loads need 16-byte rows");
    TORCH_CHECK(load == kScalar || load == kStaged, "ds41_rotor_rows: unknown load");
    if (!blocks) return;
    const c10::cuda::CUDAGuard guard(x.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(rows_launch(output, int(load), static_cast<const __half*>(x.data_ptr()), cs.data_ptr<float>(),
                               valid.data_ptr<bool>(), static_cast<__half*>(out.data_ptr()), status.data_ptr<int>(),
                               int(blocks), int(x.size(1)), x.stride(0), x.stride(1), x.stride(2), valid.stride(0),
                               int(layer), stream));
}

// x, out and fp8 (or None) contiguous FP16 [T, H, 512] or [T, 512], cs FP32 [T, 64], valid bool [T] contiguous.
void ds41_rotor_turn(const at::Tensor& x, const at::Tensor& cs, const at::Tensor& valid, at::Tensor out,
                     const std::optional<at::Tensor>& fp8, bool back, int64_t layer) {
    TORCH_CHECK(x.is_cuda() && x.dim() >= 2 && x.dim() <= 3 && x.size(-1) == 512, "ds41_rotor_turn: x must be CUDA [T, H, 512]");
    const int64_t rows = x.size(0), heads = x.dim() == 3 ? x.size(1) : 1;
    TORCH_CHECK(rows * heads <= INT_MAX, "ds41_rotor_turn: too many rows");
    const auto half = [&](const at::Tensor& t) {
        TORCH_CHECK(t.device() == x.device() && t.scalar_type() == at::kHalf && t.sizes() == x.sizes() && t.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 8 == 0,
                    "ds41_rotor_turn: x, out and fp8 must be contiguous FP16 of one shape");
        return static_cast<__half*>(t.data_ptr());
    };
    TORCH_CHECK(cs.device() == x.device() && cs.scalar_type() == at::kFloat && cs.dim() == 2 && cs.size(0) == rows &&
                cs.size(1) == 64 && cs.is_contiguous(), "ds41_rotor_turn: cs must be contiguous FP32 [T, 64]");
    TORCH_CHECK(valid.device() == x.device() && valid.scalar_type() == at::kBool && valid.dim() == 1 &&
                valid.size(0) == rows && valid.is_contiguous(), "ds41_rotor_turn: valid must be contiguous bool [T]");
    TORCH_CHECK(!back || !fp8, "ds41_rotor_turn: values turned back are FP8 already");
    if (!x.numel()) return;
    const c10::cuda::CUDAGuard guard(x.device());
    C10_CUDA_CHECK(turn_launch(back, half(x), cs.data_ptr<float>(), valid.data_ptr<bool>(), half(out), fp8 ? half(*fp8) : nullptr,
                               int(rows), int(heads), int(layer), at::cuda::getCurrentCUDAStream()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rows", &ds41_rotor_rows);
  m.def("turn", &ds41_rotor_turn);
}
