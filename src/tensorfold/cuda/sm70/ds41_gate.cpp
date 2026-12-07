// Bindings for the DeepSeek-V4.1 FP32-coefficient projections (ds41_gate.cu): router gate, compressor rows.
// The tensor contracts, device guard and stream are checked here; ds41_gate.cu launches on raw pointers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <cstdint>
#include <vector>
#include "ds41_gate_launch.h"

using ds41_gate::kBlock;
using ds41_gate::kRowsBn;
using ds41_gate::kRowsKc;
using ds41_gate::kTensorBn;
using ds41_gate::kTensorKAlign;

void ds41_gate_projection(const at::Tensor& x, const at::Tensor& weight, at::Tensor parts, at::Tensor out,
                          int64_t rt, int64_t eb) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 && x.is_contiguous(),
                "ds41_gate: x must be contiguous CUDA FP16 [M, K]");
    const bool bf16 = weight.scalar_type() == at::kBFloat16;
    TORCH_CHECK(weight.device() == x.device() && (bf16 || weight.scalar_type() == at::kFloat) && weight.dim() == 2 &&
                    weight.is_contiguous() && weight.size(1) == x.size(1),
                "ds41_gate: weight must be contiguous BF16/FP32 [N, K] on x's device");
    const int64_t m = x.size(0), n = weight.size(0), k = x.size(1);
    TORCH_CHECK(m >= 1 && m <= 64 && n >= 1 && n <= (int64_t(1) << 24) && k >= kBlock && k % kBlock == 0 &&
                    k / kBlock <= 65535,
                "ds41_gate: shape outside 1 <= M <= 64, K % 1024 == 0");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
                "ds41_gate: x and weight must be 16-byte aligned");
    TORCH_CHECK(parts.device() == x.device() && parts.scalar_type() == at::kFloat && parts.is_contiguous() &&
                    parts.dim() == 3 && parts.size(0) == k / kBlock && parts.size(1) == m && parts.size(2) == n,
                "ds41_gate: parts must be contiguous FP32 [K / 1024, M, N]");
    TORCH_CHECK(out.device() == x.device() && out.scalar_type() == at::kFloat && out.is_contiguous() &&
                    out.dim() == 2 && out.size(0) == m && out.size(1) == n,
                "ds41_gate: out must be contiguous FP32 [M, N]");
    const c10::cuda::CUDAGuard guard(x.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    bool known = false;
    const cudaError_t launched = ds41_gate::launch_projection(
        bf16, rt, eb, reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), weight.data_ptr(),
        parts.data_ptr<float>(), out.data_ptr<float>(), int(m), int(n), int(k), stream, known);
    TORCH_CHECK(known, "ds41_gate: no instantiated tile ", rt, " x ", eb);
    C10_CUDA_CHECK(launched);
}

void ds41_rows_projection(const at::Tensor& x, const std::vector<at::Tensor>& weights, at::Tensor parts,
                          const std::vector<at::Tensor>& outs) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 && x.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                "ds41_rows: x must be 16-byte aligned contiguous CUDA FP16 [M, K]");
    const int64_t m = x.size(0), k = x.size(1);
    TORCH_CHECK(m >= 1 && k >= kRowsKc && k % kRowsKc == 0 && k / kRowsKc <= 65535 && k <= (int64_t(1) << 26),
                "ds41_rows: shape outside M >= 1, K % 512 == 0");
    TORCH_CHECK((weights.size() == 1 || weights.size() == 2) && outs.size() == weights.size(),
                "ds41_rows: one or two weights and outputs");
    int64_t n[2] = {0, 0};
    for (size_t i = 0; i < weights.size(); ++i) {
        const at::Tensor& w = weights[i];
        TORCH_CHECK(w.device() == x.device() && w.scalar_type() == at::kBFloat16 && w.dim() == 2 && w.is_contiguous() &&
                        w.size(1) == k && w.size(0) >= kRowsBn && w.size(0) % kRowsBn == 0 &&
                        reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
                    "ds41_rows: weights must be 16-byte aligned contiguous BF16 [N, K], N % 64 == 0");
        n[i] = w.size(0);
        TORCH_CHECK(outs[i].device() == x.device() && outs[i].scalar_type() == at::kFloat && outs[i].is_contiguous() &&
                        outs[i].dim() == 2 && outs[i].size(0) == m && outs[i].size(1) == n[i],
                    "ds41_rows: outputs must be contiguous FP32 [M, N]");
    }
    const int64_t ntot = n[0] + n[1], splits = k / kRowsKc;
    TORCH_CHECK(ntot / kRowsBn <= 65535 && m * ntot <= (int64_t(1) << 31) / splits,
                "ds41_rows: output too large");
    TORCH_CHECK(parts.device() == x.device() && parts.scalar_type() == at::kFloat && parts.is_contiguous() &&
                    parts.dim() == 3 && parts.size(0) == splits && parts.size(1) == m && parts.size(2) == ntot,
                "ds41_rows: parts must be contiguous FP32 [K / 512, M, N0 + N1]");
    const c10::cuda::CUDAGuard guard(x.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const uint16_t* w0 = reinterpret_cast<const uint16_t*>(weights[0].data_ptr());
    const uint16_t* w1 = weights.size() == 2 ? reinterpret_cast<const uint16_t*>(weights[1].data_ptr()) : w0;
    const int mt = m <= 16 ? 16 : m <= 32 ? 32 : 64;
    TORCH_CHECK(unsigned((m + mt - 1) / mt) <= 65535, "ds41_rows: too many rows");
    C10_CUDA_CHECK(ds41_gate::launch_rows(xp, w0, w1, parts.data_ptr<float>(), outs[0].data_ptr<float>(),
                                          outs.size() == 2 ? outs[1].data_ptr<float>() : nullptr, m, k, n[0], ntot,
                                          splits, mt, stream));
}

// out_i [M, N_i] FP32 = x @ w_i.T for FP16 x [M, K] (K % 64 == 0) and one or two BF16 w_i [N_i, K] (N_i % 64 == 0)
// whose values are exactly FP16 after times 2^shift_i (ds41_gate.fp16_shift); see ds41_gate.cu tensor_rows.
void ds41_tensor_rows(const at::Tensor& x, const std::vector<at::Tensor>& weights, const std::vector<int64_t>& shifts,
                      const std::vector<at::Tensor>& outs) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 && x.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                "ds41_tensor_rows: x must be 16-byte aligned contiguous CUDA FP16 [M, K]");
    const int64_t m = x.size(0), k = x.size(1);
    TORCH_CHECK(m >= 1 && m <= (int64_t(1) << 26) && k >= kTensorKAlign && k % kTensorKAlign == 0 &&
                    k <= (int64_t(1) << 20),
                "ds41_tensor_rows: shape outside 1 <= M <= 2^26, 64 <= K <= 2^20, K % 64 == 0");
    TORCH_CHECK((weights.size() == 1 || weights.size() == 2) && outs.size() == weights.size() &&
                    shifts.size() == weights.size(),
                "ds41_tensor_rows: one or two weights, shifts and outputs");
    int64_t n[2] = {0, 0};
    float scale[2] = {1.0f, 1.0f};
    for (size_t i = 0; i < weights.size(); ++i) {
        const at::Tensor& w = weights[i];
        TORCH_CHECK(w.device() == x.device() && w.scalar_type() == at::kBFloat16 && w.dim() == 2 && w.is_contiguous() &&
                        w.size(1) == k && w.size(0) >= kTensorBn && w.size(0) % kTensorBn == 0 &&
                        reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
                    "ds41_tensor_rows: weights must be 16-byte aligned contiguous BF16 [N, K], N % 64 == 0");
        TORCH_CHECK(shifts[i] >= -100 && shifts[i] <= 100, "ds41_tensor_rows: shift out of range");
        n[i] = w.size(0);
        scale[i] = std::ldexp(1.0f, int(shifts[i]));
        TORCH_CHECK(outs[i].device() == x.device() && outs[i].scalar_type() == at::kFloat && outs[i].is_contiguous() &&
                        outs[i].dim() == 2 && outs[i].size(0) == m && outs[i].size(1) == n[i],
                    "ds41_tensor_rows: outputs must be contiguous FP32 [M, N]");
    }
    const int64_t tiles = (n[0] + n[1]) / kTensorBn;
    TORCH_CHECK(tiles <= 65535, "ds41_tensor_rows: too many columns");
    const c10::cuda::CUDAGuard guard(x.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const uint16_t* w0 = reinterpret_cast<const uint16_t*>(weights[0].data_ptr());
    const uint16_t* w1 = weights.size() == 2 ? reinterpret_cast<const uint16_t*>(weights[1].data_ptr()) : w0;
    float* o0 = outs[0].data_ptr<float>();
    float* o1 = outs.size() == 2 ? outs[1].data_ptr<float>() : o0;
    C10_CUDA_CHECK(ds41_gate::launch_tensor_rows(xp, m, k, w0, w1, n[0], n[1], scale[0], scale[1], o0, o1, stream));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("projection", &ds41_gate_projection);
  m.def("rows", &ds41_rows_projection);
  m.def("tensor_rows", &ds41_tensor_rows);
}
