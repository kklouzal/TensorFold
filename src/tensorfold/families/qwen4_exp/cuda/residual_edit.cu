// Rank-1 residual projection, in place, row by row: y <- y - s * u * (u . y) (residual_edit.py).
// One block per row; the dot product accumulates in FP32 in a fixed order (thread stride, then a fixed shuffle
// tree), so a row's bits never depend on the other rows of the launch. Allocation-free and capturable.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <climits>

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float widen(float v) { return v; }
__device__ __forceinline__ float widen(__half v) { return __half2float(v); }
__device__ __forceinline__ float widen(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T> __device__ __forceinline__ T narrow(float v);
template <> __device__ __forceinline__ float narrow<float>(float v) { return v; }
template <> __device__ __forceinline__ __half narrow<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 narrow<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <typename T>
__global__ void __launch_bounds__(kThreads) project_rows(T* __restrict__ y, int64_t stride,
                                                         const float* __restrict__ u, int width, float scale) {
    T* row = y + static_cast<int64_t>(blockIdx.x) * stride;
    float acc = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) acc = __fadd_rn(acc, __fmul_rn(widen(row[i]), u[i]));
    for (int offset = 16; offset; offset >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, offset));
    __shared__ float warps[kThreads / 32];
    __shared__ float coefficient;
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        float total = threadIdx.x < kThreads / 32 ? warps[threadIdx.x] : 0.f;
        for (int offset = 16; offset; offset >>= 1)
            total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, offset));
        if (threadIdx.x == 0) coefficient = __fmul_rn(scale, total);
    }
    __syncthreads();
    const float c = coefficient;
    for (int i = threadIdx.x; i < width; i += kThreads)
        row[i] = narrow<T>(__fsub_rn(widen(row[i]), __fmul_rn(c, u[i])));
}

template <typename T>
void launch(at::Tensor& y, const at::Tensor& u, float scale, cudaStream_t stream) {
    project_rows<T><<<static_cast<unsigned>(y.size(0)), kThreads, 0, stream>>>(
        reinterpret_cast<T*>(y.data_ptr()), y.stride(0), u.data_ptr<float>(), static_cast<int>(y.size(1)), scale);
}

}  // namespace

// y: CUDA F32/F16/BF16 [rows, width] with unit column stride and non-overlapping rows (row stride >= width);
// u: contiguous F32 [width] on y's device.
void project(at::Tensor y, const at::Tensor& u, double scale) {
    TORCH_CHECK(y.is_cuda() && y.dim() == 2 && y.stride(1) == 1, "residual_edit.project: y must be a CUDA [rows, width] "
                "tensor with unit column stride");
    TORCH_CHECK(y.size(0) <= INT_MAX && y.size(1) <= INT_MAX && (y.size(0) <= 1 || y.stride(0) >= y.size(1)),
                "residual_edit.project: rows must not overlap and must fit the launch");
    TORCH_CHECK(u.device() == y.device() && u.scalar_type() == at::kFloat && u.dim() == 1 && u.is_contiguous() &&
                u.size(0) == y.size(1), "residual_edit.project: u must be contiguous F32 [width] on y's device");
    if (y.size(0) == 0 || y.size(1) == 0) return;
    const c10::cuda::CUDAGuard guard(y.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const float s = static_cast<float>(scale);
    switch (y.scalar_type()) {
        case at::kFloat: launch<float>(y, u, s, stream); break;
        case at::kHalf: launch<__half>(y, u, s, stream); break;
        case at::kBFloat16: launch<__nv_bfloat16>(y, u, s, stream); break;
        default: TORCH_CHECK(false, "residual_edit.project: y must be F32, F16 or BF16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("project", &project);
}
