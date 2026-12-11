// Match the pinned Torch512 medium radix path, not its small-sort NaN
// comparator. Signed zeros tie; other FP32 payloads retain radix ordering.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_radix_sort.cuh>
#include <cuda_runtime.h>
#include <cstdint>
#include <cuda_fp16.h>
#include <math_constants.h>

namespace {
__device__ __forceinline__ uint32_t selection_key(float value) {
    uint32_t bits = __float_as_uint(value);
    const uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude == 0) bits = 0;
    return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
}

// EXPERTS = 128 x ITEMS (Flash Next 512, Qwen4-35B-A3B 256): one 128-thread CTA per row. Torch's stable
// argsort of 256 or 512 FP32 values takes the same radixSortKVInPlace path, so one body serves both.
template <int ITEMS>
__device__ __forceinline__ void select_body(const float* logits, int64_t stride, int64_t* indices, int count) {
    using Sort = cub::BlockRadixSort<uint32_t, 128, ITEMS, uint32_t>;
    __shared__ typename Sort::TempStorage storage;
    uint32_t keys[ITEMS], ids[ITEMS];
    #pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
        const uint32_t index = threadIdx.x * ITEMS + item;
        const float value = logits[int64_t(blockIdx.x) * stride + index];
        keys[item] = selection_key(value);
        ids[item] = index;
    }
    // CUB BlockRadixSort is stable: the original blocked order is ascending ID.
    // Retaining IDs as values avoids sorting another 32 tie-break bits.
    Sort(storage).SortDescending(keys, ids);
    #pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
        const int slot = threadIdx.x * ITEMS + item;
        if (slot < count)
            indices[int64_t(blockIdx.x) * count + slot] = ids[item];
    }
}

__global__ void select512(const float* logits, int64_t stride, int64_t* indices, int count) {
    select_body<4>(logits, stride, indices, count);
}

__global__ void select256(const float* logits, int64_t stride, int64_t* indices, int count) {
    select_body<2>(logits, stride, indices, count);
}

template <int ITEMS>
__device__ __forceinline__ void route_body(const float* logits, int64_t stride, int* picks,
                                           float* weights, int count, int warp_width) {
    constexpr int EXPERTS = 128 * ITEMS;
    using Sort = cub::BlockRadixSort<uint32_t, 128, ITEMS, uint32_t>;
    __shared__ typename Sort::TempStorage storage;
    __shared__ float selected[32];
    uint32_t keys[ITEMS], ids[ITEMS];
    const int row = blockIdx.x, slots = count + 1;
    #pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
        const uint32_t index = threadIdx.x * ITEMS + item;
        const float value = logits[int64_t(row) * stride + index];
        keys[item] = selection_key(value);
        ids[item] = index;
    }
    Sort(storage).SortDescending(keys, ids);
    #pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
        const int slot = threadIdx.x * ITEMS + item;
        if (slot < count) {
            picks[int64_t(row) * slots + slot] = ids[item];
            selected[slot] = logits[int64_t(row) * stride + ids[item]];
        }
    }
    __syncthreads();
    if (threadIdx.x < warp_width) {
        const int lane = threadIdx.x;
        const unsigned mask = warp_width == 32 ? 0xffffffffu : (1u << warp_width) - 1u;
        const float value = lane < count ? selected[lane] : -CUDART_INF_F;
        float maximum = value;
        for (int offset = warp_width / 2; offset; offset /= 2) {
            const float other = __shfl_xor_sync(mask, maximum, offset, warp_width);
            maximum = maximum < other ? other : maximum;
        }
        const float numerator = expf(value - maximum);
        // Pinned PersistentSoftmax initializes its accumulator before adding
        // the one exp element/lane; retain that operation for exceptional bits.
        float sum = 0.0f;
        sum += numerator;
        for (int offset = warp_width / 2; offset; offset /= 2)
            sum += __shfl_xor_sync(mask, sum, offset, warp_width);
        if (lane < count)
            weights[int64_t(row) * slots + lane] = __half2float(__float2half_rn(numerator / sum));
    }
    if (threadIdx.x == 0) {
        const float shared = __half2float(__float2half_rn(logits[int64_t(row) * stride + EXPERTS]));
        const float gate = 1.0f / (1.0f + expf(-shared));
        picks[int64_t(row) * slots + count] = EXPERTS;
        weights[int64_t(row) * slots + count] = __half2float(__float2half_rn(gate));
    }
}

__global__ void route512(const float* logits, int64_t stride, int* picks,
                         float* weights, int count, int warp_width) {
    route_body<4>(logits, stride, picks, weights, count, warp_width);
}

__global__ void route256(const float* logits, int64_t stride, int* picks,
                         float* weights, int count, int warp_width) {
    route_body<2>(logits, stride, picks, weights, count, warp_width);
}
}  // namespace

void routing_prepare_route_cuda() {
    cudaFuncAttributes attributes;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, route512));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, route256));
}

void routing_select_cuda(const at::Tensor& logits, at::Tensor& indices, int experts) {
    if (!logits.size(0)) return;
    (experts == 256 ? select256 : select512)<<<logits.size(0), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        logits.data_ptr<float>(), logits.stride(0), indices.data_ptr<int64_t>(), indices.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void routing_route_cuda(const at::Tensor& logits, at::Tensor& picks, at::Tensor& weights, int experts) {
    if (!logits.size(0)) return;
    const int count = picks.size(1) - 1;
    int width = 1;
    while (width < count) width *= 2;
    (experts == 256 ? route256 : route512)<<<logits.size(0), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        logits.data_ptr<float>(), logits.stride(0), picks.data_ptr<int>(), weights.data_ptr<float>(), count, width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// Match the qualified pinned cuBLAS serial GEMV: sixteen lanes/output, five K512
// tiles, then a left-fold of the sixteen lane totals. Each CTA serves
// LOGIT_EXPERTS outputs and NR (<= 8) consecutive rows with one register copy
// of its weight tile, so the FP32 weights are read once per row group instead
// of once per row; the rows' independent FMA chains interleave. The next tile's
// weights and inputs are loaded into registers while the current tile's FMAs
// run (inputs double-buffered in shared memory). Every row's operation sequence
// is the serial one and does not depend on the call's row count or the CTA shape.
// Calls of at most LOGIT_FEW_ROWS rows use 4 outputs/CTA (more CTAs in flight); larger calls 8.
// Geometries: Flash Next 513 outputs x K 2560 (five tiles; the qualified cuBLAS-identical arithmetic) and
// Qwen4-35B-A3B 257 x 2048 (four tiles; the same per-row serial order, which differs from cuBLAS's split-K
// GEMV at that shape but keeps every row independent of the call's row count).
constexpr int LOGIT_FEW_ROWS = 20;
template <int NR, int LOGIT_EXPERTS, int LOGIT_OUTPUTS = 513, int TILES = 5>
__global__ void __launch_bounds__(LOGIT_EXPERTS * 16) serial_logits(const __half* x, const float* weight, float* output,
                                                               int64_t input_stride, int first_row) {
    constexpr int LOGIT_THREADS = LOGIT_EXPERTS * 16, XS = 512 / LOGIT_THREADS;  // input values per thread, row and tile
    __shared__ float input[2][NR][512];
    __shared__ float partial[NR][LOGIT_THREADS];
    const int thread = threadIdx.x, lane = thread & 15, group = thread >> 4;
    const int expert = blockIdx.x * LOGIT_EXPERTS + group;
    const bool active = expert < LOGIT_OUTPUTS;
    const int first = first_row + blockIdx.y * NR;
    const float* row_weight = weight + int64_t(active ? expert : 0) * (TILES * 512) + lane;
    float total[NR], w[32], next_w[32];
    __half next_x[NR][XS];
    #pragma unroll
    for (int r = 0; r < NR; ++r) total[r] = 0.0f;
    auto load = [&](int tile) {
        #pragma unroll
        for (int step = 0; step < 32; ++step) next_w[step] = active ? row_weight[tile + step * 16] : 0.0f;
        #pragma unroll
        for (int r = 0; r < NR; ++r)
            #pragma unroll
            for (int i = 0; i < XS; ++i) next_x[r][i] = x[int64_t(first + r) * input_stride + tile + thread + i * LOGIT_THREADS];
    };
    auto stage = [&](int buffer) {
        #pragma unroll
        for (int r = 0; r < NR; ++r)
            #pragma unroll
            for (int i = 0; i < XS; ++i) {
                float scaled;
                asm volatile("mul.rn.f32 %0, %1, 0f3f800000;" : "=f"(scaled) : "f"(__half2float(next_x[r][i])));
                input[buffer][r][thread + i * LOGIT_THREADS] = scaled;
            }
        #pragma unroll
        for (int step = 0; step < 32; ++step) w[step] = next_w[step];
    };
    load(0);
    stage(0);
    __syncthreads();
    #pragma unroll 1
    for (int tile = 0; tile < TILES; ++tile) {
        const int buffer = tile & 1;
        if (tile < TILES - 1) load((tile + 1) * 512);
        float value[NR];
        #pragma unroll
        for (int r = 0; r < NR; ++r) value[r] = 0.0f;
        #pragma unroll
        for (int step = 0; step < 32; ++step) {
            #pragma unroll
            for (int r = 0; r < NR; ++r) value[r] = __fmaf_rn(w[step], input[buffer][r][lane + step * 16], value[r]);
        }
        #pragma unroll
        for (int r = 0; r < NR; ++r) total[r] = __fadd_rn(total[r], value[r]);
        // input[buffer ^ 1] was last read by the previous tile, before the barrier that ended it.
        if (tile < TILES - 1) stage(buffer ^ 1);
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r) partial[r][thread] = total[r];
    __syncthreads();
    if (lane == 0 && active) {
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            float value = partial[r][group * 16];
            #pragma unroll
            for (int part = 1; part < 16; ++part)
                value = __fadd_rn(value, partial[r][group * 16 + part]);
            output[int64_t(first + r) * LOGIT_OUTPUTS + expert] = value;
        }
    }
}

template <int NR, int OUTPUTS, int TILES>
void launch_logits(const __half* x, const float* weight, float* output, int64_t stride, int first, int groups,
                   bool few, cudaStream_t stream) {
    if (few) serial_logits<NR, 4, OUTPUTS, TILES><<<dim3((OUTPUTS + 3) / 4, groups), 64, 0, stream>>>(
        x, weight, output, stride, first);
    else serial_logits<NR, 8, OUTPUTS, TILES><<<dim3((OUTPUTS + 7) / 8, groups), 128, 0, stream>>>(
        x, weight, output, stride, first);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int OUTPUTS, int TILES>
void launch_rows(const __half* x, const float* weight, float* output, int64_t stride, int first, int rows,
                 int groups, bool few, cudaStream_t stream) {
    switch (rows) {
        case 1: return launch_logits<1, OUTPUTS, TILES>(x, weight, output, stride, first, groups, few, stream);
        case 2: return launch_logits<2, OUTPUTS, TILES>(x, weight, output, stride, first, groups, few, stream);
        case 3: return launch_logits<3, OUTPUTS, TILES>(x, weight, output, stride, first, groups, few, stream);
        case 4: return launch_logits<4, OUTPUTS, TILES>(x, weight, output, stride, first, groups, few, stream);
        case 5: return launch_logits<5, OUTPUTS, TILES>(x, weight, output, stride, first, groups, few, stream);
        case 6: return launch_logits<6, OUTPUTS, TILES>(x, weight, output, stride, first, groups, few, stream);
        case 7: return launch_logits<7, OUTPUTS, TILES>(x, weight, output, stride, first, groups, few, stream);
        default: return launch_logits<8, OUTPUTS, TILES>(x, weight, output, stride, first, groups, few, stream);
    }
}
}  // namespace

void routing_logits_cuda(const at::Tensor& x, const at::Tensor& weight, at::Tensor& output) {
    const int rows = int(x.size(0));
    if (!rows) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    const auto* input = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    // Up to eight rows: one launch; more: groups of eight, then one launch for the remainder.
    const int full = rows > 8 ? rows / 8 : 0, rest = rows - 8 * full;
    const bool few = rows <= LOGIT_FEW_ROWS;
    const auto launch = weight.size(0) == 257 ? launch_rows<257, 4> : launch_rows<513, 5>;
    if (full) launch(input, weight.data_ptr<float>(), output.data_ptr<float>(), x.stride(0), 0, 8, full, few, stream);
    if (rest) launch(input, weight.data_ptr<float>(), output.data_ptr<float>(), x.stride(0), 8 * full, rest, 1,
                     few, stream);
}

