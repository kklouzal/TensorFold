// DeepSeek-V4.1 H64 attention chains at prompt rows (kernels/rotor_rope.py from PROMPT_ROWS): the query's RoPE +
// H64 basis (rope_rotate) and the attention output's inverse H64 basis + inverse RoPE + FP8 QDQ (rotate_rope_qdq),
// bit for bit the Triton kernels' results.
//
// One thread holds one 64-value block of a (row, head, 128-value group): the H64 stages never leave the block, the
// RoPE pairs (head columns 448..511 = block 7 of the head) and the 32-value QDQ groups never cross it, so the whole
// chain runs in registers. A 128-value group's two blocks are adjacent lanes; its finiteness flags (error contract)
// are combined with one shuffle. Each warp stages its 32 blocks through shared memory so that global loads and
// stores move whole 128-byte rows per 8 lanes.
//
// cs [T, 64] holds each row's RoPE cosines (0..31) and sines (32..63) as _rope_pairs reads or computes them
// (rotor_rope._rope_cs, the same Triton expression), so no libdevice transcendental runs here.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include "ds41_rotor_rope.cuh"

namespace {
using namespace ds41_rotor;

enum Load { kScalar = 0, kStaged = 1, kDirect = 2 };

// _report: latch error bit 1 and the first layer, then trap before this group's store.
__device__ __forceinline__ void report(int* status, int layer) {
    atomicOr(status, 1);
    atomicCAS(status + 1, -2, layer);
    asm volatile("trap;");
}

// Nonzero when either FP16 of the word is +-inf or NaN (exponent field 0x1F): 0x7C00 + 0x0400 reaches bit 15.
__device__ __forceinline__ unsigned nonfinite2(unsigned word) {
    return ((word & 0x7C007C00u) + 0x04000400u) & 0x80008000u;
}

__device__ __forceinline__ float low(unsigned word) { return __half2float(__ushort_as_half(word & 0xFFFFu)); }
__device__ __forceinline__ float high(unsigned word) { return __half2float(__ushort_as_half(word >> 16)); }
__device__ __forceinline__ unsigned pack(__half a, __half b) {
    return unsigned(__half_as_ushort(a)) | (unsigned(__half_as_ushort(b)) << 16);
}

// _rope_pairs on the block of head columns 448..511 (32 pairs (2k, 2k+1) in words k): a = x[2k], b = x[2k+1];
// even = a*c - b*s, odd = a*s + b*c, each rounded to FP16; INVERSE uses s' = 0 - s (Triton's unary minus).
template<bool INVERSE>
__device__ __forceinline__ void rope(unsigned (&w)[32], const float* cs) {
    #pragma unroll
    for (int k4 = 0; k4 < 8; ++k4) {
        const float4 c4 = reinterpret_cast<const float4*>(cs)[k4];
        const float4 s4 = reinterpret_cast<const float4*>(cs)[8 + k4];
        const float cv[4] = {c4.x, c4.y, c4.z, c4.w}, sv[4] = {s4.x, s4.y, s4.z, s4.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float c = cv[j], s = INVERSE ? __fsub_rn(0.0f, sv[j]) : sv[j];
            const unsigned word = w[k4 * 4 + j];
            const float a = low(word), b = high(word);
            const __half even = __float2half_rn(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
            const __half odd = __float2half_rn(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c)));
            w[k4 * 4 + j] = pack(even, odd);
        }
    }
}

template<bool OUTPUT, int LOAD, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) rotor_rows_kernel(
        const __half* __restrict__ x, const float* __restrict__ cs, const bool* __restrict__ valid,
        __half* __restrict__ out, int* status, int blocks, int heads, int64_t x_row, int64_t x_head, int64_t x_col,
        int64_t valid_stride, int layer) {
    __shared__ uint4 stage[WARPS][32][9];    // one padded 128-byte row per lane: conflict-free 16-byte phases
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int first = (blockIdx.x * WARPS + warp) * 32;
    const int q = first + lane;
    const bool inside = q < blocks;
    const int per_row = heads * 8;
    const int row = inside ? q / per_row : 0;
    const int item = inside ? q - row * per_row : 0;
    const int head = item >> 3, part = item & 7;
    const bool live = inside && valid[row * valid_stride];
    const int64_t source = row * x_row + head * x_head + int64_t(part) * 64 * x_col;
    const bool rotary = inside && part == 7;

    unsigned w[32];                          // the block's 64 FP16 values, two per word
    if constexpr (LOAD == kStaged) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int index = i * 32 + lane, block = index >> 3, chunk = index & 7;
            const bool l = __shfl_sync(0xFFFFFFFFu, int(live), block);
            const int64_t at = __shfl_sync(0xFFFFFFFFu, source, block);
            uint4 data = make_uint4(0u, 0u, 0u, 0u);
            if (l) data = reinterpret_cast<const uint4*>(x + at)[chunk];
            stage[warp][block][chunk] = data;
        }
        __syncwarp();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint4 data = stage[warp][lane][j];
            w[4 * j] = data.x, w[4 * j + 1] = data.y, w[4 * j + 2] = data.z, w[4 * j + 3] = data.w;
        }
        __syncwarp();                        // every lane read its row before the store staging reuses it
    } else if constexpr (LOAD == kDirect) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint4 data = live ? reinterpret_cast<const uint4*>(x + source)[j] : make_uint4(0u, 0u, 0u, 0u);
            w[4 * j] = data.x, w[4 * j + 1] = data.y, w[4 * j + 2] = data.z, w[4 * j + 3] = data.w;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const unsigned short a = live ? __half_as_ushort(x[source + 2 * k * x_col]) : 0;
            const unsigned short b = live ? __half_as_ushort(x[source + (2 * k + 1) * x_col]) : 0;
            w[k] = unsigned(a) | (unsigned(b) << 16);
        }
    }

    const float* row_cs = cs + int64_t(row) * 64;
    unsigned bad = 0;
    // Query: holes enter the basis as +0 (the Triton where(live, roped, 0.0)); the source check sees the roped
    // FP16 values. Output: holes were loaded as +0 (masked load) and the source check sees the input.
    if constexpr (!OUTPUT) {
        if (live && rotary) rope<false>(w, row_cs);
    }
    float v[64];
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        bad |= nonfinite2(w[k]);
        v[2 * k] = low(w[k]);
        v[2 * k + 1] = high(w[k]);
    }
    h64_basis<OUTPUT>(v);
    // Output check: an FP32 result outside FP16 or nonfinite rounds to +-inf / NaN, so the FP16 test covers both.
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        w[k] = pack(__float2half_rn(v[2 * k]), __float2half_rn(v[2 * k + 1]));
        bad |= nonfinite2(w[k]);
    }
    bad |= __shfl_xor_sync(0xFFFFFFFFu, bad, 1);
    if (bad) report(status, layer);
    if constexpr (OUTPUT) {
        if (rotary) rope<true>(w, row_cs);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            float amax = fabsf(low(w[16 * g]));
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (k) amax = fmaxf(amax, fabsf(low(w[16 * g + k])));
                amax = fmaxf(amax, fabsf(high(w[16 * g + k])));
            }
            const float scale = qdq_scale(amax), inverse = qdq_inverse(scale);
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const unsigned word = w[16 * g + k];
                w[16 * g + k] = pack(qdq_value(low(word), scale, inverse), qdq_value(high(word), scale, inverse));
            }
        }
    }

    uint4* target = reinterpret_cast<uint4*>(out);
    if constexpr (LOAD == kDirect) {
        if (inside) {
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                target[int64_t(q) * 8 + j] = make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) stage[warp][lane][j] = make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int index = i * 32 + lane, block = index >> 3, chunk = index & 7;
            if (first + block < blocks) target[int64_t(first + block) * 8 + chunk] = stage[warp][block][chunk];
        }
    }
}

template<bool OUTPUT, int LOAD, int WARPS>
void launch(const at::Tensor& x, const at::Tensor& cs, const at::Tensor& valid, at::Tensor& out,
            at::Tensor& status, int blocks, int64_t layer, cudaStream_t stream) {
    const int threads = WARPS * 32;
    rotor_rows_kernel<OUTPUT, LOAD, WARPS><<<(blocks + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<const __half*>(x.data_ptr()), cs.data_ptr<float>(), valid.data_ptr<bool>(),
        static_cast<__half*>(out.data_ptr()), status.data_ptr<int>(), blocks, int(x.size(1)), x.stride(0),
        x.stride(1), x.stride(2), valid.stride(0), int(layer));
}
}  // namespace

// x FP16 [T, H, 512] (any strides), cs FP32 [T, 64] contiguous, valid bool [>= T], out contiguous FP16 [T, H, 512],
// status int32 [2]. load: 1 staged (needs 16-byte rows: unit column stride, 8-value-aligned strides and base),
// 2 direct (same), 0 scalar (any strides); warps per CTA 4 or 8.
void ds41_rotor_rows(const at::Tensor& x, const at::Tensor& cs, const at::Tensor& valid, at::Tensor out,
                     at::Tensor status, bool output, int64_t layer, int64_t load, int64_t warps) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 3 && x.size(2) == 512 && x.size(1) >= 1,
                "ds41_rotor_rows: x must be CUDA FP16 [T, H, 512]");
    const int64_t rows = x.size(0), blocks = rows * x.size(1) * 8;
    TORCH_CHECK(blocks <= INT_MAX, "ds41_rotor_rows: too many rows");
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
    TORCH_CHECK((load == kScalar || load == kStaged || load == kDirect) && (warps == 4 || warps == 8),
                "ds41_rotor_rows: unknown launch");
    if (!blocks) return;
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto by_load = [&](auto selected_output) {
        constexpr bool O = decltype(selected_output)::value;
        const auto by_warps = [&](auto selected_load) {
            constexpr int L = decltype(selected_load)::value;
            if (warps == 4) launch<O, L, 4>(x, cs, valid, out, status, int(blocks), layer, stream);
            else launch<O, L, 8>(x, cs, valid, out, status, int(blocks), layer, stream);
        };
        if (load == kStaged) by_warps(std::integral_constant<int, kStaged>{});
        else if (load == kDirect) by_warps(std::integral_constant<int, kDirect>{});
        else by_warps(std::integral_constant<int, kScalar>{});
    };
    if (output) by_load(std::true_type{}); else by_load(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
