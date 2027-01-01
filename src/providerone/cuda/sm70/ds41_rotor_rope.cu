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
//
// turn_kernel is the RoPE without the basis, for what stays in the model's own coordinates: a prompt's window rows on their
// way to the packing, and the query, the window operand and the output of a cold prompt's attention. Bit for bit
// quant_rope.apply_rope and rope_qdq.rope_qdq (FP8, groups of 32).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
#include "ds41_rotor_rope.cuh"
#include "ds41_rotor_rope_launch.h"

// The system call behind assert() (PTX Writer's Guide to Interoperability), also where NDEBUG takes assert() away.
extern "C" __host__ __device__ void __assertfail(const char* message, const char* file, unsigned line, const char* function,
                                                 size_t char_size);

namespace {
using namespace ds41_rotor;

// Warps per CTA (WARPS, ds41_rotor_rope_launch.h). rotor-prompt call 1 (one V100, 185 W, CUDA graphs, 256..8192 rows):
// 4 warps within -2..+3% of 8 (8 faster at 256 and 2048..8192 rows for the query, mixed for the output); per-thread
// 128-byte loads/stores without the warp staging were 1.3-1.6x slower.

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

// _rope_pairs on one pair (a, b) = (x[2k], x[2k+1]): even = a*c - b*s, odd = a*s + b*c, each rounded to FP16; INVERSE uses
// s' = 0 - s (Triton's unary minus).
template<bool INVERSE>
__device__ __forceinline__ unsigned turned(unsigned word, float c, float sine) {
    const float s = INVERSE ? __fsub_rn(0.0f, sine) : sine, a = low(word), b = high(word);
    return pack(__float2half_rn(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s))),
                __float2half_rn(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c))));
}

// The block of head columns 448..511 turned, whose word k is pair k.
template<bool INVERSE>
__device__ __forceinline__ void rope(unsigned (&w)[32], const float* cs) {
    #pragma unroll
    for (int k4 = 0; k4 < 8; ++k4) {
        const float4 c4 = reinterpret_cast<const float4*>(cs)[k4];
        const float4 s4 = reinterpret_cast<const float4*>(cs)[8 + k4];
        const float cv[4] = {c4.x, c4.y, c4.z, c4.w}, sv[4] = {s4.x, s4.y, s4.z, s4.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) w[k4 * 4 + j] = turned<INVERSE>(w[k4 * 4 + j], cv[j], sv[j]);
    }
}

template<bool OUTPUT, int LOAD>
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
    #pragma unroll
    for (int j = 0; j < 8; ++j) stage[warp][lane][j] = make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int index = i * 32 + lane, block = index >> 3, chunk = index & 7;
        if (first + block < blocks) target[int64_t(first + block) * 8 + chunk] = stage[warp][block][chunk];
    }
}

// ---- without the basis

// FP8 of a lane's four values, in groups of 32 (eight lanes) at one scale.
__device__ __forceinline__ uint2 quantized(uint2 v) {
    float amax = fmaxf(fmaxf(fabsf(low(v.x)), fabsf(high(v.x))), fmaxf(fabsf(low(v.y)), fabsf(high(v.y))));
    #pragma unroll
    for (int bit = 4; bit; bit >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, bit));
    const float scale = qdq_scale(amax), inverse = qdq_inverse(scale);
    return make_uint2(pack(qdq_value(low(v.x), scale, inverse), qdq_value(high(v.x), scale, inverse)),
                      pack(qdq_value(low(v.y), scale, inverse), qdq_value(high(v.y), scale, inverse)));
}

// One CTA per (row, head), one thread per four of its 512 values. Forward: out = the turned values, and if asked for `fp8` =
// their FP8. BACK: out = the FP8 of the values turned back. A value that is not finite, turned or before it is turned back,
// ends the kernel as an assertion, whose message names the layer in the place of the line.
template<bool BACK>
__global__ void __launch_bounds__(TURN_THREADS) turn_kernel(const uint2* x, const float2* cs, const bool* valid, uint2* out,
                                                           uint2* fp8, int heads, int layer) {
    const int column = threadIdx.x, row = blockIdx.x / heads, pairs = column - (TURN_THREADS - 16);
    const int64_t at = int64_t(blockIdx.x) * TURN_THREADS + column;
    float2 c = make_float2(1.0f, 1.0f), s = make_float2(0.0f, 0.0f);
    if (pairs >= 0) c = cs[int64_t(row) * 32 + pairs], s = cs[int64_t(row) * 32 + 16 + pairs];
    uint2 v = x[at];
    if (!valid[row]) v = make_uint2(0u, 0u);
    const auto turn = [&] {
        if (pairs >= 0) v = make_uint2(turned<BACK>(v.x, c.x, s.x), turned<BACK>(v.y, c.y, s.y));
    };
    if constexpr (!BACK) turn();
    if (nonfinite2(v.x) | nonfinite2(v.y))
        __assertfail(BACK ? "finite attention output" : heads == 1 ? "finite window row" : "finite attention query",
                     "DeepSeek layer", layer, "turn_kernel", sizeof(char));
    if constexpr (BACK) turn();
    out[at] = BACK ? quantized(v) : v;
    if (!BACK && fp8) fp8[at] = quantized(v);
}

template<bool OUTPUT, int LOAD>
void launch(const __half* x, const float* cs, const bool* valid, __half* out, int* status, int blocks, int heads,
            int64_t x_row, int64_t x_head, int64_t x_col, int64_t valid_stride, int layer, cudaStream_t stream) {
    const int threads = WARPS * 32;
    rotor_rows_kernel<OUTPUT, LOAD><<<(blocks + threads - 1) / threads, threads, 0, stream>>>(
        x, cs, valid, out, status, blocks, heads, x_row, x_head, x_col, valid_stride, layer);
}
}  // namespace

cudaError_t ds41_rotor::rows_launch(bool output, int load, const __half* x, const float* cs, const bool* valid,
                                    __half* out, int* status, int blocks, int heads, int64_t x_row, int64_t x_head,
                                    int64_t x_col, int64_t valid_stride, int layer, cudaStream_t stream) {
    const auto by_output = [&](auto selected_output) {
        constexpr bool O = decltype(selected_output)::value;
        if (load == kStaged) launch<O, kStaged>(x, cs, valid, out, status, blocks, heads, x_row, x_head, x_col,
                                                valid_stride, layer, stream);
        else launch<O, kScalar>(x, cs, valid, out, status, blocks, heads, x_row, x_head, x_col, valid_stride, layer,
                                stream);
    };
    if (output) by_output(std::true_type{}); else by_output(std::false_type{});
    return cudaGetLastError();
}

cudaError_t ds41_rotor::turn_launch(bool back, const __half* x, const float* cs, const bool* valid, __half* out, __half* fp8,
                                    int rows, int heads, int layer, cudaStream_t stream) {
    (back ? turn_kernel<true> : turn_kernel<false>)<<<rows * heads, TURN_THREADS, 0, stream>>>(
        reinterpret_cast<const uint2*>(x), reinterpret_cast<const float2*>(cs), valid, reinterpret_cast<uint2*>(out),
        reinterpret_cast<uint2*>(fp8), heads, layer);
    return cudaGetLastError();
}
