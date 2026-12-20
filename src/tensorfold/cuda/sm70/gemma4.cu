// Gemma 4 SM70 (Volta) kernels: W4A16 NVFP4 GEMV, BF16 GEMV, routing, fused norm tails,
// q/k/v norm + RoPE + KV write, WMMA split-key flash attention. Profile gemma4-sm70-w4a16-v1.
//
// Numerical contract: original E2M1 codes and E4M3 block scales are decoded exactly (bit placement into
// FP16, see decode8); every 16-element group dot product accumulates in FP32 and is scaled once by its
// block scale, then by the projection's FP32 per-output-row multiplier (1 / weight_global_scale).
// Activations into decode GEMVs are FP32; tensor-core attention uses FP16 Q/K/V/P with FP32 accumulation.
// GEMV/norm/routing reductions have a fixed order that does not depend on the number of rows in a call.
// Calls with more than one row tile (MAXM rows) run tiles on grid.y with the same per-row arithmetic.
// Attention runs per segment (one stream's consecutive rows, its own KV slot and start position) and depends on
// the segment shape: 64-key chunks when the launch's segments have rows x local heads <= 16 (one 16-row tile),
// else 256-key chunks, and the caller's split count. Target decode/verify segments of <= 8 rows (2 local heads)
// therefore share serial-decode arithmetic; wider verify blocks and prompt forwards do not. KV slots are
// addressed through per-layer device pointer tables indexed by slot (int64 addresses).
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cstdint>
#include <cmath>
#include "rotorquant_q4.cuh"

namespace g4 {

using namespace nvcuda;

constexpr int WARPS = 8;  // 256-thread blocks for the GEMV family (i8_rows: I8_WARPS)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Four packed bytes (eight E2M1 codes, low nibble first) -> eight floats equal to E2M1 * 2^-14.
__device__ __forceinline__ void decode8(uint32_t v, float* f) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t u = v >> (8 * i);
        uint32_t w = ((u & 0x7u) << 9) | ((u & 0x8u) << 12) | ((u & 0x70u) << 21) | ((u & 0x80u) << 24);
        const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&w));
        f[2 * i] = g.x;
        f[2 * i + 1] = g.y;
    }
}

// E4M3 byte (finite encodings only; validated at load) -> value * 2^14 (pairs with decode8's 2^-14).
__device__ __forceinline__ float scale_e4m3(uint32_t s) {
    const unsigned short bits = (unsigned short)(((s & 0x80u) << 8) | ((s & 0x7fu) << 7));
    return __half2float(__ushort_as_half(bits)) * 4194304.0f;  // e4m3 * 2^-8 * 2^22
}

__device__ __forceinline__ float bf16f(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T> __device__ __forceinline__ T cast_out(float v);
template <> __device__ __forceinline__ float cast_out<float>(float v) { return v; }
template <> __device__ __forceinline__ half cast_out<half>(float v) { return __float2half_rn(v); }

__device__ __forceinline__ float gelu_tanh(float g) {
    const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    return 0.5f * g * (1.0f + tanhf(inner));
}

// ---------------------------------------------------------------------------------------------- W4 GEMV
// Lanes split into 32 / L subgroups; a subgroup owns P physical weight rows and strides their 16-element groups
// by L, so every activation load is reused across the P rows it multiplies. L depends only on the matrix shape, never
// on the number of activation rows M; each output's arithmetic depends on L alone (not on P or the row tile), so each
// row's result is row-count invariant.
template <int L>
__device__ __forceinline__ float sub_sum(float v) {
#pragma unroll
    for (int o = L / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One 16-value group g of P rows: acc[p][m] += scale * dot(x[m, 16g:16g+16], E2M1 codes); weights(p, w, s) gives
// row p's codes and scale byte.
template <int MAXM, int P, class Weights>
__device__ __forceinline__ void w4_group(const float* __restrict__ x, int64_t ldx, int M, int g, Weights weights,
        float (&acc)[P][MAXM]) {
    float f[P][16], sc[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        uint2 w;
        uint8_t s;
        weights(p, w, s);
        sc[p] = scale_e4m3(s);
        decode8(w.x, f[p]);
        decode8(w.y, f[p] + 8);
    }
#pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        if (MAXM == 5 || m < M) {
            const float4* xp = reinterpret_cast<const float4*>(x + m * ldx + g * 16);
            float4 a[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) a[q] = __ldg(xp + q);
#pragma unroll
            for (int p = 0; p < P; ++p) {
                float d = 0.f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    d = fmaf(a[q].x, f[p][4 * q], d);
                    d = fmaf(a[q].y, f[p][4 * q + 1], d);
                    d = fmaf(a[q].z, f[p][4 * q + 2], d);
                    d = fmaf(a[q].w, f[p][4 * q + 3], d);
                }
                acc[p][m] = fmaf(d, sc[p], acc[p][m]);
            }
        }
    }
}

// U > 1 issues the weight loads of U consecutive groups of a lane before the first is used: one memory latency
// per U groups for launches too small to hide it with other warps. Groups still accumulate in ascending order with
// the same arithmetic, so every U gives the same bits.
template <int MAXM, int P, int L, int U>
__device__ __forceinline__ void w4_dot(const float* __restrict__ x, int64_t ldx, int M,
        const uint8_t* const (&codes)[P], const uint8_t* const (&scales)[P], int groups, int sl,
        float (&acc)[P][MAXM]) {
#pragma unroll
    for (int p = 0; p < P; ++p)
#pragma unroll
        for (int m = 0; m < MAXM; ++m) acc[p][m] = 0.f;
    if constexpr (U == 1) {
        for (int g = sl; g < groups; g += L)
            w4_group<MAXM, P>(x, ldx, M, g, [&](int p, uint2& w, uint8_t& s) {
                w = __ldg(reinterpret_cast<const uint2*>(codes[p]) + g);
                s = __ldg(scales[p] + g);
            }, acc);
    } else {
        for (int g0 = sl; g0 < groups; g0 += U * L) {
            uint2 wb[U][P];
            uint8_t sb[U][P];
#pragma unroll
            for (int u = 0; u < U; ++u)
                if (u == 0 || g0 + u * L < groups) {
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        wb[u][p] = __ldg(reinterpret_cast<const uint2*>(codes[p]) + g0 + u * L);
                        sb[u][p] = __ldg(scales[p] + g0 + u * L);
                    }
                }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (u > 0 && g0 + u * L >= groups) break;
                w4_group<MAXM, P>(x, ldx, M, g0 + u * L, [&](int p, uint2& w, uint8_t& s) {
                    w = wb[u][p];
                    s = sb[u][p];
                }, acc);
            }
        }
    }
}

// out[m, n] = rowmul[n] * sum_g scale[n,g] * dot(x[m, 16g:16g+16], E2M1[n, 16g:16g+16]), m < M <= MAXM.
// GEGLU: output n reads gate row n and up row n + N and writes gelu_tanh(gate) * up.
// A subgroup owns R outputs (P = R or 2R physical rows).
template <int MAXM, bool GEGLU, int R, int L, int U>
__global__ void __launch_bounds__(256) w4_rows(const float* __restrict__ x, int64_t ldx, int M,
        const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, const float* __restrict__ rowmul,
        int N, int K, float* __restrict__ out, int64_t ldo) {
    constexpr int SUBS = 32 / L, P = GEGLU ? 2 * R : R;
    const int m0 = blockIdx.y * MAXM;     // row tile
    x += m0 * ldx;
    out += m0 * ldo;
    M -= m0;
    const int lane = threadIdx.x & 31, sl = lane % L;
    const int n0 = ((blockIdx.x * WARPS + (threadIdx.x >> 5)) * SUBS + lane / L) * R;
    // No early exit: half-warp subgroups share shuffles. Out-of-range outputs read row N - 1 and store nothing.
    const int groups = K >> 4;
    const uint8_t* cr[P];
    const uint8_t* sr[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int n = min(n0 + (GEGLU ? p % R : p), N - 1) + (GEGLU && p >= R ? N : 0);
        cr[p] = codes + (int64_t)n * (K >> 1);
        sr[p] = scales + (int64_t)n * groups;
    }
    float acc[P][MAXM];
    w4_dot<MAXM, P, L, U>(x, ldx, M, cr, sr, groups, sl, acc);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int n = n0 + r;
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (MAXM == 5 || m < M) {
                float v0 = sub_sum<L>(acc[r][m]);
                if (GEGLU) {
                    const float v1 = sub_sum<L>(acc[r + R][m]);
                    if (n < N) v0 = gelu_tanh(v0 * __ldg(rowmul + n)) * (v1 * __ldg(rowmul + n + N));
                } else if (n < N) {
                    v0 *= __ldg(rowmul + n);
                }
                if (sl == 0 && n < N) out[m * ldo + n] = v0;
            }
        }
    }
}

// Expert gate/up GEGLU over (row, slot) pairs: act[p, j] for local expert local[p] (>= 0), zeros skipped.
// Weights are stacked per local expert: codes [E, 2W, K/2], scales [E, 2W, K/16], rowmul [E, 2W].
template <int R, int U>
__global__ void __launch_bounds__(256) w4_expert_gateup(const float* __restrict__ x, int64_t ldx, int slots,
        const int* __restrict__ local, const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
        const float* __restrict__ rowmul, int W, int K, float* __restrict__ act) {
    const int pair = blockIdx.y;
    const int e = local[pair];
    if (e < 0) return;
    const int lane = threadIdx.x & 31;
    const int j0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R;
    if (j0 >= W) return;
    const int groups = K >> 4;
    const int64_t base = (int64_t)e * 2 * W;
    const uint8_t* cr[2 * R];
    const uint8_t* sr[2 * R];
#pragma unroll
    for (int p = 0; p < 2 * R; ++p) {
        const int64_t row = base + min(j0 + p % R, W - 1) + (p >= R ? W : 0);
        cr[p] = codes + row * (K >> 1);
        sr[p] = scales + row * groups;
    }
    float acc[2 * R][1];
    w4_dot<1, 2 * R, 32, U>(x + (pair / slots) * ldx, ldx, 1, cr, sr, groups, lane, acc);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int j = j0 + r;
        const float g = sub_sum<32>(acc[r][0]), u = sub_sum<32>(acc[r + R][0]);
        if (lane == 0 && j < W)
            act[(int64_t)pair * W + j] = gelu_tanh(g * __ldg(rowmul + base + j)) * (u * __ldg(rowmul + base + j + W));
    }
}

// Expert down with the routing combine: out[m, n] = sum_s weight[m,s] * down_e(act[m*S+s])[n], slots in
// ascending order, non-local slots skipped. Down weights: codes [E, N, W/2], scales [E, N, W/16], rowmul [E, N].
// Half-warps own one output each (W / 16 <= 16 groups).
__global__ void __launch_bounds__(256) w4_expert_down(const float* __restrict__ act, int slots,
        const int* __restrict__ local, const float* __restrict__ weight, const uint8_t* __restrict__ codes,
        const uint8_t* __restrict__ scales, const float* __restrict__ rowmul, int N, int W,
        float* __restrict__ out, int64_t ldo) {
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31, sl = lane & 15;
    const int out_n = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * 2 + (lane >> 4);
    const int n = min(out_n, N - 1);      // both half-warps stay converged for the shuffles
    const int groups = W >> 4;
    float total = 0.f;
    for (int s = 0; s < slots; ++s) {
        const int pair = m * slots + s;
        const int e = local[pair];
        if (e < 0) continue;
        const int64_t row = (int64_t)e * N + n;
        const uint8_t* cr[1] = {codes + row * (W >> 1)};
        const uint8_t* sr[1] = {scales + row * groups};
        float acc[1][1];
        w4_dot<1, 1, 16, 1>(act + (int64_t)pair * W, W, 1, cr, sr, groups, sl, acc);
        total = fmaf(__ldg(weight + pair), sub_sum<16>(acc[0][0]) * __ldg(rowmul + row), total);
    }
    if (sl == 0 && out_n < N) out[m * ldo + out_n] = total;
}

// Exact FP16 weights e2m1 * e4m3 (rowmul applied by the caller's GEMM epilogue): out[N, K] half.
template <bool VECTOR_STORE>
__global__ void w4_dequant(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int64_t N, int K,
                           half* __restrict__ out) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;  // eight coefficients per thread
    if (i >= N * (K >> 3)) return;
    const uint32_t w = reinterpret_cast<const uint32_t*>(codes)[i];
    const float sc = scale_e4m3(scales[i >> 1]);
    float f[8];
    decode8(w, f);
    half* o = out + i * 8;
    if constexpr (VECTOR_STORE) {
        // Each instruction writes adjacent 16-byte groups across the warp.
        uint32_t words[4];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int q = pair * 2;
            words[pair] = uint32_t(__half_as_ushort(__float2half_rn(f[q] * sc)))
                | (uint32_t(__half_as_ushort(__float2half_rn(f[q + 1] * sc))) << 16);
        }
        *reinterpret_cast<uint4*>(o) = make_uint4(words[0], words[1], words[2], words[3]);
    } else {
        // Contiguous output views may begin at any half offset; retain that contract.
#pragma unroll
        for (int q = 0; q < 8; ++q) o[q] = __float2half_rn(f[q] * sc);  // exact: <= 7 significant bits in range
    }
}

// ---------------------------------------------------------------------------------------------- BF16 GEMV
// out[m, n] = dot(x[m], W[n]) (FP32), optional final-logit softcap.  K % 8 == 0. A warp owns R outputs and reuses
// each activation load across them (R from the shape only: row-count invariant).
template <int MAXM, int R>
__global__ void __launch_bounds__(256) bf16_rows(const float* __restrict__ x, int64_t ldx, int M,
        const __nv_bfloat16* __restrict__ w, int N, int K, float* __restrict__ out, int64_t ldo, float softcap) {
    // MAXM5 is an exact-five specialization, dispatched only for whole 5-row tiles.
    // Other templates retain their original runtime row bounds.
    const int m0 = blockIdx.y * MAXM;     // row tile
    x += m0 * ldx;
    out += m0 * ldo;
    M -= m0;
    const int n0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R, lane = threadIdx.x & 31;
    if (n0 >= N) return;
    const uint4* rows[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rows[r] = reinterpret_cast<const uint4*>(w + (int64_t)min(n0 + r, N - 1) * K);
    float acc[R][MAXM];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < MAXM; ++m) acc[r][m] = 0.f;
    for (int c = lane; c < (K >> 3); c += 32) {
        float f[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 v = __ldg(rows[r] + c);
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                f[r][2 * q] = __uint_as_float(words[q] << 16);
                f[r][2 * q + 1] = __uint_as_float(words[q] & 0xffff0000u);
            }
        }
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (MAXM == 5 || m < M) {
                const float4* xp = reinterpret_cast<const float4*>(x + m * ldx + c * 8);
                const float4 a = __ldg(xp), b = __ldg(xp + 1);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float d = acc[r][m];
                    d = fmaf(a.x, f[r][0], d); d = fmaf(a.y, f[r][1], d); d = fmaf(a.z, f[r][2], d);
                    d = fmaf(a.w, f[r][3], d); d = fmaf(b.x, f[r][4], d); d = fmaf(b.y, f[r][5], d);
                    d = fmaf(b.z, f[r][6], d); d = fmaf(b.w, f[r][7], d);
                    acc[r][m] = d;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (MAXM == 5 || m < M) {
                float v = warp_sum(acc[r][m]);
                if (softcap > 0.f) v = tanhf(v / softcap) * softcap;
                if (lane == 0 && n0 + r < N) out[m * ldo + n0 + r] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------- INT8 GEMV
// out[m, n] = scale[n] * dot(x[m], q[n]) with symmetric per-row INT8 q (private W8A16 proposal copies). K % 16 == 0.
// 128-thread blocks: faster than 256 over the drafter shapes in sum (one shape, N704 M3, 0.4 us slower), bitwise equal.
constexpr int I8_WARPS = 4;

template <int MAXM, int R>
__global__ void __launch_bounds__(32 * I8_WARPS) i8_rows(const float* __restrict__ x, int64_t ldx, int M,
        const int8_t* __restrict__ w, const float* __restrict__ scale, int N, int K, float* __restrict__ out,
        int64_t ldo, float softcap) {
    const int m0 = blockIdx.y * MAXM;     // row tile
    x += m0 * ldx;
    out += m0 * ldo;
    M -= m0;
    const int n0 = (blockIdx.x * I8_WARPS + (threadIdx.x >> 5)) * R, lane = threadIdx.x & 31;
    if (n0 >= N) return;
    const uint4* rows[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rows[r] = reinterpret_cast<const uint4*>(w + (int64_t)min(n0 + r, N - 1) * K);
    float acc[R][MAXM];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < MAXM; ++m) acc[r][m] = 0.f;
    for (int c = lane; c < (K >> 4); c += 32) {
        float f[R][16];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 v = __ldg(rows[r] + c);
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                // (float)(int8_t)byte without the quarter-rate integer conversion: the byte biased by 128 becomes
                // the low mantissa byte of 2^23, and 2^23 + 128 is subtracted (exact: the same value)
                const uint32_t biased = words[q >> 2] ^ 0x80808080u;
                f[r][q] = __int_as_float(__byte_perm(biased, 0x4B000000u, 0x7540u | (q & 3))) - 8388736.0f;
            }
        }
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m < M) {
                const float4* xp = reinterpret_cast<const float4*>(x + m * ldx + c * 16);
                float4 a[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) a[q] = __ldg(xp + q);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float d = acc[r][m];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        d = fmaf(a[q].x, f[r][4 * q], d); d = fmaf(a[q].y, f[r][4 * q + 1], d);
                        d = fmaf(a[q].z, f[r][4 * q + 2], d); d = fmaf(a[q].w, f[r][4 * q + 3], d);
                    }
                    acc[r][m] = d;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m < M) {
                float v = warp_sum(acc[r][m]);
                if (lane == 0 && n0 + r < N) {
                    v *= __ldg(scale + n0 + r);
                    if (softcap > 0.f) v = tanhf(v / softcap) * softcap;
                    out[m * ldo + n0 + r] = v;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------- routing
// One 128-thread block per row (E <= 128): softmax over all experts, stable top-k by probability,
// renormalized and multiplied by per_expert_scale. local = id - first when owned, else -1.
__global__ void route(const float* __restrict__ logits, int E, int topk, const __nv_bfloat16* __restrict__ scale,
                      int first, int count, int* __restrict__ ids, float* __restrict__ weights, int* __restrict__ local) {
    __shared__ float prob[128];
    __shared__ float red[4];
    __shared__ int redi[4];
    const int m = blockIdx.x, t = threadIdx.x;
    const float l = t < E ? logits[m * E + t] : -INFINITY;
    float mx = l;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((t & 31) == 0) red[t >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    const float p = t < E ? expf(l - mx) : 0.f;
    float sum = warp_sum(p);
    if ((t & 31) == 0) red[t >> 5] = sum;
    __syncthreads();
    sum = red[0] + red[1] + red[2] + red[3];
    __syncthreads();
    prob[t] = t < E ? p / sum : -1.f;
    __syncthreads();
    float chosen = 0.f;
    int picked = -1;
    float selected_total = 0.f;
    // Sequential top-k (k <= 8): block argmax with lowest index on ties.
    for (int k = 0; k < topk; ++k) {
        float v = prob[t];
        int idx = t;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if ((t & 31) == 0) { red[t >> 5] = v; redi[t >> 5] = idx; }
        __syncthreads();
        float bv = red[0];
        int bi = redi[0];
        for (int w = 1; w < 4; ++w)
            if (red[w] > bv || (red[w] == bv && redi[w] < bi)) { bv = red[w]; bi = redi[w]; }
        selected_total += bv;
        if (t == k) { chosen = bv; picked = bi; }
        __syncthreads();
        if (t == bi) prob[t] = -2.f;
        __syncthreads();
    }
    if (t < topk) {
        const float w = chosen / selected_total * bf16f(scale[picked]);
        ids[m * topk + t] = picked;
        weights[m * topk + t] = w;
        local[m * topk + t] = (picked >= first && picked < first + count) ? picked - first : -1;
    }
}

// Fused router: logits[m, e] = dot(x[m], W[e]) (BF16 weights, FP32), then the last block to finish routes every
// row exactly as `route` does. Block b owns experts 2b, 2b+1; warp w covers K quarter (w & 3) of expert 2b + (w >> 2).
// `counter` holds one zeroed device int per row tile (grid.y); each tile's last block resets its own (graph-replay
// safe).
template <int MAXM>
__global__ void __launch_bounds__(256) router(const float* __restrict__ x, int64_t ldx, int M,
        const __nv_bfloat16* __restrict__ w, int E, int K, float* __restrict__ logits, int* __restrict__ counter,
        int topk, const __nv_bfloat16* __restrict__ scale, int first, int count, int* __restrict__ ids,
        float* __restrict__ weights, int* __restrict__ local) {
    __shared__ float part[8][MAXM];
    __shared__ bool last;
    {
        const int m0 = blockIdx.y * MAXM;     // row tile
        x += m0 * ldx;
        logits += m0 * E;
        ids += m0 * topk;
        weights += m0 * topk;
        local += m0 * topk;
        counter += blockIdx.y;
        M = min(M - m0, MAXM);
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = threadIdx.x;
    const int e = blockIdx.x * 2 + (warp >> 2), quarter = warp & 3;
    const int chunks = K >> 3, per = (chunks + 3) / 4;
    const int c0 = quarter * per, c1 = min(chunks, c0 + per);
    float acc[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) acc[m] = 0.f;
    if (e < E) {
        const uint4* row = reinterpret_cast<const uint4*>(w + (int64_t)e * K);
        for (int c = c0 + lane; c < c1; c += 32) {
            const uint4 v = __ldg(row + c);
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            float f[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                f[2 * q] = __uint_as_float(words[q] << 16);
                f[2 * q + 1] = __uint_as_float(words[q] & 0xffff0000u);
            }
#pragma unroll
            for (int m = 0; m < MAXM; ++m) {
                if (MAXM == 5 || m < M) {
                    const float4* xp = reinterpret_cast<const float4*>(x + m * ldx + c * 8);
                    const float4 a = __ldg(xp), b = __ldg(xp + 1);
                    float d = acc[m];
                    d = fmaf(a.x, f[0], d); d = fmaf(a.y, f[1], d); d = fmaf(a.z, f[2], d); d = fmaf(a.w, f[3], d);
                    d = fmaf(b.x, f[4], d); d = fmaf(b.y, f[5], d); d = fmaf(b.z, f[6], d); d = fmaf(b.w, f[7], d);
                    acc[m] = d;
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) part[warp][m] = v;
    }
    __syncthreads();
    if (t < 2 * MAXM) {
        const int half = t / MAXM, m = t % MAXM, ee = blockIdx.x * 2 + half;
        if ((MAXM == 5 || m < M) && ee < E) {
            logits[m * E + ee] = ((part[half * 4][m] + part[half * 4 + 1][m]) + part[half * 4 + 2][m])
                                 + part[half * 4 + 3][m];
        }
    }
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(counter, 1) == (int)gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    // Route each row with one warp (rows in parallel): softmax over E <= 256, stable top-k by probability
    // (lowest expert on ties), renormalized, times per_expert_scale. Lane l holds experts l, l + 32, ...
    for (int m = warp; m < (MAXM == 5 ? 5 : M); m += 8) {
        float pr[8];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ee = lane + 32 * j;
            pr[j] = ee < E ? __ldcg(logits + m * E + ee) : -INFINITY;
            mx = fmaxf(mx, pr[j]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            pr[j] = lane + 32 * j < E ? expf(pr[j] - mx) : 0.f;
            sum += pr[j];
        }
        sum = warp_sum(sum);
#pragma unroll
        for (int j = 0; j < 8; ++j) pr[j] = lane + 32 * j < E ? pr[j] / sum : -1.f;
        float chosen = 0.f, selected_total = 0.f;
        int picked = -1;
        for (int k = 0; k < topk; ++k) {
            float v = pr[0];
            int idx = lane;
#pragma unroll
            for (int j = 1; j < 8; ++j)
                if (pr[j] > v) { v = pr[j]; idx = lane + 32 * j; }   // ascending index: ties keep the lower one
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, o);
                const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            selected_total += v;
            if (lane == k) { chosen = v; picked = idx; }
            if ((idx & 31) == lane) pr[idx >> 5] = -2.f;
        }
        if (lane < topk) {
            ids[m * topk + lane] = picked;
            weights[m * topk + lane] = chosen / selected_total * bf16f(scale[picked]);
            local[m * topk + lane] = (picked >= first && picked < first + count) ? picked - first : -1;
        }
    }
    __syncthreads();
    if (t == 0) *counter = 0;
}

// ---------------------------------------------------------------------------------------------- norms
template <int THREADS>
__device__ __forceinline__ float block_sum(float v, float* scratch) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) scratch[w] = v;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < THREADS / 32; ++i) total += scratch[i];
    return total;
}

constexpr int NT = 256;       // norm block threads
constexpr int MAXD = 2816;    // hidden width (11 values per thread)

// out[m] = x[m] * rsqrt(mean(x^2) + eps) * (w ? w : 1) * mul
template <typename OT>
__global__ void __launch_bounds__(NT) rms(const float* __restrict__ x, int64_t ldx, const __nv_bfloat16* __restrict__ w,
                                         int D, float eps, float mul, OT* __restrict__ out, int64_t ldo) {
    __shared__ float scratch[NT / 32];
    const float* xr = x + blockIdx.x * ldx;
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += NT) { const float v = xr[d]; ss = fmaf(v, v, ss); }
    const float inv = rsqrtf(block_sum<NT>(ss, scratch) / D + eps);
    for (int d = threadIdx.x; d < D; d += NT)
        out[blockIdx.x * ldo + d] = cast_out<OT>(xr[d] * inv * (w ? bf16f(w[d]) : 1.f) * mul);
}

// Fused tails, one 704-thread block per row: thread t owns hidden elements [4t, 4t + 4) (D == MAXD). Rank
// partials are summed in rank order with all `world` loads issued before the adds.
constexpr int TT = MAXD / 4;   // 704 threads

__device__ __forceinline__ float4 parts4(const float* __restrict__ p, int world, int64_t stride) {
    float4 v[8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
        if (r < world) v[r] = __ldg(reinterpret_cast<const float4*>(p + r * stride));
    float4 acc = v[0];
#pragma unroll
    for (int r = 1; r < 8; ++r)
        if (r < world) { acc.x += v[r].x; acc.y += v[r].y; acc.z += v[r].z; acc.w += v[r].w; }
    return acc;
}

__device__ __forceinline__ float sumsq4(float4 v) { return v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }

__device__ __forceinline__ float4 w4(const __nv_bfloat16* __restrict__ w, int d) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(w + d));
    return make_float4(__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000u),
                       __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xffff0000u));
}

__device__ __forceinline__ float4 mul4(float4 a, float s, float4 w) {
    return make_float4(a.x * s * w.x, a.y * s * w.y, a.z * s * w.z, a.w * s * w.w);
}

template <typename OT> __device__ __forceinline__ void store4(OT* p, float4 v);
template <> __device__ __forceinline__ void store4<float>(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
template <> __device__ __forceinline__ void store4<half>(half* p, float4 v) {
    __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    uint2 raw = make_uint2(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b));
    *reinterpret_cast<uint2*>(p) = raw;
}

__device__ __forceinline__ float tsum(float v, float* scratch) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) scratch[w] = v;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < TT / 32; ++i) total += scratch[i];
    return total;
}

// Two independent block sums in one barrier pass (scratch: 2 * TT / 32), each in tsum's order (bitwise tsum's).
__device__ __forceinline__ float2 tsum2(float a, float b, float* scratch) {
    a = warp_sum(a);
    b = warp_sum(b);
    const int w = threadIdx.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) { scratch[w] = a; scratch[TT / 32 + w] = b; }
    __syncthreads();
    float ta = 0.f, tb = 0.f;
#pragma unroll
    for (int i = 0; i < TT / 32; ++i) { ta += scratch[i]; tb += scratch[TT / 32 + i]; }
    return make_float2(ta, tb);
}

// Attention tail: h += norm(o, w_pa); dense = norm(h, w_pf); expert = norm(h, w_pf2);
// router = rmsnorm_unweighted(h) * root * router_scale.
template <typename OT>
__global__ void __launch_bounds__(TT) attn_tail(const float* __restrict__ o, int64_t ldo_in, int world,
        int64_t pstride, float* __restrict__ h,
        const __nv_bfloat16* __restrict__ w_pa, const __nv_bfloat16* __restrict__ w_pf,
        const __nv_bfloat16* __restrict__ w_pf2, const __nv_bfloat16* __restrict__ w_router, float root, float eps,
        OT* __restrict__ dense, OT* __restrict__ expert, float* __restrict__ router) {
    __shared__ float scratch[TT / 32];
    const int m = blockIdx.x, d = threadIdx.x * 4;
    // Every load up front (partials, residual, the four weight vectors): one memory latency, not one per phase.
    const float4 v = parts4(o + m * ldo_in + d, world, pstride);
    float* hr = h + (int64_t)m * MAXD + d;
    const float4 h0 = *reinterpret_cast<const float4*>(hr);
    const float4 wpa = w4(w_pa, d), wpf = w4(w_pf, d), wpf2 = w4(w_pf2, d), wr = w4(w_router, d);
    const float inv = rsqrtf(tsum(sumsq4(v), scratch) / MAXD + eps);
    const float4 t = mul4(v, inv, wpa);
    const float4 hn = make_float4(h0.x + t.x, h0.y + t.y, h0.z + t.z, h0.w + t.w);
    *reinterpret_cast<float4*>(hr) = hn;
    const float inv2 = rsqrtf(tsum(sumsq4(hn), scratch) / MAXD + eps);
    store4<OT>(dense + (int64_t)m * MAXD + d, mul4(hn, inv2, wpf));
    store4<OT>(expert + (int64_t)m * MAXD + d, mul4(hn, inv2, wpf2));
    store4<float>(router + (int64_t)m * MAXD + d, mul4(hn, inv2 * root, wr));
}

// FFN tail: s = norm(dense, w1) + norm(routed, w2); h = (h + norm(s, w_out)) * scalar; next = norm(h, w_next).
// red: [M, 2, D] (dense partial sums, routed partial sums). tap (nullable) receives h.
template <typename OT>
__global__ void __launch_bounds__(TT) ffn_tail(const float* __restrict__ red, int world, int64_t pstride,
        float* __restrict__ h,
        const __nv_bfloat16* __restrict__ w1, const __nv_bfloat16* __restrict__ w2,
        const __nv_bfloat16* __restrict__ w_out, const __nv_bfloat16* __restrict__ scalar,
        const __nv_bfloat16* __restrict__ w_next, float eps, OT* __restrict__ next, float* __restrict__ tap,
        int64_t ldtap) {
    __shared__ float scratch[2 * (TT / 32)];
    const int m = blockIdx.x, d = threadIdx.x * 4;
    // Every load up front (both partial sets, residual, weights, scalar): one memory latency, not one per phase;
    // the two independent norms share one barrier pass.
    const float* dn = red + (int64_t)m * 2 * MAXD + d;
    const float4 a = parts4(dn, world, pstride), b = parts4(dn + MAXD, world, pstride);
    float* hr = h + (int64_t)m * MAXD + d;
    const float4 h0 = *reinterpret_cast<const float4*>(hr);
    const float4 w1v = w4(w1, d), w2v = w4(w2, d), wov = w4(w_out, d), wnv = w4(w_next, d);
    const float sc = bf16f(scalar[0]);
    const float2 sab = tsum2(sumsq4(a), sumsq4(b), scratch);
    const float ia = rsqrtf(sab.x / MAXD + eps);
    const float ib = rsqrtf(sab.y / MAXD + eps);
    const float4 x = mul4(a, ia, w1v), y = mul4(b, ib, w2v);
    const float4 sv = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    const float is = rsqrtf(tsum(sumsq4(sv), scratch) / MAXD + eps);
    const float4 u = mul4(sv, is, wov);
    const float4 hn = make_float4((h0.x + u.x) * sc, (h0.y + u.y) * sc, (h0.z + u.z) * sc, (h0.w + u.w) * sc);
    *reinterpret_cast<float4*>(hr) = hn;
    if (tap) *reinterpret_cast<float4*>(tap + m * ldtap + d) = hn;
    const float in = rsqrtf(tsum(sumsq4(hn), scratch) / MAXD + eps);
    store4<OT>(next + (int64_t)m * MAXD + d, mul4(hn, in, wnv));
}

// DFlash drafter residual: h[m] += sum_r parts[r][m] (rank order, as the tails); out[m] = norm(h[m], w) unless out
// is null. One TT-thread block per row (hidden MAXD).
__global__ void __launch_bounds__(TT) residual_rms(const float* __restrict__ parts, int64_t ldp, int world,
        int64_t pstride, float* __restrict__ h, const __nv_bfloat16* __restrict__ w, float eps,
        float* __restrict__ out) {
    __shared__ float scratch[TT / 32];
    const int m = blockIdx.x, d = threadIdx.x * 4;
    const float4 v = parts4(parts + m * ldp + d, world, pstride);
    float* hr = h + (int64_t)m * MAXD + d;
    const float4 h0 = *reinterpret_cast<const float4*>(hr);
    const float4 hn = make_float4(h0.x + v.x, h0.y + v.y, h0.z + v.z, h0.w + v.w);
    *reinterpret_cast<float4*>(hr) = hn;
    if (out == nullptr) return;                     // uniform: the last layer's residual alone
    const float inv = rsqrtf(tsum(sumsq4(hn), scratch) / MAXD + eps);
    store4<float>(out + (int64_t)m * MAXD + d, mul4(hn, inv, w4(w, d)));
}

// DFlash drafter MLP activation: act[m, j] = silu(gu[m, j]) * gu[m, width + j], silu(g) = g / (1 + exp(-g)) in FP32
// (torch's silu, then its multiply).
__global__ void silu_mul(const float* __restrict__ gu, int64_t ldg, int width, float* __restrict__ act) {
    const int m = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x) {
        const float g = gu[m * ldg + j];
        act[(int64_t)m * width + j] = g / (1.0f + expf(-g)) * gu[m * ldg + width + j];
    }
}

// The rows' compact packets: out[r] = (max of x[r, :n], its column + id0 as FP32, any NaN or +inf), torch.max's
// choice (tp_rows.compact_packet: the first NaN, else the first maximum; -0.0 and 0.0 tie by column). One block of
// 1024 threads per row.
__device__ __forceinline__ bool packet_better(float v, int i, float b, int a) {
    if (isnan(v)) return !isnan(b) || i < a;
    if (isnan(b)) return false;
    return v > b || (v == b && i < a);
}

__global__ void __launch_bounds__(1024) row_packet(const float* __restrict__ x, int64_t ldx, int n, int id0,
                                                   float* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int si[32], sb[32];
    const float* r = x + (int64_t)blockIdx.x * ldx;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float best = -INFINITY;
    int at = 0x7fffffff, bad = 0;
    // packet_better is a strict total order on (value, column), so the visit order is free: each thread issues
    // its next 8 float4 loads before comparing (an aligned row; any tail and an unaligned row go one by one).
    const auto take = [&](float v, int i) {
        bad |= isnan(v) || v == INFINITY;
        if (packet_better(v, i, best, at)) { best = v; at = i; }
    };
    const int n4 = (reinterpret_cast<uintptr_t>(r) & 15u) == 0 ? n >> 2 : 0;
    const float4* r4 = reinterpret_cast<const float4*>(r);
    constexpr int U = 8;
    for (int base = t; base < n4; base += U * 1024) {
        float4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (base + u * 1024 < n4) v[u] = __ldg(r4 + base + u * 1024);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int j = base + u * 1024;
            if (j < n4) { take(v[u].x, 4 * j); take(v[u].y, 4 * j + 1); take(v[u].z, 4 * j + 2); take(v[u].w, 4 * j + 3); }
        }
    }
    for (int i = 4 * n4 + t; i < n; i += 1024) take(__ldg(r + i), i);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v = __shfl_xor_sync(0xffffffffu, best, o);
        const int i = __shfl_xor_sync(0xffffffffu, at, o);
        if (packet_better(v, i, best, at)) { best = v; at = i; }
    }
    bad = __any_sync(0xffffffffu, bad);
    if (lane == 0) { sv[warp] = best; si[warp] = at; sb[warp] = bad; }
    __syncthreads();
    if (warp == 0) {
        const int warps = blockDim.x >> 5;
        best = lane < warps ? sv[lane] : -INFINITY;
        at = lane < warps ? si[lane] : 0x7fffffff;
        bad = lane < warps ? sb[lane] : 0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float v = __shfl_xor_sync(0xffffffffu, best, o);
            const int i = __shfl_xor_sync(0xffffffffu, at, o);
            if (packet_better(v, i, best, at)) { best = v; at = i; }
        }
        bad = __any_sync(0xffffffffu, bad);
        if (lane == 0) {
            out[blockIdx.x * 3] = best;
            out[blockIdx.x * 3 + 1] = (float)(at + id0);
            out[blockIdx.x * 3 + 2] = bad ? 1.0f : 0.0f;
        }
    }
}

// DFlash verify ids: recv [world, m, 3] (the ranks' row_packet of the drafter's proposal rows), ids [rows] (anchor
// then mask ids per n-row segment). proposals[j] = the id of the first maximum over the ranks (torch.argmax over
// dim 0: the first NaN, else the first maximum) of proposal row j; verify[r] = ids[r] at segment anchors (r % n ==
// 0), else proposal (r / n) * (n - 1) + r % n - 1. One block.
__global__ void draft_verify(const float* __restrict__ recv, int world, int m, const int64_t* __restrict__ ids,
                             int rows, int n, int64_t* __restrict__ proposals, int64_t* __restrict__ verify) {
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        const int k = r % n;
        if (k == 0) { verify[r] = ids[r]; continue; }
        const int j = (r / n) * (n - 1) + k - 1;
        float best = recv[j * 3];
        int rank = 0;
        for (int q = 1; q < world; ++q)
            if (packet_better(recv[((int64_t)q * m + j) * 3], q, best, rank)) { best = recv[((int64_t)q * m + j) * 3]; rank = q; }
        const int64_t token = (int64_t)recv[((int64_t)rank * m + j) * 3 + 1];
        proposals[j] = token;
        verify[r] = token;
    }
}

// h[m] = float(table[id]) * mul
__global__ void embed(const int64_t* __restrict__ ids, const __nv_bfloat16* __restrict__ table, int D, float mul,
                      float* __restrict__ out) {
    const int64_t id = ids[blockIdx.x];
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        out[(int64_t)blockIdx.x * D + d] = bf16f(table[id * D + d]) * mul;
}

// ---------------------------------------------------------------------------------------------- q/k/v prep
// x: [M, ldx] FP32 projections: q heads at [0, Hq*D), k at [Hq*D, (Hq+1)*D), v (has_v) at [(Hq+1)*D, (Hq+2)*D).
// Quantized full-attention KV (FMT = RotorQuant kernel codec; 0 = FP16). One cache row per position holds the
// D/128 groups' codes (FMT 8 `rotorquant8-norm`: one index byte per value; FMT 11 `rotorquant-iso64-norm4-h64`:
// two nibbles per byte, low first) followed by one four-byte metadata word per group (FMT 8: FP32 corrected scale;
// FMT 11: the FP16 corrected scales of values 0..63 | 64..127). Encoding is tf_rq4's Flash Next codec, per row and
// group (row-local: a row's bytes depend only on its own FP32 values). Values are stored in the codec's rotated
// basis; queries are rotated into it and attention outputs rotated back in attn_merge. A row whose group fails the
// codec's finite/range checks stores a NaN scale: its non-finite values reach attention as in the FP16 cache.
template <int FMT> __host__ __device__ constexpr int kv_code_bytes(int D) { return FMT == 8 ? D : FMT == 11 ? D / 2 : 2 * D; }
template <int FMT> __host__ __device__ constexpr int kv_row_bytes(int D) {
    return FMT == 0 ? 2 * D : kv_code_bytes<FMT>(D) + 4 * (D / 128);
}

// One D-value row (thread i: values i and i + D/2, blockDim D/2, every thread calls) encoded into `row`.
template <int FMT>
__device__ __forceinline__ void kv_store(uint8_t* row, int D, float lo, float hi, int i, float* shared, int* flags) {
    float* scales = reinterpret_cast<float*>(row + kv_code_bytes<FMT>(D));
    const tf_rq4::GroupAny any{flags};
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        tf_rq4::Encoded e = tf_rq4::encode_component<FMT, tf_rq4::GroupAny>(part ? hi : lo, i, shared, 1, any);
        if (e.errors) e.scale = __int_as_float(0x7fc00000);
        const int64_t base = part ? D / 2 : 0;
        if constexpr (FMT == 8) tf_rq4::store_encoded8(e, i, row, scales, base, D, true);
        else tf_rq4::store_encoded_halves(e, i, shared, row, scales, base, D, true);
    }
}

// grid (M, Hq + 2), D/2 threads; thread i owns rotary pair (i, i + D/2). Row m sits at position row_pos[m] of
// KV slot row_slot[m]; the slot's caches are ktab/vtab[slot] (and its ring positions ptab[slot], nullable).
// Blocks h < Hq: q -> learned RMS, RoPE -> qout[m, h, :] (FP16). Block Hq: k -> learned RMS, RoPE -> kc[cache
// row], key_pos[cache row] = position. Block Hq + 1: v -> unweighted RMS of v (or of k when !has_v: K=V layers) ->
// vc[cache row]. K and V take separate blocks so their (quantized: several block-wide reductions each) stores
// run concurrently; every value's arithmetic is the same as in one block.
template <typename QT, int FMT>
__global__ void qkv_prep(const float* __restrict__ x, int64_t ldx, int Hq, int D, int v_mode,
        const __nv_bfloat16* __restrict__ qw, const __nv_bfloat16* __restrict__ kw, const float* __restrict__ inv_freq,
        const int* __restrict__ row_pos, const int* __restrict__ row_slot, QT* __restrict__ qout,
        const int64_t* __restrict__ ktab, const int64_t* __restrict__ vtab, const int64_t* __restrict__ ptab,
        int ring, float eps) {
    __shared__ float scratch[16];
    const int m = blockIdx.x, h = blockIdx.y, i = threadIdx.x, half_d = D >> 1;
    const int pos = row_pos[m];
    const float* xr = x + m * ldx + min(h, Hq) * D;        // block Hq + 1 (v) reads from k's slice
    const float x1 = xr[i], x2 = xr[i + half_d];
    // block_sum over D/2 threads (128 or 256)
    float ss = fmaf(x1, x1, x2 * x2);
    ss = warp_sum(ss);
    const int warps = blockDim.x >> 5;
    if ((i & 31) == 0) scratch[i >> 5] = ss;
    __syncthreads();
    float total = 0.f;
    for (int w = 0; w < warps; ++w) total += scratch[w];
    const float inv = rsqrtf(total / D + eps);
    const __nv_bfloat16* wt = h < Hq ? qw : kw;
    const float a = x1 * inv * bf16f(wt[i]), b = x2 * inv * bf16f(wt[i + half_d]);
    const float angle = (float)pos * inv_freq[i];
    float sn, cs;
    sincosf(angle, &sn, &cs);
    float r1 = a * cs - b * sn, r2 = b * cs + a * sn;
    // FMT: D/2 = 256 threads (D = 512) cover groups 0-1 with values i and groups 2-3 with values i + D/2.
    __shared__ float rq[FMT ? 256 : 1];
    __shared__ int rq_flags[FMT ? 2 : 1];
    if (h < Hq) {
        if constexpr (FMT != 0) {
            r1 = tf_rq4::rotate_component<FMT, false>(r1, i, rq);
            r2 = tf_rq4::rotate_component<FMT, false>(r2, i, rq);
        }
        QT* q = qout + ((int64_t)m * Hq + h) * D;
        q[i] = cast_out<QT>(r1);
        q[i + half_d] = cast_out<QT>(r2);
        return;
    }
    const int cache = row_slot[m];
    const int slot = ring ? pos % ring : pos;
    if (h == Hq) {
        int* __restrict__ key_pos = ptab ? reinterpret_cast<int*>(ptab[cache]) : nullptr;
        if constexpr (FMT == 0) {
            half* __restrict__ kc = reinterpret_cast<half*>(ktab[cache]);
            kc[(int64_t)slot * D + i] = __float2half_rn(r1);
            kc[(int64_t)slot * D + i + half_d] = __float2half_rn(r2);
        } else {
            kv_store<FMT>(reinterpret_cast<uint8_t*>(ktab[cache]) + (int64_t)slot * kv_row_bytes<FMT>(D), D, r1, r2,
                          i, rq, rq_flags);
        }
        if (i == 0 && key_pos) key_pos[slot] = pos;
        return;
    }
    float v1 = x1, v2 = x2, vinv = inv;
    if (v_mode == 2) {
        v1 = xr[D + i];
        v2 = xr[D + i + half_d];
        vinv = 1.f;
    } else if (v_mode == 1) {
        const float* vr = xr + D;
        v1 = vr[i];
        v2 = vr[i + half_d];
        float vs = warp_sum(fmaf(v1, v1, v2 * v2));
        __syncthreads();
        if ((i & 31) == 0) scratch[i >> 5] = vs;
        __syncthreads();
        float vt = 0.f;
        for (int w = 0; w < warps; ++w) vt += scratch[w];
        vinv = rsqrtf(vt / D + eps);
    }
    if constexpr (FMT == 0) {
        half* __restrict__ vc = reinterpret_cast<half*>(vtab[cache]);
        vc[(int64_t)slot * D + i] = __float2half_rn(v1 * vinv);
        vc[(int64_t)slot * D + i + half_d] = __float2half_rn(v2 * vinv);
    } else {
        kv_store<FMT>(reinterpret_cast<uint8_t*>(vtab[cache]) + (int64_t)slot * kv_row_bytes<FMT>(D), D, v1 * vinv,
                      v2 * vinv, i, rq, rq_flags);
    }
}

// ---------------------------------------------------------------------------------------------- attention
// Split-key flash attention over one KV head shared by every query row of a 16-row tile.
// Segment g (one stream) owns rows [row0[g], row0[g] + rows[g]) at positions pos[g] + local row, and KV slot
// slot[g]. q: [rows, H, D] FP16; segment-local attention row r = local row * H + head. Tile t covers local
// rows tile_r0[t] .. + 16 of segment tile_seg[t] (a tile never mixes segments) and owns padded rows
// [16 t, 16 t + 16) of po/pm/pl. A slot's K/V caches (ktab/vtab[slot]) hold every key a visited chunk covers,
// all initialized (masked keys must hold finite values): linear caches a multiple of 256 rows beyond
// the segment's last position, rings S rows.
// key_pos: slot -> absolute position (or nullptr: slot index is the position). A key is visible to a query
// at position p when 0 <= kp <= p and (window == 0 or kp > p - window). Scores are scaled by `scale` (FP32)
// before masking (Gemma 4 target: 1.0; Qwen3-style DFlash companion: head_dim^-0.5).
// Block (tile, split) = (blockIdx.x, blockIdx.y) visits chunks split, split + splits, ... of AC keys (64 when every
// segment is one 16-row tile, else 256) with an online softmax and writes unnormalized partials po[split, p, :],
// pm/pl[split, p]; attn_merge folds splits in order.

struct Segs {
    const int* slot;
    const int* pos;
    const int* rows;
    const int* row0;
    const int* tile_seg;
    const int* tile_r0;
};

template <int D, int AC, int FMT = 0>
struct AttnSmem {
    static constexpr int QLD = D + 8, PLD = AC + 8;
    static constexpr int SLD = 128 + 8;                       // FMT: per-warp FP16 staging of 16 keys x one group
    static constexpr int TABLE = FMT == 8 ? 256 : FMT == 11 ? 16 : 0;
    static constexpr size_t base = 16 * QLD * 2 + 16 * AC * 4 + 16 * PLD * 2;     // q, scores, probabilities
    static constexpr size_t bytes = base + (FMT ? 4 * 16 * SLD * 2 + TABLE * 4 : 0);
};

// 16 consecutive quantized cache rows (from `rows`), group g (values 128 g .. 128 g + 127) -> FP16 stg[key][col]
// (row stride SLD), value = FP16(centroid * scale) in the stored (rotated) basis. One warp, every lane calls.
// kv_load16 issues the lane's global loads (raw codes and scales), kv_put16 converts and stores them: P.V issues a
// tile's loads before its probability fragment's shared-memory load (one fused helper compiles to different code, with
// a stack frame, in the quantized kernels: cuobjdump 2026-12-20).
template <int FMT>
struct KvRaw {
    static constexpr int N = FMT == 8 ? 4 : 2;
    uint4 c[N];
    float sc[N];
};

template <int FMT, int D>
__device__ __forceinline__ KvRaw<FMT> kv_load16(const uint8_t* rows, int g, int lane) {
    constexpr int RB = kv_row_bytes<FMT>(D), CB = kv_code_bytes<FMT>(D);
    KvRaw<FMT> raw;
    if constexpr (FMT == 8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, key = idx >> 3, part = idx & 7;
            const uint8_t* r = rows + (int64_t)key * RB;
            raw.c[j] = *reinterpret_cast<const uint4*>(r + g * 128 + part * 16);
            raw.sc[j] = reinterpret_cast<const float*>(r + CB)[g];
        }
    } else {
        static_assert(FMT == 11, "quantized KV formats: 8, 11");
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = lane + 32 * j, key = idx >> 2, part = idx & 3;   // part: 32 values, 64-value half part / 2
            const uint8_t* r = rows + (int64_t)key * RB;
            raw.c[j] = *reinterpret_cast<const uint4*>(r + g * 64 + part * 16);
            raw.sc[j] = tf_rq4::half_group_scale(reinterpret_cast<const float*>(r + CB)[g], part >> 1);
        }
    }
    return raw;
}

template <int FMT, int SLD>
__device__ __forceinline__ void kv_put16(const KvRaw<FMT>& raw, half* stg, const float* table, int lane) {
    if constexpr (FMT == 8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, key = idx >> 3, part = idx & 7;
            const float sc = raw.sc[j];
            const uint32_t w[4] = {raw.c[j].x, raw.c[j].y, raw.c[j].z, raw.c[j].w};
            __align__(16) half2 h[8];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                h[2 * b] = __floats2half2_rn(table[w[b] & 255u] * sc, table[(w[b] >> 8) & 255u] * sc);
                h[2 * b + 1] = __floats2half2_rn(table[(w[b] >> 16) & 255u] * sc, table[w[b] >> 24] * sc);
            }
            uint4* dst = reinterpret_cast<uint4*>(stg + key * SLD + part * 16);
            dst[0] = reinterpret_cast<const uint4*>(h)[0];
            dst[1] = reinterpret_cast<const uint4*>(h)[1];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = lane + 32 * j, key = idx >> 2, part = idx & 3;
            const float sc = raw.sc[j];
            const uint32_t w[4] = {raw.c[j].x, raw.c[j].y, raw.c[j].z, raw.c[j].w};
            __align__(16) half2 h[16];
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                const uint32_t byte = (w[b >> 2] >> (8 * (b & 3))) & 255u;
                h[b] = __floats2half2_rn(table[byte & 15u] * sc, table[byte >> 4] * sc);
            }
            uint4* dst = reinterpret_cast<uint4*>(stg + key * SLD + part * 32);
#pragma unroll
            for (int u = 0; u < 4; ++u) dst[u] = reinterpret_cast<const uint4*>(h)[u];
        }
    }
}

// RING: the slot's caches are rings with per-row positions (ptab); else linear (slot row = position).
// BLK (rings only): qhi[forward row] is the row's last visible key position (>= its own; a visual block's rows see
// the whole block: Gemma 4's bidirectional sliding attention inside an image), the window stays relative to the
// row's own position. Without BLK (qhi unused) the kernel is the causal one.
// FMT (linear D = 512 caches only): K/V rows are quantized (kv_row_bytes); each warp dequantizes the 16 keys x 128
// values its next MMAs read into its own FP16 staging tile. q is in the codec's rotated basis, and so is the output.
// The output accumulators stay in registers across the chunks (each warp: its COLS columns of the 16 rows); a
// chunk's rescale multiplies each fragment element by its row's alpha, the row found once per thread by loading a
// matrix of row indices through the same fragment type (an accumulator fragment's element-to-matrix map is fixed by
// its type: mma_sync consumes accumulators loaded with any layout and stride). Without a 16 x D FP32 shared-memory
// output (rescaled, reloaded and stored every chunk) the 64-key D = 512 quantized kernels take 41 KB of shared memory,
// not 74 KB: two blocks per SM instead of one, so long contexts and many streams overlap two blocks' load latencies.
// Grid (tiles, splits): tiles are the fast index, so in the usual linear block dispatch order (not a CUDA guarantee;
// only speed depends on it) the live leading splits of every tile go to distinct SMs before any SM takes a second.
template <int D, int AC, bool RING, int FMT = 0, bool BLK = false>
__global__ void __launch_bounds__(128) attn_split(const half* __restrict__ q, int H, const int64_t* __restrict__ ktab,
        const int64_t* __restrict__ vtab, const int64_t* __restrict__ ptab, Segs sg, int S, int window,
        int noncausal, const int* __restrict__ qhi, float scale, int chunks, float* __restrict__ po,
        float* __restrict__ pm, float* __restrict__ pl, int Rpad) {
    using SM = AttnSmem<D, AC, FMT>;
    constexpr int QLD = SM::QLD, PLD = SM::PLD, SLD = SM::SLD;
    static_assert(FMT == 0 || (D == 512 && !RING), "quantized KV: linear 512-wide caches");
    static_assert(!BLK || RING, "visual blocks: sliding rings");
    static_assert(AC % 64 == 0, "P.V loads whole four-tile batches of the chunk's rows");
    extern __shared__ __align__(32) unsigned char smem[];
    half* qs = reinterpret_cast<half*>(smem);
    float* ss = reinterpret_cast<float*>(qs + 16 * QLD);
    half* ps = reinterpret_cast<half*>(ss + 16 * AC);
    half* stage = ps + 16 * PLD;                    // FMT only: four warps' staging tiles, then the centroid table
    float* table = reinterpret_cast<float*>(stage + 4 * 16 * SLD);
    __shared__ int qpos[16];
    __shared__ int qtop[BLK ? 16 : 1];
    __shared__ float row_m[16], row_l[16], row_a[16];
    __shared__ int chunk_pos[RING ? AC : 1];        // rings: the chunk's key positions
    const int split = blockIdx.y, tile = blockIdx.x, t = threadIdx.x, warp = t >> 5;
    half* stg = stage + warp * 16 * SLD;           // FMT only: this warp's tile
    const int p0 = tile * 16;                       // padded partial rows
    const int seg = sg.tile_seg[tile], r0 = sg.tile_r0[tile], R = sg.rows[seg] * H, base = sg.pos[seg];
    const int cache = sg.slot[seg];
    q += (int64_t)sg.row0[seg] * H * D;
    // The slot's cache addresses stay in (volatile) shared memory and are read where used: held in registers
    // across the loop they made ptxas spill the 256-key variants (the earlier kernel-parameter pointers lived in
    // the constant bank).
    __shared__ const half* volatile kcs;
    __shared__ const half* volatile vcs;
    __shared__ const int* volatile kps;
    if (t == 0) {
        kcs = reinterpret_cast<const half*>(ktab[cache]);
        vcs = reinterpret_cast<const half*>(vtab[cache]);
        kps = RING ? reinterpret_cast<const int*>(ptab[cache]) : nullptr;
    }
    __syncthreads();
    if (!RING && split * AC > base + (R - 1) / H) {
        // Linear cache: every key of this split is in the future of every query row of the segment.
        if (t < 16) {
            pm[(int64_t)split * Rpad + p0 + t] = -INFINITY;
            pl[(int64_t)split * Rpad + p0 + t] = 0.f;
        }
        return;
    }
    if (t < 16) {
        const int r = r0 + t;
        qpos[t] = r < R ? base + (noncausal ? (R - 1) / H : r / H) : -1;
        if constexpr (BLK) qtop[t] = r < R ? qhi[sg.row0[seg] + r / H] : -1;
        row_m[t] = -INFINITY;
        row_l[t] = 0.f;
    }
    if constexpr (FMT != 0)
        for (int i = t; i < SM::TABLE; i += 128) table[i] = tf_rq4::selected_centroid<FMT == 8 ? 8 : 3>(i);
    for (int i = t; i < 16 * (D / 8); i += 128) {
        const int row = i / (D / 8), c8 = i % (D / 8);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (r0 + row < R) v = reinterpret_cast<const uint4*>(q + (int64_t)(r0 + row) * D)[c8];
        *reinterpret_cast<uint4*>(qs + row * QLD + c8 * 8) = v;
    }
    __syncthreads();
    int qmax = -1, qmin = 0x7fffffff;
    for (int r = 0; r < 16; ++r)
        if (qpos[r] >= 0) { qmax = max(qmax, BLK ? qtop[BLK ? r : 0] : qpos[r]); qmin = min(qmin, qpos[r]); }
    const int row = t >> 3, sub = t & 7;   // softmax: 8 threads per query row
    constexpr int COLS = D / 4, FR = COLS / 16;
    bool processed = false;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[FR];
    int orow[8];                                    // row of each accumulator element this thread holds
    {
        for (int i = t; i < 256; i += 128) ss[(i >> 4) * AC + (i & 15)] = (float)(i >> 4);
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> rows;
        static_assert(sizeof(rows.x) / sizeof(rows.x[0]) == 8, "sm_70 accumulator fragments hold 8 elements");
        wmma::load_matrix_sync(rows, ss, AC, wmma::mem_row_major);
#pragma unroll
        for (int e = 0; e < 8; ++e) orow[e] = (int)rows.x[e];
#pragma unroll
        for (int f = 0; f < FR; ++f) wmma::fill_fragment(oacc[f], 0.f);
    }
    for (int c = split; c < chunks; c += gridDim.y) {     // interleaved: live keys spread over splits
        const int k0 = c * AC;
        if (!RING && k0 > qmax) break;              // linear: this and every later chunk is in every row's future
        const int* key_pos = RING ? kps : nullptr;  // one shared read per chunk (see kcs)
        bool ok = false;
        for (int i = t; i < AC; i += 128) {
            const int key = k0 + i;
            int kp = -1;                            // past the cache: never visible
            if (key < S) {
                kp = RING ? key_pos[key] : key;
                ok |= kp >= 0 && kp <= qmax && (window == 0 || kp > qmin - window);
            }
            if constexpr (RING) chunk_pos[i] = kp;  // the softmax's mask reads them here (the barrier below orders it)
        }
        if (!__syncthreads_or(ok)) continue;
        const bool first = !processed;
        processed = true;
        const half* kc = kcs;
        const half* vc = vcs;
        // scores [16, AC]
        for (int kt = warp; kt < AC / 16; kt += 4) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.f);
            if constexpr (FMT != 0) {
                const uint8_t* kb = reinterpret_cast<const uint8_t*>(kc) + (int64_t)(k0 + kt * 16) * kv_row_bytes<FMT>(D);
#pragma unroll 1                                        // unrolled, every group's loads hoist (255 registers)
                for (int g = 0; g < D / 128; ++g) {
                    kv_put16<FMT, SLD>(kv_load16<FMT, D>(kb, g, t & 31), stg, table, t & 31);
                    __syncwarp();
#pragma unroll
                    for (int d = 0; d < 128; d += 16) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                        wmma::load_matrix_sync(a, qs + g * 128 + d, QLD);
                        wmma::load_matrix_sync(b, stg + d, SLD);
                        wmma::mma_sync(acc, a, b, acc);
                    }
                    __syncwarp();
                }
            } else {
                const half* kb = kc + (int64_t)(k0 + kt * 16) * D;
#pragma unroll (D <= 256 ? D / 16 : 8)
                for (int d = 0; d < D; d += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                    wmma::load_matrix_sync(a, qs + d, QLD);
                    wmma::load_matrix_sync(b, kb + d, D);
                    wmma::mma_sync(acc, a, b, acc);
                }
            }
            wmma::store_matrix_sync(ss + kt * 16, acc, AC, wmma::mem_row_major);
        }
        __syncthreads();
        {
            const int qp = qpos[row];
            float mx = -INFINITY;
            for (int i = sub; i < AC; i += 8) {
                const int key = k0 + i;
                bool v = false;
                if (key < S && qp >= 0) {
                    const int kp = RING ? chunk_pos[i] : key;
                    v = kp >= 0 && kp <= (BLK ? qtop[BLK ? row : 0] : qp) && (window == 0 || kp > qp - window);
                }
                const float s = v ? ss[row * AC + i] * scale : -INFINITY;
                ss[row * AC + i] = s;
                mx = fmaxf(mx, s);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            const float old = row_m[row];
            const float nm = fmaxf(old, mx);
            float l = 0.f;
            for (int i = sub; i < AC; i += 8) {
                const float s = ss[row * AC + i];
                const half p = __float2half_rn(nm == -INFINITY ? 0.f : expf(s - nm));
                ps[row * PLD + i] = p;
                l += __half2float(p);
            }
            l += __shfl_xor_sync(0xffffffffu, l, 1);
            l += __shfl_xor_sync(0xffffffffu, l, 2);
            l += __shfl_xor_sync(0xffffffffu, l, 4);
            __syncwarp();
            if (sub == 0) {
                const float alpha = old == -INFINITY ? 0.f : expf(old - nm);
                row_a[row] = alpha;
                row_m[row] = nm;
                row_l[row] = row_l[row] * alpha + l;
            }
        }
        __syncthreads();
        if (!first) {       // the first processed chunk's alpha is 0 and the accumulators are still zero
            float alpha[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) alpha[e] = row_a[orow[e]];
#pragma unroll
            for (int f = 0; f < FR; ++f)
#pragma unroll
                for (int e = 0; e < 8; ++e) oacc[f].x[e] *= alpha[e];
        }
        {
            constexpr int PB = FMT != 0 ? 1 : 4;    // key tiles a batch (AC: 64 or 256); FP16 loads four together
            for (int kb0 = 0; kb0 < AC; kb0 += 16 * PB) {
              [[maybe_unused]] KvRaw<FMT == 0 ? 8 : FMT> raw[PB];
              if constexpr (FMT != 0) {           // this warp's COLS = 128 output values are group `warp`
#pragma unroll
                  for (int u = 0; u < PB; ++u)
                      raw[u] = kv_load16<FMT, D>(reinterpret_cast<const uint8_t*>(vc) + (int64_t)(k0 + kb0 + 16 * u) *
                                                 kv_row_bytes<FMT>(D), warp, t & 31);
              }
#pragma unroll
              for (int u = 0; u < PB; ++u) {
                const int kk = kb0 + 16 * u;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::load_matrix_sync(a, ps + kk, PLD);
                if constexpr (FMT != 0) {
                    kv_put16<FMT, SLD>(raw[u], stg, table, t & 31);
                    __syncwarp();
#pragma unroll
                    for (int f = 0; f < FR; ++f) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                        wmma::load_matrix_sync(b, stg + f * 16, SLD);
                        wmma::mma_sync(oacc[f], a, b, oacc[f]);
                    }
                    __syncwarp();
                } else {
                    const half* vb = vc + (int64_t)(k0 + kk) * D + warp * COLS;
#pragma unroll
                    for (int f = 0; f < FR; ++f) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                        wmma::load_matrix_sync(b, vb + f * 16, D);
                        wmma::mma_sync(oacc[f], a, b, oacc[f]);
                    }
                }
              }
            }
        }
        __syncthreads();
    }
    if (processed) {        // otherwise l == 0 and the merge never reads this split's o
        // Each fragment goes through this warp's 16 x 16 slice of the (no longer read) scores, then out in 64-byte
        // row pieces (fragment stores straight to global memory were slower).
        float* out = po + ((int64_t)split * Rpad + p0) * D + warp * COLS;
        float* slice = ss + warp * 256;
        const int lane = t & 31;
#pragma unroll
        for (int f = 0; f < FR; ++f) {
            wmma::store_matrix_sync(slice, oacc[f], 16, wmma::mem_row_major);
            __syncwarp();
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = h * 32 + lane, r = i >> 2, c = (i & 3) * 4;
                *reinterpret_cast<float4*>(out + (int64_t)r * D + f * 16 + c) = *reinterpret_cast<const float4*>(slice + r * 16 + c);
            }
            __syncwarp();
        }
    }
    if (t < 16) {
        pm[(int64_t)split * Rpad + p0 + t] = row_m[t];
        pl[(int64_t)split * Rpad + p0 + t] = row_l[t];
    }
}

// out[row, :] = sum_s e^(m_s - M) o_s / sum_s e^(m_s - M) l_s, splits with l_s == 0 (or a zero weight) skipped.
// Block (padded row r, 128-value group): pad rows exit; out row = (segment row0) * H + segment-local attention row.
// The live splits are compacted first (split order kept), so the folds visit only them: a decode row's linear cache
// leaves most of its splits empty. The folds are the serial split-order FMAs over the non-zero weights.
// FMT: the folded row is in the codec's rotated basis; the block's 128-value group is rotated back before the store
// (blockDim 128, D a multiple of 128: every thread takes part in the rotation).
template <typename OT, int FMT = 0>
__global__ void __launch_bounds__(128) attn_merge(const float* __restrict__ po, const float* __restrict__ pm,
        const float* __restrict__ pl, int splits, int Rpad, int D, int H, Segs sg, OT* __restrict__ out) {
    extern __shared__ float wts[];          // [splits] weights of the live splits, [splits] their split ids, [splits] l
    int* ids = reinterpret_cast<int*>(wts + splits);
    float* ls = wts + 2 * splits;
    __shared__ float red[4];
    __shared__ int counts[4], live;
    __shared__ float rot[FMT ? 128 : 1];
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int seg = sg.tile_seg[r >> 4], local = sg.tile_r0[r >> 4] + (r & 15);
    if (local >= sg.rows[seg] * H) return;
    float M = -INFINITY;
    for (int s = t; s < splits; s += blockDim.x)
        if (pl[(int64_t)s * Rpad + r] > 0.f) M = fmaxf(M, pm[(int64_t)s * Rpad + r]);
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 16)); M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 4)); M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 2));
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1));
    if (lane == 0) red[warp] = M;
    if (t == 0) live = 0;
    __syncthreads();
    M = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    for (int s0 = 0; s0 < splits; s0 += 128) {
        const int s = s0 + t;
        const float l = s < splits ? pl[(int64_t)s * Rpad + r] : 0.f;
        const float w = l > 0.f ? expf(pm[(int64_t)s * Rpad + r] - M) : 0.f;
        const unsigned on = __ballot_sync(0xffffffffu, w != 0.f);
        if (lane == 0) counts[warp] = __popc(on);
        __syncthreads();
        int at = live + __popc(on & ((1u << lane) - 1u));
        for (int v = 0; v < warp; ++v) at += counts[v];
        if (w != 0.f) {
            wts[at] = w;
            ids[at] = s;
            ls[at] = l;
        }
        __syncthreads();
        if (t == 0) live += counts[0] + counts[1] + counts[2] + counts[3];
        __syncthreads();
    }
    const int n = live;
    // Split order, every thread the same. The l values come from shared memory: read from global memory here, each
    // FMA waited on its own load (one L2 latency per live split: ~60 us at 160 live splits, V100).
    float L = 0.f;
    for (int i = 0; i < n; ++i) L = fmaf(wts[i], ls[i], L);
    const float inv = 1.f / L;
    const int d = blockIdx.y * 128 + t;
    float acc = 0.f;
#pragma unroll 4
    for (int i = 0; i < n; ++i) acc = fmaf(wts[i], po[((int64_t)ids[i] * Rpad + r) * D + d], acc);
    float value = acc * inv;
    if constexpr (FMT != 0) value = tf_rq4::rotate_component<FMT, true>(value, t, rot);
    out[((int64_t)sg.row0[seg] * H + local) * D + d] = cast_out<OT>(value);
}

// The owner constructs a unique pair->padded-row map with -1 for absent local experts.
// Preserve the original separate Torch multiply/add operations, including signed zeros
// and exceptional weights for absent slots; neither FMA nor skipping absent slots is valid.
__global__ void expert_prompt_combine(const float* y, const int64_t* dest, const float* weights,
                                      const int* local, const float* rowmul,
                                      int D, int slots, float* out, int64_t ldo) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= D) return;
    const int64_t pair = int64_t(row) * slots;
    const int64_t first = dest[pair];
    // Scale only real gathered pairs, with a separately rounded multiplication
    // exactly as the former full padded tensor mul_. Missing pairs were +0 after
    // that operation, so they must not read or apply an expert row multiplier.
    const float first_value = first < 0 ? 0.0f
        : __fmul_rn(y[first * D + col], rowmul[int64_t(local[pair]) * D + col]);
    float acc = __fmul_rn(first_value, weights[pair]);
    for (int s = 1; s < slots; ++s) {
        const int64_t at = dest[pair + s];
        const float value = at < 0 ? 0.0f
            : __fmul_rn(y[at * D + col], rowmul[int64_t(local[pair + s]) * D + col]);
        acc = __fadd_rn(acc, __fmul_rn(value, weights[pair + s]));
    }
    out[int64_t(row) * ldo + col] = acc;
}

}  // namespace g4

// ================================================================================================ launchers
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <torch/extension.h>

#ifndef G4_MAX_PROMPT_ROWS  // gemma4_native.MAX_PROMPT_ROWS, the one definition (passed by extension())
#error "G4_MAX_PROMPT_ROWS must be defined by the build"
#endif

using at::Tensor;

namespace {
cudaStream_t stream() { return at::cuda::getCurrentCUDAStream(); }
template <typename T> T* ptr(const Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }
template <typename T> const T* cptr(const Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }
const __nv_bfloat16* bptr(const c10::optional<Tensor>& t) {
    return t.has_value() ? reinterpret_cast<const __nv_bfloat16*>(t->data_ptr()) : nullptr;
}
}  // namespace

namespace {
// Row tiles. A call of M rows runs ceil(M / T) tiles of T rows on grid.y (instance MAXM = T; the last tile may be
// partial, except T = 5, chosen only for whole tiles). A row's arithmetic never depends on T (MAXM only bounds the
// rows one thread walks), so the tile is a pure speed choice, bitwise row-count invariant. Tiles measured on V100 at
// the Gemma 4 26B rank shapes (single GPU, 1..40 rows, build-cache/g4p/rows kb sweep 2026-11-19): 8- and 16-row
// tiles lose to 5/6-row tiles from 6 rows on (register pressure, fewer blocks); GEGLU gate/up prefers one row per
// tile up to 16 rows (2x faster at 2..16 rows), the router two. Few-row plain calls take one-row tiles instead (see
// w4_rows_cuda).
int w4_tile(int64_t M, bool geglu) {
    if (geglu) return M <= 16 ? 1 : 3;
    if (M <= 1) return 1;
    return M % 5 == 0 ? 5 : 6;
}

// Batched weight loads (w4_dot U = 2) for one-row tiles over K >= 2048 in grids of at most W4_BATCH_BLOCKS blocks:
// too few warps to hide a load latency per group (V100, cold weights cycled past L2, 2026-12-20, bitwise equal):
// qkv N1024 K2816 1 row 8.42 -> 7.15 us, 2 rows 9.40 -> 8.56, N1536 1 row 10.62 -> 10.24, dense GEGLU N264 1-3
// rows 0.80-0.95x, expert gate/up 1 row 0.97x. Larger grids (N1536 2-3 rows, 192 blocks: 1.04-1.10x) and K 512
// (one group per lane: 1.15x) lose.
constexpr int64_t W4_BATCH_BLOCKS = 176;
bool w4_batch(int64_t K, int64_t blocks) { return K >= 2048 && blocks <= W4_BATCH_BLOCKS; }

template <bool GEGLU, int R, int L>
void w4_rows_launch(const Tensor& x, int64_t M, const Tensor& codes, const Tensor& scales, const Tensor& rowmul,
                    int64_t N, int64_t K, Tensor& out, int64_t ldo, int T) {
    if (M <= 0) return;                   // an empty call writes nothing (a zero-height grid is a launch error)
    const int64_t per_block = g4::WARPS * (32 / L) * R;
    const dim3 grid((N + per_block - 1) / per_block, (M + T - 1) / T);
    const int64_t ldx = x.stride(0);
#define G4_ROWS(MM, U) g4::w4_rows<MM, GEGLU, R, L, U><<<grid, 256, 0, stream()>>>(cptr<float>(x), ldx, (int)M, \
        cptr<uint8_t>(codes), cptr<uint8_t>(scales), cptr<float>(rowmul), (int)N, (int)K, ptr<float>(out), ldo)
    // Only the tiles w4_rows_cuda selects are instantiated: GEGLU 1 or 3 rows, plain 1, 5 (whole tiles) or 6;
    // batched loads only for full-warp one-row tiles.
    if (T == 1) {
        if constexpr (L == 32) {
            if (w4_batch(K, (int64_t)grid.x * grid.y)) { G4_ROWS(1, 2); return; }
        }
        G4_ROWS(1, 1);
    } else if constexpr (GEGLU) {
        G4_ROWS(3, 1);
    } else if (T == 5) {
        G4_ROWS(5, 1);
    } else {
        G4_ROWS(6, 1);
    }
#undef G4_ROWS
}
}  // namespace

// Half-warp subgroups for <= 16 groups, else full warps; outputs per subgroup reuse each activation load (4 plain,
// 2 GEGLU pairs), dropping to 2/1 for narrow matrices. One-row calls take 2 outputs on wide matrices (more blocks:
// 1.25x faster) and narrow GEGLU 2 pairs from 32 rows (measured). Outputs per subgroup never change an output's
// arithmetic (each output's group stride and reduction depend on L only), so every choice is bitwise row-count
// invariant.
// Few-row plain calls take 2 outputs per subgroup in one-row tiles (2-7 rows when K >= 2048, else 2-6), and
// half-warp plain calls one-row tiles up to 16 rows: more warps on small matrices that otherwise leave most SMs
// idle (V100, cold weights cycled past L2, 2026-12-20, every variant bitwise equal): qkv N1024 K2816 3 rows
// 16.7 -> 10.6 us, 6 rows 26.1 -> 15.1, N1536 3 rows 17.1 -> 13.3; o_proj N2816 K512 2 rows 6.4 -> 4.9; dense
// down K256 5 rows 6.9 -> 5.1, 16 rows 14.1 -> 11.9. From 8 rows (7 below K 2048) the default tiles were as fast,
// and so was the whole 5-row tile on N >= 1536 (16.7 us against 18.3).
void w4_rows_cuda(const Tensor& x, int64_t M, const Tensor& codes, const Tensor& scales, const Tensor& rowmul,
                  int64_t N, int64_t K, Tensor& out, int64_t ldo, bool geglu) {
    const bool half_warp = K / 16 <= 16;
    const bool wide = N >= 1024;
    const int T = w4_tile(M, geglu);
    if (geglu) {
        if (half_warp) w4_rows_launch<true, 1, 16>(x, M, codes, scales, rowmul, N, K, out, ldo, T);
        else if (wide || M >= 32) w4_rows_launch<true, 2, 32>(x, M, codes, scales, rowmul, N, K, out, ldo, T);
        else w4_rows_launch<true, 1, 32>(x, M, codes, scales, rowmul, N, K, out, ldo, T);
    } else if (half_warp) {
        w4_rows_launch<false, 2, 16>(x, M, codes, scales, rowmul, N, K, out, ldo, M <= 16 ? 1 : T);
    } else if (M >= 2 && M <= (K >= 2048 ? 7 : 6) && !(M == 5 && N >= 1536)) {
        w4_rows_launch<false, 2, 32>(x, M, codes, scales, rowmul, N, K, out, ldo, 1);
    } else {
        if (wide && M > 1) w4_rows_launch<false, 4, 32>(x, M, codes, scales, rowmul, N, K, out, ldo, T);
        else w4_rows_launch<false, 2, 32>(x, M, codes, scales, rowmul, N, K, out, ldo, T);
    }
}

void w4_expert_gateup_cuda(const Tensor& x, int64_t pairs, int64_t slots, const Tensor& local, const Tensor& codes,
                           const Tensor& scales, const Tensor& rowmul, int64_t W, int64_t K, Tensor& act) {
    // One output (gate + up row) per warp: twice the blocks of two, 1.07-1.7x faster at 1..40 rows (measured).
    constexpr int R = 1;
    const dim3 grid((W + g4::WARPS * R - 1) / (g4::WARPS * R), pairs);
#define G4_GATEUP(U) g4::w4_expert_gateup<R, U><<<grid, 256, 0, stream()>>>(cptr<float>(x), x.stride(0), (int)slots, \
        cptr<int>(local), cptr<uint8_t>(codes), cptr<uint8_t>(scales), cptr<float>(rowmul), (int)W, (int)K, ptr<float>(act))
    if (w4_batch(K, (int64_t)grid.x * grid.y)) G4_GATEUP(2);
    else G4_GATEUP(1);
#undef G4_GATEUP
}

void w4_expert_down_cuda(const Tensor& act, int64_t M, int64_t slots, const Tensor& local, const Tensor& weight,
                         const Tensor& codes, const Tensor& scales, const Tensor& rowmul, int64_t N, int64_t W,
                         Tensor& out, int64_t ldo) {
    TORCH_CHECK(W / 16 <= 16, "expert down keeps at most 16 input groups per half-warp");
    const dim3 grid((N + g4::WARPS * 2 - 1) / (g4::WARPS * 2), M);
    g4::w4_expert_down<<<grid, 256, 0, stream()>>>(cptr<float>(act), (int)slots, cptr<int>(local),
        cptr<float>(weight), cptr<uint8_t>(codes), cptr<uint8_t>(scales), cptr<float>(rowmul), (int)N, (int)W,
        ptr<float>(out), ldo);
}

void w4_dequant_cuda(const Tensor& codes, const Tensor& scales, int64_t N, int64_t K, Tensor& out) {
    const int64_t total = N * (K / 8);
    if (reinterpret_cast<uintptr_t>(out.data_ptr()) % alignof(uint4) == 0)
        g4::w4_dequant<true><<<(total + 255) / 256, 256, 0, stream()>>>(cptr<uint8_t>(codes), cptr<uint8_t>(scales), N,
            (int)K, ptr<half>(out));
    else
        g4::w4_dequant<false><<<(total + 255) / 256, 256, 0, stream()>>>(cptr<uint8_t>(codes), cptr<uint8_t>(scales), N,
            (int)K, ptr<half>(out));
}

void expert_prompt_combine_cuda(const Tensor& y, const Tensor& dest, const Tensor& weights,
                               const Tensor& local, const Tensor& rowmul, Tensor& out) {
    TORCH_CHECK(y.is_cuda() && dest.device() == y.device() && weights.device() == y.device()
                && local.device() == y.device() && rowmul.device() == y.device() && out.device() == y.device(),
                "expert prompt combine requires tensors on one CUDA device");
    TORCH_CHECK(y.scalar_type() == at::kFloat && weights.scalar_type() == at::kFloat
                && out.scalar_type() == at::kFloat && rowmul.scalar_type() == at::kFloat
                && dest.scalar_type() == at::kLong && local.scalar_type() == at::kInt,
                "expert prompt combine requires FP32 values, int64 destinations and int32 local experts");
    TORCH_CHECK(y.dim() == 2 && dest.dim() == 2 && weights.sizes() == dest.sizes()
                && local.sizes() == dest.sizes() && rowmul.dim() == 2 && out.dim() == 2,
                "expert prompt combine requires matrices and matching destination/weight shapes");
    TORCH_CHECK(y.is_contiguous() && dest.is_contiguous() && weights.is_contiguous()
                && local.is_contiguous() && rowmul.is_contiguous()
                && out.stride(1) == 1 && out.stride(0) >= out.size(1),
                "expert prompt combine requires contiguous inputs and disjoint contiguous output rows");
    TORCH_CHECK(y.size(0) > 0 && y.size(1) == g4::MAXD && dest.size(0) > 0 && dest.size(0) <= G4_MAX_PROMPT_ROWS
                && dest.size(1) == 8 && out.size(0) == dest.size(0) && out.size(1) == y.size(1),
                "expert prompt combine requires 1..", G4_MAX_PROMPT_ROWS, " rows, 8 slots and hidden width 2816");
    TORCH_CHECK(rowmul.size(0) > 0 && rowmul.size(1) == y.size(1),
                "expert prompt combine requires one multiplier row per original expert");
    // Destination values are owned routing output: -1 or a valid row of y, proved when
    // building dest from the unique sorted pairs. Every valid pair's local ID selects
    // that packed row's original expert, even with unequal group widths; absent IDs are
    // never dereferenced. An all-absent map may use an unread dummy y row. No host sync is needed.
    const dim3 grid((y.size(1) + 255) / 256, dest.size(0));
    g4::expert_prompt_combine<<<grid, 256, 0, stream()>>>(cptr<float>(y), cptr<int64_t>(dest),
        cptr<float>(weights), cptr<int>(local), cptr<float>(rowmul), (int)y.size(1), (int)dest.size(1),
        ptr<float>(out), out.stride(0));
}

namespace {
// Row tiles as for w4_rows (see w4_tile). BF16 head: 4-row tiles from 7 to 16 rows, 5 on whole 5-row tiles, else
// the 16-row tile (32 rows: 16 measured fastest). Six rows take one 8-row tile, one pass over the 184 MB weights
// instead of two (470.5 -> 441.6 us, V100 2026-12-20; seven and eight rows were slower in one tile).
int bf16_tile(int64_t M) {
    if (M <= 1) return 1;
    if (M <= 4) return 4;
    if (M == 6) return 8;
    if (M % 5 == 0) return 5;
    return M <= 16 ? 4 : 16;
}

template <int R>
void bf16_launch(const Tensor& x, int64_t M, const Tensor& w, int64_t N, int64_t K, Tensor& out, int64_t ldo,
                 double softcap) {
    if (M <= 0) return;
    const int T = bf16_tile(M);
    const dim3 grid((N + g4::WARPS * R - 1) / (g4::WARPS * R), (M + T - 1) / T);
    const int64_t ldx = x.stride(0);
#define G4_BF(MM) g4::bf16_rows<MM, R><<<grid, 256, 0, stream()>>>(cptr<float>(x), ldx, (int)M, \
        cptr<__nv_bfloat16>(w), (int)N, (int)K, ptr<float>(out), ldo, (float)softcap)
    switch (T) {
        case 1: G4_BF(1); break;
        case 4: G4_BF(4); break;
        case 5: G4_BF(5); break;
        case 8: G4_BF(8); break;
        default: G4_BF(16); break;
    }
#undef G4_BF
}

template <int R, int T>
void i8_launch(const Tensor& x, int64_t M, const Tensor& w, const Tensor& scale, int64_t N, int64_t K, Tensor& out,
               int64_t ldo, double softcap) {
    if (M <= 0) return;
    constexpr int BN = g4::I8_WARPS * R;
    const dim3 grid((N + BN - 1) / BN, (M + T - 1) / T);
    g4::i8_rows<T, R><<<grid, 32 * g4::I8_WARPS, 0, stream()>>>(cptr<float>(x), x.stride(0), (int)M, cptr<int8_t>(w),
        cptr<float>(scale), (int)N, (int)K, ptr<float>(out), ldo, (float)softcap);
}
}  // namespace

void bf16_rows_cuda(const Tensor& x, int64_t M, const Tensor& w, int64_t N, int64_t K, Tensor& out, int64_t ldo,
                    double softcap) {
    if (N >= 1024) bf16_launch<4>(x, M, w, N, K, out, ldo, softcap);
    else bf16_launch<1>(x, M, w, N, K, out, ldo, softcap);
}

// DFlash INT8 rows (private proposal copies). Outputs per warp (R) and row tiles (T) never change an output's
// arithmetic, so every choice is bitwise row-count invariant. The vocabulary head keeps 4 outputs and 4-row tiles
// (5 on five rows). Other matrices at 2..12 rows take 4 outputs in one-row tiles: more blocks on these small
// matrices (V100, cold weights cycled past L2, 2026-12-20, drafter shapes, every variant bitwise equal): N1280 K2816
// 4 rows 16.4 -> 9.6 us, 6 rows 22.3 -> 12.2; N1408 4 rows 18.7 -> 12.7; N768 5 rows 11.8 -> 10.1; fc N352 K14080
// 10 rows 50.0 -> 31.2; the sum over the six shapes is lower at every row count from 2 to 12. The narrow fc keeps
// 2 outputs at 2..4 rows (17.7 against 21.3 us), and one row takes 2 outputs (N1408 9.2 -> 8.2). Past 12 rows the
// previous tiles stay (one-row tiles lost on N1408 at 16 rows, 35.7 -> 41.5 us): 2 outputs in 3-row tiles below
// N 1024, else 4 outputs in 6-row tiles (one-row tiles at K <= 512).
void i8_rows_cuda(const Tensor& x, int64_t M, const Tensor& w, const Tensor& scale, int64_t N, int64_t K, Tensor& out,
                  int64_t ldo, double softcap) {
#define G4_I8(R, T) i8_launch<R, T>(x, M, w, scale, N, K, out, ldo, softcap)
    if (N >= 16384) {
        if (M <= 1) G4_I8(4, 1);
        else if (M == 5) G4_I8(4, 5);
        else G4_I8(4, 4);
    } else if (M <= 1 || (M <= 4 && N < 512)) G4_I8(2, 1);
    else if (M <= 12) G4_I8(4, 1);
    else if (N < 1024) G4_I8(2, 3);
    else if (K <= 512) G4_I8(4, 1);
    else G4_I8(4, 6);
#undef G4_I8
}

// Router: two-row tiles beyond one row (measured 1.0-1.6x faster than 4..16-row tiles at 3..40 rows).
void router_cuda(const Tensor& x, int64_t M, const Tensor& w, int64_t E, int64_t K, Tensor& logits, Tensor& counter,
                 int64_t topk, const Tensor& scale, int64_t first, int64_t count, Tensor& ids, Tensor& weights,
                 Tensor& local) {
    if (M <= 0) return;
    const int T = M <= 1 ? 1 : 2;
    TORCH_CHECK(E <= 256 && topk <= 8 && counter.numel() >= (M + T - 1) / T,
                "fused router serves <= 256 experts, top-k <= 8 and needs one counter per 2-row tile");
    const dim3 grid((E + 1) / 2, (M + T - 1) / T);
#define G4_RT(MM) g4::router<MM><<<grid, 256, 0, stream()>>>(cptr<float>(x), x.stride(0), (int)M, \
        cptr<__nv_bfloat16>(w), (int)E, (int)K, ptr<float>(logits), ptr<int>(counter), (int)topk, \
        cptr<__nv_bfloat16>(scale), (int)first, (int)count, ptr<int>(ids), ptr<float>(weights), ptr<int>(local))
    if (T == 1) G4_RT(1); else G4_RT(2);
#undef G4_RT
}

void route_cuda(const Tensor& logits, int64_t M, int64_t E, int64_t topk, const Tensor& scale, int64_t first,
                int64_t count, Tensor& ids, Tensor& weights, Tensor& local) {
    g4::route<<<M, 128, 0, stream()>>>(cptr<float>(logits), (int)E, (int)topk, cptr<__nv_bfloat16>(scale),
        (int)first, (int)count, ptr<int>(ids), ptr<float>(weights), ptr<int>(local));
}

void rms_cuda(const Tensor& x, int64_t M, const c10::optional<Tensor>& w, int64_t D, double eps, double mul,
              Tensor& out) {
    if (out.scalar_type() == at::kHalf)
        g4::rms<half><<<M, g4::NT, 0, stream()>>>(cptr<float>(x), x.stride(0), bptr(w), (int)D, (float)eps,
            (float)mul, ptr<half>(out), out.stride(0));
    else
        g4::rms<float><<<M, g4::NT, 0, stream()>>>(cptr<float>(x), x.stride(0), bptr(w), (int)D, (float)eps,
            (float)mul, ptr<float>(out), out.stride(0));
}

void attn_tail_cuda(const Tensor& o, int64_t M, int64_t world, int64_t pstride, Tensor& h, const Tensor& w_pa, const Tensor& w_pf,
                    const Tensor& w_pf2, const Tensor& w_router, double root, double eps, Tensor& dense,
                    Tensor& expert, Tensor& router) {
    TORCH_CHECK(h.size(1) == g4::MAXD, "attn_tail is compiled for hidden 2816");
#define G4_AT(T) g4::attn_tail<T><<<M, g4::TT, 0, stream()>>>(cptr<float>(o), o.stride(-2), (int)world, pstride, \
        ptr<float>(h), \
        cptr<__nv_bfloat16>(w_pa), cptr<__nv_bfloat16>(w_pf), cptr<__nv_bfloat16>(w_pf2), \
        cptr<__nv_bfloat16>(w_router), (float)root, (float)eps, ptr<T>(dense), ptr<T>(expert), ptr<float>(router))
    if (dense.scalar_type() == at::kHalf) G4_AT(half); else G4_AT(float);
#undef G4_AT
}

void ffn_tail_cuda(const Tensor& red, int64_t M, int64_t world, int64_t pstride, Tensor& h, const Tensor& w1, const Tensor& w2, const Tensor& w_out,
                   const Tensor& scalar, const Tensor& w_next, double eps, Tensor& next,
                   const c10::optional<Tensor>& tap) {
    TORCH_CHECK(h.size(1) == g4::MAXD, "ffn_tail is compiled for hidden 2816");
    float* tp = tap.has_value() ? reinterpret_cast<float*>(tap->data_ptr()) : nullptr;
    const int64_t ldt = tap.has_value() ? tap->stride(0) : 0;
#define G4_FT(T) g4::ffn_tail<T><<<M, g4::TT, 0, stream()>>>(cptr<float>(red), (int)world, pstride, ptr<float>(h), \
        cptr<__nv_bfloat16>(w1), cptr<__nv_bfloat16>(w2), cptr<__nv_bfloat16>(w_out), cptr<__nv_bfloat16>(scalar), \
        cptr<__nv_bfloat16>(w_next), (float)eps, ptr<T>(next), tp, ldt)
    if (next.scalar_type() == at::kHalf) G4_FT(half); else G4_FT(float);
#undef G4_FT
}

void residual_rms_cuda(const Tensor& parts, int64_t M, int64_t world, int64_t pstride, Tensor& h,
                       const c10::optional<Tensor>& w, double eps, const c10::optional<Tensor>& out) {
    TORCH_CHECK(h.size(1) == g4::MAXD && world >= 1 && world <= 8 && w.has_value() == out.has_value(),
                "residual_rms: hidden 2816, 1..8 rank parts, a norm weight with its output");
    if (M <= 0) return;
    g4::residual_rms<<<M, g4::TT, 0, stream()>>>(cptr<float>(parts), parts.stride(-2), (int)world, pstride,
        ptr<float>(h), bptr(w), (float)eps, out.has_value() ? out->data_ptr<float>() : nullptr);
}

void silu_mul_cuda(const Tensor& gu, int64_t M, int64_t width, Tensor& act) {
    if (M <= 0) return;
    const dim3 grid((width + 255) / 256, M);
    g4::silu_mul<<<grid, 256, 0, stream()>>>(cptr<float>(gu), gu.stride(0), (int)width, ptr<float>(act));
}

void row_packet_cuda(const Tensor& x, int64_t M, int64_t n, int64_t id0, Tensor& out) {
    if (M <= 0) return;
    g4::row_packet<<<M, 1024, 0, stream()>>>(cptr<float>(x), x.stride(0), (int)n, (int)id0, ptr<float>(out));
}

void draft_verify_cuda(const Tensor& recv, const Tensor& ids, int64_t n, Tensor& proposals, Tensor& verify) {
    const int rows = ids.size(0);
    if (rows <= 0) return;
    g4::draft_verify<<<1, 512, 0, stream()>>>(cptr<float>(recv), (int)recv.size(0), (int)recv.size(1),
        cptr<int64_t>(ids), rows, (int)n, ptr<int64_t>(proposals), ptr<int64_t>(verify));
}

void embed_cuda(const Tensor& ids, int64_t M, const Tensor& table, int64_t D, double mul, Tensor& out) {
    g4::embed<<<M, 256, 0, stream()>>>(cptr<int64_t>(ids), cptr<__nv_bfloat16>(table), (int)D, (float)mul,
        ptr<float>(out));
}

void qkv_prep_cuda(const Tensor& x, int64_t M, int64_t Hq, int64_t D, int64_t v_mode, const Tensor& qw, const Tensor& kw,
                   const Tensor& inv_freq, const Tensor& row_pos, const Tensor& row_slot, Tensor& qout,
                   const Tensor& ktab, const Tensor& vtab, const c10::optional<Tensor>& ptab, int64_t ring, double eps,
                   int64_t fmt) {
    const dim3 grid(M, Hq + 2);
    TORCH_CHECK(fmt == 0 || ((fmt == 8 || fmt == 11) && D == 512 && ring == 0 && !ptab.has_value()),
                "quantized KV (format 8 or 11) is for linear 512-wide caches");
#define G4_QP(T, F) g4::qkv_prep<T, F><<<grid, D / 2, 0, stream()>>>(cptr<float>(x), x.stride(0), (int)Hq, (int)D, \
        (int)v_mode, cptr<__nv_bfloat16>(qw), cptr<__nv_bfloat16>(kw), cptr<float>(inv_freq), cptr<int>(row_pos), \
        cptr<int>(row_slot), ptr<T>(qout), cptr<int64_t>(ktab), cptr<int64_t>(vtab), \
        ptab.has_value() ? cptr<int64_t>(*ptab) : nullptr, (int)ring, (float)eps)
#define G4_QPF(F) do { if (qout.scalar_type() == at::kHalf) G4_QP(half, F); else G4_QP(float, F); } while (0)
    if (fmt == 8) G4_QPF(8); else if (fmt == 11) G4_QPF(11); else G4_QPF(0);
#undef G4_QPF
#undef G4_QP
}

namespace {
g4::Segs segs(const Tensor& seg) {
    // seg: int32 [6, ...] rows: slot, pos, rows, row0 (per segment), tile_seg, tile_r0 (per tile); one stride.
    const int* b = cptr<int>(seg);
    const int64_t s = seg.stride(0);
    return g4::Segs{b, b + s, b + 2 * s, b + 3 * s, b + 4 * s, b + 5 * s};
}

template <int D, int AC, bool RING, int FMT = 0, bool BLK = false>
void attn_launch(const Tensor& q, int64_t H, const Tensor& ktab, const Tensor& vtab,
                 const c10::optional<Tensor>& ptab, const g4::Segs& sg, int64_t tiles, int64_t S, int64_t window,
                 int64_t noncausal, const int* qhi, double scale, int64_t chunks, int64_t splits, Tensor& po,
                 Tensor& pm, Tensor& pl) {
    static bool configured = false;
    const size_t bytes = g4::AttnSmem<D, AC, FMT>::bytes;
    if (!configured) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(g4::attn_split<D, AC, RING, FMT, BLK>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
        configured = true;
    }
    const dim3 grid(tiles, splits);
    g4::attn_split<D, AC, RING, FMT, BLK><<<grid, 128, bytes, stream()>>>(cptr<half>(q), (int)H, cptr<int64_t>(ktab),
        cptr<int64_t>(vtab), ptab.has_value() ? cptr<int64_t>(*ptab) : nullptr, sg, (int)S, (int)window,
        (int)noncausal, qhi, (float)scale, (int)chunks, ptr<float>(po), ptr<float>(pm), ptr<float>(pl), (int)(tiles * 16));
}
}  // namespace

// seg: int32 [6, >= max(segments, tiles)] (see segs). small: every segment has rows x H <= 16 (64-key chunks).
// po: FP32 [splits, tiles * 16, D], 16-byte aligned (attn_split stores float4s); pm, pl: FP32 [splits, tiles * 16].
// qhi: int32 [forward rows], each row's last visible key position (attn_split BLK): 256-wide rings, causal rows only.
void attn_cuda(const Tensor& q, int64_t H, int64_t D, const Tensor& ktab, const Tensor& vtab,
               const c10::optional<Tensor>& ptab, const Tensor& seg, int64_t tiles, bool small, int64_t S,
               int64_t window, int64_t noncausal, double scale, int64_t chunks, int64_t splits, Tensor& po, Tensor& pm,
               Tensor& pl, Tensor& out, int64_t fmt, const c10::optional<Tensor>& qhi) {
    const g4::Segs sg = segs(seg);
    const bool ring = ptab.has_value();
    // The merge keeps 12 bytes a split in its default 48 KB of dynamic shared memory; splits are gridDim.y.
    TORCH_CHECK(splits >= 1 && splits <= 4096, "attention splits must be 1 to 4096");
    TORCH_CHECK(fmt == 0 || ((fmt == 8 || fmt == 11) && D == 512 && !ring),
                "quantized KV (format 8 or 11) is for linear 512-wide caches");
#define G4_ATT(DD) (small ? (ring ? attn_launch<DD, 64, true> : attn_launch<DD, 64, false>) \
                          : (ring ? attn_launch<DD, 256, true> : attn_launch<DD, 256, false>)) \
        (q, H, ktab, vtab, ptab, sg, tiles, S, window, noncausal, nullptr, scale, chunks, splits, po, pm, pl)
#define G4_ATTQ(F) (small ? attn_launch<512, 64, false, F> : attn_launch<512, 256, false, F>) \
        (q, H, ktab, vtab, ptab, sg, tiles, S, window, noncausal, nullptr, scale, chunks, splits, po, pm, pl)
    if (qhi.has_value()) {
        TORCH_CHECK(ring && D == 256 && noncausal == 0 && fmt == 0, "visual blocks: causal 256-wide ring attention");
        TORCH_CHECK(qhi->is_cuda() && qhi->scalar_type() == at::kInt && qhi->is_contiguous() && qhi->dim() == 1,
                    "qhi must be a contiguous CUDA int32 row table");
        const int* b = cptr<int>(*qhi);
        (small ? attn_launch<256, 64, true, 0, true> : attn_launch<256, 256, true, 0, true>)
            (q, H, ktab, vtab, ptab, sg, tiles, S, window, noncausal, b, scale, chunks, splits, po, pm, pl);
    } else if (fmt == 8) G4_ATTQ(8);
    else if (fmt == 11) G4_ATTQ(11);
    else if (D == 128) G4_ATT(128);
    else if (D == 256) G4_ATT(256);
    else if (D == 512) G4_ATT(512);
    else TORCH_CHECK(false, "attention head width must be 128, 256 or 512");
#undef G4_ATTQ
#undef G4_ATT
    // D is 128, 256 or 512 past the dispatch above: the merge's D / 128 groups are whole.
    const size_t bytes = splits * (2 * sizeof(float) + sizeof(int));
    const int Rpad = (int)(tiles * 16);
#define G4_MERGE(T, F) g4::attn_merge<T, F><<<dim3(Rpad, D / 128), 128, bytes, stream()>>>(cptr<float>(po), cptr<float>(pm), \
        cptr<float>(pl), (int)splits, Rpad, (int)D, (int)H, sg, ptr<T>(out))
#define G4_MERGEF(F) do { if (out.scalar_type() == at::kHalf) G4_MERGE(half, F); else G4_MERGE(float, F); } while (0)
    if (fmt == 8) G4_MERGEF(8); else if (fmt == 11) G4_MERGEF(11); else G4_MERGEF(0);
#undef G4_MERGEF
#undef G4_MERGE
}
