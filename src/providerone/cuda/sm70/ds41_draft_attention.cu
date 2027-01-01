// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 DSpark draft attention (SM70), everything between the q_b / kv projections and the output projection
// in one launch: the kv rows' RMS norm, RoPE and FP8 QDQ; the queries' RoPE; the scores of a request's 5 rows against
// its 128 window rows and its own 5 kv rows (non-causal), softmax with the head's sink; the values; their inverse
// RoPE and FP8 QDQ. One CTA per (request, head).
//
// store_kernel: the same kv chain for context rows (verified tokens), stored in the three stages' window rings.
//
// Arithmetic: products of FP16 values on tensor cores with FP32 sums in a fixed order per output, FP16 cuts of the kv
// row, the rotated values, the probabilities and the output as in the oracle (dspark_reference.py). A request's rows
// do not depend on the other requests. Built with --fmad=false (ds41_rotor_rope.cuh's helpers).
#include "ds41_draft_attention_launch.h"
#include "ds41_rotor_rope.cuh"

namespace ds41_draft_attention {
namespace {

constexpr int kWarps = 8, kThreads = 32 * kWarps;  // a thread owns dims 2 t and 2 t + 1 of a 512 row
constexpr int kKeys = kWindow + kBlock, kPieces = (kKeys + 7) / 8, kChunk = 16, kRope = 64;
static_assert(2 * kThreads == kDim);

__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
// One mma.m8n8k4 holds four 8 x 8 products: lane l multiplies row act_row(l) of 8 with column col_row(l) of 32, and
// its sum e belongs to row out_row(l, e) and column out_col(l, e).
__device__ __forceinline__ int act_row(int lane) { return (lane & 3) + ((lane & 16) ? 4 : 0); }
__device__ __forceinline__ int col_row(int lane) { return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0); }
__device__ __forceinline__ int out_row(int lane, int e) { return (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1); }
__device__ __forceinline__ int out_col(int lane, int e) {
  return ((lane >> 2) & 3) * 8 + ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
}

// Loads that leave where they stand.
__device__ __forceinline__ uint4 load_keys(const uint4* from) {
  uint4 v;
  asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(from) : "memory");
  return v;
}
__device__ __forceinline__ half2 load_pair(const half* from) {
  uint32_t v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(from) : "memory");
  return *reinterpret_cast<const half2*>(&v);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  return v;
}

// This thread's rotation of the row at position anchor + j (dims 448..511; others: none).
template <int N>
struct Turn {
  float c[N], s[N], frequency;
  bool on;
  __device__ __forceinline__ explicit Turn(const float* frequencies)
      : on(static_cast<int>(threadIdx.x) >= (kDim - kRope) / 2) {
    if (on) frequency = __ldg(frequencies + threadIdx.x - (kDim - kRope) / 2);
  }
  __device__ __forceinline__ void set(int j, int64_t position) {
    if (on) sincosf(static_cast<float>(position) * frequency, &s[j], &c[j]);
  }
};
template <int N>
__device__ __forceinline__ half2 rotate(const Turn<N>& turn, int j, half2 v, bool inverse) {
  if (!turn.on) return v;
  const float2 x = __half22float2(v);
  const float c = turn.c[j], s = inverse ? -turn.s[j] : turn.s[j];
  return __floats2half2_rn(x.x * c - x.y * s, x.x * s + x.y * c);
}

// FP8 QDQ of N 512 rows per 128 values (a pair of warps); line: shared [8][N].
template <int N>
__device__ __forceinline__ void quantize(half2 (&v)[N], float* line) {
  const int warp = threadIdx.x / 32;
#pragma unroll
  for (int j = 0; j < N; ++j) {
    const float2 x = __half22float2(v[j]);
    const float m = warp_max(fmaxf(fabsf(x.x), fabsf(x.y)));
    if (threadIdx.x % 32 == 0) line[warp * N + j] = m;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < N; ++j) {
    const float scale = ds41_rotor::qdq_scale(fmaxf(line[warp * N + j], line[(warp ^ 1) * N + j]));
    const float inverse = ds41_rotor::qdq_inverse(scale);
    const float2 x = __half22float2(v[j]);
    v[j] = __halves2half2(ds41_rotor::qdq_value(x.x, scale, inverse), ds41_rotor::qdq_value(x.y, scale, inverse));
  }
  __syncthreads();
}

// v: this thread's values of N kv projection rows -> RMS norm, RoPE, FP8 QDQ.
template <int N>
__device__ __forceinline__ void finish_kv(half2 (&v)[N], const Turn<N>& turn, const float* kv_norm, float eps,
                                          float* line) {
  const int warp = threadIdx.x / 32;
  const float2 norm = __ldg(reinterpret_cast<const float2*>(kv_norm) + threadIdx.x);
#pragma unroll
  for (int j = 0; j < N; ++j) {
    const float2 x = __half22float2(v[j]);
    const float squares = warp_sum(x.x * x.x + x.y * x.y);
    if (threadIdx.x % 32 == 0) line[warp * N + j] = squares;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < N; ++j) {
    float squares = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) squares += line[w * N + j];
    const float r = rsqrtf(squares * (1.f / kDim) + eps);
    const float2 x = __half22float2(v[j]);
    v[j] = rotate(turn, j, __floats2half2_rn(x.x * r * norm.x, x.y * r * norm.y), false);
  }
  __syncthreads();
  quantize(v, line);
}

__global__ void __launch_bounds__(kThreads, 2) attend_kernel(Args a) {
  __shared__ uint4 query[kDim];                 // [64 pieces of 8 dims][8 rows], rows past 4 zero
  __shared__ __align__(16) half own[kBlock][kDim];      // the request's kv rows
  __shared__ uint4 keys[kChunk][kDim / 8];      // window rows of one chunk; before: the scores' partial sums
  __shared__ uint4 probability[kPieces * 8];    // [pieces of 8 keys][8 rows]
  __shared__ float line[kWarps * kBlock];
  float* partial = reinterpret_cast<float*>(keys);      // [warp][2][256]
  const int t = threadIdx.x, lane = t % 32, warp = t / 32, head = blockIdx.x, request = blockIdx.y;
  const int64_t slot = a.slots[request], anchor = a.anchors[request], first = anchor - kWindow;
  const int64_t start = a.window_start[slot];
  const uint4* window = reinterpret_cast<const uint4*>(a.ring + slot * a.slot_stride);
  const auto row_of = [&](int k) { return window + ((first + k) & (a.ring_rows - 1)) * (kDim / 8); };

  // The first keys of the scores are on their way while the rows below are prepared (asm: ptxas moves a plain load down
  // to its use, behind them).
  constexpr int batch = 8, span = kDim / 8 / 2;  // a warp: 32 window keys, half of the dims
  const int tile = warp >> 1, half_first = (warp & 1) * span;
  const uint4* key = row_of(tile * 32 + col_row(lane)) + half_first;
  uint4 k[batch];
#pragma unroll
  for (int i = 0; i < batch; ++i) k[i] = load_keys(key + i);

  Turn<kBlock> turn(a.frequencies);
  half2 q[kBlock], v[kBlock];
  {
#pragma unroll
    for (int j = 0; j < kBlock; ++j) {
      const int64_t row = request * int64_t(kBlock) + j;
      q[j] = load_pair(a.queries + (row * kHeads + head) * kDim + 2 * t);
      v[j] = load_pair(a.kv + row * kDim + 2 * t);
    }
#pragma unroll
    for (int j = 0; j < kBlock; ++j) {
      turn.set(j, anchor + j);
      reinterpret_cast<half2*>(query + t / 4 * 8 + j)[t % 4] = rotate(turn, j, q[j], false);
    }
#pragma unroll
    for (int j = kBlock; j < 8; ++j) reinterpret_cast<half2*>(query + t / 4 * 8 + j)[t % 4] = __float2half2_rn(0.f);
    finish_kv(v, turn, a.kv_norm, a.eps, line);
#pragma unroll
    for (int j = 0; j < kBlock; ++j) reinterpret_cast<half2*>(own[j])[t] = v[j];
    __syncthreads();
  }

  // Scores: warp sums of 32 window keys x 256 dims and of the 5 own keys x 64 dims.
  float acc[8] = {}, mine[8] = {};
  for (int p = 0; p < span; p += batch) {
    uint4 next[batch];
    if (p + batch < span)
#pragma unroll
      for (int i = 0; i < batch; ++i) next[i] = __ldg(key + p + batch + i);
#pragma unroll
    for (int i = 0; i < batch; ++i) {
      const uint4 q = query[(half_first + p + i) * 8 + act_row(lane)];
      mma(acc, q.x, q.y, k[i].x, k[i].y);
      mma(acc, q.z, q.w, k[i].z, k[i].w);
      k[i] = next[i];
    }
  }
  const int column = col_row(lane);
#pragma unroll
  for (int i = 0; i < kDim / 8 / kWarps; ++i) {
    const int piece = warp * (kDim / 8 / kWarps) + i;
    const uint4 q = query[piece * 8 + act_row(lane)];
    const uint4 b = column < kBlock ? reinterpret_cast<const uint4*>(own[column])[piece] : make_uint4(0, 0, 0, 0);
    mma(mine, q.x, q.y, b.x, b.y);
    mma(mine, q.z, q.w, b.z, b.w);
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int at = out_row(lane, e) * 32 + out_col(lane, e);
    partial[(warp * 2) * 256 + at] = acc[e];
    partial[(warp * 2 + 1) * 256 + at] = mine[e];
  }
  __syncthreads();

  // Softmax: warp j holds row j's probabilities (lane l: keys l, l + 32, ...).
  if (warp < kBlock) {
    const float sink = __ldg(a.sink + head);
    float s[5];
    float top = sink;
#pragma unroll
    for (int g = 0; g < 5; ++g) {
      s[g] = -INFINITY;
      const int at = warp * 32 + lane;
      if (g < 4) {
        if (first + g * 32 + lane >= start)
          s[g] = (partial[(g * 4) * 256 + at] + partial[(g * 4 + 2) * 256 + at]) * a.scale;
      } else if (lane < kBlock) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) sum += partial[(w * 2 + 1) * 256 + at];
        s[g] = sum * a.scale;
      }
      top = fmaxf(top, s[g]);
    }
    top = warp_max(top);
    float total = 0.f;
#pragma unroll
    for (int g = 0; g < 5; ++g) {
      s[g] = expf(s[g] - top);
      total += s[g];
    }
    total = warp_sum(total) + expf(sink - top);
#pragma unroll
    for (int g = 0; g < 5; ++g) {
      const int at = g * 32 + lane;
      if (at < kPieces * 8)
        reinterpret_cast<half*>(probability + at / 8 * 8 + warp)[at % 8] = __float2half_rn(s[g] / total);
    }
  } else {
#pragma unroll
    for (int g = 0; g < 5; ++g)
      if (g * 32 + lane < kPieces * 8)
        reinterpret_cast<half*>(probability + (g * 32 + lane) / 8 * 8 + warp)[lane % 8] = __float2half_rn(0.f);
  }
  __syncthreads();

  // Values: a warp's 2 x 32 dims over the window's chunks of 16 keys, then the own rows.
  float sums[2][8] = {};
  const auto load = [&](uint4(&rows)[4], int chunk) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int at = i * kThreads + t;
      rows[i] = __ldg(row_of(chunk * kChunk + at / (kDim / 8)) + at % (kDim / 8));
    }
  };
  const auto gather = [&](const half* source, int from, int count, int dim) {  // two neighbouring keys of one dim
    const half zero = __float2half_rn(0.f);
    const half2 r = __halves2half2(from < count ? source[from * kDim + dim] : zero,
                                   from + 1 < count ? source[(from + 1) * kDim + dim] : zero);
    return *reinterpret_cast<const uint32_t*>(&r);
  };
  uint4 rows[4];
  load(rows, 0);
  for (int chunk = 0; chunk <= kWindow / kChunk; ++chunk) {
    const bool last = chunk == kWindow / kChunk;
    if (!last) {
#pragma unroll
      for (int i = 0; i < 4; ++i) keys[(i * kThreads + t) / (kDim / 8)][(i * kThreads + t) % (kDim / 8)] = rows[i];
      if (chunk + 1 < kWindow / kChunk) load(rows, chunk + 1);
      __syncthreads();
    }
    const half* source = last ? own[0] : reinterpret_cast<const half*>(keys);
    const int count = last ? kBlock : kChunk;
#pragma unroll
    for (int piece = 0; piece < kChunk / 8; ++piece) {
      if (piece * 8 >= count) break;
      const uint4 p = probability[(chunk * (kChunk / 8) + piece) * 8 + act_row(lane)];
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        const int dim = (warp + d * kWarps) * 32 + column;
        const int from = piece * 8;
        mma(sums[d], p.x, p.y, gather(source, from, count, dim), gather(source, from + 2, count, dim));
        mma(sums[d], p.z, p.w, gather(source, from + 4, count, dim), gather(source, from + 6, count, dim));
      }
    }
    __syncthreads();
  }
  float* value = reinterpret_cast<float*>(keys);  // [5][512]
#pragma unroll
  for (int d = 0; d < 2; ++d)
#pragma unroll
    for (int e = 0; e < 8; ++e)
      if (out_row(lane, e) < kBlock)
        value[out_row(lane, e) * kDim + (warp + d * kWarps) * 32 + out_col(lane, e)] = sums[d][e];
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kBlock; ++j) {
    const float2 x = reinterpret_cast<const float2*>(value + j * kDim)[t];
    v[j] = rotate(turn, j, __floats2half2_rn(x.x, x.y), true);
  }
  __syncthreads();
  quantize(v, line);
#pragma unroll
  for (int j = 0; j < kBlock; ++j)
    reinterpret_cast<half2*>(a.out + ((request * int64_t(kBlock) + j) * kHeads + head) * kDim)[t] = v[j];
}

// Context row blockIdx.x of stage blockIdx.y into its slot's ring. A row of the scratch slot goes to its own
// scratch row instead of its position's.
__global__ void __launch_bounds__(kThreads, 6) store_kernel(Store a) {
  __shared__ float line[kWarps];
  const int row = blockIdx.x, stage = blockIdx.y, t = threadIdx.x;
  const int64_t slot = a.slots[row], position = a.positions[row];
  const int64_t at = slot == a.scratch_slot ? a.scratch_rows[row] : position & (a.ring_rows - 1);
  if (slot < 0 || slot >= a.slot_count || at < 0 || at >= a.ring_rows) __trap();
  Turn<1> turn(a.frequencies);
  turn.set(0, position);
  half2 v[1] = {__ldg(reinterpret_cast<const half2*>(a.kv[stage] + int64_t(row) * kDim) + t)};
  finish_kv(v, turn, a.kv_norm[stage], a.eps, line);
  reinterpret_cast<half2*>(a.ring + ((slot * kStages + stage) * a.ring_rows + at) * kDim)[t] = v[0];
}

}  // namespace

cudaError_t launch_store(const Store& args, int rows, cudaStream_t stream) {
  store_kernel<<<dim3(rows, kStages), kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t launch_attend(const Args& args, int requests, cudaStream_t stream) {
  attend_kernel<<<dim3(kHeads, requests), kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace ds41_draft_attention
