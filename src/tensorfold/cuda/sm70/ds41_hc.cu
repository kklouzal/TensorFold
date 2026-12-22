// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 HC transition of up to 80 tokens in one launch (SM70), TensorFold-owned.
//
//   n[s'] = sum_s comb[s][s'] r[s] + post[s'] y                       the new residual, stored over r
//   out   = FP16(c * norm / sqrt(mean(c^2) + eps)), c = sum_s n[s] pre[s]
//   next  = sinkhorn(fn n / rms(n) * scale + base)                    the next boundary's pre, post and comb
//
// Without comb the residual starts as y in every stream; without y it stays as it is (n = r) and is only read.
//
// One CTA per 64 columns (80, one per SM) holds its columns of all 24 fn rows in registers, reads each residual value
// once and is that value's only reader, so it stores the update in place. It leaves its partial sums in `parts` and
// `squares` and meets the other CTAs (ds41_meeting.cuh): every one needs the token's collapsed norm, and CTA t computes
// token t's mixes.
//
// Every sum is a fixed tree over columns and CTAs, with fused multiply-adds inside a lane: a token's values do not
// depend on the tokens beside it.
//
// Torch-free: tensor checks, device guard and stream are ds41_hc.cpp's.
#include "ds41_hc_launch.h"
#include "ds41_meeting.cuh"

namespace ds41_hc {
namespace {

constexpr int kWarps = kThreads / 32;
constexpr int kTile = 8, kOwn = kTile / kWarps;      // tokens per pass; tokens a warp expands
constexpr int kRows = kFnRows / kWarps;              // fn rows of a warp
constexpr int kPitch = 33;                           // [output][33]: lane stores and tree reads free of bank conflicts
constexpr int kLeaves = kTile * kFnRows * kPitch, kStates = kTile * kStreams * kColumns;

__device__ __forceinline__ float rcp(float x) {
  float y;
  asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float exp_of(float x) { return ex2(__fmul_rn(x, 1.4426950408889634f)); }

__device__ __forceinline__ float sigmoid(float x) { return rcp(__fadd_rn(1.f, exp_of(-x))); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int step = 16; step; step >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, step));
  return v;
}

__device__ __forceinline__ float leaf_tree(const float* leaf) {
  float s[16];
#pragma unroll
  for (int l = 0; l < 16; ++l) s[l] = __fadd_rn(leaf[l], leaf[l + 16]);
#pragma unroll
  for (int n = 8; n; n >>= 1)
#pragma unroll
    for (int l = 0; l < n; ++l) s[l] = __fadd_rn(s[l], s[l + n]);
  return s[0];
}

// A lane's two columns of the tokens its warp expands in one pass.
struct Rows {
  float2 r[kOwn][kStreams], y[kOwn];
  float4 comb[kOwn][kStreams], post[kOwn], pre[kOwn];
};

__device__ __forceinline__ void load_rows(const Args& a, int first, int col, Rows& v) {
#pragma unroll
  for (int i = 0; i < kOwn; ++i) {
    const int t = first + i;
    if (t >= a.tokens) continue;
    const int64_t at = int64_t(t) * kHidden + col;
    if (!a.y) {
      v.y[i] = make_float2(0.f, 0.f);
      v.post[i] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int s = 0; s < kStreams; ++s) {
        v.r[i][s] = *reinterpret_cast<const float2*>(a.residual + (int64_t(t) * kStreams + s) * kHidden + col);
        v.comb[i][s] = make_float4(s == 0, s == 1, s == 2, s == 3);
      }
      v.pre[i] = reinterpret_cast<const float4*>(a.pre)[t];
      continue;
    }
    if (a.y_fp32) {
      const float2 f = *reinterpret_cast<const float2*>(static_cast<const float*>(a.y) + at);
      v.y[i] = make_float2(__half2float(__float2half_rn(f.x)), __half2float(__float2half_rn(f.y)));
    } else {
      const __half2 h = *reinterpret_cast<const __half2*>(static_cast<const __half*>(a.y) + at);
      v.y[i] = make_float2(__low2float(h), __high2float(h));
    }
    if (!a.comb) {  // the residual's stored values are not read
#pragma unroll
      for (int s = 0; s < kStreams; ++s) v.r[i][s] = make_float2(0.f, 0.f), v.comb[i][s] = make_float4(0.f, 0.f, 0.f, 0.f);
      v.post[i] = make_float4(1.f, 1.f, 1.f, 1.f);
      v.pre[i] = make_float4(1.f, 0.f, 0.f, 0.f);
      continue;
    }
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      v.r[i][s] = *reinterpret_cast<const float2*>(a.residual + (int64_t(t) * kStreams + s) * kHidden + col);
      v.comb[i][s] = reinterpret_cast<const float4*>(a.comb)[t * kStreams + s];
    }
    v.post[i] = reinterpret_cast<const float4*>(a.post)[t];
    v.pre[i] = reinterpret_cast<const float4*>(a.pre)[t];
  }
}

__device__ __forceinline__ float at(const float4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

__device__ __forceinline__ float2 madd(float2 sum, float2 x, float k) {
  return make_float2(__fmaf_rn(x.x, k, sum.x), __fmaf_rn(x.y, k, sum.y));
}

__device__ __forceinline__ float2 times(float2 x, float k) { return make_float2(__fmul_rn(x.x, k), __fmul_rn(x.y, k)); }

// Token t's mixes, by one warp: the CTAs' partials (20 CTAs per lane, then the four lanes of a value group), then
// the Sinkhorn iterations with one matrix row per lane 0..3.
__device__ __forceinline__ void mixes(const Args& a, int t, int lane, float* value /* shared [32] */) {
  const int quarter = lane & 3, group = lane >> 2;  // values 4 group .. + 3; 24 is the squares' sum
  float4 part[kBlocks / 4];
  const bool live = group < 7;
  if (live)
#pragma unroll
    for (int j = 0; j < kBlocks / 4; ++j)
      part[j] = __ldcg(reinterpret_cast<const float4*>(a.parts + (int64_t(t) * kBlocks + quarter * (kBlocks / 4) + j) * kLine) + group);
  float sum[4] = {};
  if (live)
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      sum[v] = at(part[0], v);
#pragma unroll
      for (int j = 1; j < kBlocks / 4; ++j) sum[v] = __fadd_rn(sum[v], at(part[j], v));
    }
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    sum[v] = __fadd_rn(sum[v], __shfl_xor_sync(0xffffffffu, sum[v], 2));
    sum[v] = __fadd_rn(sum[v], __shfl_xor_sync(0xffffffffu, sum[v], 1));
  }
  if (quarter == 0) *reinterpret_cast<float4*>(value + 4 * group) = make_float4(sum[0], sum[1], sum[2], sum[3]);
  __syncwarp();
  const int row_of = lane & 3;  // every lane iterates (groups of four alike), so the warp stays together
  const float inv = rsqrtf(__fadd_rn(value[24] / (4 * kHidden), a.norm_eps));
  const float p = __fmaf_rn(__fmul_rn(value[row_of], inv), a.scale[0], a.base[row_of]);
  const float q = __fmaf_rn(__fmul_rn(value[4 + row_of], inv), a.scale[1], a.base[4 + row_of]);
  if (lane < 4) a.next_pre[t * 4 + lane] = __fadd_rn(sigmoid(p), a.hc_eps);
  if (lane < 4) a.next_post[t * 4 + lane] = __fmul_rn(2.f, sigmoid(q));
  const float4 m = *reinterpret_cast<const float4*>(value + 8 + 4 * row_of);
  const float s = a.scale[2];
  float v[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) v[c] = __fmaf_rn(__fmul_rn(at(m, c), inv), s, a.base[8 + 4 * row_of + c]);
  const float top = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
#pragma unroll
  for (int c = 0; c < 4; ++c) v[c] = exp_of(__fsub_rn(v[c], top));
  for (int it = 0; it < a.iters; ++it) {
    // The first pass normalizes the exponentials and then adds eps; the later ones add it to the row sum.
    const float total = __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));
    const float row = rcp(it ? __fadd_rn(total, a.hc_eps) : total);
#pragma unroll
    for (int c = 0; c < 4; ++c) v[c] = it ? __fmul_rn(v[c], row) : __fmaf_rn(v[c], row, a.hc_eps);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float column = __fadd_rn(v[c], __shfl_xor_sync(0xffffffffu, v[c], 2));
      column = __fadd_rn(column, __shfl_xor_sync(0xffffffffu, column, 1));
      v[c] = __fmul_rn(v[c], rcp(__fadd_rn(column, a.hc_eps)));
    }
  }
  if (lane < 4) reinterpret_cast<float4*>(a.next_comb)[t * 4 + lane] = make_float4(v[0], v[1], v[2], v[3]);
}

template <bool Mix>
__global__ __launch_bounds__(kThreads, 1) void transition(Args a) {
  extern __shared__ __align__(16) float smem[];
  float* states = smem;                                     // [8 tokens][4][64] this pass's new residual
  float* leaves = states + (Mix ? kStates : 0);             // [8 tokens][24][33] the lanes' dots
  float* collapsed = leaves + (Mix ? kLeaves : 0);          // [tokens][64]
  __shared__ float value[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x;
  const int col = block * kColumns + 2 * lane;

  float2 w[kRows][kStreams];
  if constexpr (Mix)
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll
      for (int s = 0; s < kStreams; ++s)
        w[r][s] = *reinterpret_cast<const float2*>(a.fn + (int64_t(warp * kRows + r) * kStreams + s) * kHidden + col);
  const float2 norm = *reinterpret_cast<const float2*>(a.norm + col);

  Rows own;
  load_rows(a, kOwn * warp, col, own);
  for (int first = 0; first < a.tokens; first += kTile) {
    const int count = min(kTile, a.tokens - first);
#pragma unroll
    for (int i = 0; i < kOwn; ++i) {
      const int k = kOwn * warp + i, t = first + k;
      if (t >= a.tokens) continue;
      float2 n[kStreams], c;
      float squares = 0.f;
#pragma unroll
      for (int o = 0; o < kStreams; ++o) {
        n[o] = times(own.r[i][0], at(own.comb[i][0], o));
#pragma unroll
        for (int s = 1; s < kStreams; ++s) n[o] = madd(n[o], own.r[i][s], at(own.comb[i][s], o));
        n[o] = madd(n[o], own.y[i], at(own.post[i], o));
        c = o ? madd(c, n[o], at(own.pre[i], o)) : times(n[o], own.pre[i].x);
        squares = __fmaf_rn(n[o].y, n[o].y, __fmaf_rn(n[o].x, n[o].x, squares));
        if (a.y) *reinterpret_cast<float2*>(a.residual + (int64_t(t) * kStreams + o) * kHidden + col) = n[o];
        if constexpr (Mix) *reinterpret_cast<float2*>(states + (k * kStreams + o) * kColumns + 2 * lane) = n[o];
      }
      *reinterpret_cast<float2*>(collapsed + t * kColumns + 2 * lane) = c;
      const float norm2 = warp_sum(__fmaf_rn(c.y, c.y, __fmul_rn(c.x, c.x)));
      if (lane == 0) a.squares[t * kBlocks + block] = norm2;
      if constexpr (Mix) {
        const float all = warp_sum(squares);
        if (lane == 0) a.parts[(int64_t(t) * kBlocks + block) * kLine + kFnRows] = all;
      }
    }
    if (first + kTile < a.tokens) load_rows(a, first + kTile + kOwn * warp, col, own);
    if constexpr (Mix) {
      __syncthreads();
      float2 n[kTile][kStreams];
#pragma unroll
      for (int k = 0; k < kTile; ++k)
#pragma unroll
        for (int s = 0; s < kStreams; ++s)
          n[k][s] = *reinterpret_cast<const float2*>(states + (k * kStreams + s) * kColumns + 2 * lane);
#pragma unroll
      for (int k = 0; k < kTile; ++k) {
        if (k >= count) break;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          float d = __fmul_rn(n[k][0].x, w[r][0].x);
          d = __fmaf_rn(n[k][0].y, w[r][0].y, d);
#pragma unroll
          for (int s = 1; s < kStreams; ++s) d = __fmaf_rn(n[k][s].y, w[r][s].y, __fmaf_rn(n[k][s].x, w[r][s].x, d));
          leaves[(k * kFnRows + warp * kRows + r) * kPitch + lane] = d;
        }
      }
      __syncthreads();
      for (int o = tid; o < count * kFnRows; o += kThreads)
        a.parts[(int64_t(first + o / kFnRows) * kBlocks + block) * kLine + o % kFnRows] = leaf_tree(leaves + o * kPitch);
    }
  }

  ds41_meeting::meet(a.gate, kBlocks);

  // The mixes are the longest chain; warp 3 expands the fewest tokens.
  if constexpr (Mix)
    if (warp == kWarps - 1 && block < a.tokens) mixes(a, block, lane, value);
  for (int first = kOwn * warp; first < a.tokens; first += kTile)
#pragma unroll
    for (int i = 0; i < kOwn; ++i) {
      const int t = first + i;
      if (t >= a.tokens) continue;
      float part = 0.f;
      if (lane < kBlocks / 4) {
        const float4 q = __ldcg(reinterpret_cast<const float4*>(a.squares + t * kBlocks) + lane);
        part = __fadd_rn(__fadd_rn(q.x, q.y), __fadd_rn(q.z, q.w));
      }
      const float inv = rsqrtf(__fadd_rn(warp_sum(part) / kHidden, a.norm_eps));
      const float2 c = *reinterpret_cast<const float2*>(collapsed + t * kColumns + 2 * lane);
      *reinterpret_cast<__half2*>(a.out + int64_t(t) * kHidden + col) =
          __floats2half2_rn(__fmul_rn(__fmul_rn(c.x, inv), norm.x), __fmul_rn(__fmul_rn(c.y, inv), norm.y));
    }
}

}  // namespace

int64_t shared_bytes(int tokens) { return (kStates + kLeaves + int64_t(tokens) * kColumns) * sizeof(float); }

cudaError_t launch(const Args& a, cudaStream_t stream) {
  static const cudaError_t attribute = [] {
    const int most = static_cast<int>(shared_bytes(kMaxTokens));
    const cudaError_t e = cudaFuncSetAttribute(transition<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, most);
    return e != cudaSuccess ? e
                            : cudaFuncSetAttribute(transition<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, most);
  }();
  if (attribute != cudaSuccess) return attribute;
  if (a.fn) transition<true><<<kBlocks, kThreads, shared_bytes(a.tokens), stream>>>(a);
  else transition<false><<<kBlocks, kThreads, int64_t(a.tokens) * kColumns * sizeof(float), stream>>>(a);
  return cudaGetLastError();
}

}  // namespace ds41_hc
