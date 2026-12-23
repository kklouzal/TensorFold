// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 HC transition of up to 80 tokens in one launch (SM70), TensorFold-owned.
//
//   pre, post, comb = the boundary's mixes, solved from `mix`: sigmoids and 20 Sinkhorn normalizations
//   n[s'] = sum_s comb[s][s'] r[s] + post[s'] y                       the new residual, stored over r
//   out   = FP16(c * norm / sqrt(mean(c^2) + eps)), c = sum_s n[s] pre[s]
//   next  = fn n / rms(n) * scale + base                              the next boundary's `mix`, [24]: 4, 4 and 4 x 4
//
// Without mix the residual starts as y in every stream (pre = (1, 0, 0, 0)); without y it stays as it is and is only read.
//
// One CTA per 64 columns (80, one per SM) holds its columns of all 24 fn rows in registers, reads each residual value
// once and is that value's only reader, so it stores the update in place. Solving the mixes is a chain of about 2 us, as
// long as the weights take to arrive: every CTA solves all tokens' (8 a warp) meanwhile, instead of one launch solving
// them for the next. It leaves its partial sums in `parts` and `squares` and meets the other CTAs (ds41_meeting.cuh):
// every one needs the token's collapsed norm, and CTA t sums up token t's next.
//
// With a sum the launch starts one step earlier, at y's partials: the row all-reduce over NVLink (small_gather_lines128.cuh),
// a unit a warp, one or two warps in most CTAs. Its three hops are waits, so the weights and the residual arrive and the
// other warps solve the mixes in the meantime. Each warp then takes its token's columns from the lines of the last hop as
// they arrive: no rows are stored, and the CTAs need not meet for them. The sums are hier128_kernel's bits.
// An SM's loads come back in the order of their issue, and a CTA's weights are 48 KB: requested first, they hold the
// partials up, and with them every rank. So up to kFirstUnits units a CTA asks for them when its units' first lines are sent.
//
// Every sum is a fixed tree over columns and CTAs, with fused multiply-adds inside a lane: a token's values do not
// depend on the tokens beside it.
//
// Torch-free: tensor checks, device guard and stream are ds41_hc.cpp's.
#include <numeric>
#include <type_traits>

#include "../small_gather_lines128.cuh"
#include "ds41_dense_planes.cuh"
#include "ds41_hc_launch.h"
#include "ds41_meeting.cuh"
#include "ds41_routes.cuh"

namespace ds41_hc {
namespace {

using ds41_routes::kExperts;
using ds41_routes::Routes;
using tensorfold::small_gather::Hier128Params;
using tensorfold::small_gather::kLineBytes;
using tensorfold::small_gather::kPairColumns;

constexpr int kWarps = kThreads / 32;
constexpr int kTile = 8, kOwn = kTile / kWarps;      // tokens per pass; tokens a warp expands
constexpr int kRows = kFnRows / kWarps;              // fn rows of a warp
constexpr int kPitch = 33;                           // [output][33]: lane stores and tree reads free of bank conflicts
constexpr int kLeaves = kTile * kFnRows * kPitch, kStates = kTile * kStreams * kColumns;
// Any CTA's columns of a row are in two lines of a sum: they start at most kPairColumns - gcd columns into the first.
static_assert(kColumns > kPairColumns && kColumns - std::gcd(kColumns, kPairColumns) <= kPairColumns);

// Without .ftz the assembler guards each of these against subnormal numbers with six instructions, a third of solve's loop.
// The reciprocals' operands are at least eps or 1, and an exponential that small vanishes in the sum it is added to.
__device__ __forceinline__ float rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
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
  float s[8];  // the halvings written out: with a loop over them the array can end up on the stack
#pragma unroll
  for (int l = 0; l < 8; ++l) s[l] = __fadd_rn(__fadd_rn(leaf[l], leaf[l + 16]), __fadd_rn(leaf[l + 8], leaf[l + 24]));
#pragma unroll
  for (int l = 0; l < 4; ++l) s[l] = __fadd_rn(s[l], s[l + 4]);
  return __fadd_rn(__fadd_rn(s[0], s[2]), __fadd_rn(s[1], s[3]));
}

// A lane's two columns of the tokens its warp expands in one pass.
struct Rows {
  float2 r[kOwn][kStreams], y[kOwn];
};

__device__ __forceinline__ void load_y(const Args& a, int first, int col, Rows& v) {
#pragma unroll
  for (int i = 0; i < kOwn; ++i) {
    const int t = first + i;
    if (t >= a.tokens) continue;
    const int64_t at = int64_t(t) * kHidden + col;
    if (!a.y) {
      v.y[i] = make_float2(0.f, 0.f);
    } else if (a.y_fp32) {
      const float2 f = __ldcs(reinterpret_cast<const float2*>(static_cast<const float*>(a.y) + at));
      v.y[i] = make_float2(__half2float(__float2half_rn(f.x)), __half2float(__float2half_rn(f.y)));
    } else {
      const uint32_t word = __ldcs(reinterpret_cast<const uint32_t*>(static_cast<const __half*>(a.y) + at));
      const __half2 h = *reinterpret_cast<const __half2*>(&word);
      v.y[i] = make_float2(__low2float(h), __high2float(h));
    }
  }
}

__device__ __forceinline__ void load_residual(const Args& a, int first, int col, Rows& v) {
#pragma unroll
  for (int i = 0; i < kOwn; ++i) {
    const int t = first + i;
    if (t >= a.tokens) continue;
#pragma unroll
    for (int s = 0; s < kStreams; ++s)  // a new residual's stored values are not read
      v.r[i][s] = a.mix ? __ldcs(reinterpret_cast<const float2*>(a.residual + (int64_t(t) * kStreams + s) * kHidden + col))
                        : make_float2(0.f, 0.f);
  }
}

__device__ __forceinline__ float at(const float4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

__device__ __forceinline__ float2 madd(float2 sum, float2 x, float k) {
  return make_float2(__fmaf_rn(x.x, k, sum.x), __fmaf_rn(x.y, k, sum.y));
}

__device__ __forceinline__ float2 times(float2 x, float k) { return make_float2(__fmul_rn(x.x, k), __fmul_rn(x.y, k)); }

struct Mixes {      // of a token: [4], [4], [4][4] source, output
  float4 pre, post, comb[4];
};

struct Logits {     // a lane's: row r of a token
  float p, q;
  float4 m;
};

// Tokens first .. first + 7, four lanes each; past the last token its values.
__device__ __forceinline__ Logits load_logits(const Args& a, int first) {
  const int lane = threadIdx.x & 31, r = lane & 3;
  const float* const from = a.mix + min(first + (lane >> 2), a.tokens - 1) * kFnRows;
  return {from[r], from[4 + r], *reinterpret_cast<const float4*>(from + 8 + 4 * r)};
}

// The mixes of tokens first .. first + 7 by one warp: lanes 4 g + r solve row r of token first + g. All lanes take every
// step, so the warp stays together.
template <class Store>
__device__ __forceinline__ void solve(const Args& a, int first, const Logits& x, Store store) {
  const int lane = threadIdx.x & 31, r = lane & 3, t = first + (lane >> 2);
  const float p = x.p, q = x.q;
  const float4 m = x.m;
  float v[4];
  const float top = fmaxf(fmaxf(m.x, m.y), fmaxf(m.z, m.w));
#pragma unroll
  for (int c = 0; c < 4; ++c) v[c] = exp_of(__fsub_rn(at(m, c), top));
  const auto total = [&] { return __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3])); };
  const auto columns = [&] {  // three shuffles side by side: two after one another take longer
    float s[4][3];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int k = 0; k < 3; ++k) s[c][k] = __shfl_xor_sync(0xffffffffu, v[c], k + 1);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float column = __fadd_rn(__fadd_rn(v[c], s[c][1]), __fadd_rn(s[c][0], s[c][2]));
      v[c] = __fmul_rn(v[c], rcp(__fadd_rn(column, a.hc_eps)));
    }
  };
  // The first pass normalizes the exponentials and then adds eps; the later ones add it to the row sum.
  const float first_row = rcp(total());
#pragma unroll
  for (int c = 0; c < 4; ++c) v[c] = __fmaf_rn(v[c], first_row, a.hc_eps);
  columns();
#pragma unroll 1
  for (int it = 1; it < a.iters; ++it) {
    const float row = rcp(__fadd_rn(total(), a.hc_eps));
#pragma unroll
    for (int c = 0; c < 4; ++c) v[c] = __fmul_rn(v[c], row);
    columns();
  }
  if (t < a.tokens)
    store(t, r, __fadd_rn(sigmoid(p), a.hc_eps), __fmul_rn(2.f, sigmoid(q)), make_float4(v[0], v[1], v[2], v[3]));
}

// Token t's sums by one warp, the CTAs' partials in a tree (20 CTAs per lane, then the four lanes of a value group), and
// from them the next boundary's `mix`.
__device__ __forceinline__ void sum_up(const Args& a, int t, int lane) {
  const int quarter = lane & 3, group = lane >> 2;  // values 4 group .. + 3; 24 is the squares' sum
  float4 part[kBlocks / 4];
  const bool live = group < 7;
  if (live)
#pragma unroll
    for (int j = 0; j < kBlocks / 4; ++j)
      part[j] = __ldcs(
          reinterpret_cast<const float4*>(a.parts + (int64_t(t) * kBlocks + quarter * (kBlocks / 4) + j) * kLine) + group);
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
  const float inv = rsqrtf(__fadd_rn(__shfl_sync(0xffffffffu, sum[0], 24) / (4 * kHidden), a.norm_eps));
  if (quarter != 0 || group >= 6) return;
  const float scale = a.scale[min(group, 2)];
  const float4 base = reinterpret_cast<const float4*>(a.base)[group];
  float n[4];
#pragma unroll
  for (int v = 0; v < 4; ++v) n[v] = __fmaf_rn(__fmul_rn(sum[v], inv), scale, at(base, v));
  reinterpret_cast<float4*>(a.next)[t * 6 + group] = make_float4(n[0], n[1], n[2], n[3]);
}

// The router of the rows `out` (ds41_route.cu's contract) from the columns that a CTA has anyway: its warps hold their 48 experts'
// weights for the CTA's 64 columns, 48 KB, which come in while the launch waits for its peers. The products take the collapsed
// values, before the token's norm is known: times the norm weights and a power of two of the token's and the CTA's own, rounded
// once to FP16; the norm and the power go into the FP32 sums.
constexpr int kEights = kExperts / kWarps / 8, kWave = 3, kOperandRow = kColumns;
constexpr int operand_rows(int tokens) { return (tokens + 7) / 8 * 8; }  // a product reads eight, whatever is in them

// The CTAs' partial sums of a value in a fixed tree.
__device__ __forceinline__ float blocks_sum(const float (&v)[kBlocks]) {
  float s[16];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    s[i] = __fadd_rn(__fadd_rn(__fadd_rn(v[i], v[i + 16]), __fadd_rn(v[i + 32], v[i + 48])), v[i + 64]);
#pragma unroll
  for (int i = 0; i < 4; ++i) s[i] = __fadd_rn(__fadd_rn(s[i], s[i + 4]), __fadd_rn(s[i + 8], s[i + 12]));
  return __fadd_rn(__fadd_rn(s[0], s[1]), __fadd_rn(s[2], s[3]));
}
static_assert(kBlocks == 80);

struct Gate {
  uint32_t w[kEights][kColumns / 8];   // lane l: expert own(l) of the eight; columns 8 (l >> 2 & 3) .. + 7 and those + 32
  // Sends for the weights in waves, the first when `after` is in, each when the one before is: an SM's loads come back in the
  // order of their issue, and all 48 KB at once would hold up the lines that the CTA's units wait for.
  __device__ __forceinline__ uint32_t load(const Routes& a, int block, uint32_t after, uint32_t zero) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint16_t* at = a.gate + int64_t(warp * kExperts / kWarps + ds41_routes::own(lane)) * kHidden + block * kColumns +
                         (lane >> 2 & 3) * 8;
#pragma unroll
    for (int from = 0; from < kEights; from += kWave) {
      at += after & zero;
      uint4 g[kWave][2];
#pragma unroll
      for (int j = 0; j < kWave; ++j)
#pragma unroll
        for (int half = 0; half < 2; ++half)
          g[j][half] = __ldcs(reinterpret_cast<const uint4*>(at + int64_t(8 * (from + j)) * kHidden + 32 * half));
#pragma unroll
      for (int j = 0; j < kWave; ++j)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          uint32_t* const to = w[from + j] + 4 * half;
          to[0] = ds41_routes::lifted(g[j][half].x, a.lift);
          to[1] = ds41_routes::lifted(g[j][half].y, a.lift);
          to[2] = ds41_routes::lifted(g[j][half].z, a.lift);
          to[3] = ds41_routes::lifted(g[j][half].w, a.lift);
        }
      after = g[kWave - 1][1].w;
    }
    return after;
  }
  // Tokens first .. first + 7: operands [operand_rows][64], up [tokens] the powers of two that the products lack.
  __device__ __forceinline__ void multiply(const Routes& a, int block, int first, const __half* operands, const float* up) const {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint4* const at =
        reinterpret_cast<const uint4*>(operands + (first + ds41_routes::own(lane)) * kOperandRow + (lane >> 2 & 3) * 8);
    const uint4 x0 = at[0], x1 = at[4];
#pragma unroll
    for (int j = 0; j < kEights; ++j) {
      float d[8] = {};
      ds41_routes::mma(d, x0.x, x0.y, w[j][0], w[j][1]);
      ds41_routes::mma(d, x0.z, x0.w, w[j][2], w[j][3]);
      ds41_routes::mma(d, x1.x, x1.y, w[j][4], w[j][5]);
      ds41_routes::mma(d, x1.z, x1.w, w[j][6], w[j][7]);
      const ds41_routes::Corner c = ds41_routes::add_groups(d);
      const int t = first + c.token;
      if (t < a.tokens)
        __stcs(reinterpret_cast<float2*>(a.parts + (int64_t(t) * kBlocks + block) * kExperts + warp * (kExperts / kWarps) + 8 * j +
                                         c.expert),
               make_float2(__fmul_rn(c.sum.x, up[t]), __fmul_rn(c.sum.y, up[t])));
    }
  }
};

// The shared expert (Shared). Its gate and up rows, 18 tiles of 32, multiply the router's operands: a CTA holds the 64 columns'
// Q5_K fields of all tiles in shared memory. Their sums over the CTAs make `hidden`, 32 values a warp, behind the launch's
// meeting. Behind one more, every CTA multiplies all of `hidden` with its own 64 output rows, from registers.
constexpr int kGateUpTiles = 2 * kSharedWidth / 32, kSharedParts = 2 * kSharedWidth, kSharedSteps = kSharedWidth / 32;
constexpr int kFieldBytes = kGateUpTiles * 32 * 3 * sizeof(uint4);
static_assert(kColumns == 64 && kGateUpTiles == 18 && kSharedSteps == 9);

// A step of a tile: a lane's 32 Q5_K weights as FP16 pairs, of its codes, its scale and minimum, and its codes' high bits.
struct Step {
  uint4 codes;
  uint32_t scale, high;
  __device__ __forceinline__ void decode(uint32_t (&hw)[16]) const {
    ds41_dense::Ld<ds41_dense::Q5K> v;
    v.c[0][0] = codes;
    v.sc.x = scale;
    v.hi[0].x = high;
    ds41_dense::decode<ds41_dense::Q5K>(v, 0, hw, nullptr);
  }
};

// acc += a step's 32 columns x tokens' [8 rows of pitch PITCH halves] at x.
template <int PITCH>
__device__ __forceinline__ void multiply_step(const uint32_t (&hw)[16], const __half* x, float (&acc)[8]) {
  const uint4* const from = reinterpret_cast<const uint4*>(x + ds41_routes::own(threadIdx.x & 31) * PITCH);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint4 v = from[j];
    ds41_routes::mma(acc, v.x, v.y, hw[4 * j], hw[4 * j + 1]);
    ds41_routes::mma(acc, v.z, v.w, hw[4 * j + 2], hw[4 * j + 3]);
  }
}

struct SharedExpert {
  Step down[3];  // this warp's
  // Warp w: gate / up tiles w, w + 8 and w + 16, from fields [18][32][3]; down tile w % 2 of the CTA's, steps w / 2, + 4, + 8.
  __device__ __forceinline__ void load(const Shared& a, int block, uint4* fields, uint32_t after, uint32_t zero) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int tile = warp + kWarps * k;
      if (tile >= kGateUpTiles) break;
      const bool gate = tile < kGateUpTiles / 2;
      const int64_t group = int64_t(tile % (kGateUpTiles / 2)) * (kHidden / 128) + block / 2 + (after & zero), half = block & 1;
      const uint4* const codes = static_cast<const uint4*>(gate ? a.gate.codes : a.up.codes) + (group * 4 + 2 * half) * 32 + lane;
      const uint4 c0 = __ldcs(codes), c1 = __ldcs(codes + 32);
      const uint2 sc = __ldcs(static_cast<const uint2*>(gate ? a.gate.scale : a.up.scale) + (group * 32 + lane) * 2 + half);
      const uint2 hi = __ldcs(static_cast<const uint2*>(gate ? a.gate.high : a.up.high) + (group * 32 + lane) * 2 + half);
      uint4* const to = fields + (tile * 32 + lane) * 3;
      to[0] = c0;
      to[1] = c1;
      to[2] = make_uint4(sc.x, sc.y, hi.x, hi.y);
      after = hi.y;
    }
    const int64_t tile = 2 * block + (warp & 1) + (after & zero);
#pragma unroll
    for (int k = 0; k < 3; ++k)
      if (const int step = (warp >> 1) + 4 * k; step < kSharedSteps) {  // step % 4 is warp / 2: a field of the group's
        const int64_t group = tile * 3 + k;
        down[k].codes = __ldcs(static_cast<const uint4*>(a.down.codes) + (group * 4 + (warp >> 1)) * 32 + lane);
        down[k].scale = __ldcs(static_cast<const uint32_t*>(a.down.scale) + (group * 32 + lane) * 4 + (warp >> 1));
        down[k].high = __ldcs(static_cast<const uint32_t*>(a.down.high) + (group * 32 + lane) * 4 + (warp >> 1));
      }
  }
  __device__ __forceinline__ void gate_up(const Shared& a, int block, int tokens, const uint4* fields, const __half* operands,
                                          const float* up) const {
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int tile = threadIdx.x >> 5; tile < kGateUpTiles; tile += kWarps) {
      const uint4* const from = fields + (tile * 32 + lane) * 3;
      const uint4 rest = from[2];
      uint32_t hw[2][16];
      Step{from[0], rest.x, rest.z}.decode(hw[0]);
      Step{from[1], rest.y, rest.w}.decode(hw[1]);
      for (int first = 0; first < tokens; first += 8) {
        float acc[8] = {};
        multiply_step<kOperandRow>(hw[0], operands + first * kOperandRow, acc);
        multiply_step<kOperandRow>(hw[1], operands + first * kOperandRow + 32, acc);
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int t = first + ((e & 2) | (lane & 16 ? 4 : 0) | (lane & 1));
          const int row = tile * 32 + (lane >> 2 & 3) * 8 + ((lane & 2) | (e & 4));
          if (t < tokens)
            __stcs(reinterpret_cast<float2*>(a.parts + (int64_t(t) * kBlocks + block) * kSharedParts + row),
                   make_float2(__fmul_rn(acc[e], up[t]), __fmul_rn(acc[e + 1], up[t])));
        }
      }
    }
  }
  // hidden: warps take 32 values each in turn over the CTAs. inverse(t): 1 / the token's norm.
  template <class Inverse>
  __device__ __forceinline__ void swiglu(const Shared& a, int block, int tokens, Inverse inverse) const {
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int u = (threadIdx.x >> 5) * kBlocks + block; u < tokens * (kSharedWidth / 32); u += kWarps * kBlocks) {
      const int t = u / (kSharedWidth / 32), at = u % (kSharedWidth / 32) * 32 + lane;
      float v[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float* const from = a.parts + int64_t(t) * kBlocks * kSharedParts + k * kSharedWidth + at;
        float part[kBlocks];
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) part[b] = __ldcs(from + b * kSharedParts);
        v[k] = blocks_sum(part);
      }
      const float inv = inverse(t), g = fminf(__fmul_rn(v[0], inv), 10.f), w = fmaxf(fminf(__fmul_rn(v[1], inv), 10.f), -10.f);
      a.hidden[t * kSharedWidth + at] = __float2half_rn(__fmul_rn(__fmul_rn(g, sigmoid(g)), w));
    }
  }
  // staged [operand_rows][288] halves; sums [2 tiles][4][32][8].
  __device__ __forceinline__ void project(const Shared& a, int block, int tokens, __half* staged, float* sums) const {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < tokens * kSharedWidth / 8; i += kThreads)
      reinterpret_cast<uint4*>(staged)[i] = reinterpret_cast<const uint4*>(a.hidden)[i];
    __syncthreads();
    uint32_t hw[3][16];
#pragma unroll
    for (int k = 0; k < 3; ++k)
      if ((warp >> 1) + 4 * k < kSharedSteps) down[k].decode(hw[k]);
    for (int first = 0; first < tokens; first += 8) {
      float acc[8] = {};
#pragma unroll
      for (int k = 0; k < 3; ++k)
        if ((warp >> 1) + 4 * k < kSharedSteps)
          multiply_step<kSharedWidth>(hw[k], staged + first * kSharedWidth + ((warp >> 1) + 4 * k) * 32, acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) sums[(((warp & 1) * 4 + (warp >> 1)) * 32 + lane) * 8 + e] = acc[e];
      __syncthreads();
      for (int i = tid; i < 2 * 32 * 4; i += kThreads) {  // tile, lane, pair of sums
        const int l = i >> 2 & 31, e = (i & 3) * 2, tile = i >> 7;
        float2 v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = *reinterpret_cast<const float2*>(sums + ((tile * 4 + q) * 32 + l) * 8 + e);
        const int t = first + ((e & 2) | (l & 16 ? 4 : 0) | (l & 1));
        const int row = (2 * block + tile) * 32 + (l >> 2 & 3) * 8 + ((l & 2) | (e & 4));
        if (t < tokens)
          *reinterpret_cast<__half2*>(a.result + int64_t(t) * kHidden + row) =
              __floats2half2_rn(__fadd_rn(__fadd_rn(v[0].x, v[1].x), __fadd_rn(v[2].x, v[3].x)),
                                __fadd_rn(__fadd_rn(v[0].y, v[1].y), __fadd_rn(v[2].y, v[3].y)));
      }
      __syncthreads();
    }
  }
};

// The power of two that brings the largest magnitude of a CTA's columns of a token to [2^14, 2^15), and its reciprocal.
__device__ __forceinline__ float2 operand_scale(float peak) {
  const uint32_t exponent = max(__float_as_uint(peak) & 0x7f800000u, 40u << 23);
  return make_float2(__uint_as_float(0x7f000000u + (14u << 23) - exponent), __uint_as_float(exponent - (14u << 23)));
}

constexpr long long kFirstUnits = 2 * kBlocks;    // of more units the last ones' lines would hold the weights up instead
// Terms: kNoSum, or the all-reduce's (hier128_kernel).
constexpr int kNoSum = -1;
template <bool Mix, int Terms, After AFTER>
__global__ __launch_bounds__(kThreads, 1) void transition(Args a, Hier128Params q, Routes routes, Shared shared) {
  constexpr bool kSum = Terms != kNoSum, Router = AFTER != kNothing, kWithShared = AFTER == kRouterShared;
  static_assert(Mix || !Router);
  const bool adds = kSum || a.y;
  extern __shared__ __align__(16) float smem[];
  float* states = smem;                                     // [8 tokens][4][64] this pass's new residual
  float* leaves = states + (Mix ? kStates : 0);             // [8 tokens][24][33] the lanes' dots
  float* collapsed = leaves + (Mix ? kLeaves : 0);          // [tokens][64]
  Mixes* mixes = reinterpret_cast<Mixes*>(collapsed + a.tokens * kColumns);
  uint4* fields = reinterpret_cast<uint4*>(mixes + a.tokens);  // the shared expert's gate / up
  __half* operands = reinterpret_cast<__half*>(fields) + (kWithShared ? kFieldBytes / 2 : 0);  // [operand_rows][64] the router's
  float* up = reinterpret_cast<float*>(operands + operand_rows(a.tokens) * kOperandRow);        // [tokens]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x;
  const int col = block * kColumns + 2 * lane;

  // Eights of tokens go to `solvers` warps in turn: to all, or to the last ones, which have no unit of the sum.
  int solver = warp, solvers = kWarps;
  uint64_t generation = 0;
  const int half = q.world / 2;
  const bool split = q.units <= kBlocks;      // a CTA's first `half` warps share its unit's stage 1
  if constexpr (kSum) {
    solver = kWarps - 1 - warp;
    solvers = kWarps - (split ? half : static_cast<int>((q.units + kBlocks - 1) / kBlocks));
  }
  const bool solves = a.mix && solver < solvers;
  // The logits first: loads come back in order, and behind the weights solving could only start when those are in.
  Logits logits;
  if (solves && 8 * solver < a.tokens) logits = load_logits(a, 8 * solver);
  float2 w[kRows][kStreams], norm;
  Rows own;
  const auto load_operands = [&] {
    if constexpr (Mix)
#pragma unroll
      for (int r = 0; r < kRows; ++r)
#pragma unroll
        for (int s = 0; s < kStreams; ++s)
          w[r][s] = __ldcs(reinterpret_cast<const float2*>(a.fn + (int64_t(warp * kRows + r) * kStreams + s) * kHidden + col));
    norm = *reinterpret_cast<const float2*>(a.norm + col);
    load_residual(a, kOwn * warp, col, own);
  };
  Gate gate;
  SharedExpert expert;
  bool aborted = false;
  uint32_t released = 0u;
  if constexpr (kSum) {
    const auto next = [&] { return generation = tensorfold::small_gather::next_generation(q.state); };
    const long long unit = static_cast<long long>(split ? 0 : warp) * kBlocks + block;
    const auto load_after_lines = [&] {
      if (q.units <= kFirstUnits) __syncthreads();
      load_operands();
    };
    if (unit < q.units && (!split || warp == 0)) {
      aborted = !tensorfold::small_gather::sum_unit<false, Terms, false>(q, unit, next, released, load_after_lines, split);
    } else {
      if (unit < q.units && warp < half)
        tensorfold::small_gather::send_partial<Terms>(q, unit, (q.rank + warp) % half, next);
      else
        next();
      load_after_lines();
    }
  } else {
    load_operands();
    load_y(a, kOwn * warp, col, own);
  }
  // A lane's y with a sum: `mine` in the last hop's lines. Until the warp's lines are in, each of its lanes watches one,
  // two for each of the warp's tokens.
  tensorfold::small_gather::SumPlace mine{};
  const auto load_sums = [&](int first) {
    static_assert(kOwn == 1);
    if (first < a.tokens) own.y[0] = tensorfold::small_gather::load_sums(q, mine, first);
  };
  if (solves)
#pragma unroll 1
    for (int k = solver; 8 * k < a.tokens; k += solvers) {
      if (k != solver) logits = load_logits(a, 8 * k);
      solve(a, 8 * k, logits, [&](int t, int r, float pre, float post, const float4& comb) {
        reinterpret_cast<float*>(&mixes[t].pre)[r] = pre;
        reinterpret_cast<float*>(&mixes[t].post)[r] = post;
        mixes[t].comb[r] = comb;
      });
    }
  if constexpr (Router) {
    const uint32_t zero = routes.split - kBlocks;  // the compiler does not know that it is
    const uint32_t last = gate.load(routes, block, __float_as_uint(w[kRows - 1][kStreams - 1].y), zero);
    if constexpr (kWithShared) expert.load(shared, block, fields, last, zero);
  }
  if constexpr (kSum) {
    const int t = warp + kTile * (lane >> 1);
    const unsigned char* const flag =
        tensorfold::small_gather::sum_place(q, generation, block * kColumns + (lane & 1) * (kColumns - 1)).line +
        int64_t(t) * q.row_pairs * kLineBytes + (kLineBytes - 8);
    const int source = q.rank - q.rank % (q.world / 2) + block * kColumns / q.part;
    mine = tensorfold::small_gather::sum_place(q, generation, col);
    unsigned long long since = 0ull;
    for (uint32_t spins = 1; !aborted; ++spins) {
      const bool missing = t < a.tokens && *reinterpret_cast<const volatile unsigned long long*>(flag) != generation;
      if (!__any_sync(0xffffffffu, missing)) break;
      if ((spins & 1023u) == 0u)
        aborted = __any_sync(0xffffffffu, missing && !tensorfold::small_gather::keep_spinning(q.abort, since, q.rank, source,
                                                                                                uint32_t(generation)));
    }
    load_sums(kOwn * warp);
  }
  __syncthreads();
  for (int first = 0; first < a.tokens; first += kTile) {
    const int count = min(kTile, a.tokens - first);
#pragma unroll
    for (int i = 0; i < kOwn; ++i) {
      const int k = kOwn * warp + i, t = first + k;
      if (t >= a.tokens) continue;
      float2 n[kStreams], c;
      float squares = 0.f;
      Mixes m;
      if (a.mix) {
        m = mixes[t];
      } else {
        m.pre = make_float4(1.f, 0.f, 0.f, 0.f);
      }
      if (!a.mix || !adds) {  // a new residual; the stored one as it is
        m.post = make_float4(1.f, 1.f, 1.f, 1.f);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) m.comb[s] = make_float4(s == 0, s == 1, s == 2, s == 3);
      }
#pragma unroll
      for (int o = 0; o < kStreams; ++o) {
        n[o] = times(own.r[i][0], at(m.comb[0], o));
#pragma unroll
        for (int s = 1; s < kStreams; ++s) n[o] = madd(n[o], own.r[i][s], at(m.comb[s], o));
        n[o] = madd(n[o], own.y[i], at(m.post, o));
        c = o ? madd(c, n[o], at(m.pre, o)) : times(n[o], m.pre.x);
        squares = __fmaf_rn(n[o].y, n[o].y, __fmaf_rn(n[o].x, n[o].x, squares));
        if (adds) __stcs(reinterpret_cast<float2*>(a.residual + (int64_t(t) * kStreams + o) * kHidden + col), n[o]);
        if constexpr (Mix) *reinterpret_cast<float2*>(states + (k * kStreams + o) * kColumns + 2 * lane) = n[o];
      }
      *reinterpret_cast<float2*>(collapsed + t * kColumns + 2 * lane) = c;
      if constexpr (Router) {
        const float x = __fmul_rn(c.x, norm.x), y = __fmul_rn(c.y, norm.y);
        float peak = fmaxf(fabsf(x), fabsf(y));
#pragma unroll
        for (int step = 16; step; step >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
        const float2 scale = operand_scale(peak);
        reinterpret_cast<__half2*>(operands)[(t * kOperandRow >> 1) + lane] =
            __floats2half2_rn(__fmul_rn(x, scale.x), __fmul_rn(y, scale.x));
        if (lane == 0) up[t] = scale.y;
      }
      const float norm2 = warp_sum(__fmaf_rn(c.y, c.y, __fmul_rn(c.x, c.x)));
      if (lane == 0) a.squares[t * kBlocks + block] = norm2;
      if constexpr (Mix) {
        const float all = warp_sum(squares);
        if (lane == 0) a.parts[(int64_t(t) * kBlocks + block) * kLine + kFnRows] = all;
      }
    }
    if (first + kTile < a.tokens) {
      if constexpr (kSum) load_sums(first + kTile + kOwn * warp);
      else load_y(a, first + kTile + kOwn * warp, col, own);
      load_residual(a, first + kTile + kOwn * warp, col, own);
    }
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
        __stcs(a.parts + (int64_t(first + o / kFnRows) * kBlocks + block) * kLine + o % kFnRows, leaf_tree(leaves + o * kPitch));
    }
  }

  if constexpr (Router)  // behind the last pass's barrier
    for (int first = 0; first < a.tokens; first += kTile) gate.multiply(routes, block, first, operands, up);
  if constexpr (kWithShared) expert.gate_up(shared, block, a.tokens, fields, operands, up);

  ds41_meeting::meet(a.gate);
  // Every CTA has read the call's generation. After an abort there are no more calls.
  if constexpr (kSum)
    if (block == 0 && tid == 0 && !aborted) q.state[0] = generation;

  if constexpr (Mix)
    if (warp == kWarps - 1 && block < a.tokens) sum_up(a, block, lane);
  for (int first = kOwn * warp; first < a.tokens; first += kTile)
#pragma unroll
    for (int i = 0; i < kOwn; ++i) {
      const int t = first + i;
      if (t >= a.tokens) continue;
      float part = 0.f;
      if (lane < kBlocks / 4) {
        const float4 q = __ldcs(reinterpret_cast<const float4*>(a.squares + t * kBlocks) + lane);
        part = __fadd_rn(__fadd_rn(q.x, q.y), __fadd_rn(q.z, q.w));
      }
      const float inv = rsqrtf(__fadd_rn(warp_sum(part) / kHidden, a.norm_eps));
      const float2 c = *reinterpret_cast<const float2*>(collapsed + t * kColumns + 2 * lane);
      *reinterpret_cast<__half2*>(a.out + int64_t(t) * kHidden + col) =
          __floats2half2_rn(__fmul_rn(__fmul_rn(c.x, inv), norm.x), __fmul_rn(__fmul_rn(c.y, inv), norm.y));
    }
  const auto inverse = [&](int t) {
    float part = 0.f;
    if (lane < kBlocks / 4) {
      const float4 v = *(reinterpret_cast<const float4*>(a.squares + t * kBlocks) + lane);
      part = __fadd_rn(__fadd_rn(v.x, v.y), __fadd_rn(v.z, v.w));
    }
    return rsqrtf(__fadd_rn(warp_sum(part) / kHidden, a.norm_eps));
  };
  unsigned long long all = 0;
  if constexpr (kWithShared) {
    expert.swiglu(shared, block, a.tokens, inverse);
    all = ds41_meeting::arrive(a.gate, kBlocks, block == 0);
  }
  if constexpr (Router)
    if (block < a.tokens) {
      __syncthreads();  // the shared memory is the routes' from here on
      const float inv = __fmul_rn(inverse(block), routes.drop);
      ds41_routes::route<kThreads>(routes, block, smem, reinterpret_cast<int*>(smem) + kExperts, [&](int e) {
        const float* const from = routes.parts + int64_t(block) * kBlocks * kExperts + e;
        float v[kBlocks];
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) v[b] = __ldcs(from + b * kExperts);
        return __fmul_rn(blocks_sum(v), inv);
      });
    }
  if constexpr (kWithShared) {
    ds41_meeting::await(a.gate, all);
    float* const sums = smem + 2 * kExperts;  // behind the routes' two arrays
    expert.project(shared, block, a.tokens, reinterpret_cast<__half*>(sums + 2 * 4 * 32 * 8), sums);
  }
  if constexpr (kSum)  // never: it keeps the loads
    if (q.units < 0) *reinterpret_cast<volatile uint32_t*>(q.box[q.rank]) = released;
}

// Into `next`, one after another: pre [M][4], post [M][4], comb [M][4][4].
__global__ __launch_bounds__(32) void solve_only(Args a) {
  solve(a, 8 * blockIdx.x, load_logits(a, 8 * blockIdx.x), [&](int t, int r, float pre, float post, const float4& comb) {
    a.next[t * 4 + r] = pre;
    a.next[(a.tokens + t) * 4 + r] = post;
    reinterpret_cast<float4*>(a.next)[2 * a.tokens + t * 4 + r] = comb;
  });
}

int64_t shared_of(bool mix, int tokens, After after) {
  return ((mix ? kStates + kLeaves : 0) + int64_t(tokens) * kColumns) * sizeof(float) + tokens * sizeof(Mixes) +
         (after != kNothing ? operand_rows(tokens) * kOperandRow * sizeof(__half) + tokens * sizeof(float) : 0) +
         (after == kRouterShared ? kFieldBytes : 0);
}
// What a launch holds behind its meeting: the routes' arrays, the shared expert's sums and staged hidden values.
static_assert((2 * kExperts + 2 * 4 * 32 * 8) * sizeof(float) + kSharedTokens * kSharedWidth * sizeof(__half) <=
              (kStates + kLeaves) * sizeof(float));

}  // namespace

int64_t shared_bytes(int tokens, After after) { return shared_of(true, tokens, after); }

cudaError_t launch_mixes(const Args& a, cudaStream_t stream) {
  solve_only<<<(a.tokens + 7) / 8, 32, 0, stream>>>(a);
  return cudaGetLastError();
}

// f(kernel) of the instantiation for `fn` or none, the sum's terms and what follows.
template <class F>
cudaError_t with_kernel(bool mix, int terms, After after, F f) {
  using tensorfold::small_gather::kTerms;
  const auto of = [&](auto sum) {
    constexpr int kSumTerms = decltype(sum)::value;
    if (after != kNothing && !mix) return cudaErrorInvalidValue;
    if (after == kRouterShared) return f(transition<true, kSumTerms, kRouterShared>);
    if (after == kRouter) return f(transition<true, kSumTerms, kRouter>);
    return mix ? f(transition<true, kSumTerms, kNothing>) : f(transition<false, kSumTerms, kNothing>);
  };
  switch (terms) {
    case kNoSum: return of(std::integral_constant<int, kNoSum>{});
    case 0: return of(std::integral_constant<int, 0>{});
    case kTerms: return of(std::integral_constant<int, kTerms>{});
  }
  return cudaErrorInvalidValue;
}

cudaError_t launch(const Args& a, const Hier128Params* sum, const Routes* routes, const Shared* shared, cudaStream_t stream) {
  if (shared && !routes) return cudaErrorInvalidValue;
  const After after = shared ? kRouterShared : routes ? kRouter : kNothing;
  static const cudaError_t attribute = [] {
    for (int terms : {kNoSum, 0, tensorfold::small_gather::kTerms})
      for (int kind : {-1, int(kNothing), int(kRouter), int(kRouterShared)}) {
        const After with = After(max(kind, 0));
        const cudaError_t e = with_kernel(kind >= 0, terms, with, [&](auto kernel) {
          return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(shared_bytes(with == kRouterShared ? kSharedTokens : kMaxTokens, with)));
        });
        if (e != cudaSuccess) return e;
      }
    return cudaSuccess;
  }();
  if (attribute != cudaSuccess) return attribute;
  const int terms = !sum ? kNoSum : sum->weights ? tensorfold::small_gather::kTerms : 0;
  return with_kernel(a.fn != nullptr, terms, after, [&](auto kernel) {
    kernel<<<kBlocks, kThreads, shared_of(a.fn != nullptr, a.tokens, after), stream>>>(
        a, sum ? *sum : Hier128Params{}, routes ? *routes : Routes{}, shared ? *shared : Shared{});
    return cudaGetLastError();
  });
}

}  // namespace ds41_hc
