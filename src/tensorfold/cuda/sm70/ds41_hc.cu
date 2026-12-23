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

#include "../small_gather_lines128.cuh"
#include "ds41_hc_launch.h"
#include "ds41_meeting.cuh"

namespace ds41_hc {
namespace {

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

constexpr long long kFirstUnits = 2 * kBlocks;    // of more units the last ones' lines would hold the weights up instead
// Terms: kNoSum, the all-reduce's (hier128_kernel), or kAhead: the attention's last projection has sent the partials.
constexpr int kNoSum = -1;
template <bool Mix, int Terms>
__global__ __launch_bounds__(kThreads, 1) void transition(Args a, Hier128Params q) {
  constexpr bool kSum = Terms != kNoSum;
  const bool adds = kSum || a.y;
  extern __shared__ __align__(16) float smem[];
  float* states = smem;                                     // [8 tokens][4][64] this pass's new residual
  float* leaves = states + (Mix ? kStates : 0);             // [8 tokens][24][33] the lanes' dots
  float* collapsed = leaves + (Mix ? kLeaves : 0);          // [tokens][64]
  Mixes* mixes = reinterpret_cast<Mixes*>(collapsed + a.tokens * kColumns);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x;
  const int col = block * kColumns + 2 * lane;

  // Eights of tokens go to `solvers` warps in turn: to all, or to the last ones, which have no unit of the sum.
  int solver = warp, solvers = kWarps;
  uint64_t generation = 0;
  const int half = q.world / 2;
  const bool split = Terms != tensorfold::small_gather::kAhead && q.units <= kBlocks;  // a CTA's first `half` warps share its unit's stage 1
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
      if constexpr (Terms >= 0)
        if (unit < q.units && warp < half)
          tensorfold::small_gather::send_partial<Terms>(q, unit, (q.rank + warp) % half, next);
      if (generation == 0) next();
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

int64_t shared_of(bool mix, int tokens) {
  return ((mix ? kStates + kLeaves : 0) + int64_t(tokens) * kColumns) * sizeof(float) + tokens * sizeof(Mixes);
}

}  // namespace

int64_t shared_bytes(int tokens) { return shared_of(true, tokens); }

cudaError_t launch_mixes(const Args& a, cudaStream_t stream) {
  solve_only<<<(a.tokens + 7) / 8, 32, 0, stream>>>(a);
  return cudaGetLastError();
}

// f(kernel) of the instantiation for `fn` or none and the sum's terms.
template <class F>
cudaError_t with_kernel(bool mix, int terms, F f) {
  using tensorfold::small_gather::kAhead;
  using tensorfold::small_gather::kTerms;
  switch (terms) {
    case kAhead: return mix ? f(transition<true, kAhead>) : f(transition<false, kAhead>);
    case kNoSum: return mix ? f(transition<true, kNoSum>) : f(transition<false, kNoSum>);
    case 0: return mix ? f(transition<true, 0>) : f(transition<false, 0>);
    case kTerms: return mix ? f(transition<true, kTerms>) : f(transition<false, kTerms>);
  }
  return cudaErrorInvalidValue;
}

cudaError_t launch(const Args& a, const Hier128Params* sum, cudaStream_t stream) {
  static const cudaError_t attribute = [] {
    for (int terms : {kNoSum, 0, tensorfold::small_gather::kTerms, tensorfold::small_gather::kAhead})
      for (bool mix : {false, true}) {
        const cudaError_t e = with_kernel(mix, terms, [](auto kernel) {
          return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(shared_bytes(kMaxTokens)));
        });
        if (e != cudaSuccess) return e;
      }
    return cudaSuccess;
  }();
  if (attribute != cudaSuccess) return attribute;
  const int terms = !sum ? kNoSum : !sum->send ? tensorfold::small_gather::kAhead : sum->weights ? tensorfold::small_gather::kTerms : 0;
  return with_kernel(a.fn != nullptr, terms, [&](auto kernel) {
    kernel<<<kBlocks, kThreads, shared_of(a.fn != nullptr, a.tokens), stream>>>(a, sum ? *sum : Hier128Params{});
    return cudaGetLastError();
  });
}

}  // namespace ds41_hc
