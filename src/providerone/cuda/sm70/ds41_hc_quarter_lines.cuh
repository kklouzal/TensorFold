// SPDX-License-Identifier: Apache-2.0
// What the two kernels of the HC transition of a shared residual have in common (ds41_hc_quarter.cu, whose comment describes the form
// and its lines, and ds41_hc_quarter_many.cuh): the lines' places and waits, the logits that a launch solves from, the finished rows.
#pragma once
#include "../small_gather_lines128.cuh"
#include "ds41_hc_mixes.cuh"
#include "ds41_hc_quarter_launch.h"
#include "ds41_meeting.cuh"

namespace ds41_hc_quarter {
namespace {

using namespace providerone::small_gather;
using ds41_hc::Logits;
using ds41_hc::Mixes;
using ds41_hc::at;
using ds41_meeting::kTurn;

constexpr uint32_t kAll = 0xffffffffu;
constexpr int kWarps = ds41_hc_quarter::kThreads / 32, kLineEights = 8;
static_assert(kMembers == kMaxWorld / 2 && kPairColumns % 4 == 0 && kPart % 4 == 0 && kRowPairs <= 96 && kRowPairs % 4 == 0);

__device__ __forceinline__ float4 times(const float4& x, float k) {
  return make_float4(__fmul_rn(x.x, k), __fmul_rn(x.y, k), __fmul_rn(x.z, k), __fmul_rn(x.w, k));
}

__device__ __forceinline__ float4 madd(const float4& sum, const float4& x, float k) {
  return make_float4(__fmaf_rn(x.x, k, sum.x), __fmaf_rn(x.y, k, sum.y), __fmaf_rn(x.z, k, sum.z), __fmaf_rn(x.w, k, sum.w));
}

__device__ __forceinline__ float4 added(const float4& a, const float4& b) {
  return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

__device__ __forceinline__ float add_squares(float sum, const float4& x) {
  return __fmaf_rn(x.w, x.w, __fmaf_rn(x.z, x.z, __fmaf_rn(x.y, x.y, __fmaf_rn(x.x, x.x, sum))));
}

__device__ __forceinline__ float add_squares(float sum, const float4 (&x)[kStreams]) {
#pragma unroll
  for (int s = 0; s < kStreams; ++s) sum = add_squares(sum, x[s]);
  return sum;
}

// The sum over a line's eight threads, in each of them.
__device__ __forceinline__ float line_sum(float v) {
#pragma unroll
  for (int step = 1; step < kLineEights; step <<= 1) v = __fadd_rn(v, __shfl_xor_sync(kAll, v, step));
  return v;
}

// 2^k, or for `back` 2^-k, such that values whose squares sum up to `squares` are at most 2^15 times 2^k.
__device__ __forceinline__ float line_scale(float squares, bool back) {
  const int exponent = int(__float_as_uint(squares) >> 23 & 255u) - 127, k = 15 - ((exponent + 2) >> 1);
  return __uint_as_float(uint32_t(127 + (back ? -k : k)) << 23);
}

__device__ __forceinline__ unsigned long long halves(const float4& v) {
  const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
  return *reinterpret_cast<const uint32_t*>(&a) | (unsigned long long)*reinterpret_cast<const uint32_t*>(&b) << 32;
}

__device__ __forceinline__ float4 widened4(unsigned long long v) {
  const uint32_t low = uint32_t(v), high = uint32_t(v >> 32);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&low)), b = __half22float2(*reinterpret_cast<const __half2*>(&high));
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 quad_of(const ulonglong2& v) {
  const float2 a = floats(v.x), b = floats(v.y);
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ unsigned long long load8(const unsigned char* at) {
  return *reinterpret_cast<const volatile unsigned long long*>(at);
}

__device__ __forceinline__ int member_of(const Hier128Params& q) { return q.rank & (kMembers - 1); }

// ---- a call's lines in any mailbox

__device__ __forceinline__ int parity_line(const Hier128Params& q, uint64_t generation) {
  const int slot = int(q.slot);
  return int(generation & 1u) * ((kMembers + 1) * slot + kMembers * (slot / 2));
}

// Stage 3: pair `pair` of row `token` from half-member `member`.
__device__ __forceinline__ int row_line(const Hier128Params& q, uint64_t generation, int member, int token, int pair) {
  const int slot = int(q.slot);
  return parity_line(q, generation) + (kMembers + 1) * slot + member * (slot / 2) + token * kPairs + pair;
}

__device__ __forceinline__ int logit_line(const Args& a, uint64_t generation, int member, int token) {
  return int(a.logits) + (int(generation & 1u) * kMembers + member) * a.logit_rows + token;
}

// A thread's 16 bytes of a line.
__device__ __forceinline__ unsigned char* part_of(unsigned char* box, int line, int t) { return box + int64_t(line) * kLineBytes + t * 16; }

// Until every lane that awaits a line sees the generation in those bits of its flag, or the communicator aborts: false. `flag` is an
// address in this GPU's mailbox for the other lanes too, `seen` what it held at a first load.
constexpr uint64_t kWhole = ~0ull, kLow = 0xffffffffull;        // a stage-3 line's: the low half
__device__ __forceinline__ bool await_flag(const Hier128Params& q, const unsigned char* flag, unsigned long long seen, bool awaited,
                                           uint64_t generation, int source, uint64_t bits = kWhole) {
  unsigned long long since = 0ull;
  for (uint32_t spins = 1;; ++spins) {
    const bool missing = (((seen ^ generation) & bits) != 0) & awaited;
    if (!__any_sync(kAll, missing)) return true;
    if ((spins & 1023u) == 0u && __any_sync(kAll, missing && !keep_spinning(q.abort, since, q.rank, source, uint32_t(generation))))
      return false;
    seen = load8(flag);
  }
}

// ---- the logits

// Of rows first .. first + 7 of the CTA's `rows`, four lanes each (ds41_hc::solve): the members' partials, added in their order.
// `launch`, the generation of their lines, may be a load under way: the lines' flags of both parities and the base go out beside it.
// False once the communicator aborts.
__device__ __forceinline__ bool load_logits(const Args& a, const Hier128Params& q, uint64_t launch, int group, int rows, int first,
                                            Logits& out) {
  const int lane = threadIdx.x & 31, r = lane & 3, token = group + kGroups * min(first + (lane >> 2), rows - 1);
  const unsigned char* const flag[2] = {part_of(q.box[q.rank], logit_line(a, 0, r, token), 7) + 8,
                                        part_of(q.box[q.rank], logit_line(a, 1, r, token), 7) + 8};
  const unsigned long long even = load8(flag[0]), odd = load8(flag[1]);
  const float4 base = *reinterpret_cast<const float4*>(a.base + 8 + 4 * r);
  const float base_p = a.base[r], base_q = a.base[4 + r], scale[3] = {a.scale[0], a.scale[1], a.scale[2]};
  const bool second = launch & 1u;
  if (!await_flag(q, second ? flag[1] : flag[0], second ? odd : even, true, launch, q.rank - member_of(q) + r)) return false;
  const unsigned char* const lines = part_of(q.box[q.rank], logit_line(a, launch, 0, token), 0);
  unsigned long long words[kMembers][3];
  ulonglong2 rows4[kMembers];
#pragma unroll
  for (int j = 0; j < kMembers; ++j) {
    const unsigned char* const line = lines + j * (a.logit_rows * int64_t(kLineBytes));
    words[j][0] = load8(line + (r >> 1) * 8);
    words[j][1] = load8(line + 16 + (r >> 1) * 8);
    rows4[j] = load16(line + 32 + r * 16);
    words[j][2] = load8(line + 96);
  }
  const auto half_of = [&](unsigned long long v) { return __uint_as_float(uint32_t(v >> (r & 1) * 32)); };
  float p = half_of(words[0][0]), s = half_of(words[0][1]), squares = __uint_as_float(uint32_t(words[0][2]));
  float4 m = quad_of(rows4[0]);
#pragma unroll
  for (int j = 1; j < kMembers; ++j) {
    p = __fadd_rn(p, half_of(words[j][0]));
    s = __fadd_rn(s, half_of(words[j][1]));
    squares = __fadd_rn(squares, __uint_as_float(uint32_t(words[j][2])));
    m = added(m, quad_of(rows4[j]));
  }
  const float inv = rsqrtf(__fadd_rn(squares / (kStreams * kHidden), a.norm_eps));
  const auto value = [&](float sum, float scale, float base) { return __fmaf_rn(__fmul_rn(sum, inv), scale, base); };
  out = {value(p, scale[0], base_p), value(s, scale[1], base_q),
         make_float4(value(m.x, scale[2], base.x), value(m.y, scale[2], base.y), value(m.z, scale[2], base.z), value(m.w, scale[2], base.w))};
  return true;
}

// ---- the finished rows

// The part of a row that a CTA finishes: quads (four of the row's line pairs) `share`, `share` + shares, ..., a warp each in turn.
struct Finish {
  int token, share, shares, quads;       // quads 0: none
};

__device__ __forceinline__ Finish finish_of(const Args& a) {
  const int token = ds41_hc_quarter::over(blockIdx.x, a.over_shares), share = blockIdx.x - token * a.shares;
  return {token, share, a.shares, token < a.tokens ? ds41_hc_quarter::over(kQuads - share + a.shares - 1, a.over_shares) : 0};
}

// A thread's eight columns of a finished row: in line pair 4 quad + (lane >> 3) of the row.
struct Eight {
  int member, pair, column;
  bool in0, in1;
};

__device__ __forceinline__ Eight eight_of(int quad) {
  const int lane = threadIdx.x & 31, t = lane & 7, index = 4 * quad + (lane >> 3), member = index / kPairs, pair = index % kPairs;
  const int c = pair * kPairColumns + 4 * t;
  return {member, pair, member * kPart + c, c < kPart, t < 7 && c + 32 < kPart};
}

__device__ __forceinline__ void load_norm(const Args& a, const Eight& e, float4 (&norm)[2]) {
  if (e.in0) norm[0] = *reinterpret_cast<const float4*>(a.norm + e.column);
  if (e.in1) norm[1] = *reinterpret_cast<const float4*>(a.norm + e.column + 32);
}

// 1 / rms of row `token`'s c from the squares in all its lines, when they have come; false once the communicator aborts.
__device__ __forceinline__ bool row_factor(const Args& a, const Hier128Params& q, uint64_t generation, int token, float& factor) {
  constexpr int kDeep = (kRowPairs + 31) / 32;
  const int lane = threadIdx.x & 31;
  const unsigned char* flag[kDeep];
#pragma unroll
  for (int i = 0; i < kDeep; ++i) {
    const int index = min(lane + 32 * i, kRowPairs - 1);
    flag[i] = part_of(q.box[q.rank], row_line(q, generation, index / kPairs, token, index % kPairs), 7) + 8;
  }
  unsigned long long v[kDeep], since = 0ull;
  for (uint32_t spins = 1;; ++spins) {
    int missing = -1;
#pragma unroll
    for (int i = 0; i < kDeep; ++i) v[i] = load8(flag[i]);
#pragma unroll
    for (int i = 0; i < kDeep; ++i)
      if (uint32_t(v[i]) != uint32_t(generation)) missing = i;
    if (!__any_sync(kAll, missing >= 0)) break;
    if ((spins & 1023u) == 0u) {
      const int source = q.rank - member_of(q) + min(lane + 32 * max(missing, 0), kRowPairs - 1) / kPairs;
      if (__any_sync(kAll, missing >= 0 && !keep_spinning(q.abort, since, q.rank, source, uint32_t(generation)))) return false;
    }
  }
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < kDeep; ++i)
    if (lane + 32 * i < kRowPairs) sum = __fadd_rn(sum, __uint_as_float(uint32_t(v[i] >> 32)));
  factor = rsqrtf(__fadd_rn(ds41_hc::warp_sum(sum) / kHidden, a.norm_eps));
  return true;
}

// The finished rows of a CTA, a quad a warp, at most kMost of them. The factor is a warp's without a quad, where there is one: it needs all
// of the row's lines, the others theirs, which they load meanwhile. `eight`, `norm`: the warp's first quad and its weights; `shared`: a
// float of the CTA's for the factor. What it ORs into `released` must be used.
template <int kMost>
__device__ __forceinline__ void finish_rows(const Args& a, const Hier128Params& q, uint64_t generation, const Finish& finish, Eight eight,
                                            float4 (&norm)[2], float* shared, bool aborted, uint32_t& released) {
  constexpr bool kOnce = kMost < kWarps;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int finishing = kOnce ? finish.quads : min(finish.quads, kWarps), factors = kOnce ? finishing : min(finishing, kWarps - 1);
  if (!finish.quads || warp > factors) return;
  const auto line = [&](const Eight& e) { return part_of(q.box[q.rank], row_line(q, generation, e.member, finish.token, e.pair), 0); };
  if (warp == factors) {
    float factor = 0.f;
    aborted = aborted || !row_factor(a, q, generation, finish.token, factor);
    if (lane == 0) *shared = factor;
  }
  bool mine = warp < finishing;
  ulonglong2 v = {};
  const auto take = [&] {
    v = load16(line(eight) + (lane & 7) * 16);
    if ((lane & 7) == 7) released |= release_line(line(eight));
  };
  if (mine) {
    const unsigned char* const flag = line(eight) + kLineBytes - 8;
    aborted = aborted || !await_flag(q, flag, load8(flag), true, generation, q.rank - member_of(q) + eight.member, kLow);
    take();
  }
  __barrier_sync_count(2u, 32u * (factors + 1));
#pragma unroll 1
  for (int nth = warp; mine;) {
    const float squares = __uint_as_float(__shfl_sync(kAll, uint32_t(v.y >> 32), lane | 7));
    const float factor = __fmul_rn(*shared, line_scale(squares, true));
    const auto finished = [&](unsigned long long half4, const float4& by) {
      const float4 x = times(widened4(half4), factor);
      return halves(make_float4(__fmul_rn(x.x, by.x), __fmul_rn(x.y, by.y), __fmul_rn(x.z, by.z), __fmul_rn(x.w, by.w)));
    };
    __half* const to = a.out + int64_t(finish.token) * kHidden + eight.column;
    if (eight.in0) *reinterpret_cast<unsigned long long*>(to) = finished(v.x, norm[0]);
    if (eight.in1) *reinterpret_cast<unsigned long long*>(to + 32) = finished(v.y, norm[1]);
    if (kOnce) break;
    nth += kWarps;
    mine = nth < finish.quads;
    if (!mine) break;
    eight = eight_of(finish.share + nth * finish.shares);      // all the row's lines have come
    load_norm(a, eight, norm);
    take();
  }
}

__host__ __device__ __forceinline__ int rows_of(int tokens, int group) { return (tokens - group + kGroups - 1) / kGroups; }

}  // namespace
}  // namespace ds41_hc_quarter
