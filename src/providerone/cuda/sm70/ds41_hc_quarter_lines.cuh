// SPDX-License-Identifier: Apache-2.0
// What the kernels of the HC transition of a shared residual have in common (ds41_hc_quarter.cu, whose comment describes the forms and
// their lines, and ds41_hc_quarter_many.cuh): the lines' places and waits, the logits that a launch solves from, an Engram layer's
// gates, the taps, the finished rows.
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

// A launch of a residual: any, the one before an Engram layer, the last one (no fn; only it has a probe).
enum class Form { kAny, kEngram, kLast };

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

// A thread's 16 bytes of a line of 60 values in FP16, scaled by a power of two: its columns 4 t .. + 3 (`low`) and 32 + 4 t .. + 3
// (`high`). The tail, which has no `high`, has in its place the low half of the generation and the line's squares, from which the
// receiver takes the scale.
__device__ __forceinline__ ulonglong2 half_line(uint64_t generation, bool tail, const float4& low, const float4& high) {
  const float squares = line_sum(add_squares(add_squares(0.f, low), high)), scale = line_scale(squares, false);
  return {halves(times(low, scale)),
          tail ? uint32_t(generation) | (unsigned long long)__float_as_uint(squares) << 32 : halves(times(high, scale))};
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

// Behind the sum's lines, slots of a line a row for each member: two parities of logits, then the gates.
__device__ __forceinline__ int logit_line(const Args& a, uint64_t generation, int member, int token) {
  return int(a.row_lines) + (int(generation & 1u) * kMembers + member) * a.line_rows + token;
}

__device__ __forceinline__ int gate_line(const Args& a, int member, int token) {
  return int(a.row_lines) + (2 * kMembers + member) * a.line_rows + token;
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

// Whose mailboxes get a line: one that this GPU reads in the same launch goes to its own by itself (kHere), for no single store
// makes it visible there at once: its flag follows by a release, from a warp that stored nothing to the peers, for which it would wait.
enum class To { kAll, kPeers, kHere };

// The first `values` FP32 values of a line a row, four in each of the warp's first lanes' `sum`, as line `line` of those mailboxes.
__device__ __forceinline__ void send_sums(const Hier128Params& q, To to, int line, uint64_t generation, const float4& sum, int values) {
  const int lane = threadIdx.x & 31, member = member_of(q);
  const auto value = [&](int i, float v) { return 4 * lane + i < values ? v : 0.f; };
  const unsigned long long x = bits(value(0, sum.x), value(1, sum.y));
  const unsigned long long y = lane == kLineEights - 1 ? generation : bits(value(2, sum.z), value(3, sum.w));
  const auto box = [&](int j) { return part_of(q.box[q.rank - member + j], line, lane); };
  if (to == To::kHere) {
    if (lane < kLineEights - 1) store16(box(member), x, y);
    __syncwarp();
    if (lane == kLineEights - 1) ds41_meeting::store_release(reinterpret_cast<uint64_t*>(box(member) + 8), y);
  } else if (lane < kLineEights) {
#pragma unroll
    for (int j = 0; j < kMembers; ++j)
      if (to == To::kAll || j != member) store16(box(j), x, y);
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
    const unsigned char* const line = lines + j * (a.line_rows * int64_t(kLineBytes));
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

// ---- an Engram layer's gates

// A thread's quad of its row's four keys and its value, FP16, and of the keys' weights.
struct Engram {
  unsigned long long key[kStreams], value;
  float4 weight[kStreams];
};

// The quad at `column` of this GPU's columns. The rank that projected a column of the keys and the value has 3,200 of these 25,600, so
// four aligned columns are one rank's.
static_assert(kEngramPart % 4 == 0);
__device__ __forceinline__ void load_engram(const Args& a, int token, int column, bool in, Engram& e) {
  const auto four = [&](int c) {
    return __ldcs(reinterpret_cast<const unsigned long long*>(
        a.engram + (int64_t(c / kEngramPart) * a.tokens + token) * kEngramPart + c % kEngramPart));
  };
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    e.key[s] = in ? four(s * kHidden + column) : 0ull;
    e.weight[s] = in ? __ldcs(reinterpret_cast<const float4*>(a.engram_weight + s * kHidden + column)) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  e.value = in ? four(kStreams * kHidden + column) : 0ull;
}

// What a row's gates are made of: of each stream the sums of h (q k) key, of h^2 and of key^2, in this order.
constexpr int kGateSums = 3, kGateValues = kGateSums * kStreams;

// A quad's terms, added to them.
__device__ __forceinline__ void add_gates(float (&sums)[kGateValues], const Engram& e, const float4 (&n)[kStreams]) {
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    const float4 key = widened4(e.key[s]), &w = e.weight[s], &x = n[s];
    float& dot = sums[s];
    dot = __fmaf_rn(__fmul_rn(x.x, w.x), key.x, dot);
    dot = __fmaf_rn(__fmul_rn(x.y, w.y), key.y, dot);
    dot = __fmaf_rn(__fmul_rn(x.z, w.z), key.z, dot);
    dot = __fmaf_rn(__fmul_rn(x.w, w.w), key.w, dot);
    sums[kStreams + s] = add_squares(sums[kStreams + s], x);
    sums[2 * kStreams + s] = add_squares(sums[2 * kStreams + s], key);
  }
}

// The gates of row `token`, which a line's eight threads have, from the members' lines; false once the communicator aborts.
__device__ __forceinline__ bool load_gates(const Args& a, const Hier128Params& q, uint64_t generation, int token, bool live,
                                           float (&gate)[kStreams]) {
  const int lane = threadIdx.x & 31, s = lane & 3;
  const auto line = [&](int j) { return part_of(q.box[q.rank], gate_line(a, j, live ? token : 0), 0); };
  const unsigned char* const flag = line(s) + kLineBytes - 8;
  if (!await_flag(q, flag, load8(flag), live, generation, q.rank - member_of(q) + s)) return false;
  unsigned long long words[kGateSums][kMembers];
#pragma unroll
  for (int k = 0; k < kGateSums; ++k)
#pragma unroll
    for (int j = 0; j < kMembers; ++j) words[k][j] = load8(line(j) + k * 16 + (s >> 1) * 8);
  const auto total = [&](int k) {
    float sum = __uint_as_float(uint32_t(words[k][0] >> (s & 1) * 32));
#pragma unroll
    for (int j = 1; j < kMembers; ++j) sum = __fadd_rn(sum, __uint_as_float(uint32_t(words[k][j] >> (s & 1) * 32)));
    return sum;
  };
  const float factor = __fmul_rn(rsqrtf(__fadd_rn(total(1) / kHidden, a.norm_eps)), rsqrtf(__fadd_rn(total(2) / kHidden, a.norm_eps)));
  const float dot = __fmul_rn(__fmul_rn(total(0), factor), 0.013975424859373686f);       // 1 / sqrt(5120)
  const float own = live && a.live[token] ? ds41_hc::sigmoid(copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot)) : 0.f;
#pragma unroll
  for (int o = 0; o < kStreams; ++o) gate[o] = __shfl_sync(kAll, own, (lane & ~7) | o);
  return true;
}

// ---- a draft tap

constexpr float kTapScale = .25f / 64.f;      // the streams' mean times 2^-6 (kernels/band.py)

// The quad at `column` of this GPU's columns of row `token`, from the sum of its streams.
__device__ __forceinline__ void leave_tap(const Args& a, int token, int column, const float4& streams) {
  *reinterpret_cast<unsigned long long*>(a.tap + token * (kTaps * kPart) + column) = halves(times(streams, kTapScale));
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

// The weights that a finished row's columns are multiplied by; a residual's last launch may have a second row of them, the probe.
struct Weights {
  float4 norm[2], probe[2];
};

template <Form kForm>
__device__ __forceinline__ void load_weights(const Args& a, const Eight& e, Weights& w) {
  const auto columns = [&](const float* row, float4 (&v)[2]) {
    if (e.in0) v[0] = *reinterpret_cast<const float4*>(row + e.column);
    if (e.in1) v[1] = *reinterpret_cast<const float4*>(row + e.column + 32);
  };
  columns(a.norm, w.norm);
  if (kForm == Form::kLast && a.probe) columns(a.probe, w.probe);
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

// The finished rows of a CTA, a quad a warp in turn, at most kMost of them: a warp has all of its quads' lines and weights before it waits
// for the factor. That is a warp's without a quad, where there is one: it needs all of the row's lines, the others theirs, which they
// load meanwhile. `first`, `first_weights`: the warp's first quad and its weights; `shared`: a float of the CTA's for the factor. What it
// ORs into `released` must be used.
template <int kMost, Form kForm>
__device__ __forceinline__ void finish_rows(const Args& a, const Hier128Params& q, uint64_t generation, const Finish& finish, const Eight& first,
                                            const Weights& first_weights, float* shared, bool aborted, uint32_t& released) {
  constexpr int kDeep = (kMost + kWarps - 1) / kWarps;      // a warp's quads
  const int lane = threadIdx.x & 31, t = lane & 7, warp = threadIdx.x >> 5;
  const int finishing = kMost < kWarps ? finish.quads : min(finish.quads, kWarps), factors = kMost < kWarps ? finishing : min(finishing, kWarps - 1);
  if (!finish.quads || warp > factors) return;
  const auto line = [&](const Eight& e) { return part_of(q.box[q.rank], row_line(q, generation, e.member, finish.token, e.pair), 0); };
  Eight eight[kDeep];
  Weights weights[kDeep] = {};      // the probe multiplies those beyond a row by 0
  bool mine[kDeep];
  eight[0] = first;
  weights[0] = first_weights;
#pragma unroll
  for (int i = 0; i < kDeep; ++i) {
    mine[i] = warp + i * kWarps < finish.quads;
    if (i && mine[i]) {
      eight[i] = eight_of(finish.share + (warp + i * kWarps) * finish.shares);
      load_weights<kForm>(a, eight[i], weights[i]);
    }
  }
  if (warp == factors) {
    float factor = 0.f;
    aborted = aborted || !row_factor(a, q, generation, finish.token, factor);
    if (lane == 0) *shared = factor;
  }
  ulonglong2 v[kDeep] = {};
  if (mine[0]) {
    Eight watched = eight[0];      // a line's threads 0 .. kDeep - 1 watch those of one quad each
#pragma unroll
    for (int i = 1; i < kDeep; ++i)
      if (t == i && mine[i]) watched = eight[i];
    const unsigned char* const flag = line(watched) + kLineBytes - 8;
    aborted = aborted || !await_flag(q, flag, load8(flag), true, generation, q.rank - member_of(q) + watched.member, kLow);
#pragma unroll
    for (int i = 0; i < kDeep; ++i)
      if (mine[i]) {
        v[i] = load16(line(eight[i]) + t * 16);
        if (t == 7) released |= release_line(line(eight[i]));
      }
  }
  __barrier_sync_count(2u, 32u * (factors + 1));
#pragma unroll
  for (int i = 0; i < kDeep; ++i) {
    if (!mine[i]) break;
    const float squares = __uint_as_float(__shfl_sync(kAll, uint32_t(v[i].y >> 32), lane | 7));
    const float back = line_scale(squares, true), factor = __fmul_rn(*shared, back);
    const auto finished = [&](unsigned long long half4, const float4& by) {
      const float4 x = times(widened4(half4), factor);
      return halves(make_float4(__fmul_rn(x.x, by.x), __fmul_rn(x.y, by.y), __fmul_rn(x.z, by.z), __fmul_rn(x.w, by.w)));
    };
    const Eight& e = eight[i];
    __half* const to = a.out + int64_t(finish.token) * kHidden + e.column;
    if (e.in0) *reinterpret_cast<unsigned long long*>(to) = finished(v[i].x, weights[i].norm[0]);
    if (e.in1) *reinterpret_cast<unsigned long long*>(to + 32) = finished(v[i].y, weights[i].norm[1]);
    if (kForm == Form::kLast && a.probe) {
      float sum = 0.f;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float4 x = (h ? e.in1 : e.in0) ? widened4(h ? v[i].y : v[i].x) : make_float4(0.f, 0.f, 0.f, 0.f), &w = weights[i].probe[h];
        sum = __fmaf_rn(x.w, w.w, __fmaf_rn(x.z, w.z, __fmaf_rn(x.y, w.y, __fmaf_rn(x.x, w.x, sum))));
      }
      sum = ds41_hc::warp_sum(__fmul_rn(sum, back));
      if (lane == 0) a.probed[finish.token * kQuads + finish.share + (warp + i * kWarps) * finish.shares] = sum;
    }
  }
}

__host__ __device__ __forceinline__ int rows_of(int tokens, int group) { return (tokens - group + kGroups - 1) / kGroups; }

}  // namespace
}  // namespace ds41_hc_quarter
