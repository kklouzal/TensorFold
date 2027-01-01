// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 HC transition (ds41_hc.cu's mathematics) of a residual that four linked GPUs share, 1,280 columns each (SM70).
//
//   y   = the GPUs' partials, summed by the first two hops of the row all-reduce (small_gather_lines128.cuh), which leave each
//         GPU its own columns of every row
//   n, c = the new residual and its collapse (ds41_hc.cu) of these columns, in place
//   out = FP16(c * norm / sqrt(mean(c^2) + eps)): the third hop carries c and its squares instead of y, and every GPU finishes
//         the whole row
//   the next logits need sums over all columns: a GPU sends its 24 dots and its squares of n, a line a row, and the next launch,
//         which alone needs them, adds the four up before it solves the mixes
//
// Before an Engram layer (kEngram) n is first n + g v: g, a row's and stream's gate (kernels/engram.py), needs three sums over all
// columns, of h (q k) key, h^2 and key^2. A GPU sends its 12 of a row in a line, and the CTAs wait for the four within the launch.
// A residual's last launch has no fn and sends no logits. It may leave the sums of c times a row of weights (`probe`). A launch may
// also leave these columns' mean over the streams (`tap`), which join() makes whole.
//
// So each GPU reads a quarter of the fn rows and of the residual, and no CTA meets all the others.
//
// The CTAs. kPairs x kGroups of them have a line pair (60 columns) of every kGroups-th row, as in ds41_query's shares: a warp
// takes four rows' pairs through the two hops and expands them. Up to two such units a CTA, other warps send the units' first
// lines. Warps without lines solve the CTA's mixes meanwhile. Then all threads form the 24 dots of the CTA's rows from shared
// memory, a warp three fn rows; the last CTA of a row group adds them up and sends the lines of logits. All kBlocks CTAs finish
// rows: a CTA a part of one row, whose lines it takes as they arrive.
//
// Numbers. y is not rounded before it is added to the residual (ds41_hc.cu adds FP16(y)). c crosses the links in FP16, each line's
// 60 values scaled by the power of two that brings their root sum of squares below 2^15, which both sides take from the
// squares in the line: they neither overflow nor lose bits. Every sum is a fixed tree: a token's values do not depend on the
// tokens beside it, and the GPUs of both halves get the same bits.
//
// Lines. Those of the sum are hier128_kernel's (its generations, whole-line stores, bounded waits and reuse), with other warps
// on them. A stage-3 line has the low half of the generation and its FP32 squares in the flag's place, so a line of 2^32 calls
// ago would pass for a new one: it was written by the last call of the same parity with as many rows, some days earlier at
// most. Lines of logits (hier128_lines) have a generation of their own, state[2], the count of the launches that sent some: launch
// m + 1 reads those of launch m, whatever sums were made in between. Reuse: a GPU writes those of parity m again in its launch
// m + 2, after its launch m + 1 had every stage-3 line of a peer, which the peer's CTAs sent after they had solved the mixes from the
// lines of launch m. Lines of gates have the sum's generation and one parity: a GPU sends a row's after its CTAs had first lines of
// the same call from every peer, each of which had then finished its launches before, and with them the reading of older gates.
//
// Progress: all CTAs are resident together (the binding checks it). A CTA waits for lines of logits, sent by launches that are over
// or wait for no later one; then for its units' peers, whose units wait for no CTA of their own GPU; then, before an Engram layer,
// for gates, which a row group's last CTA sends when all of the group have passed those waits; then for stage-3 lines, which every
// CTA sends before it waits for any. An abort ends the waits; the outputs are then undefined.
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
constexpr int kWarps = ds41_hc_quarter::kThreads / 32, kUnitRows = 4;     // a unit: a pair of each of four rows, a warp's
constexpr int kTile = 8, kFnWarp = kFnRows / kWarps, kPitch = 33;         // rows a pass of the dots; fn rows of a warp
static_assert(kTile * kFnRows <= ds41_hc_quarter::kThreads);
constexpr int kLeaves = kTile * kFnRows * kPitch, kLineEights = 8;
constexpr int kRowPairs = kMembers * kPairs;                              // a finished row's lines, four a warp
static_assert(kMembers == kMaxWorld / 2 && kPairColumns % 4 == 0 && kPart % 4 == 0 && kRowPairs <= 96 && kRowPairs == 4 * kQuads);
static_assert(kEngramPart % 4 == 0);
constexpr float kTapScale = .25f / 64.f;                                  // the streams' mean times 2^-6 (kernels/band.py)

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

__device__ __forceinline__ unsigned long long load8(const unsigned char* at) {
  return *reinterpret_cast<const volatile unsigned long long*>(at);
}

// ---- a call's lines in any mailbox

__device__ __forceinline__ long long parity_line(const Hier128Params& q, uint64_t generation) {
  return (long long)(generation & 1u) * ((kMembers + 1) * q.slot + kMembers * (q.slot / 2));
}

// Stage 3: pair `pair` of row `token` from half-member `member`.
__device__ __forceinline__ long long row_line(const Hier128Params& q, uint64_t generation, int member, int token, int pair) {
  return parity_line(q, generation) + (kMembers + 1) * q.slot + member * (q.slot / 2) + token * kPairs + pair;
}

// Behind the sum's lines, slots of a line a row for each member: two parities of logits, then the gates.
__device__ __forceinline__ long long logit_line(const Args& a, uint64_t generation, int member, int token) {
  return a.row_lines + (int(generation & 1u) * kMembers + member) * a.line_rows + token;
}

__device__ __forceinline__ long long gate_line(const Args& a, int member, int token) {
  return a.row_lines + (2 * kMembers + member) * a.line_rows + token;
}

// Until every lane that awaits a line sees the generation in those bits of its flag, or the communicator aborts: false.
constexpr uint64_t kWhole = ~0ull, kLow = 0xffffffffull;        // a stage-3 line's: the low half
__device__ __forceinline__ bool await_flag(const Hier128Params& q, const unsigned char* line, bool awaited, uint64_t generation,
                                           int source, uint64_t bits = kWhole) {
  unsigned long long since = 0ull;
  for (uint32_t spins = 1;; ++spins) {
    const bool missing = ((load8(line + kLineBytes - 8) ^ generation) & bits) != 0 && awaited;
    if (!__any_sync(kAll, missing)) return true;
    if ((spins & 1023u) == 0u && __any_sync(kAll, missing && !keep_spinning(q.abort, since, q.rank, source, uint32_t(generation))))
      return false;
  }
}

// ---- the logits

// Of rows first .. first + 7 of the CTA's `rows`, four lanes each (ds41_hc::solve): the members' partials, added in their order.
// False once the communicator aborts.
__device__ __forceinline__ bool load_logits(const Args& a, const Hier128Params& q, uint64_t generation, int group, int rows, int first,
                                            Logits& out) {
  const int lane = threadIdx.x & 31, r = lane & 3, token = group + kGroups * min(first + (lane >> 2), rows - 1);
  const auto line = [&](int j) { return q.box[q.rank] + logit_line(a, generation, j, token) * kLineBytes; };
  if (!await_flag(q, line(r), true, generation, q.rank - q.rank % kMembers + r)) return false;
  unsigned long long words[kMembers][3];
  ulonglong2 rows4[kMembers];
#pragma unroll
  for (int j = 0; j < kMembers; ++j) {
    words[j][0] = load8(line(j) + (r >> 1) * 8);
    words[j][1] = load8(line(j) + 16 + (r >> 1) * 8);
    rows4[j] = load16(line(j) + 32 + r * 16);
    words[j][2] = load8(line(j) + 96);
  }
  const float4 base = *reinterpret_cast<const float4*>(a.base + 8 + 4 * r);
  const float base_p = a.base[r], base_q = a.base[4 + r], scale[3] = {a.scale[0], a.scale[1], a.scale[2]};
  const auto half_of = [&](unsigned long long v) { return __uint_as_float(uint32_t(v >> (r & 1) * 32)); };
  float p = half_of(words[0][0]), s = half_of(words[0][1]), squares = __uint_as_float(uint32_t(words[0][2]));
  const auto four = [&](int j) {
    const float2 low = floats(rows4[j].x), high = floats(rows4[j].y);
    return make_float4(low.x, low.y, high.x, high.y);
  };
  float4 m = four(0);
#pragma unroll
  for (int j = 1; j < kMembers; ++j) {
    p = __fadd_rn(p, half_of(words[j][0]));
    s = __fadd_rn(s, half_of(words[j][1]));
    squares = __fadd_rn(squares, __uint_as_float(uint32_t(words[j][2])));
    m = added(m, four(j));
  }
  const float inv = rsqrtf(__fadd_rn(squares / (kStreams * kHidden), a.norm_eps));
  const auto value = [&](float sum, float scale, float base) { return __fmaf_rn(__fmul_rn(sum, inv), scale, base); };
  m = make_float4(value(m.x, scale[2], base.x), value(m.y, scale[2], base.y), value(m.z, scale[2], base.z),
                  value(m.w, scale[2], base.w));
  out = {value(p, scale[0], base_p), value(s, scale[1], base_q), m};
  return true;
}

// Whose mailboxes get a line: one that this GPU reads in the same launch goes to its own by itself (kHere), for no single store
// makes it visible there at once: its flag follows by a release.
enum class To { kAll, kPeers, kHere };

// The first 4 `fours` values of a row's partials (a.parts) that a group's CTAs left, added up by one warp in a fixed tree, as line
// `line` of those mailboxes.
__device__ __forceinline__ void send_row(const Args& a, const Hier128Params& q, To to, long long line, uint64_t generation, int row,
                                         int fours) {
  constexpr int kDeep = (kPairs + 3) / 4;
  const int lane = threadIdx.x & 31, quarter = lane >> 3, eighth = lane & 7;       // values 4 eighth .. + 3
  float4 part[kDeep];
#pragma unroll
  for (int j = 0; j < kDeep; ++j) {
    const int c = quarter + 4 * j;
    part[j] = c < kPairs && eighth < fours
                  ? __ldcs(reinterpret_cast<const float4*>(a.parts + (row * kPairs + c) * kLine) + eighth)
                  : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  float4 sum = part[0];
#pragma unroll
  for (int j = 1; j < kDeep; ++j) sum = added(sum, part[j]);
#pragma unroll
  for (int step = 16; step > 4; step >>= 1)
    sum = added(sum, make_float4(__shfl_xor_sync(kAll, sum.x, step), __shfl_xor_sync(kAll, sum.y, step),
                                 __shfl_xor_sync(kAll, sum.z, step), __shfl_xor_sync(kAll, sum.w, step)));
  const int member = q.rank % kMembers;
  const unsigned long long x = eighth < 6 ? bits(sum.x, sum.y) : eighth == 6 ? __float_as_uint(sum.x) : 0ull;
  const unsigned long long y = eighth < 6 ? bits(sum.z, sum.w) : eighth == 6 ? 0ull : generation;
  const auto at = [&](int j) { return q.box[q.rank - member + j] + line * kLineBytes + lane * 16; };
  if (to == To::kHere) {
    if (lane < kLineEights - 1) store16(at(member), x, y);
    __syncwarp();
    if (lane == kLineEights - 1) ds41_meeting::store_release(reinterpret_cast<uint64_t*>(at(member) + 8), y);
  } else if (lane < kLineEights) {
#pragma unroll 1
    for (int j = 0; j < kMembers; ++j)
      if (to == To::kAll || j != member) store16(at(j), x, y);
  }
}

// Whether this CTA is the last of its group to come, for thread 0: the stores that any of them made before are then visible.
__device__ __forceinline__ bool last_of_group(const Args& a, int group, int pair) {
  const unsigned one = pair ? 1u : unsigned(kTurn) - (kPairs - 1);
  return (ds41_meeting::add_acq_rel(a.arrived + group, one) + one) % unsigned(kTurn) == 0u;
}

// ---- the sum's first two hops

// A thread's place in unit u of a CTA: group g of eight threads has the pair of the unit's row g.
__device__ __forceinline__ UnitPlace row_pairs(int tokens, int group, int pair, int u) {
  const int g = threadIdx.x >> 3 & 3, t = threadIdx.x & 7, token = group + kGroups * (kUnitRows * u + g);
  const int c0 = pair * kPairColumns + 4 * t, c1 = c0 + 32;
  const bool tail = t == 7, live = token < tokens;
  const long long index = token * kPairs + pair;
  return {t, tail, live, live && c0 < kPart, live && !tail && c1 < kPart, 2 * index, 2 * index + 1, index, token, c0, c1};
}

// Half-member j's part of this rank's partial, as its stage-1 lines.
template <int Terms, class Generation>
__device__ __forceinline__ void send_part(const Hier128Params& q, const UnitPlace& here, int j, Generation next) {
  const int member = q.rank % kMembers;
  const unsigned used = used_terms<Terms>(q, here);
  const Partial<Terms> v = load_partial<Terms>(q, here, j, true);
  const uint64_t generation = next();
  float4 x, y;
  partial_value<Terms>(q, here, v, used, x, y);
  if (here.live) send_pair(q, here, generation, q.rank - member + j, parity_line(q, generation) + member * q.slot, x, y);
}

// This rank's columns of the unit's rows, summed over the ranks: sum_unit's first two hops and their sums, from this rank's own
// partial (sa, sb). False once the communicator aborts.
__device__ __forceinline__ bool take_sums(const Hier128Params& q, const UnitPlace& here, uint64_t generation, float4& sa, float4& sb,
                                          uint32_t& released) {
  const int member = q.rank % kMembers, partner = (q.rank + kMembers) % q.world, t = here.t;
  const unsigned char* const box = q.box[q.rank];
  const long long first = parity_line(q, generation), second = first + kMembers * q.slot;
  // Stage 1. Lane t of a pair's eight watches line t % 2 of the peer t / 2 after this rank.
  const auto peer = [&](int i) { return (member + 1 + i) % kMembers; };
  const int watched = t < 6 ? t : 0;
  if (!await_flag(q, box + (first + peer(watched >> 1) * q.slot + here.l0 + (watched & 1)) * kLineBytes, here.live && t < 6, generation,
                  q.rank - member + peer(watched >> 1)))
    return false;
  ulonglong2 v[kMembers][2] = {}, w[2] = {};
#pragma unroll
  for (int j = 0; j < kMembers; ++j)
#pragma unroll
    for (int l = 0; l < 2; ++l)
      if (here.live && j != member) v[j][l] = load16(box + (first + j * q.slot + here.l0 + l) * kLineBytes + t * 16);
  const auto four = [](const ulonglong2& v) {
    const float2 a = floats(v.x), b = floats(v.y);
    return make_float4(a.x, a.y, b.x, b.y);
  };
  const float4 a = sa, b = sb;
#pragma unroll
  for (int j = 0; j < kMembers; ++j) {  // member order
    const float4 x = j == member ? a : four(v[j][0]), y = j == member ? b : four(v[j][1]);
    sa = j ? plus(sa, x) : x;
    sb = j ? plus(sb, y) : y;
  }
  // Stage 2; half 0 first
  if (here.live) send_pair(q, here, generation, partner, second, sa, sb);
  if (!await_flag(q, box + (second + here.l0 + (t & 1)) * kLineBytes, here.live && t < 2, generation, partner)) return false;
#pragma unroll
  for (int l = 0; l < 2; ++l)
    if (here.live) w[l] = load16(box + (second + here.l0 + l) * kLineBytes + t * 16);
  const bool low = q.rank < kMembers;
  const float4 x = four(w[0]), y = four(w[1]);
  sa = low ? plus(sa, x) : plus(x, sa);
  sb = low ? plus(sb, y) : plus(y, sb);
  if (here.live && here.tail)
#pragma unroll
    for (int l = 0; l < 2; ++l) {
      released |= release_line(box + (second + here.l0 + l) * kLineBytes);
#pragma unroll
      for (int j = 0; j < kMembers; ++j)
        if (j != member) released |= release_line(box + (first + j * q.slot + here.l0 + l) * kLineBytes);
    }
  return true;
}

// A thread's columns of the residual: the pair's quad `low` (thread 7: columns 28 .. 31) and `high`.
struct Residual {
  float4 low[kStreams], high[kStreams];
};

__device__ __forceinline__ void load_residual(const Args& a, const UnitPlace& here, Residual& r) {
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    const float* const row = a.residual + (int64_t(here.token) * kStreams + s) * kPart;
    r.low[s] = here.in0 && a.base ? __ldcs(reinterpret_cast<const float4*>(row + here.c0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    r.high[s] = here.in1 && a.base ? __ldcs(reinterpret_cast<const float4*>(row + here.c1)) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
}

// ---- an Engram layer's gates

// A thread's columns of its row's four keys and its value, FP16, and of the keys' weights.
struct Engram {
  unsigned long long key[kStreams][2], value[2];
  float4 weight[kStreams][2];
};

// The rank that projected a column of the keys and the value has 3,200 of these 25,600, so four aligned columns are one rank's.
__device__ __forceinline__ unsigned long long engram_four(const Args& a, int token, int column) {
  return __ldcs(reinterpret_cast<const unsigned long long*>(
      a.engram + (int64_t(column / kEngramPart) * a.tokens + token) * kEngramPart + column % kEngramPart));
}

__device__ __forceinline__ void load_engram(const Args& a, const UnitPlace& here, int member, Engram& e) {
  const int own[2] = {member * kPart + here.c0, member * kPart + here.c1};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const bool in = h ? here.in1 : here.in0;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      e.key[s][h] = in ? engram_four(a, int(here.token), s * kHidden + own[h]) : 0ull;
      e.weight[s][h] = in ? __ldcs(reinterpret_cast<const float4*>(a.engram_weight + s * kHidden + own[h])) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    e.value[h] = in ? engram_four(a, int(here.token), kStreams * kHidden + own[h]) : 0ull;
  }
}

// A row's partials of the gates from this pair's columns: in the order of the streams their sums of h (q k) key, of h^2 and of key^2.
__device__ __forceinline__ void leave_gates(const Args& a, const UnitPlace& here, int pair, const Engram& e, const float4 (&n)[2][kStreams]) {
  float dot[kStreams], own[kStreams], keys[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    dot[s] = own[s] = keys[s] = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float4 key = widened4(e.key[s][h]), &w = e.weight[s][h], &x = n[h][s];
      dot[s] = __fmaf_rn(__fmul_rn(x.x, w.x), key.x, dot[s]);
      dot[s] = __fmaf_rn(__fmul_rn(x.y, w.y), key.y, dot[s]);
      dot[s] = __fmaf_rn(__fmul_rn(x.z, w.z), key.z, dot[s]);
      dot[s] = __fmaf_rn(__fmul_rn(x.w, w.w), key.w, dot[s]);
      own[s] = add_squares(own[s], x);
      keys[s] = add_squares(keys[s], key);
    }
#pragma unroll
    for (int step = 1; step < kLineEights; step <<= 1) {
      dot[s] = __fadd_rn(dot[s], __shfl_xor_sync(kAll, dot[s], step));
      own[s] = __fadd_rn(own[s], __shfl_xor_sync(kAll, own[s], step));
      keys[s] = __fadd_rn(keys[s], __shfl_xor_sync(kAll, keys[s], step));
    }
  }
  if (here.live && here.t < 3) {
    const float* const from = here.t == 0 ? dot : here.t == 1 ? own : keys;
    *reinterpret_cast<float4*>(a.parts + ((a.tokens + here.token) * kPairs + pair) * kLine + 4 * here.t) =
        make_float4(from[0], from[1], from[2], from[3]);
  }
}

// The gates of the row that a thread's eight have, from the members' lines; false once the communicator aborts.
__device__ __forceinline__ bool load_gates(const Args& a, const Hier128Params& q, uint64_t generation, const UnitPlace& here,
                                           float (&gate)[kStreams]) {
  const int lane = threadIdx.x & 31, s = lane & 3, token = here.live ? int(here.token) : 0;
  const auto line = [&](int j) { return q.box[q.rank] + gate_line(a, j, token) * kLineBytes; };
  if (!await_flag(q, line(s), here.live, generation, q.rank - q.rank % kMembers + s)) return false;
  unsigned long long words[3][kMembers];
#pragma unroll
  for (int k = 0; k < 3; ++k)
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
  const float own = here.live && a.live[token] ? ds41_hc::sigmoid(copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot)) : 0.f;
#pragma unroll
  for (int o = 0; o < kStreams; ++o) gate[o] = __shfl_sync(kAll, own, (lane & ~7) | o);
  return true;
}

// ---- the finished rows

// The part of a row that a CTA finishes: quads (four of the row's line pairs) `share`, `share` + shares, ..., a warp each in turn.
struct Finish {
  int token, share, shares, quads;       // quads 0: none
};

__device__ __forceinline__ Finish finish_of(int tokens) {
  const int shares = min(kBlocks / tokens, kQuads), token = blockIdx.x / shares, share = blockIdx.x % shares;
  return {token, share, shares, token < tokens ? (kQuads - share + shares - 1) / shares : 0};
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

__device__ __forceinline__ void load_columns(const float* row, const Eight& e, float4 (&v)[2]) {
  if (e.in0) v[0] = *reinterpret_cast<const float4*>(row + e.column);
  if (e.in1) v[1] = *reinterpret_cast<const float4*>(row + e.column + 32);
}

// 1 / rms of row `token`'s c from the squares in all its lines, when they have come; false once the communicator aborts.
__device__ __forceinline__ bool row_factor(const Args& a, const Hier128Params& q, uint64_t generation, int token, float& factor) {
  constexpr int kDeep = (kRowPairs + 31) / 32;
  const int lane = threadIdx.x & 31;
  const unsigned char* flag[kDeep];
#pragma unroll
  for (int i = 0; i < kDeep; ++i) {
    const int index = min(lane + 32 * i, kRowPairs - 1);
    flag[i] = q.box[q.rank] + row_line(q, generation, index / kPairs, token, index % kPairs) * kLineBytes + kLineBytes - 8;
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
      const int source = q.rank - q.rank % kMembers + min(lane + 32 * max(missing, 0), kRowPairs - 1) / kPairs;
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

// ----

// The launch's shared memory, for `most` rows in a CTA.
struct Shared {
  float* states;        // [most][4][60] the new residual
  float* leaves;        // [8][24][33] the lanes' dots
  ulonglong2* lines;    // [most][8] the stage-3 lines
  Mixes* mixes;         // [most]
  int* last;            // whether this CTA is its group's last
  float* factor;        // the finished row's

  static __host__ __device__ __forceinline__ int64_t bytes(int most) {
    return (int64_t(most) * kStreams * kPairColumns + kLeaves) * sizeof(float) + most * (kLineEights * sizeof(ulonglong2) + sizeof(Mixes)) + 16;
  }
  __device__ __forceinline__ Shared(float* at, int most) {
    states = at;
    leaves = states + most * kStreams * kPairColumns;
    lines = reinterpret_cast<ulonglong2*>(leaves + kLeaves);
    mixes = reinterpret_cast<Mixes*>(lines + most * kLineEights);
    last = reinterpret_cast<int*>(mixes + most);
    factor = reinterpret_cast<float*>(last + 1);
  }
};

__device__ __forceinline__ int rows_of(int tokens, int group) { return (tokens - group + kGroups - 1) / kGroups; }

// A launch of a residual: any, the one before an Engram layer, the last one (no fn; only it has a probe).
enum class Form { kAny, kEngram, kLast };

template <Form kForm>
__global__ __launch_bounds__(ds41_hc_quarter::kThreads, 1) void transition(Args a, Hier128Params q) {
  extern __shared__ __align__(16) float smem[];
  constexpr bool kGated = kForm == Form::kEngram, kLast = kForm == Form::kLast;
  const Shared local(smem, rows_of(a.tokens, 0));
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x;
  const int group = block / kPairs, pair = block % kPairs, rows = group < kGroups ? rows_of(a.tokens, group) : 0;
  const int member = q.rank % kMembers;

  // Warps: units' first, then, for up to two units (split), those that send the units' stage-1 lines to the three peers. The
  // last ones solve, eight rows each.
  const int units = (rows + kUnitRows - 1) / kUnitRows;
  const bool split = units * kMembers <= kWarps;
  const int busy = split ? units * kMembers : units;
  const int solvers = max(1, min((rows + 7) / 8, kWarps - busy)), solver = kWarps - 1 - warp;
  const bool solves = a.base && solver < solvers && 8 * solver < rows;
  const uint64_t taken = *const_cast<const volatile uint64_t*>(q.state + 2);
  uint64_t generation = 0;
  const auto next = [&] { return generation = next_generation(q.state); };
  bool aborted = false;
  uint32_t released = 0u;

  // Before the weights, which only the dots need, comes what the rows wait for: an SM's loads come back in the order of their issue.
  Logits logits;
  const bool early = solves && warp >= busy;
  if (early) aborted = !load_logits(a, q, taken, group, rows, 8 * solver, logits);

  const UnitPlace here = row_pairs(a.tokens, group, pair, split && units == 2 ? warp & 1 : split ? 0 : warp);
  const int away = split ? units == 2 ? warp >> 1 : warp : 0;       // 0: this rank's own part
  float4 sa = {}, sb = {};
  if (warp >= busy) next();
  else if (away == 0) {
    if (q.weights) first_lines<kTerms>(q, here, next, split, generation, sa, sb);
    else first_lines<0>(q, here, next, split, generation, sa, sb);
  } else {
    if (q.weights) send_part<kTerms>(q, here, (member + away) % kMembers, next);
    else send_part<0>(q, here, (member + away) % kMembers, next);
  }
  __syncthreads();  // the CTA's first lines are sent: its weights would hold up their partials, and with them every rank

  if (solves && !early) aborted = !load_logits(a, q, taken, group, rows, 8 * solver, logits);
  Residual r;
  if (warp < units) load_residual(a, here, r);
  Engram engram;
  if (kGated && warp < units) load_engram(a, here, member, engram);
  const Finish finish = finish_of(a.tokens);
  Eight eight = eight_of(finish.share + warp * finish.shares);
  float4 norm[2] = {}, probe[2] = {};
  if (warp < finish.quads) {
    load_columns(a.norm, eight, norm);
    if (kLast && a.probe) load_columns(a.probe, eight, probe);
  }
  float2 w[kFnWarp][kStreams];
  const int column = pair * kPairColumns + 2 * lane;
  const bool dots = !kLast && rows && lane < kPairColumns / 2 && column < kPart;
#pragma unroll
  for (int f = 0; f < kFnWarp; ++f)
#pragma unroll
    for (int s = 0; s < kStreams; ++s)
      w[f][s] = dots ? __ldcs(reinterpret_cast<const float2*>(a.fn + (int64_t(warp * kFnWarp + f) * kStreams + s) * kHidden +
                                                              member * kPart + column))
                     : make_float2(0.f, 0.f);

  if (solves)
#pragma unroll 1
    for (int k = solver; 8 * k < rows; k += solvers) {
      if (k != solver) aborted = aborted || !load_logits(a, q, taken, group, rows, 8 * k, logits);
      ds41_hc::solve(8 * k, rows, a.hc_eps, a.iters, logits, [&](int t, int r, float pre, float post, const float4& comb) {
        reinterpret_cast<float*>(&local.mixes[t].pre)[r] = pre;
        reinterpret_cast<float*>(&local.mixes[t].post)[r] = post;
        local.mixes[t].comb[r] = comb;
      });
    }
  if (warp < units) aborted = aborted || !take_sums(q, here, generation, sa, sb, released);
  __syncthreads();

  Mixes m = {make_float4(1.f, 0.f, 0.f, 0.f), make_float4(1.f, 1.f, 1.f, 1.f), {}};
  const int unit_row = kUnitRows * warp + (lane >> 3);
  if (warp < units && a.base && here.live) m = local.mixes[unit_row];
  const float4 y[2] = {here.tail ? make_float4(sa.x, sa.y, sb.x, sb.y) : sa, sb};
  const auto updated = [&](int h, int o) {      // stream o of the thread's quad h
    const float4* const from = h ? r.high : r.low;
    float4 n = times(from[0], at(m.comb[0], o));
#pragma unroll
    for (int s = 1; s < kStreams; ++s) n = madd(n, from[s], at(m.comb[s], o));
    n = madd(n, y[h], at(m.post, o));
    return (h ? here.in1 : here.in0) ? n : make_float4(0.f, 0.f, 0.f, 0.f);
  };
  float4 gated[2][kStreams];
  if (kGated && rows) {
    if (warp < units) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int o = 0; o < kStreams; ++o) gated[h][o] = updated(h, o);
      leave_gates(a, here, pair, engram, gated);
    }
    __syncthreads();
    if (tid == 0) *local.last = last_of_group(a, group, pair);
    __syncthreads();
    if (*local.last)
#pragma unroll 1
      for (int own = 0; own < 2; ++own)         // up to four rows, by warps whose release waits for no stores to the peers
#pragma unroll 1
        for (int row = (warp + own * kWarps / 2) % kWarps; row < rows; row += kWarps) {
          const int token = group + kGroups * row;
          send_row(a, q, own ? To::kHere : To::kPeers, gate_line(a, member, token), generation, a.tokens + token, 3);
        }
    if (warp < units) {
      float gate[kStreams] = {};
      aborted = aborted || !load_gates(a, q, generation, here, gate);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int o = 0; o < kStreams; ++o) gated[h][o] = madd(gated[h][o], widened4(engram.value[h]), gate[o]);
    }
  }

  if (warp < units) {     // the new residual of the unit's rows, and their stage-3 lines
    const int row = unit_row, t = here.t;
    float4 c[2];
    float squares = 0.f, all = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const bool in = h ? here.in1 : here.in0;
      float4 streams;
#pragma unroll
      for (int o = 0; o < kStreams; ++o) {
        const float4 n = kGated ? gated[h][o] : updated(h, o);
        c[h] = o ? madd(c[h], n, at(m.pre, o)) : times(n, m.pre.x);
        streams = o ? added(streams, n) : n;
        all = add_squares(all, n);
        if (in) __stcs(reinterpret_cast<float4*>(a.residual + (int64_t(here.token) * kStreams + o) * kPart + (h ? here.c1 : here.c0)), n);
        if (here.live && !(h && here.tail))
          *reinterpret_cast<float4*>(local.states + (row * kStreams + o) * kPairColumns + 4 * t + 32 * h) = n;
      }
      if (a.tap && in)
        *reinterpret_cast<unsigned long long*>(a.tap + here.token * (kTaps * kPart) + (h ? here.c1 : here.c0)) =
            halves(times(streams, kTapScale));
      squares = add_squares(squares, c[h]);
    }
#pragma unroll
    for (int step = 1; step < kLineEights; step <<= 1) {
      squares = __fadd_rn(squares, __shfl_xor_sync(kAll, squares, step));
      all = __fadd_rn(all, __shfl_xor_sync(kAll, all, step));
    }
    const float scale = line_scale(squares, false);
    const unsigned long long x0 = halves(times(c[0], scale));
    const unsigned long long x1 = here.tail ? uint32_t(generation) | (unsigned long long)__float_as_uint(squares) << 32
                                            : halves(times(c[1], scale));
    if (here.live) {
      const long long line = row_line(q, generation, member, int(here.token), pair);
#pragma unroll
      for (int j = 1; j < kMembers; ++j)
        store16(q.box[q.rank - member + (member + j) % kMembers] + line * kLineBytes + t * 16, x0, x1);
      local.lines[row * kLineEights + t] = {x0, x1};
      if (!kLast && t == 0) a.parts[(here.token * kPairs + pair) * kLine + kFnRows] = all;
    }
  }
  __syncthreads();

  // This GPU's own stage-3 lines, which no single store makes visible at once, get their flag by a release behind the rest, from
  // warps without a unit: a release also waits for a thread's stores to the peers, and theirs arrived long ago.
#pragma unroll 1
  for (int u = warp - units; u >= 0 && u < units; u += kWarps - units) {
    const UnitPlace own = row_pairs(a.tokens, group, pair, u);
    unsigned char* const at = q.box[q.rank] + row_line(q, generation, member, int(own.token), pair) * kLineBytes + own.t * 16;
    const ulonglong2 v = own.live ? local.lines[(kUnitRows * u + (lane >> 3)) * kLineEights + own.t] : ulonglong2{0ull, 0ull};
    if (own.live && !own.tail) store16(at, v.x, v.y);
    if (own.live && own.tail) store8(at, v.x);
    __syncwarp();
    if (own.live && own.tail) ds41_meeting::store_release(reinterpret_cast<uint64_t*>(at + 8), v.y);
  }

  for (int first = 0; !kLast && first < rows; first += kTile) {     // the dots of the CTA's rows
    const int count = min(kTile, rows - first);
#pragma unroll
    for (int k = 0; k < kTile; ++k) {
      if (k >= count) break;
      float2 n[kStreams];
#pragma unroll
      for (int s = 0; s < kStreams; ++s)
        n[s] = lane < kPairColumns / 2
                   ? *reinterpret_cast<const float2*>(local.states + ((first + k) * kStreams + s) * kPairColumns + 2 * lane)
                   : make_float2(0.f, 0.f);
#pragma unroll
      for (int f = 0; f < kFnWarp; ++f) {
        float d = __fmaf_rn(n[0].y, w[f][0].y, __fmul_rn(n[0].x, w[f][0].x));
#pragma unroll
        for (int s = 1; s < kStreams; ++s) d = __fmaf_rn(n[s].y, w[f][s].y, __fmaf_rn(n[s].x, w[f][s].x, d));
        local.leaves[(k * kFnRows + warp * kFnWarp + f) * kPitch + lane] = d;
      }
    }
    __syncthreads();
    if (tid < count * kFnRows)
      __stcs(a.parts + ((group + kGroups * (first + tid / kFnRows)) * kPairs + pair) * kLine + tid % kFnRows,
             ds41_hc::leaf_tree(local.leaves + tid * kPitch));
    __syncthreads();
  }

  // Every CTA has read both generations once all have counted. After an abort there are no more calls.
  if (tid == ds41_hc_quarter::kThreads - 1) {
    const unsigned long long one = block ? 1ull : kTurn - (kBlocks - 1);
    if ((ds41_meeting::add_release(a.gate, one) + one) % kTurn == 0 && !aborted) {
      q.state[0] = generation;
      if (!kLast) q.state[2] = taken + 1;
    }
  }
  // The group's last CTA adds up its rows' dots, a warp a row, the last warps first: the first ones finish rows.
  const int adders = !kLast ? min(rows, kWarps) : 0;
  if (solver < adders) {
    if (solver == 0 && lane == 0) *local.last = last_of_group(a, group, pair);
    __barrier_sync_count(1u, 32u * adders);
    if (*local.last)
#pragma unroll 1
      for (int row = solver; row < rows; row += kWarps) {
        const int token = group + kGroups * row;
        send_row(a, q, To::kAll, logit_line(a, taken + 1, member, token), taken + 1, token, 7);      // value 24: the squares' sum
      }
  }

  // The finished rows. The factor is a warp's without a quad, where there is one: it needs all of the row's lines, the others
  // theirs, which they load meanwhile.
  const int finishing = min(finish.quads, kWarps), factors = min(finishing, kWarps - 1);
  if (finish.quads && warp <= factors) {
    const auto line = [&](const Eight& e) { return q.box[q.rank] + row_line(q, generation, e.member, finish.token, e.pair) * kLineBytes; };
    if (warp == factors) {
      float factor = 0.f;
      aborted = aborted || !row_factor(a, q, generation, finish.token, factor);
      if (lane == 0) *local.factor = factor;
    }
    bool mine = warp < finishing;
    ulonglong2 v = {};
    if (mine) {
      aborted = aborted || !await_flag(q, line(eight), true, generation, q.rank - member + eight.member, kLow);
      v = load16(line(eight) + (lane & 7) * 16);
    }
    __barrier_sync_count(2u, 32u * (factors + 1));
#pragma unroll 1
    for (int nth = warp; mine;) {
      const float squares = __uint_as_float(__shfl_sync(kAll, uint32_t(v.y >> 32), lane | 7)), back = line_scale(squares, true);
      const float factor = __fmul_rn(*local.factor, back);
      const auto finished = [&](unsigned long long half4, const float4& by) {
        const float4 x = times(widened4(half4), factor);
        return halves(make_float4(__fmul_rn(x.x, by.x), __fmul_rn(x.y, by.y), __fmul_rn(x.z, by.z), __fmul_rn(x.w, by.w)));
      };
      __half* const to = a.out + int64_t(finish.token) * kHidden + eight.column;
      if (eight.in0) *reinterpret_cast<unsigned long long*>(to) = finished(v.x, norm[0]);
      if (eight.in1) *reinterpret_cast<unsigned long long*>(to + 32) = finished(v.y, norm[1]);
      if (kLast && a.probe) {
        float sum = 0.f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float4 x = (h ? eight.in1 : eight.in0) ? widened4(h ? v.y : v.x) : make_float4(0.f, 0.f, 0.f, 0.f);
          sum = __fmaf_rn(x.w, probe[h].w, __fmaf_rn(x.z, probe[h].z, __fmaf_rn(x.y, probe[h].y, __fmaf_rn(x.x, probe[h].x, sum))));
        }
        sum = ds41_hc::warp_sum(__fmul_rn(sum, back));
        if (lane == 0) a.probed[finish.token * kQuads + finish.share + nth * finish.shares] = sum;
      }
      if ((lane & 7) == 7) released |= release_line(line(eight));
      nth += kWarps;
      mine = nth < finish.quads;
      if (!mine) break;
      eight = eight_of(finish.share + nth * finish.shares);      // all the row's lines have come
      load_columns(a.norm, eight, norm);
      if (kLast && a.probe) load_columns(a.probe, eight, probe);
      v = load16(line(eight) + (lane & 7) * 16);
    }
  }
  if (q.units < 0) *reinterpret_cast<volatile uint32_t*>(q.box[q.rank]) = released;      // never: it keeps the loads
}

// ---- the taps, whole

// A warp's four lines of a member's part of the taps: thread t of a line's eight has columns 4 t .. + 3 and 32 + 4 t .. + 3 of the
// line's 60, thread 7 columns 28 .. 31 and the flag. Lines of taps 0 and 1 lie in the member's stage-1 slot, those of tap 2 in its
// stage-3 slot.
struct TapPlace {
  bool live, tail, in0, in1;
  long long line;
  int64_t row;          // tap row token * kTaps + k
  int column;           // of the thread's first quad in the member's part
};

__device__ __forceinline__ TapPlace tap_place(const Joined& a, const Hier128Params& q, uint64_t generation, int member, int unit) {
  const int lane = threadIdx.x & 31, t = lane & 7, lines = a.tokens * kPairs, index = 4 * unit + (lane >> 3);
  const int k = index / lines, token = index % lines / kPairs, pair = index % kPairs, column = pair * kPairColumns + 4 * t;
  const bool live = k < kTaps;
  return {live, t == 7, live && column < kPart, live && t < 7 && column + 32 < kPart,
          k < 2 ? parity_line(q, generation) + member * q.slot + index : row_line(q, generation, member, token, pair),
          int64_t(token) * kTaps + k, column};
}

// Every GPU's columns of the taps to the others of its half. Each warp sends its lines before it waits for any, and no CTA waits
// for another of its GPU: beside a launch that ends by itself this one ends too. Its call is one of the row all-reduce's sequence,
// whose reuse of a slot two calls later takes a line of the call in between from every GPU the slot's writers write to: so the
// partner, which gets no taps, gets an empty stage-2 line.
__global__ __launch_bounds__(ds41_hc_quarter::kThreads) void joined(Joined a, Hier128Params q) {
  const uint64_t generation = next_generation(q.state);
  const int lane = threadIdx.x & 31, t = lane & 7, warp = threadIdx.x >> 5, member = q.rank % kMembers, partner = (q.rank + kMembers) % q.world;
  const int units = (a.tokens * kTaps * kPairs + 3) / 4, first = blockIdx.x * kWarps + warp, stride = gridDim.x * kWarps;
  const long long hello = parity_line(q, generation) + kMembers * q.slot;
  const bool greets = first == 0;
  bool aborted = false;
  uint32_t released = 0u;
  if (greets && lane < kLineEights) store16(q.box[partner] + hello * kLineBytes + t * 16, 0ull, t == 7 ? generation : 0ull);
#pragma unroll 1
  for (int u = first; u < units; u += stride) {
    const TapPlace p = tap_place(a, q, generation, member, u);
    const __half* const from = a.part + p.row * kPart + p.column;
    __half* const to = a.out + p.row * kHidden + member * kPart + p.column;
    const unsigned long long x = p.in0 ? __ldcs(reinterpret_cast<const unsigned long long*>(from)) : 0ull;
    const unsigned long long y = p.in1 ? __ldcs(reinterpret_cast<const unsigned long long*>(from + 32)) : 0ull;
    if (p.live)
#pragma unroll
      for (int j = 1; j < kMembers; ++j)
        store16(q.box[q.rank - member + (member + j) % kMembers] + p.line * kLineBytes + t * 16, x, p.tail ? generation : y);
    if (p.in0) *reinterpret_cast<unsigned long long*>(to) = x;
    if (p.in1) *reinterpret_cast<unsigned long long*>(to + 32) = y;
  }
#pragma unroll 1
  for (int u = first; u < units && !aborted; u += stride)
#pragma unroll 1
    for (int j = 1; j < kMembers; ++j) {
      const int source = (member + j) % kMembers;
      const TapPlace p = tap_place(a, q, generation, source, u);
      const unsigned char* const line = q.box[q.rank] + p.line * kLineBytes;
      if (!await_flag(q, line, p.live, generation, q.rank - member + source)) {
        aborted = true;
        break;
      }
      const ulonglong2 v = p.live ? load16(line + t * 16) : ulonglong2{0ull, 0ull};
      __half* const to = a.out + p.row * kHidden + source * kPart + p.column;
      if (p.in0) *reinterpret_cast<unsigned long long*>(to) = v.x;
      if (p.in1) *reinterpret_cast<unsigned long long*>(to + 32) = v.y;
      if (p.live && p.tail) released |= release_line(line);
    }
  if (greets) aborted = !await_flag(q, q.box[q.rank] + hello * kLineBytes, true, generation, partner) || aborted;
  // Every CTA has read the generation once all have counted. After an abort there are no more calls.
  aborted = __syncthreads_or(aborted) != 0;
  if (threadIdx.x == 0) {
    const unsigned long long one = blockIdx.x ? 1ull : kTurn - (gridDim.x - 1);
    if ((ds41_meeting::add_release(a.gate, one) + one) % kTurn == 0 && !aborted) q.state[0] = generation;
  }
  if (q.units < 0) *reinterpret_cast<volatile uint32_t*>(q.box[q.rank]) = released;      // never: it keeps the loads
}

template <Form kForm>
cudaError_t start(const Args& a, const Hier128Params& sum, size_t shared, cudaStream_t stream) {
  static const cudaError_t attribute = cudaFuncSetAttribute(transition<kForm>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                            static_cast<int>(shared_bytes(kMaxTokens)));
  if (attribute != cudaSuccess) return attribute;
  const dim3 grid(kBlocks), block(ds41_hc_quarter::kThreads);
  transition<kForm><<<grid, block, shared, stream>>>(a, sum);
  return cudaGetLastError();
}

}  // namespace

int64_t shared_bytes(int tokens) { return Shared::bytes((tokens + kGroups - 1) / kGroups); }

cudaError_t launch(const Args& a, const Hier128Params& sum, cudaStream_t stream) {
  const size_t shared = static_cast<size_t>(shared_bytes(a.tokens));
  if (!a.fn) return start<Form::kLast>(a, sum, shared, stream);
  return a.engram ? start<Form::kEngram>(a, sum, shared, stream) : start<Form::kAny>(a, sum, shared, stream);
}

cudaError_t launch(const Joined& a, const Hier128Params& box, cudaStream_t stream) {
  const int units = (a.tokens * kTaps * kPairs + 3) / 4;
  const dim3 grid(static_cast<unsigned>(min((units + kWarps - 1) / kWarps, kJoinBlocks))), block(ds41_hc_quarter::kThreads);
  joined<<<grid, block, 0, stream>>>(a, box);
  return cudaGetLastError();
}

}  // namespace ds41_hc_quarter
