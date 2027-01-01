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
// So each GPU reads a quarter of the fn rows and of the residual, and no CTA meets all the others.
//
// The CTAs. kPairs x kGroups of them have a line pair (60 columns) of every kGroups-th row, as in ds41_query's shares. The launch is
// as long as its longest chain of waits, so a CTA's warps do side by side what does not wait for each other (Roles):
//   own warps    the partials, the first two hops and the update of the CTA's rows. A warp takes two rows, 16 lanes each, so that a
//                lane has one quad of columns; of more than kWideRows rows four, and a lane two quads.
//   helpers      some of the partials for the peers, in CTAs with up to eight rows
//   solvers      the mixes, from the launch's first load on: they wait for none of the others. With seven or eight rows the one solver
//                is a helper first
//   all          the 24 dots of the CTA's rows, when the own warps have left the new residual in shared memory; not the own ones of a
//                CTA with few rows, which send the collapse meanwhile
// A row's 22 partial dots meet in one warp of one CTA, which adds them up and sends the line of logits. All kBlocks CTAs finish
// rows: a CTA a part of one row, whose lines it takes as they arrive.
// An SM's loads come back in the order of their issue, and a CTA's weights are 23 KB: a CTA asks for them when its second-hop lines
// are sent, its solvers ahead of solving.
//
// Numbers. y is not rounded before it is added to the residual (ds41_hc.cu adds FP16(y)). c crosses the links in FP16, each line's
// 60 values scaled by the power of two that brings their root sum of squares below 2^15, which both sides take from the
// squares in the line: they neither overflow nor lose bits. Every sum is a fixed tree: a token's values do not depend on the
// tokens beside it, and the GPUs of both halves get the same bits.
//
// Lines. Those of the sum are hier128_kernel's (its generations, whole-line stores, bounded waits and reuse), with other warps
// on them. A stage-3 line has the low half of the generation and its FP32 squares in the flag's place, so a line of 2^32 calls
// ago would pass for a new one: it was written by the last call of the same parity with as many rows, some days earlier at
// most. Lines of logits (hier128_lines) have a generation of their own, state[2]: launch m + 1 reads those of launch m, whatever
// sums were made in between. Reuse: a GPU writes those of parity m again in its launch m + 2, after its launch m + 1 had every
// stage-3 line of a peer, which the peer's CTAs sent after they had solved the mixes from the lines of launch m.
// Within the GPU a partial dot is a word of Args::parts, its FP32 value beside the launch's number: who sees the number has the
// value, without an order of any two stores. The number counts the launches of Args::gate, not a communicator's, whose successor
// starts again at one and would take its words for new ones. Its low half is enough by the same count of days.
//
// Progress: all CTAs are resident together (the binding checks it). A CTA waits for lines of logits, sent by launches that are over
// or wait for no later one; then for its units' peers, whose units wait for no CTA of their own GPU; then for its GPU's words and
// for stage-3 lines, all of which every CTA leaves before it waits for any. An abort ends the waits; the outputs are then undefined.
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
constexpr int kTile = 4, kFnMost = 4, kDots = kTile * kFnMost;            // rows a pass of the dots; a warp's fn rows at most; its dots
constexpr int kFewRows = 4;            // of every CTA (kFew): helpers send all first lines and the own warps make no dots
constexpr int kWideRows = 12;          // of a CTA: its own warps, two rows each, leave two warps to the solvers
static_assert(kMembers == kMaxWorld / 2 && kPairColumns % 4 == 0 && kPart % 4 == 0 && kRowPairs <= 96 && kRowPairs % 4 == 0);
static_assert(kFnRows == kFnMost * (kWarps - kFewRows / 2) && kDots <= 32 && kBlocks >= kMaxTokens);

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

// What a lane needs of row r of a token's logits: the members' partials, scale and base.
struct LogitWords {
  unsigned long long words[kMembers][3];
  ulonglong2 rows4[kMembers];
  float4 base;
  float base_p, base_q, scale[3];
};

// Of rows first .. first + 7 of the CTA's `rows`, four lanes each (ds41_hc::solve). `launch`, the generation of their lines, may be a
// load under way: the lines' flags of both parities and the base go out beside it. False once the communicator aborts.
__device__ __forceinline__ bool load_logits(const Args& a, const Hier128Params& q, uint64_t launch, int group, int rows, int first,
                                            LogitWords& x) {
  const int lane = threadIdx.x & 31, r = lane & 3, token = group + kGroups * min(first + (lane >> 2), rows - 1);
  const unsigned char* const flag[2] = {part_of(q.box[q.rank], logit_line(a, 0, r, token), 7) + 8,
                                        part_of(q.box[q.rank], logit_line(a, 1, r, token), 7) + 8};
  const unsigned long long even = load8(flag[0]), odd = load8(flag[1]);
  x.base = *reinterpret_cast<const float4*>(a.base + 8 + 4 * r);
  x.base_p = a.base[r];
  x.base_q = a.base[4 + r];
#pragma unroll
  for (int i = 0; i < 3; ++i) x.scale[i] = a.scale[i];
  const bool second = launch & 1u;
  if (!await_flag(q, second ? flag[1] : flag[0], second ? odd : even, true, launch, q.rank - member_of(q) + r)) return false;
  const unsigned char* const lines = part_of(q.box[q.rank], logit_line(a, launch, 0, token), 0);
#pragma unroll
  for (int j = 0; j < kMembers; ++j) {
    const unsigned char* const line = lines + j * (a.logit_rows * int64_t(kLineBytes));
    x.words[j][0] = load8(line + (r >> 1) * 8);
    x.words[j][1] = load8(line + 16 + (r >> 1) * 8);
    x.rows4[j] = load16(line + 32 + r * 16);
    x.words[j][2] = load8(line + 96);
  }
  return true;
}

// The logits: the partials are added in the members' order.
__device__ __forceinline__ Logits logits_of(const Args& a, const LogitWords& x) {
  const int r = threadIdx.x & 3;
  const auto half_of = [&](unsigned long long v) { return __uint_as_float(uint32_t(v >> (r & 1) * 32)); };
  float p = half_of(x.words[0][0]), s = half_of(x.words[0][1]), squares = __uint_as_float(uint32_t(x.words[0][2]));
  float4 m = quad_of(x.rows4[0]);
#pragma unroll
  for (int j = 1; j < kMembers; ++j) {
    p = __fadd_rn(p, half_of(x.words[j][0]));
    s = __fadd_rn(s, half_of(x.words[j][1]));
    squares = __fadd_rn(squares, __uint_as_float(uint32_t(x.words[j][2])));
    m = added(m, quad_of(x.rows4[j]));
  }
  const float inv = rsqrtf(__fadd_rn(squares / (kStreams * kHidden), a.norm_eps));
  const auto value = [&](float sum, float scale, float base) { return __fmaf_rn(__fmul_rn(sum, inv), scale, base); };
  return {value(p, x.scale[0], x.base_p), value(s, x.scale[1], x.base_q),
          make_float4(value(m.x, x.scale[2], x.base.x), value(m.y, x.scale[2], x.base.y), value(m.z, x.scale[2], x.base.z),
                      value(m.w, x.scale[2], x.base.w))};
}

// The word of row `token`'s partial dot `value` over line pair `pair`; 24: the residual's squares.
__device__ __forceinline__ unsigned char* word_at(const Args& a, int token, int pair, int value) {
  return reinterpret_cast<unsigned char*>(a.parts + (token * kPairs + pair) * kWords + value);
}

__device__ __forceinline__ void leave_word(const Args& a, int token, int pair, int value, float v, uint32_t number) {
  store8(word_at(a, token, pair, value), __float_as_uint(v) | (unsigned long long)number << 32);
}

// Row `token`'s partials from the group's CTAs, each when its word has launch `number`, added up by one warp in a fixed tree, as this
// GPU's line of logits in every member's mailbox. False once the communicator aborts.
__device__ __forceinline__ bool send_logits(const Args& a, const Hier128Params& q, uint64_t generation, uint32_t number, int token) {
  constexpr int kDeep = (kPairs + 3) / 4;
  const int lane = threadIdx.x & 31, quarter = lane >> 3, eighth = lane & 7;       // values 4 eighth .. + 3; 24 is the squares' sum
  const unsigned char* const row = word_at(a, token, 0, 0);
  const int member = member_of(q), to = logit_line(a, generation, member, token);
  ulonglong2 v[kDeep][2];
  unsigned long long since = 0ull;
  for (uint32_t spins = 1;; ++spins) {
#pragma unroll
    for (int j = 0; j < kDeep; ++j)
#pragma unroll
      for (int i = 0; i < 2; ++i)
        v[j][i] = load16(row + (min(quarter + 4 * j, kPairs - 1) * kWords + 4 * min(eighth, 6) + 2 * i) * int(sizeof(uint64_t)));
    bool missing = false;
#pragma unroll
    for (int j = 0; j < kDeep; ++j)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        missing |= (uint32_t(v[j][i].x >> 32) != number) & (eighth < 6 || i == 0);
        missing |= (uint32_t(v[j][i].y >> 32) != number) & (eighth < 6);
      }
    if (!__any_sync(kAll, missing)) break;
    if ((spins & 1023u) == 0u && __any_sync(kAll, missing && !keep_spinning(q.abort, since, q.rank, q.rank, uint32_t(generation)))) return false;
  }
  const auto value = [&](unsigned long long word, bool in) { return in ? __uint_as_float(uint32_t(word)) : 0.f; };
  float4 sum;
#pragma unroll
  for (int j = 0; j < kDeep; ++j) {
    const bool in = quarter + 4 * j < kPairs, all = in && eighth < 6;
    const float4 part = make_float4(value(v[j][0].x, in && eighth < 7), value(v[j][0].y, all), value(v[j][1].x, all), value(v[j][1].y, all));
    sum = j ? added(sum, part) : part;
  }
#pragma unroll
  for (int step = 16; step > 4; step >>= 1)
    sum = added(sum, make_float4(__shfl_xor_sync(kAll, sum.x, step), __shfl_xor_sync(kAll, sum.y, step),
                                 __shfl_xor_sync(kAll, sum.z, step), __shfl_xor_sync(kAll, sum.w, step)));
  const unsigned long long x = eighth < 6 ? bits(sum.x, sum.y) : eighth == 6 ? __float_as_uint(sum.x) : 0ull;
  const unsigned long long y = eighth < 6 ? bits(sum.z, sum.w) : eighth == 6 ? 0ull : generation;
  if (lane < kLineEights)
#pragma unroll
    for (int j = 0; j < kMembers; ++j) store16(part_of(q.box[q.rank - member + j], to, lane), x, y);
  return true;
}

// ---- the sum's first two hops

// What a CTA's warps do, by the number of its rows.
template <bool kFew>
struct Roles {
  int own, helped;       // own warps; the peers, of three, whose first lines helpers send: a helper for four rows and one peer
  int busy, solvers;     // own warps and helpers, the first ones; solvers, the last ones, eight rows each in turn
  bool wide;

  __device__ __forceinline__ Roles(int rows, bool mixes) {
    wide = kFew || rows <= kWideRows;
    own = wide ? (rows + 1) >> 1 : (rows + 3) >> 2;
    helped = kFew ? kMembers - 1 : rows <= 2 * kFewRows ? kMembers - 2 : 0;
    busy = own + helped * ((rows + 3) >> 2);
    solvers = !mixes ? 0 : kFew ? rows > 0 : min((rows + 7) >> 3, max(1, kWarps - busy));
  }
};

// A thread's place in its warp's lines, those of 4 rows' pairs or, wide, of 2 rows': then a lane has one quad, of the first line or of
// the second (`high`). A lane without a row has the addresses of the CTA's first row.
struct Place {
  int t;                 // of the line's 8 threads
  bool tail, live, in0, in1, wide, high;
  int l0, l3;            // the thread's stage-1/2 line, the pair's first or, `high`, its second; the pair's stage-3 line
  int row, token;        // of the CTA's rows, of all
  int c0, c1;            // of its quads in a half-member's part
};

__device__ __forceinline__ Place place_of(int rows, int group, int pair, int unit, bool wide) {
  const int g = threadIdx.x >> 3 & 3, t = threadIdx.x & 7, at = wide ? 2 * unit + (g >> 1) : 4 * unit + g;
  const bool tail = t == 7, live = at < rows, high = wide && (g & 1);
  const int row = live ? at : 0, token = group + kGroups * row, first = pair * kPairColumns + 4 * t;
  const int c0 = first + (high && !tail ? 32 : 0), c1 = first + 32, l3 = token * kPairs + pair;
  return {t, tail, live, live && c0 < kPart, !wide && live && !tail && c1 < kPart, wide, high, 2 * l3 + high, l3, row, token, c0, c1};
}

// This GPU's partials for `count` (at most kMost) members from the `from`th behind it on, loaded all at once with what else the lines
// need, and sent as stage-1 lines; its own (the 0th) is kept in a, b.
template <int Terms, int kMost>
__device__ __forceinline__ void first_lines(const Hier128Params& q, const Place& here, int member, int from, int count,
                                            uint64_t& generation, float4& a, float4& b) {
  const uint32_t weight = Terms ? __float_as_uint(q.weights[here.token * Terms + min(here.t, Terms - 1)]) : 0u;
  Partial<Terms> parts[kMost] = {};
#pragma unroll
  for (int i = 0; i < kMost; ++i) {
    if (i >= count) continue;
    const int part = (member + from + i & kMembers - 1) * kPart;
    parts[i].low = load_quad<Terms>(q, here.token, part + here.c0, here.in0);
    if (!here.wide) parts[i].high = load_quad<Terms>(q, here.token, part + here.c1, here.in1);
  }
  const unsigned long long before = load8(reinterpret_cast<const unsigned char*>(q.state));
  // 0, which the assembler does not know: what hangs on it starts behind the partials. Otherwise it computes as soon as it can, waits
  // for the weights and the generation first and issues the partials a trip to memory later.
  uint32_t none = 0u;
  if (q.units < 0)
#pragma unroll
    for (int i = 0; i < kMost; ++i) none |= parts[i].low.word[0].x | parts[i].low.addend.x;
  generation = (before | none) + 1u;
  unsigned used = 0u;
  if (Terms) used = __ballot_sync(kAll, here.live && here.t < Terms && __uint_as_float(weight | none) != 0.f) >> (threadIdx.x & 24) & 255u;
  const int line = parity_line(q, generation) + member * int(q.slot) + here.l0;
#pragma unroll
  for (int i = 0; i < kMost; ++i) {
    if (i >= count) continue;
    float4 x = quad_value<Terms>(q, parts[i].low, used, here.in0), y = {};
    if (!here.wide) {
      y = quad_value<Terms>(q, parts[i].high, used, here.in1);
      if (here.tail) y.x = x.z, y.y = x.w;
    } else if (here.high && here.tail) {
      x.x = x.z, x.y = x.w;
    }
    if (from + i == 0) {
      a = x, b = y;
    } else if (here.live) {
      unsigned char* const to = part_of(q.box[q.rank - member + (member + from + i & kMembers - 1)], line, here.t);
      store16(to, bits(x.x, x.y), here.tail ? generation : bits(x.z, x.w));
      if (!here.wide) store16(to + kLineBytes, bits(y.x, y.y), here.tail ? generation : bits(y.z, y.w));
    }
  }
}

// This rank's columns of the warp's rows, summed over its half from its own partial (a, b) and the peers' lines, and sent to the
// partner: sum_unit's first hop. False once the communicator aborts.
__device__ __forceinline__ bool half_sums(const Hier128Params& q, const Place& here, int member, uint64_t generation, float4& a, float4& b) {
  const int parity = parity_line(q, generation);
  const int64_t step = int64_t(int(q.slot)) * kLineBytes;
  // A pair's eight threads watch the lines of all members, a line two threads or, wide, every line of its own eight.
  const unsigned char* const mine = part_of(q.box[q.rank], parity + here.l0, 0);
  const int peer = here.wide ? here.t & 3 : here.t >> 1;
  const unsigned char* const flag = mine + peer * step + (here.wide ? 0 : (here.t & 1) * kLineBytes) + kLineBytes - 8;
  if (!await_flag(q, flag, load8(flag), here.live && peer != member, generation, q.rank - member + peer)) return false;
  ulonglong2 v[kMembers][2];        // this rank's own slot, which nobody writes, too: a load under a condition would wait for it
#pragma unroll
  for (int j = 0; j < kMembers; ++j) {
    v[j][0] = load16(mine + j * step + here.t * 16);
    if (!here.wide) v[j][1] = load16(mine + j * step + kLineBytes + here.t * 16);
  }
  const float4 own[2] = {a, b};
#pragma unroll
  for (int j = 0; j < kMembers; ++j) {  // member order
    const float4 x = j == member ? own[0] : quad_of(v[j][0]);
    a = j ? plus(a, x) : x;
    if (here.wide) continue;
    const float4 y = j == member ? own[1] : quad_of(v[j][1]);
    b = j ? plus(b, y) : y;
  }
  if (here.live) {
    unsigned char* const to = part_of(q.box[q.rank ^ kMembers], parity + kMembers * int(q.slot) + here.l0, here.t);
    store16(to, bits(a.x, a.y), here.tail ? generation : bits(a.z, a.w));
    if (!here.wide) store16(to + kLineBytes, bits(b.x, b.y), here.tail ? generation : bits(b.z, b.w));
  }
  return true;
}

// The second hop: the other half's sums, added. An addition's bits do not depend on the order of its two operands.
__device__ __forceinline__ bool whole_sums(const Hier128Params& q, const Place& here, uint64_t generation, float4& a, float4& b) {
  const unsigned char* const mine = part_of(q.box[q.rank], parity_line(q, generation) + kMembers * int(q.slot) + here.l0, 0);
  const unsigned char* const flag = mine + (here.wide ? 0 : (here.t & 1) * kLineBytes) + kLineBytes - 8;
  if (!await_flag(q, flag, load8(flag), here.live, generation, q.rank ^ kMembers)) return false;
  const ulonglong2 v = load16(mine + here.t * 16);
  if (!here.wide) b = plus(b, quad_of(load16(mine + kLineBytes + here.t * 16)));
  a = plus(a, quad_of(v));
  return true;
}

// Marks the consumed lines of both hops for early eviction: the caller must use the result.
__device__ __forceinline__ uint32_t release_sums(const Hier128Params& q, const Place& here, int member, uint64_t generation) {
  if (!here.live || !here.tail) return 0u;
  const unsigned char* const mine = part_of(q.box[q.rank], parity_line(q, generation) + here.l0, 0);
  const int64_t step = int64_t(int(q.slot)) * kLineBytes;
  uint32_t v = 0u;
#pragma unroll
  for (int l = 0; l < 2; ++l) {
    if (l && here.wide) continue;
#pragma unroll
    for (int j = 0; j <= kMembers; ++j)        // kMembers: the second hop's slot
      if (j != member) v |= release_line(mine + j * step + l * kLineBytes);
  }
  return v;
}

// A thread's columns of the residual: its quad, and the second one of a warp that is not wide.
struct Residual {
  float4 quad[2][kStreams];
};

__device__ __forceinline__ void load_residual(const Args& a, const Place& here, Residual& r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (h && here.wide) continue;
    const float* const row = a.residual + here.token * (kStreams * kPart) + min(h ? here.c1 : here.c0, kPart - 4);
#pragma unroll
    for (int s = 0; s < kStreams; ++s)
      r.quad[h][s] = a.base ? __ldcs(reinterpret_cast<const float4*>(row + s * kPart)) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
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

// ----

// The launch's shared memory, for `most` rows in a CTA.
struct Shared {
  float* states;        // [most][4][60] the new residual
  ulonglong2* lines;    // [most][8] the stage-3 lines
  Mixes* mixes;         // [most]
  float* factor;        // the finished row's

  static __host__ __device__ __forceinline__ int64_t bytes(int most) {
    return most * (kStreams * kPairColumns * sizeof(float) + kLineEights * sizeof(ulonglong2) + sizeof(Mixes)) + 16;
  }
  __device__ __forceinline__ Shared(float* at, int most) {
    states = at;
    lines = reinterpret_cast<ulonglong2*>(states + most * kStreams * kPairColumns);
    mixes = reinterpret_cast<Mixes*>(lines + most * kLineEights);
    factor = reinterpret_cast<float*>(mixes + most);
  }
};

__device__ __forceinline__ int rows_of(int tokens, int group) { return (tokens - group + kGroups - 1) / kGroups; }

// kFew: no CTA has more than kFewRows rows.
template <bool kFew>
__global__ __launch_bounds__(ds41_hc_quarter::kThreads, 1) void transition(Args a, Hier128Params q) {
  extern __shared__ __align__(16) float smem[];
  const Shared local(smem, rows_of(a.tokens, 0));
  __builtin_assume(q.dims == kHidden);      // as the binding has checked
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, block = blockIdx.x;
  const int group = block / kPairs, pair = block % kPairs, rows = group < kGroups ? rows_of(a.tokens, group) : 0;
  const int member = member_of(q);
  const Roles<kFew> roles(rows, a.base != nullptr);
  const int solver = kWarps - 1 - warp;
  const bool owns = warp < roles.own, solves = solver < roles.solvers;
  const uint64_t taken = *const_cast<const volatile uint64_t*>(q.state + 2);
  uint64_t generation = 0;
  bool aborted = false;
  uint32_t released = 0u;

  LogitWords words;
  Place here = {};
  float4 sa = {}, sb = {};
  Residual r;
  if (warp < roles.busy) {
    const int helper = warp - roles.own, unit = owns ? warp : kFew ? 0 : helper >> 1;
    const int from = owns ? 0 : kFew ? 1 + helper : 2 + (helper & 1), count = owns ? kMembers - roles.helped : 1;
    here = place_of(rows, group, pair, unit, owns && roles.wide);
    if (q.weights) first_lines<kTerms, kFew ? 1 : kMembers>(q, here, member, from, count, generation, sa, sb);
    else first_lines<0, kFew ? 1 : kMembers>(q, here, member, from, count, generation, sa, sb);
  } else if (!solves) {
    generation = next_generation(q.state);
  }
  if (solves) {
    aborted = !load_logits(a, q, taken, group, rows, 8 * solver, words);
  } else {
    if (owns) {
      aborted = !half_sums(q, here, member, generation, sa, sb);
      load_residual(a, here, r);
    }
    __barrier_sync_count(1u, 32u * (kWarps - roles.solvers));
  }
  const uint64_t count = *const_cast<const volatile uint64_t*>(a.gate);      // used behind the barrier: before it, it would be waited for here

  const Finish finish = finish_of(a);
  Eight eight = eight_of(finish.share + warp * finish.shares);
  float4 norm[2] = {};
  if (warp < finish.quads) load_norm(a, eight, norm);
  // The warp's fn rows, kFnMost or, where the own warps make dots too, one less.
  constexpr int kFnWarp = kFnRows / kWarps;
  static_assert(kFnWarp < kFnMost);
  const int fn_rows = !rows ? 0 : !kFew ? kFnWarp : warp >= kFewRows / 2 ? kFnMost : 0;
  const int fn_first = kFew ? (warp - kFewRows / 2) * kFnMost : warp * kFnWarp, column = pair * kPairColumns + 2 * lane;
  const bool dots = lane < kPairColumns / 2 && column < kPart && fn_rows;
  float2 w[kFnMost][kStreams];
#pragma unroll
  for (int f = 0; f < kFnMost; ++f)
#pragma unroll
    for (int s = 0; s < kStreams; ++s)
      w[f][s] = dots && f < (kFew ? kFnMost : kFnWarp)
                    ? __ldcs(reinterpret_cast<const float2*>(a.fn + ((fn_first + f) * kStreams + s) * kHidden + member * kPart + column))
                    : make_float2(0.f, 0.f);

  if (solves)
#pragma unroll 1
    for (int k = solver; 8 * k < rows; k += roles.solvers) {      // kFew: once
      if (k != solver) aborted = aborted || !load_logits(a, q, taken, group, rows, 8 * k, words);
      ds41_hc::solve(8 * k, rows, a.hc_eps, a.iters, logits_of(a, words), [&](int t, int r, float pre, float post, const float (&comb)[4]) {
        ds41_hc::store_mixes(local.mixes[t], r, pre, post, comb);
      });
      if (kFew) break;
    }
  if (solves) generation = next_generation(q.state);      // not before: it would wait for this load
  if (owns) aborted = aborted || !whole_sums(q, here, generation, sa, sb);
  // The mixes are there. Not for all warps: the others arrive at a barrier only when their weights have.
  if (owns || solves) __barrier_sync_count(3u, 32u * (roles.own + roles.solvers));

  // The new residual of the own warps' rows. A wide warp's lanes of a pair's first line have thread 7's columns 28 .. 31, whose
  // sums came in both lines; those of the second have none there.
  const bool wide = kFew || here.wide, second = here.high && here.tail;
  Mixes m = {make_float4(1.f, 0.f, 0.f, 0.f), make_float4(1.f, 1.f, 1.f, 1.f), {}};
  float4 n[2][kStreams] = {};
  if (owns) {
    if (a.base && here.live) m = local.mixes[here.row];
    float2 more = make_float2(sb.x, sb.y);
    if (wide) more = make_float2(__shfl_xor_sync(kAll, sa.x, kLineEights), __shfl_xor_sync(kAll, sa.y, kLineEights));
    const float4 y[2] = {here.tail ? make_float4(sa.x, sa.y, more.x, more.y) : sa, sb};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (h && wide) continue;
      const bool in = h ? here.in1 : here.in0 && !second;
#pragma unroll
      for (int o = 0; o < kStreams; ++o) {
        float4 x = times(r.quad[h][0], at(m.comb[0], o));
#pragma unroll
        for (int s = 1; s < kStreams; ++s) x = madd(x, r.quad[h][s], at(m.comb[s], o));
        x = madd(x, y[h], at(m.post, o));
        n[h][o] = in ? x : make_float4(0.f, 0.f, 0.f, 0.f);
        if (here.live && !second && !(h && here.tail))
          *reinterpret_cast<float4*>(local.states + (here.row * kStreams + o) * kPairColumns + 4 * here.t + (h || here.high ? 32 : 0)) = n[h][o];
      }
    }
  }
  __syncthreads();
  const uint32_t number = uint32_t(count / kTurn) + 1u;      // the launch's: the gate's turn is not over before this CTA counts

  if (owns) {     // its stage-3 lines, and only then what nobody waits for
    float4 c[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (h && wide) continue;
      c[h] = times(n[h][0], m.pre.x);
#pragma unroll
      for (int o = 1; o < kStreams; ++o) c[h] = madd(c[h], n[h][o], at(m.pre, o));
    }
    if (wide) {
      const float4 x = c[0];
      c[1] = make_float4(__shfl_xor_sync(kAll, x.x, kLineEights), __shfl_xor_sync(kAll, x.y, kLineEights),
                         __shfl_xor_sync(kAll, x.z, kLineEights), __shfl_xor_sync(kAll, x.w, kLineEights));
      if (here.tail) c[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const float squares = line_sum(add_squares(add_squares(0.f, c[0]), c[1])), scale = line_scale(squares, false);
    if (here.live && !here.high) {
      const unsigned long long x0 = halves(times(c[0], scale));
      const unsigned long long x1 = here.tail ? uint32_t(generation) | (unsigned long long)__float_as_uint(squares) << 32
                                              : halves(times(c[1], scale));
      const int line = row_line(q, generation, member, 0, 0) + here.l3;
#pragma unroll
      for (int j = 1; j < kMembers; ++j) store16(part_of(q.box[q.rank - member + (member + j & kMembers - 1)], line, here.t), x0, x1);
      local.lines[here.row * kLineEights + here.t] = {x0, x1};
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (h && wide) continue;
#pragma unroll
      for (int o = 0; o < kStreams; ++o)
        if (h ? here.in1 : here.in0 && !second)
          __stcs(reinterpret_cast<float4*>(a.residual + (here.token * kStreams + o) * kPart + (h ? here.c1 : here.c0)), n[h][o]);
    }
    float all = add_squares(0.f, n[0]);
    all = wide ? add_squares(__shfl_xor_sync(kAll, all, kLineEights), n[0]) : add_squares(all, n[1]);      // wide: of the second line
    all = line_sum(all);
    if (here.live && here.t == 0 && here.high == wide) leave_word(a, here.token, pair, kFnRows, all, number);
  }

  if (fn_rows)     // the dots of the CTA's rows
#pragma unroll 1
    for (int first = 0; first < rows; first += kTile) {      // kFew: once
      float d[kDots];       // of row first + i / kFnMost, fn row fn_first + i % kFnMost
#pragma unroll
      for (int k = 0; k < kTile; ++k) {
        float2 x[kStreams];
        const bool row = first + k < rows;
        if (row)
#pragma unroll
          for (int s = 0; s < kStreams; ++s)
            x[s] = lane < kPairColumns / 2
                       ? *reinterpret_cast<const float2*>(local.states + ((first + k) * kStreams + s) * kPairColumns + 2 * lane)
                       : make_float2(0.f, 0.f);
#pragma unroll
        for (int f = 0; f < kFnMost; ++f) {
          float& sum = d[k * kFnMost + f];
          sum = 0.f;
          if (!row) continue;
          sum = __fmaf_rn(x[0].y, w[f][0].y, __fmul_rn(x[0].x, w[f][0].x));
#pragma unroll
          for (int s = 1; s < kStreams; ++s) sum = __fmaf_rn(x[s].y, w[f][s].y, __fmaf_rn(x[s].x, w[f][s].x, sum));
        }
      }
      // ds41_hc::leaf_tree over the lanes of all kDots at once: of each two a lane adds up one and its partner the other, so that
      // lanes 2 i and 2 i + 1 end with the i-th.
#pragma unroll
      for (int half = kDots / 2, step = 16; half; half >>= 1, step >>= 1)
#pragma unroll
        for (int i = 0; i < half; ++i) {
          const bool up = lane & step;
          d[i] = __fadd_rn(up ? d[i + half] : d[i], __shfl_xor_sync(kAll, up ? d[i] : d[i + half], step));
        }
      const float sum = __fadd_rn(d[0], __shfl_xor_sync(kAll, d[0], 1));
      const int k = lane >> 1 >> 2, f = lane >> 1 & (kFnMost - 1);
      static_assert(kFnMost == 4 && kDots == 16);
      if (!(lane & 1) && first + k < rows && f < fn_rows) leave_word(a, group + kGroups * (first + k), pair, fn_first + f, sum, number);
      if (kFew) break;
    }
  __syncthreads();

  if (owns) released |= release_sums(q, here, member, generation);
  // This GPU's own stage-3 lines, which no single store makes visible at once, get their flag by a release behind the rest, from
  // other warps than the own: a release also waits for a thread's stores to the peers.
#pragma unroll 1
  for (int u = warp - roles.own; u >= 0 && 4 * u < rows; u += kWarps - roles.own) {      // kFew: once
    const Place own = place_of(rows, group, pair, u, false);
    unsigned char* const at = part_of(q.box[q.rank], row_line(q, generation, member, 0, 0) + own.l3, own.t);
    const ulonglong2 v = own.live ? local.lines[own.row * kLineEights + own.t] : ulonglong2{0ull, 0ull};
    if (own.live && !own.tail) store16(at, v.x, v.y);
    if (own.live && own.tail) store8(at, v.x);
    __syncwarp();
    if (own.live && own.tail) ds41_meeting::store_release(reinterpret_cast<uint64_t*>(at + 8), v.y);
    if (kFew) break;
  }
  // Every CTA has read both generations once all have counted, which the last one acquires. After an abort there are no more calls.
  if (warp == kWarps - 2 && lane == 0) {
    const unsigned long long one = block ? 1ull : kTurn - (kBlocks - 1);
    if ((ds41_meeting::add_acq_rel(a.gate, one) + one) % kTurn == 0 && !aborted) {
      q.state[0] = generation;
      q.state[2] = taken + 1;
    }
  }
  // A row's logits: the last CTAs add them up, which have no rows of few tokens.
  if (solver == 0 && kBlocks - 1 - block < a.tokens) aborted = aborted || !send_logits(a, q, taken + 1, number, kBlocks - 1 - block);

  // The finished rows. The factor is a warp's without a quad, where there is one: it needs all of the row's lines, the others
  // theirs, which they load meanwhile.
  constexpr int kFewQuads = (kQuads - 1) / (kBlocks / (kGroups * kFewRows)) + 1;      // a CTA's, of a launch of few rows
  static_assert(kFewQuads < kWarps);
  const int finishing = kFew ? finish.quads : min(finish.quads, kWarps), factors = kFew ? finishing : min(finishing, kWarps - 1);
  if (finish.quads && warp <= factors) {
    const auto line = [&](const Eight& e) { return part_of(q.box[q.rank], row_line(q, generation, e.member, finish.token, e.pair), 0); };
    if (warp == factors) {
      float factor = 0.f;
      aborted = aborted || !row_factor(a, q, generation, finish.token, factor);
      if (lane == 0) *local.factor = factor;
    }
    bool mine = warp < finishing;
    ulonglong2 v = {};
    const auto take = [&] {
      v = load16(line(eight) + (lane & 7) * 16);
      if ((lane & 7) == 7) released |= release_line(line(eight));
    };
    if (mine) {
      const unsigned char* const flag = line(eight) + kLineBytes - 8;
      aborted = aborted || !await_flag(q, flag, load8(flag), true, generation, q.rank - member + eight.member, kLow);
      take();
    }
    __barrier_sync_count(2u, 32u * (factors + 1));
#pragma unroll 1
    for (int nth = warp; mine;) {
      const float squares = __uint_as_float(__shfl_sync(kAll, uint32_t(v.y >> 32), lane | 7));
      const float factor = __fmul_rn(*local.factor, line_scale(squares, true));
      const auto finished = [&](unsigned long long half4, const float4& by) {
        const float4 x = times(widened4(half4), factor);
        return halves(make_float4(__fmul_rn(x.x, by.x), __fmul_rn(x.y, by.y), __fmul_rn(x.z, by.z), __fmul_rn(x.w, by.w)));
      };
      __half* const to = a.out + int64_t(finish.token) * kHidden + eight.column;
      if (eight.in0) *reinterpret_cast<unsigned long long*>(to) = finished(v.x, norm[0]);
      if (eight.in1) *reinterpret_cast<unsigned long long*>(to + 32) = finished(v.y, norm[1]);
      if (kFew) break;
      nth += kWarps;
      mine = nth < finish.quads;
      if (!mine) break;
      eight = eight_of(finish.share + nth * finish.shares);      // all the row's lines have come
      load_norm(a, eight, norm);
      take();
    }
  }
  if (q.units < 0) *reinterpret_cast<volatile uint32_t*>(q.box[q.rank]) = released;      // never: it keeps the loads
}

}  // namespace

int64_t shared_bytes(int tokens) { return Shared::bytes((tokens + kGroups - 1) / kGroups); }

cudaError_t launch(const Args& a, const Hier128Params& sum, cudaStream_t stream) {
  constexpr int kFewTokens = kGroups * kFewRows;
  static const cudaError_t few = cudaFuncSetAttribute(transition<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                      static_cast<int>(shared_bytes(kFewTokens)));
  static const cudaError_t many = cudaFuncSetAttribute(transition<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       static_cast<int>(shared_bytes(kMaxTokens)));
  if (few != cudaSuccess || many != cudaSuccess) return few != cudaSuccess ? few : many;
  const dim3 grid(kBlocks), block(ds41_hc_quarter::kThreads);
  const size_t shared = static_cast<size_t>(shared_bytes(a.tokens));
  if (a.tokens <= kFewTokens) transition<true><<<grid, block, shared, stream>>>(a, sum);
  else transition<false><<<grid, block, shared, stream>>>(a, sum);
  return cudaGetLastError();
}

}  // namespace ds41_hc_quarter
