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
// The CTAs. kPairs x kGroups of them have a line pair (60 columns) of every kGroups-th row, as in ds41_query's shares. This kernel
// is for up to kFewTokens rows, four a CTA; ds41_hc_quarter_many.cuh has more, where it is the faster one. The launch is as long as its
// longest chain of waits, so a CTA's warps do side by side what does not wait for each other:
//   own warps    the partials, the first two hops and the update of the CTA's rows, two rows each: 16 lanes a row, a quad of columns a
//                lane
//   helpers      the partials for the three peers, a warp each
//   solver       the last warp: the mixes, from the launch's first load on. It waits for none of the others
//   dots         all but the own warps: the 24 dots of the CTA's rows, when the own warps have left the new residual in shared memory.
//                These send the collapse meanwhile
// A row's 22 partial dots meet in one warp of one CTA, which adds them up and sends the line of logits. All kBlocks CTAs finish
// rows: a CTA a part of one row, whose lines it takes as they arrive.
// An SM's loads come back in the order of their issue, and a CTA's weights are 23 KB: a CTA asks for them when its second-hop lines
// are sent, its solver when it has the logits.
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
#include "ds41_hc_quarter_lines.cuh"
#include "ds41_hc_quarter_many.cuh"

namespace ds41_hc_quarter {
namespace {

constexpr int kFewRows = kFewTokens / kGroups, kOwnRows = 2;              // of a CTA, of an own warp
constexpr int kDotWarps = kWarps - kFewRows / kOwnRows, kFnWarp = kFnRows / kDotWarps, kDots = kFewRows * kFnWarp;      // a warp's
static_assert(kFnRows == kFnWarp * kDotWarps && kFnWarp == 4 && kDots == 16 && kPairs * kGroups + kFewTokens <= kBlocks);

// ---- the logits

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

// A thread's place in its warp's lines: those of all the CTA's rows' pairs or, wide, of an own warp's two rows', where a lane has one
// quad, of the first line or of the second (`high`). A lane without a row has the addresses of the CTA's first row.
struct Place {
  int t;                 // of the line's 8 threads
  bool tail, live, in0, in1, wide, high;
  int l0, l3;            // the thread's stage-1/2 line, the pair's first or, `high`, its second; the pair's stage-3 line
  int row, token;        // of the CTA's rows, of all
  int c0, c1;            // of its quads in a half-member's part
};

__device__ __forceinline__ Place place_of(int rows, int group, int pair, bool wide) {
  const int g = threadIdx.x >> 3 & 3, t = threadIdx.x & 7, at = wide ? kOwnRows * (threadIdx.x >> 5) + (g >> 1) : g;
  const bool tail = t == 7, live = at < rows, high = wide && (g & 1);
  const int row = live ? at : 0, token = group + kGroups * row, first = pair * kPairColumns + 4 * t;
  const int c0 = first + (high && !tail ? 32 : 0), c1 = first + 32, l3 = token * kPairs + pair;
  return {t, tail, live, live && c0 < kPart, !wide && live && !tail && c1 < kPart, wide, high, 2 * l3 + high, l3, row, token, c0, c1};
}

// This GPU's partials for the member `away` behind it, loaded all at once with what else the lines need, and sent as stage-1 lines; its
// own (away = 0) are kept in a, b.
template <int Terms>
__device__ __forceinline__ void first_lines(const Hier128Params& q, const Place& here, int member, int away, uint64_t& generation,
                                            float4& a, float4& b) {
  const uint32_t weight = Terms ? __float_as_uint(q.weights[here.token * Terms + min(here.t, Terms - 1)]) : 0u;
  const int to = member + away & kMembers - 1, part = to * kPart;
  Quad<Terms> low = load_quad<Terms>(q, here.token, part + here.c0, here.in0), high = {};
  if (!here.wide) high = load_quad<Terms>(q, here.token, part + here.c1, here.in1);
  const unsigned long long before = load8(reinterpret_cast<const unsigned char*>(q.state));
  // 0, which the assembler does not know: what hangs on it starts behind the partials. Otherwise it computes as soon as it can, waits
  // for the weights and the generation first and issues the partials a trip to memory later.
  uint32_t none = 0u;
  if (q.units < 0) none = low.word[0].x | low.addend.x;
  generation = (before | none) + 1u;
  unsigned used = 0u;
  if (Terms) used = __ballot_sync(kAll, here.live && here.t < Terms && __uint_as_float(weight | none) != 0.f) >> (threadIdx.x & 24) & 255u;
  a = quad_value<Terms>(q, low, used, here.in0);
  b = {};
  if (!here.wide) {
    b = quad_value<Terms>(q, high, used, here.in1);
    if (here.tail) b.x = a.z, b.y = a.w;
  } else if (here.high && here.tail) {
    a.x = a.z, a.y = a.w;
  }
  if (away && here.live) {
    unsigned char* const line = part_of(q.box[q.rank - member + to], parity_line(q, generation) + member * int(q.slot) + here.l0, here.t);
    store16(line, bits(a.x, a.y), here.tail ? generation : bits(a.z, a.w));
    if (!here.wide) store16(line + kLineBytes, bits(b.x, b.y), here.tail ? generation : bits(b.z, b.w));
  }
}

// This rank's columns of an own warp's rows, summed over its half from its own partial `a` and the peers' lines, and sent to the
// partner: sum_unit's first hop. False once the communicator aborts.
__device__ __forceinline__ bool half_sums(const Hier128Params& q, const Place& here, int member, uint64_t generation, float4& a) {
  const int parity = parity_line(q, generation), peer = here.t & 3;       // a line's eight threads watch those of all members
  const int64_t step = int64_t(int(q.slot)) * kLineBytes;
  const unsigned char* const mine = part_of(q.box[q.rank], parity + here.l0, 0);
  const unsigned char* const flag = mine + peer * step + kLineBytes - 8;
  if (!await_flag(q, flag, load8(flag), here.live && peer != member, generation, q.rank - member + peer)) return false;
  ulonglong2 v[kMembers];        // this rank's own slot, which nobody writes, too: a load under a condition would wait for it
#pragma unroll
  for (int j = 0; j < kMembers; ++j) v[j] = load16(mine + j * step + here.t * 16);
  const float4 own = a;
#pragma unroll
  for (int j = 0; j < kMembers; ++j) {  // member order
    const float4 x = j == member ? own : quad_of(v[j]);
    a = j ? plus(a, x) : x;
  }
  if (here.live)
    store16(part_of(q.box[q.rank ^ kMembers], parity + kMembers * int(q.slot) + here.l0, here.t), bits(a.x, a.y),
            here.tail ? generation : bits(a.z, a.w));
  return true;
}

// The second hop: the other half's sums, added. An addition's bits do not depend on the order of its two operands.
__device__ __forceinline__ bool whole_sums(const Hier128Params& q, const Place& here, uint64_t generation, float4& a) {
  const unsigned char* const mine = part_of(q.box[q.rank], parity_line(q, generation) + kMembers * int(q.slot) + here.l0, 0);
  const unsigned char* const flag = mine + kLineBytes - 8;
  if (!await_flag(q, flag, load8(flag), here.live, generation, q.rank ^ kMembers)) return false;
  a = plus(a, quad_of(load16(mine + here.t * 16)));
  return true;
}

// Marks the consumed lines of both hops for early eviction: the caller must use the result.
__device__ __forceinline__ uint32_t release_sums(const Hier128Params& q, const Place& here, int member, uint64_t generation) {
  if (!here.live || !here.tail) return 0u;
  const unsigned char* const mine = part_of(q.box[q.rank], parity_line(q, generation) + here.l0, 0);
  const int64_t step = int64_t(int(q.slot)) * kLineBytes;
  uint32_t v = 0u;
#pragma unroll
  for (int j = 0; j <= kMembers; ++j)        // kMembers: the second hop's slot
    if (j != member) v |= release_line(mine + j * step);
  return v;
}

// An own warp's columns of the residual, a quad a lane.
__device__ __forceinline__ void load_residual(const Args& a, const Place& here, float4 (&r)[kStreams]) {
  const float* const row = a.residual + here.token * (kStreams * kPart) + min(here.c0, kPart - 4);
#pragma unroll
  for (int s = 0; s < kStreams; ++s)
    r[s] = a.base ? __ldcs(reinterpret_cast<const float4*>(row + s * kPart)) : make_float4(0.f, 0.f, 0.f, 0.f);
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

// Up to kFewTokens rows.
__global__ __launch_bounds__(ds41_hc_quarter::kThreads, 1) void transition(Args a, Hier128Params q) {
  extern __shared__ __align__(16) float smem[];
  const Shared local(smem, rows_of(a.tokens, 0));
  __builtin_assume(q.dims == kHidden);      // as the binding has checked
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, block = blockIdx.x;
  const int group = block / kPairs, pair = block % kPairs, rows = group < kGroups ? rows_of(a.tokens, group) : 0;
  const int member = member_of(q);
  const int own = (rows + kOwnRows - 1) / kOwnRows, busy = rows ? own + kMembers - 1 : 0;      // own warps; those and the helpers
  const bool mixes = a.base && rows, owns = warp < own, solves = mixes && warp == kWarps - 1;
  const auto word = [](const uint64_t* at) -> uint64_t { return load8(reinterpret_cast<const unsigned char*>(at)); };
  const uint64_t taken = word(q.state + 2);
  uint64_t generation = 0;
  bool aborted = false;
  uint32_t released = 0u;

  Logits logits = {};
  Place here = {};
  float4 sum = {}, r[kStreams] = {};
  if (warp < busy) {
    float4 unused;
    here = place_of(rows, group, pair, owns);
    if (q.weights) first_lines<kTerms>(q, here, member, owns ? 0 : 1 + warp - own, generation, sum, unused);
    else first_lines<0>(q, here, member, owns ? 0 : 1 + warp - own, generation, sum, unused);
  }
  if (solves) {
    aborted = !load_logits(a, q, taken, group, rows, 0, logits);
  } else {
    if (owns) {
      aborted = !half_sums(q, here, member, generation, sum);
      load_residual(a, here, r);
    }
    __barrier_sync_count(1u, 32u * (kWarps - mixes));
  }
  const uint64_t count = word(a.gate), last = word(q.state);      // used behind the barrier: before it they would be waited for here

  const Finish finish = finish_of(a);
  const Eight eight = eight_of(finish.share + warp * finish.shares);
  float4 norm[2] = {};
  if (warp < finish.quads) load_norm(a, eight, norm);
  const int fn_first = (warp - (kWarps - kDotWarps)) * kFnWarp, column = pair * kPairColumns + 2 * lane;
  const bool dots = rows && fn_first >= 0, in = dots && lane < kPairColumns / 2 && column < kPart;
  float2 w[kFnWarp][kStreams];
#pragma unroll
  for (int f = 0; f < kFnWarp; ++f)
#pragma unroll
    for (int s = 0; s < kStreams; ++s)
      w[f][s] = in ? __ldcs(reinterpret_cast<const float2*>(a.fn + ((fn_first + f) * kStreams + s) * kHidden + member * kPart + column))
                   : make_float2(0.f, 0.f);

  // The solver waits for these loads at the end of its first round at the earliest, which is why it has added the logits up before them.
  if (solves)
    ds41_hc::solve(0, rows, a.hc_eps, a.iters, logits, [&](int t, int r, float pre, float post, const float (&comb)[4]) {
      ds41_hc::store_mixes(local.mixes[t], r, pre, post, comb);
    });
  if (owns) aborted = aborted || !whole_sums(q, here, generation, sum);
  // The mixes are there. Not for all warps: the others arrive at a barrier only when their weights have.
  if (owns || solves) __barrier_sync_count(3u, 32u * (own + mixes));

  // The new residual of the own warps' rows. The lanes of a pair's first line have thread 7's columns 28 .. 31, whose sums came in both
  // lines; those of the second have none there.
  const bool second = here.high && here.tail;
  Mixes m = {make_float4(1.f, 0.f, 0.f, 0.f), make_float4(1.f, 1.f, 1.f, 1.f), {}};
  float4 n[kStreams] = {};
  if (owns) {
    if (a.base && here.live) m = local.mixes[here.row];
    const float2 more = make_float2(__shfl_xor_sync(kAll, sum.x, kLineEights), __shfl_xor_sync(kAll, sum.y, kLineEights));
    const float4 y = here.tail ? make_float4(sum.x, sum.y, more.x, more.y) : sum;
#pragma unroll
    for (int o = 0; o < kStreams; ++o) {
      float4 x = times(r[0], at(m.comb[0], o));
#pragma unroll
      for (int s = 1; s < kStreams; ++s) x = madd(x, r[s], at(m.comb[s], o));
      x = madd(x, y, at(m.post, o));
      n[o] = here.in0 && !second ? x : make_float4(0.f, 0.f, 0.f, 0.f);
      if (here.live && !second)
        *reinterpret_cast<float4*>(local.states + (here.row * kStreams + o) * kPairColumns + 4 * here.t + (here.high ? 32 : 0)) = n[o];
    }
  }
  __syncthreads();
  const uint32_t number = uint32_t(count / kTurn) + 1u;      // the launch's: the gate's turn is not over before this CTA counts
  if (warp >= busy) generation = last + 1u;

  if (owns) {     // its stage-3 lines, and only then what nobody waits for
    float4 c = times(n[0], m.pre.x);
#pragma unroll
    for (int o = 1; o < kStreams; ++o) c = madd(c, n[o], at(m.pre, o));
    float4 d = make_float4(__shfl_xor_sync(kAll, c.x, kLineEights), __shfl_xor_sync(kAll, c.y, kLineEights),
                           __shfl_xor_sync(kAll, c.z, kLineEights), __shfl_xor_sync(kAll, c.w, kLineEights));
    if (here.tail) d = make_float4(0.f, 0.f, 0.f, 0.f);
    const float squares = line_sum(add_squares(add_squares(0.f, c), d)), scale = line_scale(squares, false);
    if (here.live && !here.high) {
      const unsigned long long x0 = halves(times(c, scale));
      const unsigned long long x1 = here.tail ? uint32_t(generation) | (unsigned long long)__float_as_uint(squares) << 32
                                              : halves(times(d, scale));
      const int line = row_line(q, generation, member, 0, 0) + here.l3;
#pragma unroll
      for (int j = 1; j < kMembers; ++j) store16(part_of(q.box[q.rank - member + (member + j & kMembers - 1)], line, here.t), x0, x1);
      local.lines[here.row * kLineEights + here.t] = {x0, x1};
    }
    if (here.in0 && !second)
#pragma unroll
      for (int o = 0; o < kStreams; ++o)
        __stcs(reinterpret_cast<float4*>(a.residual + (here.token * kStreams + o) * kPart + here.c0), n[o]);
    const float all = line_sum(add_squares(__shfl_xor_sync(kAll, add_squares(0.f, n), kLineEights), n));      // in the second line's lanes
    if (here.live && here.t == 0 && here.high) leave_word(a, here.token, pair, kFnRows, all, number);
  }

  if (dots) {     // of the CTA's rows
    float d[kDots];       // of row i / kFnWarp, fn row fn_first + i % kFnWarp
#pragma unroll
    for (int k = 0; k < kFewRows; ++k) {
      float2 x[kStreams];
      const bool row = k < rows;
      if (row)
#pragma unroll
        for (int s = 0; s < kStreams; ++s)
          x[s] = lane < kPairColumns / 2 ? *reinterpret_cast<const float2*>(local.states + (k * kStreams + s) * kPairColumns + 2 * lane)
                                         : make_float2(0.f, 0.f);
#pragma unroll
      for (int f = 0; f < kFnWarp; ++f) {
        float& sum = d[k * kFnWarp + f];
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
    const int k = lane >> 1 >> 2, f = lane >> 1 & (kFnWarp - 1);
    if (!(lane & 1) && k < rows) leave_word(a, group + kGroups * k, pair, fn_first + f, sum, number);
  }
  __syncthreads();

  if (owns) released |= release_sums(q, here, member, generation);
  // This GPU's own stage-3 lines, which no single store makes visible at once, get their flag by a release behind the rest, from
  // another warp than the own: a release also waits for a thread's stores to the peers.
  if (rows && warp == own) {
    const Place all = place_of(rows, group, pair, false);
    unsigned char* const at = part_of(q.box[q.rank], row_line(q, generation, member, 0, 0) + all.l3, all.t);
    const ulonglong2 v = all.live ? local.lines[all.row * kLineEights + all.t] : ulonglong2{0ull, 0ull};
    if (all.live && !all.tail) store16(at, v.x, v.y);
    if (all.live && all.tail) store8(at, v.x);
    __syncwarp();
    if (all.live && all.tail) ds41_meeting::store_release(reinterpret_cast<uint64_t*>(at + 8), v.y);
  }
  // Every CTA has read both generations once all have counted, which the last one acquires. After an abort there are no more calls.
  if (warp == kWarps - 2 && lane == 0) {
    const unsigned long long one = block ? 1ull : kTurn - (kBlocks - 1);
    if ((ds41_meeting::add_acq_rel(a.gate, one) + one) % kTurn == 0 && !aborted) {
      q.state[0] = generation;
      q.state[2] = taken + 1;
    }
  }
  // A row's logits: the last CTAs add them up, which have no rows themselves.
  if (warp == kWarps - 1 && kBlocks - 1 - block < a.tokens)
    aborted = aborted || !send_logits(a, q, taken + 1, number, kBlocks - 1 - block);

  constexpr int kFewQuads = (kQuads - 1) / (kBlocks / kFewTokens) + 1;      // a CTA's at most
  finish_rows<kFewQuads>(a, q, generation, finish, eight, norm, local.factor, aborted, released);
  if (q.units < 0) *reinterpret_cast<volatile uint32_t*>(q.box[q.rank]) = released;      // never: it keeps the loads
}

}  // namespace

int64_t shared_bytes(int tokens) { return tokens > kFewTokens ? many::shared_bytes(tokens) : Shared::bytes(rows_of(tokens, 0)); }

cudaError_t launch(const Args& a, const Hier128Params& sum, cudaStream_t stream) {
  if (a.tokens > kFewTokens) return many::launch(a, sum, stream);
  static const cudaError_t attribute = cudaFuncSetAttribute(transition, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                            static_cast<int>(shared_bytes(kFewTokens)));
  if (attribute != cudaSuccess) return attribute;
  const dim3 grid(kBlocks), block(ds41_hc_quarter::kThreads);
  transition<<<grid, block, static_cast<size_t>(shared_bytes(a.tokens)), stream>>>(a, sum);
  return cudaGetLastError();
}

}  // namespace ds41_hc_quarter
