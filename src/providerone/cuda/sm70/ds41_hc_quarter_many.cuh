// SPDX-License-Identifier: Apache-2.0
// The HC transition of a shared residual (ds41_hc_quarter.cu) for more than kFewTokens rows: the same arithmetic, but for FP16 lines in
// the sum's first two hops as well, whose bytes hold up this many rows.
//
// The CTAs. kPairs x kGroups of them have a line pair (60 columns) of every kGroups-th row, as in ds41_query's shares: a warp
// takes four rows' pairs through the two hops and expands them. The other warps make partials for it, and the last ones solve the
// CTA's mixes meanwhile. Then all threads form the 24 dots of the CTA's rows from shared memory, a warp three fn rows; the last
// CTA of a row group adds them up and sends the lines of logits, and before that, where an Engram layer follows, those of gates.
// All kBlocks CTAs finish rows: a CTA a part of one row, whose lines it takes as they arrive.
//
// Numbers. A line of any hop is a pair's 60 values in FP16 (half_line), scaled by their own squares, because a sum of experts may
// be beyond FP16's range. These lines lie densely in hier128_kernel's slots. A GPU adds its own partial as it is, and the other
// three of its half as the lines hold them; then both halves' sums as the lines hold them, its own half's too, so that both halves
// get the same bits. So y has the error of eight roundings to FP16, each of a part of it, and its bits are not those of the kernels
// for fewer rows.
//
// Progress: a CTA waits for lines of logits, sent by launches that are over or wait for no later one; then for its units' peers, whose
// units wait for no CTA of their own GPU; then, before an Engram layer, for gates, which a row group's last CTA sends when all of the
// group have passed those waits; then for stage-3 lines, which every CTA sends before it waits for any.
#pragma once
#include "ds41_hc_quarter_lines.cuh"

namespace ds41_hc_quarter {
namespace many {
namespace {

constexpr int kUnitRows = 4;      // a unit: a pair of each of four rows, a warp's
constexpr int kFnWarp = kFnRows / kWarps;      // fn rows of a warp
constexpr int kMostRows = (kMaxTokens + kGroups - 1) / kGroups;      // of a CTA
static_assert(kFnWarp == 3 && kFnRows == kFnWarp * kWarps);

// ---- a row's partials, from a group's CTAs to its last

constexpr int kDeep = (kPairs + 3) / 4;

// A thread's part of the first kValues values of row `row` of Args::dots; zeros if not `on`.
template <int kValues>
__device__ __forceinline__ void load_row(const Args& a, int row, bool on, float4 (&part)[kDeep]) {
  const int lane = threadIdx.x & 31, quarter = lane >> 3, eighth = lane & 7;       // values 4 eighth .. + 3
#pragma unroll
  for (int j = 0; j < kDeep; ++j) {
    const int c = quarter + 4 * j;
    part[j] = on && c < kPairs && eighth < (kValues + 3) / 4
                  ? __ldcs(reinterpret_cast<const float4*>(a.dots + (row * kPairs + c) * kWords) + eighth)
                  : make_float4(0.f, 0.f, 0.f, 0.f);
  }
}

// These values, added up by one warp in a fixed tree, as line `line` of those mailboxes.
template <int kValues>
__device__ __forceinline__ void send_row(const Hier128Params& q, To to, int line, uint64_t generation, const float4 (&part)[kDeep]) {
  float4 sum = part[0];
#pragma unroll
  for (int j = 1; j < kDeep; ++j) sum = added(sum, part[j]);
#pragma unroll
  for (int step = 16; step > 4; step >>= 1)
    sum = added(sum, make_float4(__shfl_xor_sync(kAll, sum.x, step), __shfl_xor_sync(kAll, sum.y, step),
                                 __shfl_xor_sync(kAll, sum.z, step), __shfl_xor_sync(kAll, sum.w, step)));
  send_sums(q, to, line, generation, sum, kValues);
}

// Whether this CTA is the last of its group to come, for thread 0: the stores that any of them made before are then visible.
__device__ __forceinline__ bool last_of_group(const Args& a, int group, int pair) {
  const unsigned one = pair ? 1u : unsigned(kTurn) - (kPairs - 1);
  return (ds41_meeting::add_acq_rel(a.arrived + group, one) + one) % unsigned(kTurn) == 0u;
}

// ---- the sum's first two hops

// A thread's place in unit u of a CTA: group g of eight threads has the pair of the unit's row g, a line in every hop.
__device__ __forceinline__ UnitPlace row_pairs(int tokens, int group, int pair, int u) {
  const int g = threadIdx.x >> 3 & 3, t = threadIdx.x & 7, token = group + kGroups * (kUnitRows * u + g);
  const int c0 = pair * kPairColumns + 4 * t, c1 = c0 + 32;
  const bool tail = t == 7, live = token < tokens;
  const long long line = token * kPairs + pair;
  return {t, tail, live, live && c0 < kPart, live && !tail && c1 < kPart, line, line, line, token, c0, c1};
}

// A thread's columns of a line pair: quad `low` and, but for the tail, `high`.
struct Columns {
  float4 low, high;
};

// Half-lines as their receiver reads them: added to `sum`, or without one by themselves.
__device__ __forceinline__ Columns add_line(const Columns* sum, const ulonglong2& v, bool tail) {
  const float back = line_scale(__uint_as_float(__shfl_sync(kAll, uint32_t(v.y >> 32), threadIdx.x & 31 | 7)), true);
  const float4 low = widened4(v.x), high = tail ? make_float4(0.f, 0.f, 0.f, 0.f) : widened4(v.y);
  return sum ? Columns{madd(sum->low, low, back), madd(sum->high, high, back)} : Columns{times(low, back), times(high, back)};
}

// This rank's partials of a unit's rows for the members `first` .. `last` - 1 behind it, loaded all at once and sent as stage-1 lines;
// its own (0) is kept.
template <int Terms, class Generation>
__device__ __forceinline__ void send_partials(const Hier128Params& q, const UnitPlace& here, int first, int last, Generation next,
                                              Columns& own) {
  const int member = member_of(q);
  const unsigned used = used_terms<Terms>(q, here);
  Partial<Terms> parts[kMembers];
#pragma unroll
  for (int j = 0; j < kMembers; ++j)
    parts[j] = load_partial<Terms>(q, here, member + j & kMembers - 1, first <= j && j < last);
  const uint64_t generation = next();
  const long long slot = parity_line(q, generation) + member * q.slot;
#pragma unroll
  for (int j = 0; j < kMembers; ++j) {
    if (j < first || j >= last) continue;
    const Columns part = {quad_value<Terms>(q, parts[j].low, used, here.in0), quad_value<Terms>(q, parts[j].high, used, here.in1)};
    if (!j) own = part;
    else {
      const ulonglong2 v = half_line(generation, here.tail, part.low, part.high);
      if (here.live) store16(line_at(q, here, q.rank - member + (member + j & kMembers - 1), slot + here.l3), v.x, v.y);
    }
  }
}

// This rank's columns of the unit's rows, summed over the ranks, from its own partial: each hop's lines and their sums. False once the
// communicator aborts.
__device__ __forceinline__ bool take_sums(const Hier128Params& q, const UnitPlace& here, uint64_t generation, Columns& sum,
                                          uint32_t& released) {
  const int member = member_of(q), partner = (q.rank + kMembers) % q.world, t = here.t;
  const unsigned char* const box = q.box[q.rank];
  const long long first = parity_line(q, generation) + here.l3, second = first + kMembers * q.slot;
  // Stage 1. Lane t of a line's eight watches that of the peer t after this rank.
  const int peer = (member + 1 + (t < kMembers - 1 ? t : 0)) % kMembers;
  const unsigned char* flag = box + (first + peer * q.slot) * kLineBytes + kLineBytes - 8;
  if (!await_flag(q, flag, load8(flag), here.live && t < kMembers - 1, generation, q.rank - member + peer, kLow)) return false;
  ulonglong2 v[kMembers] = {}, w = {};
#pragma unroll
  for (int j = 0; j < kMembers; ++j)
    if (here.live && j != member) v[j] = load16(box + (first + j * q.slot) * kLineBytes + t * 16);
  const Columns own = sum;
#pragma unroll
  for (int j = 0; j < kMembers; ++j) {  // member order
    if (j == member) sum = j ? Columns{added(sum.low, own.low), added(sum.high, own.high)} : own;
    else sum = add_line(j ? &sum : nullptr, v[j], here.tail);
  }
  // Stage 2. Both ranks add what the lines hold, so that they get the same bits.
  const ulonglong2 mine = half_line(generation, here.tail, sum.low, sum.high);
  if (here.live) store16(line_at(q, here, partner, second), mine.x, mine.y);
  flag = box + second * kLineBytes + kLineBytes - 8;
  if (!await_flag(q, flag, load8(flag), here.live && t == 0, generation, partner, kLow)) return false;
  if (here.live) w = load16(box + second * kLineBytes + t * 16);
  const bool low = q.rank < kMembers;      // half 0 first. By value: a choice between the two lines themselves would put them on the stack
  sum = add_line(nullptr, {low ? mine.x : w.x, low ? mine.y : w.y}, here.tail);
  sum = add_line(&sum, {low ? w.x : mine.x, low ? w.y : mine.y}, here.tail);
  if (here.live && here.tail) {
    released |= release_line(box + second * kLineBytes);
#pragma unroll
    for (int j = 0; j < kMembers; ++j)
      if (j != member) released |= release_line(box + (first + j * q.slot) * kLineBytes);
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

// Of two values of each lane's the sums over lane pairs `step` apart, in one exchange: a lane without that bit has a's, its partner b's.
__device__ __forceinline__ float halved(float a, float b, int step) {
  const bool up = threadIdx.x & step;
  return __fadd_rn(up ? b : a, __shfl_xor_sync(kAll, up ? a : b, step));
}

// ----

// The launch's shared memory, for `most` rows in a CTA.
struct Shared {
  float* states;        // [most][4][60] the new residual
  ulonglong2* lines;    // [most][8] the stage-3 lines
  Mixes* mixes;         // [most]
  int* last;            // whether this CTA is its group's last
  float* factor;        // the finished row's

  static __host__ __device__ __forceinline__ int64_t bytes(int most) {
    return most * (kStreams * kPairColumns * sizeof(float) + kLineEights * sizeof(ulonglong2) + sizeof(Mixes)) + 16;
  }
  __device__ __forceinline__ Shared(float* at, int most) {
    states = at;
    lines = reinterpret_cast<ulonglong2*>(states + most * kStreams * kPairColumns);
    mixes = reinterpret_cast<Mixes*>(lines + most * kLineEights);
    last = reinterpret_cast<int*>(mixes + most);
    factor = reinterpret_cast<float*>(last + 1);
  }
};

template <Form kForm>
__global__ __launch_bounds__(ds41_hc_quarter::kThreads, 1) void transition(Args a, Hier128Params q) {
  extern __shared__ __align__(16) float smem[];
  constexpr bool kGated = kForm == Form::kEngram, kLast = kForm == Form::kLast;
  const Shared local(smem, rows_of(a.tokens, 0));
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x;
  const int group = block / kPairs, pair = block % kPairs, rows = group < kGroups ? rows_of(a.tokens, group) : 0;
  const int member = member_of(q);

  // Warps: units' first, then those that help them send the stage-1 lines: with up to two units a warp makes the partials for one
  // member, with more for two (the fifth and sixth unit's for all: no warp is left to help them). The last ones solve, eight rows each.
  const int units = (rows + kUnitRows - 1) / kUnitRows, each = units * kMembers <= kWarps ? 1 : 2;
  const int busy = min(units * kMembers / each, kWarps), turn = (warp >= units) + (warp >= 2 * units) + (warp >= 3 * units);
  const int solvers = min((rows + 7) / 8, kWarps - units), solver = kWarps - 1 - warp;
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

  const UnitPlace here = row_pairs(a.tokens, group, pair, warp - turn * units);
  const int first = turn * each, last = !turn && units + warp >= kWarps ? kMembers : first + each;
  Columns y = {};
  if (warp >= busy) next();
  else if (q.weights) send_partials<kTerms>(q, here, first, last, next, y);
  else send_partials<0>(q, here, first, last, next, y);
  __syncthreads();  // the CTA's first lines are sent: its weights would hold up their partials, and with them every rank

  if (solves && !early) aborted = !load_logits(a, q, taken, group, rows, 8 * solver, logits);
  Residual r;
  if (warp < units) load_residual(a, here, r);
  Engram engram[2];      // of the thread's quads
  if (kGated && warp < units) {
    load_engram(a, int(here.token), member * kPart + here.c0, here.in0, engram[0]);
    load_engram(a, int(here.token), member * kPart + here.c1, here.in1, engram[1]);
  }
  const Finish finish = finish_of(a);
  Eight eight = eight_of(finish.share + warp * finish.shares);
  Weights weights = {};
  if (warp < finish.quads) load_weights<kForm>(a, eight, weights);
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
      ds41_hc::solve(8 * k, rows, a.hc_eps, a.iters, logits, [&](int t, int r, float pre, float post, const float (&comb)[4]) {
        ds41_hc::store_mixes(local.mixes[t], r, pre, post, comb);
      });
    }
  if (warp < units) aborted = aborted || !take_sums(q, here, generation, y, released);
  __syncthreads();

  Mixes m = {make_float4(1.f, 0.f, 0.f, 0.f), make_float4(1.f, 1.f, 1.f, 1.f), {}};
  const int unit_row = kUnitRows * warp + (lane >> 3);
  if (warp < units && a.base && here.live) m = local.mixes[unit_row];
  const auto updated = [&](int h, int o) {      // stream o of the thread's quad h
    const float4* const from = h ? r.high : r.low;
    float4 n = times(from[0], at(m.comb[0], o));
#pragma unroll
    for (int s = 1; s < kStreams; ++s) n = madd(n, from[s], at(m.comb[s], o));
    n = madd(n, h ? y.high : y.low, at(m.post, o));
    return (h ? here.in1 : here.in0) ? n : make_float4(0.f, 0.f, 0.f, 0.f);
  };
  float4 gated[2][kStreams];
  if (kGated && rows) {
    if (warp < units) {
      float sums[kGateValues] = {};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int o = 0; o < kStreams; ++o) gated[h][o] = updated(h, o);
        add_gates(sums, engram[h], gated[h]);
      }
#pragma unroll
      for (int i = 0; i < kGateValues; ++i) sums[i] = line_sum(sums[i]);
#pragma unroll
      for (int i = 0; i < kGateValues; i += 4)
        if (here.live && 4 * here.t == i)
          *reinterpret_cast<float4*>(a.dots + ((kMaxTokens + here.token) * kPairs + pair) * kWords + i) =
              make_float4(sums[i], sums[i + 1], sums[i + 2], sums[i + 3]);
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
          float4 part[kDeep];
          load_row<kGateValues>(a, kMaxTokens + token, true, part);
          send_row<kGateValues>(q, own ? To::kHere : To::kPeers, gate_line(a, member, token), generation, part);
        }
    if (warp < units) {
      float gate[kStreams] = {};
      aborted = aborted || !load_gates(a, q, generation, int(here.token), here.live, gate);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int o = 0; o < kStreams; ++o) gated[h][o] = madd(gated[h][o], widened4(engram[h].value), gate[o]);
    }
  }

  if (warp < units) {     // the new residual of the unit's rows, and their stage-3 lines
    const int row = unit_row, t = here.t;
    float4 c[2];
    float all = 0.f;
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
      if (a.tap && in) leave_tap(a, int(here.token), h ? here.c1 : here.c0, streams);
    }
    all = line_sum(all);
    const ulonglong2 v = half_line(generation, here.tail, c[0], c[1]);
    if (here.live) {
      const int line = row_line(q, generation, member, int(here.token), pair);
#pragma unroll
      for (int j = 1; j < kMembers; ++j)
        store16(part_of(q.box[q.rank - member + (member + j) % kMembers], line, t), v.x, v.y);
      local.lines[row * kLineEights + t] = v;
      if (!kLast && t == 0) a.dots[(here.token * kPairs + pair) * kWords + kFnRows] = all;
    }
  }
  __syncthreads();

  // This GPU's own stage-3 lines, which no single store makes visible at once, get their flag by a release behind the rest, from
  // warps without a unit: a release also waits for a thread's stores to the peers, and theirs arrived long ago.
#pragma unroll 1
  for (int u = warp - units; u >= 0 && u < units; u += kWarps - units) {
    const UnitPlace own = row_pairs(a.tokens, group, pair, u);
    unsigned char* const at = part_of(q.box[q.rank], row_line(q, generation, member, int(own.token), pair), own.t);
    const ulonglong2 v = own.live ? local.lines[(kUnitRows * u + (lane >> 3)) * kLineEights + own.t] : ulonglong2{0ull, 0ull};
    if (own.live && !own.tail) store16(at, v.x, v.y);
    if (own.live && own.tail) store8(at, v.x);
    __syncwarp();
    if (own.live && own.tail) ds41_meeting::store_release(reinterpret_cast<uint64_t*>(at + 8), v.y);
  }

  // The dots of the CTA's rows, a unit's at once: each lane's part of the twelve, and their sums over the lanes in the order of
  // ds41_hc::leaf_tree. Lanes 8 k .. 8 k + 7 end with row k's.
#pragma unroll 1
  for (int u = 0; !kLast && u < units; ++u) {
    float d[kUnitRows][kFnWarp];
#pragma unroll
    for (int k = 0; k < kUnitRows; ++k) {
      const float* const state = local.states + min(kUnitRows * u + k, rows - 1) * (kStreams * kPairColumns);
      float2 n[kStreams];
#pragma unroll
      for (int s = 0; s < kStreams; ++s)
        n[s] = lane < kPairColumns / 2 ? *reinterpret_cast<const float2*>(state + s * kPairColumns + 2 * lane) : make_float2(0.f, 0.f);
#pragma unroll
      for (int f = 0; f < kFnWarp; ++f) {
        d[k][f] = __fmaf_rn(n[0].y, w[f][0].y, __fmul_rn(n[0].x, w[f][0].x));
#pragma unroll
        for (int s = 1; s < kStreams; ++s) d[k][f] = __fmaf_rn(n[s].y, w[f][s].y, __fmaf_rn(n[s].x, w[f][s].x, d[k][f]));
      }
    }
    float e[kFnWarp];
#pragma unroll
    for (int f = 0; f < kFnWarp; ++f) e[f] = halved(halved(d[0][f], d[2][f], 16), halved(d[1][f], d[3][f], 16), 8);
    float sum = halved(halved(e[0], e[1], 4), halved(e[2], e[2], 4), 2);
    sum = halved(sum, sum, 1);
    const int row = kUnitRows * u + (lane >> 3), f = lane & 2 ? 2 : lane >> 2 & 1;
    if (row < rows && !(lane & 1) && (lane & 6) != 6)
      __stcs(a.dots + ((group + kGroups * row) * kPairs + pair) * kWords + warp * kFnWarp + f, sum);
  }
  if (!kLast) __syncthreads();

  // Every CTA has read both generations once all have counted, which the last one acquires. After an abort there are no more calls.
  if (tid == ds41_hc_quarter::kThreads - 1) {
    const unsigned long long one = block ? 1ull : kTurn - (kBlocks - 1);
    if ((ds41_meeting::add_acq_rel(a.gate, one) + one) % kTurn == 0 && !aborted) {
      q.state[0] = generation;
      if (!kLast) q.state[2] = taken + 1;
    }
  }
  // The group's last CTA adds up its rows' dots, the last warps first: the first ones finish rows. What a warp adds up it loads at once.
  const int adders = kLast ? 0 : min(rows, kWarps);
  if (solver < adders) {
    if (solver == 0 && lane == 0) *local.last = last_of_group(a, group, pair);
    __barrier_sync_count(1u, 32u * adders);
    if (*local.last) {
      constexpr int kAtOnce = (kMostRows + kWarps - 1) / kWarps;
      float4 part[kAtOnce][kDeep];
      const auto token = [&](int i) { return group + kGroups * (solver + i * kWarps); };
#pragma unroll
      for (int i = 0; i < kAtOnce; ++i) load_row<kFnRows + 1>(a, token(i), token(i) < a.tokens, part[i]);
#pragma unroll
      for (int i = 0; i < kAtOnce; ++i)
        if (token(i) < a.tokens) send_row<kFnRows + 1>(q, To::kAll, logit_line(a, taken + 1, member, token(i)), taken + 1, part[i]);
    }
  }

  finish_rows<kQuads, kForm>(a, q, generation, finish, eight, weights, local.factor, aborted, released);
  if (q.units < 0) *reinterpret_cast<volatile uint32_t*>(q.box[q.rank]) = released;      // never: it keeps the loads
}

int64_t shared_bytes(int tokens) { return Shared::bytes(rows_of(tokens, 0)); }

template <Form kForm>
cudaError_t start(const Args& a, const Hier128Params& sum, cudaStream_t stream) {
  static const cudaError_t attribute = cudaFuncSetAttribute(transition<kForm>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                            static_cast<int>(shared_bytes(kMaxTokens)));
  if (attribute != cudaSuccess) return attribute;
  const dim3 grid(kBlocks), block(ds41_hc_quarter::kThreads);
  transition<kForm><<<grid, block, static_cast<size_t>(shared_bytes(a.tokens)), stream>>>(a, sum);
  return cudaGetLastError();
}

}  // namespace
}  // namespace many
}  // namespace ds41_hc_quarter
