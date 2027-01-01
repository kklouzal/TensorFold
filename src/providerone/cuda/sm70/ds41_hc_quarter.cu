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
// A residual's last launch (kLast) has no fn and sends no logits. It may leave the sums of c times a row of weights (`probe`). Any
// launch may also leave these columns' mean over the streams (`tap`), which join() makes whole.
//
// So each GPU reads a quarter of the fn rows and of the residual, and no CTA meets all the others.
//
// The CTAs. kPairs x kGroups of them have a line pair (60 columns) of every kGroups-th row, as in ds41_query's shares. The kernels here
// are for up to kFewTokens rows, four a CTA; ds41_hc_quarter_many.cuh has more, where it is the faster one. The launch is as long as
// its longest chain of waits, so a CTA's warps do side by side what does not wait for each other:
//   own warps    the partials, the first two hops and the update of the CTA's rows, two rows each: 16 lanes a row, a quad of columns a
//                lane
//   helpers      the partials for the three peers, a warp each
//   solver       the last warp: the mixes, from the launch's first load on. It waits for none of the others
//   dots         all but the own warps: the 24 dots of the CTA's rows, when the own warps have left the new residual in shared memory.
//                These send the collapse meanwhile
// A row's 22 partial dots meet in one warp of one CTA, which adds them up and sends the line of logits; its gates' partials before
// them in two warps, one for the peers' mailboxes and one for this GPU's own. All kBlocks CTAs finish rows: a CTA a part of one row,
// whose lines it takes as they arrive.
// An SM's loads come back in the order of their issue, and a CTA's weights are 23 KB: a CTA asks for them when its second-hop lines
// are sent, its solver when it has the logits.
//
// Numbers. y is not rounded before it is added to the residual (ds41_hc.cu adds FP16(y); ds41_hc_quarter_many.cuh rounds its
// parts). c crosses the links in FP16, each line's 60 values scaled by the power of two that brings their root sum of squares below
// 2^15, which both sides take from the squares in the line: they neither overflow nor lose bits. Every sum is a fixed tree: a
// token's values do not depend on the tokens beside it, but for which of the two kernels their number takes, and the GPUs of both
// halves get the same bits.
//
// Lines. Those of the sum are hier128_kernel's (its generations, whole-line stores, bounded waits and reuse), with other warps on
// them. A stage-3 line, and with many rows one of any stage, has the low half of the generation and its FP32 squares in the flag's
// place, so a line of 2^32 calls ago would pass for a new one: it was written by the last call of the same parity with as many
// rows, some days earlier at most. Lines of logits (hier128_lines) have a generation of their own, state[2], the count of the
// launches that sent some: launch m + 1 reads those of launch m, whatever sums were made in between. Reuse: a GPU writes those of
// parity m again in its launch m + 2, after its launch m + 1 had every stage-3 line of a peer, which the peer's CTAs sent after
// they had solved the mixes from the lines of launch m. Lines of gates have the sum's generation and one parity: a GPU sends a
// row's after its CTAs had first lines of the same call from every peer, each of which had then finished its launches before, and
// with them the reading of older gates. Within the GPU a partial sum is a word of Args::parts, its FP32 value beside the launch's
// number: who sees the number has the value, without an order of any two stores. The number counts the launches of Args::gate, not
// a communicator's, whose successor starts again at one and would take its words for new ones. Its low half is enough by the same
// count of days.
//
// Progress: all CTAs are resident together (the binding checks it). A CTA waits for lines of logits, sent by launches that are over
// or wait for no later one; then for its units' peers, whose units wait for no CTA of their own GPU; then, before an Engram layer,
// for gates, whose words every CTA leaves before it waits for a gate, and which CTAs without rows add up; then for the other words
// and for stage-3 lines, all of which every CTA leaves before it waits for any. An abort ends the waits; the outputs are then
// undefined.
#include "ds41_hc_quarter_lines.cuh"
#include "ds41_hc_quarter_many.cuh"

namespace ds41_hc_quarter {
namespace {

constexpr int kFewRows = kFewTokens / kGroups, kOwnRows = 2;              // of a CTA, of an own warp
constexpr int kDotWarps = kWarps - kFewRows / kOwnRows, kFnWarp = kFnRows / kDotWarps, kDots = kFewRows * kFnWarp;      // a warp's
static_assert(kFnRows == kFnWarp * kDotWarps && kFnWarp == 4 && kDots == 16 && kPairs * kGroups + kFewTokens <= kBlocks);

// ---- a row's partials, from CTA to CTA

// The word of value `value` over line pair `pair` in row `row` of Args::parts: the token's 24 dots and its residual's squares or,
// kFewTokens rows on, its gates' sums.
__device__ __forceinline__ unsigned char* word_at(const Args& a, int row, int pair, int value) {
  return reinterpret_cast<unsigned char*>(a.parts + (row * kPairs + pair) * kWords + value);
}

__device__ __forceinline__ unsigned long long word_of(float v, uint32_t number) { return __float_as_uint(v) | (unsigned long long)number << 32; }

__device__ __forceinline__ void leave_word(const Args& a, int row, int pair, int value, float v, uint32_t number) {
  store8(word_at(a, row, pair, value), word_of(v, number));
}

// Row `row`'s first kValues words from the group's CTAs, each when it has launch `number`, added up by one warp in a fixed tree, as line
// `line` of those mailboxes. False once the communicator aborts.
template <int kValues>
__device__ __forceinline__ bool send_row(const Args& a, const Hier128Params& q, To to, int line, uint64_t generation, uint32_t number, int row) {
  constexpr int kDeep = (kPairs + 3) / 4, kEighths = (kValues + 3) / 4;
  const int lane = threadIdx.x & 31, quarter = lane >> 3, eighth = lane & 7;       // values 4 eighth .. + 3
  const auto has = [&](int i) { return 4 * eighth + i < kValues; };
  const unsigned char* const words = word_at(a, row, 0, 0);
  ulonglong2 v[kDeep][2];
  unsigned long long since = 0ull;
  for (uint32_t spins = 1;; ++spins) {
#pragma unroll
    for (int j = 0; j < kDeep; ++j)
#pragma unroll
      for (int i = 0; i < 2; ++i)
        v[j][i] = load16(words + (min(quarter + 4 * j, kPairs - 1) * kWords + 4 * min(eighth, kEighths - 1) + 2 * i) * int(sizeof(uint64_t)));
    bool missing = false;
#pragma unroll
    for (int j = 0; j < kDeep; ++j)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        missing |= (uint32_t(v[j][i].x >> 32) != number) & has(2 * i);
        missing |= (uint32_t(v[j][i].y >> 32) != number) & has(2 * i + 1);
      }
    if (!__any_sync(kAll, missing)) break;
    if ((spins & 1023u) == 0u && __any_sync(kAll, missing && !keep_spinning(q.abort, since, q.rank, q.rank, uint32_t(generation)))) return false;
  }
  const auto value = [&](unsigned long long word, bool in) { return in ? __uint_as_float(uint32_t(word)) : 0.f; };
  float4 sum;
#pragma unroll
  for (int j = 0; j < kDeep; ++j) {
    const bool in = quarter + 4 * j < kPairs;
    const float4 part = make_float4(value(v[j][0].x, in && has(0)), value(v[j][0].y, in && has(1)), value(v[j][1].x, in && has(2)),
                                    value(v[j][1].y, in && has(3)));
    sum = j ? added(sum, part) : part;
  }
#pragma unroll
  for (int step = 16; step > 4; step >>= 1)
    sum = added(sum, make_float4(__shfl_xor_sync(kAll, sum.x, step), __shfl_xor_sync(kAll, sum.y, step),
                                 __shfl_xor_sync(kAll, sum.z, step), __shfl_xor_sync(kAll, sum.w, step)));
  send_sums(q, to, line, generation, sum, kValues);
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

template <Form kForm>
__global__ __launch_bounds__(ds41_hc_quarter::kThreads, 1) void transition(Args a, Hier128Params q) {
  extern __shared__ __align__(16) float smem[];
  constexpr bool kGated = kForm == Form::kEngram, kLast = kForm == Form::kLast;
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
  Engram engram;
  if (warp < busy) {
    float4 unused;
    here = place_of(rows, group, pair, owns);
    if (q.weights) first_lines<kTerms>(q, here, member, owns ? 0 : 1 + warp - own, generation, sum, unused);
    else first_lines<0>(q, here, member, owns ? 0 : 1 + warp - own, generation, sum, unused);
  }
  const bool second = here.high && here.tail;      // columns 28 .. 31 of a pair are the first line's thread 7's, the second's has none
  if (solves) {
    aborted = !load_logits(a, q, taken, group, rows, 0, logits);
  } else {
    if (owns) {
      aborted = !half_sums(q, here, member, generation, sum);
      load_residual(a, here, r);
      if (kGated) load_engram(a, here.token, member * kPart + here.c0, here.in0 && !second, engram);
    }
    __barrier_sync_count(1u, 32u * (kWarps - mixes));
  }
  const uint64_t count = word(a.gate), last = word(q.state);      // used behind the barrier: before it they would be waited for here
  const auto number = [&] { return uint32_t(count / kTurn) + 1u; };      // the launch's: the gate's turn is not over before this CTA counts

  const Finish finish = finish_of(a);
  const Eight eight = eight_of(finish.share + warp * finish.shares);
  Weights weights = {};
  if (warp < finish.quads) load_weights<kForm>(a, eight, weights);
  const int fn_first = (warp - (kWarps - kDotWarps)) * kFnWarp, column = pair * kPairColumns + 2 * lane;
  const bool dots = !kLast && rows && fn_first >= 0, in = dots && lane < kPairColumns / 2 && column < kPart;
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

  // The new residual of the own warps' rows. Thread 7's columns 28 .. 31 came in both of a pair's lines.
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
    }
    if (kGated) {
      float sums[kGateValues] = {};
      add_gates(sums, engram, n);
#pragma unroll
      for (int i = 0; i < kGateValues; ++i) sums[i] = __shfl_xor_sync(kAll, sums[i], kLineEights);
      add_gates(sums, engram, n);      // the second line's lanes now have the pair's: its columns in their order
#pragma unroll
      for (int i = 0; i < kGateValues; ++i) sums[i] = line_sum(sums[i]);
#pragma unroll
      for (int i = 0; i < kGateValues; i += 2)
        if (here.live && here.high && 2 * here.t == i)
          store16(word_at(a, kFewTokens + here.token, pair, i), word_of(sums[i], number()), word_of(sums[i + 1], number()));
      float gate[kStreams] = {};
      aborted = aborted || !load_gates(a, q, generation, here.token, here.live, gate);
#pragma unroll
      for (int o = 0; o < kStreams; ++o) n[o] = madd(n[o], widened4(engram.value), gate[o]);
    }
    if (here.live && !second)
#pragma unroll
      for (int o = 0; o < kStreams; ++o)
        *reinterpret_cast<float4*>(local.states + (here.row * kStreams + o) * kPairColumns + 4 * here.t + (here.high ? 32 : 0)) = n[o];
  }
  // The last CTAs, which have no rows themselves, add the rows' up: first the gates' sums, for which every own warp waits.
  const int adds = kBlocks - 1 - block;
  if (kGated && adds < a.tokens && warp >= kWarps - 2)
    aborted = !send_row<kGateValues>(a, q, warp == kWarps - 1 ? To::kPeers : To::kHere, gate_line(a, member, adds), last + 1, number(),
                                     kFewTokens + adds);
  __syncthreads();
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
    if (a.tap && here.in0 && !second) leave_tap(a, here.token, here.c0, added(added(added(n[0], n[1]), n[2]), n[3]));
    if (!kLast) {
      const float all = line_sum(add_squares(__shfl_xor_sync(kAll, add_squares(0.f, n), kLineEights), n));      // in the second line's lanes
      if (here.live && here.t == 0 && here.high) leave_word(a, here.token, pair, kFnRows, all, number());
    }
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
    if (!(lane & 1) && k < rows) leave_word(a, group + kGroups * k, pair, fn_first + f, sum, number());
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
      if (!kLast) q.state[2] = taken + 1;
    }
  }
  if (!kLast && warp == kWarps - 1 && adds < a.tokens)      // then the logits' dots and squares
    aborted = aborted || !send_row<kFnRows + 1>(a, q, To::kAll, logit_line(a, taken + 1, member, adds), taken + 1, number(), adds);

  constexpr int kFewQuads = (kQuads - 1) / (kBlocks / kFewTokens) + 1;      // a CTA's at most
  finish_rows<kFewQuads, kForm>(a, q, generation, finish, eight, weights, local.factor, aborted, released);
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
      const unsigned char *const line = q.box[q.rank] + p.line * kLineBytes, *const flag = line + kLineBytes - 8;
      if (!await_flag(q, flag, load8(flag), p.live, generation, q.rank - member + source)) {
        aborted = true;
        break;
      }
      const ulonglong2 v = p.live ? load16(line + t * 16) : ulonglong2{0ull, 0ull};
      __half* const to = a.out + p.row * kHidden + source * kPart + p.column;
      if (p.in0) *reinterpret_cast<unsigned long long*>(to) = v.x;
      if (p.in1) *reinterpret_cast<unsigned long long*>(to + 32) = v.y;
      if (p.live && p.tail) released |= release_line(line);
    }
  const unsigned char* const greeting = q.box[q.rank] + hello * kLineBytes + kLineBytes - 8;
  if (greets) aborted = !await_flag(q, greeting, load8(greeting), true, generation, partner) || aborted;
  // Every CTA has read the generation once all have counted, which the last one acquires. After an abort there are no more calls.
  aborted = __syncthreads_or(aborted) != 0;
  if (threadIdx.x == 0) {
    const unsigned long long one = blockIdx.x ? 1ull : kTurn - (gridDim.x - 1);
    if ((ds41_meeting::add_acq_rel(a.gate, one) + one) % kTurn == 0 && !aborted) q.state[0] = generation;
  }
  if (q.units < 0) *reinterpret_cast<volatile uint32_t*>(q.box[q.rank]) = released;      // never: it keeps the loads
}

template <Form kForm>
cudaError_t start(const Args& a, const Hier128Params& sum, cudaStream_t stream) {
  if (a.tokens > kFewTokens) return many::start<kForm>(a, sum, stream);
  static const cudaError_t attribute = cudaFuncSetAttribute(transition<kForm>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                            static_cast<int>(shared_bytes(kFewTokens)));
  if (attribute != cudaSuccess) return attribute;
  const dim3 grid(kBlocks), block(ds41_hc_quarter::kThreads);
  transition<kForm><<<grid, block, static_cast<size_t>(shared_bytes(a.tokens)), stream>>>(a, sum);
  return cudaGetLastError();
}

}  // namespace

int64_t shared_bytes(int tokens) { return tokens > kFewTokens ? many::shared_bytes(tokens) : Shared::bytes(rows_of(tokens, 0)); }

cudaError_t launch(const Args& a, const Hier128Params& sum, cudaStream_t stream) {
  if (!a.fn) return start<Form::kLast>(a, sum, stream);
  return a.engram ? start<Form::kEngram>(a, sum, stream) : start<Form::kAny>(a, sum, stream);
}

cudaError_t launch(const Joined& a, const Hier128Params& box, cudaStream_t stream) {
  const int units = (a.tokens * kTaps * kPairs + 3) / 4;
  const dim3 grid(static_cast<unsigned>(min((units + kWarps - 1) / kWarps, kJoinBlocks))), block(ds41_hc_quarter::kThreads);
  joined<<<grid, block, 0, stream>>>(a, box);
  return cudaGetLastError();
}

}  // namespace ds41_hc_quarter
