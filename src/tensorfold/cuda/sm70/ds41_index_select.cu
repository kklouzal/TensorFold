// SPDX-License-Identifier: Apache-2.0
// The decode indexer's selection on SM70, TensorFold-owned: each row's top k scores under (score descending, index
// ascending), as ascending indices padded with -1. The output of index_topk.py's index_topk_rows.
//
//   rank   rows of scores: whole ones, a rank's share of them, or the decoder pool's slots; for the pool's source layer
//          also the rows of its blocks' maxima, by CTAs of the same launch
//   merge  rows of which every rank sent its own top k: key block b of a row is on rank b % 8
//
// FP16 scores order as 16-bit integers. Two histograms of 8 bits give the k-th largest value and how many of its ties are
// taken; a scan over the scores then places what is taken. The histograms have a copy per lane, so the 32 counts of an
// instruction go to 32 banks whatever the scores are.
//
// A decode row has few thousand scores, which one CTA ranks in its L1 while more CTAs would wait for each other. Rows of
// more than `least` chunks a CTA are split: their parts meet three times (ds41_meeting.cuh) to add up the histograms and
// the counts before each part.
//
// In a merge a taken candidate's place is what its own list takes before it, plus what the other seven take from earlier
// key blocks. Its key block belongs to its list alone, so a table of those sums by key block answers the second.
#include "ds41_index_select_launch.h"
#include "ds41_meeting.cuh"
#include "tick_log.cuh"

namespace ds41_index_select {
namespace {

constexpr int kWarps = kThreads / 32, kBins = 256;
constexpr uint32_t kAll = 0xffffffffu;
constexpr uint32_t kInfinity = 0xFC00u;  // ordered(+inf)

struct Space {
  int own[2][kBins], all[kBins];                 // a CTA's histograms and the row's
  int warps[kWarps][2];
  int digit, left, above, at;                    // pick()'s
  int live, before[2];
  int lists[kWarps];
  __align__(16) uint32_t copies[kBins / 2][32];  // two bins a word, by lane; then the merge's sums
};

__device__ __forceinline__ uint32_t ordered(uint32_t half) { return half >= 0x8000u ? 0xFFFFu - half : half | 0x8000u; }

__device__ __forceinline__ int warp_sum(int x) {
#pragma unroll
  for (int k = 16; k; k >>= 1) x += __shfl_xor_sync(kAll, x, k);
  return x;
}

// Exclusive sums of two counts in thread order.
__device__ __forceinline__ void scan(Space& s, int& a, int& b) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int x = a, y = b;
#pragma unroll
  for (int k = 1; k < 32; k <<= 1) {
    const int u = __shfl_up_sync(kAll, x, k), v = __shfl_up_sync(kAll, y, k);
    if (lane >= k) x += u, y += v;
  }
  if (lane == 31) s.warps[warp][0] = x, s.warps[warp][1] = y;
  __syncthreads();
  x -= a, y -= b;
#pragma unroll
  for (int w = 0; w < kWarps; ++w)
    if (w < warp) x += s.warps[w][0], y += s.warps[w][1];
  __syncthreads();
  a = x, b = y;
}

__device__ __forceinline__ void clear(Space& s) {
#pragma unroll
  for (int i = 0; i < kBins / 2 * 32 / kThreads; ++i) s.copies[0][i * kThreads + threadIdx.x] = 0;
  __syncthreads();
}
__device__ __forceinline__ void count(Space& s, uint32_t digit) {
  atomicAdd(&s.copies[digit >> 1][threadIdx.x & 31], digit & 1 ? 1u << 16 : 1u);
}
__device__ __forceinline__ void reduce(Space& s, int* to) {
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  static_assert(kWarps * 16 == kBins, "16 bins a warp");
  int v[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t pair = s.copies[warp * 8 + i][lane];
    v[2 * i] = pair & 0xFFFF, v[2 * i + 1] = pair >> 16;
  }
#pragma unroll
  for (int n = 8, bit = 16; n; n >>= 1, bit >>= 1) {
    const bool high = lane & bit;
#pragma unroll
    for (int i = 0; i < n; ++i) v[i] = (high ? v[i + n] : v[i]) + __shfl_xor_sync(kAll, high ? v[i] : v[i + n], bit);
  }
  const int total = v[0] + __shfl_xor_sync(kAll, v[0], 1);
  if (!(lane & 1)) to[warp * 16 + (lane >> 1)] = total;
  __syncthreads();
}

// digit: the bin with the want-th largest score of `all`; left: how many of that bin are wanted; above, at: how many of
// `own` lie above it and in it.
__device__ __forceinline__ void pick(Space& s, const int* all, const int* own, int want) {
  const int bin = threadIdx.x, lane = bin & 31, warp = bin >> 5;
  int a = 0, o = 0;
  if (bin < kBins) {
    a = all[bin], o = own[bin];
    const int as = warp_sum(a), os = warp_sum(o);
    if (lane == 0) s.warps[warp][0] = as, s.warps[warp][1] = os;
  }
  __syncthreads();
  if (bin < kBins) {
    int x = a, y = o;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) {
      const int u = __shfl_down_sync(kAll, x, k), v = __shfl_down_sync(kAll, y, k);
      if (lane + k < 32) x += u, y += v;
    }
#pragma unroll
    for (int w = 1; w < kBins / 32; ++w)
      if (w > warp) x += s.warps[w][0], y += s.warps[w][1];
    if (x >= want && x - a < want) s.digit = bin, s.left = want - (x - a), s.above = y - o, s.at = o;
  }
  __syncthreads();
}

__device__ __forceinline__ int64_t positions(const Row& row, int r) {
  return row.valid[r] ? min(max((row.positions[r] + 1) / row.ratio, int64_t(0)), row.width) : 0;
}
// How many of a row's first n scores rank `rank` of `world` has (key blocks of `group`).
__device__ __forceinline__ int share(int n, int group, int world, int rank) {
  const int full = n / group;
  return (full + world - 1 - rank) / world * group + (full % world == rank ? n % group : 0);
}

template <class V>
__device__ __forceinline__ V packed(uint32_t score, int index, int pack) {
  return pack == 0 ? V(index) : V(score) << pack | V(index);
}
__device__ __forceinline__ void put(const Rank& a, int r, int slot, uint32_t score, int index) {
  const int64_t at = r * a.out_stride + slot;
  if (a.pack == 32) static_cast<int64_t*>(a.out)[at] = packed<int64_t>(score, index, 32);
  else static_cast<uint32_t*>(a.out)[at] = packed<uint32_t>(score, index, a.pack);
}

// ---- rank
// A chunk's scores: kChunk of them, or with Blocks one.
template <bool Blocks>
struct Scores {
  static constexpr int kEach = Blocks ? 1 : kChunk;
  uint32_t of[kEach];
};
template <bool Blocks>
__device__ __forceinline__ Scores<Blocks> load(const Rank& a, int r, int chunk, int newest) {
  const int block = chunk / a.per;
  const int64_t at = int64_t(block / a.ranks) * a.per + chunk % a.per;
  const uint4 v = *reinterpret_cast<const uint4*>(a.scores + r * a.stride + at * kChunk + (block % a.ranks) * a.rank_stride);
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  Scores<Blocks> s;
  if constexpr (Blocks) s.of[0] = 0;
#pragma unroll
  for (int i = 0; i < kChunk; ++i) {
    const uint32_t u = ordered(i & 1 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFF);
    if constexpr (Blocks) s.of[0] = max(s.of[0], u);
    else s.of[i] = u;
  }
  if constexpr (Blocks)
    if (chunk == newest) s.of[0] = kInfinity;
  return s;
}

template <bool Blocks>
__device__ __forceinline__ void rank_row(const Rank& a, int r, int part, int least, Space& s, Log& log) {
  constexpr int kEach = Scores<Blocks>::kEach;
  const int t = threadIdx.x;
  const int64_t length = positions(a.row, r);
  int n = int(length), newest = -1;              // newest: the chunk with the row's last position, for Blocks
  if (a.pool) {
    int live = 0;
    for (int i = t; i < a.pool_columns; i += kThreads) live += a.pool[r * a.pool_stride + i] >= 0;
    live = warp_sum(live);
    if (!(t & 31)) s.lists[t >> 5] = live;
    __syncthreads();
    live = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) live += s.lists[w];
    n = n && live ? min((live - 1) * kChunk + (n - 1) % kChunk + 1, a.pool_columns * kChunk) : 0;
  } else {
    int group = a.per * kChunk;
    if constexpr (Blocks) {
      n = (n + kChunk - 1) / kChunk, group = a.per;
      const int last = n - 1, block = last / group;
      if (n && block % a.world == a.rank) newest = block / a.world * group + last % group;
    }
    if (a.world > 1) n = share(n, group, a.world, a.rank);
  }
  const auto index = [&](int i) { return a.pool ? a.pool[r * a.pool_stride + i / kChunk] * kChunk + i % kChunk : i; };
  if (n <= a.k) {
    if (part) return;
    for (int i = t; i < a.k; i += kThreads) {
      const bool live = i < n;
      const uint32_t u = live && a.pack ? load<Blocks>(a, r, i / kEach, newest).of[i % kEach] : 0;
      if (live) put(a, r, i, u, index(i));
      else if (a.pack == 32) static_cast<int64_t*>(a.out)[r * a.out_stride + i] = -1;
      else static_cast<int32_t*>(a.out)[r * a.out_stride + i] = -1;
    }
    return;
  }
  const int chunks = (n + kEach - 1) / kEach, parts = min(a.parts, (chunks + least - 1) / least);
  if (part >= parts) return;
  const int each = (chunks + parts * kThreads - 1) / (parts * kThreads);   // chunks of a thread
  const int first = (part * kThreads + t) * each, stop = min(first + each, chunks);
  int* const histograms = a.histograms + r * 2 * kBins;
  uint64_t* const word = a.words + r;

  // The k-th largest score, 8 bits at a time.
  uint32_t high = 0;
  __syncwarp(); log.add(2);
  int want = a.k, above = 0;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    clear(s);
#pragma unroll 1
    for (int c = first; c < stop; ++c) {
      const Scores<Blocks> v = load<Blocks>(a, r, c, newest);
#pragma unroll
      for (int i = 0; i < kEach; ++i)
        if (c * kEach + i < n && (pass == 0 || v.of[i] >> 8 == high)) count(s, pass ? v.of[i] & 0xFF : v.of[i] >> 8);
    }
    __syncwarp(); log.add(3);
    reduce(s, s.own[pass]);
    log.add(4);
    if (parts > 1) {
      if (t < kBins && s.own[pass][t]) atomicAdd(histograms + pass * kBins + t, s.own[pass][t]);
      ds41_meeting::meet(word, parts, part == 0);
      if (t < kBins) {
        s.all[t] = histograms[pass * kBins + t];
        if (pass && part == 0) histograms[t] = 0;   // every part has read the first pass's
      }
      __syncthreads();
    }
    pick(s, parts > 1 ? s.all : s.own[pass], s.own[pass], want);
    want = s.left, above += s.above;
    if (pass == 0) high = s.digit;
    __syncthreads();
    log.add(5);
  }
  const uint32_t least_taken = high << 8 | uint32_t(s.digit);
  int greater = 0, equal = 0;                    // taken for sure, and tied, before this thread's
#pragma unroll 1
  for (int c = first; c < stop; ++c) {
    const Scores<Blocks> v = load<Blocks>(a, r, c, newest);
#pragma unroll
    for (int i = 0; i < kEach; ++i)
      if (c * kEach + i < n) greater += v.of[i] > least_taken, equal += v.of[i] == least_taken;
  }
  __syncwarp(); log.add(6);
  const bool some = greater | equal;
  scan(s, greater, equal);
  if (parts > 1) {
    int* const counts = a.counts + int64_t(r) * kMaxParts * 2;
    if (t == 0) counts[2 * part] = above, counts[2 * part + 1] = s.at;
    ds41_meeting::meet(word, parts, part == 0);
    if (part == 0 && t < kBins) histograms[kBins + t] = 0;
    if (t < 32) {
      int g = 0, e = 0;
      if (t < part) g = counts[2 * t], e = counts[2 * t + 1];
      g = warp_sum(g), e = warp_sum(e);
      if (t == 0) s.before[0] = g, s.before[1] = e;
    }
    __syncthreads();
    greater += s.before[0], equal += s.before[1];
  }
  log.add(7);
  if (!some) return;
#pragma unroll 1
  for (int c = first; c < stop; ++c) {
    const Scores<Blocks> v = load<Blocks>(a, r, c, newest);
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
      const int at = c * kEach + i;
      if (at >= n || v.of[i] < least_taken) continue;
      const bool more = v.of[i] > least_taken;
      if (more || equal < want) put(a, r, greater + min(equal, want), v.of[i], index(at));
      greater += more, equal += !more;
    }
  }
}

__global__ __launch_bounds__(kThreads, 2) void rank(RankArgs a) {
  Log log = log_of(); log.add(1);
  __shared__ Space s;
  int cta = blockIdx.x;
  const int first = a.rows * a.job[0].parts, j = cta >= first;
  if (j) cta -= first;
  // A row's first parts come first: the launch is not placed at once, and the rows of one part need no other.
  const int r = cta % a.rows, part = cta / a.rows;
  if (a.job[j].row.blocks) rank_row<true>(a.job[j], r, part, a.least, s, log);
  else rank_row<false>(a.job[j], r, part, a.least, s, log);
  __syncwarp(); log.add(9);
}

// ---- merge
struct Candidate {
  bool live;
  uint32_t score;
  int index;  // in its rank's share
};
__device__ __forceinline__ Candidate candidate(const Merge& a, int r, int list, int i, int live) {
  const int64_t at = list * a.list_stride + r * a.stride + i;
  Candidate c;
  if (a.pack == 32) {
    const uint2 v = *reinterpret_cast<const uint2*>(static_cast<const int64_t*>(a.lists) + at);
    c.score = v.y & 0xFFFF, c.index = int(v.x);
  } else {
    const uint32_t v = static_cast<const uint32_t*>(a.lists)[at];
    c.score = v >> 16, c.index = int(v & 0xFFFF);
  }
  c.live = i < live;
  return c;
}

__device__ __forceinline__ void merge_row(const Merge& a, int r, Space& s) {
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  int n = int(positions(a.row, r));
  if (a.row.blocks) n = (n + kChunk - 1) / kChunk;
  if (n <= a.k) {
    for (int i = t; i < a.k; i += kThreads) a.out[r * a.out_stride + i] = i < n ? i : -1;
    return;
  }
  constexpr int kPer = kThreads / kLists;        // threads of a list, whole warps
  static_assert(kPer % 32 == 0, "a list's threads are whole warps");
  const int list = t / kPer, each = a.columns / kPer, first = t % kPer * each;
  const int live = min(share(n, a.group, kLists, list), a.columns);
  const int stop = min(first + each, live);
  const int span = a.group * kLists, groups = (n + span - 1) / span;

  uint32_t high = 0;
  int want = a.k;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    clear(s);
#pragma unroll 1
    for (int i = first; i < stop; ++i) {
      const Candidate c = candidate(a, r, list, i, live);
      if (pass == 0 || c.score >> 8 == high) count(s, pass ? c.score & 0xFF : c.score >> 8);
    }
    reduce(s, s.own[pass]);
    pick(s, s.own[pass], s.own[pass], want);
    want = s.left;
    if (pass == 0) high = s.digit;
    __syncthreads();
  }
  const uint32_t least_taken = high << 8 | uint32_t(s.digit);

  // What each list takes from a run of kLists key blocks, two lists a word: greater << 8 | equal, at most a block's 64.
  uint32_t* const table = s.copies[0];
  for (int i = t; i < groups * 4; i += kThreads) table[i] = 0;
  __syncthreads();
  uint32_t mine = 0;                             // of this thread: greater << 16 | equal
#pragma unroll 1
  for (int i = first; i < stop; ++i) {
    const Candidate c = candidate(a, r, list, i, live);
    const int g = c.index / a.group;
    if (c.score < least_taken || unsigned(g) >= unsigned(groups)) continue;  // the lists come from other processes
    const bool more = c.score > least_taken;
    atomicAdd(table + g * 4 + list / 2, (more ? 256u : 1u) << (list % 2 * 16));
    mine += more ? 1u << 16 : 1u;
  }
  __syncthreads();
  // The table becomes, by run and list, what the other lists take before its key block there (greater << 16 | equal).
  constexpr int kRuns = kMaxGroups / kThreads;   // consecutive runs of a thread
  uint32_t taken[kRuns][4], before[kLists], sum[kLists];
#pragma unroll
  for (int q = 0; q < kRuns; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i) taken[q][i] = t * kRuns + q < groups ? table[(t * kRuns + q) * 4 + i] : 0u;
  const auto of = [&](int q, int l) {
    const uint32_t pair = taken[q][l / 2] >> (l % 2 * 16);
    return (pair & 0xFF00u) << 8 | (pair & 0xFFu);
  };
#pragma unroll
  for (int l = 0; l < kLists; ++l) {
    uint32_t x = 0;
#pragma unroll
    for (int q = 0; q < kRuns; ++q) x += of(q, l);
    sum[l] = x;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) {
      const uint32_t u = __shfl_up_sync(kAll, x, k);
      if (lane >= k) x += u;
    }
    before[l] = x - sum[l];
    sum[l] = x;
  }
  __syncthreads();                               // the table has been read
  if (lane == 31)
#pragma unroll
    for (int l = 0; l < kLists; ++l) s.own[0][warp * kLists + l] = int(sum[l]);
  __syncthreads();
#pragma unroll
  for (int l = 0; l < kLists; ++l)
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
      if (w < warp) before[l] += uint32_t(s.own[0][w * kLists + l]);
#pragma unroll
  for (int q = 0; q < kRuns; ++q) {
    uint32_t others = 0;                         // of all lists, before this run; then before a list's block in it
#pragma unroll
    for (int l = 0; l < kLists; ++l) others += before[l];
#pragma unroll
    for (int l = 0; l < kLists; ++l) {
      if (t * kRuns + q < groups) table[(t * kRuns + q) * kLists + l] = others - before[l];
      const uint32_t x = of(q, l);
      others += x, before[l] += x;
    }
  }
  // What this list takes before this thread's candidates.
  uint32_t own = mine;
#pragma unroll
  for (int k = 1; k < 32; k <<= 1) {
    const uint32_t u = __shfl_up_sync(kAll, own, k);
    if (lane >= k) own += u;
  }
  if (lane == 31) s.lists[warp] = int(own);
  __syncthreads();
  own -= mine;
#pragma unroll
  for (int w = 1; w < kPer / 32; ++w)
    if (warp % (kPer / 32) >= w) own += uint32_t(s.lists[warp - w]);
  if (!mine) return;
#pragma unroll 1
  for (int i = first; i < stop; ++i) {
    const Candidate c = candidate(a, r, list, i, live);
    const int g = c.index / a.group;
    if (c.score < least_taken || unsigned(g) >= unsigned(groups)) continue;
    const bool more = c.score > least_taken;
    const uint32_t ahead = table[g * kLists + list] + own;
    const int equal = int(ahead & 0xFFFF), slot = int(ahead >> 16) + min(equal, want);
    if ((more || equal < want) && slot < a.k)    // the bound, as above
      a.out[r * a.out_stride + slot] = (g * kLists + list) * a.group + c.index % a.group;
    own += more ? 1u << 16 : 1u;
  }
}

__global__ __launch_bounds__(kThreads, 1) void merge(MergeArgs a) {
  extern __shared__ __align__(16) unsigned char shared[];
  merge_row(a.job[blockIdx.x / a.rows], blockIdx.x % a.rows, *reinterpret_cast<Space*>(shared));
}

constexpr int64_t kHead = sizeof(Space) - sizeof(Space::copies);
}  // namespace

int64_t rank_shared_bytes() { return sizeof(Space); }
int64_t merge_shared_bytes(const MergeArgs& a) {
  int64_t most = sizeof(Space::copies);
  for (int j = 0; j < a.jobs; ++j) {
    const Merge& m = a.job[j];
    const int64_t n = m.row.blocks ? m.row.width / kChunk : m.row.width, groups = n / (m.group * kLists);
    most = most > groups * kLists * 4 ? most : groups * kLists * 4;
  }
  return kHead + most;
}

cudaError_t prepare() {
  return cudaFuncSetAttribute(merge, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kHead + kMaxGroups * kLists * 4));
}

cudaError_t launch(const RankArgs& a, cudaStream_t stream) {
  rank<<<a.rows * (a.job[0].parts + (a.jobs > 1 ? a.job[1].parts : 0)), kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}
cudaError_t launch(const MergeArgs& a, cudaStream_t stream) {
  merge<<<a.rows * a.jobs, kThreads, merge_shared_bytes(a), stream>>>(a);
  return cudaGetLastError();
}

}  // namespace ds41_index_select
TICKS(ds41_index_select)
