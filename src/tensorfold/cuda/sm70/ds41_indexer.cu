// SPDX-License-Identifier: Apache-2.0
// The decode indexer of DeepSeek-V4.1 in one launch on SM70, TensorFold-owned: what index_shard.select_decode otherwise does
// in four, bit for bit. The ranks exchange the rows' queries, each scores an eighth of every row's keys for all 32 heads
// (ds41_index_scores.cuh), they exchange the scores, and each takes every row's k largest (ds41_index_select.cuh).
//
// At one stream each of those launches has a few us of work and more of start, end and cold machine code. Here a row has a few
// CTAs, its parts, all resident, and the same part does the same share of a row on every rank:
//
//   queries  part p sends lines l % parts == p of its rank's queries of the row, passes on the lines that this rank relays, and
//            reads all of them into shared memory; its first keys are loaded meanwhile
//   scores   a group is 64 slots of every rank: key block 8 g + rank, or of a pool its blocks 8 (8 g + i) + rank, i < 8. A row's
//            groups go to its parts in order. A part scores its rank's slots of its groups and sends them
//   select   it receives the other ranks' slots of its groups, so its shared memory holds a run of the row's scores in order;
//            the parts take the k largest together
//
// Rows of at most k keys have nothing to score. Lengths, pages and pools are read on the device.
//
// The exchange is one call of the communicator's gather over 128-byte lines (small_gather.cu, gather128_kernel): its mailbox,
// generation, routes and reuse ordering, which rests on every rank's receiving a line from every other in each call, as every
// part does here. A slot holds the rows' query lines, then the rows' score lines. The seven payload chunks of a line are the
// 16 bytes of threads 0..6 of its eight.
//
// Progress: all CTAs are resident together (the bindings check it) on every rank. A part sends before it waits, passes the
// lines of its NVLink neighbours on without waiting for relayed ones (a warp waits for one source), and meets its row's other
// parts after its last wait for a peer. Every part with groups comes to every meeting of its row, after an abort too.
#include "ds41_index_scores.cuh"
#include "ds41_index_select.cuh"
#include "ds41_indexer_launch.h"
#include "ds41_meeting.cuh"
#include "../small_gather_lines128.cuh"

namespace ds41_indexer {
namespace {

namespace scores = ds41_index_scores;
namespace selection = ds41_index_select;
using namespace tensorfold::small_gather;

constexpr int kWarps = kThreads / 32, kTile = 32;  // a tile: the keys that a warp scores at once
static_assert(kWarps == kRanks, "a warp receives one rank's lines");
static_assert(kRanks == scores::kWorld && kOwnHeads * kRanks == scores::kHeads && kGroup == scores::kKeys, "the ranks' shares");

struct Local {
  selection::Space<kThreads> select;
  union {
    scores::Queries queries;
    selection::Copies copies;
  };
};

struct Chunk {
  uint32_t of[kChunk];
};
struct Largest {
  uint32_t of[1];
};

// This lane's key of a tile.
struct Key {
  uint32_t word[16], exponents;
  bool inside;
};

__device__ __forceinline__ uint2 words(unsigned long long v) { return make_uint2(uint32_t(v), uint32_t(v >> 32)); }

// One line to every rank of `to`; its eight threads call it together.
__device__ __forceinline__ void send(const Gather128Params& p, uint32_t to, long long at, const ulonglong2& v) {
#pragma unroll
  for (int peer = 0; peer < kMaxWorld; ++peer)
    if (to >> peer & 1u) store16(p.box[peer] + at, v.x, v.y);
}

// Pool: the rows are their pools' blocks. Blocks: whole rows, which also publish their pool (a.blocks).
template <bool Pool, bool Blocks>
__global__ __launch_bounds__(kThreads, 2) void indexer(Args a) {
  extern __shared__ __align__(16) unsigned char memory[];
  Local& local = *reinterpret_cast<Local*>(memory);
  uint4* const held = reinterpret_cast<uint4*>(memory + sizeof(Local));  // the part's scores, a chunk each
  const Gather128Params& p = a.call;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, j = t & 7, quarter = lane >> 3;
  const int row = blockIdx.x % a.tokens, part = blockIdx.x / a.tokens;
  const uint64_t generation = next_generation(p.state);
  const long long parity = (long long)(generation & 1u) * p.world;
  const int source = p.order[warp];              // this rank, its NVLink sources, then the relayed ones
  const auto line = [&](int from, long long l) { return ((parity + from) * p.slot + l) * kLineBytes + j * 16; };
  ulonglong2 v[3];
  bool aborted = false;
  uint32_t released = 0u;

  // The queries: units of 16 bytes, 7 l + j in thread j < 7 of line l; the weights in thread 7 of line 0.
  constexpr int kUnits = kOwnHeads * scores::kDim / 8;
  const long long first_query = (long long)row * kQueryLines;
  if (warp == 0) {
    const auto* const own = reinterpret_cast<const unsigned long long*>(a.packed + (long long)row * kPacked);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int l = 4 * i + quarter, unit = kLineChunks * l + j;
      const bool full = j < kLineChunks && unit < kUnits;
      v[i].x = full ? own[2 * unit] : j == 7 && l == 0 ? own[2 * kUnits] : 0ull;
      v[i].y = full ? own[2 * unit + 1] : j == 7 ? generation : 0ull;
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int l = 4 * i + quarter;
      if (l < kQueryLines && l % a.parts == part) send(p, p.direct, line(source, first_query + l), v[i]);
    }
  }

  // The row: its n slots with scores, whole ones or its pool's, and this part's groups of them.
  const int64_t length = a.valid[row] ? min(max((a.positions[row] + 1) >> a.ratio_shift, int64_t(0)), a.width) : 0;
  const int32_t request = a.token_req[row];
  const int32_t* const pool = Pool ? a.pool + row * a.pool_stride : nullptr;
  const int visible = int((length + kChunk - 1) / kChunk);                    // blocks of 8 keys
  const int n = Pool && visible > a.pool_columns ? (a.pool_columns - 1) * kChunk + int(length - 1) % kChunk + 1 : int(length);
  const int all = n > a.k ? (n + kRanks * kGroup - 1) / (kRanks * kGroup) : 0;
  const int parts = all ? parts_of(all, a.parts, a.least) : 0, each = all ? each_of(all, parts) : 0;
  const int groups = max(min(each, all - part * each), 0);
  const int32_t* const pages = a.table + request * a.table_stride;
  const scores::Lane at = scores::fragment();
  const auto word_at = [&](const uint4* from, int i) {
    const uint32_t* const at_word = reinterpret_cast<const uint32_t*>(from) + i;
    return a.drop ? __ldcs(at_word) : *at_word;
  };
  const auto load = [&](int tile) {
    const int slot = part * each * kGroup + tile * kTile + at.bkey;
    int64_t key;
    Key x;
    if (Pool) {
      const int64_t block = pool[slot / kChunk * kRanks + p.rank];
      key = block * kChunk + slot % kChunk, x.inside = block >= 0 && key < length;
    } else {
      key = (int64_t(slot / kGroup) * kRanks + p.rank) * kGroup + slot % kGroup, x.inside = key < length;
    }
    const int64_t page = x.inside && request >= 0 ? pages[key >> a.row_shift] : -1;
    x.inside = page >= 0;
    const uint4* const from = reinterpret_cast<const uint4*>(
        a.cache + page * a.page_bytes + a.offset + (int(key) & ((1 << a.row_shift) - 1)) * scores::kRowBytes);
#pragma unroll
    for (int i = 0; i < 16; ++i) x.word[i] = x.inside ? word_at(from, i) : 0u;
    x.exponents = x.inside ? word_at(from, 16) : 0x7f7f7f7fu;
    return x;
  };
  Key key = {};
  if (warp < 2 * groups) key = load(warp);

  if (warp) {
    const unsigned char* const box = p.box[p.rank];
    const unsigned char* const from[3] = {box + line(source, first_query + quarter), box + line(source, first_query + 4 + quarter),
                                          quarter < kQueryLines - 8 ? box + line(source, first_query + 8 + quarter) : nullptr};
    aborted = !take_lines<3>(from, v, j == 7, generation, p.abort, p.rank, source);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int l = 4 * i + quarter;
      if (aborted || l >= kQueryLines) continue;
      if (l % a.parts == part) send(p, p.forward[l % kSplit][source], line(source, first_query + l), v[i]);
      if (j == 7) released |= release_line(from[i]);
    }
  }
  int subnormal = 0;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int l = 4 * i + quarter, unit = kLineChunks * l + j;
    if (j < kLineChunks && unit < kUnits)
      subnormal |= scores::stage_word(local.queries, source * kOwnHeads + unit / 16, unit % 16, words(v[i].x), words(v[i].y));
  }
  if (j == 7 && quarter == 0)
#pragma unroll
    for (int h = 0; h < kOwnHeads; ++h) {
      const uint32_t w = uint32_t(v[0].x >> 16 * h) & 0xFFFFu;
      local.queries.w[source * kOwnHeads + h] = w | w << 16;
    }
  // An abort (the teardown of the communicator: outputs undefined, no later call) may end the waits of one part of a row and
  // not another's, which would then wait for it without end. So an aborted part leaves out the rest of the exchange only.
  aborted = __syncthreads_or(aborted);

  // Chunk q of a rank's slots of this part, in `held`.
  const auto place = [&](int q, int rank) { return Pool ? q * kRanks + rank : (q / 8 * kRanks + rank) * 8 + q % 8; };
  if (groups && !aborted) {
    const bool lifted = scores::lift_groups<kThreads>(local.queries, subnormal);
#pragma unroll 1
    for (int tile = warp; tile < 2 * groups; tile += kWarps) {
      if (tile != warp) key = load(tile);
      const uint32_t exponents[1] = {key.exponents};
      const auto word = [&](int, int, int i) {   // in order: the next group's words move up behind a group's last
        const uint32_t w = key.word[i];
        if (i == 3)
#pragma unroll
          for (int k = 0; k < 12; ++k) key.word[k] = key.word[k + 4];
        return w;
      };
      scores::score_tiles<1>(local.queries, lifted, at, exponents, word, [&](int, half score) {
        const bool some = !Pool || __shfl_sync(0xffffffffu, int(key.inside), at.final_lane);
        if (!some || request < 0) score = __ushort_as_half(scores::kMinusInf);
        const int slot = tile * kTile + at.final_key;
        reinterpret_cast<half*>(held + place(slot / kChunk, p.rank))[slot % kChunk] = score;
      });
    }
    __syncthreads();

    const int chunks = groups * (kGroup / kChunk), lines = lines_of(groups);
    const long long first_score = (long long)a.tokens * kQueryLines + (long long)row * a.row_lines + part * lines_of(each);
#pragma unroll 1
    for (int u = warp; u * 4 < lines; u += kWarps) {
      const int l = 4 * u + quarter, q = kLineChunks * l + j;
      ulonglong2 x = make_ulonglong2(0ull, j == 7 ? generation : 0ull);
      if (j < kLineChunks && q < chunks) x = *reinterpret_cast<const ulonglong2*>(held + place(q, p.rank));
      if (l < lines) send(p, p.direct, line(p.rank, first_score + l), x);
    }
    if (warp)
#pragma unroll 1
      for (int begin = 0; begin < lines && !aborted; begin += 8) {
        const unsigned char* from[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int l = begin + 4 * i + quarter;
          from[i] = l < lines ? p.box[p.rank] + line(source, first_score + l) : nullptr;
        }
        ulonglong2 x[2];
        aborted = !take_lines<2>(from, x, j == 7, generation, p.abort, p.rank, source);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int l = begin + 4 * i + quarter, q = kLineChunks * l + j;
          if (aborted || l >= lines) continue;
          send(p, p.forward[l % kSplit][source], line(source, first_score + l), x[i]);
          if (j < kLineChunks && q < chunks) *reinterpret_cast<ulonglong2*>(held + place(q, source)) = x[i];
          if (j == 7) released |= release_line(from[i]);
        }
      }
    aborted = __syncthreads_or(aborted);
  }

  int32_t* const out = a.out + row * a.out_stride;
  const auto index = [&](int chunk) { return Pool ? pool[chunk] * kChunk : chunk * kChunk; };
  const int begin = part * each * kRanks * (kGroup / kChunk), end = min(begin + groups * kRanks * (kGroup / kChunk), (n + kChunk - 1) / kChunk);
  const int mine = (groups * kRanks * (kGroup / kChunk) + kThreads - 1) / kThreads, first = begin + t * mine, stop = min(first + mine, end);
  const selection::Shared shared{a.histograms + row * 2 * selection::kBins, a.counts + row * selection::kMaxParts * 2, a.words + row};
  const auto chunk = [&](int c) {
    const uint4 x = held[c - begin];
    const uint32_t w[4] = {x.x, x.y, x.z, x.w};
    Chunk y;
#pragma unroll
    for (int i = 0; i < kChunk; ++i) y.of[i] = selection::ordered(i & 1 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFFu);
    return y;
  };
  if (all == 0) {
    if (part == 0)
      for (int i = t; i < a.k; i += kThreads) out[i] = i < n ? index(i / kChunk) + i % kChunk : -1;
  } else if (groups) {
    selection::select<kThreads, kChunk>(local.select, local.copies, shared, a.k, n, part, parts, first, stop, chunk,
                                        [&](int slot, int c, int i, uint32_t) { out[slot] = index(c) + i; });
  }
  if constexpr (Blocks) {                                // whole rows only: the blocks' largest scores, the newest block first of all
    int32_t* const to = a.blocks + row * a.blocks_stride;
    if (visible <= a.block_columns) {
      if (part == 0)
        for (int i = t; i < a.block_columns; i += kThreads) to[i] = i < visible ? i : -1;
    } else if (groups) {
      __syncthreads();
      selection::select<kThreads, 1>(
          local.select, local.copies, shared, a.block_columns, visible, part, parts, first, stop,
          [&](int c) {
            const Chunk x = chunk(c);
            Largest y = {x.of[0]};
#pragma unroll
            for (int i = 1; i < kChunk; ++i) y.of[0] = max(y.of[0], x.of[i]);
            if (c == visible - 1) y.of[0] = selection::kInfinity;
            return y;
          },
          [&](int slot, int c, int, uint32_t) { to[slot] = c; });
    }
  }
  if (a.tokens < 0) *reinterpret_cast<volatile uint32_t*>(p.box[p.rank]) = released;  // never: it keeps the loads

  // The call's end: every block read the generation before it takes its ticket.
  __syncthreads();
  if (t == 0 && !aborted && ds41_meeting::add_acq_rel(reinterpret_cast<uint32_t*>(p.state + 1), 1u) == gridDim.x - 1) {
    p.state[1] = 0u;
    p.state[0] = generation;
  }
}

}  // namespace

int64_t shared_bytes(int groups, int parts, int least) {
  const int held = each_of(groups, parts) > least ? each_of(groups, parts) : least;
  return int64_t(sizeof(Local)) + int64_t(held) * kRanks * kGroup * int64_t(sizeof(half));
}

cudaError_t prepare() {
  constexpr auto kMost = cudaFuncAttributeMaxDynamicSharedMemorySize;
  if (const cudaError_t e = cudaFuncSetAttribute(indexer<false, false>, kMost, kMostShared)) return e;
  if (const cudaError_t e = cudaFuncSetAttribute(indexer<false, true>, kMost, kMostShared)) return e;
  return cudaFuncSetAttribute(indexer<true, false>, kMost, kMostShared);
}

cudaError_t launch(const Args& a, int64_t shared, cudaStream_t stream) {
  if (a.pool)
    indexer<true, false><<<a.tokens * a.parts, kThreads, shared, stream>>>(a);
  else if (a.blocks)
    indexer<false, true><<<a.tokens * a.parts, kThreads, shared, stream>>>(a);
  else
    indexer<false, false><<<a.tokens * a.parts, kThreads, shared, stream>>>(a);
  return cudaGetLastError();
}

}  // namespace ds41_indexer
