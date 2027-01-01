// Host <-> device interface of the small all-gather / all-reduce kernels (small_gather.cu: protocol,
// mailbox layouts and progress argument; small_gather.cpp: the SmallGather communicator that fills these
// parameter blocks). Torch-free so the kernel translation unit compiles without Torch headers.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace providerone::small_gather {

constexpr int kMaxWorld = 8;
constexpr int kThreads = 256;
constexpr int kSplit = 4;  // relayed lines are assigned to relays by line index % kSplit
// Per-rank payload ceiling: at 256 KiB the measured in-graph latency already
// equals NCCL's on 8x V100-SXM2 and NCCL is faster beyond (README), so larger
// mailboxes would only cost memory (4 * world * capacity bytes per rank).
constexpr long long kMaxCapacityBytes = 256 * 1024;
constexpr long long kMaxBulkBytes = 8ll << 20;  // per-rank FP32 partial ceiling of the bulk all-reduce
// Chunks per call: on 8x V100-SXM2 (in-graph, [rows, 2560]) 4-5 chunks were fastest at 40-120 rows
// (120 rows: 2/5/10/20 chunks 86/73/82/104 us; 40 rows: 2/4/7 chunks 44/42/52 us).
constexpr int kMaxBulkChunks = 4;

struct Params {
  const unsigned char* send;
  unsigned char* recv;
  long long bytes;
  long long lines;
  long long capacity;  // lines per (parity, source) slot
  uint4* mailbox[kMaxWorld];  // mapped base of every destination written or read
  uint32_t* state;            // [0] last generation, [1] block completion ticket
  const volatile int* abort;  // mapped host flag; nonzero ends spinning on teardown
  uint32_t forward[kSplit][kMaxWorld];  // [line % kSplit][source]: destinations this rank relays to
  uint32_t direct;              // destinations of this rank's own lines
  int order[kMaxWorld];         // source handled by each block row
  int rank;
  int world;
};

// small_allreduce_kernel's parameters (layout: small_gather.cu).
struct ReduceParams {
  Params base;
  const float* send;
  void* recv;                    // FP16 [rows, dims] sums, or FP32 when f32
  bool f32;                      // phase-2 lines carry two FP32 sums (L lines) instead of four FP16 (L / 2)
  int rows, dims, slice;
  long long lines;               // L
  int neighbours_max;            // nb: transit regions per slot
  int via[kSplit][kMaxWorld];    // relay of this rank's lines to non-neighbour owner j (-1: direct)
  int ordinal[kMaxWorld][kMaxWorld];  // [source][destination] transit region index, -1 for neighbours
  int far[kMaxWorld][kMaxWorld];      // [source][region] destination of that transit region, -1 unused
};

// hier_allreduce_kernel's parameters (layout: small_gather.cu).
struct HierParams {
  Params base;
  const void* send;      // FP32 [rows, dims] partials, or with an addend FP16 rows a
  const __half* addend;  // non-null: FP16 [rows, dims] rows b; the partials are a.float() + b.float()
  void* recv;            // FP16 [rows, dims] sums, or FP32 when f32
  bool f32;
  int dims, part;        // part = dims / (world / 2): the columns one half-member reduces
  long long lines;       // L = rows * part / 2
};

// hier128_kernel's parameters (layout: small_gather.cu).
constexpr int kLineBytes = 128, kPairColumns = 60, kUnitPairs = 4;  // a warp's unit: 4 pairs of 128-byte lines
constexpr int kTerms = 6;          // the FP16 rows a weighted send sums into each row
struct Hier128Params {
  const void* send;                // FP32 [rows, dims] partials, or with an addend FP16 rows (as HierParams)
  const float* weights;            // null, or [rows, kTerms]: send is FP16 [rows * kTerms, dims], and row t's partial the
                                   // FP32 sum of its rows with a nonzero weight, then the addend (FP16 sums only)
  const __half* addend;            // non-null: send and addend are FP16 rows whose FP32 sums are the partials
  void* recv;                      // FP16 [rows, dims] sums, or FP32 (hier128_kernel<true>); null: they stay in stage 3's
                                   // lines (sum_unit's kLand false)
  unsigned char* box[kMaxWorld];   // 128-byte-line mailbox of this rank, its half-members and its partner
  uint64_t* state;                 // [0] last generation of this mailbox, [1] block completion ticket
  const volatile int* abort;
  long long slot;                  // lines of one stage-1 or stage-2 slot; a stage-3 slot has slot / 2
  long long units;
  int dims, part, row_pairs;       // part = dims / (world / 2), row_pairs = ceil(part / kPairColumns)
  long long pairs;                 // rows * row_pairs
  int rank, world;
};

// Its mailbox's lines: two parities of stage-1, -2 and -3 slots, and behind them, for sm70/ds41_hc_quarter.cu, kRowSlots slots for
// each half-member of a line a row: two parities with a generation of their own in state[2], and one of the sum's generations.
constexpr int kRowSlots = 3;
constexpr long long hier128_lines(int half, long long slot) { return 2 * ((half + 1) * slot + half * (slot / 2)); }
constexpr long long hier128_row_lines(long long slot, int row_pairs) { return slot / (2 * row_pairs); }

// gather128_kernel's parameters (layout: small_gather.cu).
constexpr int kLinePayload = 120, kMaxGatherRows = kThreads;
struct Gather128Params {
  const unsigned char* send;       // [rows][row_bytes]
  unsigned char* recv;             // [world][rows][row_bytes]
  const int* used;                 // null: whole rows; else the bytes at the start of row r that every rank sends of it
  unsigned char* box[kMaxWorld];   // the mapped mailbox of every destination written or read
  uint64_t* state;                 // [0] last generation of this mailbox, [1] block completion ticket
  const volatile int* abort;
  long long slot;                  // lines of a (parity, source) slot
  int rows, row_bytes;             // multiples of 8 bytes, as send, recv and used[]
  int rank, world;
  uint32_t direct;                 // as Params
  uint32_t forward[kSplit][kMaxWorld];
  int order[kMaxWorld];
};

// A mailbox of 128-byte lines among the half-members alone (sm70/ds41_query.cu, whose header has its ordering): two parities
// of `slot` lines, each line written by one member, the same one in every member's mailbox.
struct Half128Params {
  unsigned char* box[kMaxWorld / 2];  // the mapped mailbox of every half-member, this rank's own too
  uint64_t* state;                    // [0] last generation of this mailbox
  const volatile int* abort;
  long long slot;
  int member, members, rank;          // this rank's place in its half, the half's ranks, this rank
};

// bulk_allreduce_kernel<F32>'s parameters (layout: small_gather.cu).
struct BulkParams {
  const float* send;
  __half* recv;            // FP16 [rows, dims] (FP32 for bulk_allreduce_kernel<true>)
  unsigned char* box[kMaxWorld];  // bulk mailbox base of every mapped rank (own included)
  uint32_t* state;
  const volatile int* abort;
  long long s1, s2;        // phase-1 / phase-2 slot strides (bytes)
  long long parity_bytes;  // data bytes of one parity
  long long flags;         // byte offset of the flag array
  int rows, dims, slice, chunk_rows, chunks;
  int regions;
  int rank, world;
  uint32_t direct;
  uint32_t forward[kSplit][kMaxWorld];
  int via[kSplit][kMaxWorld];
  int ordinal[kMaxWorld][kMaxWorld];
  int far[kMaxWorld][kMaxWorld];
  int order[kMaxWorld];
};

enum class Kernel { kGather, kAllreduce, kHier, kHier128, kHier128F32, kHier128Terms, kHier16, kHier16Pair, kBulk, kBulkF32, kGather128 };

// cudaOccupancyMaxActiveBlocksPerMultiprocessor of `kernel` at kThreads threads, no dynamic shared memory.
cudaError_t occupancy(Kernel kernel, int* per_sm);
// One launch on `stream` of a grid (blocks, rows) of kThreads threads; returns cudaGetLastError().
cudaError_t launch_gather(const Params& p, unsigned blocks, unsigned rows, cudaStream_t stream);
cudaError_t launch_allreduce(const ReduceParams& q, unsigned blocks, unsigned rows, cudaStream_t stream);
// One launch of hier_allreduce_kernel, a grid (blocks, 1) of kThreads threads.
cudaError_t launch_hier(const HierParams& q, unsigned blocks, cudaStream_t stream);
// One launch of hier128_kernel<f32>, a grid (blocks, 1) of kThreads threads.
cudaError_t launch_hier128(const Hier128Params& q, bool f32, unsigned blocks, cudaStream_t stream);
// One launch of hier16_kernel, a grid (blocks, 1) of kThreads threads; scale: a power of two.
cudaError_t launch_hier16(const Hier128Params& q, float scale, unsigned blocks, cudaStream_t stream);
// One launch of gather128_kernel, a grid (blocks, world) of kThreads threads.
cudaError_t launch_gather128(const Gather128Params& p, unsigned blocks, cudaStream_t stream);
// f32: bulk_allreduce_kernel<true> (FP32 sums), otherwise bulk_allreduce_kernel<false> (FP16 sums).
cudaError_t launch_bulk(const BulkParams& q, bool f32, unsigned blocks, unsigned rows, cudaStream_t stream);

}  // namespace providerone::small_gather
