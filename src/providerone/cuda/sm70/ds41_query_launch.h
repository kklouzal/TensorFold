// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_query.cu (torch-free) for its bindings, ds41_query.cpp.
#pragma once
#include "../small_gather_launch.h"
#include "ds41_dense_launch.h"

namespace ds41_query {

constexpr int kHidden = 5120, kLow = 1280, kWindow = 512, kHeads = 8, kDim = 512, kOut = kHeads * kDim, kHalfGroup = 64;
constexpr int kRowBytes = kWindow + kWindow / kHalfGroup * 2;  // a packed window row: 8-bit codes, then FP16 scales
constexpr int kRing = 128;                                     // positions a slot's ring keeps
constexpr int kTiles = kOut / 32, kGroups = kLow / 128, kMaxTokens = 64;
constexpr int kStage = 2, kChunks = kGroups / kStage;       // wq_b: K-groups a CTA, chunks of K
constexpr int kWide = kTiles / ds41_dense::kSpreadTiles, kBlocks = kWide * kChunks;
constexpr int kLowTiles = kLow / 32, kRowTiles = (kLow + kWindow) / 32, kRowGroups = kHidden / 128;    // qa_kv, likewise
constexpr int kRowStage = 4, kRowChunks = kRowGroups / kRowStage, kRowWide = kRowTiles / ds41_dense::kSpreadTiles;
static_assert(kRowGroups % kRowStage == 0 && kRowTiles % ds41_dense::kSpreadTiles == 0 && kRowWide * kRowChunks <= kBlocks);

// A row's low and kv make 224 eights of columns (low's 160 first), what a thread stores of a 128-byte line; seven and the
// call's generation fill it. They are four shares, a quarter of either projection's tiles each, in 8 lines: a half's four
// GPUs compute a share each, a GPU by itself all of them.
constexpr int kShares = 4, kLowShare = kLowTiles / kShares, kShareTiles = kRowTiles / kShares, kValueShare = kShareTiles - kLowShare;
constexpr int kLowEights = kLow / 8, kShareEights = 4 * kShareTiles, kLineEights = 7, kShareLines = kShareEights / kLineEights;
constexpr int kRowLines = kShares * kShareLines;
constexpr int kLineBytes = providerone::small_gather::kLineBytes, kMailLines = kMaxTokens * kRowLines;    // of a parity
static_assert(kLowTiles % kShares == 0 && kRowTiles % kShares == 0 && kShareEights % kLineEights == 0 &&
              (kShareLines & (kShareLines - 1)) == 0);
// Eight e of a row in the order of the shares, whose tiles are low's and then kv's.
__host__ __device__ constexpr int shared_eight(int e) {
  const int k = e - kLowEights;
  return k < 0 ? e / (4 * kLowShare) * kShareEights + e % (4 * kLowShare)
               : k / (4 * kValueShare) * kShareEights + 4 * kLowShare + k % (4 * kValueShare);
}
// Its 16 bytes in the mailbox: the eights are in this order, but a line's last 16 bytes end with the generation.
__host__ __device__ constexpr int64_t eight_at(int parity, int token, int shared) {
  return (int64_t(parity * kMaxTokens + token) * (kRowLines * (kLineEights + 1)) + shared + shared / kLineEights) * 16;
}
// One of 8 of the 32 low eights that chunk c of wq_b's columns takes: together they are in every line that has one of them.
__host__ __device__ constexpr int chunk_probe(int c, int i) { return c * (kStage * 16) + i * (kStage * 16 - 1) / 7; }
constexpr bool every_line_is_probed() {
  for (int c = 0; c < kChunks; ++c)
    for (int e = 0; e < kStage * 16; ++e) {
      bool found = false;
      for (int i = 0; i < 8; ++i)
        found = found || shared_eight(chunk_probe(c, i)) / kLineEights == shared_eight(c * kStage * 16 + e) / kLineEights;
      if (!found) return false;
    }
  return true;
}
static_assert(every_line_is_probed(), "a chunk of low could be read before it is there");

inline int64_t shared_bytes(int64_t mt) { return mt * (kRowStage > kStage ? kRowStage : kStage) * 128 * 16; }
constexpr int kIndexHeads = 4, kIndexDim = 128, kIndex = kIndexHeads * kIndexDim, kIndexTiles = kIndex / 32;
static_assert(kIndexTiles == kWide && kBlocks - kRowWide * kRowChunks == kRowChunks);
constexpr int kThreads = 256, kRegisters = 200;             // compiled: at most this many registers a thread
static_assert(kThreads == ds41_dense::kSpreadThreads && kGroups % kStage == 0);

struct Args {
  const __half* rows;       // [tokens][stride]: the attention's 5120 inputs
  int64_t stride;
  const float* low_weight;  // [1280]: the RMS weight over low_scale (at most 1 in magnitude)
  const float* kv_weight;   // [512]: the RMS weight
  float low_scale, eps;
  const int64_t* positions; // [tokens]
  const bool* valid;        // [tokens]: a dead token's outputs are those of zeros
  const float* rope;        // [tokens][64]: the cosines and sines of each token's RoPE (RopeArgs::out)
  __half* query;            // [tokens][8][512]
  uint8_t* window;          // [tokens][kRowBytes]
  uint8_t* ring;            // null, or [slots + 1][kRing][kRowBytes]: valid tokens' window rows also go to their request's
  const int* slot;          // [tokens]; the last slot, the scratch one, is not written
  int slots;
  float* work;              // work_floats(mt), 16-byte aligned
  uint64_t* meeting;        // ds41_meeting.cuh
  int* status;              // [2]: error bits, first layer (rotorquant_q4.cu)
  int tokens, layer;
  // An indexer layer's (else null): this rank's index query projection [kIndex][kLow] and head weights [kIndexHeads][kHidden],
  // and each token's index query and head weights, [tokens][kIndex + kIndexHeads].
  const __half* index_weight;
  const __half* head_weight;
  __half* index;
  // The mailbox that holds the rows' low and kv, kMailLines lines a parity, and the ranks that share their products (4, 2 or 1):
  // this one has the 1 << share_log shares from first_share on.
  providerone::small_gather::Half128Params call;
  int first_share, share_log;
};
// The products of either projection, then the rows' RMS factors and the products of the head weights and of the index query.
static_assert(kTiles * kChunks > kRowTiles * kRowChunks);
constexpr int64_t factor_floats(int64_t mt) { return kTiles * kChunks * mt * 256; }
constexpr int64_t head_floats(int64_t mt) { return factor_floats(mt) + 2 * kMaxTokens; }
constexpr int64_t index_floats(int64_t mt) { return head_floats(mt) + kRowChunks * mt * 256; }
constexpr int64_t work_floats(int64_t mt) { return index_floats(mt) + kIndexTiles * kChunks * mt * 256; }

// The mailbox of a rank by itself: both parities, the generation and an abort flag that stays 0.
constexpr int64_t kOwnMailBytes = 2 * int64_t(kMailLines) * kLineBytes + 2 * sizeof(uint64_t);

// 1 <= tokens <= 8 mt, mt 1, 2, 3, 4, 6 or 8. Planes (their outs are unused): qa [1280][5120], kv [512][5120], wq_b
// [4096][1280], each Q5_K or Q8_0. kUnsupported: no instance; kAttribute: its shared memory was refused.
cudaError_t launch(const Args& args, const ds41_dense::Segment& qa, const ds41_dense::Segment& kv,
                   const ds41_dense::Segment& wq_b, int mt, cudaStream_t stream, ds41_dense::Rows& outcome);

// The RoPE cosines and sines of 1 to kMaxTokens positions by two tables: every layer of a frame turns its rows by the same.
struct RopeArgs {
  const float* table[2];    // [length + 1][64]: cosines, sines and, last, angular rates
  int64_t length[2];
  const int64_t* positions; // [tokens]
  float* out;               // [2][tokens][64]
  int tokens;
};
cudaError_t rope_launch(const RopeArgs& args, cudaStream_t stream);

// The prompt's window rows [rows][kRowBytes] of normalized, turned values [rows][512], FP16 or FP32: the codes of
// ds41_row_ops.cuh, encode_window, as the launch above writes them. A dead row's are those of zeros, and it is not read.
struct PackArgs {
  const void* values;       // FP16: 4-byte aligned
  const bool* valid;        // [rows]
  uint8_t* out;
  int* status;              // Args::status
  int rows, layer;
};
cudaError_t pack_launch(const PackArgs& args, bool half, cudaStream_t stream);

}  // namespace ds41_query
