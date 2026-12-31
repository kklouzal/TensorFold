// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_query.cu (torch-free) for its bindings, ds41_query.cpp.
#pragma once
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
inline int64_t shared_bytes(int64_t mt) { return mt * (kRowStage > kStage ? kRowStage : kStage) * 128 * 16; }
constexpr int kIndexHeads = 4, kIndexDim = 128, kIndex = kIndexHeads * kIndexDim, kIndexTiles = kIndex / 32;
static_assert(kIndexTiles == kWide && kBlocks - kRowWide * kRowChunks == kRowChunks);
constexpr int kThreads = 256, kRegisters = 200;             // compiled: at most this many registers a thread
static_assert(kThreads == ds41_dense::kSpreadThreads && kGroups % kStage == 0);

struct Args {
  const __half* rows;       // [tokens][stride]: the attention's 5120 inputs
  int64_t stride;
  __half* low;              // [tokens][1280]: the query's unnormalized values, an output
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
};
// The window rows' unnormalized values [tokens][512], then the products of either projection, the rows' RMS factors and the
// products of the head weights and of the index query.
constexpr int64_t kValueFloats = int64_t(kMaxTokens) * kWindow / 2;
static_assert(kTiles * kChunks > kRowTiles * kRowChunks);
constexpr int64_t factor_floats(int64_t mt) { return kValueFloats + kTiles * kChunks * mt * 256; }
constexpr int64_t head_floats(int64_t mt) { return factor_floats(mt) + 2 * kMaxTokens; }
constexpr int64_t index_floats(int64_t mt) { return head_floats(mt) + kRowChunks * mt * 256; }
constexpr int64_t work_floats(int64_t mt) { return index_floats(mt) + kIndexTiles * kChunks * mt * 256; }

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
