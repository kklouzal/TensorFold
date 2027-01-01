// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_draft_tokens.cu (torch-free) for its bindings, ds41_draft_tokens.cpp.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace ds41_draft_tokens {

constexpr int kHidden = 5120, kStreams = 4, kRank = 256, kVocab = 16160, kBlock = 5;  // kVocab: this rank's rows
constexpr int kMaxRequests = 16, kMaxWorld = 8, kHalf = kMaxWorld / 2;
constexpr int kThreads = 512, kWarps = kThreads / 32, kWarpRows = 13;
constexpr int kRows = kWarps * kWarpRows;                          // vocabulary rows of a worker CTA
constexpr int kWorkers = (kVocab + kRows - 1) / kRows, kBlocks = kWorkers + 1;  // the last CTA leads
constexpr int kColumns = 32, kChunks = kHidden / kColumns;         // confidence sums: columns per partial
constexpr int kSums = 22;                                          // the partial sums of a row that ds41_hc_quarter probed
constexpr int kRegisters = 128, kSharedBytes = 23680;              // a thread's registers, a CTA's shared memory (compiled)

// Mailbox of 16-byte lines: per parity, for every step the requests' lines of each half-member and of the partner, then
// the confidence lines; then the generation.
constexpr int kConfidenceLines = (kBlock + 1) / 2;
constexpr int kStepLines = (kHalf + 1) * kMaxRequests;
constexpr int kParityLines = kBlock * kStepLines + kConfidenceLines * kMaxRequests;
constexpr int64_t kMailboxLines = 2 * kParityLines + 1;

struct Args {
  const float* base;            // [requests * 5][stride]: this rank's logits, its kVocab rows
  int64_t base_stride;
  const uint16_t* weight;       // [kVocab][256] BF16
  const uint16_t* embed;        // [vocabulary][256] BF16
  const int64_t* anchors;       // [requests]
  const int64_t* seeds;         // [requests]; null: every request takes the maximum
  const double* inverse;        // [requests] > 0: the keyed Gumbel maximum of logits * inverse
  const int64_t* positions;     // [requests]
  int64_t* tokens;              // [requests][token_stride], steps written
  int64_t token_stride;
  const float* residual;        // [requests * 5][4][5120]
  const float* pre;             // [requests * 5][4]
  const float* confidence;      // [5120 + 256]
  const float* sums;            // [requests * 5][kSums] instead of residual and pre: partial sums of the weighted rows
  float* confidences;           // [requests][steps]; null: none
  float* steady;                // null, or [requests][steps]: the same with the anchor's embedding at every step (no draft's)
  float* scores;                // null, or [requests * 5][kVocab]: a sampled request's scores without their noise
  const int64_t* flags;         // null, or [requests]: not 0, its drafts are tested by rejection: noise of their own, scores kept
  const int64_t* slots;         // [requests], read with copies only
  const int64_t* copies;        // null, or [slots][copies_stride]: the position of a staged copy's first token, its tokens (-1 past them)
  int64_t copies_stride;
  float bonus;                  // added to the score of the copy's next token while a flagged request's drafts follow the copy
  float sharpen;                // > 0: a factor on a flagged request's inverse temperature
  float* best;                  // [kWorkers][16] pairs (value, id) and [kBlock * 16][kChunks] partial sums: scratch
  int* words;                   // [2 + 2 * 16]: arrivals, unused, the requests' (token and step, generation) pairs
  uint4* box[kMaxWorld];        // mailboxes: this rank's, its half's and its partner's
  const volatile int* abort;
  int64_t first;                // this rank's first vocabulary row
  int requests, steps, rank, world;
};
constexpr int64_t kScratchFloats = kWorkers * kMaxRequests * 2 + kBlock * kMaxRequests * kChunks;
constexpr int64_t kWords = 2 + 2 * kMaxRequests;

cudaError_t launch(const Args& args, cudaStream_t stream);

}  // namespace ds41_draft_tokens
