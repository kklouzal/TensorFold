// SPDX-License-Identifier: Apache-2.0
// Launch contract of ds41_reject.cu: rejection sampling of DSpark's verified drafts.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ds41_reject {

constexpr int kThreads = 256, kParts = 8;   // a row's CTAs
constexpr int kMaxLanes = 16, kMaxBlock = 32, kMaxWorld = 16;
constexpr int kKeyRows = 16;                // of a block-verified lane's draws: position * kKeyRows + row, of at most 1 + the head's drafts
constexpr int kTerms = 4;                   // a row's FP64 terms on a rank: sum exp p, sum exp q, exp p(draft), exp q(draft)
constexpr int kPacketWords = 3;             // as ds41_round
constexpr int kBlockFlag = 2;               // a lane's flag: its head drafts are verified as one block, not one by one
constexpr int kBlockToken = 1 << 20;        // as ds41_round: added to the token a block's row picked; "not here" is -1

struct Args {
  const float* logits;       // [rows, width]: the verify rows' logits of this rank's tokens
  const float* scores;       // [lanes * head, width]: the drafter's logits * inverse temperature that drew the drafts
  const int* token_req;      // [rows]: a verify row's lane
  const int* first;          // [lanes + 1]: a lane's first verify row
  const int64_t* positions;  // [rows]
  const int64_t* noise;      // [2, lanes]: keyed seeds, inverse temperatures (FP64 bits)
  const int64_t* flags;      // [lanes]: 1: the lane's drafts are tested one by one; kBlockFlag: as one block; 0: not
  const int64_t* drafts;     // [lanes, block - 1]: the verified drafts, -1 none
  double* terms;             // [rows, kTerms], this rank's (terms launch)
  const double* gathered;    // [world, rows, kTerms] (draw launch)
  float* packet;             // this rank's ds41_round packet, whose keyed draws the tested rows replace (draw launch)
  double* found;             // [rows, kParts, 2] scratch
  int* arrived;              // [rows], zero between launches
  int rows, lanes, block, width, first_id, head, world;
};

cudaError_t terms(const Args& a, cudaStream_t stream);
cudaError_t draw(const Args& a, cudaStream_t stream);

// The passive record (ds41_reject.Recorder), launched only where it is switched on.
constexpr int kFactors = 5;                 // inverse factors of the drafter's temperature, the first one 1
constexpr int kBonuses = 3;                 // bonuses on the score of a staged copy's token, besides none
constexpr int kTempered = kFactors - 1 + 2; // a row's further terms: sum exp(factor q) of each other factor, exp p(copy), exp q(copy)
constexpr int kDrafts = 5, kBins = 16;      // the head's drafts; bins of half a logit, from below -2.5 to above 4.5
constexpr int kGroups = 32;                 // of replies, by the hash of their seed
// A group's sums for frames of one lane, then of more. In each, by draft position:
// [rule: one by one, block][position][kLawSums]: rows, then the expected kept drafts under each factor
// [position][bin][3]: the chance that the drafts before were kept, that times the confidence, that times the true chance
// [position][kCopySums]: rows of lanes that followed a copy at their anchor, the expected kept drafts without and with each
//   bonus; rows whose drafts so far are the copy's, their p and q of its next token, and the chance that the copy's tokens up to
//   there are drafted and kept, without and with each bonus
constexpr int kLawSums = 1 + kFactors, kCopySums = 1 + (kBonuses + 1) + 3 + (kBonuses + 1);
constexpr int kBinsAt = 2 * kDrafts * kLawSums, kCopyAt = kBinsAt + kDrafts * kBins * 3;
constexpr int kSums = kCopyAt + kDrafts * kCopySums;

struct Record {
  Args a;                    // as the terms and draw launches of the same frame
  const float* confidence;   // [lanes, kDrafts]: logits
  const int64_t* anchors;    // [lanes]
  const int64_t* slots;      // [lanes]
  const int64_t* copies;     // [slots, copies_stride]: the position of a staged copy's first token, its tokens (-1 past them);
  int copies_stride;         //   nullptr: the frame's lanes copy nothing
  double* parts;             // [rows, kParts, kFactors - 1] scratch
  double* own;               // [rows, kTempered], this rank's (tempered launch)
  const double* tempered;    // [world, rows, kTempered] (record launch)
  double* sums;              // [kGroups, 2, kSums]: this rank's vocabulary's share
  double factor[kFactors], boost[kBonuses];  // boost: e^bonus
};

cudaError_t tempered(const Record& r, cudaStream_t stream);
cudaError_t record(const Record& r, cudaStream_t stream);

}  // namespace ds41_reject
