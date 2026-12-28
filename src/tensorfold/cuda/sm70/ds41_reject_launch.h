// SPDX-License-Identifier: Apache-2.0
// Launch contract of ds41_reject.cu: rejection sampling of DSpark's verified drafts.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ds41_reject {

constexpr int kThreads = 256, kParts = 8;   // a row's CTAs
constexpr int kMaxLanes = 16, kMaxBlock = 16, kMaxWorld = 16;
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

}  // namespace ds41_reject
