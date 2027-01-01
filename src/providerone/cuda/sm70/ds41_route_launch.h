// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_route.cu and ds41_route_quarter.cu (torch-free).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "../small_gather_launch.h"

namespace ds41_route {

constexpr int kHidden = 5120, kExperts = 384;
constexpr int kColumns = 512, kColumnBlocks = kHidden / kColumns;       // a CTA's columns
constexpr int kRowExperts = 48, kExpertBlocks = kExperts / kRowExperts;  // a CTA's experts
constexpr int kBlocks = kColumnBlocks * kExpertBlocks;                   // 80
constexpr int kRouters = 8, kTogether = 4;     // the CTAs that route: 8, or more where each would have more than 4 tokens
constexpr int kMaxTokens = 80, kMaxPicks = 8;
constexpr int kParts = 2 * kColumnBlocks, kPartColumns = kColumns / 2;   // a token's partial sums per expert, each over these columns
constexpr int kThreads = 384, kRegisters = 168;
constexpr
#ifdef __CUDACC__
__host__ __device__
#endif
int routers_of(int tokens) { return tokens > kRouters * kTogether ? (tokens + kTogether - 1) / kTogether : kRouters; }

// Four linked GPUs that share the gate: each has five of the columns' parts. A token's sums of a GPU are kRowLines lines of a mailbox
// (Half128Params), each with those of kLineExperts experts, part after part, and the call's generation.
constexpr int kMembers = 4, kMemberParts = kParts / kMembers;
constexpr int kLineExperts = 6, kLineFloats = kLineExperts * kMemberParts, kRowLines = kExperts / kLineExperts;
constexpr int kQuarterBlocks = kExpertBlocks;                            // the CTAs that multiply: 8, whose rows' lines are
constexpr int kBlockLines = kRowLines / kQuarterBlocks;                  // these many a token
constexpr int kMaxShared = 64, kMailLines = kMaxShared * kMembers * kRowLines;      // tokens; lines of a parity
static_assert(kLineFloats * sizeof(float) + sizeof(uint64_t) == providerone::small_gather::kLineBytes && kRowExperts == kBlockLines * kLineExperts);

struct Args {
  const __half* x;             // [M][5120]
  const uint16_t* gate;        // [384][5120] BF16
  const float* bias;           // [384]
  float* parts;                // [M][20][384] scratch; not with a mailbox
  int* local;                  // [M][picks]
  float* weights;              // [M][picks]
  uint64_t* meeting;           // the meeting's counter
  const int* expert_to_local;  // [384] or null: ids in [first, first + count) are local id - first
  int64_t* counts;             // [2 phases, stride apart][384] or null
  const int64_t* sample;       // 1 or 2: count this frame's routes in that phase
  const int* slots;            // null: every token counts; else its request's slot
  const int* requests;         // null: slots[t]; else slots[requests[t]], -1 none
  int64_t count_stride;
  int first, count, scratch_slot, tokens, picks;
  float scale;
  float lift, drop;            // 2^shift, with which every gate value is exactly FP16, and 2^-shift
};

cudaError_t launch(const Args& a, cudaStream_t stream);
// The same routes, of up to kMaxShared tokens, by the GPUs of a linked half, each of which makes this launch.
cudaError_t launch(const Args& a, const providerone::small_gather::Half128Params& box, cudaStream_t stream);

}  // namespace ds41_route
