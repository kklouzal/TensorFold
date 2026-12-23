// SPDX-License-Identifier: Apache-2.0
// The operands of a decode row's routes, once its gate logits are there (ds41_routes.cuh): a call's part of ds41_route.cu's
// launch and of ds41_hc.cu's with a router. Torch-free.
#pragma once
#include <cstdint>

namespace ds41_routes {

constexpr int kExperts = 384, kMaxPicks = 8;

struct Routes {
  const uint16_t* gate;        // [384][5120] BF16
  const float* bias;           // [384]
  float* parts;                // [M][split][384] scratch, the launch's partial sums: ds41_route's 20, ds41_hc's 80 an expert and row
  int* local;                  // [M][picks]
  float* weights;              // [M][picks]
  const int* expert_to_local;  // [384] or null: ids in [first, first + count) are local id - first
  int64_t* counts;             // [2 phases, stride apart][384] or null
  const int64_t* sample;       // 1 or 2: count this frame's routes in that phase
  const int* slots;            // null: every token counts; else its request's slot
  const int* requests;         // null: slots[t]; else slots[requests[t]], -1 none
  int64_t count_stride;
  int first, count, scratch_slot, tokens, picks, split, device;
  float scale;
  float lift, drop;            // 2^shift, with which every gate value is exactly FP16, and 2^-shift
};

}  // namespace ds41_routes
