// SPDX-License-Identifier: Apache-2.0
// Launch contract of ds41_round.cu: the launches between the forwards of two DSpark verify frames.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ds41_round {

constexpr int kThreads = 256;
constexpr int kMaxLanes = 16, kMaxBlock = 16, kMaxEnds = 16, kMaxStates = 3, kMaxWorld = 16;
constexpr int kParts = 16;                 // the CTAs of a verify row's vocabulary shard
constexpr int kPacketWords = 3;            // a row's words in either half of a packet
constexpr int kCommitParts = 8;            // the CTAs of a lane's commit
constexpr int kLatent = 512;               // a C2 state's values, and its scores
constexpr int kFrameDraw = -2;             // Accept::pick: the lane's tokens are the packet's keyed draws

// A part's best: the first NaN's column or -1, the first maximum's column, the keyed draw's score and token.
struct Found {
  float top;
  int column, nan, bad;
  double score;
  int token, unused;
};

// Words [(lanes * block + 1 status row) * 3] (value, token, flag), then [lanes * block * 3] (score's bits, token).
struct Finish {
  const float* logits;       // [rows, width]
  const int* token_req;      // [rows]: a verify row's lane
  const int* first;          // [lanes + 1]: a lane's first verify row
  const int64_t* positions;  // [rows]
  const int64_t* noise;      // [2, lanes]: keyed seeds, inverse temperatures (FP64 bits; not above zero: no draw)
  const int* status[1 + kMaxStates];
  Found* found;              // [rows, kParts]
  int* arrived;              // [rows], zero between launches
  float* out;
  int rows, lanes, block, width, first_id, words;
};

struct Accept {
  const float* packets;      // [world, stride]: the ranks' packets
  const int64_t* drafts;     // [lanes, draft_stride]
  const int64_t* sampled;    // [picked lanes, block], or null
  int64_t* staged;           // [frame rows, bucket]
  int64_t* counts;           // [lanes]
  int64_t expert_flag;       // staged for the next frame at row expert_row, column 0; expert_row -1: none
  int64_t stride, draft_stride;
  int world, lanes, bucket, block, ends, expert_row;
  int room[kMaxLanes], pick[kMaxLanes], stop[kMaxLanes], end[kMaxEnds];
};

struct C2 {
  float* partial;            // [slots + 1, 2, kLatent]
  int64_t* committed;        // [slots + 1]
  const float* kept;         // [slots + 1, J, 2, kLatent]
  const int64_t* positions;  // [slots + 1, J]
  int* error;
};

struct Commit {
  const int64_t *slots, *counts;  // [lanes]
  const int64_t* next;            // [lanes] or null: the frame's slots, for `requests` [lanes] and their pages
  int* requests;
  const int* pages;               // [slots + 1, page_count]
  int* tables;                    // [lanes, page_count]: the requests' pages
  int64_t* history;               // [slots + 1, 4]
  const int64_t *histories, *kept_rows;  // [slots + 1, J, 4], [slots + 1]
  int* error;
  C2 state[kMaxStates];
  const int64_t* rings;           // [layers]: addresses of [slots + 1, ring_rows, row_bytes]
  const uint4* backup;            // [layers, slots + 1, J - 2, row_bytes]
  const int64_t* saved;           // [slots + 1, J - 2]: the positions of the rows backed up, -1 none
  int lanes, states, slot_count, J, layers, ring_rows, row_quads, page_count;
};

cudaError_t finish(const Finish& a, cudaStream_t stream);
cudaError_t accept(const Accept& a, cudaStream_t stream);
cudaError_t commit(const Commit& a, cudaStream_t stream);

}  // namespace ds41_round
