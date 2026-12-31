// SPDX-License-Identifier: Apache-2.0
// Launch contract of ds41_round.cu: the launches between the forwards of two DSpark verify frames.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ds41_round {

constexpr int kThreads = 256;
constexpr int kMaxLanes = 16, kMaxBlock = 32, kMaxEnds = 16, kMaxStates = 3, kMaxWorld = 16;  // lanes * block <= kThreads
constexpr int kParts = 16;                 // the CTAs of a verify row's vocabulary shard
constexpr int kPacketWords = 3;            // a row's words in either half of a packet
constexpr int kCommitParts = 8;            // the CTAs of a lane's commit
constexpr int kLatent = 512;               // a C2 state's values, and its scores
constexpr int kRejectRow = 8;              // dspark_graph.REJECT_ROW
constexpr int kMaxSizes = 8;               // a frame's choice of row counts
constexpr int kFrameDraw = -2;             // Accept::pick: the lane's tokens are the packet's keyed draws
constexpr int kBlockToken = 1 << 20;        // such a draw of a block-verified row (ds41_reject): added to the token it picked; -1: none
constexpr int kPosted = kThreads;           // the most drafts a frame posts to the host

// A part's best: the first NaN's column or -1, the first maximum's column, the keyed draw's score and token.
struct Found {
  float top;
  int column, nan, bad;
  double score;
  int token, unused;
};

// Words [(lanes * block + 1 status row) * 3] (value, token, flag), then [lanes * block * 3] (score's bits, token).
struct Finish {
  float* logits;             // [rows, width]; written only under masks
  const int* token_req;      // [rows]: a verify row's lane
  const int* first;          // [lanes + 1]: a lane's first verify row
  const int64_t* positions;  // [rows]
  const int64_t* noise;      // [2, lanes]: keyed seeds, inverse temperatures (FP64 bits; not above zero: no draw)
  const int* status[1 + kMaxStates];
  const int* masks;          // null, or [lanes, block]: which of the masks behind it a row has, -1 none; then those masks,
                             //   [.., width / 32]: a set bit allows column 32 * word + bit, every other one becomes -inf
  Found* found;              // [rows, kParts]
  int* arrived;              // [rows], zero between launches
  float* out;
  int rows;                  // at least first[lanes], the frame's: none of the rows past it is read
  int lanes, block, width, first_id, words;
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

struct Layout {
  const int64_t* drafts;      // [lanes, draft_stride], and the logits of their chances: the head's `own` a lane
  const float* confidence;    // [lanes, confidence_stride]
  int64_t draft_stride, confidence_stride;
  const float* steady;        // null, or [lanes, own]: logits no draft moves, which stand in the row count's choice for those of drafts
                              //   it may not read: of a lane tested by rejection (staged row kRejectRow not 0)
  const int64_t* copies;      // null (own == depth), or [slots + 1, copies_stride]: the position of a staged continuation's first
  int64_t copies_stride;      //   token, and its copy_tokens tokens, -1 past them
  const int64_t* since;       // with copies: [slots + 1], the position from which the text before them repeats its copy. Behind n
                              //   repeated tokens the next one is not repeated with the chance copy_break / n
  const int64_t* staged;      // [3 .., lanes]: anchors, positions, slots
  int64_t scratch;            // the slot of a lane that is not live
  int64_t* ids;               // the frame's rows: [the most rows] each
  int64_t* positions;
  bool* valid;
  int* token_req;
  int64_t* owners;            // their lanes' slots
  int* qsl;                   // [lanes + 1], of which the first stays 0
  int64_t* row_of;            // [lanes, depth + 1]
  int64_t* kept;              // [lanes, depth]
  bool* flags;                // [sizes]
  int64_t* post;              // null, or pinned host memory [kPosted + 1]: `kept`, and last, once it is there, the frame's number:
  int64_t* frames;            //   the frames so far, counted here
  float copy_break, price, copy_price;  // the prices in tokens of a row for a draft of the head, and for a copied one
  int size[kMaxSizes];        // ascending row counts, more than lanes each
  int sizes, forced, lanes, own, depth, copy_tokens;
};

cudaError_t finish(const Finish& a, cudaStream_t stream);
cudaError_t layout(const Layout& a, cudaStream_t stream);
cudaError_t accept(const Accept& a, cudaStream_t stream);
cudaError_t commit(const Commit& a, cudaStream_t stream);

}  // namespace ds41_round
