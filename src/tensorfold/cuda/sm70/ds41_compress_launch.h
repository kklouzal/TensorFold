// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_compress.cu (torch-free) for its bindings, ds41_compress.cpp.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ds41_compress {

constexpr int kHidden = 5120, kLatent = 512, kKey = 128, kMaxTokens = 64;
constexpr int kLatentRow = kLatent / 2 + kLatent / 64 * 2;  // a page's RotorQuant row: codes, then a FP16 scale per 64 values
constexpr int kKeyRow = kKey / 2 + kKey / 32;               // a page's index key: FP4 codes, then an exponent per 32 values
constexpr int kBlocks = 80, kThreads = 256, kRegisters = 256;   // a CTA takes an SM's registers
constexpr int shared_bytes(int ratio, int mt) { return mt * ratio * 128 * 16 + 4 * 1024 + 64; }
// The projections' products: a column chunk's of every output and row tile.
constexpr int64_t work_floats(int64_t mt) { return int64_t(kLatent) * 40 * mt * 8; }

struct Args {
  bool fresh;                  // experiment
  const __half* rows;          // [tokens][stride]: the attention's 5120 inputs
  int64_t stride;
  const void* values;          // [512][5120]: BF16 at ratio 2, FP16 at ratio 1
  const uint16_t* scores;      // ratio 2: [512][5120] BF16
  float lift[2], drop[2];      // ratio 2: 2^shift, with which every value of the matrix is exactly FP16, and 2^-shift
  const float* latent_norm;    // [512]: the RMS weight
  const __half* key_weight;    // [128][512]
  const float* key_norm;       // [128]: the RMS weight
  float latent_eps, key_eps;
  const int64_t* positions;    // [tokens]
  const bool* valid;           // [tokens]: a row whose results are stored
  const int* token_req;        // [tokens]: its request, or -1
  const float* table;          // [length + 1][64]: RoPE cosines, sines and, last, angular rates
  int64_t length;
  uint8_t* cache;              // pages of `page` bytes
  const int* pages;            // [requests][pages_stride]: a request's page per `page_tokens` positions, or -1
  int64_t pages_stride, page, page_tokens, latent_offset, key_offset;  // offsets of a page's rows, one per `ratio` positions
  // ratio 2: the first token of each request [requests + 1], its slot, and the slots' state, [slots + 1] rows
  const int* first_token;
  const int* slot;
  int slots;
  float* partial;              // [2][512]: the values and scores of the group that the slot's last position left open
  int64_t* committed;          // positions so far
  int* error;                  // bit 4: a request does not go on at its slot's position (and trap)
  bool commit;                 // the slots take their request's (only) token
  float* kept;                 // null, or [kept_rows][2][512] a slot: its partial after 0, 1, .. tokens of the frame,
  int64_t* kept_positions;     //   and its positions; frames have at most kept_rows - 2 tokens a request
  int kept_rows;
  float* projected;            // null, or [2][tokens][512]: the values and scores
  float* work;                 // work_floats(mt), 16-byte aligned
  uint64_t* meeting;           // ds41_meeting.cuh
  int* status;                 // [2]: error bits, first layer (rotorquant_q4.cu)
  int tokens, layer;
};

// 1 <= tokens <= 8 mt, mt 1, 2, 3, 4, 6 or 8; ratio 1 or 2. *launched false: no such instance.
cudaError_t launch(const Args& args, int ratio, int mt, cudaStream_t stream, bool* launched);

}  // namespace ds41_compress
