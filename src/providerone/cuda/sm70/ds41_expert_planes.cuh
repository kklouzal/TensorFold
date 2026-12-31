// SPDX-License-Identifier: Apache-2.0
// The order of DeepSeek-V4.1 routed-expert weights (GGUF IQ2_XXS 16, IQ2_XS 17, IQ1_M 29) in GPU memory: the fields of the
// GGUF blocks, bit for bit, as planes, so that a warp of the decode experts (ds41_experts.cu) loads 16 bytes a lane from
// whole 128-byte lines. ds41_expert_planes.py's planes() makes the order; every kernel that reads such a bank takes the
// addresses from here.
//
// A row's weights come in groups of 32, eight to a GGUF block. Fields of a group:
//   codes    IQ2: 8 bytes; IQ1_M: the 4 low index bytes
//   second   IQ2_XS: the byte of its two 4-bit scales; IQ1_M: the 2 bytes of high index bits and signs
//   scales   of its block, IQ2: the FP16 scale; IQ1_M: 8 bytes, the FP16 scale and the block's sixteen 3-bit scales in order
//            (GGUF spreads the scale over the top nibbles of four words of them)
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace providerone::ds41_planes {

#define P1_DS41_PLANES __host__ __device__ __forceinline__

constexpr int kCodeStride = 16;  // bytes between the codes of neighbouring groups, in every plane of codes but `last`

// Gate or up of an expert: rows of 160 groups. Tile: 4 rows i; step: 4 blocks b, 32 groups l.
//   codes [tile][step 5], IQ2: [i / 2][l][i % 2]; IQ1_M: [l][i].   second [tile][step][l][i].   scales [tile][step][b][i].
template <int T>
struct GateUpPlanes {
  enum : int { kCodes, kSecond, kScales, kPlanes };
  static constexpr int kTileRows = 4, kSteps = 5;
  static constexpr int codes = T == 29 ? 512 : 1024, second = T == 29 ? 256 : T == 17 ? 128 : 0, scales = T == 29 ? 128 : 32;  // bytes a step
  P1_DS41_PLANES static constexpr int tile_bytes(int plane) { return kSteps * (plane == kCodes ? codes : plane == kSecond ? second : scales); }
  // Where a plane starts in an expert (or a part of it) of `tiles` tiles; kPlanes: its bytes.
  P1_DS41_PLANES static constexpr int64_t at(int plane, int tiles) {
    return int64_t(tiles) * kSteps * ((plane > kCodes ? codes : 0) + (plane > kSecond ? second : 0) + (plane > kScales ? scales : 0));
  }

  const uint8_t* bank;
  int tiles;
  P1_DS41_PLANES GateUpPlanes(const uint8_t* bank_, int tiles_) : bank(bank_), tiles(tiles_) {}
  P1_DS41_PLANES int64_t step(int row, int group) const { return int64_t(row / kTileRows) * kSteps + group / 32; }
  P1_DS41_PLANES const uint8_t* code(int row, int group) const {
    const int i = row % kTileRows;
    return bank + step(row, group) * codes + group % 32 * kCodeStride + (T == 29 ? i * 4 : i / 2 * 512 + i % 2 * 8);
  }
  P1_DS41_PLANES const uint8_t* fine(int row, int group) const {
    return bank + at(kSecond, tiles) + step(row, group) * second + group % 32 * (second / 32) + row % kTileRows * (second / 128);
  }
  P1_DS41_PLANES const uint8_t* scale(int row, int block) const {
    return bank + at(kScales, tiles) + step(row, 8 * block) * scales + block % 4 * (scales / 4) + row % kTileRows * (scales / 16);
  }
};

// Down of an expert for an ETP4 rank: 5120 rows of the 18 groups of its input columns, from 3 blocks b. Tile: 16 rows
// 2 step + side; l = 16 side + group of the first 16 groups, or 16 side + 2 step + group - 16 of the last two.
//   codes [tile], IQ2: [step / 2][l][step % 2]; IQ1_M: [step / 4][l][step % 4].   scales [tile][side][b][step].
//   second [tile][l][step].   last [tile][l], last_second [tile][l]: codes and second of the last two groups.
template <int T>
struct DownPlanes {
  enum : int { kCodes, kScales, kSecond, kLast, kLastSecond, kPlanes };
  static constexpr int kTileRows = 16, kGroups = 18, kTiles = 5120 / kTileRows;
  static constexpr int codes = T == 29 ? 1024 : 2048, scales = T == 29 ? 384 : 96, second = T == 29 ? 512 : T == 17 ? 256 : 0;  // bytes a tile
  static constexpr int last = codes / 8, last_second = second / 8;
  P1_DS41_PLANES static constexpr int tile_bytes(int plane) {
    return plane == kCodes ? codes : plane == kScales ? scales : plane == kSecond ? second : plane == kLast ? last : last_second;
  }
  P1_DS41_PLANES static constexpr int64_t at(int plane, int tiles) {
    return int64_t(tiles) * ((plane > kCodes ? codes : 0) + (plane > kScales ? scales : 0) + (plane > kSecond ? second : 0) +
                             (plane > kLast ? last : 0) + (plane > kLastSecond ? last_second : 0));
  }

  const uint8_t* bank;
  int tiles;
  P1_DS41_PLANES explicit DownPlanes(const uint8_t* bank_, int tiles_ = kTiles) : bank(bank_), tiles(tiles_) {}
  P1_DS41_PLANES const uint8_t* code(int row, int group) const {
    const int64_t tile = row / kTileRows;
    const int side = row % 2, step = row % kTileRows / 2;
    const uint8_t* const wide = bank + tile * codes + (16 * side + group) * kCodeStride + (T == 29 ? step / 4 * 512 + step % 4 * 4 : step / 2 * 512 + step % 2 * 8);
    const uint8_t* const end = bank + at(kLast, tiles) + tile * last + (16 * side + 2 * step + group - 16) * (last / 32);
    return group < 16 ? wide : end;
  }
  P1_DS41_PLANES const uint8_t* fine(int row, int group) const {
    const int64_t tile = row / kTileRows;
    const int side = row % 2, step = row % kTileRows / 2;
    const uint8_t* const wide = bank + at(kSecond, tiles) + tile * second + (16 * side + group) * (second / 32) + step * (second / 256);
    const uint8_t* const end = bank + at(kLastSecond, tiles) + tile * last_second + (16 * side + 2 * step + group - 16) * (last_second / 32);
    return group < 16 ? wide : end;
  }
  P1_DS41_PLANES const uint8_t* scale(int row, int block) const {
    return bank + at(kScales, tiles) + int64_t(row / kTileRows) * scales + row % 2 * (scales / 2) + (8 * block + row % kTileRows / 2) * (scales / 48);
  }
};

static_assert(GateUpPlanes<16>::at(GateUpPlanes<16>::kPlanes, 144) == 576 * 1320 && GateUpPlanes<17>::at(GateUpPlanes<17>::kPlanes, 144) == 576 * 1480 &&
              GateUpPlanes<29>::at(GateUpPlanes<29>::kPlanes, 144) == 576 * 1120);  // the GGUF rows' bytes
static_assert(DownPlanes<16>::at(DownPlanes<16>::kPlanes, 320) == 5120 * 150 && DownPlanes<17>::at(DownPlanes<17>::kPlanes, 320) == 5120 * 168 &&
              DownPlanes<29>::at(DownPlanes<29>::kPlanes, 320) == 5120 * 132);      // the packed fragments'

// The two 3-bit scales of an IQ1_M block's group (0 .. 7), bits 0 .. 2 and 3 .. 5, from its 8 scale bytes.
__device__ __forceinline__ uint32_t iq1_fine(uint2 scales, int group) {
  const int from = 16 + 6 * group;
  return (from < 32 ? __funnelshift_r(scales.x, scales.y, from) : scales.y >> (from - 32)) & 63;
}

#undef P1_DS41_PLANES
}  // namespace providerone::ds41_planes
