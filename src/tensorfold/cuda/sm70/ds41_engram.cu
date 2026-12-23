// DeepSeek-V4.1 Engram rows out of mapped host memory: a warp takes one 144-byte IQ4_NL row at a time and reads it with
// one instruction, 16 bytes from each of nine lanes, so that a row costs the PCIe link the few read requests its bytes
// span. (Byte loads per value, the codes and both scale bytes apart, made the lookup's time proportional to requests:
// 8192 prompt tokens' 28 MB took 9.5 ms on a V100's x16 link.) The loads bypass L1.
//
// Values are llama.cpp's dequantize_block_iq4_nl: half(float(scale) * level[code]); value j < 16 of a block is the low
// nibble of its byte j, value j + 16 the high nibble.
#include "ds41_engram_launch.h"

namespace ds41_engram {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32, kVectors = kRowBytes / 16;
constexpr int kResident = 8;       // CTAs a Volta SM holds at kThreads: more in a launch only wait

// IQ4_NL's 16 levels as signed bytes, code 0 lowest.
__device__ __forceinline__ float level(uint32_t code) {
  // -127 -104 -83 -65 | -49 -35 -22 -10 | 1 13 25 38 | 53 69 89 113
  const uint32_t words = code < 8 ? (code < 4 ? 0xbfad9881u : 0xf6eaddcfu) : (code < 12 ? 0x26190d01u : 0x71594535u);
  return static_cast<float>(static_cast<int8_t>(words >> (code % 4 * 8)));
}

__global__ void __launch_bounds__(kThreads, kResident) lookup(Args a) {
  __shared__ uint4 staged[kWarps][kVectors];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, half = lane % 4;
  const uint16_t* const row = reinterpret_cast<const uint16_t*>(staged[warp]);
  const uint16_t* const block = row + lane / 4 * 9;            // [scale, 16 code bytes]
  const uint16_t* const codes = block + 1 + half % 2 * 4;      // this lane's 8 bytes; half >= 2: their high nibbles
  const long long lookups = static_cast<long long>(a.tokens) * kHeads, step = static_cast<long long>(gridDim.x) * kWarps;
  for (long long i = static_cast<long long>(blockIdx.x) * kWarps + warp; i < lookups; i += step) {
    const int64_t id = a.ids[i / kHeads * a.stride + i % kHeads];
    const bool known = id >= 0 && id < a.rows;
    __half2 value[4] = {};
    if (known) {                                               // the same for the whole warp
      if (lane < kVectors) staged[warp][lane] = __ldcg(reinterpret_cast<const uint4*>(a.table + id * kRowBytes) + lane);
      __syncwarp();
      __half bits;
      *reinterpret_cast<uint16_t*>(&bits) = block[0];
      const float scale = __half2float(bits);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t pair = codes[j] >> (half / 2 * 4);
        value[j] = __floats2half2_rn(__fmul_rn(scale, level(pair & 15u)), __fmul_rn(scale, level(pair >> 8 & 15u)));
      }
    }
    *(reinterpret_cast<uint4*>(a.out + i * kRowValues) + lane) = *reinterpret_cast<const uint4*>(value);
    __syncwarp();                                              // staged is read before the next row's loads land
  }
}

}  // namespace

cudaError_t launch(const Args& args, cudaStream_t stream) {
  int device, sms;
  cudaError_t error = cudaGetDevice(&device);
  if (error == cudaSuccess) error = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (error != cudaSuccess) return error;
  const long long blocks = (static_cast<long long>(args.tokens) * kHeads + kWarps - 1) / kWarps, most = sms * kResident;
  lookup<<<static_cast<unsigned>(blocks < most ? blocks : most), kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace ds41_engram
