// SPDX-License-Identifier: Apache-2.0
// The DeepSeek-V4.1 router (ds41_route.cu) of the decode rows that four linked GPUs share (SM70): each GPU multiplies a quarter of the
// gate's columns and sends the others its sums. Every GPU adds all up in ds41_route.cu's tree and has its routes, bit for bit.
//
// A quarter of the gate, 1 MB, streams through eight SMs while the shared expert's first launch multiplies on the other 72: neither
// waits for the other, and the routes are there before the shared expert's SMs are free for the routed ones.
//
// The CTAs. kQuarterBlocks of them multiply, each 48 experts x 1,280 columns: 30 tasks, 8 experts x a part of 256 columns, three each
// for ten warps, which ask for a task's weights while they multiply by the last one's. Their sums meet in shared memory and leave as
// lines, half of the warps storing those for the peers, the other half those for this GPU's own mailbox. Then the CTAs route the
// tokens, up to four each: a thread awaits the lines with its expert of every GPU.
//
// Lines (Half128Params: small_gather_lines128.cuh's whole-line stores, bounded waits and abort). A line has one writer, the GPU whose
// sums it has, in every mailbox. This GPU's own, which no single store makes visible at once, get their flags by a release behind
// the rest, from warps that store nothing to the peers, for which it would wait.
// Reuse: as in ds41_query.cu, whose calls are of the same sequence. A GPU stores lines of a parity into a peer's mailbox again in its
// call g + 2, after its call g + 1 has ended, which waited for a line from that peer: the peer had then finished call g.
// Progress: a CTA waits for lines only, which CTAs store that have waited for nothing, here and in the peers' launches. Those start
// when the peers' earlier launches on the stream are over, for which this GPU has done its part before its own launch started, and when
// eight SMs are free there: other streams' launches must end without waiting for this GPU. After an abort the outputs are undefined.
#include "../small_gather_lines128.cuh"
#include "ds41_route_rows.cuh"

namespace ds41_route {
namespace {

using providerone::small_gather::Half128Params;
using providerone::small_gather::kLineBytes;
using providerone::small_gather::keep_spinning;
using providerone::small_gather::release_line;
using providerone::small_gather::store16;
using providerone::small_gather::store8;

constexpr int kPartWarps = 2, kTurns = kRowExperts / kWarpExperts / kPartWarps;             // warps of a part, tasks of each
static_assert(kPartWarps * kTurns * kWarpExperts == kRowExperts && kPartWarps * kMemberParts <= kWarps, "the CTA's experts and columns");
constexpr int kLineEights = 8, kLanesLines = 32 / kLineEights, kSenders = kWarps / 2;      // threads of a line; a warp's lines
constexpr int kAwaited = kTogether * kMembers;                                             // lines that a thread awaits

// Where a token's line `line` of kRowLines of GPU `member` begins in every mailbox.
__device__ __forceinline__ int64_t line_at(const Half128Params& q, uint64_t generation, int token, int member, int line) {
  return ((generation & 1u) * q.slot + (token * kMembers + member) * kRowLines + line) * kLineBytes;
}

// This GPU's mailbox. The box of an index known to the compiler costs no copy of the parameters in local memory.
__device__ __forceinline__ unsigned char* home_of(const Half128Params& q) {
  return q.member == 0 ? q.box[0] : q.member == 1 ? q.box[1] : q.member == 2 ? q.box[2] : q.box[3];
}

// A lane's weights for a task of its warp.
struct Gate {
  HalfGate half[2];
};

// The CTA's sums of products, by kTurns tasks of each warp, all of one part of the columns.
__device__ __forceinline__ void multiply_quarter(const Args& a, int member, int block, float* sums) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, part = warp / kPartWarps;
  if (part >= kMemberParts) return;
  const int col = (member * kMemberParts + part) * kPartColumns + (lane >> 2 & 3) * 8;
  const int experts = warp % kPartWarps * kTurns * kWarpExperts;      // the first of the warp's in the CTA
  const auto gate_of = [&](int turn) {
    const int expert = block * kRowExperts + experts + turn * kWarpExperts + own(lane);
    return Gate{{load_gate(a, expert, col, 0), load_gate(a, expert, col, 1)}};
  };
  // The next task's weights are under way while a warp multiplies. Unrolled: a copy of loads from register to register would wait for them.
  // The rows come from DRAM or L2 once and then from L1.
  Gate asked[kTurns];
  asked[0] = gate_of(0);
  const Row begun = load_row(a, own(lane), col);
#pragma unroll
  for (int turn = 0; turn < kTurns; ++turn) {
    if (turn + 1 < kTurns) asked[turn + 1] = gate_of(turn + 1);
    uint32_t w[kLane / 2];
#pragma unroll
    for (int half = 0; half < 2; ++half) lift_gate(a, asked[turn].half[half], half, w);
#pragma unroll 1
    for (int first = 0; first < a.tokens; first += kTile) {
      const Sums s = multiply(turn || first ? load_row(a, first + own(lane), col) : begun, w);
      if (first + s.row < a.tokens) {
        float* const to = sums + ((first + s.row) * kRowExperts + experts + turn * kWarpExperts + s.expert) * kMemberParts + part;
        to[0] = s.two.x;
        to[kMemberParts] = s.two.y;
      }
    }
  }
}

// The CTA's sums to the three peers, by the even warps, and into this GPU's own mailbox, by the odd ones.
__device__ __forceinline__ void send_sums(const Args& a, const Half128Params& q, unsigned char* home, uint64_t generation, int block,
                                          const float* sums) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = lane & (kLineEights - 1), lines = a.tokens * kBlockLines;
  const bool tail = t == kLineEights - 1;
  const auto place = [&](int line) {
    return line_at(q, generation, line / kBlockLines, q.member, block * kBlockLines + line % kBlockLines) + t * 16;
  };
  const int begin = (warp >> 1) * kLanesLines + lane / kLineEights, step = kSenders * kLanesLines;
#pragma unroll 1
  for (int line = begin; line - lane / kLineEights < lines; line += step) {
    if (line >= lines) continue;
    const auto* const from = reinterpret_cast<const unsigned long long*>(sums + line * kLineFloats) + 2 * t;
    const unsigned long long x = from[0], y = tail ? generation : from[1];
    const int64_t at = place(line);
    if (warp & 1) {
      if (tail) store8(home + at, x);
      else store16(home + at, x, y);
    } else {
#pragma unroll
      for (int j = 0; j < kMembers; ++j)
        if (j != q.member) store16(q.box[j] + at, x, y);
    }
  }
  if (!(warp & 1)) return;
  __syncwarp();
  if (tail)
#pragma unroll 1
    for (int line = begin; line < lines; line += step) ds41_meeting::store_release(reinterpret_cast<uint64_t*>(home + place(line) + 8), generation);
}

__global__ __launch_bounds__(kThreads, 1) void quarter(Args a, Half128Params q) {
  extern __shared__ __align__(16) float sums[];      // [tokens][kRowExperts][kMemberParts]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x;
  const uint64_t generation = *const_cast<const volatile uint64_t*>(q.state) + 1;
  unsigned char* const home = home_of(q);
  const int routers = routers_of(a.tokens);
  if (block < kQuarterBlocks) multiply_quarter(a, q.member, block, sums);
  __syncthreads();
  if (block < kQuarterBlocks) send_sums(a, q, home, generation, block, sums);
  // Every CTA has read the generation once all have counted, which the last one acquires. A warp that stored nothing to the peers counts.
  if (warp == 1 && lane == 0) {
    const unsigned long long one = block ? 1ull : ds41_meeting::kTurn - (gridDim.x - 1);
    if ((ds41_meeting::add_acq_rel(a.meeting, one) + one) % ds41_meeting::kTurn == 0) *q.state = generation;
  }
  if (block >= a.tokens) return;

  // Asked for while the lines are on their way.
  const float bias = a.bias[tid];
  Counting counting(a, block + warp * routers, warp < kTogether);
  counting.find(a);
  const int tokens = min(kTogether, (a.tokens - block + routers - 1) / routers);
  const auto line_of = [&](int i, int line) { return home + line_at(q, generation, block + i / kMembers * routers, i % kMembers, line); };
  uint32_t missing = (1u << tokens * kMembers) - 1u;       // bit 4 k + j: token k's line from GPU j
  unsigned long long since = 0ull;
  for (uint32_t spins = 1;; ++spins) {
    unsigned long long seen[kAwaited];
#pragma unroll
    for (int i = 0; i < kAwaited; ++i)
      if (missing >> i & 1u) seen[i] = *reinterpret_cast<const volatile uint64_t*>(line_of(i, tid / kLineExperts) + kLineBytes - 8);
#pragma unroll
    for (int i = 0; i < kAwaited; ++i)
      if ((missing >> i & 1u) && seen[i] == generation) missing &= ~(1u << i);
    if (!__any_sync(kAll, missing != 0u)) break;
    if ((spins & 1023u) == 0u) {
      const int source = q.rank - q.member + (__ffs(missing) - 1 & kMembers - 1);
      if (__any_sync(kAll, missing && !keep_spinning(q.abort, since, q.rank, source, uint32_t(generation)))) break;
    }
  }
  float part[kTogether][kParts] = {};
  uint32_t released = 0u;
#pragma unroll
  for (int i = 0; i < kAwaited; ++i) {
    if (i / kMembers >= tokens) break;
    const auto* const from = reinterpret_cast<const volatile float*>(line_of(i, tid / kLineExperts)) + tid % kLineExperts * kMemberParts;
#pragma unroll
    for (int b = 0; b < kMemberParts; ++b) part[i / kMembers][i % kMembers * kMemberParts + b] = from[b];
    if (tid / kRowLines == i % kMembers) released |= release_line(line_of(i, tid % kRowLines));
  }
  pick(a, block, routers, tokens, bias, counting.tally(a), [&](int k) { return sum_parts(part[k]); });
  if (q.slot < 0) *reinterpret_cast<volatile uint32_t*>(home) = released;      // never: it keeps the loads
}

constexpr int sums_bytes(int tokens) { return tokens * kRowExperts * kMemberParts * int(sizeof(float)); }

}  // namespace

cudaError_t launch(const Args& a, const Half128Params& box, cudaStream_t stream) {
  static const cudaError_t attribute = cudaFuncSetAttribute(quarter, cudaFuncAttributeMaxDynamicSharedMemorySize, sums_bytes(kMaxShared));
  if (attribute != cudaSuccess) return attribute;
  const dim3 grid(static_cast<unsigned>(routers_of(a.tokens))), block(kThreads);
  static_assert(kRouters == kQuarterBlocks, "every CTA that multiplies is there");
  quarter<<<grid, block, static_cast<size_t>(sums_bytes(a.tokens)), stream>>>(a, box);
  return cudaGetLastError();
}

}  // namespace ds41_route
