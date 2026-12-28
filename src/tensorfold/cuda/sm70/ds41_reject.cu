// SPDX-License-Identifier: Apache-2.0
// Rejection sampling of DSpark's drafts on SM70, two launches around one small all-gather, after ds41_round's finish.
//
// A tested row's packet draw becomes the draft d with chance min(1, p(d) / q(d)), else a draw from the normalized positive
// part of p - q: p the target's softmax of the row, q the drafter's, from which d was drawn with noise nothing else reads.
// Either way the draw follows p, and it equals the draft as often as any rule allows. ds41_round's acceptance then compares
// it with the draft as it compares a keyed draw. A row without a tested draft keeps its keyed draw.
//
// A lane flagged kBlockFlag verifies its head drafts d_0 .. d_(g-1) as one block (Sun and others, arXiv 2403.10444). With w_0 = 1
// and w_(j+1) = min(1, w_j p(d_j) / q(d_j)), row j < g offers every token with weight max(w_j p - q, 0), row g with w_g p, and
// each of them "not here" with weight 1 - w_j. The last row that picks a token ends the block, behind all drafts before it. That
// follows p too and keeps at least as many drafts. A row's pick is a Gumbel maximum in which every rank enters the same "not
// here", so the maximum over the ranks, which the packet's reader takes anyway, decides it. Rows past the end have been read:
// the noise is the round's own (its anchor's position and the row), never a position's, which the next round would read again.
// The rows of copied drafts, past row g, keep their keyed draws.
//
// terms: every rank's part of both normalizers, and the draft's two weights on the rank that owns it.
// draw: the test, the same on every rank (the same gathered numbers in the same order), and the rank's best of the rest.
#include <cfloat>
#include <cmath>
#include <cstring>

#include "ds41_reject_launch.h"

namespace ds41_reject {
namespace {
constexpr uint32_t kAll = 0xffffffffu;
constexpr uint64_t kTestSalt = 0xA24BAED4963EE407ull;   // the test's uniform, apart from every token's noise
constexpr uint64_t kBlockSalt = 0x3C79AC492BA7B653ull;  // a block's picks, apart from the drafter's and every token's noise
constexpr int kNone = 0x7fffffff;

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
__device__ __forceinline__ uint64_t noise_key(uint64_t seed, int64_t position) {
  return mix64(mix64(seed + 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(position) * 0xD1B54A32D192ED03ull));
}
__device__ __forceinline__ double uniform(uint64_t key, uint64_t id) {
  return static_cast<double>(mix64(key ^ id) >> 12) * 0x1p-52 + 0x1p-53;
}

struct Row {
  int lane, j;
  int64_t draft;                // -1: none that is tested
  double inverse;
  int end;                      // the length g of the lane's block, its last row (-1: no block)
  __device__ bool read() const { return draft >= 0 || j == end; }
};
__device__ __forceinline__ Row row_of(const Args& a, int row) {
  Row r;
  r.lane = a.token_req[row];
  r.j = row - a.first[r.lane];
  r.draft = -1;
  const int64_t bits = a.noise[a.lanes + r.lane];
  memcpy(&r.inverse, &bits, sizeof r.inverse);
  r.end = -1;
  if (!a.flags[r.lane] || !(r.inverse > 0.)) return r;
  if (a.flags[r.lane] == kBlockFlag) {
    r.end = min(a.head, a.first[r.lane + 1] - a.first[r.lane] - 1);
    if (r.j >= r.end) return r;
  }
  if (r.j < a.head && r.j < a.block - 1) r.draft = a.drafts[r.lane * (a.block - 1) + r.j];
  return r;
}

// A verify row's terms over all ranks; every rank adds the same numbers in the same order.
__device__ __forceinline__ void add_terms(const Args& a, int row, double* sum) {
#pragma unroll
  for (int i = 0; i < kTerms; ++i) sum[i] = 0.;
  for (int rank = 0; rank < a.world; ++rank)
#pragma unroll
    for (int i = 0; i < kTerms; ++i) sum[i] += a.gathered[(static_cast<int64_t>(rank) * a.rows + row) * kTerms + i];
}
__device__ __forceinline__ bool finite_sum(double x) { return x > 0. && x <= DBL_MAX; }

// w_j of the row's block, or -1 if any of its rows has weights beyond FP64: then the whole lane keeps its keyed draws. The
// quotient's two sides are the row's own weights of the draft in draw_kernel, so a draft that its row could still pick has the
// next w at 1.
__device__ double block_weight(const Args& a, const Row& r) {
  double w = 1., own = 1.;
  for (int j = 0; j <= r.end; ++j) {
    double sum[kTerms];
    add_terms(a, a.first[r.lane] + j, sum);
    if (!finite_sum(sum[0]) || (j < r.end && !(finite_sum(sum[1]) && sum[3] > 0.))) return -1.;
    if (j == r.j) own = w;
    if (j < r.end) {
      const double ratio = w * (sum[2] / sum[0]) / (sum[3] / sum[1]);
      w = ratio < 1. ? ratio : 1.;
    }
  }
  return own;
}

__global__ void terms_kernel(const Args a) {
  __shared__ double2 warps[kThreads / 32];
  const int row = blockIdx.x / kParts, part = blockIdx.x % kParts, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (row >= a.first[a.lanes]) return;
  const Row r = row_of(a, row);
  if (!r.read()) return;                        // its terms are never read
  const bool drafted = r.draft >= 0;            // a block's last row has no draft, and the drafter no scores of it
  const float* const p = a.logits + static_cast<int64_t>(row) * a.width;
  const float* const q = a.scores + static_cast<int64_t>(r.lane * a.head + (drafted ? r.j : 0)) * a.width;
  const int columns = (a.width + kParts - 1) / kParts, end = min(a.width, (part + 1) * columns);
  double sp = 0., sq = 0.;
  for (int c = part * columns + threadIdx.x; c < end; c += kThreads) {
    sp += exp(static_cast<double>(p[c]) * r.inverse);
    if (drafted) sq += exp(static_cast<double>(q[c]));
  }
#pragma unroll
  for (int bit = 16; bit; bit >>= 1) sp += __shfl_xor_sync(kAll, sp, bit), sq += __shfl_xor_sync(kAll, sq, bit);
  if (lane == 0) warps[warp] = make_double2(sp, sq);
  __syncthreads();
  if (threadIdx.x) return;
  sp = sq = 0.;
#pragma unroll
  for (int i = 0; i < kThreads / 32; ++i) sp += warps[i].x, sq += warps[i].y;
  double* const found = a.found + static_cast<int64_t>(row) * kParts * 2;
  found[part * 2] = sp;
  found[part * 2 + 1] = sq;
  __threadfence();
  if (atomicAdd(a.arrived + row, 1) != kParts - 1) return;
  __threadfence();
  a.arrived[row] = 0;
  sp = sq = 0.;
  for (int i = 0; i < kParts; ++i) {
    sp += static_cast<volatile double*>(found)[2 * i];
    sq += static_cast<volatile double*>(found)[2 * i + 1];
  }
  const int64_t own = r.draft - a.first_id;
  const bool here = drafted && own >= 0 && own < a.width;
  double* const out = a.terms + static_cast<int64_t>(row) * kTerms;
  out[0] = sp;
  out[1] = sq;
  out[2] = here ? exp(static_cast<double>(p[own]) * r.inverse) : 0.;
  out[3] = here ? exp(static_cast<double>(q[own])) : 0.;
}

struct Best {
  double score;
  int token;
};
__device__ __forceinline__ Best better(Best a, Best b) {
  return b.score > a.score || (b.score == a.score && b.token < a.token) ? b : a;
}
__device__ __forceinline__ Best warp_best(Best b) {
#pragma unroll
  for (int bit = 16; bit; bit >>= 1) b = better(b, Best{__shfl_xor_sync(kAll, b.score, bit), __shfl_xor_sync(kAll, b.token, bit)});
  return b;
}

__global__ void draw_kernel(const Args a) {
  __shared__ Best warps[kThreads / 32];
  __shared__ double weight;
  const int row = blockIdx.x / kParts, part = blockIdx.x % kParts, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (row >= a.first[a.lanes]) return;
  const Row r = row_of(a, row);
  if (!r.read()) return;
  const bool block = r.end >= 0, drafted = r.draft >= 0;
  double sum[kTerms];
  add_terms(a, row, sum);
  // Weights beyond FP64 (no such logits are expected): the row keeps its keyed draw, whatever the draft is.
  if (block) {
    if (threadIdx.x == 0) weight = block_weight(a, r);
    __syncthreads();
    if (weight < 0.) return;
  } else if (!finite_sum(sum[0]) || !finite_sum(sum[1])) {
    return;
  }
  const double w = block ? weight : 1.;
  float* const out = a.packet + (static_cast<int64_t>(a.lanes * a.block + 1) + r.lane * a.block + r.j) * kPacketWords;
  const auto write = [&](double score, int token) {
    out[0] = __int_as_float(__double2loint(score));
    out[1] = __int_as_float(__double2hiint(score));
    out[2] = static_cast<float>(token);
  };
  const uint64_t seed = static_cast<uint64_t>(a.noise[r.lane]);
  if (!block) {
    const double p = sum[2] / sum[0], q = sum[3] / sum[1];
    if (uniform(noise_key(seed ^ kTestSalt, a.positions[row] + 1), 0) * q < p) {
      if (part == 0 && threadIdx.x == 0) write(DBL_MAX, static_cast<int>(r.draft));    // on every rank
      return;
    }
  }
  const uint64_t key = block ? noise_key(seed ^ kBlockSalt, a.positions[a.first[r.lane]] * kMaxBlock + r.j)
                             : noise_key(seed, a.positions[row] + 1);
  const float* const target = a.logits + static_cast<int64_t>(row) * a.width;
  const float* const drafter = a.scores + static_cast<int64_t>(r.lane * a.head + (drafted ? r.j : 0)) * a.width;
  const int columns = (a.width + kParts - 1) / kParts, end = min(a.width, (part + 1) * columns);
  Best b{-INFINITY, kNone};
  for (int c = part * columns + threadIdx.x; c < end; c += kThreads) {
    const double own = w * (exp(static_cast<double>(target[c]) * r.inverse) / sum[0]);
    const double rest = drafted ? own - exp(static_cast<double>(drafter[c])) / sum[1] : own;
    if (rest > 0.) b = better(b, Best{log(rest) - log(-log(uniform(key, a.first_id + c))), a.first_id + c});
  }
  b = warp_best(b);
  if (lane == 0) warps[warp] = b;
  __syncthreads();
  if (threadIdx.x) return;
#pragma unroll
  for (int i = 1; i < kThreads / 32; ++i) b = better(b, warps[i]);
  double* const found = a.found + static_cast<int64_t>(row) * kParts * 2;
  found[part * 2] = b.score;
  found[part * 2 + 1] = b.token;
  __threadfence();
  if (atomicAdd(a.arrived + row, 1) != kParts - 1) return;
  __threadfence();
  a.arrived[row] = 0;
  b = Best{-INFINITY, kNone};
  for (int i = 0; i < kParts; ++i)
    b = better(b, Best{static_cast<volatile double*>(found)[2 * i], static_cast<int>(static_cast<volatile double*>(found)[2 * i + 1])});
  if (block) {
    b.token = b.token == kNone ? -1 : b.token + kBlockToken;
    if (w < 1.) b = better(b, Best{log1p(-w) - log(-log(uniform(key, kBlockToken))), -1});
    write(b.score, b.token);
    return;
  }
  // A rank whose tokens the drafter all overrates offers nothing: another rank has the rest.
  write(b.score, b.token == kNone ? 0 : b.token);
}
}  // namespace

cudaError_t terms(const Args& a, cudaStream_t stream) {
  terms_kernel<<<a.rows * kParts, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}
cudaError_t draw(const Args& a, cudaStream_t stream) {
  draw_kernel<<<a.rows * kParts, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

}  // namespace ds41_reject
