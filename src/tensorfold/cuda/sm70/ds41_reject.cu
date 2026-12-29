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
// tempered, record: a passive record of what other drafter laws would have kept, off by default; they write nothing a frame
// reads.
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

// The staged copy's token for a tested row, while the anchor and the drafts before it are the copy's own.
struct Told {
  bool lane, row;            // the lane followed the copy at its anchor; the drafts before this row did too
  int64_t token;             // row: the copy's token here
};
__device__ __forceinline__ Told told_of(const Record& c, int lane, int j) {
  Told t{false, false, -1};
  if (!c.copies) return t;
  const Args& a = c.a;
  const int64_t* const staged = c.copies + c.slots[lane] * c.copies_stride;
  const int64_t at = a.positions[a.first[lane]] - staged[0] + 1;  // of the staged tokens, those up to the anchor
  if (at < 0 || at + 1 + j >= c.copies_stride || staged[at + 1] < 0 || (at > 0 && staged[at] != c.anchors[lane])) return t;
  t.lane = t.row = true;
  for (int i = 0; i < j; ++i) t.row &= staged[at + 1 + i] == a.drafts[lane * (a.block - 1) + i];
  t.token = t.row ? staged[at + 1 + j] : -1;
  t.row = t.token >= 0;
  return t;
}

__global__ void tempered_kernel(const Record c) {
  constexpr int kOther = kFactors - 1;
  __shared__ double warps[kThreads / 32][kOther];
  const Args& a = c.a;
  const int row = blockIdx.x / kParts, part = blockIdx.x % kParts, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (row >= a.first[a.lanes]) return;
  const Row r = row_of(a, row);
  if (r.draft < 0) return;
  const float* const q = a.scores + static_cast<int64_t>(r.lane * a.head + r.j) * a.width;
  const int columns = (a.width + kParts - 1) / kParts, end = min(a.width, (part + 1) * columns);
  double sum[kOther] = {};
  for (int i = part * columns + threadIdx.x; i < end; i += kThreads)
#pragma unroll
    for (int k = 0; k < kOther; ++k) sum[k] += exp(static_cast<double>(q[i]) * c.factor[k + 1]);
#pragma unroll
  for (int k = 0; k < kOther; ++k) {
#pragma unroll
    for (int bit = 16; bit; bit >>= 1) sum[k] += __shfl_xor_sync(kAll, sum[k], bit);
    if (lane == 0) warps[warp][k] = sum[k];
  }
  __syncthreads();
  if (threadIdx.x) return;
  double* const found = c.parts + static_cast<int64_t>(row) * kParts * kOther;
  for (int k = 0; k < kOther; ++k) {
    sum[k] = 0.;
    for (int i = 0; i < kThreads / 32; ++i) sum[k] += warps[i][k];
    found[part * kOther + k] = sum[k];
  }
  __threadfence();
  if (atomicAdd(a.arrived + row, 1) != kParts - 1) return;
  __threadfence();
  a.arrived[row] = 0;
  double* const out = c.own + static_cast<int64_t>(row) * kTempered;
  for (int k = 0; k < kOther; ++k) {
    sum[k] = 0.;
    for (int i = 0; i < kParts; ++i) sum[k] += static_cast<volatile double*>(found)[i * kOther + k];
    out[k] = sum[k];
  }
  const int64_t own = told_of(c, r.lane, r.j).token - a.first_id;
  const bool here = own >= 0 && own < a.width;      // a token of -1 is below every rank's first
  out[kOther] = here ? exp(static_cast<double>(a.logits[static_cast<int64_t>(row) * a.width + own]) * r.inverse) : 0.;
  out[kOther + 1] = here ? exp(static_cast<double>(q[own])) : 0.;
}

// A drafter's law r in place of the q that drew the drafts, along one block. weight: how much more (or less) often r draws the
// drafts so far, times the chance that the token rule keeps them; for a block, whose drafts stand or fall together, without that
// chance, which is in w then, as in block_weight. The next draft x is kept with the chance weight * min(w p(x), r(x)), summed over
// x: an unbiased estimate of what r would keep, from drafts that q drew.
struct Law {
  double weight, w;
  __device__ __forceinline__ void pass(double p, double q, double r, bool block) {
    if (block) {
      weight *= r / q;
      const double next = w * p / r;
      w = next < 1. ? next : 1.;
    } else {
      weight *= (p < r ? p : r) / q;
    }
  }
};

__global__ void record_kernel(const Record c) {
  // The laws: every factor's (the first is q itself), every bonus's, and q under the token rule, whatever the lane's is.
  constexpr int kSteered = kFactors, kPlain = kFactors + kBonuses, kLaws = kPlain + 1;
  __shared__ double warps[kThreads / 32][kLaws];
  __shared__ Law law[kLaws];
  __shared__ double scale[kLaws], over_p, copy_p, copy_q;   // a law's normalizer of its weights, as a factor
  __shared__ Told told;
  __shared__ bool good;
  const Args& a = c.a;
  const int row = blockIdx.x / kParts, part = blockIdx.x % kParts, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (row >= a.first[a.lanes]) return;
  const Row r = row_of(a, row);
  if (r.draft < 0) return;
  const bool block = r.end >= 0;
  if (threadIdx.x == 0) {
    good = true;
    for (int k = 0; k < kLaws; ++k) law[k] = Law{1., 1.};
    for (int j = 0; j <= r.j; ++j) {
      const int at = a.first[r.lane] + j;
      double sum[kTerms], more[kTempered] = {};
      add_terms(a, at, sum);
      for (int rank = 0; rank < a.world; ++rank)
        for (int i = 0; i < kTempered; ++i) more[i] += c.tempered[(static_cast<int64_t>(rank) * a.rows + at) * kTempered + i];
      good &= finite_sum(sum[0]) && finite_sum(sum[1]) && sum[3] > 0.;
      for (int k = 1; k < kFactors; ++k) good &= finite_sum(more[k - 1]);
      if (!good) break;
      told = told_of(c, r.lane, j);
      over_p = 1. / sum[0];
      copy_p = more[kFactors - 1] * over_p;
      copy_q = more[kFactors] / sum[1];
      const double p = sum[2] * over_p, q = sum[3] / sum[1];
      const int64_t draft = a.drafts[r.lane * (a.block - 1) + j];
      for (int k = 0; k < kLaws; ++k) {
        const bool steered = k >= kSteered && k < kPlain;
        scale[k] = 1. / (k > 0 && k < kFactors ? more[k - 1] : sum[1]);
        double mine = q;
        if (k > 0 && k < kFactors) mine = exp(c.factor[k] * log(sum[3])) * scale[k];
        if (steered && told.row) {
          const double rest = 1. / (1. + copy_q * (c.boost[k - kSteered] - 1.));
          scale[k] *= rest;
          mine *= rest * (draft == told.token ? c.boost[k - kSteered] : 1.);
        }
        if (j < r.j) law[k].pass(p, q, mine, block && k != kPlain);
      }
    }
  }
  __syncthreads();
  if (!good) return;
  const float* const target = a.logits + static_cast<int64_t>(row) * a.width;
  const float* const drafter = a.scores + static_cast<int64_t>(r.lane * a.head + r.j) * a.width;
  const int columns = (a.width + kParts - 1) / kParts, end = min(a.width, (part + 1) * columns);
  const int copied = told.row ? static_cast<int>(told.token) - a.first_id : -1;
  double sum[kLaws] = {}, w[kLaws], own[kLaws];
#pragma unroll
  for (int k = 0; k < kLaws; ++k) w[k] = law[k].w * over_p, own[k] = scale[k];
  for (int i = part * columns + threadIdx.x; i < end; i += kThreads) {
    const double p = exp(static_cast<double>(target[i]) * r.inverse), score = drafter[i], q = exp(score);
#pragma unroll
    for (int k = 0; k < kLaws; ++k) {
      double mine = (k > 0 && k < kFactors ? exp(score * c.factor[k]) : q) * own[k];
      if (k >= kSteered && k < kPlain && i == copied) mine *= c.boost[k - kSteered];
      const double most = p * w[k];
      sum[k] += most < mine ? most : mine;
    }
  }
#pragma unroll
  for (int k = 0; k < kLaws; ++k) {
#pragma unroll
    for (int bit = 16; bit; bit >>= 1) sum[k] += __shfl_xor_sync(kAll, sum[k], bit);
    if (lane == 0) warps[warp][k] = sum[k];
  }
  __syncthreads();
  if (threadIdx.x) return;
  for (int k = 0; k < kLaws; ++k) {
    sum[k] = 0.;
    for (int i = 0; i < kThreads / 32; ++i) sum[k] += warps[i][k];
    sum[k] *= law[k].weight;
  }
  // What the whole row knows is counted once: by the first part of the rank with the first tokens.
  const bool once = part == 0 && a.first_id == 0;
  const int group = static_cast<int>(mix64(static_cast<uint64_t>(a.noise[r.lane])) % kGroups);
  double* const sums = c.sums + (group * 2 + (a.lanes > 1)) * kSums;
  double* const laws = sums + (block * kDrafts + r.j) * kLawSums;
  if (once) atomicAdd(laws, 1.);
  for (int k = 0; k < kFactors; ++k) atomicAdd(laws + 1 + k, sum[k]);
  const float logit = c.confidence[r.lane * kDrafts + r.j];
  const int bin = logit == logit ? static_cast<int>(floorf(fminf(fmaxf(2.f * logit + 6.f, 0.f), kBins - 1.f))) : 0;
  double* const bins = sums + kBinsAt + (r.j * kBins + bin) * 3;
  if (once) {
    atomicAdd(bins, law[kPlain].weight);
    atomicAdd(bins + 1, law[kPlain].weight * (logit == logit ? 1. / (1. + exp(-static_cast<double>(logit))) : 0.));
  }
  atomicAdd(bins + 2, sum[kPlain]);
  if (!told.lane) return;
  double* const copies = sums + kCopyAt + r.j * kCopySums;
  if (once) atomicAdd(copies, 1.);
  for (int k = 0; k <= kBonuses; ++k) atomicAdd(copies + 1 + k, sum[k ? kSteered + k - 1 : 0]);
  if (!once || !told.row) return;
  double* const steps = copies + 2 + kBonuses;
  atomicAdd(steps, 1.);
  atomicAdd(steps + 1, copy_p);
  atomicAdd(steps + 2, copy_q);
  for (int k = 0; k <= kBonuses; ++k) {
    const Law& mine = law[k ? kSteered + k - 1 : 0];
    const double most = mine.w * copy_p, drawn = k ? copy_q * c.boost[k - 1] / (1. + copy_q * (c.boost[k - 1] - 1.)) : copy_q;
    atomicAdd(steps + 3 + k, mine.weight * (most < drawn ? most : drawn));
  }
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
cudaError_t tempered(const Record& r, cudaStream_t stream) {
  tempered_kernel<<<r.a.rows * kParts, kThreads, 0, stream>>>(r);
  return cudaGetLastError();
}
cudaError_t record(const Record& r, cudaStream_t stream) {
  record_kernel<<<r.a.rows * kParts, kThreads, 0, stream>>>(r);
  return cudaGetLastError();
}

}  // namespace ds41_reject
