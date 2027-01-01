// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 DSpark draft tokens (SM70): the sequential Markov steps of a block in one launch on every rank.
//
//   token_j = argmax over the vocabulary of score(base_j + W embed(token_{j - 1})), token_{-1} = the anchor
//
// score is the identity, or for a request with an inverse temperature s -> s * inverse + Gumbel(seed, position + 1 + j,
// id): the noise the target's sampler draws there (device_sampling._uniform), here in FP32. Equal scores: the lowest id.
// Optionally the drafts' confidence logits, w . cat(h_j, embed(token_{j - 1})) with h_j the pre-weighted sum of the
// residual's four streams, whose part of the product may come as partial sums of the launch that made h_j; every rank
// returns rank 0's.
//
// A flagged request's drafts are verified against the law that drew them (ds41_reject), so that law is free: its scores may be
// sharpened by a factor, and while its drafts are those of the text staged for it (a copy), the copy's next token gets a bonus.
// The bonus depends on the text before the frame and on earlier drafts of the block alone, and the kept scores include it.
//
// W (16160 x 256 on a rank) stays in registers for all steps: a worker CTA holds 208 rows, a lane 8 columns of 13. In a
// step the workers leave their rows' maxima in memory and count themselves in; the leading CTA reduces them, exchanges
// the ranks' maxima (within the NVLink-connected half, then with the partner of the other half) and publishes the tokens,
// on which the workers wait. While they do, they prepare the next step's scores (noise and base logits).
//
// All CTAs must be resident together (one such launch in flight on a GPU, as ds41_meeting.cuh) and every rank makes the
// same calls. Lines carry the call's generation, their slots alternate with its parity: a rank writes a slot again two
// calls later, after a line of the call between them showed that the slot's reader had finished this one.
#include "../small_gather_lines.cuh"
#include "ds41_draft_tokens_launch.h"

namespace ds41_draft_tokens {
namespace {
using namespace providerone::small_gather;

constexpr uint32_t kAll = 0xffffffffu;
constexpr uint64_t kDraftSalt = 0x5851F42D4C957F2Dull;  // ds41_reject.DRAFT_SALT
constexpr int kStepShift = 24;  // a published token and its step share a word, beside the generation
struct Pick {
  float value;
  int id;
};

__device__ __forceinline__ float bf16(uint32_t word, int half) {
  return __uint_as_float(half ? word & 0xffff0000u : word << 16);
}
__device__ __forceinline__ uint32_t word_of(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int bit = 16; bit; bit >>= 1) v = __fadd_rn(v, __shfl_xor_sync(kAll, v, bit));
  return v;
}

// The warp's largest value and the lowest id that has it (NaN values never win).
__device__ __forceinline__ Pick warp_pick(Pick p) {
  float top = p.value;
#pragma unroll
  for (int bit = 16; bit; bit >>= 1) top = fmaxf(top, __shfl_xor_sync(kAll, top, bit));
  int id = p.value == top ? p.id : INT32_MAX;
#pragma unroll
  for (int bit = 16; bit; bit >>= 1) id = min(id, __shfl_xor_sync(kAll, id, bit));
  return {top, id};
}
__device__ __forceinline__ Pick better(Pick a, Pick b) {  // a's ids come first
  return b.value > a.value || (b.value == a.value && b.id < a.id) || a.value != a.value ? b : a;
}

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// -log(-log(u)) for u = (k + 1/2) / 2^52, k the hash's upper 52 bits: from u below 1/2 and from 1 - u above, each exact
// before its one rounding to FP32.
__device__ __forceinline__ float gumbel(uint64_t key, uint64_t id) {
  const uint64_t odd = (mix64(key ^ id) >> 12) * 2 + 1, one = 1ull << 53;
  const bool low = odd < one / 2;
  const float part = static_cast<float>(low ? odd : one - odd) * 0x1p-53f;
  return -logf(low ? -logf(part) : -log1pf(-part));
}

__device__ __forceinline__ uint4* step_lines(const Args& a, int peer, uint32_t generation, int step, int member) {
  return a.box[peer] + (generation & 1u) * kParityLines + step * kStepLines + member * kMaxRequests;
}
__device__ __forceinline__ uint4* confidence_lines(const Args& a, int peer, uint32_t generation, int line) {
  return a.box[peer] + (generation & 1u) * kParityLines + kBlock * kStepLines + line * kMaxRequests;
}

// The ranks' best pick of request b (one thread).
__device__ __forceinline__ Pick exchange(const Args& a, uint32_t generation, int step, int b, Pick mine, bool& aborted) {
  const int half = a.world / 2, member = a.rank % half, first = a.rank - member, partner = (a.rank + half) % a.world;
  const auto line = [&](Pick p) {
    return make_uint4(__float_as_uint(p.value), generation, static_cast<uint32_t>(p.id), generation);
  };
  const auto pick = [](uint4 v) { return Pick{__uint_as_float(v.x), static_cast<int>(v.z)}; };
  for (int j = 0; j < half; ++j)
    if (j != member) store_line(step_lines(a, first + j, generation, step, member) + b, line(mine));
  Pick best = mine;
  for (int j = 0; j < half; ++j) {
    if (j == member) continue;
    uint4 v;
    if (!wait_line(step_lines(a, a.rank, generation, step, j) + b, generation, a.abort, v, a.rank, first + j)) {
      aborted = true;
      return mine;
    }
    best = better(best, pick(v));
  }
  store_line(step_lines(a, partner, generation, step, kHalf) + b, line(best));
  uint4 v;
  if (!wait_line(step_lines(a, a.rank, generation, step, kHalf) + b, generation, a.abort, v, a.rank, partner)) {
    aborted = true;
    return mine;
  }
  return better(best, pick(v));
}

__device__ __forceinline__ void lead(const Args& a, uint32_t generation) {
  const int lane = threadIdx.x & 31, b = threadIdx.x >> 5;
  const bool live = b < a.requests;
  const float2* const best = reinterpret_cast<const float2*>(a.best);
  const float* const partial = a.sums ? a.sums : a.best + int64_t(kWorkers) * kMaxRequests * 2;
  const int chunks = a.sums ? kSums : kChunks;
  int64_t previous = live ? a.anchors[b] : 0;
  float tail[kBlock] = {};
  bool aborted = false;
  for (int step = 0; step < a.steps; ++step) {
    if (live && a.confidences) {
      const uint4 e = reinterpret_cast<const uint4*>(a.embed + previous * kRank)[lane];
      float sum = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) sum += bf16(word_of(e, k / 2), k & 1) * a.confidence[kHidden + lane * 8 + k];
      sum = warp_sum(sum);
#pragma unroll
      for (int s = 0; s < kBlock; ++s)
        if (s == step) tail[s] = sum;
    }
    if (threadIdx.x == 0) {
      unsigned long long since = 0ull;
      for (uint32_t spins = 1; *static_cast<volatile int*>(a.words) != kWorkers * (step + 1); ++spins)
        if ((spins & 1023u) == 0u && !keep_spinning(a.abort, since, a.rank, a.rank, generation)) {
          aborted = true;  // a worker that saw the flag has left without counting itself in
          break;
        }
      __threadfence();
    }
    if (__syncthreads_or(aborted)) return;
    if (live) {
      Pick p{-INFINITY, INT32_MAX};
#pragma unroll
      for (int i = 0; i < (kWorkers + 31) / 32; ++i) {
        const int c = i * 32 + lane;
        if (c < kWorkers) {
          const float2 v = __ldcg(best + c * kMaxRequests + b);
          p = better(p, Pick{v.x, __float_as_int(v.y)});
        }
      }
      p = warp_pick(p);
      int token = 0;
      if (lane == 0) {
        // No row had a comparable score (NaN logits): the shard's first token stands in, a valid embedding row.
        p.id = static_cast<int>(a.first) + (p.id < kVocab ? p.id : 0);
        token = exchange(a, generation, step, b, p, aborted).id;
        if (!aborted) {
          a.tokens[b * a.token_stride + step] = token;
          asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(a.words + 2 + 2 * b), "r"(token | step << kStepShift),
                       "r"(generation) : "memory");
        }
      }
      previous = __shfl_sync(kAll, token, 0);
    }
    if (__syncthreads_or(aborted)) return;
  }
  if (live && a.confidences) {
    float parts[kBlock][kChunks / 32];
#pragma unroll
    for (int j = 0; j < kBlock; ++j)
#pragma unroll
      for (int i = 0; i < kChunks / 32; ++i)
        parts[j][i] = j < a.steps && i * 32 + lane < chunks ? __ldcg(partial + int64_t(b * kBlock + j) * chunks + i * 32 + lane) : 0.f;
    float value[kBlock + 1] = {};
#pragma unroll
    for (int j = 0; j < kBlock; ++j) {
      float sum = parts[j][0];
#pragma unroll
      for (int i = 1; i < kChunks / 32; ++i) sum += parts[j][i];
      value[j] = warp_sum(sum) + tail[j];
    }
    if (lane == 0) {
      const int half = a.world / 2, partner = (a.rank + half) % a.world, source = a.rank < half ? 0 : partner;
#pragma unroll
      for (int i = 0; i < kConfidenceLines; ++i) {
        uint4 v = make_uint4(__float_as_uint(value[2 * i]), generation, __float_as_uint(value[2 * i + 1]), generation);
        if (a.rank == 0)
          for (int j = 1; j < half; ++j) store_line(confidence_lines(a, j, generation, i) + b, v);
        else if (!aborted && !wait_line(confidence_lines(a, a.rank, generation, i) + b, generation, a.abort, v, a.rank, source))
          aborted = true;
        if (aborted) break;
        if (a.rank < half) store_line(confidence_lines(a, partner, generation, i) + b, v);
        if (2 * i < a.steps) a.confidences[b * a.steps + 2 * i] = __uint_as_float(v.x);
        if (2 * i + 1 < a.steps) a.confidences[b * a.steps + 2 * i + 1] = __uint_as_float(v.z);
        if (a.steady) {  // the embedding's part is the same on every rank
          if (2 * i < a.steps) a.steady[b * a.steps + 2 * i] = __uint_as_float(v.x) - tail[2 * i] + tail[0];
          if (2 * i + 1 < a.steps) a.steady[b * a.steps + 2 * i + 1] = __uint_as_float(v.z) - tail[2 * i + 1] + tail[0];
        }
      }
    }
  }
  if (__syncthreads_or(aborted)) return;
  if (threadIdx.x == 0) {  // every worker has counted itself in for the last time
    a.words[0] = 0;
    a.box[a.rank][2 * kParityLines].x = generation;
  }
}

// This warp's share of the confidences' partial sums: 32 columns of one draft row each.
__device__ __forceinline__ void confidence_partials(const Args& a) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float* const partial = a.best + int64_t(kWorkers) * kMaxRequests * 2;
  for (int i = blockIdx.x * kWarps + warp; i < a.requests * a.steps * kChunks; i += kWorkers * kWarps) {
    const int item = i / kChunks, chunk = i % kChunks, row = item / a.steps * kBlock + item % a.steps;
    const int column = chunk * kColumns + lane;
    float h[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) h[s] = a.residual[(int64_t(row) * kStreams + s) * kHidden + column];
    float sum = h[0] * a.pre[row * kStreams];
#pragma unroll
    for (int s = 1; s < kStreams; ++s) sum += h[s] * a.pre[row * kStreams + s];
    sum = warp_sum(sum * a.confidence[column]);
    if (lane == 0) partial[int64_t(row) * kChunks + chunk] = sum;
  }
}

__device__ __forceinline__ void work(const Args& a, uint32_t generation) {
  __shared__ uint4 embedded[kMaxRequests][kRank / 8];  // the previous tokens' embeddings
  __shared__ float offset[kMaxRequests][kRows];        // the step's scores without their bias
  __shared__ float2 best[kMaxRequests][kWarps];
  __shared__ int previous[kMaxRequests];
  __shared__ int told[kMaxRequests];                   // this CTA's row of the copy's token for the step, or -1
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, first = blockIdx.x * kRows;
  uint4 w[kWarpRows];
#pragma unroll
  for (int i = 0; i < kWarpRows; ++i) {
    const int row = first + warp * kWarpRows + i;
    w[i] = row < kVocab ? __ldcs(reinterpret_cast<const uint4*>(a.weight + int64_t(row) * kRank) + lane) : make_uint4(0, 0, 0, 0);
  }
  const auto factor = [&](int b) {
    return a.seeds ? static_cast<float>(a.flags && a.flags[b] ? a.inverse[b] * a.sharpen : a.inverse[b]) : 0.f;
  };
  // Thread b < requests: the staged tokens from the anchor's on while request b follows them, else null (ds41_reject's told_of).
  const int64_t* copy = nullptr;
  int64_t left = 0;             // staged tokens behind the anchor
  if (t < a.requests && a.copies && a.flags && a.flags[t] && a.inverse[t] > 0.) {
    const int64_t* const staged = a.copies + a.slots[t] * a.copies_stride;
    const int64_t at = a.positions[t] - staged[0] + 1;
    if (at >= 0 && at + 1 < a.copies_stride && (at == 0 || staged[at] == a.anchors[t])) copy = staged + at, left = a.copies_stride - at - 1;
  }
  const auto tell = [&](int step) {     // before the barrier that opens the step
    if (t >= a.requests) return;
    const int64_t row = copy && step < left && copy[step + 1] >= 0 ? copy[step + 1] - a.first - first : -1;
    told[t] = row >= 0 && row < kRows && first + row < kVocab ? static_cast<int>(row) : -1;
  };
  const auto prepare = [&](int step) {
    for (int i = t; i < a.requests * kRows; i += kThreads) {
      const int b = i / kRows, r = i % kRows, row = first + r;
      float score = -INFINITY;
      if (row < kVocab) {
        score = a.base[(int64_t(b) * kBlock + step) * a.base_stride + row];
        const float k = factor(b);
        if (k > 0.f) {
          // Drafts that are tested by rejection come from noise nothing else reads, keyed by the round's anchor and the step.
          const bool tested = a.flags && a.flags[b];
          const uint64_t position = static_cast<uint64_t>(tested ? a.positions[b] * 8 + step : a.positions[b] + 1 + step);
          const uint64_t seed = static_cast<uint64_t>(a.seeds[b]) ^ (tested ? kDraftSalt : 0ull);
          const uint64_t key = mix64(mix64(seed + 0x9E3779B97F4A7C15ull) ^
                                     (position * 0xD1B54A32D192ED03ull));
          score = score * k + gumbel(key, static_cast<uint64_t>(a.first + row));
        }
      }
      offset[b][r] = score;
    }
  };
  const auto embed = [&](int b, int64_t token) {
    embedded[b][lane] = reinterpret_cast<const uint4*>(a.embed + token * kRank)[lane];
  };
  if (warp < a.requests) embed(warp, a.anchors[warp]);
  prepare(0);
  tell(0);
  if (a.residual && a.steps == 1) confidence_partials(a);
  for (int step = 0; step < a.steps; ++step) {
    __syncthreads();
    for (int b = 0; b < a.requests; ++b) {
      const uint4 packed = embedded[b][lane];
      float e[8], sum[16];
#pragma unroll
      for (int k = 0; k < 8; ++k) e[k] = bf16(word_of(packed, k / 2), k & 1);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        sum[i] = 0.f;
        if (i < kWarpRows)
#pragma unroll
          for (int k = 0; k < 8; ++k) sum[i] = fmaf(bf16(word_of(w[i], k / 2), k & 1), e[k], sum[i]);
      }
      // Row i's lane sums meet in lanes 2 i and 2 i + 1.
#pragma unroll
      for (int n = 8, bit = 16; n; n >>= 1, bit >>= 1) {
        const bool high = lane & bit;
#pragma unroll
        for (int i = 0; i < n; ++i) {
          const float keep = high ? sum[i + n] : sum[i], send = high ? sum[i] : sum[i + n];
          sum[i] = __fadd_rn(keep, __shfl_xor_sync(kAll, send, bit));
        }
      }
      const float bias = __fadd_rn(sum[0], __shfl_xor_sync(kAll, sum[0], 1)), k = factor(b);
      const int i = lane >> 1, r = warp * kWarpRows + i;
      const bool steered = told[b] == r && i < kWarpRows;
      Pick p{-INFINITY, INT32_MAX};
      if (i < kWarpRows) p = {offset[b][r] + (k > 0.f ? bias * k : bias), first + r};
      if (steered) p.value += a.bonus;
      if (a.scores && k > 0.f && (!a.flags || a.flags[b]) && i < kWarpRows && !(lane & 1) && first + r < kVocab)
        a.scores[int64_t(b * kBlock + step) * kVocab + first + r] =
            a.base[(int64_t(b) * kBlock + step) * a.base_stride + first + r] * k + bias * k + (steered ? a.bonus : 0.f);
      p = warp_pick(p);
      if (lane == 0) best[b][warp] = make_float2(p.value, __int_as_float(p.id));
    }
    __syncthreads();
    if (t < a.requests) {
      Pick p{-INFINITY, INT32_MAX};
#pragma unroll
      for (int i = 0; i < kWarps; ++i) p = better(p, Pick{best[t][i].x, __float_as_int(best[t][i].y)});
      reinterpret_cast<float2*>(a.best)[blockIdx.x * kMaxRequests + t] = make_float2(p.value, __int_as_float(p.id));
    }
    __syncthreads();
    if (t == 0) {
      __threadfence();
      atomicAdd(a.words, 1);
    }
    if (step + 1 == a.steps) return;
    if (step == 0 && a.residual) confidence_partials(a);
    prepare(step + 1);
    bool aborted = false;
    if (t < a.requests) {
      unsigned long long since = 0ull;
      for (uint32_t spins = 1;; ++spins) {
        uint2 v;
        asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(a.words + 2 + 2 * t) : "memory");
        previous[t] = static_cast<int>(v.x & ((1u << kStepShift) - 1u));
        if (v.y == generation && v.x >> kStepShift == static_cast<uint32_t>(step)) break;
        if ((spins & 1023u) == 0u && !keep_spinning(a.abort, since, a.rank, a.rank, generation)) {
          aborted = true;
          break;
        }
      }
    }
    if (__syncthreads_or(aborted)) return;
    if (warp < a.requests) embed(warp, previous[warp]);
    if (copy && !(step < left && copy[step + 1] == previous[t])) copy = nullptr;
    tell(step + 1);
  }
}

__global__ void __launch_bounds__(kThreads, 1) tokens_kernel(Args a) {
  const uint32_t last = *reinterpret_cast<const volatile uint32_t*>(a.box[a.rank] + 2 * kParityLines);
  const uint32_t generation = last + 1u ? last + 1u : 2u;  // never 0, the parity still alternating
  if (blockIdx.x == kWorkers) lead(a, generation);
  else work(a, generation);
}

}  // namespace

cudaError_t launch(const Args& args, cudaStream_t stream) {
  tokens_kernel<<<kBlocks, kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace ds41_draft_tokens
