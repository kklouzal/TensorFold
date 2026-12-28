// SPDX-License-Identifier: Apache-2.0
// The launches between the forwards of two DSpark verify frames (SM70), each one kernel:
//
// finish: every verify row's packet from this rank's vocabulary shard: its first maximum (the first NaN before any number),
//   that value's global id and whether the row holds a NaN or +inf; for a lane with an inverse temperature the keyed draw,
//   argmax of value * inverse - log(-log(uniform(seed, position + 1, id))) in FP64, the lowest id of equal ones; and the
//   rank's status words. The packet lies in the frame's output layout: a lane's rows past its verified ones repeat its last.
//   Once a grammar's masks are known it runs again, over the frame's logits with every other token of those rows at -inf.
// accept: SpecShape.accept over the ranks' gathered packets, with the host's decision in the launch's arguments.
// commit: the slots' states and window rings after the accepted rows of their pending blocks, and the next frame's request
//   slots with their page tables.
//
// finish has a row's parts reduced by whichever CTA stores its part last, so no CTA waits for another.
#include <cmath>
#include <cstring>

#include "ds41_round_launch.h"

namespace ds41_round {
namespace {
constexpr uint32_t kAll = 0xffffffffu;
constexpr int kNone = 0x7fffffff;

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// device_sampling._uniform's key of (seed, position); the id is mixed in last.
__device__ __forceinline__ uint64_t noise_key(int64_t seed, int64_t position) {
  return mix64(mix64(static_cast<uint64_t>(seed) + 0x9E3779B97F4A7C15ull) ^
               (static_cast<uint64_t>(position) * 0xD1B54A32D192ED03ull));
}
__device__ __forceinline__ double gumbel(uint64_t key, uint64_t id) {
  const double u = static_cast<double>(mix64(key ^ id) >> 12) * 0x1p-52 + 0x1p-53;
  return -log(-log(u));
}

// The better of two candidates; ties go to the lower column (id).
__device__ __forceinline__ Found better(const Found& a, const Found& b) {
  Found f;
  const bool other = b.top > a.top || (b.top == a.top && b.column < a.column);
  f.top = other ? b.top : a.top;
  f.column = other ? b.column : a.column;
  f.nan = min(a.nan, b.nan);
  f.bad = a.bad | b.bad;
  const bool drawn = b.score > a.score || (b.score == a.score && b.token < a.token);
  f.score = drawn ? b.score : a.score;
  f.token = drawn ? b.token : a.token;
  f.unused = 0;
  return f;
}
__device__ __forceinline__ Found warp_best(Found f) {
#pragma unroll
  for (int bit = 16; bit; bit >>= 1) {
    Found o;
    o.top = __shfl_xor_sync(kAll, f.top, bit);
    o.column = __shfl_xor_sync(kAll, f.column, bit);
    o.nan = __shfl_xor_sync(kAll, f.nan, bit);
    o.bad = __shfl_xor_sync(kAll, f.bad, bit);
    o.score = __shfl_xor_sync(kAll, f.score, bit);
    o.token = __shfl_xor_sync(kAll, f.token, bit);
    f = better(f, o);
  }
  return f;
}
__device__ __forceinline__ Found nothing() { return {-INFINITY, kNone, kNone, 0, -INFINITY, kNone, 0}; }

__global__ void finish_kernel(const Finish a) {
  __shared__ Found warps[kThreads / 32];
  const int row = blockIdx.x / kParts, part = blockIdx.x % kParts, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (row >= a.first[a.lanes]) return;
  const int columns = (a.width + kParts - 1) / kParts, end = min(a.width, (part + 1) * columns);
  float* const values = a.logits + static_cast<int64_t>(row) * a.width;
  const int request = a.token_req[row];
  const int mask = a.masks ? a.masks[request * a.block + row - a.first[request]] : -1;
  const int* const allowed = mask < 0 ? nullptr : a.masks + a.lanes * a.block + static_cast<int64_t>(mask) * (a.width / 32);
  double inverse;
  {
    const int64_t bits = a.noise[a.lanes + request];
    memcpy(&inverse, &bits, sizeof inverse);
  }
  const bool draw = inverse > 0.;
  const uint64_t key = draw ? noise_key(a.noise[request], a.positions[row] + 1) : 0;
  Found f = nothing();
  for (int c = part * columns + threadIdx.x; c < end; c += kThreads) {
    float v = values[c];
    if (allowed && !(allowed[c >> 5] >> (c & 31) & 1)) values[c] = v = -INFINITY;
    Found one = nothing();
    if (v != v) one.nan = c, one.bad = 1;
    else {
      one.top = v, one.column = c, one.bad = v == INFINITY;
      if (draw) one.score = static_cast<double>(v) * inverse + gumbel(key, a.first_id + c), one.token = a.first_id + c;
    }
    f = better(f, one);
  }
  f = warp_best(f);
  if (lane == 0) warps[warp] = f;
  __syncthreads();
  if (warp == 0) {
    f = warp_best(lane < kThreads / 32 ? warps[lane] : nothing());
    bool last = false;
    if (lane == 0) {
      a.found[row * kParts + part] = f;
      __threadfence();
      last = atomicAdd(a.arrived + row, 1) == kParts - 1;
      __threadfence();
      if (last) a.arrived[row] = 0;
    }
    if (__shfl_sync(kAll, static_cast<int>(last), 0)) {
      f = warp_best(lane < kParts ? a.found[row * kParts + lane] : nothing());
      const int column = f.nan != kNone ? f.nan : f.column, first = a.first[request], at = row - first;
      const int rows = a.first[request + 1] - first;
      float* const out = a.out + static_cast<int64_t>(request) * a.block * kPacketWords;
      float* const drawn = out + static_cast<int64_t>(a.lanes * a.block + 1) * kPacketWords;
      // this row, and past the lane's last one the rest of its block
      if (lane >= at && lane < (at == rows - 1 ? a.block : at + 1)) {
        out[lane * kPacketWords] = values[column];
        out[lane * kPacketWords + 1] = static_cast<float>(a.first_id + column);
        out[lane * kPacketWords + 2] = static_cast<float>(f.bad);
        drawn[lane * kPacketWords] = __int_as_float(__double2loint(f.score));
        drawn[lane * kPacketWords + 1] = __int_as_float(__double2hiint(f.score));
        drawn[lane * kPacketWords + 2] = f.token == kNone ? 0.f : static_cast<float>(f.token);
      }
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == kThreads - 1) {  // [nonzero words, Engram, largest C2]
    int bad = 0, most = 0;
#pragma unroll
    for (int i = 0; i < 1 + kMaxStates; ++i) {
      if (i >= a.words) break;
      const int word = *a.status[i];
      bad += word != 0;
      if (i == 1 || (i > 1 && word > most)) most = word;
    }
    float* const out = a.out + static_cast<int64_t>(a.lanes) * a.block * kPacketWords;
    out[0] = static_cast<float>(bad);
    out[1] = static_cast<float>(*a.status[0]);
    out[2] = static_cast<float>(most);
  }
}

__global__ void accept_kernel(const Accept a) {
  __shared__ int64_t tokens[kThreads];
  __shared__ bool error[kThreads], go[kThreads];
  const int i = threadIdx.x / kMaxBlock, j = threadIdx.x % kMaxBlock;
  const bool live = i < a.lanes;
  if (live && j < a.block) {
    const int64_t at = static_cast<int64_t>(i * a.block + j) * kPacketWords;
    const int64_t draws = static_cast<int64_t>(a.bucket * a.block + 1) * kPacketWords;
    float best = a.packets[at], id = a.packets[at + 1];
    bool bad = a.packets[at + 2] != 0.f;
    for (int r = 1; r < a.world; ++r) {  // the first maximum over the ranks, a NaN above any number
      const float* const p = a.packets + r * a.stride + at;
      const float v = p[0];
      if (v > best || (v != v && best == best)) best = v, id = p[1];
      bad |= p[2] != 0.f;
    }
    int64_t token = static_cast<int64_t>(id);
    if (a.pick[i] >= 0) token = a.sampled[a.pick[i] * a.block + j];
    else if (a.pick[i] == kFrameDraw) {
      double most = 0.;
      for (int r = 0; r < a.world; ++r) {
        const float* const p = a.packets + r * a.stride + draws + at;
        const double score = __hiloint2double(__float_as_int(p[1]), __float_as_int(p[0]));
        if (r == 0 || score > most) most = score, token = static_cast<int64_t>(p[2]);
      }
    }
    tokens[threadIdx.x] = token;
    error[threadIdx.x] = bad || !isfinite(best);
  }
  __syncthreads();
  if (live && j == 0 && a.pick[i] == kFrameDraw) {  // ds41_reject.resolve_block
    int64_t* const own = tokens + i * kMaxBlock;
    int end = -1;
    for (int b = 0; b < a.block; ++b)
      if (own[b] >= kBlockToken) end = b;
    for (int b = end + 1; b < a.block; ++b) error[i * kMaxBlock + b] |= own[b] == -1;
    if (end >= 0) {
      own[end] -= kBlockToken;
      for (int b = 0; b < end; ++b) own[b] = a.drafts[i * a.draft_stride + b];
    }
  }
  __syncthreads();
  if (live && j < a.block) {
    const int64_t token = tokens[threadIdx.x];
    bool ends = false;
    for (int e = 0; e < a.ends; ++e) ends |= ((a.stop[i] >> e) & 1) && token == a.end[e];
    go[threadIdx.x] = j + 1 < a.block && j + 1 < a.room[i] && !ends && token == a.drafts[i * a.draft_stride + j];
  }
  __syncthreads();
  if (live && j == 0) {
    const int base = i * kMaxBlock;
    int count = 1;
    bool failed = a.room[i] <= 0 || error[base];
    while (count < a.block && go[base + count - 1]) failed |= error[base + count++];
    int64_t* const staged = a.staged + i;
    if (!failed) staged[0] = tokens[base + count - 1];
    else count = 0;
    staged[a.bucket] += count;
    staged[3 * a.bucket] = count;
    staged[4 * a.bucket] = staged[2 * a.bucket];
    a.counts[i] = count;
  }
  if (threadIdx.x == kThreads - 1 && a.expert_row >= 0) a.staged[static_cast<int64_t>(a.expert_row) * a.bucket] = a.expert_flag;
}

// Part 0 .. states - 1: a C2 state; the part after: the Engram history; every part: its share of the layers' rings and of
// the request's page table.
__global__ void commit_kernel(const Commit a) {
  const int lane = blockIdx.x / kCommitParts, part = blockIdx.x % kCommitParts, t = threadIdx.x;
  if (a.next) {
    const int64_t owner = a.next[lane];
    if (part == 0 && t == 0) a.requests[lane] = static_cast<int>(owner);
    if (owner >= 0 && owner <= a.slot_count)
      for (int p = part * kThreads + t; p < a.page_count; p += kCommitParts * kThreads)
        a.tables[static_cast<int64_t>(lane) * a.page_count + p] = a.pages[owner * a.page_count + p];
  }
  const int64_t slot = a.slots[lane], count = a.counts[lane];
  if (slot < 0 || slot >= a.slot_count || count < 0) return;
  const int64_t n = a.kept_rows[slot];
  const bool full = n >= a.J - 1, bad = n <= 0 || count > n || (full && count != n);
  const int64_t kept = slot * a.J + (full ? a.J - 1 : count);
  if (part < a.states) {
    const C2& s = a.state[part];
    if (bad) {
      if (t == 0) atomicOr(s.error, 4);
    } else {
      static_assert(kThreads * sizeof(uint4) == 2 * kLatent * sizeof(float), "a quad a thread");
      reinterpret_cast<uint4*>(s.partial + slot * 2 * kLatent)[t] = reinterpret_cast<const uint4*>(s.kept + kept * 2 * kLatent)[t];
      if (t == 0) s.committed[slot] = s.positions[kept];
    }
  } else if (part == a.states) {
    if (bad) {
      if (t == 0) atomicOr(a.error, 4);
    } else if (t < 4) {
      a.history[slot * 4 + t] = a.histories[kept * 4 + t];
    }
  }
  const int rows = a.J - 2;
  if (n > rows) return;  // a block of more rows was not backed up
  const int rejected = count < n ? static_cast<int>(n - count) : 0, quads = a.row_quads;
  const int layers = (a.layers - part + kCommitParts - 1) / kCommitParts;
  for (int at = t; at < layers * rejected * quads; at += kThreads) {
    const int layer = at / (rejected * quads) * kCommitParts + part, j = static_cast<int>(count) + at / quads % rejected;
    const int64_t position = a.saved[slot * rows + j];
    if (position < 0) continue;
    uint4* const ring = reinterpret_cast<uint4*>(a.rings[layer]);
    ring[(slot * a.ring_rows + position % a.ring_rows) * quads + at % quads] =
        a.backup[((static_cast<int64_t>(layer) * (a.slot_count + 1) + slot) * rows + j) * quads + at % quads];
  }
}
// The rows of a frame from its lanes' drafts (dspark_graph.shared_rows, chosen_size, stepwise_size and extended_drafts state the
// rules): the continuation of drafts that a staged copy tells, every draft's chance and its rank among all of them, the row count
// worth most, and the frame's row tensors, by one CTA: thread (lane, j).
__global__ void layout_kernel(const Layout a) {
  __shared__ int64_t draft[kMaxLanes][kMaxBlock];
  __shared__ float factor[kMaxLanes][kMaxBlock], chance[kMaxLanes][kMaxBlock], worth[kMaxSizes];
  __shared__ int ahead[kMaxLanes][kMaxBlock], differs[kMaxLanes], rows[kMaxLanes], start[kMaxLanes], chosen;
  __shared__ float steady[kMaxLanes][kMaxBlock], guess[kMaxLanes][kMaxBlock], gain[kMaxLanes][kMaxBlock];
  __shared__ float fixed[kMaxLanes][kMaxBlock];
  __shared__ int above[kMaxLanes][kMaxBlock];
  const int t = threadIdx.x, lane = t / kMaxBlock, j = t % kMaxBlock;
  const bool mine = lane < a.lanes, there = mine && j < a.depth, own = j < a.own;
  const int64_t slot = mine ? a.staged[2 * a.lanes + lane] : a.scratch, first = mine ? a.staged[a.lanes + lane] : 0;
  const bool live = slot != a.scratch;
  if (j == 0) differs[lane] = 0;
  __syncthreads();
  int64_t token = there && own ? a.drafts[lane * a.draft_stride + j] : 0, told = -1;
  float logit = there && own ? a.confidence[lane * a.confidence_stride + j] : 0.f;
  if (a.copies && there) {
    const int64_t* const row = a.copies + slot * a.copies_stride;
    const int64_t at = first - row[0] + 1 + j;
    if (at >= 0 && at < a.copy_tokens) told = row[1 + at];
    if (own && told != token) differs[lane] = 1;
  }
  __syncthreads();
  if (there && !own) {
    const bool more = !differs[lane] && told >= 0;
    token = more ? told : 0;
    logit = more ? a.copy_logit : -INFINITY;
  }
  draft[lane][j] = token;
  factor[lane][j] = logit == logit ? 1.f / (1.f + expf(-logit)) : 0.f;
  __syncthreads();
  float own_chance = live ? 1.f : 0.f;
  for (int k = 0; k <= j; ++k) own_chance *= factor[lane][k];
  chance[lane][j] = own_chance;
  __syncthreads();
  int before = 0;
  if (there)
    for (int i = 0; i < a.lanes; ++i)
      for (int k = 0; k < a.depth; ++k)
        before += chance[i][k] > own_chance || (chance[i][k] == own_chance && (k < j || (k == j && i < lane)));
  ahead[lane][j] = before;
  __syncthreads();
  // A lane whose drafts are tested may not have one verified, or left out, for what it is. So a frame with such a lane decides
  // count by count (dspark_graph.stepwise_size), each time by what the drafts verified so far tell. One lane whose smallest count
  // holds every draft of the head has nothing to hide: the choice is about its copies alone.
  bool stepwise = false;
  if (a.steady && a.sizes > 1 && a.forced == -1 && (a.lanes > 1 || a.size[0] < a.own + 1))
    for (int i = 0; i < a.lanes; ++i) stepwise |= a.staged[kRejectRow * a.lanes + i] != 0;
  if (stepwise) {
    const bool tested = mine && a.staged[kRejectRow * a.lanes + lane] != 0;
    const float blind = there && own ? a.steady[lane * a.own + j] : -INFINITY;
    steady[lane][j] = blind == blind ? 1.f / (1.f + expf(-blind)) : 0.f;
    if (t == 0) chosen = 0;
    __syncthreads();
    for (int s = 0; s + 1 < a.sizes; ++s) {
      const int from = a.size[s] - a.lanes, to = a.size[s + 1] - a.lanes;
      int in = 0;  // the lane's drafts that count s verifies: a prefix, and all that may be read of a tested lane
      for (int k = 0; k < a.depth; ++k) in += ahead[lane][k] < from;
      float value = live && there ? 1.f : 0.f;
      for (int k = 0; k <= j; ++k) value *= !tested || k <= in || in >= a.own ? factor[lane][k] : steady[lane][k];
      guess[lane][j] = value;
      __syncthreads();
      int higher = 0;
      if (there)
        for (int i = 0; i < a.lanes; ++i)
          for (int k = 0; k < a.depth; ++k)
            higher += guess[i][k] > value || (guess[i][k] == value && (k < j || (k == j && i < lane)));
      gain[lane][j] = there && higher >= from && higher < to ? value - a.price : 0.f;
      __syncthreads();
      if (t == 0) {
        float sum = 0.f;
        for (int k = 0; k < a.depth; ++k)
          for (int i = 0; i < a.lanes; ++i) sum += gain[i][k];
        if (sum > 0.f) chosen = s + 1;
      }
      __syncthreads();
      if (chosen == s) break;  // its next write is two barriers away
    }
  } else {
  // experiment only: the rule of python-0.6 (forced -2)
    bool anchored = false;
    if (a.forced == -2 && a.steady && (a.lanes > 1 || a.size[0] < a.own + 1))
      for (int i = 0; i < a.lanes; ++i) anchored |= a.staged[kRejectRow * a.lanes + i] != 0;
    if (anchored) {
      float value = live && there && own ? 1.f : 0.f;
      if (value > 0.f)
        for (int k = 0; k <= j; ++k) {
          const float logit = a.steady[lane * a.own + k];
          value *= logit == logit ? 1.f / (1.f + expf(-logit)) : 0.f;
        }
      fixed[lane][j] = value;
      __syncthreads();
      int higher = 0;
      if (there)
        for (int i = 0; i < a.lanes; ++i)
          for (int k = 0; k < a.depth; ++k)
            higher += fixed[i][k] > value || (fixed[i][k] == value && (k < j || (k == j && i < lane)));
      above[lane][j] = higher;
      __syncthreads();
    }
    if (t < a.sizes) {
      float sum = 0.f;
      for (int k = 0; k < a.depth; ++k)
        for (int i = 0; i < a.lanes; ++i)
          if ((anchored ? above[i][k] : ahead[i][k]) < a.size[t] - a.lanes) sum += (anchored ? fixed[i][k] : chance[i][k]) - a.price;
      worth[t] = sum;
    }
    __syncthreads();
    if (t == 0) {
      int best = 0;
      for (int s = 1; s < a.sizes; ++s)
        if (worth[s] > worth[best]) best = s;
      chosen = a.forced < 0 ? best : a.forced;
    }
  }
  __syncthreads();
  if (t < a.sizes) a.flags[t] = t == chosen;
  if (j == 0 && mine) {
    int count = 1;
    for (int k = 0; k < a.depth; ++k) count += ahead[lane][k] < a.size[chosen] - a.lanes;
    rows[lane] = count;
  }
  __syncthreads();
  if (t == 0)
    for (int i = 0, at = 0; i < a.lanes; ++i) {
      start[i] = at;
      at += rows[i];
    }
  __syncthreads();
  if (!mine || j > a.depth) return;
  const bool on = j < rows[lane];
  const int at = start[lane] + j;
  if (j == 0) {
    a.qsl[lane + 1] = start[lane] + rows[lane];
    token = a.staged[lane];
  } else {
    token = draft[lane][j - 1];
    a.kept[lane * a.depth + j - 1] = on ? token : -1;
  }
  a.row_of[lane * (a.depth + 1) + j] = on ? at : start[lane] + rows[lane] - 1;
  if (!on) return;
  a.ids[at] = token;
  a.positions[at] = first + j;
  a.valid[at] = live;
  a.token_req[at] = lane;
  a.owners[at] = slot;
  if (t == 0 && a.post) {
    for (int i = 0; i < a.lanes; ++i)
      for (int k = 0; k < a.depth; ++k) a.post[i * a.depth + k] = k + 1 < rows[i] ? draft[i][k] : -1;
    __threadfence_system();
    *static_cast<volatile int64_t*>(a.post + kPosted) = ++*a.frames;
  }
}
static_assert(kMaxLanes * kMaxBlock == kThreads);

}  // namespace

cudaError_t finish(const Finish& a, cudaStream_t stream) {
  finish_kernel<<<a.rows * kParts, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}
cudaError_t layout(const Layout& a, cudaStream_t stream) {
  layout_kernel<<<1, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}
cudaError_t accept(const Accept& a, cudaStream_t stream) {
  accept_kernel<<<1, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}
cudaError_t commit(const Commit& a, cudaStream_t stream) {
  commit_kernel<<<a.lanes * kCommitParts, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

}  // namespace ds41_round
