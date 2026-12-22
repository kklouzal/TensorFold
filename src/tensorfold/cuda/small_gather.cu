// Low-latency all-gather for small per-rank payloads over CUDA IPC peer mailboxes.
//
// Protocol (the "LL" line format of NCCL, and the generation-tagged packet idea
// of 1Cat-vLLM's Apache-2.0 csrc/sm70_ring_collectives.cu; no code is copied):
// every 8 payload bytes travel as one 16-byte line {d0, flag, d1, flag}. Each
// 8-byte half is written by a single store and so is observed whole; a reader
// accepts a line only when both flags equal the call's generation. Data and
// its validity therefore arrive together: no separate flag, fence or host step.
//
// Mailbox (one cudaMalloc per rank, exported once through cudaIpc):
//   line[(parity * world + source) * capacity + index], parity = generation & 1.
// Exactly one writer exists per mailbox line: the source itself (NVLink
// neighbour) or the one relay assigned to that line, which is an NVLink
// neighbour of both ends and forwards the line as soon as it receives it.
//
// Generations: state[0] holds the last completed generation (0 = none). The
// next is state[0] + 1, except that 0xFFFFFFFF is followed by 2: generations
// are never 0 (the cleared-slot value) and consecutive calls always alternate
// parity (odd 0xFFFFFFFF -> even 2; wrapping to 1 would repeat odd parity).
//
// Reuse ordering: consecutive calls use disjoint parity slots, so call g+1
// never writes a slot that call g may still read. A writer reaches the next
// call of g's parity (g+2 in sequence) only after its own call g+1 received every
// rank's g+1 data, so each destination had already started call g+1 and (stream
// order) finished every read of call g. A reader clears each consumed line to
// zero, so a slot holds either zero or the line of its pending call; a stale
// line therefore never matches, whatever generation values wrap reuses.
//
// Requirement: on each rank, calls on one communicator are stream-ordered (each
// starts after the previous completes). Consecutive eager calls, or calls in the
// same capture, on different streams are joined here with an event. Every rank
// issues the same sequence of calls on a communicator.
//
// Progress and residency: a receiving block spins until its peers publish, so
// every launch must eventually have all its blocks running. One launch is
// bounded to half of the device's resident blocks (occupancy x SMs / 2): on an
// otherwise idle device its whole grid is co-resident, and two communicators'
// spinning launches on concurrent streams (e.g. tensor- and expert-parallel
// groups, dispatched in any order) also fit together. When other kernels hold
// SMs, the row order below (sender, NVLink sources, relayed sources) still
// progresses provided blocks of a launch are dispatched in blockIdx order;
// that is observed hardware behaviour, not a documented CUDA guarantee. More
// than two concurrently spinning communicators per device are unsupported (as
// for NCCL kernels on concurrent streams).
//
// Bounded waits: a wait ends when its line or flag arrives, when the host sets
// the communicator's abort flag (SmallGather::abort, before an aborting close:
// outputs undefined), or after kSpinLimitNs without arrival. A peer that died
// or fell out of step otherwise leaves the waiting kernel spinning forever while
// its host thread may be blocked on the device. Past the limit the waiting
// thread prints its rank, the source it awaited and the generation, then traps:
// the context fails at the host's next synchronization (as a device assert), so
// every rank still waiting fails the same way instead of hanging. The checks run
// every 1024 spins of a wait that has not ended, never on an arrived line (small_gather_lines.cuh).
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

#include "small_gather_launch.h"
#include "small_gather_lines.cuh"

namespace {

using namespace tensorfold::small_gather;

__device__ __forceinline__ uint2 read_payload(const unsigned char* p, long long remaining) {
  if (remaining >= 8 && (reinterpret_cast<uintptr_t>(p) & 7u) == 0) return *reinterpret_cast<const uint2*>(p);
  uint32_t word[2] = {0u, 0u};
  const int count = remaining < 8 ? int(remaining) : 8;
  for (int k = 0; k < count; ++k) word[k >> 2] |= uint32_t(p[k]) << ((k & 3) * 8);
  return make_uint2(word[0], word[1]);
}

__device__ __forceinline__ void write_payload(unsigned char* p, long long remaining, uint32_t lo, uint32_t hi) {
  if (remaining >= 8 && (reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
    *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
    return;
  }
  const int count = remaining < 8 ? int(remaining) : 8;
  for (int k = 0; k < count; ++k) p[k] = (unsigned char)(((k < 4 ? lo : hi) >> ((k & 3) * 8)) & 255u);
}

// Every block's view of the call's generation: state[0] + 1, skipping 0 and keeping parity alternating (header).
template <class T>
__device__ __forceinline__ T call_generation(const T* state) {
  __shared__ T shared_generation;
  if (threadIdx.x == 0) {
    const T next = *reinterpret_cast<const volatile T*>(state) + 1u;
    shared_generation = next == 0u ? 2u : next;
  }
  __syncthreads();
  return shared_generation;
}

// The call's end in every block: unless a thread aborted (the communicator is being torn down and its outputs are
// undefined), the block takes a completion ticket and the last block publishes the generation in state[0]. Every
// block read state[0] (call_generation) before taking its ticket.
template <class T>
__device__ __forceinline__ void complete_call(T* state, T generation, bool aborted) {
  if (__syncthreads_or(aborted) == 0 && threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(reinterpret_cast<uint32_t*>(state + 1), 1u) == gridDim.x * gridDim.y - 1) {
      state[1] = 0u;
      state[0] = generation;
    }
  }
}

__global__ void __launch_bounds__(kThreads) small_gather_kernel(Params p) {
  const uint32_t generation = call_generation(p.state);
  const long long parity_base = (long long)(generation & 1u) * p.world;
  // Row order[0] == rank publishes this rank's lines; every other row receives
  // (and relays) one source's lines. Rows are ordered sender, NVLink sources,
  // relayed sources: a row waits only on earlier classes of rows elsewhere, so
  // blockIdx-order dispatch progresses even when the grid is not resident (header).
  const int source = p.order[blockIdx.y];
  const long long slot_base = (parity_base + source) * p.capacity;
  const long long stride = (long long)gridDim.x * blockDim.x;
  bool aborted = false;
  if (source == p.rank) {
    const bool in_place = p.send == p.recv + (long long)p.rank * p.bytes;
    for (long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x; index < p.lines; index += stride) {
      const long long offset = index * 8, remaining = p.bytes - offset;
      const uint2 mine = read_payload(p.send + offset, remaining);
      const uint4 line = make_uint4(mine.x, generation, mine.y, generation);
      for (uint32_t mask = p.direct; mask; mask &= mask - 1)
        store_line(p.mailbox[__ffs(mask) - 1] + slot_base + index, line);
      if (!in_place) write_payload(p.recv + (long long)p.rank * p.bytes + offset, remaining, mine.x, mine.y);
    }
  } else {
    for (long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x; index < p.lines && !aborted;
         index += stride) {
      uint4* local = p.mailbox[p.rank] + slot_base + index;
      uint4 value = load_line(local);
      unsigned long long since = 0ull;
      for (uint32_t spins = 1; value.y != generation || value.w != generation; ++spins) {
        if ((spins & 1023u) == 0u && !keep_spinning(p.abort, since, p.rank, source, generation)) {
          aborted = true;
          break;
        }
        value = load_line(local);
      }
      if (aborted) break;
      for (uint32_t out = p.forward[index % kSplit][source]; out; out &= out - 1)
        store_line(p.mailbox[__ffs(out) - 1] + slot_base + index, value);
      store_line(local, make_uint4(0u, 0u, 0u, 0u));
      const long long offset = index * 8;
      write_payload(p.recv + (long long)source * p.bytes + offset, p.bytes - offset, value.x, value.z);
    }
  }
  complete_call(p.state, generation, aborted);
}


// Row all-reduce of FP32 partials [rows, dims] into FP16 (or, with f32, FP32) sums, on the same mailboxes and
// generation sequence as the gather (each call is one generation; the reuse-ordering argument above holds: every
// rank receives every other rank's phase-2 lines, so each destination has started the call).
// Phase 1 (reduce-scatter): rank s sends columns [j * slice, (j + 1) * slice) of every row to their
// owner j; a non-neighbour owner is reached through relay via[i % kSplit][j], which holds the line in
// its transit region and forwards it. The owner sums the world partials in rank order 0..world-1 (the
// exact FP32 sequence the gathered consumer used), rounds once to FP16 and (phase 2) publishes four
// sums per line to every rank, relayed as in the gather; with f32 it publishes the two FP32 sums of each
// phase-1 line unrounded (bitwise the gathered consumer's sums). Slot (parity, source) of a mailbox holds:
//   [0, L)                    phase-1 lines from `source` for this mailbox's own slice
//   [L + o * L, L + (o+1)*L)  transit lines from `source` to its o-th non-neighbour (relays only)
//   [(1 + nb) * L, + L / 2)   phase-2 lines of `source`'s summed slice ([(1 + nb) * L, + L) with f32)
// with L = rows * slice / 2. Rows (blockIdx.y): 0 sender, 1 transit relay, 2 reducer, then one row per
// phase-2 source (NVLink sources first): each waits only on earlier rows elsewhere (header argument).
// ReduceParams (small_gather_launch.h) carries the routes above.

__global__ void __launch_bounds__(kThreads) small_allreduce_kernel(ReduceParams q) {
  const Params& p = q.base;
  const uint32_t generation = call_generation(p.state);
  const long long parity_base = (long long)(generation & 1u) * p.world;
  const long long L = q.lines, half_lines = L / 2, per_row = q.slice / 2;
  const long long stride = (long long)gridDim.x * blockDim.x;
  const long long first = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long phase2 = (1 + q.neighbours_max) * L;
  bool aborted = false;
  const int role = blockIdx.y;
  if (role == 0) {  // sender: this rank's slice of every other owner
    for (int owner = 0; owner < p.world; ++owner) {
      if (owner == p.rank) continue;
      const long long slot = (parity_base + p.rank) * p.capacity;
      for (long long i = first; i < L; i += stride) {
        const long long r = i / per_row, c = owner * q.slice + (i % per_row) * 2;
        const float2 v = *reinterpret_cast<const float2*>(q.send + r * q.dims + c);
        const uint4 line = make_uint4(__float_as_uint(v.x), generation, __float_as_uint(v.y), generation);
        const int relay = q.via[i % kSplit][owner];
        if (relay < 0) store_line(p.mailbox[owner] + slot + i, line);
        else store_line(p.mailbox[relay] + slot + L + q.ordinal[p.rank][owner] * L + i, line);
      }
    }
  } else if (role == 1) {  // transit relay: each thread forwards one (source, destination, line) item
    const long long items = (long long)p.world * q.neighbours_max * L;
    for (long long item = first; item < items && !aborted; item += stride) {
      const int source = int(item / (q.neighbours_max * L)), o = int(item / L % q.neighbours_max);
      const long long i = item % L;
      const int destination = q.far[source][o];
      if (source == p.rank || destination < 0 || destination == p.rank
          || !(p.forward[i % kSplit][source] >> destination & 1u))
        continue;
      const long long slot = (parity_base + source) * p.capacity;
      uint4* local = p.mailbox[p.rank] + slot + L + o * L + i;
      uint4 value;
      if (!wait_line(local, generation, p.abort, value, p.rank, source)) { aborted = true; break; }
      store_line(p.mailbox[destination] + slot + i, value);
      store_line(local, make_uint4(0u, 0u, 0u, 0u));
    }
  } else if (role == 2) {  // reducer: one phase-1 line per thread; lane pairs form one phase-2 line
    const int lane = threadIdx.x & 31;
    const long long padded = (L + 31) / 32 * 32;  // whole warps take part in the pairing shuffle
    for (long long i = first; i < padded; i += stride) {
      const bool live = i < L && !aborted;
      float a = 0.f, b = 0.f;
      if (live) {
        const long long r = i / per_row, c = p.rank * q.slice + (i % per_row) * 2;
        uint4 value[kMaxWorld];
        #pragma unroll
        for (int source = 0; source < kMaxWorld; ++source)  // every peer's line requested at once
          if (source < p.world && source != p.rank)
            value[source] = load_line(p.mailbox[p.rank] + (parity_base + source) * p.capacity + i);
        #pragma unroll
        for (int source = 0; source < kMaxWorld; ++source) {
          if (source >= p.world || aborted) continue;
          float x, y;
          if (source == p.rank) {
            const float2 v = *reinterpret_cast<const float2*>(q.send + r * q.dims + c);
            x = v.x; y = v.y;
          } else {
            uint4* local = p.mailbox[p.rank] + (parity_base + source) * p.capacity + i;
            if (value[source].y != generation || value[source].w != generation)
              if (!wait_line(local, generation, p.abort, value[source], p.rank, source)) { aborted = true; continue; }
            store_line(local, make_uint4(0u, 0u, 0u, 0u));
            x = __uint_as_float(value[source].x); y = __uint_as_float(value[source].z);
          }
          if (source == 0) { a = x; b = y; } else { a = a + x; b = b + y; }  // rank order, as the consumer
        }
      }
      if (q.f32) {  // phase-2 line i: the two FP32 sums (warp-uniform branch: the shuffle below is skipped whole)
        if (live && !aborted) {
          const uint4 line = make_uint4(__float_as_uint(a), generation, __float_as_uint(b), generation);
          const long long slot = (parity_base + p.rank) * p.capacity + phase2;
          for (uint32_t mask = p.direct; mask; mask &= mask - 1)
            store_line(p.mailbox[__ffs(mask) - 1] + slot + i, line);
          const long long r = i / per_row, c = p.rank * q.slice + (i % per_row) * 2;
          *reinterpret_cast<float2*>(static_cast<float*>(q.recv) + r * q.dims + c) = make_float2(a, b);
        }
        continue;
      }
      const __half2 pair = __floats2half2_rn(a, b);
      const uint32_t word = *reinterpret_cast<const uint32_t*>(&pair);
      const uint32_t next = __shfl_down_sync(0xffffffffu, word, 1);
      if (live && !aborted && (lane & 1) == 0) {  // i even: lines i and i + 1 (same row) form phase-2 line i/2
        const long long h = i / 2;
        const uint4 line = make_uint4(word, generation, next, generation);
        const long long slot = (parity_base + p.rank) * p.capacity + phase2;
        for (uint32_t mask = p.direct; mask; mask &= mask - 1)
          store_line(p.mailbox[__ffs(mask) - 1] + slot + h, line);
        const long long r = i / per_row, c = p.rank * q.slice + (i % per_row) * 2;
        *reinterpret_cast<uint2*>(static_cast<__half*>(q.recv) + r * q.dims + c) = make_uint2(word, next);
      }
    }
  } else {  // phase-2 receiver of one source's summed slice
    const int source = p.order[role - 2];  // order[1..] are the other ranks, NVLink sources first
    const long long slot = (parity_base + source) * p.capacity + phase2;
    const long long phase2_lines = q.f32 ? L : half_lines;
    for (long long h = first; h < phase2_lines && !aborted; h += stride) {
      uint4* local = p.mailbox[p.rank] + slot + h;
      uint4 value;
      if (!wait_line(local, generation, p.abort, value, p.rank, source)) { aborted = true; break; }
      for (uint32_t out = p.forward[h % kSplit][source]; out; out &= out - 1)
        store_line(p.mailbox[__ffs(out) - 1] + slot + h, value);
      store_line(local, make_uint4(0u, 0u, 0u, 0u));
      if (q.f32) {  // line h: phase-1 line h's two FP32 sums
        const long long r = h / per_row, c = source * q.slice + (h % per_row) * 2;
        *reinterpret_cast<uint2*>(static_cast<float*>(q.recv) + r * q.dims + c) = make_uint2(value.x, value.z);
      } else {
        const long long r = (2 * h) / per_row, c = source * q.slice + ((2 * h) % per_row) * 2;
        *reinterpret_cast<uint2*>(static_cast<__half*>(q.recv) + r * q.dims + c) = make_uint2(value.x, value.z);
      }
    }
  }
  complete_call(p.state, generation, aborted);
}

// Hierarchical row all-reduce of FP32 partials [rows, dims] for a cohort whose two halves {0..h-1} and
// {h..2h-1} (h = world / 2) are each fully NVLink-connected and whose rank i is linked to rank (i + h) % world
// (the V100 hybrid cube mesh: two fully connected quads plus i <-> i + 4). Every hop is one NVLink; a line
// takes three hops instead of the relayed reduce-scatter / all-gather's four, and each sends a quarter of the
// row per peer (half: dims / h columns, "part" m belongs to half-member m):
//   stage 1  rank (half H, member m) sends part j of its partials to member j of its own half (j != m);
//            member m sums its part over its half in member order: S_H = x_{H,0} + ... + x_{H,h-1} (FP32);
//   stage 2  it exchanges S_H with its partner (member m of the other half), and both form
//            S_0 + S_1 (half 0 first; FP32 addition is commutative, so the partners' bits agree);
//   stage 3  it rounds once to FP16 (or keeps FP32 with f32) and publishes part m to its half's members.
// The sums therefore associate as (x0 + .. + x_{h-1}) + (x_h + .. + x_{world-1}), identical on every rank but
// not the rank-ordered sequence of small_allreduce_kernel. Slot (parity, sender) of a mailbox holds, from a
// half-member, its stage-1 lines [0, L) and stage-3 lines [L, L + L3); from the partner, only its stage-2
// lines [0, L); L = rows * part / 2, L3 = L (f32) or L / 2. Every line written is consumed and cleared in the call.
// Reuse ordering (header): a rank completes the call only after its half-members' stage-1 lines and its
// partner's stage-2 lines arrived, and the partner sent those only after every member of the other half
// published stage 1; so every rank has started the call (the header's condition), also on cohorts with NVLinks
// beyond these (hierarchical() admits them; the other kernels then write to ranks this one never hears from).
// Progress: each stage stores its lines before it waits, and the thread of line i waits only on lines i of
// other ranks, handled there by the same thread (same grid on every rank), so blockIdx-order dispatch
// progresses as the header requires.
// Two partial columns (r, c), (r, c + 1) at element offset `at`: FP32 send, or with an addend the FP32 sums of two
// FP16 rows (add_halves' a.float() + b.float(), the same bits).
__device__ __forceinline__ float2 hier_partial(const HierParams& q, long long at) {
  if (q.addend == nullptr) return *reinterpret_cast<const float2*>(static_cast<const float*>(q.send) + at);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(static_cast<const __half*>(q.send) + at));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(q.addend + at));
  return make_float2(a.x + b.x, a.y + b.y);
}

__global__ void __launch_bounds__(kThreads) hier_allreduce_kernel(HierParams q) {
  const Params& p = q.base;
  const uint32_t generation = call_generation(p.state);
  const long long parity_base = (long long)(generation & 1u) * p.world;
  const int half = p.world / 2, member = p.rank % half, first_rank = p.rank - member;
  const int partner = (p.rank + half) % p.world;
  const long long L = q.lines, per_row = q.part / 2;
  const long long stride = (long long)gridDim.x * blockDim.x;
  const long long padded = (L + 31) / 32 * 32;  // whole warps take part in the FP16 pairing shuffle
  const long long own_slot = (parity_base + p.rank) * p.capacity;
  const int lane = threadIdx.x & 31;
  bool aborted = false;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < padded; i += stride) {
    const bool live = i < L;
    const long long r = i / per_row, c = (i % per_row) * 2;
    float a = 0.f, b = 0.f;
    if (live && !aborted) {
      const long long row = r * q.dims + c;
      for (int j = 0; j < half; ++j) {  // stage 1
        if (j == member) continue;
        const float2 v = hier_partial(q, row + j * q.part);
        store_line(p.mailbox[first_rank + j] + own_slot + i,
                   make_uint4(__float_as_uint(v.x), generation, __float_as_uint(v.y), generation));
      }
      uint4 value[kMaxWorld / 2];
      #pragma unroll
      for (int j = 0; j < kMaxWorld / 2; ++j)  // every member's line requested at once
        if (j < half && j != member)
          value[j] = load_line(p.mailbox[p.rank] + (parity_base + first_rank + j) * p.capacity + i);
      #pragma unroll
      for (int j = 0; j < kMaxWorld / 2; ++j) {
        if (j >= half || aborted) continue;
        float x, y;
        if (j == member) {
          const float2 v = hier_partial(q, row + member * q.part);
          x = v.x; y = v.y;
        } else {
          uint4* local = p.mailbox[p.rank] + (parity_base + first_rank + j) * p.capacity + i;
          if (value[j].y != generation || value[j].w != generation)
            if (!wait_line(local, generation, p.abort, value[j], p.rank, first_rank + j)) { aborted = true; continue; }
          store_line(local, make_uint4(0u, 0u, 0u, 0u));
          x = __uint_as_float(value[j].x); y = __uint_as_float(value[j].z);
        }
        if (j == 0) { a = x; b = y; } else { a = a + x; b = b + y; }  // member order
      }
      if (!aborted) {  // stage 2
        store_line(p.mailbox[partner] + own_slot + i,
                   make_uint4(__float_as_uint(a), generation, __float_as_uint(b), generation));
        uint4* local = p.mailbox[p.rank] + (parity_base + partner) * p.capacity + i;
        uint4 other;
        if (wait_line(local, generation, p.abort, other, p.rank, partner)) {
          store_line(local, make_uint4(0u, 0u, 0u, 0u));
          const float x = __uint_as_float(other.x), y = __uint_as_float(other.z);
          if (p.rank < half) { a = a + x; b = b + y; } else { a = x + a; b = y + b; }  // half 0 first
        } else {
          aborted = true;
        }
      }
    }
    // Stage 3: publish part `member`, then receive the half's other parts of the same line index.
    float* out32 = static_cast<float*>(q.recv);
    __half* out16 = static_cast<__half*>(q.recv);
    if (q.f32) {  // warp-uniform branch
      if (live && !aborted) {
        const uint4 line = make_uint4(__float_as_uint(a), generation, __float_as_uint(b), generation);
        for (int j = 0; j < half; ++j)
          if (j != member) store_line(p.mailbox[first_rank + j] + own_slot + L + i, line);
        *reinterpret_cast<float2*>(out32 + r * q.dims + member * q.part + c) = make_float2(a, b);
        for (int j = 0; j < half && !aborted; ++j) {
          if (j == member) continue;
          uint4* local = p.mailbox[p.rank] + (parity_base + first_rank + j) * p.capacity + L + i;
          uint4 value;
          if (!wait_line(local, generation, p.abort, value, p.rank, first_rank + j)) { aborted = true; break; }
          store_line(local, make_uint4(0u, 0u, 0u, 0u));
          *reinterpret_cast<uint2*>(out32 + r * q.dims + j * q.part + c) = make_uint2(value.x, value.z);
        }
      }
      continue;
    }
    const __half2 pair = __floats2half2_rn(a, b);
    const uint32_t word = *reinterpret_cast<const uint32_t*>(&pair);
    const uint32_t next = __shfl_down_sync(0xffffffffu, word, 1);
    if (live && !aborted && (lane & 1) == 0) {  // i even: lines i and i + 1 (same row) form stage-3 line i / 2
      const long long h = L + i / 2;
      const uint4 line = make_uint4(word, generation, next, generation);
      for (int j = 0; j < half; ++j)
        if (j != member) store_line(p.mailbox[first_rank + j] + own_slot + h, line);
      *reinterpret_cast<uint2*>(out16 + r * q.dims + member * q.part + c) = make_uint2(word, next);
      for (int j = 0; j < half && !aborted; ++j) {
        if (j == member) continue;
        uint4* local = p.mailbox[p.rank] + (parity_base + first_rank + j) * p.capacity + h;
        uint4 value;
        if (!wait_line(local, generation, p.abort, value, p.rank, first_rank + j)) { aborted = true; break; }
        store_line(local, make_uint4(0u, 0u, 0u, 0u));
        *reinterpret_cast<uint2*>(out16 + r * q.dims + j * q.part + c) = make_uint2(value.x, value.z);
      }
    }
  }
  complete_call(p.state, generation, aborted);
}

// Bulk row all-reduce: the same rank-ordered reduce-scatter / all-gather as small_allreduce_kernel, for
// rows where LL lines (half payload, one 16-byte store per 8 bytes) make the row all-reduce slower.
// Payload moves as plain 16-byte stores in (at most kMaxBulkChunks) chunks of rows; every byte travels once
// per hop. A chunk is published with the system-scope release pattern: the block's stores, a barrier,
// then thread 0 issues fence.acq_rel.sys and stores the flag; its reader spins with ld.acquire.sys on the
// flag, then a barrier, then the block reads the chunk with L2 (.cg) loads.
// Mailbox (its own allocation, mapped like the LL mailbox), per parity:
//   phase-1 inbox [source]          slice partials (FP32 [rows, slice]) from each source
//   transit [source][region]        partials a relay forwards to the source's region-th non-neighbour
//   phase-2 inbox [source]          the source's summed slice (FP16, or FP32 in a wide mailbox)
// and one flag per (parity, slot, chunk) after both parities. A flag holds the call's generation; its
// reader clears it after consuming the chunk, so a stale flag never matches (as the LL lines). Reuse
// ordering, generations and progress follow the LL kernels' header argument: every rank receives every
// other rank's phase-2 chunks in each call; rows are sender, transit relay, reducer, then phase-2
// receivers with NVLink sources first, and each row waits only on earlier rows elsewhere.
// kMaxBulkBytes / kMaxBulkChunks and BulkParams: small_gather_launch.h.

__device__ __forceinline__ uint32_t* bulk_flag(const BulkParams& q, int peer, uint32_t parity, int slot, int chunk) {
  const int slots = q.world * (2 + q.regions);
  return reinterpret_cast<uint32_t*>(q.box[peer] + q.flags)
         + ((long long)(parity * slots + slot) * kMaxBulkChunks + chunk);
}

// Slots: [0, world) phase-1 inbox of source s; world + s * regions + o transit; world * (1 + regions) + s phase-2.
__device__ __forceinline__ long long bulk_data(const BulkParams& q, uint32_t parity, int slot) {
  const int p2 = q.world * (1 + q.regions);
  return (long long)parity * q.parity_bytes
         + (slot < p2 ? (long long)slot * q.s1 : (long long)p2 * q.s1 + (long long)(slot - p2) * q.s2);
}

// Spin (acquire, system scope) until the flag in this rank's memory holds `generation` (written by `source`);
// false on abort; bounded as the LL waits (keep_spinning).
__device__ __forceinline__ bool bulk_spin(const uint32_t* flag, uint32_t generation, const volatile int* abort,
                                          int rank, int source) {
  unsigned long long since = 0ull;
  for (uint32_t spins = 1;; ++spins) {
    uint32_t value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(flag) : "memory");
    if (value == generation) return true;
    if ((spins & 1023u) == 0u && !keep_spinning(abort, since, rank, source, generation)) return false;
  }
}

// Thread 0 waits; the whole block proceeds once the flag holds `generation` (uniform result).
__device__ __forceinline__ bool bulk_wait(const uint32_t* flag, uint32_t generation, const volatile int* abort,
                                          int rank, int source) {
  __shared__ int ok;
  if (threadIdx.x == 0) ok = bulk_spin(flag, generation, abort, rank, source) ? 1 : 0;
  __syncthreads();
  const bool result = ok != 0;
  __syncthreads();  // `ok` is reused by the next wait
  return result;
}

// After this block's payload stores: barrier, then thread 0's release fence (cumulative over the block's
// stores); thread 0 then stores the flag(s) with bulk_set.
__device__ __forceinline__ void bulk_publish_fence() {
  __syncthreads();
  if (threadIdx.x == 0) asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ void bulk_set(uint32_t* flag, uint32_t value) {
  *reinterpret_cast<volatile uint32_t*>(flag) = value;
}

// Copy chunk bytes (16-byte units) from a mailbox (L2 loads: peers wrote it) to a peer mailbox.
__device__ __forceinline__ void bulk_copy(unsigned char* to, const unsigned char* from, long long bytes) {
  const uint4* src = reinterpret_cast<const uint4*>(from);
  uint4* dst = reinterpret_cast<uint4*>(to);
  for (long long e = threadIdx.x; e < bytes / 16; e += blockDim.x) dst[e] = __ldcg(src + e);
}

// Hierarchical bulk row all-reduce: hier_allreduce_kernel's three stages (quad reduce-scatter, partner exchange,
// quad all-gather) and sums, for rows where LL lines (two flags per 8 payload bytes) make it slower: the payload
// moves as plain 16-byte stores and each (row, column segment) "unit" is published with the bulk kernel's
// system-scope release pattern (bulk_publish_fence + bulk_set; readers bulk_wait, then L2 loads) and one flag per
// (parity, stage, sender member, unit) in its own mailbox (HierBulkParams):
//   per parity  stage 1 [member]   FP32 [rows, part]   partials of this rank's part from each half-member
//               stage 2            FP32 [rows, part]   the partner's half sum of this part
//               stage 3 [member]   FP16 [rows, part]   each half-member's rounded part
// then the flags. A unit's thread t holds one 4-column vector of one row; a unit waits only on the same unit of
// other ranks (same unit grid everywhere), and every received flag is cleared after its data was read. Generations,
// parity and reuse ordering are the LL kernels' (each call receives from every half-member and the partner).
__device__ __forceinline__ uint32_t* hbulk_flag(const HierBulkParams& q, int peer, uint32_t parity, int stage,
                                                int member, int unit) {
  return reinterpret_cast<uint32_t*>(q.box[peer] + q.flags)
         + (((long long)(parity * 3 + stage) * (kMaxWorld / 2) + member) * kMaxHierUnits + unit);
}

// Four partial columns at element offset `at`: FP32 send, or with an addend the FP32 sums of two FP16 rows (as
// hier_partial).
__device__ __forceinline__ float4 quad_partial(const void* send, const __half* addend, long long at) {
  if (addend == nullptr) return *reinterpret_cast<const float4*>(static_cast<const float*>(send) + at);
  const uint2 a = *reinterpret_cast<const uint2*>(static_cast<const __half*>(send) + at);
  const uint2 b = *reinterpret_cast<const uint2*>(addend + at);
  const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&a.x));
  const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&a.y));
  const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&b.x));
  const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&b.y));
  return make_float4(a0.x + b0.x, a0.y + b0.y, a1.x + b1.x, a1.y + b1.y);
}

__global__ void __launch_bounds__(kThreads) hier_bulk_kernel(HierBulkParams q) {
  const uint32_t generation = call_generation(q.state), parity = generation & 1u;
  const int half = q.world / 2, member = q.rank % half, first_rank = q.rank - member;
  const int partner = (q.rank + half) % q.world;
  const long long s1 = q.s1, s3 = s1 / 2;
  const long long base = (long long)parity * q.parity_bytes;
  const long long stage1 = base, stage2 = base + half * s1, stage3 = base + (half + 1) * s1;
  const int vecs = q.part / 4;  // 4-column vectors per row of a part
  bool aborted = false;
  for (int u = blockIdx.x; u < q.units && !aborted; u += gridDim.x) {
    const int r = u / q.segments, seg = u % q.segments;
    const int v = seg * q.segment + threadIdx.x;
    const bool live = threadIdx.x < q.segment && v < vecs;
    const long long cell = (long long)r * q.part + 4ll * v;  // element offset of this thread's vector in a part
    const long long row = (long long)r * q.dims;
    // Stage 1: this rank's partials of every other member's part.
    for (int j = 0; j < half; ++j) {
      if (j == member || !live) continue;
      const float4 x = quad_partial(q.send, q.addend, row + j * q.part + 4 * v);
      *reinterpret_cast<float4*>(q.box[first_rank + j] + stage1 + member * s1 + cell * 4) = x;
    }
    bulk_publish_fence();
    if (threadIdx.x == 0)
      for (int j = 0; j < half; ++j)
        if (j != member) bulk_set(hbulk_flag(q, first_rank + j, parity, 0, member, u), generation);
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int j = 0; j < half; ++j) {  // member order
      float4 x;
      if (j == member) {
        x = live ? quad_partial(q.send, q.addend, row + member * q.part + 4 * v) : sum;
      } else {
        uint32_t* flag = hbulk_flag(q, q.rank, parity, 0, j, u);
        if (!bulk_wait(flag, generation, q.abort, q.rank, first_rank + j)) { aborted = true; break; }
        x = live ? __ldcg(reinterpret_cast<const float4*>(q.box[q.rank] + stage1 + j * s1 + cell * 4)) : sum;
        if (threadIdx.x == 0) bulk_set(flag, 0u);  // read by this block only after the wait's barrier
      }
      if (j == 0) sum = x;
      else sum = make_float4(sum.x + x.x, sum.y + x.y, sum.z + x.z, sum.w + x.w);
    }
    if (aborted) break;
    // Stage 2: exchange the half sums with the partner; half 0 first.
    if (live) *reinterpret_cast<float4*>(q.box[partner] + stage2 + cell * 4) = sum;
    bulk_publish_fence();
    if (threadIdx.x == 0) bulk_set(hbulk_flag(q, partner, parity, 1, 0, u), generation);
    uint32_t* pflag = hbulk_flag(q, q.rank, parity, 1, 0, u);
    if (!bulk_wait(pflag, generation, q.abort, q.rank, partner)) { aborted = true; break; }
    __half2 lo = __floats2half2_rn(0.f, 0.f), hi = lo;
    if (live) {
      const float4 o = __ldcg(reinterpret_cast<const float4*>(q.box[q.rank] + stage2 + cell * 4));
      const float4 t = q.rank < half ? make_float4(sum.x + o.x, sum.y + o.y, sum.z + o.z, sum.w + o.w)
                                     : make_float4(o.x + sum.x, o.y + sum.y, o.z + sum.z, o.w + sum.w);
      lo = __floats2half2_rn(t.x, t.y);
      hi = __floats2half2_rn(t.z, t.w);
    }
    if (threadIdx.x == 0) bulk_set(pflag, 0u);
    // Stage 3: publish the rounded part to the half, then take the other members' parts.
    const uint2 word = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    __half* out = q.recv + (long long)r * q.dims;
    if (live) {
      for (int j = 0; j < half; ++j)
        if (j != member) *reinterpret_cast<uint2*>(q.box[first_rank + j] + stage3 + member * s3 + cell * 2) = word;
      *reinterpret_cast<uint2*>(out + member * q.part + 4 * v) = word;
    }
    bulk_publish_fence();
    if (threadIdx.x == 0)
      for (int j = 0; j < half; ++j)
        if (j != member) bulk_set(hbulk_flag(q, first_rank + j, parity, 2, member, u), generation);
    for (int j = 0; j < half; ++j) {
      if (j == member) continue;
      uint32_t* flag = hbulk_flag(q, q.rank, parity, 2, j, u);
      if (!bulk_wait(flag, generation, q.abort, q.rank, first_rank + j)) { aborted = true; break; }
      if (live)
        *reinterpret_cast<uint2*>(out + j * q.part + 4 * v) =
            __ldcg(reinterpret_cast<const uint2*>(q.box[q.rank] + stage3 + j * s3 + cell * 2));
      if (threadIdx.x == 0) bulk_set(flag, 0u);
    }
  }
  complete_call(q.state, generation, aborted);
}

// Hierarchical row all-reduce on 128-byte lines: hier_allreduce_kernel's three stages and sums (bitwise), with 120
// payload bytes in 128 instead of 8 in 16. A line is what 8 consecutive threads store with one instruction, 16 bytes
// each; the last 8 bytes are its flag, this mailbox's own 64-bit generation. That such a store arrives whole, so that
// a line's flag validates all of it, is NCCL's LL128 protocol, which NCCL (2.21.5 graph/tuning.cc) enables by default
// on Volta only between NVLink neighbours: every hop here is one NVLink (hierarchical()). As in NCCL
// (prims_ll128.h), whole lines are always written, a warp waits until every flag it needs has arrived and then loads
// the lines again.
//
// A row's part is cut into pairs of lines carrying kPairColumns = 60 columns: thread t < 7 of the pair's 8 holds
// columns 4t..4t+3 (line 0) and 32+4t..35+4t (line 1), thread 7 columns 28, 29 (line 0) and 30, 31 (line 1) beside
// the flags, so all rows are read and written as aligned 4-column vectors. A stage-3 FP16 line carries its pair's 60
// sums. A warp handles a unit of 4 pairs: stage-1/2 lines 8u + g and 8u + 4 + g, stage-3 lines 4u + g (FP32 sums:
// stage-1's lines). Columns past the part and pairs past the last row are sent as zeros or not at all, never stored.
//   per parity  stage 1 [member]  slot lines, stage 2  slot lines, stage 3 [member]  slot / 2 lines
// Generations are 64-bit, start at 1 and never wrap, so consumed lines need no clearing: a stale flag is older.
// Reuse ordering: a rank writes a slot of parity g again in its call g + 2 of this mailbox, after its call g + 1
// received a line from the slot's owner, which had then finished call g. Progress: as hier_allreduce_kernel, by unit.
__device__ __forceinline__ ulonglong2 load16(const unsigned char* at) {
  ulonglong2 v;
  asm volatile("ld.volatile.global.v2.u64 {%0,%1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(at) : "memory");
  return v;
}

__device__ __forceinline__ void store16(unsigned char* at, unsigned long long x, unsigned long long y) {
  asm volatile("st.volatile.global.v2.u64 [%0], {%1,%2};" :: "l"(at), "l"(x), "l"(y) : "memory");
}

__device__ __forceinline__ unsigned long long bits(float a, float b) {
  return (unsigned long long)__float_as_uint(b) << 32 | __float_as_uint(a);
}

__device__ __forceinline__ float2 floats(unsigned long long v) {
  return make_float2(__uint_as_float(uint32_t(v)), __uint_as_float(uint32_t(v >> 32)));
}

// The warp's lines at[i] (null: none) of this call, sent by rank first + i / kPer; false once the communicator aborts.
// Warp-synchronous.
template <int kPer, int N>
__device__ __forceinline__ bool take_lines(const unsigned char* const (&at)[N], ulonglong2 (&v)[N], bool flag_thread,
                                           unsigned long long generation, const volatile int* abort, int rank,
                                           int first) {
  unsigned long long since = 0ull;
  for (uint32_t spins = 1;; ++spins) {
    int missing = -1;
    #pragma unroll
    for (int i = 0; i < N; ++i)
      if (at[i] != nullptr) v[i] = load16(at[i]);
    #pragma unroll
    for (int i = 0; i < N; ++i)
      if (at[i] != nullptr && flag_thread && v[i].y != generation) missing = i;
    if (!__any_sync(0xffffffffu, missing >= 0)) break;
    if ((spins & 1023u) == 0u) {
      const bool stop = missing >= 0 && !keep_spinning(abort, since, rank, first + missing / kPer, uint32_t(generation));
      if (__any_sync(0xffffffffu, stop)) return false;
    }
  }
  #pragma unroll
  for (int i = 0; i < N; ++i)
    if (at[i] != nullptr) v[i] = load16(at[i]);
  return true;
}

// The stored words of four partial columns, loaded for every half-member before any is used: with 5 blocks at 6 rows, a
// loop that waited for one member's columns before it loaded the next's would last four DRAM latencies.
template <int Terms>
struct Quad {
  uint2 word[Terms ? Terms : 2], addend;
};

template <int Terms>
__device__ __forceinline__ Quad<Terms> load_quad(const Hier128Params& q, long long row, int col, bool on) {
  Quad<Terms> v = {};
  if (!on) return v;
  const long long at = row * q.dims + col;
  if (Terms == 0 && q.addend == nullptr) {
    const uint4 x = *reinterpret_cast<const uint4*>(static_cast<const float*>(q.send) + at);
    v.word[0] = make_uint2(x.x, x.y);
    v.word[1] = make_uint2(x.z, x.w);
    return v;
  }
  const __half* const send = static_cast<const __half*>(q.send);
  if (Terms == 0) v.word[0] = *reinterpret_cast<const uint2*>(send + at);
#pragma unroll
  for (int k = 0; k < Terms; ++k) v.word[k] = *reinterpret_cast<const uint2*>(send + (row * Terms + k) * q.dims + col);
  v.addend = *reinterpret_cast<const uint2*>(q.addend + at);
  return v;
}

__device__ __forceinline__ float4 widened(const uint2& v) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 plus(const float4& a, const float4& b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// ``used`` bit k: term k counts (its weight is not zero; another term's stored words mean nothing). FP32, terms in
// order, then the addend.
template <int Terms>
__device__ __forceinline__ float4 quad_value(const Hier128Params& q, const Quad<Terms>& v, unsigned used, bool on) {
  if (Terms == 0 && q.addend == nullptr)
    return make_float4(__uint_as_float(v.word[0].x), __uint_as_float(v.word[0].y), __uint_as_float(v.word[1].x),
                       __uint_as_float(v.word[1].y));
  float4 sum = Terms == 0 ? widened(v.word[0]) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < Terms; ++k) {
    const float4 next = plus(sum, widened(v.word[k]));
    if (used >> k & 1u) sum = next;
  }
  return on ? plus(sum, widened(v.addend)) : make_float4(0.f, 0.f, 0.f, 0.f);
}

template <bool F32, int Terms>
__global__ void __launch_bounds__(kThreads) hier128_kernel(Hier128Params q) {
  constexpr int kHalf = kMaxWorld / 2;
  const uint64_t generation = call_generation(q.state);
  const int half = q.world / 2, member = q.rank % half, first_rank = q.rank - member;
  const int partner = (q.rank + half) % q.world;
  const int g = threadIdx.x >> 3 & 3, t = threadIdx.x & 7;
  const bool tail = t == 7;
  const long long parity = (long long)(generation & 1u) * ((half + 1) * q.slot + half * (q.slot / 2));
  const long long stage2 = parity + half * q.slot, stage3 = stage2 + q.slot;
  auto line = [&](int peer, long long index) { return q.box[peer] + index * kLineBytes + t * 16; };
  bool aborted = false;
  for (long long u = blockIdx.x * 8ll + (threadIdx.x >> 5); u < q.units; u += gridDim.x * 8ll) {
    const long long pair = u * kUnitPairs + g;
    const bool live = pair < q.pairs;  // the same for all 8 threads of a line
    const long long l0 = 8 * u + g, l1 = l0 + 4, l3 = 4 * u + g;
    const long long t0 = pair / q.row_pairs, row = t0 * q.dims;
    const int c0 = int(pair % q.row_pairs) * kPairColumns + 4 * t, c1 = c0 + 32;
    const bool in0 = live && c0 < q.part, in1 = live && !tail && c1 < q.part;
    unsigned used = 0;
#pragma unroll
    for (int k = 0; k < Terms; ++k)
      if (live && q.weights[t0 * Terms + k] != 0.f) used |= 1u << k;
    Quad<Terms> low[kHalf], high[kHalf];
#pragma unroll
    for (int j = 0; j < kHalf; ++j) {
      low[j] = load_quad<Terms>(q, t0, j * q.part + c0, in0 && j < half);
      high[j] = load_quad<Terms>(q, t0, j * q.part + c1, in1 && j < half);
    }
    auto partial = [&](const Quad<Terms>& x, const Quad<Terms>& y, float4& a, float4& b) {
      a = quad_value<Terms>(q, x, used, in0);
      b = quad_value<Terms>(q, y, used, in1);
      if (tail) { b.x = a.z; b.y = a.w; }
    };
    auto send_pair = [&](int peer, long long at, const float4& a, const float4& b) {
      store16(line(peer, at + l0), bits(a.x, a.y), tail ? generation : bits(a.z, a.w));
      store16(line(peer, at + l1), bits(b.x, b.y), tail ? generation : bits(b.z, b.w));
    };
    // Stage 1
    float4 a = {}, b = {};
#pragma unroll
    for (int j = 0; j < kHalf; ++j) {
      if (j >= half) continue;
      float4 x, y;
      partial(low[j], high[j], x, y);
      if (j == member) a = x, b = y;
      else if (live) send_pair(first_rank + j, parity + member * q.slot, x, y);
    }
    const unsigned char* at[2 * kHalf];
    ulonglong2 v[2 * kHalf];
    auto from_peer = [&](int j) { return live && j < half && j != member; };
    #pragma unroll
    for (int j = 0; j < kHalf; ++j) {
      const bool from = from_peer(j);
      at[2 * j] = from ? line(q.rank, parity + j * q.slot + l0) : nullptr;
      at[2 * j + 1] = from ? line(q.rank, parity + j * q.slot + l1) : nullptr;
    }
    if (!take_lines<2>(at, v, tail, generation, q.abort, q.rank, first_rank)) { aborted = true; break; }
    float4 sa = a, sb = b;
    #pragma unroll
    for (int j = 0; j < kHalf; ++j) {  // member order
      if (j >= half) continue;
      float4 x = a, y = b;
      if (j != member) {
        const float2 x0 = floats(v[2 * j].x), x1 = floats(v[2 * j].y);
        const float2 y0 = floats(v[2 * j + 1].x), y1 = floats(v[2 * j + 1].y);
        x = make_float4(x0.x, x0.y, x1.x, x1.y);
        y = make_float4(y0.x, y0.y, y1.x, y1.y);
      }
      if (j == 0) { sa = x; sb = y; }
      else {
        sa = make_float4(sa.x + x.x, sa.y + x.y, sa.z + x.z, sa.w + x.w);
        sb = make_float4(sb.x + y.x, sb.y + y.y, sb.z + y.z, sb.w + y.w);
      }
    }
    // Stage 2; half 0 first
    if (live) send_pair(partner, stage2, sa, sb);
    const unsigned char* const other[2] = {live ? line(q.rank, stage2 + l0) : nullptr,
                                           live ? line(q.rank, stage2 + l1) : nullptr};
    ulonglong2 w[2];
    if (!take_lines<2>(other, w, tail, generation, q.abort, q.rank, partner)) { aborted = true; break; }
    if (live) {
      const float2 x0 = floats(w[0].x), x1 = floats(w[0].y), y0 = floats(w[1].x), y1 = floats(w[1].y);
      if (q.rank < half) {
        sa = make_float4(sa.x + x0.x, sa.y + x0.y, sa.z + x1.x, sa.w + x1.y);
        sb = make_float4(sb.x + y0.x, sb.y + y0.y, sb.z + y1.x, sb.w + y1.y);
      } else {
        sa = make_float4(x0.x + sa.x, x0.y + sa.y, x1.x + sa.z, x1.y + sa.w);
        sb = make_float4(y0.x + sb.x, y0.y + sb.y, y1.x + sb.z, y1.y + sb.w);
      }
    }
    // Stage 3
    if (F32) {
      float* const out = static_cast<float*>(q.recv) + row;
      auto store = [&](int j, const float4& x, const float4& y) {
        if (in0) *reinterpret_cast<float4*>(out + j * q.part + c0) = tail ? make_float4(x.x, x.y, y.x, y.y) : x;
        if (in1) *reinterpret_cast<float4*>(out + j * q.part + c1) = y;
      };
      if (live)
        for (int j = 0; j < half; ++j)
          if (j != member) send_pair(first_rank + j, stage3 + member * (q.slot / 2), sa, sb);
      store(member, sa, sb);
      #pragma unroll
      for (int j = 0; j < kHalf; ++j)
        if (from_peer(j)) {
          at[2 * j] = line(q.rank, stage3 + j * (q.slot / 2) + l0);
          at[2 * j + 1] = line(q.rank, stage3 + j * (q.slot / 2) + l1);
        }
      if (!take_lines<2>(at, v, tail, generation, q.abort, q.rank, first_rank)) { aborted = true; break; }
      #pragma unroll
      for (int j = 0; j < kHalf; ++j)
        if (from_peer(j)) {
          const float2 x0 = floats(v[2 * j].x), x1 = floats(v[2 * j].y);
          const float2 y0 = floats(v[2 * j + 1].x), y1 = floats(v[2 * j + 1].y);
          store(j, make_float4(x0.x, x0.y, x1.x, x1.y), make_float4(y0.x, y0.y, y1.x, y1.y));
        }
      continue;
    }
    __half* const out = static_cast<__half*>(q.recv) + row;
    auto halves = [](float x, float y) {
      const __half2 h = __floats2half2_rn(x, y);
      return *reinterpret_cast<const uint32_t*>(&h);
    };
    const unsigned long long x = halves(sa.x, sa.y) | (unsigned long long)(tail ? halves(sb.x, sb.y)
                                                                                : halves(sa.z, sa.w)) << 32;
    const unsigned long long y = tail ? generation
                                      : halves(sb.x, sb.y) | (unsigned long long)halves(sb.z, sb.w) << 32;
    auto store = [&](int j, unsigned long long x, unsigned long long y) {
      if (in0) *reinterpret_cast<unsigned long long*>(out + j * q.part + c0) = x;
      if (in1) *reinterpret_cast<unsigned long long*>(out + j * q.part + c1) = y;
    };
    if (live)
      for (int j = 0; j < half; ++j)
        if (j != member) store16(line(first_rank + j, stage3 + member * (q.slot / 2) + l3), x, y);
    store(member, x, y);
    const unsigned char* last[kHalf];
    ulonglong2 z[kHalf];
    #pragma unroll
    for (int j = 0; j < kHalf; ++j)
      last[j] = from_peer(j) ? line(q.rank, stage3 + j * (q.slot / 2) + l3) : nullptr;
    if (!take_lines<1>(last, z, tail, generation, q.abort, q.rank, first_rank)) { aborted = true; break; }
    #pragma unroll
    for (int j = 0; j < kHalf; ++j)
      if (from_peer(j)) store(j, z[j].x, z[j].y);
  }
  complete_call(q.state, generation, aborted);
}

// The bulk all-reduce: F32 false (allreduce_bulk) rounds each rank-ordered FP32 sum once to FP16 and moves
// 8-byte phase-2 words into FP16 rows; F32 true (allreduce_bulk_f32; wide mailbox) moves the FP32 sums
// themselves as 16-byte words into FP32 rows (bitwise what a rank-ordered consumer of the gathered partials
// forms). Roles, routes, flags and sums are the same; each instance compiles to the SASS the two separate
// kernels had (sm_70 cubin diff, audit B7).
template <bool F32>
__global__ void __launch_bounds__(kThreads) bulk_allreduce_kernel(BulkParams q) {
  using Word = std::conditional_t<F32, uint4, uint2>;  // four sums of one row, as phase-2 moves them
  float* const recv = reinterpret_cast<float*>(q.recv);  // FP32 [rows, dims] (F32; FP16 rows use q.recv)
  const uint32_t generation = call_generation(q.state), parity = generation & 1u;
  const int role = blockIdx.y, others = q.world - 1;
  const int p1_row = q.slice * 4, p2_row = q.slice * (F32 ? 4 : 2);  // bytes per row of one slice
  const int p2_slot = q.world * (1 + q.regions);
  bool aborted = false;
  auto chunk_rows = [&](int c) { return min(q.chunk_rows, q.rows - c * q.chunk_rows); };
  if (role == 0) {  // sender: this rank's slice of every other owner, chunk by chunk
    for (int u = blockIdx.x; u < others * q.chunks; u += gridDim.x) {
      const int c = u / others, k = u % others, owner = k < q.rank ? k : k + 1;
      const int relay = q.via[c % kSplit][owner];
      const int peer = relay < 0 ? owner : relay;
      const int slot = relay < 0 ? q.rank : q.world + q.rank * q.regions + q.ordinal[q.rank][owner];
      unsigned char* to = q.box[peer] + bulk_data(q, parity, slot) + (long long)c * q.chunk_rows * p1_row;
      const int n = chunk_rows(c) * (q.slice / 4);
      for (int e = threadIdx.x; e < n; e += blockDim.x) {
        const int r = c * q.chunk_rows + e / (q.slice / 4), col = owner * q.slice + (e % (q.slice / 4)) * 4;
        reinterpret_cast<float4*>(to)[e] = *reinterpret_cast<const float4*>(q.send + (long long)r * q.dims + col);
      }
      bulk_publish_fence();
      if (threadIdx.x == 0) bulk_set(bulk_flag(q, peer, parity, slot, c), generation);
    }
  } else if (role == 1) {  // transit relay: forward (source, region, chunk) items this rank relays
    for (int u = blockIdx.x; u < q.world * q.regions * q.chunks && !aborted; u += gridDim.x) {
      const int c = u / (q.world * q.regions), source = u / q.regions % q.world, o = u % q.regions;
      const int destination = q.far[source][o];
      if (source == q.rank || destination < 0 || destination == q.rank
          || !(q.forward[c % kSplit][source] >> destination & 1u))
        continue;
      const int slot = q.world + source * q.regions + o;
      uint32_t* flag = bulk_flag(q, q.rank, parity, slot, c);
      if (!bulk_wait(flag, generation, q.abort, q.rank, source)) { aborted = true; break; }
      const long long offset = (long long)c * q.chunk_rows * p1_row;
      bulk_copy(q.box[destination] + bulk_data(q, parity, source) + offset,
                q.box[q.rank] + bulk_data(q, parity, slot) + offset, (long long)chunk_rows(c) * p1_row);
      bulk_publish_fence();
      if (threadIdx.x == 0) {
        bulk_set(bulk_flag(q, destination, parity, source, c), generation);
        bulk_set(flag, 0u);
      }
    }
  } else if (role == 2) {  // reducer: rank-ordered FP32 sums of this rank's slice (FP16: one rounding)
    for (int c = blockIdx.x; c < q.chunks && !aborted; c += gridDim.x) {
      bool good = true;
      if (threadIdx.x < q.world && threadIdx.x != q.rank) {  // one waiting thread per source
        good = bulk_spin(bulk_flag(q, q.rank, parity, threadIdx.x, c), generation, q.abort, q.rank, threadIdx.x);
      }
      if (__syncthreads_or(!good)) { aborted = true; break; }
      const int n = chunk_rows(c) * (q.slice / 4);
      const long long in_offset = (long long)c * q.chunk_rows * p1_row, out_offset = (long long)c * q.chunk_rows * p2_row;
      for (int e = threadIdx.x; e < n; e += blockDim.x) {
        const int r = c * q.chunk_rows + e / (q.slice / 4), col = q.rank * q.slice + (e % (q.slice / 4)) * 4;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int source = 0; source < kMaxWorld; ++source) {
          if (source >= q.world) continue;
          float4 x;
          if (source == q.rank) x = *reinterpret_cast<const float4*>(q.send + (long long)r * q.dims + col);
          else x = __ldcg(reinterpret_cast<const float4*>(q.box[q.rank] + bulk_data(q, parity, source) + in_offset) + e);
          if (source == 0) a = x;
          else { a.x = a.x + x.x; a.y = a.y + x.y; a.z = a.z + x.z; a.w = a.w + x.w; }  // rank order
        }
        Word word;
        if constexpr (F32) {
          word = make_uint4(__float_as_uint(a.x), __float_as_uint(a.y), __float_as_uint(a.z), __float_as_uint(a.w));
        } else {
          const __half2 lo = __floats2half2_rn(a.x, a.y), hi = __floats2half2_rn(a.z, a.w);
          word.x = *reinterpret_cast<const uint32_t*>(&lo);
          word.y = *reinterpret_cast<const uint32_t*>(&hi);
        }
        for (uint32_t mask = q.direct; mask; mask &= mask - 1)
          reinterpret_cast<Word*>(q.box[__ffs(mask) - 1] + bulk_data(q, parity, p2_slot + q.rank) + out_offset)[e] = word;
        if constexpr (F32) *reinterpret_cast<Word*>(recv + (long long)r * q.dims + col) = word;
        else *reinterpret_cast<Word*>(q.recv + (long long)r * q.dims + col) = word;
      }
      bulk_publish_fence();
      if (threadIdx.x == 0)
        for (uint32_t mask = q.direct; mask; mask &= mask - 1)
          bulk_set(bulk_flag(q, __ffs(mask) - 1, parity, p2_slot + q.rank, c), generation);
      if (threadIdx.x < q.world && threadIdx.x != q.rank) bulk_set(bulk_flag(q, q.rank, parity, threadIdx.x, c), 0u);
    }
  } else {  // phase-2 receiver (and relay) of one source's summed slice
    const int source = q.order[role - 2];
    const int slot = p2_slot + source;
    for (int c = blockIdx.x; c < q.chunks && !aborted; c += gridDim.x) {
      uint32_t* flag = bulk_flag(q, q.rank, parity, slot, c);
      if (!bulk_wait(flag, generation, q.abort, q.rank, source)) { aborted = true; break; }
      const long long offset = (long long)c * q.chunk_rows * p2_row;
      const unsigned char* from = q.box[q.rank] + bulk_data(q, parity, slot) + offset;
      const uint32_t out = q.forward[c % kSplit][source];
      const int n = chunk_rows(c) * (q.slice / 4);
      for (int e = threadIdx.x; e < n; e += blockDim.x) {
        const Word word = __ldcg(reinterpret_cast<const Word*>(from) + e);
        for (uint32_t mask = out; mask; mask &= mask - 1)
          reinterpret_cast<Word*>(q.box[__ffs(mask) - 1] + bulk_data(q, parity, slot) + offset)[e] = word;
        const int r = c * q.chunk_rows + e / (q.slice / 4), col = source * q.slice + (e % (q.slice / 4)) * 4;
        if constexpr (F32) *reinterpret_cast<Word*>(recv + (long long)r * q.dims + col) = word;
        else *reinterpret_cast<Word*>(q.recv + (long long)r * q.dims + col) = word;
      }
      if (out) bulk_publish_fence();
      else __syncthreads();
      if (threadIdx.x == 0) {
        for (uint32_t mask = out; mask; mask &= mask - 1) bulk_set(bulk_flag(q, __ffs(mask) - 1, parity, slot, c), generation);
        bulk_set(flag, 0u);
      }
    }
  }
  complete_call(q.state, generation, aborted);
}

}  // namespace

namespace tensorfold::small_gather {

cudaError_t occupancy(Kernel kernel, int* per_sm) {
  switch (kernel) {
    case Kernel::kGather: return cudaOccupancyMaxActiveBlocksPerMultiprocessor(per_sm, small_gather_kernel, kThreads, 0);
    case Kernel::kAllreduce:
      return cudaOccupancyMaxActiveBlocksPerMultiprocessor(per_sm, small_allreduce_kernel, kThreads, 0);
    case Kernel::kHier:
      return cudaOccupancyMaxActiveBlocksPerMultiprocessor(per_sm, hier_allreduce_kernel, kThreads, 0);
    case Kernel::kHierBulk:
      return cudaOccupancyMaxActiveBlocksPerMultiprocessor(per_sm, hier_bulk_kernel, kThreads, 0);
    case Kernel::kHier128:
      return cudaOccupancyMaxActiveBlocksPerMultiprocessor(per_sm, hier128_kernel<false, 0>, kThreads, 0);
    case Kernel::kHier128F32:
      return cudaOccupancyMaxActiveBlocksPerMultiprocessor(per_sm, hier128_kernel<true, 0>, kThreads, 0);
    case Kernel::kHier128Terms:
      return cudaOccupancyMaxActiveBlocksPerMultiprocessor(per_sm, hier128_kernel<false, kTerms>, kThreads, 0);
    case Kernel::kBulk: return cudaOccupancyMaxActiveBlocksPerMultiprocessor(per_sm, bulk_allreduce_kernel<false>, kThreads, 0);
    case Kernel::kBulkF32:
      return cudaOccupancyMaxActiveBlocksPerMultiprocessor(per_sm, bulk_allreduce_kernel<true>, kThreads, 0);
  }
  return cudaErrorInvalidValue;
}

cudaError_t launch_gather(const Params& p, unsigned blocks, unsigned rows, cudaStream_t stream) {
  small_gather_kernel<<<dim3(blocks, rows), kThreads, 0, stream>>>(p);
  return cudaGetLastError();
}

cudaError_t launch_allreduce(const ReduceParams& q, unsigned blocks, unsigned rows, cudaStream_t stream) {
  small_allreduce_kernel<<<dim3(blocks, rows), kThreads, 0, stream>>>(q);
  return cudaGetLastError();
}

cudaError_t launch_hier(const HierParams& q, unsigned blocks, cudaStream_t stream) {
  hier_allreduce_kernel<<<dim3(blocks, 1), kThreads, 0, stream>>>(q);
  return cudaGetLastError();
}

cudaError_t launch_hier_bulk(const HierBulkParams& q, unsigned blocks, cudaStream_t stream) {
  hier_bulk_kernel<<<dim3(blocks, 1), kThreads, 0, stream>>>(q);
  return cudaGetLastError();
}

cudaError_t launch_hier128(const Hier128Params& q, bool f32, unsigned blocks, cudaStream_t stream) {
  if (q.weights != nullptr)
    hier128_kernel<false, kTerms><<<dim3(blocks, 1), kThreads, 0, stream>>>(q);
  else if (f32)
    hier128_kernel<true, 0><<<dim3(blocks, 1), kThreads, 0, stream>>>(q);
  else
    hier128_kernel<false, 0><<<dim3(blocks, 1), kThreads, 0, stream>>>(q);
  return cudaGetLastError();
}

cudaError_t launch_bulk(const BulkParams& q, bool f32, unsigned blocks, unsigned rows, cudaStream_t stream) {
  if (f32)
    bulk_allreduce_kernel<true><<<dim3(blocks, rows), kThreads, 0, stream>>>(q);
  else
    bulk_allreduce_kernel<false><<<dim3(blocks, rows), kThreads, 0, stream>>>(q);
  return cudaGetLastError();
}

}  // namespace tensorfold::small_gather
