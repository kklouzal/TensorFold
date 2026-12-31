// Device top-k draws of decode rows (providerone.cuda.device_sampling, DeviceSampler.top_k): the exact global top k
// of each row as (score desc, id asc) keys, then the host's choose_rows arithmetic on them.
//
// Keys: an FP32 score keys as monotone(score) * 2**32 + 0xFFFFFFFF - id (int64), so descending keys are (score desc,
// id asc), -0.0 keys as 0.0 (FP32 compares them equal) and every key is distinct; its high word is the monotone
// score and a radix select over the unsigned form of that word with ties taken in position order selects the same
// keys as a sort of the keys whenever positions ascend with ids.
//
// rank_top (one rank's shard, K = the widest row's min(k, shard) <= KMAX): every row splits into segments of at
// most SEGMENT scores; one block per (row, segment) keeps its scores in registers, selects its top K by a radix
// select (four 8-bit passes over shared histograms, warp-aggregated with __match_any_sync), and compacts them in id
// order: every score above the threshold and the lowest-id threshold ties. A second launch selects the same way
// over the segments' keys. A global top-k key (k <= K) is in its segment's and its rank's top K, so the
// all-gathered rank sets hold every row's global top k (in rank order, so positions ascend with ids again).
//
// merge_draw (every rank, the same all-gathered sets): one block per row places the world * K keys by counting the
// keys above each (descending), keeps the first KMAX as the candidates, and repeats exact_sampling.choose_rows term
// by term on its k:
// FP64 scaled = (score - first) / temperature (temperature floored at 1e-6 by the policy words), the top_p prefix
// count(cumsum(w / total) < top_p) + 1 with w = exp(scaled) and total NumPy's float64 add.reduce of k <= 128 terms
// (below eight terms one sequential sum, else eight strided accumulators combined as
// ((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7)), then the tail in order; the cumulative sum is sequential), the min-p prefix
// scaled >= 0 + min_log, and the first maximum of scaled - log(-log(uniform(seed, position, id))) over the kept
// prefix. Every FP64 operation is written with its rounding intrinsic (no contraction); exp and log are libdevice's
// (the Triton kernels' too), so a draw equals the host's except for a last-ulp difference at a near tie.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

namespace tkd {

constexpr int THREADS = 1024;
constexpr int KMAX = 128;                   // device_sampling.KMAX
constexpr int SEGMENT = 8 * THREADS;        // scores one rank_top block selects from (8 a thread)

__device__ __forceinline__ uint32_t mono(float x) {
    const uint32_t bits = __float_as_uint(__fadd_rn(x, 0.0f));     // -0.0 keys as 0.0
    return (bits >> 31) ? ~bits : (bits | 0x80000000u);           // unsigned order = FP32 order
}

// Block-wide exclusive scan of one int a thread; *total receives the block's sum.
__device__ __forceinline__ int block_scan(int v, int* warp_sums, int* total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = warp_sums[lane];
        int s = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += y;
        }
        warp_sums[lane] = s - w;
        if (lane == 31) *total = s;
    }
    __syncthreads();
    const int r = warp_sums[warp] + x - v;
    __syncthreads();                        // warp_sums is reused by the next call
    return r;
}

// One block per (row, segment): the top K keys of the segment's elements [seg * n, min(V, seg * n + n)) of the
// row, in ascending position order, at out[row, segment] (int64 [rows, segments, K]); a segment of fewer than K
// elements pads with INT64_MIN. Elements are FP32 scores (KEYS false; ids first_id + position) or int64 keys
// (KEYS true), ITEMS a thread in registers (element j * THREADS + t).
template <int ITEMS, bool KEYS>
__global__ void __launch_bounds__(THREADS) rank_top(const void* __restrict__ src, int64_t row_stride, int V, int n,
                                                     int first_id, int K, int64_t* __restrict__ out) {
    __shared__ int hist[256];
    __shared__ int warp_sums[32];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int s_need, s_total;
    const int row = blockIdx.x, seg = blockIdx.y, t = threadIdx.x, lane = t & 31;
    const int start = seg * n, count = min(n, V - start);
    const int64_t base = (int64_t)row * row_stride + start;
    int64_t* dst = out + ((int64_t)row * gridDim.y + seg) * K;
    uint32_t u[ITEMS];
    int64_t key[KEYS ? ITEMS : 1];
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int i = j * THREADS + t;
        if constexpr (KEYS) {
            key[j] = i < count ? __ldg(static_cast<const long long*>(src) + base + i) : INT64_MIN;
            u[j] = (uint32_t)((uint64_t)key[j] >> 32) ^ 0x80000000u;
        } else {
            u[j] = i < count ? mono(__ldg(static_cast<const float*>(src) + base + i)) : 0u;
        }
    }
    if (t < K && count < K) dst[t] = INT64_MIN;       // pads (compaction writes the first count after a barrier)
    if (t == 0) { s_prefix = 0; s_mask = 0; s_need = min(K, count); }
#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (t < 256) hist[t] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix, mask = s_mask;
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const int i = j * THREADS + t;
            const int d = (i < count && (u[j] & mask) == prefix) ? (int)((u[j] >> shift) & 255) : 256;
            const unsigned peers = __match_any_sync(0xffffffffu, d);
            if (d < 256 && lane == __ffs(peers) - 1) atomicAdd(&hist[d], __popc(peers));
        }
        __syncthreads();
        if (t < 32) {                       // the threshold digit: from the top, the bin where the count reaches need
            int bins[8], sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { bins[j] = hist[255 - (t * 8 + j)]; sum += bins[j]; }
            int incl = sum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
            }
            const int need = s_need;
            const unsigned hit = __ballot_sync(0xffffffffu, incl >= need);
            if (lane == __ffs(hit) - 1) {
                int acc = incl - sum;
                for (int j = 0; j < 8; ++j) {
                    if (acc + bins[j] >= need) {
                        s_need = need - acc;
                        s_prefix = prefix | ((uint32_t)(255 - (t * 8 + j)) << shift);
                        s_mask = mask | (255u << shift);
                        break;
                    }
                    acc += bins[j];
                }
            }
        }
        __syncthreads();
    }
    const uint32_t thr = s_prefix;
    const int need = s_need, above = min(K, count) - need;       // keys strictly above the threshold
    int eq_seen = 0, gt_seen = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int i = j * THREADS + t;
        const int gt = i < count && u[j] > thr, eq = i < count && u[j] == thr;
        const int before = block_scan((gt << 16) | eq, warp_sums, &s_total);   // both counts: 16 bits apiece
        const int all = s_total;
        const int eq_before = eq_seen + (before & 0xFFFF), gt_before = gt_seen + (before >> 16);
        if (gt | (eq & (eq_before < need))) {
            const int at = gt_before + min(eq_before, need);    // the first `need` ties are taken, in position order
            if constexpr (KEYS) {
                dst[at] = key[j];
            } else {
                const int64_t m = (int64_t)(int32_t)(u[j] ^ 0x80000000u);
                dst[at] = m * 4294967296LL + (4294967295LL - (int64_t)(first_id + start + i));
            }
        }
        eq_seen += all & 0xFFFF;
        gt_seen += all >> 16;
        if (gt_seen >= above && eq_seen >= need) break;         // every key taken (uniform across the block)
    }
}

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; return x ^ (x >> 31);
}

// exact_sampling.uniform: the open-interval FP64 key of (seed, position, global token id)
__device__ __forceinline__ double uniform(int64_t seed, int64_t position, uint64_t id) {
    uint64_t x = mix64((uint64_t)seed + 0x9E3779B97F4A7C15ull);
    x = mix64(x ^ ((uint64_t)position * 0xD1B54A32D192ED03ull));
    x = mix64(x ^ id);
    return __dadd_rn(__dmul_rn((double)(x >> 12), 0x1p-52), 0x1p-53);
}

// A key's FP32 score, widened to FP64.
__device__ __forceinline__ double value(int64_t key) {
    const int32_t high = (int32_t)(key >> 32);
    return (double)__int_as_float(high >= 0 ? high : (high ^ 0x7FFFFFFF));
}

// One block per row over the all-gathered rank sets pooled [parts, rows, K] (N >= max(parts * K, KMAX), a power of
// two): tokens[row], candidates[row] (the first KMAX of the pooled keys, descending; INT64_MIN past parts * K) and
// keep[row] (the host's kept prefix).
template <int N>
__global__ void __launch_bounds__(512) merge_draw(const int64_t* __restrict__ pooled, int parts, int rows, int K,
                                                  const int64_t* __restrict__ policy,
                                                  const int64_t* __restrict__ positions, int64_t* __restrict__ tokens,
                                                  int64_t* __restrict__ candidates, int64_t* __restrict__ keep) {
    __shared__ int64_t keys[N], top[KMAX];
    __shared__ double weight[KMAX], scaled[KMAX], share[KMAX], score[KMAX];
    __shared__ int best[KMAX];
    __shared__ int s_kept;
    __shared__ double s_total;
    const int row = blockIdx.x, t = threadIdx.x;
    for (int i = t; i < N; i += blockDim.x) {
        const int part = i / K;
        keys[i] = part < parts ? pooled[((int64_t)part * rows + row) * K + i % K] : INT64_MIN;
    }
    __syncthreads();
    // The first KMAX keys, descending: a key's place is the number of keys above it (keys are distinct: score and
    // id; INT64_MIN pads order by index), so the places are a permutation and top[] fills completely. One pass of
    // broadcast shared reads instead of the log^2 N barrier stages of a sort.
    for (int i = t; i < N; i += blockDim.x) {
        const int64_t a = keys[i];
        int place = 0;
#pragma unroll 8
        for (int j = 0; j < N; ++j) {
            const int64_t b = keys[j];
            place += b > a || (b == a && j < i);
        }
        if (place < KMAX) top[place] = a;
    }
    __syncthreads();
    const int64_t* p = policy + (int64_t)row * 5;
    const int k = (int)p[4];
    const double temperature = __longlong_as_double(p[1]), top_p = __longlong_as_double(p[2]),
                 min_log = __longlong_as_double(p[3]);
    const double first = value(top[0]);
    if (t < KMAX) {
        candidates[(int64_t)row * KMAX + t] = top[t];
        const double s = __ddiv_rn(__dsub_rn(value(top[t]), first), temperature);
        scaled[t] = s;
        weight[t] = t < k ? exp(s) : 0.0;
    }
    __syncthreads();
    const double floor = __dadd_rn(__ddiv_rn(__dsub_rn(first, first), temperature), min_log);
    const int kept = __syncthreads_count(t < k && scaled[t] >= floor);     // k <= KMAX
    if (top_p > 0.0 && top_p < 1.0) {               // uniform across the block (one row's policy)
        if (t == 0) {
            double total;
            if (k < 8) {
                total = weight[0];
                for (int i = 1; i < k; ++i) total = __dadd_rn(total, weight[i]);
            } else {
                double r[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) r[j] = weight[j];
                const int whole = k - k % 8;
                for (int i = 8; i < whole; i += 8) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) r[j] = __dadd_rn(r[j], weight[i + j]);
                }
                total = __dadd_rn(__dadd_rn(__dadd_rn(r[0], r[1]), __dadd_rn(r[2], r[3])),
                                  __dadd_rn(__dadd_rn(r[4], r[5]), __dadd_rn(r[6], r[7])));
                for (int i = whole; i < k; ++i) total = __dadd_rn(total, weight[i]);
            }
            s_total = total;
        }
        __syncthreads();
        if (t < k) share[t] = __ddiv_rn(weight[t], s_total);    // the host's probabilities, divided in parallel
        __syncthreads();
        if (t == 0) {                               // its cumulative sum stays serial (the host's rounding order)
            double reach = 0.0;
            int below = 0;
            for (int i = 0; i < k; ++i) {
                reach = __dadd_rn(reach, share[i]);
                below += reach < top_p;
            }
            s_kept = min(kept, below + 1);
        }
    } else if (t == 0) {
        s_kept = kept;
    }
    __syncthreads();
    if (t == 0) keep[row] = s_kept;
    if (t < KMAX) {                         // the keyed Gumbel score of each kept candidate
        if (t < s_kept) {
            const uint64_t id = 4294967295ull - ((uint64_t)top[t] & 4294967295ull);
            score[t] = __dsub_rn(scaled[t], log(-log(uniform(p[0], positions[row], id))));
        } else {
            score[t] = -INFINITY;
        }
        best[t] = t;
    }
    __syncthreads();
    for (int s = KMAX / 2; s > 0; s >>= 1) {                 // the first maximum (lowest index on equal scores)
        if (t < s) {
            const double a = score[best[t]], b = score[best[t + s]];
            if (b > a || (b == a && best[t + s] < best[t])) best[t] = best[t + s];
        }
        __syncthreads();
    }
    if (t == 0) tokens[row] = 4294967295LL - (top[best[0]] & 4294967295LL);
}

}  // namespace tkd

using at::Tensor;

// local FP32 [rows, V] contiguous, the shard's first global id -> out int64 [rows, K] (K <= KMAX): the rows' top K
// keys in ascending id order (past V scores: INT64_MIN).
void rank_top_cuda(const Tensor& local, int64_t first_id, Tensor& out) {
    using namespace tkd;
    const int rows = local.size(0), V = local.size(1), K = out.size(1);
    if (rows == 0) return;
    const int segments = (V + SEGMENT - 1) / SEGMENT, n = (V + segments - 1) / segments;
    const int keys = segments * K;
    TORCH_CHECK(K >= 1 && K <= KMAX && keys <= 8 * THREADS,
                "rank_top: 1 <= K <= 128 and at most 8192 segment keys a row (segments * K)");
    auto stream = at::cuda::getCurrentCUDAStream();
    if (segments == 1) {
        rank_top<8, false><<<dim3(rows, 1), THREADS, 0, stream>>>(local.data_ptr<float>(), V, V, n, (int)first_id, K,
                                                                   out.data_ptr<int64_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    Tensor tops = at::empty({rows, segments, K}, out.options());
    rank_top<8, false><<<dim3(rows, segments), THREADS, 0, stream>>>(local.data_ptr<float>(), V, V, n,
                                                                      (int)first_id, K, tops.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#define TKD_KEYS(I) rank_top<I, true><<<dim3(rows, 1), THREADS, 0, stream>>>(tops.data_ptr<int64_t>(), keys, keys, \
        keys, 0, K, out.data_ptr<int64_t>())
    if (keys <= THREADS) TKD_KEYS(1); else if (keys <= 2 * THREADS) TKD_KEYS(2);
    else if (keys <= 4 * THREADS) TKD_KEYS(4); else TKD_KEYS(8);
#undef TKD_KEYS
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// pooled int64 [parts, rows, K] (the ranks' rank_top sets, rank order), policy int64 [rows, 5] (seed, temperature,
// top_p, min_log as FP64 bits, k <= parts * K), positions int64 [rows] -> tokens [rows], candidates [rows, KMAX],
// keep [rows] (int64).
void merge_draw_cuda(const Tensor& pooled, const Tensor& policy, const Tensor& positions, Tensor& tokens,
                     Tensor& candidates, Tensor& keep) {
    using namespace tkd;
    const int parts = pooled.size(0), rows = pooled.size(1), K = pooled.size(2);
    if (rows == 0) return;
    const int n = parts * K > KMAX ? parts * K : KMAX;
    TORCH_CHECK(n <= 2048, "merge_draw: at most 2048 pooled keys a row");
    auto stream = at::cuda::getCurrentCUDAStream();
#define TKD_MERGE(NN) merge_draw<NN><<<rows, 512, 0, stream>>>(pooled.data_ptr<int64_t>(), parts, rows, K, \
        policy.data_ptr<int64_t>(), positions.data_ptr<int64_t>(), tokens.data_ptr<int64_t>(), \
        candidates.data_ptr<int64_t>(), keep.data_ptr<int64_t>())
    if (n <= 128) TKD_MERGE(128); else if (n <= 256) TKD_MERGE(256); else if (n <= 512) TKD_MERGE(512);
    else if (n <= 1024) TKD_MERGE(1024); else TKD_MERGE(2048);
#undef TKD_MERGE
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t topk_draw_kmax() { return tkd::KMAX; }
