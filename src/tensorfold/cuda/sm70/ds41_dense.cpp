// Bindings for the DeepSeek-V4.1 dmv13-plane dense projections (ds41_dense.cu). The tensor contracts, device guard
// and stream are checked here; ds41_dense.cu launches on raw pointers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "../small_gather_launch.h"
#include "ds41_dense_launch.h"
#include "ds41_meeting.h"

namespace {

using namespace ds41_dense;
constexpr int Q5K = kQ5K, Q8 = kQ8, E8 = kE8;

bool fmt_ok(int64_t f) { return f == Q5K || f == Q8 || f == E8; }

void check_plane(const torch::Tensor& t, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kUInt8 && t.is_contiguous(),
              "ds41_dense: ", what, " must be contiguous CUDA uint8");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "ds41_dense: ", what,
              " must be 16-byte aligned");
}

int64_t plane_bytes(int64_t fmt, int64_t tiles, int64_t G, int which) {
  // which: 0 codes, 1 high, 2 scale (gguf_dmv13_dense.pack layout; Q8_0, E8: compact scale plane)
  if (which == 0) return tiles * G * 4 * 32 * 16 * (fmt == Q5K ? 1 : 2);
  if (which == 1) return fmt == Q5K ? tiles * G * 32 * 16 : 0;
  return tiles * G * 32 * (fmt == Q5K ? 16 : 8);
}

}  // namespace

// Original GGUF rows [rows, row_bytes] -> planes for column steps [first_step, first_step + S).
void ds41_pack_planes(torch::Tensor raw, int64_t gtype, int64_t first_step, int64_t S,
                      torch::Tensor codes, torch::Tensor high, torch::Tensor scale) {
  const c10::cuda::CUDAGuard guard(raw.device());
  TORCH_CHECK(gtype == kTypeQ8_0 || gtype == kTypeQ5_K, "ds41_dense: pack admits Q8_0 / Q5_K");
  TORCH_CHECK(raw.is_cuda() && raw.scalar_type() == torch::kUInt8 && raw.dim() == 2 &&
                  raw.stride(1) == 1,
              "ds41_dense: raw rows must be CUDA uint8 [rows, bytes] with unit column stride");
  const int64_t rows = raw.size(0), row_bytes = raw.stride(0);
  TORCH_CHECK(first_step >= 0 && S >= 1, "ds41_dense: column window");
  // Q8_0: 34 bytes per 32-column step; Q5_K: 176 bytes per 8 steps
  const int64_t need = gtype == kTypeQ8_0 ? (first_step + S) * 34 : (first_step + S + 7) / 8 * 176;
  TORCH_CHECK(need <= raw.size(1), "ds41_dense: column window beyond the row bytes");
  const int64_t fmt = gtype == kTypeQ8_0 ? Q8 : Q5K;
  const int64_t tiles = (rows + 31) / 32, G = (S + 3) / 4;
  check_plane(codes, "codes");
  check_plane(scale, "scale");
  TORCH_CHECK(codes.numel() == plane_bytes(fmt, tiles, G, 0) &&
                  scale.numel() == plane_bytes(fmt, tiles, G, 2) &&
                  high.numel() == plane_bytes(fmt, tiles, G, 1),
              "ds41_dense: plane sizes do not match the rows/window");
  if (fmt == Q5K) check_plane(high, "high");
  C10_CUDA_CHECK(launch_pack(raw.data_ptr<uint8_t>(), row_bytes, rows, gtype, first_step, S, G, tiles,
                             codes.data_ptr(), high.data_ptr(), scale.data_ptr(),
                             at::cuda::getCurrentCUDAStream()));
}

// Planes rows [32 tile0, 32 tile0 + out.size(0)) -> FP16 out [count, K] (row stride out.stride(0)).
void ds41_restore_planes(torch::Tensor codes, torch::Tensor high, torch::Tensor scale,
                         torch::Tensor head, int64_t fmt, int64_t n, int64_t K, int64_t first_step,
                         int64_t tile0, torch::Tensor out) {
  const c10::cuda::CUDAGuard guard(codes.device());
  TORCH_CHECK(fmt_ok(fmt), "ds41_dense: restore admits Q5_K / Q8_0 / E8 planes");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kFloat16 && out.dim() == 2 &&
                  out.stride(1) == 1 && out.size(1) == K && out.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 && K % 32 == 0,
              "ds41_dense: restore output must be 16-byte aligned FP16 [count, K] rows");
  const int64_t S = K / 32, G = (S + 3) / 4, tiles_all = (n + 31) / 32;
  const int64_t count = out.size(0);
  TORCH_CHECK(tile0 >= 0 && 32 * tile0 + count <= n && count >= 1, "ds41_dense: restore rows");
  TORCH_CHECK(codes.numel() == plane_bytes(fmt, tiles_all, G, 0) &&
                  scale.numel() == plane_bytes(fmt, tiles_all, G, 2) &&
                  high.numel() == plane_bytes(fmt, tiles_all, G, 1),
              "ds41_dense: plane sizes");
  const int64_t SB = (first_step + S + 7) / 8 - first_step / 8;
  if (fmt == Q5K)
    TORCH_CHECK(head.is_cuda() && head.scalar_type() == torch::kUInt8 && head.is_contiguous() &&
                    first_step >= 0 && head.numel() == n * SB * 16,
                "ds41_dense: Q5_K restore needs the [n, super-blocks, 16] header plane");
  const void* hi = high.numel() ? high.data_ptr() : nullptr;
  const uint8_t* hp = fmt == Q5K ? head.data_ptr<uint8_t>() : nullptr;
  C10_CUDA_CHECK(launch_restore(codes.data_ptr(), hi, scale.data_ptr(), n, fmt, hp, first_step, SB, tile0, count, K,
                                S, G, reinterpret_cast<__half*>(out.data_ptr()), out.stride(0),
                                at::cuda::getCurrentCUDAStream()));
}

void check_rows(const torch::Tensor& x, int64_t K) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat16 && x.stride(1) == 1 &&
                  x.size(1) == K && x.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "ds41_dense: x must be 16-byte aligned FP16 [M, K] rows");
  TORCH_CHECK(K % 32 == 0 && K >= 32, "ds41_dense: K must be a positive multiple of 32");
}

// The planes of an [n, K] projection as a segment, without outputs.
Segment planes(const torch::Tensor& codes, const torch::Tensor& high, const torch::Tensor& scale, int64_t fmt, int64_t n,
               int64_t K) {
  TORCH_CHECK(fmt_ok(fmt), "ds41_dense: segments are Q5_K / Q8_0 / E8 planes");
  const int64_t tiles = (n + 31) / 32, G = (K / 32 + 3) / 4;
  TORCH_CHECK(codes.numel() == plane_bytes(fmt, tiles, G, 0) && scale.numel() == plane_bytes(fmt, tiles, G, 2) &&
                  high.numel() == plane_bytes(fmt, tiles, G, 1),
              "ds41_dense: segment plane sizes");
  Segment s{};
  s.codes = codes.data_ptr();
  s.high = high.numel() ? high.data_ptr() : nullptr;
  s.scale = scale.data_ptr();
  s.n = static_cast<int>(n);
  s.fmt = static_cast<int>(fmt);
  return s;
}

struct Projection {
  Segment segs[kMaxSegments];
  int nseg, tiles, S, G, fa, fb;
};

// The checked segments of one launch: planes of n[i] rows and K columns, outputs [M, n[i]].
Projection projection(int M, const std::vector<torch::Tensor>& codes, const std::vector<torch::Tensor>& high,
                      const std::vector<torch::Tensor>& scale, const std::vector<torch::Tensor>& out,
                      const std::vector<int64_t>& fmt, const std::vector<int64_t>& n, int64_t K, int64_t tp) {
  Projection p{};
  auto& segs = p.segs;
  const int nseg = static_cast<int>(codes.size());
  TORCH_CHECK(nseg >= 1 && nseg <= kMaxSegments && high.size() == codes.size() &&
                  scale.size() == codes.size() && out.size() == codes.size() &&
                  fmt.size() == codes.size() && n.size() == codes.size(),
              "ds41_dense: 1..4 segments");
  const int S = static_cast<int>(K / 32);
  const int G = (S + 3) / 4;
  int tiles = 0;
  for (int i = 0; i < nseg; ++i) {
    Segment& s = segs[i];
    s = planes(codes[i], high[i], scale[i], fmt[i], n[i], K);
    TORCH_CHECK(out[i].is_cuda() && out[i].scalar_type() == out[0].scalar_type() &&
                    (out[i].scalar_type() == torch::kFloat16 || out[i].scalar_type() == torch::kFloat32) &&
                    out[i].dim() == 2 && out[i].size(0) >= M && out[i].size(1) == n[i] &&
                    out[i].stride(1) == 1,
                "ds41_dense: segment outputs [M, n], all FP16 or all FP32");
    s.out = out[i].data_ptr();
    s.out_ld = out[i].stride(0);
    s.tile0 = tiles;
    tiles += static_cast<int>((s.n + 32 * tp - 1) / (32 * tp));
  }
  p.nseg = nseg;
  p.tiles = tiles;
  p.S = S;
  p.G = G;
  p.fa = p.fb = segs[0].fmt;
  for (int i = 1; i < nseg; ++i)
    if (segs[i].fmt != p.fa) p.fb = segs[i].fmt;
  return p;
}

// out[i][:M] = x[:M] @ W_i.T for 1..4 same-input segments, M <= 8 * mt (mt 1..4), or with halves 2 (mt 3, 4)
// 8 * mt + 1 .. 16 * mt rows as two row halves in one launch.
void ds41_dense_rows(torch::Tensor x, std::vector<torch::Tensor> codes,
                     std::vector<torch::Tensor> high, std::vector<torch::Tensor> scale,
                     std::vector<torch::Tensor> out, std::vector<int64_t> fmt,
                     std::vector<int64_t> n, int64_t K, int64_t split, int64_t warps,
                     torch::Tensor ws, torch::Tensor cnt, int64_t tp, int64_t mt, int64_t halves) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(mt >= 1 && mt <= 4, "ds41_dense: tiles must be 1 to 4");
  const int M = static_cast<int>(x.size(0));
  TORCH_CHECK(halves == 1 || (halves == 2 && mt >= 3), "ds41_dense: two row halves need 3- or 4-tile passes");
  TORCH_CHECK(x.dim() == 2 && M >= 1 && M <= 8 * mt * halves && (halves == 1 || M > 8 * mt),
              "ds41_dense: M must fit the tiles");
  check_rows(x, K);
  const Projection p = projection(M, codes, high, scale, out, fmt, n, K, tp);
  const auto& [segs, nseg, tiles, S, G, fa, fb] = p;
  TORCH_CHECK(split >= 1 && split <= 8, "ds41_dense: split 1..8");
  TORCH_CHECK(split == 1 || (ws.scalar_type() == torch::kFloat32 &&
                             ws.numel() >= int64_t(tiles) * halves * split * mt * tp * 256),
              "ds41_dense: workspace too small");
  TORCH_CHECK(cnt.scalar_type() == torch::kInt32 && cnt.numel() >= int64_t(tiles) * halves, "ds41_dense: counters");
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  Rows outcome = Rows::kUnsupported;
  const cudaError_t error =
      launch_rows(segs, nseg, tiles, reinterpret_cast<const __half*>(x.data_ptr()), static_cast<int>(x.stride(0)), M,
                  int(K), S, G, int(split), warps, tp, fa, fb, mt, ws.data_ptr<float>(), cnt.data_ptr<int>(),
                  out[0].scalar_type() == torch::kFloat32, int(halves), st, outcome);
  TORCH_CHECK(outcome != Rows::kUnsupported, "ds41_dense: unsupported warps/tp/formats/tiles ", warps, "/", tp, "/",
              fa, "/", fb, "/", mt);
  TORCH_CHECK(outcome != Rows::kAttribute, "ds41_dense: shared memory attribute: ", cudaGetErrorString(error));
  C10_CUDA_CHECK(error);
}

// The same products for M <= 8 * mt rows from CTAs of 8 tiles x GC K-groups that meet (dense_spread).
void ds41_dense_spread(torch::Tensor x, std::vector<torch::Tensor> codes, std::vector<torch::Tensor> high,
                       std::vector<torch::Tensor> scale, std::vector<torch::Tensor> out, std::vector<int64_t> fmt,
                       std::vector<int64_t> n, int64_t K, int64_t GC, int64_t mt, torch::Tensor ws,
                       torch::Tensor meeting) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  TORCH_CHECK(x.dim() == 2 && M >= 1 && M <= 8 * mt, "ds41_dense: M must fit the tiles");
  check_rows(x, K);
  const Projection p = projection(M, codes, high, scale, out, fmt, n, K, 1);
  for (const torch::Tensor& o : out)   // the kernel stores two neighbouring columns at once
    TORCH_CHECK(reinterpret_cast<uintptr_t>(o.data_ptr()) % (2 * o.element_size()) == 0 &&
                    (M == 1 || o.stride(0) % 2 == 0),
                "ds41_dense: spread outputs start, and step from row to row, on a pair of columns");
  const int64_t chunks = GC >= 1 ? (p.G + GC - 1) / GC : 0, blocks = (p.tiles + kSpreadTiles - 1) / kSpreadTiles * chunks;
  TORCH_CHECK(chunks >= 1 && chunks <= kSpreadMaxChunks, "ds41_dense: 1..", kSpreadMaxChunks, " K chunks");
  TORCH_CHECK(ws.is_cuda() && ws.scalar_type() == torch::kFloat32 && ws.numel() >= spread_floats(p.tiles, chunks, mt),
              "ds41_dense: workspace too small");
  if (chunks > 1)
    ds41_meeting::require_together(x.device().index(), blocks, kSpreadThreads, kSpreadRegisters,
                                   spread_shared_bytes(mt, GC));
  Rows outcome = Rows::kUnsupported;
  const cudaError_t error =
      launch_spread(p.segs, p.nseg, p.tiles, reinterpret_cast<const __half*>(x.data_ptr()), static_cast<int>(x.stride(0)),
                    M, int(K), p.S, p.G, int(GC), p.fa, p.fb, int(mt), ws.data_ptr<float>(),
                    ds41_meeting::counter(meeting, x.device()), out[0].scalar_type() == torch::kFloat32,
                    at::cuda::getCurrentCUDAStream(), outcome);
  TORCH_CHECK(outcome != Rows::kUnsupported, "ds41_dense: unsupported row tiles ", mt);
  C10_CUDA_CHECK(error);
}

// One projection of n rows whose products are the partials of the cross-rank sum `sum` (Hier128Params' bytes, of a call whose
// partials are sent ahead): they go into its lines.
void ds41_dense_ahead(torch::Tensor x, torch::Tensor codes, torch::Tensor high, torch::Tensor scale, int64_t fmt, int64_t n,
                      int64_t K, int64_t warps, int64_t tp, int64_t mt, const std::string& sum) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  TORCH_CHECK(x.dim() == 2 && M >= 1 && M <= 8 * mt, "ds41_dense: M must fit the tiles");
  check_rows(x, K);
  tensorfold::small_gather::Hier128Params call{};
  TORCH_CHECK(sum.size() == sizeof(call), "ds41_dense: a sum's parameters");
  std::memcpy(&call, sum.data(), sizeof(call));
  TORCH_CHECK(!call.send && call.dims == n && call.pairs == int64_t(M) * call.row_pairs && n % (32 * tp) == 0,
              "ds41_dense: the sum must be of [", M, ", ", n, "] partials sent ahead, whole tiles of ", tp, " x 32 columns");
  const Segment segment = planes(codes, high, scale, fmt, n, K);
  const int S = static_cast<int>(K / 32);
  Rows outcome = Rows::kUnsupported;
  const cudaError_t error = launch_ahead(segment, reinterpret_cast<const __half*>(x.data_ptr()), static_cast<int>(x.stride(0)),
                                         M, int(K), S, (S + 3) / 4, warps, tp, mt, call, at::cuda::getCurrentCUDAStream(),
                                         outcome);
  TORCH_CHECK(outcome != Rows::kUnsupported, "ds41_dense: unsupported warps/tp/format/tiles ", warps, "/", tp, "/", fmt, "/", mt);
  C10_CUDA_CHECK(error);
}

void ds41_q5k_rows(torch::Tensor table, torch::Tensor ids, int64_t first, torch::Tensor out) {
  const c10::cuda::CUDAGuard guard(table.device());
  TORCH_CHECK(table.is_cuda() && table.scalar_type() == torch::kUInt8 && table.dim() == 2 &&
                  table.is_contiguous(),
              "ds41_dense: Q5_K table must be contiguous CUDA uint8 [rows, bytes]");
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt64 && ids.dim() == 1 &&
                  ids.is_contiguous(),
              "ds41_dense: ids must be contiguous CUDA int64 [T]");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kFloat16 && out.dim() == 2 &&
                  out.is_contiguous() && out.size(0) == ids.size(0) && out.size(1) % 256 == 0 &&
                  table.size(1) == out.size(1) / 256 * 176,
              "ds41_dense: out must be contiguous FP16 [T, cols] matching the table rows");
  const int T = static_cast<int>(ids.size(0));
  if (T == 0) return;
  TORCH_CHECK(T <= 65535, "ds41_dense: at most 65535 tokens per lookup");
  C10_CUDA_CHECK(launch_q5k_rows(table.data_ptr<uint8_t>(), table.size(1), table.size(0), ids.data_ptr<int64_t>(),
                                 first, T, static_cast<int>(out.size(1)), reinterpret_cast<__half*>(out.data_ptr()),
                                 at::cuda::getCurrentCUDAStream()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_planes", &ds41_pack_planes);
  m.def("restore_planes", &ds41_restore_planes);
  m.def("dense_rows", &ds41_dense_rows);
  m.def("dense_spread", &ds41_dense_spread);
  m.def("dense_ahead", &ds41_dense_ahead);
  m.def("q5k_rows", &ds41_q5k_rows);
}
