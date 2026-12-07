// pybind entry points and tensor checks of the DeepSeek-V4.1 MXFP4 routed experts (kernels: mxfp4_ds41.cu).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>
#include <limits>

#include "mxfp4_ds41_launch.h"

namespace {

using namespace tensorfold::mxfp4_ds41;


void check_cuda(const torch::Tensor& t, const char* name, at::ScalarType type) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == type, name,
              " must be a contiguous CUDA tensor of the expected dtype");
}

int64_t workspace_ints(int64_t routes) { return 2 + 5 * routes; }

void check_plan(const torch::Tensor& ws, int64_t routes) {
  check_cuda(ws, "plan workspace", at::kInt);
  TORCH_CHECK(routes >= 1 && routes <= kMaxRoutes && ws.numel() == workspace_ints(routes),
              "plan workspace must hold 2 + 5 * routes int32 for 1..4096 routes");
}

}  // namespace

int64_t mxfp4_workspace_ints(int64_t routes) { return workspace_ints(routes); }

void mxfp4_plan(torch::Tensor ws, const torch::Tensor& ids, int64_t experts) {
  check_cuda(ids, "ids", at::kInt);
  TORCH_CHECK(ids.dim() == 2 && ids.size(1) >= 1 && ids.size(1) <= 8, "ids [M, top<=8]");
  TORCH_CHECK(experts >= 1 && experts <= kMaxExperts, "1..1024 local experts");
  const int64_t routes = ids.numel();
  check_plan(ws, routes);
  TORCH_CHECK(ws.device() == ids.device(), "plan workspace and ids share a device");
  const c10::cuda::CUDAGuard guard(ids.device());
  C10_CUDA_CHECK(launch_plan(ws.data_ptr<int>(), ids.data_ptr<int>(), routes, experts,
                             at::cuda::getCurrentCUDAStream()));
}

void mxfp4_gate_up(torch::Tensor inter, const torch::Tensor& x, const torch::Tensor& ws, int64_t top,
                   const torch::Tensor& gate, const torch::Tensor& gate_s, const torch::Tensor& up,
                   const torch::Tensor& up_s) {
  check_cuda(inter, "inter", at::kHalf);
  check_cuda(x, "x", at::kHalf);
  for (const auto* t : {&gate, &gate_s, &up, &up_s}) check_cuda(*t, "expert bank", at::kByte);
  TORCH_CHECK(gate.dim() == 3 && gate_s.dim() == 3 && gate.sizes() == up.sizes() && gate_s.sizes() == up_s.sizes(),
              "gate/up banks [E, N, K/2] with scales [E, N, K/32]");
  const int64_t experts = gate.size(0), n = gate.size(1), k = gate.size(2) * 2;
  TORCH_CHECK(gate_s.size(0) == experts && gate_s.size(1) == n && gate_s.size(2) * 32 == k && k % 32 == 0,
              "gate scales do not cover the bank");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == k && k * 2 * kChunk <= kMaxRowBytes, "x [M, K] with K <= 6112");
  TORCH_CHECK(top >= 1 && top <= 8, "top 1..8");
  const int64_t routes = x.size(0) * top;
  check_plan(ws, routes);
  TORCH_CHECK(inter.dim() == 2 && inter.size(0) == routes && inter.size(1) == n && n % kWarps == 0,
              "inter [routes, N]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(gate.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(up.data_ptr()) % 16 == 0
              && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && (k / 2) % 16 == 0, "16-byte aligned rows");
  for (const auto* t : {&x, &ws, &gate, &gate_s, &up, &up_s}) {
    TORCH_CHECK(t->device() == inter.device(), "gate/up operands share a device");
    at::assert_no_overlap(inter, *t);
  }
  const c10::cuda::CUDAGuard guard(inter.device());
  C10_CUDA_CHECK(launch_gate_up(
      reinterpret_cast<half*>(inter.data_ptr()), reinterpret_cast<const half*>(x.data_ptr()), ws.data_ptr<int>(),
      gate.data_ptr<uint8_t>(), gate_s.data_ptr<uint8_t>(), up.data_ptr<uint8_t>(), up_s.data_ptr<uint8_t>(), n, k,
      top, routes, at::cuda::getCurrentCUDAStream()));
}

void mxfp4_down(torch::Tensor out, const torch::Tensor& inter, const torch::Tensor& ws, int64_t top,
                const torch::Tensor& down, const torch::Tensor& down_s, bool partials) {
  check_cuda(out, "out", partials ? at::kFloat : at::kHalf);
  check_cuda(inter, "inter", at::kHalf);
  check_cuda(down, "down", at::kByte);
  check_cuda(down_s, "down_s", at::kByte);
  TORCH_CHECK(down.dim() == 3 && down_s.dim() == 3, "down bank [E, H, K/2] with scales [E, H, K/32]");
  const int64_t experts = down.size(0), hidden = down.size(1), k = down.size(2) * 2;
  TORCH_CHECK(down_s.size(0) == experts && down_s.size(1) == hidden && down_s.size(2) * 32 == k && k % 32 == 0,
              "down scales do not cover the bank");
  TORCH_CHECK(top >= 1 && top <= 8 && inter.dim() == 2 && inter.size(1) == k && inter.size(0) % top == 0
              && k * 2 * kChunk <= kMaxRowBytes && hidden % kWarps == 0 && hidden <= std::numeric_limits<int>::max(),
              "inter [routes, K] with K <= 6112");
  const int64_t routes = inter.size(0), tokens = routes / top;
  check_plan(ws, routes);
  if (partials) {
    TORCH_CHECK(out.dim() == 3 && out.size(0) == top && out.size(1) == tokens && out.size(2) == hidden,
                "down partials require FP32 [top, M, H]");
  } else {
    TORCH_CHECK(out.dim() == 2 && out.size(0) == routes && out.size(1) == hidden, "down route rows [routes, H]");
  }
  TORCH_CHECK(reinterpret_cast<uintptr_t>(down.data_ptr()) % 16 == 0
              && reinterpret_cast<uintptr_t>(inter.data_ptr()) % 16 == 0 && (k / 2) % 16 == 0, "16-byte aligned rows");
  for (const auto* t : {&inter, &ws, &down, &down_s}) {
    TORCH_CHECK(t->device() == out.device(), "down operands share a device");
    at::assert_no_overlap(out, *t);
  }
  const c10::cuda::CUDAGuard guard(out.device());
  C10_CUDA_CHECK(launch_down(partials, out.data_ptr(), reinterpret_cast<const half*>(inter.data_ptr()),
                             ws.data_ptr<int>(), down.data_ptr<uint8_t>(), down_s.data_ptr<uint8_t>(), hidden, k, top,
                             routes, at::cuda::getCurrentCUDAStream()));
}

void mxfp4_combine(torch::Tensor out, const torch::Tensor& route_rows, const torch::Tensor& ids,
                   const torch::Tensor& probs) {
  check_cuda(out, "out", at::kHalf);
  check_cuda(route_rows, "route rows", at::kHalf);
  check_cuda(ids, "ids", at::kInt);
  check_cuda(probs, "probs", at::kFloat);
  TORCH_CHECK(ids.dim() == 2 && ids.size(1) >= 1 && ids.size(1) <= 8 && probs.sizes() == ids.sizes()
              && out.dim() == 2 && out.size(0) == ids.size(0) && out.size(1) > 0
              && out.size(1) <= std::numeric_limits<int>::max()
              && route_rows.dim() == 2 && route_rows.size(0) == ids.numel() && route_rows.size(1) == out.size(1),
              "combine requires [M*top, H] route rows, [M, top] ids/probabilities and [M, H] output");
  for (const auto* t : {&route_rows, &ids, &probs}) {
    TORCH_CHECK(t->device() == out.device(), "combine operands share a device");
    at::assert_no_overlap(out, *t);
  }
  if (!out.numel()) return;
  constexpr int threads = 256;
  const int64_t blocks = 1 + (out.numel() - 1) / threads;
  TORCH_CHECK(blocks <= std::numeric_limits<int>::max(), "combine launch is too large");
  const c10::cuda::CUDAGuard guard(out.device());
  C10_CUDA_CHECK(launch_combine(int(blocks), threads, reinterpret_cast<half*>(out.data_ptr()),
                                reinterpret_cast<const half*>(route_rows.data_ptr()), ids.data_ptr<int>(),
                                probs.data_ptr<float>(), out.numel(), int(out.size(1)), int(ids.size(1)),
                                at::cuda::getCurrentCUDAStream()));
}

void mxfp4_finish_partials(torch::Tensor out, const torch::Tensor& planes, const torch::Tensor& ids,
                           const torch::Tensor& probs, int experts) {
  check_cuda(out, "out", at::kFloat);
  check_cuda(planes, "complete branch planes", at::kFloat);
  check_cuda(ids, "global ids", at::kLong);
  check_cuda(probs, "route probabilities", at::kFloat);
  TORCH_CHECK(ids.dim() == 2 && ids.size(1) >= 1 && ids.size(1) <= 8 && probs.sizes() == ids.sizes()
              && out.dim() == 2 && out.size(0) == ids.size(0) && out.size(1) > 0 && experts > 0
              && planes.dim() == 3 && planes.size(0) == ids.size(1) + 1
              && planes.size(1) == out.size(0) && planes.size(2) == out.size(1),
              "complete partials require [top+1, M, H] planes and matching ids/probabilities");
  for (const auto* input : {&planes, &ids, &probs}) {
    TORCH_CHECK(input->device() == out.device(), "complete partials require same-device inputs");
    at::assert_no_overlap(out, *input);
  }
  if (!out.numel()) return;
  constexpr int threads = 256;
  const int64_t blocks = 1 + (out.numel() - 1) / threads;
  TORCH_CHECK(blocks <= std::numeric_limits<int>::max(), "complete partials launch is too large");
  const c10::cuda::CUDAGuard guard(out.device());
  C10_CUDA_CHECK(launch_finish_partials(int(blocks), threads, out.data_ptr<float>(), planes.data_ptr<float>(),
                                        ids.data_ptr<int64_t>(), probs.data_ptr<float>(), out.numel(), out.size(1),
                                        int(ids.size(1)), experts, at::cuda::getCurrentCUDAStream()));
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("workspace_ints", &mxfp4_workspace_ints);
  m.def("plan", &mxfp4_plan);
  m.def("gate_up", &mxfp4_gate_up);
  m.def("down", &mxfp4_down);
  m.def("combine", &mxfp4_combine);
  m.def("finish_partials", &mxfp4_finish_partials);
}
