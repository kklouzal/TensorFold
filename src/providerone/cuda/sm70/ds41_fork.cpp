// SPDX-License-Identifier: Apache-2.0
// What a second stream's next launch follows in a CUDA graph capture.
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <algorithm>
#include <unordered_set>
#include <vector>

namespace {
using Nodes = std::vector<cudaGraphNode_t>;

// The nodes that the stream's next one will follow.
Nodes ends(cudaStream_t stream) {
  cudaStreamCaptureStatus status;
  const cudaGraphNode_t* nodes = nullptr;
  size_t count = 0;
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &nodes, &count));
  TORCH_CHECK(status == cudaStreamCaptureStatusActive, "a fork's streams must both be in the capture");
  return {nodes, nodes + count};
}

Nodes dependencies(cudaGraphNode_t node) {
  size_t count = 0;
  C10_CUDA_CHECK(cudaGraphNodeGetDependencies(node, nullptr, &count));
  Nodes nodes(count);
  if (count) C10_CUDA_CHECK(cudaGraphNodeGetDependencies(node, nodes.data(), &count));
  return nodes;
}

// `side` has just waited for `main`: of the nodes it will follow, drops those that `main`'s last ones come after anyway.
void trim(int64_t side_stream, int64_t main_stream) {
  const auto side = reinterpret_cast<cudaStream_t>(side_stream);
  Nodes walk = ends(reinterpret_cast<cudaStream_t>(main_stream)), kept = ends(side);
  const size_t lasts = walk.size(), all = kept.size();
  std::unordered_set<cudaGraphNode_t> seen(walk.begin(), walk.end());
  for (size_t i = 0; i < walk.size() && kept.size() > lasts; ++i)
    for (const cudaGraphNode_t node : dependencies(walk[i]))
      if (seen.insert(node).second) {
        walk.push_back(node);
        kept.erase(std::remove(kept.begin(), kept.end(), node), kept.end());
      }
  if (kept.size() < all)
    C10_CUDA_CHECK(cudaStreamUpdateCaptureDependencies(side, kept.data(), kept.size(), cudaStreamSetCaptureDependencies));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("trim", &trim); }
