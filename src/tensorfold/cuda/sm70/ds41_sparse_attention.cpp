#include <torch/extension.h>
void ds41_sparse_attend(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                        std::optional<torch::Tensor>, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor,
                        torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, double, int64_t, int64_t, int64_t,
                        int64_t, int64_t, int64_t, bool, std::optional<torch::Tensor>);
void ds41_sparse_decode_compact(torch::Tensor, torch::Tensor, int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attend", &ds41_sparse_attend);
  m.def("decode_compact", &ds41_sparse_decode_compact);
}
