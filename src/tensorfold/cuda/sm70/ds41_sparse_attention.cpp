#include <torch/extension.h>
void ds41_sparse_attend(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                        std::optional<torch::Tensor>, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor,
                        torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, double, int64_t, int64_t, int64_t,
                        int64_t, int64_t);
void ds41_sparse_attend_trace(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                              std::optional<torch::Tensor>, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor,
                              torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, double, int64_t, int64_t,
                              int64_t, int64_t, int64_t, torch::Tensor);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attend", &ds41_sparse_attend);
  m.def("attend_trace", &ds41_sparse_attend_trace);
}
