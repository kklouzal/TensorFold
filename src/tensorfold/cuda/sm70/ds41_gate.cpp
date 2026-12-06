// Bindings for the DeepSeek-V4.1 FP32-coefficient projections (ds41_gate.cu): router gate, compressor rows.
#include <torch/extension.h>
void ds41_gate_projection(const at::Tensor&, const at::Tensor&, at::Tensor, at::Tensor, int64_t, int64_t);
void ds41_rows_projection(const at::Tensor&, const std::vector<at::Tensor>&, at::Tensor,
                          const std::vector<at::Tensor>&);
void ds41_tensor_rows(const at::Tensor&, const std::vector<at::Tensor>&, const std::vector<int64_t>&,
                      const std::vector<at::Tensor>&);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("projection", &ds41_gate_projection);
  m.def("rows", &ds41_rows_projection);
  m.def("tensor_rows", &ds41_tensor_rows);
}
