// Bindings for the DeepSeek-V4.1 decode router gate projection (ds41_gate.cu).
#include <torch/extension.h>
void ds41_gate_projection(const at::Tensor&, const at::Tensor&, at::Tensor, at::Tensor, int64_t, int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("projection", &ds41_gate_projection);
}
