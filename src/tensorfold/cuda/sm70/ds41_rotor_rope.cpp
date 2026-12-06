// Bindings for the DeepSeek-V4.1 H64 attention chains at prompt rows (ds41_rotor_rope.cu).
#include <torch/extension.h>
void ds41_rotor_rows(const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor, at::Tensor, bool, int64_t,
                     int64_t, int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rows", &ds41_rotor_rows);
}
