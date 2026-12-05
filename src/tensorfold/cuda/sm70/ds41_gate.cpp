// Bindings for the DeepSeek-V4.1 FP32-coefficient projections (ds41_gate.cu): router gate, compressor rows, and the
// fused decode router.
#include <torch/extension.h>
void ds41_gate_projection(const at::Tensor&, const at::Tensor&, at::Tensor, at::Tensor, int64_t, int64_t);
void ds41_rows_projection(const at::Tensor&, const std::vector<at::Tensor>&, at::Tensor,
                          const std::vector<at::Tensor>&);
void ds41_route(const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor, at::Tensor, at::Tensor,
                at::Tensor, const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
                const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&, int64_t, int64_t, int64_t, double,
                int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("projection", &ds41_gate_projection);
  m.def("rows", &ds41_rows_projection);
  m.def("route", &ds41_route);
}
