#include <torch/extension.h>
int64_t mxfp4_workspace_ints(int64_t);
void mxfp4_plan(torch::Tensor, const torch::Tensor&, int64_t);
void mxfp4_gate_up(torch::Tensor, const torch::Tensor&, const torch::Tensor&, int64_t, const torch::Tensor&,
                   const torch::Tensor&, const torch::Tensor&, const torch::Tensor&);
void mxfp4_down(torch::Tensor, const torch::Tensor&, const torch::Tensor&, int64_t, const torch::Tensor&,
                const torch::Tensor&, bool);
void mxfp4_combine(torch::Tensor, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&);
void mxfp4_finish_partials(torch::Tensor, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, int);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("workspace_ints", &mxfp4_workspace_ints);
  m.def("plan", &mxfp4_plan);
  m.def("gate_up", &mxfp4_gate_up);
  m.def("down", &mxfp4_down);
  m.def("combine", &mxfp4_combine);
  m.def("finish_partials", &mxfp4_finish_partials);
}
