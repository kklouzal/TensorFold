#include <torch/extension.h>
#include <optional>
#include <vector>
void ds41_pack_planes(torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor,
                      torch::Tensor);
void ds41_restore_planes(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t,
                         int64_t, int64_t, int64_t, int64_t, torch::Tensor);
void ds41_dense_rows(torch::Tensor, std::vector<torch::Tensor>, std::vector<torch::Tensor>,
                     std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<int64_t>,
                     std::vector<int64_t>, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor,
                     int64_t, int64_t, std::optional<torch::Tensor>);
void ds41_q5k_rows(torch::Tensor, torch::Tensor, int64_t, torch::Tensor);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_planes", &ds41_pack_planes);
  m.def("restore_planes", &ds41_restore_planes);
  namespace py = pybind11;
  m.def("dense_rows", &ds41_dense_rows, py::arg("x"), py::arg("codes"), py::arg("high"),
        py::arg("scale"), py::arg("out"), py::arg("fmt"), py::arg("n"), py::arg("K"),
        py::arg("split"), py::arg("warps"), py::arg("ws"), py::arg("cnt"), py::arg("tp"),
        py::arg("mt"), py::arg("addend") = py::none());
  m.def("q5k_rows", &ds41_q5k_rows);
}
