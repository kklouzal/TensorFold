// Python bindings for the device top-k draw kernels (topk_draw.cu). The Python owner
// (tensorfold.cuda.device_sampling.DeviceSampler) validates shapes and dtypes and owns every buffer's stream order.
#include <torch/extension.h>

using at::Tensor;

void rank_top_cuda(const Tensor&, int64_t, Tensor&);
void merge_draw_cuda(const Tensor&, const Tensor&, const Tensor&, Tensor&, Tensor&, Tensor&);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("kmax") = 128;
    m.def("rank_top", &rank_top_cuda);
    m.def("merge_draw", &merge_draw_cuda);
}
