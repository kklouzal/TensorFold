// Python bindings for the device top-k draw kernels (topk_draw.cu). The Python owner
// (providerone.cuda.device_sampling.DeviceSampler) validates shapes and dtypes and owns every buffer's stream order.
#include <torch/extension.h>

using at::Tensor;

void rank_top_cuda(const Tensor&, int64_t, Tensor&);
void merge_draw_cuda(const Tensor&, const Tensor&, const Tensor&, Tensor&, Tensor&, Tensor&);
int64_t topk_draw_kmax();

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("kmax") = topk_draw_kmax();       // the kernels' KMAX (topk_draw.cu)
    m.def("rank_top", &rank_top_cuda);
    m.def("merge_draw", &merge_draw_cuda);
}
