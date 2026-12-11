#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void gdn_front_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                    const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
                    at::Tensor&, bool);
void gdn_back_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, double, at::Tensor&, at::Tensor&, bool);

static void check(const at::Tensor& x, at::ScalarType t, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == t, name, ": expected a contiguous CUDA tensor");
}

// The kernels serve only Flash Next's 16/48 layer and its TP2 share (three value heads a key head); any other
// geometry (e.g. Qwen4-35B's two value heads a key head) is refused rather than read with the wrong layout.
static void heads_check(int64_t nv, const at::Tensor& P) {
    TORCH_CHECK(nv == 48 || nv == 24, "BF16 GDN front/back serve 16/48 or 8/24 key/value heads, not ", nv,
                " value heads");
    const int64_t nk = nv / 3;
    TORCH_CHECK(P.dim() == 2 && P.size(1) == 2 * nk * 128 + 2 * nv * 128 + 2 * nv, "BF16 GDN projection width");
}

void front(const at::Tensor& P, const at::Tensor& conv_ptrs, const at::Tensor& sid, const at::Tensor& win,
           const at::Tensor& cw, const at::Tensor& a_log, const at::Tensor& dt_bias, at::Tensor q, at::Tensor k,
           at::Tensor v, at::Tensor g, at::Tensor beta, bool pdl) {
    check(P, at::kBFloat16, "P");
    check(conv_ptrs, at::kLong, "conv pointers");
    check(sid, at::kInt, "stream ids");
    check(win, at::kInt, "windows");
    check(cw, at::kBFloat16, "conv weight");
    check(a_log, at::kFloat, "A_log");
    check(dt_bias, at::kFloat, "dt_bias");
    check(q, at::kFloat, "q");
    check(k, at::kFloat, "k");
    check(v, at::kBFloat16, "v");
    check(g, at::kFloat, "g");
    check(beta, at::kFloat, "beta");
    TORCH_CHECK(win.dim() == 2 && win.size(1) == 4 && sid.numel() == win.size(0) && P.size(0) >= win.size(0),
                "one 4-tap window and one stream id a row");
    heads_check(a_log.numel(), P);
    TORCH_CHECK(q.dim() == 3 && q.size(1) * 3 == a_log.numel() && k.sizes() == q.sizes(), "BF16 GDN q/k geometry");
    c10::cuda::CUDAGuard guard(P.device());
    gdn_front_cuda(P, conv_ptrs, sid, win, cw, a_log, dt_bias, q, k, v, g, beta, pdl);
}

void back(const at::Tensor& y, const at::Tensor& P, const at::Tensor& norm_w, double eps, at::Tensor out,
          at::Tensor xs, bool pdl) {
    check(y, at::kBFloat16, "y");
    check(P, at::kBFloat16, "P");
    check(norm_w, at::kBFloat16, "norm");
    check(out, at::kBFloat16, "out");
    check(xs, at::kFloat, "group sums");
    TORCH_CHECK(y.dim() == 3 && y.size(2) == 128 && P.size(0) >= y.size(0), "y is (rows, value heads, 128)");
    heads_check(y.size(1), P);
    c10::cuda::CUDAGuard guard(y.device());
    gdn_back_cuda(y, P, norm_w, eps, out, xs, pdl);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("front", &front);
    m.def("back", &back);
}
