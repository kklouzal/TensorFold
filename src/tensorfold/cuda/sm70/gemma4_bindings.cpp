// Python bindings for the Gemma 4 SM70 kernels (gemma4.cu). Callers own every buffer and its stream order;
// Existing buffer shapes/dtypes are validated by the Python owner. The optional routing map's values
// and disjoint storage are owned by checkpoint loading or a drained move and retained across graph replay.
#include <torch/extension.h>

using at::Tensor;
using pybind11::arg;

void w4_rows_cuda(const Tensor&, int64_t, const Tensor&, const Tensor&, const Tensor&, int64_t, int64_t, Tensor&,
                  int64_t, bool);
void w4_expert_gateup_cuda(const Tensor&, int64_t, int64_t, const Tensor&, const Tensor&, const Tensor&,
                           const Tensor&, int64_t, int64_t, Tensor&);
void w4_expert_down_cuda(const Tensor&, int64_t, int64_t, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                         const Tensor&, int64_t, int64_t, Tensor&, int64_t);
void w4_dequant_cuda(const Tensor&, const Tensor&, int64_t, int64_t, Tensor&);
void expert_prompt_combine_cuda(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, Tensor&);
void bf16_rows_cuda(const Tensor&, int64_t, const Tensor&, int64_t, int64_t, Tensor&, int64_t, double);
void i8_rows_cuda(const Tensor&, int64_t, const Tensor&, const Tensor&, int64_t, int64_t, Tensor&, int64_t, double);
void router_cuda(const Tensor&, int64_t, const Tensor&, int64_t, int64_t, Tensor&, Tensor&, int64_t, const Tensor&,
                 int64_t, int64_t, Tensor&, Tensor&, Tensor&, const c10::optional<Tensor>&);
void route_cuda(const Tensor&, int64_t, int64_t, int64_t, const Tensor&, int64_t, int64_t, Tensor&, Tensor&, Tensor&,
                const c10::optional<Tensor>&);
void rms_cuda(const Tensor&, int64_t, const c10::optional<Tensor>&, int64_t, double, double, Tensor&);
void attn_tail_cuda(const Tensor&, int64_t, int64_t, int64_t, Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                    double, double, Tensor&, Tensor&, Tensor&);
void ffn_tail_cuda(const Tensor&, int64_t, int64_t, int64_t, Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                   const Tensor&, double, Tensor&, const c10::optional<Tensor>&);
void embed_cuda(const Tensor&, int64_t, const Tensor&, int64_t, double, Tensor&);
void qkv_prep_cuda(const Tensor&, int64_t, int64_t, int64_t, int64_t, const Tensor&, const Tensor&, const Tensor&,
                   const Tensor&, const Tensor&, Tensor&, const Tensor&, const Tensor&, const c10::optional<Tensor>&,
                   int64_t, double, int64_t);
void attn_cuda(const Tensor&, int64_t, int64_t, const Tensor&, const Tensor&, const c10::optional<Tensor>&,
               const Tensor&, int64_t, bool, int64_t, int64_t, int64_t, double, int64_t, int64_t, Tensor&, Tensor&,
               Tensor&, Tensor&, int64_t);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("profile") = "gemma4-sm70-w4a16-v1";
    m.def("w4_rows", &w4_rows_cuda);
    m.def("w4_expert_gateup", &w4_expert_gateup_cuda);
    m.def("w4_expert_down", &w4_expert_down_cuda);
    m.def("w4_dequant", &w4_dequant_cuda);
    m.def("expert_prompt_combine", &expert_prompt_combine_cuda);
    m.def("bf16_rows", &bf16_rows_cuda);
    m.def("i8_rows", &i8_rows_cuda);
    m.def("router", &router_cuda, arg("x"), arg("rows"), arg("router_weights"), arg("experts"), arg("hidden"),
          arg("logits"), arg("counter"), arg("topk"), arg("scale"), arg("first"), arg("count"), arg("ids"),
          arg("weights"), arg("local"), arg("placement") = pybind11::none());
    m.def("route", &route_cuda, arg("logits"), arg("rows"), arg("experts"), arg("topk"), arg("scale"),
          arg("first"), arg("count"), arg("ids"), arg("weights"), arg("local"), arg("placement") = pybind11::none());
    m.def("rms", &rms_cuda);
    m.def("attn_tail", &attn_tail_cuda);
    m.def("ffn_tail", &ffn_tail_cuda);
    m.def("embed", &embed_cuda);
    m.def("qkv_prep", &qkv_prep_cuda);
    m.def("attn", &attn_cuda);
}
