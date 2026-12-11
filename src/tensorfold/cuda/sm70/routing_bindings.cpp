#include <torch/extension.h>
#include <cstdint>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "../kernels/tensor_contracts.cuh"

void routing_select_cuda(const at::Tensor&, at::Tensor&, int);
void routing_route_cuda(const at::Tensor&, at::Tensor&, at::Tensor&, int);
void routing_logits_cuda(const at::Tensor&, const at::Tensor&, at::Tensor&);
void routing_prepare_route_cuda();

void select_experts(const at::Tensor& logits, at::Tensor indices, int64_t experts) {
    TORCH_CHECK(experts == 512 || experts == 256, "SM70 router selects among 256 or 512 experts");
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kFloat && logits.dim() == 2
                && logits.size(1) >= experts && logits.stride(1) == 1 && logits.stride(0) >= logits.size(1),
                "SM70 router requires FP32 CUDA rows with contiguous expert columns");
    TORCH_CHECK(indices.is_cuda() && indices.device() == logits.device()
                && indices.scalar_type() == at::kLong && indices.is_contiguous() && indices.dim() == 2
                && indices.size(0) == logits.size(0) && indices.size(1) > 0 && indices.size(1) <= 32,
                "SM70 router output requires same-device contiguous int64 [rows,1..32]");
    const auto* prop = at::cuda::getDeviceProperties(logits.get_device());
    TORCH_CHECK(prop->major == 7 && prop->minor == 0, "SM70 router requires Volta");
    tensorfold::check_disjoint(indices, {&logits}, "router indices must not overlap logits");
    c10::cuda::CUDAGuard guard(logits.device());
    routing_select_cuda(logits, indices, int(experts));
}

void route_experts(const at::Tensor& logits, at::Tensor picks, at::Tensor weights, int64_t experts) {
    TORCH_CHECK(experts == 512 || experts == 256, "SM70 router selects among 256 or 512 experts");
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kFloat && logits.dim() == 2
                && logits.size(1) >= experts + 1 && logits.stride(1) == 1 && logits.stride(0) >= logits.size(1),
                "SM70 router requires FP32 CUDA rows with contiguous expert/shared columns");
    TORCH_CHECK(picks.is_cuda() && picks.device() == logits.device() && picks.scalar_type() == at::kInt
                && picks.is_contiguous() && picks.dim() == 2 && picks.size(0) == logits.size(0)
                && picks.size(1) >= 2 && picks.size(1) <= 33,
                "SM70 router picks require same-device contiguous int32 [rows,2..33]");
    TORCH_CHECK(weights.is_cuda() && weights.device() == logits.device() && weights.scalar_type() == at::kFloat
                && weights.is_contiguous() && weights.sizes() == picks.sizes(),
                "SM70 router weights require matching contiguous FP32 slots");
    const auto* prop = at::cuda::getDeviceProperties(logits.get_device());
    TORCH_CHECK(prop->major == 7 && prop->minor == 0, "SM70 router requires Volta");
    tensorfold::check_disjoint(picks, {&logits, &weights}, "router picks must not overlap operands");
    tensorfold::check_disjoint(weights, {&logits}, "router weights must not overlap logits");
    c10::cuda::CUDAGuard guard(logits.device());
    routing_route_cuda(logits, picks, weights, int(experts));
}

void router_logits(const at::Tensor& x, const at::Tensor& weight, at::Tensor output) {
    // Flash Next 513 x 2560 or Qwen4-35B-A3B 257 x 2048 (experts + shared gate).
    const bool qwen4 = weight.dim() == 2 && weight.size(0) == 257;
    const int64_t outputs = qwen4 ? 257 : 513, dims = qwen4 ? 2048 : 2560;
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2
                && x.size(0) >= 1 && x.size(0) <= 256
                && x.size(1) == dims && x.stride(1) == 1 && x.stride(0) >= dims,
                "SM70 serial router requires 1..256 channel-contiguous FP16 rows of 2560 (513 outputs) or 2048 (257)");
    TORCH_CHECK(weight.device() == x.device() && weight.scalar_type() == at::kFloat
                && weight.sizes() == at::IntArrayRef({outputs, dims}) && weight.is_contiguous(),
                "SM70 serial router requires contiguous FP32 weights 513x2560 or 257x2048");
    TORCH_CHECK(output.device() == x.device() && output.scalar_type() == at::kFloat
                && output.sizes() == at::IntArrayRef({x.size(0), outputs}) && output.is_contiguous(),
                "SM70 serial router output requires contiguous matching FP32 rows");
    const auto* prop = at::cuda::getDeviceProperties(x.get_device());
    TORCH_CHECK(prop->major == 7 && prop->minor == 0, "SM70 serial router requires Volta");
    tensorfold::check_disjoint(output, {&x, &weight}, "serial router output must not overlap inputs");
    c10::cuda::CUDAGuard guard(x.device());
    routing_logits_cuda(x, weight, output);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("prepare_route", &routing_prepare_route_cuda, "Resolve routing function residency before physical admission");
    module.def("logits", &router_logits, "1..256 FP16 decode rows with the serial FP32 GEMV arithmetic");
    module.def("route", &route_experts, "Stable selection and Torch-rounded FP16 routing weights (256 or 512 experts)");
    module.def("select", &select_experts, "Stable integer-key top-k selection for 256 or 512 SM70 experts");
}
