// Bounded, caller-owned buffers for native SM70 unique-history attention.
#include <torch/extension.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/core/InferenceMode.h>
#include <cmath>
#include <limits>
#include <cstdint>
#include "paged_attention_host.cuh"

using T = at::Tensor;

void sm70_paged_statistics_cuda(const T&, const T&, const T&, T&, int, int, const T&, int, float);
void sm70_paged_merge_cuda(const T&, const T&, T&, int, const T&);
void sm70_paged_values_cuda(const T&, const T&, const T&, const T&, T&, int, int, const T&, int, int, float);
void sm70_paged_merge_values_cuda(const T&, const T&, T&, int, const T&, int);
void sm70_paged_rn_qk_cuda(const T&, const T&, const T&, const T&, T&, int, int, const T&, int, int, bool);
void sm70_paged_rn_merge_cuda(const T&, const T&, T&, int, const T&);
void sm70_paged_rn_pv_cuda(const T&, const T&, const T&, T&, int, int, const T&, int);
void sm70_paged_aten_pack_cuda(const T&, const T&, T&, int, const T&);
void sm70_paged_aten_gather_cuda(const T&, const T&, T&, T&, T&, int, int, const T&);
void sm70_paged_aten_weight_cuda(const T&, const T&, const T&, const T&, T&, const T&);
int sm70_paged_local_heads();

namespace {
// The device translation unit fixes LOCAL (query heads per rank) at compile time; one owner row
// carries HEADS = 4 * LOCAL heads of its KV-head group.
constexpr int WORLD = 8, DIM = 256;
const int LOCAL = sm70_paged_local_heads(), HEADS = 4 * LOCAL;
using tf_sm70_paged_host::check;
using tf_sm70_paged_host::controls;
using tf_sm70_paged_host::selections;

int rows_of(const T& queries) {
    check(queries, queries, at::kHalf, "gathered queries");
    const auto* properties = at::cuda::getDeviceProperties(queries.get_device());
    TORCH_CHECK(properties->major == 7 && properties->minor == 0, "paged owner attention requires SM70");
    TORCH_CHECK(queries.dim() == 4 && queries.size(0) == WORLD && queries.size(1) <= INT32_MAX
                && queries.size(2) == LOCAL && queries.size(3) == DIM, "queries require [8,rows,", LOCAL, ",256]");
    return int(queries.size(1));
}

void statistics(const T& value, const T& owner, int rows, bool gathered) {
    check(value, owner, at::kFloat, "softmax statistics");
    if (gathered) {
        TORCH_CHECK(value.dim() == 4 && value.size(0) == WORLD && value.size(1) == rows
                    && value.size(2) == HEADS && value.size(3) == 2, "gathered statistics require [8,rows,", HEADS, ",2]");
    } else {
        TORCH_CHECK(value.dim() == 3 && value.size(0) == rows && value.size(1) == HEADS && value.size(2) == 2,
                    "statistics require [rows,", HEADS, ",2]");
    }
}

void format(int bits, int codec) {
    TORCH_CHECK((bits == 8 && (codec == 0 || codec == 8 || codec == 12))
                || (bits == 4 && ((codec >= 1 && codec <= 5) || codec == 9 || codec == 10 || codec == 11)),
                "paged owner attention supports ordinary Q8, eight-bit RotorQuant kernel codec 8/12, "
                "pinned Iso4 codec10 or Planar4 codec9");
}

float attention_scale(double scale) {
    TORCH_CHECK(std::isfinite(scale) && scale > 0 && scale <= std::numeric_limits<float>::max(),
                "attention scale must be positive and finite FP32");
    const float value = float(scale);
    TORCH_CHECK(std::isfinite(value) && value > 0, "attention scale must be positive and finite FP32");
    return value;
}

void distinct(const T& output, const T& input) {
    // Contiguity was established once above; preserve only the cross-buffer
    // aliasing check needed while earlier input phases still own their data.
    at::assert_no_overlap(output, input);
}
void writable(const T& value) {
    TORCH_CHECK(!value.requires_grad() && (!value.is_inference() || c10::InferenceMode::is_enabled()),
                "ATen owner output requires non-grad storage and its active inference scope");
}
}  // namespace

void local_statistics(const T& queries, const T& selected, const T& table, T output,
                      int group, int page_tokens, const T& layer, int key_bits, int key_codec, double scale) {
    const int rows = rows_of(queries);
    controls(table, queries, rows, group, page_tokens, layer);
    selections(selected, queries, rows);
    statistics(output, queries, rows, false);
    format(key_bits, key_codec);
    for (const auto* input : {&queries, &selected, &table, &layer}) distinct(output, *input);
    c10::cuda::CUDAGuard guard(queries.device());
    sm70_paged_statistics_cuda(queries, selected, table, output, group, page_tokens, layer,
                              key_codec, attention_scale(scale));
}

void merge_statistics(const T& gathered, const T& table, T output, int group, int page_tokens, const T& layer) {
    check(gathered, gathered, at::kFloat, "gathered statistics");
    const auto* properties = at::cuda::getDeviceProperties(gathered.get_device());
    TORCH_CHECK(properties->major == 7 && properties->minor == 0, "paged owner attention requires SM70");
    TORCH_CHECK(gathered.dim() == 4 && gathered.size(1) <= INT32_MAX, "gathered statistics geometry");
    const int rows = int(gathered.size(1));
    controls(table, gathered, rows, group, page_tokens, layer);
    statistics(gathered, gathered, rows, true);
    statistics(output, gathered, rows, false);
    distinct(output, gathered);
    distinct(output, table);
    distinct(output, layer);
    c10::cuda::CUDAGuard guard(gathered.device());
    sm70_paged_merge_cuda(gathered, table, output, group, layer);
}

void normalized_partial(const T& queries, const T& selected, const T& table, const T& global, T output,
                        int group, int page_tokens, const T& layer, int key_bits, int key_codec,
                        int value_bits, int value_codec, double scale) {
    const int rows = rows_of(queries);
    controls(table, queries, rows, group, page_tokens, layer);
    selections(selected, queries, rows);
    statistics(global, queries, rows, false);
    check(output, queries, at::kFloat, "partial values");
    TORCH_CHECK(output.dim() == 3 && output.size(0) == rows && output.size(1) == HEADS && output.size(2) == DIM,
                "partial values require [rows,", HEADS, ",256]");
    format(key_bits, key_codec);
    format(value_bits, value_codec);
    TORCH_CHECK(key_bits == value_bits && key_codec == value_codec,
                "paged attention requires one homogeneous Q8 or compact Q4 key/value profile");
    for (const auto* input : {&queries, &selected, &table, &global, &layer}) distinct(output, *input);
    c10::cuda::CUDAGuard guard(queries.device());
    sm70_paged_values_cuda(queries, selected, table, global, output, group, page_tokens, layer,
                          key_codec, value_codec,
                          attention_scale(scale));
}

void merge_values(const T& gathered, const T& table, T output, int rank, int page_tokens,
                  const T& layer, int value_bits, int value_codec) {
    check(gathered, gathered, at::kFloat, "gathered partial values");
    const auto* properties = at::cuda::getDeviceProperties(gathered.get_device());
    TORCH_CHECK(properties->major == 7 && properties->minor == 0, "paged owner attention requires SM70");
    TORCH_CHECK(gathered.dim() == 4 && gathered.size(0) == WORLD && gathered.size(1) <= INT32_MAX
                && gathered.size(2) == HEADS && gathered.size(3) == DIM,
                "gathered partial values require [8,rows,", HEADS, ",256]");
    TORCH_CHECK(rank >= 0 && rank < WORLD, "local query rank must lie in0..7");
    const int rows = int(gathered.size(1));
    controls(table, gathered, rows, rank / 4 * 4, page_tokens, layer);
    check(output, gathered, at::kHalf, "local attention output");
    TORCH_CHECK(output.dim() == 3 && output.size(0) == rows && output.size(1) == LOCAL && output.size(2) == DIM,
                "local attention output requires [rows,", LOCAL, ",256]");
    format(value_bits, value_codec);
    distinct(output, gathered);
    distinct(output, table);
    distinct(output, layer);
    c10::cuda::CUDAGuard guard(gathered.device());
    sm70_paged_merge_values_cuda(gathered, table, output, rank, layer, value_codec);
}

namespace {
void rn_heads(int heads) {
    TORCH_CHECK(heads == 1 || heads == 4 || heads == HEADS, "RN heads per block must be explicitly 1, 4 or ", HEADS);
}
void rn_probability(const T& probability, const T& owner, int rows) {
    check(probability, owner, at::kHalf, "global Half probabilities");
    TORCH_CHECK(probability.dim() == 3 && probability.size(0) == rows && probability.size(1) == HEADS
                && probability.size(2) == 2051, "RN Half-P requires exact[rows,", HEADS, ",2051] caller-owned receive storage");
}
void rn_values(const T& output, const T& owner, int rows) {
    check(output, owner, at::kFloat, "RN local values");
    TORCH_CHECK(output.dim() == 3 && output.size(0) == rows && output.size(1) == HEADS && output.size(2) == DIM,
                "RN local values require[rows,", HEADS, ",256]");
}
}

void rn_local_statistics(const T& queries, const T& selected, const T& table, T output,
        int group, int page_tokens, const T& layer, int key_bits, int key_codec, int heads) {
    const int rows = rows_of(queries);
    controls(table, queries, rows, group, page_tokens, layer);
    selections(selected, queries, rows);
    statistics(output, queries, rows, false);
    format(key_bits, key_codec);
    rn_heads(heads);
    for (const auto* input : {&queries, &selected, &table, &layer}) distinct(output, *input);
    c10::cuda::CUDAGuard guard(queries.device());
    sm70_paged_rn_qk_cuda(queries, selected, table, output, output, group, page_tokens, layer,
                          key_codec, heads, false);
}

void rn_merge_statistics(const T& gathered, const T& table, T output, int group, int page_tokens, const T& layer) {
    check(gathered, gathered, at::kFloat, "RN gathered statistics");
    const auto* properties = at::cuda::getDeviceProperties(gathered.get_device());
    TORCH_CHECK(properties->major == 7 && properties->minor == 0, "RN owner attention requires SM70");
    TORCH_CHECK(gathered.dim() == 4 && gathered.size(1) <= INT32_MAX, "RN gathered statistics geometry");
    const int rows = int(gathered.size(1));
    controls(table, gathered, rows, group, page_tokens, layer);
    statistics(gathered, gathered, rows, true);
    statistics(output, gathered, rows, false);
    for (const auto* input : {&gathered, &table, &layer}) distinct(output, *input);
    c10::cuda::CUDAGuard guard(gathered.device());
    sm70_paged_rn_merge_cuda(gathered, table, output, group, layer);
}

void rn_probabilities(const T& queries, const T& selected, const T& table, const T& global, T output,
        int group, int page_tokens, const T& layer, int key_bits, int key_codec, int heads) {
    const int rows = rows_of(queries);
    controls(table, queries, rows, group, page_tokens, layer);
    selections(selected, queries, rows);
    statistics(global, queries, rows, false);
    rn_probability(output, queries, rows);
    format(key_bits, key_codec);
    rn_heads(heads);
    for (const auto* input : {&queries, &selected, &table, &global, &layer}) distinct(output, *input);
    c10::cuda::CUDAGuard guard(queries.device());
    sm70_paged_rn_qk_cuda(queries, selected, table, global, output, group, page_tokens, layer,
                          key_codec, heads, true);
}

void rn_partial_values(const T& probability, const T& selected, const T& table, T output,
        int page_tokens, const T& layer, int value_bits, int value_codec) {
    check(probability, probability, at::kHalf, "RN global Half-P");
    const auto* properties = at::cuda::getDeviceProperties(probability.get_device());
    TORCH_CHECK(properties->major == 7 && properties->minor == 0, "RN owner attention requires SM70");
    TORCH_CHECK(probability.dim() == 3 && probability.size(0) <= INT32_MAX, "RN probability geometry");
    const int rows = int(probability.size(0));
    rn_probability(probability, probability, rows);
    controls(table, probability, rows, 0, page_tokens, layer);
    selections(selected, probability, rows);
    rn_values(output, probability, rows);
    format(value_bits, value_codec);
    for (const auto* input : {&probability, &selected, &table, &layer}) distinct(output, *input);
    c10::cuda::CUDAGuard guard(probability.device());
    sm70_paged_rn_pv_cuda(probability, selected, table, output, rows, page_tokens, layer,
                          value_codec);
}

void pack_owner_queries(const T& queries, const T& table, T output, int group, int page_tokens, const T& layer) {
    const int rows = rows_of(queries);
    TORCH_CHECK(rows > 0 && rows <= 256, "ATen owner query rows require1..256");
    controls(table, queries, rows, group, page_tokens, layer);
    check(output, queries, at::kHalf, "ATen packed query tile");
    writable(output);
    TORCH_CHECK(output.sizes() == at::IntArrayRef({rows, 1, HEADS, DIM}) && !output.requires_grad()
                && !queries.requires_grad(), "ATen queries require plain[rows,1,", HEADS, ",256] Half storage");
    for (const auto* input : {&queries, &table, &layer}) distinct(output, *input);
    c10::cuda::CUDAGuard guard(queries.device());
    sm70_paged_aten_pack_cuda(queries, table, output, group, layer);
}

void gather_owner_q8(const T& selected, const T& table, T keys, T values, T valid,
        int first, int group, int page_tokens, const T& layer) {
    check(selected, selected, at::kInt, "ATen canonical selections");
    TORCH_CHECK(selected.dim() == 3 && selected.size(1) > 0 && selected.size(1) <= 256, "ATen selected row geometry");
    const int rows = int(selected.size(1));
    controls(table, selected, rows, group, page_tokens, layer);
    selections(selected, selected, rows);
    check(keys, selected, at::kHalf, "ATen decoded key panel");
    check(values, selected, at::kHalf, "ATen decoded value panel");
    check(valid, selected, at::kBool, "ATen selected-key validity");
    writable(keys); writable(values); writable(valid);
    TORCH_CHECK(keys.dim() == 4 && keys.size(0) > 0 && keys.size(0) <= rows
                && keys.size(1) > 0 && keys.size(1) <= 2051 && keys.size(2) == 1 && keys.size(3) == DIM,
                "ATen Q8 panels require[panel,keys<=2051,1,256]");
    TORCH_CHECK(first >= 0 && int64_t(first) + keys.size(0) <= rows,
                "ATen panel must be contained in the current descriptor prefix");
    TORCH_CHECK(values.sizes() == keys.sizes()
                && valid.sizes() == at::IntArrayRef({keys.size(0), 1, keys.size(1)})
                && !keys.requires_grad() && !values.requires_grad(), "ATen panel output schema differs");
    for (const auto* output : {&keys, &values, &valid})
        for (const auto* input : {&selected, &table, &layer}) distinct(*output, *input);
    distinct(keys, values); distinct(keys, valid); distinct(values, valid);
    c10::cuda::CUDAGuard guard(selected.device());
    sm70_paged_aten_gather_cuda(selected, table, keys, values, valid, first, page_tokens, layer);
}

void weight_owner_normalized(const T& normalized, const T& local_lse, const T& global,
        const T& table, T output, int group, int page_tokens, const T& layer) {
    check(normalized, normalized, at::kHalf, "ATen normalized local values");
    TORCH_CHECK(normalized.dim() == 3 && normalized.size(0) > 0 && normalized.size(0) <= 256
                && normalized.size(1) == HEADS && normalized.size(2) == DIM,
                "ATen normalized local values require[rows,", HEADS, ",256]");
    const int rows = int(normalized.size(0));
    controls(table, normalized, rows, group, page_tokens, layer);
    check(local_lse, normalized, at::kFloat, "ATen local LSE");
    TORCH_CHECK(local_lse.sizes() == at::IntArrayRef({rows, HEADS}), "ATen local LSE requires[rows,", HEADS, "]");
    statistics(global, normalized, rows, false);
    rn_values(output, normalized, rows);
    writable(output);
    TORCH_CHECK(!normalized.requires_grad() && !local_lse.requires_grad() && !output.requires_grad(),
                "ATen owner weights do not provide an autograd path");
    for (const auto* input : {&normalized, &local_lse, &global, &table, &layer}) distinct(output, *input);
    c10::cuda::CUDAGuard guard(normalized.device());
    sm70_paged_aten_weight_cuda(normalized, local_lse, global, table, output, layer);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.attr("aten_owner_family") = "aten-cutlass-q8-normalized-lse-owner-v1";
    module.attr("aten_owner_max_keys") = 2051;
    module.def("pack_owner_queries", &pack_owner_queries);
    module.def("gather_owner_q8", &gather_owner_q8);
    module.def("weight_owner_normalized", &weight_owner_normalized);
    module.attr("rn_family") = "sm70-paged-owner-rn-ex2-p2051-v1";
    module.attr("rn_graph_family") = "owner-attention-rn-five-phase-v1";
    module.attr("rn_max_selected") = 2051;
    module.attr("rn_log2e_bits") = uint32_t(0x3fb8aa3b);
    module.attr("rn_algorithm") = "qk-fma8-shuffle5/ordered32-ml/ex2-nonftz/half-global-p/pv-stride32-shuffle5";
    module.def("rn_local_statistics", &rn_local_statistics);
    module.def("rn_merge_statistics", &rn_merge_statistics);
    module.def("rn_probabilities", &rn_probabilities);
    module.def("rn_partial_values", &rn_partial_values);
    module.attr("local_heads") = LOCAL;
    module.attr("descriptor_abi") = tf_sm70_paged::ABI_VERSION;
    module.attr("descriptor_words") = int(tf_sm70_paged::WORD_COUNT);
    module.attr("descriptor_schema_id") = tf_sm70_paged::SCHEMA_ID;
    module.def("local_statistics", &local_statistics);
    module.def("merge_statistics", &merge_statistics);
    module.def("normalized_partial", &normalized_partial);
    module.def("merge_values", &merge_values);
}
