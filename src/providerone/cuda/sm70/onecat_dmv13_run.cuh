// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
// ProviderOne split (onecat_NOTICE.txt): upstream gguf_dmv13_core.cuh's torch host wrapper (launch, run), verbatim;
// the kernels it launches are onecat_dmv13_core.cuh's, included first in the same enclosing namespace.
#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>

#include <vector>

namespace {

template <int KW, int TN, int FA, int FB>
void launch(const Segs& segs, const half* x, int ldx, int M, int K, int S,
            int G, int split, float* ws, int* cnt, int tiles, cudaStream_t st) {
  constexpr int W = KW * TN;
  const size_t xs_bytes = static_cast<size_t>(KW) * 256 * 16 + TAB_VECS * 16;
  const size_t red_bytes = static_cast<size_t>(W) * 256 * 4;
  const size_t smem = xs_bytes > red_bytes ? xs_bytes : red_bytes;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(dense_mv<KW, TN, FA, FB>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         90 * 1024);
    init = true;
  }
  dense_mv<KW, TN, FA, FB><<<dim3(tiles, split), 32 * W, smem, st>>>(
      segs, x, ldx, M, K, S, G, split, ws, cnt);
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "dense_mv launch: ", cudaGetErrorString(e));
}

}  // namespace

// codes/high/scale: per segment planes; out: per segment [M, n] views.
inline void run(torch::Tensor x, std::vector<torch::Tensor> codes,
                std::vector<torch::Tensor> high,
                std::vector<torch::Tensor> scale,
                std::vector<torch::Tensor> out, std::vector<int64_t> fmt,
                std::vector<int64_t> n, int64_t K, int64_t split, int64_t warps,
                torch::Tensor ws, torch::Tensor cnt, int64_t tp,
                std::optional<torch::Tensor> sgate = std::nullopt,
                std::optional<torch::Tensor> tab = std::nullopt,
                std::optional<torch::Tensor> ab_w = std::nullopt,
                std::optional<torch::Tensor> ab_out = std::nullopt,
                std::optional<torch::Tensor> pair_out = std::nullopt,
                std::optional<torch::Tensor> amax_ws = std::nullopt,
                std::optional<torch::Tensor> amax_out = std::nullopt,
                std::optional<torch::Tensor> amax_cnt = std::nullopt) {
  Segs segs{};
  if (amax_out && amax_out->numel()) {
    segs.amax_ws =
        reinterpret_cast<unsigned long long*>(amax_ws->data_ptr<int64_t>());
    segs.amax_out =
        reinterpret_cast<unsigned long long*>(amax_out->data_ptr<int64_t>());
    segs.amax_cnt = amax_cnt->data_ptr<int>();
  }
  if (pair_out && pair_out->numel()) {
    segs.pair = 1;
    segs.hout = reinterpret_cast<half*>(pair_out->data_ptr());
    segs.hld = static_cast<int>(pair_out->stride(0));
  }
  if (ab_w && ab_w->numel()) {
    segs.ab_w = reinterpret_cast<const half*>(ab_w->data_ptr());
    segs.ab_out = reinterpret_cast<half*>(ab_out->data_ptr());
    segs.ab_n = static_cast<int>(ab_w->size(0));
    segs.ab_ld = static_cast<int>(ab_out->stride(0));
  }
  segs.tab = tab && tab->numel()
                 ? reinterpret_cast<const uint4*>(tab->data_ptr())
                 : nullptr;
  segs.sgate = sgate && sgate->numel()
                   ? reinterpret_cast<const half*>(sgate->data_ptr())
                   : nullptr;
  segs.nseg = static_cast<int>(codes.size());
  TORCH_CHECK(segs.nseg <= MAXSEG);
  int tiles = 0;
  for (int i = 0; i < segs.nseg; ++i) {
    Seg& s = segs.s[i];
    s.codes = reinterpret_cast<const uint4*>(codes[i].data_ptr());
    s.high = high[i].numel()
                 ? reinterpret_cast<const uint4*>(high[i].data_ptr())
                 : nullptr;
    s.scale = reinterpret_cast<const uint4*>(scale[i].data_ptr());
    s.out = reinterpret_cast<half*>(out[i].data_ptr());
    s.out_ld = out[i].stride(0);
    s.n = static_cast<int>(n[i]);
    s.fmt = static_cast<int>(fmt[i]);
    s.tile0 = tiles;
    tiles += (s.n + 32 * tp - 1) / (32 * tp);
  }
  const int M = static_cast<int>(x.size(0));
  TORCH_CHECK(M <= 8);
  TORCH_CHECK(!DMV_FULLK || K % 128 == 0, "K must be a multiple of 128");
  const int S = static_cast<int>((K + 31) / 32);
  const int G = (S + 3) / 4;
  auto st = at::cuda::getCurrentCUDAStream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr());
  const int ldx = static_cast<int>(x.stride(0));
  float* wsp = ws.data_ptr<float>();
  int* cp = cnt.data_ptr<int>();
  TORCH_CHECK(split <= 8);
  if (segs.pair) {
    TORCH_CHECK(segs.nseg == 2 && n[0] == n[1] && tp % 2 == 0,
                "pair mode: gate/up of equal n, even tp");
    TORCH_CHECK((n[0] / 32) % (tp / 2) == 0,
                "pair mode: tiles must divide by tp/2");
    tiles = static_cast<int>(n[0]) / 32 / (tp / 2);
  }
  segs.main_tiles = tiles;
  if (segs.ab_n > 0) tiles += (segs.ab_n + warps * tp - 1) / (warps * tp);
  int fa = segs.s[0].fmt, fb = fa;
  for (int i = 1; i < segs.nseg; ++i)
    if (segs.s[i].fmt != fa) fb = segs.s[i].fmt;
  for (int i = 0; i < segs.nseg; ++i)
    TORCH_CHECK(segs.s[i].fmt == fa || segs.s[i].fmt == fb,
                "at most two formats per launch");
#define CFG(A, B, X, Y)                                                  \
  if (warps == A && tp == B && fa == X && fb == Y)                       \
    return launch<A, B, X, Y>(segs, xp, ldx, M, K, S, G, split, wsp, cp, \
                              tiles, st);
#define FMTS(A, B)       \
  CFG(A, B, Q6K, Q6K);   \
  CFG(A, B, Q6K, Q4K);   \
  CFG(A, B, Q4K, Q6K);   \
  CFG(A, B, Q6K, LUT4);  \
  CFG(A, B, LUT4, Q6K);  \
  CFG(A, B, Q4K, Q4K);   \
  CFG(A, B, Q5K, Q5K);   \
  CFG(A, B, LUT4, LUT4); \
  CFG(A, B, Q8, Q8);     \
  CFG(A, B, Q4K, LUT4);  \
  CFG(A, B, LUT4, Q4K);  \
  CFG(A, B, Q5K, LUT4);  \
  CFG(A, B, LUT4, Q5K);  \
  CFG(A, B, Q5K, Q6K);   \
  CFG(A, B, Q6K, Q5K);   \
  CFG(A, B, Q4K, Q5K);   \
  CFG(A, B, Q5K, Q4K);   \
  CFG(A, B, LUT4, Q8);   \
  CFG(A, B, Q8, LUT4);
  FMTS(4, 1);
  FMTS(2, 2);
  FMTS(4, 2);
  FMTS(8, 2);
  FMTS(4, 4);
  FMTS(2, 4);
  FMTS(8, 1);
#undef FMTS
#undef CFG
  TORCH_CHECK(false, "unsupported warps/tp");
}
