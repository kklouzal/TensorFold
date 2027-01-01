# Third-party notices

## 1Cat SM70 GGUF expert component

`src/providerone/cuda/sm70/onecat_dmv13_core.cuh` retains the original header
from [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM/tree/1b57260a834d40faa32bfc6ac18f050414a8f042),
revision `1b57260a834d40faa32bfc6ac18f050414a8f042`.
`onecat_moe_gu.cu` adapts its grouped expert kernel with owned expert-ID
remapping, bounded panels and two explicitly selected activation epilogues.
`onecat_moe_packing.py` adapts the pinned `gguf_moe_planes.py` and
`gguf_dmv_formats.py` producers with owned input/output validation, bounded
expert staging, project codebooks and an IQ4_XS plane layout.
`onecat_gpu_packing.cu` implements the same pinned plane representation for
active owned experts on the GPU, with caller-owned reusable storage; its
CPU producer remains the independent wire-layout reference.
`onecat_moe_down.cu` adapts the pinned `gguf_dp4a_sm70.cu`, `gguf_q8_1.cuh`
and `gguf_dp4a.cuh` Q8_1 and integer-dot path with owned E256 routing,
scratch and explicit reduction methods. Its GGML/llama.cpp integer formulas
retain the [GGML MIT notice](LICENSES/GGML-MIT.txt).
`onecat_ds41.cu` and `onecat_ds41_dp4a.cuh` adapt the DeepSeek-V4.1
IQ2_XXS/IQ2_XS/IQ1_M Q8_1 integer-dot experts of `gguf_dp4a_sm70.cu`,
`gguf_dp4a.cuh` and `gguf_q8_1.cuh` at 1Cat-vLLM revision
[`4d57473db67eb77a13018d179e4d95169e82044f`](https://github.com/1CatAI/1Cat-vLLM/tree/4d57473db67eb77a13018d179e4d95169e82044f)
without arithmetic changes; `onecat_ds41_codebooks.cuh` is a byte-identical
extract of that revision's MIT-licensed `lattice_codebooks.h` (GGML tables,
[GGML MIT notice](LICENSES/GGML-MIT.txt)); its GGML dequantizer follows
llama.cpp `ggml-quants.c` (MIT). Blob ids and changes are in the notice below.
These files retain the upstream Apache-2.0 SPDX and copyright notices.
The bundled [license](src/providerone/cuda/sm70/onecat_LICENSE.txt) and
[provenance notice](src/providerone/cuda/sm70/onecat_NOTICE.txt) accompany the
component in package data. Inclusion does not qualify or select a serving path.

## 1Cat DeepSeek-V4.1 Triton kernels

`src/providerone/families/deepseek_v4/cuda/kernels/` vendors the DeepSeek-V4.1 Triton kernels of
[1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM/tree/4d57473db67eb77a13018d179e4d95169e82044f),
revision `4d57473db67eb77a13018d179e4d95169e82044f` (mHC, router, C2 compression, Engram hashing, attention,
RoPE/QDQ, norm, indexer top-k, KV packing, SwiGLU, Markov drafting and the software FP8 helpers), and the
multi-request slot, paged, packed, reindex and top-k kernels of a 1Cat overlay snapshot (`mu_*.py`), all under
the Apache License 2.0 with their original SPDX lines. `src/providerone/cuda/sm70/ds41_pool_scores.cu` keeps the
contract of the candidate score kernel of that overlay's patch 191 (Apache-2.0 SPDX), for TP8's head groups and in
ProviderOne's own code. ProviderOne replaces the vLLM imports and environment flags with plain Triton and fixed
production constants and records each change and Triton 3.2 rewrite in the file header. The [license](src/providerone/families/deepseek_v4/cuda/kernels/onecat_v41_LICENSE.txt) and
[provenance notice](src/providerone/families/deepseek_v4/cuda/kernels/onecat_v41_NOTICE.txt), with each file's
Git blob or SHA-256, accompany the component. Inclusion does not qualify or select a serving path.

## 1Cat DeepSeek-V4.1 TurboMind lattice prefill experts

`src/providerone/cuda/sm70/ds41_lattice/` vendors the SM70 TurboMind grouped-GEMM templates of
[1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM/tree/4d57473db67eb77a13018d179e4d95169e82044f) revision
`4d57473db67eb77a13018d179e4d95169e82044f` (TurboMind/LMDeploy, Copyright (c) OpenMMLab, Apache License 2.0, with
1Cat's GGUF lattice quant types; `lattice_codebooks.h` carries GGML tables under the
[GGML MIT notice](LICENSES/GGML-MIT.txt)) and the tile-variant op of a 1Cat overlay
snapshot (patch 340, Apache-2.0 SPDX). `ds41_lattice/ds41kern_tiles.cuh` ports the SwiGLU and `ds41_lattice_moe.cu` the sum of overlay patch 140. ProviderOne
rewrites the quoted include paths relative to each file, replaces the `TORCH_LIBRARY` registration with plain
entry points, replaces the weight operand by an exact decode of the GGUF fields in registers and builds only its variants (the notice lists each modified file). The [license](src/providerone/cuda/sm70/ds41_lattice/LICENSE.txt) and
[provenance notice](src/providerone/cuda/sm70/ds41_lattice/NOTICE.txt), with each file's upstream SHA-256,
accompany the component. Inclusion does not qualify or select a serving path.

## Gemma E4B EAGLE3 adapter

The first-layer boundary in `src/providerone/families/gemma4/cuda/eagle3.py` and
the independent reference in `tests/test_gemma_eagle3.py` adapt the ordered
operations from [Speculators v0.8.0](https://github.com/vllm-project/speculators/tree/894e71f96e0550c3b4cf3915fe6211aab09cadbb),
`src/speculators/models/eagle3/model_definitions.py`, under the Apache License
2.0. See [the license text](LICENSES/Apache-2.0.txt). ProviderOne supplies its own
committed recurrent-cache ownership, shifted token/feature alignment,
vocabulary-offset validation and rejection-sampling integration. Native Llama
attention, normalization, rotary and MLP operations are provided by the
installed Transformers dependency. The separately downloaded draft weights
are not distributed with this source; this code notice does not assign a
license to those weights.

## Historical MLX and mlx-lm adaptations

The [former Apple Silicon runtime](https://github.com/kklouzal/ProviderOne/tree/ffc4fa7f6c3def9d8e046078994a702a37f8a5bd)
used [MLX](https://github.com/ml-explore/mlx) and
[mlx-lm](https://github.com/ml-explore/mlx-lm), MIT License, Copyright © 2023 Apple Inc.
Its DeltaNet implementation in `src/tensorfold/kernels/qwen/dense/v1/lane_tree.py` adapted
mlx-lm's `qwen3_5` and `gated_delta` model math and kernels under its MIT License.

## Qwen Flash Next

The n-gram ID helpers in `src/providerone/families/qwen4_exp/cuda/ngram.py` translate
Hugging Face transformers' `models/qwen4_exp/modeling_qwen4_exp.py` into NumPy with renamed identifiers.
The historical Apple Silicon runtime translated the same helpers into MLX.
Copyright 2026 The Qwen Team and The HuggingFace Inc. team, Apache License 2.0.
See [the license text](LICENSES/Apache-2.0.txt). The same helpers appear in mlx-vlm's
`models/qwen4_exp/language.py`, MIT License, Copyright © 2025 Prince Canuma.

## Historical GLM-5.3-Flash engine for Apple Silicon

The former MLX engine of `glm5_next` (`src/tensorfold/families/glm5_next/`: the forward pass in `model.py`,
`kda.py`, `mla.py` and `mlp.py`, the draft head in `mtp.py`, `runtime.py`) and its Metal kernels
(`src/tensorfold/kernels/glm/flash/v1/`) were written for TensorFold with the following sources.

- The forward pass follows, op for op on its prefill path, the GLM-5.3-Flash (`glm5_next`)
  implementation added to [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) by PR #2030 (by Lazarus-931; MIT License,
  Copyright (c) 2025 Prince Canuma), as vendored by [oMLX](https://github.com/jundot/omlx) (Apache-2.0). Nothing is
  imported from either at runtime.
- `kernels/glm/flash/v1/kda.py` is ported from mlx-vlm PR #2105 ("glm5_next: fuse the KDA decode chain into one
  Metal kernel", by avlp12; `mlx_vlm/models/glm5_next/fused_kda.py`; closed without merging, MIT License,
  Copyright (c) 2025 Prince Canuma): the whole KDA decode step in one Metal kernel. TensorFold runs a window of
  rows in order inside the launch, folds the 4-bit `f_b` / `g_b` projections in with MLX's one-row `qmv_quad`
  arithmetic, and keeps its own rounding points. Its precision rules (precise exp, uncontracted sums of squares)
  are also used in `fused.py`, `moe.py` and `hc.py`.
- `kernels/glm/flash/v1/sparse_attention.py` is mlx-vlm's `indexed_sparse_attention` kernel
  (`mlx_vlm/models/sparse_attention.py`) as extended by mlx-vlm PR #2245 ("Fix GLM-5.3 cached decode batch
  invariance", by raullenchai; closed without merging, MIT License, Copyright (c) 2025 Prince Canuma), adapted to
  TensorFold's single latent cache.
- mlx-vlm PR #2107 (the sparse indexer's incremental decode and a stale-pool fix, by avlp12) needed no code:
  TensorFold's cache already pools once per completed block. Its stale-pool case is pinned by
  `tests/test_glm5_ported_kernels.py`.
- The hyper-connection kernel `_HC_SPLIT` in `kernels/glm/flash/v1/kernels.py`, and the sinkhorn and collapse in
  `hc.py`, repeat the `hc_sinkhorn_collapse` kernel of mlx-vlm's `mlx_vlm/models/deepseek_v4/hyper_connection.py`
  (MIT License, Copyright (c) 2026 Apple Inc.), with its output type set to the input's.
- The 4-bit matvec `_QMV_ROWS` in `kernels.py` is Flash Next's `qmv_rows` with MLX's group-64 scale indexing, and
  the expert kernels (`_EXPERT_GROUP`, `_EXPERT_QMV`) follow Flash Next's `expert_group` / `grouped_gateup`. The
  row kernels in `kernels.py`, `moe.py` and `hc.py` repeat the arithmetic and partitions of MLX 0.32's own kernels (MIT
  License, Copyright © 2023 Apple Inc.): `qmv_fast`, `qmv_quad` and `gather_qmv_fast` (`quantized.h`), `GEMVKernel`
  and `GEMVTKernel` (`gemv.h`) and the `rms_norm` kernels, one row per grid slice with the tiling MLX picks for one
  row, so each row keeps MLX's one-row bits.

## CUDA

The GGML IQ codebooks in `families/qwen4_exp/gguf_tables.py` and their generated
SM70 header retain the integer bits of `ggml/src/ggml-common.h` from
[llama.cpp revision b3fa69955ea81c3b60e77e3c1e2224c4a826ffb9](https://github.com/ggml-org/llama.cpp/tree/b3fa69955ea81c3b60e77e3c1e2224c4a826ffb9).
The original GGML block layouts and dequantization contracts guide the owned
CPU/CUDA implementations. Independent wire fixtures are generated with the
unmodified selected functions from that revision's `ggml-quants.c`. GGML uses
the MIT License, Copyright (c) 2023-2026 The ggml authors; the full notice is in
[LICENSES/GGML-MIT.txt](LICENSES/GGML-MIT.txt).

CUDA backends use [PyTorch](https://github.com/pytorch/pytorch), BSD-3-Clause, and
[Triton](https://github.com/triton-lang/triton), MIT, supplied by NVIDIA's container rather than bundled.
Dense Qwen implements [mlx-lm](https://github.com/ml-explore/mlx-lm)'s model math,
MIT License, Copyright © 2023 Apple Inc. CUDA DFlash2 implementations port z-lab's architecture under
the MIT License, Copyright © 2026 Z Lab.

Flash Next implements transformers' model math under the attribution above. Its new DeltaNet kernel
follows flash-linear-attention's numerics, MIT; its NCCL wrapper follows vLLM's stream convention,
Apache-2.0, without copying either implementation.

GLM's CUDA engine implements transformers' `models/glm5_next/modular_glm5_next.py` math, Apache-2.0,
without including that source. Its draft inputs and thinking-off rendering follow the public GLM recipe
from Mia-AiLab without including recipe code.

GLM EXL3 (`families/glm5_next/cuda/exl3.cu`, `exl3_mm.py`), the shared EXL3 module
(`src/providerone/cuda/exl3/`) and the EXL3 loaders of Qwen3.8-27B and Qwen3.8 Flash Next
(`families/qwen3_5/cuda/exl3_load.py`, `families/qwen4_exp/cuda/exl3.py`) read
[ExLlamaV3](https://github.com/turboderp-org/exllamav3)'s EXL3 format: its trellis layout and bitstream, its
"3inst", "mcg" and "mul1" codebooks, its half-integer bit widths and its tensor-core fragment order. Flash
Next's packs also carry ExLlamaV3's n-gram row codec, read as its `ngram_dequant` reads it. ExLlamaV3 uses the
MIT License, Copyright © 2025 Turboderp. ProviderOne's decoders and kernels are separate implementations,
checked bit for bit against ExLlamaV3's dequantization.

Flash Next's optional int8 and int4 KV caches (`families/qwen4_exp/cuda/kvcache.py`) follow the cache quantization scheme of [ExLlamaV3](https://github.com/turboderp-org/exllamav3) `-cq 8` and `-cq 4` (MIT License, Copyright (c) 2025 Turboderp, text below): groups of 32, one fp16 absmax scale per group, the group rotated by a 32-point Hadamard, midpoint-grid codes, `compand_a == 0`. 8-bit stores each code as a signed int8 (`q - 128`). 4-bit stores two unsigned codes per byte, low nibble first (the same bits as ExLlamaV3's little-endian packing, a uint8 tensor rather than their uint32 words). Their dequantizer folds another `1/sqrt(32)` into the scale and applies the unnormalized butterfly on the way out; this cache applies the normalized H32 to the query and to the merged output instead, and leaves the stored codes rotated. Scales match their quantizer bit for bit. Reconstructed values agree within fp16/bf16 rounding (under 0.01 on random groups), not bit for bit. The quantizer and the attention dequant are written for ProviderOne and checked against an independent reference of that arithmetic.

Flash Next's original FP32-metadata RotorQuant-family formats, including the
Signed128 and Signed64 variants, were informed by a source review of
[scrya-com/rotorquant](https://github.com/scrya-com/rotorquant/tree/fcd76768650659cad2f40a45a330612a7af8f928)
at revision `fcd76768650659cad2f40a45a330612a7af8f928`. ProviderOne implements its own orthogonal block rotations,
Gaussian Lloyd-Max codebooks, packed cache format and attention kernels. No
RotorQuant source is copied, bundled or imported, and its cache format is not
an interoperability contract for those original ProviderOne formats.

The distinct `rotorquant-iso4-sm70-v1` and `rotorquant-planar4-sm70-v1` formats in
`src/providerone/cuda/sm70/rotorquant_compact.py` pin the CUDA ISO4/Planar4 codebook,
quaternion/planar rotation tables, corrected L2 norm, FP16 metadata and packed-nibble convention
from [llama-cpp-turboquant](https://github.com/johndpope/llama-cpp-turboquant/tree/08e025c06ab521e4fa9e5c08b80af57614543e53)
revision `08e025c06ab521e4fa9e5c08b80af57614543e53`, specifically
`ggml/src/ggml-cuda/planar-iso-constants.cuh`, `set-rows-planar-iso.cuh`,
`cpy-planar-iso.cu`, `fattn-common.cuh`, and the block
schema in `ggml/src/ggml-common.h`. The exact table bits are included in the
Python authority and generated native header; ProviderOne adapts the packing,
decoding and attention code for its own GPU storage. That repository uses the
MIT License, Copyright (c) 2023-2026 The ggml authors; the full notice is retained
in [LICENSES/GGML-MIT.txt](LICENSES/GGML-MIT.txt). The maintained wire fixtures
record independently generated reference data and source provenance. This
compact formats' interoperability contracts and qualification are separate from
the original FP32-metadata formats above.

## Vendored code and weights

The former Apple Silicon runtime bundled `src/tensorfold/drafters/vendor/z_lab_dflash/model_mlx.py`,
the unmodified `dflash/model_mlx.py` from [z-lab/dflash](https://github.com/z-lab/dflash), MIT License,
Copyright © 2026 Z Lab.

`src/providerone/families/deepseek_v4/vendor/encoding_dsv4.py` is the unmodified `encoding/encoding_dsv4.py` of
[deepseek-ai/DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) (revision 60d8d70), and
`tests/fixtures/deepseek_v4/` holds two of its test cases, MIT License, Copyright (c) 2023 DeepSeek.
`src/providerone/families/deepseek_v4/rendering.py` is a maintained adaptation of that encoder's
`render_message` and `encode_messages`. It resolves the last-user index once for long, inert assistant/reminder
suffixes; other helpers/templates and the original fallback remain unchanged. Its MIT license and DeepSeek's
copyright notice are retained in `LICENSES/DeepSeek-MIT.txt`.
The former MLX engine drafted with the MTP layer from that checkpoint's last shard (MIT), converted by
`families/deepseek_v4/convert.py`.

`src/providerone/families/deepseek_v4/vendor/encoding_dsv41.py` is the unmodified `encoding/encoding.py` of
[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (revision 1589eba,
SHA-256 `bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f`), MIT License, Copyright (c) 2023 DeepSeek. `families/deepseek_v4/literal_prompts_v41.py`
is a maintained adaptation of its `encode_messages` and `render_message` that routes string construction through
prompt-origin values and resolves the last-user index once; its header states the other changes, and the encoder's
other helpers and its templates are used unchanged. `tests/fixtures/deepseek_v41/recipe_prompts.json` is output of
[deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) 0.2.0, MIT License, Copyright (c) 2026 DeepSeek.

`deploy/gb10/gemma4-chat-template-google-4d7ae498.jinja` is the unmodified `chat_template.jinja` of
[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) (revision 4d7ae49), published by Google
under the Apache License 2.0. See [the license text](LICENSES/Apache-2.0.txt).
`deploy/gb10/gemma4-chat-template-harness-20261119.jinja`, `-20261119-t4.jinja`, `-20261208.jinja` and
`-20261208-t4.jinja` are modified copies of that template (Apache-2.0); their headers state the changes.

ProviderOne ships no model weights. The `z-lab/Qwen3.8-27B-DFlash2` model card states Apache-2.0.
The optional `incoai/GLM-5.3-Flash-DFlash2` model card states CC BY-NC-ND 4.0, for non-commercial use
without derivatives. Each checkpoint keeps its own license.

## MIT License text

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## SM70 QSA selection

`src/providerone/cuda/sm70/qsa_select512.cuh` adapts the general 1024-thread
lexicographic selection kernel from
[1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM/blob/1b57260a834d40faa32bfc6ac18f050414a8f042/csrc/qsa_lexicographic_topk.cuh),
revision `1b57260a834d40faa32bfc6ac18f050414a8f042`, Apache License 2.0,
Copyright contributors to the vLLM project. ProviderOne fixes the selection size
at 512, supports padded output rows, validates causal lengths, and reports
invalid lengths or nonfinite valid-prefix scores through a device status.
The header records the modifications; the license is in
`LICENSES/Apache-2.0.txt`.

## Flash Next CUDA image integration

The multimodal rotary and image-feature integration is adapted from MiaAI-Lab's
[Flash Next vision patch 0008](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/blob/a3aa89835022c55ca8e55008c37785954834e04f/patches/0008-flash-next-vision.patch),
MIT License, Copyright (c) 2026 MiaAI-Lab. The license is included in `LICENSES/MiaAI-Lab-MIT.txt`.
The port preserves the v0.5 CUDA execution APIs and adds an offline EXL3 vision adapter.

## FlashQLA SM70 chunk64 numerical-trial component

`src/providerone/cuda/sm70/gdn_chunk64_kernels.py` contains the three SM70
TileLang generators selected from 1Cat-vLLM v1.5.2, wheel build
`9f970d62885d4d73698d9e7a9859632a65704985`, originally FlashQLA,
Copyright (c) 2026 The Qwen team, Alibaba Group, under the MIT License.
The full license is `src/providerone/cuda/sm70/gdn_chunk64_LICENSE.txt`;
`gdn_chunk64_provenance.json` records exact source and extraction identities.
The owned adapter does not import vLLM or adopt its compiler override.
