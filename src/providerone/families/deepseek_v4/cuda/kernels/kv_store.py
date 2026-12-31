# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Provenance: 1Cat-vLLM 4d57473db67eb77a13018d179e4d95169e82044f
#   vllm/models/deepseek_v41/kv_store.py (blob 69d83fb56dac4fc1e2645d5c0911c50d64b3f61a)
# ProviderOne changes (kernel arithmetic verbatim):
# - @triton.jit -> triton_utils.jit: the same JITFunction; launches add the SM70 Triton 3.2 profile options
#   (ptx_version=83, needed with CUDA 12.9 ptxas). Kernel arithmetic unchanged.
# - Only the _fill_selected Triton kernel is vendored (copy each decode token's selected 288-byte rows from the hot
#   ring or host rows into the `selected` buffer that attention_ops._gather_attention_packed reads); the ported
#   tests/cuda/deepseek_v41/test_packed_attn.py uses it. Callers own all buffers: hot [HOT_ROWS, 288] u8, host
#   [rows, 288] u8 (int32-aligned base), selected [<= 8, 512, 288] u8; positions are the forward's positions
#   (newest last).
# - Not vendored: _insert_c and the V41PackedKV owner (SharedHostArena memfd, socket sharing, rank roles, staging);
#   ProviderOne serves from its own packed pages (mu_packed).
# - vllm.triton_utils imports -> package-relative.
"""V4.1 packed long-context KV (G4b) selected-row gather kernel (upstream reference for the ported test)."""

from .triton_utils import jit, tl


@jit(do_not_specialize=["T", "HOT_ROWS"])
def _fill_selected(
    topk,
    positions,
    hot,
    host,
    out,
    T,
    HOT_ROWS,
    RATIO: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t, part = tl.program_id(0), tl.program_id(1)
    j = part * BLOCK + tl.arange(0, BLOCK)
    c = tl.load(topk + t * TOPK + j).to(tl.int64)
    newest = (tl.load(positions + T - 1).to(tl.int64) + 1) // RATIO - 1
    valid = c >= 0
    in_hot = valid & (c > newest - HOT_ROWS)
    w = tl.arange(0, 128)
    words = (w < 72)[None, :]
    hot_words = (hot + (c % HOT_ROWS) * 288).to(tl.pointer_type(tl.int32))
    host_words = (host + c * 288).to(tl.pointer_type(tl.int32))
    a = tl.load(hot_words[:, None] + w[None, :], in_hot[:, None] & words, 0)
    b = tl.load(host_words[:, None] + w[None, :], (valid & ~in_hot)[:, None] & words, 0)
    dst = (out + (t * TOPK + j).to(tl.int64) * 288).to(tl.pointer_type(tl.int32))
    tl.store(dst[:, None] + w[None, :], tl.where(in_hot[:, None], a, b), words)
