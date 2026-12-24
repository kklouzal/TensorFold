"""DeepSeek-V4.1 fused sparse attention for SM70 (the friend's patch 181, ds41mu_attn2.cu, at TP8: 8 heads/rank).

Replaces patch 87's per-64-token passes of ``mu_packed.gather_attention`` (a materialized [64, 640, 512] FP16
key buffer) + cuBLAS Q.K^T + ``_sink_softmax`` + cuBLAS P.K: one token per CTA streams its 128 window keys (this
forward's latents or the slot ring) and its 512 selected packed rows straight into m8n8k4 fragments; scores and
outputs stay in registers. Legacy compressed rows decode exactly as ``kv_pack.unpack_c_row``. RotorQuant
ISO64 H64 windows and compressed rows decode together in their stored basis. In that mode the caller supplies
rotated queries and receives rotated output.

Numerics: FP16 keys and the FP16 probability boundary are patch 87's; the score dot, the softmax sum and P.K
accumulate in FP32 in a different order than cuBLAS (the reference's P.K accumulation is cuBLAS's), so outputs
differ in the last FP16 bits (see tests/cuda/deepseek_v41/test_sm70_ds41_sparse_attention.py).

Operands are ``mu_packed.attend``'s: query [T, 8, 512] FP16, the layer's ring [S + 1, 128, D], this
forward's window latents [T, D] (FP16 D=512 or RotorQuant uint8 D=272), the Step's qsl / req_slot / positions /
valid / token_req, the pool's packed pages / block table / layout region and top-512 int32 positions (compressed
layers), the [8] FP32 sinks. Long single-request H64 prefill can decode the current window once into bounded
per-call FP16 scratch. Older window and compressed keys retain their packed representation.
Graph-capturable without host synchronization.
"""

from functools import lru_cache
from pathlib import Path

import torch

SCALE = 512 ** -0.5
CURRENT_WINDOW_MIN = 1024
CURRENT_WINDOW_MAX = 8192


@lru_cache(maxsize=1)
def extension():
    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("DeepSeek-V4.1 sparse attention requires a Volta-enabled PyTorch build and SM70 device")
    from .source_cache import load_extension

    here = Path(__file__).parent
    sources = [here / "ds41n_sparse_attention.cpp", here / "ds41n_sparse_attention.cu"]
    headers = [here / name for name in (
        "ds41n_sparse_attention.cuh", "ds41n_sparse_attention_args.h", "ds41n_sparse_attention_launch.h", "ds41_rotor_rope.cuh",
        "ds41_meeting.cuh", "ds41_meeting.h", "rotorquant_q4.cuh", "rotorquant_q4_tables.cuh")]
    flags = ["-O3", "--fmad=false"]
    return load_extension("tf_ds41n_sparse_attention_", sources, headers, seed=repr(flags).encode(),
                          cuda_flags=flags)


def prepare():
    """Build/load the extension before serving (otherwise the first call does)."""
    return extension()


def signals(device, rows=64):
    """What ``attend``'s CTAs count each other's progress in: for launches of up to ``rows`` tokens, one after the other."""
    return torch.zeros((rows, 16), dtype=torch.int32, device=device)


def attend(query, positions, step, req_slot, window_ring, window, sink, *, cache=None, block_table=None,
           layout=None, source=None, topk=None, out=None, decode_window=False, signals=None, turn=None, places=None):
    """Sparse attention output [T, 8, 512] FP16 (``mu_packed.attend``'s contract and operands). ``signals``: a token over
    several CTAs (RotorQuant rings) instead of one, which signal each other there (``signals()``; for one launch at a time).
    ``turn`` = (rope, status, layer), with ``signals``: the output is
    ``rotor_rope.rotate_rope_qdq``'s (inverse H64 basis, inverse RoPE, FP8 QDQ) of the FP32 sums, in the same launch;
    ``rope`` FP32 [T, 64]: the cosines and sines of every row's position (``ds41_query.rope_rows``). ``places``, with
    ``signals``: (int32 [T, 640], whether to read it): where the rows' keys lie, which layers that read the same selected keys
    share; the first of them leaves it, and later ones save the way from a row to its request, slot and pages."""
    if out is None:
        out = torch.empty_like(query)
    compressed = cache is not None
    if compressed != (block_table is not None) or compressed != (topk is not None):
        raise ValueError("compressed sparse attention needs cache, block table and top-512 positions together")
    if compressed:
        ratio, _rows, c_offset, _i = layout.regions[source]
        block_size = layout.block_size
        rotor = window_ring.dtype == torch.uint8
        if layout.rotorquant != rotor:
            raise ValueError("compressed row format must match the window-ring mode")
        compressed_row_bytes = layout.compressed_row_bytes
    else:
        ratio, c_offset, block_size, compressed_row_bytes = 1, 0, 1, 0
    extension().attend(out, query, window_ring, window, step.qsl, req_slot, cache if compressed else None,
                       block_table if compressed else None, positions, step.valid, step.token_req,
                       topk if compressed else None, sink, SCALE, block_size, ratio, c_offset, 0, query.shape[0],
                       compressed_row_bytes, decode_window, signals, *(turn or (None, None, 0)), *(places or (None, False)))
    return out
