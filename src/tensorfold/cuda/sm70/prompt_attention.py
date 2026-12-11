"""Tensor-core (mma.m8n8k4) local phases for SM70 unique-history prompt attention.

Selected by ``history_owner`` for prefill owners of the RN family with ordinary
Q8 (bits 8, codec 0) or owned RotorQuant caches (``paged_attention.KERNEL_FORMATS``).
It replaces the per-row RN local statistics/probability/value phases with one
CTA per query row that shares every compacted local K/V tile across the 4 x local
GQA heads of the KV head. Descriptor/selection/status semantics (shared device
helpers in ``paged_attention_device.cuh``) and the statistics/value collective
formats are those of ``paged_attention``:

* ``fused_local``   -> (m, l) [rows,12,2] FP32 plus the UNNORMALIZED local sum
  exp(s - m) v [rows,12,256] FP32 in one pass.
* ``weight_values`` -> after the ordinary statistics gather and RN merge, the
  globally normalized [rows,12,256] local partial for the value gather.

Arithmetic: exact Q8 codes (c + 0.5) and FP16 queries in the tensor core, FP32
group scales applied after each 32-dim group dot (K) or folded into FP16 P with
an exact power-of-two range (V); RN ex2 exponentials. RotorQuant codes enter as
their FP16-rounded centroids with the codec's per-128 scale in the same places;
their local sums stay in the stored basis (merge_values inverse-rotates). The caller retains every
descriptor-addressed tensor through stream completion, as for the RN family.
"""

from functools import lru_cache
from pathlib import Path

from .paged_attention_descriptor import ABI_VERSION, SCHEMA_ID, WORDS

FAMILY = "sm70-paged-owner-tc884-q8-exact-code-v1"
CUDA_FLAGS = ("-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")


@lru_cache(maxsize=None)
def extension(local_heads=3):
    """The module for ``local_heads`` query heads per rank (paged_attention.LOCAL_HEADS); 3 is the original build."""
    from .paged_attention import _local_heads
    from .provider import _native
    from .source_cache import load_extension

    prepared = _native()
    root = Path(__file__).parent
    sources = [root / "prompt_attention_bindings.cpp", root / "prompt_attention.cu"]
    headers = [root / "paged_attention_host.cuh", root / "paged_attention_descriptor.cuh", root / "paged_attention_device.cuh",
               root / "rotorquant_q4.cuh", root / "rotorquant_q4_tables.cuh"]
    _local_heads(local_heads)
    variant = () if local_heads == 3 else (f"-DTF_PAGED_LOCAL_HEADS={local_heads}",)
    module = load_extension("tf_sm70_prompt_attention_" + ("" if local_heads == 3 else f"h{local_heads}_"),
                            sources, headers, seed=prepared.__name__.encode(),
                            cuda_flags=CUDA_FLAGS + variant, source_root=root.parent)
    if getattr(module, "local_heads", None) != local_heads:
        raise RuntimeError("tensor-core prompt attention module differs from its requested local head count")
    if (getattr(module, "descriptor_abi", None), getattr(module, "descriptor_words", None),
            getattr(module, "descriptor_schema_id", None), getattr(module, "family", None)) != (
                ABI_VERSION, WORDS, SCHEMA_ID, FAMILY):
        raise RuntimeError("tensor-core prompt attention ABI/family differs from its caller")
    return module


def _controls(group_start, page_tokens, key_bits, key_codec):
    if type(group_start) is not int or group_start not in (0, 4):
        raise ValueError("a KV-head group starts at rank zero or four")
    if type(page_tokens) is not int or not 0 < page_tokens <= 2**31 - 1 or page_tokens % 4:
        raise ValueError("history pages require positive int32 complete pooling groups")
    from .paged_attention import KERNEL_FORMATS

    if type(key_bits) is not int or type(key_codec) is not int or (key_bits, key_codec) not in KERNEL_FORMATS:
        raise ValueError("tensor-core prompt attention supports ordinary Q8 or an owned RotorQuant kernel codec")


def fused_local(queries, selections, row_table, statistics, unnormalized, *, group_start, page_tokens,
                layer, key_bits=8, key_codec=0):
    _controls(group_start, page_tokens, key_bits, key_codec)
    extension(queries.shape[2]).fused_local(queries, selections, row_table, statistics, unnormalized, group_start,
                            page_tokens, layer, key_bits, key_codec)
    return statistics, unnormalized


def weight_values(unnormalized, local_statistics, global_statistics, row_table, out, *, layer):
    """``local_statistics`` must be this rank's (m, l) as published by ``fused_local``."""
    extension(unnormalized.shape[1] // 4).weight_values(unnormalized, local_statistics, global_statistics, row_table, out, layer)
    return out
