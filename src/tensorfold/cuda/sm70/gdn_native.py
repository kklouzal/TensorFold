"""Native FP16 chain/replay for the existing Flash Next State/GDNScratch ABI."""

from functools import lru_cache
from pathlib import Path

SPLIT_MIN_ROWS = 64  # prompt-chunk sized GDN chains; see chain()

# Per-rank value heads -> key heads the native kernels serve (gdn_common.cuh's key_heads): Flash Next 16/48 (three
# value heads a key head) and Qwen4-35B 16/32 (two), whole layer or TP2/TP4/TP8 share. Value-head counts are disjoint.
KEY_HEADS = {48: 16, 24: 8, 12: 4, 6: 2, 32: 16, 16: 8, 8: 4, 4: 2}


@lru_cache(maxsize=1)
def extension():
    from .provider import _native
    from .source_cache import load_extension

    prepared = _native()  # Retain the selected SM70/toolkit/ABI admission and identity.
    root = Path(__file__).parent
    sources = [root / "gdn_bindings.cpp", root / "gdn.cu", root / "gdn_prefill_split.cu"]
    headers = [root.parent / "kernels/gdn_recurrence.cuh", root.parent / "kernels/tensor_contracts.cuh",
               root / "gdn_common.cuh"]
    return load_extension("tf_sm70_gdn_", sources, headers, seed=prepared.__name__.encode(),
                          cuda_flags=["-O3", "--fmad=false"], source_root=root.parent)


def chain(p, conv, weight, initial, decay_parameter, bias, norm, eps, rows, scratch, final, output, sums,
          *, negative_decay=False):
    import torch

    # Prompt chunks run the multi-block form (gdn_prefill_split.cu: bitwise chain's results, ~8x faster per 1024-row
    # chunk on V100). Short (decode) chains keep the single-launch serial kernel: its three launches measured no
    # integrated gain there (C8 decode 114 vs 117-120 tok/s). The split form takes a caching-allocator workspace,
    # so graph captures keep the serial kernel too.
    native = extension()
    split = rows >= SPLIT_MIN_ROWS and not torch.cuda.is_current_stream_capturing()
    run = native.split_chain if split else native.chain
    return run(p, conv, weight, initial, decay_parameter, bias, norm, eps, rows, output, sums, final,
               scratch.k, scratch.v, scratch.g, scratch.b, getattr(scratch, "keep_rows", None), negative_decay)


def replay(initial, scratch, rows, final):
    return extension().replay(initial, scratch.k, scratch.v, scratch.g, scratch.b, rows, final)


def batch_chain(p, weight, decay, bias, norm, eps, tables, layer, output, sums, *, negative_decay=False):
    """One unchanged chain body per independent(State,value-head) CTA."""
    from tensorfold.families.qwen4_exp.cuda.gdn_multi import NativeTables

    if type(tables) is not NativeTables:
        raise TypeError("native GDN batch requires the current owned frame")
    pointers, starts = tables.operands(layer, p, output, sums)
    return extension().batch_chain(p, weight, decay, bias, norm, eps, pointers, starts, output, sums, negative_decay)


def prepare_batch(device, value_heads):
    """Resolve the exact kernel functions before physical startup admission."""
    import torch
    with torch.cuda.device(device):
        extension().prepare_batch(value_heads)


def batch_chain_prepared(p, weight, decay, bias, norm, eps, operands, output, sums, *, negative_decay=False):
    """Submit cold-validated exact-owner descriptor views, including on its capture stream.

    The decoder retains the static tables and registered pointees until graphs
    retire. Its live actor issues/validates the fresh frame before every replay.
    Native operand geometry/alias checks remain the same batch entry contract.
    """
    pointers, starts = operands
    return extension().batch_chain(p, weight, decay, bias, norm, eps, pointers, starts, output, sums, negative_decay)
