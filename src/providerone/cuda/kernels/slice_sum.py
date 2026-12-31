"""The split-K slice sum the families' row-invariant matmuls share: one fp32 add a slice, in slice order."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def slice_sum(PART, OUT, total, SK: tl.constexpr, BLOCK: tl.constexpr, F32: tl.constexpr):
    """OUT[i] = PART[0, i] + PART[1, i] + ... + PART[SK - 1, i] for ``total`` contiguous elements of each fp32 slice,
    added in slice order in fp32, stored as fp32 (F32) or rounded once to bf16. The add order fixes the bits.

    No PDL wait: ``providerone.cuda.pdl.wait`` does not resolve under the SM70 profile's Triton 3.2, so the one
    PDL-launched slice sum (qwen4_exp ``qmm._reduce``) keeps its own kernel."""

    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < total
    acc = tl.load(PART + offs, mask=ok, other=0.0)
    for s in tl.static_range(1, SK):
        acc = acc + tl.load(PART + s * total + offs, mask=ok, other=0.0)
    if F32:
        tl.store(OUT + offs, acc, mask=ok)
    else:
        tl.store(OUT + offs, acc.to(tl.bfloat16), mask=ok)
