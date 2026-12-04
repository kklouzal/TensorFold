"""Bit-exactness of the decode indexer glue fusions (2026-12-04) against the expressions they replaced, kept here
verbatim as the oracle (CUDA, or CPU under TRITON_INTERPRET=1):

- quant_rope.apply_rope(shift=) vs the clamped shifted positions tensor.
"""

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels.quant_rope import apply_rope, rope_table
from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET

DEVICE = "cpu" if INTERPRET else "cuda"
pytestmark = pytest.mark.skipif(not INTERPRET and not torch.cuda.is_available(), reason="CUDA or TRITON_INTERPRET")


def bits(x):
    return x.view(torch.int16) if x.dtype == torch.float16 else x.view(torch.int32)


def test_rope_shift_equals_the_clamped_positions():
    torch.manual_seed(0)
    table = rope_table(64, compressed=True, device=DEVICE)
    positions = torch.tensor([0, 1, 2, 3, 63, 64, 65, 500, -2], device=DEVICE)
    for dim in (128, 512):
        x = torch.randn(len(positions), dim, device=DEVICE).half()
        for shift in (0, 1, 3):
            want = apply_rope(x, (positions - shift).clamp_min(0), table)
            assert torch.equal(bits(apply_rope(x, positions, table, shift=shift)), bits(want)), (dim, shift)
