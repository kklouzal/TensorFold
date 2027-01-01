# SPDX-License-Identifier: Apache-2.0
"""The draft experts' planes as the kernels of ``ds41_draft_experts.cu`` read them: every code and scale field where
``load_group`` and ``multiply`` look for it, with the sizes of the launch header."""

import re
from pathlib import Path

import pytest
import torch

from providerone.cuda.sm70 import ds41_draft_experts as de

HEADER = (Path(de.__file__).parent / "ds41_draft_experts_launch.h").read_text()


def constant(name):
    return int(re.search(rf"\b{name} = (\d+)\b", HEADER).group(1))


@pytest.mark.parametrize("rows,steps,group,name", [(64, 160, de.GATE_UP_GROUP, "kGateUpGroupSteps"),
                                                   (96, 18, de.DOWN_GROUP, "kDownGroupSteps")])
def test_every_field_lies_where_the_kernels_read_it(rows, steps, group, name):
    assert (group, de.SCALE_BITS) == (constant(name), constant("kScaleBits"))
    g = torch.Generator().manual_seed(rows)
    codes = torch.randint(0, 256, (2, rows, steps * 16), dtype=torch.uint8, generator=g)
    scales = torch.randint(111, 128, (2, rows, steps), dtype=torch.uint8, generator=g)
    codes[1, 5, 32:48] = 0x88                       # only zeros, some negative: the scale may be anything
    scales[1, 5, 2] = 0
    flat, words = de.planes(codes, scales, group)
    tiles = rows // 32
    flat, words = flat.view(2, tiles, steps, 32, 16), words.view(torch.int32).view(2, tiles, steps // group, 32)
    assert not (words >> group * de.SCALE_BITS).any()
    for lane in range(32):
        row = (lane >> 2 & 3) * 8 + (lane & 3) + (4 if lane & 16 else 0)      # mma's weight row
        for step in range(steps):
            assert torch.equal(flat[:, :, step, lane], codes.view(2, tiles, 32, steps, 16)[:, :, row, step])
            field = words[:, :, step // group, lane] >> de.SCALE_BITS * (step % group) & (1 << de.SCALE_BITS) - 1
            want = scales.view(2, tiles, 32, steps)[:, :, row, step].int() - 127 + 15 + de.SHIFT
            assert torch.equal(field, torch.where(want > 0, want, 1))


def test_groups_that_do_not_make_up_the_steps_are_refused():
    codes, scales = torch.zeros(1, 32, 18 * 16, dtype=torch.uint8), torch.full((1, 32, 18), 120, dtype=torch.uint8)
    for group in (4, 9):
        with pytest.raises(ValueError, match="groups make up the steps"):
            de.planes(codes, scales, group)
