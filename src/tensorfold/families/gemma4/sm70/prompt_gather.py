"""Pack FP16 prompt rows for expert GEMMs directly from the input activation."""

import torch
import triton
import triton.language as tl

from tensorfold.cuda.sm70.triton_options import COMPILER_OPTIONS


@triton.jit(do_not_specialize=["input_rows"])
def _gather_prompt_rows(source, index, out, input_rows, WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    source_row = tl.load(index + row)
    columns = tl.arange(0, TILE)
    present = source_row < input_rows
    # A sentinel points one past the input. Suppress its read and write
    # positive zero directly, without allocating an augmented source tensor.
    values = tl.load(source + source_row * WIDTH + columns, mask=present & (columns < WIDTH), other=0)
    tl.store(out + row * WIDTH + columns, values, mask=columns < WIDTH)


def gather_prompt_rows(source: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Read contiguous FP16 rows at internal int64 indices in [0, source rows]."""
    input_rows, width = source.shape
    rows = index.numel()
    output_bits = torch.empty((rows, width), dtype=torch.int16, device=source.device)
    if rows:
        # Work in the storage type, so a live row is a bit-for-bit copy.
        _gather_prompt_rows[(rows,)](source.view(torch.int16), index, output_bits, input_rows,
                                     width, triton.next_power_of_2(width), **COMPILER_OPTIONS)
    return output_bits.view(torch.float16)
