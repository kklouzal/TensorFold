"""DeepSeek's K=V latent rows in the registered SM70 RotorQuant basis: 4-bit codes in the pages, 8-bit in the window."""

import torch

from providerone.cuda.sm70 import ds41_query
from providerone.cuda.sm70 import ds41_rotor_rope as prompt_native
from providerone.cuda.sm70 import rotorquant_q4_native as native
from providerone.families.deepseek_v4 import ROTOR_KV_DTYPE
from providerone.families.qwen4_exp.kv_formats import get

DIM = 512
FORMAT = get(ROTOR_KV_DTYPE)
ROW_BYTES = FORMAT.value_bytes(DIM)


def live_rows(step, scratch):
    # The decode graph has one request per token row. Its padding uses a
    # scratch slot even though the graph's device validity words are all true.
    if step.single_token_slots:
        slots = step.req_slot[:step.valid.shape[0]]
        return step.valid & (slots >= 0) & (slots < scratch)
    return step.valid


class RotorCache:
    def __init__(self, device):
        native.extension()  # Build/import before graph capture.
        ds41_query.prepare()
        prompt_native.prepare()  # the prompt rows' H64 chains (kernels/rotor_rope.py from PROMPT_ROWS)
        self.status = torch.tensor([0, -2], dtype=torch.int32, device=device)

    def pack(self, values, valid, layer):
        """The pages' rows of compressed latents [R, 512]."""
        packed = torch.empty((values.shape[0], ROW_BYTES), dtype=torch.uint8, device=values.device)
        return native.pack_h64(values, valid, packed, status=self.status, layer=layer)

    def pack_window(self, values, valid, layer, *, out=None):
        """The window's rows of normalized, turned latents [T, 512], in ``out`` when given."""
        return ds41_query.pack_window(values, valid, status=self.status, layer=layer, out=out)

    # Prompt rows in the model's own coordinates: the bits of the separate RoPE / QDQ calls, whose values must be finite.
    def turn(self, rows, cs, valid, layer, *, fp8=None):
        """``apply_rope(rows, positions, table)`` of FP16 [T, 512] or [T, H, 512], ``cs`` as below; ``fp8``: gets its FP8."""
        return prompt_native.turn(rows, cs, valid, layer=layer, fp8=fp8)

    def turn_back(self, output, cs, valid, layer):
        """``rope_qdq(output, positions, table, inverse=True, group=32)``."""
        return prompt_native.turn(output, cs, valid, layer=layer, back=True)

    # One-launch chains (kernels/rotor_rope.py): the bits of the separate RoPE / QDQ and native rotate_h64 calls.
    def rope_rotate(self, query, positions, table, valid, layer, cs=None):
        """``native.rotate_h64(apply_rope(query, positions, table), valid)`` with this cache's status (``cs``:
        ``rotor_rope.rope_cs(positions, table)`` or None)."""
        from .kernels.rotor_rope import rope_rotate

        return rope_rotate(query, positions, table, valid, status=self.status, layer=layer, cs=cs)

    def unrotate_rope_qdq(self, output, positions, table, valid, layer, cs=None):
        """``rope_qdq(native.rotate_h64(output, valid, inverse=True), positions, table, inverse=True, group=32)``."""
        from .kernels.rotor_rope import rotate_rope_qdq

        return rotate_rope_qdq(output, positions, table, valid, status=self.status, layer=layer, cs=cs)
