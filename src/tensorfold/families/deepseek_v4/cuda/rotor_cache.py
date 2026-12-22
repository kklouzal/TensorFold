"""DeepSeek's single K=V latent row in the registered SM70 RotorQuant basis."""

import torch

from tensorfold.cuda.sm70 import ds41_rotor_rope as prompt_native
from tensorfold.cuda.sm70 import rotorquant_q4_native as native
from tensorfold.families.deepseek_v4 import ROTOR_KV_DTYPE
from tensorfold.families.qwen4_exp.cuda.rotorquant_ref import CENTROIDS_4
from tensorfold.families.qwen4_exp.kv_formats import get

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
        prompt_native.prepare()  # the prompt rows' H64 chains (kernels/rotor_rope.py from PROMPT_ROWS)
        # The fallback reader borrows this immutable table for the cache and its graph lifetime.
        self.centroids = torch.tensor(CENTROIDS_4, dtype=torch.float32, device=device)
        self.status = torch.tensor([0, -2], dtype=torch.int32, device=device)

    def pack(self, values, valid, layer, *, decode_ring=None, out=None):
        packed = out if out is not None else torch.empty((values.shape[0], ROW_BYTES), dtype=torch.uint8,
                                                         device=values.device)
        if decode_ring is not None:
            ring, positions, slots = decode_ring
            return native.pack_h64_ring(values, valid, packed, ring, positions, slots, status=self.status, layer=layer)
        return native.pack_h64(values, valid, packed, status=self.status, layer=layer)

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
