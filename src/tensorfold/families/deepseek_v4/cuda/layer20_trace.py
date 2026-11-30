"""Single-row graph-owned fingerprints for the natural D7 state sweep."""

from hashlib import sha256
import json
import sys


MARKER = "[ds41 layer20 row] "
LAYER, POSITION, INPUT_ID = 20, 8196, 270
_SHAPES = {"serial": (8196, 0, None), "draft": (8193, 3, 1)}
FIELDS = frozenset({
    "attn_input", "q_low", "kv_low", "query_rope", "query_rotated", "physical_window", "packed_window",
    "comp_projection", "comp_latent", "index_key", "packed_latent", "index_q_raw", "index_query_qdq",
    "index_weights", "top512", "attention_raw", "attention_partial", "attention_tp", "ffn_input", "ffn_output",
    "next_attn_input",
})


def _fingerprint(value):
    import torch

    raw = value.detach().contiguous().view(torch.uint8).cpu().numpy()
    return {"shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch."),
            "sha256": sha256(raw).hexdigest()}


class Layer20Trace:
    def __init__(self, role):
        self.role = role
        self.anchor, self.row, self.sequence = _SHAPES[role]
        self.buffers = {}
        self.emitted = False

    def save(self, **fields):
        # Each shape retains capture's clones until its final replay. Only one
        # row is saved, at the operation boundary before later buffer reuse.
        self.buffers.update((name, value[self.row].clone()) for name, value in fields.items())

    def emit(self, rank, slot, positions, ids, *, sequence=None):
        if self.emitted:
            return
        self.emitted = True
        anchor = int(positions[0])
        position, token = int(positions[self.row]), int(ids[self.row])
        record = {"schema": 1, "layer": LAYER, "role": self.role, "rank": rank, "slot": int(slot),
                  "anchor": anchor, "row": self.row, "position": position, "input_id": token,
                  "sequence": sequence}
        if (anchor, position, token, sequence) != (self.anchor, POSITION, INPUT_ID, self.sequence):
            record["error"] = "actual staged layer20 frame differs from the sealed natural row"
        elif self.buffers.keys() != FIELDS or self.buffers["top512"].shape != (512,):
            record["error"] = "layer20 graph lacks the exact field coverage"
        else:
            # Keep ordered and unordered identity distinct. Sort only the
            # completed CPU copy, outside the captured graph and native state.
            top = self.buffers["top512"].cpu()
            fields = {name: _fingerprint(value) for name, value in self.buffers.items() if name != "top512"}
            fields["top512"] = _fingerprint(top)
            fields["top512_sorted"] = _fingerprint(top.sort().values)
            record["fields"] = fields
        sys.stdout.write(MARKER + json.dumps(record, separators=(",", ":")) + "\n")
        sys.stdout.flush()
