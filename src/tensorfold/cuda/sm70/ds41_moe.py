"""DeepSeek-V4.1's mixture of experts for up to 64 decode rows in one launch on SM70 (``ds41_moe.cu``), ETP4: the router
(``ds41_route``), the routes' rows of this rank's experts (``ds41_experts``) and its share of the shared expert, without the
launches, the second stream and the waits between them. A route's row and a token's shared row do not depend on the others.

``Workspace`` owns the scratch and uses the codebook tables of the lane's ``ds41_decode_moe.Workspace``. A call allocates its
outputs from the current stream's caching allocator and enqueues one kernel; graph-capturable. The kernel's CTAs wait for
each other (``ds41_meeting.cuh``): no other such launch may be in flight on the device. The caller retains operands until
current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

HIDDEN, TOP, MAX_ROWS, GATES = 5120, 6, 64, 384
CUDA_FLAGS = ("-O3", "--fmad=false", "--expt-relaxed-constexpr")


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 mixture of experts requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    headers = ("ds41_moe_launch.h", "ds41_route_launch.h", "ds41_route_args.h", "ds41_route_rows.cuh", "ds41_experts_launch.h",
               "ds41_experts_args.h", "ds41_experts_rows.cuh", "ds41_dense_launch.h", "ds41_dense_planes.cuh", "ds41_row_ops.cuh",
               "onecat_dmv13_core.cuh", "rotorquant_q4.cuh", "rotorquant_q4_tables.cuh", "ds41_meeting.cuh", "ds41_meeting.h")
    return load_extension("tf_ds41_moe_", [here / "ds41_moe.cpp", here / "ds41_moe.cu"], [here / name for name in headers],
                          seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


class Workspace:
    """One device's scratch (construct before graph capture)."""

    def __init__(self, tables, meeting):
        """``tables``: the lane's ETP4 ``ds41_decode_moe.Workspace``; ``meeting``: the counter of its meeting kernels
        (``ds41_hc.gate``)."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("create the DeepSeek-V4.1 experts' workspace before graph capture")
        native, device = extension(), tables.buffer.device
        self.tables, self.signs, self.meeting = {kind: tables.table(kind) for kind in (16, 17, 29)}, tables.table(None), meeting
        self.scratch = torch.zeros(native.SCRATCH_BYTES, dtype=torch.uint8, device=device)
        self.experts = torch.zeros(native.EXPERTS_SCRATCH_BYTES, dtype=torch.uint8, device=device)
        self.rows = torch.empty(MAX_ROWS * TOP, HIDDEN, dtype=torch.float16, device=device)

    def __call__(self, x, router, banks, shared, *, counts=None, sample=None, req_slot=None, token_req=None, scratch_slot=0):
        """(the routes' FP16 rows [M * 6, 5120], the shared expert's [M, 5120], the routes' FP32 weights [M, 6]) of FP16 ``x``
        [M, 5120]. A route of weight 0 is another rank's and its row holds whatever was there; the routes' rows are a view
        valid until the next call.

        ``router``: (gate BF16 [384, 5120], bias, ``ds41_gate.fp16_shift`` of the gate, routed scale, first and number of the
        local experts, their map or None), and ``counts`` .. ``scratch_slot``, as in ``ds41_route.route``; ``banks``: (gate, up,
        down, gate_type, down_type, left) as in ``ds41_decode_moe.Workspace.experts`` with fragment_down; ``shared``: the shared
        expert's gate, up [288, 5120] and down [5120, 288], Q5_K ``ds41_dense.Planes``."""
        native, tokens, out = extension(), x.shape[0], {"device": x.device}
        local = torch.empty(tokens, TOP, dtype=torch.int32, **out)
        weights = torch.empty(tokens, TOP, dtype=torch.float32, **out)
        parts = torch.empty(tokens, native.PARTS, GATES, dtype=torch.float32, **out)
        rows, shared_rows = self.rows[:tokens * TOP], torch.empty(tokens, HIDDEN, dtype=torch.float16, **out)
        gate_type, down_type = int(banks[3]), int(banks[4])
        native.moe(x, router, (counts, sample, req_slot, token_req, scratch_slot), parts, local, weights,
                   (*banks[:3], gate_type, down_type, int(banks[5])), (self.tables[gate_type], self.tables[down_type], self.signs),
                   rows, [(p.codes, p.high, p.scale) for p in shared], shared_rows, self.experts, self.scratch, self.meeting)
        return rows, shared_rows, weights
