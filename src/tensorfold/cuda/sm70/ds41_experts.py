"""DeepSeek-V4.1 routed experts of up to 64 decode rows in one launch on SM70 (``ds41_experts.cu``), ETP4: the routes' rows
that ``ds41_decode_moe.Workspace.experts`` sums, without its launch boundaries, reloaded activations and per-block table
copies. INT8 activations and dots as there; the gate / up sums and the activation scales stay FP32 (rounded to FP16
there), so the rows are not its bits. A route's row does not depend on the rows and routes beside it. The launch can make
this rank's part of the shared expert as well (``ds41_dense``'s products of Q5_K planes, its gate and up not rounded).

``Workspace`` owns the scratch and uses the codebook tables of the lane's ``ds41_decode_moe.Workspace``. A call enqueues one
kernel, allocates nothing and is graph-capturable; calls on one workspace are stream-ordered. The kernel's CTAs wait for
each other (``ds41_meeting.cuh``): no other such launch may be in flight on the device.
"""

from functools import lru_cache
from pathlib import Path

import torch

HIDDEN, TOP, MAX_ROWS = 5120, 6, 64
INNER, Q5K = 288, 1     # the shared expert's hidden values a rank holds; ds41_dense's plane format
CUDA_FLAGS = ("-O3", "--fmad=false", "--expt-relaxed-constexpr")


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 decode experts require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_experts.cpp", here / "ds41_experts.cu"]
    headers = [here / "ds41_experts_launch.h", here / "ds41_meeting.cuh", here / "ds41_meeting.h", here / "ds41_row_ops.cuh",
               here / "ds41_dense_planes.cuh", here / "ds41_dense_launch.h", here / "onecat_dmv13_core.cuh",
               here / "rotorquant_q4.cuh", here / "rotorquant_q4_tables.cuh"]
    return load_extension("tf_ds41_experts_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def shared_planes(gate_up, down):
    """``partials``' ``shared``: the planes of a rank's part of the shared expert from its ``ds41_dense.Group``s, or None where
    the launch does not take them."""
    members = *getattr(gate_up, "members", ()), *getattr(down, "members", ())
    if [(m.n, m.k, m.fmt) for m in members] != [(n, k, Q5K) for n, k in ((INNER, HIDDEN), (INNER, HIDDEN), (HIDDEN, INNER))]:
        return None
    return tuple((m.codes, m.high, m.scale) for m in members)


class Workspace:
    """One device's scratch (construct before graph capture)."""

    def __init__(self, tables):
        """``tables``: the lane's ETP4 ``ds41_decode_moe.Workspace``."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("create the DeepSeek-V4.1 experts' workspace before graph capture")
        device = tables.buffer.device
        self.tables = {kind: tables.table(kind) for kind in (16, 17, 29)}
        self.signs = tables.table(None)
        self.scratch = torch.zeros(extension().SCRATCH_BYTES, dtype=torch.uint8, device=device)
        self.rows = torch.empty(MAX_ROWS * TOP, HIDDEN, dtype=torch.float16, device=device)

    def partials(self, x, ids, probabilities, gate, up, down, gate_type, down_type, left, *, shared=None):
        """The routes' FP16 rows [M * 6, 5120] of FP16 ``x`` [M, 5120], INT32 local ``ids`` and FP32 ``probabilities``
        [M, 6] (0: no route, its row holds whatever was there): a view valid until the next call. With ``shared``
        (``shared_planes``) also this rank's rows of the shared expert, FP16 [M, 5120], a new tensor: (rows, shared rows)."""
        out = self.rows[:x.shape[0] * TOP]
        common = None if shared is None else (*shared, torch.empty_like(x))
        extension().experts(x, ids, probabilities, out, gate, up, down, int(gate_type), int(down_type), int(left),
                            self.tables[int(gate_type)], self.tables[int(down_type)], self.signs, self.scratch,
                            common)
        return out if shared is None else (out, common[-1])
