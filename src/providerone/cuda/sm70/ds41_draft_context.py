"""DeepSeek-V4.1 DSpark context rows on SM70 (``ds41_draft_context.cu``): up to 64 verified tokens, from the ranks' columns of
their projected taps to the stages' window rings, in one launch.

``ContextRows`` keeps its projections and RMS weights and uses a ``ds41_dense.Scratch`` (workspace and meeting counter), so its
calls share the Scratch's stream order and no other launch whose blocks meet (``ds41_meeting.cuh``) may run beside them. A
call enqueues one kernel and allocates nothing; graph-capturable. The caller retains operands until current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

CUDA_FLAGS = ("-O3", "--fmad=false", "--expt-relaxed-constexpr")
CONTEXT_ROWS = 64


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 draft context rows require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_draft_context.cpp", here / "ds41_draft_context.cu"]
    headers = [here / name for name in (
        "ds41_draft_context_launch.h", "ds41_dense_launch.h", "ds41_dense_planes.cuh", "ds41_row_ops.cuh", "ds41_rotor_rope.cuh",
        "onecat_dmv13_core.cuh", "rotorquant_q4.cuh", "rotorquant_q4_tables.cuh", "ds41_meeting.cuh", "ds41_meeting.h")]
    return load_extension("tf_ds41_draft_context_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


class ContextRows:
    """``planes``: the three stages' ``ds41_dense.Planes`` (E8) of wkv [512, 5120]; ``norm`` FP32 [5120], ``kv_norms`` FP32 [512] each:
    the RMS weights."""

    def __init__(self, planes, norm, kv_norms, eps, scratch):
        self.planes, self.norm = [(p.codes, p.scale) for p in planes], norm.float().contiguous()
        self.kv_norms, self.eps, self.scratch = [n.float().contiguous() for n in kv_norms], eps, scratch
        self.scratch.reserve(extension().context_floats(CONTEXT_ROWS // 8), 0)

    def __call__(self, parts, frequencies, ring, slots, positions, *, padding=None):
        """Store the rows of ``parts`` FP16 [world, T, 5120 / world] in ``ring`` FP16 [slots, 3, rows, 512] at INT64 ``slots`` and
        ``positions`` [T] (row position mod rows). Rows of the ``padding`` slot go to its INT64 rows [T] instead: (slot, rows).
        Destinations must be distinct; one outside the ring traps the device."""
        slot, rows = (-1, slots) if padding is None else padding
        extension().context(parts, self.norm, self.planes, self.kv_norms, frequencies, ring, slots, positions, slot, rows,
                            self.eps, self.scratch.ws, self.scratch.meeting)
