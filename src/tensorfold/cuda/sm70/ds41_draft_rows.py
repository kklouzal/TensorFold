"""DeepSeek-V4.1 DSpark draft rows on SM70 (``ds41_draft_rows.cu``), one launch each: ``AttentionRows``, a stage's attention from
its inputs, the 5 rows of up to 16 requests, to the hidden rows' partial sums; ``ContextRows``, up to 64 verified tokens from the
ranks' columns of their projected taps to the stages' window rings.

Both keep their projections and RMS weights and use a ``ds41_dense.Scratch`` (workspace and meeting counter), so their calls
share the Scratch's stream order and no other launch whose blocks meet (``ds41_meeting.cuh``) may run beside them. A call
enqueues one kernel and allocates only its output from the current stream's caching allocator; graph-capturable.
The caller retains operands until current-stream completion.
"""

import math
from functools import lru_cache
from pathlib import Path

import torch

CUDA_FLAGS = ("-O3", "--fmad=false", "--expt-relaxed-constexpr")
MAX_REQUESTS, BLOCK, HIDDEN, CONTEXT_ROWS = 16, 5, 5120, 64
SHAPES = (1280, 5120), (512, 5120), (4096, 1280), (1024, 4096), (5120, 1024)


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 draft rows require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_draft_rows.cpp", here / "ds41_draft_rows.cu"]
    headers = [here / name for name in (
        "ds41_draft_rows_launch.h", "ds41_dense_launch.h", "ds41_dense_planes.cuh", "ds41_row_ops.cuh", "ds41_rotor_rope.cuh",
        "onecat_dmv13_core.cuh", "rotorquant_q4.cuh", "rotorquant_q4_tables.cuh", "ds41_meeting.cuh", "ds41_meeting.h")]
    return load_extension("tf_ds41_draft_rows_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


class AttentionRows:
    """``planes``: ``ds41_dense.Planes`` (E8) of wq_a [1280, 5120], wkv [512, 5120], wq_b [4096, 1280], wo_a [1024, 4096] and wo_b
    [5120, 1024]; ``q_norm`` FP32 [1280], ``kv_norm`` FP32 [512]: the RMS weights; ``sink`` FP32 [8].
    Built before graph capture (it reads ``q_norm``'s largest magnitude)."""

    def __init__(self, planes, q_norm, kv_norm, sink, eps, scratch):
        from .ds41_dense import E8

        if tuple(p.shape for p in planes) != SHAPES or any(p.fmt != E8 for p in planes):
            raise ValueError(f"draft rows need E8 projections {SHAPES}, got {[(*p.shape, p.fmt) for p in planes]}")
        largest = float(q_norm.abs().max())
        # The power of two at or above the weight's largest magnitude: FP16(low * weight / 2^k) cannot overflow.
        self.low_scale = 2.0 ** math.ceil(math.log2(largest)) if largest > 0 else 1.0
        self.low_weight, self.kv_weight = q_norm.float() / self.low_scale, kv_norm.float().contiguous()
        self.sink, self.eps = sink.float().contiguous(), eps
        self.planes, self.scratch = [(p.codes, p.scale) for p in planes], scratch
        self.scratch.reserve(extension().work_floats(MAX_REQUESTS * BLOCK // 8), 0)

    def __call__(self, x, frequencies, ring, slots, anchors, window_start, *, scale=512 ** -0.5):
        """FP32 [5 B, 5120] (FP16 values) of FP16 ``x`` [5 B, 5120] over ``ring`` FP16 [slots, rows, 512] (this stage's window;
        position p at row p mod rows, every row that a request may read exists; positions below ``window_start[slot]`` are
        masked), INT64 ``slots`` and ``anchors`` [B]."""
        out = torch.empty(x.shape[0], HIDDEN, dtype=torch.float32, device=x.device)
        extension().attention(x, self.planes, self.low_weight, self.low_scale, self.kv_weight, self.sink, frequencies, ring, slots,
                              anchors, window_start, scale, self.eps, self.scratch.ws, self.scratch.meeting, out)
        return out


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
