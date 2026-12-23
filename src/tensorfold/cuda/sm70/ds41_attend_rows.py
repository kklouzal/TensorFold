"""DeepSeek-V4.1 decode rows from the queries to the hidden rows' partial sums in one launch on SM70
(``ds41_attend_rows.cu``): sparse attention over RotorQuant rings and pages (``ds41_sparse_attention``'s contract), the
output's inverse H64 basis, inverse RoPE and FP8 QDQ, and the projections ``wo_a`` and ``wo_b``, for 1 to 64 rows.

``AttendRows`` is one layer's: it keeps the layer's output projections and uses their Scratch's meeting counter, so its
calls share the Scratch's stream order and no other launch whose blocks meet (``ds41_meeting.cuh``) may run beside them. A
call enqueues one kernel and allocates its output and scratch from the current stream's caching allocator;
graph-capturable. The caller retains operands until current-stream completion.
"""

from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import torch

from .ds41_sparse_attention import SCALE

CUDA_FLAGS = ("-O3", "--fmad=false")
MAX_ROWS = 64
SHAPES = (1024, 4096), (5120, 1024)


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 attention rows require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_attend_rows.cpp", here / "ds41_attend_rows.cu"]
    headers = [here / name for name in (
        "ds41_attend_rows_launch.h", "ds41_dense_launch.h", "ds41_dense_planes.cuh", "onecat_dmv13_core.cuh",
        "ds41_meeting.cuh", "ds41_meeting.h", "ds41_rotor_rope.cuh", "ds41_sparse_attention.cuh",
        "ds41_sparse_attention_args.h", "ds41_sparse_attention_launch.h", "rotorquant_q4.cuh", "rotorquant_q4_tables.cuh")]
    headers += [here.parent / name for name in ("small_gather_launch.h", "small_gather_lines.cuh", "small_gather_lines128.cuh")]
    return load_extension("tf_ds41_attend_rows_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


class AttendRows:
    """``wo_a`` and ``wo_b``: ``ds41_dense.Group``s of one [1024, 4096] and one [5120, 1024] Q5_K or Q8_0 projection."""

    def __init__(self, wo_a, wo_b):
        members = *wo_a.members, *wo_b.members
        if tuple((m.n, m.k) for m in members) != SHAPES:
            raise ValueError(f"attention rows need projections {SHAPES}, got {[(m.n, m.k) for m in members]}")
        self.planes = [(m.codes, m.high, m.scale, m.fmt) for m in members]
        self.meeting = wo_a.scratch.meeting

    def __call__(self, query, step, ring, window, sink, turn, *, cache=None, block_table=None, layout=None, layer=None,
                 topk=None, later=None):
        """``ds41_sparse_attention.attend``'s operands (``layer``: its ``source``) with ``turn`` = (``ds41_query.rope_rows`` of
        the layer's table, status, layer) -> FP32 [T, 5120]: each the FP16-rounded partial, for the cross-rank sum. ``later``
        (``Collectives.ahead``'s sum of [T, 5120]): it gets them instead, in its first hop's lines, and is returned."""
        out = None if later else torch.empty((query.shape[0], SHAPES[1][0]), dtype=torch.float32, device=query.device)
        block, ratio, offset, row_bytes = 1, 1, 0, 0
        if topk is not None:
            if not layout.rotorquant:
                raise ValueError("attention rows read RotorQuant pages")
            block, row_bytes = layout.block_size, layout.compressed_row_bytes
            ratio, _rows, offset, _index = layout.regions[layer]
        with later.call() if later else nullcontext() as parameters:
            extension().run(out, parameters, query, ring, window, step.qsl, step.req_slot, cache, block_table, step.positions,
                            step.valid, step.token_req, topk, sink, SCALE, block, ratio, offset, row_bytes, *turn, *self.planes,
                            self.meeting)
        return later or out
