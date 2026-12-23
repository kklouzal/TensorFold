"""DeepSeek-V4.1 decode rows from the low-rank attention projections to the scores' operands in one launch on SM70
(``ds41_query.cu``): the query's RMS norm, ``wq_b``, RoPE and H64 basis, and the window row's RMS norm, RoPE and
RotorQuant packing (codec 11), for 1 to 64 rows.

``QueryRows`` is one layer's: it keeps the layer's ``wq_b`` Group and RMS weights and uses the Group's Scratch (workspace
and meeting counter), so its calls share the Scratch's stream order and no other launch whose blocks meet
(``ds41_meeting.cuh``) may run beside them. A call enqueues one kernel and allocates only its outputs from the current
stream's caching allocator; graph-capturable. The caller retains operands until current-stream completion.
"""

import math
from functools import lru_cache
from pathlib import Path

import torch

CUDA_FLAGS = ("-O3",)
MAX_ROWS = 64
SHAPE = (4096, 1280)


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 query rows require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_query.cpp", here / "ds41_query.cu"]
    headers = [here / "ds41_query_launch.h", here / "ds41_dense_launch.h", here / "ds41_dense_planes.cuh",
               here / "onecat_dmv13_core.cuh", here / "rotorquant_q4.cuh", here / "rotorquant_q4_tables.cuh",
               here / "ds41_meeting.cuh", here / "ds41_meeting.h"]
    return load_extension("tf_ds41_query_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


class QueryRows:
    """``wq_b``: a ``ds41_dense.Group`` of one [4096, 1280] Q5_K or Q8_0 projection; ``q_norm`` FP32 [1280], ``kv_norm``
    FP32 [512]: the RMS weights. Built before graph capture (it reads ``q_norm``'s largest magnitude)."""

    def __init__(self, wq_b, q_norm, kv_norm, eps):
        planes, = wq_b.members
        if (planes.n, planes.k) != SHAPE:
            raise ValueError(f"query rows need a {SHAPE} projection, got {(planes.n, planes.k)}")
        largest = float(q_norm.abs().max())
        # The power of two at or above the weight's largest magnitude: FP16(low * weight / 2^k) cannot overflow.
        self.low_scale = 2.0 ** math.ceil(math.log2(largest)) if largest > 0 else 1.0
        self.low_weight, self.kv_weight, self.eps = q_norm.float() / self.low_scale, kv_norm.float().contiguous(), eps
        self.planes, self.scratch = planes, wq_b.scratch
        self.scratch.reserve(extension().work_floats(MAX_ROWS // 8), 0)

    def __call__(self, low, kv, positions, table, valid, *, status, layer, window=None, ring=None):
        """``low`` FP16 [T, 1280], ``kv`` FP16 [T, 512] (unnormalized), ``positions`` INT64 [T], ``valid`` BOOL [T] (other
        rows' outputs are those of zeros) -> (query FP16 [T, 8, 512], packed window rows UINT8 [T, 272], in ``window``
        when given). ``status``, ``layer``: the codec's error latch (``RotorCache.status``). ``ring``: (rings UINT8 [slots + 1,
        128, 272], INT32 slots [>= T]): the valid tokens' window rows are stored there too, by slot and position; the
        tokens' (slot, position mod 128) are distinct and the last slot is the scratch one, not written."""
        native, tokens = extension(), low.shape[0]
        query = torch.empty((tokens, 8, 512), dtype=torch.float16, device=low.device)
        if window is None:
            window = torch.empty((tokens, native.ROW_BYTES), dtype=torch.uint8, device=low.device)
        p, s = self.planes, self.scratch
        native.run(low, kv, p.codes, p.high, p.scale, p.fmt, self.low_weight, self.low_scale, self.kv_weight, self.eps,
                   positions, valid, table, query, window, *(ring or (None, None)), s.ws, s.meeting, status, layer)
        return query, window
