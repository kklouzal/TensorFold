"""DeepSeek-V4.1 DSpark routed experts on SM70 (``ds41_draft_experts.cu``): MXFP4 weights through tensor cores.

``Bank`` holds one stage's 64 local experts (ETP4 slices: gate / up [576, 5120], down [5120, 576]) as planes in the
kernels' order: E2M1 codes unchanged, each E8M0 scale 2^(s - 127) rewritten as the FP16 exponent field of 2^8 times it (the
kernels divide the products by 2^8), so every weight is exact. Scales outside FP16's normal range are refused; the
published drafters use 2^-16 .. 1.

``Bank.__call__`` enqueues one kernel on the current stream (graph-capturable once ``prepare`` built the extension), whose blocks
meet (``ds41_meeting.cuh``): no other launch with a meeting may run beside it. FP16 x [M, 5120], INT32 local ids in [0, 64) and FP32 weights [M, 3] (0: another
rank's route, whatever its id; an id outside the range traps even so) -> FP16 [M, 5120], the weighted FP32 sum of this
rank's FP16 expert rows. A token's row does not depend on the other tokens. The caller retains operands until
current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

EXPERTS, TOP, HIDDEN, INNER, MAX_TOKENS = 64, 3, 5120, 576, 80
SHIFT = 8           # weights are multiplied by 2^SHIFT inside the kernels
CUDA_FLAGS = ("-O3",)


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 draft experts require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_draft_experts.cpp", here / "ds41_draft_experts.cu"]
    headers = [here / name for name in ("ds41_draft_experts_launch.h", "ds41_meeting.cuh", "ds41_meeting.h")]
    return load_extension("tf_ds41_draft_experts_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


def planes(codes, scales):
    """uint8 codes [E, N, K / 2] (low nibble: even input) and scales [E, N, K / 32] -> the kernels' flat planes:
    [tile][32-input step][lane][16] codes and [tile][4 steps][lane][4] scale fields (steps past K: 1)."""
    experts, rows, _ = codes.shape
    steps = scales.shape[2]
    if codes.dtype != torch.uint8 or scales.dtype != torch.uint8 or codes.shape[2] != 16 * steps or rows % 32:
        raise ValueError("MXFP4 banks are uint8 codes [E, N, K / 2] with one scale per 32 inputs, N a multiple of 32")
    live = codes.view(experts, rows, steps, 16).bitwise_and(0x77).amax(-1) != 0
    field = torch.where(live, scales.int() - 127 + 15 + SHIFT, 1)
    if bool(((field < 1) | (field > 28)).any()):
        raise ValueError("an MXFP4 scale lies outside the tensor-core kernels' FP16 range")
    lane = torch.arange(32, device=codes.device)
    lane = ((lane >> 2) & 3) * 8 + (lane & 3) + (lane >> 4) * 4       # the weight row of a warp's lane
    tiled = codes.view(experts, rows // 32, 32, steps, 16)[:, :, lane].permute(0, 1, 3, 2, 4)
    groups = -(-steps // 4)
    padded = torch.ones(experts, rows, groups * 4, dtype=torch.uint8, device=codes.device)
    padded[:, :, :steps] = field.to(torch.uint8)
    padded = padded.view(experts, rows // 32, 32, groups, 4)[:, :, lane].permute(0, 1, 3, 2, 4)
    return tiled.reshape(-1), padded.reshape(-1)


class Bank:
    """One stage's local experts from their checkpoint bytes (gate, up: [64, 576, 2560] + [64, 576, 160]; down:
    [64, 5120, 288] + [64, 5120, 18])."""

    def __init__(self, gate, gate_scale, up, up_scale, down, down_scale):
        if gate.shape != (EXPERTS, INNER, HIDDEN // 2) or up.shape != gate.shape or down.shape != (
                EXPERTS, HIDDEN, INNER // 2):
            raise ValueError("draft expert banks are 64 experts' ETP4 slices")
        self.gate_up, self.gate_up_scale = planes(torch.cat((gate, up), 1), torch.cat((gate_scale, up_scale), 1))
        self.down, self.down_scale = planes(down, down_scale)
        self.meeting = torch.zeros(1, dtype=torch.int64, device=gate.device)

    @property
    def nbytes(self):
        return sum(t.numel() for t in (self.gate_up, self.gate_up_scale, self.down, self.down_scale))

    def __call__(self, x, ids, probs):
        native, tokens, device = extension(), x.shape[0], x.device
        parts = torch.empty(native.units(tokens * TOP), native.PART_FLOATS, dtype=torch.float32, device=device)
        inner = torch.empty(tokens * TOP, INNER, dtype=torch.float16, device=device)
        rows = torch.empty(tokens * TOP, HIDDEN, dtype=torch.float16, device=device)
        out = torch.empty(tokens, HIDDEN, dtype=torch.float16, device=device)
        native.experts(x, ids, probs, self.gate_up, self.gate_up_scale, self.down, self.down_scale, parts, inner, rows, out,
                       self.meeting)
        return out
