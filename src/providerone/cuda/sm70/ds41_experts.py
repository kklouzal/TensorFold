"""DeepSeek-V4.1 routed experts of decode rows and short prompts, 64 rows a launch, on SM70 (``ds41_experts.cu``), ETP4: the
routes' rows that ``ds41_decode_moe.Workspace.experts`` sums, without its launch boundaries, reloaded activations and
per-block table copies. INT8 activations and dots as there; the gate / up sums and the activation scales stay FP32 (rounded to FP16
there), so the rows are not its bits. A route's row does not depend on the rows and routes beside it.

``Workspace`` owns the scratch and uses the codebook tables of the lane's ``ds41_decode_moe.Workspace``. A call of up to
``MAX_ROWS`` rows enqueues one kernel, allocates nothing and is graph-capturable; calls on one workspace are stream-ordered.
The kernel's CTAs wait for each other (``ds41_meeting.cuh``): no other such launch may be in flight on the device.

The model's experts are split between two EP groups of ranks. Some may be in both groups' banks (``place``): the launch
gives each of those to one group, for this batch, so that the busier group has the least work. Every rank that sees the same
routes finds the same split; which of a token's rows a group adds up depends on the tokens beside it.
"""

from functools import lru_cache
from pathlib import Path

import torch

HIDDEN, TOP, MAX_ROWS, EXPERTS, MAX_TWICE, SLOT_BITS = 5120, 6, 64, 384, 8, 10     # as in ds41_experts_launch.h
CUDA_FLAGS = ("-O3", "--fmad=false", "--expt-relaxed-constexpr")


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 decode experts require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_experts.cpp", here / "ds41_experts.cu"]
    headers = [here / "ds41_experts_launch.h", here / "ds41_expert_planes.cuh", here / "ds41_meeting.cuh", here / "ds41_meeting.h"]
    return load_extension("p1_ds41_experts_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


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
        self.kept = torch.empty(MAX_ROWS, TOP, dtype=torch.float32, device=device)

    def partials(self, x, ids, probabilities, place, group, gate, up, down, gate_type, down_type, left):
        """The routes' FP16 rows [M * 6, 5120] of FP16 ``x`` [M, 5120], INT32 ``ids`` of the model's experts and FP32
        ``probabilities`` [M, 6] (0: no route), and the probabilities of the routes that EP group ``group`` computes ([M, 6],
        0 for the others: their rows hold whatever was there). ``place``: ``placed``. Views valid until the next call; more
        than ``MAX_ROWS`` rows take a launch for every ``MAX_ROWS`` of them and come in new tensors."""
        tokens = x.shape[0]
        out, kept = self.rows[:tokens * TOP], self.kept[:tokens]
        if tokens > MAX_ROWS:
            out = torch.empty(tokens * TOP, HIDDEN, dtype=torch.float16, device=x.device)
            kept = torch.empty(tokens, TOP, dtype=torch.float32, device=x.device)
        for at in range(0, tokens, MAX_ROWS):
            end = min(at + MAX_ROWS, tokens)
            extension().experts(x[at:end], ids[at:end], probabilities[at:end], place, int(group), kept[at:end],
                                out[at * TOP:end * TOP], gate, up, down, int(gate_type), int(down_type), int(left),
                                self.tables[int(gate_type)], self.tables[int(down_type)], self.signs, self.scratch)
        return out, kept


def placed(slots, twice=()):
    """The launch's ``place`` (INT32 [384], host): ``slots`` maps the experts in this rank's banks to their slots; ``twice``:
    those that both groups hold, in both groups the same and in the same order."""
    if len(twice) > MAX_TWICE or len(set(twice)) != len(twice) or any(expert not in slots for expert in twice):
        raise ValueError(f"at most {MAX_TWICE} different experts of this rank's banks can be in both groups'")
    number = {expert: k + 1 for k, expert in enumerate(twice)}
    return torch.tensor([slots[expert] + 1 | number.get(expert, 0) << SLOT_BITS if expert in slots else 0
                         for expert in range(EXPERTS)], dtype=torch.int32)
