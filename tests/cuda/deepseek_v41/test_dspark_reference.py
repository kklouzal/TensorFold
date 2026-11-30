"""DSpark head kernels against the independent pure-torch oracle (``dspark_reference``).

Runs one production-layout rank (TP8 rank 0, ETP4 x EP2, widened requestwise banks: the serving load) of the
served 1017 FT drafter on one GPU. With ``LocalComm`` every cross-rank sum is this rank's partial, and the oracle
reads the same rank-local heads and experts, so both compute the identical function: the rank-0 partial of each
stage. That exercises the serving code paths rather than a world-1 variant. At TP8 every stage's attention is the
requestwise torch path (``dspark_stage0.attention_partials``), which shares the oracle's arithmetic; the kernels
under test are the mHC mixes/collapse/expand (Triton, including stage 0's fused Sinkhorn loop on the pinned
toolchain), the router, the RMS norms, and the MXFP4 expert op (stage 0's partial planes and ``finish_partials``,
stages 1-2's ``experts``). The fused attention kernel (``_attend_fused``) runs only at world 1 and is not covered.

The oracle is a mathematical reference, not a bit-parity claim (reduction order differs), so the gate is
quantitative: per-row relative L2 error and cosine similarity of the collapsed draft hidden, printed for every
case so drift is visible before it fails. A kernel that is numerically wrong but still yields identical committed
text (lower draft acceptance only) is invisible to the exact-output speculation tests; this test catches it.

Needs the drafter bundle (``TENSORFOLD_DS41_DSPARK_ROOT``, default the served path) and one CUDA device with about
4 GiB free (1.18 GiB of rank-0 weights plus the oracle's FP32 copies). Run with ``-s`` to see the measurements.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda import dspark_reference as ref
from tensorfold.families.deepseek_v4.cuda import dspark_weights as dw

ROOT = Path(os.environ.get("TENSORFOLD_DS41_DSPARK_ROOT", "/home/kklouzal/models/ds41-dspark-1017"))

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(not (ROOT / "ft").is_dir(), reason=f"DSpark drafter bundle not found at {ROOT}"),
]

# Bounds on the final collapsed hidden (FP32 [block size, 5120] per request). Both sides use the same FP16/FP8
# cut points, so the only divergence is FP32 reduction order and the rare FP8/FP16 rounding flip it triggers,
# which propagates through 3 stages; a wrong kernel (bad scale, mask, rotation, routing) moves rows by O(1).
# Provisional: confirm against the first recorded run before relying on them (a routing flip on a near-tied
# expert score is legitimate rounding but moves a row by more than reduction order alone).
MAX_REL_L2 = 2e-2
MIN_COSINE = 0.9995


@pytest.fixture(scope="module")
def head():
    from tensorfold.families.deepseek_v4.cuda.dspark_head import DSparkHead, LocalComm

    device = torch.device("cuda", 0)
    weights = dw.load(ROOT / "ft", layout=dw.Layout(0, 8, 4), device=device, config_dir=ROOT / "official",
                      keep_requestwise_fp32=True)
    config = json.loads((ROOT / "official/config.json").read_bytes())
    block_size = (config.get("text_config") or config)["dspark_block_size"]
    head = DSparkHead(weights, slots=4, comm=LocalComm(), device=device)
    assert head.block_size == block_size
    return head


def _case(head, anchor_pos: int, seed: int):
    """One request: random window rows and embeddings at a realistic scale; returns (kernel, oracle) hidden."""
    g = torch.Generator(device=head.device).manual_seed(seed)
    slot = seed % head.ring.shape[0]
    head.reset_slot(slot)
    at = torch.arange(anchor_pos - 128, anchor_pos, device=head.device)
    valid = at >= 0
    windows = []
    for i in range(dw.STAGES):
        rows = (torch.randn(128, 512, generator=g, device=head.device) * 0.5).half()
        rows = torch.where(valid[:, None], rows, torch.zeros_like(rows))
        head.ring[slot, i, at[valid] % dw.RING] = rows[valid]
        windows.append(rows)
    table = (torch.randn(head.block_size, dw.HIDDEN, generator=g, device=head.device) * 0.02).half()

    def embed(ids):
        return table.repeat(ids.shape[0] // head.block_size, 1)

    anchors = torch.tensor([1234], dtype=torch.int64, device=head.device)
    with torch.inference_mode():
        kernel = head.forward(anchors, torch.tensor([anchor_pos], device=head.device),
                              torch.tensor([slot], device=head.device), embed)
        oracle = ref.forward_one(head.w, table, anchor_pos, windows, valid)
    return kernel.float(), oracle.float()


@pytest.mark.parametrize(("anchor_pos", "seed"), [(4096, 1), (130, 2), (40, 3), (20000, 4)])
def test_dspark_head_matches_reference(head, anchor_pos, seed):
    kernel, oracle = _case(head, anchor_pos, seed)
    assert kernel.shape == oracle.shape == (head.block_size, dw.HIDDEN)
    assert torch.isfinite(kernel).all() and torch.isfinite(oracle).all()
    rel = ((kernel - oracle).norm(dim=-1) / oracle.norm(dim=-1).clamp_min(1e-12)).tolist()
    cos = torch.nn.functional.cosine_similarity(kernel, oracle, dim=-1).tolist()
    print(f"\nDSpark vs oracle p={anchor_pos}: rel_l2 per row {[f'{v:.2e}' for v in rel]}, "
          f"cosine {[f'{v:.6f}' for v in cos]}")
    assert max(rel) <= MAX_REL_L2, f"DSpark head drifted from the oracle: rel L2 {rel}"
    assert min(cos) >= MIN_COSINE, f"DSpark head drifted from the oracle: cosine {cos}"
