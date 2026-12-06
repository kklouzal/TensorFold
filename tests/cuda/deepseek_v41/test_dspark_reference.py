"""DSpark head kernels against the independent pure-torch oracle (``dspark_reference``).

Runs one production-layout rank (TP8 rank 0, ETP4 x EP2, FP16 banks: the serving load) of the served 1017 FT
drafter on one GPU. With ``LocalComm`` every cross-rank sum is this rank's partial, and the oracle reads the same
rank-local heads and experts, so both compute the identical function: the rank-0 partial of each stage. That
exercises the serving code paths rather than a world-1 variant. At TP8 every stage's attention is the requestwise
arithmetic (``dspark_stage0.attention_partials``; its elementwise chains run as glue kernels that test_dspark_glue.py
holds bit-identical to the torch expressions, its projections as the FP16-bank k16 GEMM, whose exact FP16 products
differ from the oracle's FP64-accumulated, once-rounded projections only in their FP32 summation); the kernels under
test are the mHC mixes/collapse/expand (Triton, including stage 0's fused Sinkhorn loop on the pinned toolchain), the
router, the RMS norms, and the MXFP4 expert op (stage 0's partial planes and ``finish_partials``, stages 1-2's
``experts``). The fused attention kernel (``_attend_fused``) runs only at world 1 and is not covered.

The oracle is a mathematical reference, not a bit-parity claim (reduction order differs), so the gate is
quantitative. The three-stage function is discontinuous: FP8 window/attention-output codes and FP16 cuts turn
reduction-order differences into code crossings that compound over the stages, and a top-3 route on a near tie then
flips, which moves that row by O(1) in the rank-0 partial (an expert enters or leaves this rank's half). The oracle
against itself with only the dot-product summation order or FP64 accumulation changed, every cut point kept (CPU,
40 cases x 5 rows per pair, 2026-12-02): rows without a route flip differ end to end by up to 0.10 rel L2 (cosine
>= 0.995), rows with a flip by up to 1.34 (cosine down to 0.36). The first V100 run of the old end-to-end gate
(0.02-0.05, one row 0.949 / cosine 0.617) lies inside that spread. An end-to-end bound cannot separate a defect from
rounding, so the gate is per stage on identical inputs (teacher forcing): each head stage starts from the oracle's
state for that stage, which removes the compounding. Per stage it checks the MoE routing keys (gate projection and
sqrtsoftplus, the router's input), that the router picks the top-3 of its own keys, and, for rows whose routed set
matches the oracle's, the collapsed stage output (``collapse_hc``), the four-stream update and the next pre-mix. A
route flip can then only come from a key difference within the key bound, i.e. from a near tie; such rows are
reported, not bounded. ``forward`` must equal the head's own stages chained from the oracle's initial state, and the
end-to-end rows are reported for drift visibility and must be finite.
A kernel that is numerically wrong but still yields identical committed text (lower draft acceptance only) is
invisible to the exact-output speculation tests; this test catches it.

The oracle's projections accumulate in FP64 (rounded once to FP16), not in one FP32 order. Measured on the V100 on
these four cases (2026-12-05, ds41_draft_bank_bench.py reference spread): the oracle with FP32 cuBLAS accumulation
and the FP64 one differ by up to 1.11e-2 in a stage update (p=40, stage 2, row 0: an FP16/FP8 cut flip), above
STAGE_REL, so an FP32 oracle sharing one GEMM order with the head under test cannot tell a reordered GEMM from a
defect. Against the FP64 oracle the former FP32-SGEMM attention reached 1.11e-2 on that row and the FP16-bank k16
GEMM (dspark_stage0._bank) at most 4.1e-3 (update rel L2, all 60 stage rows).

Needs the drafter bundle (``TENSORFOLD_DS41_DSPARK_ROOT``, default the served path) and one CUDA device with about
4 GiB free (1.18 GiB of rank-0 weights plus the oracle's FP32 copies). Run with ``-s`` to see the measurements.
"""

from __future__ import annotations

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

# Per-stage bounds on identical inputs. Same-input differences measured on CPU (Triton interpreter kernels, the
# MXFP4 contract model, 2026-12-02; 13 cases including the four below, 195 stage rows, no route flip): stage output
# <= 5.1e-3, four-stream update <= 6.6e-3 (bimodal: <= 1e-4 unless a rounding cut inside the stage flips), next
# pre-mix <= 4.4e-4, routing keys <= 3.6e-3. The archived TP8 GPU trace of this head found HC same-input differences
# < 1.8e-6 and MoE same-input differences <= 3.9e-4 with exact routes. Injected defects on the same CPU harness
# (p=4096, seed 1) move a stage by: routed experts x1.02 1.6e-2, post-mix x1.01 1.3e-2 (its worst row 1.06e-2: the
# smallest margin above STAGE_REL), router 2nd/3rd probabilities swapped 3.3e-2, router scale 1.5 -> 1.4 5.3e-2,
# SwiGLU clamp 10 -> 8 5.6e-2, shared expert dropped 0.53, collapse pre-mix streams rotated 0.47, RoPE sign 1.1
# (keys 1.7), post-mix matrix transposed: keys 1.8e-2 (a 19-iteration stage-0 Sinkhorn moves 6.8e-5, below
# rounding); each of these except the Sinkhorn fails the test at these bounds. Pending: confirm the same-input
# spread on the V100; a row above a bound there is a finding to explain, not a reason to widen it.
STAGE_REL = 1e-2
PRE_REL = 2e-3
KEY_ABS = 1e-2


@pytest.fixture(scope="module")
def head():
    from tensorfold.families.deepseek_v4.cuda.dspark_head import DSparkHead, LocalComm

    device = torch.device("cuda", 0)
    weights = dw.load(ROOT / "ft", layout=dw.Layout(0, 8, 4), device=device, config_dir=ROOT / "official")
    return DSparkHead(weights, slots=4, comm=LocalComm(), device=device)


def _case(head, anchor_pos: int, seed: int):
    """One request: random window rows and embeddings at a realistic scale written to its slot."""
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
    table = (torch.randn(dw.BLOCK, dw.HIDDEN, generator=g, device=head.device) * 0.02).half()
    return slot, table, windows, valid


def _rel(a, b):
    return ((a.float() - b.float()).norm(dim=-1) / b.float().norm(dim=-1).clamp_min(1e-12))


def _routes(monkeypatch):
    """Record the head's (ids, routing keys) per MoE: the router's FP32 logits through the oracle's key formula."""
    from tensorfold.families.deepseek_v4.cuda.kernels import router

    calls = []
    original = router.route_topk

    def route_topk(logits, bias, top_k=6, scale=1.5):
        probs, ids = original(logits, bias, top_k, scale)
        calls.append((ids.clone(), torch.sqrt(torch.nn.functional.softplus(logits)) + bias))
        return probs, ids

    monkeypatch.setattr(router, "route_topk", route_topk)
    return calls


def _same_routes(a, b):
    return torch.equal(a.sort(-1).values, b.sort(-1).values)


@pytest.mark.parametrize(("anchor_pos", "seed"), [(4096, 1), (130, 2), (40, 3), (20000, 4)])
def test_dspark_head_matches_reference(head, anchor_pos, seed, monkeypatch):
    routes = _routes(monkeypatch)
    slot, table, windows, valid = _case(head, anchor_pos, seed)
    device = head.device
    positions = anchor_pos + torch.arange(dw.BLOCK, device=device)
    slots, starts = torch.tensor([slot], device=device), torch.tensor([anchor_pos], device=device)

    from tensorfold.families.deepseek_v4.cuda.kernels.mhc import collapse_hc

    with torch.inference_mode():
        # Teacher-forced stages: the head's stage on the oracle's input state.
        hidden, pre = ref.initial(table)
        flipped = []
        for s, window in zip(head.w.stages, windows, strict=True):
            routes.clear()
            out, next_pre, keys = ref.stage(head.w, s, hidden, pre, positions, window, valid)
            got, got_pre = head._stage(s, hidden.contiguous(), positions, pre, slots, starts)
            (ids, got_keys), = routes
            key_error = (got_keys - keys).abs().amax(-1)
            same = torch.tensor([_same_routes(ids[r], keys[r].topk(dw.TOP_K).indices) for r in range(dw.BLOCK)],
                                device=device)
            stage_rel = _rel(collapse_hc(got, got_pre), ref.collapse(out, next_pre))
            pre_rel = _rel(got_pre, next_pre)
            update_rel = (got - out).flatten(1).norm(dim=-1) / (out - hidden).flatten(1).norm(dim=-1)
            print(f"\nDSpark stage {s.index} p={anchor_pos}: same-input rel_l2 per row "
                  f"{[f'{v:.2e}' for v in stage_rel.tolist()]}, update {[f'{v:.2e}' for v in update_rel.tolist()]}, "
                  f"pre-mix {[f'{v:.2e}' for v in pre_rel.tolist()]}, "
                  f"key max abs {[f'{v:.1e}' for v in key_error.tolist()]}, routed set differs {(~same).tolist()}")
            assert torch.isfinite(got).all() and torch.isfinite(got_pre).all()
            assert key_error.max() <= KEY_ABS, f"stage {s.index} routing keys drifted: {key_error.tolist()}"
            for r in range(dw.BLOCK):
                assert _same_routes(ids[r], got_keys[r].topk(dw.TOP_K).indices), \
                    f"stage {s.index} row {r}: the router did not pick the top-{dw.TOP_K} of its keys"
            # A route flip within the key bound is a near tie (the oracle's 3rd/4th key margin <= 2 * KEY_ABS).
            assert (stage_rel[same] <= STAGE_REL).all(), f"stage {s.index} drifted: rel L2 {stage_rel.tolist()}"
            assert (update_rel[same] <= STAGE_REL).all(), f"stage {s.index} update drifted: {update_rel.tolist()}"
            assert (pre_rel[same] <= PRE_REL).all(), f"stage {s.index} pre-mix drifted: rel L2 {pre_rel.tolist()}"
            flipped.append((~same).tolist())
            hidden, pre = out, next_pre

        # The forward is the oracle's initial state through the head's own stages and final collapse.
        hidden, pre = ref.initial(table)
        for s in head.w.stages:
            hidden, pre = head._stage(s, hidden.contiguous(), positions, pre, slots, starts)
        anchors = torch.tensor([1234], dtype=torch.int64, device=device)
        kernel = head.forward(anchors, starts, slots, lambda ids: table.repeat(ids.shape[0] // dw.BLOCK, 1))
        assert torch.equal(kernel, collapse_hc(hidden, pre))
        # End to end (drift visibility): reported, finite.
        kernel = kernel.float()
        oracle = ref.forward_one(head.w, table, anchor_pos, windows, valid).float()
    assert kernel.shape == oracle.shape == (dw.BLOCK, dw.HIDDEN)
    assert torch.isfinite(kernel).all() and torch.isfinite(oracle).all()
    rel = _rel(kernel, oracle).tolist()
    cos = torch.nn.functional.cosine_similarity(kernel, oracle, dim=-1).tolist()
    print(f"\nDSpark vs oracle p={anchor_pos} (end to end, reported): rel_l2 per row {[f'{v:.2e}' for v in rel]}, "
          f"cosine {[f'{v:.6f}' for v in cos]}; same-input route flips per stage {flipped}")
