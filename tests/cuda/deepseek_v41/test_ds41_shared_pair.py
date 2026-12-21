"""Shared-expert pair window (Layer.sh_pair_gu / sh_pair_down, Target._pair_shared): planes of two ranks' slices
(rows by tiles, down columns by windows), dense_rows column ranges, and kernels.band.pair_range. Synthetic GGUF
rows (test_ds41_dense helpers)."""

import numpy as np
import pytest
import torch

from test_ds41_dense import _q5k_rows, _q8_rows, dmv13_weights

cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                          reason="SM70 CUDA required")
pytestmark = cuda

SLICE = 288          # one TP8 rank's shared-expert columns
SLICES = 8


def _planes(raw, gtype, n, k, first=0):
    from tensorfold.cuda.sm70 import ds41_dense as dense
    planes = dense.Planes(dense.FORMAT[gtype], n, k, "cuda")
    planes.pack(torch.from_numpy(raw).cuda(), gtype, first)
    return planes


@pytest.mark.parametrize("gtype", [13, 8])
def test_pair_gate_up_rows_are_each_slices_bits_and_ranges_mask_rows(gtype):
    """Window rows [0, 288) / [288, 576) are the lower / upper rank's own Group rows bit for bit (same split and
    warps); a range [lo, hi) computes exactly those rows and leaves the others +0."""
    from tensorfold.cuda.sm70 import ds41_dense as dense
    rng = np.random.default_rng(31 + gtype)
    k = 1280
    make = _q5k_rows if gtype == 13 else _q8_rows
    gate, up = make(rng, SLICES * SLICE, k), make(rng, SLICES * SLICE, k)
    scratch = dense.Scratch("cuda", restore_bytes=0)
    lo, hi = 2, 6
    own = {r: dense.Group([_planes(m[r * SLICE:(r + 1) * SLICE], gtype, SLICE, k) for m in (gate, up)], scratch)
           for r in (lo, hi)}
    pair_members = []
    for m in (gate, up):
        planes = dense.Planes(dense.FORMAT[gtype], 2 * SLICE, k, "cuda")
        for j, r in enumerate((lo, hi)):
            for at in range(0, SLICE, 96):    # chunked like Loader.pair_column_planes
                planes.pack(torch.from_numpy(m[r * SLICE + at:r * SLICE + at + 96]).cuda(), gtype, 0,
                            tile0=(j * SLICE + at) // 32)
        pair_members.append(planes)
    pair = dense.Group(pair_members, scratch, split=own[lo].split)
    assert pair.warps == own[lo].warps and pair.tp == own[lo].tp
    torch.manual_seed(3)
    for rows in (1, 6, 9, 20, 32, 48, 64):
        x = torch.randn(rows, k, dtype=torch.float16, device="cuda")
        full = pair(x)
        for j, r in enumerate((lo, hi)):
            for got, ref in zip(full, own[r](x)):
                assert torch.equal(got[:, j * SLICE:(j + 1) * SLICE], ref)
        for a, b in ((0, 288), (288, 576), (0, 416), (160, 576), (0, 0), (576, 576), (0, 576), (32, 64)):
            columns = torch.tensor([a, b], dtype=torch.int32, device="cuda")
            for got, ref in zip(pair(x, range_=columns), full):
                assert torch.equal(got[:, a:b], ref[:, a:b])
                rest = torch.cat([got[:, :a], got[:, b:]], dim=1)
                assert bool((rest.view(torch.int16) == 0).all())


@pytest.mark.parametrize("gtype", [13, 8])
def test_pair_down_windows_and_k_ranges(gtype):
    """Down planes of two column windows (pack_window, steps not aligned to Q5_K super-blocks): the window product
    within the dmv13 accumulation bound of the two slices' FP16 weights; a K range over input zeroed outside it is
    bit-identical to the unranged call; packed-by-window planes refuse restore and whole packs."""
    from tensorfold.cuda.sm70 import ds41_dense as dense
    rng = np.random.default_rng(77 + gtype)
    n, total = 320, SLICES * SLICE
    raw = (_q5k_rows if gtype == 13 else _q8_rows)(rng, n, total)
    weights = torch.from_numpy(dmv13_weights(raw, gtype, total)).cuda()
    lo, hi = 1, 5
    planes = dense.Planes(dense.FORMAT[gtype], n, 2 * SLICE, "cuda")
    source = torch.from_numpy(raw).cuda()
    for at in range(0, n, 128):               # row chunks like Loader.pair_row_planes (last one partial)
        for j, r in enumerate((lo, hi)):
            planes.pack_window(source[at:at + 128], gtype, r * SLICE // 32, SLICE // 32, j * SLICE // 32,
                               tile0=at // 32)
    with pytest.raises(ValueError):
        planes.restore(torch.empty(n, 2 * SLICE, dtype=torch.float16, device="cuda"))
    with pytest.raises(ValueError):
        planes.pack(source, gtype, 0)
    group = dense.Group([planes], dense.Scratch("cuda", restore_bytes=0))
    window = torch.cat([weights[:, lo * SLICE:(lo + 1) * SLICE], weights[:, hi * SLICE:(hi + 1) * SLICE]], dim=1)
    torch.manual_seed(5)
    for rows in (1, 6, 16, 33, 48):
        x = torch.randn(rows, 2 * SLICE, dtype=torch.float16, device="cuda")
        got = group(x)[0].double()
        ref = x.double() @ window.double().t()
        bound = ref.abs() * 2 ** -10 + 2 * SLICE * 2 ** -22 * (x.double().abs() @ window.double().abs().t())
        err = (got - ref).abs() - bound
        assert bool((err <= 1e-6).all()), (rows, float(err.max()), int((err > 1e-6).sum()))
        for a, b in ((0, 288), (288, 576), (0, 64), (64, 576), (0, 0), (576, 576), (128, 448), (0, 576)):
            masked = x.clone()
            masked[:, :a] = 0
            masked[:, b:] = 0
            columns = torch.tensor([a, b], dtype=torch.int32, device="cuda")
            ranged, whole = group(masked, range_=columns, krange=True)[0], group(masked)[0]
            assert torch.equal(ranged, whole), (rows, a, b, int((ranged != whole).sum()))


def _pair_reference(chosen, experts, mine, width, per_expert, lower):
    present = np.zeros(experts, bool)
    present[chosen.reshape(-1)] = True
    own, other = int((present & mine).sum()), int((present & ~mine).sum())
    low, up = (own, other) if lower else (other, own)
    split = min(max(width // 2 + per_expert // 2 * (up - low), 0), width)
    return (0, split) if lower else (split, width)


@pytest.mark.parametrize("rows", [1, 6, 20, 48, 64])
def test_pair_range_splits_by_distinct_experts(rows):
    """Both ranks of a pair compute complementary ranges from the same routes (contiguous groups and an
    expert_to_local placement), clamped to the window."""
    from tensorfold.families.deepseek_v4.cuda.kernels.band import pair_range
    experts, top_k, width = 256, 6, 576
    rng = np.random.default_rng(rows)
    for trial in range(8):
        skew = trial % 4
        weights = np.ones(experts)
        weights[:experts // 2] += skew * 2.0      # unbalanced trials load the lower group more
        chosen = np.stack([rng.choice(experts, top_k, replace=False, p=weights / weights.sum())
                           for _ in range(rows)]).astype(np.int32)
        routes = torch.from_numpy(chosen).cuda()
        permutation = rng.permutation(experts)
        for placed in (False, True):
            ranges = []
            for lower in (True, False):
                if placed:
                    owned = permutation[:experts // 2] if lower else permutation[experts // 2:]
                    mine = np.isin(np.arange(experts), owned)
                    table = torch.from_numpy(np.where(mine, np.cumsum(mine) - 1, -1).astype(np.int32)).cuda()
                    got = pair_range(routes, width, lower, 0, 0, table, experts)
                else:
                    first = 0 if lower else experts // 2
                    mine = (np.arange(experts) >= first) & (np.arange(experts) < first + experts // 2)
                    got = pair_range(routes, width, lower, first, experts // 2, None, experts)
                expect = _pair_reference(chosen, experts, mine, width, 128, lower)
                assert tuple(got.tolist()) == expect
                ranges.append(expect)
            assert ranges[0][1] == ranges[1][0]
