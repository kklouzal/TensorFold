"""Target.moe's forked shared expert (decode rows from SHARED_FORK_MIN below the lattice threshold) on one V100.

Contract: the forked branch returns the inline path's bits (same kernels, add_halves(routed, shared)), eagerly and
from a captured CUDA graph replayed with new inputs and routes. Synthetic weights at the lane's ETP4 x EP2 rank
shapes: random Q5_K shared rows (288 gate/up rows, a 288-column down slice), IQ2_XXS routed banks with compact
down fragments, a BF16 router with a 384 -> 192 local placement. The cross-rank sum is the identity (one GPU).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_ds41_dense import _q5k_rows

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 CUDA required")

HIDDEN, EXPERTS, LOCAL, INTER, SHARED = 5120, 384, 192, 576, 288


def iq2_xxs(shape, generator):
    raw = torch.randint(256, (*shape, 66), dtype=torch.uint8, generator=generator)
    raw[..., 0] = 0
    raw[..., 1] = 0x14          # FP16 block scale 2**-10
    return raw.flatten(-2)


@pytest.fixture(scope="module")
def layer_and_owner():
    from tensorfold.cuda.sm70 import ds41_decode_moe as em
    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.cuda.sm70 import onecat_ds41
    from tensorfold.families.deepseek_v4.cuda.kernels.band import add_halves
    from tensorfold.families.deepseek_v4.cuda.target import Target

    dense.prepare()
    onecat_ds41.prepare()
    rng = np.random.default_rng(5)
    generator = torch.Generator().manual_seed(5)
    scratch = dense.Scratch("cuda")

    def planes(n, k, raw):
        p = dense.Planes(dense.Q5K, n, k, "cuda")
        p.pack(torch.from_numpy(raw).cuda(), 13, 0)
        return p

    sh_gu = dense.Group([planes(SHARED, HIDDEN, _q5k_rows(rng, SHARED, HIDDEN)) for _ in range(2)], scratch)
    sh_down = dense.Group([planes(HIDDEN, SHARED, _q5k_rows(rng, HIDDEN, 512))], scratch)
    ext = em.extension()
    down = torch.empty((LOCAL, HIDDEN, ext.compact_down_row_bytes(16)), dtype=torch.uint8)
    for e in range(0, LOCAL, 16):
        source = iq2_xxs((16, HIDDEN, 9), generator).contiguous()
        ext.pack_down_fragments(source.view(-1), down[e:e + 16].view(-1), 16, 0)
    placement = torch.full((EXPERTS,), -1, dtype=torch.int32)
    placement[torch.randperm(EXPERTS, generator=generator)[:LOCAL]] = torch.arange(LOCAL, dtype=torch.int32)
    layer = SimpleNamespace(
        index=0, gate=(torch.randn(EXPERTS, HIDDEN, generator=generator) * 0.02).bfloat16().cuda(), gate_shift=None,
        gate_bias=(torch.randn(EXPERTS, generator=generator) * 0.01).cuda(), expert_to_local=placement.cuda(),
        exp_gate=iq2_xxs((LOCAL, INTER, 20), generator).cuda(), exp_up=iq2_xxs((LOCAL, INTER, 20), generator).cuda(),
        exp_down=down.cuda(), gate_up_type=16, down_type=16, down_left=0, sh_gu=sh_gu, sh_down=sh_down,
        expert_groups_changed=False)
    owner = SimpleNamespace(
        g=SimpleNamespace(top_k=6, routed_scale=1.5), local=range(LOCAL), decode_moe=em.Workspace("cuda"),
        w=SimpleNamespace(compact_expert_down=True), c=SimpleNamespace(sum_half_pair=lambda a, b: add_halves(a, b)),
        _linear=Target._linear, shared_stream=torch.cuda.Stream(), lattice=None, fp32_sp=False)
    return layer, owner


def moe(owner, layer, x, *, inline):
    from tensorfold.families.deepseek_v4.cuda import target
    with pytest.MonkeyPatch.context() as patch:
        if inline:
            patch.setattr(target, "SHARED_FORK_MIN", 1 << 30)
        return target.Target.moe(owner, layer, x)


@pytest.mark.parametrize("rows", (3, 4, 6, 16, 33, 64, 96, 127))
def test_forked_shared_expert_matches_inline_bits(layer_and_owner, rows):
    layer, owner = layer_and_owner
    generator = torch.Generator().manual_seed(rows)
    x = (torch.randn(rows, HIDDEN, generator=generator) * 0.5).half().cuda()
    expected = moe(owner, layer, x, inline=True)
    actual = moe(owner, layer, x, inline=False)
    torch.cuda.synchronize()
    assert torch.isfinite(expected).all() and expected.abs().max() > 0
    assert torch.equal(actual, expected)

    # Captured fork/join (parallel graph branches), replayed with new rows (new routes).
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        moe(owner, layer, x, inline=False)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = moe(owner, layer, x, inline=False)
    for _ in range(3):
        x.copy_((torch.randn(rows, HIDDEN, generator=generator) * 0.5).half())
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, moe(owner, layer, x, inline=True))


@pytest.mark.parametrize("rank", (1, 5))
@pytest.mark.parametrize("rows", (1, 6, 33, 64))
def test_shared_pair_window_fork_matches_inline_bits(layer_and_owner, rank, rows):
    """With a shared-expert pair window (Layer.sh_pair_gu / sh_pair_down) Target.moe forks after routing; the forked
    and inline branches give the same bits, eagerly and replayed from a graph with new routes, for both ranks of a
    pair; the pair's two shares sum to the window's shared expert within FP16 rounding."""
    from types import SimpleNamespace as NS

    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.cuda.sm70 import onecat_ds41 as native
    from tensorfold.families.deepseek_v4.cuda import target
    layer, owner = layer_and_owner
    rng = np.random.default_rng(11)
    scratch = layer.sh_gu.scratch

    def planes(n, k, raw):
        p = dense.Planes(dense.Q5K, n, k, "cuda")
        p.pack(torch.from_numpy(raw).cuda(), 13, 0)
        return p

    down_raw = torch.from_numpy(_q5k_rows(rng, HIDDEN, 2 * 512)).cuda()
    pair_down = dense.Planes(dense.Q5K, HIDDEN, 2 * SHARED, "cuda")
    for j, first in enumerate((0, 16)):   # two 288-column windows (steps 0..8 and 16..24)
        pair_down.pack_window(down_raw, 13, first, SHARED // 32, j * SHARED // 32)
    pair = NS(**vars(layer))
    pair.sh_pair_gu = dense.Group([planes(2 * SHARED, HIDDEN, _q5k_rows(rng, 2 * SHARED, HIDDEN)) for _ in range(2)],
                                  scratch, split=layer.sh_gu.split)
    pair.sh_pair_down = dense.Group([pair_down], scratch)
    pair_owner = NS(**vars(owner))
    pair_owner.w = NS(compact_expert_down=True, rank=rank)
    pair_owner.g = NS(top_k=6, routed_scale=1.5, experts=EXPERTS)
    pair_owner._pair_shared = lambda ly, x, chosen, e2l: target.Target._pair_shared(pair_owner, ly, x, chosen, e2l)
    generator = torch.Generator().manual_seed(rows + rank)
    x = (torch.randn(rows, HIDDEN, generator=generator) * 0.5).half().cuda()
    expected = moe(pair_owner, pair, x, inline=True)
    torch.cuda.synchronize()
    assert torch.isfinite(expected).all()
    assert torch.equal(moe(pair_owner, pair, x, inline=False), expected)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        moe(pair_owner, pair, x, inline=False)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = moe(pair_owner, pair, x, inline=False)
    for _ in range(2):
        x.copy_((torch.randn(rows, HIDDEN, generator=generator) * 0.5).half())
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, moe(pair_owner, pair, x, inline=True))
    # the lower rank's share plus the upper rank's is the whole window's shared expert (FP16-rounded partials)
    chosen = torch.randint(EXPERTS, (rows, 6), dtype=torch.int32, device="cuda")
    # rank 5's EP group holds the experts rank 1's does not (the placement is a partition)
    other = torch.full_like(layer.expert_to_local, -1)
    unplaced = layer.expert_to_local < 0
    other[unplaced] = torch.arange(int(unplaced.sum()), dtype=other.dtype, device=other.device)
    shares = []
    for r, placement in ((1, layer.expert_to_local), (5, other)):
        pair_owner.w = NS(compact_expert_down=True, rank=r)
        shares.append(target.Target._pair_shared(pair_owner, pair, x, chosen, placement).float())
    whole = pair.sh_pair_down(native.shared_swiglu(*pair.sh_pair_gu(x)))[0].float()
    magnitude = shares[0].abs() + shares[1].abs() + whole.abs()
    assert bool(((shares[0] + shares[1] - whole).abs() <= magnitude * 2 ** -9 + 2 ** -14).all())
