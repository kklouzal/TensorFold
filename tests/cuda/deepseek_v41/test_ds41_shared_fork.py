"""Target.moe's forked shared expert (decode rows from SHARED_FORK_MIN below the lattice threshold) on one V100.

Contract: the forked branch returns the inline path's bits (same kernels and sum), eagerly and from a captured CUDA graph
replayed with new inputs and routes: up to 64 rows with the routes' own rows in the sum, above with their total. Synthetic weights at the lane's ETP4 x EP2 rank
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
    from providerone.cuda.sm70 import ds41_decode_moe as em
    from providerone.cuda.sm70 import ds41_dense as dense
    from providerone.cuda.sm70 import ds41_experts, onecat_ds41
    from providerone.cuda.sm70.ds41_expert_planes import store
    from providerone.families.deepseek_v4.cuda.kernels.band import add_halves
    from providerone.families.deepseek_v4.cuda.target import Target

    dense.prepare()
    onecat_ds41.prepare()
    rng = np.random.default_rng(5)
    generator = torch.Generator().manual_seed(5)
    scratch = dense.Scratch("cuda")

    def planes(n, k, raw):
        p = dense.Planes(dense.Q5K, n, k, "cuda")
        p.pack(torch.from_numpy(raw).cuda(), 13, 0)
        return p

    sh_gu = dense.Group([planes(SHARED, HIDDEN, _q5k_rows(rng, SHARED, HIDDEN)) for _ in range(2)], scratch,
                        joined=True)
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
        exp_gate=store(iq2_xxs((LOCAL, INTER, 20), generator).cuda(), 16),
        exp_up=store(iq2_xxs((LOCAL, INTER, 20), generator).cuda(), 16), exp_down=store(down.cuda(), 16, down=True),
        gate_up_type=16, down_type=16, down_left=0, sh_gu=sh_gu, sh_down=sh_down, expert_groups_changed=False)
    layer.exp_banks = layer.exp_gate, layer.exp_up, layer.exp_down
    layer.exp_place = ds41_experts.placed({expert: slot for expert, slot in enumerate(placement.tolist()) if slot >= 0}).cuda()
    decode_moe = em.Workspace("cuda")
    owner = Target.__new__(Target)
    owner.__dict__.update(
        g=SimpleNamespace(top_k=6, routed_scale=1.5, experts=EXPERTS), local=range(LOCAL), decode_moe=decode_moe, native_hc=False,
        route_experts=ds41_experts.Workspace(decode_moe), w=SimpleNamespace(compact_expert_down=True, group=0),
        c=SimpleNamespace(sums_terms=lambda rows, dims: rows <= 64, sum_terms_pair=sum_terms_pair, sum_half_pair=add_halves,
                          sum_parts_pair=add_halves),
        shared_stream=torch.cuda.Stream(), lattice=None, fp32_sp=False)
    return layer, owner


def sum_terms_pair(terms, weights, shared):
    """One rank's ``Collectives.sum_terms_pair``."""
    rows = torch.where(weights[..., None] != 0, terms.view(len(shared), 6, HIDDEN).float(), 0.0)
    return (rows.sum(1) + shared.float()).half()


def moe(owner, layer, x, *, inline):
    from providerone.families.deepseek_v4.cuda import target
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
