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


def blocks(kind, shape, generator):
    """Random IQ2_XXS (16), IQ2_XS (17) or IQ1_M (29) blocks of scale 2**-10, uint8 [*shape[:-1], bytes]."""
    raw = torch.randint(256, (*shape, {16: 66, 17: 74, 29: 56}[kind]), dtype=torch.uint8, generator=generator)
    if kind == 29:      # the FP16 scale 0x1400 is spread over the high nibbles of the last four words
        for word, nibble in enumerate((0, 0, 4, 1)):
            raw[..., 49 + 2 * word] = raw[..., 49 + 2 * word] & 15 | nibble << 4
    else:
        raw[..., 0], raw[..., 1] = 0, 0x14
    return raw.flatten(-2)


def layer_and_target(gate_type=16, down_type=16, shared=SHARED, seed=5):
    """A layer's experts with synthetic weights, and a ``Target`` with what its ``moe`` uses."""
    from tensorfold.cuda.sm70 import ds41_decode_moe as em
    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.cuda.sm70 import ds41_experts, ds41_gate, ds41_hc, ds41_moe, onecat_ds41
    from tensorfold.families.deepseek_v4.cuda.kernels.band import add_halves
    from tensorfold.families.deepseek_v4.cuda.target import Target

    dense.prepare()
    onecat_ds41.prepare()
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    scratch = dense.Scratch("cuda")

    def planes(n, k, raw):
        p = dense.Planes(dense.Q5K, n, k, "cuda")
        p.pack(torch.from_numpy(raw).cuda(), 13, 0)
        return p

    sh_gu = dense.Group([planes(shared, HIDDEN, _q5k_rows(rng, shared, HIDDEN)) for _ in range(2)], scratch)
    sh_down = dense.Group([planes(HIDDEN, shared, _q5k_rows(rng, HIDDEN, -(-shared // 256) * 256))], scratch)
    ext = em.extension()
    down = torch.empty((LOCAL, HIDDEN, ext.compact_down_row_bytes(down_type)), dtype=torch.uint8)
    for e in range(0, LOCAL, 16):
        source = blocks(down_type, (16, HIDDEN, 9), generator).contiguous()
        ext.pack_down_fragments(source.view(-1), down[e:e + 16].view(-1), down_type, 0)
    placement = torch.full((EXPERTS,), -1, dtype=torch.int32)
    placement[torch.randperm(EXPERTS, generator=generator)[:LOCAL]] = torch.arange(LOCAL, dtype=torch.int32)
    gate = (torch.randn(EXPERTS, HIDDEN, generator=generator) * 0.02).bfloat16().cuda()
    layer = SimpleNamespace(
        index=0, gate=gate, gate_shift=ds41_gate.fp16_shift(gate),
        gate_bias=(torch.randn(EXPERTS, generator=generator) * 0.01).cuda(), expert_to_local=placement.cuda(),
        exp_gate=blocks(gate_type, (LOCAL, INTER, 20), generator).cuda(),
        exp_up=blocks(gate_type, (LOCAL, INTER, 20), generator).cuda(), exp_down=down.cuda(), gate_up_type=gate_type,
        down_type=down_type, down_left=0, sh_gu=sh_gu, sh_down=sh_down, expert_groups_changed=False)
    decode_moe, meeting = em.Workspace("cuda"), ds41_hc.gate("cuda")
    owner = Target.__new__(Target)
    owner.__dict__.update(
        g=SimpleNamespace(top_k=6, routed_scale=1.5), local=range(LOCAL), decode_moe=decode_moe, meeting=meeting, native_hc=False,
        route_experts=ds41_experts.Workspace(decode_moe), mixture=ds41_moe.Workspace(decode_moe, meeting),
        w=SimpleNamespace(compact_expert_down=True),
        c=SimpleNamespace(sums_terms=lambda rows, dims: rows <= 64, sum_terms_pair=sum_terms_pair, sum_half_pair=add_halves),
        shared_stream=torch.cuda.Stream(), lattice=None, fp32_sp=False)
    return layer, owner


@pytest.fixture(scope="module")
def layer_and_owner():
    layer, owner = layer_and_target()
    owner._mixes = lambda *_: False         # ds41_moe takes a layer whose weights it knows (test_ds41_moe.py)
    return layer, owner


def sum_terms_pair(terms, weights, shared):
    """One rank's ``Collectives.sum_terms_pair``."""
    rows = torch.where(weights[..., None] != 0, terms.view(len(shared), 6, HIDDEN).float(), 0.0)
    return (rows.sum(1) + shared.float()).half()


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
