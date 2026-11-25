"""DeepSeek-V4.1 expert-major decode MoE (ds41_decode_moe, the friend's patch 240 EM3) on real checkpoint bytes.

Contract checked: every output row equals the 6-row path's (onecat_ds41.v41_experts in pieces of 6) bit for
bit, for every gate/up and down variant, every TP slice (left 0/64/128/192), M 1..130 (pieces of 64), with
non-local routes passed as id 0 / probability 0 (Target.moe's form) and hot-expert routing; rows are batch
invariant; a captured CUDA graph replays new routing exactly. The FP32 oracle error (test_sm70_onecat_ds41's
reference) is reported, equal to the 6-row path's by construction.
"""

import pytest
import torch

from test_sm70_onecat_ds41 import LOCAL, Carriers, bits_equal, fp32_reference, pytestmark  # noqa: F401


@pytest.fixture(scope="module")
def ops():
    from tensorfold.cuda.sm70 import ds41_decode_moe, onecat_ds41

    onecat_ds41.prepare()
    return ds41_decode_moe, ds41_decode_moe.Workspace("cuda"), onecat_ds41


def pieces(dec, x, ids, p, banks, kind, left):
    out = torch.empty_like(x)
    for at in range(0, x.shape[0], 6):
        end = min(at + 6, x.shape[0])
        out[at:end] = dec.v41_experts(x[at:end].contiguous(), ids[at:end].contiguous(), p[at:end].contiguous(),
                                      *banks, kind, kind, left)
    return out


def routing(m, generator, *, hot=False, local_share=0.5):
    if hot:  # a few experts take most routes (concurrent / speculative rows)
        ids = torch.randint(0, 3, (m, 6), generator=generator)
        ids[:, 3:] = torch.randint(0, LOCAL, (m, 3), generator=generator)
    else:
        ids = torch.rand(m, LOCAL, generator=generator).argsort(-1)[:, :6]
    p = torch.softmax(torch.randn(m, 6, generator=generator), -1).float()
    mine = torch.rand(m, 6, generator=generator) < local_share
    return torch.where(mine, ids, 0).to(torch.int32).cuda(), torch.where(mine, p, 0).cuda()


def variant_table(em):
    table = em.extension().variants()
    return [v for v, row in enumerate(r for r in table if r[0] == 0)], \
        [v for v, row in enumerate(r for r in table if r[0] == 1)]


@pytest.mark.parametrize("kind", [16, 17, 29])
def test_schedule_bit_exact_against_pieces(ops, kind):
    em, ws, dec = ops
    carriers = Carriers(kind)
    generator = torch.Generator().manual_seed(700 + kind)
    for r in range(4):
        banks, weights, left = carriers.rank(r)
        for m in (*range(1, 34), 40, 48, 64, 65, 100, 130):
            x = torch.randn(m, 5120, generator=generator).half().cuda()
            ids, p = routing(m, generator, hot=m % 3 == 0)
            expected = pieces(dec, x, ids, p, banks, kind, left)
            out = ws.experts(x, ids, p, *banks, kind, kind, left)
            assert bits_equal(out, expected), (kind, r, m)
            if m in (1, 6, 32) and r in (0, 3):
                ref = fp32_reference(x, ids, p, weights)
                diff = out.float() - ref
                print(f"type {kind} rank {r} M{m}: rel_l2 vs FP32 {(diff.norm() / ref.norm()).item():.4g} "
                      f"max_abs {diff.abs().max().item():.4g} (bit-equal to the 6-row path)")
            # Batch invariance: row 0 alone equals row 0 of the batch.
            assert bits_equal(ws.experts(x[:1], ids[:1], p[:1], *banks, kind, kind, left), out[:1])


@pytest.mark.parametrize("kind", [16, 17, 29])
def test_every_variant_bit_exact(ops, kind):
    em, ws, dec = ops
    carriers = Carriers(kind)
    gate_up, down = variant_table(em)
    generator = torch.Generator().manual_seed(800 + kind)
    banks, _, left = carriers.rank(1)
    for m in (1, 7, 32, 64):
        x = torch.randn(m, 5120, generator=generator).half().cuda()
        ids, p = routing(m, generator, hot=m == 32)
        expected = pieces(dec, x, ids, p, banks, kind, left)
        for g in gate_up:
            schedule = {f"g{kind}": [(1, g)], f"d{kind}": [(1, 4)]}
            assert bits_equal(ws.experts(x, ids, p, *banks, kind, kind, left, schedule=schedule), expected), (m, g)
        for d in down:
            schedule = {f"g{kind}": [(1, 4)], f"d{kind}": [(1, d)]}
            assert bits_equal(ws.experts(x, ids, p, *banks, kind, kind, left, schedule=schedule), expected), (m, d)


def test_dropped_routes_and_all_dropped(ops):
    em, ws, dec = ops
    banks, _, left = Carriers(29).rank(2)
    generator = torch.Generator().manual_seed(29)
    x = torch.randn(9, 5120, generator=generator).half().cuda()
    ids, p = routing(9, generator)
    base = ws.experts(x, ids, p, *banks, 29, 29, left)
    moved = torch.where(p == 0, (ids + 3) % LOCAL, ids).to(torch.int32)
    assert bits_equal(base, ws.experts(x, moved, p, *banks, 29, 29, left))
    none = ws.experts(x, ids, torch.zeros_like(p), *banks, 29, 29, left)
    assert not none.view(torch.int16).any()  # +0 everywhere, like the 6-row path's
    assert bits_equal(none, pieces(dec, x, ids, torch.zeros_like(p), banks, 29, left))


def test_graph_replay_with_new_routing(ops):
    em, ws, dec = ops
    banks, _, left = Carriers(16).rank(0)
    generator = torch.Generator().manual_seed(16)
    m = 24
    x = torch.randn(m, 5120, generator=generator).half().cuda()
    ids, p = routing(m, generator)
    out = torch.empty_like(x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ws.experts(x, ids, p, *banks, 16, 16, left, out=out)  # warm (persistent grids query occupancy once)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ws.experts(x, ids, p, *banks, 16, 16, left, out=out)
    for hot in (False, True, False):
        new_ids, new_p = routing(m, generator, hot=hot)
        x.copy_(torch.randn(m, 5120, generator=generator).half())
        ids.copy_(new_ids)
        p.copy_(new_p)
        graph.replay()
        torch.cuda.synchronize()
        assert bits_equal(out, pieces(dec, x, ids, p, banks, 16, left))


def pack_down_fragments(down, kind, left, padded):
    """Independent test packer, outside the measured operator."""
    blocks = down.reshape(*down.shape[:-1], 3, down.shape[-1] // 3)
    low, high = [], []
    for ordinal in range(left // 32, left // 32 + 18):
        block, sub = divmod(ordinal, 8)
        row = blocks[:, :, block]
        if kind == 29:
            low.append(row[:, :, 4 * sub:4 * sub + 4])
            high.append(row[:, :, 32 + 2 * sub:34 + 2 * sub])
        else:
            low.append(row[:, :, 2 + 8 * sub:10 + 8 * sub])
            if kind == 17:
                high.append(row[:, :, 66 + sub:67 + sub])
    if kind == 29:
        scales = blocks[..., 48:56].flatten(-2)
        fields = [scales, *low, *high]
    else:
        scales = blocks[..., :2].flatten(-2)
        fields = [*low, scales, *high]
    if padded:
        count = -sum(field.shape[-1] for field in fields) % 16
        fields.append(torch.full((*down.shape[:2], count), 0xA5, dtype=down.dtype, device=down.device))
    return torch.cat(fields, dim=-1)


def fragments(em, ws, out, x, ids, probabilities, banks, kind, left, padded):
    m = x.shape[0]
    em.extension().experts_fragments(
        ws.buffer, out, x, ids, probabilities, *banks, kind, kind, left,
        em.pick("g", kind, m), em.pick("d", kind, m), padded,
    )


def test_iq2_xxs_exact_final_bank_reads(ops):
    em, ws, dec = ops
    generator = torch.Generator().manual_seed(1301)

    def bank(rows, blocks):
        raw = torch.randint(256, (1, rows, blocks, 66), dtype=torch.uint8, generator=generator)
        raw[..., 0] = 0
        raw[..., 1] = 0x14  # The original FP16 block scale is 2**-10.
        return raw.flatten(-2).cuda()

    gate, up, down = bank(576, 20), bank(576, 20), bank(5120, 3)
    left = 192
    for original in (gate, up, down):
        assert original.storage_offset() == 0
        assert original.untyped_storage().nbytes() == original.numel()
        # The final group of the final row ends exactly at the storage boundary.
        assert (original.data_ptr() + original.numel() - 8) % 4 == 0
    x = torch.randn(1, 5120, generator=generator).half().cuda()
    ids = torch.zeros(1, 6, device="cuda", dtype=torch.int32)
    p = torch.zeros(1, 6, device="cuda", dtype=torch.float32)
    p[0, 0] = 1
    expected = pieces(dec, x, ids, p, (gate, up, down), 16, left)
    assert torch.isfinite(expected).all()
    assert bits_equal(ws.experts(x, ids, p, gate, up, down, 16, 16, left), expected)
    for padded in (False, True):
        fragment = pack_down_fragments(down, 16, left, padded)
        result = torch.full_like(x, float("nan"))
        fragments(em, ws, result, x, ids, p, (gate, up, fragment), 16, left, padded)
        assert bits_equal(result, expected)


@pytest.mark.parametrize("kind,rows", [(16, (1, 2, 32)), (17, (1, 6, 8, 16, 24)), (29, (1, 32))])
def test_down_fragments_bit_exact(ops, kind, rows):
    em, ws, dec = ops
    carriers = Carriers(kind)
    generator = torch.Generator().manual_seed(900 + kind)
    for rank in range(4):
        banks, _, left = carriers.rank(rank)
        gate, up, down = banks
        alternatives = [(padded, pack_down_fragments(down, kind, left, padded)) for padded in (False, True)]
        for m in rows:
            x = torch.randn(m, 5120, generator=generator).half().cuda()
            ids, p = routing(m, generator, hot=m > 1)
            # Always exercise the last row of the final bank.
            ids[0, 0], p[0, 0] = LOCAL - 1, 0.25
            expected = pieces(dec, x, ids, p, banks, kind, left)
            assert bits_equal(ws.experts(x, ids, p, *banks, kind, kind, left), expected)
            for padded, fragment in alternatives:
                result = torch.full_like(x, float("nan"))
                fragments(em, ws, result, x, ids, p, (gate, up, fragment), kind, left, padded)
                assert bits_equal(result, expected), (kind, left, m, padded)


@pytest.mark.parametrize("kind", [16, 17, 29])
def test_down_fragments_captured_replay(ops, kind):
    em, ws, dec = ops
    banks, _, left = Carriers(kind).rank(3)
    gate, up, down = banks
    generator = torch.Generator().manual_seed(1000 + kind)
    m = 8
    x = torch.randn(m, 5120, generator=generator).half().cuda()
    ids, p = routing(m, generator)
    for padded in (False, True):
        fragment_banks = gate, up, pack_down_fragments(down, kind, left, padded)
        result = torch.empty_like(x)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fragments(em, ws, result, x, ids, p, fragment_banks, kind, left, padded)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fragments(em, ws, result, x, ids, p, fragment_banks, kind, left, padded)
        for hot, all_dropped in ((True, False), (False, True)):
            new_ids, new_p = routing(m, generator, hot=hot)
            x.copy_(torch.randn(m, 5120, generator=generator).half())
            ids.copy_(new_ids)
            p.copy_(new_p)
            if all_dropped:
                p.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert bits_equal(result, pieces(dec, x, ids, p, banks, kind, left))


def test_down_fragments_reject_bad_component_inputs(ops):
    em, ws, _ = ops
    (gate, up, down), _, left = Carriers(29).rank(0)
    fragment = pack_down_fragments(down, 29, left, False)
    x = torch.zeros(1, 5120, device="cuda", dtype=torch.float16)
    ids, p = routing(1, torch.Generator().manual_seed(1300))
    result = torch.empty_like(x)
    with pytest.raises(RuntimeError, match="row width or alignment"):
        fragments(em, ws, result, x, ids, p, (gate, up, fragment[..., :-2].contiguous()), 29, left, False)
    with pytest.raises(RuntimeError, match="row width or alignment"):
        fragments(em, ws, result, x, ids, p, (gate, up, fragment), 29, left, True)
    unaligned = torch.empty(fragment.numel() + 1, dtype=torch.uint8, device="cuda")[1:].view_as(fragment)
    with pytest.raises(RuntimeError, match="row width or alignment"):
        fragments(em, ws, result, x, ids, p, (gate, up, unaligned), 29, left, False)
    with pytest.raises(RuntimeError, match="left offset"):
        fragments(em, ws, result, x, ids, p, (gate, up, fragment), 29, 32, False)
    with pytest.raises(RuntimeError, match="scheduled ordinary variant"):
        em.extension().experts_fragments(
            ws.buffer, result, x, ids, p, gate, up, fragment, 29, 29, left, em.pick("g", 29, 1), 0, False,
        )
