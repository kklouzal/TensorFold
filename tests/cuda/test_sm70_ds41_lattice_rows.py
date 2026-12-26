"""DeepSeek-V4.1 prefill experts straight from the GGUF fields (ds41_lattice/gguf_rows.cuh) against the transcoded
oracle.

The oracle is the per-tile transcode into the canonical lattice bank plus the canonical grouped GEMMs
(``experts(..., transcoded=True)``, the path these GEMMs replace up to ``DIRECT_ROUTES``). Per output the K
order is the same for every tiling, so the routed-expert outputs and the FP32 SP combine must be bitwise equal, below
and above the policy's route limits. The banks are synthetic
rows of the real formats (IQ2_XXS / IQ2_XS / IQ1_M gate|up rows and ETP4 down fragments in the planes' order of
ds41_expert_planes, and whole-block down rows: random indices, signs and sub-scales, bounded FP16 block scales), so the test
needs no checkpoint. test_sm70_ds41_lattice_moe holds the transcode of planes to that of the GGUF rows. Also: every
ETP4 / ETP2 / ETP1 input cut, dropped (probability 0) routes stay inert, outputs are deterministic, and
``check_banks`` flags an FP16 overflow inside the cut as the transcode does.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70")

BLOCK = {16: 66, 17: 74, 29: 56}
COMPACT = {16: 150, 17: 168, 29: 132}


def scale_bits(shape, generator, low=-12, high=-8):
    """FP16 bit patterns of random block scales in [2^low, 2^high) (no product can overflow FP16)."""
    exponent = torch.randint(low, high, shape, generator=generator).float()
    value = torch.exp2(exponent) * (1 + torch.rand(shape, generator=generator))
    return value.half().view(torch.int16).int() & 0xFFFF


def set_iq1_scale(scales, bits):
    """Write FP16 ``bits`` into the four top nibbles of IQ1_M's scale words (uint8 [..., 8])."""
    for i in range(4):
        scales[..., 2 * i + 1] = (scales[..., 2 * i + 1].int() & 0x0F | ((bits >> (4 * i)) & 15) << 4).to(torch.uint8)


def planes(bank, kind, down=False):
    from tensorfold.cuda.sm70.ds41_expert_planes import planes

    return planes(bank.cuda(), kind, down)


def gguf_rows(kind, shape, generator):
    """Random uint8 rows [..., blocks * block bytes] of ``kind`` with bounded block scales."""
    *lead, blocks = shape
    raw = torch.randint(256, (*lead, blocks, BLOCK[kind]), generator=generator, dtype=torch.uint8)
    bits = scale_bits((*lead, blocks), generator)
    if kind == 29:
        set_iq1_scale(raw[..., 48:56], bits)
    else:
        raw[..., 0], raw[..., 1] = (bits & 255).to(torch.uint8), (bits >> 8).to(torch.uint8)
    return raw.flatten(-2)


def compact_down(kind, experts, generator):
    """Random compact ETP4 down fragments [E, 5120, compact bytes] with bounded block scales."""
    raw = torch.randint(256, (experts, 5120, COMPACT[kind]), generator=generator, dtype=torch.uint8)
    bits = scale_bits((experts, 5120, 3), generator)
    if kind == 29:
        for b in range(3):
            set_iq1_scale(raw[..., 8 * b:8 * b + 8], bits[..., b])
    else:
        for b in range(3):
            raw[..., 144 + 2 * b], raw[..., 145 + 2 * b] = ((bits[..., b] & 255).to(torch.uint8),
                                                            (bits[..., b] >> 8).to(torch.uint8))
    return raw


def routes(m, experts, generator, local_share=0.5):
    ids = torch.rand(m, experts, generator=generator).argsort(-1)[:, :6].to(torch.int32)
    p = torch.softmax(torch.randn(m, 6, generator=generator), -1).float()
    mine = torch.rand(m, 6, generator=generator) < local_share
    return torch.where(mine, ids, 0).cuda(), torch.where(mine, p, 0).cuda()


@pytest.fixture(scope="module")
def lat():
    from tensorfold.cuda.sm70 import ds41_lattice_moe

    ds41_lattice_moe.prepare()
    return ds41_lattice_moe


def bits(t):
    return t.view(torch.int16) if t.dtype == torch.float16 else t.view(torch.int32)


@pytest.mark.parametrize("gate_kind,down_kind,left", [(16, 29, 0), (17, 16, 64), (29, 17, 128), (16, 16, 192),
                                                      (29, 29, 64), (17, 17, 192)])
def test_gguf_byte_experts_match_transcoded_oracle(lat, gate_kind, down_kind, left):
    generator = torch.Generator().manual_seed(7100 + 10 * gate_kind + down_kind + left)
    experts = 40   # partial canonical tiles and the GGUF-byte GEMMs over every expert at once
    gate = planes(gguf_rows(gate_kind, (experts, 576, 20), generator), gate_kind)
    up = planes(gguf_rows(gate_kind, (experts, 576, 20), generator), gate_kind)
    down = planes(compact_down(down_kind, experts, generator), down_kind, down=True)
    workspace = lat.Workspace(torch.device("cuda"), tile=32)
    lat.check_banks(gate_up=[(gate, up, gate_kind)], fragments=[(down, down_kind, left)])
    # Both gate|up tilings, all three down tilings (<= 3456, <= 6528 and more routes) and the policy's transcode side
    # of both projections.
    assert 3200 * 6 <= lat.DIRECT_ROUTES[("dn", down_kind)] < 3700 * 6
    for m in (128, 300, 1024, 1200, 2048, 2200, 3200, 3700):
        x = torch.randn(m, 5120, generator=generator).half().cuda()
        ids, p = routes(m, experts, generator)
        ids[0, 0], p[0, 0] = experts - 1, 0.5
        expected = lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left, workspace, transcoded=True)
        got = lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left, workspace)
        assert torch.isfinite(got).all()
        assert torch.equal(bits(got), bits(expected)), (gate_kind, m)
        again = lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left, workspace)
        assert torch.equal(bits(got), bits(again))
        moved = torch.where(p == 0, (ids + 5) % experts, ids).to(torch.int32)
        assert torch.equal(bits(got), bits(lat.experts(x, moved, p, gate, up, down, gate_kind, down_kind, left,
                                                       workspace)))
        if m >= 300:                         # below ``target.SP_MIN`` too
            sp = (m + 7) // 8 * 8
            expected = lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left, workspace,
                                   transcoded=True, fp32_sp_rows=sp)
            got = lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left, workspace, fp32_sp_rows=sp)
            assert torch.equal(bits(got), bits(expected)), (gate_kind, m, "sp")
    workspace.check()


@pytest.mark.parametrize("gate_kind,down_kind,inter,left", [
    (16, 29, 1152, 0), (17, 16, 1152, 128), (29, 17, 1152, 128), (29, 29, 2304, 0), (16, 17, 2304, 0)])
def test_whole_block_down_matches_transcoded_oracle(lat, monkeypatch, gate_kind, down_kind, inter, left):
    """ETP2 (both 1152-column cuts) and ETP1: gate|up rows and the whole GGUF down blocks
    covering [left, left + inter), forced direct and as the policy sets them, bitwise equal to the transcoded oracle
    (one canonical tile of every local expert, as the engine sizes it below ETP4)."""
    assert lat.DIRECT_ROUTES[("dr", down_kind)] < 4700 * 6 and lat.DIRECT_ROUTES[("gu", 17)] < 5200 * 6
    generator = torch.Generator().manual_seed(7200 + 10 * gate_kind + down_kind + left + inter)
    experts = 12
    blocks = -(-(left + inter) // 256)
    gate = planes(gguf_rows(gate_kind, (experts, inter, 20), generator), gate_kind)
    up = planes(gguf_rows(gate_kind, (experts, inter, 20), generator), gate_kind)
    down = gguf_rows(down_kind, (experts, 5120, blocks), generator).cuda()
    workspace = lat.Workspace(torch.device("cuda"), tile=experts, intermediate=inter)
    lat.check_banks(gate_up=[(gate, up, gate_kind)], down_rows=[(down, down_kind, left, inter)])
    for m in (128, 700, 2200, 3200, 4200, 4700, 5200):   # both sides of every gate|up and down-row limit
        x = torch.randn(m, 5120, generator=generator).half().cuda()
        ids, p = routes(m, experts, generator)
        ids[0, 0], p[0, 0] = experts - 1, 0.5
        expected = lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left, workspace, transcoded=True)
        got = lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left, workspace)
        assert torch.equal(bits(got), bits(expected)), (m, "policy")
        with monkeypatch.context() as forced:
            for key in lat.DIRECT_ROUTES:
                forced.setitem(lat.DIRECT_ROUTES, key, None)
            got = lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left, workspace)
            assert torch.isfinite(got).all()
            assert torch.equal(bits(got), bits(expected)), (m, "direct")
            assert torch.equal(bits(got), bits(lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left,
                                                           workspace)))
            moved = torch.where(p == 0, (ids + 5) % experts, ids).to(torch.int32)
            assert torch.equal(bits(got), bits(lat.experts(x, moved, p, gate, up, down, gate_kind, down_kind, left,
                                                           workspace)))
    workspace.check()


@pytest.mark.parametrize("kind", [16, 17, 29])
def test_check_banks_flags_fp16_overflow(lat, kind):
    generator = torch.Generator().manual_seed(7300 + kind)
    gate = gguf_rows(kind, (2, 32, 20), generator).cuda()
    up = gguf_rows(kind, (2, 32, 20), generator).cuda()
    down = compact_down(kind, 2, generator).cuda()
    lat.check_banks(gate_up=[(planes(gate, kind), planes(up, kind), kind)], fragments=[(planes(down, kind, True), kind, 64)])
    block = up.view(2, 32, 20, BLOCK[kind])
    if kind == 29:
        set_iq1_scale(block[1, 7, 3, 48:56], torch.tensor(0x7BFF, device="cuda"))
    else:
        block[1, 7, 3, 0], block[1, 7, 3, 1] = 0xFF, 0x7B
    with pytest.raises(RuntimeError, match="overflowed"):
        lat.check_banks(gate_up=[(planes(gate, kind), planes(up, kind), kind)])
    # The cut's last block (64 + 576 > 512): row 9 of expert 1.
    if kind == 29:
        set_iq1_scale(down[1, 9, 16:24], torch.tensor(0x7BFF, device="cuda"))
    else:
        down[1, 9, 148], down[1, 9, 149] = 0xFF, 0x7B
    with pytest.raises(RuntimeError, match="overflowed"):
        lat.check_banks(fragments=[(planes(down, kind, True), kind, 64)])
    # Whole-block down rows: only the groups of the input cut [128, 1280) count (as the transcode decodes them).
    rows = gguf_rows(kind, (2, 5120, 5), generator).cuda()
    lat.check_banks(down_rows=[(rows, kind, 128, 1152)])
    block = rows.view(2, 5120, 5, BLOCK[kind])
    if kind == 29:
        set_iq1_scale(block[0, 11, 0, 48:56], torch.tensor(0x7BFF, device="cuda"))
    else:
        block[0, 11, 0, 0], block[0, 11, 0, 1] = 0xFF, 0x7B
    with pytest.raises(RuntimeError, match="overflowed"):
        lat.check_banks(down_rows=[(rows, kind, 128, 1152)])


def test_direct_tables_reject_unaligned_banks(lat):
    generator = torch.Generator().manual_seed(7400)
    storage = gguf_rows(16, (2, 576, 20), generator).cuda()
    workspace = lat.Workspace(torch.device("cuda"), tile=2)
    shifted = torch.empty(storage.numel() + 2, dtype=torch.uint8, device="cuda")[2:].view(2, 576, 1320)
    with pytest.raises(ValueError, match="aligned"):
        workspace.rows(shifted, storage, 16)
    down = torch.empty(2 * 5120 * 150 + 2, dtype=torch.uint8, device="cuda")[2:].view(2, 5120, 150)
    with pytest.raises(ValueError, match="aligned"):
        workspace.fragments(down, 16, 0)
    for banks in (dict(gate_up=[(shifted, shifted, 16)]), dict(fragments=[(down, 16, 0)])):
        with pytest.raises(RuntimeError, match="aligned"):
            lat.check_banks(**banks)
    with pytest.raises(ValueError, match="cut"):
        workspace.fragments(compact_down(16, 2, generator).cuda(), 16, 32)
    etp2 = lat.Workspace(torch.device("cuda"), tile=2, intermediate=1152)
    rows = gguf_rows(16, (2, 5120, 5), generator).cuda()
    etp2.down_rows(rows, 16, 128)
    for bad in (rows[:, :, :4 * 66].contiguous(), rows):
        with pytest.raises(ValueError, match="cut"):
            etp2.down_rows(bad, 16, 160 if bad is rows else 128)
