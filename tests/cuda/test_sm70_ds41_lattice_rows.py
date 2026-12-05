"""DeepSeek-V4.1 prefill experts straight from the GGUF bytes (ds41_lattice/gguf_rows.cuh) against the transcoded
oracle.

The oracle is the per-tile transcode into the canonical lattice bank plus the canonical grouped GEMMs
(``experts(..., transcoded=True)``, the path the GGUF-byte GEMMs replace up to ``DIRECT_ROUTES``). Per output the K
order is the same for every tiling, so the routed-expert outputs and the FP32 SP combine must be bitwise equal, below
and above the policy's route limits. The banks are synthetic
rows of the real formats (IQ2_XXS / IQ2_XS / IQ1_M gate|up rows and compact ETP4 down fragments: random indices,
signs and sub-scales, bounded FP16 block scales), so the test needs no checkpoint. Also: every ETP4 input cut,
dropped (probability 0) routes stay inert, outputs are deterministic, and ``check_banks`` flags an FP16 overflow as
the transcode does.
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
    gate = gguf_rows(gate_kind, (experts, 576, 20), generator).cuda()
    up = gguf_rows(gate_kind, (experts, 576, 20), generator).cuda()
    down = compact_down(down_kind, experts, generator).cuda()
    workspace = lat.Workspace(torch.device("cuda"), tile=32)
    lat.check_banks(gate_up=[(gate, up, gate_kind)], fragments=[(down, down_kind, left)])
    # Both gate|up tilings, all three down tilings (<= 3456, <= 6528 and more routes) and the policy's transcode side.
    assert 2048 * 6 <= lat.DIRECT_ROUTES[("dn", down_kind)] < 2200 * 6
    for m in (128, 300, 1024, 1200, 2048, 2200):
        x = torch.randn(m, 5120, generator=generator).half().cuda()
        ids, p = routes(m, experts, generator)
        ids[0, 0], p[0, 0] = experts - 1, 0.5
        kwargs = dict(fragment_down=True)
        expected = lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left, workspace, transcoded=True,
                               **kwargs)
        got = lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left, workspace, **kwargs)
        assert torch.isfinite(got).all()
        assert torch.equal(bits(got), bits(expected)), (gate_kind, m)
        again = lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left, workspace, **kwargs)
        assert torch.equal(bits(got), bits(again))
        moved = torch.where(p == 0, (ids + 5) % experts, ids).to(torch.int32)
        assert torch.equal(bits(got), bits(lat.experts(x, moved, p, gate, up, down, gate_kind, down_kind, left,
                                                       workspace, **kwargs)))
        if m >= 1024:
            sp = (m + 7) // 8 * 8
            expected = lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left, workspace,
                                   transcoded=True, fp32_sp_rows=sp, **kwargs)
            got = lat.experts(x, ids, p, gate, up, down, gate_kind, down_kind, left, workspace, fp32_sp_rows=sp,
                              **kwargs)
            assert torch.equal(bits(got), bits(expected)), (gate_kind, m, "sp")
    workspace.check()


def test_etp2_keeps_the_transcoded_path(lat):
    """ETP2 (1152 columns per rank, whole down blocks with a 128-column input offset) transcodes both projections
    (no measured GGUF-byte REGION): bitwise equal to the oracle, and the GGUF-row tables are never built."""
    generator = torch.Generator().manual_seed(7200)
    kind, experts, inter, left = 16, 24, 1152, 128
    gate = gguf_rows(kind, (experts, inter, 20), generator).cuda()
    up = gguf_rows(kind, (experts, inter, 20), generator).cuda()
    down = gguf_rows(kind, (experts, 5120, 5), generator).cuda()
    workspace = lat.Workspace(torch.device("cuda"), tile=experts, intermediate=inter)
    for m in (128, 769):
        x = torch.randn(m, 5120, generator=generator).half().cuda()
        ids, p = routes(m, experts, generator)
        expected = lat.experts(x, ids, p, gate, up, down, kind, kind, left, workspace, transcoded=True)
        got = lat.experts(x, ids, p, gate, up, down, kind, kind, left, workspace)
        assert torch.equal(bits(got), bits(expected)), m
    assert not workspace.direct
    workspace.check()


@pytest.mark.parametrize("kind", [16, 17, 29])
def test_check_banks_flags_fp16_overflow(lat, kind):
    generator = torch.Generator().manual_seed(7300 + kind)
    gate = gguf_rows(kind, (2, 32, 20), generator).cuda()
    up = gguf_rows(kind, (2, 32, 20), generator).cuda()
    down = compact_down(kind, 2, generator).cuda()
    lat.check_banks(gate_up=[(gate, up, kind)], fragments=[(down, kind, 64)])
    block = up.view(2, 32, 20, BLOCK[kind])
    if kind == 29:
        set_iq1_scale(block[1, 7, 3, 48:56], torch.tensor(0x7BFF, device="cuda"))
    else:
        block[1, 7, 3, 0], block[1, 7, 3, 1] = 0xFF, 0x7B
    with pytest.raises(RuntimeError, match="overflowed"):
        lat.check_banks(gate_up=[(gate, up, kind)])
    # The cut's last block (64 + 576 > 512): row 9 of expert 1.
    if kind == 29:
        set_iq1_scale(down[1, 9, 16:24], torch.tensor(0x7BFF, device="cuda"))
    else:
        down[1, 9, 148], down[1, 9, 149] = 0xFF, 0x7B
    with pytest.raises(RuntimeError, match="overflowed"):
        lat.check_banks(fragments=[(down, kind, 64)])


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
    with pytest.raises(ValueError, match="cut"):
        workspace.fragments(compact_down(16, 2, generator).cuda(), 16, 32)
