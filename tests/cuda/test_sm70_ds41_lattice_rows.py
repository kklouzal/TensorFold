"""The grouped GEMMs of DeepSeek-V4.1's prompt experts (ds41_lattice_moe) on synthetic rows of the real formats, IQ2_XXS /
IQ2_XS / IQ1_M: random indices, signs and sub-scales with bounded FP16 block scales, so every code of a grid can occur.

The oracle is test_sm70_onecat_ds41.reference (NumPy in ggml-quants.c order, with the grids of ggml-common.h), rounded to
FP16. One-hot activations read back every weight of down exactly, and those of gate and up through the SwiGLU. With random
activations every tile height gives the same bits, within the rounding bound of an FP32 accumulation from the product in FP64.
Also: ETP4, ETP2 and ETP1 input cuts, experts without routes, dropped (probability 0) routes, determinism, the sum onto the
shared expert's rows, and what ``check_banks`` and ``Tables`` refuse. And the launches that group the routes, against a stable
sort on the CPU, and list the tiles.
"""

import numpy as np
import pytest
import torch

from test_sm70_ds41_decode_moe import ordered
from test_sm70_onecat_ds41 import GGML_COMMON, reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0)
                                or not GGML_COMMON.is_file(),
                                reason="needs an SM70 GPU and P1_GGML_COMMON_H (llama.cpp's ggml/src/ggml-common.h)")

BLOCK = {16: 66, 17: 74, 29: 56}
CUTS = [(576, 0), (576, 64), (576, 128), (576, 192), (1152, 0), (1152, 128), (2304, 0)]    # (input columns, left)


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


def banks_of(kind, experts, inter, left, generator):
    """GGUF gate, up and down rows of a rank with ``inter`` input columns from ``left`` on."""
    blocks = -(-(left + inter) // 256)
    return [gguf_rows(kind, shape, generator) for shape in ((experts, inter, 20), (experts, inter, 20), (experts, 5120, blocks))]


def weights_of(rows, kind, left=0, columns=5120):
    """FP16 weights [E, rows, columns] of GGUF rows, by the oracle."""
    values = reference(rows.numpy().reshape(-1, rows.shape[-1]), kind)[:, left:left + columns]
    return torch.from_numpy(values.astype(np.float16)).view(rows.shape[0], rows.shape[1], columns).cuda()


def routes(m, experts, generator, local_share=0.5):
    ids = torch.rand(m, experts, generator=generator).argsort(-1)[:, :6].to(torch.int32)
    p = torch.softmax(torch.randn(m, 6, generator=generator), -1).float()
    mine = torch.rand(m, 6, generator=generator) < local_share
    return torch.where(mine, ids, 0).cuda(), torch.where(mine, p, 0).cuda()


@pytest.fixture(scope="module")
def lat():
    from providerone.cuda.sm70 import ds41_lattice_moe

    ds41_lattice_moe.prepare()
    return ds41_lattice_moe


def bits(t):
    return t.view(torch.int16) if t.dtype == torch.float16 else t.view(torch.int32)


def grouped(lat, ids, p, experts):
    """(offsets, rows, weights, inverse) of the grouping launch; what it does not write stays -1 or NaN."""
    offsets = torch.full((experts + 1,), -1, dtype=torch.int32, device="cuda")
    rows, inverse = (torch.full((ids.numel(),), -1, dtype=torch.int32, device="cuda") for _ in range(2))
    weights = torch.full((ids.numel(),), float("nan"), device="cuda")
    lat.extension().group(ids.cuda(), p.cuda(), offsets, rows, weights, inverse)
    return [t.cpu() for t in (offsets, rows, weights, inverse)]


# local: the share of the routes that have an expert here; spread: how unequal the experts' loads are (log-normal)
@pytest.mark.parametrize("experts,local,spread", [
    (192, 0.5, 1.0), (192, 0.0, 1.0), (192, 1.0, 1.0), (192, 0.01, 1.0), (192, 0.5, 5.0), (1, 0.5, 0.0), (2, 0.5, 0.0),
    (3, 1.0, 0.0), (48, 0.9, 0.5), (96, 0.5, 1.0), (193, 0.5, 1.0), (384, 0.5, 1.0)])
def test_the_grouping_launch_is_a_stable_sort_by_expert(lat, experts, local, spread):
    generator = torch.Generator().manual_seed(7400 + experts + int(100 * local))
    for tokens in (1, 21, 22, 65, 128, 129, 216, 341, 575, 1000, 2500, 8192, 16384):
        share = torch.exp(spread * torch.randn(experts, generator=generator))
        ids = torch.multinomial(share, tokens * 6, replacement=True, generator=generator).view(tokens, 6).int()
        p = torch.rand(tokens, 6, generator=generator) + 0.001
        p[torch.rand(tokens, 6, generator=generator) >= local] = 0.0        # these keep an id, which must not count
        p.view(-1)[::7] *= -1.0                                             # -0.0 is no expert either
        key = torch.where(p != 0, ids, experts).view(-1)
        order = torch.sort(key, stable=True).indices
        places = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel()))
        offsets, rows, weights, inverse = grouped(lat, ids, p, experts)
        valid = int((p != 0).sum())
        assert torch.equal(offsets.long(), (key[None] < torch.arange(experts + 1)[:, None]).sum(1)), tokens
        assert offsets[experts] == valid and torch.equal(inverse.long(), places), tokens
        assert torch.equal(rows[:valid].long(), order[:valid] // 6), tokens
        assert torch.equal(weights[:valid], p.view(-1)[order[:valid]]), tokens
        assert (rows[valid:] == -1).all() and weights[valid:].isnan().all(), tokens


def test_the_grouping_launch_refuses_other_forms(lat):
    ids, p = torch.zeros((4, 6), dtype=torch.int32), torch.ones((4, 6))
    for other in ((ids.long(), p), (ids, p.double()), (ids[:, :5].contiguous(), p[:, :5].contiguous()), (ids, p[:3]),
                  (ids[:0], p[:0]), (ids.new_zeros((6, 4)).T, p), (ids.new_zeros((16385, 6)), torch.ones((16385, 6)))):
        with pytest.raises(RuntimeError, match="grouping"):
            grouped(lat, *other, 2)


def listed(offsets, high):
    """The GEMMs' tiles of at most ``high`` rows, as the launch lists them: an expert's together, the longest first."""
    counts = [(int(end) - int(begin), e, int(begin)) for e, (begin, end) in enumerate(zip(offsets, offsets[1:]))]
    step = [next(i for i, h in enumerate((8, 16, 32, 1 << 30)) if n <= h) for n, _, _ in counts]
    tiles = [(at, e << 8 | min(high, begin + n - at)) for _, (n, e, begin) in sorted(zip([-v for v in step], counts), key=lambda t: t[0])
             for at in range(begin, begin + n, high)]
    return torch.tensor([(len(tiles), 0), *tiles], dtype=torch.int32)


@pytest.mark.parametrize("experts", [1, 2, 33, 192, 384, 512])
def test_the_tiles_hold_every_place_once_with_the_short_ones_last(lat, experts):
    generator = torch.Generator().manual_seed(7500 + experts)
    for most in (0, 1, 8, 20, 60, 500):
        counts = (torch.rand(experts, generator=generator) ** 2 * (most + 1)).int()
        counts[torch.rand(experts, generator=generator) < 0.2] = 0
        offsets = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0).int()))
        tiles = lat.extension().tiles(offsets.cuda(), max(6, int(offsets[-1])))
        want = listed(offsets, 48)
        assert len(tiles) >= len(want) and torch.equal(tiles[:len(want)].cpu(), want), most


def gemms(lat, banks, kind, left):
    """(gate|up, down): functions of (x, tiles) over ``banks``, GGUF rows."""
    inter = banks[0].shape[1]
    gate, up, down = ordered([bank.cuda() for bank in banks], kind, kind, left)
    tables, ext = lat.Tables(), lat.extension()       # the tables, held by the functions below, keep the banks alive

    def gate_up(x, tiles, rows, scales):
        out = torch.full((rows.numel(), inter), float("nan"), dtype=torch.float16, device="cuda")
        ext.gemm_gate_up(out, x, tiles.cuda(), *tables.gate_up(gate, up, kind), rows, scales, kind)
        return out

    def down_of(x, tiles):
        out = torch.full((x.shape[0], 5120), float("nan"), dtype=torch.float16, device="cuda")
        ext.gemm_down(out, x, tiles.cuda(), tables.down(down, kind, left, inter), kind)
        return out
    return gate_up, down_of


HEIGHTS = (8, 16, 32, 48)


def swiglu(g, u, scale):
    g = g.clamp(max=10)
    return g / (1 + torch.exp(-g)) * u.clamp(-10, 10) * scale


def ulp(value):
    """The distance of FP16 numbers around ``value``."""
    return torch.exp2(torch.floor(torch.log2(value.abs().clamp(min=2.0**-14))) - 10)


@pytest.mark.parametrize("kind", [16, 17, 29])
@pytest.mark.parametrize("inter,left", CUTS)
def test_one_hot_rows_read_back_every_weight(lat, kind, inter, left):
    experts = 2
    generator = torch.Generator().manual_seed(7100 + kind + inter + left)
    banks = banks_of(kind, experts, inter, left, generator)
    gate_up, down = gemms(lat, banks, kind, left)
    gate, up, under = (weights_of(banks[0], kind), weights_of(banks[1], kind), weights_of(banks[2], kind, left, inter))
    one = torch.eye(5120, dtype=torch.float16, device="cuda") * 8            # times the rows of an expert: one a column
    rows = torch.arange(5120, dtype=torch.int32, device="cuda").repeat(experts)
    scales = (torch.rand(rows.numel(), generator=generator).cuda() + 0.5) * 1024            # no result is subnormal
    want = swiglu(gate.mT.float() * 8, up.mT.float() * 8, scales.view(experts, 5120, 1)).half().float()
    hidden = torch.eye(inter, dtype=torch.float16, device="cuda").repeat(experts, 1)
    for high in HEIGHTS:
        out = gate_up(one, listed(range(0, 5120 * experts + 1, 5120), high), rows, scales).view(experts, 5120, inter).float()
        off = (out - want).abs()                # one weight's last bit would move half of its column; exp may differ in its own
        assert bool((off <= ulp(want)).all()) and (off > 0).float().mean() < 1e-3, high
        out = down(hidden, listed(range(0, inter * experts + 1, inter), high)).view(experts, inter, 5120)
        assert torch.equal(out, under.mT), high


def product(x, weights):
    """(x @ weights^T in FP64, the bound of an FP32 accumulation of its products four at a time)."""
    x, weights = x.double(), weights.double()
    return x @ weights.mT, (x.shape[1] // 4 + 4) * 2.0**-23 * (x.abs() @ weights.abs().mT)


@pytest.mark.parametrize("kind", [16, 17, 29])
@pytest.mark.parametrize("inter,left", [(576, 192), (1152, 128), (2304, 0)])
def test_every_tile_height_gives_the_same_sums(lat, kind, inter, left):
    counts = (1, 7, 0, 48, 50, 0, 131, 24)       # rows of each expert: empty ones, whole and partly filled tiles
    generator = torch.Generator().manual_seed(7150 + kind + inter)
    banks = banks_of(kind, len(counts), inter, left, generator)
    gate_up, down = gemms(lat, banks, kind, left)
    offsets = torch.tensor((0, *np.cumsum(counts)), dtype=torch.int32)
    routes_n = sum(counts)
    x = torch.randn(97, 5120, generator=generator).half().cuda()
    rows = torch.randint(97, (routes_n,), generator=generator, dtype=torch.int32).cuda()
    scales = torch.rand(routes_n, generator=generator).cuda()
    hidden = torch.randn(routes_n, inter, generator=generator).half().cuda()
    tiles = lat.extension().tiles(offsets.cuda(), routes_n)
    activated, out = gate_up(x, tiles, rows, scales), down(hidden, tiles)
    for high in (*HEIGHTS, 5, 21):
        assert torch.equal(bits(activated), bits(gate_up(x, listed(offsets, high), rows, scales))), high
        assert torch.equal(bits(out), bits(down(hidden, listed(offsets, high)))), high
    gate, up, under = (weights_of(banks[0], kind), weights_of(banks[1], kind), weights_of(banks[2], kind, left, inter))
    for e, count in enumerate(counts):
        if not count:
            continue
        mine = slice(int(offsets[e]), int(offsets[e]) + count)
        (g, g_off), (u, u_off) = (product(x[rows[mine].long()], w[e]) for w in (gate, up))
        scale = scales[mine, None].double()
        exact = swiglu(g, u, scale)             # the SwiGLU's slope in g is below 1.1 |u|, in u below |g| + 1
        most = scale * (1.1 * g_off * (u.abs() + u_off) + (g.abs() + 1) * u_off)
        assert bool(((activated[mine].double() - exact).abs() <= most + ulp(exact)).all()), e
        exact, most = product(hidden[mine], under[e])
        assert bool(((out[mine].double() - exact).abs() <= most + ulp(exact)).all()), e


@pytest.mark.parametrize("gate_kind,down_kind,inter,left", [(16, 29, 576, 0), (17, 16, 576, 64), (29, 17, 576, 128), (16, 17, 1152, 128),
                                                            (29, 29, 2304, 0)])
def test_experts_are_deterministic_and_ignore_dropped_routes(lat, gate_kind, down_kind, inter, left):
    experts = 40 if inter == 576 else 12
    generator = torch.Generator().manual_seed(7200 + 10 * gate_kind + down_kind + left + inter)
    gate, up, _ = banks_of(gate_kind, experts, inter, left, generator)
    down = banks_of(down_kind, experts, inter, left, generator)[2]
    banks = ordered([bank.cuda() for bank in (gate, up, down)], gate_kind, down_kind, left)
    lat.check_banks(gate_up=[(*banks[:2], gate_kind)], down=[(banks[2], down_kind, left, inter)])
    tables = lat.Tables()
    for m in (128, 700, 2200, 4700):
        x = torch.randn(m, 5120, generator=generator).half().cuda()
        ids, p = routes(m, experts, generator)
        ids[0, 0], p[0, 0] = experts - 1, 0.5

        def run(ids=ids, onto=torch.zeros_like(x), **options):
            return lat.experts(x, ids, p, *banks, gate_kind, down_kind, left, tables, onto.clone(), **options)
        got = run()
        assert torch.isfinite(got).all() and got.any()
        assert torch.equal(bits(got), bits(run()))
        assert torch.equal(bits(got), bits(run(torch.where(p == 0, (ids + 5) % experts, ids).to(torch.int32))))
        shared = torch.randn(m, 5120, generator=generator).half().cuda()
        assert torch.equal(bits(run(onto=shared, scale=0.125)), bits(((got.float() + shared.float()) * 0.125).half()))
        if inter == 576:                        # with fp32 the routes' sum is not rounded before the shared expert's joins it
            assert not run(onto=-got).any() and run(onto=-got, fp32=True).any() and torch.equal(run(fp32=True), got)


def test_the_sum_adds_the_valid_routes_in_order_onto_the_shared_rows(lat):
    tokens, generator = 1024, torch.Generator().manual_seed(7600)
    down = torch.full((tokens * 6, 5120), float("nan"), dtype=torch.float16, device="cuda")
    values = torch.tensor((1.0, 0.00048828125, 0.0, 65504.0, 2**-24, -65504.0))
    valid = 2000
    down[:valid] = values[torch.randint(6, (valid, 5120), generator=generator)].half().cuda()
    places = torch.randperm(tokens * 6, generator=generator).int()
    places[:12] = torch.tensor((0, 6000, 1, 6001, 2, 6002, *range(6003, 6009)))       # the second token has no route
    places[12:] = places[12:].where((places[12:] > 2) & ((places[12:] < 6000) | (places[12:] > 6008)), 5999)
    shared = torch.randn(tokens, 5120, generator=generator).half().cuda()
    routed = torch.zeros(tokens, 5120, device="cuda")
    for slot in places.view(-1, 6).T:
        here = slot.cuda()[:, None]
        routed += down[here.view(-1).long()].float().where(here < valid, 0.0)
    for exact in (False, True):
        out = shared.clone()
        lat.extension().combine(down, places.cuda(), torch.tensor([valid], dtype=torch.int32, device="cuda"), out, 0.125, exact)
        want = (((routed if exact else routed.half().float()) + shared.float()) * 0.125).half()
        assert torch.equal(bits(out), bits(want)), exact


@pytest.mark.parametrize("kind", [16, 17, 29])
@pytest.mark.parametrize("inter,left", [(576, 64), (1152, 128)])
def test_check_banks_flags_fp16_overflow(lat, kind, inter, left):
    generator = torch.Generator().manual_seed(7300 + kind)
    banks = banks_of(kind, 2, inter, left, generator)

    def check(part=None, at=None, value=0x7BFF):
        rows = [bank.clone() for bank in banks]
        if part is not None:
            expert, row, block = at
            here = rows[part].view(2, rows[part].shape[1], -1, BLOCK[kind])[expert, row, block]
            if kind == 29:
                set_iq1_scale(here[48:56], torch.tensor(value))
            else:
                here[0], here[1] = value & 255, value >> 8
        gate, up, down = ordered([bank.cuda() for bank in rows], kind, kind, left)
        lat.check_banks(gate_up=[(gate, up, kind)], down=[(down, kind, left, inter)])
    check()
    last = (left + inter - 1) // 256
    for part, at in ((0, (0, 0, 0)), (0, (1, 7, 19)), (1, (1, inter - 1, 3)), (2, (1, 9, last)), (2, (0, 5119, 0))):
        for value in (0x7BFF, 0x7C00, 0x7E00):       # the largest FP16, inf, NaN
            with pytest.raises(RuntimeError, match="overflowed"):
                check(part, at, value)


def test_tables_and_check_refuse_banks_the_kernels_cannot_read(lat):
    tables = lat.Tables()
    shifted = torch.empty(2 * 576 * 1320 + 2, dtype=torch.uint8, device="cuda")[2:].view(2, 576, 1320)
    gate = torch.zeros((2, 576, 1320), dtype=torch.uint8, device="cuda")
    for pair in ((shifted, gate), (gate, shifted), (gate, gate[:1]), (gate[:, :512].contiguous(),) * 2):
        with pytest.raises(ValueError, match="aligned"):
            tables.gate_up(*pair, 16)
    fragments = torch.zeros((2, 5120, 150), dtype=torch.uint8, device="cuda")
    tables.down(fragments, 16, 192, 576)
    whole = torch.zeros((2, 5120, 5 * 66), dtype=torch.uint8, device="cuda")
    tables.down(whole, 16, 128, 1152)
    unaligned = torch.empty(2 * 5120 * 150 + 2, dtype=torch.uint8, device="cuda")[2:].view(2, 5120, 150)
    for bank, left, inter in ((unaligned, 0, 576), (fragments, 32, 576), (fragments, 256, 576), (fragments, 0, 1152),
                              (whole[:, :, :4 * 66].contiguous(), 128, 1152), (whole, 160, 1152), (whole, 192, 1152)):
        with pytest.raises(ValueError, match="cut"):
            tables.down(bank, 16, left, inter)
    with pytest.raises(RuntimeError, match="aligned"):
        lat.check_banks(gate_up=[(shifted, shifted, 16)])
    for bank, left, inter in ((fragments, 32, 576), (fragments, 0, 544), (whole, 192, 1152)):
        with pytest.raises(RuntimeError, match="do not hold"):
            lat.check_banks(down=[(bank, 16, left, inter)])
