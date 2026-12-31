"""``ds41_dense.Planes.pack_e8``: which FP16 weights its 8-bit planes hold exactly (CPU)."""

import torch

from providerone.cuda.sm70.ds41_dense import E8, Planes, plane_bytes

LANE_ROW = [((lane >> 2) & 3) * 8 + (lane & 3) + (lane >> 4) * 4 for lane in range(32)]


def unpack(planes):
    """FP32 [n, k] from the plane order: [tile][32-column step][16 columns][lane] codes, [tile][4 steps][lane] FP16."""
    steps = -(-(planes.k // 32) // 4) * 4
    code = planes.codes.view(planes.tiles, steps, 2, 32, 16).int()
    size, sign = code & 127, 1 - 2 * (code >> 7)        # the kernels read code 127 as 480, not as E4M3FN's NaN
    codes = sign * torch.where(size < 8, size / 512, torch.ldexp(1 + (size & 7) / 8, (size >> 3) - 7))
    scale = planes.scale.view(torch.float16).view(planes.tiles, steps // 4, 32, 4).permute(0, 2, 1, 3).float()
    value = codes.permute(0, 3, 1, 2, 4).reshape(planes.tiles, 32, steps, 32)
    value = value * 2.0 ** -8 * scale.reshape(planes.tiles, 32, steps, 1)
    rows = torch.empty(planes.tiles * 32, steps * 32)
    rows.view(planes.tiles, 32, -1)[:, LANE_ROW] = value.flatten(2)
    return rows[:planes.n, :planes.k]


def fp8_product(n, k, seed=0):
    """Every E4M3 code with a power-of-two scale per 32 x 32 block."""
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 255, (n, k), dtype=torch.uint8, generator=g)
    codes[(codes & 127) == 127] = 0
    scale = torch.randint(-12, -7, (-(-n // 32), k // 32), generator=g).float().exp2()
    return codes.view(torch.float8_e4m3fn).float() * scale.repeat_interleave(32, 0)[:n].repeat_interleave(32, 1)


def test_fp8_products_are_kept_exactly():
    for n, k in ((640, 1280), (288, 5120), (5120, 288), (70, 64)):
        weight = fp8_product(n, k).half()
        exact = fp8_product(n, k) == weight.float()     # (FP16 holds the product itself)
        assert exact.all()
        planes = Planes(E8, n, k, "cpu")
        assert planes.pack_e8(weight)
        assert torch.equal(unpack(planes), weight.float())
        assert (planes.codes.numel(), 0, planes.scale.numel()) == plane_bytes(E8, n, k)


def test_other_weights_are_rounded_to_the_nearest_code():
    weight = (torch.randn(64, 256, generator=torch.Generator().manual_seed(1)) * 0.01).half()
    weight[3, 32:64] = 0
    planes = Planes(E8, 64, 256, "cpu")
    assert not planes.pack_e8(weight)
    got = unpack(planes)
    top = weight.float().view(64, 8, 32).abs().amax(-1, keepdim=True).expand(-1, -1, 32).reshape(64, 256)
    error = (got - weight.float()).abs()
    assert (error <= weight.float().abs() / 16 + top * 2.0 ** -17).all()     # half a step of 3 mantissa bits
    assert not got[3, 32:64].any()
