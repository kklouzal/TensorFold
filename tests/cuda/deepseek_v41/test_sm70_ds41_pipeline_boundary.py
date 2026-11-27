"""Exact native handoff operands across the DeepSeek mHC split."""

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels.mhc_fused import H, hc_transition, resume_expanded_pipeline
from tensorfold.families.deepseek_v4.cuda.target import ExpandedPipelineBoundary, PipelineBoundary


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0), reason="SM70 required")


def _operands(rows):
    rng = torch.Generator(device="cuda").manual_seed(923)
    residual = torch.randn(rows, 4, H, generator=rng, device="cuda")
    y = torch.randn(rows, H, generator=rng, device="cuda").half()
    pre = torch.randn(rows, 4, generator=rng, device="cuda")
    post = torch.randn(rows, 4, generator=rng, device="cuda")
    comb = torch.randn(rows, 4, 4, generator=rng, device="cuda")
    norm = torch.randn(H, generator=rng, device="cuda")
    fn = torch.randn(24, 4 * H, generator=rng, device="cuda") / 100
    scale = torch.randn(3, generator=rng, device="cuda")
    base = torch.randn(24, generator=rng, device="cuda")
    return residual, y, pre, post, comb, norm, fn, scale, base


def _bits_equal(actual, want):
    integer = torch.int32 if actual.dtype == torch.float32 else torch.int16
    assert actual.dtype == want.dtype and torch.equal(actual.view(integer), want.view(integer))


@pytest.mark.parametrize("rows", (1, 16, 17, 2048, 2049))
def test_expanded_handoff_matches_the_original_v3_and_windowed_mhc(rows):
    residual, y, pre, post, comb, norm, fn, scale, base = _operands(rows)
    # Make a negative-zero expansion with no extra +0 accumulation.
    residual[0, :, 0] = -0.0
    y[0, 0] = -0.0
    comb[0].fill_(1.0)
    post[0].fill_(1.0)
    original = residual.clone()
    expected, expected_mix = hc_transition(original, y, post, comb, pre, norm, fn, scale, base)
    outgoing = PipelineBoundary(3, rows, residual, y, pre, post, comb)
    expanded = outgoing.expand_on_sender(3, rows, rows, residual.device)
    assert expanded.hidden is residual and expanded.pre is pre
    assert expanded.hidden.numel() * 4 + expanded.pre.numel() * 4 == 81936 * rows
    with pytest.raises(ValueError, match="completed forward"):
        outgoing.take(3, rows, rows, residual.device)

    # Receiver storage belongs to the other rank; keep its bits separate from the source owner.
    incoming = ExpandedPipelineBoundary(3, rows, expanded.hidden.clone(), expanded.pre.clone())
    with pytest.raises(ValueError, match="another rank"):
        incoming.take(2, rows, rows, residual.device)
    hidden, collapse = incoming.take(3, rows, rows, residual.device)
    actual, actual_mix = resume_expanded_pipeline(hidden, collapse, norm, fn, scale, base)
    _bits_equal(residual, original)
    _bits_equal(hidden, original)
    assert torch.signbit(hidden[0, :, 0]).all()
    _bits_equal(actual, expected)
    for result, reference in zip(actual_mix, expected_mix, strict=True):
        _bits_equal(result, reference)
    with pytest.raises(ValueError, match="completed forward"):
        incoming.take(3, rows, rows, residual.device)


def test_expanded_handoff_does_not_use_an_identity_mix_on_infinities():
    residual, y, pre, post, comb, norm, fn, scale, base = _operands(1)
    residual[0, 0, 0] = float("inf")
    residual[0, 1, 1] = float("nan")
    comb.fill_(1.0)
    original = residual.clone()
    want, mix = hc_transition(original, y, post, comb, pre, norm, fn, scale, base)
    outgoing = PipelineBoundary(0, 1, residual, y, pre, post, comb).expand_on_sender(0, 1, 1, residual.device)
    got, mixes = resume_expanded_pipeline(outgoing.hidden, outgoing.pre, norm, fn, scale, base)
    _bits_equal(residual, original)
    assert torch.isposinf(residual[0, :, 0]).all() and torch.isnan(residual[0, :, 1]).all()
    _bits_equal(got, want)
    for got_mix, want_mix in zip(mixes, mix, strict=True):
        _bits_equal(got_mix, want_mix)


@pytest.mark.parametrize("rows", (1, 2048))
def test_direct_expanded_packet_matches_copy_and_preserves_sources(rows):
    residual, y, pre, post, comb, *_ = _operands(rows)
    residual[0, :, 0] = -0.0
    residual[0, 0, 1] = float("inf")
    residual[0, 1, 2] = float("nan")
    y[0, 0] = -0.0
    post[0].fill_(1.0)
    comb[0].fill_(1.0)
    pre[0, 0] = -0.0
    stock = PipelineBoundary(2, rows, residual.clone(), y, pre, post, comb)
    stock = stock.expand_on_sender(2, rows, rows, residual.device)
    before = tuple(value.clone() for value in (residual, y, pre, post, comb))
    packet = torch.full((rows * (4 * H + 4),), 0x55, dtype=torch.int32, device=residual.device)
    hidden, carried = packet.view(torch.float32).split((rows * 4 * H, rows * 4))
    hidden, carried = hidden.view_as(residual), carried.view_as(pre)
    source = PipelineBoundary(2, rows, residual, y, pre, post, comb)
    with pytest.raises(ValueError, match="overlap"):
        source.expand_into_packet(2, rows, rows, residual.device, residual, carried)
    with pytest.raises(ValueError, match="overlap"):
        source.expand_into_packet(2, rows, rows, residual.device, hidden, hidden.view(-1)[:rows * 4].view_as(pre))
    with pytest.raises(ValueError, match="overlap"):
        source.expand_into_packet(2, rows, rows, residual.device, hidden, pre)
    source.expand_into_packet(2, rows, rows, residual.device, hidden, carried)
    with pytest.raises(ValueError, match="completed forward"):
        source.expand_into_packet(2, rows, rows, residual.device, hidden, carried)
    _bits_equal(hidden, stock.hidden)
    _bits_equal(carried, stock.pre)
    for actual, expected in zip((residual, y, pre, post, comb), before, strict=True):
        _bits_equal(actual, expected)
