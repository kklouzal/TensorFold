"""CUDA window-ring reset coverage for the DeepSeek Pool's production entry point."""

import pytest
import torch

from tensorfold.cuda.sm70.ds41_sparse_attention import extension
from tensorfold.families.deepseek_v4.cuda.target import Pool
from tensorfold.families.deepseek_v4.cuda.weights import Geometry


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="DeepSeek-V4.1 SM70 requires a V100",
)
GEOMETRY = Geometry(compress_ratios=(1,) * 40, kv_sources=(0,))


def test_native_window_ring_reset_preserves_other_slots_on_current_stream():
    pool = Pool(GEOMETRY, 1, 4, torch.device("cuda"))
    assert "reset_ring" in vars(pool)  # Exercise the native dispatch selected by the production constructor.
    addresses = [ring.data_ptr() for ring in pool.rings]
    original = torch.arange(4, device="cuda", dtype=torch.int16).view(-1, 1, 1)
    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for layer, ring in enumerate(pool.rings):
            ring.view(torch.int16).copy_(original + layer + 1)
        pool.reset_ring(1)
        pool.reset_ring(-1)  # Python's existing negative-index convention includes the scratch slot.
        retained = [ring.view(torch.int16).clone() for ring in pool.rings]
    current.wait_stream(stream)

    assert addresses == [ring.data_ptr() for ring in pool.rings]
    for layer, actual in enumerate(retained):
        expected = (original + layer + 1).expand_as(actual).clone()
        expected[1].zero_()
        expected[-1].zero_()
        assert torch.equal(actual, expected)


def test_native_window_ring_reset_rejects_bad_shapes_addresses_and_slots():
    pool = Pool(GEOMETRY, 1, 2, torch.device("cuda"))
    rings = pool.rings
    prepare = extension().prepare_ring_reset
    with pytest.raises(RuntimeError, match="all 40 window rings"):
        prepare(rings[1:])
    with pytest.raises(RuntimeError, match="equal contiguous FP16 window rings"):
        prepare([rings[0].transpose(1, 2), *rings[1:]])
    with pytest.raises(RuntimeError, match="windows must not overlap"):
        prepare([rings[-1], *rings[1:]])
    misaligned = torch.empty(rings[0].numel() + 1, dtype=torch.float16, device="cuda")[1:].view_as(rings[0])
    with pytest.raises(RuntimeError, match="address range or alignment"):
        prepare([misaligned, *rings[1:]])
    with pytest.raises(RuntimeError, match="slot out of range"):
        pool.reset_ring(2)
    with pytest.raises(RuntimeError, match="slot out of range"):
        pool.reset_ring(-3)
