"""Exact comparison of contiguous and paired C2 output layouts across request boundaries."""
import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels.mu_state import MuC2State
from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET


DEVICE = "cpu" if INTERPRET else "cuda"
pytestmark = pytest.mark.skipif(not INTERPRET and not torch.cuda.is_available(), reason="CUDA or TRITON_INTERPRET")


@pytest.mark.parametrize("layout", ["interleaved", "transposed"])
def test_c2_projection_views_preserve_pooling_commit_and_padding(layout):
    generator = torch.Generator(device=DEVICE).manual_seed(172)
    norm = torch.linspace(-1.0, 1.0, 512, dtype=torch.float32, device=DEVICE)
    expected = MuC2State(norm, slots=3, trap=False)
    actual = MuC2State(norm, slots=3, trap=False)
    prior = torch.randn(2, 512, generator=generator, device=DEVICE)
    for state in (expected, actual):
        state.partial[0].copy_(prior)
        state.committed[0] = 7

    def make(values, dtype):
        return torch.tensor(values, dtype=dtype, device=DEVICE)

    slots = make([1, 0, 3], torch.int32)
    for a_rows, b_rows in (([0, 1, 2], [7, 8]), ([3], [9, 10, 11])):
        a, b = len(a_rows), len(b_rows)
        pos = make(a_rows + b_rows + [0], torch.int64)
        qsl = make([0, a, a + b, a + b + 1], torch.int32)
        req = make([0] * a + [1] * b + [2], torch.int32)
        samples = torch.randn(len(pos), 1024, generator=generator, device=DEVICE)
        values, scores = samples.split(512, dim=1)
        if layout == "transposed":
            values, scores = (x.t().contiguous().t() for x in (values, scores))
        assert not values.is_contiguous() and not scores.is_contiguous()
        packed, complete = actual(values, scores, pos, req, qsl, slots)
        reference, want_complete = expected(values.contiguous(), scores.contiguous(), pos, req, qsl, slots)
        assert torch.equal(packed.view(torch.int16), reference.view(torch.int16))
        assert torch.equal(complete, want_complete)
        for state, kv, score in ((actual, values, scores), (expected, values.contiguous(), scores.contiguous())):
            state.commit_all(kv, score, pos, qsl, slots, len(slots), req)
        assert torch.equal(actual.partial.view(torch.int32), expected.partial.view(torch.int32))
        assert torch.equal(actual.committed, expected.committed)
        assert actual.err.item() == expected.err.item() == 0
