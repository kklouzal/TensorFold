"""The direct checkpoint upload reproduces the original router coefficients."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.weights import Loader

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("exceptional", [False, True])
def test_bf16_router_upload_preserves_device_conversion(exceptional):
    words = np.arange(1 << 16, dtype=np.uint16)
    if not exceptional:
        words = words[(words & 0x7F80) != 0x7F80]
    metadata = SimpleNamespace(shape=(len(words) // 128, 128), ggml_type=30)
    shards = SimpleNamespace(tensors={"gate": metadata}, raw=lambda _: (metadata, words.tobytes()))
    loader = Loader(shards, 0, "cuda", None)
    expected = loader.floating("gate", torch.float32).to(torch.bfloat16)
    actual = loader.router_gate("gate")
    assert actual.is_contiguous() and actual.dtype == torch.bfloat16
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
