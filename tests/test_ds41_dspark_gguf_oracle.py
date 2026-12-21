"""The llama.cpp DSpark GGUF loads to exactly the head the official safetensors release loads (CPU, real files).

The GGUF (architecture ``dflash``) and the official ``mtp.*`` shards of the same release are independent encodings:
FP8 x E8M0 blocks against BF16 dense banks, DeepSeek MXFP4 pairs against ggml ``block_mxfp4``. Every loaded tensor
of two ranks with different expert groups and slices must be bitwise equal.
"""
import os
from dataclasses import fields
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tensorfold.families.deepseek_v4.cuda import dspark_weights as dw

GGUF = Path(os.environ.get("TENSORFOLD_DS41_DSPARK_GGUF",
                           "/home/kklouzal/models/ds41-dspark-1214/DeepSeek-V4.1-Flash-1214-DSpark.gguf"))
OFFICIAL = Path(os.environ.get("TENSORFOLD_DS41_DSPARK_OFFICIAL", "/home/kklouzal/models/ds41-dspark-1214/official"))

pytestmark = pytest.mark.skipif(not GGUF.is_file() or not (OFFICIAL / "model.safetensors.index.json").is_file(),
                                reason="DSpark GGUF and its official safetensors release not found")


def _equal(name, a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), name
        for key in a:
            _equal(f"{name}.{key}", a[key], b[key])
    elif isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape, name
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name
    else:
        assert a == b, name


@pytest.mark.parametrize("rank", (0, 5))
def test_gguf_draft_matches_official_release_bitwise(rank):
    layout = dw.Layout(rank, 8, 4)
    got = dw.load(GGUF, layout=layout, device="cpu")
    want = dw.load(OFFICIAL, layout=layout, device="cpu")
    for f in fields(dw.DSparkWeights):
        if f.name not in ("stages", "audit"):
            _equal(f.name, getattr(got, f.name), getattr(want, f.name))
    for g, w in zip(got.stages, want.stages, strict=True):
        for f in fields(dw.Stage):
            _equal(f"stage{g.index}.{f.name}", getattr(g, f.name), getattr(w, f.name))
    assert got.audit.expert_scale_hist == want.audit.expert_scale_hist
