from __future__ import annotations

import pytest

from providerone.vision.qwen_checkpoint import vision_key


def test_vision_checkpoint_reader_recognizes_legacy_vision_model_prefix():
    assert vision_key("vision_model.blocks.0.attn.qkv.weight") == "blocks.0.attn.qkv.weight"


def test_glm_vision_rejects_cuda_before_reading_checkpoint(monkeypatch):
    from argparse import Namespace
    from types import SimpleNamespace
    from providerone import families, serve_options

    def read_config(path):
        raise AssertionError('unsupported vision must be rejected before reading checkpoint')

    monkeypatch.setattr(families, 'read_config', read_config)
    with pytest.raises(ValueError, match='GLM.*serves text input only'):
        serve_options.check(Namespace(vision=True), SimpleNamespace(model_type='glm5_next'), 'unused')
