"""Nemotron's affine-checkpoint metadata gate runs before loading weights."""

from __future__ import annotations

import json

import pytest

from providerone.families import nemotron_h


@pytest.mark.parametrize("quant,named", [
    (None, r"none \(unquantized weights\)"),
    ({"bits": 8, "group_size": 64}, "MLX 8-bit, groups of 64"),
    ({"bits": 5, "group_size": 64}, "MLX 5-bit, groups of 64"),
    ({"bits": 4, "group_size": 128}, "MLX 4-bit, groups of 128"),
    ({"bits": 4, "group_size": 64, "backbone.layers.2.mixer.switch_mlp.fc1": {"bits": 8, "group_size": 64}},
     "with layers at 8-bit g64"),
    ({"bits": 4, "group_size": 64}, None),
    ({"bits": 4, "group_size": 32}, None),
    ({"bits": 4, "group_size": 64, "backbone.embeddings": {"bits": 8, "group_size": 64}}, None),   # a lookup
    ({"bits": 4, "group_size": 64, "lm_head": {"group_size": 64}}, None),              # MLX's default: 4 bits
])
def test_check_refuses_other_widths_before_the_download(tmp_path, quant, named):
    config = {"model_type": "nemotron_h", **({"quantization": quant} if quant else {})}
    (tmp_path / "config.json").write_text(json.dumps(config))
    if named is None:
        nemotron_h.check(tmp_path)
    else:
        with pytest.raises(ValueError, match=named):
            nemotron_h.check(tmp_path)
