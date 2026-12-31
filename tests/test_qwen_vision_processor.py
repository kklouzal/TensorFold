"""Prepare Qwen image prompts and select local vision tensors without a GPU runtime."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from providerone.vision.qwen_checkpoint import vision_tensors
from providerone.vision.qwen_processing import QwenImageProcessor, _processor_options, media_positions


CONFIG = {"model_type": "qwen3_5", "image_token_id": 10, "video_token_id": 11,
          "vision_start_token_id": 8, "vision_end_token_id": 9,
          "vision_config": {"spatial_merge_size": 2, "patch_size": 16, "temporal_patch_size": 2,
                            "out_hidden_size": 3, "deepstack_visual_indexes": [], "hidden_size": 4,
                            "intermediate_size": 8, "depth": 2},
          "quantization": {"bits": 4, "group_size": 64, "model.visual.blocks.0": {"bits": 8, "group_size": 32}}}


class Tokenizer:
    def convert_ids_to_tokens(self, token):
        return {8: "<start>", 9: "<end>", 10: "<image>"}.get(token)

    def convert_tokens_to_ids(self, token):
        return {"<start>": 8, "<end>": 9, "<image>": 10}.get(token)

    def __call__(self, text, **kwargs):
        assert kwargs == {"add_special_tokens": False, "return_attention_mask": False}
        ids = []
        while text:
            found = next((t for t in ("<start>", "<end>", "<image>") if text.startswith(t)), None)
            if found:
                ids.append(self.convert_tokens_to_ids(found))
                text = text[len(found):]
            else:
                ids.append(ord(text[0]))
                text = text[1:]
        return {"input_ids": ids}


class ImageProcessor:
    def __init__(self, **kwargs):
        self.options, self.calls = kwargs, []
        self.size = {"shortest_edge": 32**2, "longest_edge": 1024**2}   # transformers 5's pixel range

    def get_number_of_image_patches(self, height, width, kwargs):  # 16-pixel patches within the cap
        return min(height * width, kwargs["max_pixels"]) // 16**2

    def __call__(self, *, images, **kwargs):
        self.calls.append((images, kwargs))
        return {"pixel_values": np.zeros((16, 1536), np.float32), "image_grid_thw": np.array([[1, 4, 4]])}


def image(name="one", detail="auto"):
    return SimpleNamespace(content_hash=name, detail=detail, width=512, height=512, to_pil=lambda: "PIL:" + name)


def write_shard(path: Path, tensors: dict):
    header, raw = {}, b""
    for name, (dtype, values) in tensors.items():
        array = np.asarray(values)
        data = array.tobytes()
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [len(raw), len(raw) + len(data)]}
        raw += data
    metadata = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(metadata)) + metadata + raw)


def image_positions(tokens, grids, config):
    """Image-only rotary positions, continuation delta and spans (videos refused)."""
    positions, delta, spans, _ = media_positions(tokens, grids, None, config)
    return positions, delta, spans


def test_image_positions_match_spatial_grid_and_shift_following_text():
    ids = [100, 8, 10, 10, 10, 10, 9, 101]
    pos, delta, spans = image_positions(ids, [[1, 4, 4]], CONFIG)
    assert spans == ((2, 6),) and delta == -2
    np.testing.assert_array_equal(pos[:, 0], [[0, 1, 2, 2, 2, 2, 4, 5],
                                            [0, 1, 2, 2, 3, 3, 4, 5],
                                            [0, 1, 2, 3, 2, 3, 4, 5]])
    assert len(ids) + delta == 6


def test_multiple_images_keep_independent_grids_and_one_continuation_delta():
    ids = [8, 10, 10, 10, 10, 9, 100, 8, 10, 10, 9]
    pos, delta, spans = image_positions(ids, [[1, 4, 4], [1, 2, 4]], CONFIG)
    assert spans == ((1, 5), (8, 10)) and delta == -2
    np.testing.assert_array_equal(pos[:, 0, 8:10], [[6, 6], [6, 6], [6, 7]])
    assert pos[:, 0, -1].tolist() == [8, 8, 8]


@pytest.mark.parametrize("tokens,grids", [([8, 10, 9], [[1, 4, 4]]), ([10, 9], [[1, 2, 2]]),
                                         ([8, 10, 9, 10], [[1, 2, 2]]), ([8, 11, 9], [[1, 2, 2]]),
                                         ([8, 10, 9], [[2, 2, 2]]), ([8, 10, 9], [[1, 3, 2]])])
def test_invalid_image_layout_is_refused(tokens, grids):
    with pytest.raises(ValueError):
        image_positions(tokens, grids, CONFIG)


def test_prepare_expands_cpu_tokens_and_budgets_before_encoding():
    processor = ImageProcessor()
    front = QwenImageProcessor(CONFIG, processor, Tokenizer())
    prepared = front.prepare("a<start><image><end>b", [image()], max_visual_tokens=8, max_prompt_tokens=8)
    assert prepared.token_ids == (97, 8, 10, 10, 10, 10, 9, 98)
    assert prepared.visual_tokens == 4 and prepared.image_hashes == ("one",)
    assert front.estimate_workspace_bytes(prepared) > 2 * prepared.pixel_values.nbytes
    front.workspace_bytes = 1234                  # measured at load: it replaces the every-layer bound
    assert front.estimate_workspace_bytes(prepared) == (1234 + 2 * prepared.pixel_values.nbytes
                                                        + len(prepared.token_ids) * 3 * 8 + prepared.position_ids.nbytes)
    assert processor.calls == [(["PIL:one"], {"max_pixels": 8192, "min_pixels": 1024})]
    assert all(not a.flags.writeable for a in (prepared.pixel_values, prepared.image_grid_thw, prepared.position_ids))
    with pytest.raises(ValueError, match="maximum context length is 7 tokens: the expanded image prompt has 8"):
        front.prepare("a<start><image><end>b", [image()], max_prompt_tokens=7)
    with pytest.raises(ValueError, match="visual-token budget"):
        front.prepare("<start><image><end>", [image()], max_visual_tokens=3)


def test_prepare_rejects_missing_or_extra_markers_before_processing():
    processor = ImageProcessor()
    front = QwenImageProcessor(CONFIG, processor, Tokenizer())
    with pytest.raises(ValueError, match="exactly one"):
        front.prepare("text", [image()])
    assert processor.calls == []


def test_processor_options_are_local_and_match_checkpoint_geometry(tmp_path):
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({"size": {"longest_edge": 4096},
                                                                  "image_mean": [0.1, 0.2, 0.3]}))
    options = _processor_options(tmp_path, CONFIG["vision_config"])
    assert options["patch_size"] == 16 and options["max_pixels"] == 4096
    assert options["image_mean"] == [0.1, 0.2, 0.3]
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({"patch_size": 14}))
    with pytest.raises(ValueError, match="disagrees"):
        _processor_options(tmp_path, CONFIG["vision_config"])


def test_index_selects_vision_shards_without_opening_language_shards(tmp_path):
    write_shard(tmp_path / "vision.safetensors", {"vision_tower.norm.weight": ("F32", np.ones(3, np.float32))})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "vision_tower.norm.weight": "vision.safetensors", "language_model.weight": "absent-language.safetensors"}}))
    assert set(vision_tensors(tmp_path)) == {"norm.weight"}


def test_a_continued_image_prompt_extends_positions_as_a_fresh_prepare_would():
    from providerone.vision.qwen_processing import continued

    front = QwenImageProcessor(CONFIG, ImageProcessor(), Tokenizer())
    prepared = front.prepare("a<start><image><end>b", [image()])
    more = (*prepared.token_ids, 99, 98)
    grown = continued(prepared, more, CONFIG)
    positions, delta, spans = image_positions(more, prepared.image_grid_thw, CONFIG)
    assert grown.token_ids == more and grown.rope_delta == delta == prepared.rope_delta
    np.testing.assert_array_equal(grown.position_ids, positions)
    np.testing.assert_array_equal(grown.position_ids[:, :, :len(prepared.token_ids)], prepared.position_ids)
    assert grown.pixel_values is prepared.pixel_values and grown.image_spans == prepared.image_spans
    with pytest.raises(ValueError, match="start with"):
        continued(prepared, (5, *prepared.token_ids), CONFIG)
