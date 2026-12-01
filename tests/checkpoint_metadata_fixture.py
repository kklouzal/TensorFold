"""Metadata-only checkpoints for the CUDA end-of-sequence tests."""

import json


def write_checkpoint_metadata(directory, config, generation=None):
    (directory / "config.json").write_text(json.dumps(config))
    if generation is not None:
        (directory / "generation_config.json").write_text(json.dumps(generation))
    return directory
