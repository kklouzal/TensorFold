"""Validate opt-in vision support before checkpoint allocation."""
from __future__ import annotations


FAMILIES = ('qwen3_5', 'qwen4_exp', 'glm5_next')     # the Qwen3.5/3.8 dense models, and Flash Next (same tower) on CUDA


def validate_vision_config(config, family):
    if family in ('gemma4', 'gemma4_text'):
        from tensorfold.families.gemma4.cuda.e2b_metadata import E2BConfig, is_dense_gemma

        if is_dense_gemma(config):
            E2BConfig.from_checkpoint(config)
            return config['vision_config']
        from tensorfold.families.gemma4.cuda.vision import validate_vision_config as gemma
        return gemma(config)
    if family == 'deepseek_v41':    # DeepSeek-V4.1-Flash on the eight-V100 CUDA lane (mmproj tower, config.json)
        from tensorfold.families.deepseek_v4.cuda.vision import check_config
        check_config(config)
        return config['vision_config']
    if family not in FAMILIES:
        raise ValueError('--vision supports GLM-5.3-Flash, Flash Next, Qwen3.5/3.8 dense, Gemma 4 and '
                         'DeepSeek-V4.1-Flash checkpoints with their vision tower')
    vision = config.get('vision_config')
    text = config.get('text_config', config)
    if not isinstance(vision, dict) or not vision:
        raise ValueError('this checkpoint has no vision_config; use a complete vision-language checkpoint')
    width = text.get('hidden_size')
    output = vision.get('out_hidden_size')
    if output is not None and output != width:
        raise ValueError('vision tower output width does not match the language model')
    if family == 'glm5_next':
        tokens = ('image_token_id', 'image_start_token_id', 'image_end_token_id')
        if config.get('model_type') != 'glm5_next' or not all(key in config for key in tokens):
            raise ValueError('this GLM checkpoint is missing native image-token configuration')
    return vision


def patch_tower_workspace_bytes(processor, prepared):
    """Shared allowance for patch arrays, tower activations and output embeddings."""
    vision = processor.config["vision_config"]
    patches = int(prepared.pixel_values.shape[0])
    hidden, intermediate = int(vision["hidden_size"]), int(vision["intermediate_size"])
    measured = int(getattr(processor, "workspace_bytes", 0) or 0)
    activation = measured or patches * (12 * hidden + 4 * intermediate) * 4 * int(vision["depth"])
    embeddings = len(prepared.token_ids) * int(vision["out_hidden_size"]) * 8
    return 2 * prepared.pixel_values.nbytes + activation + embeddings
