# Model families

The CLI discovers family packages by `MODEL_TYPES`, matching the checkpoint
configuration. Each serving package provides a `cuda_engine` hook.

| Package | Model | CUDA |
| --- | --- | --- |
| `nemotron_h/` | Nemotron 3.5 Lightning | One or two ranks; MLX 4-bit/group-64 weights; MTP |
| `qwen3_5/` | Qwen3.8 dense | One or two ranks; MLX affine, EXL3, ModelOpt or compressed-tensors (NVFP4/FP8) weights |
| `qwen3_5_moe/` | Qwen3.6 MoE | One GPU; MLX affine (MTP) or compressed-tensors NVFP4 (DFlash) weights |
| `qwen4_exp/` | Qwen3.8 Flash Next | One or two ranks; MLX affine, EXL3 or ModelOpt weights; GGUF on SM70 with TP1/2/4/8 |
| `glm5_next/` | GLM-5.3-Flash | Two ranks; MLX 4-bit or EXL3 weights; MTP and optional DFlash2 |
| `gemma4/` | Gemma 4 | One GPU, or eight SM70 GPUs; MLX affine, compressed-tensors, ModelOpt or BF16 weights; optional DFlash |
| `deepseek_v4/` | DeepSeek-V4.1-Flash | GGUF on eight SM70 GPUs; optional DSpark |

See [the recipe book](../../../docs/recipes/README.md) for checkpoints and limits,
and [the CUDA family guide](../../../docs/recipes/adding-a-cuda-family.md)
for the integration and verification contract.
