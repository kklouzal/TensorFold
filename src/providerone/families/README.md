# Model families

One package per model architecture. The CLI picks the package whose `MODEL_TYPES` contains the `model_type`
of the checkpoint's `config.json`. Each package provides a `cuda_engine` function.

| Package | Model | GPUs, weights, drafts |
| --- | --- | --- |
| `nemotron_h/` | Nemotron 3.5 Lightning | One or two GPUs; MLX 4-bit/group-64 weights; MTP |
| `qwen3_5/` | Qwen3.5 and 3.8 dense | One GPU, or two with MLX weights; MLX affine, EXL3, ModelOpt or compressed-tensors (NVFP4/FP8) weights; DFlash2 |
| `qwen3_5_moe/` | Qwen3.6 MoE | One GPU; MLX affine (MTP) or compressed-tensors NVFP4 (DFlash) weights |
| `qwen4_exp/` | Qwen3.8 Flash Next | One GPU, or two with MLX weights; MLX affine, EXL3 or ModelOpt weights; MTP. GGUF on V100s with `--tp` 1, 2, 4 or 8 (measured: 8); MTP, DSpark or DFlash2 |
| `glm5_next/` | GLM-5.3-Flash | Two or four GPUs (measured: two); MLX 4-bit or EXL3 weights; MTP and optional DFlash2 |
| `gemma4/` | Gemma 4 | One GPU: MLX affine, compressed-tensors, ModelOpt or BF16 weights. Eight V100s: compressed-tensors NVFP4. DFlash; E2B and E4B have other drafters |
| `deepseek_v4/` | DeepSeek-V4.1-Flash | Eight V100s; GGUF weights; optional DSpark |

See [the recipe book](../../../docs/recipes/README.md) for checkpoints and limits,
and [the CUDA family guide](../../../docs/recipes/adding-a-cuda-family.md)
for the integration and verification contract.
