# Model families

The CLI discovers family packages by `MODEL_TYPES`, matching the checkpoint configuration.
All MLX families use the lane engine; CUDA families provide their own engine.

| Package | Model | MLX drafting | CUDA |
| --- | --- | --- | --- |
| `nemotron_h/` | Nemotron 3.5 Lightning | MTP and context copies | One or two ranks; MLX 4-bit/group-64 weights; MTP |
| `qwen3_5/` | Qwen3.8 dense | DFlash2 and context copies | One or two ranks; MLX affine, EXL3, ModelOpt or compressed-tensors (NVFP4/FP8) weights |
| `qwen3_5_moe/` | Qwen3.6 MoE | MTP or DFlash | One GPU; MLX affine (MTP) or compressed-tensors NVFP4 (DFlash) weights |
| `qwen4_exp/` | Qwen3.8 Flash Next | MTP and context copies | One or two ranks; MLX affine, EXL3 or ModelOpt weights; GGUF on SM70 with TP1/2/4/8 |
| `glm5_next/` | GLM-5.3-Flash | MTP | Two ranks; MLX 4-bit or EXL3 weights; MTP and optional DFlash2 |
| `gemma4/` | Gemma 4 | Context copies | One GPU, or eight SM70 GPUs; MLX affine, compressed-tensors, ModelOpt or BF16 weights; optional DFlash |
| `deepseek_v4/` | DeepSeek-V4-Flash | DSpark or MTP | DeepSeek-V4.1 GGUF on eight SM70 GPUs; optional DSpark |
| `bonsai/` | Ternary Bonsai 2 | DFlash2 and context copies | Not supported |

MLX load-time checks determine the usable window width and shared-forward support. Each stream has
independent state; shared execution must reproduce its solo output. CUDA concurrency is per family:
see [the shared-round scope](../../../docs/fork-reference.md#exact-speculative-decoding-and-concurrency). Backend
support is declared by the package (`load` for MLX, `cuda_engine` for CUDA), not inferred from a
model's name.

See [the recipe book](../../../docs/recipes/README.md) for checkpoints and limits,
[the MLX interface](../../../docs/recipes/adding-a-family.md),
[the CUDA interface](../../../docs/recipes/adding-a-cuda-family.md) and
[the kernel map](../kernels/README.md).
