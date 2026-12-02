# Kernel layout

| Family | Active Metal kernel package |
| --- | --- |
| GLM-5.3-Flash | `glm/flash/v1/` |
| Nemotron 3.5 Lightning | `nemotron/lightning/v1/` |
| Qwen3.8 dense | `qwen/dense/v1/` |
| Qwen3.6 MoE | `qwen/dense/v1/` |
| Qwen3.8 Flash Next | `qwen/flash_next/v1/` |
| Gemma 4 | `gemma/v1/` |
| Ternary Bonsai 2 | `qwen/prism/v1/` |
| DeepSeek-V4-Flash | `deepseek/v4/` |

The version names the implementation, not the model release. Each family imports its active package;
incompatible versions can occupy separate directories. CUDA kernels live in the family's `cuda/` package.

Snapshot fingerprints hash family code, active kernels and the shared dependencies each family declares in
`KERNEL_DEPENDENCIES` (for example, Gemma declares the shared QDOT header, dense-Qwen's lane matmul and
Nemotron's row matvecs). The snapshot key also includes the prefill plan and the MLX, mlx-lm and TensorFold
versions.

See [the family guide](../../../docs/recipes/adding-a-family.md) for arithmetic, state and verification
requirements. A multi-row kernel must match its own serial row before it can verify drafts.
