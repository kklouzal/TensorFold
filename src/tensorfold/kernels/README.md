# Kernel layout

| Family | Active Metal kernel package |
| --- | --- |
| GLM-5.3-Flash | `glm/flash/v1/` |
| Nemotron 3.5 Lightning | `nemotron/lightning/v1/` |
| Qwen3.8 dense and Qwen3.6 MoE | `qwen/dense/v1/` |
| Qwen3.8 Flash Next | `qwen/flash_next/v1/` |
| Ternary Bonsai 2 | `qwen/prism/v1/` |
| Gemma 4 | `gemma/v1/` |
| DeepSeek-V4-Flash | `deepseek/v4/` |

The version names the implementation, not the model release. Each family declares its active package
(`KERNEL_PACKAGE` in its `families/<family>/__init__.py`); incompatible versions can occupy separate directories.
CUDA kernels live outside this tree: family-specific ones in the family's `cuda/` package (and, for Gemma 4 on
V100, `families/gemma4/sm70/`), shared ones in `src/tensorfold/cuda/`, with the V100 (SM70) kernels in
`src/tensorfold/cuda/sm70/`.

Snapshot fingerprints hash family code, active kernels and the shared dependencies each family declares in
`KERNEL_DEPENDENCIES`. Nemotron declares dense-Qwen attention. Gemma declares the shared `qdot` module,
dense-Qwen's lane matmul and Nemotron's row matvecs. GLM declares `qdot` and Flash Next's prefill matmul.
Bonsai declares the dense-Qwen family and kernels. DeepSeek-V4 declares `qdot`, the GLM kernels, GLM's
linear, model, config and runtime modules, the Flash Next prefill matmul they call and dense-Qwen's `simd_qmm`. The snapshot key also includes the prefill plan, the Apple GPU
generation (it selects lane or per-row kernels) and the MLX, mlx-lm and TensorFold versions. Persisted snapshots
also carry the runtime identity, a hash of every file under `src/tensorfold`, so a source change outside the
declared dependencies still misses.

See [the family guide](../../../docs/recipes/adding-a-family.md) for arithmetic, state and verification
requirements. A multi-row kernel must match its own serial row before it can verify drafts.
