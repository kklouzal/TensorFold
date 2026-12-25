# Contracts of single parts

What one part of the code guarantees, what it expects from its callers, and what a change must keep. Read the page of a part before you change it.
The map of the whole engine is the [architecture guide](../development/architecture.md).

## Prefix caches and chat memory

| Page | Part | Used by |
| --- | --- | --- |
| [Kept-point prefix cache](deepseek-v41-prefix-cache.md) | how kept points are found, valued and dropped, in GPU and host memory | DeepSeek-V4.1 on V100 |
| [Gemma shared-prefix cache](gemma-shared-prefix-cache.md) | prefixes that several requests share | Gemma 4 |
| [Compact unique indexer state](compact-indexer.md) | the attention index's keys, each stored once over eight GPUs | Flash Next on V100 |

## CUDA kernels and engines

| Page | Part | Used by |
| --- | --- | --- |
| [Shared CUDA kernels](cuda-kernel-contracts.md) | streams, scratch memory and inputs of the kernels in `cuda/kernels/` | all newer GPUs |
| [B16 linear and prompt kernels](cuda-b16-contracts.md) | FP16 and BF16 matrix products | Qwen |
| [FP8 prompts](cuda-fp8-prefill-contracts.md) | when a prompt may use FP8 | Qwen3.5 family |
| [Flash Next ownership](cuda-flashnext-lifecycle.md) | who frees what, and when | Flash Next |
| [Nemotron sampling](cuda-nemotron-sampling.md) | the keyed sampler | Nemotron |

## Flash Next on V100

| Page | Part |
| --- | --- |
| [Position profiles](position-profiles.md) | RoPE and YaRN limits of target and drafter |
| [Execution profiles](execution-profile-manifest.md) | measured settings bound to exact inputs |
| [Software NVFP4](sm70-nvfp4.md) | NVFP4 weights on a GPU without FP4 or FP8 units |
| [Vision](sm70-vision.md) and its [CPU media frontend](sm70-media-frontend.md) | images and video with fixed limits |
| [Software binding](sm70-software-binding.md) | the running process checked against its source-built foundation |

## Loading, files and tools

| Page | Part |
| --- | --- |
| [Indexed checkpoint startup](cuda-indexed-header-startup.md) | checks of Safetensors shards before loading |
| [Packed expert cache](packed-expert-cache.md) | packed expert weights kept on disk between starts |
| [Descriptor ownership](fd-ownership.md) | file descriptors that cannot leak or close twice |
| [Toolkit state file](cuda-managed-state-io.md) | the reader of the managed CUDA toolkit's state |
| [GB10 controller](gb10-controller-io.md) and [progress file](gb10-progress-io.md) | file handling of two operations tools |
