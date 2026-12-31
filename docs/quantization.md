# Quantized checkpoints

What weight formats the server reads, how it treats checkpoints with mixed precision, and how to plan an NVFP4 export of Gemma 4
E4B. ProviderOne serves the precision that a checkpoint stores. It never converts weights while loading.

```bash
providerone info ./model-8bit
providerone serve ./model-8bit
```

[Supported models and formats](fork-reference.md#supported-models-and-formats) lists what each family reads: affine (MLX), EXL3,
NVFP4, FP8 and GGUF. Every other combination is refused before the weights load. To choose the arithmetic for stored weights, see
[`--precision`](fork-reference.md#drafts-parallelism-and-precision).

## Affine checkpoints of the dense Qwen family

Qwen3.5 and Qwen3.8 dense models are read from MLX safetensors with 2, 3, 4, 5, 6 or 8 bits and groups of 32, 64 or 128, also
mixed by layer. Packed words, scales and biases keep their stored precision. If you want 8-bit quality, choose an 8-bit checkpoint
that was made from the original model.

The common 4-bit layouts have their own fast kernels. The other widths use general kernels, which can be much slower. A higher bit
width promises neither speed nor quality.

The other affine readers take one layout: Flash Next 4-bit in groups of 32; GLM, Nemotron and Qwen3.6 4-bit in groups of 64.

## Mixed precision

- `quantization` in `config.json` is read before the older `quantization_config`.
- An entry for one module uses its own defaults: `{"bits": 8}` means affine 8-bit in groups of 64, also when the global group is
  128.
- `true` takes the global settings. `false` or an empty entry leaves the module unquantized, where the family supports that.
- Aliases that contradict each other, and packed shapes that do not match the declared width or group, are refused.
- Projections are computed together only when width, group, input size and data types agree; otherwise each runs alone.
- Several GPUs split at whole groups and packed words. The memory estimate counts the real packed sizes.
- Kept prompts belong to one checkpoint, precision and kernel version. A change of any of them starts with an empty cache.

The checks are in [`tests/test_cuda_affine.py`](../tests/test_cuda_affine.py): packed values, one row against many, drafted
against serial replies, prompts resumed from the cache, streams together, memory admission.

## Offline NVFP4 planning

`quantize plan` reads a local, original BF16 checkpoint of Gemma 4 E4B, or of Google's E4B assistant, and prints which tensors an
NVFP4 export would pack. It loads no model, downloads nothing and changes no weights:

```bash
providerone quantize plan ./gemma4-e4b-bf16
providerone quantize plan ./gemma4-e4b-assistant-bf16
```

The result is JSON with `plan-only` and `execution_implemented=false`: **the public tools do not convert the weights.** What the
server accepts as a finished export is in the [E4B recipe](recipes/gemma-4-e4b.md#nvfp4-weights).

The recipe of the plan is Local-Hessian W4A4: E2M1 weight codes, E4M3 scales for 16 values each, FP32 global scales, and
calibrated activation scales for each projection. Activation scales taken from the current batch are forbidden, because the result
would then depend on how many rows run together.

| Component | In the plan | Possible later, needs its own tests |
| --- | --- | --- |
| Active text attention and MLP projections | Calibrated NVFP4 W4A4 | FP8 or BF16 where quality needs it |
| Token embeddings and the tied output head | BF16, shared | An FP8 table for both |
| Per-layer embedding tables and their computation | BF16 | FP8 tables |
| Vision and audio encoders and their projectors | Original precision | Calibration with images and sound |
| Norms, scalars, rotary computation, KV | Original precision | - |
| The assistant's 22 ordinary core projections | NVFP4 | Calibration with the target model's states; its ordered vocabulary head needs an adapter |

- For E4B the plan estimates about 10.4 GB instead of the checkpoint's approximately 16 GB. The estimate leaves out padding, the
  allocator's reserve, the calibration's peak and metadata.
- Tensors that the architecture stores but does not run are listed apart.
- The plan records the identities of headers and configuration. It does not check the weight bytes, the calibration or the quality
  of an export.
- A quantized target has its own output distribution. Exact drafting preserves that one, not the distribution of the BF16
  original. Keep the original as the reference, and write exports to another directory.

FP8 embedding tables (row64, a ProviderOne format that is not MXFP8) and the calibration of the assistant exist as components with
CPU tests. `serve` does not use them.
