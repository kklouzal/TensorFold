# Recipe book

Each family page describes its supported checkpoint, kernels and operating limits.

| Family | Recipe |
| --- | --- |
| Nemotron 3.5 Lightning | [CUDA](nemotron-3.5.md) |
| Qwen3.8-27B | [CUDA and quantization](qwen3.8-27b.md) |
| Qwen3.8 Flash Next | [CUDA](qwen3.8-flash-next.md), [CUDA images](flash-next-vision.md) |
| GLM-5.3-Flash | [Two-rank CUDA](glm-5.3-flash.md) |
| Gemma 4 26B-A4B | [GB10 ModelOpt NVFP4/BF16 and the deployed AEON CT NVFP4 replacement](gemma-4-26b-modelopt.md); [CUDA affine and V100](gemma-4.md) |
| Gemma 4 31B | [Dense NVFP4-AWQ development record, not serving-qualified](gemma-4-31b.md) |
| Gemma 4 E2B | [Historical CUDA BF16/DFlash2 correctness baseline, retained rollback](gemma-4-e2b.md) |
| Gemma 4 E4B | [Historical mixed NVFP4/BF16 deployment, retained rollback](gemma-4-e4b.md) |
| DeepSeek-V4.1-Flash | [Eight V100s, TP8/ETP4 x EP2, GGUF (ISTA or upstream llama.cpp layout) + host-RAM Engram](deepseek-v41-v100.md) |
| Qwen3.6-35B-A3B | [One-GPU CUDA](qwen3.6-moe.md) |

## Capability floor

Quoted from the family pages, not measured per card.

| Engine | Floor |
| --- | --- |
| CUDA, other families | Compute capability 8.9 or newer: Ada RTX 40, Hopper, and Blackwell cards (RTX 50, RTX PRO 6000, DGX Spark GB10). RTX 30 (8.6) is not supported yet. |
| Flash Next, CUDA | The maintained modern path targets sm_120 and sm_121: DGX Spark GB10, RTX 50, RTX PRO 6000. The separate [V100 SM70 GGUF source candidate](../../deploy/v100/history/sc117-qualification-2026-10.md#current-v6-source-candidate) uses the selected source-built CUDA 12.9 envelope; actual v6 V100 model, quality and performance qualification remains pending. This does not provide general Volta support for other quantized/native NVFP4 routes. |

[CUDA experts backed by system RAM](ram-experts.md) (`--vram-experts`) describes Flash Next's bounded GPU expert cache.

Contributor guides cover [adding a CUDA family](adding-a-cuda-family.md) and [CUDA implementation rules](cuda.md).
[EXL3 weights](exl3.md) and [universal EXL3 experts](exl3-universal-experts.md) describe the shared EXL3
module every CUDA family can read: any codebook, any width per tensor, one grouped launch per MoE projection.

## The contract

Greedy drafted output must equal the same engine's serial output (DeepSeek-V4.1 on V100 is an
[exception](../api.md#reproducibility-on-deepseek-v41-cuda) with its own quality gate). CUDA DFlash
with sampling uses rejection sampling for supported families. A fixed seed and
profile reproduces the drafted request under supported batching and prefix
reuse. The sampled serial and drafted tokens may differ. Native MTP follows
the family recipe's sampling contract. Rollback restores the state of the
accepted path, including draft-head state.

Prompt reuse requires an exact matching rendered prefix and compatible model,
cache and execution identity. A template that rewrites earlier messages can
invalidate reuse.

## Measurements

`tools/bench_openai.py` contains public fixtures: a raw Fibonacci-function prompt and a chat prompt asking
how matrix multiplication uses a GPU. The chat fixture disables thinking. After starting a server with
`--name bench`, run from the repository root:

```bash
python3 tools/bench_openai.py http://127.0.0.1:8080 bench \
  --tokens 64 --reps 5 --temperatures 1.0,0 --output bench.json
```

The client warms each cell, uses seeds 1234 through 1238, and reports the median decode rate after the
first token. Sampled cells use temperature 1, top-k 20 and top-p 0.95. The client sends `ignore_eos: true`;
the GLM, Qwen3.8-27B, Qwen3.6, Flash Next and Nemotron CUDA engines honor it.
It measures throughput; it does not itself prove token equality. Record checkpoint and tokenizer revisions,
runtime versions, backend, rank count, launch command and output hashes with a result. Validate drafted output under the family
sampling contract.

For concurrent workloads, compare concurrent and solo requests according to
the family recipe's contract. Long-context and memory measurements need a
public prompt fixture and its rendered-token count. Record cold, resumed and
post-restart requests separately.

The upstream 0.3.5 notes did not record decode, prefill, concurrency, or peak-memory results.
For this fork, see [benchmarking](../benchmarking.md) and [validation evidence](../records/optimization-validation.md).

## Kernel checks

Use exact equality for serial versus multi-row kernels and committed caches. Use a separate trusted
forward for model-quality checks; agreement with one's own serial implementation does not establish
model fidelity. Include real head dimensions, sparse-attention boundaries, partial keeps and concurrent
streams at different lengths. After changing a kernel or runtime, regenerate serial references.

Measure dependent operations and complete requests. Independent microbenchmarks can hide launch cost,
weight-cache effects and lost overlap with other work.

## Python fork qualification

This fork tracks upstream's `python-0.6` history. Upstream release measurements
retained in recipes describe their original source, platform, checkpoint and
precision; they are not measurements of the integrated fork. Selected fork
results and required comparison methods are recorded in
[optimization validation](../records/optimization-validation.md). New kernel, cadence,
cache, graph and prefill alternatives require actual affected-target correctness
and complete-workload comparison before promotion.

## Historical Apple Silicon results

The pre-removal source contains the former
[MLX family guide](https://github.com/kklouzal/TensorFold/blob/ffc4fa7f6c3def9d8e046078994a702a37f8a5bd/docs/recipes/adding-a-family.md),
[DeepSeek-V4-Flash recipe](README.md), and
[Ternary Bonsai 2 recipe](README.md).
