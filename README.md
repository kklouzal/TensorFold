# TensorFold

**Serve local language models on Apple Silicon and NVIDIA GPUs through an
OpenAI-compatible API.**

TensorFold pairs model-specific kernels with speculative decoding and prefix
reuse. Select a recipe for your checkpoint to see which features it supports,
including tool calls, reasoning, vision, RAM-backed expert caching, and
RotorQuant KV storage.

[Quickstart](#apple-silicon-and-source-installation) ·
[NVIDIA deployment](#build-and-run-the-nvidia-container) ·
[Model recipes](docs/recipes/README.md) ·
[API reference](docs/api.md) ·
[Measured performance](#measured-performance-and-tested-hardware)

## Start here

| Your setup | Where to start |
| --- | --- |
| **Apple Silicon** | [Install the MLX backend](#apple-silicon-and-source-installation) and send a first request |
| **NVIDIA GPU** | [Choose a build and deployment guide](#build-and-run-the-nvidia-container) for your GPU and host architecture |
| **Already running a server** | [Connect an API client](docs/api.md) or check the [installation runbook](RUNBOOK.md#check-the-endpoint) |
| **Evaluating a model or format** | [Check supported models and formats](#supported-models-and-formats) |

## Apple Silicon and source installation

Use CPython 3.15.2 and a platform compiler for the native file-owner extension.
See the [platform reference](docs/fork-reference.md#platforms-and-runtime) for
the pinned MLX versions and qualification notes.

```bash
python3.15 -m venv .venv
. .venv/bin/activate
python -m pip install 'git+https://github.com/kklouzal/TensorFold.git@python-0.6'
tensorfold models
```

Choose a checkpoint that fits your Mac. This example serves
[Nemotron 3.5 Lightning](docs/recipes/nemotron-3.5.md) with its included MTP head.
The [model card](https://huggingface.co/TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit)
lists 17.78 GB of weights. The server also needs memory for execution and KV cache.

```bash
tensorfold serve TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit \
  --name local-model --host 127.0.0.1 --port 8080 --context 8192
```

Once the server is ready, send a request from another terminal:

```bash
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-model","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":128}'
```

The client base URL is `http://127.0.0.1:8080/v1`. See the [runbook](RUNBOOK.md)
for health checks and checkpoint downloads, or the [API reference](docs/api.md)
for streaming, authentication, and tool calls.

## Build and run the NVIDIA container

| Target | Build and launch guide |
| --- | --- |
| DGX Spark / GB10 ARM64 | [GB10 container and service](deploy/gb10/README.md) |
| Discrete NVIDIA GPU | [Discrete GPU Compose deployment](deploy/discrete-gpu/README.md) |
| V100 / SM70 on AMD64 | [V100 deployment](deploy/v100/README.md) and [source-built CUDA 12 foundation](deploy/v100/source-foundation.md) |

The modern CUDA path defaults to compute capability 8.9 or newer. Some
operators and checkpoints require newer hardware. V100 uses a separate
source-built stack. The [NVIDIA build walkthrough](docs/fork-reference.md#build-and-run-the-nvidia-container)
covers the pinned inputs, and the [CUDA recipe](docs/recipes/cuda.md) maps
checkpoint formats to their hardware requirements.

## Supported models and formats

The [recipe index](docs/recipes/README.md) lists checkpoint examples, backends,
drafting support, and device limits for DeepSeek, Gemma, Qwen, Nemotron, GLM,
and the other supported families. The [compatibility table](docs/fork-reference.md#supported-models-and-formats)
records the tested scope of specific combinations.

For service tuning, see [configuration and flags](docs/fork-reference.md#configuration),
[expert caching](docs/recipes/ram-experts.md),
[context sizing and RoPE](docs/fork-reference.md#context-rope-and-yarn),
[KV formats](docs/fork-reference.md#kv-cache-formats), and
[vision requirements](docs/vision.md).

## Measured performance and tested hardware

The matched DeepSeek-V4.1 W8 comparison on **eight 32 GiB V100s** at 185 W per
GPU used TP8/ETP4, RotorQuant Q4, 16 lanes, and a configured 1,048,576-token
context. Two visits per profile covered six greedy and sampled cells at C1,
C8, and C16, with cold 8,192-token prompts and 512-token replies.

| Metric | W8 versus stock |
| --- | ---: |
| Aggregate decode throughput | **+36.6%** |
| Aggregate prefill throughput | **+45.7%** |
| Standard teacher-forced scores | **7,167 identical** in each comparison |
| Sampled peak VRAM and fitted KV pages | **Unchanged** |

See the [verified 16-lane W8 profile](docs/recipes/deepseek-v41-v100.md#verified-16-lane-w8-profile)
for the source, runtime, confidence intervals, and validation scope. The
[measurement archive](docs/fork-reference.md#measured-performance-and-tested-hardware)
covers other hardware and historical deployments. New
[DeepSeek production comparisons](docs/benchmarking.md#deepseek-v41-production-matrix)
use 8,192-token prompts at C1, C2, C4, C8, C12, and C16 in greedy and sampled modes.

On this 12-cell workload, the W4 threshold improved aggregate decode by **3.54%**
and aggregate prefill by **4.98%** over W8, and W4 is now the installed setting
(the W8 container is retained for rollback). All four visits fit 114,443 KV pages,
matched the 7,167 teacher-forced scores, and recorded the same sampled peak
outside the target KV pool and window rings.
[W4 measurements](docs/recipes/deepseek-v41-v100.md#measured-w4-threshold)

Cheaper drafted rounds (batched draft head, expert-major draft experts, verify run-ahead) let drafting run through
five concurrent requests: on the same 12-cell matrix, aggregate decode rose **8.0%** at ETP4, **7.2%** at ETP2 and
**7.6%** at ETP1 over W4, with prefill up 2.3-2.8% and unchanged KV pages.
[Drafted-round measurements](docs/recipes/deepseek-v41-v100.md#faster-drafted-rounds-and-w6-drafting-2026-12-03)
That build slowed staggered tool-calling agent sessions at long context, which the matrix does not exercise. The
fix drafts cached resumes from a restarted window and sizes prompt groups from drafted rounds' device time. Against
the previous deployment, it measured +7.6% aggregate decode and +1.5% prefill on the matrix, with no undrafted
replies in the new [agent-session replay](docs/benchmarking.md#agent-session-replay). Scores were unchanged.
[Regression and fix](docs/recipes/deepseek-v41-v100.md#agent-session-regression-and-fix-2026-12-04)
DSpark verify graphs now share one capture pool, which returned 272 MiB per GPU to the KV cache: **119,685 pages,
+4.6%**, at matrix and agent-replay parity with identical scores. One depth table, `5,3,3,3,2`, now serves ETP4,
ETP2, and ETP1. [Shared verify pool](docs/recipes/deepseek-v41-v100.md#shared-verify-capture-pool-2026-12-04)
Fusing the decode path's small PyTorch kernels and fixing a cuBLAS indexer product that ran on a single thread
block raised aggregate decode a further **6.2%**: +4.7% and +1.4% in two A B B A steps, with identical scores.
[Fewer kernel launches](docs/recipes/deepseek-v41-v100.md#fewer-kernel-launches-per-decode-step-2026-12-04)
DSpark verify graphs are now also captured at the decode indexer's 32,768-position class, so verify frames
within 32,768 positions no longer score the full 1M context. A screening run with both the 8,192- and
32,768-position classes measured 1.012x decode (1.009-1.015) on the 8,192-token matrix. The 8,192 class was then
dropped: those rows all pass position 8,192, so it added no measured gain for about 100 MiB of capture memory.
The verify-capture allowance grows from 568 to 688 MiB per GPU at a 1M context (116,871 KV pages, -1.9%). With
faster router-gate, dense-projection and mHC-transition kernels for frames of 9 or more rows, aggregate decode rose
**2.0%** (1.012-1.029) over the previous deployment at ETP4. Prefill was unchanged and there were no cell
regressions. Teacher-forced scores were equal or better (prefill nll -0.0009, decode -0.0023). Against verify classes
alone, the kernels added 1.1%.
[Verify index classes](docs/recipes/deepseek-v41-v100.md#verify-graphs-per-index-class-2026-12-04),
[decode kernels from 9 rows](docs/recipes/deepseek-v41-v100.md#router-gate-dense-rows-and-mhc-kernels-from-9-rows-2026-12-04)
Drafting now runs through eight concurrent requests (depths `5,3,3,3,2,3,3,3`). The shared expert runs on a forked
stream beside the routed experts, acceptance and sampling between verify replays are fused, and ordinary decode
sums take the low-latency all-reduce up to 16 rows (11 at ETP1). Over the previous deployment, aggregate decode rose **2.1%**
(1.018-1.024) at ETP4 and **1.2%** at ETP2, with no cell regressions and prefill unchanged. C6 and C7 rose 5-8%.
The wider drafting costs 4.3% of the KV pages (111,860 per GPU), including 52 MiB per GPU returned by compact Q8_0
scales and BF16 compressor coefficients; this trade was approved by the user. Prefill teacher-forced scores were
equivalent and decode was inconclusive (+0.0024 nll). A reply decoding while another request's prompt runs now
waits at most about 160 ms per prompt-layer group (was 175 ms).
[Drafting through C8](docs/recipes/deepseek-v41-v100.md#drafting-through-c8-and-decode-overlap-2026-12-05)
Decode index kernels now keep more SMs busy, with bit-identical selections: aggregate decode rose a further **1.1%** at ETP4, with no cell regressions. [Index pipeline](docs/recipes/deepseek-v41-v100.md#index-pipeline-occupancy-2026-12-05)
Fewer launches per attention layer and a rank-local index top-k (both bit-exact) made decode rounds 1-2% faster at C1, C2 and C8, and 1.0-1.2% faster on long-context agent sessions (40K-175K). [Results](docs/recipes/deepseek-v41-v100.md#serving-results-attention-layer-fusion-and-rank-local-top-k-2026-12-05)
Prefill routed experts no longer transcode every routed expert's GGUF rows per forward for chunks up to 2,112 rows
(and never for IQ1_M gate|up): the lattice GEMMs decode the GGUF bytes in their load stage, bit-identically. In a
single-V100 layer microbenchmark summed over the 40 layers, rank-0 routed-expert time fell 32% at 512 rows, 23% at
1,024 and 15% at 2,048, and 1.8% at 8,192; the expert workspace shrinks from 540 to 360 MiB per GPU at ETP4. Serving
(ETP4, A B B A): KV pool **+3.1%** (111,860 -> 115,329 pages), agent-turn time to first token 8-10% lower, 8K matrix
neutral, outputs identical. [Prefill experts without transcode](docs/recipes/deepseek-v41-v100.md#prefill-experts-without-a-per-call-transcode-2026-12-05)
DSpark draft attention banks now stay FP16 and run on a tensor-core GEMM with FP32 chunk sums, which is more
accurate than the former FP32 sgemm against FP64. This frees about 119 MiB per GPU: KV pool **+2.5%**, aggregate
decode **+0.6%**, identical greedy outputs and unchanged acceptance. [DSpark FP16 banks](docs/recipes/deepseek-v41-v100.md#dspark-attention-banks-kept-fp16-2026-12-05)

A separate TP4/PP2 ETP2 experiment saved **540 MiB per GPU** by sharing expert
workspace banks at the same KV capacity. Ordinary quality scores matched
exactly, and the timing comparison found no established change.
[Shared expert bank measurements](docs/optimization-validation.md#deepseek-v41-pp2-etp2-shared-expert-banks)

## Development governance and repository status

The maintained fork follows the `python-0.6` branch of
[upstream TensorFold](https://github.com/ashhart/TensorFold). Start with
[CONTRIBUTING.md](CONTRIBUTING.md) and [repository instructions](AGENTS.md).
The [documentation index](docs/README.md) links the
[ProviderOne design](ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md),
[implementation status](docs/providerone/implementation-status.md), and
[adaptive V100 evidence](docs/fork-reference.md#v100-sm70-adaptive-development-status).

## License and contributors

TensorFold is Apache-2.0 from 0.6.0. See [LICENSE](LICENSE), [NOTICE](NOTICE),
the [third-party notices](THIRD_PARTY_NOTICES.md), and the
[historical MIT notice](LICENSES/MIT.txt). Checkpoints and draft models are
subject to their own license terms.

Thanks to the [TensorFold contributors](docs/fork-reference.md#contributors).
