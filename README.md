# TensorFold

**Serve local language models on Linux with NVIDIA GPUs through an
OpenAI-compatible API.**

TensorFold pairs model-specific kernels with speculative decoding and prefix
reuse. Each supported model has its own recipe, which says what works on which
hardware: tool calls, reasoning, vision, RAM-backed expert caching, compressed
KV storage, several GPUs.

[Quickstart](#build-and-run-the-nvidia-container) ·
[Model recipes](docs/recipes/README.md) ·
[API reference](docs/api.md) ·
[Measured performance](#measured-performance-and-tested-hardware) ·
[**Developing TensorFold**](#developing-tensorfold)

## Start here

| You want to | Where to start |
| --- | --- |
| **Run a model on an NVIDIA GPU** | [Choose a build and deployment guide](#build-and-run-the-nvidia-container) for your GPU and host |
| **Run DeepSeek-V4.1 on eight V100s** | [Scripts and settings](deploy/v100/ds41/README.md), then the [recipe](docs/recipes/deepseek-v41-v100.md) |
| **Connect a client to a running server** | [API reference](docs/api.md), [installation runbook](RUNBOOK.md#check-the-endpoint) |
| **Check whether a model or format works** | [Supported models and formats](#supported-models-and-formats) |
| **Change the code** | [Developing TensorFold](#developing-tensorfold) |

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

### Required host settings for DeepSeek-V4.1 on V100

DeepSeek-V4.1 pins about 230 GiB of host memory with the current settings: the Engram table (103 GiB) and the host prefix
tier (`--prefix-host-bytes`, 128 GiB). With the kernel defaults, proactive memory compaction and automatic NUMA balancing keep trying
to move these pinned pages. Every attempt fails, and each one sends TLB-flush interrupts to every rank process. On the
8x V100 host this added up to about 21 CPU-hours of `kcompactd` time in 58 hours and 13 billion failed page migrations.
Set the following before you start the container, and persist them in `/etc/sysctl.d/`:

```
vm.compaction_proactiveness = 0
kernel.numa_balancing = 0
```

Proactive compaction is off, so free memory fragments across container restarts. Compact once immediately before starting the container, after any previous one has exited (`sudo sysctl vm.compact_memory=1`, about 50 s). Without it, pinning the host prefix tier at startup slowed from 28 s to 147 s, and production KV restores grew from 77 s to 270 s over four restarts.

Measured over 45 minutes of serving, `kcompactd` used 90% less CPU, failed migrations fell from about 63,000/s to
14,000/s, and TLB shootdowns fell by 73%. The launcher already pins each rank and its memory to its GPU's NUMA node, so
NUMA balancing has no work to do. The effect on serving latency was not measured separately.

## Supported models and formats

The most work goes into these lanes:

| Model | Hardware | Status on 2026-12-25 | Recipe |
| --- | --- | --- | --- |
| DeepSeek-V4.1-Flash (1214 and 1017), GGUF, DSpark drafter, images | eight V100 32 GB | in daily use with the 1214 checkpoint; all current tuning | [recipe](docs/recipes/deepseek-v41-v100.md) |
| Gemma 4 26B-A4B, NVFP4, DFlash drafter, images and video | eight V100 32 GB; GB10 | served on both; V100 work paused since 2026-12-20 | [recipe](docs/recipes/gemma-4.md) |
| Qwen3.8 Flash Next (SC117), GGUF, MTP drafter | eight V100 32 GB | tuned in November 2026, paused | [recipe](docs/recipes/qwen3.8-flash-next.md) |

The [recipe index](docs/recipes/README.md) lists all families: DeepSeek, Gemma, Qwen, Nemotron, GLM and others. The
[compatibility table](docs/fork-reference.md#supported-models-and-formats) records what was tested for each combination. CUDA
loaders read compatible MLX-affine checkpoint files.

For service tuning, see [configuration and flags](docs/fork-reference.md#configuration),
[expert caching](docs/recipes/ram-experts.md),
[context sizing and RoPE](docs/fork-reference.md#context-rope-and-yarn),
[KV formats](docs/fork-reference.md#kv-cache-formats), and
[vision requirements](docs/vision.md).

What all lanes on eight V100s share:

- **Chats survive a restart** with `--kv-persist-dir DIR`: a graceful stop writes the kept conversations to disk, the next start
  reads them back ([flags](docs/fork-reference.md#configuration)).
- **Images** with `--vision` on DeepSeek-V4.1 and Gemma 4. The server refuses inputs above fixed limits for time, bytes and pixels
  ([DeepSeek](docs/recipes/deepseek-v41-v100.md#image-input---vision), [Gemma](docs/recipes/gemma-4.md#eight-v100s-tp8etp4)).
- **Prompt formats are part of the server.** DeepSeek-V4.1 uses [its own renderer](docs/recipes/deepseek-v41-v100.md#the-prompt).
  Gemma 4 should be started with
  [`gemma4-chat-template-tensorfold-20261218.jinja`](deploy/gb10/gemma4-chat-template-tensorfold-20261218.jinja)
  ([what it changes](docs/records/gemma4-cuda-validation.md#chat-template-tensorfold-20261218)).
- **Strict tools and JSON schemas** are enforced while the model writes ([API](docs/api.md#strict-function-tools)).
- **Seeds:** a request with `seed` is reproducible for one server configuration within the engine's
  [determinism scope](docs/api.md#request-fields); one without it draws a fresh seed. On DeepSeek-V4.1 that scope is the same
  request alone on the same running server with the same cache state. Requests that run together can change tokens, greedy ones
  included ([reproducibility](docs/api.md#reproducibility-on-deepseek-v41-cuda)).

## Measured performance and tested hardware

**DeepSeek-V4.1-Flash 1214 on eight V100-SXM2-32GB** (NVLink, 200 W each), TP8/ETP4, RotorQuant KV, 1,048,576-token context:

| Requests at once | 1 | 2 | 4 | 6 | 8 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Time of one decode round, ms | 11.6 | 12.5 | 16.5 | 21.3 | 23.2 | 31.0 |
| Tokens/s of all requests, sampled | 490 | 460 | 680 | 780 | 910 | 1,020 |
| Tokens/s of all requests, greedy | 420 | 560 | 790 | 920 | 1,020 | 1,110 |

| One prompt alone, tokens | 4K | 30K | 90K |
| --- | ---: | ---: | ---: |
| Prompt tokens/s | 6,560 | 9,900 | 10,110 |

- Decode: 2026-12-24, 8K-token prompts, one text set, 12 s of steady decoding for each value, mean of two servers
  (`eef2e297`, whose decode code the release `9fcee292` uses). Prompts: `9fcee292`'s release test.
- **Tokens/s depend on the text**, because drafts are accepted more or less often: with other texts one request ran at 295 to 490. Compare
  versions by the time of a round, never by tokens/s of different replies ([why](docs/testing-methodology.md#5-decode-speed)).
- The KV pool holds 161,045 pages: 10.3 million tokens over all conversations.

How it got there, and results of other models and hardware: [performance and status history](docs/performance-history.md),
[measurement archive](docs/records/measurement-archive.md#measured-performance-and-tested-hardware),
[comparison method](docs/benchmarking.md#deepseek-v41-production-matrix).

### Current DeepSeek-V4.1 deployment

[`deploy/v100/ds41/serve.sh`](deploy/v100/ds41/serve.sh) starts a server with the settings in use. No tuning variables are needed: the code's
defaults are the measured ones, and the startup log prints them.

- TP8 for attention and dense layers, ETP4 for the experts. ETP1 and ETP2 work but are not tuned further.
- Up to 16 requests at once, each up to 1,048,576 tokens, as long as the KV pool has room.
- Drafting with DSpark up to 12 streams. Five drafts for each stream; the most promising ones share the round's rows
  ([rows by confidence](docs/records/deepseek-v41-v100-diary.md#rows-by-confidence-2026-12-22)). Text that a reply copies is drafted from
  its own request.
- KV: long-term pages in RotorQuant 4-bit, the last 128 rows of each layer in
  [8-bit](docs/recipes/deepseek-v41-v100.md#the-sliding-windows-rows).
- Prompts pass the upper 20 layers only where a later step reads the result
  ([prompt rows](docs/records/deepseek-v41-v100-diary.md#prompt-rows-of-the-decoder-layers-2026-12-24)).
- Idle chats move to host memory (128 GiB) and to disk on a stop.
- The host needs the [required settings](#required-host-settings-for-deepseek-v41-on-v100).

## Developing TensorFold

**New here? Start with the [developer guide](docs/development/README.md).** It has the setup, a first day, and what you can do without eight V100s.

| Question | Page |
| --- | --- |
| How does it work, and where is the code for X? | [Architecture guide](docs/development/architecture.md) |
| How do I prove that my change breaks nothing? | [**Testing methodology**](docs/testing-methodology.md) |
| Which tools run the checks? | [`tools/ds41_checks`](tools/ds41_checks/README.md) |
| Has my idea been tried? | [Since the 1214 checkpoint](docs/development/experiments.md), [before it](docs/development/experiments-before-1214.md) |
| How do I make a kernel faster on this hardware? | [Performance engineering](docs/development/performance-engineering.md) |
| What is decided, what is open? | [Goals, decisions and open work](docs/development/roadmap.md) |
| How do I build, release and roll back? | [Release guide](docs/development/releasing.md) |
| How do I contribute? | [CONTRIBUTING.md](CONTRIBUTING.md) |

### How regressions are kept out

There is no automatic test run on GitHub, so every author runs these checks and reports them. In short:

1. **Write the pass rule before the run.** What is compared, which limit, what happens on a miss.
2. **Correctness first.** CPU tests against the base commit, GPU tests of each changed kernel against an independent reference, then
   a real server with known answers.
3. **Quality has a gate.** The new version must predict 169,390 tokens of fixed public text as well as the version in use: the loss may
   grow by less than 0.002 a token at the upper end of a 95 % interval. Every release is also compared with the first one, so that small losses
   cannot add up unseen.
4. **Speed is decided inside a server**, not by a kernel timed alone. Variants take turns in one process, with an unchanged copy
   as control. Five merged attention kernels won or tied alone and lost in the server.
5. **Look at every case, not at the average:** 1 to 16 streams, short and long chats, prompts beside replies, the longest gap between tokens,
   KV memory.
6. **Write down what failed** and remove it from the code.

The [testing methodology](docs/testing-methodology.md) has the commands, the limits and the mistakes already made.

### Development governance and repository status

The maintained fork follows the `python-0.6` branch of
[upstream TensorFold](https://github.com/ashhart/TensorFold). Start with
[CONTRIBUTING.md](CONTRIBUTING.md) and [repository instructions](AGENTS.md).
The [documentation index](docs/README.md) links the
[ProviderOne design](ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md),
[implementation status](docs/providerone/implementation-status.md), and
[adaptive V100 evidence](docs/records/v100-adaptive-development-status.md#v100-sm70-adaptive-development-status).

## License and contributors

TensorFold is Apache-2.0 from 0.6.0. See [LICENSE](LICENSE), [NOTICE](NOTICE),
the [third-party notices](THIRD_PARTY_NOTICES.md), and the
[historical MIT notice](LICENSES/MIT.txt). Checkpoints and draft models are
subject to their own license terms.

Thanks to the [TensorFold contributors](docs/fork-reference.md#contributors).
