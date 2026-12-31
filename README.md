# ProviderOne

**Serve local language models on Linux with NVIDIA GPUs through an
OpenAI-compatible API.**

ProviderOne pairs model-specific kernels with speculative decoding and prefix
reuse. Each supported model has its own recipe, which says what works on which
hardware: tool calls, reasoning, vision, RAM-backed expert caching, compressed
KV storage, several GPUs.

[Quickstart](#build-and-run-the-nvidia-container) ·
[Model recipes](docs/recipes/README.md) ·
[API reference](docs/api.md) ·
[Measured performance](#measured-performance-and-tested-hardware) ·
[**Developing ProviderOne**](#developing-providerone)

## Start here

| You want to | Where to start |
| --- | --- |
| **Run a model on an NVIDIA GPU** | [Choose a build and deployment guide](#build-and-run-the-nvidia-container) for your GPU and host |
| **Run DeepSeek-V4.1 on eight V100s** | [Host settings](#required-host-settings-for-deepseek-v41-on-v100), [scripts](deploy/v100/ds41/README.md), then the [recipe](docs/recipes/deepseek-v41-v100.md) |
| **Connect a client to a running server** | [API reference](docs/api.md), [installation runbook](RUNBOOK.md#check-the-endpoint) |
| **Check whether a model or format works** | [Supported models and formats](#supported-models-and-formats) |
| **Change the code** | [Developing ProviderOne](#developing-providerone) |
| **Find any other page** | [Documentation index](docs/README.md) |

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
- **Embeddings and reranking** beside DeepSeek-V4.1 and Gemma 4: EmbeddingGemma 2 (text, images, sounds, videos) at
  `/v1/embeddings` and Qwen3-Reranker at `/v1/rerank`, split over the same GPUs, in the pauses of the main model.
  `--embedding-model --rerank-model` without a path download both once ([recipe](docs/recipes/embedding-and-reranking.md)).
- **Prompt formats are part of the server.** DeepSeek-V4.1 uses [its own renderer](docs/recipes/deepseek-v41-v100.md#the-prompt).
  Gemma 4 should be started with
  [`gemma4-chat-template-providerone-20261218.jinja`](deploy/gb10/gemma4-chat-template-providerone-20261218.jinja)
  ([what it changes](docs/records/gemma4-cuda-validation.md#chat-template-providerone-20261218)).
- **Strict tools and JSON schemas** are enforced while the model writes ([API](docs/api.md#strict-function-tools)).
- **Seeds:** a request with `seed` is reproducible for one server configuration within the engine's
  [determinism scope](docs/api.md#request-fields); one without it draws a fresh seed. On DeepSeek-V4.1 that scope is the same
  request alone on the same running server with the same cache state. Requests that run together can change tokens, greedy ones
  included ([reproducibility](docs/api.md#reproducibility-on-deepseek-v41-cuda)).

## Measured performance and tested hardware

**DeepSeek-V4.1-Flash 1214 on eight V100-SXM2-32GB** (NVLink, 200 W each), TP8/ETP4, RotorQuant KV, 1,048,576-token context:

| Requests at once | 1 | 2 | 4 | 8 | 12 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt tokens/s, 4K tokens each | 7,340 | 7,130 | 6,860 | 6,960 | 6,870 | 6,750 |
| 8K | 9,410 | 9,240 | 8,670 | 8,840 | 8,770 | 8,670 |
| 16K | 10,450 | 10,290 | 9,850 | 9,810 | 9,750 | 9,620 |
| 64K | 11,150 | 10,770 | 10,400 | 10,500 | - | - |
| 128K | 10,680 | 10,580 | 10,230 | - | - | - |
| Reply tokens/s of all requests, 8K prompts, greedy | 240 | 430 | 670 | 780 | 910 | 920 |
| the same, sampled | 270 | 450 | 630 | 790 | 870 | 920 |
| Time of one decode round, short chats, ms | 10.8 | 12.5 | 15.1 | - | - | - |

- Measured 2026-12-31 (`5fbdd313`) with the embedding model and the reranker loaded: requests sent together, prompts of project documentation and source
  code, 512 reply tokens each. Prompt speed is all prompt tokens over the time to the last first token, the mean of greedy and sampled.
  Reply speed starts when every prompt is done. Round time: ordinary questions, sampled.
- **Tokens/s depend on the text**, because drafts are accepted more or less often: with other texts one request ran at 420 to 490. Compare
  versions by the time of a round, never by tokens/s of different replies ([why](docs/testing-methodology.md#5-decode-speed)).
- Up to twelve requests draft; from 13 on a round writes one token a request.
- The KV pool holds 172,893 pages: 11.1 million tokens over all conversations. Without the two small models it is larger.

How it got there, and results of other models and hardware: [performance and status history](docs/records/performance-history.md),
[measurement archive](docs/records/measurement-archive.md),
[comparison method](docs/benchmarking.md#deepseek-v41-production-matrix).

### Current DeepSeek-V4.1 deployment

[`deploy/v100/ds41/serve.sh`](deploy/v100/ds41/serve.sh) starts a server with the settings in use. No tuning flags or
variables are needed: a launch that names only the model gets the same speed settings
([what is filled in](docs/recipes/deepseek-v41-v100.md#flags)), and the startup log prints them.

- TP8 for attention and dense layers, ETP4 for the experts. ETP1 and ETP2 work but are not tuned further.
- Up to 16 requests at once, each up to 1,048,576 tokens, as long as the KV pool has room.
- Drafting with DSpark up to 12 streams. Five drafts for each stream; the most promising ones share the round's rows
  ([rows by confidence](docs/records/deepseek-v41-v100-diary.md#rows-by-confidence-2026-12-22)). Text that a reply copies is drafted from
  its own request, up to 31 tokens at a time.
- KV: long-term pages in RotorQuant 4-bit, the last 128 rows of each layer in
  [8-bit](docs/recipes/deepseek-v41-v100.md#the-sliding-windows-rows).
- Prompts pass the upper 20 layers only where a later step reads the result
  ([prompt rows](docs/records/deepseek-v41-v100-diary.md#prompt-rows-of-the-decoder-layers-2026-12-24)).
- Idle chats move to host memory (128 GiB) and to disk on a stop.
- The host needs the [settings below](#required-host-settings-for-deepseek-v41-on-v100).

### Required host settings for DeepSeek-V4.1 on V100

A server pins about 230 GiB of host memory: the Engram table (103 GiB) and the host prefix tier (`--prefix-host-bytes`, 128 GiB). With the
kernel's defaults, memory compaction and automatic NUMA balancing keep trying to move these pages. Every attempt fails and interrupts
every rank. Set this before you start the container, and keep it in `/etc/sysctl.d/`:

```ini
vm.compaction_proactiveness = 0
kernel.numa_balancing = 0
```

Without proactive compaction, free memory breaks into small pieces from one container to the next. So compact it once before each start, after
the old container has ended:

```bash
sudo sysctl vm.compact_memory=1     # about 50 s
```

What it is worth, on the 8x V100 host:

| | Kernel defaults | With these settings |
| --- | ---: | ---: |
| CPU time of `kcompactd` | about 21 hours in 58 | 90% less, over 45 minutes of serving |
| Failed page migrations | about 63,000 a second | 14,000 a second |
| TLB shootdowns | | 73% fewer |

Without the compaction before a start, pinning the host tier slowed from 28 s to 147 s and restoring the saved chats from 77 s to 270 s
over four restarts. The launcher already binds each rank and its memory to its GPU's NUMA node, so NUMA balancing has nothing to do. The effect on
serving latency was not measured separately.

## Developing ProviderOne

**New here? Start with the [developer guide](docs/development/README.md).** It has the setup, a first day, and what you can do without eight V100s.

| Question | Page |
| --- | --- |
| How does it work, and where is the code for X? | [Architecture guide](docs/development/architecture.md) |
| How do I prove that my change breaks nothing? | [**Testing methodology**](docs/testing-methodology.md) |
| Which tools are there? | [`tools/`](tools/README.md); the release checks are in [`tools/ds41_checks`](tools/ds41_checks/README.md) |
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

- This fork follows the `python-0.6` branch of [upstream ProviderOne](https://github.com/ashhart/TensorFold); `python-0.6` is also its own main branch.
- [AGENTS.md](AGENTS.md) is the engineering policy for people and coding agents, [CONTRIBUTING.md](CONTRIBUTING.md) the way to a merged change.
- The long-term design is in the
  [ProviderOne documents](ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md). What the project aims at today, and what is
  settled, is in [goals, decisions and open work](docs/development/roadmap.md).
- Results of a date, for every model and machine, are in the [records](docs/records/README.md).

## License and contributors

ProviderOne is Apache-2.0 from 0.6.0. See [LICENSE](LICENSE), [NOTICE](NOTICE),
the [third-party notices](THIRD_PARTY_NOTICES.md), and the
[historical MIT notice](LICENSES/MIT.txt). Checkpoints and draft models are
subject to their own license terms.

Thanks to the [ProviderOne contributors](docs/fork-reference.md#contributors).
