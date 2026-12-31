# ProviderOne documentation

Pick by what you want to do. Pages in this folder, in `recipes/` and in `development/` describe the present. Dated evidence is kept apart, in
[`records/`](records/README.md).

## Run a model

| Question | Page |
| --- | --- |
| Does my model work on my GPU, and with which command? | [Recipes](recipes/README.md) |
| How do I build and start the container? | [GB10](../deploy/gb10/README.md), [discrete GPU](../deploy/discrete-gpu/README.md), [V100](../deploy/v100/README.md), [DeepSeek-V4.1 on eight V100s](../deploy/v100/ds41/README.md) |
| How do I check the server, and what do common errors mean? | [Runbook](../RUNBOOK.md) |
| What does each flag do? | [Reference](fork-reference.md#configuration) |
| Which KV format, which context length? | [KV formats](fork-reference.md#kv-cache-formats), [context and RoPE](fork-reference.md#context-rope-and-yarn) |
| My model does not fit into GPU memory | [Experts in host memory](recipes/ram-experts.md) |
| Which weight formats can be read? | [Quantized checkpoints](quantization.md), [checkpoint metadata and overrides](model-metadata.md) |
| How do I switch settings of Flash Next without a restart? | [Serving profiles](serving-profiles.md) |

## Use a running server

| Question | Page |
| --- | --- |
| Which requests, fields and errors are there? | [API reference](api.md) |
| How do I send images and video? | [Image input](vision.md) |
| How do I watch a server? | [Terminal dashboard](control.md) |

## Change ProviderOne

| Question | Page |
| --- | --- |
| Where do I start? | [**Developer guide**](development/README.md) and [CONTRIBUTING.md](../CONTRIBUTING.md) |
| How does it work? | [Architecture](development/architecture.md) |
| What must a part keep, whatever I change in it? | [Contracts of single parts](components/README.md) |
| How do I prove that nothing got worse? | [Testing methodology](testing-methodology.md), [benchmark guide](benchmarking.md) |
| Was my idea tried? | [Since the 1214 checkpoint](development/experiments.md), [before it](development/experiments-before-1214.md) |
| How do I make a kernel faster? | [Performance engineering](development/performance-engineering.md) |
| What is decided, what is open? | [Goals, decisions and open work](development/roadmap.md) |
| How do I release? | [Release guide](development/releasing.md) |
| How do I add a model family? | [Adding a CUDA family](recipes/adding-a-cuda-family.md) |
| Which tool does what? | [`tools/`](../tools/README.md) |

The [ProviderOne documents](../ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md) hold the long-term design: the design itself,
an [adaptivity review](../ProviderOne%20Implementation%20Docs/ProviderOne_Adaptivity_Review.md),
[parallelism research](../ProviderOne%20Implementation%20Docs/ProviderOne_V100_Parallelism_Research.md),
[memory and parallelism options for SC117](../ProviderOne%20Implementation%20Docs/SC117_Memory_and_Parallelism_Options.md) and
[experimental candidates](../ProviderOne%20Implementation%20Docs/Experimental_Optimization_Candidates.md).

## Look something up

| What | Where |
| --- | --- |
| What changed for users | [Changelog](../CHANGELOG.md) |
| Today's speed | [README](../README.md#measured-performance-and-tested-hardware) |
| How the speed got there | [Performance and status history](records/performance-history.md) |
| Measurements, trials and qualification of a date | [Records](records/README.md) |
| Licenses and origin of adopted code | [LICENSE](../LICENSE), [third-party notices](../THIRD_PARTY_NOTICES.md) |

## Where a new page belongs

- It tells a reader what to do or how something works today: in this folder, `recipes/` (one model) or `development/`.
- It says what one part of the code must always keep: `components/`.
- It has a date and will not be updated: `records/`, with one line in its [index](records/README.md). A result in JSON goes to `records/receipts/`.
- An idea that was tried gets a line in [experiments](development/experiments.md), also when it failed. That page is not optional.
