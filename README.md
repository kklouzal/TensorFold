# TensorFold fork

TensorFold serves language models on Apple Silicon and NVIDIA GPUs through an
OpenAI-compatible API. The fork adds pinned NVIDIA build workflows, RAM-backed
expert caching, optional RotorQuant KV storage, and bounded service admission.
Model-specific paths support speculative decoding, prompt reuse, tools, reasoning,
and vision.

The maintained branch of [kklouzal/TensorFold](https://github.com/kklouzal/TensorFold)
is `python-0.6`, following the Python line of
[upstream TensorFold](https://github.com/ashhart/TensorFold).

## Start here

| Task | Guide |
| --- | --- |
| Choose a checkpoint and understand its limits | [Model recipes](docs/recipes/README.md) |
| Get a server running and check its endpoint | [Installation runbook](RUNBOOK.md) |
| Configure a client | [API reference](docs/api.md) |
| Build or operate an NVIDIA service | [Deployment guides](#build-and-run-the-nvidia-container) |
| Reproduce performance and quality checks | [Benchmarking](docs/benchmarking.md) and [testing methodology](docs/testing-methodology.md) |
| Change the project | [Contributing](CONTRIBUTING.md) and [repository instructions](AGENTS.md) |

## Apple Silicon and source installation

Use CPython 3.15.2 and a platform compiler for the native file-owner extension.
The MLX version and qualification notes are in the [platform reference](docs/fork-reference.md#platforms-and-runtime).

```bash
git clone --branch python-0.6 https://github.com/kklouzal/TensorFold.git
cd TensorFold
python3.15 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
tensorfold models
```

Pick a checkpoint from the [model recipes](docs/recipes/README.md). For example,
this Apple Silicon setup uses Nemotron's included MTP head:

```bash
tensorfold info Vontra/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit
tensorfold serve Vontra/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit --name local-model
```

Use `pip install -e '.[grammar]'` for grammar-shaped replies, or consult the
[platform reference](docs/fork-reference.md#apple-silicon-and-source-installation)
for the media and SSD extras. The [runbook](RUNBOOK.md#check-the-endpoint) shows
how to verify the endpoint.

## Build and run the NVIDIA container

Choose the deployment guide for the GPU and host architecture. These guides name
the supported interpreter, pinned build inputs, driver checks, and model-specific
limits.

| Target | Guide |
| --- | --- |
| DGX Spark or other GB10 ARM64 host | [GB10 container and service](deploy/gb10/README.md) |
| Discrete NVIDIA GPU | [Discrete GPU Compose deployment](deploy/discrete-gpu/README.md) |
| V100 / SM70 on AMD64 | [V100 deployment](deploy/v100/README.md) and [source-built CUDA 12 foundation](deploy/v100/source-foundation.md) |

The modern CUDA path defaults to compute capability 8.9 or newer, with
additional requirements for some operators and checkpoints. V100 support uses
its own source-built stack. See the [NVIDIA build walkthrough](docs/fork-reference.md#build-and-run-the-nvidia-container)
for the build commands and the [CUDA recipes](docs/recipes/cuda.md) for format
and device limits. The container image requires a separately sourced checkpoint.

## Supported models and formats

The [recipe index](docs/recipes/README.md) links each family to its backend,
checkpoint layout, drafting support and operating limits. The
[full models and formats table](docs/fork-reference.md#supported-models-and-formats)
records the example checkpoints and qualification scope.

- [Configuration and flags](docs/fork-reference.md#configuration)
- [RAM-backed expert cache](docs/recipes/ram-experts.md)
- [Context, RoPE and YaRN](docs/fork-reference.md#context-rope-and-yarn)
- [KV cache formats](docs/fork-reference.md#kv-cache-formats)
- [API behavior](docs/api.md) and [media requirements](docs/vision.md)

## Measured performance and tested hardware

The [measurement reference](docs/fork-reference.md#measured-performance-and-tested-hardware)
retains the original source, image, workload, hardware, and quality scope for
historical results. Start with the [benchmark guide](docs/benchmarking.md) for
the maintained reproduction workflow.

For the verified eight-V100 DeepSeek-V4.1 deployment at `0a1888de`, see the
[16-lane W8 result](docs/recipes/deepseek-v41-v100.md#verified-16-lane-w8-profile).
The [adaptive development record](docs/fork-reference.md#v100-sm70-adaptive-development-status)
tracks additional V100 work and open qualification gates.

## Development governance and repository status

Read [CONTRIBUTING.md](CONTRIBUTING.md) and the
[ProviderOne implementation design](ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md).
The [implementation status map](docs/providerone/implementation-status.md)
distinguishes planned, implemented, and qualified behavior. The
[reference index](docs/README.md) points to the operational, API, benchmark, and
design documentation.

## License and contributors

TensorFold is Apache-2.0 from 0.6.0. See [LICENSE](LICENSE), [NOTICE](NOTICE),
[third-party notices](THIRD_PARTY_NOTICES.md), and the
[historical MIT notice](LICENSES/MIT.txt). Checkpoints and draft models are
subject to their own license terms.

Thanks to the [TensorFold contributors](docs/fork-reference.md#contributors).
