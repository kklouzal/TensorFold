# TensorFold reference and historical results

[Back to the project overview](../README.md)

This reference preserves the previous README at `0a1888de`.
Measurements, deployment identities, pending checks and branch statements below
describe the recorded checkpoints. Use the [recipes](recipes/README.md) and
[deployment guides](#build-and-run-the-nvidia-container) for the operating
limits of the configuration you intend to run. Run repository commands from
the checkout root unless the example specifies a different directory.


This fork of [TensorFold](https://github.com/ashhart/TensorFold) serves language models on Linux with NVIDIA GPUs through an OpenAI-compatible API. It provides family-specific kernels, speculative decoding, prompt reuse, tools, reasoning and vision support, and adds a reproducible NVIDIA container, Flash Next YaRN context extension, RAM-backed expert caching, optional RotorQuant KV formats, and service admission controls.

The maintained fork is [kklouzal/TensorFold](https://github.com/kklouzal/TensorFold), branch **`python-0.6`**. The Python integration joins fork baseline `2f8089a7b59588875d639a7efa860117168a29d0` with upstream Python `ed78d6fc204d89d90b045bf033d6551e7714f3a1`. Record the commit you actually clone: branch heads move. Upstream Python history remains part of the fork so later changes can be reviewed and merged.

This reference covers, in order: build and installation, supported models, configuration
and runtime reference (expert cache, context, KV formats, API), measured results and
deployment status per hardware target, the eight-V100 (SM70) development status,
cross-cutting validation checkpoints, and operations. Status notes keep their
recorded source/image, hardware, workload and quality scope; unrun checks remain pending.

Development is governed by the ProviderOne implementation design, with SC117/V100 as the
immediate delivery priority; see [Development governance](#development-governance-and-repository-status).

## Start here

- **Changing the code? Follow the [testing methodology](testing-methodology.md)**: serving-matrix performance scoring, teacher-forced quality checks, correctness tests and GPU sharing.
- [Build and run the NVIDIA container](#build-and-run-the-nvidia-container)
- [Supported models and formats](#supported-models-and-formats)
- [Configuration](#configuration)
- [RAM-backed expert cache](#ram-backed-expert-cache)
- [Context, RoPE and YaRN](#context-rope-and-yarn)
- [KV cache formats](#kv-cache-formats)
- [API and client behavior](#api-and-client-behavior)
- [Measured performance and tested hardware](records/measurement-archive.md#measured-performance-and-tested-hardware):
  [GB10 Gemma 4](records/measurement-archive.md#gb10-gemma-4),
  [GB10 Flash Next and Qwen](records/measurement-archive.md#gb10-flash-next-and-qwen),
  [RTX PRO 2000 Blackwell](records/measurement-archive.md#rtx-pro-2000-blackwell-16-gb-vram--64-gb-ram),
  [eight V100s](records/measurement-archive.md#eight-v100s-sm70)
- [V100 (SM70) adaptive development status](records/v100-adaptive-development-status.md#v100-sm70-adaptive-development-status)
- [Validation checkpoints](records/measurement-archive.md#validation-checkpoints)
- [Benchmark, operate and update](#benchmark-operate-and-update)
- [Development governance and repository status](#development-governance-and-repository-status)

## Platforms and runtime

| Target | Runtime and scope |
| --- | --- |
| Linux/NVIDIA AMD64 | Native AMD64 container and CUDA backend. The separate-VRAM trials used an RTX PRO 2000 Blackwell with 16 GB VRAM and 64 GB system RAM. |
| Linux/NVIDIA ARM64 | Native ARM64 container and CUDA backend; the GB10 deployments use DGX Spark/GB10 unified memory. |
| Linux/NVIDIA V100 (SM70), AMD64 | Separate source-built CUDA 12.x/SM70 stack through the [V100 source-foundation workflow](../deploy/v100/source-foundation.md); CUDA13 official wheels do not provide V100 qualification. See [V100 status](records/v100-adaptive-development-status.md#v100-sm70-adaptive-development-status). |

`--backend auto` selects CUDA. Source installations require CPython 3.15.2
and a compiler for the native Linux file-owner extension.

The CUDA backend defaults to a compute-capability floor of **8.9** and refuses unsupported GPUs at startup. Individual kernels can require additional capabilities; cluster extensions require at least 9.0. Native NVFP4 checkpoint math requires SM 12.x, while FP8 math starts at 8.9; supported stored-weight BF16 paths apply where the GPU lacks the checkpoint's native math. Qwen3.8 dense and Qwen3.6 MoE keep their attention caches in CUDA virtual memory (`cuMemCreate`/`cuMemMap` through `libcuda`): startup refuses a GPU or driver that does not report virtual memory management, or maps it in granules that do not divide 2 MiB, before loading weights. Admission counts each retained cache lineage's rounded mappings and separate MTP graph buffers; live-memory gates count queued releases until actually freed ([cache memory](recipes/cuda.md#cache-memory)). Final composed-source GPU qualification remains pending. Check [CUDA formats and qualification](recipes/cuda.md), especially before assuming an untested Ada, Hopper or other Blackwell card has the same execution coverage as the measured machine. Build targeting alone is not hardware verification.

### Pinned container stack

The [2026-11-11 foundation refresh ledger](../deploy/gb10/history/foundation-refresh-20261111.md)
records the current upgrade, candidate discovery and remaining gates for GB10,
x86 Blackwell and x86 V100. The CUDA 13.4.3 pins below belong to Blackwell; the
expanded V100 refresh must retain a separately supported CUDA12.x/SM70 stack. Original
NGC CUDA SDK and compiler/runtime packages are captured and held before OS
dependency updates; application installers retain their protected-prefix
contract. Candidate discovery and source changes do not qualify a new image
or replace the recorded production runtime. The
[2026-12-01 ARM64 re-lock](../deploy/gb10/history/foundation-refresh-20261201.md) supersedes
that ledger's ARM64 wheel selection.

The [Dockerfile](../deploy/gb10/Dockerfile) uses the selected CUDA **13.4.3 cuDNN development** foundation and genuine official nightlies. Native core providers and the exact protected TorchVision bundled-runtime exceptions follow the [managed foundation contract](../deploy/gb10/foundation.md); this does not claim every component uses only the base runtime. The tracked per-architecture pin files are authoritative for base digests and whole-wheel hashes.

| Target | Torch | TorchVision | Triton | Selected inputs |
| --- | --- | --- | --- | --- |
| AMD64 | `2.16.0.dev20261111+cu134` | `0.30.0.dev20261111+cu134` | `3.9.0+gitb7ddcf86` | [AMD64 pins](../deploy/gb10/nightly-pins-amd64.json) |
| ARM64 | `2.17.0.dev20261201+cu134` | `0.30.0.dev20261201+cu134` | `3.9.0+gitb7ddcf86` (2026-11-27 republished wheel) | [ARM64 pins](../deploy/gb10/nightly-pins.json) |

The selected foundation also protects the pinned pip 26.3 installer and its full
transitive closure. Declared native add-ons are cuSPARSELt 0.10.0.12-1
and NVSHMEM 3.8.0-1. Their selected GB10 consumer/provider evidence is recorded;
NVSHMEM distributed execution and AMD64 native execution remain unqualified.
Native ARM64 and AMD64 resolution (the AMD64 report is a native CPython 3.15.2 report) remain
distinct from hardware/model qualification; the
[refresh ledger](../deploy/gb10/history/foundation-refresh-20261111.md) records their current scope.

The CPython 3.15.2 port status (AMD64 `verification` and `runtime` targets built
natively with in-image CPU, native-provider and GPU execution unrun; ARM64 inputs
re-locked on 2026-12-01 with their image build and qualification pending) is
maintained in the [GB10 deployment guide](../deploy/gb10/README.md).

A fresh checkout can [stage the seven tracked inputs and acquire the pinned CPython 3.15.2 archive and two declared native addons](../deploy/gb10/foundation.md#prepare-the-tracked-selected-inputs) without re-resolving dependencies or using private artifacts. Native ARM images and the [GB10 checkpoint protocols](records/gb10-nvfp4-validation.md) passed at their recorded bd1 source; final composed-source qualification remains separate. Older deployment profiles and measured rates retain their own identities.

The deployed GB10 service (ARM64 runtime `e0bdd6b4` on CPython 3.12, container
`0aa83b4b` on port 8888, `7ea` retained for rollback, comparative P3 deferred) is
described in the [GB10 deployment guide](../deploy/gb10/README.md); the
[ledger](../deploy/gb10/history/foundation-refresh-20261111.md) binds the full image/source,
profile, receipt hashes and coverage limits.

The earlier qualified 2026-10-06 build used this NVIDIA NGC CUDA DL inference development image:

```text
nvcr.io/nvidia/cuda-dl-base:26.09-cuda13.4-inference-devel-ubuntu24.04@sha256:f86c199a302a3a7405d5f055adf1311cd660e85d8a66cf452be6eb45d5768639
```

The recorded **2026-10-06** stack is CUDA **13.4.1**, CPython **3.12**, PyTorch **`2.16.0.dev20261006+cu134`**, TorchVision **`0.30.0.dev20261006+cu134`**, Triton **`3.9.0+gitaad2a60d`**, and xgrammar **0.2.8**. These are reproducible pins, rather than a floating “latest” install. [ARM64 pins](../deploy/gb10/history/20261006/nightly-pins.json) and [AMD64 pins](../deploy/gb10/history/20261006/nightly-pins-amd64.json) contain separate child-image and wheel hashes; matching runtime/test lock files are installed with hash checks. Architecture selection rejects a mismatched native target.

The image includes the extension build toolchain and isolates compiler caches by architecture and CUDA/Torch/Triton identity. It contains no model weights. Install [Docker Engine](https://docs.docker.com/engine/install/), a compatible NVIDIA host driver, and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) first. The Toolkit guide covers `nvidia-ctk runtime configure --runtime=docker` and restarting the host Docker daemon; do that host setup before building or running the service. The compatibility launcher validates the effective driver/runtime environment. Forward compatibility on a tested GB10 driver does not establish support for every desktop driver.

## Build and run the NVIDIA container

Choose the pipeline from the GPU's supported runtime, then select the CPU
architecture. Both pipelines support native AMD64; that architecture alone does
not select CUDA13 or establish V100 support. The labels below describe the
existing workflows and are not new CLI flags.

For GB10 ARM64 or x86 Blackwell, use the `modern-cuda13`
[input preparation](../deploy/gb10/foundation.md#prepare-the-tracked-selected-inputs)
with `TF_BUILD_ARCH=arm64` or `amd64` on a native builder, then build the
`runtime` target with the [foundation build command](../deploy/gb10/foundation.md#build-and-audit).

Existing supported Ada/Hopper paths retain their own capability and qualification
contracts within this modern workflow; the x86 Blackwell example does not narrow
that envelope.

For x86 V100, use the separate `volta-sm70` [source-foundation
workflow](../deploy/v100/source-foundation.md), including its verified offline
artifact staging and owned framework/NCCL build stages. After verified local
artifact staging, build the candidate source producer with:

```bash
docker build --network=none \
  --build-context source_artifacts=/path/to/foundation-state/release \
  -f deploy/v100/Dockerfile.source-builder \
  -t tensorfold-v100:source-builder-cu1292 .
```

That command builds the source producer, not a serving image. Complete the
source workflow's framework build/export, installed audit and native/model gates
before deployment. CUDA13 official wheels do not provide V100 qualification.

The refreshed V100 nightly source compiled in the 64-job bootstrap and its exact
owned 05adb fork passed five-path precommit lint/finalization. Its SDK image is
built, and the installed restricted FP32 Triton FMA component and cache-profile
inheritance checks passed. Selected Q8 TP8/ETP4/MTP4 startup and two exact short text requests passed with
NCCL 2.32.6 on all eight ranks. Full SC117 multimodal/full-history/performance
and existing Q03 limitations remain explicitly unqualified future coverage.

The refreshed CPU media producer reuses the protected published Transformers
provider and builds exactly the CPU TorchVision/PyAV wheels. Its 103 preparation/
ownership controls and six CPU build/export stages passed. Final core/media
images passed protected audits, 25 installed and 88 frontend/replay controls;
broader model coverage remains separately recorded.

New source-SDK service launches use both `deploy/v100/compose.yaml` and
`deploy/v100/compose.source-sdk.yaml`, following the
[cache profile](../deploy/v100/history/sc117-qualification-2026-10.md#refreshed-source-sdk-cache-profile);
the legacy base launch retains its old cache behavior.
The current refresh's three profile statuses remain in the
[shared ledger](../deploy/gb10/history/foundation-refresh-20261111.md).

For a persistent service targeting the full native 262,144-token window on a discrete GPU, use the [discrete-GPU Compose guide](../deploy/discrete-gpu/README.md). It supplies service-owned writable storage, health checks, bounded RAM and logs, and automatic restart. Its configuration and measured deployment results are recorded separately from the shorter-context example below.

The following example is for a **native AMD64 Linux host with a separate 16 GB GPU and 64 GB RAM**. It uses the tested Flash Next EXL3 checkpoint, a 2,048-token configured context, four shared decode slots, and a RAM-backed expert cache. Memory admission can still refuse a configuration that does not fit your actual host.

### 1. Clone and build

```bash
git clone --branch python-0.6 https://github.com/kklouzal/TensorFold.git
cd TensorFold || exit
git rev-parse HEAD
```

Run [input preparation](../deploy/gb10/foundation.md#prepare-the-tracked-selected-inputs)
with `TF_BUILD_ARCH=amd64` for this example, or `arm64` with a native ARM64 builder.
It copies the seven selected files, derives the base and fetches the declared
interpreter archive and each addon from its pin URL into a temporary file. It checks the complete SHA256
before publishing a canonical `.deb` name. Keep the resulting variables in this
same shell; no hand-copied hashes or private wheelhouse are needed. Build the
`runtime` target with the [foundation build command](../deploy/gb10/foundation.md#build-and-audit), tagged `tensorfold-fork:local`, and record
its image ID:

```bash
docker image inspect tensorfold-fork:local --format '{{.Id}}'
```

Cross-building or resolving another architecture's dependencies does not verify its GPU execution. `SOURCE_REVISION` is a label: a build from an edited working tree is not proven identical to that commit.

The preparation block derives `TF_BUILD_JOBS` from the local builder's available CPUs with `nproc`; use the remote builder's count when applicable. The Dockerfile's unset default remains eight. This controls compiler parallelism and does not prove all cores stay busy.

Check GPU visibility through the image's compatibility launcher. On a mixed-vendor host where `--gpus all` resolves incorrectly, use the existing [explicit UUID/CDI selection](../deploy/discrete-gpu/README.md) for the actual NVIDIA device:

```bash
docker run --rm --gpus all --entrypoint python3 tensorfold-fork:local \
  /opt/harness/cuda_entrypoint.py python3 -c \
  'import torch; print(torch.__version__); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_capability(0)); print(torch.cuda.mem_get_info())'
```

### 2. Acquire a model at a known revision

Provide enough disk space for the complete checkpoint and downloads. The tested EXL3 snapshot contains approximately **62.8 GB** of assets, including the mapped n-gram file; that is different from its resident expert-weight requirement. Review the model's license. Supply Hugging Face authentication through your environment if the selected repository requires it.

The download below uses the image's installed [Hugging Face `snapshot_download` API](https://huggingface.co/docs/huggingface_hub/package_reference/file_download), requires network access, and does not require a GPU. Set both directories to absolute host paths; acquisition needs a writable model directory.

```bash
TF_MODELS=/absolute/path/to/tensorfold-models
TF_CACHE=/absolute/path/to/tensorfold-kernel-cache
mkdir -p "$TF_MODELS" "$TF_CACHE"

docker run --rm --entrypoint python3 \
  --mount "type=bind,src=$TF_MODELS,dst=/models" \
  tensorfold-fork:local -c \
  'from huggingface_hub import snapshot_download; snapshot_download(repo_id="turboderp/Qwen3.8-Flash-Next-exl3", revision="65c895314393431c09050b2e04e250836b3a6eb4", local_dir="/models/Qwen3.8-Flash-Next-exl3")'
```

For authenticated downloads, add `-e HF_TOKEN` after setting it in the host environment. Keep credentials out of logs and shell history. A different model or revision requires its own format, memory and quality checks. Model files must remain immutable while a service uses them.

### 3. Launch

```bash
docker run -d --name tensorfold-local --gpus all \
  --memory 56000000000 --memory-swap 56000000000 --pids-limit 512 \
  -p 127.0.0.1:8080:8080 \
  -e MAX_JOBS="$TF_BUILD_JOBS" -e HF_HUB_OFFLINE=1 \
  -e TENSORFOLD_NO_UPDATE_CHECK=1 \
  --mount "type=bind,src=$TF_MODELS/Qwen3.8-Flash-Next-exl3,dst=/model,readonly" \
  --mount "type=bind,src=$TF_CACHE,dst=/cache" \
  tensorfold-fork:local serve /model --name local \
  --host 0.0.0.0 --port 8080 --backend cuda --thinking-budget 0 \
  --parallel 4 --context 2048 --max-tokens 128 --vram-experts auto --kv-dtype int8 \
  --mtp-drafts 4 --mtp-confidence 0.5 --yarn-factor 2 \
  --max-http-connections 32 --max-pending-requests 8 --no-thinking

docker logs --tail 100 -f tensorfold-local
```

The **56,000,000,000-byte** limit is 56 decimal GB, about 52.2 GiB. Setting the same memory and swap limit [grants no additional swap budget](https://docs.docker.com/engine/containers/resource_constraints/). This is the tested host's budget, not a universal safe allocation. The caps **32** and **8** are example choices; both are uncapped by default. INT8 KV is an explicit memory/quality tradeoff; the default is BF16. MTP-4, confidence 0.5 and YaRN-2 are selected example settings, rather than the drafting defaults; default prefetch remains enabled. The historical rates below do not automatically apply to this launch. `--no-thinking` disables template reasoning for this simple example and can be omitted for models that use it.

The runtime entrypoint already invokes the compatibility launcher and the CUDA Harness. The Harness requires the installed module and package metadata to identify **TensorFold 0.6.6**, matching this Python integration. Its arguments must begin with **`serve MODEL`**, and it requires **`--thinking-budget 0`**. Other CLI subcommands use the ordinary source installation described below. The container listens on `0.0.0.0` internally; the host publication above exposes it only on loopback. Change the host publication deliberately for remote clients and apply your service's access controls.

The image defaults to root. The model mount must be readable, and `/cache` writable, for whichever UID you select. Adding `--user` requires validating those permissions and home/cache access; generic rootless operation has not been qualified. Persist `/cache` across restarts so runtime extension compilation can reuse matching artifacts.

### 4. Verify readiness and actual generation

Loading and first-time compilation can take several minutes. Watch logs until startup completes, then inspect health and the advertised model ID:

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Explain why the sky is blue in one short sentence."}],"max_tokens":64,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'

curl -N -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Write a short description of the Moon."}],"max_tokens":64,"temperature":0,"stream":true,"chat_template_kwargs":{"enable_thinking":false}}'
```

A healthy listener alone is insufficient: consume a complete generation. Check reported context, admission and cache information in health/logs before increasing capacity.

### GB10 Compose profile

[deploy/gb10/compose.yaml](../deploy/gb10/compose.yaml) is the captured profile of the
retired GB10 Flash Next service: a captured model path, 114 GiB memory, host CPU
affinity, four slots, a 1,048,576-token YaRN-4 context and `rotorquant8-norm` for
both K and V. It is not a portable 16 GB GPU configuration, and four slots do not
guarantee four simultaneous full-size contexts fit. Its overrides (`HF_CACHE`,
`HF_TOKEN_FILE`, `KERNEL_CACHE`, `TENSORFOLD_IMAGE`), health check, failure-capture
directory, cache binds and run commands are maintained in the
[GB10 deployment guide](../deploy/gb10/README.md#deployment-upkeep), with the
[model-location settings](../deploy/gb10/README.md#local-model-and-authentication-paths).

The GB10 Gemma profile, [compose.gemma4.yaml](../deploy/gb10/compose.gemma4.yaml), defaults to its native 262,144-token context, a 16 GiB
host-memory reserve, ten build/compute threads and CPUs `5-9,15-19`. Thinking is
enabled by default with no server-side thinking-token limit; Harness controls
thinking and budgets per request. Explicit environment overrides remain available.

For the qualified Flash Next NVFP4 profile on GB10, use the [dedicated deployment profile](../deploy/gb10/nvfp4.md):
six native MTP drafts, four streams, SSD n-grams, vision and automatic graph sizing,
with an 8 GiB host-memory reserve. Its immutable runtime and measured tradeoffs
are recorded separately from the historical affine/YaRN deployment.
The earlier [2026-10-18 deployment receipt](../deploy/gb10/history/receipts/deployment-nvfp4-20261018.json)
records that Flash Next service's LAN acceptance at `http://GB10_HOST:8888/v1`, full-token
serial/MTP identity, image/video and strict tool calls, before the GB10 service
switched to [Gemma 4](records/measurement-archive.md#gb10-gemma-4).
Forty retired TensorFold containers were removed with their logs preserved.

## Source installation

Use the matching Linux CUDA, Torch, Triton and extension compiler environment
from the deployment guides. Install the fork from its checkout:

```bash
python3.15 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[grammar,vision]'
tensorfold models
```

Install the `vision` extra for media and `grammar` for structured output where
the family supports it. The pinned deployment guides specify their own
dependency sets. `tensorfold info MODEL` reads configuration. Use
`tensorfold pull MODEL [DRAFTER ...]` to download checkpoints in advance, or
use the revision-pinned download above to reproduce a deployment. Follow the
[runbook](../RUNBOOK.md) and [recipes](recipes/README.md) to launch.

## Python-line integration

This fork follows upstream's `python-0.6` line. The integration source is
`ed78d6fc204d89d90b045bf033d6551e7714f3a1`; upstream `main` is the separate
native Zig engine. Fork changes retain their Git history and selected numerical,
resource ownership, cache and serving contracts. New arithmetic or scheduling
alternatives require same-region correctness and complete-workload evidence
before replacing a selected implementation.

The Python integration adds API-key authentication, bounded chunked requests,
Anthropic Messages and token-counting routes, configured background model IDs,
and offline quantization planning. The running images and historical performance
results below keep their recorded source identities. Integration CPU, installed
package, native device and full-model qualification have separate scopes; an
upstream measurement does not qualify the combined fork automatically.

The repository default and only live branch are now `python-0.6`. All 606
reviewed non-target branch names were retired serially with exact-SHA guards.
The independent archive restores their original tips, and the exact unselected
C06 packet remains recoverable; its adoption gates are still open.

## Supported models and formats

The table describes supported integration paths. It is not a promise that every checkpoint fits a particular machine, or that all paths have been rerun on this fork's latest image. CUDA registers Qwen dense, Qwen3.6 MoE, Flash Next, Nemotron and GLM families, plus Gemma 4 (one-GPU engines and the eight-V100 `--tp 8` concurrent provider). DeepSeek-V4.1-Flash GGUF has its own eight-V100 CUDA lane. Several CUDA families read MLX-affine checkpoint files.

| Model | Example checkpoint | Backend | Drafting |
| --- | --- | --- | --- |
| Nemotron 3.5 Lightning | `Vontra/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit` | CUDA | Included MTP |
| Qwen3.8-27B dense | `Vontra/Qwen3.8-27B-MLX-4bit` | CUDA | `z-lab/Qwen3.8-27B-DFlash2` |
| Qwen3.6-35B-A3B MoE | `Vontra/Qwen3.6-35B-A3B-MLX-4bit-MTP` | CUDA | Included MTP; see the [recipe](recipes/qwen3.6-moe.md) |
| Qwen3.6-35B-A3B CT NVFP4 | `AEON-7/Qwen3.6-35B-A3B-heretic-NVFP4` | CUDA SM12, one GPU; discrete RAM expert pool when needed | Separate `z-lab/Qwen3.6-35B-A3B-DFlash` v1; [recipe](recipes/qwen3.6-moe.md#original-ct-nvfp4-and-dflash-v1) |
| Qwen3.8 Flash Next | `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP` | CUDA | Included MTP and context copies |
| GLM-5.3-Flash | `Vontra/GLM-5.3-Flash-MLX-4bit-MTP` | CUDA with two ranks | MTP; optional DFlash2 |
| Gemma 4 E4B | `DavidAU/gemma-4-E4B-it-The-DECKARD-V2-Strong-HERETIC-UNCENSORED-Thinking` | CUDA BF16 candidate; [recipe](recipes/gemma-4-e4b.md) | Native Google assistant and EAGLE3 candidates; comparison pending, neither is DFlash |
| Gemma 4 26B-A4B | CUDA trial: zecanard mixed4/6 or AEON-7 NVFP4; ModelOpt NVFP4 ([recipe](recipes/gemma-4-26b-modelopt.md)) | Initial CUDA trial; AEON-7 NVFP4 on eight V100s with `--tp 8`, image/video input with `--vision` (CPU-tested, no V100 run yet) ([recipe](recipes/gemma-4.md#eight-v100s-tp8etp4)) | Optional `z-lab/gemma-4-26B-A4B-it-DFlash`; BF16 companion or prepared FP8 in the qualified GB10 CT profile, one stream |
| DeepSeek-V4.1-Flash GGUF: 1214 in the upstream llama.cpp `deepseek41` layout (in daily use since 2026-12-20) and 1017 in the ISTA layout | GSQ-RCO IQ2_XXS backbone + IQ4_NL Engram (host RAM; a separate file, or a tensor of an upstream-layout backbone) | CUDA SM70 on eight V100s, TP8/ETP4 x EP2, in daily use with 16 streams and a 1,048,576-token context, image input with `--vision` ([recipe](recipes/deepseek-v41-v100.md)) | DSpark (1214 GGUF, or a local 1017 FT bundle), greedy and sampled |
| Qwen3.8-27B NVFP4 | `nvidia/Qwen3.8-27B-NVFP4`; `AEON-7/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-NVFP4-MIXED` ([recipe](recipes/qwen3.8-27b.md#aeon-mixed-nvfp4-export)) | CUDA, one GPU | DFlash2 and context copies |
| Qwen3.8-27B EXL3, experimental | `turboderp/Qwen3.8-27B-exl3`, branches `3.00bpw` / `4.00bpw` | CUDA | DFlash2 and context copies |
| Flash Next EXL3, experimental | `turboderp/Qwen3.8-Flash-Next-exl3`, branch `3.05bpw_h5_ng5` | CUDA | Included MTP and context copies |
| Flash Next NVFP4 | `local-inference-lab/Qwen3.8-Flash-Next-NVFP4` or `RadixArk/Qwen3.8-Flash-Next-NVFP4` | CUDA; resident single-GPU or RAM expert-rank mode | Included MTP and context copies |
| Flash Next mixed GGUF | Huihui UD-Q4_K_XL V2 local shards | CUDA SM70/FP16, TP1/2/4/8; validated on eight V100s | Matching stock MTP or DSpark; [profile and scope](../deploy/v100/README.md) |

Dense Qwen reads affine 2/3/4/5/6/8-bit checkpoints, including mixed layers and groups 32/64/128; newer paths retain their documented hardware-qualification limits. Flash Next's affine path requires 4-bit/group-32 weights. Its EXL3 path reads per-tensor codebook widths; supported NVFP4 exports and block-scaled FP8 linears have separate checks. Flash Next without an MTP head needs `--no-drafts` on CUDA, or the matching separate stock head on the GGUF SM70 path. Nemotron CUDA uses 4-bit/group-64 weights and requires its MTP head unless serial decoding is selected.

GLM reads affine 4-bit/group-64 checkpoints and has the experimental `Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw` path. Its optional `incoai/GLM-5.3-Flash-DFlash2` has non-commercial terms. Gemma CUDA paths read original affine mixed4/6 group-64 projections with a 6-bit tied head, or AEON compressed-tensors NVFP4 with calibrated FP4 activations on SM12.x and its original BF16 tied head by default. Both use BF16 KV. The original affine checkpoint requires BF16 DFlash; the qualified GB10 CT profile prepares FP8 drafting with `--drafter-bits 8`, while the general CLI default remains `16`. Unsupported checkpoint/layout combinations are refused. Model weights and draft models keep their own licenses. Consult [quantized checkpoints](quantization.md), [third-party notices](../THIRD_PARTY_NOTICES.md) and the [family recipes](recipes/README.md).

### Model-family notes

GLM prompt adapters forward the current encoding/render-credit interface and
preserve caller literal origins in thinking-off transformations on CUDA and HF.
The current source also preserves origin through Unicode capitalization and
removes only fully trusted, complete Max/Low/High effort headers. All 253 CPU
controls passed on the genuinely rebuilt owned application with an isolated,
matching CPU TorchVision verification layer. GPU vision and complete model
execution require their own qualification. Legacy raw-tokenizer compatibility is retained by
explicit user decision; it does not inherit protected-interface qualification.

Qwen3.8 mixed-FP8 startup compares two-rank YaRN factors exactly, including differences below one
millionth. Its FP8-only checkpoint tests are admitted on SM 8.9 and newer; native block-scaled FP4 cases still require
SM 12.x. Numerical regression thresholds retain their original sensitivity and are distinguished from deterministic
error bounds in the [qualification record](records/optimization-validation.md#qwen38-27b-aeon-mixed-nvfp4-2026-10-19).

### Exact speculative decoding and concurrency

Greedy verification must match the same engine's serial choice. Families using
standard rejection sampling preserve the target distribution for sampled
requests. Use `"draft": false` to select the serial reference.

CUDA block drafters refuse nonfinite proposal confidence scores before publishing
their chains or applying the confidence cutoff. Valid proposals retain the same
node budget and cutoff rule; every committed token remains target-verified.

Exactness is scoped to the **same engine, weights, runtime, precision, KV format and request settings**. Different weight or KV quantizations, runtimes and tensor-parallel layouts have their own numerical contracts.

GLM's CUDA MoE sum rounds each weighted expert output to FP32 before its
slot-ordered FP32 addition. The shared EXL3 kernel's BF16 activation mode keeps
that [family arithmetic](recipes/glm-5.3-flash.md#exl3); its FP32 mode retains
an FMA slot sum.

Flash Next's concurrent modern CUDA decoder captures its pure decode rounds (the verify forward and each MTP step) as CUDA graphs at startup. The GGUF SM70 path captures the exact-graph catalogue its execution-profile manifest selects during startup ([V100 production launch](../deploy/v100/README.md#production-launch-compose-default)); `--no-graphs` runs it eagerly. With `TENSORFOLD_MULTI_GRAPH_MIB` unset, eligible providers use remaining admitted memory after eager warmup, protecting one complete context window, cache-resize overlap, snapshots, serving workspace and the configured memory floor. Additional concurrent contexts grow while memory lasts. A numeric value is an explicit MiB ceiling (`0` disables capture). The startup record retains the original context admission, resolved graph allowance, measured memory and any reason capture stopped. Rounds with a prompt pass, image rows or the Rotor7 lookup decoder, and keys outside the allowance, run eagerly with the same bits; experts read through a host cache (`--vram-experts`) decline capture and plan no graph memory. Automatic sizing passed the [source297 installed GB10 model protocols](records/gb10-nvfp4-validation.md#source297-auto-graph-protocols) and focused CPU contracts; the [user-selected four-stream profile](records/gb10-nvfp4-validation.md#controlled-eight-start-comparison-and-user-selection) has a separate controlled comparison and explicit single-request tradeoffs. Its decode kernels use programmatic dependent launch on GB10 (compute capability 12.1, where it was measured; other GPUs launch them plainly), which keeps every result unchanged. Earlier fixed-budget GB10 measurements found 1.6 to 2.4% faster decode with captured rounds, no established difference from programmatic dependent launch, up to 8.7% faster long-context decode from the multi-CTA sparse-attention select and 34 to 38% faster RotorQuant 6 prompt passes; see [optimization validation](records/optimization-validation.md) for those sources, workloads and uncertainty.

CUDA explicit `--parallel N` enables shared rounds for Qwen dense on one/two ranks, Qwen3.6 MoE on one rank and Flash Next on its supported concurrent providers. Flash Next's modern provider supports concurrency on one rank and refuses concurrent `--tp 2`; the GGUF SM70 provider supports concurrent TP1/2/4/8 through the same scheduler. Gemma 4 `--tp 8` and DeepSeek-V4.1 TP8 on eight V100s accept `--parallel` 1-32. The separate same-host expert-rank mode keeps `--tp 1` and supports concurrent requests on rank zero. GLM and Nemotron CUDA are serial; CUDA `--parallel auto` means one outside the GGUF GPU-history adaptive path, whose count is computed at the selected context. Qwen dense, modern Flash Next and Nemotron have one/two-rank CUDA paths; GLM requires two. The expert-rank path supports affine4 and NVFP4 RAM-backed routed experts; EXL3 expert partitioning is refused. Hardware and full-model qualification remain scoped to their recorded deployments; a one-rank NCCL check does not establish a multi-GPU deployment. See [two-rank setup](../RUNBOOK.md#nvidia-gpus) and the [V100 profile](../deploy/v100/README.md).

Concurrent Qwen prompt batches run routed experts with the single-stream BF16 boundary and respect their admitted aggregate row limit. Installed numerical and full-model checks cover these increments on this host; other hardware requires separate qualification.

**CUDA DFlash sampler migration:** sampled Gemma 4, Qwen dense DFlash2 and Qwen3.6 CT NVFP4 DFlash requests use standard rejection sampling in the integration candidate, including normalized represented probability rows and strictly interior keyed uniforms. Greedy serial identity remains required; sampled serial/drafted tokens may differ while preserving the target sampling distribution. Fixed seed/configuration, cache and batch reproducibility remain required. [Implementation contract and pending qualification](records/rejection-sampling-validation.md) distinguish this increment from the historical coupled-sampler results below.

Startup admission reserves rejection-sampling scratch for the configured proposal routes and serving geometry. Serial-only configurations do not reserve unreachable copy-proposal storage; companion verification retains its required target-distribution workspace.

## Configuration

Use `tensorfold serve --help` from your checkout for the authoritative parser. A request can override supported generation defaults. Unsupported backend/family combinations are refused; a listed flag is not available for every model. GiB flags use binary GiB; Docker's example RAM limit above uses bytes.

Model defaults now reconcile supported [checkpoint and ancillary metadata](model-metadata.md),
including quantization sidecars, declared activation formats, tokenizer EOS and
named chat templates. Explicit launch flags take precedence. Metadata is resolved
before loading; it does not authorize model code or silently change precision.
CUDA tokenizers retain checkpoint vocabulary, special tokens and postprocessing,
while disabling exported batch padding/truncation. Counting returns the complete
sequence, and generation rejects prompts that exceed the served context.

### Service, generation and admission

| Flags | Default / contract |
| --- | --- |
| `-h`, `--help` | Show serve help. |
| `--backend auto\|cuda` | Both values select CUDA. |
| `--host`, `--port` | `127.0.0.1`, `8080`; container port publication needs `--host 0.0.0.0` inside. |
| `--api-key KEY`, `--api-key-file FILE` | Require bearer authentication; repeat static keys or load a restricted-permission key file. Configuration is bound at startup; key-file contents reload during operation and invalid configuration refuses authenticated routes. |
| `--metrics-open` | Permit unauthenticated `/metrics` and `/stats` when keys are configured. |
| `--name-priority ID=background` | Give CUDA requests for that served model ID background priority by default. |
| `--vision-image-tokens N` | Explicit CUDA visual-token budget where supported, 1 through 65,536. DeepSeek-V4.1 CUDA uses the shared context instead of this flag. Frontend image/resource limits remain active. Flash Next retains its 16,384-token default. |
| `--name`, `--alias` | Model's own name; aliases are repeatable additional IDs. |
| `--max-http-connections N` | Unset: uncapped workers. Positive cap includes active/idle keepalive connections; at capacity acceptance pauses and connections wait in the existing listen backlog. |
| `--max-pending-requests N` | Unset: uncapped. Positive cap counts unfinished logical generation requests, including preparation, queued/running work and work retained after cancellation. Excess receives HTTP 503 before a configured stream opens. |
| `--shutdown-drain-s S` | CUDA; default 45. The first SIGTERM starts a drain: new generation requests (chat/completions, completions, messages, responses) get HTTP 503 with `Retry-After`, `/stats` reports `load.draining`, and admitted requests (running or already queued) finish for up to `S` seconds; then remaining streams end with an error event and `[DONE]` and the normal close runs. A second SIGTERM/SIGINT closes at once. `tools/launch_cuda_tp.py` waits `S` + 15 s for its ranks; use `docker stop -t` of at least `S` + 15 (60 for the default). |
| `--context N` | Omitted or 0 targets affordable native capacity. |
| `--max-tokens N` | Checkpoint `generation_config.json` `max_new_tokens`, otherwise `4096`, when a request omits its reply limit. |
| `--eos-token-id ID` | Omitted: reconcile model/generation/tokenizer reply EOS. Repeat to replace the reply EOS set; PLE training EOS is unchanged. |
| `--chat-template FILE`, `--chat-template-name NAME` | Omitted: checkpoint template, with automatic `default`/`tool_use` selection for named templates. Mutually exclusive explicit source/name overrides. |
| `--tokenizer FILE` | CUDA only; omitted: the checkpoint's `tokenizer.json`. Encodes and decodes with FILE instead, admitted only when its vocabulary, merges and added tokens equal the checkpoint's (text handling such as the pre-tokenizer may differ); the startup log names the file, its SHA-256 and what differs. Read once at startup. Refused with `--vision` (its image prompts keep the checkpoint's tokenizer) and with several ranks (`--tp`, `--expert-ranks`). For a fine-tune that ships an altered pre-tokenizer, e.g. the AEON Qwen3.8-27B export (see the [27B recipe](recipes/qwen3.8-27b.md#aeon-mixed-nvfp4-export)). |
| `--temperature`, `--top-p`, `--top-k`, `--min-p` | Checkpoint `generation_config.json`; temperature usually falls back to 0, top-k to 0 (off), top-p to 1 (off), min-p to 0. Native CUDA DeepSeek-V4.1 defaults to temperature 1 and top-p 1. Temperature 0 or top-p 0 is greedy; top-p and min-p outside 0 to 1 are refused at startup. |
| `--presence-penalty`, `--frequency-penalty`, `--repetition-penalty` | 0, 0 and the checkpoint's `generation_config.json` `repetition_penalty`, else 1 (off). OpenAI/vLLM penalties applied by the CUDA Gemma 4, Qwen dense and Qwen3.6 MoE CT NVFP4 engines on one GPU ([API](api.md#penalties)); presence/frequency outside -2 to 2 or repetition at or below 0 are refused at startup; other engines name defaults they do not apply and refuse requests asking for them. |
| `--thinking`, `--no-thinking` | Thinking enabled by default when the template supports it. |
| `--reasoning-effort low\|medium\|high\|xhigh` | Template default when unset; unnamed levels map to the nearest named level, ties upward. |
| `--thinking-budget N` | `0`: no limit. Positive budgets close the reasoning block at the limit; the container Harness requires the CLI value 0. |
| `--thinking-loop-guard` | Off by default. CUDA chat replies with thinking on close their reasoning block once its text repeats itself (a thought loop), as a budget closes it; a request's `thinking_loop_guard` overrides it ([API](api.md#thinking-loop-guard)). Calibrated offline on Gemma 4 roleplay thoughts only; not yet run on a GPU server. |
| `--no-update-check` | Off by default; `TENSORFOLD_NO_UPDATE_CHECK=1` also disables the startup check for this fork's published releases. |

Caps bound owner counts, not arbitrary total payload bytes. Generated token buffers remain bounded by each accepted prompt/reply/context contract; a trusted internal RPC callback may allocate its own payload. Canceled callers retain admission until their owned engine work retires. Choose limits from measured demand and memory, rather than assuming the example values are defaults.

### Drafts, parallelism and precision

| Flags | Default / contract |
| --- | --- |
| `--parallel N\|auto` | `auto`: GGUF GPU-history CUDA computes full-context resident capacity; other CUDA providers use 1. On the adaptive path, an integer is an admission ceiling. |
| `--draft-method auto\|none\|mtp\|dspark\|dflash2` | Flash Next CUDA selects an implemented method; `none` omits drafter resources. `dflash2` requires TP8 GGUF and an exact execution-profile pairing manifest ([recipe](recipes/qwen3.8-flash-next.md)). |
| `--execution-profile-manifest FILE` | Opt-in GGUF SM70 input/runtime binding and verified execution-profile receipts. GGUF shards are bound by size and header digest (payloads are not hashed); metadata, source and loaded libraries are hashed once; normal startup does not do this work. See the [manifest contract](components/execution-profile-manifest.md). |
| `--no-drafts` | Off; opt in to the same-engine serial reference. |
| `--drafter auto\|none\|MODEL` | `auto`: a supported family drafter when already pulled. Dense Qwen CUDA needs the drafter pulled or explicit `--no-drafts`. |
| `--drafter-bits N` | CUDA Qwen CT NVFP4 defaults to BF16 (`0` or `16`); explicit `8` (FP8) or `4` (NVFP4) requantizes draft linears and copies a floating target head, for proposals only. Qwen borrows a checkpoint's quantized target head without another copy. CUDA Gemma4 DFlash takes `16` (BF16, default), or `8` with an original or losslessly packed BF16 tied target head: private FP8 copies of its companion projections and head. Gemma FP8 prepares its selected prompt and lane providers during initialization after validating those copies; build failures abort startup. Gemma affine checkpoints with a quantized tied head retain `16`. On eight V100s (`--tp 8`) Gemma DFlash takes `8` (private per-row INT8 W8A16 copies of the companion projections, default since 2026-11-19: measured as fast or faster than BF16) or `16` (original BF16). Target verification preserves reply semantics. A CUDA engine with one draft precision refuses the flag. |
| `--clip-sampled-verification` | Gemma4 non-dense CUDA with enabled DFlash: explicitly clip sampled target verification to remaining room, preserving full proposal sampling. Default off; no precision/geometry/classifier change. |
| `--delta4-head` | Gemma CT NVFP4 MoE on CUDA only: lossless tied BF16 Delta4 storage using fixed reuse16, default off. Preserves the existing drafter/vision/template/context selections. Cannot combine with ModelOpt's separate `--lossless-head`; no graph, clipping or cache candidate is enabled. |
| `--prepare-global-prompt` | Gemma 4 CT NVFP4 or ModelOpt MoE on CUDA: one admitted context-sized shared BF16 global-prompt K/V scratch pair, default off. At the AEON 131,072-token profile this is 512 MiB. Does not enable trig, persistent cache, draft graphs or clipping. |
| `--draft-rows N` | CUDA Gemma4 MoE with DFlash: 2–128 rows, default 16, with `--parallel 1`. Gemma 4 `--tp 8` on V100s: 2–16 rows, default 6 (rounds of 1–2 requests choose 3 to 6 rows, 3–6 requests verify at most 3, 7 or more (bucket 8 and up) at most 2), any `--parallel`. E2B DFlash2: 2–8 rows, default 8, one lane; [correctness baseline and validation scope](recipes/gemma-4-e2b.md). CUDA Qwen CT NVFP4: unset uses the secondary's metadata block width. With a secondary, explicit width is 2–128 on one stream, at most 16 with `--parallel`; without one, width 1 is also valid. |
| `--mtp-drafts N` | Family-specific; Flash Next defaults to up to 4. Startup 0 retains legacy structural-disable behavior under `auto`; explicit `--draft-method mtp` requires a positive allocated maximum. Adaptive runtime `proposal_limit: 0` keeps enabled MTP warm. |
| `--dspark-fixed-depth N` | Experimental DeepSeek-V4.1 CUDA calibration on the TP8 full-window RotorQuant profile. Verify 1–5 proposals per drafted stream. Omit `--mtp-drafts` when selecting fixed depth. ETP1 and ETP2 target profiles are pending native qualification. |
| `--mtp-confidence P` | Flash Next CUDA default `0.70`; range 0–1, stops later low-confidence drafts. |
| `--decode-share F` | Flash Next CUDA shared rounds default 0; a positive share sizes one-GPU prompt passes to allow decoding inside them. Tensor-parallel GGUF-expert targets (V100 TP8) without DFlash, DSpark, a RAM indexer or EXL3 ignore the share and run prompt passes in automatic layer groups with a decode round after each. |
| `--prefill-fp8`, `--no-prefill-fp8` | CUDA supported prompt kernels; default BF16 activations. FP8 prefill explicitly reduces activation precision. |
| `--precision checkpoint\|full` | CUDA NVFP4 default `checkpoint`: checkpoint-native math when supported, with the documented stored-weight path otherwise. `full` uses BF16 activations against stored weights. |
| `--tp N` | Default 1; tensor-parallel counts remain family-specific. Matching checkpoint/configuration is required across ranks. `--tp 8` also selects the eight-V100 Gemma 4 26B-A4B CT NVFP4 provider (TP8 attention/dense, ETP4 x EP2 experts; [recipe](recipes/gemma-4.md#eight-v100s-tp8etp4)). |
| `--expert-ranks 1\|2\|3\|4` | Default 1. Flash Next affine4/NVFP4 RAM experts, same-host NCCL; requires `--tp 1` and `--vram-experts`. Rank zero owns backbone/state; followers own disjoint routed experts. |
| `--expert-shards COUNTS` | Unset. Comma-separated positive expert counts, one per expert rank, summing to checkpoint `num_experts`; contiguous ownership permits asymmetric splits. |
| `--rank N` | Default 0; valid tensor/expert rank index. Rank zero serves HTTP. The [expert launcher](records/desktop-report-remediation.md#same-host-expert-ranks) supplies topology arguments. |
| `--master HOST`, `--master-port P` | Rank rendezvous; port defaults to `29551`. The same-host expert launcher selects loopback and owns these arguments. |

FP8 prefill, checkpoint-native low-precision activation math, weight quantization, KV quantization and YaRN are **quality choices**. A quality-preserving speed comparison must keep the chosen numerical contract fixed. See [prompt precision](recipes/cuda.md#prompt-precision) and [NVFP4 precision](recipes/cuda.md#nvfp4-precision).

### Cache, memory and vision

| Flags | Default / contract |
| --- | --- |
| `--vram-experts GIB\|auto` | Flash Next: unset means resident experts; affine4/group-32, EXL3 or ModelOpt NVFP4 support a bounded RAM-backed pool, with expert ranks for affine4/NVFP4. Qwen CT NVFP4 automatically selects RAM experts when its minimum resident state cannot fit; see its [recipe](recipes/qwen3.6-moe.md#original-ct-nvfp4-and-dflash-v1). |
| `--vram-experts-pin off\|auto\|on` | `off`: pageable authority. With supported CUDA RAM experts, `auto` admits host registration or retains pageable bytes on explicit capacity/capability refusal; `on` requires registration. Unknown driver/cleanup failures remain errors. |
| `--kv-full-windows N\|auto` | Flash Next GGUF GPU-history CUDA computes and reserves complete windows; `auto` selects a count and an integer constrains it. Other supported Flash Next paths retain their numeric growth-window contracts. On DeepSeek-V4.1 TP8 RotorQuant Q4 at native context, experimental `auto` uses the tightest rank's startup budget to select only full-window lanes up to `--parallel` (default ceiling 32); `N` keeps all `--parallel` lanes, guarantees N concurrent full windows and shares the page pool through admission reservations. See the [DeepSeek recipe](recipes/deepseek-v41-v100.md#experimental-native-context-window-funding). |
| `--kv-short-window TOKENS\|auto` | GGUF GPU-history CUDA with `--parallel P` above `--kv-full-windows N` (mixed resident windows): N slots keep the complete context and the other P-N slots are materialized at startup with one shorter prompt-plus-reply window (an explicit count is verified on every rank, never enlarged; `auto`, the default, takes the largest whole multiple of 1024 tokens the worst rank's memory solver retains and is refused while whole-round graphs use the automatic captured-round pool, which it would consume). A request is placed in the free slot with the shortest window that holds its prompt + `max_tokens` + speculative rows, and waits in FIFO order otherwise; while the FIFO head waits only for a longer window, up to P-N later requests that fit a free shorter slot may start ahead of it (they cannot take a window the head could use, and the head claims the next one that frees); prefix reuse only resumes or copies into fitting slots. Receipts record every slot's capacity. Retention policies, DSpark/DFlash2 and media are refused with mixed windows. |
| `--prefix-pin-ttl SECONDS`, `--prefix-pin-slots N`, `--prefix-pin-fraction F` | Gemma 4 or DeepSeek-V4.1 on eight V100s (`--tp 8`): session pins. A finished request's kept prefix chain is evicted last for TTL seconds (default 30; 0 disables), refreshed by the session's next request (the `user` field or `X-Session-Id` header, else the same chain). At most N pins (default half the keep slots), pinned VRAM chains within F of the KV budget (default 0.25) and host-only pins' spilled entries within F of the host tier per rank; past a cap the least valuable pin goes (its chain's tokens x reuse/recency weight, the prefix tier's value; oldest first among equals). Pins only reorder eviction: an admission that needs room takes a pinned chain when nothing else is left, counted in `/stats` `prefix_cache.pin_overrides`. Refused elsewhere; see [docs/components/deepseek-v41-prefix-cache.md](components/deepseek-v41-prefix-cache.md). Not yet measured on GPU. |
| `--prefix-value-halflife SECONDS` | Gemma 4 or DeepSeek-V4.1 on eight V100s (`--tp 8`): half-life of a kept prompt point's retention value, tokens saved x (1 + decayed reuse count) x 0.5^(age / half-life) (default 120; a positive finite number; refused elsewhere; Flash Next uses the default). Values order which kept points, idle slot chains and host-tier entries go first; a host-tier entry's recency factor uses a fixed 1,800 s half-life instead; see [docs/components/deepseek-v41-prefix-cache.md](components/deepseek-v41-prefix-cache.md). Not yet measured on GPU. |
| `--prefix-host-bytes BYTES` | Flash Next concurrent SM70 unique TP8 GPU histories with MTP (the V100 production path): pinned host RAM, all ranks together, each rank's share rounded down to a power of two (PyTorch pins power-of-two blocks) (on by default: 64 GiB across the ranks, at most a quarter of MemAvailable, agreed by every rank; `0` disables; a default slab that cannot be pinned starts without the tier, an explicit one is a startup error; refused elsewhere; under a stream of unique prompts its spills cost about 1-2% of prefill/decode throughput on the production benchmark), charged as a fixed host obligation before the HTTP payload pool. Prompt points the GPU prefix cache drops by value are copied there and restored into a free slot with the same history-page ownership on a hit (bit-identical to the GPU-resident point); written to disk only with `--kv-persist-dir`. A spill copies only the history rows past those the tier already holds for that slot's conversation (shared, reference-counted row extents), so each row is stored once per conversation rather than once per spilled point. `/stats` `prefix_cache.host` and Prometheus `prefix_host_*` report it. Gemma 4 on eight V100s (`--tp 8`) enables it by default (64 GiB across the ranks, at most a quarter of MemAvailable, agreed by every rank; `0` disables): evicted kept points (full-cache rows and ring snapshots) are copied to one pinned slab per rank allocated at startup and restored byte-exactly into a free slot; its full-cache rows are shared across a conversation's spills the same way. DeepSeek-V4.1 `--tp 8` uses the same default as a cap, each rank's share rounded down to whole 2 MiB blocks rather than a power of two (96 GiB over eight ranks is 12 GiB each, not 8), and pins it whole at startup (power-of-two chunks of 256 MiB or more per rank doubling the pinned total, the last ones as large as the room left allows; serving never pins, because on-demand pins froze serving for seconds on 8x V100; a refused pin lowers the capacity to what is pinned, warned; `/stats` `prefix_cache.host.pinned_bytes_per_rank`); startup warns when the agreed per-rank size is more than one block below the requested share. Its eviction keeps whole evicted conversations over intermediate points whose chain end is still in VRAM. |
| `--prefix-host-retain SECONDS`, `--prefix-host-retain-tokens TOKENS` | DeepSeek-V4.1 on eight V100s (`--tp 8`) with the host prefix tier: idle retention, off by default (`0`). A conversation's newest whole host copy of TOKENS or more (default 25000) used within the last SECONDS (the prefix index's last use of its longest point, kept across a `--kv-persist-dir` restart) is evicted only after every unretained unpinned entry, the least recently used retained one first; only a spill that would itself be retained displaces one, any other is skipped. `/stats` `prefix_cache.host` adds `retain_seconds`, `retain_tokens`, `retained`, `retained_tokens`, `retained_bytes_per_rank`, `retained_oldest_idle_s`, `retain_evictions` and `retain_skipped` while it is on. Refused elsewhere and with `--prefix-host-bytes 0`. From kered59's DeepSeek production (PR #86); CPU-tested here, not measured on the V100s; see [docs/components/deepseek-v41-prefix-cache.md](components/deepseek-v41-prefix-cache.md#idle-retention-of-host-tier-conversations---prefix-host-retain). |
| `--prefix-host-shared` | DeepSeek-V4.1 `--tp 8` serving with the host prefix tier, off by default: ONE copy of the tier that every rank maps (a memfd rank 0 creates, page-locked by each rank) instead of one identical pinned copy per rank. `--prefix-host-bytes` is that copy's size and `--kv-persist-max-bytes` bounds the whole image (rank 0's one payload; the image identity carries `host_shared`, so an image of the other mode is discarded; `tools/ds41_kv_image_to_shared.py DIR` converts a per-rank image under the directory lock after checking the ranks' payloads are identical). Rank 0 writes each spill; each spill and restore ends with one extra collective. `/stats` `prefix_cache.host` adds `shared: true` and drops `_per_rank` from its byte keys; Prometheus adds `prefix_host_shared 1`. Refused elsewhere and with `--prefix-host-bytes 0`. From kered59's DeepSeek production (PR #86); CPU-tested here, speed not measured on the V100s; see [docs/components/deepseek-v41-prefix-cache.md](components/deepseek-v41-prefix-cache.md#one-copy-host-tier---prefix-host-shared). |
| `--kv-persist-dir DIR` | Gemma 4, DeepSeek-V4.1 and Flash Next `--tp 8` serving (eight V100s), off by default. A graceful shutdown writes the retained prefix KV (host tier plus VRAM chains) to DIR (0700, owned by the server user; files 0600). One server at a time: rank 0 holds `DIR/.lock` while it runs, and a second server pointed at DIR fails at startup; use one directory per deployment (an image that does not match is deleted). The next startup restores it when the checkpoint, KV writer format (bumped only when the stored KV representation changes, not on every deploy) and geometry match; otherwise it is discarded. DeepSeek-V4.1 also checks TP/ETP, Engram and DSpark; Gemma 4 checks the DFlash drafter's files and `--drafter-bits` (or no drafter), `--kv-dtype`, `--prefill-rows` and `--context` (Gemma's image is CPU-tested only: its restart on the V100s is not validated yet). Flash Next needs its host prefix tier (unique TP8 GPU histories with MTP drafting, no retention policy, no vision, no serving profiles; other modes refuse the flag) and checks the checkpoint and MTP companion files, the KV codec, `--prefill-rows`, the history placement and layer geometry, the arithmetic selections the rows were computed with (execution dtype, `TENSORFOLD_SM70_PROFILE`, `--precision`, prompt FP8, the execution preparation's numerical selection, an NVFP4 source's family manifest with its kernel families: none are bit-identical to each other), and each entry's KV identity (logical context, position profile, expert reduction, owned expert plan; not the per-startup coordinate activation, which no stored byte depends on) against its slots (CPU-tested only). The expert placement is not checked: retained prefixes survive live rebalances and placement changes (numerically equivalent KV, only the expert reduction order differs). A restored image stays until a newer one is published (a persist killed mid-write leaves it for the next startup). Each rank's payload is checksummed per 64 MiB piece (sha256) on 4 threads and moved with direct IO where the filesystem supports it; the restore pins the next host-tier chunk while the pinned ones read; on btrfs the image directory is no-copy-on-write (no filesystem checksums or compression: the image's own sha256 digests cover every byte). Token ids are stored as int32 in `ids.bin`. Images of the previous format still restore. `tools/launch_cuda_tp.py` adds 30 s + 1.25 x the image bound per rank (`--kv-persist-max-bytes`, at most the host tier's share) at 100 MiB/s (the measured worst case) to its rank wait for the write and logs the total; use `docker stop -t` above it (305 for the default drain and a 16 GiB/rank tier; 203 for Gemma 4's or Flash Next's default 8 GiB/rank tier). The [verified W8 deployment checks](records/deepseek-v41-v100-diary.md#verified-16-lane-w8-profile) restored 23 saved prefix-cache entries at startup. |
| `--kv-persist-max-bytes BYTES` | With `--kv-persist-dir`: per-rank bound on the image (with `--prefix-host-shared`: the bound on rank 0's one payload; DeepSeek-V4.1: whole conversations first, then most recently used first; Gemma 4: whole conversations first, then most valuable first; Flash Next: most valuable first; default: the host tier's capacity). |
| `--ple-on-ssd` | Off. Supported Flash Next affine, BF16, FP8 and NVFP4 n-gram layouts use bounded demand SSD reads with their original decoding/scale semantics. EXL3 retains its native mapped table and rejects this flag. |
| `--kv-dtype FORMAT` | Flash Next CUDA `bf16` (GGUF or `--family-manifest` without an explicit format: `fp16`); shorthand selects both K and V formats. Gemma 4 `--tp 8` on V100s: `bf16` (FP16 caches, the CLI default), `rotorquant8-norm` (Q8, the Compose default) or `rotorquant-iso64-norm4-h64` (Q4), same format on K and V; see the [Gemma 4 recipe](recipes/gemma-4.md#eight-v100s-tp8etp4). DeepSeek-V4.1 supports `rotorquant-iso64-norm4-h64` (4-bit pages, 8-bit sliding window) and its native `fp8-window+fp4-compressed` format, also selected by the historical `bf16` spelling. |
| `--kv-key-dtype FORMAT`, `--kv-value-dtype FORMAT` | Unset; independently override their side of `--kv-dtype`. |
| `--yarn-factor FACTOR` | Flash Next, Qwen3.8 dense, Qwen3.6 and DeepSeek-V4.1 on CUDA use the checkpoint factor unless overridden. DeepSeek scales compressed layers. A finite factor ≥1 is required. `--context` governs admission. Qwen3.8 dense and Qwen3.6 extended-window qualification is pending ([27B](recipes/qwen3.8-27b.md#context-and-yarn) and [Qwen3.6](recipes/qwen3.6-moe.md#context-and-yarn) recipes). |
| `--prefix-cache-bytes N` | Gemma 4 MoE on CUDA: shared prefix-cache byte allowance (`0` disables); default uses the context-derived allowance. Explicit bytes keep the requested or native context and must fit full memory admission; no entry ceiling. See the [shared-prefix cache](records/measurement-archive.md#gemma-shared-prefix-cache). |
| `--checkpoint-slots N` | Qwen dense with parallel ≥2: default 3 retained prompt states, subject to its rank/memory policy. |
| `--prefill-rows N` | CUDA Flash Next prompt-piece rows, 256–16,384; overrides `TENSORFOLD_PREFILL_ROWS`. Default 1,024 on V100 (SM70), otherwise the engine's own plan. Gemma 4 on eight V100s (`--tp 8`): prompt-chunk rows, a multiple of 256 up to 4,096, default 1,024 (prefix-cache points sit on chunk boundaries). On SC117 8× V100, measured before layer groups, 2,048 rows against 1,024 gave prefill +10% and 10–25% lower time to first token, but per-stream decode about 5% slower at 8+ concurrent requests (worst cell −12%); see [deploy/v100](../deploy/v100/README.md#prefill-rows-prompt-piece-size). |
| `--vision` | Off. Supported Qwen dense, Flash Next, Gemma 4 and DeepSeek-V4.1 profiles have family-specific requirements. E2B includes qualified image/video/audio input; [validation scope](records/gemma4-e2b-validation.md). |
| `--vision-urls` | Off; image data URLs only by default. Opt in to public HTTP(S) URLs; URL safety policy still applies. |
| `--vision-max-images N` | Effective default 4 across the full history. DeepSeek-V4.1 CUDA uses the shared context instead of this flag. Byte and pixel limits still apply. |

Image input requires the `vision` extra in a source installation. The API accepts text/image parts; the E2B CUDA integration adds timestamped video and user `input_audio` parts. The CUDA Harness reports capabilities supported by the loaded frontend, including audio input for E2B. See [vision contracts and qualification](vision.md) and the [Harness/deployment guide](../deploy/gb10/README.md). Enabling vision can add workspace and reduce the room available for experts or context.

DeepSeek-V4.1 CUDA uses Pillow to downscale oversized still images. It decodes one image at a time and retains compact vision inputs within the shared context budget. See the [image input recipe](recipes/deepseek-v41-v100.md#image-input---vision) for the source and output bounds.

### Additional CUDA options

These options are described with their evidence in the hardware and development
sections below; `tensorfold serve --help` remains authoritative.

| Flags | Default / contract |
| --- | --- |
| `--max-pending-requests-per-principal N` | CUDA only; unset: no separate principal cap. Requires a finite `--max-pending-requests` cap. The principal comes from authentication, and its logical request claim spans preparation, generation subruns and retirement. |
| `--dflash-head-w4a16` | Gemma 4 CT NVFP4 or ModelOpt MoE on CUDA: original-BF16 private W4A16 proposal head; requires enabled DFlash and `--drafter-bits 8`; default off. See [W4A16 head](records/measurement-archive.md#gemma-4-selection-screens). |
| `--lossless-head` | Gemma 4 ModelOpt MoE on CUDA: losslessly pack the tied BF16 embedding/output head; default off. Cannot combine with `--delta4-head`. |
| `--spark-global-gqa`, `--spark-sampled-q` | Experimental Gemma 4 ModelOpt Sparkulator global GQA (requires explicit `--context` ≤ 131072) and sampled proposals (target sampling unchanged); default off, model gates pending. |
| `--no-graphs` | Flash Next CUDA, or Gemma 4 and DeepSeek-V4.1 at `--tp 8`: execute whole forwards eagerly; required by the initial SM70 media profile. |
| `--indexer-history gpu\|ram` | Flash Next GGUF/SM70: `gpu` (default) keeps full raw indexer history on the GPU; `ram` uses a bounded GPU ring with a NUMA-local RAM archive. See [eight V100s](records/measurement-archive.md#eight-v100s-sm70). |
| `--expert-tensor-parallel-size 8\|4\|2\|1` | TP8 routed-expert degree. Flash Next GGUF supports 8, 4, or 2 (PP1). DeepSeek-V4.1 GGUF defaults to 4 and has experimental 1 and 2 options. Shared experts stay TP8. |
| `--media-profile-manifest FILE` | With `--vision`, bounded SM70 TP8 media resources, processor and mmproj; requires `--no-graphs`. |
| `--position-profile-manifest PATH` | Flash Next SM70 unique TP8 GPU histories: immutable target/MTP/draft positions; see [Context, RoPE and YaRN](#context-rope-and-yarn). |

Adaptive V100 serving requires explicit positive `--max-pending-requests` and
`--max-http-connections` limits before model loading. The V100 Compose profile's
default Q4 production launch supplies them from its personal profile (64 / 65);
other codecs on its reference launch require explicit `TF_MAX_PENDING_REQUESTS` and
`TF_MAX_HTTP_CONNECTIONS` ([production launch](../deploy/v100/README.md#production-launch-compose-default)).

The explicit `TENSORFOLD_SM70_PROFILE=optimized` profile selects canonical
packed experts through R32, prepared linears, native family operations and
admitted graphs. It requires the pinned TP8 Flash Next geometry. Native
attention is qualified for local H3/KV1/D256 and real query ends 65–8192; other
windows retain original per-query Torch attention. `reference` remains the
general profile default. Modern BF16 providers keep their existing contracts.

CUDA rank startup resolves NCCL from the active Python environment or Torch bundle before system libraries. `TF_NCCL_LIB` is authoritative; an invalid override or broken selected environment library fails explicitly. Same-host rendezvous can reuse retired POSIX sessions while preserving active-listener exclusivity; older non-reuse sessions may still need their kernel timeout to expire. [Setup and recovery](../RUNBOOK.md#nvidia-gpus) describe the boundaries; these fixes do not add two-GPU qualification.

`TF_SMALL_GATHER_BYTES=N` (opt-in, a multiple of 8 up to 262144; larger values are rejected; unset keeps NCCL everywhere) routes tensor-parallel all-gathers of at most N bytes per rank through a CUDA-graph-capturable peer-mailbox kernel (`src/tensorfold/cuda/small_gather.{py,cu}`): NVLink neighbours are written directly, other pairs are relayed by common NVLink neighbours, and larger or zero-size gathers stay on NCCL. DeepSeek-V4.1 also opens a second mailbox for its decode gathers (`open(gather128=529920)`: 9.0 MB per GPU, 128-byte lines with 120 payload bytes), which takes gathers of up to 529,920 bytes per rank in whole 8-byte words before the 16-byte lines and NCCL. Every rank must set the same value; each communicator allocates `4 x world x N` bytes per GPU (4 MiB for N=131072 at TP8) with cudaMalloc at communicator open. Flash Next and GLM open it before their capacity admission samples free device memory, so the admitted budget already excludes them (as NCCL's own buffers); geometry forecasts do not itemize them. A communicator closed by abort retains its own mailbox until process exit because peers may still write it. A receiving kernel spins until its peers publish; besides the host's abort flag (set by an aborting close), a wait that sees no arrival for one hour (the startup-phase limit of `comm.ready`) prints the rank, the awaited source and the generation and traps, so a peer that is gone or a cohort out of step fails at the next device synchronization instead of hanging. The check runs every 1,024 spins of an unfinished wait (an arrived line never reaches it); on sm_70 the per-iteration spin path of the gather and bulk kernels is unchanged and the row all-reduce's gains four register moves, with register allocation unchanged (GPU check pending). A cohort without NVML NVLink topology, a two-hop NVLink path between every pair, or CUDA IPC peer mapping keeps NCCL. On 8x V100-SXM2 (image `cf8c0ff6`, standalone 8-process check, in-graph median per call) per-rank medians were 3.7-4.4 us vs NCCL 15.4-16.5 us at 8 B, 16.0-16.3 vs 28.9-29.6 us at 50 KiB and 35.4 vs 40.6 us at 128 KiB; at 256 KiB both measured 58.7 us and NCCL is faster beyond, so N=131072 was the measured choice for gathers alone; with the small row all-reduce (below) N=262144 measured faster at C8. Bitwise equality with NCCL and 1,000 varying-data graph replays pass in that check. Each launch now uses at most half the device's resident blocks so two communicators' spinning gathers stay co-resident; this lowers the per-row block count only for payloads above about 50 KiB, and the latency figures above predate that bound (re-measurement pending). The maintained GPU check is `tests/cuda/test_sm70_small_gather.py` (eager, in-graph and near-generation-wrap, bitwise vs NCCL; not yet run). A descriptive SC117 TP8/ETP4 C1 serving run (2026-11-14, with the small-M dense and prompt-attention kernels) used N=131072; it is not a qualification receipt.

## RAM-backed expert cache

The service separates HTTP ownership, generation scheduling and model execution. In the CUDA container, the Harness adds token counting around the native API. The diagram shows the Flash Next `--vram-experts` mode: mandatory state remains on the GPU and the expert cache receives unchanged CPU weights on misses.

```mermaid
flowchart LR
    Client[OpenAI-compatible client] --> HTTP[HTTP API / CUDA Harness]
    HTTP --> Scheduler[Admission and scheduler]
    Scheduler --> Engine[Family engine]
    Engine --> GPU[GPU: attention, routing, per-slot KV and scratch]
    Engine --> Experts[Shared GPU expert cache]
    RAM[Immutable CPU expert authority] -->|copy on cache miss| Experts
```

`--vram-experts` lets a supported Flash Next model keep its routed expert authority in **system RAM**, pageable by default, with a bounded cache of unchanged packed expert weights in VRAM. Frequently reused experts stay cached through bounded aging LFU, with recency and physical-slot tie-breaking. The same cache is shared by all generation slots.

Attention, routing and required non-expert weights stay on the GPU. Each slot's KV cache, recurrent state, retained snapshots and scratch/workspace also consume GPU memory. A miss uploads original quantized bytes **before GPU computation**. Pageable authority uses bounded pinned staging; eligible live registered authority can transfer directly to the GPU pool. Expert computation uses the unchanged stored-weight kernels. Cache residency changes IO cost, not expert selection or precision.

| Mode | Behavior |
| --- | --- |
| Omit `--vram-experts` | Ordinary resident expert loading. |
| `--vram-experts 6` | Limit packed GPU expert storage to 6 GiB, rounded down to whole cache cells. Mandatory model/state/workspace allocations are additional. |
| `--vram-experts auto` | On separate-VRAM CUDA GPUs, assign remaining usable VRAM after resident allocations, selected KV-growth/MTP/snapshot/workspace reservations and one **512 MiB** margin. All slot windows remain reserved unless `--kv-full-windows` is explicit. |

The cache capacity is fixed for the engine's lifetime. Restart after changing context, slot count or its budget. `auto` does not promise every reported VRAM byte becomes cache; mandatory allocations and headroom remain. The weights are shared across slots, but slot state is not, so more slots can reduce cache capacity. Host expert authority must fit the host budget alongside mapped n-gram pages, preparation, transfers and the rest of the process.

For a dedicated discrete-GPU host, `TENSORFOLD_MEMORY_RESERVE_GIB=8` and
`TENSORFOLD_CUDA_MEMORY_RESERVE_GIB=0` keep an 8 GiB host admission reserve and
remove the optional GPU reserve, including the automatic expert pool's 512 MiB
margin. Required weights, KV, scratch and future workspace still count. Leave
absolute memory caps unset and remove container CPU/RAM caps when granting the
whole host. This setting does not lower a unified-memory host's RAM reserve.
See [memory budgeting](recipes/cuda.md#requests-and-memory).

The Flash Next single-GPU path supports affine4/group-32, EXL3 and ModelOpt NVFP4 checkpoints on supported CUDA hardware. Same-host expert ranks additionally partition affine4/NVFP4 routed experts across distinct GPUs; EXL3 remains single-GPU. Its tensor-parallel path refuses `--vram-experts`. `auto` requires separate VRAM; unified-memory Flash Next systems use a numeric budget when appropriate. Qwen MoE's separate CT NVFP4 path has the [additional restrictions below](recipes/qwen3.6-moe.md#original-ct-nvfp4-and-dflash-v1).

`--vram-experts-pin` defaults to `off` until representative end-to-end selection supports a different default. Opted-in registration must admit the complete authority backing plus future loading/staging requirements; source bytes stay owned until copies and consumers retire. NVFP4 offload retains Flash Next's existing W4A16 grouped arithmetic, including on SM120. The optional [packed affine cache](components/packed-expert-cache.md) needs both `TENSORFOLD_PACKED_EXPERT_CACHE` and an explicit positive `TENSORFOLD_PACKED_EXPERT_CACHE_BYTES` disk quota; it is disabled by default. Source/integrity checks still precede a warm hit. See [desktop contracts](records/desktop-report-remediation.md) for reduced KV capacity, expert topology, resources and verification limits.

Default EXL3 n-gram prefetch reads the mapped table. Page locking is optional and admitted against host/cgroup/device capacity; refusal leaves mappings pageable and evictable while preserving normal prefetch. There is no public `--no-prefetch` flag. The tested checkpoint has **30,948,556,800 bytes** of CPU expert authority and a **26,240,125,952-byte** native mapped n-gram file. Cached file pages consume system RAM even though the OS can reclaim them. See [RAM-backed experts](recipes/ram-experts.md) for accounting, metrics and limitations.

Weight-only ModelOpt NVFP4 host-authority loading packs original routed payload on CUDA and
completes its CPU transfer before publication. Scalar conversion stays on CPU;
loading admission includes the GPU packing peak. CT native-A4 retains its CPU
byte permutation. Historical source `abb67d62` passed affected installed CPU and
native loader checks; the [loader qualification status](records/nvfp4-loading-validation.md)
keeps those identities separate from the new [GB10 ModelOpt validation](records/gb10-nvfp4-validation.md)
and remaining final-source/performance gates.

NVFP4 host admission also reserves the physical pinned Reader backing separately
from GPU scratch and temporary payloads. The shared estimate charges its ring
once, including when routed experts are offloaded. Historical small-model and
installed accounting checks retain their recorded source/image; new-foundation
qualification remains separate.
Host read/publication storage and GPU packing scratch remain separate, including
the distinct backbone and expert readers owned by a multi-rank leader.

## Context, RoPE and YaRN

Flash Next SM70 unique TP8 histories now have an explicit [positional profile preparation contract](components/position-profiles.md), including exact CPU range checks and separate target/MTP/draft bounds. `--position-profile-manifest` binds an immutable candidate; native/extended artifact, media and V100 execution qualification remain pending. Legacy replicated and DSpark paths retain their existing selection.

Context means **prompt plus reply**, not reply length alone. An explicit reply limit is reserved before prefill; an omitted reply limit is capped by remaining context. Startup reports native/extended limits and affordable engine capacity. A positive configuration that cannot fit is refused rather than silently making all slots usable at that length.

Flash Next CUDA supports static YaRN text RoPE extension. For a checkpoint with native 262,144-token metadata:

```text
--yarn-factor 2 --context 524288
```

This requests a 2× RoPE limit and admission window. It is **not a fit guarantee**, and it is unsuitable as the starting configuration for the 16 GB GPU example. YaRN can change short- and long-context quality; validate your intended tasks. The separate-VRAM performance trials below configured only 2,048 tokens with factor 2. A previous GB10 deployment has a bounded 524k retrieval record in its [deployment guide](../deploy/gb10/README.md); one retrieval is not a general long-context accuracy guarantee or qualification of the latest image.

Qwen3.8 dense (MLX, EXL3 and NVFP4 checkpoints, one rank or two) and Qwen3.6 (CT NVFP4 and MLX) on CUDA read the same static YaRN policy: `--yarn-factor 4` takes the native 262,144 positions to 1,048,576 (the upstream cards' 1,000,000- and 1,010,000-token reach), and a checkpoint that declares YaRN brings its own factor. A default-RoPE checkpoint keeps native RoPE at 262,144 tokens when the flag is omitted. Qwen3.6 refuses an admitted window beyond a separate drafter's declared position limit; extended serial serving requires `--drafter none`. Only the policy, wiring and synthetic kernel checks have run; a full-model run at the extended window is **pending**. See the [27B](recipes/qwen3.8-27b.md#context-and-yarn) and [Qwen3.6](recipes/qwen3.6-moe.md#context-and-yarn) recipes.

CUDA omitted/0 context targets affordable native capacity. GLM's default target is a dense 2,051-token window; Nemotron's is 16,384; admission may lower them. Use the **reported effective context** for client compaction.

A slot includes engine-specific growth and draft rows: the observed 2,048-token Flash Next/MTP-4 setup had 2,053 cache slots, not exactly 2,048 allocated rows. Shared weights do not remove those per-slot costs.

## KV cache formats

DeepSeek-V4.1 on V100 uses the official 1017 32-channel FP8 grouping for its
model-native sliding window and for attention output before projection.
See the [DeepSeek precision recipe](recipes/deepseek-v41-v100.md#attention-fp8-grouping)
for FP16 staging, RotorQuant behavior and verification status.

Flash Next's modern CUDA provider supports the following **16 formats**, with independent K/V selection; **BF16 is its default**. `--kv-dtype` selects both sides; `--kv-key-dtype` and `--kv-value-dtype` override only their respective side. All **256 ordered combinations** are selectable on that provider when head geometry supports them; this is configuration support, not a completed quality/performance matrix for all combinations. The GGUF SM70 provider admits `fp16` (its CLI default), `int8`, `rotorquant-signed128-4`, `rotorquant-signed64-norm4`, and the distinct compact `rotorquant-planar4-sm70-v1` / `rotorquant-iso4-sm70-v1`, with supported independent sides. Its unique-history TP8 owner path (the SC117 serving profile) additionally admits `rotorquant8`, `rotorquant8-norm`, `rotorquant-planar4`, `rotorquant-iso4`, `rotorquant-iso64-norm4` and the SM70-only `rotorquant-iso64-norm4-h64`, with the same format on K and V; every RotorQuant format on that path is written by the fused owned KV writer and read by the native sparse attention kernels, including captured decode rounds (see [RotorQuant KV on V100](records/measurement-archive.md#rotorquant-kv-on-v100-sm70)). Raw FP16 stores 512 bytes per 256-value K or V head, with a distinct storage identity; its indexer/pooled state is FP16. Other formats are refused before weight loading on SM70. Gemma 4 `--tp 8` on eight V100s admits `bf16` (FP16 caches, its CLI default), `rotorquant8-norm` (its Compose default) and `rotorquant-iso64-norm4-h64` for the target's full-attention caches, same format on K and V; sliding-window rings and the drafter stay FP16 (see the [Gemma 4 recipe](recipes/gemma-4.md#eight-v100s-tp8etp4)). Gemma 4 26B-A4B CT NVFP4 on one GPU admits `bf16` (default), `rotorquant8-norm` and `rotorquant-iso64-norm4` for its target's five shared K=V full-attention layers, stored as five RotorQuant groups per head (660 and 340 bytes per 512-wide head, against 1,028 for BF16); sliding rings and the DFlash companion stay BF16 (see the [Gemma 4 recipe](recipes/gemma-4.md#original-aeon-nvfp4-on-cuda)); GB10 qualification is pending.

| Family | Exact names | Bytes for one 256-value K **or** V head |
| --- | --- | ---: |
| BF16 | `bf16` | 512 |
| INT8 | `int8` | 272 |
| INT4 | `int4` | 144 |
| RotorQuant 3-bit | `rotorquant-planar3`, `rotorquant-iso3` | 104 |
| RotorQuant 4-bit | `rotorquant-planar4`, `rotorquant-iso4`, `rotorquant-iso64-norm4`, `rotorquant-signed128-4`, `rotorquant-signed64-norm4` | 136 |
| Compact CUDA Planar4/Iso4, SM70 only | `rotorquant-planar4-sm70-v1`, `rotorquant-iso4-sm70-v1`; separate pinned FP16 norm/reserved schema | 136 |
| Iso64-norm with per-64 scales, SM70 only | `rotorquant-iso64-norm4-h64`; two norm-corrected FP16 scales (one per 64 values) in each 128-value group's four-byte word | 136 |
| RotorQuant 6-bit | `rotorquant6`, `rotorquant6-norm`, `rotorquant6-outlier-norm` | 200 |
| RotorQuant 7-bit | `rotorquant7` | 232 |
| RotorQuant 8-bit | `rotorquant8`, `rotorquant8-norm` | 264 |

Add K and V storage using the actual rank ownership, and include the backend's indexer/pooled state (modern BF16 or SM70 FP16), MTP, workspace, status and snapshots for total memory. INT8/INT4 use an FP16 scale per 32 values and require head dimensions divisible by 32. The original Rotor formats use packed Lloyd-Max codes and one FP32 scale per 128 values; norm/outlier variants store a corrected scale rather than necessarily the original RMS. Compact SM70 Planar4 instead uses an FP16 norm and reserved FP16 field per 128 values, stored as an opaque four-byte word. Their head dimension must be a power of two divisible by 128.

Examples, to add to a compatible launch:

```text
--kv-dtype bf16
--kv-dtype int8
--kv-dtype rotorquant6-norm
--kv-dtype bf16 --kv-key-dtype rotorquant6-norm --kv-value-dtype int8
```

**Quantized formats can change output.** Compression, quality and speed are user tradeoffs; there is no BF16-equivalence claim. Planar rotations mix pairs, iso formats use quaternion blocks, and signed formats use fixed signs/mixing. Norm variants correct reconstruction energy; the outlier variant changes its scaling/code selection. Equal bit width does not make codecs interchangeable. Changing either side requires a fresh engine/cache; an unsupported format is refused, never silently substituted.

The original FP32-metadata formats use TensorFold-owned scalar Gaussian Lloyd-Max quantization with pinned orthogonal rotations, informed by review of [scrya-com/rotorquant](https://github.com/scrya-com/rotorquant) at commit `fcd76768650659cad2f40a45a330612a7af8f928`. Those original formats do not import upstream cache/kernel bytes. Compact SM70 Planar4 separately pins the CUDA reference at `08e025c0` with retained attribution; see the [adaptive codec contract](records/v100-adaptive-validation.md#numerical-formats-and-speculation). Provenance, transform/numerical contracts and validation limits are in [the KV recipe](recipes/qwen3.8-flash-next.md#kv-cache), [reference source](../src/tensorfold/families/qwen4_exp/cuda/rotorquant_ref.py), [kernel source](../src/tensorfold/families/qwen4_exp/cuda/rotorquant_kernel.py), and [third-party notices](../THIRD_PARTY_NOTICES.md). The maintained source now includes a seven-bit decoder lookup optimization only within the [controlled region measured below](records/measurement-archive.md#controlled-rotorquant7-decoder-comparison). It preserves the chosen same-format output contract; it does not change model weights or KV quantization. It uses the existing internal selection policy, with no new public flag. Default full-prefetch serving and conditions outside that measured region retain the original decoder. Frozen selected-source shipping qualification is complete; see [the shipping results](records/measurement-archive.md#frozen-source-shipping-qualification).

RotorQuant's codec-range assertion now uses syntax accepted by Triton 3.8 while
preserving the same inclusive 1–8 range. The selected container uses the official
Torch 2.16/Triton 3.9 nightlies below. The reported Torch 2.14/Triton 3.8 combination
has no completed native qualification here; its interrupted run is preserved in
the [loader receipt](records/receipts/verification-nvfp4-loading-20261017.json).

## API and client behavior

Use `http://127.0.0.1:8080/v1` as an OpenAI-compatible client base URL and an ID returned by `/v1/models`. The [API reference](api.md) defines request fields, supported extensions and errors.

Source now applies request-local `logit_bias` on the supported single-GPU CUDA penalty paths, including greedy
and speculative target scores. IDs must be canonical and in the output vocabulary; adjustments must be finite
between -100 and 100. Empty/zero bias is off; unsupported engines refuse active bias. Finite negative
bias is suppression rather than an unconditional ban. Container and live qualification of this increment is pending.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Readiness, effective configuration and configured admission counters. |
| `GET /v1/models`, `GET /v1/models/{model}` | Advertised model IDs/aliases with their `max_model_len`; an unknown ID is 404, as it is on every generation route. |
| `GET /metrics` | Prometheus-compatible service metrics, vLLM's names and meanings where they apply. |
| `GET /stats` | One JSON snapshot for clients: server identity and start, model, limits, load, KV memory, prefix cache and totals (schema 1). |
| `GET/POST /v1/runtime` | Adaptive GGUF CUDA only: current/pending execution settings, request and prefix-cache counts, bounded placement controls and verified profile registration. Same API-key policy; [control contract](records/v100-adaptive-validation.md#runtime-control). |
| `POST /v1/chat/completions` | Chat, tools, reasoning, optional image input and SSE. |
| `POST /v1/completions` | Legacy text completions, including streaming. |
| `/v1/responses` | OpenAI Responses-style input/output and typed streaming; documented storage operations; `POST /v1/responses/input_tokens` counts a request's input without generating. |
| `/v1/conversations`, `/v1/conversations/{id}/items` | Standard conversation and item lifecycle when an explicit durable API record store and quotas are configured; logical retention is independent of GPU/checkpoint retention. |
| `POST /v1/tokenize` | CUDA Harness extension: native chat prompt counting without generation, including supported image expansion. Successful replies also carry Harness model-discovery metadata: canonical reasoning efforts, the active chat template's fingerprint and loaded-code provenance. |

Structured output uses xgrammar: supported `response_format` JSON/schema fields, `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar`, and `structured_outputs` aliases. It works with supported draft verification. Malformed/uncompilable constraints, a missing dependency, or incompatible required-tool/grammar combinations are refused before generation. OpenAI function tools with `"strict": true` use the same mechanism for compatible Qwen XML templates: every call holds to its tool's schema, thinking stays free, and unsupported constraints return HTTP 400. Optional properties, finite string-enum uniqueness, decoded-character string-length bounds and provably disjoint `oneOf` branches have owned source adapters. The same adapters serve requested strict response schemas; unsupported intersections are refused rather than dropped. Release records distinguish source checks, installed-container checks and actual serving qualification for these adapters. See [strict function tools](api.md#strict-function-tools) for the enforced subset, resource limits and source-specific verification. A minimal constrained request is:

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Return the allowed answer."}],"max_tokens":16,"temperature":0,"guided_choice":["TFOK"],"chat_template_kwargs":{"enable_thinking":false}}'
```

Flash Next CUDA probability output is supported on one GPU for **non-streamed text chat with thinking off**, without tools, stop strings, grammar or a thinking budget. `logprobs` and `top_logprobs` (0–20) report the raw temperature-1 target distribution before sampling filters, including under drafting. `return_token_ids` independently returns the generated token IDs. Unsupported combinations return a validation error. See the API reference for backend differences.

`ignore_eos` is a boolean; it does not disable explicit stop strings. Combining `ignore_eos: true` with active structured output or strict tools returns HTTP 400 before generation. EOS/stop completion reports `stop`, while reply-budget exhaustion reports `length`. Returned token IDs and usage can include a hidden EOS token even when displayed text does not. Tool/reasoning fields follow the selected model's template; not every family supports the same template behavior.

Chat/completion streaming uses SSE `data` events, optional usage and `[DONE]`; Responses uses typed events. Under an explicit CUDA `--parallel N`, an open stream also gets an SSE comment line (`: keepalive`) every 15 s while its request waits or its prompt prefills; SSE clients skip comment lines. A failure after a stream opens is an error event rather than a new HTTP status. Context validation runs before opening SSE.

Without an explicit retention policy, adaptive CUDA sequences are request-scoped.
Completion or cancellation retires the request claim; bounded prefix caching can
preserve reusable bytes without promising a persistent session. The explicit v6
GPU/RAM retention candidate has separate logical-session, backing and GPU-slot
limits; its resource/native-memory and V100 qualification gates remain open.
Stored API items are durable logical history and do not alone promise a retained
compute checkpoint. Runtime receipts distinguish these lifetimes. Temporarily
selecting zero proposals keeps the enabled drafter warm within the active
request; `draft: false` keeps that call serial. A new request starts a new slot generation even when it reuses a prefix. Runtime
work receipts separate logical prompt/cache/replay counts, submitted target and
MTP rows, and verifier acceptance histograms from useful committed output.
Indexer fields describe causal logical work; expert group size and device stage
timing remain unknown until measured without additional critical waits.

Closing a client socket cancels its live request. Ordinary one-GPU CUDA stops at the next round, and a Flash Next prompt still prefilling under `--parallel N` stops before its next prompt pass; some tensor-parallel Flash Next, Nemotron and GLM requests finish on both ranks. Queued cancellation must not start new engine work, and admission is held until retained work actually retires. Deleting a stored Response deletes storage; it is not a live-generation cancellation API. Idle health should show zero logical requests, but its own connection counts toward a configured HTTP cap.

On Linux, the measured transport policy enables TCP_NODELAY once a connection successfully parses a reusable request after its first operation. Fresh and connection-close operations retain the stock setting. This is a bounded HTTP transport result, not an LLM tokens/s claim.

### Chat templates, tools and Harness

Gemma chat presentation routes repeated, nested and unknown channel blocks to
reasoning and holds incomplete control markers while streaming. Channel controls
stay out of visible content; native quoted tool arguments retain their literal
values. CUDA and non-CUDA servers share this channel parser.

The Gemma containers supply Harness tokenization through their existing entrypoints. Native CUDA
also exposes versioned model and context metadata at `/v1/tokenize`. Use `--thinking-budget 0`
to leave reasoning budgets to individual requests. Count-only image preparation can measure prompts
beyond the served context while retaining media safety limits.

Required-tool format discovery follows the rendered call envelope, including DSML. A tool-name list after the example call in a custom chat template no longer becomes part of the forced call prefix. Existing HTTP enforcement regressions and the Heretic installed-model strict-tool checks pass.

CUDA strict tools recognize exact XML templates that render scalar `True`, `False` and `None`, while preserving canonical JSON containers and API arguments. Ambiguous nullable raw strings and unsupported formats are refused before generation. An unfinished strict call reports `stop` or `length`, preserving partial streaming evidence. Installed Heretic checks verified scalar booleans/null and literal strings through ordinary and streamed strict calls.

#### Model-owned Harness discovery and counting

The owned launcher selects the checkpoint's template metadata by default;
`--chat-template` is an optional override. Thinking/replay discovery renders both
default and tool-use routes and advertises only stable common facts, without
model-name or known-template-hash inference. Launch values remain defaults and
request values win. `/v1/tokenize` keeps Harness envelope version 1, shares CPU
preparation with generation, accepts bounded fixed-length/chunked bodies and
uses a 96 MiB serialized inspection budget rather than a 16K-token ceiling.
Prepared owners and the sole count slot cover serialization through response
writing. These source changes require the selected-model and installed endpoint
checks in the release record; they do not establish model output quality or
universal tokenizer workspace bounds. See [API contracts](api.md) and the
[launcher deployment notes](../deploy/gb10/README.md).

### CUDA prefill cancellation

Supported CUDA engines poll cancellation at prompt chunk boundaries even when
nonstream clients have no progress writer. The 248 focused CPU checks and the
updated-image accepted/running cancellation and recovery checks passed. The
black-box check does not independently establish when a GPU chunk first ran or
instant physical retirement. Submitted CUDA work must still retire safely.

### Responses cache

The default Responses cache checks encoded size before cloning a stored result.
Oversized results retain the existing eviction order, including the position of
a replaced ID. Allocation failure during cache publication clears the affected
cache and reports the failure, so an entry cannot remain available without its
byte charge. Cyclic stored parent chains fail within the cache's existing bound.
History cloning retains the message snapshots it needs while releasing an
unneeded reference to the final whole response and its echoed request fields.

## Benchmark, operate and update

### Reproduce your deployment's performance

Benchmark actual completed generations after startup/warmup, with unchanged model revision, prompts, sampler, seed, precision, KV formats, context, concurrency and draft policy. Record source/image IDs, driver/GPU/runtime, host/cgroup RAM and swap, cache state, compilation/warmup, background load, trial order/count and full results. Compare each affected workload separately; include startup, tails, memory and correctness as well as decode speed.

The maintained client benchmarks use only Python's standard library. Their base argument excludes `/v1`:

```bash
python3 tools/bench_openai.py http://127.0.0.1:8080 local \
  --tokens 64 --reps 5 --temperatures 1.0,0 --output benchmark-serial.json

python3 tools/bench_concurrent.py http://127.0.0.1:8080 local \
  --levels 4 --tokens 64 --reps 3 --temperatures 1.0,0 \
  --mixed --alone --serial --strict --output benchmark-concurrent.json
```

These report client-observed streamed arrival/first-token timing; they do not measure exact GPU emission timestamps. The strict concurrent comparison checks its declared output/hash reference, while a serial throughput run alone is not an equality proof. Network/proxy buffering affects measurements. Inspect output and process exit status; do not treat a nonempty log as success. See [public benchmark fixtures](recipes/README.md#measurements) and [validation methodology](records/optimization-validation.md).

For comparing two server configurations at prompt depths up to the full context there are five further tools. The
bench and gate tools share one JSON profile per model (served name, context, reply budget, end ids, model-card
sampling per thinking mode, depths and the per-prompt request schedule); the KL tool reads its card sampling:

- `tools/campaign_bench.py` (standard library) sizes prompts from a fixed text corpus with the server's
  `/v1/tokenize`, runs each prompt cold and then warm with greedy and seeded model-card sampling, and records the
  `tensorfold` stats block per request (engine decode tok/s, prefill tok/s, TTFT, queue time, draft acceptance), host
  MemAvailable and token ids. The excluded warmup separately retains client header, first/last-token and complete
  response times relative to submission, using the same clock as measured replies. `analyze` reports per-cell means with 95% t intervals over server starts and, for
  interleaved runs (ABBA), per-cycle ratios against a base configuration plus token identity of repeated requests;
  it lists runs that stopped mid-schedule, replies shorter than the reply budget and mixed tool versions.
- `tools/campaign_gates.py` (standard library) runs a strict and non-strict tool-call suite, multi-key
  needle-in-a-haystack recall to the full context, determinism (repeat, prefix-cache warm against cold, an exact
  token-id prompt extension through `/v1/completions`) and drafted-against-serial (`"draft": false`) identity;
  thresholds are arguments. A determinism or identity comparison whose path the server did not exercise (by the
  `cached` count of the stats block, or a greedy reply that verified no draft) makes the gate `incomplete`, never a
  pass; exit status 1 = fail, 3 = incomplete, 4 = error (a refusal or a tool/server failure: status `error` with
  the reason, never a verdict).
- `campaign_bench.py run` and `campaign_gates.py` take `--progress FILE`: a heartbeat for an external watchdog,
  replaced atomically at each phase change and otherwise at most once a second, naming the phase (`prefill` until a
  stream's first generated text, reasoning or tool-call delta, then `decode`; `wait` for a non-streamed reply; `idle`
  between requests), the request in flight with its prompt size (and reply budget for `wait`) and the chunk count.
  The tools report facts only; the stall policy belongs to the supervisor.
- Each prompting tool also takes `--hot-flag FILE` (default `$TFC_HOT_FLAG`): before every new prompt it waits
  while the shared guard's hot-state file exists, for at most 600 seconds. This covers streamed benchmark/gate
  requests, non-streamed tool calls, KL eval construction and scoring, golden scoring and trace requests. A host
  that stays hot, or whose hot-state reason cannot be read at the deadline, causes an error without issuing the
  request; a gate exits 4. Streamed request records report `hot_wait_s` separately from request timing. Without
  a configured file the tools run without this gate. Guarded sessions require the matching guard and runner:
  they publish the sampled hot state above 85 C in any host zone or above 75 C on the GPU, and while sensors cannot
  establish the state. Publication runs independently of safety sampling; admission waits for its first update,
  and an update pending beyond the guard's 10-second sensor allowance stops the session. The guard aborts at
  93 C in any host zone; this sampled protection does not establish host stability.
- A long-prefill hold covers prompts above 65,536 tokens (the 128k and full-context items) unless
  `--allow-long-prefill` is given (`campaign_bench.py run`, `campaign_gates.py`, `campaign_kl.py dump`,
  `campaign_golden.py`): `run` records them in its `held` list (and `analyze` names them), a gate with held prompts or
  needle depths never passes (it is `incomplete` unless the comparisons that ran fail it, and lists each held item
  with status `incomplete (hold)`; determinism also holds a prompt whose tokens plus reply budget, or whose next chat
  turn, exceed the limit), and the KL dump refuses an eval set that contains such items before it loads the model.
  `campaign_kl.py subset GOLDEN EVAL OUT_DIR [--max-prompt-tokens N]` cuts a golden reference and its eval set to the
  items within N prompt tokens without a GPU, into a directory other than the full set's; both record the full set's
  hashes, so a gate names the set it used.
- `tools/campaign_kl.py` runs `tensorfold serve` with the flags under test in process, teacher-forces a fixed eval
  set through the serial path and compares two dumps: KL(reference || candidate) on the reference's top 1,024 ids
  plus one tail bucket (a lower bound of the true KL, to float32 log-softmax rounding) and top-1 agreement.
  `gate GOLDEN OLD NEW --calibration CALIBRATION.json` is a non-inferiority test of two configurations against a
  golden reference, with 95% block bootstrap intervals (circular blocks within eval items) of
  KL(golden || new) - KL(golden || old) and of the top-1 agreement change. `calibrate GOLDEN BASE NAME=DUMP ...`
  derives its margins from 4 to 6 reorder-only variants of the base (the same declared math in another summation
  order): each margin is the largest absolute 95% bound of a variant's paired difference from the base (the largest
  deviation a numerically equivalent build shows at this eval size); delta_kl is reported in nats and as a
  percentage of the base's KL, in the record and in every calibrated gate result; the record keeps every
  variant's difference, interval and dump hash and a leave-one-out check (each variant judged with the others'
  margins) that counts false alarms. The record names its margin method (`ci_bound`); a gate refuses a record
  made under another rule or whose margins are not finite non-negative numbers (recalibrate). The gate fails
  when an interval lies wholly beyond its margin (a regression is established), passes when the upper KL bound
  and the lower agreement bound lie within the margins (improvements never fail), and is otherwise `incomplete`
  (an interval straddles its margin: more evidence, never a pass); without a calibration it reports the
  intervals as `uncalibrated`. The margins shrink with the eval set's item count, so eval sets are sized for
  sensitivity.
  Non-finite KL values (NaN or -inf log-probabilities) stop the comparison. Exit status 1 = fail, 3 = incomplete or
  uncalibrated, 4 = error (any refusal, written as status `error` with the reason; neither pass nor fail).
- `tools/campaign_golden.py` writes that golden reference: the eval set teacher-forced through the
  pre-quantization BF16 checkpoint with Hugging Face transformers, every decoder layer computed in float32 (TF32
  off for matmuls), in the campaign_kl dump format. `--rename CHECKPOINT_PREFIX=MODEL_PREFIX` loads a checkpoint
  that stores a module under another path; it holds items above 65,536 prompt tokens like the KL dump.
- The KL eval set (`campaign_kl.py dump --build`) holds the `--short` prompt sets, `--mid-depths` items (multi-chunk
  prefill; document review and document-to-code asks, thinking off and on, each on its own corpus window from
  `--corpus-start`) and `--long-depths` corpus prefixes. A build that would repeat an item name or use a thinking
  mode its `--profile` has no card for is refused before the model loads, and a depth the corpus cannot fill before
  any reply is sampled. `campaign_kl.py append BASE_GOLDEN BASE_EVAL NEW_GOLDEN NEW_EVAL OUT_DIR` adds items scored
  by a later golden session (built with `--short` naming only the new prompt sets) without rescoring the existing
  ones, into a directory other than the inputs'; both parts must share the checkpoint, model config, top-K, logits
  dtype, library versions, prefill chunk and precision, item names must be disjoint, and the result lists every
  part's hashes.
- `tools/campaign_trace.py` records one decode request under `torch.profiler` (Perfetto trace plus per-round GPU
  busy time, launches and host synchronizations). Set `--temperature`, `--top-k`, `--top-p` and `--seed` to
  profile the request's sampling policy; the default remains greedy. Warmup and capture use the same prepared
  policy, and sampled traces mark target probability extraction as well as sampling. A trace without actual
  CUDA kernels is an error. CPU stage durations and round boundaries use CPU annotations; `gpu_stages` reports
  separate inclusive GPU annotation ranges, which may overlap and are distinct from kernel busy time.
  Use a fresh `--out` directory. Profiled timings diagnose execution costs; compare unprofiled requests to measure
  performance.
- `tools/gemma4_cuda_head_bench.py --sampled` compares exact head variants against the incumbent's complete
  sequence at the same sampling mode and proposal geometry. Serial sequences also remain equal across proposal
  widths. Greedy serial/drafted identity and direct head-score bit checks remain required; sampled serial and
  drafted sequences, or sampled drafted sequences at different widths, may differ under rejection sampling.
  Its explicit `--pair-r8-r16` diagnostic binds the pinned AEON 26B checkpoint, FP8 DFlash at depth four,
  the Google template override and frozen 64K thinking-enabled inputs. Six mirrored paired blocks compare
  the existing R16 head with R8 while retaining only this same-authority pair's detached prompt snapshot
  across graph reconstruction. Full outputs, proposal counters, cache hits, transition costs and process
  memory are recorded. The target-only head screen does not select a winner; fixed 256-token ignore-EOS
  results require separate normal-EOS validation before promotion.
- `tools/gemma4_cuda_proposal_qualify.py --plan PLAN --out NEW_DIRECTORY` compares the finite Gemma proposal
  policies on an operator-sealed 48/8,451-token prompt pair. Its plan binds the immutable image, source hashes,
  inputs, sampling and request order. Probability-byte and complete-sequence proofs run separately from timing;
  every failed, partial and unrun outcome remains in the report. A screen does not select a production winner.
  Its six-seed, 256-token holdout prepares both policies in full proof requests, warms each prompt once, then
  times balanced ABBA/BAAB blocks with the complete prompt cached. It does not precondition every position by
  generating the identical completion first; timed sample counts and correctness gates remain unchanged.

Campaign identity and determinism rows now retain the typed token count of each
required response peer. This exposes partial replies without adding requests or
changing existing gate verdicts; [evidence boundaries](records/campaign-evidence.md)
describe the fields and separate qualification consumer requirements.

Teacher-forced KL dumps require successful CLI cleanup as well as completed
scoring; the temporary serving hook is restored on every outcome. See
[campaign evidence boundaries](records/campaign-evidence.md) for the unchanged
numerical contract and the separate model qualification requirements.

Campaign needle gates can optionally retain complete parsed request/reply evidence,
and determinism probes hold a rendered next turn whose reply cannot fit the served
context. Diagnostic substring recall remains separate from exact answer quality;
[evidence boundaries](records/campaign-evidence.md) describe the source-level change
and pending installed/model qualification.

### Logs, metrics, shutdown and restart

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/metrics
curl -fsS http://127.0.0.1:8080/stats
docker logs --tail 100 tensorfold-local
docker inspect tensorfold-local --format '{{json .State}}'

docker stop --timeout 120 tensorfold-local
docker start tensorfold-local
```

SIGTERM/SIGINT enter the CLI's cleanup path. Give cancellation and engine retirement time to finish; forcing a kill loses that graceful guarantee. After restart, repeat health, model listing and a consumed generation. `docker restart --timeout 120 tensorfold-local` is an alternative to stop/start. A restart keeps the existing image and arguments; changing context, expert budget, mounts or slots requires creating a container with the new configuration. Keep checkpoints read-only during service operation and retain matching compiler caches. Avoid deleting live cache/lock artifacts to solve a startup conflict.

Use bounded Docker log rotation for long-lived deployments; the GB10 Compose profile already configures it.

### Verification and development

The [verification Docker target](../deploy/gb10/Dockerfile) adds pinned pytest, Git for the isolated editable-update regression, maintained tests/tools, `CHANGELOG.md` and the statistics API reference, readable by unprivileged test workers. Git installation is bracketed by full foundation audits in that target:

Build it with the [foundation build command](../deploy/gb10/foundation.md#build-and-audit) (tag `tensorfold-fork:verification`), then:

```bash
docker run --rm --network none -e NVIDIA_VISIBLE_DEVICES=void --entrypoint python3 \
  tensorfold-fork:verification /opt/tensorfold-pins/foundation_guard.py run -- \
  python3 -m pytest -o pythonpath=tests -q tests/test_http_service_limits.py
```

This command uses the baked tests with pytest's development `src` path overridden; it does not replace an installed-wheel origin/audit proof. GPU, distributed, model-quality, performance and native-origin gates require their declared hardware and controlled receipts. Missing or skipped hardware checks remain unrun. Follow [CONTRIBUTING.md](../CONTRIBUTING.md), [the runbook](../RUNBOOK.md), [family interfaces](../src/tensorfold/families/README.md) and [CUDA kernel contracts](components/cuda-kernel-contracts.md) before changing numerical or ownership contracts.

The verification target's Git history (source `16ae6dfc`'s missing-Git failure,
the rebuilt Git-provisioned images and the pending clean full-suite rerun) is
recorded in the [GB10 guide](../deploy/gb10/README.md); the later CPU results are in
the [GB10 validation record](records/gb10-nvfp4-validation.md#composite-checks-and-remaining-scope).

The completed installed-origin Linux CPU qualification used normal verification image `sha256:aeef439e98eb2c885e5c131105e2d9b612410e81336d6fa63c36078eb6522b64`, with the Source06 wheel `80f1…` above, Python 3.12 and pytest 8.4.2. A read-only qualified fixture supplied maintained tests/tools while the package and native provider remained the normal installed copies. The qualified Source06 manifest contained **387 modules**; its **386-path Linux inventory** completed in **25 successful chunks**, totaling **6,369 cases**: **6,214 non-skipped passes**, **zero failures/errors**, and **155 explicit skips**. One additional Apple-only module with two tests was excluded off target. Skips remain unrun for their declared targets; CPU source/fake controls do not qualify GPU/model numerics, Apple execution or true two-GPU behavior.

The successful evidence combines 16 original chunks, eight corrected-fixture reruns and one final Dense EXL3 cleanup-fixture rerun, each retaining its original source/fixture identity. The full 1,033-file read-only fixture passed native UID-1000 readability/hash checks before and after the final rerun. Current baseline generation and CLI/API evidence is recorded above. The closed notification, full-request expert-arena and aggregate-room-clipping decisions retain the original policies. The selected Rotor7 native/model proofs and completed frozen shipping qualification remain separate from this Source06 Linux CPU snapshot.

The selected Rotor7 source adds [a maintained native GPU test module](../tests/cuda/test_rotor_lookup_exact.py); the earlier 6,214 CPU passes do not certify every module or decoder path in the changed current tree. Its native/model evidence is separate; the fresh installed-origin and shipping results are recorded above.

The verification target copies the maintained changelog into `/opt/TensorFold`. The completed CPU results above used the qualified read-only fixture; they do not certify this packaging change. The frozen verification image passed those baked update/public-permissions checks without a checkout mount, as recorded above.

### Keep the fork and upstream changes manageable

The built-in `tensorfold update` checks this fork's published releases; it never selects upstream native releases. An unavailable fork release is an explicit failure. Manage this fork through Git and rebuild its image instead; disable automatic startup update checks in deployed examples.

```bash
git remote add upstream https://github.com/ashhart/TensorFold.git
git fetch upstream
git switch python-0.6
git switch -c integrate-upstream
git merge upstream/python-0.6
```

Add the remote only once; merge `upstream/python-0.6`; upstream `main` is a different native engine. Resolve conflicts while preserving fork contracts, update all affected help/tests/docs, run the applicable gates and review the merge before pushing. Rebuild a new image tag and record its source/image IDs. Preserve the previous image and configuration, stop the old service, and start the new image on the intended port. Confirm health and complete generations before removing the old container; restore the previous image/configuration if validation fails. Do not patch installed dependency trees inside a running image.

## Development governance and repository status

Development is now governed by the [canonical ProviderOne implementation design](../ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md)
and its unchanged companion documents in [ProviderOne Implementation Docs](../ProviderOne%20Implementation%20Docs/).
SC117/V100 is the immediate delivery priority while selected existing profiles,
including GB10, retain their scoped contracts. The [source-to-contract status map](providerone/implementation-status.md)
separates requested, source-implemented, qualified and effective behavior.
The [same-hardware 1Cat-vLLM optimization survey](records/trials/onecat-friend-v100-optimizations.md)
catalogues a separately tuned 8x V100 1Cat-vLLM deployment (Flash-Next and DeepSeek-V4.1):
verified gains, rejected paths and a ranked TensorFold adoption list.

This is an authority/source-baseline checkpoint, not a package or runtime
rebrand. Current TensorFold imports, CLI, native names, images and remotes keep
their actual identities until a coherent, verified transition. Historical
receipts and names remain evidence at their original source/image/workload;
older CPU totals do not qualify this checkout. The legacy V100 design path is
a pointer, not a second full contract. Companion experiments remain conditional
under the governing design. Existing untracked `!` drafts are not maintained
authority and are not part of this checkpoint.

The [development handoff checkpoint](records/development-checkpoint.md) records the
preserved V100 trials, research drafts and known unfinished comparison controls.
Their inclusion on `python-0.6` preserves ongoing development; combined target
qualification remains separate from the qualified production images.

The [branch consolidation](records/branch-consolidation.md) hardens benchmark
publication, new tool-definition validation and optional segment-cache failure
accounting, removes an unused normal-round FIFO snapshot, and adds a separate
finite GGML projection fixture. The Dense native 32 wrapper also validates its
input/output contract and publishes raw-copy mutation metadata. Its CUDA math,
default selection and prepared entry points are unchanged. The explicitly
prepared native owner fills descriptor words through a retained host view with
separately accounted metadata; pinned payload, DMA and device math stay intact.
Installed SM70/model qualification remains pending; Tail/Pool preparation stays
in a qualification patch. No deployment profile or measured gain is promoted.
The fresh `d3fb277d` installed application passed 654 affected CPU tests with
zero skips. Its Dense native 32, pinned descriptor, paged-attention, query-pack
and reference-arithmetic component checks also passed on V100. Prepared/graph,
physical-resource and model gates remain open; see the
[remaining consolidation work](records/branch-consolidation.md#remaining-work).

## Documentation upkeep and license

**Maintainers and agents must update the README and this reference in the same change** when public capabilities, supported models or tested hardware, flags/defaults, build/deployment commands, qualified performance or validation status change. Update the affected CLI help, API, recipes, deployment guide and [CONTRIBUTING.md](../CONTRIBUTING.md) coherently. Every measured claim needs its actual source/image, hardware, workload and quality settings. Keep private experiments separate from maintained examples, and leave unrun gates explicit. Repository guidance is in [AGENTS.md](../AGENTS.md).

TensorFold is Apache-2.0 from 0.6.0; see [LICENSE](../LICENSE), [NOTICE](../NOTICE) and [third-party notices](../THIRD_PARTY_NOTICES.md). Earlier code retains its [MIT notice](../LICENSES/MIT.txt). Model weights, draft models and third-party components keep their own license terms.

The 1Cat SM70 expert components and packing adapters include their Apache-2.0
license and provenance notice in package data alongside the native sources. Preserve these notices
when redistributing that component; inclusion does not select a serving path.

## Contributors

Thank you to everyone who has sent TensorFold a pull request, a measurement or a bug report:

[@0mao0](https://github.com/0mao0),
[@321sssrt-bit](https://github.com/321sssrt-bit),
[@aditya1503](https://github.com/aditya1503),
[@AdrianBinDC](https://github.com/AdrianBinDC),
[@akol1](https://github.com/akol1),
[@Alexbob0](https://github.com/Alexbob0),
[@anvilsong](https://github.com/anvilsong),
[@Arminova](https://github.com/Arminova),
[@b-ostrov](https://github.com/b-ostrov),
[@barelyworkingcode](https://github.com/barelyworkingcode),
[@Benjamin-Wegener](https://github.com/Benjamin-Wegener),
[@benthecarman](https://github.com/benthecarman),
[@benwilson](https://github.com/benwilson),
[@BHCC2025](https://github.com/BHCC2025),
[@Bizuayeu](https://github.com/Bizuayeu),
[@BlivionIaG](https://github.com/BlivionIaG),
[@BobClawblaw](https://github.com/BobClawblaw),
[@borodach23](https://github.com/borodach23),
[@Boscoeuk](https://github.com/Boscoeuk),
[@boxabirds](https://github.com/boxabirds),
[@brandonmmusic-max](https://github.com/brandonmmusic-max),
[@bunnyfu](https://github.com/bunnyfu),
[@CerebralCoding](https://github.com/CerebralCoding),
[@cesarswong](https://github.com/cesarswong),
[@chadhurley25075-png](https://github.com/chadhurley25075-png),
[@chaog992](https://github.com/chaog992),
[@Charlie-Louis](https://github.com/Charlie-Louis),
[@Chedrian07](https://github.com/Chedrian07),
[@chris247474](https://github.com/chris247474),
[@christrade215](https://github.com/christrade215),
[@crescit](https://github.com/crescit),
[@cshintov](https://github.com/cshintov),
[@cwschroeder](https://github.com/cwschroeder),
[@DakotaTexas](https://github.com/DakotaTexas),
[@danyo1399](https://github.com/danyo1399),
[@Deesha08](https://github.com/Deesha08),
[@Defilan](https://github.com/Defilan),
[@DevRico003](https://github.com/DevRico003),
[@di37](https://github.com/di37),
[@drowzeys](https://github.com/drowzeys),
[@ecohash-co](https://github.com/ecohash-co),
[@edurdias](https://github.com/edurdias),
[@eleqtrizit](https://github.com/eleqtrizit),
[@ericlsimplifi](https://github.com/ericlsimplifi),
[@EugeneClaw](https://github.com/EugeneClaw),
[@feni6](https://github.com/feni6),
[@gbgbgbg](https://github.com/gbgbgbg),
[@GDACONSULT](https://github.com/GDACONSULT),
[@gecobattya](https://github.com/gecobattya),
[@gilby](https://github.com/gilby),
[@Gogo6969](https://github.com/Gogo6969),
[@gprot42](https://github.com/gprot42),
[@GraithSecurity](https://github.com/GraithSecurity),
[@grantoverton](https://github.com/grantoverton),
[@grearjake-star](https://github.com/grearjake-star),
[@greatyingzi](https://github.com/greatyingzi),
[@harrisonfriia](https://github.com/harrisonfriia),
[@haxudev](https://github.com/haxudev),
[@heitke](https://github.com/heitke),
[@hichaiuse](https://github.com/hichaiuse),
[@ivanfioravanti](https://github.com/ivanfioravanti),
[@jasontitus](https://github.com/jasontitus),
[@jayleaton](https://github.com/jayleaton),
[@jeffpeng3](https://github.com/jeffpeng3),
[@jeidbugs404](https://github.com/jeidbugs404),
[@jetnet](https://github.com/jetnet),
[@jkuepker](https://github.com/jkuepker),
[@johnymoo](https://github.com/johnymoo),
[@JordiPosthumus](https://github.com/JordiPosthumus),
[@JRaxworthy](https://github.com/JRaxworthy),
[@jregan-beasley-smc](https://github.com/jregan-beasley-smc),
[@jschmied](https://github.com/jschmied),
[@juliankang4](https://github.com/juliankang4),
[@kingjamez](https://github.com/kingjamez),
[@kky42](https://github.com/kky42),
[@lcgutierrez](https://github.com/lcgutierrez),
[@LECYWZA](https://github.com/LECYWZA),
[@lijian1999](https://github.com/lijian1999),
[@liumorrisclaw](https://github.com/liumorrisclaw),
[@LXD-8](https://github.com/LXD-8),
[@m-naoki-m](https://github.com/m-naoki-m),
[@mapamalu](https://github.com/mapamalu),
[@mcclanahanaman](https://github.com/mcclanahanaman),
[@MESevenJourney](https://github.com/MESevenJourney),
[@mgoldwasser](https://github.com/mgoldwasser),
[@MiaAI-Lab](https://github.com/MiaAI-Lab),
[@mikolaj92](https://github.com/mikolaj92),
[@millaguie](https://github.com/millaguie),
[@Mirrdhyn](https://github.com/Mirrdhyn),
[@Moutonc](https://github.com/Moutonc),
[@MovieMaker93](https://github.com/MovieMaker93),
[@mrpmorris](https://github.com/mrpmorris),
[@MV10](https://github.com/MV10),
[@NeoAiLabs](https://github.com/NeoAiLabs),
[@Nipale-ai](https://github.com/Nipale-ai),
[@nood-co1](https://github.com/nood-co1),
[@nullburn](https://github.com/nullburn),
[@olexale](https://github.com/olexale),
[@omar16100](https://github.com/omar16100),
[@optimisme](https://github.com/optimisme),
[@outcastofmusic](https://github.com/outcastofmusic),
[@paragontasx](https://github.com/paragontasx),
[@peacockesq](https://github.com/peacockesq),
[@philip-pentatonic](https://github.com/philip-pentatonic),
[@plotarmordev](https://github.com/plotarmordev),
[@pmeenan](https://github.com/pmeenan),
[@pulseandthread](https://github.com/pulseandthread),
[@quigles1977](https://github.com/quigles1977),
[@rafafortes](https://github.com/rafafortes),
[@raymondkpwong](https://github.com/raymondkpwong),
[@robertpitt](https://github.com/robertpitt),
[@RoscoeTT](https://github.com/RoscoeTT),
[@salmanarshad321](https://github.com/salmanarshad321),
[@samwang0041-star](https://github.com/samwang0041-star),
[@sanjaibalajee](https://github.com/sanjaibalajee),
[@satindergrewal](https://github.com/satindergrewal),
[@scottleimroth](https://github.com/scottleimroth),
[@sethforprivacy](https://github.com/sethforprivacy),
[@sfxnz](https://github.com/sfxnz),
[@shantanugoel](https://github.com/shantanugoel),
[@simon-lin88](https://github.com/simon-lin88),
[@simonmd](https://github.com/simonmd),
[@spenchey](https://github.com/spenchey),
[@squarrier](https://github.com/squarrier),
[@ss-cong](https://github.com/ss-cong),
[@styles01](https://github.com/styles01),
[@SxMShaDoW](https://github.com/SxMShaDoW),
[@sxuff](https://github.com/sxuff),
[@taussoe](https://github.com/taussoe),
[@tfolkman](https://github.com/tfolkman),
[@ThinkOffApp](https://github.com/ThinkOffApp),
[@Thotheris](https://github.com/Thotheris),
[@tinyapps](https://github.com/tinyapps),
[@tolewis](https://github.com/tolewis),
[@tomByrer](https://github.com/tomByrer),
[@tonydehnke](https://github.com/tonydehnke),
[@tournierjc](https://github.com/tournierjc),
[@tpischke](https://github.com/tpischke),
[@urtho](https://github.com/urtho),
[@vcruz305](https://github.com/vcruz305),
[@vinicius-symetrix](https://github.com/vinicius-symetrix),
[@wojo](https://github.com/wojo),
[@xjqx2z](https://github.com/xjqx2z),
[@Yuepixel](https://github.com/Yuepixel),
[@YvesLaRose](https://github.com/YvesLaRose).
