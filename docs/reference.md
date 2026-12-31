# ProviderOne reference

[Project overview](../README.md) · [Documentation index](README.md)

The reference for building ProviderOne, choosing its flags and running it: container builds, supported models, every option of
`providerone serve`, experts in system memory, context length, KV cache formats, client behavior and operation. The
[recipes](recipes/README.md) hold the tested command for each model, the [API reference](api.md) the requests a client can send.
Measurements are in the [measurement archive](records/measurement-archive.md). Run commands from the root of the checkout unless a
section names another directory.

| Topic | Sections |
| --- | --- |
| Install | [Platforms](#platforms-and-runtime), [container stack](#pinned-container-stack), [build and run](#build-and-run-the-nvidia-container), [source installation](#source-installation) |
| Models | [Models and formats](#supported-models-and-formats), [GPUs and streams](#gpus-and-streams), [exact drafting](#exact-speculative-decoding) |
| Flags | [Service](#service-generation-and-admission), [drafts and precision](#drafts-parallelism-and-precision), [cache, memory and vision](#cache-memory-and-vision), [Gemma 4](#gemma-4-options), [Flash Next on V100](#flash-next-options-on-v100), [DeepSeek-V4.1 experts](#deepseek-v41-expert-balance), [environment variables](#environment-variables), [other commands](#other-commands) |
| Memory | [Experts in system memory](#ram-backed-expert-cache), [context and YaRN](#context-rope-and-yarn), [KV cache formats](#kv-cache-formats) |
| Use and operate | [API and clients](#api-and-client-behavior), [logs and restarts](#logs-metrics-shutdown-and-restart), [measure speed](#measure-your-deployment), [run the tests](#verification-and-development), [update](#update) |

## Platforms and runtime

| Target | Runtime |
| --- | --- |
| Linux AMD64, Ada or newer | CUDA 13 container for AMD64. Measured on an RTX PRO 2000 Blackwell with 16 GB VRAM and 64 GB system RAM. |
| Linux ARM64, DGX Spark/GB10 | CUDA 13 container for ARM64, unified memory. |
| Linux AMD64, V100 (SM70) | A separate stack built from source with CUDA 12.x: the [V100 source foundation](../deploy/v100/source-foundation.md). The CUDA 13 wheels do not run on a V100. |

A source installation needs CPython 3.15.2 and a compiler for the native Linux file-owner extension.

The CUDA backend refuses a GPU below compute capability **8.9** at startup, except for the V100 lanes. Some kernels need more:

| Feature | Compute capability |
| --- | --- |
| FP8 math | 8.9 |
| Cluster kernels | 9.0 |
| Native NVFP4 checkpoint math | 12.x. Other GPUs run BF16 activations against the stored weights where that path exists. |
| Attention cache of Qwen3.8-27B and Qwen3.6 MoE | CUDA virtual memory with a mapping granule that divides 2 MiB; startup refuses anything else before it loads weights ([cache memory](recipes/cuda.md#cache-memory)) |

Which card ran which format is in the [CUDA recipe](recipes/cuda.md). A build for an architecture is not a test on it: do not assume
that another Ada, Hopper or Blackwell card has the coverage of the measured one.

### Pinned container stack

The [Dockerfile](../deploy/gb10/Dockerfile) for GB10 and x86 GPUs from Ada on uses the CUDA **13.4.3** cuDNN development image and
official nightly wheels. The pin files hold the base digests and the hash of every wheel, and they are authoritative.

| Target | Torch | TorchVision | Triton | Pins |
| --- | --- | --- | --- | --- |
| AMD64 | `2.16.0.dev20261111+cu134` | `0.30.0.dev20261111+cu134` | `3.9.0+gitb7ddcf86` | [AMD64 pins](../deploy/gb10/nightly-pins-amd64.json) |
| ARM64 | `2.17.0.dev20261201+cu134` | `0.30.0.dev20261201+cu134` | `3.9.0+gitb7ddcf86` (2026-11-27 republished wheel) | [ARM64 pins](../deploy/gb10/nightly-pins.json) |

- Both use CPython 3.15.2, pip 26.3, cuSPARSELt 0.10.0.12-1 and NVSHMEM 3.8.0-1. Matching lock files are installed with hash checks,
  and a pin file of the wrong architecture is refused.
- The image contains the toolchain that compiles kernels at the first start, and no model weights. Its compiler caches are
  separate for each architecture and CUDA/Torch/Triton version.
- What protects the base packages, and how to refresh a pin: [managed foundation](../deploy/gb10/foundation.md). What was tested
  with which stack: [refresh of 2026-11-11](../deploy/gb10/history/foundation-refresh-20261111.md) and [ARM64 re-lock of
  2026-12-01](../deploy/gb10/history/foundation-refresh-20261201.md). The stack of October 2026 is
  [archived](../deploy/gb10/history/20261006/README.md).
- A V100 needs the [CUDA 12.x stack](../deploy/v100/source-foundation.md) instead.

On the host, install [Docker Engine](https://docs.docker.com/engine/install/), an NVIDIA driver that fits the image, and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Its guide
covers `nvidia-ctk runtime configure --runtime=docker` and the restart of the Docker daemon. The image's launcher checks the
driver at each start. That a GB10 driver works does not prove the same for every desktop driver.

## Build and run the NVIDIA container

Choose by GPU, not by CPU architecture:

| GPU | Guide |
| --- | --- |
| DGX Spark/GB10 | [GB10 deployment](../deploy/gb10/README.md) |
| One discrete GPU from Ada on, as a persistent service with the full 262,144-token window | [Discrete-GPU Compose guide](../deploy/discrete-gpu/README.md) |
| Eight V100s | [DeepSeek-V4.1](../deploy/v100/ds41/README.md), [Flash Next and Gemma 4](../deploy/v100/README.md), both on the [source-built stack](../deploy/v100/source-foundation.md) |

The walkthrough below is for a **native AMD64 host with a 16 GB GPU and 64 GB of RAM**. It serves a Flash Next EXL3 checkpoint
with a 2,048-token context, four shared decode slots and its experts in system memory. If your host has less room, startup refuses
the configuration.

### 1. Clone and build

```bash
git clone --branch python-0.6 https://github.com/kklouzal/ProviderOne.git
cd ProviderOne || exit
git rev-parse HEAD
```

[Prepare the pinned inputs](../deploy/gb10/foundation.md#prepare-the-tracked-selected-inputs) with `P1_BUILD_ARCH=amd64` (or
`arm64` on an ARM64 builder). That block copies the pin files, downloads the interpreter and two native packages and checks their
SHA-256. Keep its variables in the same shell. Then build the `runtime` target with the [build
command](../deploy/gb10/foundation.md#build-and-audit), tagged `providerone-fork:local`, and note the image ID:

```bash
docker image inspect providerone-fork:local --format '{{.Id}}'
```

`P1_BUILD_JOBS` comes from the builder's CPU count (`nproc`); set it yourself for a remote builder. `SOURCE_REVISION` is only a
label: an image built from edited files does not equal that commit.

Check that the container sees the GPU. If `--gpus all` picks the wrong device on a host with GPUs of several vendors, use the
[explicit UUID or CDI selection](../deploy/discrete-gpu/README.md).

```bash
docker run --rm --gpus all --entrypoint python3 providerone-fork:local \
  /opt/harness/cuda_entrypoint.py python3 -c \
  'import torch; print(torch.__version__); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_capability(0)); print(torch.cuda.mem_get_info())'
```

### 2. Download a model at a known revision

The checkpoint of this example takes about **62.8 GB** on disk, its mapped n-gram file included. Review the model's license. The
command needs network access and no GPU. Use absolute host paths.

```bash
P1_MODELS=/absolute/path/to/providerone-models
P1_CACHE=/absolute/path/to/providerone-kernel-cache
mkdir -p "$P1_MODELS" "$P1_CACHE"

docker run --rm --entrypoint python3 \
  --mount "type=bind,src=$P1_MODELS,dst=/models" \
  providerone-fork:local -c \
  'from huggingface_hub import snapshot_download; snapshot_download(repo_id="turboderp/Qwen3.8-Flash-Next-exl3", revision="65c895314393431c09050b2e04e250836b3a6eb4", local_dir="/models/Qwen3.8-Flash-Next-exl3")'
```

For a repository that needs a login, set `HF_TOKEN` on the host and add `-e HF_TOKEN`. Keep it out of logs and shell history. Do not
change model files while a server uses them.

### 3. Launch

```bash
docker run -d --name providerone-local --gpus all \
  --memory 56000000000 --memory-swap 56000000000 --pids-limit 512 \
  -p 127.0.0.1:8080:8080 \
  -e MAX_JOBS="$P1_BUILD_JOBS" -e HF_HUB_OFFLINE=1 \
  -e PROVIDERONE_NO_UPDATE_CHECK=1 \
  --mount "type=bind,src=$P1_MODELS/Qwen3.8-Flash-Next-exl3,dst=/model,readonly" \
  --mount "type=bind,src=$P1_CACHE,dst=/cache" \
  providerone-fork:local serve /model --name local \
  --host 0.0.0.0 --port 8080 --thinking-budget 0 \
  --parallel 4 --context 2048 --max-tokens 128 --vram-experts auto --kv-dtype int8 \
  --mtp-drafts 4 --mtp-confidence 0.5 --yarn-factor 2 \
  --max-http-connections 32 --max-pending-requests 8 --no-thinking

docker logs --tail 100 -f providerone-local
```

| Setting | Why |
| --- | --- |
| `--memory`, `--memory-swap` | 56 decimal GB, about 52.2 GiB, for the tested 64 GB host. Equal values [allow no extra swap](https://docs.docker.com/engine/containers/resource_constraints/). |
| `--kv-dtype int8` | Saves memory and changes the output. The default is BF16. |
| `--mtp-drafts 4 --mtp-confidence 0.5 --yarn-factor 2` | Settings of this example, not defaults. |
| `--max-http-connections 32 --max-pending-requests 8` | Example limits. Both are unlimited by default. |
| `--no-thinking` | Turns the template's reasoning off to keep the example short. |
| `-p 127.0.0.1:8080:8080` | The server listens on all interfaces inside the container; this publishes it on loopback only. Set [API keys](api.md#api-keys) before you open it to a network. |

- The image's entrypoint takes only `serve MODEL ...`. Use a [source installation](#source-installation) for the other
  subcommands. It also checks that the installed package is ProviderOne **0.6.6**.
- The container runs as root. For `--user`, the model must be readable and `/cache` writable for that user; running without root
  is not tested in general.
- Keep `/cache` between restarts, or every start compiles the kernels again.

### 4. Check a real answer

Loading and the first compilation can take several minutes. Watch the log until startup completes, then ask for the health, the
model ID and one complete answer each without and with streaming:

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

A healthy listener alone proves little. Before you raise a limit, look at the context, the admission and the cache sizes that the
log and `/stats` report.

## Source installation

Use an environment with the CUDA, Torch, Triton and compiler versions of your deployment guide, then install the checkout:

```bash
python3.15 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[grammar,vision]'
providerone models
```

`grammar` adds structured output, `vision` image and video input. Continue with the [runbook](../RUNBOOK.md) and the
[recipe](recipes/README.md) of your model.

## Supported models and formats

The table lists what the engines read. It does not promise that a checkpoint fits your machine; the recipe of a model names the
tested combinations.

| Model | Example checkpoint | Hardware | Drafting |
| --- | --- | --- | --- |
| DeepSeek-V4.1-Flash GGUF ([recipe](recipes/deepseek-v41-v100.md)) | 1214 in the upstream llama.cpp `deepseek41` layout, 1017 in the ISTA layout: GSQ-RCO IQ2_XXS backbone and IQ4_NL Engram, which stays in host RAM (a separate file, or a tensor of an upstream-layout backbone) | Eight V100s, `--tp 8`, 1,048,576-token context, images with `--vision` | DSpark (1214 GGUF, or a local 1017 bundle), greedy and sampled |
| Gemma 4 26B-A4B ([recipe](recipes/gemma-4.md), [ModelOpt](recipes/gemma-4-26b-modelopt.md)) | AEON-7 CT NVFP4, ModelOpt NVFP4, or affine mixed 4/6-bit (zecanard) | One SM 12.x GPU (affine: 8.9), or eight V100s with `--tp 8` (AEON-7 only, images and video with `--vision`) | `z-lab/gemma-4-26B-A4B-it-DFlash` |
| Gemma 4 E2B ([recipe](recipes/gemma-4-e2b.md)) | BF16 | GB10 only; **today's GB10 image refuses it** (see the recipe) | `rasyosef/gemma-4-E2B-it-dflash2` |
| Gemma 4 E4B ([recipe](recipes/gemma-4-e4b.md)) | `DavidAU/gemma-4-E4B-it-The-DECKARD-V2-Strong-HERETIC-UNCENSORED-Thinking` | GB10 only, BF16 or an own NVFP4 export; **today's GB10 image refuses it** (see the recipe) | Native Google assistant or EAGLE3, named with `--drafter` |
| Qwen3.8 Flash Next ([recipe](recipes/qwen3.8-flash-next.md)) | `TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP` | One GPU, or two with `--tp 2` | Included MTP and context copies |
| Flash Next EXL3, experimental | `turboderp/Qwen3.8-Flash-Next-exl3`, branch `3.05bpw_h5_ng5` | One GPU | Included MTP and context copies |
| Flash Next NVFP4 | `local-inference-lab/Qwen3.8-Flash-Next-NVFP4`, `RadixArk/Qwen3.8-Flash-Next-NVFP4` | One GPU | Included MTP and context copies |
| Flash Next mixed GGUF ([profile](../deploy/v100/README.md)) | Huihui UD-Q4_K_XL V2, local shards | V100, `--tp 1`, 2, 4 or 8; validated on eight | The matching stock MTP head, or DSpark |
| Qwen3.8-27B ([recipe](recipes/qwen3.8-27b.md)) | `TensorFold/Qwen3.8-27B-MLX-4bit` | One GPU, or two with `--tp 2` | `z-lab/Qwen3.8-27B-DFlash2` and context copies |
| Qwen3.8-27B NVFP4 | `nvidia/Qwen3.8-27B-NVFP4`, `AEON-7/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-NVFP4-MIXED` | One GPU | as above |
| Qwen3.8-27B EXL3, experimental | `turboderp/Qwen3.8-27B-exl3`, branches `3.00bpw` and `4.00bpw` | One GPU | as above |
| Qwen3.6-35B-A3B ([recipe](recipes/qwen3.6-moe.md)) | `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP` | One GPU | Included MTP |
| Qwen3.6-35B-A3B CT NVFP4 | `AEON-7/Qwen3.6-35B-A3B-heretic-NVFP4` | One SM 12.x GPU; experts go to system memory when they do not fit | `z-lab/Qwen3.6-35B-A3B-DFlash` |
| GLM-5.3-Flash ([recipe](recipes/glm-5.3-flash.md)) | `TensorFold/GLM-5.3-Flash-MLX-4bit-MTP`; experimental: `Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw` | Two GPUs with `--tp 2`; `--tp 4` is accepted | MTP; optional `incoai/GLM-5.3-Flash-DFlash2` (non-commercial license) |
| Nemotron 3.5 Lightning ([recipe](recipes/nemotron-3.5.md)) | `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit` | One GPU, or two with `--tp 2` | Included MTP |

The `TensorFold/` repositories were named `Vontra/` before October 2026. Old names redirect on Hugging Face, and downloads made
under them are still found.

What the weight readers accept (more in [quantized checkpoints](quantization.md)):

| Family | Weights |
| --- | --- |
| Qwen3.8-27B | Affine 2, 3, 4, 5, 6 or 8-bit with groups of 32, 64 or 128, also mixed by layer; EXL3; NVFP4 and FP8 |
| Flash Next | Affine 4-bit in groups of 32; EXL3 of any width per tensor; NVFP4 experts and block-scaled FP8 linears; GGUF on V100. Without an MTP head add `--no-drafts`, or on V100 the separate stock head |
| Qwen3.6 MoE | Affine 4-bit in groups of 64; CT NVFP4 |
| GLM | Affine 4-bit in groups of 64; the EXL3 checkpoint above |
| Nemotron | Affine 4-bit in groups of 64, with its MTP head unless you pass `--no-drafts` |
| Gemma 4 26B | Affine mixed 4/6-bit in groups of 64 with a 6-bit tied head; CT NVFP4 with calibrated FP4 activations (SM 12.x, or the V100 lane); ModelOpt NVFP4 |

Other combinations are refused before the weights load. Model weights and draft models keep their own licenses, see the
[third-party notices](../THIRD_PARTY_NOTICES.md).

### GPUs and streams

| Family | GPUs | Requests decoded together (`--parallel`) |
| --- | --- | --- |
| DeepSeek-V4.1 | `--tp 8` | 1 to 32 |
| Gemma 4 26B | one | 1 |
| Gemma 4 26B on V100 | `--tp 8` | 1 to 32 |
| Gemma 4 E2B, E4B | one | 1 |
| Flash Next (affine, EXL3, NVFP4) | one | several |
| Flash Next with experts on up to four GPUs of one host | `--tp 1 --expert-ranks 2` to `4`, affine and NVFP4 only | several |
| Flash Next affine on two GPUs | `--tp 2` | 1 |
| Flash Next GGUF on V100 | `--tp 1`, 2, 4 or 8 | several |
| Qwen3.8-27B | `--tp 1` or 2 | several |
| Qwen3.6 MoE | one | several |
| GLM | `--tp 2` or 4 | 1 |
| Nemotron | `--tp 1` or 2 | 1 |

A family with a limit of 1 queues further requests. How to start two hosts is in the [runbook](../RUNBOOK.md#nvidia-gpus), eight
V100s in [their guide](../deploy/v100/README.md).

### Exact speculative decoding

- **Greedy replies** with drafts equal the serial replies of the same engine. DeepSeek-V4.1 on V100 is the
  [exception](api.md#reproducibility-on-deepseek-v41-cuda), with a quality gate of its own.
- **Sampled replies** with DFlash follow the target's distribution (rejection sampling), but the tokens can differ from a serial run
  with the same seed. The same seed and configuration repeat the same reply.
- `"draft": false` in a request selects the serial reference.
- "Equal" always means the same engine, weights, runtime versions, precision, KV format and request. Another weight or KV format,
  another runtime or another number of GPUs computes slightly different numbers.
- DFlash and DSpark drafters refuse a nonfinite confidence score instead of drafting from it.

### Captured decode rounds

Flash Next (with several streams), Gemma 4 `--tp 8` and DeepSeek-V4.1 record their decode rounds as CUDA graphs at startup and
replay them. `--no-graphs` turns that off.

- Flash Next takes the memory for graphs from what is left after one complete context window, snapshots, workspace and the memory
  floor. `PROVIDERONE_MULTI_GRAPH_MIB` sets a limit in MiB instead; `0` captures nothing. The startup log names the budget and why
  capturing stopped.
- A round with a prompt pass, an image or the RotorQuant7 lookup decoder, and a round outside the budget, runs without a graph and
  gives the same bits. With `--vram-experts` nothing is captured.
- On V100 the [execution profile](components/execution-profile-manifest.md) selects the graphs of Flash Next.

## Configuration

`providerone serve --help` prints every option of your version. In these tables:

- "Unset" means that the feature is off or that the engine decides.
- An option that a model or GPU does not support stops the start with a message. It is never ignored silently.
- Defaults of the model come from its [metadata](model-metadata.md): sampling, reply length, end tokens, chat template, declared
  precision. An explicit option wins, and a request can override the generation defaults.
- GiB options are binary (1 GiB = 1,073,741,824 bytes).
- "V100 `--tp 8`" means Gemma 4 or DeepSeek-V4.1 on eight V100s.

### Service, generation and admission

| Flags | Default and rule |
| --- | --- |
| `-h`, `--help` | Show the help. |
| `--backend auto\|cuda` | `auto`. Both select CUDA. |
| `--host`, `--port` | `127.0.0.1`, `8080`. In a container use `--host 0.0.0.0` and publish the port. |
| `--name ID`, `--alias ID` | The model's own name; `--alias` adds names and can be repeated. |
| `--name-priority ID=background` | None. Requests that name this ID run in the background unless they set a priority. Repeatable. |
| `--api-key KEY`, `--api-key-file FILE` | None: no login. Repeat `--api-key`, or give a file with restricted permissions, one key or `label: key` on a line. The file is read again while the server runs ([API keys](api.md#api-keys)). |
| `--metrics-open` | Off. Lets `/metrics` and `/stats` answer without a key. |
| `--max-http-connections N` | Unset: no limit. Counts idle keep-alive connections too. Further connections wait in the listen backlog. |
| `--max-pending-requests N` | Unset: no limit. Counts every unfinished generation request: in preparation, queued, running, or cancelled and not yet released. One more gets HTTP 503. |
| `--max-pending-requests-per-principal N` | Unset. The same limit for each API key; needs `--max-pending-requests` and API keys. |
| `--queue-timeout-s S` | Unset: requests wait without a limit. Gemma 4 `--tp 8`, and Flash Next on eight V100s: a request that got no slot by then gets HTTP 503. |
| `--shutdown-drain-s S` | `45`. The first SIGTERM starts a drain: new generation requests get HTTP 503 with `Retry-After`, admitted ones may finish for `S` seconds, then the rest end with an error event. A second signal closes at once. Give `docker stop -t` at least `S` + 15; more with [`--kv-persist-dir`](#cache-memory-and-vision). |
| `--context N` | Unset or `0`: the largest window up to the model's own that fits into memory. A number that does not fit stops the start. Prompt plus reply ([context](#context-rope-and-yarn)). |
| `--max-tokens N` | `max_new_tokens` of the checkpoint's `generation_config.json`, else 4,096; DeepSeek-V4.1 262,144. The reply limit of a request that names none. |
| `--eos-token-id ID` | The end tokens of model, generation and tokenizer metadata. Repeat it to replace that set. |
| `--chat-template FILE`, `--chat-template-name NAME` | The checkpoint's template; with several, `default` or `tool_use` is chosen for each request. Give one of the two flags, not both. |
| `--tokenizer FILE` | The checkpoint's `tokenizer.json`. Uses FILE if its vocabulary, merges and added tokens are equal, for a fine-tune with an altered pre-tokenizer ([example](recipes/qwen3.8-27b.md#aeon-mixed-nvfp4-export)). One GPU, not with `--vision`. |
| `--temperature`, `--top-p`, `--top-k`, `--min-p` | The checkpoint's `generation_config.json`, else 0 (greedy), 1, 0 and 0, which means off. DeepSeek-V4.1: temperature 1 and top-p 1. Temperature 0 or top-p 0 is greedy. `--top-p` and `--min-p` must lie between 0 and 1. |
| `--presence-penalty`, `--frequency-penalty`, `--repetition-penalty` | 0, 0 and the checkpoint's `repetition_penalty`, else 1 (off). Ranges -2 to 2, -2 to 2 and above 0. Only [some engines](api.md#penalties) apply them; the others name the default they drop at startup and refuse a request that asks for one. |
| `--thinking`, `--no-thinking` | On, where the chat template has a thinking switch. |
| `--reasoning-effort low\|medium\|high\|xhigh` | The template's default. A level that the template does not name becomes the nearest one it names, upwards on a tie. |
| `--thinking-budget N` | `0`: no limit. A positive number closes the reasoning after N tokens. |
| `--thinking-loop-guard` | Off. Closes the reasoning once its text repeats itself ([thinking loop guard](api.md#thinking-loop-guard)). |
| `--api-record-store PATH`, `--api-record-limits FILE` | Unset. Keep Responses and Conversations in a database, with quotas from a JSON file. Give both, and `--max-http-connections` ([durable conversations](api.md#durable-conversations-and-quotas)). |
| `--no-update-check` | Off: the start asks GitHub for a newer release. |

The limits count requests and connections, not bytes. Flash Next on eight V100s cannot start without `--max-pending-requests` and
`--max-http-connections`; its [Compose profile](../deploy/v100/README.md#production-launch-compose-default) sets both.

### Drafts, parallelism and precision

| Flags | Default and rule |
| --- | --- |
| `--parallel N\|auto` | `auto`: one request at a time. Exceptions: Flash Next GGUF on V100 computes how many full contexts fit, DeepSeek-V4.1 takes 16 (4 where its shared pool is off, up to 32 with `--kv-full-windows auto`), and Gemma 4 on V100 `--tp 8` takes 8. A number is the limit of requests decoded together ([which family takes how many](#gpus-and-streams)). |
| `--decode-share F` | `0`: whole prompt passes. Flash Next only: a positive share makes prompt passes smaller so that replies decode inside them. The eight-V100 path ignores it and always splits prompt passes into groups of layers. |
| `--draft-method auto\|none\|mtp\|dspark\|dflash2` | `auto`: from the drafter's files. `none` loads no drafter. `dspark` is for DeepSeek-V4.1 and Flash Next GGUF. `dflash2` as a method needs Flash Next GGUF at `--tp 8` and an [execution profile](components/execution-profile-manifest.md). |
| `--no-drafts` | Off. One token a round: the serial reference. |
| `--drafter auto\|none\|MODEL` | `auto`: the family's drafter if it has been downloaded. MODEL is a repository, a directory or a `.gguf` file. Qwen3.8-27B needs its drafter or `--no-drafts`; DeepSeek-V4.1 takes the one `*DSpark*.gguf` in the model's folder or beside its GGUF shards, and warns when there is none. |
| `--drafter-bits N` | The drafter's precision: `16` (BF16, also `0`), `8` or `4`. It changes drafts, never which reply is correct. Defaults: Gemma 4 16, the 26B NVFP4 with DFlash 8, on V100 `--tp 8` 8 (INT8, or 16); Qwen3.6 CT NVFP4 16 (or 8, 4). Gemma 4 takes 8 only with a BF16 output head, E4B only 16. |
| `--draft-rows N` | The most tokens checked for each stream and round. Gemma 4 26B: 2 to 128, default 5 for NVFP4 with DFlash, else 16; on V100 `--tp 8` 2 to 16, default 6, and with more streams less (3 to 6 rows at 1 or 2 streams, 3 at 3 to 6, 2 from 7 on). E2B: 2 to 8, default 8. E4B: assistant 2 to 8, default 7; EAGLE3 2 to 4, default 4. Qwen3.6 CT NVFP4: the drafter's block size; at most 16 with `--parallel`. |
| `--mtp-drafts N` | The most drafts a round. Flash Next 4, Nemotron 3, DeepSeek-V4.1 DSpark always 5. `0` starts without drafting. |
| `--mtp-confidence P` | Flash Next `0.70`, Nemotron `0.20`. Stops a chain of drafts before one that is less likely than P. |
| `--dspark-fixed-depth N` | Unset: DeepSeek-V4.1 chooses the depth from the number of streams. 1 to 5 fixes it, for calibration. Not with `--mtp-drafts`. |
| `--prefill-rows N` | Tokens of one prompt pass. Flash Next: 256 to 16,384, default 1,024 on V100, else the engine's plan; it wins over `PROVIDERONE_PREFILL_ROWS`. Gemma 4 `--tp 8`: a multiple of 256 up to 1,024, default 1,024. Effect on V100: [prompt-piece size](../deploy/v100/README.md#prefill-rows-prompt-piece-size). |
| `--prefill-fp8`, `--no-prefill-fp8` | BF16 prompts. FP8 prompts are faster and less precise ([prompt precision](recipes/cuda.md#prompt-precision)). |
| `--precision checkpoint\|full` | `checkpoint`: an NVFP4 model runs in its own number formats where the GPU has them. `full` uses BF16 activations with the same weights ([NVFP4 precision](recipes/cuda.md#nvfp4-precision)). |
| `--tp N` | `1`. GPUs that share the model: 1, 2, 4 or 8, depending on the [family](#gpus-and-streams). One process for each GPU, with the same model and settings. |
| `--rank N` | `0`. The number of this process. Rank 0 serves HTTP. |
| `--master HOST`, `--master-port P` | None, `29551`. The address of rank 0; needed with several ranks. `tools/launch_cuda_tp.py` sets both on one host. |
| `--expert-ranks 1\|2\|3\|4` | `1`. Flash Next, affine or NVFP4: further GPUs of the same host hold experts only. Needs `--tp 1` and `--vram-experts` ([launcher and limits](records/desktop-report-remediation.md#same-host-expert-ranks)). |
| `--expert-shards COUNTS` | Unset: equal shares. Experts for each expert rank, separated by commas; the sum is the model's number of experts. |

A lower precision for prompts, activations, weights or the KV cache, and YaRN, change the output. Keep them equal when you compare
speed.

### Cache, memory and vision

| Flags | Default and rule |
| --- | --- |
| `--vram-experts GIB\|auto` | Unset: all experts in GPU memory. Flash Next (affine, EXL3, NVFP4) and Qwen3.6 CT NVFP4 can keep them in system memory with a cache on the GPU ([below](#ram-backed-expert-cache)). |
| `--vram-experts-pin off\|auto\|on` | `off`. `auto` registers the experts' memory with the GPU driver if it fits, `on` insists on it. |
| `--ple-on-ssd` | Off. Flash Next reads its n-gram table from the SSD instead of holding it in RAM. Affine, BF16, FP8 and NVFP4 tables; EXL3 keeps its own mapped table and refuses the flag. |
| `--kv-dtype FORMAT` | `bf16`; Flash Next on V100 `fp16`; DeepSeek-V4.1 `rotorquant-iso64-norm4-h64`. Which model takes which: [KV cache formats](#kv-cache-formats). |
| `--kv-key-dtype FORMAT`, `--kv-value-dtype FORMAT` | Unset. Flash Next: another format for keys or values than `--kv-dtype`. |
| `--kv-full-windows N\|auto` | Unset; DeepSeek-V4.1 `1` where the pool works (native context and YaRN, graphs, RotorQuant). Flash Next on V100: the number of slots with the full context. Flash Next with `--vram-experts auto` on one GPU and `--parallel` 2 or more: N slots are planned with the full context, more experts go to the GPU ([recipe](recipes/ram-experts.md)). DeepSeek-V4.1 with RotorQuant 4-bit at its native context: `auto` opens only as many slots as have a full window; `N` keeps all `--parallel` slots, guarantees N full windows and lets the others share the pool ([recipe](recipes/deepseek-v41-v100.md#experimental-native-context-window-funding)). |
| `--kv-short-window TOKENS\|auto` | `auto`, when `--parallel` is above `--kv-full-windows` on Flash Next/V100: the other slots get one shorter window, the largest multiple of 1,024 that fits. A longer request waits for a full slot; meanwhile shorter ones may overtake it. Not with retention, DSpark, DFlash2 or images. |
| `--yarn-factor F` | The checkpoint's factor. Stretches RoPE by F, at least 1: Flash Next, Qwen3.8-27B, Qwen3.6, DeepSeek-V4.1 ([context](#context-rope-and-yarn)). |
| `--checkpoint-slots N` | `3`. Qwen3.8-27B with `--parallel` 2 or more: prompt states kept for reuse. |
| `--prefix-cache-bytes N` | From the context. Gemma 4 26B on one GPU: size of the [shared-prefix cache](components/gemma-shared-prefix-cache.md); `0` turns it off. |
| `--prefix-value-halflife S` | `120`. V100 `--tp 8`: how fast an unused kept prompt loses its value ([prefix cache](components/deepseek-v41-prefix-cache.md)). |
| `--prefix-pin-ttl S`, `--prefix-pin-slots N`, `--prefix-pin-fraction F` | `30`, half of the kept slots, `0.25`; DeepSeek-V4.1 `300`, `16`, `0.25`. V100 `--tp 8`: a session's kept prompt is dropped last for S seconds after its last request (`0`: never pinned), for at most N sessions and F of the KV memory. A session is the `user` field or the `X-Session-Id` header. A pin never refuses room to a request. |
| `--prefix-host-bytes BYTES` | 64 GiB for all ranks together, but at most a quarter of the available memory; DeepSeek-V4.1 128 GiB, at most three fifths of what its Engram table leaves. Pinned host memory for prompts that the GPUs drop, on V100 `--tp 8` and Flash Next/V100 with MTP. `0` turns it off. Flash Next's spills cost about 1-2% of throughput when no prompt repeats. |
| `--prefix-host-retain S`, `--prefix-host-retain-tokens T` | `0` (off), `25000`. DeepSeek-V4.1: chats of T or more tokens used in the last S seconds leave host memory last ([idle retention](components/deepseek-v41-prefix-cache.md#idle-retention-of-host-tier-conversations---prefix-host-retain)). Not measured on the V100s. |
| `--prefix-host-shared` | Off. DeepSeek-V4.1: one copy of the host memory for all ranks instead of one each, so it holds eight times the chats ([one copy](components/deepseek-v41-prefix-cache.md#one-copy-host-tier---prefix-host-shared)). Speed not measured on the V100s. |
| `--kv-persist-dir DIR` | Off. V100 `--tp 8` and Flash Next/V100: a clean stop writes the kept chats to DIR and the next start reads them back. See [below](#chats-on-disk). |
| `--kv-persist-max-bytes BYTES` | The size of the host memory above. The most that each rank writes. |
| `--vision` | Off. [Image input](vision.md), and video or audio where the model has it. |
| `--vision-urls` | Off: images as data URLs only. Also fetch public HTTPS URLs. Gemma 4 26B refuses it. |
| `--embedding-model [DIR]`, `--rerank-model [DIR]` | Off. Also serve EmbeddingGemma 2 at `/v1/embeddings` and Qwen3-Reranker at `/v1/rerank`, beside DeepSeek-V4.1 or Gemma 4 on eight V100s. Without DIR the tested model is downloaded from Hugging Face once ([recipe](recipes/embedding-and-reranking.md)). |
| `--embedding-name ID`, `--rerank-name ID` | The directory's name; downloaded: `embeddinggemma-2`, `qwen3-reranker-0.6b`. Their model ids. |
| `--embedding-image-tokens N` | 1120. The most tokens of an embedded image: 70, 140, 280, 560 or 1120. |
| `--companion-share F` | `0.33`. The part of the GPUs' time both may take while the main model replies. |
| `--vision-max-images N` | 4 images in the whole chat history, Flash Next 50. DeepSeek-V4.1 is limited by the context instead. |
| `--vision-image-tokens N` | 4,096 image tokens a request, Flash Next 16,384; at most 65,536. Not on DeepSeek-V4.1. |
| `--vision-offload` | Off. Keeps the image encoder in host memory and copies it to the GPU for each image: frees about 5 GiB at startup. Not on Gemma 4 or DeepSeek-V4.1. |

#### Chats on disk

`--kv-persist-dir` holds users' chats: the directory is created with mode 0700 and must belong to the server's user.

- One server and one deployment use a directory. A second server is refused while `DIR/.lock` is held.
- An image is read back only by the same checkpoint, drafter, KV format, geometry and a few settings. **An image that does not
  match is deleted.** The recipes list what must be equal: [DeepSeek-V4.1](recipes/deepseek-v41-v100.md), [Gemma
  4](recipes/gemma-4.md), [Flash Next](recipes/qwen3.8-flash-next.md).
- A stop needs time to write. `tools/launch_cuda_tp.py` waits for the drain, 45 seconds more, and 1.25 times the largest image of
  a rank at 100 MiB/s, and logs the sum. Set `docker stop -t` above it: 305 with a 16 GiB share for each rank, DeepSeek-V4.1's
  default, and 203 with 8 GiB, the others'.
- DeepSeek-V4.1 uses it in production. Gemma 4's restart was tested on the V100s on 2026-12-09. Flash Next's first restart there
  discarded every image; the fix is tested on the CPU only ([records](records/performance-history.md)).

### Gemma 4 options

For one GPU. All are off by default. The [selection screens](records/measurement-archive.md#gemma-4-selection-screens) hold their
measurements.

| Flags | Effect |
| --- | --- |
| `--delta4-head` | CT NVFP4 26B: packs the BF16 output head without loss. |
| `--lossless-head` | ModelOpt 26B: the same for that checkpoint. Not with `--delta4-head`. |
| `--dflash-head-w4a16` | 26B: a 4-bit copy of the head for drafts. Needs DFlash and `--drafter-bits 8`. |
| `--clip-sampled-verification` | 26B with DFlash: checks no more drafts than the reply has room for. |
| `--prepare-global-prompt` | 26B: one shared buffer for the prompt's full-attention keys and values (512 MiB at a 131,072-token context). |
| `--spark-global-gqa`, `--spark-sampled-q` | ModelOpt 26B, experimental: another attention kernel (needs `--context` up to 131072), and sampled drafts. |

### Flash Next options on V100

For the GGUF checkpoint on SM70. The [deployment guide](../deploy/v100/README.md) shows them in use. This lane is paused since
November 2026.

| Flags | Default and rule |
| --- | --- |
| `--expert-tensor-parallel-size 1\|2\|4\|8` | Over how many of eight GPUs each expert is split. Flash Next takes 8 (default), 4 or 2. DeepSeek-V4.1 takes 4 (default) and, experimentally, 1 or 2. Gemma 4 `--tp 8` is always 4. |
| `--no-graphs` | Off. Runs every round without [captured graphs](#captured-decode-rounds); also for Gemma 4 and DeepSeek-V4.1 at `--tp 8`. |
| `--indexer-history gpu\|ram` | `gpu`. `ram` keeps only a ring of the attention index on the GPU and the rest in host memory. |
| `--execution-profile-manifest FILE` | Unset. Loads measured kernel choices if checkpoint, runtime and hardware match ([contract](components/execution-profile-manifest.md)). |
| `--family-manifest FILE` | Unset. Serves an NVFP4 checkpoint with software kernels; needs `--precision full` ([contract](components/sm70-nvfp4.md)). |
| `--position-profile-manifest FILE` | Unset. Fixed RoPE and YaRN limits for target and drafter ([contract](components/position-profiles.md)). |
| `--media-profile-manifest FILE` | Unset. Image input at `--tp 8` with fixed limits; needs `--vision` and `--no-graphs` ([contract](components/sm70-vision.md)). |
| `--serving-profile-root DIR` | Unset. Lets `/v1/runtime` switch between [serving profiles](serving-profiles.md) without a restart. |
| `--max-waiting-input-bytes N`, `--max-waiting-input-bytes-per-principal N` | Unset. A byte budget for queued prompts, in all and for each API key. |
| `--output-queue-tokens N` | Unset: room for the whole reply. Limits the tokens waiting for a slow client. |
| `--retention-tier gpu\|ram`, `--retained-sessions N`, `--retention-lifetime-s S` | Unset: a session's state ends with the request. Keeps up to N sessions for S seconds ([fixed-endpoint policy](serving-profiles.md#fixed-endpoint-fifo-and-retention-policy)). |
| `--retention-ram-bytes N`, `--retention-chunk-bytes N`, `--retention-progress-bytes N`, `--retention-overlap-bytes N` | Unset. All four are needed for the `ram` tier: its size, the copy chunk, the memory for running copies and the extra GPU memory during a swap. |

### DeepSeek-V4.1 expert balance

The server counts which experts are used and moves them between the GPUs while it runs, so that every GPU has about the same work.
The [recipe](recipes/deepseek-v41-v100.md) explains how.

| Flags | Default and rule |
| --- | --- |
| `--no-expert-balance` | Off. Turns balancing, its history and the second copies of busy experts off. Not with the two file options below. |
| `--expert-balance-state FILE` | `expert-balance.json` in the model's directory. The history over restarts. |
| `--expert-placement PLAN` | Unset. Starts with a given placement instead of the one from the history. |
| `--expert-balance-sample-every N` | `64`. Looks at one of N passes on average. |
| `--expert-balance-half-life ROUTES` | `1572864`. After how many observed routes of a phase and layer old ones weigh half. |

### Environment variables

| Variable | Effect |
| --- | --- |
| `PROVIDERONE_API_KEY` | An API key, like `--api-key`. |
| `PROVIDERONE_NO_UPDATE_CHECK=1` | Like `--no-update-check`. |
| `PROVIDERONE_MEMORY_RESERVE_GIB` | Memory that admission leaves free: host memory, or GPU memory on a discrete card. At least 2. Default: a tenth, at least 4 GiB. |
| `PROVIDERONE_CUDA_MEMORY_RESERVE_GIB` | The same for a discrete card's GPU memory only; `0` is allowed. |
| `PROVIDERONE_CUDA_MEMORY_LIMIT_GB` | The most GPU memory to use, in GiB. |
| `PROVIDERONE_MULTI_GRAPH_MIB` | Memory for [captured rounds](#captured-decode-rounds) of Flash Next. Unset: automatic. `0`: none. |
| `PROVIDERONE_PREFILL_ROWS` | Like `--prefill-rows` for Flash Next. |
| `PROVIDERONE_SM70_PROFILE` | `reference` (default) or `optimized` kernels for Flash Next on V100. `optimized` needs the pinned eight-GPU geometry. |
| `PROVIDERONE_PACKED_EXPERT_CACHE`, `PROVIDERONE_PACKED_EXPERT_CACHE_BYTES` | A directory and its quota for [packed experts](components/packed-expert-cache.md) of affine models. Both are needed; off by default. |
| `PROVIDERONE_FAILURE_CAPTURE_DIR` | A directory for requests whose reply [ended inside its reasoning](api.md#context-and-errors), media removed: at most 32 files and 256 MiB. It holds users' text. |
| `PROVIDERONE_IMAGE_TOKENS`, `PROVIDERONE_VIDEO_TOKENS` | Flash Next's image and video token limits, 16,384 each ([images](recipes/flash-next-vision.md)). |
| `PROVIDERONE_SOURCE_REVISION` | The revision that `/stats` reports. The container build sets it. |
| `OMP_NUM_THREADS` | CPU threads of each process. `tools/launch_cuda_tp.py` sets 1 for its ranks if it is unset. |
| `P1_NCCL_LIB` | The path of `libnccl.so.2`. Unset: the active Python's package, then Torch's copy, then the system. |
| `P1_SMALL_GATHER_BYTES` | Several GPUs with NVLink: all-gathers up to this many bytes a rank use a kernel of their own instead of NCCL. A multiple of 8 up to 262144. DeepSeek-V4.1, Gemma 4 on V100 and Flash Next's V100 profile set 262144; otherwise NCCL does everything. Every rank needs the same value. |
| `P1_SMALL_ALLREDUCE`, `P1_SMALL_ALLREDUCE_BYTES` | Work only with the small all-gather. `P1_SMALL_ALLREDUCE=0` turns off the all-reduce kernels for the partial sums of decode rounds. `P1_SMALL_ALLREDUCE_BYTES` sets how many bytes a rank the one for large rounds takes: a multiple of 16 x ranks up to 8388608, `0` turns it off, default 1638400. For comparisons; every rank needs the same values. |
| `P1_GLM_*` | Settings of the [GLM recipe](recipes/glm-5.3-flash.md). |
| `HF_HUB_OFFLINE=1`, `HF_TOKEN` | Read by the Hugging Face library: no downloads; login. |

The small all-gather keeps NCCL when the GPUs have no NVLink path of at most two hops or no peer mapping. It costs 4 x ranks x
bytes of GPU memory for each communicator. A rank whose partner stops answering ends with an error after an hour. Its measurements
are in the [archive](records/measurement-archive.md#small-all-gathers-on-eight-v100s).

### Other commands

| Command | Does |
| --- | --- |
| `providerone MODEL ...` | The same as `providerone serve MODEL ...` |
| `providerone pull MODEL [DRAFTER ...]` | Downloads checkpoints without a server |
| `providerone models` | Lists the families and their example checkpoints |
| `providerone info MODEL` | Names the family that serves a checkpoint. Reads its configuration, not its weights |
| `providerone quantize plan MODEL` | Plans an [NVFP4 export](quantization.md#offline-nvfp4-planning) of a local Gemma 4 E4B checkpoint |
| `providerone tui` | The [terminal dashboard](control.md) |
| `providerone update --check` | Looks for a newer release; see [Update](#update) |
| `providerone --version` | Prints the version |

## RAM-backed expert cache

`--vram-experts` keeps the experts of a mixture-of-experts model in **system memory** and a cache of them on the GPU. It is for a
discrete GPU that is too small for the model. Everything else stays on the GPU: attention, routing, each request's KV cache and
the workspace.

```mermaid
flowchart LR
    Client[OpenAI-compatible client] --> HTTP[HTTP API]
    HTTP --> Scheduler[Admission and scheduler]
    Scheduler --> Engine[Family engine]
    Engine --> GPU[GPU: attention, routing, per-slot KV and scratch]
    Engine --> Experts[Shared GPU expert cache]
    RAM[Experts in system memory] -->|copy on cache miss| Experts
```

| Mode | Behavior |
| --- | --- |
| No `--vram-experts` | All experts in GPU memory. |
| `--vram-experts 6` | At most 6 GiB of experts on the GPU, rounded down to whole experts. Model, KV and workspace come on top. |
| `--vram-experts auto` | Discrete GPUs only: what is left after the weights, every slot's full KV window, drafts, snapshots, the workspace and a margin of **512 MiB**. |

- A missing expert is copied before the GPU computes with it. The cache changes the time a token takes, not the result: the same
  experts, the same stored bytes, the same kernels.
- All requests share one cache, which drops the experts that were used least of late. Its size is fixed at startup. More slots or
  a longer context leave less room for it; `--kv-full-windows N` reserves fewer full windows.
- System memory must hold all experts beside the mapped n-gram table and the loader's buffers. The Flash Next EXL3 checkpoint
  needs **30,948,556,800 bytes** for its experts, and its mapped n-gram file has **26,240,125,952 bytes**. The system can drop
  cached file pages, but they count while they are used.
- `--vram-experts-pin` stays `off` unless you measured a gain with your model. `auto` and `on` first check that the whole amount
  fits.
- Flash Next: affine 4-bit, EXL3 and NVFP4 on one GPU, or with `--expert-ranks` affine 4-bit and NVFP4 on several. `--tp` above 1
  refuses the flag. Qwen3.6 CT NVFP4 turns it on by itself when the model does not fit; its limits are in the
  [recipe](recipes/qwen3.6-moe.md#original-ct-nvfp4-and-dflash-v1).

On a host that serves nothing else, `PROVIDERONE_MEMORY_RESERVE_GIB=8` with `PROVIDERONE_CUDA_MEMORY_RESERVE_GIB=0` keeps 8 GiB of
system memory free and gives the GPU's optional reserve, the 512 MiB margin included, to the cache. Leave the absolute limits
unset and remove the container's CPU and memory limits as well ([memory budget](recipes/cuda.md#requests-and-memory)).

[Experts in system memory](recipes/ram-experts.md) has the accounting, the metrics and the measurements.

## Context, RoPE and YaRN

The context is **prompt plus reply**. A request that names a reply limit reserves it before its prompt runs; one that names none
gets what is left. The start refuses a `--context` that does not fit. Clients should compact at the **context that the server
reports** (`/v1/models`, `/stats`), not at the model card's.

| Model | Native positions | Without `--context` | `--yarn-factor` |
| --- | ---: | --- | --- |
| DeepSeek-V4.1 | 1,048,576, from the checkpoint's own YaRN | 1,048,576 | Scales the compressed layers only |
| Flash Next | 262,144 | What fits | `4` gives 1,048,576 |
| Qwen3.8-27B, Qwen3.6 | 262,144 | What fits | `4` gives 1,048,576. A full model has **not been tested** beyond the native window. |
| Gemma 4 26B | 262,144 | What fits | Not supported |
| GLM | - | At most 2,051 | Not supported |
| Nemotron | - | At most 16,384 | Not supported |

For example, twice the native window of Flash Next:

```text
--yarn-factor 2 --context 524288
```

- The factor raises the limit. It does not create memory: startup still refuses a window that does not fit.
- YaRN can change answers in short contexts too. Test your own tasks.
- A checkpoint that declares YaRN brings its own factor. Without one, and without the flag, positions stay native.
- Qwen3.6 with a separate drafter cannot go beyond that drafter's positions; use `--drafter none` for a longer window
  ([Qwen3.6](recipes/qwen3.6-moe.md#context-and-yarn), [Qwen3.8-27B](recipes/qwen3.8-27b.md#context-and-yarn)).
- A slot holds a few rows more than the context, for drafts: 2,053 at a 2,048-token context with four MTP drafts.
- Flash Next on eight V100s can bind its positions to a file with `--position-profile-manifest`
  ([contract](components/position-profiles.md)).

## KV cache formats

`--kv-dtype` chooses how keys and values are stored. **A quantized format changes the output.** Smaller formats leave room for
more or longer chats; test the quality for your use. After a change the caches start empty, also those that `--kv-persist-dir`
saved.

| Model | Formats | Default |
| --- | --- | --- |
| DeepSeek-V4.1 | `rotorquant-iso64-norm4-h64` (4-bit pages, 8-bit [sliding window](recipes/deepseek-v41-v100.md#the-sliding-windows-rows)); the native `fp8-window+fp4-compressed` | the RotorQuant one. `bf16` selects the native format. |
| Flash Next on newer GPUs | The 16 formats of the next table without an "SM70" mark, for keys and values separately | `bf16` |
| Flash Next GGUF on V100 | `fp16`, `int8`, `rotorquant-signed128-4`, `rotorquant-signed64-norm4`, the two `-sm70-v1` formats. On eight GPUs also `rotorquant8`, `rotorquant8-norm`, `rotorquant-planar4`, `rotorquant-iso4`, `rotorquant-iso64-norm4` and `rotorquant-iso64-norm4-h64`, the same for keys and values | `fp16` |
| Gemma 4 26B on eight V100s | `bf16` (stored as FP16), `rotorquant8-norm`, `rotorquant-iso64-norm4-h64`; the sliding windows and the drafter stay FP16 | `bf16`; the Compose file sets `rotorquant8-norm` |
| Gemma 4 26B CT NVFP4 on one GPU | `bf16`, `rotorquant8-norm`, `rotorquant-iso64-norm4` for the five full-attention layers: 1,028, 660 and 340 bytes for each 512-wide head. Their quality was not compared with `bf16` ([recipe](recipes/gemma-4.md)) | `bf16` |
| All others | `bf16` | `bf16` |

Size of one key **or** one value of 256 numbers:

| Bits | Formats | Bytes |
| --- | --- | ---: |
| 16 | `bf16`; SM70: `fp16` | 512 |
| 8 | `int8` | 272 |
| 8 | `rotorquant8`, `rotorquant8-norm` | 264 |
| 7 | `rotorquant7` | 232 |
| 6 | `rotorquant6`, `rotorquant6-norm`, `rotorquant6-outlier-norm` | 200 |
| 4 | `int4` | 144 |
| 4 | `rotorquant-planar4`, `rotorquant-iso4`, `rotorquant-iso64-norm4`, `rotorquant-signed128-4`, `rotorquant-signed64-norm4` | 136 |
| 4 | SM70: `rotorquant-planar4-sm70-v1`, `rotorquant-iso4-sm70-v1`, `rotorquant-iso64-norm4-h64` | 136 |
| 3 | `rotorquant-planar3`, `rotorquant-iso3` | 104 |

Add keys and values, and then the attention index, MTP, workspace and snapshots, for the total.

- `int8` and `int4` store one FP16 scale for 32 values.
- RotorQuant rotates each group of 128 values and stores codes of a fixed table with one FP32 scale for the group. `planar`
  rotates pairs, `iso` quaternion blocks, `signed` uses fixed signs. `norm` corrects the energy of the group, `outlier` changes
  its scaling.
- The `-sm70-v1` formats store an FP16 norm instead of the FP32 scale, `-h64` two FP16 scales, one for 64 values.
- The width of a head must be a multiple of 32 (`int8`, `int4`), or a power of two that 128 divides (RotorQuant).
- Two formats of the same size are not interchangeable.

Examples for Flash Next:

```text
--kv-dtype int8
--kv-dtype rotorquant6-norm
--kv-dtype bf16 --kv-key-dtype rotorquant6-norm --kv-value-dtype int8
```

All 256 pairs of keys and values can be selected; not every pair has a measurement of quality or speed. More: the [Flash Next
recipe](recipes/qwen3.8-flash-next.md#kv-cache), [RotorQuant on V100](records/measurement-archive.md#rotorquant-kv-on-v100-sm70),
the [reference implementation](../src/providerone/families/qwen4_exp/cuda/rotorquant_ref.py) and the [origin of the
method](../THIRD_PARTY_NOTICES.md).

## API and client behavior

Point an OpenAI client at `http://127.0.0.1:8080/v1` and use an ID from `/v1/models`. The [API reference](api.md) has every route,
field and error. What an operator should know:

- **Limits.** With `--max-pending-requests`, one request too many gets HTTP 503 before its stream opens.
- **Errors in a stream** arrive as an error event, because the status line is already sent. The context is checked before a stream
  opens.
- **Closing the connection cancels the request.** The engine stops at its next round, or at the next piece of a prompt. Flash Next
  `--tp 2`, Nemotron and GLM on several GPUs finish the request on all ranks first. A request keeps its place in the limits until
  the engine released it.
- **Kept prompts** speed up the next request of a chat and are dropped when memory is short. They are not a session: only a
  [retention policy](serving-profiles.md#fixed-endpoint-fifo-and-retention-policy) promises one. Stored Responses and
  Conversations are text, not engine state.
- **Structured output and strict tools** hold with drafts too. A schema the server cannot enforce is refused with HTTP 400, never
  ignored ([strict function tools](api.md#strict-function-tools)).

The containers for GB10 and x86 start the server through [`providerone_harness.py`](../deploy/gb10/providerone_harness.py). It adds
what the Harness client needs to `/v1/tokenize`: the reasoning levels, a fingerprint of the chat template and the origin of the
loaded code. It counts prompts beyond the served context too, up to 96 MiB of text.

## Operate and update

### Logs, metrics, shutdown and restart

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/metrics
curl -fsS http://127.0.0.1:8080/stats
docker logs --tail 100 providerone-local
docker inspect providerone-local --format '{{json .State}}'

docker stop --timeout 120 providerone-local
docker start providerone-local
```

- A stop lets running requests finish for up to 45 seconds (`--shutdown-drain-s`). A killed container loses them, and the chats
  that `--kv-persist-dir` would have saved.
- `docker start` and `docker restart` keep the image and the arguments. For another context, expert budget, mount or number of
  slots, create a new container. Then repeat the [check of a real answer](#4-check-a-real-answer).
- Keep the model read-only and the compiler cache between starts. Do not delete lock files of a running start
  ([troubleshooting](../RUNBOOK.md#troubleshooting)).
- Limit the size of Docker's logs (`--log-opt max-size=...`) for a service that runs for long. The Compose files for GB10 and one
  discrete GPU do.

### Measure your deployment

These two clients need only Python's standard library. Their address has no `/v1`:

```bash
python3 tools/bench_openai.py http://127.0.0.1:8080 local \
  --tokens 64 --reps 5 --temperatures 1.0,0 --output benchmark-serial.json

python3 tools/bench_concurrent.py http://127.0.0.1:8080 local \
  --levels 4 --tokens 64 --reps 3 --temperatures 1.0,0 \
  --mixed --alone --serial --strict --output benchmark-concurrent.json
```

They report when a token reaches the client, not when the GPU made it. The strict concurrent run also compares the replies; the
serial run does not. Look at the exit status and at some replies before you trust a number. To compare two servers, use the
[benchmark guide](benchmarking.md).

### Verification and development

The `verification` target of the [Dockerfile](../deploy/gb10/Dockerfile) adds pytest, the tests and the tools to the image. Build
it with the [build command](../deploy/gb10/foundation.md#build-and-audit) and the tag `providerone-fork:verification`, then for
example:

```bash
docker run --rm --network none -e NVIDIA_VISIBLE_DEVICES=void --entrypoint python3 \
  providerone-fork:verification /opt/providerone-pins/foundation_guard.py run -- \
  python3 -m pytest -o pythonpath=tests -q tests/test_http_service_limits.py
```

Which tests a change needs, on which hardware: [testing methodology](testing-methodology.md). Where to start with the code:
[developer guide](development/README.md) and [CONTRIBUTING.md](../CONTRIBUTING.md).

### Update

A container is updated by building an image from a newer commit and replacing the container. Note the old image ID first, and keep
the old image until the new one answered: going back means starting the old one again. Never patch installed packages in a running
container.

`providerone update --check` looks for a published release; `providerone update` installs it into an environment of
your own. It refuses a managed image and a checkout with changes.

### Names before 2026-12-31

Until then the project was called TensorFold. An installation of that time needs these changes:

| What | Before | Now |
| --- | --- | --- |
| Command, Python package | `tensorfold` | `providerone` |
| Settings | `TENSORFOLD_*` | `PROVIDERONE_*`. The server refuses to start while one of the old ones is set, because an ignored API key or memory reserve would do harm. A container sees only what its start command or Compose file passes on: change `.env` files by hand |
| Settings, short form | `TF_*` | `P1_*`. Old ones are not read and not reported |
| A reply's statistics | the `tensorfold` object | the `providerone` object |
| `backend` in `/health`, `owned_by` in `/v1/models` | `tensorfold` | `providerone` |
| `object` in `/stats` and the runtime route, the scoring route | `tensorfold.stats`, `tensorfold.runtime`, `/v1/tensorfold/score` | `providerone.stats`, `providerone.runtime`, `/v1/providerone/score` |
| Metrics | `tensorfold:*` | `providerone:*` |
| Images, folders in them | `tensorfold-v100`, `/opt/tensorfold-*` | `providerone-v100`, `/opt/providerone-*`. An older image cannot be the base of a new build: build the base again |
| Compose projects and cache volumes | `tensorfold-*` | `providerone-*`. Stop and remove the old container first, by name. A new cache volume starts empty, so kernels compile again; `P1_CACHE_VOLUME` can name the old one |
| Files prepared for Flash Next on V100 (NUMA plan, serving, execution, media and position profiles, API record limits, kernel library manifests) | `schema` `tensorfold.*` | `providerone.*`. The old ones are refused: make them again |

Stay valid: saved chats and the expert placement of DeepSeek-V4.1, saved chats of Gemma 4, own Gemma 4 exports, downloaded models, and results of `tools/matrix_benchmark.py`.
Chats with images, and Flash Next's saved chats, are read again once.

`tensorfold update` does not change an installation to the new name, because pip sees another package. Remove the old one with
`python -m pip uninstall tensorfold`, then install ProviderOne; in a clone, `git pull` first and then `python -m pip install -e .` with your extras.

## License

ProviderOne is under Apache-2.0: [LICENSE](../LICENSE), [NOTICE](../NOTICE), [third-party
notices](../THIRD_PARTY_NOTICES.md). Code that TensorFold published before 0.6.0 keeps its [MIT notice](../LICENSES/MIT.txt). Model weights, drafters and adopted
components keep their own terms. The 1Cat expert components for SM70 carry their Apache-2.0 license and notice in the package
data; keep both when you redistribute them.

## Contributors

Thank you to everyone who has sent ProviderOne, or TensorFold, which it began from, a pull request, a measurement or a bug report:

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
