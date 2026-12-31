# GB10 deployment guide

How to build, start, check, update and roll back a ProviderOne container on a GB10 (DGX Spark: native ARM64 Linux, one SM 12.1
GPU, 128 GB of memory shared by CPU and GPU).

What the GB10 serves: **Gemma 4 26B-A4B** (AEON NVFP4 with its DFlash drafter), on port 8888. Its full-attention KV cache is
RotorQuant Q8 since 2026-12-10 ([recipe and measurements](../../docs/recipes/gemma-4.md#original-aeon-nvfp4-on-cuda)). Flash Next
ran here until October 2026; its two profiles still work as starting points. Earlier deployments and their checks are in the
[history](#history).

- [Choose a profile](#choose-a-profile)
- [Prepare the host](#prepare-the-host)
- [Build the image](#build-the-image): [full build](#full-build), [application-only rebuild](#application-only-rebuild)
- [Start the service](#start-the-service)
- [Update and roll back](#update-and-roll-back)
- [Deployment upkeep](#deployment-upkeep): memory, cache, users, failure captures, statistics
- [Test an image](#test-an-image)
- [Freeze immutable build inputs](#freeze-immutable-build-inputs) (only for audits)
- [History](#history)

## Choose a profile

| Compose file | Serves | Settings file | Container |
| --- | --- | --- | --- |
| [compose.gemma4.yaml](compose.gemma4.yaml) | Gemma 4 26B-A4B NVFP4, images and video, 262,144 tokens, one request at a time | [gemma4.env.example](gemma4.env.example) | `gemma4-26b-tf` |
| [compose.gemma4-e2b.yaml](compose.gemma4-e2b.yaml) | Gemma 4 E2B in BF16, 131,072 tokens. **An image from today's pins refuses to start it** ([why](../../docs/recipes/gemma-4-e2b.md)) | [gemma4-e2b.env.example](gemma4-e2b.env.example) | `gemma4-e2b-tf` |
| [compose.nvfp4.yaml](compose.nvfp4.yaml) | Qwen3.8 Flash Next NVFP4, four requests, 262,144 tokens ([guide](nvfp4.md)) | [nvfp4.env.example](nvfp4.env.example) | `qwen38-flash-next-nvfp4` |
| [compose.yaml](compose.yaml) | Qwen3.8 Flash Next MLX 4-bit, four requests, YaRN factor 4, 1,048,576 tokens; the settings of a service retired on 2026-10-18 | variables with defaults, see [below](#local-model-and-authentication-paths) | `qwen38-flash-next-tf` |

All profiles use the host network, listen on every interface at port 8888 without an API key, and need most of the GPU's memory.
Run one at a time, on a trusted network or with `--api-key-file` ([API](../../docs/api.md)).

`compose.gemma4.yaml` is a plain profile. The service in daily use differs in these arguments:

| Argument | `compose.gemma4.yaml` | The service |
| --- | --- | --- |
| `--kv-dtype` | `bf16` | `rotorquant8-norm` |
| `--prefix-cache-bytes` | not set: room for three copies of a full context | `3257925632`: one full context |
| `--delta4-head --prepare-global-prompt --dflash-head-w4a16 --clip-sampled-verification` | not set | set (recorded 2026-11-11) |

The profile passes no `--chat-template`, so the model directory's own template is used. For the recommended
[`gemma4-chat-template-providerone-20261218.jinja`](gemma4-chat-template-providerone-20261218.jinja), copy the Compose file, mount
the template read-only and pass its path in the container ([what it
changes](../../docs/records/gemma4-cuda-validation.md#chat-template-providerone-20261218); checked on V100s, not yet run on a
GB10).

A desktop machine with a separate GPU uses the [discrete GPU profile](../discrete-gpu/README.md) instead. The memory limits, CPU
set and context sizes here fit only a GB10.

## Prepare the host

- Docker Engine with Compose and Buildx, and the NVIDIA Container Toolkit. The Gemma and NVFP4 profiles select the GPU through CDI:
  `nvidia-ctk cdi list` must show `nvidia.com/gpu=GPU-...`; `nvidia-smi -L` prints the same UUID.
- A host driver that runs CUDA 13.4, natively or through NVIDIA's [forward
  compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html). At every start,
  [`cuda_entrypoint.py`](cuda_entrypoint.py) tries the host driver first and the image's compatibility library second, and refuses
  to start if both fail. Host driver 580.178.04 worked on the GB10 with the compatibility library on 2026-10-06, without a change
  to the host.
- The complete model and drafter directories on local disk. The profiles run offline (`HF_HUB_OFFLINE=1`).
- An empty, writable directory for compiled kernels, outside the source checkout.
- CPUs `5-9,15-19`, the default of the Gemma profiles, are the GB10's ten fast cores. If a host service changes container
  affinity, check the result: `docker inspect --format '{{.HostConfig.CpusetCpus}}' CONTAINER`.

### Local model and authentication paths

`compose.yaml` alone has defaults for its paths:

| Variable | Default | Mounted at |
| --- | --- | --- |
| `HF_CACHE` | `/models/hf` | the container's Hugging Face home |
| `HF_TOKEN_FILE` | `$HOME/.cache/huggingface/token` (with `sudo`, `HOME` may be another folder: set the variable) | the same home, read-only; the file must exist |
| `KERNEL_CACHE` | `$HOME/services/qwen3.8-flash-next/cache-python-0.6-bw-a05c3219`, the directory of an old image: set your own | `/cache` |
| `PROVIDERONE_IMAGE` | `providerone-gb10-fork:local` | |

The other profiles have no defaults for paths. Compose stops with a message that names the missing variable.

## Build the image

Run all commands from the repository root on a native ARM64 machine, in one Bash shell.

### Full build

1. Run the [input preparation](foundation.md#prepare-the-tracked-selected-inputs) with `P1_BUILD_ARCH=arm64`. It copies the seven
   pinned lock files, downloads three pinned archives, checks their hashes and exports the variables for the build.
2. In the same shell, run the [build command](foundation.md#build-and-audit) with `--target runtime` and your own tag, for example
   `--tag providerone-gb10-fork:candidate`.
3. Print the image ID. Use it, not the tag, in the settings file, so that a later build cannot replace the image unnoticed:

   ```bash
   docker image inspect --format '{{.Id}}' providerone-gb10-fork:candidate
   ```

What is in the image and how the pins work: [managed CUDA foundation](foundation.md). `MAX_JOBS` (build argument and container
variable, 8 by default) limits the compiler jobs.

### Application-only rebuild

If only ProviderOne's own code changed and the dependency locks did not, [`Dockerfile.application`](Dockerfile.application)
replaces the ProviderOne package in an existing runtime image. It builds the whole wheel with its native extension, installs it
through the guarded installer and audits the unchanged foundation. A change of any dependency needs the full build, and so does an image from before
2026-12-31, whose folders have other names.

Build from a clean checkout, because the whole directory is copied into the image:

```bash
P1_BASE=providerone-gb10-fork:local           # a runtime image with matching dependencies; a tag, not an ID
docker image inspect --format '{{.Id}}' "$P1_BASE"
test -z "$(git status --porcelain)" && docker build --pull=false \
  --build-arg APPLICATION_BASE_IMAGE="$P1_BASE" \
  --build-arg SOURCE_REVISION="$(git rev-parse HEAD)" \
  --target runtime --tag providerone-gb10-fork:candidate \
  --file deploy/gb10/Dockerfile.application .
```

Inspect the base image again after the build: its ID must be the same. Write it down with the new image's ID. `--target
verification` adds the test packages. Test the result like a full build before you replace a service.

## Start the service

The example is the Gemma profile. For another one, change the two variables.

```bash
P1_PROFILE=deploy/gb10/compose.gemma4.yaml
P1_ENV=/absolute/path/to/gemma4.env          # outside the checkout
cp deploy/gb10/gemma4.env.example "$P1_ENV"
# Edit it: image ID, model, drafter, cache directory, GPU UUID.

docker compose --env-file "$P1_ENV" -f "$P1_PROFILE" config --quiet
docker compose --env-file "$P1_ENV" -f "$P1_PROFILE" up -d
docker compose --env-file "$P1_ENV" -f "$P1_PROFILE" logs --tail 100 -f providerone
```

The first start of an image compiles kernels and can take many minutes. The health check waits 15 minutes before it counts failures.

Then check readiness and one complete reply. A healthy listener alone proves little:

```bash
curl -fsS http://127.0.0.1:8888/health
curl -fsS http://127.0.0.1:8888/v1/models
curl -fsS http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"gemma4-26b","messages":[{"role":"user","content":"What is 17 x 23?"}],"max_tokens":2048}'
```

`/health` reports the context that the server admitted; the reply must contain 391. For the model name of another profile, see
`/v1/models`. `stop providerone`, `start providerone` and `restart providerone` keep the container and its settings; `up -d` applies
changed ones.

The entrypoint is [`providerone_harness.py`](providerone_harness.py), a launcher for the Harness client. It runs the normal
`providerone serve` and only replaces `POST /v1/tokenize`, which counts a chat prompt without generating and reports what the chat
template supports ([API](../../docs/api.md)). It requires the installed ProviderOne version that it names. Thinking settings of the
command line are defaults; a request can override them.

## Update and roll back

1. Keep what a rollback needs: a copy of the settings file and the old image. Do not delete the old image.
2. Build the new image under a new tag and [test it](#test-an-image).
3. Put the new image ID into the settings file and run `config --quiet`, then `up -d`. Compose replaces the container, so requests
   in flight end.
4. Repeat the checks above, then `restart providerone` and check once more.
5. To roll back, put the old image ID back and run `up -d` again.

Two rules learned on this machine:

- Do not keep an old container by renaming it. Compose finds its containers by label, not by name, and removed one that way on
  2026-10-10. Keep the image and the settings file instead.
- Never update packages in a running container. `providerone update` refuses to change a managed image.

After a change of defaults, pins or settings, update the root [README](../../README.md) and this guide in the same change
([CONTRIBUTING](../../CONTRIBUTING.md)).

## Deployment upkeep

### Memory

CPU and GPU share one memory, and GPU allocations are not charged to the container's memory limit. In October 2026 the GB10 hung
once and went down once when that memory ran out. Watch the host's `MemAvailable`, not only `docker stats`.

- `PROVIDERONE_MEMORY_RESERVE_GIB` is what startup keeps free: 16 in the Gemma profiles, 8 in the Flash Next profiles; without it,
  the larger of 4 GiB and a tenth of the memory. Another program can still take memory later, and the cache of a single request
  may grow past the limit.
- The number of slots is not a promise that so many full contexts fit. With YaRN factor 4 and Q8, one full window of
  `compose.yaml` takes 17.47 GiB of cache
  ([record](history/deployments-2026-10.md#last-flash-next-yarn-4--rotorquant8-norm-configuration)).
- A larger YaRN factor can change quality in short contexts, too ([context and
  YaRN](../../docs/reference.md#context-rope-and-yarn)).

### Kernel cache

Compiled kernels live in `/cache/<key>`. The key covers the toolchain, the packages and the ProviderOne wheel, so two images never
share kernels and an old image finds its own again after a rollback. Do not set `TRITON_CACHE_DIR`, `CUDA_CACHE_PATH` or similar
variables. A `lock` file that nobody holds is normal; do not delete it.

### User

The image runs as root. With `--user`, that user must be able to read the model and to write `/cache`.

### Failure captures

Only `compose.yaml` sets `PROVIDERONE_FAILURE_CAPTURE_DIR=/cache/failure-captures`. When a reply ends with its think block still
open (finish `stop`, reasoning and no answer), the server always prints one warning line with the request ID. With the variable
set it also writes the request, the generated token IDs and the statistics to that directory. Image, video and audio data are left
out, but the prompts are user data. The directory holds at most 32 files and 256 MiB; then further captures are skipped with a
line in the log. Normal requests are never written.

### Statistics

`GET /stats` (JSON) and `GET /metrics` (Prometheus) report load, KV memory, prefix cache and totals. Successful calls are not
logged.

### Strict tools

A tool marked `strict` whose schema uses an [unsupported keyword](../../docs/api.md#strict-function-tools) is refused with HTTP
400. The server never repeats it without enforcement, so the client must mark only supported schemas as strict.

## Test an image

Build the `verification` target with the [build command](foundation.md#build-and-audit), tagged `providerone-fork:verification`. It
adds pytest, Git, the tests and the tools to the same foundation, and no model weights.

CPU tests:

```bash
docker run --rm --network none --entrypoint python3 \
  -e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  providerone-fork:verification /opt/providerone-pins/foundation_guard.py run -- \
  python3 -m pytest -o pythonpath=tests \
  tests/test_native_ssd.py tests/test_harness_tokenizer.py \
  tests/test_qwen4_exp_yarn.py -q
```

GPU tests of single kernels, without model weights. They go through `cuda_entrypoint.py` for the same driver setup as the service.
Do not run them beside a service that needs the memory:

```bash
docker run --rm --network none --gpus all \
  -e MAX_JOBS="$P1_BUILD_JOBS" -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  --entrypoint python3 \
  providerone-fork:verification /opt/harness/cuda_entrypoint.py python3 -m pytest \
  -o pythonpath=tests \
  tests/cuda/test_flashnext_yarn.py tests/cuda/test_flashnext_vision.py \
  tests/cuda/test_flashnext_forward.py tests/cuda/test_grammar_mask.py \
  tests/cuda/test_vision_patch_conv.py -q
```

- `-o pythonpath=tests` is required. Without it, pytest puts `src` first and tests the source files instead of the installed wheel.
- For Gemma 4, run `tests/cuda/test_gemma_rotorquant_attention.py` the same way.
- These tests prove parts, not a model. Startup, memory, long context, quality and speed need the checkpoint and a time when the
  service may stop.
- Some Triton builds print nanobind reference warnings when Python exits after the GPU tests. The runs still ended successfully.

What was tested on which image: [validation records](../../docs/records/README.md) and the [history](#history).

## Freeze immutable build inputs

You need this only when an audit must show later exactly which bytes went into an image. An everyday build does not.
[`tools/gb10_capture.py`](../../tools/gb10_capture.py) copies one clean commit and the two prepared input directories into a new
directory and records all their hashes. It compiles nothing and does not start Docker.

1. Commit everything; the tool refuses a checkout with changes. It captures the commit that is checked out.
2. Run the [input preparation](foundation.md#prepare-the-tracked-selected-inputs) and stay in that shell.
3. Capture. The output directory and the bytecode directory must not exist yet:

   ```bash
   P1_CAPTURE_OUTPUT=/absolute/path/to/new/capture
   P1_CAPTURE_PYCACHE=/absolute/path/to/absent/pycache
   python3 -I -S -B -X "pycache_prefix=$P1_CAPTURE_PYCACHE" tools/gb10_capture.py \
     --architecture "$P1_BUILD_ARCH" --repo "$PWD" \
     --revision "$(git rev-parse HEAD)" --output "$P1_CAPTURE_OUTPUT" \
     --foundation-pins "$P1_FOUNDATION_PINS" \
     --foundation-artifacts "$P1_FOUNDATION_ARTIFACTS"
   ```

4. Continue only if the command succeeded and `capture-status.json` says `"complete": true`. A failed attempt stays for diagnosis;
   use a new directory for the next one.
5. Build from the captured files: `payload` as the build context, `named-contexts/foundation_pins/payload` and
   `named-contexts/foundation_artifacts/payload` as the two named contexts of the [build command](foundation.md#build-and-audit).
   Do not change the inputs or the capture until the image is built and audited.

| File in the capture | Content |
| --- | --- |
| `source.tar`, `payload/` | the commit as an archive, and extracted |
| `named-contexts/*/context.tar`, `named-contexts/*/payload/` | the pin files and the downloaded archives |
| `source.json` | all hashes, `source_uid` (files, links and modes of the source) and `build_input_uid` (source, platform and both contexts) |
| `capture-status.json` | whether the capture is complete |

How the tool handles failed reads, writes and closes: [progress IO](../../docs/components/gb10-progress-io.md) and
[controller IO](../../docs/components/gb10-controller-io.md).

## History

| Record | Content |
| --- | --- |
| [Deployments, October 2026](history/deployments-2026-10.md) | the Flash Next and first Gemma 4 services, their checks and rollbacks, and older status notes of this guide |
| [Receipts](history/receipts/) | one JSON file for each cutover |
| [Foundation refresh, 2026-11-11](history/foundation-refresh-20261111.md) and [ARM64 re-lock, 2026-12-01](history/foundation-refresh-20261201.md) | how today's pins were chosen, and the Gemma 4 cutover of November |
| [Inputs of 2026-10-06](history/20261006/README.md) | the earlier pins and locks |
| [Gemma 4 on GB10](../../docs/records/gemma4-cuda-validation.md), [Flash Next NVFP4 on GB10](../../docs/records/gb10-nvfp4-validation.md) | validation records |
| [ModelOpt calibration image](calibration/README.md) | an experiment that quantized Gemma 4 E4B; not needed to serve a model |
