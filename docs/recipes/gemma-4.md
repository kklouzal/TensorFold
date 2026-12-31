# Gemma 4 26B-A4B (`gemma4`)

How to run the 26B-A4B mixture-of-experts model on one GPU or on eight V100s. The smaller and larger Gemma 4 models have
their own pages: [E2B](gemma-4-e2b.md), [E4B](gemma-4-e4b.md) and [31B](gemma-4-31b.md).

| You have | Checkpoint | Section |
| --- | --- | --- |
| One SM 12.x GPU (tested: GB10) | AEON compressed-tensors NVFP4 | [One GPU, NVFP4](#original-aeon-nvfp4-on-cuda); the GB10 serves this one |
| One SM 12.x GPU (tested: GB10) | ModelOpt NVFP4 | [ModelOpt recipe](gemma-4-26b-modelopt.md) |
| One GPU, compute capability 8.9 or newer | MLX affine 4-bit or mixed 4/6-bit | [One GPU, MLX weights](#one-gpu-mlx-affine-weights); full-model GPU checks were never recorded |
| Eight V100 32 GB in one host | AEON compressed-tensors NVFP4 | [Eight V100s](#eight-v100s-tp8etp4); paused since 2026-12-20, the code stays |

Then: [chat template](#chat-template), [thought loops](#thought-loops), [sampling contract](#sampling-contract), [records](#records).

What the lanes can do:

| | One GPU | Eight V100s (`--tp 8`) |
| --- | --- | --- |
| Requests at once | 1 (`--parallel 1`) | 1 to 32 (`--parallel N`) |
| Drafts | DFlash companion | DFlash companion, and copies of the prompt (no flag) |
| Images and video | `--vision` | `--vision` |
| Prompt reuse | [byte-budget archive](../components/gemma-shared-prefix-cache.md) in GPU memory | kept slots in GPU memory, then a host-RAM tier |
| Chats survive a restart | no | `--kv-persist-dir` |
| Full-attention KV formats | `bf16`, `rotorquant8-norm`, `rotorquant-iso64-norm4` | `bf16`, `rotorquant8-norm`, `rotorquant-iso64-norm4-h64` |

<a id="original-aeon-nvfp4-on-cuda"></a>
## One GPU, NVFP4

Checkpoint: `AEON-7/Gemma-4-26B-A4B-it-Uncensored-NVFP4`. Drafter: `z-lab/gemma-4-26B-A4B-it-DFlash`. Download both completely before
the start; the server does not run Python code from a checkpoint.

The checkpoint was calibrated for FP4 activations, so it needs an SM 12.x GPU (Blackwell) and `--precision checkpoint`. ProviderOne keeps
the original FP4 codes, block scales and calibration. Embedding, head, router and vision weights stay BF16.

```sh
providerone serve /models/gemma4-nvfp4 --backend cuda --precision checkpoint \
  --drafter /models/gemma4-dflash --drafter-bits 8 --draft-rows 5 \
  --parallel 1 --context 262144 --vision --host 0.0.0.0 --port 8888 \
  --name gemma4-26b --thinking --thinking-budget 0 \
  --chat-template deploy/gb10/gemma4-chat-template-providerone-20261218.jinja
```

On a GB10, use the container: [`compose.gemma4.yaml`](../../deploy/gb10/compose.gemma4.yaml) with a copy of
[`gemma4.env.example`](../../deploy/gb10/gemma4.env.example). The [GB10 guide](../../deploy/gb10/README.md) covers the host, the image, the
start, and how the service in daily use differs from the plain profile. The profile passes no `--chat-template`; add one as described
under [chat template](#chat-template).

### Settings

| Setting | Value | Why |
| --- | --- | --- |
| `--drafter-bits` | `8` | Runs the drafter on private FP8 copies. Only proposals change. The GB10 measured 20.96% faster cached decode and 14.97% longer startup ([screen](../records/optimization-validation.md#gemma-fp8-provider-preparation-2026-10-23)). `16` keeps the original BF16 weights. The default with DFlash. |
| `--draft-rows` | `5` | One verified row plus four proposals. The best of 3, 5, 11 and 16 rows on short code and chat prompts. The default with DFlash. |
| `--context` | up to `262144` | Prompt plus reply. |
| `--kv-dtype` | `rotorquant8-norm` | Smaller KV, see below. The default is `bf16`. |
| `--prefix-cache-bytes` | bytes, `0` = off | Budget of the prompt archive. Default: room for three copies of a full context. |
| `--thinking-budget` | `0` | No limit from the server; a request can set its own. |
| `PROVIDERONE_MEMORY_RESERVE_GIB` | `16` | Memory a GB10 keeps free for the rest of the machine. |

Four more options are off by default. The GB10 service sets all of them (recorded 2026-11-11):

| Option | What it does |
| --- | --- |
| `--delta4-head` | Stores the tied embedding and head in one exact packed form. Results do not change. Not with `--lossless-head`. |
| `--prepare-global-prompt` | Decodes the KV prefix once per layer into scratch memory while a prompt runs. Costs 1.0 GiB (0.625 GiB with a RotorQuant format) at 262,144 tokens. |
| `--dflash-head-w4a16` | Runs the drafter's head in NVFP4 weights. Needs `--drafter-bits 8`. Faster in most cases, 2.146% slower in one ([screen](../records/gemma4-cuda-validation.md#private-w4a16-head-d4-screen)). |
| `--clip-sampled-verification` | Near the end of a sampled reply, checks no more drafts than tokens are still allowed. From 1.15% faster to 0.17% slower ([screen](../records/gemma4-cuda-validation.md#sampled-verification-clipping-accepted-trade)). |

### KV formats

`--kv-dtype` selects the format of the five full-attention layers. The sliding-window layers and the drafter stay BF16.

| Format | Bytes per KV head and token | Live full-attention KV at 262,144 tokens | Status |
| --- | ---: | ---: | --- |
| `bf16` | 1,028 | 2.51 GiB | default |
| `rotorquant8-norm` | 660 | 1.61 GiB | used by the GB10 since 2026-12-10 |
| `rotorquant-iso64-norm4` | 340 | 0.83 GiB | never measured on a GPU |

RotorQuant changes the output: stored keys and values carry a small error. The quality comparison with BF16 on this lane (teacher-forced
scores, recall in long contexts) was never run. Only the compressed-tensors NVFP4 checkpoint accepts these formats. The attention kernels
read the packed rows directly, and rollback, prefix restore and graph replay give the same bits
([kernel contract](../../src/providerone/families/gemma4/cuda/rotor_attention.py)).

### Measured on a GB10

One request at a time, greedy, DFlash drafts, production flags of 2026-12-10, one run each:

| Context already in the cache | Decode, `bf16` | Decode, `rotorquant8-norm` |
| --- | ---: | ---: |
| none | 78.5 tok/s | 76.5 tok/s |
| 5K tokens | 67.8 | 64.8 |
| 42K tokens | 55.7 | 57.3-58.7 |
| 169K tokens | 32.2 | 37.3 |

A cold 169K-token prompt took 168.5 s with `bf16` and 123.6 s with `rotorquant8-norm`. The startup estimate was 27.49 GiB with
`rotorquant8-norm` and a one-session prefix cache (`--prefix-cache-bytes 3257925632`), against 37.53 GiB with `bf16` and the default archive.

On 2026-10-18, a 512-token coding reply took 41.16 and 41.37 tok/s without drafts, 64.49 and 74.41 tok/s with five rows
([setup](../records/gemma4-cuda-validation.md#original-deployment-2026-10-18)).

### Limits

- One request at a time. No tensor parallelism except the V100 lane.
- `--vision-urls` and `--vision-offload` are refused; send images and video as data URLs. Several clips in one request must have the same
  number of sampled frames.
- No other GPU than the GB10 was tested.
- Bit identity with other engines is not claimed.

## One GPU, MLX affine weights

ProviderOne reads the original MLX projections in groups of 64, 4-bit or mixed 4/6-bit, without requantizing them. This path was tested
part by part; a full-model start, output check and speed measurement on CUDA were never recorded.

```sh
providerone serve /models/gemma4 --backend cuda --drafter /models/gemma4-dflash \
  --drafter-bits 16 --draft-rows 16 --parallel 1 --context 0 --vision \
  --host 0.0.0.0 --port 8888 --name gemma4-26b
```

- `--context 0` takes the largest context that fits.
- A checkpoint with a 6-bit tied head needs `--drafter-bits 16`.
- KV is BF16. The `--kv-dtype` formats above are refused.
- The template and generation settings of the checkpoint decide. The zecanard mixed 4/6 template fixes thinking on; a request that asks for
  the opposite is refused. Pass another template to change that.

## Eight V100s (TP8/ETP4)

The same AEON checkpoint on eight V100-SXM2-32GB GPUs of one host. DeepSeek-V4.1 has used that machine since 2026-12-20, so this lane is
paused: its code, tests and scripts stay, and it returns to service by starting it. Code: `src/providerone/families/gemma4/sm70/`.

V100s have no FP4 or BF16 tensor cores. The FP4 weights are decoded exactly in the kernels and multiplied with FP16 activations; residuals,
norms and sums are FP32. Replies therefore differ from the GB10's in the last bits.

### Start

Two ways:

- The container: [`deploy/v100/compose.gemma4.yaml`](../../deploy/v100/compose.gemma4.yaml), described in the
  [V100 guide](../../deploy/v100/README.md#gemma-4-26b-a4b-on-the-same-eight-v100s). It serves Harness metadata too.
- The launcher from a checkout. It starts one process per GPU and binds each to the CPUs near its GPU:

```sh
python tools/launch_cuda_tp.py --gpus 0,1,2,3,4,5,6,7 -- /models/gemma4-nvfp4 --backend cuda --precision checkpoint \
  --drafter /models/gemma4-dflash --drafter-bits 8 --parallel 32 --context 262144 \
  --kv-dtype rotorquant8-norm --name gemma4-26b-a4b --thinking --thinking-budget 0 --vision \
  --chat-template deploy/gb10/gemma4-chat-template-providerone-20261218.jinja --host 0.0.0.0 --port 8000
```

The host-RAM tier is pinned at startup. If proactive compaction is off on the host, run `sudo sysctl vm.compact_memory=1` once just
before each start ([host settings](../../README.md#required-host-settings-for-deepseek-v41-on-v100)).

### Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `--parallel N` | 8 | Up to 32 requests. With `--parallel 8` one request decodes as fast as with 1. |
| `--draft-rows N` | 6 | Deepest DFlash round, 2 to 16. One or two requests choose 3 to 6 rows each round; three to six requests use 3; more use 2. `3` turns the choice off (the Compose file did until 2026-12-31). |
| `--drafter-bits` | 8 | Private INT8 copies of the drafter; `16` keeps BF16. |
| `--kv-dtype` | `bf16` | `rotorquant8-norm` in the Compose file. See [memory](#memory). |
| `--prefill-rows N` | 1,024 | Rows of one prompt piece, a multiple of 256 up to 1,024. `--vision` needs at least 280. |
| `--prefix-host-bytes B` | 64 GiB over the eight GPUs, at most a quarter of free RAM | Host-RAM tier for kept chats; `0` turns it off. |
| `--kv-persist-dir DIR` | off | Keeps chats over a restart. See [below](#keep-chats-over-a-restart). |
| `--no-graphs` | off | Runs without captured CUDA graphs. |
| `TF_SMALL_GATHER_BYTES` | 262144 | Fast NVLink path for small sums, set by the engine itself (6.2 to 5.0 ms per step without drafts). |
| `PROVIDERONE_GEMMA_EXPERIMENT_DRAFT_ROWS` | built-in table | Rows by batch width, for experiments. |
| `PROVIDERONE_GEMMA_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH` | built in | From how many requests drafting pauses while a prompt fills. |

Refused here: `--parallel` above 32, `--kv-key-dtype`, `--kv-value-dtype`, `--vision-urls`, `--vision-offload`, and the one-GPU options
`--delta4-head`, `--prepare-global-prompt`, `--dflash-head-w4a16`, `--clip-sampled-verification`, `--lossless-head`, `--prefix-cache-bytes`,
`--spark-global-gqa` and `--spark-sampled-q`.

### Drafting

Greedy and sampled requests draft. A proposal is kept only if it equals the token that the target samples at that position with the request's
seed, so a drafted reply equals the reply without drafts (`"draft": false`). Requests with a grammar (`response_format`, strict tools) draft
too. Requests with penalties do not.

One or two requests also draft by copying: when the last tokens occurred before in the prompt or the reply, the tokens that followed them
are proposed, 8 or 16 rows at once. A reply that rewrote a 9,000-character module decoded 2.29x faster.

Sampling runs on the GPUs for `top_k` 0 to 128. A larger `top_k`, a grammar, penalties, log probabilities and the first token of a reply
use the host's sampler.

### Several requests

Prompts run in pieces of 1,024 rows, taken in turn from all waiting prompts. While other replies decode, a piece is cut into groups of layers
with a decode round between them, so a running reply waits about 160 ms at most for one group. Each request reserves KV for its prompt plus
`max_tokens`. One that does not fit waits until another finishes. In every batch a stream gets the same bits as alone.
[Scheduling and measurements](../records/gemma4-sm70-concurrency.md#scheduling).

### Memory

| `--kv-dtype` | Bytes per token and GPU | Streams of 262,144 tokens that fit |
| --- | ---: | ---: |
| `bf16` | 10,752 | 8 |
| `rotorquant8-norm` | 5,792 | 16 |
| `rotorquant-iso64-norm4-h64` | 3,232 | not recorded |

The stream counts are for `--parallel 8` without vision in November 2026; the server prints its own budget at startup. With `--parallel 32`
and `--vision` the budget was 20.42 GiB per GPU, or 14 such streams, on 2026-12-19. Q8 showed no quality loss beyond noise and was 0 to 16%
slower than FP16, most at 64K tokens ([table](../records/gemma4-sm70-concurrency.md#memory)).

### Prompt reuse

A request continues from the longest kept prefix of its prompt, at any temperature, and reports the reused tokens in
`usage.prompt_tokens_details.cached_tokens`. The server keeps a chat at piece boundaries, at the end of the prompt, at the start of the
reply, and at the end of a reply if the next prompt will repeat it word for word. Whether it does depends on the
[chat template](#chat-template).

Kept chats live in extra slots in GPU memory (26 at `--parallel 8`). The least valuable ones move to host RAM when room is needed.
An exact repeat gives the same reply. A chat that continues between two piece boundaries can differ from a cold run in the last bits.
[How it works](../records/gemma4-sm70-concurrency.md#prompt-prefix-reuse).

### Keep chats over a restart

`--kv-persist-dir DIR` writes the kept chats to disk when the server stops and reads them back at the next start.
`--kv-persist-max-bytes` limits the size per GPU.

- Use one directory per deployment. The server creates it with mode 0700 and must own it.
- The files are used only if model, drafter, `--drafter-bits`, `--kv-dtype`, `--prefill-rows` and `--context` are the same. Otherwise they are
  **deleted** and the server starts cold.
- Give the container time to write: `docker stop -t 203` for the default 64 GiB tier. The Compose file sets `stop_grace_period: 203s`.

Tested on the V100s on 2026-12-09: four chats, 402 MiB per GPU restored in 1.6 s, replies identical. A restart of a chat with images was not
tested.

### Images and video

`--vision` accepts `image_url` and `video_url` data URLs. An image takes at most 280 tokens, a video frame 70. A request may carry 4 images
over its whole history (`--vision-max-images`, `--vision-image-tokens` raise the limits) and 2 videos. The image needs torchvision, and PyAV for
video: build the [media layer](../../deploy/v100/media-foundation.md) first.

The vision tower is split over the eight GPUs, 146 MiB each. Kept chats identify an image by a digest of its pixels, so another image never
reuses its KV. Measured on 2026-12-19: 71.4 ms to encode a frame of 2,520 patches. Not measured: the wait of running replies while images
are encoded, and video. [Design and checks](../records/gemma4-sm70-concurrency.md#image-and-video-input---vision-2026-12-19-cpu-tested-live-on-the-v100-production-server).

### Measured on eight V100s

2026-11-19, `--context 262144`, INT8 drafter with 5 rows, thinking on, one request ([source](../records/measurement-archive.md#gemma-4-on-eight-v100s-prompt-reuse-sampled-drafts---parallel-2026-11-19)):

| | 4K prompt | 16K prompt |
| --- | ---: | ---: |
| Decode, sampled | 235 tok/s | 219 tok/s |
| Decode, greedy | 268 | 238 |
| Prompt | 5,816 | 5,404 |

The first token of a later chat turn came after 0.19 s (median, 7-11K-token prompts), an exact repeat after 0.013 s. December's kernel and
drafting work made decoding faster still, step by step: [history](../records/performance-history.md#gemma-4-prompts-and-features-shared-by-the-v100-lanes),
[what was tried](../development/experiments-before-1214.md#gemma-4-on-v100).

## Chat template

Use [`gemma4-chat-template-providerone-20261218.jinja`](../../deploy/gb10/gemma4-chat-template-providerone-20261218.jinja) with
`--chat-template`, on one GPU and on eight V100s. It was checked live on the V100s and not yet on a GB10.

| Template | Tool results | Next agent step reuses the last reply |
| --- | --- | --- |
| The checkpoint's own | in a `tool` turn that the model was not trained on; the thought of a tool call is lost | no |
| [Google's current one](../../deploy/gb10/gemma4-chat-template-google-4d7ae498.jinja) | in the trained format | no |
| `providerone-20261218` | in the trained format, and tool parameters are written out completely | yes; with thinking on, only if the client sends `reasoning_content` back |

[What each version changes](../records/gemma4-cuda-validation.md#chat-template-providerone-20261218). Harness checks the template's fingerprint, so
update its pin when you change the file.

A request turns thinking off with `chat_template_kwargs.enable_thinking=false`. For Harness, use the container's entrypoint: it adds
`/v1/tokenize` and the model metadata.

## Thought loops

This model sometimes repeats itself inside its thought for 100K tokens or more. `--thinking-loop-guard` closes such a thought as a thinking
budget would. It is off by default and works in both lanes; a request's `thinking_loop_guard` overrides it
([API](../api.md#thinking-loop-guard)). The limits were set on recorded roleplay thoughts, not on code or mathematics. The V100 server ran with it from
2026-12-19; no live close was recorded. The GB10 has not run it.

## Sampling contract

| | One GPU | Eight V100s |
| --- | --- | --- |
| Greedy | drafted reply = reply without drafts | the same |
| Sampled | rejection sampling: the right distribution, but other tokens than without drafts | drafted reply = reply without drafts, for the same seed |

On one GPU a fixed seed with the same settings repeats the drafted reply ([checks](../records/rejection-sampling-validation.md)).

## Records

- [Gemma 4 on CUDA](../records/gemma4-cuda-validation.md): GB10 deployments, template history, head and kernel screens, and the older text of
  this page.
- [Several requests on eight V100s](../records/gemma4-sm70-concurrency.md) and the
  [throughput work of 2026-11-15](../records/gemma4-sm70-throughput-20261115.md).
- [Measurement archive](../records/measurement-archive.md#gemma-4-26b-a4b-aeon-nvfp4-on-eight-v100s-2026-11-15).
- [Measurements on Apple Silicon](https://github.com/kklouzal/ProviderOne/blob/ffc4fa7f6c3def9d8e046078994a702a37f8a5bd/docs/recipes/gemma-4.md#what-decides-the-speed)
  from the removed MLX backend.
