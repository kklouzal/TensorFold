# Qwen3.6-35B-A3B (`qwen3_5_moe`)

How to serve this mixture-of-experts model on one NVIDIA GPU. Its layers are the 27B's (Gated DeltaNet, with full attention in every fourth
layer), with routed experts in place of the dense MLP.

| | MLX 4-bit | Compressed-tensors NVFP4 |
| --- | --- | --- |
| Checkpoint | `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP` | `AEON-7/Qwen3.6-35B-A3B-heretic-NVFP4` |
| GPU | compute capability 8.9 or newer, about 32 GiB | SM 12.x (Blackwell); 16 GB with experts in system RAM |
| Drafts | its own MTP head, and copies of the context | separate DFlash model, and copies of the context |
| Several requests | yes | yes |
| Images | no | no |
| Section | [MLX 4-bit](#mlx-4-bit) | [NVFP4](#original-ct-nvfp4-and-dflash-v1) |

More than one GPU, EXL3 and GGUF are not supported. Also on this page: [context beyond 262,144 tokens](#context-and-yarn),
[several requests](#several-requests), [measurements](#measurements), [how it executes](#cuda-execution).

## MLX 4-bit

```bash
providerone pull TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP
providerone serve TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP --name bench
```

Tested revision: `81169a9bc511a27c1b4eedb77a2cd98ced431847` (20.9 GB). The weights are `mlx-community/Qwen3.6-35B-A3B-4bit`, in groups of 64, with
routers and the shared-expert gate at 8 bits. That conversion lacks the MTP layer, so ProviderOne's copy adds it as `mtp-4bit.safetensors`. The
mlx-community folder works too once that file is in it.

After loading, a GB10 has about 75 GB left for caches. Attention needs 20 KB a token and DeltaNet 63 MB a stream.

The chat template thinks by default: the reasoning comes in `reasoning_content` before the answer in `content`, and `max_tokens` counts both. The server
warns when a reply reaches `max_tokens` before its thought ends. `--no-thinking`, or `"chat_template_kwargs": {"enable_thinking": false}` in a
request, turns thinking off.

`--no-drafts`, or `"draft": false` in a request, turns drafts off. The reply stays the same.

<a id="original-ct-nvfp4-and-dflash-v1"></a>
## NVFP4 with DFlash

```bash
providerone serve /models/heretic-nvfp4 --backend cuda --name heretic \
  --drafter /models/qwen36-dflash --context 4096 --vram-experts auto \
  --draft-rows 8 --drafter-bits 16 --vram-experts-pin on
```

This is the measured profile for one request on a 16 GB Blackwell card. The drafter is `z-lab/Qwen3.6-35B-A3B-DFlash`, tested at revision
`42d3b34d588423cdae7ba8f53a8cf7789346a719`. The experts alone take 16.88 GiB, so on this card they stay in system RAM.

| Setting | Meaning |
| --- | --- |
| `--precision checkpoint` | The default and the only mode here: FP4 weights and FP4 activations with the checkpoint's own scales. |
| `--vram-experts auto`, `GIB` | Keeps the experts in system RAM with a [cache on the GPU](ram-experts.md). Without the flag the server chooses it by itself if the experts do not fit. Needs a GPU with its own memory. |
| `--vram-experts-pin on` | Pins the experts in RAM for faster uploads. Default `off`. |
| `--draft-rows N` | 2 to 128 rows for one request, at most 16 with `--parallel`. Default: the drafter's block of 16. |
| `--drafter-bits` | `16` (or `0`) keeps the drafter in BF16, `8` and `4` make private FP8 or NVFP4 copies. Only proposals change. |
| `--drafter none` | No DFlash. Without the flag the server uses the drafter if it has been pulled. |

`--mtp-drafts` does not apply. Greedy replies are the same with and without drafts. Sampled replies use rejection sampling: the right distribution, but
other tokens than without drafts ([checks](../records/rejection-sampling-validation.md)).

Measured on an RTX PRO 2000 Blackwell (16 GB), October 2026:

| Profile | Decode |
| --- | ---: |
| One request, eight draft rows, 7.29 GiB expert cache | about 37 tok/s |
| Four requests, four draft rows, together | 57.70 tok/s |

[Qualification with all conditions](../records/qwen36-ct-nvfp4-validation.md).

## Context and YaRN

The native window is 262,144 tokens; the server takes it if memory allows. `--yarn-factor F` stretches the positions with the static YaRN policy of the
[27B](qwen3.8-27b.md#context-and-yarn), for both formats. The model card's reach of 1,010,000 tokens needs `--yarn-factor 4` (1,048,576 positions).

- **Memory.** The ten attention layers hold 20 KiB a token in bf16: 20 GiB for one stream of 1,048,576 tokens. The MTP layer adds 2 KiB a token.
- **DFlash.** The drafter's own limit is 262,144 positions. For a longer window use `--drafter none`, or stay at `--context 262144`.
- **Quality.** Static YaRN applies at every length and can hurt short texts, as the card says.
- **State.** Frequencies, amplitudes and drafting were checked against Transformers and on a small synthetic model. The full model was never run at an
  extended window.

## Several requests

```bash
providerone serve TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP --parallel 8 --name bench
```

`--parallel N` decodes up to N requests in shared rounds, and every reply equals the same request served alone. A new prompt fills 1,024 tokens a
round while the others decode. Startup reserves N full windows, three kept prompt ends and the graph buffers; a `--context` that does not fit is
refused, and the message names the one that does. A stream that decodes alone runs as fast as without `--parallel`.

Measured by the original project on one RTX PRO 6000 Blackwell Max-Q (NGC 26.07, torch 2.13, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
checkpoint revision 81169a9), with 8 client threads over HTTP:

| | `--parallel 1` | `--parallel 4` | `--parallel 8` |
| --- | ---: | ---: | ---: |
| Label JSON: 32 requests, public-domain passages, up to 1,410 tokens, default sampling | 904 tok/s | 1,255 tok/s | 1,476 tok/s |
| p50 / p95 latency | 8.6 / 9.1 s | 5.9 / 8.1 s | 5.1 / 7.7 s |
| Chat: 48 requests, up to 256 tokens, half greedy, half seeded | 427 tok/s | 859 tok/s | 1,094 tok/s |
| p50 / p95 latency | 3.3 / 3.9 s | 1.6 / 2.5 s | 1.2 / 2.0 s |
| Peak memory (nvidia-smi) | 22.3 GiB | 22.1 GiB | 22.9 GiB |

Every reply's token SHA-256 is the same at each N and with `"draft": false`. The label replies repeat their JSON,
so copied continuations keep 9.3 tokens a round per stream; chats keep 2.9. One client at a time gets 912 tok/s
on the label requests at `--parallel 8`, as a lone stream replays the graphs.

## Measurements

These are the numbers of TensorFold, the original project, for the MLX checkpoint; ProviderOne has not repeated them.

One DGX Spark (GB10) in NVIDIA's `pytorch:26.07-py3` container, checkpoint revision 81169a9, against vLLM serving
`nvidia/Qwen3.6-35B-A3B-NVFP4` with MTP=3 on the same Spark (`vllm/vllm-openai`, prefix caching, chunked prefill,
`--max-num-batched-tokens 8192`, `--gpu-memory-utilization 0.60`).

Decode with the [public benchmark command](README.md#measurements); drafted replies equal `"draft": false` ones:

| | Code sampled | Chat sampled | Code greedy | Chat greedy |
| --- | ---: | ---: | ---: | ---: |
| TensorFold | 179.4 tok/s | 141.3 tok/s | 166.6 tok/s | 162.8 tok/s |
| vLLM, MTP=3 | 120.6 tok/s | 100.6 tok/s | 122.1 tok/s | 117.0 tok/s |

Serial decoding (`--no-drafts`) runs at 86-88 tok/s. A round verifies up to four rows, and each row brings its
own eight experts, so a round reads about twice the bytes of one serial step; longer drafts pay off only when
most of their rows are kept.

Cold prefill with `tools/prefill_cold.py` (chat prompts from the Python standard library at exact rendered
lengths, a unique first line each so nothing resumes; median time to first token of three):

| Prompt tokens | 2,048 | 8,192 | 16,384 | 32,768 | 65,536 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TensorFold | 7,161 tok/s | 7,353 tok/s | 6,541 tok/s | 5,257 tok/s | 3,688 tok/s |
| vLLM, MTP=3 | 5,907 tok/s | 5,881 tok/s | 5,090 tok/s | 3,951 tok/s | 2,693 tok/s |

The server process peaks at 31.3 GiB (nvidia-smi) during the 65,536-token prompts; vLLM holds its memory
reservation, 72.9 GB at 0.60.

<a id="cuda-execution"></a>
## How it executes

For developers. Code: `src/providerone/families/qwen3_5_moe/cuda/`.

- **MLX prompts** use bf16 activations: 0.90-0.96x the speed of FP8 prompts from 2k to 128k, and 1.23-1.89x vLLM on NVIDIA's NVFP4 export
  from 2k to 64k. `--prefill-fp8` selects FP8 ([prompt precision](cuda.md#prompt-precision)).
- **Verify windows** run the 27B's shared kernels, with experts from `src/providerone/cuda/experts.py`: the router's top 8 of 256 by fp32 logit (ties to
  the lower id), weights renormalized over the eight, the shared expert as expert 256 with a sigmoid gate, summed in slot order. A (row, expert) pair
  gives the same bits in any window.
- **Drafts.** A round first tries a copied continuation when the context repeats eight or more tokens, otherwise a chain of up to three MTP drafts. A
  chain stops after a draft with less than 30% probability.
- **Graphs.** Rounds of one stream replay CUDA graphs captured per width and context bucket. Rounds over several streams, prompts, and experts in RAM run
  without graphs.
- **Kept states** lie at the start of the second message, at the start of the last assistant turn and at prompt ends.
- **MTP cache copies** keep the arena origin of the cache they come from; their K and V buffers are private.
- **NVFP4 calibration.** Activation quantization multiplies by the stored FP32 input scale directly. Rebuilding it from a rounded reciprocal can change
  scale bytes. Output calibration uses separately rounded reciprocals and their FP32 product.
- **NVFP4 experts in RAM.** One aligned record per expert (1,769,536 bytes with 40 bytes of padding) is uploaded once per miss. Startup prepares the pool's
  field views before the first use; a failed resize keeps the old pool, a failed retirement keeps its owners.
- **NVFP4 experts on the GPU** are grouped on the device without reading the routes back. Tests compare both ways bit for bit.
- **One attention cache.** With graphs, the full context is reserved once and shared by prefill, graphs and kept states. A new conversation copies the
  previous one's kept states out, or drops them if there is no room.

Older text of this page, with the first NVFP4 host check and upstream's results on a Mac:
[measurement archive](../records/measurement-archive.md#text-moved-from-recipe-and-component-pages-2026-12-25).
