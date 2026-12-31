# Gemma 4 E4B (one GPU)

How to serve the dense E4B model with text, image, video and audio input. The GB10 served it until 2026-11-01, when
[26B-A4B](gemma-4.md) replaced it.

**Today's GB10 image cannot run this model.** Its engine accepts only the exact stack it was checked with: Torch commit `ef46daf1` (CUDA 13.4),
Transformers 5.17.0 and Triton `3.9.0+gitfc8d31a5`. The GB10 image moved to newer versions on 2026-11-11 (commit `501e5735`), and startup now stops
with "Gemma E2B requires the protected GB10 CUDA image". To run it, build the image from a checkout of commit `bb7d945b`, or check the engine with
the new versions and update [`e2b_runtime.py`](../../src/providerone/families/gemma4/cuda/e2b_runtime.py).

| | |
| --- | --- |
| GPU | the GB10 (SM 12.1). Startup refuses every other GPU. |
| Weights | the original BF16 checkpoint, or a ModelOpt NVFP4 export of it with ProviderOne's quantization manifest |
| Drafter | Google's E4B assistant or an EAGLE3 head, both BF16. None is chosen automatically. |
| Requests | one at a time (`--parallel 1`) |
| Context | 131,072 tokens |
| KV | BF16 |

## Checkpoints

| Role | Repository | Tested revision |
| --- | --- | --- |
| Target, BF16 | [DavidAU E4B DECKARD V2](https://huggingface.co/DavidAU/gemma-4-E4B-it-The-DECKARD-V2-Strong-HERETIC-UNCENSORED-Thinking) | `2c91d3253385fe92a898799a93b94ce806b8c840` |
| Drafter: assistant, about 159 MB | [Google E4B assistant](https://huggingface.co/google/gemma-4-E4B-it-assistant) | `8d0031ea8c2109e2b1e86bb9368a4539b537f80a` |
| Drafter: EAGLE3, about 1.745 GB | [slinhug EAGLE3 E4B 32K drafter](https://huggingface.co/slinhug/eagle3-e4b-drafter-32k) | `ba0c76216c11f03da3d668d66673e7b2acfc75ca` |

The mixed NVFP4 weights that the GB10 served were made locally from the BF16 target and are not published. The E2B model's DFlash2
drafter does not fit E4B. The EAGLE3 checkpoint names no license for its weights. EAGLE3 was checked on the CPU only; its output on a GPU and
the speed of both drafters were never measured.

## Start

Inside a matching GB10 image, after its CUDA entrypoint ([GB10 guide](../../deploy/gb10/README.md)):

```sh
providerone serve /models/e4b --backend cuda --precision checkpoint --name gemma4-e4b \
  --drafter /models/e4b-assistant --drafter-bits 16 --draft-rows 4 \
  --parallel 1 --context 131072 --kv-dtype bf16 --vision --thinking --thinking-budget 0 \
  --host 0.0.0.0 --port 8888
```

| Setting | Values |
| --- | --- |
| `--draft-rows` with the assistant | 2 to 8, default 7. The GB10 used 4 (three proposals). |
| `--draft-rows` with EAGLE3 | 2 to 4, default 4 |
| Memory, as deployed | `PROVIDERONE_CUDA_MEMORY_LIMIT_GB=32`, `PROVIDERONE_MEMORY_RESERVE_GIB=16`, 20 GiB of CPU memory for the container |

## Behavior to know

- **Thinking is always on.** The checkpoint's template sets it. A request with `enable_thinking: false` gets HTTP 400. Give replies enough
  tokens for the thought and the answer. The repository also holds `chat_template-instruct.jinja`; the server does not select it.
- **Requests are greedy unless they say otherwise.** The checkpoint has no `generation_config.json`.
- **Sampled requests with drafts** use rejection sampling: the right distribution, but other tokens than without drafts.
- **Audio** is mono, 16 kHz, at most 30 seconds per segment. The sound of a video is not read; send it as a separate `input_audio` part.
  Replies are text ([API](../api.md)).

## NVFP4 weights

The engine accepts a complete export with `quant_method=modelopt`, `quant_algo=NVFP4`, static calibration of weights and activations, all
258 active attention and MLP projections packed, and the file `providerone_quantization_manifest.json`. It checks every hash in the
manifest before serving. Embeddings, the tied head, vision, audio, norms and KV stay BF16. FP8 projections, quantized tables and quantized KV
are refused. Use `--precision checkpoint`.

`providerone quantize plan ./original-e4b-bf16` prints which tensors such an export packs. It does not convert the weights; the public tools have no
converter ([quantization guide](../quantization.md#offline-nvfp4-planning)).

## Measured on a GB10

- 131,056 prompt tokens plus 16 tokens of reply completed at the full window, with 10 of 13 proposals accepted. At least 25.09 GiB of host
  memory stayed free. This shows capacity, not recall or speed.
- API checks passed for schema output, tools, Responses, streaming, token counts, cancellation, images, audio and video. Replies with and
  without drafts were identical. The video answer to a question about motion was wrong, and speech recognition made mistakes.

## Records

[Text moved from this page](../records/gemma4-cuda-validation.md#text-moved-from-the-recipe-pages-2026-12-25),
[deployment receipt](../../deploy/gb10/history/receipts/deployment-gemma4-e4b-20261101.json),
[measurement archive](../records/measurement-archive.md#historical-gb10-e4b-deployment-2026-11-01).
