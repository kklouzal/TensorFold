# Gemma 4 E2B (one GPU)

How to serve the dense E2B model in BF16 with its DFlash2 drafter, and with text, image, video and audio input. The GB10 served it on
2026-10-31; [E4B](gemma-4-e4b.md) and then [26B-A4B](gemma-4.md) replaced it.

**Today's GB10 image cannot run this model.** Its engine accepts only the exact stack it was checked with: Torch commit `ef46daf1` (CUDA 13.4),
Transformers 5.17.0 and Triton `3.9.0+gitfc8d31a5`. The GB10 image moved to newer versions on 2026-11-11 (commit `501e5735`), and startup now stops
with "Gemma E2B requires the protected GB10 CUDA image". To run it, build the image from a checkout of commit `bb7d945b`, or check the engine with
the new versions and update [`e2b_runtime.py`](../../src/providerone/families/gemma4/cuda/e2b_runtime.py).

| | |
| --- | --- |
| GPU | the GB10 (SM 12.1). Startup refuses every other GPU. |
| Requests | one at a time (`--parallel 1`) |
| Context | 131,072 tokens |
| Weights and KV | BF16 |

| Role | Repository | Tested revision |
| --- | --- | --- |
| Target | `DavidAU/gemma-4-E2B-it-The-DECKARD-Expresso-ONE-Universe-HERETIC-UNCENSORED-Thinking` | `a91cc4c5eaa277338bff3fd2889725bb6e07c2e0` |
| Drafter | `rasyosef/gemma-4-E2B-it-dflash2` | `6eb3ade2e4ae841974d692e9edc177dcaa7e20ff` |

Download both completely. If the snapshot directories contain links, mount the whole Hugging Face cache.

## Start

With a matching image, use [`compose.gemma4-e2b.yaml`](../../deploy/gb10/compose.gemma4-e2b.yaml) with a copy of
[`gemma4-e2b.env.example`](../../deploy/gb10/gemma4-e2b.env.example), as the [GB10 guide](../../deploy/gb10/README.md) describes:

```sh
docker compose --env-file /path/to/gemma4-e2b.env -f deploy/gb10/compose.gemma4-e2b.yaml up -d
```

| Setting | Values |
| --- | --- |
| `--draft-rows` | 2 to 8, default 8 (seven proposals) |
| `--drafter-bits` | `16` (default), or `8` for private FP8 copies of the drafter. `8` has no measurements. |
| `--chat-template` | leave it out. The template for 26B-A4B is not for this model. |

## Behavior to know

- Greedy replies are the same with and without drafts. Sampled replies use rejection sampling: the right distribution, but other tokens.
- Audio is mono, 16 kHz, at most 30 seconds per segment; longer clips are refused. The sound of a video is not read; send it as a
  separate `input_audio` part. Replies are text ([API](../api.md)).
- Images from the web need `--vision-urls`.
- Requests with `logprobs` and decision requests get HTTP 400.

## Checked on a GB10, 2026-10-31

- 1,423 CPU checks, 38 checks of image, video and audio processors, and 23 HTTP checks of the installed image passed.
- Logits were the same for one to eight verify rows, and greedy replies the same with and without drafts.
- 131,040 prompt tokens plus 32 tokens of reply completed at the full window, from a source mount and not from the installed image.
  This shows capacity, not recall.

Speed was never measured; eight rows and a BF16 drafter are correct settings, not proven best ones.
Details: [validation record](../records/gemma4-e2b-validation.md),
[deployment receipt](../../deploy/gb10/history/receipts/deployment-gemma4-e2b-baseline-20261031.json).
