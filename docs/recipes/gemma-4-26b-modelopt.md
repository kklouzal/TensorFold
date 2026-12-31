# Gemma 4 26B-A4B in ModelOpt NVFP4 (one GPU)

How to serve a ModelOpt export of Gemma 4 26B-A4B. The GB10 ran this lane for one day, 2026-11-01. It now serves the
[AEON compressed-tensors export](gemma-4.md#original-aeon-nvfp4-on-cuda), which also has the measured drafter settings; start there unless
you need this checkpoint.

| | |
| --- | --- |
| Checkpoint | [`llmfan46/gemma-4-26B-A4B-it-qat-q4_0-uncensored-heretic-NVFP4`](https://huggingface.co/llmfan46/gemma-4-26B-A4B-it-qat-q4_0-uncensored-heretic-NVFP4), tested revision `a9e81e26ed81f541ec1d7314e72c61237a24566f` |
| GPU | SM 12.x (Blackwell); tested only on a GB10 |
| Requests | one at a time (`--parallel 1`) |
| Drafts | none by default; DFlash or Sparkulator with `--drafter` |
| Input | text, images, video; no audio |
| Context | 131,072 tokens tested; the model allows 262,144 |
| KV | `bf16` only |

## Start

```sh
providerone serve /models/gemma4-26b-modelopt --backend cuda --precision checkpoint \
  --name gemma4-26b-a4b --no-drafts --parallel 1 --context 131072 --kv-dtype bf16 \
  --vision --thinking --thinking-budget 0 --host 0.0.0.0 --port 8888
```

On a GB10, use the container, as in the [GB10 guide](../../deploy/gb10/README.md); `compose.gemma4.yaml` is written for the AEON pair, so change
the model path and the drafter arguments. On 2026-11-01 the service ran with a 40 GiB limit for CUDA memory
(`PROVIDERONE_CUDA_MEMORY_LIMIT_GB=40`).

Thinking is off in this checkpoint's template and on in this command. Sampling defaults come from the checkpoint: temperature 1, top-k 64,
top-p 0.95.

## What is stored how

Only the routed experts are NVFP4 (FP4 weights and FP4 activations with the checkpoint's own scales). Attention, shared MLP, routers, embedding
and head, norms, vision and KV are BF16. ModelOpt and compressed-tensors scales mean different things; ProviderOne reads each format as its
publisher wrote it and never converts one into the other.

## Options

| Option | What it does | State |
| --- | --- | --- |
| `--drafter z-lab/gemma-4-26B-A4B-it-DFlash` | DFlash drafts. Never chosen automatically for this format. | checked in parts, no speed measured |
| `--lossless-head` | Packs the tied embedding and head without loss: 830,472,192 instead of 1,476,395,008 bytes. At most 16 verify rows. | exact in all comparisons; decode 1.03-2.87% slower |
| `--prepare-global-prompt` | Decodes the full-attention KV once per layer while a prompt runs, for scratch memory. | exact, faster long prompts; no clear effect on decode |
| `--dflash-head-w4a16` | NVFP4 copy of the drafter's head. Needs `--drafter-bits 8`. | measured on the AEON export only |
| `--spark-global-gqa` | With a Sparkulator drafter: grouped attention kernel. Needs `--context` of at most 131,072. | experimental |
| `--spark-sampled-q` | With a Sparkulator drafter: sampled proposals, at most 16 rows. | experimental |

`--delta4-head` belongs to the compressed-tensors export and is refused here. A Sparkulator drafter needs `--drafter-bits 16`.

## Measured on a GB10

- A prompt of 131,056 tokens plus 16 tokens of reply completed at the 131,072-token window. This shows capacity, not recall.
- 33 to 38 tokens/s in greedy 64-token replies without drafts, at a 262,144-token window. A diagnostic, not a benchmark.
- A 262,128-token prompt did not finish within the HTTP timeout of 600 seconds. The full window is not qualified.
- Video works, but answers were not always right: two directed questions passed, a general caption was wrong.

<a id="aeon-compressed-tensors-replacement-under-validation"></a>
## Records

- [Text moved from this page](../records/gemma4-cuda-validation.md#text-moved-from-the-recipe-pages-2026-12-25): the checks of 2026-11-01, the
  lossless head, the Sparkulator work and the first AEON deployment.
- [Measurement archive](../records/measurement-archive.md#2026-11-01-modelopt-26b-a4b-checkpoint) and receipts of the
  [deployment](../../deploy/gb10/history/receipts/deployment-gemma4-26b-a4b-20261101.json), the
  [kernel pair screen](../../deploy/gb10/history/receipts/gemma26b-b16-pair-screen-20261101.json) and the
  [lossless head](../../deploy/gb10/history/receipts/gemma26b-sym8-integration-20261101.json).
- [Persistent global cache](../records/trials/gemma4-persistent-global-cache.md): an investigation without a flag.
