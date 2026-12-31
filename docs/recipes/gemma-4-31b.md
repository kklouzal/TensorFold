# Gemma 4 31B (dense): does not load today

The code reads this model's headers and layout, but no 31B checkpoint has been served. This page says why and how to try again. For a Gemma 4
model that works, use [26B-A4B](gemma-4.md).

Tested checkpoint: [AEON standard 31B NVFP4](https://huggingface.co/AEON-7/Gemma-4-31B-it-DECKARD-HERETIC-Uncensored-NVFP4), revision
`c9f11f3cbeb8efc93d5afcb5dc1b33abee1f09ba`.

**The blocker:** the published weights hold 60 FP8 scales in 35 layers that are not finite numbers. The load stops at the first one,
`model.language_model.layers.10.mlp.down_proj.weight_scale`. The file matches the publisher's SHA256, so it is not a broken download. The
publisher's own loader sets such scales to zero, which drops 960 weights. ProviderOne refuses the file instead: nobody measured what that does
to quality.

| | |
| --- | --- |
| GPU | the GB10 (SM 12.1) only, like the other dense Gemma 4 models |
| Architecture | 60 layers, hidden size 5,376, MLP size 21,504, 32 query heads, 16 local and four global KV heads, 1,024-token sliding window, vision, no audio |
| Drafter | none |
| Context | 262,144 tokens in the metadata; a first test was planned with 8,192 |

## Try a repaired checkpoint

The engine accepts only the image it was checked with, which is older than today's; see the note at the top of the
[E4B page](gemma-4-e4b.md). Inside such an image, after its CUDA entrypoint ([GB10 guide](../../deploy/gb10/README.md)), with `PROVIDERONE_CUDA_MEMORY_LIMIT_GB=40` and
`PROVIDERONE_MEMORY_RESERVE_GIB=16`:

```sh
providerone serve /models/gemma4-31b-nvfp4 --backend cuda --precision checkpoint --no-drafts --parallel 1 \
  --name gemma4-31b --host 127.0.0.1 --port 8889 --context 8192 \
  --kv-dtype bf16 --vision --thinking --thinking-budget 0
```

The server estimates about 30.09 GiB for these 8,192 tokens. Real memory use, correct output, speed, longer contexts and images all need
a first test. The checks done so far ran on the CPU: [history](../records/gemma4-cuda-validation.md#text-moved-from-the-recipe-pages-2026-12-25).
