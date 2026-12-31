# Qwen3.8-27B (`qwen3_5`)

How to serve the dense Qwen3.5 and Qwen3.8 models on one or two NVIDIA GPUs. They combine Gated DeltaNet and full attention, and draft with a
separate DFlash2 model.

```bash
providerone pull TensorFold/Qwen3.8-27B-MLX-4bit z-lab/Qwen3.8-27B-DFlash2
providerone serve TensorFold/Qwen3.8-27B-MLX-4bit --name bench
```

The server uses DFlash2 by itself once it is pulled. Without a drafter it does not start, unless you pass `--no-drafts`.

- [Choose a checkpoint](#cuda): [MLX](#mlx-4-bit-one-or-two-gpus), [NVFP4](#nvfp4-checkpoints), [AEON's mixed NVFP4](#aeon-mixed-nvfp4-export),
  [EXL3](#exl3-checkpoints-experimental)
- [Several requests](#several-requests), [context and YaRN](#context-and-yarn), [structured output](#structured-output), [images](../vision.md)
- [Replies and sampling](#replies-and-sampling), [measurements](#measurements-with-the-public-benchmark)

<a id="cuda"></a>
## Choose a checkpoint

| Checkpoint | Weights | GPUs | `--vision` | bf16 prompts against `--prefill-fp8` |
| --- | --- | --- | --- | --- |
| `TensorFold/Qwen3.8-27B-MLX-4bit` | MLX affine 4-bit, groups of 64 | one or two | yes | 0.73-0.82x from 2k to 128k |
| `nvidia/Qwen3.8-27B-NVFP4` | NVFP4 MLP and head, FP8 attention and DeltaNet | one | no | uses the checkpoint's own math |
| `turboderp/Qwen3.8-27B-exl3` (3.00bpw) | EXL3 | one | yes, see [images](../vision.md) | the same speed |

Other MLX affine weights work too: 2, 3, 4, 5, 6 or 8 bits in groups of 32, 64 or 128, also mixed by layer ([quantization](../quantization.md)). The
CLI checks the format before it downloads weights. `Mia-AiLab/Qwen3.8-27B-EXL3`, its 2.0 and 3.5 bpw versions and the drafter
`Mia-AiLab/Qwen3.8-27B-DFlash2-EXL3-5.0bpw` were never loaded here.

Use the [CUDA container setup](../../RUNBOOK.md#dgx-spark) for any of them. What the precision options mean: [CUDA guide](cuda.md#prompt-precision).

### MLX 4-bit, one or two GPUs

The command at the top serves one GPU. For two, pull the model and drafter on both machines, then start rank 1 before rank 0:

```bash
providerone serve TensorFold/Qwen3.8-27B-MLX-4bit --tp 2 --rank 1 --master 192.0.2.1
providerone serve TensorFold/Qwen3.8-27B-MLX-4bit --tp 2 --rank 0 --master 192.0.2.1 --name bench --host 0.0.0.0
```

One and two GPUs each have their own serial reference: replies can differ in the last bits between them. For developers:
[kernel map](../../src/providerone/families/qwen3_5/cuda/README.md).

### NVFP4 checkpoints

```bash
providerone pull nvidia/Qwen3.8-27B-NVFP4 z-lab/Qwen3.8-27B-DFlash2
providerone serve nvidia/Qwen3.8-27B-NVFP4 --host 0.0.0.0 --port 8080
```

The engine reads NVIDIA's ModelOpt export as it ships, compressed-tensors NVFP4 and FP8 exports, and mixed ModelOpt exports such as
[AEON's](#aeon-mixed-nvfp4-export). Codes and scales go to the GPU unchanged. By default the layers run in the checkpoint's own activation math;
`--precision full` uses bf16 activations ([NVFP4 precision](cuda.md#nvfp4-precision), with quality and speed on an RTX PRO 6000).

- One GPU: `--tp 2` and `--vision` stop at startup.
- `--parallel` works as with the MLX checkpoint.
- With `--precision full`, `--prefill-fp8` selects FP8 prompts. They round NVFP4 codes to e4m3, by 2^-4 at most.

Decode on one DGX Spark (GB10) against the MLX 4-bit checkpoint, same engine and box, alternating (MLX, NVFP4, NVFP4, MLX), 64 tokens,
five seeds, medians:

| Cell | NVFP4 | MLX 4-bit | vLLM MTP=3 (NVFP4) |
| --- | ---: | ---: | ---: |
| Code, sampled | 47.1 tok/s | 57.8 tok/s | 23.4 tok/s |
| Chat, sampled | 38.2 tok/s | 50.0 tok/s | 25.4 tok/s |
| Code, greedy | 47.2 tok/s | 53.9 tok/s | 25.8 tok/s |
| Chat, greedy | 38.3 tok/s | 50.1 tok/s | 24.7 tok/s |

The table predates a fix to the FP8 lane matmul (its pipeline stages now start on 128-byte lines), which took a
12-row verify from 103 ms to 85 against the MLX checkpoint's 84, although the attention and DeltaNet weights are 8-bit
(16.3 GB read a token against 14.4). Tokens a round match (4.0-5.2). Cold prefill ran 1,834 / 1,872 / 1,779 / 1,563 /
1,240 tok/s at 2k / 8k / 16k / 32k / 64k on the FP8 prompt path (today's `--prefill-fp8`), level with the MLX
checkpoint's. The startup estimate is 62.5 GiB at the 262,144-token window.

### AEON mixed NVFP4 export

`AEON-7/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-NVFP4-MIXED` (revision `282e6775`) is a ModelOpt 0.46.0 mixed export:
the MLPs of layers 0-55 are NVFP4 with static FP4 activation scales (168 projections), and the attention and DeltaNet
projections and the MLPs of layers 56-63 are FP8 with a scale per output channel and dynamic per-token activations,
ModelOpt's `FP8_PER_CHANNEL_PER_TOKEN` (232 projections). The embedding, head and DeltaNet gates are bf16. Under the
default `--precision checkpoint` the FP8 layers quantize each prompt or draft row under its own scale onto the FP8
tensor cores ([NVFP4 precision](cuda.md#nvfp4-precision) has the rule); `--precision full` runs bf16 rows against the
stored FP8 weights, each sum times its channel's scale. `--prefill-fp8` is refused at load for this export, since its
prompts already take the declared FP8 math. The startup line says "FP8 layers FP8 x FP8 (rows quantized a token at a
time)".

The export also ships a `tokenizer.json` (sha256
`6f32ce20…`) whose pre-tokenizer splits combining marks from their letters: `\p{L}+` where the model it was tuned from,
`Qwen/Qwen3.8-27B` (revision `1d4bf0f2`, `tokenizer.json` sha256 `0997f410…`), has `[\p{L}\p{M}]+`. Devanagari, Thai
and Arabic text with marks therefore encodes into other tokens; English, code, CJK, Korean and Vietnamese samples encode
the same. The vocabulary, merges and added tokens are equal, so `--tokenizer` admits upstream's file in place of the
shipped one (the startup log reports `pre_tokenizer, decoder, padding` as differing; the decoder's byte-level options
leave decoded text unchanged):

```bash
TOKENIZER=$(python3 -c "from huggingface_hub import hf_hub_download as get; print(get('Qwen/Qwen3.8-27B', 'tokenizer.json', revision='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'))")
providerone serve AEON-7/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-NVFP4-MIXED --tokenizer "$TOKENIZER"
```

With the upstream tokenizer, the default precision and DFlash2, on one DGX Spark (GB10), 2026-10-19: 512-token greedy replies decoded at 76.4 (code), 30.5
(chat), 81.1 (JSON) and 11.1 (Hindi) tok/s in the engine at an 8,192-token context, against 11.2-12.2 without drafts, and at 31-53 tok/s through
`providerone serve` with short and 4,096-token prompts. Prompts ran at about 1,750 / 2,580 / 2,300 tok/s at 4k / 16k / 32k tokens. Tool use, recall
and output quality against a reference were not tested
([conditions](../records/optimization-validation.md#qwen38-27b-aeon-mixed-nvfp4-2026-10-19)).

### EXL3 checkpoints (experimental)

The engine reads turboderp's EXL3 packs (`turboderp/Qwen3.8-27B-exl3`, a branch per size, `mul1` codebook, 6-bit head) through the shared
[EXL3 module](exl3.md), on one GPU. Download a size by its branch, then serve the folder:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('turboderp/Qwen3.8-27B-exl3', revision='3.00bpw', local_dir='qwen27b-exl3-3.00bpw')"
providerone pull z-lab/Qwen3.8-27B-DFlash2
providerone serve qwen27b-exl3-3.00bpw --host 0.0.0.0 --port 8080
```

Measured on one DGX Spark (GB10) through `providerone serve`, the 3.00bpw pack against the MLX 4-bit checkpoint on
the same engine and box, the [public benchmark command](README.md#measurements), medians of 15 runs a cell:

| Cell | EXL3 3.00bpw | MLX 4-bit | vLLM MTP=3 |
| --- | ---: | ---: | ---: |
| Code, sampled | 83.4 tok/s | 57.5 tok/s | 23.4 tok/s |
| Chat, sampled | 44.2 tok/s | 49.7 tok/s | 25.4 tok/s |
| Code, greedy | 64.5 tok/s | 53.6 tok/s | 25.8 tok/s |
| Chat, greedy | 39.9 tok/s | 50.0 tok/s | 24.7 tok/s |

A 12-row round costs 75 ms on the pack against 84 on the MLX checkpoint (10.1 GB of weights a token against
14.4). The chat cells keep fewer drafted tokens a round (3.0-3.3 against 4.2), since DFlash2 was trained on the
unquantized model. Cold prefill runs 880-970 tok/s from 2k to 16k and 720-890 at 32k-64k, about two thirds of the
MLX checkpoint's bf16 prompts and half its `--prefill-fp8` ones. The engine and drafter take 13.2 GiB after loading;
a 64k prompt peaks at 28 GiB allocated. Other branches of the pack load through the same path; only 3.00bpw is
measured here.

## Several requests

```bash
providerone serve TensorFold/Qwen3.8-27B-MLX-4bit --parallel 16 --context 8192 --name bench
```

`--parallel N` decodes up to N requests in shared rounds: each stream verifies its own DFlash2 tree in one
forward, and every reply equals the same request served alone. A new prompt prefills 1,024 tokens a round
while the other streams decode. States kept at message starts let prompts that share a system prompt resume
there. Each stream's caches reserve addresses for its prompt and reply once, at admission; two ranks map them whole
then, one GPU a step at a time while memory lasts, in place ([cache memory](cuda.md#cache-memory)).

On one DGX Spark, with the workload from TensorFold's issue #38 (48 chat requests of 3,000 to 5,100 tokens sharing a
2,900-token system prompt, up to 512 tokens each, greedy, all sent at once), TensorFold serves 161.7 tok/s at
16 in flight with a 25.4 GiB peak (nvidia-smi). vLLM with `nvidia/Qwen3.8-27B-NVFP4`, MTP=3, prefix caching
and `--max-num-seqs 16` serves 132.1 tok/s at 51.7 GiB on the same Spark. At 8 and 4 in flight TensorFold
serves 147.5 and 112.0 tok/s. `tools/shared_prefix_prompts.py` builds the workload and
`tools/shared_prefix_load.py` sends it (`--concurrency`, `--mem` for the memory peak).

## Context and YaRN

The checkpoints declare 262,144 positions of default RoPE, and `providerone serve` admits that by default. On CUDA,
`--yarn-factor F` extends the text RoPE with static YaRN to F times the native positions; the upstream card's
1,000,000-token reach is `--yarn-factor 4` (1,048,576 positions):

```bash
providerone serve TensorFold/Qwen3.8-27B-MLX-4bit --yarn-factor 4 --context 1048576
```

- YaRN applies to every prompt and decode path, for MLX, EXL3 and NVFP4 checkpoints. Both ranks of `--tp 2` need the same factor.
- A checkpoint can declare YaRN itself; `--yarn-factor` overrides it. Startup prints the factor, amplitude (1.1386 at factor 4) and position limit.
- `--context` still decides how much memory is reserved: bf16 attention caches take 64 KiB a token, 64 GiB for one stream at 1,048,576 tokens.
- The drafter keeps its own positions. It only proposes tokens.
- The model card notes that static YaRN applies at every length and can hurt short texts.
- Frequencies and rotation were tested against Transformers and on a synthetic model. The full model was never run at the longer window: recall,
  quality, memory and speed there are unknown.

## Structured output

With `pip install 'providerone[grammar]'` (xgrammar), serving on one or two GPUs enforces `response_format` and the
`guided_*` fields: target rows are masked by their paths' grammar before sampling. The rules under
[replies and sampling](#replies-and-sampling) apply. See [the API reference](../api.md#structured-output).

## Replies and sampling

- **Greedy** replies are the same with and without drafts.
- **Sampled** replies use rejection sampling: the right distribution, but other tokens than without drafts. A fixed seed with the same settings repeats the
  drafted reply, also with a reused prompt or beside other requests ([checks](../records/rejection-sampling-validation.md)).
- **Defaults** come from the checkpoint's `generation_config.json`, `repetition_penalty` included, as in vLLM. A checkpoint can disagree with its
  model card: AEON's export declares `repetition_penalty` 1.05 where its card recommends 1.0. To follow a card, pass `--repetition-penalty`,
  `--temperature`, `--top-p` and `--top-k` yourself.

## Measurements with the public benchmark

MLX 4-bit in NVIDIA's `pytorch:26.07-py3` container on GB10, decode medians from the original project. ProviderOne has not repeated them.

| Ranks | Code sampled | Chat sampled | Code greedy | Chat greedy |
| --- | ---: | ---: | ---: | ---: |
| One | 49.6 tok/s | 45.8 tok/s | 49.2 tok/s | 45.9 tok/s |
| Two | 82.4 tok/s | 58.9 tok/s | 76.2 tok/s | 71.1 tok/s |

To repeat them, use the checkpoint and default drafts with the [public benchmark command](README.md#measurements); its prompts, 64-token replies and
seeds 1234 to 1238 define these cells.

A change to a kernel needs these comparisons: rows alone and in windows, tree paths and committed state, drafted against serial, resumed against
fresh, and concurrent against single requests, with thinking on and off and with tools.

<a id="a-64-gb-m5-pro-on-0351"></a>
Results on a 64 GB M5 Pro with the removed MLX backend: [measurement archive](../records/measurement-archive.md#a-64-gb-m5-pro-on-0351).
