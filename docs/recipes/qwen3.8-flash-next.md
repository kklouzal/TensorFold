# Qwen3.8 Flash Next (`qwen4_exp`)

How to serve this mixture-of-experts model on newer NVIDIA GPUs, and what each checkpoint format and setting does.
The model combines Gated DeltaNet, sparse attention, MoE, hyper-connections and hashed n-gram embeddings.

- [Choose a checkpoint](#cuda)
- Start: [MLX 4-bit](#mlx-4-bit-one-or-two-ranks), [NVFP4](#nvfp4-checkpoints), [EXL3](#exl3-checkpoints-experimental)
- [Serving](#serving): drafts, several requests, prompt reuse, n-gram tables
- [KV cache](#kv-cache) formats and [longer context with YaRN](#static-yarn-text-context-extension)
- [Images](#image-input-on-cuda)
- [Eight V100s, GGUF](#eight-v100s-gguf): paused lane, with DSpark and DFlash2 drafters
- [Draft vocabulary](#draft-vocabulary-provenance) and [measurements](#measurements)

## CUDA

### Choose a checkpoint

| Checkpoint | Format | GPUs | Notes |
| --- | --- | --- | --- |
| `TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP` | MLX affine 4-bit, groups of 32 | one, or two with `--tp 2` | 81 GB of GPU memory on a GB10 |
| `local-inference-lab/Qwen3.8-Flash-Next-NVFP4` (`7c4f1bc1`) | NVFP4 experts, MXFP8 elsewhere, NVFP4 n-gram rows | one | checked |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` (`7b719225`) | NVFP4 experts, bf16 elsewhere, FP8 n-gram rows | one | checked |
| `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4` (`925d7be6`) | mirror of local-inference-lab's export, MXFP8 n-gram rows | one | loads; replies not checked on their own |
| `turboderp/Qwen3.8-Flash-Next-exl3` (`3.05bpw_h5_ng5`) | EXL3 | one | 52 GB of GPU memory |
| Mixed GGUF (SC117) | GGUF | eight V100s | [separate lane](#eight-v100s-gguf) |

The lanes for newer GPUs were measured on SM 12.x (GB10, RTX PRO). The kernels build from compute capability 8.9 (Ada); there they are
untested. A card with less memory can keep the routed experts in system RAM: [RAM experts](ram-experts.md).

All these checkpoints contain an MTP head, which writes the drafts. If yours has none, pass `--no-drafts`; otherwise startup stops.
Use the [container setup](../../RUNBOOK.md#nvidia-gpus) for any of them.

### MLX 4-bit, one or two ranks

```bash
providerone pull TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP
providerone serve TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP --name bench
```

For two GPUs, in one machine or two, pull the checkpoint on both and start rank 1 first:

```bash
providerone serve TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP --tp 2 --rank 1 --master 192.0.2.1
providerone serve TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP --tp 2 --rank 0 --master 192.0.2.1 --name bench --host 0.0.0.0
```

Two ranks serve one text request at a time. For two GPUs in one machine, [expert ranks](ram-experts.md#two-or-more-gpus) are the
other way: they split only the routed experts, need `--vram-experts`, and also accept NVFP4.

### NVFP4 checkpoints

The engine reads ModelOpt NVFP4 exports as published, MTP head included, on one GPU:

```bash
providerone serve local-inference-lab/Qwen3.8-Flash-Next-NVFP4 --host 0.0.0.0 --port 8080
```

With less GPU memory, keep the routed experts in system RAM and read the n-gram table from disk:

```bash
providerone serve /models/Flash-Next-NVFP4 --backend cuda \
  --vram-experts auto --ple-on-ssd --parallel 4 --context 32768
```

This needs enough system RAM for all packed experts, and GPU memory for everything else. It was not measured on a 16 GB card.

- **Precision.** Weights are used exactly as stored. Experts run in the checkpoint's own FP4 activation math on SM 12.x, and with 16-bit
  activations on other GPUs or with `--precision full` ([rules](cuda.md#nvfp4-precision)).
- **Prompts** use BF16 activations. `--prefill-fp8` selects FP8 prompts. On local-inference-lab's export BF16 ran at 0.94-1.03x of the FP8
  speed from 2k to 64k tokens. The other formats have no FP8 prompt kernel ([details](cuda.md#prompt-precision)).
- **Block-scaled FP8** layers (ModelOpt `FP8_PB_WO`, 128x128 blocks) are read too. On one GB10, a local export with them decoded 6-27%
  faster than the same weights expanded to BF16.
- **Checked** with local-inference-lab's and RadixArk's exports: replies with and without drafts are equal, resumed prompts equal fresh ones,
  and each of several concurrent replies equals the same request alone.
- **Not supported:** `--tp 2`. `ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4` (186 GB) has a layout that the loader reads, but nobody has loaded the
  whole checkpoint.

The storage formats and their kernels are described in the
[measurement archive](../records/measurement-archive.md#text-moved-from-recipe-and-component-pages-2026-12-25).

### EXL3 checkpoints (experimental)

The engine serves EXL3 packs on one GPU through the shared [EXL3 module](exl3.md), with any codebook and any width per tensor. turboderp
publishes a 3.05 bpw pack on the branch `3.05bpw_h5_ng5`. Download that branch, then serve the folder:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('turboderp/Qwen3.8-Flash-Next-exl3', revision='3.05bpw_h5_ng5', local_dir='flashnext-exl3-3.05bpw')"
python -m providerone.cuda.exl3.inspect flashnext-exl3-3.05bpw   # bits per tensor, from the headers
providerone serve flashnext-exl3-3.05bpw --host 0.0.0.0 --port 8080
```

An EXL3 pack reads its n-gram table from its own file. It refuses `--tp 2`, `--expert-ranks` above 1 and `--ple-on-ssd`. The MTP head
of turboderp's pack is complete only with `mtp_hyper_connection_mixer_patch.safetensors`, which lies outside the index; keep the file in the folder.

Measured on one DGX Spark (GB10) through `providerone serve`: the 3.05 bpw pack against the MLX 4-bit checkpoint
on the same engine and box, the [public benchmark command](README.md#measurements), medians of 10 runs a cell
(two sessions of each, alternated):

| Cell | EXL3 3.05 bpw | MLX 4-bit | vLLM MTP=3 |
| --- | ---: | ---: | ---: |
| Code, sampled | 80.8 tok/s | 76.5 tok/s | 42.4 tok/s |
| Chat, sampled | 59.4 tok/s | 62.7 tok/s | 33.2 tok/s |
| Code, greedy | 77.7 tok/s | 74.2 tok/s | 40.9 tok/s |
| Chat, greedy | 69.2 tok/s | 72.4 tok/s | 37.6 tok/s |

Drafted replies equal `"draft": false` ones (9 of 9), resumed prompts equal fresh ones, and four concurrent
streams equal their solo runs. Cold prefill runs 930-970 tok/s from 2k to 64k, about 0.4x the MLX checkpoint's
2,300-2,500: the routed experts decode their tiles again for every 16 rows. The pack's weights take 52 GB of GPU
memory against the MLX checkpoint's 81 GB, so on a Spark the default window is the full 262,144 tokens (57.6 GiB
allocated after loading) where the MLX checkpoint's is about 74,000; the 32.6 GB n-gram table stays in the page
cache.

Against ExLlamaV3 on the same packs (engine 0.3.4.1), the mean loss per token agreed within 0.0005. Without drafts ProviderOne ran at 1.51-1.55x
ExLlamaV3's speed on a mixed-width 4.15 bpw pack and 5-6% slower on the uniform 3.05 bpw pack; with drafts the 3.05 bpw pack decoded 1.6-2.2x
as fast. [Method and tables](../records/measurement-archive.md#text-moved-from-recipe-and-component-pages-2026-12-25).

To test a pack: `PROVIDERONE_EXL3_FLASHNEXT=flashnext-exl3-3.05bpw pytest -q tests/cuda/test_qwen4_exp_exl3.py`.

### Serving

**Drafts.** The MTP head proposes up to four tokens a round (`--mtp-drafts N`). A chain stops early when the head's probability for a draft falls
below `--mtp-confidence` (0.70). Replies are the same with and without drafts. `--no-drafts`, or `"draft": false` in a request, turns them off.

**Several requests.** On one GPU, `--parallel N` decodes up to N requests in shared rounds; `auto` means one. Every reply equals the same request
alone. Startup captures CUDA graphs for the shared rounds in the memory that is left; `PROVIDERONE_MULTI_GRAPH_MIB=N` sets the limit, `0` turns
them off. With `--tp 2` the server takes one request at a time.

**Prompts beside running replies.** A round runs the live replies and the next piece of a waiting prompt in one pass. Prompts then fill fast, but
live replies slow down to about a tenth of their speed (2.6-3.2 of 32-41 tok/s on one Spark). `--decode-share 0.25` about doubles the
decode speed during a prompt and roughly halves prompt speed. The default is 0.

**Prompt pieces** are 2,048 rows (1,024 on V100), or fewer if memory is short. `--prefill-rows N` (256 to 16,384) or `PROVIDERONE_PREFILL_ROWS`
changes them. Larger pieces need a larger workspace.

**Prompt reuse.** The server keeps the state of recent prompts. A request that repeats or extends one continues from it:

- States are kept at the end of a prompt, after a shared system block (the start of the second message), and at the start of the last
  assistant turn. With `--parallel` above 1 also at the start of the last other message.
- An exact repeat answers without a prompt pass if several requests are allowed, and recomputes one row otherwise.
- A follow-up prefills the previous reply again.
- With `--parallel` above 1 there are eight such states. The least valuable goes first: tokens saved, times recent use, halved every 120 seconds
  ([rules](../components/deepseek-v41-prefix-cache.md)).

**N-gram tables** stay in files and are read through the page cache. On a GPU that shares memory with the CPU they compete with the weights. If an
explicit `--context` leaves no room for them, startup says so, and lookups read from disk: about 1.3x the time on prompts. `--ple-on-ssd` reads
only the rows that are needed; it supports affine, BF16, FP8 and NVFP4 tables.

### KV cache

The default is `--kv-dtype bf16` (`fp16` for GGUF on V100). A smaller format admits a longer context and changes the output slightly. In every
format, replies with and without drafts are equal and a resumed prompt equals a fresh one.

| `--kv-dtype` | Bytes per position for one 256-value key or value |
| --- | ---: |
| `bf16`, `fp16` | 512 |
| `int8` | 272 |
| `rotorquant8`, `rotorquant8-norm` | 264 |
| `rotorquant7` | 232 |
| `rotorquant6`, `rotorquant6-norm`, `rotorquant6-outlier-norm` | 200 |
| `int4` | 144 |
| `rotorquant-planar4`, `rotorquant-iso4`, `rotorquant-iso64-norm4`, `rotorquant-signed128-4`, `rotorquant-signed64-norm4` | 136 |
| `rotorquant-planar3`, `rotorquant-iso3` | 104 |

A token costs 30,784 bytes in bf16, 18,304 in int8 and 11,648 in int4, counting the scales, the BF16 indexer and the MTP head's own
cache: 1.68x and 2.64x smaller (the keys and values alone shrink 1.88x and 3.56x).

Keys and values can differ. Each explicit side overrides that side of `--kv-dtype`:

```bash
providerone serve MODEL --backend cuda --kv-dtype int8 --kv-key-dtype rotorquant6
```

How the formats work:

- `int8` and `int4` rotate each group of 32 values with a 32-point Hadamard transform and store codes with one fp16 scale, as ExLlamaV3's `-cq 8`
  and `-cq 4` do.
- RotorQuant stores packed Lloyd-Max codes with an FP32 scale per 128 values. Names with `norm` also correct the length of
  each restored group.
- Two formats with the same size are not interchangeable: a cache belongs to one engine with one pair of formats. Both ranks of `--tp 2` must agree.
- The indexer's keys stay BF16. If a value cannot be represented, the affected request stops; the server never changes the format on its own.

Measured quality and speed: [optimization validation](../records/optimization-validation.md),
[format matrix over all families](../fork-reference.md#kv-cache-formats).

<a id="static-yarn-text-context-extension"></a>
### Longer context with YaRN

The checkpoint's own window is 262,144 tokens. Static YaRN stretches it; factor 2 allows 524,288 tokens of prompt plus reply:

```bash
providerone serve /path/to/checkpoint --backend cuda --yarn-factor 2 --context 524288
```

- The flag overrides the checkpoint's own setting (`text_config.rope_parameters`: `rope_type` `yarn`, `factor`,
  `original_max_position_embeddings`) and does not edit files.
- Without `--context`, or with `--context 0`, the server takes the largest window that memory allows. An explicit window that does not fit stops
  before the weights load.
- [Qwen recommends](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices) factor 2 for 524,288 tokens and warns that static YaRN can lower
  the quality of short contexts. Test your own prompts first; the server does not judge quality.
- It applies to text attention, the sparse indexer, MTP and the text positions of image prompts. The vision tower keeps its own positions.

## Image input on CUDA

Use `--vision` on one GPU with `--parallel` of at least two. Requests with images always prefill from the start. The
[image recipe](flash-next-vision.md) covers tower weights, memory, video and the vision file for EXL3 packs.

## Eight V100s (GGUF)

This lane served the mixed GGUF model SC117 on eight V100 32 GB until November 2026. It is paused: DeepSeek-V4.1 has the machine now, and the code
and scripts stay. Start with the [V100 guide](../../deploy/v100/README.md), which has the launch command, the measured results and every
setting of the container. What the engine offers there:

| Subject | Options |
| --- | --- |
| GPUs | `--tp 1`, `2`, `4` or `8`. The model needs the memory of eight 32 GB cards. |
| Routed experts | `--expert-tensor-parallel-size 8`, `4` or `2` with `--tp 8`; everything else stays split over eight GPUs. The production launch uses 4 with its own native kernels. The plain server option uses slow reference kernels. |
| KV | `fp16`, `int8` and the RotorQuant formats per side. Production used `rotorquant-iso64-norm4-h64`. The older `rotorquant-signed128-4` and `rotorquant-signed64-norm4` do not reuse prompts. |
| Full windows | `--context LIMIT --parallel N --kv-full-windows N` reserves N complete windows. `TF_KV_FULL_WINDOWS` in Compose. |
| Indexer history | `--indexer-history ram` keeps old attention-index rows in system RAM instead of GPU memory ([setup](../../deploy/v100/README.md#numa-local-indexer-archive)). |
| Kept chats over a restart | `--kv-persist-dir DIR` with the host-RAM tier. Use one directory per deployment; files of another configuration are deleted. Allow `docker stop -t 203`. Tested on the CPU only: the first V100 try discarded its files, and the fix has not been run there. |
| Kernels | `PROVIDERONE_SM70_PROFILE=optimized` selects the native operators; the default is the reference profile. |

### Drafters on V100

`--draft-method auto` reads the checkpoint given with `--drafter` and chooses the method. `mtp`, `dspark` and `dflash2` require one method and
refuse another checkpoint before loading. `--mtp-drafts` sets the depth and `--mtp-confidence` the stopping threshold for MTP and DSpark.

| Method | Needs | State |
| --- | --- | --- |
| MTP | the matching separate MTP head in GGUF | used in production, depth 4 |
| DSpark | `--drafter`, text only | works; in October 2026 two full windows fitted instead of three with MTP, and MTP was at least as fast ([record](../records/v100-flashnext-validation.md#full-window-method-selection-and-final-acceptance)) |
| DFlash2 | `--drafter`, `--tp 8`, depth at most 3, `--execution-profile-manifest` with a `draft_pairing` section ([format](../components/execution-profile-manifest.md)) | never run on V100s |

## Draft vocabulary provenance

The drafter reads the public list in `src/providerone/families/qwen4_exp/cuda/draft_vocab.txt`.
It contains 79,591 sorted IDs.
The target sampler still reads the full vocabulary, so the list affects proposals only.

The corpus is Homebrew CPython 3.14.5's standard-library `*.py` files, excluding `site-packages` and
`__pycache__`. It contains no repository or PyPI package text. Use `tokenizers==0.22.2` and
`tools/draft_vocab.py` with SHA-256
`1baf0dd08669355cf9cf6e32998e5436ce8712c3ab1bffe38d369f3fa3a86b56`.
The tokenizer JSON SHA-256 is:

```text
0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3
```

Place that tokenizer at `tokenizer.json` and copy the clean stdlib into an empty `cpython` directory,
preserving relative paths. The [Nemotron corpus-copy example](nemotron-3.5.md#draft-vocabulary-provenance)
shows the file-selection rules; change its destination to `cpython`. Then run from the repository root:

```bash
TOKENIZERS_PARALLELISM=false python3 -B tools/draft_vocab.py tokenizer.json draft_vocab.txt --size 79591 --keep-below 65536 --min-count 1 --added-tokens 'cpython/**/*.py'
```

The generator retains all IDs below 65,536 and tokenizer-added IDs, then adds corpus IDs by frequency
and fills remaining places with the lowest unused IDs. It skips empty, unreadable and oversized files.
Expected output SHA-256:

```text
88d5b483a849ae9245b78b69f41f11cdfc8b5c024f0786c1c8196263857cc93e
```

Check this hash before adopting a rebuild; a different stdlib distribution can change the corpus.
The current list replaces the older list whose PyPI corpus was not reproducible.

## Measurements

- GB10 and RTX PRO: [optimization validation](../records/optimization-validation.md), [GB10 NVFP4](../records/gb10-nvfp4-validation.md),
  [measurement archive](../records/measurement-archive.md).
- Eight V100s: [V100 guide](../../deploy/v100/README.md), [validation record](../records/v100-flashnext-validation.md),
  [benchmark trials](../records/trials/sc117-benchmark-trials.md).
- To measure your own server, use the [public benchmark command](README.md#measurements). Rates from before the current draft vocabulary do not
  apply to it.
- [Apple Silicon results](https://github.com/kklouzal/ProviderOne/blob/ffc4fa7f6c3def9d8e046078994a702a37f8a5bd/docs/recipes/qwen3.8-flash-next.md#serving)
  of the removed MLX backend.
