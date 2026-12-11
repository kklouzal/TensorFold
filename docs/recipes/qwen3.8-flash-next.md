# Qwen3.8 Flash Next

The `qwen4_exp` family has Gated DeltaNet, sparse attention, MoE, hyper-connections and hashed n-gram
embeddings. The portable checkpoint below uses MLX affine 4-bit weights in groups of 32 and includes an MTP head.
CUDA also reads the NVFP4, EXL3 and SM70 mixed-GGUF formats described below.

```bash
tensorfold pull TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP
tensorfold serve TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP --name bench
```

Pass `--no-drafts` when the checkpoint has no MTP head. The default positive
draft depth requires the head.

## CUDA

### Prepared PP1 routed-expert degree (software checked)

Local Flash Next GGUF TP8 serving accepts the preparation-only option
`--expert-tensor-parallel-size 8|4|2`. EP is derived as `8/ETP` within the single
eight-rank stage. Routed banks use the corresponding expert subset and
intermediate slice; shared experts and all nonexpert operators remain TP8.
The shared-GGUF MoE MTP companion follows the target's selection. ETP4/2 does not
support the separate floating MTP import. The default omission preserves
existing profiles; `--expert-ranks` and RAM expert pools are separate modes and
cannot be combined with this option.

Select the degree before startup on every rank, alongside the existing model,
context, method, FIFO and retention options. This does not enable runtime ETP
retuning or a PP2 pipeline. Rebuild the image from this source before using the
new option; historical images below predate it. Source and fresh installed CPU
checks cover the partition and integration. New ETP4/2 uses explicit reference
execution and remains unqualified on actual V100 hardware. See the
[implementation and evidence limits](../v100-adaptive-validation.md#pp1-expert-partitions-a3).

The V100/SM70 provider reads the original mixed-GGUF shards through the same
family engine, with FP16 activations and FP32 recurrent state. It supports
TP1/2/4/8, including complete-group KV-head replication, and TP concurrency
through the existing scheduler. The packed model requires enough aggregate GPU
memory; the local host uses eight 32 GB V100s. GGUF defaults to raw
`--kv-dtype fp16`; `int8` and mixed FP16/INT8 sides use the existing cache descriptor.
The SM70 path also admits the registered RotorQuant cache formats, independently
on keys and values (see [KV cache](#kv-cache)); the V100 production launch uses
`rotorquant-iso64-norm4-h64`. Modern BF16 checkpoint providers retain their own admission.
Use `--no-drafts` for a baseline, or `--drafter /path/to/matching/stock-mtp` with
`--mtp-drafts 4` for the matching separate stock head. The original GGUF is never
rewritten. Tokenizer/config sidecars are staged in the runtime cache. See the
[V100 serving profile](../../deploy/v100/README.md) and its
[validation scope](../v100-flashnext-validation.md) before selecting a deployment.

`--indexer-history ram` selects a bounded GPU raw-indexer working set plus a
lossless asynchronous NUMA-local RAM archive on this GGUF/SM70 provider.
`--indexer-history gpu` retains the default full GPU history. Pooled indexer
keys and attention KV remain on the GPU; KV precision and drafting flags retain
their own contracts. Use the [NUMA deployment procedure](../../deploy/v100/README.md#numa-local-indexer-archive).
The archive path passed TP8 stock-MTP live checks with four full INT8 windows
and eight 260,060-token Q4 windows. These are physically allocated capacities
and same-format response checks, not full-context payload or throughput
equivalence claims. The RAM/DSpark combination remains unqualified.

The modern CUDA provider serves NVFP4 and EXL3 checkpoints, and the MLX-affine 4-bit checkpoint. Tensor parallelism reads the affine checkpoint; same-host expert ranks also support
NVFP4. CUDA `--ple-on-ssd` supports affine, BF16, FP8 and NVFP4 tables. `tensorfold serve` loads the checkpoint
you name; it picks none by itself. Use the [container setup](../../RUNBOOK.md#nvidia-gpus) for any of them. Prompts
take bf16 activations by default; what that costs against the FP8 prompt path (`--prefill-fp8`) depends on the
format ([prompt precision](cuda.md#prompt-precision)):

| Checkpoint | Weights | bf16 prompts against `--prefill-fp8` |
| --- | --- | --- |
| `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4` (`925d7be6`), a mirror of local-inference-lab's export | NVFP4 routed experts, MXFP8 elsewhere and in the n-gram table | the next row's kernels; not timed on its own |
| `local-inference-lab/Qwen3.8-Flash-Next-NVFP4` (`7c4f1bc1`) | NVFP4 routed experts, MXFP8 elsewhere | 0.94-1.03x from 2k to 64k |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` (`7b719225`) | NVFP4 routed experts, bf16 elsewhere | unchanged: no FP8 prompt kernel |
| `turboderp/Qwen3.8-Flash-Next-exl3` (`3.05bpw_h5_ng5`) | EXL3 | unchanged: EXL3 prompts never took FP8 activations |
| `TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP` | MLX affine 4-bit | unchanged: its prompts were already bf16 |

TensorFold finds Mia-AiLab's export by its `model_type` (`qwen3_8_flash_next`) and serves it like
local-inference-lab's.

### Static YaRN text context extension

This fork implements static YaRN for Flash Next on CUDA. For a checkpoint with a 262,144-token native
window, factor 2 permits a 524,288-token total prompt plus reply window:

```bash
tensorfold serve /path/to/checkpoint --backend cuda --yarn-factor 2 --context 524288
```

The CLI flag overrides the checkpoint's factor without editing its files. A checkpoint can instead
set `text_config.rope_parameters.rope_type` to `yarn`, `factor` to `2.0`, and
`original_max_position_embeddings` to `262144`, retaining its existing `rope_theta`,
`partial_rotary_factor`, `mrope_interleaved`, and `mrope_section`. The original native window is reported
separately from the effective RoPE limit. An omitted `--context`, or `--context 0`, admits the largest
window memory allows up to that limit; an explicit window that cannot fit fails before loading weights.
The same memory reserve, KV precision, MTP cache, vision workspace and concurrent-stream accounting apply.

YaRN frequencies and rotary amplitudes apply to text attention queries and keys, sparse indexer queries
and pooled keys, and MTP. Image prompts retain interleaved text M-RoPE with the scaled frequencies; the
vision tower retains axial RoPE. The native policy keeps its original frequency arithmetic and compiles
without amplitude multiplications. Unsupported text RoPE modes are refused.
YaRN constructs inverse frequencies and rotary amplitudes in float32, with normalized/rotated tensors
stored as bf16. Parameters must fit that representation; an invalid correction range, nonfinite amplitude,
or nonpositive/nonfinite inverse frequency fails before checkpoint tensor loading. Position indices and
the effective context limit fit signed 32-bit integers. These checks do not relax KV precision or other
model arithmetic.

[Qwen's model guidance](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices) recommends factor 2
for 524,288 tokens and warns that static YaRN can affect shorter-context quality. The frequency and
amplitude implementation follows
[Transformers' YaRN initializer](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py).
The implementation alone does not establish long-context model quality or four-stream capacity on a
particular host. Validate retrieval/quality, short prompts, MTP against serial decoding, image prompts,
memory and throughput before enabling the extension in a deployed service. Caches belong to one loaded
RoPE policy and must not be reused across policy changes.

### Abliteration adapters (fused projection)

An abliteration edit removes a direction u from everything written into the residual stream. A llama.cpp LoRA
adapter can carry it as rank-1 pairs (`lora_b` = u, `lora_a` = -(u^T W) at every writer W; `token_embd` one scalar
per token), for example AtomicChat's Uncensored adapter for Qwen4-35B-A3B served at scale 1.8. TensorFold applies
such an adapter without a runtime LoRA and without requantizing weights:

```bash
tensorfold serve /path/to/model.gguf --backend cuda \
  --abliteration-lora /path/to/Uncensored-LoRA.gguf --abliteration-scale 1.8
```

Since P = I - s u u^T is linear and the same for every writer, each writer's output is projected once in place,
before the hyper-connection write-back: every main decoder layer's attention or DeltaNet output, its MoE output
(every routed slot and the shared expert; under tensor parallelism each rank's FP32 partial before the reduction),
each n-gram layer's value projection, and the token embedding rows (the trunk's and the MTP head's lookups;
DSpark's and DFlash2's borrowed lookups of the target table stay unedited: those draft models were trained on the
unedited table, and their proposals only affect acceptance, since the edited trunk verifies every token). The MTP layer's own writers are not sites. The projection is
one small CUDA kernel per site (FP32 dot product, one rounding to the stored dtype, rows independent, graph
capturable); without the flag nothing is launched. s is S x `adapter.lora_alpha` / rank (S alone when the alpha is
0 or absent), as llama.cpp scales adapters.

Startup refuses any adapter the fused form would not reproduce: it must be a GGUF LoRA adapter for the target's
architecture; every site rank 1, `lora_a` F32/F16/BF16 and `lora_b` F32; the sites exactly the target's residual writers
(`token_embd`, and per main layer `ssm_out` or `attn_output`, `ffn_down_exps`, `ffn_down_shexp`, plus `ple_value`
on n-gram layers); every `lora_b` the same unit vector within 1e-6; and, where the target stores the site
unquantized, `lora_a` within 2% relative error of -(u^T W) (in operator norm the fused edit then departs from the
adapter's by at most 2% of the adapter's own edit there). Quantized target sites cannot be compared with `lora_a`,
which was computed from the unquantized original; there the projection applies to the quantized weight's output, a
difference of s u u^T (W - W_q) x from the adapter (the quantization error along u only). The loaded layers are
checked against the adapter's sites again before the edit is bound. A persisted KV image (`--kv-persist-dir`)
records the edit's direction and scale and is discarded when they differ.

Checked so far (2026-12-10): the AtomicChat Uncensored adapter is admitted for the AD-Q5-Quality GGUF of
Qwen4-35B-A3B (122 sites; `lora_a` matches at its 81 BF16 sites with relative error at most 9.75e-3, at
`blk.1.ple_value`, and 0 elsewhere; 41 quantized sites unchecked; 1.5 s on the CPU). On one V100 a tiny synthetic
model's forward with the edit matches the same model with explicitly edited weights (prompt and decode, logits
within 6.2e-5 against an edit effect of 0.03) and its captured decode replays bit-identically to eager. A full-model
smoke on eight V100s (TP8, reference profile, `--no-drafts`) answers the three refusal-probe prompts as
llama.cpp's LoRA at scale 1.8 does. Teacher-forced on the same 2787 positions, the fused edit against llama.cpp's
LoRA 1.8 gives KL 0.0179 / top-1 96.4% (llama.cpp LoRA `-fa` on/off noise 0.0158 / 96.1%; the edit itself moves
the distribution by KL 0.21). Its decode cost at TP8 is **pending** (no controlled A/B); the kernel alone
costs about 2.6 us per site in a captured graph on a V100 (82 sites: 0.22 ms per decode step at 1-8 rows).

### NVFP4 checkpoints

RAM-backed routed experts also accept ModelOpt NVFP4 exports:

```bash
tensorfold serve /models/Flash-Next-NVFP4 --backend cuda \
  --vram-experts auto --ple-on-ssd --parallel 4 --context 32768
```

The example requires enough host RAM for the export's packed routed experts and
enough VRAM for its resident backbone, shared experts, MTP head, sequence state
and workspace. It is not a fit or throughput claim for a 16 GB card. Each cache
entry retains the original E2M1 codes, e4m3 block-scale bytes and per-expert FP32
global scales. The shared expert keeps its resident BF16 or MXFP8 representation;
MTP's BF16/FP8 experts retain their existing draft-only NVFP4 conversion, one
expert at a time. Weight-only declarations and explicit full precision use
W4A16. Under checkpoint precision, declared static group-16 A4 projections use
native SM12 math with their original direct input/weight calibrations. Mixed
native/nonnative expert ranks negotiate W4A16 for the whole group. Resident A4
banks consume live GPU routing plans; host-backed banks decline graph capture.
The [numerical contract](cuda.md#nvfp4-precision) and each mode's validation
scope remain separate; activation quantization alone is not a throughput claim.

With `--ple-on-ssd`, affine, BF16, FP8 and NVFP4 n-gram shards use their own
validated row layouts and bounded positional reads. The decoded BF16 bits and
table-scale behavior match the mapped readers; Linux disables read-ahead but
does not promise that the OS will retain no file pages. The reader drains
accepted lookups before closing its descriptors. The pinned
`dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4` GB10 checkpoint passed actual
installed resident-expert, SSD, native-MTP, vision and four-request protocols at
bd1 and AUTO source297. [Exact sources, images and limits](../gb10-nvfp4-validation.md)
record the user-selected four-stream comparison. SM89 execution, full-context
capacity and broader model quality remain unqualified by these GB10 checks.

The CUDA engine reads published ModelOpt NVFP4 exports as they ship, MTP head included, on one GPU:

```bash
tensorfold serve local-inference-lab/Qwen3.8-Flash-Next-NVFP4 --host 0.0.0.0 --port 8080
```

| Checkpoint (revision) | Routed experts | DeltaNet, attention, shared expert | n-gram table |
| --- | --- | --- | --- |
| `local-inference-lab/Qwen3.8-Flash-Next-NVFP4` (`7c4f1bc1`) | NVFP4 | MXFP8 | NVFP4 rows |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` (`7b719225`) | NVFP4 | bf16 | FP8 rows |
| `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4` (`925d7be6`), a mirror of local-inference-lab's export | NVFP4 | MXFP8 | MXFP8 rows |

The loader reads each linear by its tensors. An NVFP4 weight is an E2M1 code times its e4m3 scale (a block of 16
inputs) times the tensor's fp32 `weight_scale_2`; an MXFP8 weight is an e4m3 byte times a power of two (a block of
32). Both products fit bf16 exactly, so decode multiplies them in bf16 MMAs, adds each block's products times its
scale in block order and applies the tensor's scale once; the K split depends on the shape alone, so drafted
windows keep serial decoding's bits. Prompts run the MXFP8 linears on bf16 rows and the stored bytes, each byte
times its power of two exact in bf16 and one fp32 sum over the inputs (`--prefill-fp8`: the FP8 prompt matmul).
Tests check the kernels against an fp64 reference built by an independent numpy dequantizer
(`tensorfold/cuda/nvfp4/format.py`). Both exports store their RMSNorm weights centred (gamma - 1), and the loader
tells centred from uncentred norms by their stored values. An n-gram table's shards must share one layout, or the
load stops.

Block-scaled FP8 linears (ModelOpt `FP8_PB_WO`, the DeepSeek-style layout: e4m3 bytes and an fp32 `weight_scale_inv`
per 128x128 block) are read too. Decode keeps the e4m3 bytes in the FP8 GEMM's fragment order and each (64 inputs,
column)'s block scale as fp32; the lane matmul multiplies a 64-input stage in bf16 MMAs (e4m3 fits bf16 exactly) and
adds the stage's products times its scale in stage order, so the stored weight is exact and rows stay independent of
the row count, as for the other formats. Prompts take the same lane matmul (bf16 activations, the stored bytes, fp32
sums); `--prefill-fp8` runs the FP8 prompt matmul over the same bytes with the block scales as bf16 group scales. A
projection stack that mixes block FP8 with bf16 (`in_proj_b` and `in_proj_a` beside `in_proj_qkv` and `in_proj_z`;
the indexer's projection beside q/k/v) runs each part on its own kernel into its columns. A block-FP8 `lm_head`
stays on the lane matmul with its stored bytes, for decode rows and a prompt's head rows; the draft head's rows are
dequantized and requantized to 4 bits, as for every NVFP4 checkpoint (drafts only). Checked on a local ModelOpt
export with NVFP4 experts, block-FP8 DeltaNet and attention projections, an FP8 n-gram table and NVFP4 MTP experts:
drafted replies equal `"draft": false` ones (six pairs, 2k-16k-token prompts, greedy and sampled), resumed prompts
equal fresh ones, and each reply of 2 and 4 concurrent requests equals the same request alone. On one Spark, one
request, it decodes 6-27% faster than the same weights dequantized to bf16 on the bf16 path (code 59.2 against 49.1
tok/s greedy, chat 36.6 against 34.6 greedy and 41.6 against 32.8 sampled).

The routed experts run on a grouped NVFP4 kernel that reads the step's routing plan on the GPU, so a decode graph
captured for one step's experts replays another step's. A test decodes a checkpoint whose expert picks change every
step with graphs on and off and compares the tokens; on local-inference-lab's and RadixArk's exports, replies with
the decode graphs equal replies without them.

local-inference-lab's and RadixArk's exports were served with `tensorfold serve` and checked: drafted replies equal
`"draft": false` ones (nine pairs, 2k-16k-token prompts, greedy and sampled), resumed prompts equal fresh ones, and
each reply of concurrent requests (`--parallel 4`) equals the same request alone. Mia-AiLab's mirror loads and serves
through the same code; its replies have not been checked on their own.

Not supported here:
- `--tp 2` on an NVFP4 checkpoint stops at startup. Same-host `--expert-ranks` distributes only routed experts;
  it has a separate [setup and qualification scope](../desktop-report-remediation.md).
- `ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4` (186 GB; bf16 linears and n-gram table) has the RadixArk layout apart
  from its bf16 table, which the loader reads, but the whole checkpoint has not been loaded or served here, so it
  is not listed as tested.

### EXL3 checkpoints (experimental)

The CUDA engine also serves EXL3 packs of Flash Next (`quant_method: exl3`) on one GPU through the shared EXL3
module ([EXL3 weights](exl3.md)): any codebook, and a width per tensor, so mixed-K packs whose experts range from
2 to 8 bits within a layer load as they are. turboderp publishes a 3.05 bpw pack on the branch `3.05bpw_h5_ng5`.
Download that branch, then serve the folder:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('turboderp/Qwen3.8-Flash-Next-exl3', revision='3.05bpw_h5_ng5', local_dir='flashnext-exl3-3.05bpw')"
python -m tensorfold.cuda.exl3.inspect flashnext-exl3-3.05bpw   # bits per tensor, from the headers
tensorfold serve flashnext-exl3-3.05bpw --host 0.0.0.0 --port 8080
```

A pack maps its n-gram table from its own file and runs on one GPU. An EXL3 pack
refuses `--tp 2`, expert-rank partitioning and `--ple-on-ssd`.

- Dense projections (attention, DeltaNet, the MTP head's fc layers, the head) run on the row-invariant EXL3
  linear (`cuda/exl3/linear.py`). Routed experts and the shared expert (as expert 512 of the same table) run on
  the grouped EXL3 expert kernel (`cuda/exl3/experts.py`), each expert matrix at its own width. The fp32 router,
  its top-k with id tie-break, and the write-back in slot order are the MLX path's.
- The tensors a pack leaves unquantized (hyper-connection down / inject / up, DeltaNet `in_proj_a/b`, the n-gram
  key and value) run on an fp16 Triton matmul whose tiles and K split depend only on the shape. No cuBLAS.
- The packs store every centred RMSNorm weight as gamma - 1: the hyper-connection norms, q/k norms, the
  indexer's, the n-gram branch's three and the MTP head's two input norms. The loader detects this and adds 1
  in fp32. Checked tensor by tensor against the MLX checkpoint: after the offset the largest difference is
  0.031 (hyper-connection norms) and 0.004 (n-gram norms). DeltaNet's gated norm, `A_log`, `dt_bias`, the conv weights and the router equal the MLX values.
- The 128 `ple.ngram_embedding.shard_*` tensors are named `.trellis` but are not EXL3 tiles. They use
  ExLlamaV3's n-gram row codec: a row is one fp16 scale followed by 160 values of K bits in a tail-biting mul1
  trellis, and each head has an fp16 bias. The engine decodes a window's rows as ExLlamaV3's `ngram_dequant`
  does, bit for bit (tested at 2 to 8 bits). The rows stay in the checkpoint, memory-mapped.
- turboderp's pack keeps the MTP head's final mixer in `mtp_hyper_connection_mixer_patch.safetensors`,
  outside the index, and the reader loads it from there. A pack that carries the MTP layer drafts with it.
  For the draft head, the head's rows for the draft vocabulary are decoded through the EXL3 linear and
  requantized to 4-bit groups of 32. This affects only which drafts are proposed; verification uses the full
  EXL3 head.
- Prompt chunks decode each dense projection's weights once a chunk and multiply with a fixed-tile GEMM, so a
  prompt's rows do not depend on its chunking; routed experts run the grouped kernel in 1,024-row windows.

Measured on one DGX Spark (GB10) through `tensorfold serve`: the 3.05 bpw pack against the MLX 4-bit checkpoint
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

#### Against ExLlamaV3 on the same pack

These comparisons were made when the path was written, on the 0.3.4.1 engine, with two packs: turboderp's
3.05 bpw and SAGE, a mixed-K 4.15 bpw pack the contributor built (2 to 8 bits a matrix; not published).

The first comparison is teacher-forced over 2,048 positions: the first 2,049 tokens of ExLlamaV3's
`eval/eval_texts`, all fed in one pass. TensorFold decodes in 64-row windows. ExLlamaV3 is the fork at 249f22a
with its mixed-K expert path. The token ids are the same for all three checkpoints, which share one
tokenizer.

| | top-1 agreement | TensorFold NLL | ExLlamaV3 NLL | TensorFold top-1 acc | ExLlamaV3 top-1 acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| SAGE 4.15 bpw (mixed-K, 2-8 bits) | 0.954 | 1.0640 | 1.0642 | 0.718 | 0.720 |
| turboderp 3.05 bpw | 0.959 | 0.8510 | 0.8506 | 0.774 | 0.779 |
| TensorFold, MLX 4-bit (same tokens) | | 1.0574 | | 0.726 | |

The two engines' mean NLLs agree within 0.0005. The positions where they pick different tokens are close
calls. Where ExLlamaV3's top two logits are at least 0.5 apart, the engines agree on 98.8% (SAGE) and 99.1%
(3.05) of positions; at a gap of at least 1.0 they agree on 99.7%. ExLlamaV3 is no closer to itself when the
batch shape changes: rerunning the first 1,025 tokens alone, instead of as part of all 2,049, it agrees with its
own full pass on 96.4% (SAGE) and 97.2% (3.05) of positions. At the same positions TensorFold agrees with
ExLlamaV3's full pass on 95.5% and 97.0%. The per-position NLL difference has a median of 0.018 and 0.011.

On TensorFold's side, `tests/cuda/test_qwen4_exp_exl3.py` checks the following against the pack that
`TENSORFOLD_EXL3_FLASHNEXT` names, cut to 4 layers plus the head and the MTP head:

- a window of 1 to 128 rows gives one-row steps' logits bit for bit;
- MTP-drafted decoding gives serial decoding's tokens, eager and in CUDA graphs, greedy and sampled;
- a real layer's experts match an fp64 reference and are row-invariant.

Through `tensorfold serve` on the full packs, each reply was requested with `"draft": false` and again with
drafts. The prompts were the benchmark's two, the raw prompt as chat, and two 256-token chats, each greedy and
with seeds 1234 to 1238. On both packs, 30 of 30 replies had identical token-id SHA-256s. A drafted round
emitted 2.93 tokens on average on SAGE and 3.16 on 3.05.

```bash
TENSORFOLD_EXL3_FLASHNEXT=flashnext-exl3-3.05bpw pytest -q tests/cuda/test_qwen4_exp_exl3.py
```

#### Serial speed against ExLlamaV3

These are decode tokens per second after the first token, on one Spark. Each cell is one stream, 64-token replies,
and the median of seeds 1234 to 1238 after one warm-up. Every engine went through the same client:
`python tools/bench_openai.py http://127.0.0.1:PORT MODEL --tokens 64 --reps 5`. All TensorFold rows ran in
one exclusive GPU session, with every pack's page cache dropped before each server started. ExLlamaV3 ran behind a
minimal OpenAI shim around its `Generator`, serially: batch size 1, an 8,192-token cache, n-gram tables in host
RAM, no drafts. The ExLlamaV3 SAGE row comes from a second session. In that session it first failed to load
("Insufficient VRAM in split") while the previous server's pack was still in the page cache. The second session
also re-measured TensorFold on SAGE serially at 34.6 / 34.4 / 34.8 / 34.6, within 3.5% of the table.

| | Code, sampled | Chat, sampled | Code, greedy | Chat, greedy |
| --- | ---: | ---: | ---: | ---: |
| ExLlamaV3, SAGE 4.15 bpw, serial | 22.3 | 22.2 | 22.3 | 22.2 |
| TensorFold, SAGE 4.15 bpw, serial | 34.3 | 34.0 | 34.5 | 33.5 |
| ExLlamaV3, turboderp 3.05 bpw, serial | 37.0 | 36.9 | 37.1 | 36.9 |
| TensorFold, turboderp 3.05 bpw, serial | 34.9 | 34.9 | 35.1 | 35.0 |
| TensorFold, MLX 4-bit, serial | 36.8 | 36.7 | 37.0 | 36.8 |

Serially on the mixed-K pack, TensorFold is 1.51-1.55x ExLlamaV3. On the uniform 3.05 bpw pack
TensorFold's serial path is 5-6% behind ExLlamaV3's, and on both EXL3 packs it is 5-9% behind its own MLX path.
With drafts on the current engine (the table above), the 3.05 bpw pack decodes 1.6-2.2x ExLlamaV3's serial speed.

### MLX 4-bit, one or two ranks

For two ranks, pull the checkpoint on both and start rank 1 first:

```bash
tensorfold serve TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP --tp 2 --rank 1 --master 192.0.2.1
tensorfold serve TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP --tp 2 --rank 0 --master 192.0.2.1 --name bench --host 0.0.0.0
```

### Serving

The fork's recorded CUDA measurements are in [optimization validation](../optimization-validation.md).
Upstream performance figures elsewhere in this recipe retain their original
source, device and workload scope; they do not qualify the integrated fork.


The default CUDA cap is four MTP drafts, with chains stopping below the configured confidence threshold.
`--mtp-drafts N` changes the cap; `--no-drafts` or `"draft": false` selects serial decoding.
Single-request serving uses CUDA graphs for verify windows and draft steps. Two-rank reductions add
gathered partials in rank order.

On one GPU, `--parallel N` shares forwards across up to N requests: pure
decode rounds replay CUDA graphs captured at startup within
the remaining admitted memory by default. It preserves the chosen context,
one full window's growth, resize overlap, bounded snapshots, vision/serving
workspace and the configured memory floor; additional streams' context growth
still shares memory through the gate. `TENSORFOLD_MULTI_GRAPH_MIB=N` sets an
explicit MiB ceiling (`0` disables capture). Live checks can stop capture with
a recorded reason; they do not reserve memory against other processes.
Other rounds run eagerly with the same bits. Automatic sizing passed the
[source297 installed GB10 model protocols](../gb10-nvfp4-validation.md#source297-auto-graph-protocols);
the [four-stream comparison and user choice](../gb10-nvfp4-validation.md#controlled-eight-start-comparison-and-user-selection)
retain observed single-request tradeoffs. `--parallel auto` selects one
request. Tensor-parallel two-rank Flash Next retains serial text
serving through the established communicator and rendezvous store. Concurrent
requests and supported media stay on rank zero in the separate
[same-host expert-rank implementation](../desktop-report-remediation.md);
actual two-GPU qualification remains pending. Persistent lone-stream graph
selection remains an isolated candidate with its own gates.
For prefix reuse, the single-request engine and concurrent decoder keep prompt
states; a follow-up prefills the reply again. A kept state stops one token before its prompt's end, so the
same prompt sent again resumes, and so does a next chat turn that renders the generation prompt's `<think>`
and newline as `<think>` and two newlines. The concurrent decoder also keeps the prompt's end with that state (the
state after the last row and that row's logits), so the same prompt sent again joins from it with no prompt pass and
replies exactly as the first request did (not with DFlash2/DSpark or a retention policy, and not after another prompt
resumed that state in place); the single-request engine recomputes the last row. Both also keep states at the second message's start (a shared system
block) and the last assistant turn's start; the concurrent decoder adds the last other message's start (a user turn
or tool result that a client may rewrite next time), and its prompt passes hold up to three such points without an
extra pass (a fourth ends the pass); in the single-request engine each point ends a prefill chunk. Past its eight kept
states, the concurrent decoder first drops the points a conversation's ladder does not need (it keeps the chain's
end, its first point and one point a doubling of distance from the end, from 4,096 tokens), then the least valuable:
a state is worth the tokens it saves x (1 + its decayed reuse count) x 0.5^(age / 120 s) (the shared prefix index,
docs/deepseek-v41-prefix-cache.md), so a reused conversation outlives short side requests while an unused one still
ages out. A prompt whose client leaves while it prefills keeps
the state its passes committed. Stream caches grow within the startup window as memory allows;
inspect the reported capacity.

On eight V100s (unique TP8 GPU histories with MTP drafting, the production path) the host-RAM prefix tier
(`--prefix-host-bytes`) can also outlive a restart: `--kv-persist-dir DIR` (off by default) writes it at a graceful
shutdown, after the drain, every kept state spilled into it first, and restores it after the next startup's warmup,
before the first request. Each rank writes its own share (its history pages and indexer pools, MTP rows, recurrent,
convolution and PLE state, compact-indexer and MTP tails, prompt ends) and rank 0 the tier's table, which every rank
reads back; entries keep their order, values and blocks, so a conversation restored from the image resumes with the
same bytes as it would have before the restart. The image restores only under the same checkpoint and MTP companion
files, stored format, KV codec, `--prefill-rows`, history placement (page size, attention degree), layer geometry and
arithmetic selections (execution dtype, `TENSORFOLD_SM70_PROFILE`, `--precision`, prompt FP8, the execution
preparation's numerical selection, an NVFP4 source's family manifest), and only when each entry's KV identity (logical context, position profile,
expert reduction, owned expert plan; not the per-startup coordinate activation, which no stored byte depends on)
matches the slots; otherwise every rank discards it and the server starts cold. `--kv-persist-max-bytes` bounds the image per rank (the
most valuable entries first). DIR is created 0700 and must belong to the server's user; one server and one deployment
per directory (`DIR/.lock`; a mismatched image is deleted). The retention policy's RAM tier, vision and serving
profiles have no host prefix tier and refuse the flag. Allow the write in the stop timeout: `tools/launch_cuda_tp.py`
logs its allowance (192 s with the default drain and 8 GiB/rank tier, so `docker stop -t 203`). CPU-tested only: the
V100 restart and its persist and restore times are not measured yet.

With `--parallel N`, a prompt prefills inside the rounds: each round runs the live replies' windows and the next
prompt pass (up to 2,048 rows, several prompts packed) in one forward, and each layer's experts once for both. Every
reply still equals its solo run. The cost is decode speed while prompts fill: a pass of more than ~500 rows reads
most of the experts, so live replies decode at about a tenth of their usual rate during a burst's prefill (2.6-3.2
of 32-41 tok/s on one Spark) instead of stopping. `--decode-share S` sizes the passes so a round's decoding takes
that share of the pass's time: 0.25 about doubles decode during a prefill and roughly halves prompt speed. The
default, 0, keeps whole passes. On tensor-parallel targets, where a round's window rides the prompt pass's rows,
the share is forced to 0; while replies decode, passes run in automatic layer groups with a decode round after each
(about 160 ms per group and round since 2026-12-05; 175 ms from 2026-11-20).

Prompt piece sizing retains the fork's admitted workspace plan. The default
chunk geometry is 2,048 rows (1,024 on V100/SM70); the runtime can select a smaller fitting plan.
`serve --prefill-rows N` or `TENSORFOLD_PREFILL_ROWS=N` (256 through 16,384; the flag overrides the
environment) explicitly sizes prompt buffers and enters the capacity estimate. Shared-round pacing retains its 128-row floor
and bounds each pass by the prepared prompt workspace. The current GB10 profile
explicitly selects 2,048 rows. Choose a value from matched complete-request
measurements on the actual host; an upstream auto-calibration policy is not
selected by this integration.

N-gram tables are file-backed host data. On unified-memory GPUs they compete with weights and cache
allocations for RAM, so a checkpoint's GPU allocation alone does not describe its memory requirement. An explicit
`--context` that leaves them no room is reported at startup; their lookups then page from disk, a cost of about 1.3x
on prompts.

`--ple-on-ssd` selects bounded demand reads for supported affine, BF16, FP8
and NVFP4 n-gram layouts. EXL3 uses its native mapped table. The earlier
[Apple Silicon memory and throughput measurements](https://github.com/kklouzal/TensorFold/blob/ffc4fa7f6c3def9d8e046078994a702a37f8a5bd/docs/recipes/qwen3.8-flash-next.md#serving)
describe the former MLX implementation.

### KV cache

Maintain this recipe and the main README in the same change whenever supported KV formats, public settings,
deployment requirements, or published quality and performance results change.

The modern CUDA provider defaults to `--kv-dtype bf16` and supports the BF16/INT8/INT4/RotorQuant formats
described in this section. The GGUF SM70 provider defaults to raw `--kv-dtype fp16` and admits FP16, INT8 and the
registered RotorQuant formats of `families/qwen4_exp/cuda/sm70_kv.py` (the legacy `rotorquant-signed128-4` and
`rotorquant-signed64-norm4`, the compact and owned Q4 formats including the production `rotorquant-iso64-norm4-h64`,
and `rotorquant8`/`rotorquant8-norm`) on each side; its indexer and pooled cache are FP16. Raw FP16 uses 512 bytes per 256-value key or value head,
with a storage identity distinct from BF16. See the [V100 profile](../../deploy/v100/README.md) for its qualification.

`--kv-dtype int8` and `--kv-dtype int4` store each attention layer's keys and
values as codes with one fp16 scale per 32 values, the arithmetic of ExLlamaV3's `-cq 8` and `-cq 4` (the
non-companded grid): each group of 32 is rotated by a 32-point Hadamard, its absmax is the scale, and the codes sit
on the midpoint grid. 8-bit stores `q - 128` as int8; 4-bit stores two unsigned codes a byte, low nibble first. The
query is rotated the same way and the merged attention output is rotated back, so the stored keys and values stay
rotated. Indexer keys and pooled block keys stay bf16.

A token costs 30,784 bytes in bf16, 18,304 in int8 and 11,648 in int4, counting the scales and the MTP head's own
cache: 1.68x and 2.64x smaller (the keys and values alone shrink 1.88x and 3.56x). The startup admission counts
those bytes, so an omitted `--context` admits a longer window at int8 and int4, and an explicit `--context` is
checked against the quantized cache. The dtype holds on every path: prompt chunks and decode windows, the MTP head,
`"draft": false` requests, `--parallel N` streams and their kept prompt states, and both ranks of `--tp 2`, which
refuse to start with different `--kv-dtype` values.

Flash Next CUDA also accepts independent `--kv-key-dtype` and `--kv-value-dtype` choices. Each explicit side
overrides that side of `--kv-dtype`; an omitted side inherits the shorthand. For example:

```bash
tensorfold serve MODEL --backend cuda --kv-dtype int8 --kv-key-dtype rotorquant6
```

This stores six-bit RotorQuant keys and native INT8 values. The key format selects the query transform; the
value format selects the inverse applied to the merged attention output. Each side has independent payloads
and scale metadata. The indexer stays BF16. Cache copies, prompt states, MTP and peer negotiation preserve the
ordered pair and its working arithmetic; changing either side requires a new engine.

The available RotorQuant formats are `rotorquant-planar3`, `rotorquant-iso3`, `rotorquant-planar4`,
`rotorquant-iso4`, `rotorquant-iso64-norm4`,
`rotorquant-signed128-4`, `rotorquant-signed64-norm4`, `rotorquant6`, `rotorquant6-norm`,
`rotorquant6-outlier-norm`, `rotorquant7`, `rotorquant8` and `rotorquant8-norm`. All can be combined with each
other or BF16/INT8/INT4. They use packed Lloyd-Max codes with FP32 metadata per 128 values. Names that include
`norm` correct the reconstructed group's norm; `rotorquant8-norm` has a distinct codec identity from
`rotorquant8`. Equal bit widths do not make their cache bytes interchangeable.

For one 256-value key or value head, including scale metadata:

| Format | Bytes per position/head |
| --- | ---: |
| BF16 | 512 |
| INT8 | 272 |
| INT4 | 144 |
| RotorQuant 3 | 104 |
| RotorQuant 4 | 136 |
| RotorQuant 6 | 200 |
| RotorQuant 7 | 232 |
| RotorQuant 8 | 264 |

Add the selected key and value bytes, multiply by the number of KV heads, and include the BF16 indexer and
pooled cache. Each BF16 side also owns a two-byte dummy scale once per cache. Admission includes both sides,
MTP, status and workspace. Compression ratios for the entire state are smaller than payload-only ratios.

Quantization is an explicit quality/compression choice. Every supported combination remains selectable;
measured perplexity or answer differences are reported rather than used as a fixed quality cutoff. Quality
depends on the model, context and workload. Numeric validation failures stop the affected sequence before
publication and require reset; they do not silently substitute another format. Native FP16 scale underflow
retains its existing precision semantics. Gaussian metadata rejects nonfinite values and nonzero RMS erasure.

A quantized cache changes the output, so its replies differ from bf16's. Drafted output still equals
`"draft": false` output at the same dtype, and a resumed prompt equals a fresh one. See the [KV format matrix](../fork-reference.md#kv-cache-formats) for other family support.

`--mtp-confidence P`, from 0 to 1, sets the probability under which a chain stops before a later draft; the CUDA
default is 0.70, for one stream and for concurrent rounds. This threshold is specific to Flash Next.

## Draft vocabulary provenance

The drafter reads the public list in `src/tensorfold/families/qwen4_exp/cuda/draft_vocab.txt`.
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

Use the [public benchmark command](README.md#measurements) with the server above; omit tensor-parallel
flags for one rank. The client supplies fixed public prompts, 64-token replies and seeds 1234 through
1238. Historical rates measured with the earlier draft list do not qualify the current list.

Use a separately pinned public long-context fixture when measuring prefill and reuse. Check fresh versus
resumed prompts across sparse-attention transitions and template changes, as well as drafted versus
serial output. Decode, cold/resumed latency, concurrent throughput and peak memory are
TBD [release-0.3.5].

## Image input on CUDA

Use `--vision` on one CUDA GPU with `--parallel` of at least two. Image requests always prefill fresh; text prefix
caching remains available. See the [image recipe](flash-next-vision.md) for tower weights, memory admission, EXL3
sidecar conversion and verification.


### Select MTP, DSpark or the DFlash2 candidate on Flash Next CUDA

`--draft-method auto` (the default) selects from the checkpoint passed through
`--drafter`. Use `--draft-method mtp --drafter /path/to/mtp` or
`--draft-method dspark --drafter /path/to/dspark` to require a method explicitly.
A mismatched checkpoint is rejected before target payload loading. Included
MTP heads on other Flash Next CUDA formats remain supported; DSpark currently
requires the GGUF SM70 text provider and its full target vocabulary.
`--mtp-drafts` controls proposal depth for either method, `--mtp-confidence`
controls its stopping threshold, and `--no-drafts` selects serial execution.
DSpark uses the existing position-keyed target verifier and shared scheduler.
Its proposal graphs use the explicit admitted optimized profile; current host
evidence and numerical qualification limits are recorded in the [V100 note](../v100-flashnext-validation.md).

A GGUF target that embeds its own MTP block (`nextn_predict_layers` 1, as the
Qwen4-35B-A3B GGUF's `blk.40.nextn.*`) needs no `--drafter`: `auto` and
`--draft-method mtp` select the target file itself as the MTP source. The
shared-GGUF MTP import then plans that block from the target's own file with the
target's embedding and output head, and accepts its K-quant blocks
(Q4_K matrices are decoded once to FP16; Q4_K expert banks stay packed for the
reference expert path). `--drafter` with a separate shared-GGUF companion still
takes precedence when given.

### Qwen4-35B-A3B GGUF (V100 private owned path)

The same GGUF SM70 path admits Qwen4-35B-A3B GGUFs (`general.architecture`
`qwen4exp`, 40 trunk blocks plus one nextn block). Admission derives the trunk
as `block_count - nextn_predict_layers` and checks `attention.recurrent_layers`
and `attention.compress_ratios` against the full-attention interval. It reads the
converter-merged `attn_qkv_gate`, `ssm_beta_alpha` and `hc_*_down_inject`
tensors as their two row parts, restoring the family's key-major value-head
order from llama.cpp's tiled order as for Flash Next. The n-gram hash base and
table padding divisor, which GGUF does not store, are derived from the shipped
prime head sizes and the table rows (10,000,000 and 512 for this model; Flash
Next keeps 20,000,000 and 128), and the shipped multipliers, offsets and sizes are
checked against them. The `qwen4` pre-tokenizer is the `qwen35` split with
whole-piece vocabulary matches before merges and no Unicode normalization; the
pinned Qwen4 token inventory binds generation EOS `[248046, 248044]`. Like
Qwen4's reference tokenizer, the GGUF marks `<think>`, `</think>`, `<tool_call>`,
`</tool_call>`, `<tool_response>` and `</tool_response>` CONTROL (Flash Next's
marks them USER_DEFINED); the binding keeps these six in presented reply text,
where the reasoning and tool-call parsers read them, while the other CONTROL
tokens stay hidden. Request text (user content, tool results, tool arguments,
replayed reasoning) that spells any control token encodes as ordinary text
tokenized together with its neighbours, as the reference encodes each data
segment with special tokens disallowed (`lists. <think>` gives ` <`, `think`,
`>`); template scaffolding keeps the control IDs. Flash Next keeps encoding such
spellings on their own. The GGUF's own chat template is used. Dense BF16/F32 projections that leave the FP16 range
after conversion stop the load with the tensor name (this model's largest BF16
magnitude is 7.9). CPU planning of the actual file at TP8 (with and without
ETP4) and a one-GPU load of a Qwen4-shaped fixture pass. On eight V100s
(2026-12-10, image `tensorfold-v100:deepseek-w4-exp-prod-c202173f` with the
branch source mounted) the AD-Q5-Quality GGUF served TP8 with the reference
profile, `--no-drafts` and 32K context: ready in 165 s, coherent greedy output on
a 10-prompt smoke. Teacher-forced against llama.cpp (greedy continuations of 10 prompts, 2787
positions) this reference profile gives KL 0.0170 / top-1 96.3% against llama.cpp's own `-fa` on/off
noise of 0.0165 / 96.7% (owned-path rows in the table below).

The owned ETP4 expert path is generic in the local expert width: the
ungrouped native gate/up/down projections serve Qwen4's 256 experts at ETP4
width 128 (shared expert TP8 width 64, top-8, Q6_K/Q5_K banks), and the Triton
3.2 FP32 MoE launcher is prepared at the loaded (hidden, top-k, top-k + 1)
geometry. The grouped, grouped gate/up, supplied-activation and 1Cat kernels
stay SC117 width-160 only. Through the private owned-routed parent
`tools/v100_owned_qualification.py --execution-rows 16` (TP8, ETP4, MTP depth up
to 3 from the embedded head, `--parallel 4`, 32K, FP16 KV) the whole-round verify
and MTP graphs capture (8 + 8 keys, about 1.0 GB, 7.4 s). On eight V100s at the
200 W cap (2026-12-11, same image, branch source, 10 prompts, 256 greedy tokens,
thinking off, one stream) decode rose from 5.8 tok/s (reference experts, eager)
to 13.9 tok/s, with MTP acceptance 0.71 per draft. Drafted greedy text equals
the `proposal_limit 0` serial text on 10 of 10 prompts (9.96 tok/s serial).
The native owner attention family (RN statistics/probabilities/partial values,
tensor-core prompt attention) is compiled per query-head count per rank:
`TF_PAGED_LOCAL_HEADS` 3 (SC117, the unchanged default module: cuobjdump SASS
identical) or 2 (Qwen4, a separate `_h2_` module), with RN heads per block 1, 4
or 8 for Qwen4. With an owned RotorQuant Q8 KV window (`--kv-dtype
rotorquant8-norm` or `rotorquant8`) whole rounds, attention included, replay as
CUDA graphs, and the native GDN capture region serves four value heads per rank.
The tracked preparation packet
`deploy/v100/execution-profiles/qwen4-35b-tp8etp4-mtp3-p24.preparation.json`
(RN, 8 heads per block, owned Q8 window grid-v1, native GDN capture, the
native family `owned-native-family-v1` and prepared M32 linears
`owned-prepared-m32-v1`, observed-demand keys
`tools/v100_execution_manifest.py catalogue(24, 3)`: 146 keys, 2280 MiB of graphs
per rank) becomes a startup manifest with
`tools/v100_execution_manifest.py manifest --target GGUF --drafter GGUF
--preparation PACKET --out MANIFEST` (the target GGUF is its own MTP drafter) and
is passed as `--execution-profile-manifest`. Measured on eight V100s at the 200 W
cap (2026-12-11, image `tensorfold-v100:deepseek-w4-exp-prod-c202173f` with the
branch source, owned parent `--execution-rows 96`, `--parallel 24`, 32K,
`rotorquant8-norm`, MTP depth 3, greedy, thinking off, 256 tokens):

| Workload | Before (eager attention, FP16 KV) | Native attention + RotorQuant8-norm | + native family, M32 linears, Q6_K/Q5_K expert kinds, native 256-expert route and router logits |
| --- | --- | --- | --- |
| One stream, 10 prompts, decode tok/s | 13.9 | 43.8 (MTP acceptance 0.69) | 108.5 (0.71) |
| 8 concurrent streams, total tok/s | 12.1 | 134.9 | 248-249 |
| 24 concurrent streams, total tok/s | not run | 201-202 | 307-309 |

Without exact keys for every participant count, ragged multi-stream rounds ran
eagerly (about 1.2 s each; 8 streams 41 tok/s), hence the observed-demand key
set. Drafted greedy text equals the `proposal_limit 0` serial text (20.4 tok/s)
on 10 of 10 prompts, and repeated runs are identical. Teacher-forced against
llama.cpp (the KL harness of the FP16 comparison above, 2787 positions, reply
rows scored serially through the owned parent):

| TensorFold configuration vs llama.cpp `-fa` on | KL mean | top-1 agreement |
| --- | --- | --- |
| llama.cpp's own `-fa` on vs off (noise floor) | 0.0165 | 96.7% |
| reference profile, FP16 KV | 0.0170 | 96.3% |
| owned experts, Torch attention, FP16 KV | 0.0181 | 96.6% |
| owned, native attention, `rotorquant8-norm` | 0.0179 | 96.2% |
| owned, native attention, `rotorquant8` | 0.0185 | 96.3% |
| owned, native attention, `rotorquant-iso64-norm4-h64` (Q4) | 0.0304 | 95.3% |

Q8 RotorQuant adds no loss beyond the FP16 owned path within that noise;
`rotorquant8-norm` is the more accurate Q8 variant. The Q4 format roughly
doubles the divergence and is not qualified for this model. At 8 concurrent
streams greedy replies differ from the single-stream ones, as the concurrent
batching contract allows. The last column (2026-12-11) adds SC117's preparations
generalized to Qwen4's geometry: the runtime-parameterized native family
(token-identical to the column before on these prompts), prepared M32 linears
and the native serial 257 x 2048 router logits (numerical changes: KL 0.0181 /
96.4%, then 0.0178 / top-1 96.5% against llama.cpp, within the table above),
compile-time Q6_K/Q5_K expert kernels and the native stable 256-expert top-8
route (both bitwise). Drafted greedy text equals the serial text (52.8 tok/s) on
10 of 10 prompts. SC117's IQ3_S on the same image and host decodes one stream at
101 tok/s. The HC writeback capture is the native family's own writeback kernel
and is not a separate preparation.
The native 257 x 2048 router logits apply in both SM70 profiles, including
`reference`, without a packet selection: for SC117's 513 x 2560 router they are
bitwise the cuBLAS reference, for Qwen4 they are a deterministic FP32 serial
summation (each row independent of how many rows share the call) that differs
from cuBLAS's split-K order. That is accepted as Qwen4's reference arithmetic
because it is not less accurate (teacher-forced KL above).

`--draft-method dflash2 --drafter /path/to/dflash2 --tp 8` selects the implemented
four-row DFlash2 candidate through this same engine and scheduler. It requires
the resident GGUF SM70 text profile, GPU history, and
`--execution-profile-manifest /path/to/manifest.json` with a complete
`draft_pairing` section. That section binds exact target/draft/prepared-tokenizer
content, completed HC feature taps/transforms, actual token IDs, FP16 draft
weights/window, selector probabilities, and target numerical policy. Geometry
or a repository name alone cannot authorize this pairing. Content verification
finishes before CUDA allocation; one leader reads the shared immutable payload
and every rank validates its own opened files. The default `auto` also detects
this architecture and requires the same manifest.

For DFlash2, `--mtp-drafts` is a maximum from zero through three. Positive
proposal counts retain the four-row draft computation; counts are chosen from
the current frozen operation's reply/context/row budgets before drawing.
An enabled request with runtime proposal length zero maintains the bounded
conditioning window. Request `draft:false` selects the serial reference and
skips draft capture/conditioning; its inactive draft snapshot cannot initialize
a later enabled request. A background request that yields its lane continues
from its prompt plus its already-published token IDs, prefilled as its context,
and draws only the fresh suffix under the current proposal policy. Sampling uses standard rejection with
the actual conditional selector probabilities. `--mtp-confidence` does not
truncate DFlash selector paths. Target graphs are disabled for this initial
feature-capture implementation. Other DFlash architectures, TP geometries,
vision, RAM history and startup proposal depths above three refuse explicitly.
This is an **unqualified candidate**: CPU/source controls do not qualify actual
TP8 HC parity, the new SM70 stack, selected-target quality, acceptance, resource
peaks or V100 performance. The current design selects SC117 IQ3_S and separately
requires image/video-to-text plus multimodal method gates; this text-only
implementation has not completed those required extensions. Earlier Huihui
controls remain scoped references. These model/device gates remain unrun.

For the qualified eight-V100 geometry, `TENSORFOLD_SM70_PROFILE=optimized` selects
the canonical SM70 operators before admission/loading; Compose uses
`TF_SM70_PROFILE`. The reference profile remains the general default. Native
attention has an explicit 65–8192real-query-end scope with original Torch
fallback elsewhere. This operator profile is independent of `--draft-method`.

For resident GGUF concurrent serving, reserve equal full windows with
`--context LIMIT --parallel N --kv-full-windows N`, N≥2. Choose LIMIT near the
model maximum, then the largest count admitted with workspace and graph room.
This flag covers target and selected drafter caches. V100 Compose exposes
`TF_KV_FULL_WINDOWS` and defaults it to `TF_PARALLEL`. Counts have no parity
restriction. The default CLI shared growth policy is unchanged.

The selected eight-V100 C22 configuration is stock MTP depth3/confidence0,
INT8 K/V, `--context 262144 --parallel 3 --kv-full-windows 3`. All eight ranks
preallocate three complete windows; full-window concurrency/SSE/cancel/prefix
and 9+12live quality cases passed. DSpark's bounded best depth was 3 with two
262140-token windows. See the validation note for measured workload/quality
limits; these allocations are not a full262K numerical benchmark.

For native V100 Q4, select `--kv-dtype rotorquant-signed128-4` or
`--kv-dtype rotorquant-signed64-norm4`; both use the existing registered
128-component/group, four-bit payload/FP32-scale descriptors with distinct
basis/norm identities. Four full 262144-token windows were materialized on the
eight-V100 host. These two legacy Q4 sides do not borrow prompt prefixes: serial
and concurrent requests prefill cold while retaining request-local KV and MTP.
The owned unique-history formats, including `rotorquant-iso64-norm4-h64`, borrow
prompt state like FP16/INT8 ([API](../api.md#flash-next-cuda-proposal-and-cache-options)).
Both legacy modes completed 714 teacher steps; their broader PPL ratios 1.00652/1.00804
versus INT8 mean they are explicit lossy choices, not quality-equivalent defaults.
See the V100 validation before selecting a production format.
