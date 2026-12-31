# CUDA guide: formats, precision, memory

What all model families share on NVIDIA GPUs: which checkpoint formats they read, in which arithmetic they run, and how memory is divided. The
page of your model in the [recipe book](README.md) says how to start it; the [runbook](../../RUNBOOK.md#nvidia-gpus) covers the container and
servers on two machines.

- [Families and formats](#families-and-formats)
- [Prompt precision](#prompt-precision) (`--prefill-fp8`) and [NVFP4 precision](#nvfp4-precision) (`--precision`)
- [Requests and memory](#requests-and-memory): `--parallel`, `--context`, reserves; [cache memory](#cache-memory)
- [Rules for the code](#rules-for-the-code) and [measuring](#measuring)

## Families and formats

| Family | GPUs in one model | NVFP4 | EXL3 | MLX weights | Drafts |
| --- | --- | --- | --- | --- | --- |
| [Qwen3.8-27B](qwen3.8-27b.md#cuda) | one; two with MLX weights | one GPU | any codebook and width, one GPU | 2 to 8 bits | DFlash2 trees, copies of the context |
| [Flash Next](qwen3.8-flash-next.md#cuda) | one; two with MLX weights; eight V100s with GGUF | one GPU | any codebook and width, one GPU | 4-bit | MTP |
| [Qwen3.6 MoE](qwen3.6-moe.md#cuda-execution) | one | compressed-tensors | no | 4-bit | MTP or DFlash v1, copies of the context |
| [Nemotron 3.5 Lightning](nemotron-3.5.md#cuda) | one or two | no | no | 4-bit | MTP |
| [GLM-5.3-Flash](glm-5.3-flash.md#cuda) | two or four | no | 4-bit `mcg` only | 4-bit | MTP, optional DFlash2 |
| [Gemma 4](gemma-4.md) | one; eight V100s | compressed-tensors, ModelOpt | no | 4-bit and mixed 4/6-bit | DFlash and others |
| [DeepSeek-V4.1](deepseek-v41-v100.md) | eight V100s | no | no | no, GGUF | DSpark |

GGUF is read only by the two V100 lanes, Flash Next and DeepSeek-V4.1. `providerone serve` loads the checkpoint you name; it picks none by itself.
A quantization file beside the weights is compared with `config.json` before loading ([metadata](../model-metadata.md)).
`python -m providerone.cuda.exl3.inspect MODEL_DIR` prints what an [EXL3 checkpoint](exl3.md) holds.

Community checkpoints that were loaded and served here: `Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw`, a copy of `brandonmusic/GLM-5.3-Flash-tr3-4bpw`
under the ShapleyMCG License 1.0, and `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4`. Never tried: `Mia-AiLab/Qwen3.8-27B-EXL3`, its 2.0 and 3.5 bpw versions,
and the drafter `Mia-AiLab/Qwen3.8-27B-DFlash2-EXL3-5.0bpw`.

## Prompt precision

Prompt matmuls take bf16 activations by default. `--prefill-fp8` switches the ones that have an FP8 kernel (the
27B's and Qwen3.6's MLX 4-bit projections, and the FP8, NVFP4 and MXFP8 layers of NVFP4 checkpoints) to e4m3
activations with one scale a row, the arithmetic of ProviderOne 0.5.0's prompts; `--no-prefill-fp8` asks for bf16 by
name. A checkpoint with per-channel FP8 layers ([NVFP4 precision](#nvfp4-precision)) refuses `--prefill-fp8` at
startup: its checkpoint math already gives those layers e4m3 prompt rows, one scale a token.

FP8 prompts are faster and less exact: e4m3 keeps 3 mantissa
bits to bf16's 7, and one scale a row loses a row's small values when one of its channels is large. Either way a drafted
reply equals the same server's serial one and a resumed prompt equals a fresh one; only the prompt's own arithmetic
changes.

What BF16 prompts cost against FP8 prompts:

| Format | Speed of BF16 prompts relative to FP8 |
| --- | --- |
| EXL3, all families | the same; EXL3 prompts never used FP8 activations |
| MLX 4-bit, Qwen3.8-27B | 0.73-0.82x from 2k to 128k tokens |
| MLX 4-bit, Qwen3.6 | 0.90-0.96x from 2k to 128k |
| MLX 4-bit, Flash Next, GLM, Nemotron | no FP8 path |
| NVFP4, Flash Next | 0.94-1.03x from 2k to 64k (local-inference-lab's export); no FP8 path for RadixArk's |
| NVFP4, Qwen3.8-27B | uses the checkpoint's own math instead, see [NVFP4 precision](#nvfp4-precision) |

Quality over 8 sequences of 4,096 tokens (wikitext-2, CPython source, chats), every position scored. The reference
is an fp32 forward from the checkpoint (every activation in fp32, the 4-bit weights dequantized exactly); Flash Next
has no fp32 forward, so its reference is the engine's own decode path. KL is KL(reference || prompt path) over the
vocabulary, top-1 the share of positions whose likeliest token matches the reference's.

| Model | Prompt rows: KL mean, top-1 | The reply after a 3,072-token prompt: KL mean, top-1 | PPL on wikitext / code |
| --- | --- | --- | --- |
| Qwen3.8-27B MLX 4-bit, bf16 | 0.0031, 99.2% | 0.0037, 99.4% | +0.20% / +0.03% |
| Qwen3.8-27B MLX 4-bit, FP8 | 0.0624, 93.7% | 0.0156, 98.0% | +1.30% / +4.10% |
| Qwen3.6-35B-A3B MLX 4-bit, bf16 | 0.0043, 98.2% | 0.0035, 98.1% | +0.04% / -0.31% |
| Qwen3.6-35B-A3B MLX 4-bit, FP8 | 0.0289, 94.8% | 0.0071, 97.4% | +0.68% / +1.82% |
| Flash Next NVFP4 (against decode), bf16 | 0.0081, 97.9% | | +0.17% overall |
| Flash Next NVFP4 (against decode), FP8 | 0.0167, 96.9% | | +0.39% overall |

The engine's decode path lands at 0.0023 (27B) and 0.0045 (Qwen3.6) on the same reference, so bf16 prompts sit at
decode's level. Rounding each 4-bit weight to bf16 in the prompt matmul, as MLX does, measures the same as exact
weights.

Cold prefill on one DGX Spark (GB10), served, prompts of Python standard-library code with a unique first line,
median of two, tok/s. vLLM's numbers come from one DGX Spark too, on NVIDIA's NVFP4 checkpoints of these models,
whose matmuls take FP4 activations (FP8 on their FP8 layers):

| Model | Prompt | 2k | 8k | 16k | 32k | 64k | 128k |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B MLX 4-bit | bf16 | 1,350 | 1,418 | 1,379 | 1,298 | 1,164 | 965 |
| | FP8 | 1,842 | 1,950 | 1,878 | 1,728 | 1,498 | 1,181 |
| | vLLM, NVFP4 checkpoint | 2,253 | 1,969 | 1,683 | 1,300-1,428 | 897-1,244 | 999 |
| Qwen3.6-35B-A3B MLX 4-bit | bf16 | 7,260 | 7,658 | 6,910 | 6,311 | 5,102 | 3,675 |
| | FP8 | 7,766 | 8,208 | 7,715 | 6,735 | 5,376 | 3,819 |
| | vLLM, NVFP4 checkpoint | 5,907 | 5,881 | 5,090 | 3,951 | 2,693 | |

Most of the 27B's prompt time is matmuls, four fifths of a chunk at short context. At bf16 they run at
about 88 TFLOPS, 84% of the GB10's practical bf16 rate, against about 130 for the FP8 kernel.

## NVFP4 precision

An NVFP4 checkpoint names the formats of its activations as well as its weights. `--precision checkpoint`, the
default, runs that math, as the checkpoint's own runtimes do: each row is quantized under the checkpoint's static
input scale, to NVFP4 (per-16 e4m3 block scales) in NVFP4 layers and to e4m3 in FP8 layers. FP8 layers stored with
a scale per output channel and declared dynamic per-token inputs (ModelOpt `FP8_PER_CHANNEL_PER_TOKEN`; ModelOpt
0.46.0 records those inputs as static in `config.json`, and the algorithm's declaration governs) quantize each row
under its own scale instead, vLLM's rule: `s = max(amax / 448, 1 / (448 * 512))`, codes `e4m3(x / s)`, each fp32 sum
times its channel's scale, then its row's. `--precision full` runs bf16 activations against the stored weights
exactly (per-channel FP8: each sum times its channel's scale). The weights are the same in both modes; only the math
changes.
A drafted reply equals the same server's serial one, and a resumed prompt a fresh one, in either mode. Which math a
GPU runs under `checkpoint` (its startup line says which; no GPU from 8.9 is refused):

| GPU | NVFP4 layers | FP8 layers |
| --- | --- | --- |
| SM 12.x (RTX 50, RTX PRO 6000 Blackwell, DGX Spark) | FP4 x FP4, block-scaled mma | FP8 x FP8 |
| SM 8.9-10.x (RTX 40, H100, H200, B200) | W4A16 (bf16 activations) | FP8 x FP8 |

Flash Next's ModelOpt experts follow the declaration of each projection: FP4 activations where the export declares static group-16 inputs, 16-bit
activations where it declares weights only. One expert bank must be uniform; a mixed one needs `--precision full`. If one GPU of an expert group cannot
run FP4 math, the whole group uses 16-bit activations. Bit identity with ModelOpt's training code or other engines is not promised.

`--prefill-fp8` belongs to `--precision full`: under the checkpoint's math prompts already take FP4 and FP8 activations, so the server refuses the
pair.

The math of SM 8.9 to 10.x is compiled and was checked on Blackwell cards. It has not run on those older GPUs.

### Quality and speed on Qwen3.8-27B

`nvidia/Qwen3.8-27B-NVFP4` on an RTX PRO 6000 Blackwell Max-Q.

Quality over 8 sequences of 4,095 positions (wikitext-2 test x 4, CPython source x 4), against an fp32 forward of
the stored weights; vLLM's prompt log-probs give top-1 and perplexity only. Seven sequences leave out one wikitext
slice where the fp32 reference itself is off at a few positions.

| Math | KL mean, 8 / 7 sequences | Top-1, 8 / 7 | Perplexity against fp32, 8 / 7 |
| --- | --- | --- | --- |
| `--precision checkpoint` | 0.0703 / 0.0662 | 92.9% / 93.1% | +3.89% / +4.24% |
| `--precision full` | 0.0026 / 0.0006 | 98.9% / 99.0% | -0.22% / -0.04% |
| vLLM MTP=3 (checkpoint math) | | 93.0% / 93.2% | +3.36% / +3.97% |

Speed on an RTX PRO 6000 Blackwell Max-Q at a 250 W power limit (the card allows up to 325 W),
tok/s, the median of two passes, against vLLM MTP=3 on the same weights and window (34,816 tokens), DFlash2 drafts,
256-token replies; cold prompts are the final build's (three of each length; its MLPs quantize the SwiGLU rows
straight to down's NVFP4 input). Streams are concurrent requests; 4 and 8 are aggregates. Under load both engines sat
at 247-250 W (a 0.3 s 2k prompt barely reaches it), the SM clock between 1,522 and 2,032 MHz, so compute-bound cells
(prompts, 8 streams) are the ones a higher limit would move most. vLLM ran at `--gpu-memory-utilization 0.29`, and at
0.32 for 8 streams (at 0.29 its cache admits fewer than 8 requests at once).

| Cell | checkpoint | full | vLLM | checkpoint / vLLM |
| --- | ---: | ---: | ---: | ---: |
| 1 stream, code / chat, greedy | 272.8 / 182.9 | 222.2 / 155.6 | 151.4 / 130.6 | 1.80x / 1.40x |
| 1 stream, code / chat, sampled | 274.1 / 162.2 | 238.8 / 151.4 | 134.2 / 115.7 | 2.04x / 1.40x |
| 4 streams, code / chat, greedy | 675.8 / 466.5 | 482.0 / 361.5 | 557.3 / 451.7 | 1.21x / 1.03x |
| 4 streams, code / chat, sampled | 654.9 / 420.5 | 466.3 / 348.1 | 535.3 / 422.6 | 1.22x / 0.99x |
| 8 streams, code / chat, greedy | 858.0 / 656.8 | 597.5 / 457.4 | 1,009.5 / 907.5 | 0.85x / 0.72x |
| 8 streams, code / chat, sampled | 834.5 / 584.1 | 578.9 / 428.4 | 896.8 / 730.6 | 0.93x / 0.80x |
| Cold prompt, 2k / 8k | 6,990 / 7,484 | 3,005 / 3,267 | 7,390 / 7,804 | 0.95x / 0.96x |
| Cold prompt, 16k / 32k | 7,100 / 6,296 | 3,213 / 3,039 | 7,350 / 6,491 | 0.97x / 0.97x |

On one DGX Spark (an earlier build, whose prompts ran on the decode kernel), one stream measured 59.47 tok/s against
vLLM's 25.32 on code and 40.69 against 24.27 on chat (greedy, checkpoint math), 8 streams 0.85-1.07x vLLM, and the
first token at 2k came after 1.23 s against vLLM's 0.84 (ahead from 32k).

Other NVFP4 exports that were run: two Qwen3.5-9B exports on a 16 GB card and Flash Next on a GB10
([list](../records/measurement-archive.md#additional-exercised-checkpoints), [small models](../records/small-nvfp4-validation.md),
[GB10](../records/gb10-nvfp4-validation.md)).

## Requests and memory

**Requests at once.** `--parallel auto` serves one request at a time; Flash Next GGUF on V100s computes its own number. Set `--parallel N` for more:

| Family | `--parallel` above 1 |
| --- | --- |
| Qwen3.8-27B | one or two GPUs |
| Flash Next | one GPU, or GGUF on 1, 2, 4 or 8 V100s |
| Qwen3.6 MoE | one GPU |
| Gemma 4 | eight V100s, 1 to 32 |
| DeepSeek-V4.1 | eight V100s |
| Nemotron, GLM, Gemma 4 on one GPU | no: one request at a time |

The scheduler admits requests between decode rounds, verifies the drafts of all streams together and commits each stream on its own. On the 27B, a
new prompt fills 1,024 tokens a round while the other replies continue. Prompts that share a system prompt or continue a chat resume from kept
states and give the same bits as a fresh prefill.

**Context.** The cache size is fixed at startup and covers prompt plus reply. A `--context` that does not fit is refused.

**Memory left free.** Startup keeps a floor free and gives the rest to the model:

| | Card with its own memory | Memory shared with the CPU (GB10) |
| --- | --- | --- |
| Default floor | a tenth of the card, at least 4 GiB | a tenth of RAM, at least 4 GiB |
| `PROVIDERONE_MEMORY_RESERVE_GIB` | sets the floor of card and RAM, from 2 | sets the floor, from 2 |
| `PROVIDERONE_CUDA_MEMORY_RESERVE_GIB` | sets the floor of the card only, from 0 | no effect on the RAM floor |
| `PROVIDERONE_CUDA_MEMORY_LIMIT_GB` | upper limit for the server, in GiB | the same |

- On a dedicated machine with its own GPU memory, `PROVIDERONE_MEMORY_RESERVE_GIB=8` and `PROVIDERONE_CUDA_MEMORY_RESERVE_GIB=0` use the whole card.
- A very small floor can end a reply with a CUDA memory error. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduces fragmentation near the limit.
- The check runs at startup. It cannot reserve memory against other programs.
- On a GB10, files that are mapped into memory (n-gram tables) count too, and memory that the page cache can give back counts as free.

**Client disconnects.** With two GPUs, Flash Next, Nemotron and GLM finish the request on both ranks, so that the ranks stay in step.

**Defaults for requests.** `--thinking`, `--reasoning-effort`, `--thinking-budget` and `--thinking-loop-guard` set what a request can override
([API](../api.md#thinking-loop-guard)). `--name` sets the model ID, and `--alias` adds more.

### Cache memory

Qwen3.8-27B and Qwen3.6-35B-A3B keep each attention layer's keys and values in an arena of CUDA virtual memory
([`kv_arena.py`](../../src/providerone/cuda/kv_arena.py): `cuMemAddressReserve`, `cuMemCreate` and `cuMemMap` through
`libcuda`). An arena reserves addresses once for the rows its cache may hold and maps physical memory at its end,
in the driver's allocation granules, as the cache grows: rows never move, so growth copies nothing. Admission rounds
each cache's rows up to 2 MiB; a supported driver's actual mapping granule divides that bound. A dropped cache's memory
goes back to the driver, not to PyTorch's caching allocator, once the work queued before it finishes, so `torch.cuda.memory_allocated` leaves it out while `nvidia-smi` shows it. A GPU
or driver that does not report virtual memory management, or whose granularity does not divide 2 MiB, is refused at
startup before weight loading. Admission rounds each independent retained lineage's K/V mappings separately;
the current lineage and its clones share their arenas, while MoE MTP graphs retain separate buffers. The NVFP4 MoE
expert-pool reservation uses the same rounded mappings for live lanes and retained prefixes, with no growth-copy
allowance. Shared live-memory checks count queued arena releases as allocated until the driver frees them; reading
the budget does not synchronize or reap caches. The arena was checked on an RTX PRO 2000 Blackwell (2 MiB
granules).

If a cache finalizer cannot establish CUDA completion, the driver retains its mappings and reports the original
failure at the next startup, arena or memory-budget operation. It refuses further ownership operations without
freeing memory that may still have consumers; restarting the process ends that failed driver's lifetime.

## Rules for the code

Read this part before you change a kernel or add a [CUDA family](adding-a-cuda-family.md). Contracts of single kernels:
[shared kernels](../components/cuda-kernel-contracts.md).

### Arithmetic and state

Each engine defines its own serial reference. A verify row uses the same group order, K split and
rounding as that row alone. Attention partitions depend on absolute key position; router ties use a
stable ID order. Recurrent commits replay the accepted path with the same update routine.

A multi-rank engine opens its communicator with `providerone.cuda.comm.open_comm`: NCCL (`P1_COMM_BACKEND`, when
set, must name `nccl`), and the ranks refuse to start with different Store policies. Its `exchange` trades tensors
with a peer (an NCCL send / receive group), and `check` raises a recorded transfer failure after a synchronizing
exchange. A transport moves bytes, so a reply never depends on it.

The default two-rank decode paths gather fp32 partials and add them in rank order. The dense Qwen
prefill path gathers bf16 partials and adds them in fp32. Rank 0 chooses the window and both ranks
execute the same forwards. Prefix token IDs must describe the state actually cached on each rank.
CUDA graphs replay the same kernels using stable buffers; changing capture shapes must preserve these rules.

### Shared kernels and prefill

`providerone/cuda/kernels/qmm.py` packs 4-bit weights for the shared CUDA matmul. Its decode kernel fixes
the K split by weight shape, while the prompt kernel (`qmm_prefill.cu`) rounds each weight once to bf16 and adds
every product over K in one fp32 chain, the arithmetic of MLX's prompt matmul. NVFP4, FP8 and MXFP8 weights take
`nvfp4/prompt.cu`, where each weight is exact in bf16. Prompts run in chunks of up to 4,096 tokens with bf16
activations, as decode does. A row's bits never depend on its chunk or the kernel's tile, so a resumed prompt
equals a fresh one; they differ from decode's, so the engines retain prompt-end states and prefill replies
again on a follow-up.

`providerone/cuda/kernels/gdn.py` and `attention.py` support several streams in one call. Each stream
supplies its own tree, cache offsets and accepted path. `providerone/cuda/experts.py` groups routed
row/expert pairs so the MLX 4-bit formats of Flash Next, GLM and Nemotron share expert kernels, with
separate prefill and decode forms. A shared call must preserve each row's arithmetic and each stream's cache.

## Measuring

Use the [public benchmark command](README.md#measurements), the same client and fixtures for each engine,
and record runtime and checkpoint revisions.

Compare exact output separately from throughput. Test long prompts as well as short fixtures and compare
resumed requests with fresh ones. When profiling NCCL, exclude annotation events from summed GPU time to
avoid counting a collective twice. Record system memory pressure alongside GPU timing on unified-memory
systems rather than inferring a kernel regression from one slow run.
