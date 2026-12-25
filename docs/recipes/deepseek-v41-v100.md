# DeepSeek-V4.1-Flash on eight V100s (TP8)

TensorFold's CUDA lane for DeepSeek-V4.1-Flash (checkpoints 1214 and 1017) on eight V100 (SM70) GPUs. Attention, dense layers and
shared experts are split over all eight GPUs (TP8). Routed experts default to ETP4 × EP2: two groups of four GPUs, each expert split
over the four of its group. It serves the OpenAI-compatible server of the other V100 lanes.

## Where things stand

State of 2026-12-25, release `9fcee292`:

| | |
| --- | --- |
| Checkpoint | 1214, GSQ-RCO IQ2_XXS with IQ4_NL Engram; the 1214 DSpark drafter |
| Layout | TP8, ETP4 (the only tuned one; ETP2 and ETP1 work) |
| Streams, context | 16 at once, 1,048,576 tokens, KV pool of 161,045 pages (10.3 million tokens) |
| KV format | RotorQuant 4-bit pages, 8-bit window rows |
| Drafting | five tokens a stream, rows shared by confidence, up to 12 streams (six while a long prompt fills) |
| Speed | 11.6 ms a round at one stream, 31.0 at twelve; a 30K prompt at 9,900 tokens/s ([table](../../README.md#measured-performance-and-tested-hardware)) |
| Start it | [scripts and settings](../../deploy/v100/ds41/README.md) |
| Change it | [architecture](../development/architecture.md), [testing](../testing-methodology.md), [what was tried](../development/experiments.md) |

**How to read this page.** It has two kinds of sections. The first and longest part is a **diary**: one section for each step, with its date and its
measurements against the version before it. Later steps replaced some of the earlier ones. The second part describes the lane
**as it is**:

- [The model](#the-model), [Decoder indexing](#decoder-indexing), [What runs](#what-runs): the parts and their contracts
- [Launch](#launch) with [the sliding window's rows](#the-sliding-windows-rows) and [DSpark settings](#experimental-dspark-at-native-context)
- [Routed expert placement](#routed-expert-placement), [The prompt](#the-prompt), [Image input](#image-input---vision)
- [Quality gate](#quality-gate), [Diagnostics](#diagnostics-never-for-serving-or-benchmarks)

The newest steps are [prompt rows](../records/deepseek-v41-v100-diary.md#prompt-rows-of-the-decoder-layers-2026-12-24),
[separate attention launches](../records/deepseek-v41-v100-diary.md#attention-in-separate-launches-again-2026-12-24),
[less left in the L2 cache](../records/deepseek-v41-v100-diary.md#less-left-in-the-l2-cache-2026-12-24), [the decode indexer in one launch](../records/deepseek-v41-v100-diary.md#the-decode-indexer-in-one-launch-2026-12-23),
[second copies of busy experts](../records/deepseek-v41-v100-diary.md#a-second-copy-of-the-busiest-experts-2026-12-23) and
[expert weights in reading order](../records/deepseek-v41-v100-diary.md#expert-weights-in-the-order-the-gpu-reads-them-2026-12-23).

Host settings: set `vm.compaction_proactiveness = 0` and `kernel.numa_balancing = 0` before you start the server. About 230 GiB of pinned host memory (the Engram table and the host prefix tier) otherwise makes compaction and NUMA balancing thrash. Compact memory once just before each start (`sysctl vm.compact_memory=1`). See [Required host settings](../../README.md#required-host-settings-for-deepseek-v41-on-v100).

## The model

- Backbone: GSQ-RCO IQ2_XXS GGUF (four shards, routed experts IQ2_XXS / IQ2_XS / IQ1_M, dense Q8_0 / Q5_K).
- Engram: the separate IQ4_NL Engram GGUF (103 GiB). It is mapped into **host RAM only** and registered read-only
  with every GPU. Only the rows a step uses reach the GPU, in a 96 MiB per-step working buffer. VRAM residency is 0 B.
- Model directory: the base `config.json` plus `quantization_config: {"quant_method": "gguf"}`,
  `gguf_file` (first backbone shard) and `engram_file`, with `tokenizer.json`, `tokenizer_config.json` and
  `chat_template.jinja` copied (not symlinked) into the directory. Paths outside the model root are refused.
- Upstream llama.cpp layout (`deepseek41`, ggml-org/llama.cpp#31086), as the AtomicChat
  DeepSeek-V4.1-Flash-1214 GSQ-RCO GGUF builds ship it (7 shards; the first holds metadata only): the Engram table is
  one of the backbone's own tensors and the hash constants are metadata, so `engram_file` names one of the backbone's
  own shards (any). Only IQ4_NL Engram tables are read; the `Engram-Q2_K`/`Engram-Q3_K` builds are refused at
  startup. Shards that repeat a non-split metadata key must agree on its value. The build's vision router bias equals
  the 1017 one, so `vision_bias_file` stays the same. Loader checks: CPU tests against synthetic fixtures of both
  layouts, and the real 1214 IQ2_XXS headers (Engram constants identical to the 1017 ISTA tensors). It serves in the
  collaborator's DeepSeek production on eight V100s ([PR #86](https://github.com/kklouzal/TensorFold/pull/86)) and, since
  2026-12-20, on this repository's V100 host.
- What the quantization means for quality: although the file is called IQ2_XXS, the routed experts' down projection
  (`ffn_down_exps`) is **IQ1_M (1.75 bits)** in 28 of the 40 layers, and gate and up are IQ1_M in 16 of 40. This is the
  largest known difference to the original model. It is a property of the file, not of the engine, and it was not measured against
  the original weights here. The output head rounds its logits to FP16 (estimated effect: at most 1e-5 nats).

- DSpark drafter: an FT safetensors bundle (`official` + `ft` directories) or a llama.cpp DSpark GGUF
  (`convert_hf_to_gguf.py --dspark`, architecture `dflash`; one file). The GGUF stores the dense matmuls as BF16 (the
  converter's exact FP8 x E8M0 products), the routed experts as ggml `block_mxfp4` and the small tensors as F32. The
  loader checks its `dflash.*` metadata and complete tensor inventory against the V4.1 head (the 1214 release keeps
  the 1017 configuration and tensor set), regroups the MXFP4 blocks to this lane's byte order on the GPU and builds the
  same FP16 banks. On CPU, AtomicChat's `DeepSeek-V4.1-Flash-1214-DSpark.gguf` (sha256 `d469e2c3…`) loads bitwise
  equal, every tensor of ranks 0 and 5, to the official `deepseek-ai/DeepSeek-V4.1-Flash-1214` rev `1589ebaa` `mtp`
  shards 44-46 (`tests/test_ds41_dspark_gguf_oracle.py`).
- 1214 serving check (2026-12-20, image of this branch at `a0addad7`, 8x V100, TP8/ETP4, production flags with
  `--drafter .../DeepSeek-V4.1-Flash-1214-DSpark.gguf`, model AtomicChat `DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO`
  IQ2_XXS with its IQ4_NL Engram shard as `engram_file`, the 1214 mmproj): the vision router bias read from the
  backbone's `exp_probs_b_vl` tensors equals the 1017 file (sha256 `710b1126…`). Text, thinking, a Russian prompt,
  two image colors, parallel tool calls (two calls in one reply) and a 300-word sampled story without repetition
  passed; the C1 sampled story decoded at 94.3 tok/s with every request drafted. Teacher-forced `quality_eval`
  corpus-v1: prefill perplexity 3.1287, decode 2.1747 (the 1017 production checkpoint: 3.2078 / 2.2388; a different
  checkpoint, so not a paired regression test).

## Decoder indexing

For the 1017 checkpoint, layer 20 keeps its ordinary Top-512 and also selects
up to 2,048 blocks of eight compressed positions. Each block is ranked by its
maximum causally visible score, and the block containing the last visible
position is included. Layers 24, 28, 32, and 36 choose their Top-512 from this
pool. TensorFold retains ascending position order and its lower-position
tie-break. Every visible block fits in the pool through query position 16,383
inclusive.

The candidate pool belongs to one forward. A paused prefill retains it with
the forward state. Cancellation discards that state, and prefix snapshots
store only the existing persistent cache state. Every replay computes a
new pool from the live device positions. Prompt rows of layer 20 score the
full visible range, those of the later layers only their pool
([below](#prompt-index-scans-at-long-context)). Prefill can
skip this sorting work when its known extent fits the pool. A decode graph
with a wider index class captures the extra work even when a particular
replay uses a shorter history.

The pool stores 8 KiB per row, or 256 KiB at decode bucket 32 and 64 MiB at an
8,192-row prefill. A row-split source also gathers candidate IDs. The receive
buffer is 64 MiB per rank for that prefill, plus 8 MiB for the local stripe.
Ranking also uses temporary score tiles. The 128K checks exercised both cold
prefill and decode beyond the 16K cutoff. They do not measure long-context
quality or throughput. The held-out quality corpus stays below the cutoff.
The change introduces no KV format or graph-catalogue change.

### Prompt index scans at long context

A prompt chunk of 128 rows or more that ends past the pool cutoff bounds the four pool layers by the pool, with the
full scan's selections (a shorter one is not split over the ranks and still scans every visible key). Layers 24, 28,
32 and 36 score each row's 16,384 pool slots only (`ds41_pool_scores`, one SM70 kernel, bit for bit the full scan's
scores on the indexer's FP4 operands) instead of every visible key, so their time stops growing with the context.

Layers 2, 8, 14 and 20 still score every visible key. One SM70 kernel (`ds41_index_scan`) multiplies a row's 32 query
heads with the keys on the tensor cores, combines the heads in registers and stops at each row's own visible length, so
no per-head score reaches memory. Before, `torch.mm` wrote 32 FP16 scores per row and key (about 51 GB for 1,024 local
rows at 786,432 keys) and a second kernel read them back. Up to 49,152 visible keys (131,072 for a tile of at most 64
rows) the kernel writes every score and the Top-512 ranks them. Above, it writes only the largest score of each block
of 8 keys, the 512 best blocks are found from those, and only their 4,096 keys are scored again and ranked: at most 511
blocks can rank ahead of a selected position's block, so all 512 positions lie in them. Layer 20 also takes its
published pool from the block maxima. The selections and pools are the former ones, ties included
(`tests/cuda/deepseek_v41/test_ds41_index_scan.py`: scores, block maxima, selections and pools bit for bit). A rank's
prompt tile now holds at most 64 MiB of block maxima or scores (before: 64 MiB of head scores beside up to as much of
combined scores).

One V100, one rank's selection of an 8,192-row chunk (1,024 rows on the rank), former scan and new
(`ds41_index_scan_bench.py`, 2026-12-22, synthetic FP4 operands, equal selections, row packing included in both):

| Visible keys | Layers 2, 8, 14: former | new | Layer 20: former | new |
|---:|---:|---:|---:|---:|
| 8,192 | 3.2 ms | 2.1 ms | (no pool yet) | |
| 65,536 | 31.4 ms | 12.2 ms | 25.4 ms | 12.7 ms |
| 262,144 | 128.3 ms | 43.4 ms | 89.4 ms | 44.0 ms |
| 786,432 | 377.1 ms | 128.3 ms | 264.8 ms | 129.3 ms |
| 1,048,576 | 500.9 ms | 172.1 ms | 355.3 ms | 172.5 ms |

(Layers 2, 8 and 14 have one key per two positions: at most 524,288.) For the pool layers, the former scan took 12.5 ms
at 17,000 keys and 241.2 ms at 786,432; scoring the pool takes 6.7 to 8.9 ms.

An attention unit is the smallest group a prompt chunk can pause after. Layer 20's scan alone is now below the 160 ms gap
target at 786,432 keys and above it at 1M (172 ms). Pausing inside a scan as well (four parts a scan) was built and
measured at 733K to 756K tokens, one run each: prompt rate (within 1.1%), decoding beside the prompt and token gaps were
about the same with and without it, so it was removed. The longest token gap of each of the 8 prompts beside two
decoding streams was 199 to 205 ms without it (200 to 206 ms with it). Beside one stream it was 164 to 192 ms, but 295
to 324 ms for 3 of the 8 prompts (295 to 333 ms with it). Gaps beside a prompt near 1M tokens were not measured.

## Launch

Use the [launch scripts](../../deploy/v100/ds41/README.md): they hold the settings in daily use, the container's limits and a
table of what each setting does. Inside a container the launch is

```sh
python tools/launch_cuda_tp.py --gpus 0,1,2,3,4,5,6,7 -- /models/ds41-1214 --backend cuda --name deepseek-v4.1-flash \
  --parallel 16 --kv-full-windows 1 --context 1048576 --kv-dtype rotorquant-iso64-norm4-h64 \
  --expert-tensor-parallel-size 4 --expert-balance-state /state/expert-balance.json \
  --draft-method dspark --drafter /models/DeepSeek-V4.1-Flash-1214-DSpark.gguf --mtp-drafts 5 --vision \
  --prefix-host-bytes 137438953472 --prefix-pin-ttl 300 --prefix-pin-slots 16 --kv-persist-dir /state/kv \
  --temperature 1.0 --top-p 1.0 --max-tokens 262144 --host 127.0.0.1 --port 8000
```

This launch serves exact chat counting, the active renderer's capabilities, and telemetry through
the standard [CUDA API](../api.md).

Absent request, launch or checkpoint overrides, this lane uses temperature 1.0
and top-p 1.0 with or without tools. [1017 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/README.md)

Set `temperature: 1.0` and `top_p: 0.95` explicitly, or launch with
`--temperature 1.0 --top-p 0.95`, to use the reported coding-agent settings. [V4.1 technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)

A shared runtime image can set `TENSORFOLD_DS41_EXPERIMENT_W576_FP32` or
`TENSORFOLD_DS41_EXPERIMENT_SP_FP32` for the compact 128K RotorQuant profile
and still launch the native FP8-window/FP4-compressed cache. Those settings
apply only on RotorQuant, where the existing compact profile checks still run.

Add `--expert-tensor-parallel-size 1` to choose ETP1 × EP8 at startup.
Each GPU then holds 48 whole routed experts. Use `--expert-tensor-parallel-size 2`
to choose ETP2 × EP4, with 96 routed experts per GPU sharded across each pair.
Use `--expert-tensor-parallel-size 4` or omit the option to choose the default.
All eight ranks must use the same degree. Check the effective value in
`model.expert_tensor_parallel_size` from `/v1/stats`.
With DSpark enabled, these options change only the target's routed-expert
layout. The FT drafter keeps its own ETP4 × EP2 layout and the same TP8
vocabulary sharding. ETP1 and ETP2 remain experimental. DSpark serving at ETP2 and ETP1 has run the 12-cell 8K
throughput matrix in several A/B windows (8x V100, 185 W, RotorQuant Q4): the
[faster drafted rounds](../records/deepseek-v41-v100-diary.md#faster-drafted-rounds-and-w6-drafting-2026-12-03) (+7.2% / +7.6% aggregate decode), the
[depth table of that time](../records/deepseek-v41-v100-diary.md#shared-verify-capture-pool-2026-12-04), [drafting through C8](../records/deepseek-v41-v100-diary.md#drafting-through-c8-and-decode-overlap-2026-12-05)
(ETP2 1.012) and [prefill2](../records/deepseek-v41-v100-diary.md#serving-results-prefill2-native-prompt-rope-and-growable-allocator-segments-2026-12-06)
(prefill +5.8-6.2%). The [rows by confidence](../records/deepseek-v41-v100-diary.md#rows-by-confidence-2026-12-22) that replaced the depth tables have not
been run there (CPU tests only). Teacher-forced quality has not been run at ETP2 or ETP1, and worst-case memory (long decoding
sessions beside cold 1M prompts) has not been checked at ETP2 or ETP1.

The container needs `--ipc host --ulimit memlock=-1:-1 --cap-add IPC_LOCK` for the host-mapped Engram table and the
pinned prefix tier. With warm extension and page caches, the C24/C32 matrix server became ready in about 45 s.
The C1/C8/C16 server took about 85 s with disk reads during startup. The earlier startup study measured 47-48 s
warm, down from 144-375 s, and 126 s with model pages dropped, down from 166 s. Every rank maps the Engram table
read-only straight from the GGUF file (its page-cache pages are the one
host copy; no second 103 GiB copy) and registers it on a thread while the weights load through pinned staging
buffers; the host tier's chunks pin after the warm-up and any KV image restore; the decode graphs take about 9 s. Each rank prints one
`startup (...)` line with every engine phase's start, wall time, CPU time and storage reads, through the warm-up
forward; rank 0's line ends with the `decoder` phase (its prefix owner loading a restored host tier's entries),
which runs after the "loaded in" line. The server's own start after that line (the scheduler thread, one garbage
collection and heap freeze, the HTTP listener) is not in it. On a first start that has to JIT-build the native
extensions, those in the parallel prebuild (`startup.EXTENSIONS`, 22 on 2026-12-25; its `extensions` phase) build
at once: about 57 s for the first six of them (175 s one after another; 2026-12-07, image 60b15fe2 compilers in a 16-CPU container, no GPU), down from 224 s (715 s) since the
kernel `.cu` files stopped including the Torch headers (their tensor checks and bindings are host `.cpp` files);
the slowest of them is the DeepSeek decode-MoE kernels (53 s). The lane's other extensions, such as `ds41_gate`
and `ds41_rotor_rope`, are not in the prebuild: each builds alone when startup first uses it, and that time is not
measured here. Every extension builds from a content-addressed source copy,
so a new image with unchanged sources reuses its build. The model file must not be rewritten in place while a server runs: its pages are the
registered Engram table.

`tools/launch_cuda_tp.py` starts each rank through `python -m tensorfold.cuda.numa_memory -- …`, which resolves the
rank's GPU through the CUDA driver (no context), restricts itself to that GPU's NUMA-node CPUs and then execs the
rank, so every host thread and every page the rank touches, from the interpreter on, stays on that node (skipped
under a sealed NUMA plan; logged and left unbound when the NVIDIA PCI topology is not observable). Ranks started by
other launchers bind in the engine right after selecting the device instead. The Engram fill reads pages that are
not yet in the page cache under a thread interleave policy, so the one shared copy splits about evenly over the
allowed nodes; pages already cached keep their placement. The interleave needs `set_mempolicy`, which Docker's
default seccomp profile allows only with `--cap-add SYS_NICE`; without it the fill keeps the default first-touch
placement. Rank 0 logs the sampled per-node split.

| Flag | DeepSeek-V4.1 SM70 |
| --- | --- |
| `--parallel N` | 1-32 concurrent streams. Requests beyond N wait in the queue. |
| `--kv-full-windows auto` | Experimental native-context RotorQuant Q4. The planner caps concurrency at the startup-funded number of full prompt-plus-reply windows. |
| `--kv-full-windows N` | As `auto`, but keeps `--parallel` lanes and funds only N concurrent full windows; the lanes share the page pool. |
| `--context N` | Admitted context per stream (default: the model's maximum). The text-only matrix at `--context 65536 --parallel 32` reported 7,775,360 tokens in the shared KV pool. |
| `--prefix-host-bytes B` | Host tier for evicted prefix points, shared across ranks (Gemma 4 SM70 sizing; `0` disables). It holds conversations beyond what the GPU slots keep. Each rank pins its whole share at startup (the `host-pin` phase of the `startup (...)` line, after a `--kv-persist-dir` restore and before graph capture), in power-of-two chunks of at least 256 MiB that double the pinned total, the last ones as large as the remaining room allows (the same layout as before; 12 GiB/rank: 256 MiB, 256 MiB, 512 MiB, 1, 2, 4 and 4 GiB). Serving never pins: pinning on demand inline on the scheduler thread froze all serving for 2.5-44 s when eight ranks pinned a 1 GiB/rank chunk at once on 8x V100 (measured in four benchmark arms per window, against an earlier unmeasured estimate of 50-100 ms). Pinning 2 GiB/rank at startup took 6.1 s (ETP4, 8x V100); a restored image already pins its layout, so a production restart with `--kv-persist-dir` pins nothing more. Serving A/B (ETP4, B H H B, 16 GiB tier, fresh state): the sampled C6 cell's first token came 1.8-1.9 s after the request against 3.7-7.3 s before, with the 12-cell matrix unchanged (aggregate decode 0.999, 0.989-1.009; prefill 1.001). If any rank refuses a pin, every rank releases that chunk and the cap drops to what is already pinned (warned at startup). Eviction prefers whole evicted conversations over intermediate points whose chain end is still in VRAM. |
| `--prefix-pin-ttl S`, `--prefix-pin-slots N`, `--prefix-pin-fraction F` | Session pins: a finished request's kept chain is evicted last for S seconds (default 30; 0 disables), refreshed by the session's next turn (`user` / `X-Session-Id`, else the same chain). Caps: at most N pins (default half the keep slots); pinned VRAM chains within F of the KV budget; host-only pins (chain spilled to the host tier) within F of the host tier per rank (default 0.25: 4 GiB of 16 GiB per rank at `--prefix-host-bytes 137438953472`). Past a cap the least valuable pin goes: its chain's tokens x reuse/recency weight, oldest first among equals (earlier builds dropped the oldest pin and left host-only pins uncapped). Pins only reorder eviction; see [the prefix cache notes](../components/deepseek-v41-prefix-cache.md). |
| `--prefix-host-retain S`, `--prefix-host-retain-tokens T` | Off by default (`0`). A conversation's newest whole host-tier copy of T or more tokens (default 25000) used within the last S seconds is evicted only after every unretained unpinned entry, the least recently used retained one first; a spill that would not itself be retained never displaces one (it is skipped). Use is the prefix index's last use of the copy's longest point, kept across a `--kv-persist-dir` restart. Needs the host tier (refused with `--prefix-host-bytes 0`). From kered59's production (PR #86: idle 540K-token conversations lost their host copy after 12-15 minutes without it); not measured on this host. `/stats` `prefix_cache.host.retained*` and `retain_*`; see [the prefix cache notes](../components/deepseek-v41-prefix-cache.md#idle-retention-of-host-tier-conversations---prefix-host-retain). |
| `--prefix-host-shared` | Off by default. Keeps ONE copy of the host prefix tier that all eight ranks map instead of one identical pinned copy per rank, so the same host RAM holds eight times the conversations; `--prefix-host-bytes` is then that copy's size and `--kv-persist-max-bytes` bounds the whole image (rank 0 writes it). Rank 0 writes every spill; each spill and restore ends with one extra collective. Its speed is **unmeasured on this host** (production evidence is kered59's, PR #86). A persisted image written in the other mode is discarded at startup: convert a per-rank image first with `python tools/ds41_kv_image_to_shared.py DIR` (takes `DIR/.lock`; refuses while a server holds it or when the ranks' payloads differ). `/stats` `prefix_cache.host.shared` and byte keys without `_per_rank`; see [the prefix cache notes](../components/deepseek-v41-prefix-cache.md#one-copy-host-tier---prefix-host-shared). |
| `--kv-persist-dir DIR` | Off by default. On a graceful shutdown, every retained conversation prefix (VRAM chains spilled first) is written to DIR and restored into the host tier at the next startup, before graph capture. The restore requires the same checkpoint, KV writer format (`target.KV_FORMAT`, bumped only when the stored KV representation changes), KV dtype, page/snapshot geometry, TP/ETP, C2 set, Engram, and DSpark mode. The expert placement is not part of it: retained prefixes survive live rebalances and restarts on another placement, because KV computed under any placement differs only by expert reduction order (numerically equivalent, not bit-identical); older images that still name a placement restore normally. Every rank restores or none does: checksums are verified, a torn `.tmp` write is ignored, and the restored image stays on disk until a newer one is published, so a failed startup, a crash or a shutdown persist killed mid-write restores it again (it is still exact KV of its token ids, so restoring it is safe; while a persist writes, DIR holds both images). DIR is created 0700 and must be owned by the server user; files are 0600. One server at a time: rank 0 holds `DIR/.lock` (a second server pointed at DIR fails at startup instead of deleting the first one's image; images written before the lock restore unchanged), and an image that does not match is deleted, so use one directory per deployment (Gemma 4 `--tp 8` writes the same image format with its own identity). Each rank checksums its payload per 64 MiB piece (sha256) on 4 threads and moves it with direct IO where the filesystem supports it (bypassing the page cache); the restore pins the next host-tier chunk while the pinned ones read; on btrfs the image directory is marked no-copy-on-write (no filesystem checksums or compression, which KV does not need: the image's sha256 digests cover every byte). Token ids are stored as int32 in `ids.bin` beside `meta.json`. Images written in the previous format (one payload digest, ids inline in `meta.json`) still restore. With the previous format, writing measured 87-111 s for 11.1 GiB/rank (64-108 s over 12 earlier shutdowns; spill from VRAM included, all ranks writing), about 100 MiB/s per rank at worst; the launcher keeps that rate until the new path is measured on the 8x V100 host. `tools/launch_cuda_tp.py` waits drain + 15 s + persist for its ranks, persist = 30 s + 1.25 x the image bound per rank / 100 MiB/s (the bound: `--kv-persist-max-bytes`, at most `--prefix-host-bytes` / 8; unset tier: 8 GiB), and logs the total at startup (`launcher: shutdown grace`). `docker stop -t` must exceed it: with the default 45 s drain, a 16 GiB/rank tier (`--prefix-host-bytes 137438953472`) gives 295 s (use `-t 305`), the default 64 GiB tier 192 s (`-t 203`). This is user-authorized conversation KV, not a disk cache of prepared weights or graphs. |
| `--kv-persist-max-bytes B` | Per-rank bound for that image: whole conversations first, then live before stale, each most recently used first (the longest point's last use, recorded in the image so it survives restarts; ties by value). The default is the host tier's capacity, which holds every entry, so the order matters only below it. |
| `--kv-dtype rotorquant-iso64-norm4-h64` | RotorQuant for the attention's latents, one row for shared K and V: 4-bit codes for the compressed ones in the page pool (272 bytes a row), 8-bit codes for the sliding window's last 128 rows (528 bytes; see [the window's rows](#the-sliding-windows-rows)). The learned index rows retain their separate format. |
| `--kv-dtype fp8-window+fp4-compressed` | DeepSeek's native cache path uses FP8-quantized sliding-window values and packed FP4 compressed attention latents. The historical `bf16` value selects this same path. |
| `--yarn-factor F` | Overrides the checkpoint's static YaRN factor on compressed layers. Window-only layers retain plain RoPE. |
| `--queue-timeout-s S` | Bounds the queue wait (503 after). |
| `--no-graphs` | Eager decode, for A/B checks only. |
| `--vision` | Image input (needs `mmproj_file` and `vision_bias_file` in `config.json`; see "Image input"). |

The 128K text profile uses `--kv-dtype rotorquant-iso64-norm4-h64 --context 131072` with the
checkpoint's native YaRN factor. With CUDA graphs enabled and the standard prompt chunk size,
ETP4 H64 text with an admitted context of at most 128K reserves 2.5 GiB on each GPU for prompt work.
Every other profile (ETP4 with vision or a 1M context, ETP2, ETP1) uses a prompt reserve per ETP degree: 1,824 MiB at ETP4, 1,984 MiB at ETP2 and 2,208 MiB at ETP1.
The KV allocator budgets for decode graphs and uses the available memory on the tightest GPU
to size the shared pool. `/v1/stats` reports the effective codec, YaRN factor, and KV budget.

### Attention FP8 grouping

DeepSeek applies E4M3 FP8 quantization with one power-of-two UE8M0 scale per
32 channels to the input of every projection with FP8 or FP4 weights, and at two
more boundaries, the only ones where this lane does so. The model-native sliding-window path quantizes
the full row after RoPE, including the rotary tail. The attention output is
quantized after inverse RoPE, before the first output projection. The projections' own inputs stay
FP16 here, except that the routed experts take INT8 with one scale per 32 channels in forwards of
fewer than 128 rows. The boundaries follow the [official 1017 inference reference](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/model.py).
The V100 provider simulates them in FP16 with software conversions. The
reference uses BF16 around these operations.

H64 cold prefill uses the same grouping when it computes an FP8 window
operand. The H64 ring and main cache encode their RotorQuant formats
directly. Learned index rows and compressed latent encoding retain their
existing paths. Full-model throughput and quality of the grouping correction
remain to be verified.

### The sliding window's rows

With `--kv-dtype rotorquant-iso64-norm4-h64` every layer keeps the last 128 rows of a request at 8 bits a value; until
2026-12-24 they had the pages' 4-bit format. DeepSeek keeps the window in FP8.

| | pages | window |
|---|---|---|
| basis, groups | Iso64 (H64), 64 values | the same |
| code | 4 bits, one of 16 centroids | 8 bits, two's complement, evenly spaced |
| scale of a group, FP16 | its RMS | its largest magnitude / 127, rounded up: no code passes 127, nothing is clamped |
| bytes a row of 512 values | 272 | 528 |
| noise power on Gaussian rows, relative | 8.9e-3 | 3.5e-5 |

Decode rounds and prompts encode the window with the same function (`encode_window` in `ds41_row_ops.cuh`), so equal values
give equal rows.

A request's rings take 2.70 MB on each GPU instead of 1.39, 89 MB instead of 46 for 33 of them, and a kept prefix point's copy of
them 50 pool pages instead of 26, which is 1.3 MB more in GPU memory or in the host tier. The KV budget counts both. An
image that `--kv-persist-dir` saved with 4-bit windows does not match (`target.KV_FORMAT` 2): the first start deletes it and
begins with an empty prefix cache.

Measured on 2026-12-24, 8-bit against 4-bit windows (the measurements elsewhere in this recipe have 4-bit windows):

* **Quality.** 169,390 tokens of replies forced in decode rounds: loss -0.0012 [-0.0022, -0.0002] nats per token (95%
  interval over documents), perplexity 5.904 to 5.897. The distance to DeepSeek's reference code with the same weights (KL of
  its 32 likeliest tokens, six documents, 2,785 tokens) falls from 0.0160 to 0.0132, 0.0028 less (two standard errors
  0.0009); the native cache formats give 0.0120 and that code against itself with other rounding 0.012 to 0.013.
* **Speed.** Four servers in the order 4, 8, 8, 4 bits, eight V100s at 200 W, 1,048,576-token context, ETP4, 8K prompts, greedy
  and sampled. Prompts alone: the same (4,900 to 5,200 tokens/s at 4K, 5,300 to 5,400 at 30K and 90K). Rounds, two standard
  errors in brackets:

  | | 2 streams | 4 | 6 | 8 | 12 | all |
  |---|---|---|---|---|---|---|
  | time of a round | +0.87% (0.58) | -0.51% (0.13) | +0.26% (0.35) | -1.47% (0.82) | -0.01% (0.31) | -0.18% (0.41) |
* **Memory.** The KV pool at 16 slots is 161,045 pages instead of 161,940 (-0.55%).

### Experimental native-context window funding

Use `--kv-dtype rotorquant-iso64-norm4-h64 --kv-full-windows auto` for TP8
serving at the checkpoint's native context with native YaRN and decode graphs.
Add `--vision` with the [vision artifacts](#image-input---vision) to serve images.
The option works with ETP1/2/4 and honors the existing expert balancing opt-out.
`--parallel N` caps the search, including `--parallel 1`. The ceiling is 32 when
no numeric limit is supplied. The automatic keep-slot default uses the
selected lane count. Leave the compact 128K-only W576 and SP FP32 experiments
unset when launching this profile.

`--kv-full-windows N` (N up to `--parallel`) keeps every `--parallel` lane and
guarantees only N concurrent full windows (policy `deepseek-shared-windows-v1`).
Each request reserves prompt + `max_tokens` pages when it is admitted, evicting
cached prefixes as needed; a request that does not fit waits, first in line,
until running requests finish, so a running stream never runs out of pages.
Lanes cost fixed memory (rings, draft state and decode graphs per bucket), so
more lanes leave a smaller pool. Clients should send a realistic `max_tokens`,
since it is reserved in full; `/stats` `kv` and each reply's `usage.kv` report
the pool, reservations and the largest request that fits now.

The planner uses the minimum free device bytes across the eight ranks after
loading the model, enabled vision tower and drafter, and persistent expert
workspace. For each lane count it charges
the window rings, the generic allowance for that count's actual graph keys,
and the per-ETP prompt reserve. The resulting shared pool must fund
every selected full-context window and page-rounded stable prefix snapshots.
Startup fails if it cannot fund one window or the actual capture violates its
allowance. The pool does not prefill each lane's history at startup. Retained
idle KV rows remain reclaimable and transient prefix copies still require
room in the same pool.

Check the effective lane count in `limits.lanes` and the budget in
`capacity_plan` from `/v1/stats`. The option leaves the context unchanged.
Without it, the existing shared-pool serving and diagnostic behavior applies.

The tested ETP4 profile uses `--context 1048576 --parallel 32` with
`--kv-full-windows auto`, `--temperature 0`, `--no-drafts`, and RotorQuant Q4. On eight 32 GiB V100s
at 185 W per GPU, source `20862048` selected nine lanes and reported
9,843,328 shared KV tokens. A private engine test reserved nine full windows,
materialized one history through the last context position, and verified
that eight peers advanced during a late prefill pause. The live API advertised
1,048,576 tokens, tokenized a 140,004-token prompt, and passed short greedy
generation and streaming checks. Full-length HTTP generation, a live expert
placement at 1M, and long-context quality and throughput remain unmeasured.

Long prefill bounds the per-head index score allocation by splitting the key
range. The combined score plane still covers the whole range so hierarchical
candidate selection and Top-K ordering use the same inputs.

### Experimental DSpark at native context

On the full-window RotorQuant Q4 profile at TP8/ETP4, replace `--no-drafts`
with `--draft-method dspark --drafter /models/ds41-dspark-1017 --mtp-drafts 5`
(or omit `--mtp-drafts`). `--drafter` names either a local FT bundle directory
(`official` and `ft`, as the 1017 bundle) or a llama.cpp DSpark GGUF file, such as
AtomicChat's `DeepSeek-V4.1-Flash-1214-DSpark.gguf`
([The model](#the-model)). Greedy and positive-temperature requests both draft. Launch
with `--temperature 1.0 --top-p 0.95` to serve omitted-temperature requests
with the reported coding-agent settings. Check the funded lane count and the
deepest configured depth in `/v1/stats`.

Draft streams verify in one vector of up to twelve streams, whose verify rows the
streams share by the drafter's confidence ([Rows by confidence](../records/deepseek-v41-v100-diary.md#rows-by-confidence-2026-12-22)):
every stream drafts 5 tokens, and the likeliest drafts take the 6 to 40 rows of
the vector's width. In vectors of up to four streams, a reply that repeats its own
request's text drafts up to 15 tokens from it. `--mtp-drafts` accepts only 5. Rounds
run ordinarily from 13 admitted requests, and from six while a prompt fills long (fill bypass
width 6, see [Drafting beside a long
prompt](../records/deepseek-v41-v100-diary.md#drafting-beside-a-long-prompt-2026-12-22)); otherwise foreground streams
take the vector first, then streams whose draft window is current. Each vector width
is captured at the context and at the index classes below it: 32,768 positions, and up to four
streams also 131,072 and 262,144 ([Verify graphs per index class](../records/deepseek-v41-v100-diary.md#verify-graphs-per-index-class-2026-12-04)). The
full-window plan funds the captures before it sizes the KV pool; with fewer funded
lanes than twelve the table is cut to them. The table is the code default since
2026-12-22; the experiment variables below override it. Rank 0's startup log prints
the effective rows and widths. The table was measured at ETP4; at ETP2 and ETP1 it
has not been run.

For fixed-depth calibration, replace `--mtp-drafts 5` with
`--dspark-fixed-depth N` for `N` from 1 through 5. The verifier funds up to five
streams per vector and limits the vector to 12 target rows, including one
anchor per stream (the former default table `5,4,3,2,1`; the built-in stream-count
values were not measured here, so fixed depth keeps that bucket and has no bypass
width unless the experiment variables below set them). Excess streams decode ordinarily in that turn. For the
D0 control, omit `--dspark-fixed-depth`, `--drafter`, and `--mtp-drafts` and
use `--no-drafts`. The fixed-depth settings are experimental.

The bypass width (built in: 13; the private `TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH=N` override, 1–32)
switches to ordinary scheduling at `N` admitted requests, counting
prompt fills and decoding requests whose clients are still present. At the
threshold it uses the ordinary prefill/decode scheduler, including graph
run-ahead where eligible. Below the threshold it uses the configured DSpark
depth policy. The drafter and its memory remain resident. Test runs can check
`dspark.bypass_width`, `dspark.bypass_rounds` and
`dspark.verify_rounds_by_active` in `/v1/stats`. See the [verified W8 profile](../records/deepseek-v41-v100-diary.md#verified-16-lane-w8-profile)
for the measured width-eight configuration.
The fill bypass width (built in: 6; `TENSORFOLD_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH=N`, 1–32) sets the
threshold that applies during a long fill: while a prompt chunk is paused across scheduler turns,
or while a prompt has more than one 8192-row chunk left. A prompt chunk that runs within one turn (such as a short
tool-result tail on a cached prefix) uses the steady threshold. Background prompts beside a foreground stream count
toward neither threshold: their few short groups leave the drafted rounds as they are. `/v1/stats` reports it as
`dspark.fill_bypass_width`. Each variable here overrides only its own value and is read once at startup, and every
rank must agree on them. Under `--dspark-fixed-depth`, which verifies one depth in vectors of up to five streams and
12 rows and has no built-in bypass, the fill width requires the bypass setting and defaults to the same width.

The row table (`DRAFT_ROWS`; `TENSORFOLD_DS41_EXPERIMENT_DRAFT_ROWS=r1,r2,...`) shares a vector's verify rows among its
streams. Built in: `6/16@.13,8/12@.26,8/14/16@.24,16,16/24@.32,24,24/32@.34,16/24/32@.42,32,32,32,40`
([Rows by confidence](../records/deepseek-v41-v100-diary.md#rows-by-confidence-2026-12-22)). It lists 1-16 row counts, for a vector of `w` streams from
`w + 1` to `6w`, anchors included; its length is the verify bucket, cut to the funded lanes. Every stream drafts five
tokens, the checkpoint's confidence head scores them, and the drafts likeliest to be kept (the product of the
confidences up to each) take the rows. A listed `6w` verifies every draft. Neither the table nor `COPY_DEPTH` combines
with `--dspark-fixed-depth`.

An entry may be a menu, `r/s/t@p`: 2 to 8 ascending row counts, at most 32 (the graph nodes that hold them cannot run
the NCCL calls of wider frames), and a price `p` below 1 with up to four decimals. Each round the device runs the count
whose drafts add the most expected tokens, by the same confidences, after `p` tokens are taken off for every draft row.
The price stands for the tokens the vector would have kept in the time one more row takes.

Copied drafts (`COPY_DEPTH`, built in: 15; `TENSORFOLD_DS41_EXPERIMENT_COPY_DEPTH=N`, 0 for none or 6-15) let a reply
that repeats earlier text of its own request copy it. A host thread indexes the prompt at admission; where the last 8
tokens of a stream occurred before in its prompt or reply, the host stages the 128 tokens that followed them there on
every rank, before the next verify frame. In a vector of up to four streams, a stream whose five DSpark drafts all agree
with its staged tokens then drafts on from them, up to N drafts in all. Each copied draft counts as kept with a chance
of 0.924 given the one before it, and is ranked for the vector's rows like the others. The target still chooses every
token, and a stale or wrong copy costs only the rows it takes. A menu may list a count that only copies can fill, at most
`(N + 1) w` and 32 (built in: the 16 of one stream); the width is then captured without that count too, and vectors with
nothing staged run that graph.

Every row count of a width is a captured forward, at the context and at each of the width's index classes below it; all share
one memory pool. The verify-capture allowance, which the KV pool funds, is 16 MiB per captured forward and 632 MiB for the pool,
the margin of cold prefills and the first 18 forwards at the 131,072 and 262,144 classes: 1,304 MiB for the built-in table and a
context above 32,768.

The `dspark.verify_rounds_by_active` counters count committed verification
rounds by the number of streams in the vector. `dspark.accepted_by_active`
lists, for each vector width, how many streams kept exactly k of their drafts
(k = 0 up to that width's most drafts). Greedy structured output and strict tool
calls apply the reply grammar to the target's verification rows.
Draft health counters accumulate over the server's lifetime:
`dspark.admitted_full`, `dspark.admitted_partial_window`, and
`dspark.admitted_undrafted` count requests by how they started drafting
(undrafted: a request-level blocker such as penalties or unsupported sampling).
`dspark.ordinary_lane_rounds` counts the decode lanes of drafting requests that
ran ordinary rounds, from a bypass or a full verify vector.
`dspark.window_restarts` counts the draft windows restarted after ordinary
rounds or at admission. If ordinary lane rounds climb with only two to five
requests admitted, the drafting cutoff or fill scheduling is turning drafting
off. Compare against the agent-session replay in
[benchmarking](../benchmarking.md#agent-session-replay).

Ordinary decode writes no draft ring rows, so a stream that drafts again after
ordinary rounds restarts its window at its anchor. Its first proposals see
only the query rows, and the window refills as each verification inserts its
rows. This changes proposal quality only: verification still decides every
emitted token. Background requests draft too. A yielded background request
replays with target-only decoding and must reproduce the tokens it already
sent. Verify-row and decode-row logits are not bit-identical, and the replay
runs in another batch, so a replay that differs at a near tie ends the request
with an error instead of sending a divergent reply (see
[reproducibility](../api.md#reproducibility-on-deepseek-v41-cuda)). Image requests draft as well.
When a prompt's last 128 positions include image span rows, the drafter's
window holds their layer 37-39 taps like text rows. These policies (the depth
schedule, drafting with more than one vector of streams, restarted windows,
background and image drafting) replaced an older one: depth 3 for up to three
streams, and ordinary decode for every stream above three. Since then the rows
of a round, the bypass at 13 streams and drafting beside a prompt were measured
on eight GPUs ([Rows by confidence](../records/deepseek-v41-v100-diary.md#rows-by-confidence-2026-12-22),
[Drafting beside a long prompt](../records/deepseek-v41-v100-diary.md#drafting-beside-a-long-prompt-2026-12-22)).

Sampled verification is coupled to serial decoding. Each verification row
draws the target's own keyed token, using the serial sampler's seed, position
and token key, and a proposal survives only if it equals its parent row's
draw. Every emitted token is therefore the target's own keyed draw from its
verify row, so drafting adds no drafter bias to the reply's distribution, and
a proposal survives with probability equal to its target probability. Given
identical logits the draw equals target-only decoding's; verify rows are
computed in multi-row frames, so their logits are not bit-identical to decode
rows', and a drafted reply can differ from the undrafted one at a near tie. For sampled
streams the drafter's Markov steps add the target's keyed Gumbel noise at each
draft position, so its proposals follow the same random draw where the two
distributions agree. Greedy proposals are unchanged.

Positive-temperature streams with top-k off and no grammar, penalties,
probability output or forced reply draw on the GPU in decode graph rounds and
DSpark verification rows; in verification rows a grammar's streams do too. Each rank keeps its vocabulary shard. Fused Triton
kernels apply the host sampler's rule exactly: fixed-point masses, an exact
top-p boundary from a four-pass radix select with tied scores taken in token
order (skipped when no row has a top-p cut, as with top-p 1.0), min-p, then
the keyed Gumbel draw. GPU tests compare every draw with
the host sampler, including ties, masked rows and eight simulated ranks. Those
streams keep run-ahead decoding. With top-k off, a reply's first token and the decode
rounds' rows that a grammar, a penalty or probability output needs in full draw the
same way on rank 0's GPU. Top-k policies, and a top-p too small for the device's exact arithmetic
(below about 2^-51), keep the host sampler.

`tests/cuda/deepseek_v41/test_dspark_fused.py` compares the DSpark head with the independent pure-torch oracle
(`dspark_reference.py`) on one serving-layout rank. This exposes kernel drift that only lowers acceptance and leaves the
emitted tokens' distribution unchanged. Each head stage runs on the oracle's input state for that stage, and the test
bounds the stage outputs and the next pre-mix of rows whose routed experts match. End-to-end rows are not compared: FP8
code crossings and near-tied routes make the three-stage function discontinuous. When only the summation order changes,
the oracle differs from itself by up to 0.1 relative L2 per row, and by up to 1.34 on a route flip.

A reply grammar such as strict tool calling constrains nothing until the reply
reaches it. While a stream's grammar is idle, for example during thinking, the
stream uses the device greedy packet or keyed draw.

DSpark verification keeps running ahead of the host whether a grammar is idle or
active. Rank 0 computes the masks of the rows a grammar constrains, and every GPU
applies its own vocabulary part of them to its own logits before the devices choose
and accept tokens. A frame posts the drafts it verifies to host memory
as it starts, so the masks are computed beside its forward. A drafted token that starts
the grammar (the thinking close or the tool-call opener) has the rows after it masked
in the same frame. Only policies the devices cannot draw (top-k, a top-p too small
for the device's exact arithmetic) still gather a stream's full verification rows
on rank 0, and a round with such a stream does not run ahead. Decode rounds without
drafts still draw a constrained row on rank 0.

With masks applied this way, rounds under a strict JSON schema became 16-22% shorter at
1 to 4 streams ([Fuller launches, and masks beside the forward](../records/deepseek-v41-v100-diary.md#fuller-launches-and-masks-beside-the-forward-2026-12-23)).
Two earlier steps were measured, too: running ahead under an idle grammar alone
([measured](../records/deepseek-v41-v100-diary.md#index-scores-on-the-tensor-cores-2026-12-21)), and, on 2026-11-28, drawing
an idle grammar's rows on every GPU and its constrained rows on rank 0's. On eight
V100s that step raised a short strict-tool request from 30.7 to 112.5 tok/s and a
3,488-token strict `write_file` call from 50.4 to 99.7 tok/s with the same tokens.

Decode index layers 24–36 rank their top 512 among layer 20's 2,048
candidate blocks. They now score only those blocks' 16,384 slots instead of
every visible key, so their work no longer grows with context. The selections
equal the old full-row scoring followed by compaction. Single decode rows
(requests that do not draft) use the position-sharded indexer, as verification
rows do.

At C1 on the native-context profile (eight V100s at 185 W, image `67b43e682057`,
`--temperature 1.0 --top-p 1.0`, frozen long-context plan from the
`plan-ds41-v1` corpus, 256 output tokens, thinking off), source `5fbf31e4`
against base `a53132cb` measured the following median decode tok/s per
request. Drafted replies were byte-identical to the base at every length.
Single-row rows are exact prefix-cache repeats, which do not draft.

| Context | 4K | 16K | 64K | 128K | 256K | 512K | 768K | 1M |
|---|---|---|---|---|---|---|---|---|
| DSpark, base | 83.8 | 84.9 | 88.0 | 86.1 | 69.9 | 59.5 | 68.7 | 64.7 |
| DSpark, `5fbf31e4` | 85.0 | 85.8 | 90.9 | 88.6 | 75.2 | 67.1 | 79.8 | 77.7 |
| Single row, `5fbf31e4` | 71.2 | 67.5 | 67.3 | 65.9 | 65.8 | 64.4 | 63.3 | 62.0 |

Verification rounds took 27.7 to 32.7 ms from 4K to 1M, against 28.4 to
39.2 ms at the base. Single rows at the base measured 64.6 tok/s at 4K and
50.6 at 512K. Draft acceptance varies with the prompt, so compare within a
column. These are one-session C1 measurements; concurrency cells are covered
by the 10-cell matrix below, whose paths only gained the bitwise-equal
candidate scoring.

On eight V100s at 185 W with the native-context profile above (image
`67b43e682057`, seven funded 1,048,576-token lanes), the 10-cell sampled matrix
compared source `bef83f5b` with base `24424648` at `--temperature 1.0 --top-p
0.95`. The run used a frozen sampled plan from the `plan-ds41-v1` corpus and
template, 512 output tokens and A B B A server sessions with one repeat each.
Median decode per request rose 58% at C1 4K and 65% at C1 16K, and 10–13% in
every 4K cell from C8 to C32. Aggregate decode rose in every cell, with a
geometric mean of 1.155. Prefill rose up to 9.6% with no cell regressing.
The 16K cells from C16 to C32 queue behind the seven lanes. There, median decode
per request fell 7–10% and C32 was a significant regression. In the same cells
makespan fell about 3%, total throughput and aggregate decode rose 3–6%, median
TTFT fell 3–8%, and the p99 token gap stayed near 175 ms. Decode rounds were 14%
shorter, and the unchanged prefill pacing gave that time to queued prompts. The
project accepted this tradeoff. Source `a53132cb` adds review fixes that do not
change these paths. Its greedy screen measured 103.0 and 38.0 tok/s at C1 and
C8 4K against 103.9 and 26.0 at the base, whose C8 greedy streams idled behind
the three-stream verify vector.

On the eight-V100 native-context profile, three matched foreground strict-tool
requests overlapping a 640-token background reply drafted zero proposals at
`57794eac` and 165–168 each at `a81495cf`. The foreground median rose from
53.85 to 82.20 tok/s with identical tool names and argument strings. The
background median fell from 47.79 to 43.67 tok/s, and the time from submitting
the foreground request until both finished rose from 13.37 to 14.59 s. The
solo smoke test was about 131–132 tok/s in both arms. All four requests in
a concurrent foreground test drafted. These are scoped mixed-workload checks.

Set `TENSORFOLD_DS41_DRAFT_TRACE=1` to include DSpark admission reasons in
completed-request logs, including on a target-only deployment. The trace
records eligibility labels without recording prompt or tool content.
When a D3 stream falls back after admission the log also records ordinary
decoding (`ordinary_decode`), a partial draft window after a cached resume
(`partial_window`), or a lack of draft room (`insufficient_draft_room`). A one-token prompt chunk can supply its draft tap through the eager
forward instead of losing the draft seed.

On the eight-V100 native-context profile at source `9a23665e`, the
8,193-token singleton-tail reproducer accepted 36 proposals and matched all
48 target-only output tokens. The exact-cache repeat drafted zero. A cold
189,326-token greedy request with thinking and an ordinary tool declaration
accepted 32 of 48 proposals. This exercises those paths, with no claim of
production throughput or general output equivalence.

The production admission trace found a grammar on six consecutive zero-draft
requests at 217K–220K context. With grammar-aware verification at `57794eac`,
four synthetic greedy strict-tool pairs on the same host and profile produced
identical tool names and argument strings. Decode was 127.16–130.29 tok/s
with DSpark and 60.23–60.96 tok/s without it across three 9.5K–9.7K cases.
The 216,482-token pair decoded at 118.61 and 47.96 tok/s, respectively,
with about 54.4 s of prefill in both runs. Two pairs differed in reasoning
tokens, including the long pair. These checks establish tool-call parity
for the fixtures only. Live throughput and broader output quality are
separate checks.

An early check, before drafting was widened to 12 streams: on eight V100s at 185 W, a
controlled short-prompt run verified D3 work at one, two and three active requests and
ordinary decode at four. Draft
residency and graph captures reduced funded 1,048,576-token lanes from nine
to seven. A fixed-prefix comparison found that the four-row verifier and
ordinary decode could select different greedy tokens. Full-length D3
validation and paired perplexity and 8K throughput measurements are pending.

### Experimental decode graph memory allowance

The integrated candidate reserves 1,536 MiB per GPU for the exact ordered
48-key catalogue in the full compact ETP4 text profile. It uses 32 lanes,
128K admission, 8,192-row prompt chunks, native YaRN 16 and default kept
slots. Request the 16 GiB host prefix tier explicitly so all ranks agree
on 2 GiB each and any pin refusal aborts startup. The prompt reserve
stays at 2.5 GiB per GPU.

```sh
python tools/launch_cuda_tp.py --gpus 0,1,2,3,4,5,6,7 -- /models/ds41-tf --backend cuda \
  --name deepseek-v4.1-flash --parallel 32 --context 131072 --prefix-host-bytes 17179869184 \
  --kv-dtype rotorquant-iso64-norm4-h64 --expert-tensor-parallel-size 4 \
  --expert-balance-state /state/expert-balance.json --port 8000
```

`shape_keys` in `src/tensorfold/families/deepseek_v4/cuda/graphs.py` owns
the capture catalogue. Pool sizing deducts the allowance before startup
and uses it to check actual graph memory after startup capture (and after
the recapture that only the experimental W576 combine still makes at a live
placement). Other captured profiles use `GRAPH_BYTES` plus
`GRAPH_EACH_BYTES` for each capture. The generic allowance also applies
when the keys change or move to a different order, including changes that
keep 48 captures.

The standalone `f9606970` pressure run observed 11,554,240 KV tokens
with all 48 graphs. The `dcce7d0c` live ETP4 transition passed at the
generic 2,048 MiB allowance with a measured pool of 10,922,624 tokens.
The integrated candidate's capacity, live placement and performance
remain to be measured.

To expand or replace captures, requalify `H64_128K_GRAPH_KEYS` and
`H64_128K_GRAPH_BYTES` in `src/tensorfold/families/deepseek_v4/cuda/engine.py`.
Record CUDA driver free bytes and allocator allocated and reserved bytes
on all eight ranks through startup, capture and a live placement's bank
transfer. Verify the actual KV pool and worst-rank memory
during late 128K prefill overlapping decode and during full scoring.
Keep the prompt reserve separate. Before selecting a new allowance, recheck
paired teacher-forced perplexity and measure throughput on the
[8K production matrix through C16](../benchmarking.md#deepseek-v41-production-matrix).

## Routed expert placement

`--expert-placement PLAN` loads a version 1 JSON placement at startup on TP8
with ETP1, ETP2, or ETP4. Each layer lists all 384 logical expert IDs exactly
once in physical slot order. Each consecutive group of 48, 96, or 192 IDs
belongs to one expert-parallel group for ETP1, ETP2, or ETP4, respectively.
The ranks in a group keep their original tensor-parallel cuts of those experts.
With live balancing at ETP4, a group also holds copies of the other group's two
busiest experts of each layer ([second copies](../records/deepseek-v41-v100-diary.md#a-second-copy-of-the-busiest-experts-2026-12-23)),
which no plan names.

The plan carries `version`, `checkpoint`, `etp`, and `placement` fields.
`checkpoint` binds the local GGUF files and model configuration. Rank 0 reads
the plan once and every rank verifies the same plan before loading weights or
capturing graphs. Configured placement starts with a fresh worker process and
fresh KV state. Native qualification is pending for this development option.

Live expert balancing samples executed routed experts in prefill and decode
separately. Decode samples come from ordinary decode rounds and from DSpark
verify frames: a sampled verify frame counts every row it verifies (each lane's
anchor and drafts, rejected drafts included, since they ran), never its padding
lanes. Builds before this one sampled no verify frame, so a DSpark server's
decode history held only ordinary rounds (bypass widths, undrafted requests),
none at all when every round drafted. A sampled forward adds relaxed atomic
increments to device counters inside its own kernels; a verify frame's sample
flag rides the upload the frame already makes (no extra copy or launch). About
once a minute the counters are copied device-to-device on the serving stream
(about 240 KiB, never reset) and land in host memory on a private copy stream;
the history update, placement planning and file writes run on a worker thread in
row-sized steps that each release the GIL, so a scheduler thread waiting for it
waits about one row's work (well under a millisecond) rather than the
interpreter's 5 ms switch interval. The history decays with the number of
observed routes. The development defaults sample one in 64 forwards on average
and use 262,144 observed routes per phase and layer as the half-life. Use the corresponding
`--expert-balance-sample-every` and `--expert-balance-half-life` options for
controlled qualification. Startup warm-up and graph padding are excluded.
Proposals use one objective per layer: each phase's load is normalized, then
decode is weighted three times prefill (`DECODE_WEIGHT`), because a layer has a
single expert layout and decode (ordinary rounds and DSpark verification) is
where an overloaded EP group stalls every active stream. The planner makes greedy
cross-group swaps and moves a layer only when its busiest group falls by at
least 2% of the mean group load (`MIN_GAIN`), so sampling noise does not swap
experts back and forth. A proposal needs at least one half-life of routes
(prefill plus decode, in the least observed layer) since the last committed
placement, and at least one hour of wall time since that commit. (Layers 20 to 39
route only some rows of a prompt since 2026-12-24, so the count grows more slowly
than the tokens served.) Both counts
persist in the sidecar, so restarts never reset them; version 1 and 2 sidecars
count all saved routes toward the first proposal. When a proposal is eligible,
the scheduler applies it in the running server: new admissions wait, the next
round finishes the work in flight without starting any (the decode batch or
DSpark vector in flight is collected and delivered, part-run prompt chunks,
at most three, complete), the placement applies, and the running requests continue from where
they paused (their KV and DSpark state do not depend on the placement). Earlier
builds waited for every running request to finish first (126 s in one
production rebalance, 113 s of it waiting). The apply keeps the decode and
DSpark verify graphs: with live balancing every layer loads a route map,
canonical slots included, and the apply rewrites the expert banks, the second
copies and those maps in place, where the captures read them. Only the experimental W576 combine still
recaptures (about 9 s), when an expert enters or leaves its canonical group. The
commit log line gives the hold and move times, and the recapture time if there
was one. Builds before this one also recaptured when a group's slots became or
ceased to be canonical. On 8x V100 (developer trigger below, such a build),
holds were 9.5-11.0 s with a recapture (move 0.1-0.2 s, recapture about 9 s) and
0.1-2.2 s with the graphs kept; 1-2 live requests resumed each time, agent
replays through the fences had no errors, and greedy replies with kept graphs
matched a fresh capture on the same placement in 24 of 24 uncached prompts. With
the maps on every layer (2026-12-22, image of `98bd390b`, same trigger, four
streams at 8K context), three placements held admissions for 0.2, 0.1 and 0.1 s
with the graphs kept; all four streams resumed and the longest gap between a
stream's tokens was 123 ms. Those were swaps of one expert pair each. The maps on
every layer cost no decode time from a saved placement (the 8K rows of
[the window](../records/deepseek-v41-v100-diary.md#index-scores-on-the-tensor-cores-2026-12-21)). A
developer test arm can trigger rebalances with
`TENSORFOLD_DS41_TEST_EXPERT_REBALANCES=N` (a fixed layer-0 swap about once a
minute under load until epoch N; it commits test placements, so give it a
scratch `--expert-balance-state`). `/stats` reports `expert_balance`: history state (open, closed or poisoned), epoch, gate progress, prefill,
decode and objective imbalance (busiest group over the mean, per-layer mean and
worst) and proposal, commit, refusal and startup commit counts.

The sidecar is `expert-balance.json` in the model directory. Route loads and
exposures do not depend on the expert tensor-parallel degree, so one file
holds them for every ETP of a checkpoint, geometry and half-life, and keeps
each ETP's committed placement, epoch and gate (routes and time since its
last commit) separately. Changing ETP keeps the route history and returns to
that ETP's own placement. The file is refused if its checkpoint, geometry or
half-life differs. For a read-only model mount, use
`--expert-balance-state FILE` with a writable directory for the sidecar.
In a container, mount that directory on a persistent volume so atomic file
replacement and restart recovery use the same storage.

At startup, rank 0 opens the sidecar before the workers load the expert
weights or capture graphs. If the saved history has at least one half-life
of routes (prefill plus decode, in the least observed layer), it plans a
placement from those routes starting at this ETP's committed placement, with
the same 2% `MIN_GAIN` per layer. A changed placement is committed as the
next epoch, logged and counted in `/stats` (`startup_committed`), and the
weights load directly in it, so no live transfer is needed. The startup plan
ignores the hour and routes-since-commit gates, which pay for live moves, and
restarts them for the next live proposal.

Earlier releases wrote one `expert-balance-etpN.json` per ETP (versions 1 to
3). Such a file at the configured path is migrated in place; earlier
releases cannot read version 4, so keep a copy of the file to roll back. When the
configured `expert-balance.json` does not exist, its siblings
`expert-balance-etp1.json`, `-etp2.json` and `-etp4.json` in the same
directory are imported: the one with the most route exposures supplies the
route history, and each keeps its placement, epoch and commit time under its
ETP. A sibling already migrated in place is imported too; an ETP entry found
in several siblings comes from the route source, else from that ETP's own
sibling. An imported placement whose sibling did not supply the route history
restarts its routes-since-commit count at the import. The legacy files are
left unchanged, and an import refuses a sibling that still has a running
writer. For a custom path `NAME.json`, the siblings are `NAME-etpN.json`.
Use `--expert-placement` to seed a new state file. For later restarts, omit
that startup option to load the committed sidecar placement. If supplied,
the explicit plan must agree with this ETP's saved placement, and startup
does not rebalance it.
Use `--no-expert-balance` to disable balancing. This also disables history
collection, loading of a saved placement and the second copies.

The scheduler holds new admissions and fences at a round boundary (above). The workers keep the cached prefixes (KV under
the old placement differs only by reduction order), move the packed expert banks, exchange the new second copies, and rebuild the enabled decode graph
catalogue only when the placement changes what it selects (above). Admission resumes after all eight ranks confirm the placement and
the new epoch is saved in the state file. A failed post-mutation transaction
retires the cohort. ETP4 completed the native transition with the generic
allowance. Validation with the 1,536 MiB allowance and performance
qualification remain pending.

## What runs

- Decode: CUDA graphs for batches 1-16, 24 and 32, captured at startup and kept across live expert
  placements. Each batch of four or more streams has
  index-score classes 8192 / 32768 / `--context`, smaller ones the context only, sized by the batch's live maximum length. Decode also uses small
  all-gathers and, on the V100 hybrid cube mesh, the hierarchical row all-reduce
  ([Hierarchical decode sums](../records/deepseek-v41-v100-diary.md#hierarchical-decode-sums-2026-12-21)): 16-byte lines up to 16 rows at ETP2 and 11 at ETP1,
  at ETP4 up to 6 rows and 128-byte lines for 7-80 (FP32 sums from 9), elsewhere an LL row all-reduce
  (up to 16 rows, 11 at ETP1 and inside DSpark verify frames), a compact
  device greedy argmax and keyed device sampling for top-k-off sampled streams (both feed run-ahead rounds; no
  radix select without a top-p cut), batched host sampling for other policies (one host wait per round), and
  one launch per stage of a layer up to 64 rows
  ([kernels](../records/deepseek-v41-v100-diary.md#one-launch-per-stage-of-a-decode-layer-2026-12-22)). Other batches below 128 rows, and ETP2 / ETP1 decode,
  use expert-major routed experts (the friend's EM3 kernels, bit-exact with the per-6-row op). From 3
  rows the shared expert runs on a forked stream beside the router and routed experts (same bits).
- DSpark: verify graphs per width at the 32,768-position class and `--context`, up to four streams also at 131,072 and
  262,144 positions, with the
  [verify rows](../records/deepseek-v41-v100-diary.md#rows-by-confidence-2026-12-22) of each width. Between replays, the rows a reply grammar constrains get
  their masks on every GPU and one fused kernel decides every lane's acceptance on the device. Its Triton kernels, the draft-row gather and the draw are compiled at startup after the
  verify captures.
- Weights: dense Q8_0 projections keep one FP16 scale word per step (21.9 MiB per GPU less), and the ratio-2
  compressor's coefficients stay BF16 (30.0 MiB less): rows 1-2 on the row grid, 3-16 on `ds41_gate`, 17-256 on
  `ds41_gate.rows`, larger chunks on cuBLAS over per-call FP32 widening (the former bits).
- Prefill: the friend's TurboMind lattice grouped GEMMs for routed experts at 128 or more rows. EM3 is faster up to
  about 320 rows, but its Q8_1 activations are less accurate, so the lattice keeps those chunks. They use TensorFold's
  exact weight decode with FP32 gate/up, which is bitwise equal to the earlier grouped op. The friend's FP16 lattice
  arithmetic was removed because it had 2.6x the operator error. Prefill also uses fused sparse attention (the
  friend's patch 181 at 8 heads per rank) and dmv13 dense GEMMs with exact FP32 Q5_K restore coefficients.
- Scheduling: decode runs during prefill in automatic layer groups under the 160 ms policy (175 ms until 2026-12-05), with half-layer prompt
  units.
- Order of prompts. A prompt chunk also pauses for other prompts, with groups of about 80 ms when nothing decodes, at
  most two of them launched ahead and at most three chunks paused at once. A paused chunk keeps its own tensors and slot,
  so the order changes no result.
  - Foreground prompts go before background ones, and within a class the prompt with the fewest tokens left goes first. A
    short message therefore passes a long prompt, in the middle of its chunk too.
  - No prompt is held forever: the prompts that shorter ones pass get one third of their class's prompt time together,
    taking turns, however many short ones keep arriving.
  - Beside a decoding foreground stream, background prompts get 10% of the wall time in 40 ms groups, with 400 ms saved
    up for a short one. While foreground prompts wait they get 10% of the prompt time.
  - Measured on 8x V100 SXM2, ETP4, DSpark drafts, sampled requests, 2026-12-24, one run each; before is one paused chunk
    at a time, whole chunks while nothing decodes, foreground prompts first:

    | Situation | Before | After |
    |---|---:|---:|
    | First token of a 100-token turn on a cached 100K chat while a 60K foreground prompt fills (4 offsets) | 0.63-1.54 s | 0.31-0.35 s |
    | The same while a 60K background prompt fills (4 offsets) | 0.63-1.48 s | 0.29-0.35 s |
    | The same with nothing else running (the chat's first such turn: 0.45 s in both) | 0.16-0.19 s | 0.17-0.19 s |
    | A 1,500-token reply beside a 90K background prompt | 61-65 tok/s, longest gap 164 ms | 184-191 tok/s, 50 ms |
    | That background prompt's first token | 18-20 s | 23-24 s |
    | 60K foreground prompt beside endless 2K prompts, two at a time | 19.5 s | 41.4 s |
    | The 2K prompts beside it, mean / longest first token | 2.1 / 2.8 s | 1.3 / 4.6 s |
    | 60K background prompt beside endless 2K foreground prompts | not begun after 17 min | 103 s |
    | A 300-token message among five 24K prompts | not measured | 0.36-0.42 s |

  - A prompt alone took 0.4-2% longer to its first token than in the former version's run of the same prompts (90K:
    0.07-0.10 s of 17-18 s, 30K: 0.05-0.07 s of 5.3-6.6 s, 4K: 14-16 ms). The former version, started again, differed
    from itself by about half as much. Within one server, groups of 80 ms and whole chunks took the same time per row.
  - Three prompts of 3K to 26K tokens gave the same log probability, to the bit, for each of their 41,997 scored tokens
    alone, together and beside a reply. Eight waves of a 30K prompt, images, a 12K and a 300-token message under live expert placements had no
    error; the lowest free memory on any GPU was 1.32 GiB in these runs (the floor is 512 MiB).
- Sequence-parallel prefill: at 1,024 forward rows and above, ranks exchange global expert IDs and their
  probabilities before translating the routes to their own expert banks. The routing correction in `1d763a3d`
  applies to text and mixed image prompts. A rank that owns a sequence shard can belong to either expert group.
- Rendering a growing conversation. With tools, or with thinking off, a prompt that ends in a user message or tool
  results is the exact start of every later prompt of its conversation. The server keeps the ids of the last 64 such
  prompts and renders and encodes only the messages after them, for `/v1/tokenize` and chat requests alike; the ids are
  those of a whole render. Edited messages, other tools or options, recalled reasoning that changed since, or several
  tool results after a reply without calls take the whole render. One CPU core of the V100 host, 2026-12-24, synthetic
  agent turns: 24 to 9 ms at 57K tokens, 78 to 23 ms at 205K, 250 to 72 ms at 705K. Conversations with images grow the
  same way.
- Prefix cache: a prompt keeps points at its first eight V4.1 message boundaries within its first 32,768 tokens
  (at least 256 tokens apart; a shared preamble such as an agent sub-session's system prompt, tools and instructions
  can be forked at its last shared message, not only at the system prompt's end), at its last three message
  boundaries, 65,536 tokens past its previous point (bounding what an edit inside a long message, or a prompt cancelled
  in one and sent again, recomputes; until 2026-12-24 at every 8,192-token chunk end, which made each chunk run
  [the decoder layers](../records/deepseek-v41-v100-diary.md#prompt-rows-of-the-decoder-layers-2026-12-24)), and at its exact end. A thinking prompt without tools also keeps a point one token before its end (one
  extra one-row forward, only when that is at least 256 tokens past its previous point): its next turn re-renders
  the generation header's `<think>` as `</think>`, so the exact end does not serve it, and it resumed at the last
  point below instead (a 20,312-token first turn's next turn resumed at 16,384, then a point, recomputing 3,927
  tokens, +1.1 s TTFT; on 8x V100 with the fix, turn 2 resumed at 20,311 and its first token came after 0.15 s instead of 1.12 s). A finished request also keeps its reply end, so a next turn whose prompt
  re-renders the generated tokens identically resumes after the reply instead of prefilling it again; otherwise
  token comparison falls back to the prompt's points. Each early message point costs one extra prompt forward
  (about 0.21 s) on a cold prefill. The newest turn's points and any point another conversation forked from are
  protected from eviction. Evicted points spill to the host tier and are restored byte-exactly. On a 13-turn agent
  session (earlier rule: message boundaries only), total time was 16.3 s cached against 81.0 s cold; the new rule
  is not yet measured on the V100 host.
- DSpark after a cached resume: the 128-row draft window needs the target's layer 37-39 hidden rows for the last
  128 positions, which neither KV pages nor prefix snapshots hold. A resume in place of a slot's own chain keeps
  the slot's draft ring (its rows below the resume point stay valid; the server tracks which positions they
  cover), so a short uncached tail, or an exact repeat served from kept logits, drafts with a full window. When
  the ring lacks those rows (a resume on another slot such as a fork or host restore, or ordinary rounds near the
  end of the previous reply), the request drafts from a window that starts at its own uncached tail (empty for an
  exact repeat) and fills as the reply drafts; the draft trace records `dspark_fallback=partial_window`. Before
  this change such requests did not draft. In production, short tails that decoded without drafts ran at 25-45
  tok/s near 390K context; with the kept ring they drafted at 83-164 tok/s. The partial-window path was measured in the
  [agent-session fix](../records/deepseek-v41-v100-diary.md#agent-session-regression-and-fix-2026-12-04): on a 175K-context sampled two-session replay
  its replies drafted at about 112 tok/s where the previous build left them undrafted at 20-23 tok/s (no undrafted
  replies of 20; 10th-percentile reply 66.1 against 24.7 tok/s), and three more visits per arm at 40K and 175K
  followed.

## Quality gate

**What a release must pass today** is in the [testing methodology](../testing-methodology.md#4-output-quality): 169,390 known tokens
forced through real decode rounds, the new version against the one in use (upper end of the 95% interval below +0.002 nats a token)
and against the first release (below +0.005). The results of each change are in its own section above. The rest of this
section records earlier checks with the served harness.

Two `tools/quality_eval` repeats on `corpus-v1.ds41` were bitwise identical to each other and to the earlier
`a7ba45a4` result. This corpus has a maximum prompt of 496 tokens, below the sharding threshold. Against the `e68d06a3` measurement
for the previous published lane, the 95% intervals for the NLL delta were [0, +0.00388] prefill and [0, +0.00112]
decode, both inside the predeclared 0.005 nats/token equivalence margin. Against the initial `p1` baseline,
prefill d was -0.00015
(CI [-0.00782, +0.00726]) and decode d was +0.00271 (CI [-0.00032, +0.00622]). Both comparisons with `p1` were
inconclusive at that margin. The known-answer check scored 9/10 with thinking off and 10/10 with thinking on.

A larger paired teacher-forced comparison used the frozen 268-document v2 corpus, tokenized with the DeepSeek
V4.1 renderer. It compared historical `fa3ca06e` with corrected `aef6e42a` on SC117, image `67b43e682057`,
`--parallel 8 --context 65536`, and the same GSQ-RCO checkpoint and tokenizer. Each continuation was capped at
64 tokens. Its first continuation token, scored by the prompt-end head, is counted under prefill. Intervals
below use document-blocked resampling and report corrected minus historical NLL, in nats/token.

| Prompt band | Prefill rows | Prefill NLL delta (95% interval) | Early decode rows | Early decode NLL delta (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| All 268 documents | 221,428 | +0.00190 [+0.00040, +0.00375] | 16,884 | +0.00040 [−0.00201, +0.00283] |
| Below 1,024 tokens | 75,129 | +0.00022 [−0.00130, +0.00172] | 14,868 | −0.00021 [−0.00276, +0.00236] |
| 1,024 tokens and above | 146,299 | +0.00276 [+0.00070, +0.00555] | 2,016 | +0.00495 [−0.00127, +0.01109] |

Overall prefill perplexity was 5.7228 in `p1` and 5.7337 in corrected source. The prefill loss is established
on the full corpus, within the overall 0.005 nats/token margin. The long-prompt interval extends above that
margin. Overall early-decode perplexity was 3.8711 and 3.8727, with the paired difference meeting the
equivalence criterion. Early decode in the long-prompt band is inconclusive. The long-prefill loss is under
investigation.

## The prompt

TensorFold renders DeepSeek-V4.1's prompts itself, by default and without a flag: `prompts_v41.py` and
`literal_prompts_v41.py`, an adaptation of the encoder that DeepSeek publishes with Flash 1214 (`encoding/encoding.py`,
SHA-256 `bd194ea0...`, bundled unmodified). The checkpoint's `chat_template.jinja` is not used; DeepSeek ships it for
reference only. The startup log names the renderer and its SHA-256; `/v1/tokenize` returns that as `chat_template_sha256`.

Against that file it follows DeepSeek's production toolkit, [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe)
0.2.0, where the two differ:

| | DeepSeek's file | TensorFold |
|---|---|---|
| A tool's definition | every key the client sent, in its order | name, description (`""` if absent), parameters (`{}` if absent), then other keys; `strict` is not shown |
| `response_format` | the whole field | the JSON schema, or `{"type": "json_object"}` |
| Text that spells `<｜deepseek_image｜>` | refused | ordinary text |
| An empty system message, thinking off or after the first | a bare `<｜System｜>` | nothing |

Both keep request text away from control tokens. Every added token of the tokenizer that a message, tool result,
argument or tool definition spells is encoded as ordinary text, whether or not this format uses it. The exception is
the assistant's own replies: `<｜ref｜>`, `<｜box｜>`, `<｜point｜>`, `<｜polygon｜>` and their closers, which the model
generates to mark places in an image, go back to it as the tokens it wrote.

`reasoning_effort` sets one number in the prompt, as in the toolkit: `low` 50, `medium`, `high` (the default) and
`xhigh` 75, `max` 100. An integer from 1 to 100 is written as it is.

These differences from the toolkit remain:

- Text that spells a control token can split into one or a few more ordinary tokens here, for example a space before it
  that is not joined to its `<`. The text is the same.
- Keys a client adds to a tool's function, other than `strict`, are shown after its parameters; the toolkit shows none.
- A `strict: true` tool's parameters are shown as the client wrote them; the toolkit writes the schema's keys in its own
  order and refuses a schema with an optional property.
- The eight image marks above are tokens in a tool call's arguments too, as in DeepSeek's file; the toolkit writes them
  there as text.
- Thinking without `tools` in the request keeps the reasoning of replies after the last user message (the tool calls of
  the current turn), as DeepSeek's file does; the toolkit drops all of it.
- The server's API has no `latest_reminder` role, and it takes images in user messages and tool results only.

`tests/fixtures/deepseek_v41/recipe_prompts.json` holds the toolkit's prompts for 20 synthetic requests, and the tests
compare against them and against DeepSeek's file. Over about 55 synthetic conversations (2026-12-23) the token IDs equal
the toolkit's apart from those differences. Rendering a synthetic tool conversation took 34-35 ms at 122K tokens (46 before)
and 148 ms at 495K (205 before), on the V100 host's CPU while it was serving.

Upgrading changes the text of every prompt with tools whose client sends `strict`, omits a description or orders a
tool's keys differently, and of every prompt with a `response_format`. Saved prefixes of those conversations no longer
match past the first such place: each recomputes its prompt once.

## Image input (`--vision`)

`--vision` serves OpenAI `image_url` content parts (data URLs; public HTTPS URLs also with `--vision-urls`) in user
messages and tool results. The model directory's `config.json` names the mmproj and the vision router bias:

```json
"mmproj_file": "/models/ds41-gsq-rco/mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf",
"vision_bias_file": "/models/ds41-gsq-rco/exp_probs_b_vl.f32"
```

- Prompts: each image part renders as one `<｜deepseek_image｜>` (id 129264) in block order, the message's parts joined
  with `\n\n`. Request text that spells the placeholder is ordinary text. Tool results sent in another order than
  their calls are put in the calls' order, each with its own images. Each placeholder
  expands to the image's span, `[START] ([IMAGE] * w + [NEWLINE]) * h + [END]`, at most 1024 tokens per image
  (upstream's resize plan, Pillow `ImageOps.pad` with grey 127). Unlike the friend's server, EXIF orientation is
  applied before the plan. Images, text and replies share the context across the submitted history.
  Remove `--vision-max-images` and `--vision-image-tokens` from DeepSeek-V4.1 CUDA launches. Request byte
  and per-source decode limits still apply.
  Pillow automatically downsizes still images that exceed 8,192 pixels on either side or 16 Mi pixels in area.
  The source may contain up to 64 Mi pixels. The server decodes one image at a time and retains the
  smaller of its oriented RGB input and final vision patches. A separate aggregate decoded-pixel cap
  does not limit the history. A request's decode work is bounded by 1 Gi source pixels across its history
  (before resizing, read from each image's header before it is decoded): about 39 s at the worst measured 36 ns per
  pixel (an 8,192 x 8,192 lossless WebP; a highly compressible PNG of that size 30 ns, lossy WebP 33 ns), Pillow
  decode and resize on the V100 host's CPU (2026-12-18); a 4,032 x 3,024 JPEG takes 0.16 s. Twenty solid 8,192 x
  8,192 PNGs are refused after 16, at 32 s. Fetching image URLs is limited to 30 s per request; decoding is not
  timed.
  This keeps the model's 1,024-token maximum per image. For large requests, the frontend retains decoded
  pixels when they occupy fewer bytes than the padded patches and materializes that frame when it is encoded.
- Repeated images. A conversation sends its images again on every turn and count. The server keeps the prepared form of
  inline images (up to 1 GiB of host memory, least recently used dropped first) and lifts their data URLs out of the
  body before the JSON parse. Parse and preparation of a request with 1,920 x 1,080 PNG screenshots of 3.2 MB, one CPU
  core of the V100 host, 2026-12-24:

  | Images in the request | Before | Now, sent again |
  |---:|---:|---:|
  | 1 | 136 ms (count 95 ms) | 5 ms |
  | 5 | 690 ms (count 490 ms) | 24 ms |

  An image is also encoded on the GPUs only while no kept prompt holds it (0.18-0.4 s each; `first_token_s` includes
  it). A request's inline images may take 64 MiB decoded from base64, and its body, like a count's, 96 MiB.
- Reasoning recall works in conversations with images too: a client that sends a reply back without its reasoning gets
  the prompt the model saw, so the next turn extends the last one instead of recomputing from that reply on.
- Tower. The mmproj ViT (32 x 1024) and 3 x 3 aligner split their projection outputs across eight ranks. Gathers
  assemble FP16 features in input order, each GEMM accumulates its full input dimension in FP32, and the residual,
  norms and RoPE stay FP32. The deployment keeps the mmproj and vision bias files stable during loading. The tower
  is loaded before the KV pool is sized and warmed at startup on the plan's 9,189-patch bound. Each rank computes
  the image span. The leader schedules groups of tower blocks as it does a prompt chunk's units, so other prompts and
  decoding streams run between them.
- Backbone: image rows replace the image token's embedding. They route their experts with the vision bias
  (`exp_probs_b_vl`), and they are dead Engram n-gram members (`valid & ~image`), as upstream does. Text-only
  steps run exactly the text model's kernels.
- Prompt cache: an image span's positions carry ids derived from the image's pixels (sha256), so a kept point is
  reused only by a prompt with the same images. Points stay at message boundaries. Prompt scoring
  (`/v1/tensorfold/score`) stays text only.

## Diagnostics (never for serving or benchmarks)

- `TENSORFOLD_DS41_ENGRAM_TRACE=FILE`: rank 0 appends each forward's Engram row ids to FILE. **It disables the decode
  graphs**, so it is for offline hit-rate analysis only.
- `TENSORFOLD_DS41_SCHED_TRACE=1`: prints the Decoder's layer-group plans and costs.
- `TENSORFOLD_DS41_SMOKE_LAYERS=N`: loads only the first N layers (N=1 skips the Engram mapping) for plumbing
  checks. Outputs are meaningless.
