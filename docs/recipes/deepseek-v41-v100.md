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

The newest steps are [prompt rows](#prompt-rows-of-the-decoder-layers-2026-12-24),
[separate attention launches](#attention-in-separate-launches-again-2026-12-24),
[less left in the L2 cache](#less-left-in-the-l2-cache-2026-12-24), [the decode indexer in one launch](#the-decode-indexer-in-one-launch-2026-12-23),
[second copies of busy experts](#a-second-copy-of-the-busiest-experts-2026-12-23) and
[expert weights in reading order](#expert-weights-in-the-order-the-gpu-reads-them-2026-12-23).

Host settings: set `vm.compaction_proactiveness = 0` and `kernel.numa_balancing = 0` before you start the server. About 230 GiB of pinned host memory (the Engram table and the host prefix tier) otherwise makes compaction and NUMA balancing thrash. Compact memory once just before each start (`sysctl vm.compact_memory=1`). See [Required host settings](../../README.md#required-host-settings-for-deepseek-v41-on-v100).

## Verified 16-lane W8 profile

An earlier check: source `4fc31cf2` was tested on SC117 with eight 32 GiB V100s at 185 W per GPU,
using image `tensorfold-v100:py315-app-48c51356-pillow13` (`67b43e682057`). Both
KV modes passed the same-image startup and API checks at TP8/ETP4, 128K context,
and 32 lanes. The held-out RotorQuant quality comparison returned seven
equivalent and five inconclusive results. These checks cover that 128K
configuration. The W8 profile has its own source and workload:

The verified deployment used source `0a1888de` in image `67b43e682057` on
eight 32 GiB V100s at 185 W each. It used TP8/ETP4, RotorQuant Q4,
16 lanes, a 1,048,576-token configured context, and one guaranteed full-window
reservation. The deployment set
`TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH=8` to select ordinary decode
run-ahead at an admitted width of eight or more. Narrower loads use adaptive DSpark.

Two independent stock visits and two W8 visits completed the six funded
greedy and sampled matrix cells at C1, C8 and C16. Each request used an 8,192-token
cold prompt, a 512-token reply, and thinking disabled. Greedy runs set
temperature to 0. Sampled runs used temperature 1.0, top-p 1.0, and a
deterministic seed for each request. C32 exceeded the configured lane count.
Across the six cells, W8 improved aggregate decode by **36.6%** (95% interval
35.4–37.7%) and aggregate prefill by **45.7%** (44.5–47.0%). Both paired
comparisons matched all 7,167 standard teacher-forced scores, sampled peak VRAM,
and the 114,443-page KV pool.

The deployment checks covered vision, strict-tool output, expert relocation,
and startup restoration of 23 saved prefix-cache entries. The separate
causal concurrent-scoring witness remained pending at this checkpoint.

New throughput comparisons for this service use the
[DeepSeek production matrix](../benchmarking.md#deepseek-v41-production-matrix).

## Measured W4 threshold

On source `0a1888de` and image `67b43e682057`, two W8 visits and two W4 visits
ran the full 12-cell production matrix on eight 32 GiB V100s at 185 W per GPU.
Each used TP8/ETP4, RotorQuant Q4, adaptive Avifenesh D5, 16 lanes, and one
guaranteed 1,048,576-token window. W4 is
`TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH=4` and selects ordinary decode
at four or more admitted requests.

| Metric | W4 change versus W8 | 95% interval |
| --- | ---: | ---: |
| Aggregate decode | +3.54% | +2.95% to +4.13% |
| Aggregate prefill | +4.98% | +4.68% to +5.28% |
| Median request decode | +1.64% | +0.96% to +2.32% |

The comparison found zero established timing regressions. At C4, aggregate
prefill improved 34.0% in greedy mode and 32.8% in sampled mode. Aggregate
decode improved 15.2% in greedy mode. Its sampled estimate was +18.7% with a
familywise interval that spans zero.

Each visit funded 114,443 pages and recorded the same sampled peak of
26,458,594,944 bytes outside the target KV pool and window rings. All 7,167
teacher-forced scores matched, with prefill perplexity 3.20991 and decode
perplexity 2.23519. The perplexity test measures the ordinary target path.
Both W4 visits exercised C4 bypass in greedy and sampled modes.

Native compatibility checks verified vision and strict-tool responses alone and
with four carrier requests. The pressure test completed a cold 1,048,064-token
prompt and 512-token reply alongside four short requests, verified overlap
during prefill and decode, and rejected the one-token-over request. It
recorded zero memory waits, stops, and preemptions.

W4 was installed in the stopped production container with an independent copy
of the existing prefix-cache and expert-placement state. The previous W8
container retains its original state for rollback.

## Faster drafted rounds and W6 drafting (2026-12-03)

Source `4498b251` (branch `claude/draft-speed-20261203`) makes drafted rounds cheaper so DSpark pays off at
more concurrent requests. Measured on eight 32 GiB V100s at 185 W per GPU, TP8, RotorQuant Q4, 16 lanes, the
Avifenesh drafter and the 12-cell production matrix (8,192-token cold prompts, 512-token replies, greedy and
sampled, one visit per configuration against same-day production baselines):

- **Draft head.** Expert-major MXFP4 draft experts read each active expert once per round instead of once per
  route (bit-equal to the previous kernels in a 54-case sweep on the real weights); the per-request stage-0 and
  TP8 requestwise attention loops run as one batched pass (B=1 bit-identical; acceptance unchanged for B>=2);
  the last stage skips rows past the draft depth. One-GPU head forward at 1..5 requests: 5.25/8.47/11.85/16.14/
  19.20 ms became 3.21/4.18/4.78/5.43/6.15 ms.
- **Host gap.** A round's commit runs inside the next verify graph, each rank's status travels in the compact
  packet, and when every live lane can only continue, every rank decides acceptance on its device and replays the
  next verify ahead (rank 0 still checks its host decision and refuses a mismatch before publishing). Drafted
  rounds lost 1.3-1.9 ms of GPU-idle time.
- **Width and depth.** Steady full-width rates (width x (1 + mean kept) / round) now beat ordinary decoding
  through width 5. Experiment settings used:
  `TENSORFOLD_DS41_EXPERIMENT_DRAFT_DEPTHS=5,3,3,3,2` (verify depth per lane count; its length is the verify
  bucket; removed 2026-12-22), `TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH=6`, and
  `TENSORFOLD_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH=2` (ordinary rounds at two or more admitted requests while a
  prompt fills, so drafted rounds do not shrink the prompt's share of each decode gap).

| ETP | Aggregate decode | Aggregate prefill | KV pages |
| --- | ---: | ---: | ---: |
| 4 (table 5,3,3,3,2) | **+8.0%** (+4.8% to +11.3%) | **+2.5%** (+1.8% to +3.3%) | 114,443 (unchanged) |
| 2 (table 5,4,3,2,2) | **+7.2%** (+4.0% to +10.4%) | **+2.3%** (+1.6% to +3.0%) | 130,210 (unchanged) |
| 1 (table 5,4,3,2,2) | **+7.6%** (+4.5% to +10.9%) | **+2.8%** (+2.0% to +3.5%) | 141,505 (unchanged) |

Intervals are the matrix tool's whole-matrix 95% intervals with the `avifenesh-w4-c16` A/A calibration; no cell
regressed. ETP4 per cell, greedy decode C1..C16: 96.6/117.2/136.8/163.3/170.0/176.7 became
108.3/142.5/158.6/165.2/170.8/177.5 t/s; sampled 104.0/113.1/134.7/161.0/167.5/174.3 became
116.4/138.8/149.8/162.2/168.5/175.4; C2 prefill rose 15.6% (greedy) and 15.6% (sampled). Width 6-8 verify vectors
(+5-9% at full width) were not adopted: each extra verify shape reserves 168 MiB and cost 8.5-15% of the KV pages.
Production image `d7863471` and the candidate (ETP4, table 5,3,3,3,2) returned identical teacher-forced scores on
all 7,167 rows of the standard quality corpus (`quality_eval` with drafting enabled for continuation rows): prefill
perplexity 3.2078 and decode perplexity 2.2388 in both. The DSpark CUDA reference test passed on the candidate
image (4 tests).

## Agent-session regression and fix (2026-12-04)

The configuration above (source `4498b251`) won every cell of the 12-cell matrix, but it slowed two concurrent
tool-calling agent sessions at about 175K context. Per-request decode in production fell to 15-53 tok/s, from
75-162 tok/s on `98d83106` for the same kind of reply. The matrix starts each cell's requests together from cold
prompts, so it could not see the slowdown. Three defects combined:

- **Undrafted turns.** A new turn drafted only if the slot's draft ring still held the 128 rows before its
  uncached tail. Ordinary rounds write no ring rows, so ordinary rounds near the end of a reply left the next
  turn's whole reply undrafted (`short_uncached_tail`, 14-23 tok/s). Such a turn now drafts from a window
  restarted at its own tapped rows, as mid-reply resumes already did (`dspark_fallback=partial_window` in the
  draft trace). A full-window resume that rewinds a slot whose window was restarted past its first row restarts
  the window at that row, so the restart no longer masks valid rows.
- **Fill width on every fill.** `TENSORFOLD_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH` applied while any prompt
  filled, including the short tool-result tail that starts every agent turn. It now applies only to long fills: a
  chunk paused across turns, or more than one chunk left.
- **Prompt groups sized from the wrong round time.** A drafted round beside a filling prompt was timed with host
  wall time, which included the prompt group queued ahead of its verify on the GPU. The next group was sized to
  the decode gap less that inflated time, which cut C2 and C4 prefill by 13-20% whenever drafting ran during a
  fill. That loss is why the fill width looked necessary. Drafted rounds now time themselves with CUDA events, as
  ordinary rounds do.

Measured on eight V100s at 185 W, TP8/ETP4, RotorQuant Q4, Avifenesh drafter, bypass width 6, depth table
`5,3,3,3,2`, and fill width 2:

| Workload | `4498b251` | Fixed | Previous `d7863471` |
| --- | ---: | ---: | ---: |
| 175K agent replay, per-reply tok/s, weighted / 10th percentile | 61.6 / 24.7 | 72.7 / 66.1 | 72.1 / 57.6 |
| Undrafted replies (of 20) | 2 | 0 | 0 |

The table uses the first replay harness (one visit each, sampled). With the maintained `tools/agent_replay.py`
(three visits, sampled), the fixed build's 40K and 175K warm decode rates were 88.7 and 74.2 tok/s, against 66.7
and 74.8 for `d7863471`. Its 10th-percentile turn rates were 68.2 and 55.9, against 52.5 and 50.5. With the
timing fix, removing the fill width entirely cost 2.2% matrix prefill, and C2 and C4 prefill 4-8%. It also raised
time to first token by 10% and gained no decode on replies whose output matched token for token. The fill width
stays, limited to long fills. `/v1/stats` now reports draft admissions by outcome, the ordinary rounds of drafting
lanes, and window restarts (below). The [agent-session replay](../benchmarking.md#agent-session-replay) is now
required for drafting and scheduling changes.
Final source `2b77ac7e`, against the previous production `d7863471` on the 12-cell matrix: aggregate decode
**+7.6%** (+4.4% to +10.9%) and aggregate prefill **+1.5%** (+0.7% to +2.2%). Against `4498b251`, decode was
unchanged (0.996) and prefill was 1.0% lower (worst cell -4.2%). The 40K and 175K replays reached 86.2 and 79.5 tok/s
warm decode, with no undrafted replies. The 7,167 teacher-forced scores were identical (perplexity 3.2078 / 2.2388),
and the KV pool kept 114,443 pages.

## Shared verify capture pool (2026-12-04)

Each DSpark verify width used to capture its graph into a private memory pool. With table `5,3,3,3,2`, the five
pools reserved 576 MiB per GPU, and the allowance was sized at 840 MiB. Only one verify frame runs at a time, on
one stream, so every width now captures into one shared pool, widest first. Each width copies its drafts and
logits into buffers allocated outside capture, so a frame's outputs survive later frames. The captures now take
256 MiB, and the allowance is sized at 568 MiB
([Experimental DSpark at native context](#experimental-dspark-at-native-context)). The 264 MiB headroom of the old
allowance is kept for long cold prefills.

Measured on eight V100s at 185 W, TP8/ETP4, RotorQuant Q4, Avifenesh drafter, bypass width 6, fill width 2, table
`5,3,3,3,2`, against `2b77ac7e`:

| Check | Result |
| --- | --- |
| KV pool | 114,443 to **119,685 pages (+4.6%, +335K tokens)** |
| 12-cell matrix, aggregate decode / prefill | 0.999 / 1.003 (parity) |
| 40K / 175K agent replay, warm decode | 89.5 / 75.1 tok/s (`2b77ac7e`: 88.7 / 74.2) |
| 7,167 teacher-forced scores | Identical (perplexity 3.2078 / 2.2388) |
| DSpark CUDA tests on the image (NVIDIA 580.196.07) | 44 passed |

The same campaign settled three related choices:

- **One depth table for every ETP.** At ETP2 and ETP1, table `5,3,3,3,2` beat `5,4,3,2,2` in two sessions each:
  aggregate decode +1.4% (ETP2) and +1.2% (ETP1); ETP2 prefill +0.5%.
- **Width 6-8 verify (table `5,3,3,3,2,3,3,3`, bypass width 9) not adopted** (adopted on 2026-12-05 after faster
  16+ row kernels; see [Drafting through C8](#drafting-through-c8-and-decode-overlap-2026-12-05)). With the shared pool it costs
  240 MiB more allowance (about 3.9% of the KV pages), not 3 x 168 MiB. A C5-C7 screen gained 4.5% and 2.1% greedy
  decode at C6 and C7, but sampled decode moved +1.6% at C6, +0.3% at C7, and -1% at C5, within noise.
- **Low-latency all-reduce up to 16 rows everywhere not adopted** (12 rows outside verify frames adopted on
  2026-12-05; see [Drafting through C8](#drafting-through-c8-and-decode-overlap-2026-12-05)). Two sessions gave whole-matrix decode 0.999 and
  prefill 1.000: C12 gained 1.2-1.5%, but C4 greedy lost 2.5%, which falls in verify frames. Keeping verify
  frames at 11 rows did not help: on two further session pairs, decode was 0.999 both times. Per-request decode
  rose about 1-2% at C12 and C16, but sampled C2 regressed. The setting was removed.

## Fewer kernel launches per decode step (2026-12-04)

A node-level Nsight profile of a 16-row verify frame (rank 0) found about 1,000 generic PyTorch kernels per frame.
They averaged about 4 us each, with about 0.9 us of idle GPU between consecutive kernels. A single cuBLAS call
also stood out: the indexer's head-weight product (`idx_proj`, [rows, hidden] x [4, hidden]) ran as one 32-thread
block for about 89 us, in all 8 indexer layers of every decode and verify step. Changes:

- **Indexer head weights:** one Triton program per (row, head) with an FP32 sum at up to 64 rows. Prompt chunks keep
  cuBLAS.
- **Draft-head glue:** RoPE, FP8 QDQ, softmax elementwise steps, mHC chains, the window gather, and the MoE routing
  epilogue run as one Triton kernel per chain. That is about 440 fewer launches per drafted frame. The kernels are
  bit-identical to the PyTorch expressions on V100, which a GPU test checks. cuBLAS GEMMs, transcendental functions,
  and ATen sum/mean reductions stay in PyTorch.
- **Indexer glue:** candidate lengths and positions are computed inside top-k, `-inf` fills happen inside the score
  kernel, and the gathered rank-major shards are read in place. The query and weights are written straight into
  the all-gather buffer, and the compressed-KV RoPE shift happens in-kernel. Results are bit-identical.
- **DSpark stage 2's attention weights stay widened to FP32**, as stages 0 and 1 already were. At TP8, all three
  stages run requestwise FP32 attention. Its FP32 banks take about 40 MiB more per GPU than FP16 ones; the whole
  step's KV cache fell by 501 pages (about 26 MiB per GPU).

Measured on eight V100s at 185 W, NVIDIA 580.196.07, TP8/ETP4, RotorQuant Q4, Avifenesh drafter, bypass width 6, fill
width 2, table `5,3,3,3,2`. Each step was compared A B B A against the previous one:

| Step | Aggregate decode | Aggregate prefill | KV pages |
| --- | ---: | ---: | ---: |
| Head weights, draft-head glue, stage-2 banks (`254f9060` vs `058cba75`) | **+4.7%** (+4.2% to +5.2%) | 1.002 | 119,685 to 119,184 |
| Indexer glue (`773aae62` vs `254f9060`) | **+1.4%** (+0.7% to +2.0%) | 1.004 | 119,184 |

No cell regressed in either step. The 7,167 teacher-forced scores were identical to the previous production's
(perplexity 3.2078 / 2.2388). With `773aae62`, warm decode in the agent-session replay reached 94.4 tok/s at 40K
context and 100.0 tok/s at 175K, with no undrafted replies.

## Verify graphs per index class (2026-12-04)

Ordinary decode buckets of four or more streams are captured at index classes of 8,192 and 32,768 positions below
`--context`, and a replay takes the smallest class covering every row. DSpark verify graphs used only the full
context. At a 1M context, every verify frame's indexer scored about 1,536 blocks instead of about 64, all-gathered
about 32,768 positions per row per rank through NCCL, and took the segmented top-k path. A node-level profile
(rank 0) measured one index layer at 248 us in a width-1 verify frame against 126 us in an ordinary C8 frame, and
about 263 against 56 us at width 4.

Each verify width is now also captured at the verify index classes below `--context` (`graphs.VERIFY_INDEX_CLASSES`,
32,768 positions), since a verify frame holds 6-16 rows. A frame replays the smallest class covering every row it
verifies (position + depth + 1). A run-ahead frame's positions are staged on
the device, so rank 0 picks the class from the located positions of the vector in flight: each lane can commit at
most its whole block, then verify another one. The AHEAD control frame carries that bound to every rank. A rank
that holds the positions refuses any other value, and rank 0 checks it before sending. Every shape is captured at
startup into the shared verify pool, widest frame at the widest class first. The startup log lists each shape's
capture.

A first run captured every width at the 8,192, 32,768 and context classes. At a 1M context with table `5,3,3,3,2`,
the 15 shapes took 388 MiB, against 176 MiB for the 5 full-context shapes; each extra shape took 14-26 MiB. On the
12-cell matrix (8,192-token prompts, 512-token replies), decode measured 1.012x (1.009-1.015). Those rows all pass
position 8,192, so the 8,192 class (about 100 MiB, about 1,900 KV pages) bought no measured gain and was dropped.
The verify-capture allowance charges 32 MiB per width plus 24 MiB per width for each class below the context, so
the same table is sized at 688 MiB at a 1M context instead of 568 MiB. Agent sessions beyond 32,768 positions still
use the full-context shapes. With the 32,768-only captures, the 10 shapes took 100 MiB more than the 5
full-context shapes, and the pool fell from 119,184 to 116,871 pages per GPU (-1.9%). In an A V C C V A run on the
12-cell matrix (ETP4, 8x V100 at 185 W), these captures alone measured 1.009x aggregate decode (1.002-1.016) over
the previous deployment (773aae62), with no regressions. Server time per round fell 1.0-2.3% at C1, C2 and C4 and
was unchanged at C8-C16. Agent-session replays beyond 32,768 positions run the same full-context shapes as before.

On 2026-12-24 vectors of up to four streams got two more classes, 131,072 and 262,144 positions (`graphs.VERIFY_LONG_CLASSES`).
Above 32,768 positions a round had replayed the 1M class, whose rows of index keys are too long for the indexer's one launch
(`ds41_indexer`): the four indexer layers that rank whole rows (2, 8, 14 and 20) took four launches each; the other four read
the candidate pool in one. At the new classes one launch takes whole rows too, where the round's fit it: up to 14 rows at the
131,072 class and 7 at the 262,144 class, or 27 and 14 on layers 2, 8 and 14, which have one key per two positions. The 16 rows
of four streams fit it on those three layers of the 131,072 class. The selection, and so every output bit, is the same. Change
of a round's time against the 1M class, two standard errors, one server with the variants taking turns every eight rounds (eight
V100s at 200 W, ETP4, 1M context):

| chats of | class | 1 stream | 2 streams | 4 streams |
|---|---|---|---|---|
| ~100K tokens | 131,072 | -1.55% (0.16) | -1.47% (0.16) | -1.02% (0.28) |
| ~200K tokens | 262,144 | -0.80% (0.14) | -0.40% (0.39) | not measured |

The KV pool keeps its size: the verify-capture allowance of the built-in table stays 1,304 MiB. Its 60 captured forwards take
456 MiB (rank 0; the 42 before these classes took 334).

## Router gate, dense rows and mHC kernels from 9 rows (2026-12-04)

Three decode kernels were rewritten from a profile of the shared-pool build. Each gives the same bits as the
kernel it replaces:

* **Router gate.** `tensorfold.cuda.sm70.ds41_gate` is a CUDA kernel that reads each 1,024-column gate block once
  per row tile, using `_row_projection`'s reduction order with `--fmad=false`. It is bit-identical at 1-64 rows.
* **Dense rows.** `ds41_dense.Group` packs two 32-row weight tiles per CTA (`tp`), sharing one activation load,
  and gives qa_kv 8 warps. Only the qa_kv change alters bits: 158 instead of 195 of its 28,672 outputs are not
  correctly rounded against FP64.
* **mHC transition.** `parts3` loads its fn rows once per program, and Sinkhorn runs in a per-token
  `finish3` program. The fused V3 band now reaches 32 rows (`band.HC_ROWS`; 64 rows since 2026-12-21, [V3 mHC transition through 64 rows](#v3-mhc-transition-through-64-rows)).

Isolated microbenchmarks (CUDA graphs, distinct weights per call) favored all three from 4-6 rows. The integrated
build measured 1.007x aggregate decode, below the verify classes alone. Server time per round was 0.4-1.2% slower at
C1, C2 and C8 and 1.5-4.4% faster at C4, C12 and C16.

Node-level Nsight profiles of serving decode (rank 0) found the loss at 6 and 8 rows:

| Kernel at 6 rows (C1 frame) | Before | After |
|---|---|---|
| Router gate (two kernels) | 16.8 us | 18.6 + 3.0 us |
| wq_b with `tp=2` | 11.2 us | 15.9 us |
| engram_wkv with `tp=2` | 25.4 us | 30.0 us |

At 8 rows the hoisted `parts3` split also ran slower (11.0 to 11.8 us).

Each path now starts at 9 rows (`ds41_gate.MIN_ROWS`, `tp` 1 for one-tile passes, upstream's `parts3` split up to 8
rows); `finish3` and qa_kv's 8 warps stay everywhere.

In the same A V C C V A run, this build measured:

* 1.011x (1.004-1.019) aggregate decode over the verify classes alone.
* 1.020x (1.012-1.029) over the previous deployment, with prefill 0.998x (0.991-1.005) and no cell regressions.
* Server time per round faster at C1 (2.3-3.0%), C2 (1.3-2.1%), C4 (3.9-4.9%), C12 (1.5%) and C16 (2.0-2.2%),
  and unchanged at C8.

Teacher-forced scores were prefill nll -0.00091 (equivalent) and decode -0.00225 (inconclusive, lower), with ppl
3.2049 and 2.2337. CUDA tests: 433 passed.

**Determinism under concurrent sessions.** Two-session greedy agent replays at about 129K tokens are not
token-identical from one server start to the next, either here or on the previous deployment. One 773aae62 start
produced 3,116 tokens where two others produced 3,373. Batch composition depends on timing. Compare replays by
server time per round, not by tokens per second of one trajectory.

## Drafting through C8 and decode overlap (2026-12-05)

This build was integrated on `claude/integ-f-20261205`. Every result below is 8x V100 at 185 W, on the 12-cell
8,192-token matrix in A F F A order, against `1fc5e247` unless noted.

**What changed:**

* **Drafting through C8.** Widths 6-8 draft at depth 3 (bypass width 9, depths `5,3,3,3,2,3,3,3`). Window U
  screened them on `1fc5e247`:

  | Cell | Greedy | Sampled |
  |---|---|---|
  | C6 | +6.4% | +4.3% |
  | C7 | +4.4% | +3.8% |
  | C8 | +3.6% | +2.2% |

  Capture memory rose from 282 to 534 MiB. The project accepted that KV cost. Widths 6-8 at depth 2 were 0.1-1.2%
  slower for 28 MiB, and depth 4 exceeds the 32-row verify limit.
* **Depth re-sweep.** Width 4 at depth 4 lost 4.5% at C4. Width 5 at depth 3 lost 1.3-2.4% at C5. Width 2 at
  depth 4 lost 0.4-0.9% at C2. Width 1 is at the drafter's 5-draft maximum.
* **Shared-expert fork.** From 3 rows, `Target.moe` runs the shared expert on a side stream beside the router
  and routed experts, joining before the routed + shared add and the one 8-rank sum. The bits are unchanged. One GPU saved
  3.4-48 us per layer.
* **Fused acceptance and sampling.** `SpecShape.accept` is one launch (then Triton, since superseded by
  `ds41_round`) instead of a 37-kernel torch chain. Without a top-p cut, the keyed draw skips the radix select and its all-gathers; the draws
  are the same. A microbenchmark measured acceptance at 136 -> 24 us and the draft draw at 106 -> 28 us.
* **Low-latency all-reduce limits.** The limit is 16 rows outside verify frames at ETP4 and ETP2, 11 rows at
  ETP1, and 11 inside frames.
  * On `1fc5e247` (ETP4), C12 rounds were 1.7% faster, C16 0.4%, and C4 frames unchanged.
  * 16 rows inside frames made C4 0.6-1.4% slower, and a 12-row limit made C16 0.8-1.0% slower.
  * At ETP1, 16 rows made ordinary C12 rounds 4.7-5.1% and C16 rounds 9.4-9.6% slower.
  * At ETP2, 11 rows made C12 1.4-1.7% slower.
* **Shared-expert fork band.** Capping the fork at 12 rows gave decode 0.997 (0.992-1.003) at ETP4, so it runs
  from 3 to 127 rows.
* **Memory.**
  * Dense Q8_0 projections keep one FP16 scale word per step. Outputs are bit-identical, the kernels are 2.3-3.4%
    faster, and the change saves 21.9 MiB per GPU.
  * The ratio-2 compressor keeps BF16 coefficients, saving 30.0 MiB per GPU. Rows 1-2 use the row grid, rows 3-16
    use `ds41_gate`, rows 17-256 use `ds41_gate.rows`, and larger chunks use the former cuBLAS bits. Accuracy
    against FP64 was equal or better.
* **Startup warm.** The new eager kernels compile at startup on every rank, in both pointer alignments that
  serving passes. Accepting end tokens uses a fixed 16-slot block.

**Results:**

* **ETP4:** aggregate decode 1.021 (1.018-1.024), median 1.032, no cell regressions, prefill 0.998.
  * Server time per round: C1 3.7-4.1% faster, C2 3.1-4.1% faster.
  * C6 +5.2-7.6%, C7 +4.9-6.0%.
  * C5 is -1.3/-2.6% on lower acceptance; its round time is unchanged.
  * KV: 111,860 pages (-4.3%).
* **ETP2:** aggregate decode 1.012 (1.007-1.018), no regressions.
* **Teacher-forced scores (ETP4):** prefill nll -0.00011 (equivalent); decode +0.00241 (inconclusive; CI
  -0.0011 to +0.0066). Against the older reference, prefill was better (-0.00102) and decode equivalent.
* **Agent replays:** 40K 103.9-105.2 and 175K 87.6-90.5 warm tok/s, with no errors.
* **Known measurement quirk:** ordinary C12/C16 rounds measure 1-3% slower in the matrix, but node profiles of
  steady C16 decode show the build 3.3% faster per step (C1 5%). The matrix figure includes the fill phase.

**Decode during another request's prompt.** Live two-session traffic showed every slow reply (15-52 tok/s)
overlapping a fresh 21-30K-token prompt. A reply waits one prompt-unit group plus its round
(`tensorfold.cuda.geometry.DECODE_GAP_MS`). It was set to 160 ms after a trial of 120 ms in daily use, so it was not
benchmarked. Mixed prefill+decode batches would remove the wait; that remains open.

## Index pipeline occupancy (2026-12-05)

Three decode index kernels left most SMs idle at 6-16 rows:

* `_shard_scores` gave each program 4 fixed key blocks.
* `_rx_scores` gave each rank a contiguous eighth of the candidate pool, so below about 16K positions ranks 0-3 did
  all the live work.
* `_index_topk` ran one CTA per row.

Now:

* `_shard_scores` programs stride over each row's live blocks.
* Rank r scores candidate blocks r, r+8, ..., and empty tiles are skipped.
* Frames of up to 64 rows use a device-split segmented top-k: histogram passes with a last-program reduction and
  no inter-program waits.

Selections are bit-identical to the former kernels, which are kept as a test oracle. Collectives are unchanged.

Single-GPU index rounds, 32K class at 8K positions: 1 row 894 -> 338 us, 16 rows 1,067 -> 601 us. At 1M / 640K and
24 rows the round is 1.1% slower, beyond KV capacity.

In serving at ETP4, in A B B A order against `732f42de`:

* Aggregate decode 1.011 (1.006-1.017), with no cell regressions and prefill 1.002.
* Server time per round: C1/C2/C4 1.3-2.0% faster, C12/C16 0.6-1.1% faster, C8 within noise.

## Fewer launches per attention layer (2026-12-05)

A node-level profile of a drafted 6-row round (rank 0) showed four small launches per attention layer around the
RotorQuant H64 basis and the verify window ring. Each chain now runs as one launch:

* The query's RoPE and its rotation into the H64 basis.
* The attention output's inverse rotation, inverse RoPE and FP8 QDQ.
* In verify frames, the window's RMS and RoPE, as ordinary decode already did for up to 64 rows.
* In verify frames, the ring-row backup and the window insert.

That is 160 fewer graph nodes per drafted round (1,877 in the profile) and 80 fewer per ordinary round (1,508).
Results are bit-identical to the former kernels, which a GPU test checks on adverse inputs (FP16 extremes, signed
zeros, masked NaN rows, positions past the RoPE table up to 1M, strided inputs). Error reporting is unchanged: a
nonfinite or out-of-range value latches the cache status and traps. Collectives are unchanged.

A Triton version of the H64 window encoder was slower than the native one (6.7-7.5 vs 5.4-6.7 us per layer) and
was not kept.

Single V100, us per layer in a CUDA graph of 40 layers (measured with that change; since superseded by `ds41_query` and the split attention):

| Rows | Drafted layer (query, window, ring, output) | Ordinary layer (query, window, output) |
| ---: | ---: | ---: |
| 1 | 23.0 -> 14.2 | 15.6 -> 12.2 |
| 6 | 20.9 -> 14.6 | 15.8 -> 12.6 |
| 8 | 21.1 -> 14.9 | 16.1 -> 12.9 |
| 16 | 22.5 -> 17.2 | 17.4 -> 15.1 |
| 32 | 25.5 -> 21.4 | 20.4 -> 19.3 |

Over 40 layers at 6-32 rows, that is 0.17-0.25 ms less per drafted round and 0.04-0.13 ms per ordinary round, before
any serving effect is measured. At prompt-sized rows (256 and 2,048) the query chain is 3-6% faster and the output
chain within 1.5% either way (run-to-run spread).

## Rank-local index top-k (2026-12-05)

Each rank scores every row's key blocks b with b % 8 equal to its rank. Before this change the ranks all-gathered
the whole FP16 score rows and each picked the top 512 itself. At the 1M class that gather is 128 KiB (ratio-2 layers)
or 256 KiB (the ratio-1 pool source) per row and rank. Four such NCCL gathers took about 102 us each in a C1 frame.

The selection is the top 512 under (score descending, position ascending). That is a strict total order, so the
result lies in the union of every rank's own top 512. From `index_shard.RANK_LOCAL_MIN` (65,536 positions per row,
so only the context class) each rank now (these Triton kernels are since superseded by the two launches of
`ds41_index_select`, and for pools at any length by [`ds41_indexer`](#the-decode-indexer-in-one-launch-2026-12-23), with the same
outputs):

* ranks its own shard;
* for the pool source, also takes its own block maxima and top 2,048 blocks.

One int32 all-gather then moves at most 512 candidates per row and rank, plus 2,048 for the pool source: 2 KiB
instead of 128 KiB, and 12 KiB instead of 256 KiB. Each candidate packs its orderable score and shard index.
Every rank merges the candidates:

* two byte passes find the threshold score;
* per-key-block counts of candidates above and at the threshold give each one its output slot, with the dense
  kernel's tie rule (`ge + min(ee, want)`).

Pool consumers already gathered a fixed 16,384 slots and are unchanged. The 8K and 32K classes keep the gathered
rows: their gather is only 4-8 KiB per row and rank, and the dense top-k is faster there.

Selections, their order and the published pool are bit-identical to the gathered path, which is kept as the test
oracle (`test_ds41_rank_local_topk.py`, `test_ds41_index_select.py`). The GPU tests cover:

* ties across rank boundaries, all-equal rows, +-0, +-inf, NaN of both signs and subnormals;
* rows of 0..K+1 and width-edge lengths, invalid rows and padding rows;
* 8K, 32K and 1M classes at ratios 1, 2 and 4, with 1-32 rows;
* all 8 ranks with recorded collectives: the same calls, order, shapes and dtypes on every rank;
* CUDA-graph replays.

Single-V100 bench of the Triton kernels, per rank (`gpu3`). Selection kernels for 3 full layers plus the
source, in us; all-gathers estimated from bytes, since one GPU cannot run them:

| 1M class | 1 row | 6 rows | 16 rows | 32 rows |
|---|---|---|---|---|
| 8K positions, kernels | 107 -> 145 | 142 -> 161 | 173 -> 147 | 275 -> 159 |
| 175K positions, kernels | 257 -> 311 | 328 -> 318 | 582 -> 354 | 968 -> 468 |
| 640K positions, kernels | 386 -> 403 | 699 -> 426 | 1,597 -> 529 | 2,991 -> 723 |
| estimated gathers (any position) | 165 -> 20 | 408 -> 42 | 802 -> 82 | 1,431 -> 125 |

The pool merge then moved from 8 to 16 warps, taking about 30 us more off the source layer above 16K pool blocks
(measured in the same bench's launch sweep, with identical output).

Against the 32K class's gathered path at the same positions, the 1M class still costs about 0.04-0.12 ms more per
8-layer round at 1-16 rows (it was 0.4 ms at 6 rows). Dropping the 32K verify captures (about 190 MiB) would
therefore cost frames below 32K positions about that much. That trade needs a serving measurement and is not made
here. Serving results are in the next section.

## Serving results: attention-layer fusion and rank-local top-k (2026-12-05)

Both changes are bit-exact. They were measured together against `f7d41e81` (8x V100, ETP4).

**12-cell 8K matrix, A B B A.** Rank-local selection is inactive here, since these rows stay in the 32K class.

* Aggregate decode 1.005 (0.998-1.013), with no regressions; sampled C2 gained.
* Prefill 0.998.
* Server time per round: C1 1.8-2.1% faster, C2 0.7-1.1%, C8 1.0-1.1%. Other cells were within 0.2%.

**Long-context greedy single-session agent replays, A B B A,** run on the rank-local build alone. Every arm produced
identical tokens.

* 175K: 24.21 -> 23.91 ms per round (+1.2%).
* 40K: 24.22 -> 23.98 ms per round (+1.0%).

## Prefill experts without a per-call transcode (2026-12-05)

Every prompt forward of the lattice prefill experts (`ds41_lattice_moe`) transcoded the original IQ2_XXS / IQ2_XS /
IQ1_M bytes of every routed local expert into canonical lattice banks, for both projections, and then ran the
grouped GEMMs over those banks. From 512 rows every local expert is routed, so this cost was fixed per forward. On
one V100 with real rank-0 banks (EP2 x ETP4), it took 1.0-2.0 ms for gate|up and 0.55 ms for down per layer at any
row count: 42-57% of the routed experts' GPU time at 512 rows.

Now the GEMMs' weight operands (`ds41_lattice/gguf_rows.cuh`) can read the GGUF bytes directly: whole rows for
gate|up and the compact ETP4 fragments for down (since 2026-12-23 the same fields in the
[order the GPU reads them](#expert-weights-in-the-order-the-gpu-reads-them-2026-12-23)). They write exactly the shared-memory packet and stats tiles that
the canonical bank would have supplied, so outputs are bit-identical. The in-GEMM decode repeats for every 16/32-row
M tile, so the per-tile transcode stays faster above about 2,048 rows. `DIRECT_ROUTES` uses the direct GEMM up to
12,672 routes (2,112 rows) for each projection and type, and always for IQ1_M gate|up, which is faster at every
measured size (these limits have moved up since: see the RoPE section of 2026-12-06 and the order of 2026-12-23). One canonical bank now serves both projections,
so the ETP4 workspace drops from 540 to 360 MiB per GPU (ETP2/ETP1 workspaces likewise hold one bank instead of
two). The banks the GEMMs decode directly are checked once at
load for FP16 overflow, the transcode's per-call check.

Layer microbenchmark (one V100, 185 W, real rank-0 banks of layers 20/22/23/24/27, uniform routing, A B B A medians,
summed over the 40 layers by format pair):

| Prompt rows | 128 | 512 | 1,024 | 2,048 | 2,560 | 3,072 | 4,096 | 8,192 |
|---|---|---|---|---|---|---|---|---|
| Before, ms | 156.1 | 183.9 | 212.1 | 276.9 | 330.8 | 347.5 | 414.6 | 691.5 |
| After, ms | 99.2 | 124.7 | 162.6 | 234.5 | 306.4 | 323.8 | 394.5 | 678.8 |
| Ratio | 0.636 | 0.678 | 0.767 | 0.847 | 0.926 | 0.932 | 0.952 | 0.982 |

Every layer and size, including the FP32 sequence-parallel combine, matched the previous path bitwise. The
transcoded path remains as the test oracle (`transcoded=True`, `tests/cuda/test_sm70_ds41_lattice_rows.py` on
synthetic banks of the real formats).

Serving, 8x V100 ETP4, `2e94d16c` against `d20f2248`, A B B A:

* KV pool 111,860 -> 115,329 pages (+3.1%), from the smaller expert workspace.
* Long-context greedy single-session agent replays produced identical tokens in every arm. Mean time to first token
  on incremental turns (about 410-430 new tokens each) fell 0.394 -> 0.361 s at 175K and 0.320 -> 0.289 s at 40K
  (8-10%). A cold 129K-token prefill went 33.29 -> 33.08 s (0.6%).
* 12-cell 8K matrix: neutral, because its 8,192-row chunks stay on the old path. Aggregate decode was 1.002
  (0.999-1.005) and prefill 1.003 (0.999-1.006), with no regressions.
* ETP2 and ETP1 still use the transcode path.

## DSpark attention banks kept FP16 (2026-12-05)

At TP8 each draft stage's attention ran FP32 cuBLAS SGEMMs over FP32 copies of its banks. The banks stayed FP16 from
this change on, with a weight-streaming tensor-core GEMM (`dense_small.matmul_k16`) whose summed error against FP64 was
0.89x the SGEMM's. That freed 119 MiB a GPU and made the head's forward 12-18% faster over 1-8 requests. Since
2026-12-22 the banks are the checkpoint's own 8-bit values and the GEMM is gone
([One launch per stage of a decode layer](#one-launch-per-stage-of-a-decode-layer-2026-12-22)).

Serving, 8x V100 ETP4, `c29e9d06` against `2e94d16c`, A B B A:

* KV pool 115,329 -> 118,182 pages (+2.5%).
* Greedy single-session agent replays produced identical tokens, and acceptance was unchanged: 1,192/2,540 vs
  1,191/2,545 drafted at 175K, and 1,149/2,180 vs 1,148/2,185 at 40K (one more round in about 500). Rounds were
  1.5% faster (23.78 -> 23.40 ms at 175K, 23.64 -> 23.29 ms at 40K).
* 12-cell 8K matrix: aggregate decode 1.006 (1.003-1.008), an established gain with no cell regressions; prefill
  1.000.

ETP2 and ETP1 ranks (until 2026-12-22 also ETP4 with vision or more than 128K of context) keep the whole GGUF blocks
that cover their down input columns, starting 0, 64, 128 or 192 values into a block. Their down GEMM now reads those rows directly as well,
starting mid-block where the cut does, and writes the same canonical tiles, so it is also bit-identical. Gate|up
behaves as at ETP4: IQ1_M is faster at every size and IQ2 up to about 2,048 rows. The direct down rows win longer
than the fragments: up to 4,096 rows for IQ2_XXS and IQ1_M and 3,072 for IQ2_XS. At 6,144 rows IQ1_M is about 1%
slower. The limits are the same for every cut. Bitwise equality was checked at every cut, all three down formats and
128 to 8,192 rows on real rank banks. Layer microbenchmark (one V100, 185 W, real rank banks of layers 20/22/23/24,
uniform routing, full layer, means of six rotated mirrored rounds, weighted by the 40 layers' format pairs; pairs
without a measured layer take the closest one):

| Prompt rows | 128 | 512 | 1,024 | 2,048 | 3,072 | 4,096 | 8,192 |
|---|---|---|---|---|---|---|---|
| ETP2, before, ms | 148.4 | 181.6 | 209.2 | 270.0 | 343.5 | 404.6 | 675.5 |
| ETP2, after, ms | 94.9 | 119.9 | 154.2 | 223.1 | 310.5 | 378.3 | 664.1 |
| ETP1, before, ms | 151.7 | 181.0 | 207.7 | 272.0 | 343.9 | 410.4 | 682.7 |
| ETP1, after, ms | 97.5 | 119.5 | 150.9 | 226.9 | 311.4 | 384.0 | 670.2 |

At 8,192 rows the remaining gain is IQ1_M gate|up; the IQ2 layers run the same kernels as before there.

Serving results: [below](#serving-results-prefill2-native-prompt-rope-and-growable-allocator-segments-2026-12-06).

## Prefill router gate and compressor on tensor cores (2026-12-06)

Prompt rows used cuBLAS FP32 GEMMs for the router gate (BF16 [384, 5120], from 65 rows) and the ratio-2
compressor (two BF16 [512, 5120], from 257 rows), over coefficients widened per call. Every one of these BF16
matrices is exactly FP16 after one power-of-two scale per matrix: the widest spans 37 binades, and FP16 holds 39 for
8-bit significands, some values as subnormals. `ds41_gate.fp16_shift` finds and checks that scale once at load.
With it the tensor cores' FP16 x FP16 products are the exact FP32 products. Their FP32 accumulation is not
round-to-nearest: V100 aligns the terms of each k4 step to the largest and truncates. One 5,120-long HMMA chain was
1.6x less accurate than the sgemm against FP64, and 64-value chunks summed in FP32 were still 1.3x worse on real
hidden rows, whose outlier channels set the alignment. `ds41_gate.tensor_rows` therefore runs 32-value HMMA chunks
into fresh accumulators and adds each chunk into an FP64 total, rounded once to FP32. The weight conversion is fused
into the load, so no FP16 copy is kept. The gate takes it from 384 rows (`GATE_TENSOR_ROWS`), the compressor above 256.

Real prefill rows (two prompts, README prose and `target.py` code, rank 0 of production): all 40 gates at 370
and 754 shard rows, and the three compressors at 2,953 and 6,025 rows. Against FP64, the relative L2 error was
0.33x the sgemm's at the median (at most 0.51x) for the gates and 0.20x (at most 0.51x) for the compressors. The
largest absolute error was at most 0.76x the sgemm's. None of the 44,960 rows changed its top-6 experts. One V100,
185 W, us per call:

| Rows | 384 | 1,024 | 4,096 | 8,192 |
|---|---|---|---|---|
| Router, before | 249 | 404 | 1,569 | 3,275 |
| Router, after | 178 | 214 | 623 | 1,283 |
| Compressor (both), before | 450 | 1,045 | 4,152 | 8,509 |
| Compressor (both), after | 210 | 517 | 1,562 | 3,059 |

An 8,192-row chunk routes 1,024 shard rows per rank in 40 layers and compresses 8,192 rows in three, so about 24
ms less per chunk is expected on rank 0. Quality and serving results: [below](#serving-results-prefill2-native-prompt-rope-and-growable-allocator-segments-2026-12-06).

## Prefill glue: grouped RoPE programs and a one-pass expert send (2026-12-06)

A fresh ETP4 prefill profile put two kernels near the top of the elementwise glue: the H64 query and output RoPE
chains (`kernels/rotor_rope.py`, about 88 ms per 8,192-row chunk) and `Target.moe`'s sequence-parallel send
(about 35 ms). The send was a padded FP32 copy of the routed rows followed by a mixed-type add of the shared
expert's rows.

* The send is now one `add_halves` pass into the padded FP32 buffer (`Shard.padded_sum`). Both operands are
  exactly widened and added once, as before, so the bits are unchanged. It took 0.414 ms per layer at 8,192 rows,
  against 0.881 ms before.
* From 256 rows, the RoPE chains ran programs of several 128-value groups of one row (since replaced by native
  kernels, next section): 8 for the query and 16 for the output, with 8 warps each. Every expression stays per group, so the bits are unchanged, including holes,
  positions past the table and strided outputs. At 8,192 rows the query took 832 us against 862 us before, and
  the output 926 us against 1,134 us. Below 256 rows the one-group kernels stay: the grouped form was slower at
  64 rows, and decode keeps its tuned launches.

About 18 ms (send) and 9 ms (RoPE) less per 8,192-row chunk are expected on rank 0. Profiled at one V100, 185 W.
Serving results: [below](#serving-results-prefill2-native-prompt-rope-and-growable-allocator-segments-2026-12-06).

## Prefill RoPE chains as native kernels, and measured prefill limits (2026-12-06)

The two H64 RoPE chains still took about 1.1 and 1.3 ms per call in an 8,192-row production profile, 37 calls each
per chunk. The roofline is about 0.17 ms per call (64 MiB of FP16 in and 64 MiB out at 800 GB/s). The Triton kernels
were bound by layout conversions, not by memory: every quaternion stage and the RoPE pair swap went through shared
memory, with 63 (query) and 111 (output) barriers per program.

From 256 rows both chains now run as CUDA kernels (`tensorfold/cuda/sm70/ds41_rotor_rope.cu`). Each thread holds
one 64-value block, so the whole chain runs in registers: RoPE, the H64 basis, the error checks and the FP8 QDQ.
Each warp stages its loads and stores through shared memory in whole 128-byte rows. The RoPE cosines and sines come
from a small Triton kernel (`rotor_rope.rope_cs`) that evaluates the same expression as before, once per row and
pair, so no libdevice transcendental runs in CUDA. `Target.attention` computes it once per forward and table.

The outputs are bit-identical to the Triton kernels, including signed zeros, holes with NaN, positions past the
RoPE table up to 1M, strided and misaligned outputs, and the trap on a live nonfinite value. Three steps are not
written in the same order, and each is proved equal in the header: the three stage halvings become one exact
multiply by 0.125, the QDQ divides by its power-of-two scale as a multiply by the exact inverse, and the E4M3
rounding is done on the bits instead of through log2f. GPU tests check the E4M3 rounding against the Triton encoder
for all 2^32 FP32 inputs, and the QDQ for every FP16 value at every reachable scale. Rows below 256 (decode, verify
frames) keep the Triton kernels and their launches.

One V100, 185 W, 8 heads, CUDA graphs of 10 calls, us per call (including the RoPE operand), final source:

| Rows | 256 | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---|---|---|---|---|
| Query, before | 26.2 | 100.3 | 206.4 | 420.7 | 880.3 |
| Query, after | 10.5 | 34.7 | 56.1 | 102.5 | 189.1 |
| Output, before | 36.5 | 114.3 | 227.3 | 457.9 | 975.2 |
| Output, after | 13.8 | 42.2 | 70.6 | 127.2 | 234.5 |

At 8,192 rows the kernels alone take 186 and 228 us, close to the memory floor. Run eagerly, as prompts are, a
256-row call takes 17-18 us against 39-43 us before. About 37 x (0.69 + 0.74) = 53 ms less per 8,192-row chunk is
expected on rank 0.

The same runs closed three limits that prefill2 had left unmeasured:

* Router gate, 65-383 prompt rows. On all 80 real rank-0 gate inputs, measured every 16 rows, `ds41_gate.rows`
  and `tensor_rows` are as accurate as the FP32 sgemm or more, in both relative L2 and largest error, only in some
  row ranges: `rows` at 161-256 rows (107-111 against 120-143 us per gate) and `tensor_rows` from 289 rows (178
  against 184 us at 289 rows, 175 against 252 at 353). Not adopted: in serving, those bands changed every token's
  logits in the 9 of 16 quality documents whose prompts fall in them (prefill KL 1.5e-2, NLL +0.0067 inconclusive,
  per-document swings up to +0.17) for at most about 1 ms per short prompt. The gate keeps the sgemm below 384 rows.
* Gate|up for IQ2_XXS / IQ2_XS reads the GGUF fields directly up to 3,072 rows (was 2,112;
  [more since](#expert-weights-in-the-order-the-gpu-reads-them-2026-12-23)). The full layer was 2-6%
  faster at 2,560 and 3,072 rows at ETP4, ETP2 and ETP1, and tied at 4,096.
* IQ1_M whole-block down rows (ETP2 / ETP1) read the GGUF bytes directly up to 4,608 rows (was 4,096). The layer
  was 0.7-1.4% faster at 4,608 rows, mixed at 5,120 and slower at 5,632. IQ2_XXS stays at 4,096 (mixed at 4,608).

Every output here is bitwise unchanged.

## Serving results: prefill2, native prompt RoPE and growable allocator segments (2026-12-06)

The three sections above ship together (`ab4f79ff`), with one engine change: the caching allocator uses growable
(expandable) segments from the first device allocation. With fixed segments the loader's small persistent tensors
pinned split 20 MiB segments, which stranded 51 MB per GPU at the KV sizing sample at ETP4 (94 MB with the prefill2
load order). Growable segments strand nothing. The DS41 IPC mailboxes use raw `cudaMalloc`, so they are unaffected.

What changes the output: the router gate and the compressor on tensor cores (384 and 257 prompt rows and up). Every
other change in these sections is bitwise unchanged; a build with only the tensor-core paths turned off produced
tokens identical to production.

Against production `588d46d2`, 8x V100, 185 W, drafting through eight requests (bypass width 9, depths
`5,3,3,3,2,3,3,3`, fill width 2), with the arms on the default expert placement (not production's committed one):

* Teacher-forced quality (16 documents): prefill NLL 1.16456 -> 1.16339 (-0.00117, 95% CI -0.00344 to +0.00086),
  decode 0.80609 -> 0.80535 (-0.00073, CI -0.00348 to +0.00169), equivalent.
* Draft acceptance, 96 greedy + 96 seeded sampled distinct 8K C1 prompts, paired: greedy 2.880 -> 2.874 tokens per
  round (-0.21%, t -0.14), sampled 2.694 -> 2.690 (-0.14%, t -0.17). No effect within about +-1.3%.
* KV pool: ETP4 118,182 -> 119,339 pages (+1.0%), ETP2 135,183 -> 137,072 (+1.4%), ETP1 146,555 -> 148,637 (+1.4%).
* 12-cell 8K matrix, B C C B at each ETP (geomean over cells, 95% interval):

| ETP | Aggregate decode | Prefill | Decode ms per round, C1 / C4 / C16 | C1 prefill time |
|---|---|---|---|---|
| 4 | 1.009 (1.002-1.015) | 1.058 (1.055-1.061) | -0.9% / -2.1% / -3.1% | -9.0% |
| 2 | 1.023 (1.017-1.029) | 1.062 (1.057-1.066) | -1.2% / -1.5% / -2.8% | -7.8% |
| 1 | 1.025 (1.018-1.031) | 1.059 (1.057-1.061) | -0.3% / -1.6% / -2.7% | -7.1% |

  Aggregate decode at C8-C16 rose 2.8-4.2% at ETP4, 3.5-5.3% at ETP2 and 3.0-3.8% at ETP1. That metric is the cohort
  output rate, whose window includes the later requests' prompt fills; re-scored from the stored runs with the
  post-prefill decode rate (`decode_tail_tps`, [Serving matrix metrics](../benchmarking.md#metrics)), the same cells
  were 0.985-1.016 at ETP4, 1.002-1.047 at ETP2 and 0.996-1.029 at ETP1, all uncertain, so the rise was mostly the
  prefill gain. The aggregate decode column is the comparison as run then, C1 cells included. Prefill gained at every cell
  that resolved: 11 of 12 at ETP4 and ETP2, and all 12 at ETP1. The comparison flags C1 decode at ETP4 (greedy
  0.896, sampled 0.942) and ETP2 (greedy 0.903). That is one prompt per cell, whose tokens differ from the
  production run's after the first changed logit: its rounds were 0.9-1.9% faster, but it accepted fewer drafts
  (greedy 2.89 -> 2.59 tokens per round at ETP4, 3.07 -> 2.75 at ETP2). On the same cell at ETP1 the candidate accepted more drafts
  (2.65 -> 2.67). The paired 192-prompt test above measures acceptance; it found no change.
* ETP4 C5-C7: aggregate decode 1.031 (1.028-1.033), no regressions.
* Greedy single-session agent replays: warm decode 146.0 tok/s at 175K and 165.9 at 40K. The tokens differ from
  production's, so these are not paired.

Adopted. The router gate's lower row bands (above) are not part of it.

## Prompt reserve, FP32 wo_b partials, fewer FP16/FP32 round trips and an IQ1_M tiling (2026-12-07)

Five changes, 8x V100 at 185 W, TP8/ETP4, drafting through eight requests, each checked against the deployed build:

* **Restore chunk from the lattice bank (C3).** The prompt GEMM band's 40 MiB FP16 restore chunk was a persistent
  allocation made before the KV pool is sized. It now borrows the first 40 MiB of the lattice prefill workspace's
  bank, which is scratch used in the same stream order. KV pool 119,300 -> 120,071 pages at ETP4. Outputs identical.
* **wo_b writes its FP32 partial into the sum's send buffer (D-WOB).** On prompt rows above the decode band, cuBLAS
  writes the FP32 accumulator straight into the cross-rank sum's FP32 send buffer (`torch.mm(..., out_dtype=float32)`),
  instead of an FP16 partial that was then widened. Against FP64, the 8,192-row sum error fell from 2.94e-4 to
  2.08e-4 (relative L2). The sequence-parallel wo_b took 1.534 ms instead of 1.746 at 8,192 rows. It changes the
  output: long-context teacher-forced quality (corpus-long2, 64 documents, 292K prefill and 12K decode positions) was
  equivalent, prefill NLL -0.00127 (95% CI -0.00255 to +0.00003). The 12-cell matrix (A B B A against C3) gave
  aggregate decode 1.006 (1.001-1.012) and prefill 1.005 (1.003-1.007), with no regressed cell.
* **No FP16/FP32 round trips around the decode sums (item C).** For decode and verify rows, `dense_rows` writes the
  attention wo_b partial as FP32 (the FP16-rounded value, so the bits are unchanged), and `Collectives.sum_half` leaves
  the NCCL path's FP32 total for `hc_transition` to round as it loads. That removes 40-80 widening/narrowing nodes from
  each decode and verify graph. Outputs are identical. The server's decode time per round fell in all 12 cells (0.990-0.998;
  greedy C1 with identical rounds: 19.85 -> 19.75 ms).
* **IQ1_M gate|up tiling at 8,192 rows (EXF).** The GGUF-byte gate|up GEMM of IQ1_M experts uses tiling (7, 2)
  instead of the transcode rule's (7, 0) above 4,096 rows, at the ETP4 shape only (`DIRECT_TILING`). A full-layer
  microbenchmark gave 0.972-0.982 per round at 8,192 rows (`tests/cuda/deepseek_v41/ds41_direct_variant_bench.py`).
  Outputs are bitwise equal to the transcoded oracle. An IQ2_XXS down tiling that won the same benchmark at
  2,560-3,072 rows showed no serving gain on 2.4-3.2K-token prompts (paired median prefill 1.0014 and 1.0005), so it
  was not adopted.
* **Prompt reserve 3 GiB -> 2.25 GiB.** The worst case leaves at least 512 MiB free on every GPU. The worst case is
  two cold 1.04M-token prompts at ETP4 (one at ETP2/ETP1), two 65K decoding sessions, a 4-image request, a prefix
  resume and a 131K teacher-forced score. Prompt transients now peak at 1.44-1.98 GiB per GPU, down from the
  2.5-2.9 GiB that had sized the 3 GiB reserve. At 2.25 GiB the lowest free memory on any GPU was 833-1,273 MiB at
  ETP4 (two runs, one with a live expert placement), 931 MiB at ETP2 and 973 MiB at ETP1, with no failed request.
  KV pool: ETP4 120,071 -> **134,874** pages (+12.3%), ETP2 137,033 -> **152,608** (+11.4%), ETP1 148,598 -> **164,173**
  (+10.5%). The 128K H64 text profile keeps its separate 2.5 GiB reserve.

Item C, the IQ1_M tiling and the reserve shipped together. Against the deployed build (C3 + D-WOB), the CUDA tests passed
(279), and 24 of 24 greedy 8K prompts were token-identical. The 12-cell matrix, P X X P: aggregate decode 1.005
(0.998-1.013, lowest cell 1.002); prefill 1.008 (0.999-1.016, lowest cell 1.001; 11 of 12 cells +0.4% to +0.8%);
no regressed cell. Teacher-forced quality was the same across ETP degrees (corpus-long2: ETP2 against ETP4
equivalent for prefill and decode; ETP1 equivalent for prefill, decode inconclusive at +0.00118, CI -0.00307 to
+0.00526).

Not adopted after measurement: draft depths one higher or lower at widths 2-8 and bypass widths 8 and 10 (each 1-8%
slower in their cells), and depth 2 at widths 6-8 on ETP1 (C6-C8 0.996 and 0.989, not the +1% the rule required).

## Prompt Engram rows in the lattice bank and a packed router (2026-12-08)

8x V100 at 200 W, TP8, drafting through eight requests; source `88316b6f` against the deployed build `e649695a`.

* **Engram rows (EGR).** The Target kept a 96 MiB FP16 Engram rows buffer (8,192 rows x 6,144) per GPU, allocated
  after the KV pool is sized. Steps below the lattice threshold (decode, verify and draft graphs, prompt tails under
  128 rows) now use a 1.5 MiB buffer; prompt steps write their rows into the lattice bank after the 40 MiB restore
  chunk, under the same contract (forward-stream order, written by the lookup and read by the next projection before
  the layer's MoE overwrites the bank). The prompt reserve dropped by the same 96 MiB (2,304 -> 2,208 MiB). Outputs
  are identical (24 of 24 greedy 8K prompts token-identical). KV pool: ETP4 134,874 -> **136,725** pages (+1.37%),
  ETP2 152,608 -> **154,458** (+1.21%), ETP1 164,173 -> **166,023** (+1.13%). The worst case (two cold 1.04M-token
  prompts at ETP4, one at ETP2/ETP1, plus a 131K teacher-forced score) left at least 953 / 1,013 / 1,077 MiB free on
  every GPU at ETP4 / ETP2 / ETP1, above the 512 MiB floor, with no failed request.
* **Packed router (RL v2).** `route_local` picks each of the six experts with one 64-bit max over the key's
  order-preserving integer image above the inverted expert id (the best key, and the lowest id among equal keys),
  instead of a max, a tied-index min and a masked sum per pick; the chosen scores are recomputed from their logits
  with the same expression. Bitwise equal to the former kernel and to `route_topk` (540 checks of the packed kernel
  at one warp: ties, saturated softplus, -0.0 bias, placements, expert counts; the adopted 4-warp build again
  against the former kernel at 1-96 rows, and no trajectory change in the matrix). In serving (node traces, ETP4, rank 0) the router took 10.05 us
  per call at C1 drafted (was 11.36) and 8.67 us at C16 (was 10.72), 0.05-0.08 ms per decode round. A one-warp
  version that was faster on an idle GPU took 18.3 us in serving, where the router shares SMs with the shared-expert
  branch, so it was not used.

The 12-cell matrix (A B B A against `e649695a`, all 12 cells comparable, no trajectory change):

| ETP | Aggregate decode | Post-prefill decode | Prefill | Median decode |
|---|---|---|---|---|
| 4 | 1.000 (0.997-1.004) | 0.999 (0.985-1.014) | 0.999 (0.989-1.009) | 1.002 (0.995-1.009) |
| 2 | 1.001 (0.995-1.006) | 1.000 (0.990-1.011) | 0.999 (0.994-1.004) | 1.003 (0.994-1.012) |
| 1 | 1.000 (0.995-1.005) | 1.001 (0.991-1.011) | 0.999 (0.997-1.002) | 0.999 (0.991-1.006) |

No cell regressed; speed is unchanged within the matrix's resolution and the KV gain is the result.

## Drafting through C12 (2026-12-08)

8x V100 at 200 W, ETP4, production build `745b030d`. Steady-state concurrent decode: C requests (8K prompts, thinking
off) start together; the window opens only when the server reports all C lanes decoding and none filling, and tok/s
is the server's generated-token counter over 40 s (prefill excluded). One server per setting: depth D at every width
(drafting admitted through 16 streams) or no drafting (D0). Geometric mean of greedy and sampled, tok/s:

| C | D5 | D4 | D3 | D2 | D1 | D0 | adopted |
|---|---|---|---|---|---|---|---|
| 1 | 219 | 207 | 184 | 149 | 111 | 80 | 5 |
| 2 | 272 | 304 | 304 | 264 | 204 | 145 | 4 |
| 3 | 350 | 338 | 332 | 321 | 276 | 200 | 4 |
| 4 | 390 | 391 | 410 | 369 | 329 | 254 | 3 |
| 5 | 413 | 431 | 409 | 411 | 362 | 302 | 3 |
| 6 | 409 | 469 | 469 | 432 | 384 | 344 | 3 |
| 7 | 440 | 458 | 504 | 466 | 419 | 379 | 3 |
| 8 | 449 | 476 | 525 | 501 | 459 | 415 | 3 |
| 9 | 463 | 484 | 505 | 531 | 453 | 422 | 2 |
| 10 | 497 | 498 | 527 | 558 | 481 | 452 | 2 |
| 11 | 454 | 530 | 538 | 527 | 500 | 480 | 3 |
| 12 | 472 | 553 | 570 | 554 | 531 | 508 | 3 |
| 13 | 485 | 492 | 551 | 549 | 537 | 525 | off |
| 14 | 499 | 518 | 574 | 574 | 557 | 551 | off |
| 15 | 512 | 528 | 599 | 575 | 575 | 571 | off |
| 16 | 533 | 544 | 618 | 599 | 596 | 594 | off |

An A B B A repeat against the former production schedule (C9-C16 drafting, both visits, greedy / sampled) gained
C9 1.29 / 1.22, C10 1.26 / 1.19, C11 1.16 / 1.08, C12 1.15 / 1.10 and C13-C16 1.02-1.07; it did not confirm the
sweep's C3 = 5 (visits 0.96-1.06) or C5 = 4 (sampled 0.956), so C3 and C5 take depths 4 and 3, and C6 takes 3 (tied
with 4). A verify frame is width x (depth + 1) rows, and `dense_rows` (32 rows per weight pass) and the HC band step
at 32 rows: widths 7-10 keep their frames at 32 rows or fewer, while widths 11 and 12 exceed 32 rows at any depth of
2 or more and take depth 3 (44 and 48 rows).

In the 12-cell matrix (8K prompts, 512-token replies, synchronized start), drafting through 16 streams did not pay:
aggregate decode 0.996, post-prefill decode 0.930 (C16 sampled 0.744) and prefill 0.994 against production at ETP4.
Rounds do not draft while prompts fill, and the 512-token replies leave little steady drafting after the fills, so
C13-C16 stay ordinary. The C1-C12 table was deployed by operator decision before its own matrix validation (ETP4,
ETP2, ETP1) finished; that validation is outstanding. Drafting through 12 streams sizes draft graphs for 12 widths,
which takes KV pages from the pool (a 16-width depth-3 table left 129,940 pages against 144,127).

## Prompt reserve per ETP degree after a chunked score (2026-12-08)

8x V100 at 200 W; source `ae6c02a8` against the deployed `2edcb12a`. Allocator history over a whole worst-case run
(ETP4, snapshots every 60 s) put the largest reserved-memory jump (+480 MiB, on top of a 505 MiB logits buffer) in
the private teacher-forced score (`POST /v1/tensorfold/score`, `TENSORFOLD_PRIVATE_SCORE=1` only): full-size
log-sum-exp and top-k temporaries over an 8,192-row step's FP32 vocabulary-shard logits. The score now runs 2,048
rows per chunk; its per-row results are bitwise the same (1 to 8,192 rows, ties included). The same worst case at
the old 2,208 MiB reserve then left 1,408-1,428 MiB (ETP4), 1,272 MiB (ETP2) and 1,016 MiB (ETP1) free, against
953-1,001 / 1,013-1,036 / 1,077-1,080 MiB before. ETP1 is bound elsewhere, so the reserve is now set per ETP degree,
lowered by the smaller measured gain rounded down to 32 MiB:

| ETP | Prompt reserve | KV pages | Lowest free memory in the worst case |
|---|---|---|---|
| 4 | 2,208 -> **1,824 MiB** | 136,725 -> **144,127** (+5.41%) | 996 / 1,028 MiB (two runs) |
| 2 | 2,208 -> **1,984 MiB** | 154,458 -> **158,776** (+2.80%) | 1,032 MiB |
| 1 | 2,208 MiB | 166,023 | 1,016 MiB |

No request failed and the 512 MiB floor held on every GPU; 24 of 24 greedy 8K prompts were token-identical. Serving
speed is unaffected (only the pool size changes). Removing the 400 MiB concatenated copy of the Engram projection
gather (the largest pair of live tensors in the same trace) did not lower the binding peak (lowest free memory
980-1,001 / 1,036 / 1,080 MiB), so it was not adopted.

**The 2026-12-07 changes at every ETP degree.** Against the start of 2026-12-07 (`1cc7d868`), the deployed
`e649695a` (C3, D-WOB, item C, the IQ1_M tiling and the reserve) measured, A B B A over the 12 cells:

| ETP | Aggregate decode | Post-prefill decode | Prefill | Median decode | Cap |
|---|---|---|---|---|---|
| 4 | **1.014** (1.009-1.020) | 1.015 (1.008-1.023) | **1.010** (1.003-1.017) | 1.018 (1.005-1.031) | 185 W |
| 2 | 1.010 (0.997-1.023) | 1.016 (0.995-1.037) | 1.003 (0.991-1.016) | 1.012 (0.994-1.030) | 200 W |
| 1 | **1.012** (1.005-1.019) | 1.020 (1.009-1.030) | **1.004** (1.003-1.004) | 1.005 (1.002-1.008) | 200 W |

Each ETP's four arms ran at one cap. Greedy C1/C2 and sampled C1 changed trajectory (D-WOB changes outputs) and are
reported, not judged. No cell regressed at any ETP.

Measured and not adopted on 2026-12-08: forking the decode shared expert after routing instead of before the gate
projection (the router got 1.3 us faster per call at C1 drafted, but the 16-row routed experts slowed by 5 us per
layer beside the shared branch; ETP4 aggregate decode 0.999, 0.992-1.005), a persistent one-hot HC pre-mix instead
of a captured zeros-and-fill (the 96 us idle edge after that memset appears only under Nsight node tracing:
untraced greedy C1 took 19.62 ms per round before and 19.61 after, with identical tokens), an ETP1 trace of 16-row LL sums (the LL sum's 90th percentile was 308 us
against NCCL's 202 at ETP1, 72 at ETP4; production keeps 11 LL rows at ETP1), the wo_a split-K serving slowdown
(at most 1.2% at C1/C2, not reproducible on one GPU) and the long-context merge floor (at most 0.3%, beyond 32K
positions only).

## Hierarchical decode sums (2026-12-21)

The 8x V100 SXM2 NVLink network is two fully connected quads, {0,1,2,3} and {4,5,6,7}, plus the links i <-> i+4.
The earlier LL row all-reduce sends each rank's slice to its owner and the summed slice back. Pairs that share no
link go through a relay, so the critical path is four hops. `small_gather.hierarchical()` recognizes the topology
from every rank's NVML links. `hier_allreduce_kernel` (`src/tensorfold/cuda/small_gather.cu`) then needs three hops:

1. Each rank sends a quarter of every row to each quad peer, and each rank sums its quarter over the quad.
2. Each rank exchanges that quarter sum with its partner in the other quad.
3. Each rank publishes its rounded quarter to the quad.

It uses the same LL lines, mailboxes and generation sequence as the other small collectives. The sums associate as
(ranks 0-3 in order) + (ranks 4-7 in order) in FP32, rounded once, identically on every rank. This is not the
rank-ordered sum of the gather and LL paths, so decode replies are not bitwise those of the earlier image.
`Collectives.path` takes it first, up to 34 x 5120 per rank at ETP4 (the FP16 mailbox limit). ETP2 and ETP1 were not
measured, so they keep the LL row limits (16 and 11).

- In-graph microbenchmark, 8x V100, 200 W, 20 calls per graph, us per call; the gather, LL and NCCL columns are the
  earlier paths:

  | Shape | hier | gather | LL | NCCL |
  |---|---|---|---|---|
  | 1 x 5120 | 6.8 | 9.5 | 11.3 | 26.2 |
  | 4 x 5120 | 9.0 | – | 14.0 | 31.2 |
  | 8 x 5120 | 12.9 | – | 22.1 | 25.4 |
  | 16 x 5120 | 22.5 | – | 39.6 | 26.1 |
  | 24 x 5120 | 27.7 | – | – | 32.3 |
  | 1 x 32768 | 11.3 | – | 17.7 | 25.2 |
  | 2 x 32768 | 19.1 | – | 31.1 | 25.8 |

- Serving decode, window HS: image of `599c3837`, against production `88e2507c`. 8x V100, ETP4, production flags
  and drafting, `decode_sweep` 40 s windows. Rounds measure server time per round, which does not depend on
  acceptance; changed numerics change the text and therefore tok/s.

  | Concurrency | 24-row limit | 34-row limit |
  |---|---|---|
  | C1 | -3.1 / -3.5% | -3.1 / -3.5% |
  | C2 | -3.5 / -4.0% | -3.5 / -4.0% |
  | C4 | -4.5 / -4.7% | -4.3 / -5.5% |
  | C8 (32-row verify frames) | -0.2 / -0.2% | -0.8 / -1.0% |
  | C12 (48 rows, NCCL either way) | unchanged | unchanged |
  | C16 ordinary | -4.9 / -4.8% | -5.1 / -4.9% |

  Each cell is greedy / sampled.

- Quality, window HQ (image of `2333dd1a` against `88e2507c`, corpus-v1.ds41, 16 documents):
  - Prefill was identical (nll 1.14061; prefill sums use NCCL).
  - Decode was equivalent: nll 0.77691 -> 0.77702, d +0.00011, 95% CI [-0.00039, +0.00072], top-1 agreement 0.9974.
  - The smoke checks passed (text, thinking, vision, parallel tools).
- The 8-GPU `tests/cuda/test_sm70_small_gather.py` passed: bitwise against the halves' ordered FP32 sums, FP16 and
  FP32 outputs, special values, inside a captured graph, from a fresh generation and near the 32-bit generation wrap.

### Bulk variant for 41-64 rows

Superseded on 2026-12-22 by sums over 128-byte lines and removed
([One launch per stage of a decode layer](#one-launch-per-stage-of-a-decode-layer-2026-12-22)).

LL lines carry 8 payload bytes in 16, so past about 28 rows the hierarchical path loses to NCCL. `hier_bulk_kernel`
runs the same three stages with plain 16-byte stores in its own mailbox (FP32 partials of up to 64 x 5120 per rank,
4.6 MB per GPU), and publishes each (row, column segment) unit with one system-scope release/acquire flag per stage
and sender, the pattern of the bulk all-reduce. Its sums are bitwise the hierarchical path's. `Collectives.path`
takes it first from 41 to 64 x 5120 per rank, at ETP4 only.

- In-graph microbenchmark (window k2, same setup as above), us per call:

  | Shape | hier bulk | NCCL | hier |
  |---|---|---|---|
  | 16 x 5120 | 27.5 | 26.1 | 22.4 |
  | 32 x 5120 | 41.3 | 34.3 | 42.9 |
  | 40 x 5120 | 48.9 | 41.2 | – |
  | 48 x 5120 | 54.1 | 66.1 | – |
  | 64 x 5120 | 66.8 | 73.3 | – |
  | 80 x 5120 | 84.3 | 81.6 | – |
  | 8 x 32768 | 55.9 | 67.4 | – |

- Serving decode, windows HB and HB2: image of `c1795571` with the thresholds as experiment switches, A B B A.
  Production flags and drafting, server ms/round, greedy / sampled:
  - 41-64 rows against NCCL: C11 (44-row verify frames) -3.2 / -3.4%, C12 (48 rows) -3.2 / -3.1%, C8 unchanged.
  - From 25 rows instead (also replacing the hierarchical path at C8-C10, 27-32 rows): 0.997-1.004, no gain.
- Quality: the sums are bitwise those of the hierarchical path (8-GPU test, 1-97 rows and inside a captured graph),
  whose decode quality window HQ found equivalent.
- The 8-GPU `tests/cuda/test_sm70_small_gather.py` passed with the bulk variant (window k2).

### Fused MoE partial add

`Target.moe` adds the routed and shared experts' FP16 partials (`add_halves`: `a.float() + b.float()`) before the
cross-rank sum. On the hierarchical and bulk paths `Collectives.sum_half_pair` passes the second partial as an FP16
addend instead: the all-reduce kernel reads both partials and forms the same FP32 sums, so the results are bitwise
those of `sum_half(add_halves(a, b))` and each MoE layer runs one launch fewer. Other paths keep the separate add.

- Serving decode, window HA: image of `42bd9fc1`, hierarchical path only, against production `5b8b1898`. A B B A,
  server ms/round, greedy / sampled: C1 -0.1 / -0.1%, C2 -0.2 / -0.2%, C4 -0.1 / -0.1%.
- Quality: bitwise (8-GPU worker test: FP16 pairs at 1/6/25 rows on the hierarchical path, 7/48 rows on the bulk
  path, both against the oracle of the summed pairs).

### V3 mHC transition through 64 rows

`band.HC_ROWS` (the fused V3 HC transition: `parts3` + per-token `finish3`) rose from 32 to 64 rows, so the C9-C12
verify frames (36-48 rows) no longer take the windowed per-token kernels. The two forms give bitwise the same results
(`tests/cuda/deepseek_v41/test_ds41_hc_transition.py` through 65 rows against the windowed kernels, and the V3
split sweep at 48 and 64 rows).

- Isolated calls: one V100 at 200 W, CUDA graphs of 40 calls with distinct fn / residual tensors, whole
  `hc_transition`, V3 vs windowed: M36 38.7 vs 50.3 us, M40 41.7 vs 64.6, M48 48.6 vs 70.5, M64 65.3 vs 81.0.
- Serving decode, window HC: image of `6083fa8a` against production `7ecc3f57`, A B B A, server ms/round, greedy /
  sampled per B arm against the mean of the two A arms: C9 0.0 / 0.0..+0.1%, C10 +0.1 / -0.1..-0.2%, C11
  -2.8..-3.1 / -2.9..-3.1%, C12 -2.7 / -2.7%.
  Tokens per lane-round unchanged within run-to-run noise.
- GPU tests: test_ds41_hc_transition.py and test_deepseek_v41_mhc.py, 311 passed.

### Decode launch and dense-kernel reductions (2026-12-21)

One change set on top of the 64-row mHC transition, target arithmetic bitwise unchanged:

- Dense row GEMMs (`ds41_dense`): 8-warp groups use one activation staging buffer when two do not fit shared
  memory, so 17-32 verify rows stream each weight once instead of twice (same MMA order). Launches of 41-64 rows run
  as one grid of paired 32-row halves (adjacent CTAs share the weight reads in L2); the halves
  count is a template parameter, so the one-pass kernels keep their former register counts (`ptxas`: all 36
  instances unchanged). 33-40 rows keep two passes: paired, they measured slower (since
  2026-12-22 they pair two halves of 3 tiles: [Rows by confidence](#rows-by-confidence-2026-12-22)).
- Graph glue: the per-round `torch.zeros` pre rows (a memset node; the 0.1 ms of idle GPU after it appears only under node
  tracing) became one copy; the drafter's tap rows, frame validity/positions, RoPE tables, speculative validity mask
  (`band.spec_valid`), window-ring insert (`ring_insert`), verify argmax packet (`tp_rows_triton.row_packet`) and
  Markov draft steps each take one launch instead of ATen chains (bitwise by construction; tests compare each with
  the expression it replaced, including NaN, infinities, -0.0 and cross-block ties).
- `_route_local` runs at 2 warps (same bits at any warp count).
- Drafter MoE sums of FP32 partials use the hierarchical / low-latency path with an FP32 receive instead of NCCL's
  ring: the drafter's FP32 association changes (draft proposals only; acceptance is the contract).

- Serving decode, window G5: image of `c3cf61b1` against production `5962c4bd`, A B B A, server ms/round, greedy /
  sampled per B arm against the mean of the two A arms: C1 -1.9 / -2.0%, C2 -0.8 / -0.9%, C4 -0.5 / -0.7%, C8 -0.3 /
  -0.5%, C9 -0.5 / -0.7%, C10 -0.8 / -0.6%, C11 -0.8 / -0.5%, C12 -0.7 / -0.9%. Tokens per lane-round unchanged within
  run-to-run noise (greedy C1 4.73 vs 4.70, sampled 3.29 vs 3.27).
- An earlier stack with the halves count as a runtime argument (window G4) was 0.1-0.25% slower at C8-C10: the extra
  registers cost occupancy in every instance; the template parameter removed that loss.
- GPU tests (dense rows incl. 33/40/41/48/64-row row invariance, decode band, DSpark glue / speculation, row packets,
  round and device sampling): 124 passed, 1 skipped.
- Measured and not adopted: fused split-key target decode attention (C2 +1.2% and C1 acceptance -17%), a fused
  drafter stage attention on tensor cores (gain at most 0.15% from two requests, a loss at one, more FP16 cut
  mismatches against FP64), and a lane-sequential FMA GEMV for the drafter's small projections (10-20% slower).

Follow-up, drafter first stage (`FUSED_STAGE0_MAX_REQUESTS`, until 2026-12-22): with up to 8 requests the DSpark head's first stage runs
its mHC mixes, collapse / expand and MoE through the same fused kernels as stages 1-2 (its attention stays
requestwise) instead of the exact FP32 stage-0 path; more requests keep that path (static per CUDA graph). This
changes draft proposals only; acceptance is the contract.

- Serving decode, window D0D: image of `35496e9a` against production `1762a80a`, A B B A, greedy / sampled: C1 -0.6 /
  -0.65%, C2 -0.55 / -0.6%, C4 -0.4 / -0.6%, C8 -0.2 / -0.05%, C9 and C12 unchanged (they keep the exact path).
  Earlier windows of the same change at every C (D0, D0B, D0C) agreed through C8; at C9-C12 they showed no gain and
  0.8-1.3% lower C12 acceptance, hence the 8-request limit. Tokens per lane-round unchanged (greedy C1 4.74 vs 4.73,
  sampled 3.29-3.30 vs 3.29).

Follow-up, expert usage from verify rounds and a request-major Markov grid: rank 0 counts routed experts in 1 of
64 DSpark verify rounds (the flag rides the round's existing upload; padding lanes are not counted) and drains the
counters off the serving stream (see [Routed expert placement](#routed-expert-placement)); the history bookkeeping
releases the GIL every row. The DSpark Markov kernels run on a (request, block) grid (same programs and bits; B8
56 -> 44 us, B12 79 -> 63 us per call).

- Serving decode, window B5: image of `f723f5af` against production `5aa899d3`, A B B A, greedy / sampled: C1 +0.03 /
  +0.05%, C2 0.0 / -0.1%, C4 +0.05 / +0.1%, C8 -0.05 / -0.05%, C9 -0.05 / +0.05%, C12 +0.05 / +0.2%; tokens per
  lane-round unchanged. A route_local microbenchmark puts the counting check at +0.03-0.08 us per layer call on rank 0.
  The B arms recorded about 27k decode routes per layer in the window (production arms: none from verify rounds).
- GPU tests: `test_ds41_decode_band.py`, `test_ds41_verify_graph.py`, `test_ds41_markov_keyed.py`,
  `test_dspark_glue.py`, `test_dspark_speculation.py`, `test_deepseek_v41_expert_balance_oracle.py`: 172 passed. A
  serving arm with `TENSORFOLD_DS41_TEST_EXPERT_REBALANCES=3` committed three live placements under drafted C1/C4
  traffic without errors.
- Measured and not adopted: a re-measured decode-MoE fragment schedule (0.1-0.3% shorter C2-C9 rounds, but
  0.15-0.25% longer C1 rounds in two windows, cause not isolated); FP32 hierarchical row pieces for the drafter's
  stage-0 planes (no gain, changes drafts).
- GPU tests (DSpark glue / speculation, decode band): 52 passed.

## Index scores on the tensor cores (2026-12-21)

Every decode and verify row scores its share of the visible index keys for 32 heads: an eighth of the keys at the
index sources (layers 2, 8, 14 and 20), an eighth of the candidate pool at the pool's consumers (24, 28, 32, 36). At
long context this was most of the index pipeline: in the 2026-12-05 single-GPU bench, 73% of the rank-local index
kernels' time per round at 6 rows and 175K positions, and 82% at 640K. The Triton kernels computed the dots as FP32
FMAs, one 64-key block per SM at a time in about 15 us.

`src/tensorfold/cuda/sm70/ds41_index_scores.cu` replaces both (`index_shard.shard_scores`, and
`mu_reindex.candidate_scores` with the `-inf` fill):

* The dots run on the tensor cores (`mma.sync.m8n8k4`, FP16 operands, FP32 accumulation). They are exact: a query
  group and a key group are each E2M1 values with one power-of-two scale, so a 32-term sum needs 13 bits. The scaling,
  roundings, weights and FP32 head-sum order are those of the replaced kernels, so the scores keep their bits.
* Three programs of four warps share an SM (168 registers each; the replaced kernel's 255 allowed one). A row's 32
  queries are staged once per program, and scores stay in registers.
* Each launch divides its programs over the rows by their key blocks, read on the device. A long row beside short ones
  gets most of the programs, where each row used to get the same number.

Status:

* The compiled kernel was compared with the replaced kernels' compiled PTX in a CPU emulator (300 cases: random, tied
  and adversarial keys, query scales from FP16 underflow to overflow, special weights, mixed lengths): equal in every
  output bit, and in the FP32 head sums before their last rounding.
* One V100 (2026-12-22, 200 W, 134 tests): the bit-exactness grid passed, and in the 292-cell bench
  (`tests/cuda/deepseek_v41/ds41_index_scores_bench.py`: 1 to 64 rows, 8K to 1M keys, equal and mixed lengths) no bit
  differed and no cell was slower. New over old time: median 0.125, geometric mean 0.163, worst 0.660. Six rows at
  1M keys: 2,681 to 210 us at a ratio-1 source, 1,258 to 111 us at a ratio-2 source, 47 to 10 us at a pool consumer.
* `WAVE = 12` programs per SM had the lowest summed time of 3, 6, 9, 12, 18 and 24.
* Head-sharded scores (4 heads per rank, FP32) keep the Triton kernels. They serve only frames that mix prompt rows
  with entries of up to 8 rows.

Serving decode, window W3 (2026-12-22, eight V100s at 200 W, TP8/ETP4, RotorQuant Q4, 1214 checkpoint and drafter,
sampled at temperature 1, public corpus): image of `98bd390b` against production `95d34ef3`, A B B A. The new image
also has DSpark run-ahead under an idle reply grammar and route maps on every layer
([Routed expert placement](#routed-expert-placement)). Mean milliseconds per round; both pairs agree in every cell,
and repeats differ by about 0.1% (1.2% in the 64K strict cell of the production image):

| Context, streams | Production | New | Round | Tokens/s |
|---|---:|---:|---:|---:|
| 8K, 1 | 18.48 | 18.45 | -0.1% | +0.2% |
| 8K, 2 | 23.49 | 23.22 | -1.2% | +1.2% |
| 8K, 4 | 28.80 | 28.49 | -1.1% | +4.3% |
| 8K, 8 | 44.50 | 43.86 | -1.4% | +2.0% |
| 64K, 1 | 19.61 | 19.16 | -2.3% | +1.6% |
| 64K, 4 | 30.55 | 29.30 | -4.1% | +4.7% |
| 256K, 1 | 21.10 | 19.58 | -7.2% | +5.9% |
| 256K, 4 | 34.03 | 30.12 | -11.5% | +13.5% |
| 256K, 8 | 53.61 | 46.24 | -13.7% | +10.5% |
| 704K, 1 | 23.89 | 19.92 | -16.6% | +18.5% |
| 8K, 1, strict tools while thinking | 19.58 | 18.43 | -5.9% | +7.6% |
| 8K, 4, strict tools while thinking | 32.46 | 28.50 | -12.2% | +13.4% |
| 64K, 2, strict tools while thinking | 27.12 | 23.97 | -11.6% | +8.9% |

The strict 8K rows isolate the run-ahead (the plain 8K rows show what the other changes give there): a request with
strict tools now decodes as fast as one without while its grammar is idle. Tokens/s also carry the sampled replies'
own acceptance, which differs by a few percent between runs. Eight strict-tool calls returned valid arguments in
every arm.

## Drafting beside a long prompt (2026-12-22)

Until this change a request being filled over several scheduler turns switched every other request to ordinary
one-token rounds (fill bypass width 2). Window FIN1 compared three arms in the order A C E E C A on eight V100s at
200 W (TP8/ETP4, RotorQuant Q4, 1214 checkpoint and drafter, sampled at temperature 1, public corpus): production
`95d34ef3` (A), and one image of `ca089f03` with fill bypass width 2 (E) and 13 (C). The new image has the faster
[prompt index scans](#prompt-index-scans-at-long-context) and [index scores](#index-scores-on-the-tensor-cores-2026-12-21),
the corrected prompt-group planner, first tokens and masked rows drawn on the device, and drafting beside fills as
the only difference between C and E. Means of two visits.

Prompts with nothing decoding, and decoding with nothing filling (the new image, both widths):

| Context | Cold prompt, tokens/s | Its first token | 20K append, tokens/s | Decode, 1 stream | 4 streams | 8 streams |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 5,320 -> 5,349 | 1.5 -> 1.5 s | 5,145 -> 5,304 (+3%) | +0% | -5% | +8% |
| 64K | 5,103 -> 5,239 (+3%) | 12.0 -> 11.7 s | 4,669 -> 5,130 (+10%) | +3% | +1% | +2% |
| 256K | 4,302 -> 5,057 (+18%) | 68.4 -> 58.4 s | 3,322 -> 4,693 (+41%) | +7% | +19% | +23% |
| 700K | 3,284 -> 4,702 (+43%) | 224.4 -> 157.5 s | 2,232 -> 4,185 (+87%) | +19% | +44% | +41% |

Decode tokens/s also carry the replies' own acceptance; the 8K cells' rounds are the same length in both images.

Beside a 20K-token append that fills while the other streams decode:

| Context, live streams | Decode, tokens/s: A / E / C | Prompt, tokens/s: A / E / C | Tokens the live streams get in equal time, A = 1: E / C |
|---|---:|---:|---:|
| 8K, 1 | 11.2 / 14.7 / 26.7 | 4,606 / 4,752 / 4,475 | 1.58 / **1.89** |
| 8K, 4 | 42.6 / 42.7 / 88.3 | 4,535 / 4,704 / 4,126 | 1.16 / 1.15 |
| 8K, 8 | 72.2 / 73.4 / 158 | 4,400 / 4,587 / 3,560 | **1.16** / 1.03 |
| 64K, 1 | 11.4 / 11.7 / 26.0 | 4,266 / 4,699 / 4,395 | 2.27 / **2.67** |
| 64K, 4 | 40.5 / 43.3 / 91.9 | 4,123 / 4,549 / 3,983 | 1.68 / **1.83** |
| 64K, 8 | 73.6 / 74.9 / 156 | 3,952 / 4,387 / 3,384 | **1.30** / 1.25 |
| 256K, 1 | 14.8 / 13.2 / 25.1 | 2,842 / 4,322 / 4,055 | 3.96 / **4.12** |
| 256K, 4 | 49.9 / 43.9 / 94.4 | 2,727 / 4,190 / 3,634 | 3.32 / **3.39** |
| 256K, 8 | 93.9 / 77.4 / 173 | 2,532 / 4,019 / 3,067 | 2.36 / 2.38 |
| 700K, 1 | 12.8 / - / 34.8 | 1,925 / - / 3,517 | - / 6.29 |
| 700K, 4 | 44.9 / - / 95.1 | 1,804 / - / 3,202 | - / 4.93 |

The last column counts the live streams' tokens from the prompt's arrival until the slowest arm has filled it: a
shorter fill returns them to full speed sooner. Drafting wins it up to four live streams and loses it at eight at 8K
and 64K. With twelve live streams and one fill every arm runs ordinary rounds. Closed-loop sessions of four turns with
mixed appends agree (total turn time, and the mean time to first token):

| Context, sessions | E over A: turns, first token | C over A: turns, first token |
|---|---:|---:|
| 8K, 2 | 0.965, 1.02 | 0.962, 0.97 |
| 8K, 4 | 0.957, 0.99 | 0.971, 0.99 |
| 8K, 8 | **0.952**, 1.01 | 0.975, 1.64 |
| 8K, 12 | **0.924**, 1.01 | 0.938, 2.01 |
| 100K, 2 | 0.933, 0.85 | 0.943, 0.91 |
| 100K, 4 | 0.880, 0.83 | **0.833**, 0.83 |
| 100K, 8 | **0.877**, 0.64 | 0.923, 1.00 |
| 100K, 12 | **0.893**, 0.91 | 0.909, 2.07 |

**Adopted: fill bypass width 6.** Rounds beside a long fill draft with up to five admitted requests (the fill
included) and run ordinarily from six. Each side of that width is the measured arm with the same rule; five to seven
admitted requests were not measured themselves, and neither was fill width 2 at 700K. In the 12-cell 8K matrix E
against A: aggregate decode 1.001 (0.985-1.018), prefill 1.012 (1.007-1.016), no cell regressed; C lost 5.0% of
prefill there (13-15% at twelve requests). Under the adopted rule the 99th percentile of the live streams' token
gaps beside a fill stayed at or below 193 ms in all 24 cells up to 256K (production: up to 270 ms, above 200 ms in
10 cells) and at or below 215 ms with one and four streams at 700K (production: up to 308 ms); eight streams at 700K
were measured only with fill width 13 (293 ms; production 308). Greedy replies at 700K were identical in all four
runs of A and C.

## Rows by confidence (2026-12-22)

Until this change every stream of a drafted round verified the same number of drafts, one depth per stream count. Now each stream drafts five tokens, the checkpoint's confidence head scores
them, and the likeliest drafts of all streams share the round's rows ([settings](#experimental-dspark-at-native-context)).
Eight V100s at 200 W, TP8/ETP4, RotorQuant Q4, 1214 checkpoint and drafter, 8K prompts of the public corpus.

**One to seven streams**, steady concurrent decode of 4 to 8 prompt groups, greedy and sampled, paired by group
(tokens/s ratio, standard error). "Menu": the device picks one of the listed row counts each round.

| Streams | Best fixed row count over depths | Adopted | Adopted over the fixed count | Adopted over depths |
|---:|---:|---|---:|---:|
| 1 | 6 rows: 0.998 | 6, and 16 when a copy is staged | - | see copies |
| 2 | 8 rows: 1.060 | menu 8/12 | 1.039 (0.012) | 1.102 (0.012) |
| 3 | 13 rows: 1.034 | menu 8/14/16 | 1.044 (0.008) | 1.079 (0.009) |
| 4 | 16 rows: 1.061 | 16 | - | 1.061 |
| 5 | 24 rows | menu 16/24 | 1.043 (0.006) | - |
| 6 | 24 rows | 24 (menu 16/24/32: 1.009, within two standard errors) | - | - |
| 7 | 32 rows | menu 24/32 | 1.074 (0.011) | - |

**Eight to sixteen streams**, one 40 s window per mode, mean of greedy and sampled tokens/s. Adopted: the highest mean,
or a smaller count within 1.2% of it (the spread of repeats), whose rounds are shorter. 13 and more streams keep
ordinary rounds (below).

| Streams | Depths (13+: ordinary rounds) | Row counts tried | Adopted |
|---:|---:|---|---|
| 9 | 544 | 32: 588, 40: 558 | 32 |
| 10 | 560 | 30: 597, 32: 604, 40: 589 | 32 |
| 11 | 568 | 32: 621, 40: 606, 48: 613 | 32 |
| 12 | 594 | 32: 632, 40: 649, 48: 635 and 664 | 40 |
| 13 | 554 | 40: 636, 48: 658, 52: 646, 56: 633 | ordinary |
| 16 | 630 | 52: 690, 64: 684 and 699 | ordinary |

**Copied drafts.** On 36 replayed turns of public coding-agent sessions, one stream, sampled: over the 25 turns whose
text was identical with and without copies the decode speed ratio was 1.037 (90% interval 1.009-1.072), with 517 rounds
in place of 552. On the corpus prompts above, which rarely repeat themselves, copies changed nothing at two and three
streams (0.999, 0.995).

**Dense passes of three 8-row tiles.** `ds41_dense` runs 17-24 rows in one pass of 3 tiles instead of 4, 33-40 as paired
halves of 3 (before: two passes) and 41-48 as paired halves of 3 instead of 4. The outputs are the same bits; per layer
13-15%, 12-13% and 16-17% faster.

A frame costs about 13.8 + 0.57 rows + 1.2 streams + 1.6 (8-row tiles - 1) ms.

**The whole change against the previous production build** (two visits each, A C C A; C also drafted at 13-16 streams,
48 to 52 rows):

| Workload | C over A |
|---|---|
| Matrix, cold 8K prompts, 512-token replies, 1-16 streams: decode | 1.025 (95% 1.018-1.032), every cell 0.997-1.061 |
| The same: prefill | 0.998 (0.990-1.006) |
| Steady decode, tokens/s, greedy / sampled: 6 streams | 1.121 / 1.065 |
| 8 streams | 1.069 / 1.057 |
| 14 streams (drafted against ordinary rounds) | 1.172 / 1.109 |
| 16 streams (drafted against ordinary rounds) | 1.122 / 1.064 |
| Replayed coding-agent turns, median turn's decode speed: 1 / 2 / 4 streams | 0.998 / 1.07 / 1.08 |
| Closed-loop sessions, total turn time, 8K and 100K contexts: 2 sessions | 0.971, 0.998 |
| 6 sessions | 0.989, 0.960 |
| 12 sessions | 0.987, 1.042 (visits of one build differ by up to 1.05) |
| 16 sessions | 1.017, 1.025 |

Sixteen sessions take longer with drafted rounds although steady decode at that width is faster, and the matrix's
16-stream cells decode no more in all, so rounds from 13 admitted requests stay ordinary, as before.

## One launch per stage of a decode layer (2026-12-22)

A decode layer was a chain of about thirty small kernels. Between them the GPU idles for about 1.5 us each, every kernel
reads its operands again, and some of them moved the weights at a third of the memory's speed. Node traces of the
previous build put 7% of a one-stream round in such gaps and another 11% in transfers and waits for other GPUs. A decode
layer of up to 64 rows now runs these kernels, each a single launch (`tensorfold.cuda.sm70`):

| Kernel | Does, in one launch | Before |
|---|---|---|
| `ds41_hc` | hyper-connection expand, the next boundary's mixes, the normalized collapse | one launch that read each residual twice |
| `ds41_query` | query norm, `wq_b`, RoPE and H64 basis; window row norm, RoPE, RotorQuant row, and its place in the ring | 7 launches |
| split attention (`onecat_ds41_fused`) | a token's heads on several blocks, scores to the rotated FP8 output | 2-3 launches, one block a token |
| `ds41_route` | gate projection, top-6, the local experts, usage counts | 2 launches |
| `ds41_experts` (ETP4) | the routed experts from activations to each route's row | 4-5 launches |
| `sum_terms_pair` | the ranks' sum, which adds up the routes' rows and the shared expert's itself | 2-3 launches |

They share one device: about 80 blocks (one an SM) that wait for each other inside the kernel (`ds41_meeting.cuh`) where
a value needs all columns, instead of ending the launch. No two such kernels may be in flight on a GPU at a time.
Cross-GPU sums from 7 rows send 128-byte lines with their own generation number instead of 16-byte ones.

The DSpark draft head runs on the same kernels: its weights are the checkpoint's 8-bit values with their exact scales
(`ds41_dense` format E8), its attention is one launch (`ds41_draft_attention`), as are the context rows of up to 64
verified tokens (`ds41_draft_context`), its experts run on tensor cores (`ds41_draft_experts`), and the five Markov steps
with the exchange of the ranks' maxima are one launch (`ds41_draft_tokens`). Drafting needs the small NVLink
collectives; a node without them cannot use `--draft-method dspark` at eight ranks.

Kernel times on one V100 (microseconds, CUDA graphs):

| | 1 | 4 | 8 | 16 | 32 | 64 rows |
|---|---:|---:|---:|---:|---:|---:|
| router, two launches | 12.0 | 16.4 | 24.2 | 23.4 | 34.9 | 58.4 |
| `ds41_route` (from 3 rows) | - | 14.7 | 15.6 | 17.8 | 23.7 | 38.5 |
| query and window row, separate | 22.4 | | 23.4 | 26.1 | 33.2 | 48.9 |
| `ds41_query` | 14.2 | | 14.6 | 18.1 | 25.8 | 39.2 |

The draft head's forward went from 4.5 to 1.2 ms at one request, 4.5 to 2.1 at eight and 6.9 to 3.2 at sixteen, and the
context rows of four verified tokens from 653 to 116 us. The routed experts take 0.66-0.86 of the separate launches' time
from 3 rows.

A layer's kernels are about 400 KB of machine code, and the 6 MB L2 cache holds code as well as data. A kernel whose code
is no longer there starts 4-10 us later. On one V100 the code survived up to about 3 MB of ordinary reads and writes
between two uses of a kernel and was gone from 4 MB, while a layer reads tens of MB of weights. Evict-first reads and
writes (PTX `.cs`) never displaced it, whatever their amount, so these kernels read weights that way, and each large
buffer by its last reader. PTX defines the operator as a performance hint that does not change memory ordering. Rounds in
one node trace each, before and after (profiler attached, greedy): 15.6 to 13.6 ms at one stream, 21.7 to 19.9 at four,
31.3 to 30.5 at eight, 20.4 to 19.2 at sixteen (ordinary rounds). From about 24 rows a layer still moves enough ordinary
data to lose part of its code.

The results are not the former kernels' bits: sums keep FP32 where the former launches rounded to FP16 between them, and
the summation order differs. Each kernel's GPU test bounds its error by the replaced kernels' or by an FP64 reference.

**Serving** (source `a89552d8` against `471e06a8`, eight V100s at 200 W, ETP4, RotorQuant Q4, 1,048,576-token context;
one visit of the former build, two of the new one where marked *):

| | change |
|---|---|
| decode per stream, 8K prompts at 1-16 requests, greedy and sampled * | +15.6 to +39.5%, geometric mean +25.6% |
| decode of all streams together, same cells * | +30.5 to +61.2%, geometric mean +42.9% |
| prefill, same cells * | -0.3 to +4.3%, geometric mean +2.5% |
| time of a steady decode round, 1 / 2 / 4 / 8 / 12 / 16 streams, sampled | 18.5 / 21.2 / 28.8 / 44.3 / 53.2 / 25.5 ms to 13.3 / 14.7 / 19.4 / 30.2 / 36.8 / 18.9 ms |
| replayed coding-agent turns, one at a time | 1.39x the speed (median; tenth percentile 1.16x) |
| summed turn time of 2 / 6 / 12 / 16* sessions, 8K contexts | -12 / -10 / -8 / -8% |
| the same, 100K contexts | -16 / -6 / -7 / -6% |
| 2K and 20K prompts beside four live streams at 64K | -1.0 and -0.3% tokens a second; largest gap 175 ms (former 172) |
| target KV pool | 166,836 pages (former 137,692), as ETP4 now loads compact down banks only |

At 6 and 12 sessions the 99th percentile of the gaps between tokens rose (8K contexts 176 to 200 and 216 to 260 ms; one
visit each); at 16 it was within 4% (two visits). Most of these gaps are 250-350 ms and shared by all streams, in both
builds.

Quality, teacher-forced on corpus-v1: the prefill NLL is equivalent (-0.0010, 95% interval -0.0043 to +0.0006). The decode
NLL changed by +0.0012 (-0.0034 to +0.0057), which this corpus cannot tell from none. A worst case of two cold
1,048,576-token prompts, a 131K-token score and four images left 1,492 MiB free on the fullest GPU. Three live expert
placements held admissions for 0.1 s each and left the round times unchanged.

Drafting at 13-16 streams (40 to 52 verify rows) was tried again on these kernels. Steady decode was 11-22% faster at 14 and
16 streams, but 16 closed-loop sessions took 0.1-0.3% longer in the mean of two visits, so ordinary rounds stay from 13.

## Fuller launches, and masks beside the forward (2026-12-23)

The kernels of the previous section still met at boundaries where the GPU idled: two or three launches for a layer's
attention, separate ones for every step of the compressor and of an indexer layer's selection, the cross-GPU sum apart from
the transition that adds it, and a chain of small tensor operations between two verify frames. For up to 64 decode rows
these now run as follows:

| Kernel | Does, in one launch | Before |
|---|---|---|
| `ds41_query` | from the attention's input rows to the query in the basis, the window row, an indexer layer's index query and head weights | the input projections, the index query's projection, norm and RoPE, and the head weights each apart |
| `ds41_attend_rows` (from 24 rows, compressed layers; [removed since](#attention-in-separate-launches-again-2026-12-24)) | from the query to the hidden rows' partial sums | 3 launches |
| `ds41_index_select` | a rank's scores to its candidates; in a second launch, the ranks' candidates to the top k ([one launch for all since](#the-decode-indexer-in-one-launch-2026-12-23), but for whole rows of the 1M class) | several each |
| `ds41_compress` | the compressor's projections, pooling, norms, RotorQuant row and index key, into the pages | a launch for each |
| `ds41_hc` | also makes the cross-GPU sum of the branch it adds, and reads the summed rows where they arrive | 2 launches |
| `ds41_round` | a frame's packet of maxima, keyed draws and status; the acceptance; the commit with the next frame's rows | tensor operations |

A frame computes its rows' RoPE cosines and sines once for all layers.

Verify rounds now also run ahead while a reply grammar constrains tokens. A frame posts the drafts it verifies to host memory
before its forward starts; rank 0 computes the grammar's masks from them while the GPUs compute, sends every rank its own
tokens' bits, and the packet launch runs again under them. The rounds under a grammar then are as long as others.

Tried and not kept: the router, shared expert and routed experts in one launch, and the draft head's attention and experts
in one launch each. Repeated alone they were 3-5 us faster; in a whole pass they were slower, because a launch repeated by
itself finds its code and weights in the caches.

**Serving** (source `030c4da8`, in the second visits of the 16-session and 20K-prompt rows its successor `33716271`, whose
scores are the same to the bit, against `99cdbc82`; eight V100s at 200 W, ETP4, RotorQuant Q4, 1,048,576-token context; two
visits of each build where marked *):

| | change |
|---|---|
| decode of all streams together, 8K prompts at 1-16 requests, greedy and sampled * | +1.6 to +22.9%, geometric mean +4.6% |
| prefill, same cells * | +0.2 to +1.1%, geometric mean +0.9% |
| time of a steady decode round, 1 / 2 / 4 / 8 / 12 / 16 streams, sampled | 13.2 / 14.6 / 19.4 / 30.1 / 36.9 / 18.9 ms to 12.2 / 13.9 / 18.7 / 29.0 / 35.4 / 18.1 ms |
| time of a round under a strict JSON schema, 1 / 2 / 4 streams, sampled | 14.8 / 17.1 / 22.3 ms to 11.9 / 13.4 / 18.7 ms |
| tokens a second under a strict JSON schema, 1 / 2 / 4 streams, greedy and sampled | +22 to +77% (replies differ, and so do the drafts kept) |
| replayed coding-agent turns, two at a time | 1.08x the speed (median) |
| summed turn time of 2 / 6 / 12 / 16 sessions, 8K contexts (12: one visit) * | -4 / -2 / -2 / -2% |
| the same, 100K contexts (12: one visit) * | -8 / -9 / -5 / -2% |
| rounds of four 64K streams beside a 20K prompt * | 121.0 to 119.5 ms; largest gap 180 ms (former 181) |

With one 20K prompt beside four streams the tokens a second varied by 40% between visits of either build: sampled replies keep
between 2.3 and 3.5 tokens a round there, so the row above compares the rounds.

A worst case of two cold 1,048,576-token prompts, a 131K-token score and four images left 1,648 MiB free on the fullest GPU.

Quality, teacher-forced on corpus-v1 with both builds under one expert placement: the prefill scores are identical at 4,497 of
4,522 positions (+0.0002 nats a token), and the decode NLL changed by -0.0057 (95% interval -0.0118 to -0.0003). Scores of one build
under two expert placements differ at almost every position (rms 0.26 nats, mean -0.0065, interval -0.0143 to +0.0021): the
placement decides which GPU adds up which experts, and so the rounding of the sums. Compare builds under one placement, and
since the [second copies](#a-second-copy-of-the-busiest-experts-2026-12-23) with the same balance state file.

## Lighter ordering, and wider gathers (2026-12-23)

* **Lighter ordering.** Kernels whose blocks meet or count finished tiles (`ds41_meeting.cuh`, the experts, the split dense
  products) order their memory with release and acquire operations instead of full fences, and the merged attention
  launch loads its output weights before it waits for the other blocks.
* **Gathers on 128-byte lines.** (Most selections [make them inside their one launch](#the-decode-indexer-in-one-launch-2026-12-23)
  since, on the same mailbox.) The decode indexer's gathers of up to 529,920 bytes a rank (64 rows of the 32,768-position
  class, or the 1M class's candidates of 43 rows) use the small all-gather's NVLink routes with 128-byte lines, 120 bytes of
  them payload, where the former 16-byte lines held 8 bytes of payload and larger gathers went through NCCL. Of a row's scores
  only the bytes of its visible key blocks are sent (`ds41_index_scores` writes the counts). The mailbox takes 9.0 MB (8.6 MiB)
  a GPU.

Results keep their bits.

**Serving** (source `572783b0`, from which the merged code differs in type checks, one error message's condition and comments,
against `33716271`, whose code is that of `00ddb46b`; eight V100s at 200 W, ETP4, RotorQuant Q4, 1,048,576-token context, 8K
prompts, greedy and sampled replies of the same prompts; two visits of each build, one at 16 streams):

| streams | time of a decode round | change (two standard errors) | tokens a second of all streams, sampled |
|---|---|---|---|
| 1 | 12.13 to 11.99 ms | -1.2% (0.1) | 254 to 257 |
| 2 | 13.62 to 13.51 ms | -0.8% (0.1) | 431 to 435 |
| 4 | 18.52 to 18.37 ms | -0.8% (0.1) | 649 to 655 |
| 8 | 28.74 to 28.32 ms | -1.5% (0.1) | 813 to 826 |
| 16 | 17.96 to 17.69 ms | -1.5% (one visit) | 888 to 901 |

Prompts (one visit of each build): over 16 kinds of prompt work, new prompts of 8K to 200K tokens and 2K or 20K tokens appended
to them, alone or beside one or four decoding streams, the rate was 0.3% lower on average (5,406 to 5,385 tokens a second for
a new 8K prompt) and at most 0.5% lower. The greedy tokens after an appended prompt were the same at 8K, 16K, 64K and 200K.

Tried and not kept: the shared expert's rows made by the router's launch instead of a second stream's. The launches alone
were shorter, but the rounds were 0.5% longer (1.8% at 2 streams, 0.7% at 16): the second stream already ran beside the
routed experts.

## Expert weights in the order the GPU reads them (2026-12-23)

The routed experts' kernel takes about a sixth of a decode round at one stream and three tenths at eight (its time alone
against the round's). It read the GGUF bytes as the file has them: a block of 256 weights holds its scales, codes and sign
bits side by side, so every load fetched a few bytes from each of many cache lines, and most of the unpacking was shifting
fields into place. The loader now puts the same fields, bit for bit, in the order of
the kernel's loads (`ds41_expert_planes`): codes, second scales and block scales in planes of their own, a warp's 32 loads
of 16 bytes in whole lines. No weight changes, and none takes more or fewer bits.

With the planes, a weight's way to its product got shorter (`ds41_experts.cu`):

* a lookup's address is one byte permute of a code word, because the codebooks and the signs' tables lie in half pages of the
  block's shared memory;
* the codebooks hold a nibble a weight, expanded by a second byte permute: half the traffic on the shared memory's pipe;
* the integer sums of IQ1_M and IQ2_XXS blocks become FP32 by an addition to a constant, not a conversion;
* in launches of up to 24 units, one of a single route runs a path without a loop. Used at every size, that path made the
  kernel 0.3% slower at 16-22 rows and 0.6-0.9% from 33 (eight GPUs, both orders).

Every reader of the banks takes its addresses from the same header: the 65-128 row kernel, the prefill GEMMs and their
transcode, and the check for FP16 overflow at load. ETP2 and ETP1 keep down's rows as the file has them. Expert outputs of
every kernel are bit for bit the former ones, and the greedy tokens of the prompt cells below were the same.

On top of the planes, the shorter way to a product took another 2.6-2.9% off the decode kernel over 6-44 rows (two windows,
four and six GPUs, paired by GPU). The prefill GEMMs read the planes directly up to larger prompts than before: ETP4 down
fragments to 3,584 rows (was 2,112), IQ2_XS gate|up to 5,120 and IQ2_XXS gate|up always (both were 3,072). A layer's experts
are 1-6% faster in between, with the same bits.

## A second copy of the busiest experts (2026-12-23)

A layer's 384 experts are split between two EP groups, and a round waits for the group with more to compute. With 6 to 40
rows that is mostly chance, which no placement evens out. At ETP4 with live balancing on, each group now also holds copies of
the other group's two busiest experts of every layer (`expert_copies`, chosen from the decode routes counted so far). The
experts' launch counts the frame's routes, tries every way to give the experts that both hold to one group or the other, and
takes the one whose busier group has the least work; both groups find the same one without exchanging anything.

The copies are read from the file at startup and exchanged between the groups when a new placement commits. They take
174 MB a GPU, and the KV pool is 2.1% smaller (163,173 pages of 54,400 bytes, was 166,643). A token's experts are now added up
in an order that depends on the other rows of the frame, so its rounding does as well ([reproducibility](../api.md#reproducibility-on-deepseek-v41-cuda)). Forwards of more than
64 rows, prompts included, use the groups' own experts only, and so does a server with `--no-expert-balance`.

Tried and not kept: four copies. The rounds were another 0.2% shorter for twice the memory.

Rounds of the two changes one after the other (eight V100s at 200 W, ETP4, RotorQuant Q4, 1,048,576-token context, 8K prompts,
greedy and sampled replies of the same prompts; the planes in two visits and against two visits of production `44b8aeb7`,
the copies in one; two standard errors):

| streams | planes | with the copies on top |
|---|---|---|
| 1 | -1.5% (0.1) | -0.4% |
| 2 | -2.7% (0.2) | -1.1% |
| 4 | -5.4% (0.2) | -1.6% |
| 8 | -6.4% (0.2) | -0.9% |
| 16 | -5.2% (0.2) | -1.4% |
| all | -3.7% | -1.0% (0.2) |

## The decode indexer in one launch (2026-12-23)

An indexer layer's selection took four launches: exchange the queries, score an eighth of every row's keys, exchange the
scores, take the top k. For decode rows one launch does it all (`ds41_indexer`): a row has up to eight blocks, each with its
share of the keys, which wait inside the kernel for the peers' lines and then take the k largest together. Whole rows of the
32,768-position class take it (up to 50 rows at ratio 1, 64 at ratio 2), the pool that they publish, and pools at any context
length. Whole rows of the 1M class keep the separate launches. The selections are the same to the bit. Also new: the context
rows that the drafter stores after a verify frame are made beside the target's output head, on a second stream.

Kernel times of a selection (eight V100s at 200 W, microseconds in CUDA graphs behind weight reads, four launches / one):

| keys | 6 rows | 22 rows | 44 rows |
|---|---|---|---|
| 8K, whole rows | 32.6 / 19.2 | 35.8 / 22.6 | 46.3 / 29.5 |
| 30K, whole rows | 41.2 / 21.2 | 67.3 / 37.5 | 97.0 / 58.7 |
| pool of 8K | 38.4 / 20.0 | 56.9 / 28.1 | 76.7 / 41.8 |
| 30K, whole rows that publish a pool | 44.5 / 37.8 | 110.1 / 68.8 | 173.2 / 108.6 |

**Whole rounds.** Four candidates were switched on and off in eight server runs (a half fraction of the 16 combinations; the
planes and the copies in all of them), with the same 8K prompts, greedy and sampled, and an adjustment for the tokens a round
yields. Change of a round's time over 1-8 streams, two standard errors:

| candidate | change | kept |
|---|---|---|
| the indexer in one launch | -1.8% (0.2): -2.3, -1.8, -1.7, -0.8, -1.7% at 1, 2, 4, 8, 16 streams | yes |
| the drafter's context rows beside the head | 0.0% (0.2) | yes (6-24 us shorter in its bench) |
| the merged attention launch below 24 rows too | +2.3% (0.2) | no |
| the drafter's shared expert on a second stream, with the embedding's sum in the first transition | -0.2% (0.2) | not then; [since 2026-12-24](#less-left-in-the-l2-cache-2026-12-24) |

**All of this section and the two before it** against production `44b8aeb7`, one run each (8K prompts, 1,048,576-token
context, ETP4, RotorQuant Q4, 200 W; greedy and sampled replies pooled):

| streams | ms a round | tok/s | tokens a stream's round |
|---|---|---|---|
| 1 | -5.6% | +0.7% | -4.9% |
| 2 | -6.1% | +6.4% | -0.1% |
| 4 | -8.9% | +9.7% | -0.1% |
| 8 | -7.9% | +11.6% | +2.7% |
| 16 | -7.9% | +8.5% | 0.0% |

The replies are not the same texts, so their drafts are accepted differently; the time of a round is the fair measure.
Prompts of the release's build, beside production once: 0.0-2.2% faster alone (8K and 64K, cold and appended), 1.4-5.1% faster
beside four decoding streams, whose rounds a second changed by -1.8% to +1.5%. The 99th percentile of the gaps between tokens
beside a prompt rose in three of four cells, by 5-13% (at most 179 ms in two windows). Greedy replies after 8K and 64K prompts
were the same token for token. A start from a warm page cache takes 52-57 s (was 50 s).

Tried and not kept as well: the router, or the router and the shared expert, inside the transition before them. The router was
slower there at every row count up to 22 (28.5 against 27.2 us with the transition at 6 rows, 41.3 against 35.8 at 11), and the
shared expert added more than it does today beside the routed experts.

## Less left in the L2 cache (2026-12-24)

A decode layer runs about 400 KB of machine code out of the 6 MB L2 cache, through which it also streams tens of MB. Data
that nobody reads again soon pushes that code out, and then every kernel of the layer starts later, not only the one that
read the data. The other large weights were read evict-first already; three large reads were not, and now are as well:

* the indexer's query projection, 1.3 MB on each of 8 layers;
* the index keys: 68 bytes a key, an eighth of the keys on a rank;
* the drafter's vocabulary weights, 8.3 MB once a round.

Four smaller changes came with them. The drafter's shared expert runs on a second stream beside its routed experts, as the
target's does. Rounds of up to 6 rows sum the token embedding in the first transition's launch. The compressor asks for the
weights of its index-key projection when its launch starts, not when the latent is there. Layers that attend to the same
selected keys keep a table of where those keys lie; only the first of them follows the chain from a row to its request, slot
and page. All of these leave every output bit as it was: the loads differ only in the cache hint, their time or the way to
their address, and in the embedding's sum one rank adds a row's values and the others zeros, which is exact.
Eight streams now choose among 16, 24 and 32 verify rows a round (they always took 32).

**How it was measured.** One server holds the captured rounds of all variants and changes between them every eight rounds, so
that they see the same texts, clocks and memory. Eight V100s at 200 W, 1,048,576-token context, ETP4, RotorQuant Q4, 8K prompts,
greedy and sampled; change of a round's time, two standard errors:

| change | 1 stream | 2 streams | 4 streams | 8 streams | 1 stream, 100K-token prompt |
|---|---|---|---|---|---|
| index query projection evict-first | -2.55% (0.06) | -1.90% (0.14) | -0.43% (0.13) | -0.14% (0.22) | -1.45% (0.12) |
| index keys evict-first | -0.15% (0.06) | -0.20% (0.14) | -0.16% (0.13) | +0.07% (0.22) | -0.84% (0.12) |
| drafter's vocabulary weights evict-first | -0.20% (0.06) | -0.06% (0.14) | -0.12% (0.13) | +0.10% (0.22) | -0.37% (0.12) |
| where the selected keys lie | -0.36% (0.11) | -0.19% (0.22) | -0.04% (0.12) | -0.22% (0.23) | not run |
| the drafter's shared expert beside | -0.20% | -0.18% | -0.10% | -0.19% | not run |

The last row's average is -0.17% (0.09). Two more averages: the compressor's read-ahead -0.11% (0.04) over 1 to 8 streams, the
embedding's sum -0.30% (0.09) at one stream. The choice of rows at eight streams gives 950 tok/s against 928 (standard errors
4.4 and 3.7).

Tried and not kept:

* Keeping the selected keys' rows in the cache for the next layer that reads them: +2.7%, +3.7%, +2.8% and +0.1% at 1, 2, 4
  and 8 streams. In a trace, the query projection, the transitions, the experts and the router, which never read those rows, took
  the time.
* The scores and the values of attention in one launch, the values' blocks waiting for their row's scores: +1.7%, +2.7%, +2.8%
  and 0.0%.
* A router that looks for its picks among the experts above a bound. It won 0.6% at one stream in one run and lost 0.1% in the
  next, with the same code. The present router, loaded a second time at another address, won 0.2-0.3% in both: where a kernel's
  code lies matters as much as such a change. So a switch inside one kernel tells more than two kernels side by side.

## Attention in separate launches again (2026-12-24)

Two kernels that were faster when timed on one GPU are gone, because whole rounds of the server were longer with them or
no shorter:

* `ds41_attend_rows`, which took a compressed layer's rows from the query to the hidden rows' partial sums in one launch, from
  24 rows. The two launches of the split attention and the projections `wo_a` and `wo_b` now run apart at every row count.
* `dense_spread`, a kernel of `ds41_dense` that read every weight once and shared the activations among 8 tiles, for `qa_kv`
  from 17 rows and `wo_a` from 21. `dense_rows` now takes all of them. (With RotorQuant only `wo_a` still used it: `ds41_query`
  makes the products of `qa_kv`.) `ds41_query`, `ds41_compress` and `ds41_draft_context` keep the routines they shared with it.

Rounds of 21 and more rows add their sums in another order than before, so their last bits differ. The kernels that take them
are the ones that smaller rounds used all along, and a row's result in them does not depend on the number of rows.

The outputs' quality did not change measurably. Loss of the new kernels minus the old, nats per token, with 95% intervals over
documents (+0.001 is 0.1% perplexity):

| text | tokens | difference |
|---|---|---|
| replies forced in rounds of 6 to 40 rows | 169,390 | -0.00014 [-0.00115, +0.00092] |
| prompts | 221,430 | -0.00014 [-0.00046, +0.00011] |
| prompts of 41 to 64 tokens | 150,831 | +0.00266 [-0.00263, +0.00814] |

The last row by itself excludes only a loss above 0.8%: the last bits of a short prompt's sums move its scores that much.
Against exact products of the served weights the two dense kernels have the same relative error to four digits (`qa_kv` 2.074e-4,
`wo_a` 7.424e-4). The separate attention launches differ from the exact output by at most 7e-6 of its power more than the one
launch did, a 1,300th of the noise of a 4-bit page row; the native cache formats, without all of that noise, are worth
0.0011 [-0.0002, 0.0024].

Measured as in the section before: one server, the variants taking turns every eight rounds, eight V100s at 200 W,
1,048,576-token context, ETP4, RotorQuant Q4, 8K prompts, greedy and sampled. Change of a round's time, two standard errors:

| change | 4 streams | 6 streams | 8 streams | 10 streams | 12 streams |
|---|---|---|---|---|---|
| without `ds41_attend_rows` | +0.07% (0.21) | -1.90% (0.24) | -1.09% (0.31) | -0.51% (0.32) | -0.37% (0.39) |
| without `dense_spread` (two standard errors 0.21-0.39) | -0.03% | -0.33% | +0.06% | +0.08% | -1.29% |

Four streams verify 16 rows, fewer than either kernel took, so that column shows what the method reads where nothing changed.

The same test confirmed two other choices, which stay. Change of a round's time without them:

| without | 4 streams | 6 streams | 8 streams | 10 streams | 12 streams |
|---|---|---|---|---|---|
| the router in one launch (`ds41_route`) | +7.4% | +5.8% | +5.0% | +4.3% | +2.4% |
| the shared expert beside the routed experts, on a second stream | +1.2% | +2.3% | +3.2% | +2.3% | +0.2% |

A kernel timed alone finds its code and data in caches that the server has filled with other things by the time it runs. The
bench of `ds41_attend_rows` read other weights before each call and still put it ahead from 24 rows. So the row count from
which a kernel takes over is now decided in the server, with the variants taking turns, and a bench only picks what to try.

## Prompt rows of the decoder layers (2026-12-24)

DeepSeek-V4.1 reads its long-term memory (compressed KV and index keys) in layers 2 to 39 but writes the last of it in layer
20. A prompt row passes the 20 layers from there on only for what a later forward reads: the last row's logits, each layer's
window ring (128 rows) and the drafter's taps (the last 128 rows before layers 37 to 39). Until now every prompt row ran all of
them, half of a prompt's work.

* **Rows.** A row reads the 127 rows before it in every layer. So the last layer needs the last 128 rows before a position whose
  state is read, and each layer before it 127 more: 2,541 in layer 20. A chunk drops the rest at layers 20, 24, 28, 32 and 36,
  the ones that select their own index keys (`target.prompt_rows`). Before that, layer 20 stores every row's compressed KV.
* **Chunks.** Those positions are the prompt's end and the kept prefix points. A chunk that ends 2,541 rows or more before the
  next one stops after layer 20's KV; the chunks behind it leave the rows that it skipped out of their windows (`window_from`).
* **Points.** A kept point needs whole window rings, so a point at each 8,192-row chunk end made every chunk run the decoder
  layers. A prompt now keeps its message points, its end, and a point 65,536 rows past the previous one.
* Scored prompts (`echo` log probabilities, the quality tools) run every row in every layer.

Nothing that is read later changes but for rounding: matrix products over other row counts round their sums differently.
`tests/test_deepseek_v41_prompt_rows.py` follows the reads of every layer through random chunks and points.

DeepSeek itself runs the last 128 rows in all of these layers ("Decoder SWA Bounded Replay", DeepSeek-V4.1 report, 2.2). Their
windows then lack rows, and the report calls the effect negligible. With these weights it is small but measurable. 195
documents, their prompts processed once with each rule in one engine, then the same 62,332 known tokens forced in rounds of 32
rows; loss minus that of all rows in all layers, nats per token, 95% intervals over documents (+0.001 is 0.1% perplexity):

| rows in layers 20 to 39 | all 62,332 tokens | first 64 after a prompt | prompt tokens/s at 700-2,700 / 5,400-8,300 / 32K |
|---|---|---|---|
| all | | | 3,494 / 5,263 / 5,336 |
| the rows read (2,541 to 128) | +0.0002 [-0.0003, +0.0008] | +0.0004 [-0.0006, +0.0016] | 3,641 / 7,723 / 8,282 |
| last 1,024 | +0.0004 [-0.0002, +0.0010] | +0.0004 [-0.0008, +0.0015] | 3,777 / 8,426 / 8,936 |
| last 512 | +0.0006 [-0.0001, +0.0012] | +0.0012 [-0.0003, +0.0027] | 4,213 / 8,740 / 9,234 |
| last 256 | +0.0012 [+0.0004, +0.0020] | +0.0026 [+0.0009, +0.0043] | 4,833 / 9,249 / 9,677 |
| last 128 (another run) | +0.0018 [+0.0008, +0.0028] | +0.0045 [+0.0021, +0.0070] | 5,207 / 9,540 / 9,841 |

In that run every chunk ended at a position whose state counts. The served build, whose earlier chunks stop after layer 20,
against all rows in all layers: loss -0.0003 [-0.0007, +0.0001] (first 64 tokens +0.0001 [-0.0007, +0.0008]), 9,978 tokens/s
at 32K. With up to three more kept points in each prompt, against the same chunks with
all rows: +0.0002 [0.0000, +0.0004].

Two servers one after the other, `a62483a0` and this version (with the 8-bit window), eight V100s at 200 W, 1,048,576-token
context, ETP4, drafting on:

| | before | now |
|---|---|---|
| one prompt alone, tokens/s: 4K / 30K / 90K | 4,970 / 5,327 / 5,281 | 6,557 / 9,905 / 10,109 |
| first token of a 60K prompt beside 2K prompts without end, two at a time | 42.8 s | 23.3 s |
| eight 24K prompts sent together, first token: mean / last | 25.2 / 43.4 s | 14.1 / 23.8 s |
| a 1,500-token reply beside a 90K foreground prompt, start to end | 22.6 s | 14.2 s |
| 100 tokens appended to a cached 100K chat, first token | 0.17 s | 0.17 s |

Tokens per verify round after prompts of 380 to 16,504 tokens, 24 in each of eight length classes: 0.94 to 1.08 of before,
1.4% more on average (two standard errors of a class 7%).

## The router's softplus (2026-12-24)

Expert scores are softplus values, log(1 + exp(g)). The Triton epilogues (rounds of one or two rows, prompts) computed that
literally in FP32, which drops digits where g is negative: 16 of 44,960 captured rows chose other experts than DeepSeek's
reference code. They now use log1p, as `ds41_route` (3 to 64 rows) always did, at the same launch time (1 to 64 rows, within
0.1 us). Loss of forced replies new minus old: -0.0001 [-0.0012, +0.0010] nats per token.

## FastRUA fixed-depth screening

On source `fbd7103d`, a TP8/ETP4 RotorQuant Q4 sweep ran the same 12-cell
production matrix with two independent Avifenesh W8 control visits bracketing
one visit per candidate. The FastRUA candidates used the same seven-proposal
head with a fixed proposal limit from D1 through D7. The capped D0 visit
disabled drafting and matched the control's KV capacity. Each visit kept 16
lanes and one guaranteed 1,048,576-token window.

Timing changes below are point estimates against the geometric mean of the two
W8 controls across the 12 cells. The memory column reports the change in
sampled peak outside the target KV pool and window rings. KV positions are the
change in fitted pool capacity across all sessions.

| Policy | Aggregate decode | Aggregate prefill | Median request decode | Non-KV peak | Fitted KV positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| D0, capped pool | −5.61% | +8.51% | −8.72% | −1,780 MiB | 0 |
| FastRUA D1 | −14.78% | +1.55% | −16.29% | −58 MiB | 0 |
| FastRUA D2 | −8.52% | +0.93% | −9.03% | −132 MiB | +207,232 |
| FastRUA D3 | −8.39% | +0.24% | −7.26% | −238 MiB | +414,464 |
| FastRUA D4 | −9.64% | −0.66% | −8.33% | −370 MiB | +621,696 |
| FastRUA D5 | −10.17% | −1.35% | −8.61% | −338 MiB | +621,696 |
| FastRUA D6 | −17.34% | −0.72% | −14.18% | −464 MiB | +828,992 |
| FastRUA D7 | −18.52% | −1.28% | −15.65% | −464 MiB | +828,992 |

All ordinary teacher-forced scores matched through D6. D7 matched all 4,522
prefill scores. On 2,645 ordinary decode scores, D7 perplexity was 2.23694
versus 2.23519 for both controls. The paired NLL change was +0.000783
nats/token (95% interval −0.004304 to +0.005928), an inconclusive quality result.
Every fixed FastRUA depth had lower aggregate decode point estimates than both
controls in all 12 cells. The screening yielded no change to production and
does not qualify the fixed depths for release.

## FastRUA drafter on this stack (2026-12-03)

FastRUA (`skx618/DeepSeek-V4.1-Flash-FastRUA` @c426cc3e) changes only the
`mtp.*` draft weights. It retrains every class except the gate biases and the
unused confidence head, including all routed experts. Under SGLang its card
reports about 5–8% longer accepted blocks than the stock 1017 draft. On this
stack it is clearly worse.

Production setup: W4, TP8, bypass width 4, RotorQuant Q4. The adaptive depth
is width 1 → D5 and width 2 → D4. Prompts are the canonical cold 8K, measured
at C1 and C2 with five repeats each. The accepted counts for a given arithmetic
are deterministic: a repeated control reproduced them exactly.

| Drafter (ETP4) | C1 decode greedy / sampled t/s | Tokens per round greedy / sampled | Mean proposals kept (width 1) |
| --- | ---: | ---: | ---: |
| Avifenesh FT (production) | 100.8 / 111.6 | 3.00 / 3.16 | 2.12 |
| Stock 1017 draft | 102.5 / 112.5 | 3.04 / 3.14 | 2.10 |
| FastRUA | 94.9 / 91.4 | 2.64 / 2.59 | 1.63 |

- **Thinking mode:** thinking-mode prompts did not narrow the gap. Mean
  proposals kept was 1.35 for FastRUA, 1.86 for Avifenesh and 1.87 for stock.
- **Lower ETP:** the C1 loss persists at 12–16% at ETP2 and ETP1. FastRUA kept
  1.60 and 1.57 proposals per round, against 2.08 and 2.02 for Avifenesh.
- **12-cell matrix:** the full production matrix at ETP4 measured −4.4%
  geometric-mean aggregate decode (95% interval −7.2% to −1.5%). Sampled C1 was
  −20% and C2 −14%. C4–C16 decode without drafts and were within 0.7%. Prefill
  and the fitted KV pool were unchanged.
- **Perplexity:** teacher-forced perplexity is independent of the drafter,
  because the scorer forces ordinary rows.

Excluded causes:

- **Convention:** SGLang's DSPARK path, SpecForge's V4.1 trainer and the
  official reference all match this engine on taps, query block, positions,
  window, mHC, Markov and head.
- **Draft FP8 QDQ:** the window and attention-output QDQ group made no
  difference. Group 128 (default), group 32 (the reference's `act_quant` block)
  and no QDQ (FastRUA's BF16 training path) left both drafters' acceptance
  within 1%.
- **Task-vector merges:** merges of the form
  `official + a(FastRUA − official) + b(Avifenesh − official)` lose acceptance
  monotonically in `a`: 2.10 at a = 0, 1.83 at a = 0.5 and 1.64 at a = 1. The
  Avifenesh delta is neutral.

The fine-tune does not transfer to this quantized target and workload. It was
trained on computer-use agent traces with full-precision target features. A
proposal-count change cannot recover the loss: FastRUA's deficit is largest at
the deepest positions, where P(≥5 kept) is 0.08 against stock's 0.16.
Avifenesh stays in production. Retraining FastRUA on this target's features was
not pursued.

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
[faster drafted rounds](#faster-drafted-rounds-and-w6-drafting-2026-12-03) (+7.2% / +7.6% aggregate decode), the
[depth table of that time](#shared-verify-capture-pool-2026-12-04), [drafting through C8](#drafting-through-c8-and-decode-overlap-2026-12-05)
(ETP2 1.012) and [prefill2](#serving-results-prefill2-native-prompt-rope-and-growable-allocator-segments-2026-12-06)
(prefill +5.8-6.2%). The [rows by confidence](#rows-by-confidence-2026-12-22) that replaced the depth tables have not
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
| `--prefix-pin-ttl S`, `--prefix-pin-slots N`, `--prefix-pin-fraction F` | Session pins: a finished request's kept chain is evicted last for S seconds (default 30; 0 disables), refreshed by the session's next turn (`user` / `X-Session-Id`, else the same chain). Caps: at most N pins (default half the keep slots); pinned VRAM chains within F of the KV budget; host-only pins (chain spilled to the host tier) within F of the host tier per rank (default 0.25: 4 GiB of 16 GiB per rank at `--prefix-host-bytes 137438953472`). Past a cap the least valuable pin goes: its chain's tokens x reuse/recency weight, oldest first among equals (earlier builds dropped the oldest pin and left host-only pins uncapped). Pins only reorder eviction; see [the prefix cache notes](../deepseek-v41-prefix-cache.md). |
| `--prefix-host-retain S`, `--prefix-host-retain-tokens T` | Off by default (`0`). A conversation's newest whole host-tier copy of T or more tokens (default 25000) used within the last S seconds is evicted only after every unretained unpinned entry, the least recently used retained one first; a spill that would not itself be retained never displaces one (it is skipped). Use is the prefix index's last use of the copy's longest point, kept across a `--kv-persist-dir` restart. Needs the host tier (refused with `--prefix-host-bytes 0`). From kered59's production (PR #86: idle 540K-token conversations lost their host copy after 12-15 minutes without it); not measured on this host. `/stats` `prefix_cache.host.retained*` and `retain_*`; see [the prefix cache notes](../deepseek-v41-prefix-cache.md#idle-retention-of-host-tier-conversations---prefix-host-retain). |
| `--prefix-host-shared` | Off by default. Keeps ONE copy of the host prefix tier that all eight ranks map instead of one identical pinned copy per rank, so the same host RAM holds eight times the conversations; `--prefix-host-bytes` is then that copy's size and `--kv-persist-max-bytes` bounds the whole image (rank 0 writes it). Rank 0 writes every spill; each spill and restore ends with one extra collective. Its speed is **unmeasured on this host** (production evidence is kered59's, PR #86). A persisted image written in the other mode is discarded at startup: convert a per-rank image first with `python tools/ds41_kv_image_to_shared.py DIR` (takes `DIR/.lock`; refuses while a server holds it or when the ranks' payloads differ). `/stats` `prefix_cache.host.shared` and byte keys without `_per_rank`; see [the prefix cache notes](../deepseek-v41-prefix-cache.md#one-copy-host-tier---prefix-host-shared). |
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
streams share by the drafter's confidence ([Rows by confidence](#rows-by-confidence-2026-12-22)):
every stream drafts 5 tokens, and the likeliest drafts take the 6 to 40 rows of
the vector's width. In vectors of up to four streams, a reply that repeats its own
request's text drafts up to 15 tokens from it. `--mtp-drafts` accepts only 5. Rounds
run ordinarily from 13 admitted requests, and from six while a prompt fills long (fill bypass
width 6, see [Drafting beside a long
prompt](#drafting-beside-a-long-prompt-2026-12-22)); otherwise foreground streams
take the vector first, then streams whose draft window is current. Each vector width
is captured at the context and at the index classes below it: 32,768 positions, and up to four
streams also 131,072 and 262,144 ([Verify graphs per index class](#verify-graphs-per-index-class-2026-12-04)). The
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
`dspark.verify_rounds_by_active` in `/v1/stats`. See the [verified W8 profile](#verified-16-lane-w8-profile)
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
([Rows by confidence](#rows-by-confidence-2026-12-22)). It lists 1-16 row counts, for a vector of `w` streams from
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
on eight GPUs ([Rows by confidence](#rows-by-confidence-2026-12-22),
[Drafting beside a long prompt](#drafting-beside-a-long-prompt-2026-12-22)).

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
1 to 4 streams ([Fuller launches, and masks beside the forward](#fuller-launches-and-masks-beside-the-forward-2026-12-23)).
Two earlier steps were measured, too: running ahead under an idle grammar alone
([measured](#index-scores-on-the-tensor-cores-2026-12-21)), and, on 2026-11-28, drawing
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
busiest experts of each layer ([second copies](#a-second-copy-of-the-busiest-experts-2026-12-23)),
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
[the window](#index-scores-on-the-tensor-cores-2026-12-21)). A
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
  ([Hierarchical decode sums](#hierarchical-decode-sums-2026-12-21)): 16-byte lines up to 16 rows at ETP2 and 11 at ETP1,
  at ETP4 up to 6 rows and 128-byte lines for 7-80 (FP32 sums from 9), elsewhere an LL row all-reduce
  (up to 16 rows, 11 at ETP1 and inside DSpark verify frames), a compact
  device greedy argmax and keyed device sampling for top-k-off sampled streams (both feed run-ahead rounds; no
  radix select without a top-p cut), batched host sampling for other policies (one host wait per round), and
  one launch per stage of a layer up to 64 rows
  ([kernels](#one-launch-per-stage-of-a-decode-layer-2026-12-22)). Other batches below 128 rows, and ETP2 / ETP1 decode,
  use expert-major routed experts (the friend's EM3 kernels, bit-exact with the per-6-row op). From 3
  rows the shared expert runs on a forked stream beside the router and routed experts (same bits).
- DSpark: verify graphs per width at the 32,768-position class and `--context`, up to four streams also at 131,072 and
  262,144 positions, with the
  [verify rows](#rows-by-confidence-2026-12-22) of each width. Between replays, the rows a reply grammar constrains get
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
  [the decoder layers](#prompt-rows-of-the-decoder-layers-2026-12-24)), and at its exact end. A thinking prompt without tools also keeps a point one token before its end (one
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
  [agent-session fix](#agent-session-regression-and-fix-2026-12-04): on a 175K-context sampled two-session replay
  its replies drafted at about 112 tok/s where the previous build left them undrafted at 20-23 tok/s (no undrafted
  replies of 20; 10th-percentile reply 66.1 against 24.7 tok/s), and three more visits per arm at 40K and 175K
  followed.

## Measurements

10-cell matrix on SC117 (`tools/matrix_benchmark.py`, frozen `plan-ds41-v1`, 512 output tokens per request, greedy,
one server session with one repeat per cell, 180 W, image `67b43e682057`, `--parallel 32 --context 65536
--prefix-host-bytes 16G`, corrected source `aef6e42a`). Ten requests across five cells rendered 2 to 27 tokens above the
planned length. The reference is the frozen 1Cat-vLLM deployment on the same host at 180 W with its configured
1,048,576-token context and the same benchmark plan. The first three measurement columns show TensorFold vs 1Cat.
These measurements describe the tested deployments and workloads. One repeat per cell leaves between-session
uncertainty unresolved.

| Cell | Prefill tok/s | Decode tok/s per user | Output tok/s, whole run | TensorFold p99 token gap (ms) |
| --- | --- | --- | --- | ---: |
| C1 4K | 3884 vs 2383 | 71.1 vs 60.6 | 62 vs 50 | 15.6 |
| C1 16K | 4293 vs 3305 | 68.2 vs 59.0 | 45 vs 38 | 16.1 |
| C8 4K | 3537 vs 1484 | 36.3 vs 35.3 | 208 vs 127 | 168.1 |
| C8 16K | 4051 vs 1460 | 29.5 vs 32.0 | 95 vs 42 | 164.2 |
| C16 4K | 3368 vs 1719 | 22.1 vs 24.0 | 240 vs 164 | 170.3 |
| C16 16K | 3979 vs 1616 | 21.2 vs 27.1 | 101 vs 48 | 173.7 |
| C24 4K | 3188 vs 1839 | 16.1 vs 17.3 | 251 vs 183 | 172.2 |
| C24 16K | 3817 vs 1943 | 12.2 vs 16.4 | 103 vs 58 | 174.3 |
| C32 4K | 3062 vs 1936 | 13.2 vs 14.5 | 263 vs 196 | 173.4 |
| C32 16K | 3730 vs 1636 | 10.1 vs 27.2 | 104 vs 50 | 177.5 |

All admitted TensorFold replies streamed concurrently. Whole-run output rose in all ten cells, while median
per-user decode was lower in seven. The largest observed TensorFold token gap was 308.5 ms at C24 4K.

### Fixed-order prefill RMS

The fused prefill normalization preserves the FP32 reduction order of ATen `05adb434` and FP16 rounding. Against
`aef6e42a`, source `3e86f455` had bitwise-identical target log probabilities across all twelve scoring checks,
including the 268-document cap64 corpus and the 32-document uncapped long-prompt corpus. On the latter, prefill perplexity
was 5.361628 and full-decode perplexity was 3.849869 in both arms. All 35 native normalization tests passed.
Fixed-schedule FP32 logits also matched on all 15 tested paths.

Four independent SC117 sessions ran in reference, candidate, candidate, reference order, with four additional
reference sessions for uncertainty calibration. The load used the frozen ten-cell greedy plan, 512 output tokens
per request, 180 W per V100, image `67b43e682057`, 32 lanes, a 65,536-token context and a 16 GiB host prefix tier.
The usable KV pool was 7,775,360 tokens in each run. Each row shows the candidate's change from the reference.

| Cell | Aggregate prefill | Median decode per user |
| --- | ---: | ---: |
| C1 4K | +1.11% | −0.03% |
| C1 16K | +1.33% | −0.13% |
| C8 4K | +1.39% | +0.15% |
| C8 16K | +1.28% | +0.35% |
| C16 4K | +1.20% | +0.40% |
| C16 16K | +1.19% | +2.49% |
| C24 4K | +1.45% | +0.43% |
| C24 16K | +1.25% | +0.56% |
| C32 4K | +1.27% | +0.57% |
| C32 16K | +0.63% | −8.33% |

The geometric mean prefill gain was 1.21% (95% interval +0.92% to +1.51%). Six prefill cells and C32/4K
decode gained under the familywise comparison. The original C32/16K decode estimate had an adjusted interval
from −22.29% to +8.14%. A fresh six-cell repeat measured −0.23% at C32/16K, with an adjusted two-endpoint
interval from −18.56% to +22.23%. That result remains uncertain. The largest text-cell p99 gap across the four
full sessions was 177.64 ms.

The original and fresh sessions shared the same C1 startup prefix and produced identical replies. The fresh C1/16K
estimate was −0.125% user-visible decode throughput, with an adjusted interval from −0.423% to +0.175%.
The combined estimate was −0.129%, with an adjusted interval from −0.239% to −0.019%.
The project accepted this specific tradeoff. In four instrumented repeats, the measured difference was inside
GPU round events. The trace did not identify a practical RMS-specific correction.

Four separate vision sessions passed all seven image checks, cached image reuse, and both 8192×1 and 1×8192
inputs. All four retained 7,697,600 usable KV tokens and a maximum rank warm tower peak of 235 MiB. The two
mixed-load prefill results and their p99 gap comparisons remain inconclusive.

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

### TP8 serving qualification

With `--vision-image-tokens 0`, source `7be9d01b` on the same eight-V100
hardware, image, checkpoint and profile below funded the same seven full
windows. A 25-image request used 4,645 prompt tokens and correctly identified
the last image. An image-and-text prompt with a requested reply budget totaling
exactly 1,048,576 tokens was accepted. Increasing the reply budget by one was
refused. This exercised admission and a short reply. Full-window image-heavy
prefill, sustained mixed traffic and resize latency remain unmeasured.

On eight 32 GiB V100s at 185 W, source `dc9f220a` on image `67b43e682057`
served the 1017 checkpoint with TP8/ETP4, RotorQuant Q4, native 1,048,576-token
context, `--kv-full-windows auto`, DSpark D3 (the previous fixed-depth policy), `--vision` and `--vision-max-images 0`.
Startup funded seven full windows in a pool of 122,977 64-token pages.
A ten-image request expanded to 3,850 prompt tokens and correctly identified
its last image. A twelve-image request above 4,096 visual tokens was refused.
Single- and two-image cases and short concurrent text and extreme-aspect-ratio
image requests completed. The greedy text smoke matched the preceding
text-only deployment and logged nine DSpark verify rounds. Sustained mixed
traffic at full context and paired throughput remain unmeasured.

The corrected source `aef6e42a` passed the seven image checks, the 456-token image-cache repeat, and both extreme
image orientations. It retained 7,697,600 shared KV tokens and a 235 MiB worst-rank tower warm-up transient.
The first 16K prefill while 23 other requests were decoding had a 211.6 ms p99 gap across 903 visible text gaps.

The tower-only build `24a4636d` passed the original per-image gate on all seven images. It produced bitwise-identical
spans across all eight ranks. Against the FP32 oracle, each TP8 relative L2 error was 0.999972–1.000009 times the
rank-0 tower's error, and the change in minimum token cosine was at most 1.2e-7 in magnitude. The largest image's
span also matched the rank-0 tower bit for bit, and the other six differed in low bits. The independent upstream
FP32 and patch-150 comparisons passed on one device.

Before the sequence-parallel routing correction, on SC117 at 180 W with image `67b43e682057`,
`--vision --parallel 32 --context 65536 --prefix-host-bytes 16G`,
the rank-0 build `1c093114` and integrated TP8 build `51acced7` ran in A/B then B/A order. Each arm used a fresh
server. All four sessions passed seven image checks, exact-image prefix reuse, and the two 8192 × 1 and 1 × 8192
orientations at the 1,024-token image limit. The same 20 greedy chats and 4,522 prefill and 1,008 decode rows from
16 teacher-forced text documents matched exactly across all four sessions.

| Cold image workload | Rank-0 session medians | TP8 session medians | Rank-0 / TP8 TTFT and family-corrected interval |
| --- | ---: | ---: | ---: |
| One 994-token image | 1.158 / 1.148 s | 0.673 / 0.680 s | 1.705 [1.637, 1.776] |
| Four 994-token images | 3.861 / 3.862 s | 1.984 / 1.971 s | 1.953 [1.914, 1.993] |

The shared KV pool held 6,677,248 tokens with the rank-0 tower and 7,697,600 with TP8. The worst-rank transient
peak at startup's 9,189-patch bound fell from 613 to 235 MiB within the 3 GiB prompt reserve. The tower tensor
footprint was 972,189,696 bytes on rank 0 or 123,921,408 bytes per TP8 rank, an increase of 19,181,568 bytes
across the machine. During the mixed four-image request, the background text stream finished all 400 chunks.
The overlap p99 gaps in A/B/B/A order were 157.33 / 157.89 / 156.94 / 156.81 ms. The automatic 175 ms grouping
policy stayed in effect.

The ten-cell text matrix with `--vision` classified all prefill and decode cells as uncertain at its familywise
comparison level. The aggregate TP8/rank-0 prefill and per-user decode ratios were 1.001 [0.997, 1.004] and
1.010 [1.000, 1.020], respectively, with 95% intervals rounded for display. At C32 16K the median per-user decode
point estimate was 0.938 [0.594, 1.481] with its familywise interval. The median user received a first token
2.6–4.7 s earlier in the paired TP8 runs and finished 0.6–0.7 s earlier. The slower per-user decode estimate included
a larger share of time overlapping other prompts' prefill. At the end of prefill while all 32 replies still
streamed, delivery rates were 668.0 / 660.5 / 657.7 / 657.2 tok/s in A/B/B/A order, and whole-run rates were
104.48 / 104.67 / 104.43 / 104.60 tok/s. Those windows characterize the tested schedule and arrival order.

### Earlier rank-0 measurements

Measured on SC117 (180 W, image `67b43e682057`,
`--parallel 32 --context 65536 --prefix-host-bytes 16G --vision`, source ds41-vision2 1921ae48):

- Tower parity (one V100, real mmproj, 7 images including tall/wide/largest): the FP16 tower is bitwise equal to the
  friend's patch-150 tower, and the FP32 oracle is within relative L2 1e-4 of upstream's FP32 math. Group-wise
  encodes are bitwise equal to whole ones.
- Answers (greedy, thinking off): two photos described correctly, OCR of a rendered "TENSORFOLD 2026", counts of 5
  and 3 circles, and a two-image question: 7/7. An exact repeat reused all 456 prompt tokens (TTFT 1.49 s cold,
  0.05 s cached). The other photo at the same size reused none and was described as itself.
- TTFT: about 1.14 s for one 994-token image (the tower takes about 0.63 s of it). For four such images (3,989
  prompt tokens) it is 4.25 s, about 940 prompt tok/s, against about 2,960 tok/s for a 4K text prompt.
- Cost: the tower takes 0.91 GiB on rank 0, and the KV pool is sized by the smallest rank, so the pool drops from
  7,780,032 to 6,681,984 tokens. The 994-token square warm-up used 577 MiB of the 3 GiB prompt reserve. Startup
  takes about 20 s longer.
- Text requests: with `--vision`, the 20 greedy known-answer replies (thinking off and on) were identical to the
  base build's, and the C1/C8 4K/16K matrix cells matched within 0.3% on the same hold.
- Decoding streams: while a four-image prompt encoded and filled, the largest gap in a decoding stream was 0.26 s.
  A text prompt of the same size gave 0.27 to 0.40 s (the existing prompt-group policy).

The reviewed source (`01c5109d`, same launch settings and image) passed all seven vision checks and answered
requests with 8192 x 1 and 1 x 8192 images. The 1024-token image warm-up used a 613 MiB transient peak within
the 3 GiB prompt reserve. This was a functional run with a CPU suite in flight.

## Diagnostics (never for serving or benchmarks)

- `TENSORFOLD_DS41_ENGRAM_TRACE=FILE`: rank 0 appends each forward's Engram row ids to FILE. **It disables the decode
  graphs**, so it is for offline hit-rate analysis only.
- `TENSORFOLD_DS41_SCHED_TRACE=1`: prints the Decoder's layer-group plans and costs.
- `TENSORFOLD_DS41_SMOKE_LAYERS=N`: loads only the first N layers (N=1 skips the Engram mapping) for plumbing
  checks. Outputs are meaningless.
