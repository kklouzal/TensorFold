# DeepSeek-V4.1 on eight V100s: the development diary

One section for each step of the lane, oldest work first, with its date and its measurements against the version before it. Later steps
replaced some of the earlier ones, so a section says what was true on its date.

- What runs today: the [recipe](../recipes/deepseek-v41-v100.md).
- Moved here on 2026-12-25: [measurements from the recipe](#measurements-that-stood-in-the-recipe) and
  [prefix cache simulations](#prefix-cache-garbage-collection-and-simulations).
- Every idea with its verdict in one line, the rejected ones included: [since the 1214 checkpoint](../development/experiments.md) and
  [before it](../development/experiments-before-1214.md).

Names in these sections that the code no longer has: the variable `PROVIDERONE_DS41_EXPERIMENT_DRAFT_DEPTHS` (now `..._DRAFT_ROWS`), the kernels
`ds41_attend_rows`, `hier_bulk_kernel`, `dense_spread` and `onecat_ds41_fused`, the trace reason `short_uncached_tail`, the tests
`test_ds41_markov_keyed.py` and `test_dspark_glue.py`, and the prompt plan `plan-ds41-v1`.

## Verified 16-lane W8 profile

An earlier check: source `4fc31cf2` was tested on SC117 with eight 32 GiB V100s at 185 W per GPU,
using image `providerone-v100:py315-app-48c51356-pillow13` (`67b43e682057`). Both
KV modes passed the same-image startup and API checks at TP8/ETP4, 128K context,
and 32 lanes. The held-out RotorQuant quality comparison returned seven
equivalent and five inconclusive results. These checks cover that 128K
configuration. The W8 profile has its own source and workload:

The verified deployment used source `0a1888de` in image `67b43e682057` on
eight 32 GiB V100s at 185 W each. It used TP8/ETP4, RotorQuant Q4,
16 lanes, a 1,048,576-token configured context, and one guaranteed full-window
reservation. The deployment set
`PROVIDERONE_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH=8` to select ordinary decode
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
`PROVIDERONE_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH=4` and selects ordinary decode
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
  `PROVIDERONE_DS41_EXPERIMENT_DRAFT_DEPTHS=5,3,3,3,2` (verify depth per lane count; its length is the verify
  bucket; removed 2026-12-22), `PROVIDERONE_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH=6`, and
  `PROVIDERONE_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH=2` (ordinary rounds at two or more admitted requests while a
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
- **Fill width on every fill.** `PROVIDERONE_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH` applied while any prompt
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
([Experimental DSpark at native context](../recipes/deepseek-v41-v100.md#experimental-dspark-at-native-context)). The 264 MiB headroom of the old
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

* **Router gate.** `providerone.cuda.sm70.ds41_gate` is a CUDA kernel that reads each 1,024-column gate block once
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
(`providerone.cuda.geometry.DECODE_GAP_MS`). It was set to 160 ms after a trial of 120 ms in daily use, so it was not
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

From 256 rows both chains now run as CUDA kernels (`providerone/cuda/sm70/ds41_rotor_rope.cu`). Each thread holds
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
  microbenchmark gave 0.972-0.982 per round at 8,192 rows (`ds41_direct_variant_bench.py`, since removed).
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
the private teacher-forced score (`POST /v1/providerone/score`, `PROVIDERONE_PRIVATE_SCORE=1` only): full-size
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
from every rank's NVML links. `hier_allreduce_kernel` (`src/providerone/cuda/small_gather.cu`) then needs three hops:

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
counters off the serving stream (see [Routed expert placement](../recipes/deepseek-v41-v100.md#routed-expert-placement)); the history bookkeeping
releases the GIL every row. The DSpark Markov kernels run on a (request, block) grid (same programs and bits; B8
56 -> 44 us, B12 79 -> 63 us per call).

- Serving decode, window B5: image of `f723f5af` against production `5aa899d3`, A B B A, greedy / sampled: C1 +0.03 /
  +0.05%, C2 0.0 / -0.1%, C4 +0.05 / +0.1%, C8 -0.05 / -0.05%, C9 -0.05 / +0.05%, C12 +0.05 / +0.2%; tokens per
  lane-round unchanged. A route_local microbenchmark puts the counting check at +0.03-0.08 us per layer call on rank 0.
  The B arms recorded about 27k decode routes per layer in the window (production arms: none from verify rounds).
- GPU tests: `test_ds41_decode_band.py`, `test_ds41_verify_graph.py`, `test_ds41_markov_keyed.py`,
  `test_dspark_glue.py`, `test_dspark_speculation.py`, `test_deepseek_v41_expert_balance_oracle.py`: 172 passed. A
  serving arm with `PROVIDERONE_DS41_TEST_EXPERT_REBALANCES=3` committed three live placements under drafted C1/C4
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

`src/providerone/cuda/sm70/ds41_index_scores.cu` replaces both (`index_shard.shard_scores`, and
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
([Routed expert placement](../recipes/deepseek-v41-v100.md#routed-expert-placement)). Mean milliseconds per round; both pairs agree in every cell,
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
[prompt index scans](../recipes/deepseek-v41-v100.md#prompt-index-scans-at-long-context) and [index scores](#index-scores-on-the-tensor-cores-2026-12-21),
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
them, and the likeliest drafts of all streams share the round's rows ([settings](../recipes/deepseek-v41-v100.md#experimental-dspark-at-native-context)).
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

## Longer copies and smaller rounds (2026-12-31)

Eight V100s at 200 W and 1,290 MHz, ETP4, RotorQuant 4-bit KV, one server an arm, production out of service. An hour of live
traffic (counts only) had shown where one stream's time goes: 71% writing, and of its rounds with a staged copy most kept all 15
drafts. So copies may run on to 31, and small rounds were priced again.

**Milliseconds a round by rows**, medians over 13,000 recorded rounds of one stream: 2 rows 11.8, 3 10.05, 4 10.6, 5 11.0, 6 11.3,
16 16.7, 32 24.7. At 2 to 4 streams 6 rows 11.5, 8 12.4, 12 15.0 to 15.5, 16 17.2 to 17.4, 18 19.0 to 19.4, 24 21.5: 0.42 to 0.48 a
row, 1.5 more behind 8 and 16 rows.

**How long a copy goes on.** In public agent sessions a copy that has followed `n` tokens breaks at the next one with a chance of about
1.2 / `n`, from 11 to 360 tokens. The former constant (0.924) undervalued long copies and overvalued short ones.

**The drafter's confidence is calibrated.** Predicted and kept shares of the five drafts: agent turns .88 .72 .56 .43 .33 against
.86 .71 .57 .45 .35; essays .63 .32 .14 .05 .02 against .62 .32 .16 .07 .03.

One stream, the same replies in both arms (time ratios, above 1 is faster):

| Replies | 31 against 15 copied drafts | 3, 5 or 6 rows against 6 |
| --- | --- | --- |
| agent turns, greedy | 1.037 (32 turns) | 1.004 (96) |
| agent turns, sampled | 1.006 (32) | 1.004 (45) |
| essays | 1.005 (4) | 1.046 (4) |
| answers to questions | - | 1.033 (5) |
| rewriting a file | 1.289 (4) | 1.012 (4) |

The first table's arms repeated within 1.1% (agent turns) and 3.2% (rewriting); two streams side by side finished their turns 5.4%
sooner with the longer copies.

More streams, tokens over the rounds' median times, new menu against old (one standard error in brackets):

| Streams | Menu | Sampled | Greedy | Built in |
| --- | --- | --- | --- | --- |
| 2 | 6/8/12/24@.20 for 8/12/24@.26 | 1.019 (.011) | 1.003 (.011) | yes |
| 3 | 8/16/24@.32 for 8/14/16@.24 | 1.028 (.012) | 0.990 (.012) | no |
| 4 | 8/16/24@.36 for 16 | 1.013 (.011) | 1.026 (.011) | yes |
| 5 | 8/16/24@.36 for 16/24@.32 | 1.021 (.008) | 1.013 (.012) | yes |
| 7 | 16/24/32@.40 for 24/32@.34 | 1.013 (.012) | 1.032 (.013) | yes |
| 10 | 24/32@.50 for 32 | 0.993 (.009) | 1.006 (.009) | no |
| 12 | 24/32@.50 for 40 | 0.996 (.007) | 1.028 (.009) | yes |

The prompts are the next turns of public agent sessions, essays and questions. What did not help is in the
[list of experiments](../development/experiments.md#drafter-and-draft-depth).

## One launch per stage of a decode layer (2026-12-22)

A decode layer was a chain of about thirty small kernels. Between them the GPU idles for about 1.5 us each, every kernel
reads its operands again, and some of them moved the weights at a third of the memory's speed. Node traces of the
previous build put 7% of a one-stream round in such gaps and another 11% in transfers and waits for other GPUs. A decode
layer of up to 64 rows now runs these kernels, each a single launch (`providerone.cuda.sm70`):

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

## Measurements

10-cell matrix on SC117 (`tools/matrix_benchmark.py`, frozen `plan-ds41-v1`, 512 output tokens per request, greedy,
one server session with one repeat per cell, 180 W, image `67b43e682057`, `--parallel 32 --context 65536
--prefix-host-bytes 16G`, corrected source `aef6e42a`). Ten requests across five cells rendered 2 to 27 tokens above the
planned length. The reference is the frozen 1Cat-vLLM deployment on the same host at 180 W with its configured
1,048,576-token context and the same benchmark plan. The first three measurement columns show ProviderOne vs 1Cat.
These measurements describe the tested deployments and workloads. One repeat per cell leaves between-session
uncertainty unresolved.

| Cell | Prefill tok/s | Decode tok/s per user | Output tok/s, whole run | ProviderOne p99 token gap (ms) |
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

All admitted ProviderOne replies streamed concurrently. Whole-run output rose in all ten cells, while median
per-user decode was lower in seven. The largest observed ProviderOne token gap was 308.5 ms at C24 4K.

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
- Answers (greedy, thinking off): two photos described correctly, OCR of a rendered "PROVIDERONE 2026", counts of 5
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

## Measurements that stood in the recipe

Moved here on 2026-12-25, when the recipe became a guide to the present. The numbers and conditions are unchanged. Where no date is
given, the recipe had none. "D3" is the fixed draft depth of that time, "C16" sixteen requests at once.

### First run of the 1214 checkpoint (2026-12-20)

Image of source `a0addad7`, 8x V100, TP8/ETP4, production flags with
`--drafter .../DeepSeek-V4.1-Flash-1214-DSpark.gguf`, model AtomicChat `DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO`
IQ2_XXS with its IQ4_NL Engram shard as `engram_file`, the 1214 mmproj. The vision router bias read from the
backbone's `exp_probs_b_vl` tensors equals the 1017 file (sha256 `710b1126…`). Text, thinking, a Russian prompt,
two image colors, parallel tool calls (two calls in one reply) and a 300-word sampled story without repetition
passed; the C1 sampled story decoded at 94.3 tok/s with every request drafted. Teacher-forced `quality_eval`
corpus-v1: prefill perplexity 3.1287, decode 2.1747 (the 1017 production checkpoint: 3.2078 / 2.2388; a different
checkpoint, so not a paired regression test).

### Prompt index scans: one GPU, and a pause inside (2026-12-22)

Before, `torch.mm` wrote 32 FP16 scores per row and key (about 51 GB for 1,024 local
rows at 786,432 keys) and a second kernel read them back. A prompt tile then held 64 MiB of head scores
beside up to as much of combined scores.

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

Earlier checks at 128K exercised both cold
prefill and decode beyond the 16K cutoff.
They do not measure long-context quality or throughput.

### Serving at ETP2 and ETP1

DSpark serving at ETP2 and ETP1 has run the 12-cell 8K throughput matrix in several A/B windows (8x V100, 185 W, RotorQuant Q4):

- [faster drafted rounds](#faster-drafted-rounds-and-w6-drafting-2026-12-03): +7.2% / +7.6% aggregate decode;
- the [depth table of that time](#shared-verify-capture-pool-2026-12-04);
- [drafting through C8](#drafting-through-c8-and-decode-overlap-2026-12-05): ETP2 1.012;
- [prefill2](#serving-results-prefill2-native-prompt-rope-and-growable-allocator-segments-2026-12-06): prefill +5.8-6.2%.

Not run there: the [rows by confidence](#rows-by-confidence-2026-12-22) that replaced the depth tables (CPU tests only), teacher-forced
quality, and worst-case memory (long decoding sessions beside cold 1M prompts).

### Startup and host pinning

**Startup.** With warm extension and page caches, the C24/C32 matrix server became ready in about 45 s.
The C1/C8/C16 server took about 85 s with disk reads during startup. The earlier startup study measured 47-48 s
warm, down from 144-375 s, and 126 s with model pages dropped, down from 166 s. The decode
graphs took about 9 s.

**First start, kernels.** The first six extensions of the parallel prebuild took about 57 s together, 175 s one after another
(2026-12-07, image 60b15fe2 compilers in a 16-CPU container, no GPU). Before the kernel `.cu` files stopped including the Torch headers
(their tensor checks and bindings are host `.cpp` files) this was 224 s (715 s). The slowest were the DeepSeek decode-MoE kernels (53
s).

**Pinning the host tier at startup.** With a 12 GiB share the chunks are 256 MiB, 256 MiB, 512 MiB, 1, 2, 4 and 4 GiB. Serving never
pins: pinning on demand inline on the scheduler thread froze all serving for 2.5-44 s when eight ranks pinned a 1 GiB/rank chunk at
once on 8x V100 (measured in four benchmark arms per window, against an earlier unmeasured estimate of 50-100 ms). Pinning 2 GiB/rank
at startup took 6.1 s (ETP4, 8x V100); a restored image already pins its layout, so a production restart with `--kv-persist-dir` pins
nothing more. Serving A/B (ETP4, B H H B, 16 GiB tier, fresh state): the sampled C6 cell's first token came 1.8-1.9 s after the request
against 3.7-7.3 s before, with the 12-cell matrix unchanged (aggregate decode 0.999, 0.989-1.009; prefill 1.001).

**Writing saved chats.** With the previous format, writing measured 87-111 s for 11.1 GiB/rank (64-108 s over 12 earlier shutdowns;
spill from VRAM included, all ranks writing), about 100 MiB/s per rank at worst. The launcher keeps that rate until the new path is
measured on the 8x V100 host.

### Nine full windows without drafting

The profile was ETP4 with `--context 1048576 --parallel 32 --kv-full-windows auto`, `--temperature 0`, `--no-drafts`, and RotorQuant
Q4. On eight 32 GiB V100s at 185 W per GPU, source `20862048` selected nine lanes and reported 9,843,328 shared KV tokens. A private
engine test reserved nine full windows, materialized one history through the last context position, and verified that eight peers
advanced during a late prefill pause. The live API advertised 1,048,576 tokens, tokenized a 140,004-token prompt, and passed short
greedy generation and streaming checks. Full-length HTTP generation, a live expert placement at 1M, and long-context quality and
throughput remain unmeasured.

### One stream over the context length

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
by the [ten-cell matrix](#the-ten-cell-matrix-of-bef83f5b), whose paths only gained the bitwise-equal
candidate scoring.

The `plan-ds41-v1` plan of these runs is not in the repository.

### The ten-cell matrix of `bef83f5b`

On eight V100s at 185 W with RotorQuant Q4 and `--kv-full-windows auto` (image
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

### Strict tools and drafting

On 2026-11-28 the server began to draw an idle grammar's rows on every GPU and its constrained rows on rank 0's. On eight
V100s that step raised a short strict-tool request from 30.7 to 112.5 tok/s and a
3,488-token strict `write_file` call from 50.4 to 99.7 tok/s with the same tokens.

On the eight-V100 native-context profile, three matched foreground strict-tool
requests overlapping a 640-token background reply drafted zero proposals at
`57794eac` and 165–168 each at `a81495cf`. The foreground median rose from
53.85 to 82.20 tok/s with identical tool names and argument strings. The
background median fell from 47.79 to 43.67 tok/s, and the time from submitting
the foreground request until both finished rose from 13.37 to 14.59 s. The
solo smoke test was about 131–132 tok/s in both arms. All four requests in
a concurrent foreground test drafted. These are scoped mixed-workload checks.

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

On the eight-V100 native-context profile at source `9a23665e`, the
8,193-token singleton-tail reproducer accepted 36 proposals and matched all
48 target-only output tokens. The exact-cache repeat drafted zero. A cold
189,326-token greedy request with thinking and an ordinary tool declaration
accepted 32 of 48 proposals. This exercises those paths, with no claim of
production throughput or general output equivalence.

### First drafting check at three streams

An early check, before drafting was widened to 12 streams: on eight V100s at 185 W, a
controlled short-prompt run verified D3 work at one, two and three active requests and
ordinary decode at four. Draft
residency and graph captures reduced funded 1,048,576-token lanes from nine
to seven. A fixed-prefix comparison found that the four-row verifier and
ordinary decode could select different greedy tokens. Full-length D3
validation and paired perplexity and 8K throughput measurements are pending.

Later depth tables gave each number of streams its own depth (`5,4,3,2,1` was the default for a time), until the
[rows by confidence](#rows-by-confidence-2026-12-22) replaced them.

### Graph memory of the 128K profile

The standalone `f9606970` pressure run observed 11,554,240 KV tokens
with all 48 graphs. The `dcce7d0c` live ETP4 transition passed at the
generic 2,048 MiB allowance with a measured pool of 10,922,624 tokens.
The capacity of the 1,536 MiB allowance, live placement and performance
remain to be measured.
ETP4 completed an expert move in a running server with the generic allowance; with the 1,536 MiB one that was not run.

### Moving experts in a running server

- Earlier builds waited for every running request to finish first: 126 s in one production rebalance, 113 s of it waiting.
- Later builds held new requests only for the round in flight, but recaptured the graphs when a group's slots became or ceased to be
  canonical. On 8x V100 (`PROVIDERONE_DS41_TEST_EXPERT_REBALANCES`), holds were 9.5-11.0 s with a recapture (move 0.1-0.2 s, recapture
  about 9 s) and 0.1-2.2 s with the graphs kept; 1-2 live requests resumed each time, agent replays through the fences had no errors,
  and greedy replies with kept graphs matched a fresh capture on the same placement in 24 of 24 uncached prompts.
- With a route map on every layer (2026-12-22, image of `98bd390b`, same trigger, four
  streams at 8K context), three placements held admissions for 0.2, 0.1 and 0.1 s
  with the graphs kept; all four streams resumed and the longest gap between a
  stream's tokens was 123 ms. Those were swaps of one expert pair each.
  The maps cost no decode time from a saved placement (the 8K rows of [that window](#index-scores-on-the-tensor-cores-2026-12-21)).
- Until verify frames were sampled, a DSpark server's decode history held only ordinary rounds, and none at all when every round
  drafted.

### Order of prompts (2026-12-24)

Measured on 8x V100 SXM2, ETP4, DSpark drafts, sampled requests, 2026-12-24, one run each; before is one paused chunk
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
- Three prompts of 3K to 26K tokens gave the same log probability, to the bit, for each of their 41,997 scored tokens alone, together
  and beside a reply. Eight waves of a 30K prompt, images, a 12K and a 300-token message under live expert placements had no error; the
  lowest free memory on any GPU was 1.32 GiB in these runs (the floor is 512 MiB).

### Kept points

- One token before the end of a thinking prompt: without it, a 20,312-token first turn's next turn resumed at 16,384, then a point, and
  recomputed 3,927 tokens (+1.1 s to its first token). On 8x V100 with the point, turn 2 resumed at 20,311 and its first token came
  after 0.15 s instead of 1.12 s.
- A 13-turn agent session took 16.3 s cached against 81.0 s cold, with message boundaries as the only points (the rule of that time).
  The present rule was not measured with it.
- Until 2026-12-24 a prompt also kept a point at every 8,192-token chunk end, which made each chunk run
  [the decoder layers](#prompt-rows-of-the-decoder-layers-2026-12-24).

### Drafting after a cached turn

Before a slot kept its draft ring over a resume, such requests did not draft. In production, short tails that decoded without drafts
ran at 25-45 tok/s near 390K context; with the kept ring they drafted at 83-164 tok/s. The partial-window path was measured in the
[agent-session fix](#agent-session-regression-and-fix-2026-12-04): on a 175K-context sampled two-session replay its replies drafted at
about 112 tok/s where the previous build left them undrafted at 20-23 tok/s (no undrafted replies of 20; 10th-percentile reply 66.1
against 24.7 tok/s), and three more visits per arm at 40K and 175K followed.

### Quality checks with the served harness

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
equivalence criterion. Early decode in the long-prompt band is inconclusive.
The recipe called this loss "under investigation"; no result of that is recorded.

The correction in `aef6e42a` is the expert routing of split prompts (`1d763a3d`): at 1,024 forward rows and above, ranks exchange
global expert IDs and probabilities before they translate the routes to their own expert banks. It applies to text and mixed image
prompts.

## Prefix cache: garbage collection and simulations

Moved on 2026-12-25 from the [prefix cache page](../components/deepseek-v41-prefix-cache.md).

### Compact token ids and garbage-collection pauses (2026-12-07)

DeepSeek-V4.1 holds every retained token sequence compact: kept points, host-tier points and host row extents are
`array('i')` (`prefix_index.compact`), cut from the request's compact prompt (`PromptHash.ids`, built from the
engine's validation copy on the submitting thread; an image prompt is converted at admission, after its re-keying).
An extent shares its longest point's array instead of copying it, and the KV image's `ids.bin` is read back into
arrays. The index compares compact points with list prompts by value through their int32 views. Before, these were
Python lists: production rank 0 (~1,100 host points, ~330 extents, up to 96 kept points) held ~200M list pointers,
and CPython walks every element of a tracked list in each collection that reaches it: rank 0 logged full collections
of 1.5-2.2 s and young ones of 0.2-1.2 s, each stalling every stream (the decode stall budget is p99 <= 200 ms).
Every serving rank also collects once and freezes its startup heap (`gc.freeze`) before serving.

CPU reproduction (`tools/bench_prefix_gc.py`: a restored 16 GiB/rank tier of 495 entries / 330 extents / 1,102 points
through `kv_persist` and `HostTier.load`, then 120 turns of 24 conversations of up to 600K tokens through the
`PrefixOwner`; CPython 3.15.2 in the serving image): full collection 1.19 s -> 89 ms (18 ms with the startup freeze),
young collections during serving max 376 -> 48 ms, list pointers held by the prefix cache 134.6M -> 2.3M (the index's
eight recent prompts); per request, `keep_before`+`keep_end` median 64 -> 20 ms and `keep_reply` 8.6 -> 1.8 ms for
prompts >= 200K tokens (slices and comparisons are `memcpy`/`memcmp`), `place` 4.8 -> 3.1 ms, and the
submitting thread's prompt preparation +0.3-0.4 ms (one int32 copy); the restore's `HostTier.load` + keying 3.9 ->
0.24 s.

### Prefix cache simulations (2026-12-03)

No GPU was used. "Serving default" and "production" mean the state of that day.

#### Recency factor: hyperbolic candidate, not adopted

Production (DeepSeek-V4.1 TP8, agent load) loses an idle long conversation's chain after ~10-15 min: an exponential
recency factor lets a chain L times longer outlast a short one by only log2(L) half-lives. The candidate replaced
0.5^(age / halflife) in the value with 1 / (1 + age / halflife) (same half-life, long tail; the reuse count's decay
unchanged). `tools/prefix_retention_sim.py` replays deterministic traces through the real DeepSeek owner
(`PrefixOwner`, `prefixes`, `prefix_index`, `prefix_pins`, the DS41 `HostTier` over a lazily grown `HostArena`) with a
recording engine stand-in at production sizes (16 streams, 16 keep slots, 96 points, 7.32M-token pool, 850 B/token,
~5.2 MiB snapshots, 32K max_tokens) and a simulated clock; its docstring defines the workloads: (a) 12 agent loops
(25K-token prompts +0.5-2K/turn, sub-agents, new sessions) around one 644K-token conversation idle 0-60 min,
(b) the agent churn alone, (c) 8 agent loops and 10 human-paced conversations (5K-700K tokens, log-normal idle,
3 min median). Metric: re-prefilled tokens (tokens an earlier request computed that a request did not resume).
Seeds 1-3, host tier 2 and 12 GiB/rank. Results (means of the three seeds):

| Host/rank | Policy | (a) 644K chain kept for | (a) chain lost on return, seeds of 3, idle 15 / 20 / 30 min | (b) re-prefilled per hour | (c) re-prefilled per 2 h |
|---|---|---|---|---|---|
| 2 GiB | exponential 120 s (serving default) | 705-715 s | 3 / 3 / 3 | 87K | 4.39M |
| 2 GiB | hyperbolic 120 s | 985-1305 s | 0 / 2 / 3 | 471K | 2.29M |
| 2 GiB | exponential 1800 s, pins 3600 s | 545-1175 s | 1 / 3 / 3 | 1.04M | 8.02M |
| 12 GiB | exponential 120 s | 895-1045 s | 1 / 3 / 3 | 13K | 2.52M |
| 12 GiB | hyperbolic 120 s | 1255-2225 s | 0 / 0 / 1 | 235K | 1.12M |
| 12 GiB | exponential 1800 s, pins 3600 s | 1165-2265 s | 0 / 1 / 1 | 780K | 3.45M |

Hyperbolic recency keeps the long chain about 1.5-2x longer and halves (c)'s re-prefill, but it regresses pure agent
churn (b) 5-18x (agent hit rate 0.992-0.999 against 0.998-1.0), and past its longer survival (a) costs the agents
more while the chain is lost anyway. By the adoption rule (no regression of (b)) it was not adopted; the serving
formula is unchanged. Attribution: hyperbolic in VRAM values only regresses (b) to 365K, in host entries only to
178K. Diagnostic (workload b, seed 1): 25 of 101 new agent sessions went cold under hyperbolic recency (1 under
exponential) although a kept point held their shared 12K-token preamble: all 32 slots held kept chains, so the fork
had no free slot, resuming in place would discard more than going cold, and the cold placement then evicted an idle
chain anyway. Long-tailed values keep idle chains holding slots; a fork that takes the cold path's victim slot
removes that loss (implemented and re-evaluated below). The deployment workaround (1800 s half-life, 3600 s pins)
is worse than the default on every workload here. Simulation limits: synthetic traces, fixed service-time model
(3,000 prefill tok/s, 40 decode tok/s per stream), no prefill serialization; small numeric differences change
individual runs (an earlier run differing only in the floating-point rounding of the hyperbolic factor had (c)
seed 2 at 2 GiB as a loss, 2.86M against 2.42M, where this run has a gain), so per-seed values matter more than any one mean.

#### Fork into the cold victim, and hyperbolic recency with it

The same simulator and matrix (workloads a/b/c, seeds 1-3, 2 and 12 GiB/rank) for exponential 120 s and hyperbolic
120 s, each with and without the fork into the cold victim (`-nofork` policies); (b) and (c) also over seeds 4-9.
The `-nofork` runs reproduce the earlier matrix exactly (120 of 120 runs). Noise: the traces are chaotic, so any
placement difference reshuffles later evictions. Changing the prefill rate from 3,000 to 2,999.9 tok/s (no fork)
moves a seed's total by up to 89K (b, 2 GiB), 84K (b, 12 GiB), 2.0M (c, 2 GiB) and 1.75M (c, 12 GiB); a
rounding-only change of the recency factor moves nothing. Re-prefilled tokens (thousands) per seed 1-9:

| Host/rank | Workload | exponential 120 s, no fork | exponential 120 s with the fork (adopted) | hyperbolic 120 s with the fork |
|---|---|---|---|---|
| 2 GiB | (b) per hour | 111 55 94 170 130 125 106 50 100 | 99 55 129 170 130 40 47 72 100 | 181 147 198 211 155 160 109 114 167 |
| 2 GiB | (c) per 2 h | 5501 2420 5248 2514 3426 3963 1563 2712 3510 | 5501 2749 5248 2514 3426 4013 1563 2712 3476 | 2509 2391 1715 2018 1875 1668 1562 3866 2346 |
| 12 GiB | (b) per hour | 0 26 13 36 20 24 0 0 20 | 0 26 13 0 0 0 0 0 13 | 151 38 13 85 62 13 122 16 83 |
| 12 GiB | (c) per 2 h | 2908 1374 3268 1751 2500 2796 1976 614 977 | 2908 1367 3260 1751 2500 2877 1421 614 977 | 756 1084 986 785 684 2002 1205 1248 1537 |

Workload (a), seeds 1-3: with the fork, exponential recency returns exactly as without it (chain lost on return at
idle 15 / 20 / 30 min in 3/3/3 seeds at 2 GiB, 1/3/3 at 12 GiB; kept for 705-715 s and 895-1045 s); the agents'
own re-prefill during (a) is unchanged at 2 GiB and lower at 12 GiB (idle 60 min: 52/44/45K to 0/44/13K).
Hyperbolic with the fork: lost in 1/2/3 seeds at 2 GiB and 0/1/3 at 12 GiB, kept for 745-1425 s and 1145-1395 s.

Fork into the cold victim: every per-seed change is within the timing noise, 20 of 36 (b)/(c) runs are identical,
and the sums over seeds 1-9 are -99K (b) and +345K (c) at 2 GiB, -87K (b) and -489K (c) at 12 GiB. The largest
increase, (c) seed 2 at 2 GiB (+329K), has one fork into a victim (6,100.7 s), which saved its 8,001 tokens; the
rest is 14 later requests whose placements diverged (six human returns lost, one 240K-token return kept), the
same divergence the timing perturbation shows. Adopted (it only replaces cold placements by forks).

Hyperbolic recency with the fork: the fork recovers about two thirds of its (b) loss (seeds 1-3 mean 471K to 175K
at 2 GiB, 235K to 67K at 12 GiB), but (b) still regresses against exponential on 9 of 9 seeds at 2 GiB (+25K to
+120K, above +60K on 6 and beyond the 89K noise on 2) and 8 of 9 at 12 GiB, while (c) gains on 8 of 9 and 7 of 9.
By the adoption rule (no (b) regression per seed) it stays not adopted; the serving formula is unchanged.

#### Host-entry recency half-life 1800 s, adopted

The simulator's policies separate the VRAM recency factor from the host-entry one (`host600`, `host1800`, `hyphost`:
exponential 120 s in VRAM, then 600 s, 1,800 s or hyperbolic 120 s for host entries), with the fork, (a) seeds 1-3,
(b)/(c) seeds 1-9, against exponential 120 s in both. At the deployment's host tier (12 GiB/rank), re-prefilled tokens
(thousands) per seed 1-9:

| Workload | exponential 120 s in both | timing noise (2,999.9 tok/s) | host entries 1,800 s |
|---|---|---|---|
| (b) per hour | 0 26 13 0 0 0 0 0 13 | 0 -26 0 0 40 13 13 0 -13 | 39 5 47 43 58 27 55 87 3 (sum +312K, 7 seeds worse) |
| (c) per 2 h | 2908 1367 3260 1751 2500 2877 1421 614 977 | -996 666 -1667 794 -1055 -1156 1219 -83 285 | 910 1527 1411 931 1560 1158 1151 867 1132 (sum -7.03M, 6 seeds better) |

(a): the 644K chain stays servable 1,875-2,395 s instead of 895-1,045 s, returns whole after a 30 min idle in 3 of 3
seeds (0 of 3 before) and is lost at 45 and 60 min as before. At 2 GiB/rank: (b) sum +54K (4 worse, 4 better), (c)
-4.07M, (a) kept 825-1,005 s against 705-715 s. 600 s and hyperbolic host recency keep the chain for less and gain
less in (c). The (b) cost (agent churn's one-shot chains outlive their usefulness in host RAM a little longer, so a
few new sessions' spills displace each other: about +35K tokens per hour, about 12 s of prefill at 3,000 tok/s)
was accepted for the gain in (a) and (c). Implemented as `HOST_HALFLIFE` (no flag: `--prefix-value-halflife` stays the
VRAM half-life); the simulator's `host1800` now runs the serving code and reproduces these runs exactly (workload b,
seed 1, 12 GiB: 39,560 tokens, identical host and placement counters). Gemma 4 SM70 shares the host tier and its
values, so the change applies there too (no Gemma-specific measurement).

#### Pausing decay while idle: evaluated, not adopted

Candidate: values age only while the engine has work, and are frozen while it is idle. Under exponential decay this
cannot reorder existing entries: an idle period multiplies every value by the same factor. Nothing is evicted while
idle (there is no pressure), so idle time alone never costs a kept point. Freezing only removes the head start that
entries created after the idle period have over older ones. That keeps the previous burst's finished sessions as
strong as a returning conversation, and they compete with it.

Simulation used `tools/prefix_retention_sim.py` with fork-into-victim, host 1800 s and 12 GiB/rank, comparing the
frozen clock with wall time:
- (b) and (c) moved within timing noise.
- On a single-owner trace (one long conversation, agent bursts, log-normal idle gaps), agent cold starts rose on 3 of
  9 seeds where the noise was 0.
- In (a), the 644K chain was lost after a 30-minute idle on 2 of 3 seeds, against 0 with wall time.

The implementation was reverted.
