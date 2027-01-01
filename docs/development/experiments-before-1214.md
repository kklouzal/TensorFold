# What was tried before 2026-12-20

Read this before you start on a speed or memory idea. It lists what was tried on each model, what came out, and why.
Nobody should have to repeat an experiment that failed.

* DeepSeek-V4.1 work since 2026-12-20 (the 1214 checkpoint) is on its own page: [experiments](experiments.md).
* What a change must pass: [testing methodology](../testing-methodology.md).
* What another V100 project tried: [rejected paths][onecat-rejected].

Contents:

1. [How to read this page](#how-to-read-this-page)
2. [DeepSeek-V4.1, earlier checkpoints, on V100](#deepseek-v41-earlier-checkpoints-on-v100)
3. [Gemma 4 on V100](#gemma-4-on-v100)
4. [Flash Next (SC117) on V100](#flash-next-sc117-on-v100)
5. [GB10](#gb10)
6. [Method lessons](#method-lessons)

## How to read this page

**Status.**

* **Adopted**: went into the product. A later change may have replaced it.
* **Rejected**: measured, and worse, or no better at a higher cost.
* **Unproven**: measured or modeled, but no gain was shown, so it was not adopted. It is not proved to be worse.
* **Ruled out**: a calculation or a small test showed that it cannot help enough, or cannot work.
* **Deferred**: worth a look, not done.

"Again if" says what would have to change before another try makes sense. An entry without it has no known reason to
be tried again. Many results come from private test logs. Where a published section exists, the entry links to it.

**Numbers.** "+3%" means 3% more tokens per second, unless the text says *time*. "1.021 (1.018-1.024)" is a ratio to
the reference with its 95% interval; above 1 is faster. "+6.4 / +4.3%" is greedy / sampled, unless the text says
otherwise. A result without an interval is a point estimate. Each result holds for its own build and settings only.

**Words.**

| Word | Meaning |
|---|---|
| C1, C8 | one, eight requests at the same time |
| round | one decode step of all active requests: draft, verify, accept |
| verify frame | the target model's pass over the last token of each request and its drafts |
| row | one token position in a pass; four requests with three drafts each make 16 rows |
| depth, D3 | number of drafted tokens per request and round |
| bypass width | number of requests from which the server stops drafting |
| TP8 | the dense weights are split over eight GPUs |
| ETP4, ETP2, ETP1 | each expert is split over 4, 2 or 1 GPUs; a lower number leaves more memory for the KV cache |
| rank | one GPU's process |
| KV pages | size of the KV cache pool; more pages hold more or longer conversations |
| LL sum | this project's own low-latency all-reduce for few rows; NCCL does the larger ones |
| capture | a pass recorded as a CUDA graph, then replayed without Python work |
| alone | the kernel was timed by itself, not inside the server |
| matrix | the standard set of serving cells: several numbers of requests, greedy and sampled |
| NLL | negative log-likelihood per token on fixed text; lower is better; the accepted margin is 0.005 nats |

## DeepSeek-V4.1, earlier checkpoints, on V100

If an entry says nothing else: eight V100-SXM2-32GB, the 1017 checkpoint with its DSpark drafter (at most five
drafts), TP8/ETP4, RotorQuant Q4 KV, 16 lanes, a 1,048,576-token context, and the 12-cell matrix (C1, C2, C4, C8, C12,
C16, greedy and sampled, cold 8,192-token prompts, 512 output tokens). The power limit was 185 W a GPU until
2026-12-08, then 200 W.

### Adopted (DeepSeek)

| Change | Main result |
|---|---|
| [Stop drafting at four requests, not eight][ds-w4] | decode +3.54% (2.95-4.13), prefill +4.98% (4.68-5.28) |
| [Batched draft head, new expert kernels, drafting to C5][ds-w6] | the first large step of December |
| [One memory pool for all captured verify frames][ds-pool] | 576 to 256 MiB, KV pages +4.6% |
| [Router gate, dense rows and HC kernels from 9 rows][ds-gate] | only from 9 rows; see below |
| [Drafting to C8, shared expert on a side stream][ds-c8] | decode 1.021 (1.018-1.024) |
| [Rank-local index top-k][ds-topk] | only for the 65,536-position class and larger |
| [Prompt experts read the file format directly][ds-direct] | KV pages +3.1%, warm first token 8-10% sooner |
| [Draft attention banks kept in FP16][ds-fp16] | time per round -1.5%, KV pages +2.5% |
| [Prompt router and compressor on tensor cores][ds-tc] | FP64 sums of chunks, for accuracy |
| [Sequence-parallel index and KV projections][ds-pre2] | prefill 1.067 / 1.059 / 1.055 at ETP4 / 2 / 1 |
| [Smaller prompt reserve][ds-res], then [one per ETP][ds-res2] | KV pages +12.3%, then +5.4% at ETP4 |
| [Drafting to C12][ds-c12] | steady C9-C12 up; 4.9% fewer KV pages; matrix check outstanding |

### Drafting and scheduling

* **Rejected at first, adopted later: drafting at C6 to C8.** The first test gave sampled C6 +1.6%, C7 +0.3% and C8
  -0.9% for about 3.9% of the KV pages. After rounds became cheaper, the same idea gave C6 +6.4 / +4.3%, C7 +4.4 /
  +3.8% and C8 +3.6 / +2.2%, and the project accepted the KV cost.
* **Rejected: drafting at C13 to C16.** Steady decode gained 1.050 / 1.042 / 1.048 / 1.039 at C13 / 14 / 15 / 16 (200
  W, 40 s windows). The matrix lost: decode after the prompts 0.930 (0.915-0.945), sampled C16 0.744, KV pages -9.8%.
  Prompts that fill stop drafting, and 512-token replies end soon after. *Again if* replies are long or a verify row
  gets cheaper.
* **Rejected: other depths.** Every change of one step lost or was noise: C4 at depth 4 -4.5%, C5 at depth 3 -1.3 /
  -2.4%, C2 at depth 4 -0.4 / -0.9%, C6-C8 at depth 2 -0.1 to -1.2%. The whole table one deeper gave 0.947-0.994. One
  shallower gave 0.947-1.026 and lost in 13 of 16 cells. *Again if* the cost of a verify row or the acceptance changes
  clearly.
* **Rejected: one fixed depth of 4 instead of an adaptive depth** (drafting below eight requests). It saved 370 MiB.
  At C1, C8 and more it cost nothing measurable, but below eight requests decode fell 6.39% (4.85-7.91), sampled C3 by
  15.7%.
* **Rejected: never drafting while a prompt fills.** Two long agent sessions that start a few seconds apart fell to
  61.6 tok/s. The version before had 72.1. The matrix did not show it, because all its requests start together. The
  rule now covers only paused long prompts: [regression and fix][ds-agent].
* **Rejected: removing that rule completely.** Decode 0.986 on identical text, time to first token 1.097, prefill
  0.978.
* **Rejected: the FastRUA drafter.** The matrix fell 4.4% (1.5-7.2), sampled C1 20%. It kept 1.63 drafts a round, the
  production drafter 2.12. Merged weights lose more with each step towards FastRUA. A sweep of fixed depths from 1 to
  7 lost in all 12 cells: [drafter][ds-rua], [depths][ds-rua-d]. *Again if* a drafter is trained on this quantized
  target.
* **Rejected: verify seven FastRUA drafts in two stages.** Decode -6.61% (6.04-7.17) against the production drafter.
* **Unproven: skip the output head for draft rows that are not used** (FastRUA at depth 3). +0.013% (-0.42 to +0.45).
* **Deferred: put ordinary requests into the verify frame** instead of a second pass. No measurement exists.
* **Ruled out: balance the draft experts between GPU halves.** The slow GPUs do the same work as the fast ones. The
  difference belongs to the GPU, not to the data.
* **Policy: longest decode pause during another prompt.** The project set 160 ms. 175 ms gives a little more prefill:
  1.004 at ETP4, 1.012 at ETP1.

### Prefill and decode at the same time

* **Rejected: prompt rows and decode rows in one pass.** A pass has a fixed cost of 156-163 ms. The idea needs less
  than 14-25 ms. Pieces of 4,096 / 2,048 / 1,024 / 512 rows reach 0.91 / 0.78 / 0.63 / 0.39 of the rate of 8,192 rows
  (C1, cold 8K-131K prompts). *Again if* the fixed cost falls about ten times. About 136 ms of it was in the experts.
* **Deferred: 4,096-row prompt pieces.** About +16% KV pages for -9% prefill. This is a product decision, not a speed
  gain.
* **Held: decode on a second GPU stream beside prefill.** Estimate only: +0.4 to +2% decode, +1 to +3% prefill.
  It needs a second communicator and a second mailbox. Nothing was measured. A project decision holds it: ask before you
  start ([open work](roadmap.md#open-work)). See also the Flash Next test below.

### Sums across GPUs

* **Rejected: LL sums of 16 rows inside verify frames.** C4 0.6 / 1.4% slower. Outside verify frames 16 rows are right
  at ETP4 and ETP2 (C12 rounds about 1.7% faster).
* **Rejected: the same 16-row limit at ETP1.** C12 rounds took 4.7 / 5.1% more time, C16 rounds 9.4 / 9.6%. ETP1 stays
  at 11 rows. After the last GPU arrives, LL needs 68.5 us and NCCL 29.6 us. The cause is this tail, not waiting for
  slow GPUs.
* **Rejected: a 12-row limit at ETP4.** C16 rounds were 0.8-1.0% slower.
* **Ruled out: a two-step peer-to-peer sum for 12 to 64 rows.** These V100s have no NVLink between all pairs. At 16
  rows LL already needs 54.7 us and NCCL 44.9 us. *Again if* the hardware has all-pairs links.
* **Rejected: NCCL settings.** `NCCL_PROTO=^LL` made C4-C7 rounds 2-4% slower. `NCCL_GRAPH_MIXING_SUPPORT=0` gave
  1.000 (0.991-1.008) and is not safe here.
* **Unproven: run the shared expert on the side stream only up to 12 rows.** 1.001 (0.992-1.010) at ETP1, 0.997
  (0.992-1.001) at ETP2, 0.997 (0.992-1.003) at ETP4. Starting it after the router gave 0.999 (0.992-1.005).
* **Rejected: seven peer-to-peer steps for the prompt index exchange.** 87% fewer bytes, but 1.60 times the time at
  256 rows, 1.31 at 1,023 and 1.013 at cold 8,192. One all-to-all call was faster alone, but showed no gain in the
  server.

### Decode kernels

* **Rejected: one fused kernel for split-key attention.** Alone it was faster at every row count, an expected 0.4-0.5
  ms a step. In the server: decode 1.000 (0.996-1.003), prefill 0.999.
* **Rejected below nine rows: router gate that reads its weights once.** Alone it was faster. In the server, a C1
  round spent 634 us in it, the old kernel 516 us. From nine rows it wins and is in the product.
* **Unproven: a more exact router kernel near the memory limit.** Decode 0.993 (0.985-1.000), sampled C1 0.912. The
  predicted gain at C8-C16 did not appear. A later review called the loss at C1 a change of text, not a proved
  slowdown.
* **Rejected: an FP32 copy of the router gate.** 169 MiB a GPU, about 2.7% of the KV pages, for an estimated +0.7%.
* **Rejected: pick the experts with one packed warp.** Equal alone (5.2 us). In the server 18.27 us instead of 11.36
  us. Four warps need 10.05 us and were adopted; the matrix stayed at 1.000 (0.997-1.004).
* **Rejected: one scale factor for an FP16 router.** 1.32 times the time at one row, and worse text scores: decode NLL
  +0.00285 (+0.00017 to +0.00563) on held-out documents.
* **Rejected: two tiles per thread block for single-tile dense passes.** 11.2 became 15.9 us. It helps only passes
  with several tiles.
* **Rejected: rank-local top-k for the 32K class.** 21-87 us a round slower at one to six rows.
* **Rejected: a verify capture for 8K positions.** About 100 MiB, and no matrix row used it. Classes above 32K are
  unproven; each costs memory.
* **Rejected: exact packed Q5_K banks for small rows.** 69-76% more time at one row.
* **Rejected: smaller kernel ideas.** A direct dense kernel for one row (-23.5% on the index and KV projection), a
  tail tile in the expert GEMM (-4.09%, 2.73-5.44), rotation by warp stages (3.93-6.31% more time), SwiGLU without its
  extra sum (-0.41%), the H64 encoder in Triton (6.79 against 5.68 us).
* **Unproven: small bounds.** An order-free HC kernel could save 0.16 ms a round at 6 rows and 0.45 ms at 16. The
  index merge is at most 0.08 ms of about 24 ms. The output projection takes 16.5 us in the server and 8.7 us alone;
  the cause is unknown, and the bound is 0.24 ms a round.
* **Warning: Triton 3.2 computes wrong FP16 products on V100** when the second operand is transposed and has 64 or
  more columns in a block. Every BF16 `tl.dot` is wrong too. FP32 is right. Check each new Triton kernel against FP64.

### Prefill kernels

* **Rejected: read the file format directly at 8,192 rows.** 0.2 to 1.7 ms a layer slower for 2-bit experts. The
  direct path has a row limit for each format. Using it for more rows of one 2-bit format gave 0.96-0.976 of the time
  alone, but 1.0014 / 1.0005 in the server, and went back out.
* **Rejected: prompt router on plain cuBLAS FP16.** Error 8.4e-7 instead of 5.3e-7. FP32 running sums were 1.29 times
  worse. FP64 sums of chunks have 0.22 times the error and were adopted.
* **Rejected: root-mean-square sums without a fixed order.** Late decode NLL +0.00420 (+0.00158 to +0.00674). The
  version with a [fixed order][ds-rms] is in the product.
* **Unproven: tensor-core router for 161 to 289 rows.** Quality +0.00556 (-0.01236 to +0.02999), for at most about 1
  ms.
* **Rejected: overlap the old attention path on a second stream.** All seven tested sizes were slower.
* **Ruled out: ready-to-use expert banks for every layer.** About 0.64 GB for each of 40 layers on each GPU.

### Memory and KV cache

* **Rejected: charge captures only what they use.** KV pages +2.9%, but the lowest free memory was 356.5 MiB. The
  limit set before the test was 512 MiB. *Again if* the largest temporary buffers shrink.
* **Rejected: drop the 400 MiB joined copy of the Engram gate input.** The lowest free memory did not change in two
  runs. The peak is where the allocator's largest block ends, not the sum of live tensors.
* **Rejected: move memory blocks after loading.** 117,141 pages, against 118,182 without it. Growable segments gave +1
  to +1.4% instead: [results][ds-seg].
* **Rejected: other page allocators.** Linked spans needed 1.34 / 2.48 ms for wide returns instead of 0.79 ms. A heap
  made the slowest attaches 3-5 times slower. Interval lists needed 5.7-29 ms instead of 1.4 ms on scattered pages. A
  faster version that passed the host tests gave -0.008% (-0.401 to +0.386) in the server.
* **Rejected: normalize each key and value channel before Q4.** Error of values -0.4%, but the error of row norms was
  six times higher on held-out text. Fitted Q4 thresholds also failed on held-out text.
* **Rejected: keep the hottest experts uncompressed.** About 4.2 GB a GPU for about 3%.
* **Policy: one expert placement for prefill and decode.** Separate placements were only modeled. The project keeps
  one, chosen for decode.

**Which conversations to keep** (simulated with synthetic workloads, 2026-12-03):

* **Rejected: rank by recent use with a hyperbolic decay.** With many short agent sessions, tokens to compute again
  rose from 112K / 55K / 95K to 360K / 488K / 566K an hour with 2 GiB.
* **Rejected: a clock that runs only with activity.** More cold starts in three of nine seeds.
* **Not chosen: a 600 s half-life for the host tier.** It keeps a 644K-token conversation for 1,135-1,475 s. The
  project chose 1,800 s, which keeps it for 1,875-2,395 s and computes about 35K more tokens an hour again. With 120 s
  it was lost by 20 minutes. A clock that follows the fill level is untested. Since 2026-12-31 DeepSeek-V4.1's host tier has
  [another order](experiments.md#which-chats-stay-in-host-memory) without a half-life.

### Two pipeline stages (PP2)

**Deferred by project decision on 2026-12-01.** Two stages of four GPUs ran correctly without drafting at ETP4, ETP2
and ETP1, with a cold 1M prompt. Drafting was never qualified. The code is not in the product; old branches are on the
public branch `archive/deepseek-experiments`.

* No fair test against TP8 exists. The only comparison crosses builds, drafting, lanes (32 and 16) and KV sizes. There
  PP2 decoded 25.4 tok/s and TP8 141.5 tok/s as means of 12 cells.
* **Two result credits between the stages**: decode +42.17% (39.67-44.72), prefill -0.28% (0.10-0.47).
* **ETP1 against ETP2**: decode -3.75%, prefill -1.89%, 402 MiB less memory (one visit each).
* **Shared ETP2 expert banks**: 540 MiB less a GPU, timing +0.02% (-1.25 to +1.31): [published][pp2-banks].
* **Rejected: a sampler without sorting.** Sampled quality at C8 was worse. The ordered sampler gave +12.8%
  (11.6-14.0).
* *Again if* somebody finishes drafted verification across the stages. Measure TP8 and PP2 with the same source.

## Gemma 4 on V100

The model is the 26B-A4B NVFP4 export with the DFlash drafter, TP8/ETP4 on eight V100-SXM2-32GB. There were two
periods:

* **November 2026**: 150 W a GPU. Throughput tests ran C1, greedy, a 32K allocation and five draft rows.
* **December 2026** (19 and 20): 200 W, a 262,144-token context, INT8 drafter. "Sampled" is a set of six short C1
  cases; "matrix" is greedy 4K and 16K prompts at C1 and C8.

In this part, two values with a slash are two runs, unless the text says otherwise.

### Adopted (Gemma)

| Change | Main result |
|---|---|
| [Ordered expert sums, groups of 16, faster FP4 decode][g-nov] | prefill of long prompts +75 to +79% (DFlash, HTTP) |
| [Exact five-row kernels][g-five] | the first exact-row kernels; same outputs |
| [Full-attention KV in RotorQuant Q8][g-conc] | sliding-window rings stay FP16 |
| Drafting for replies with a strict tool grammar | +51 / +57% (two runs) |
| Drafts copied from the prompt | 2.24 times on code edits, 1.106 as mean of the cases |
| Two depths at C1 and C2, chosen by acceptance and GPU time | C1 1.051 / 1.051, C2 1.051 / 1.051 (two runs) |
| More depths, with a cost for each switch | sampled C1 1.033 / 1.032 (two runs), matrix unchanged |
| FP32 LL all-reduce for few rows | sampled C1 1.040 / 1.039 (two runs) |
| Attention kernel chosen by the number of tiles | C1 +0.6 / +0.9%, C8 16K after the prompts +6.9% |

### Drafting

* **Rejected: a fixed number of draft rows other than the default.** The best number depends on the text. In December,
  sampled C1 against three rows: two rows 0.859, four rows 1.038 (stories 0.927 / 0.952), six rows 0.986, eight rows
  0.961. In November, against five rows: three rows gave code -11.5% but prose +8.3%, eight rows gave lists -18.4%.
  Choosing by acceptance replaced this search: [row history][g-recipe].
* **Rejected: choose the depth at C3 to C6 too.** Two runs: C4 0.988 / 0.986, C6 0.979 / 0.983. Only C1 and C2 choose.
* **Rejected as built: more depths without a switch cost.** Sampled C1 +3%, but matrix C1 4K 0.982 (0.975-0.989). Old
  timings of unused depths and too many switches caused it. Both were fixed, then it was adopted.
* **Rejected: forget acceptance faster.** Decay 0.5 gave matrix C1 0.970 / 0.956, and 0.7 gave 0.970 / 0.972. It is
  0.9.
* **Rejected: draw the draft with the same random numbers as the target.** 0.967, and 0.961 without a tail cut. A
  sharper drafter gave 0.996 and 0.995. The drafter is flatter than the target, so its draw leaves the best token more
  often.
* **Rejected: choose between drafting and serial decode by measured cost at C1 to C8.** Greedy C1 fell from 270 to 239
  tok/s at 4K and from 238 to 197 at 16K; C2 rose 12% and 8%. The cost was wall time from launch to collection, not
  GPU time.
* **Rejected: separate random draws for draft and target** (November). Code 187, prose 123, lists 112 tok/s, against
  171, 154 and 179 without drafts. Drafts checked against the target's own seeded draw replaced it.
* **Rejected: BF16 drafter.** 277 / 243 tok/s at C1 (greedy / sampled), INT8 283 / 251.
* **Rejected: a drafter head with fewer tokens.** 98K tokens lose about 5% at each position and save about 1.4% of a
  round. *Again if* there is a public frequency table for the tokenizer.
* **Unproven: the small assistant model Google offers as drafter.** Not built. High effort, and its card says that it
  may not help the 26B model at batch size 1.
* **Deferred: tokens that a grammar forces, and drafts with two branches.** Small expected gain or high effort.

### Decode kernels and graphs

* **Rejected: draw one row's weights in larger batches.** Alone 0.86-0.90 of the time. Replies without drafts, the
  only case that uses it, fell to 0.988 / 0.983.
* **Rejected as the only kernel: pipelined attention.** Prefill +3.6% and C8 faster, but C1 4K rounds took 3.8% more
  time. The kernel alone did not show the loss. Adopted for prompts and launches with several tiles only.
* **Unproven: start the dense MLP after the router.** 0.9996 / 0.9998. The router got faster, the experts slower.
  Never using the side stream gave 0.984, always using it 0.999, so it starts at three rows.
* **Rejected: router variants.** Larger row tiles (26.3 against 16.7 us at 16 rows), no local memory (no change),
  radix or rank-based top-k (slower at one to five rows), early weight loads (0.4-0.7 us slower).
* **Rejected: weight reading variants.** Unrolled early loads (19.3 to 21.1-27.2 us), FP4 decode by byte tables (+31%
  time at one row, 3-9% less at many), INT8 on tensor cores (24.9 against 14.5 us, with a larger error).
* **Rejected: attention variants.** Prefetch of the first KV block (up to 4% more time), more unrolling (17-37% more).
* **Rejected: top-k in Triton.** Block sort 182 us, radix 400 us or more, the old path 128 us. A native kernel won.
* **Unproven: three fusions from November.** SiLU: code +1.7 / -0.1%, lists -1.4 / -2.7%. Residual with norm: code
  -1.4%, prose -1.9%. Tighter attention bounds: +0.4 to +0.8%, then +1.3 to -1.4%, with a prefill loss each time.
* **Unproven: do not append the last row to the drafter's cache.** -0.6 to -2.1% in one pair, +2.0 to -4.7% in the
  next.
* **Rejected: a five-row kernel with fewer registers.** 64 registers instead of 118, but slower in every five-row
  case.
* **Blocked: priority for the main stream in a captured graph.** PyTorch's graph class does not offer node priorities.
* **Deferred: ETP8 or copies of busy experts.** Copies cost about 8% of the KV cache for an estimated 2.5%.

### Prefill, quality and memory

* **Rejected: expert groups of 8 or 4 in prompts.** Groups of 8 were faster, but decode NLL rose 0.00446 (0.00006 to
  0.01404). Groups of 4: 0.01225 (0.00128 to 0.02453) in one corpus. Groups of 2: inconclusive. Groups of 16 passed.
* **Rejected: resume a cached prompt at any position.** Decode NLL +0.0043 (-0.0165 to +0.0229), inconclusive. Resume
  points are now only every 1,024 rows, which gives the same bits as a cold prompt.
* **Rejected: Q8 for the sliding-window rings.** Q8 for full attention only was faster in every cell (C1 4K: prefill
  +4.8%, decode +10.1%).
* **Unproven: tensor cores for wide decode rows.** Quality inconclusive; removed.
* **Unproven: bind each process's memory to its GPU's NUMA node.** Three pairs: 16K prompts +2.9 / +5.6 / +4.9%, short
  cases -1.0 to +4.0%. Short cases differed too much between processes. Sampled and BF16 runs are missing.
* **Policy: decode pause during a long prompt.** Prompt passes are split between layers so that a pause stays near 175
  ms (99th percentile at most 184 ms to 64K). A long prompt beside seven decoders waits 10-14% longer for its first
  token.

## Flash Next (SC117) on V100

SC117 is a Flash Next checkpoint in the IQ3_S GGUF format. If an entry says nothing else: eight V100-SXM2-32GB, 150 W,
TP8/ETP4, MTP drafts (at most four, confidence 0.7), INT8 KV, 24 lanes of 262,144 tokens, November 2026. The matrix is
greedy, 4K and 16K prompts at C1, C8, C16 and C24, later also C32. Two values with a slash are two runs, unless the
text says otherwise.

A fast pair test accepts a change only if the mean of the cells without best and worst is at least +1%, the worst cell
is above -3%, and the other metric is at least -0.5%. One cell varies about 2% between equal builds.

### Adopted (Flash Next)

| Change | Main result |
|---|---|
| CPU threads on the GPU's NUMA node, NCCL sums in FP32 | C1 4K prefill 1,777-1,805 to 2,089-2,122 tok/s |
| Staging of the next round during the current one | decode +3.73% |
| Prompt and decode work merged in one pass | decode +4.95%, prefill +0.71% |
| Bulk all-reduce for wide decode passes (from 33-40 rows) | decode +1.96% |
| Prompt pass split between layers at 175 ms | C8 4K pause 373 to 160 ms (median); prefill C8-C24 -12.3% |
| [RotorQuant Q8 and Q4 KV][f-rq] | Q4 holds 32 full windows; decode -4.05% against INT8 |

### Drafting

* **Rejected: chain all MTP drafts on the GPU with one readback.** 33.7 / 28.2 / 33.0 / 28.4 tok/s, against 35.9 /
  30.4 / 35.2 / 31.1. A pipelined version took 47-50 ms a round instead of 45-46. Most chains stop after one or two
  steps, and the host needs longer to prepare a step than the GPU needs to run it. *Again if* that host work becomes
  much shorter.
* **Unproven: pick the draft token on the GPU.** C1 +1.6 / +6.2%, C24 +4.3 / -2.8%, 16K prompt -1.7 / +1.0%. No tested
  rule separates the good cases: [closeout][f-close]. *Again if* such a rule is chosen before the test.
* **Rejected: another MTP depth for each load.** Depth 4 was best or tied from C1 to C24 (one run a depth).
* **Unproven: a smaller Q6_K output head for drafts.** Faster only at C1 (146 against 297 us), estimated +1.3% there,
  for 65 MB a GPU. At eight rows it is slower.

### Decode kernels

* **Rejected: keep dense weights in GGUF during the multiply.** Five rows: output projection 25.5 against 9.7 us, head
  1,047.4 against 206.1 us. [Closeout][f-close].
* **Unproven: split the hyper-connection read-out over the GPUs.** Alone 36.7 to 18.9 us a block. In the server C1
  -0.15 (0.84) tok/s of 51: the saving was not on the critical path.
* **Rejected: fused hyper-connection kernels.** Alone 4.5 us faster, in the graph slower: 34.3 us instead of 32.3. C1
  lost about 3%. Another fusion saved 1.5 us a call, but the round stayed the same (23.45 and 23.47 ms).
* **Unproven: expert decode kernels for up to 128 rows.** At first 35-37% faster alone, but only +0.82% in the matrix
  (+3.4 / +3.5% at C24 4K). After other work the lead alone fell to between 20 and 1.5%, and the matrix gain to
  +0.09%.
* **Unproven: one weight pass for more than 32 dense rows.** +0.63%, and C8 16K lost twice.
* **Rejected: lookup tables in shared memory for 2- and 3-bit experts.** 97.6 to 96.7 us. The lookup is not the limit.
* **Rejected: one shared index scorer for all layers.** 16K positions 29 to 34 us, 128K 188 to 227 us.
* **Ruled out: two groups of requests that take turns.** The best case is about +1%. Each group must read the expert
  weights again, about 18 ms.
* **Ruled out: balance the experts over the GPUs.** At most 0.55% of prefill and 0.7% of C1, even with a perfect
  balance.

### Sums across GPUs

* **Rejected: direct writes to GPUs without NVLink.** 50 KiB took 513 us instead of 16.
* **Rejected: other routes.** A one-dimensional grid 19-21 against 15.6 us; a precomputed transit list was slower too.
* **Not allowed: weaker memory fences.** The fastest version (14.7 us) has no guaranteed order of data and flag
  between GPUs.
* **Rejected: the project's own bulk sum for prompt rows.** NCCL needs 173 us for 512 rows, the own sum 303 us.

### Prefill and scheduling

* **Rejected: larger prompt passes.** 2,048 rows: prefill +10.4%, decode -4.8% (worst cell -11.7%). 4,096 rows: +10.1%
  and -7.1% (worst -15.2%). 1,024 is the default.
* **No change: other mixes of prompt passes and decode rounds** (one run each). Four rounds a pass: prefill -10 to
  -43% and fewer total tokens in six of seven cells. No rounds while a prompt fills: prefill +4 to +37%, decode median
  down to -48%. Shortest prompt first: first token 10-56% sooner, decode -3 to -30%. This moves cost between users; it
  removes none.
* **Ruled out: decode beside prefill on a stream with priority.** On V100 only about 11% of the work overlapped. It
  needs at least 70%. A limit on the processors that the prompt may use had no effect.
* **Rejected: smaller prompt passes for shorter pauses.** 512 rows cost 20% of prefill, 256 rows 38%. The split
  between layers replaced them.
* **Rejected: capture the prompt pass.** 1,024 rows: 334.0 / 333.3 ms captured, 332.4 / 333.1 ms not. The GPU is the
  limit, not the host. A second upload ring gave +0.34% for the same reason.
* **Rejected: run the last prompt token alone for exact repeats.** 4K first token 18% later. The state at the prompt's
  end is kept instead.
* **Rejected: wider spans or prefetch in the prompt expert kernels.** 573 to 640 us, 584 to 616 us.
* **Unproven: Python's JIT** (one run). C1 -3.2% at 4K and -9.3% at 16K, C8 16K +9.0%, the rest mixed. Free-threaded
  Python is ruled out by the present dependencies.

### Memory and KV cache

* **Rejected: 32 full INT8 windows.** Only 822 MiB stay for captures, so rounds run without them. C8 / C16 / C24 fell
  from 23.6 / 13.8 / 9.9 to 19.2 / 11.3 / 7.1 tok/s a request. A mix of 20 full and 12 short windows worked. Q4 later
  made 32 full windows possible.
* **Rejected: five other Q4 formats.** Distance to INT8 as mean KL, prompt / decode: 0.063 / 0.033 for the worst,
  0.029 / 0.011 for the best of them. The chosen format has 0.0279 / 0.0096 at the same size.
* **A trap: a new KV format needs its own prompt kernel.** The first port lost 30% of prefill, because prompts fell
  back to the decode kernel.

## GB10

Little was tested here, and mostly as single kernels. The details are public already.

| Idea | Status | Result |
|---|---|---|
| Gemma 4: four-warp expert kernel, all decode rows | [rejected][gb-n128] | cached decode -0.05 to -0.58%, six cells |
| Gemma 4: eight warps, only for two rows | [unproven][gb-w8] | -0.33 to +0.39%; long prefill up to 0.37% slower |
| Gemma 4: expert sum fused into the layer end | [rejected][gb-tail] | 33-85% more time, kernels alone in a graph |
| Gemma 4: eight warps in global attention | [rejected][gb-attn] | 11-33% more time at one to five rows |
| Gemma 4: eight query rows a block | [deferred][gb-qt8] | built, never run on a GPU |
| Gemma 4: RotorQuant Q8 KV | [adopted][gb-rq] | one run each: slower to 5K tokens, faster from 42K |
| Gemma 4: RotorQuant Q4 KV | [unproven][gb-rq] | not measured on a GPU |
| Flash Next: shared GDN, history read-ahead | [unproven][gb-gdn] | kernel checks pass; quality and speed not tested |
| Flash Next: 2,048 prompt rows instead of 512 | [adopted][gb-sel] | 1,886 tokens in 0.24 s, before 0.98 s |
| Flash Next: six drafts, or copy mode off | [unproven][gb-sel] | no repeatable gain |

* **Do not copy the V100 layout for RotorQuant.** Stored rotated keys and values would need 1,056 bytes a position on
  GB10, and BF16 needs 1,028. The GB10 layout stores one shared form (660 bytes for Q8, 340 for Q4).
* **Deferred: a layout without the rotated key columns.** 528 bytes for Q8 and 272 for Q4. Not built.
* Q8 quality against BF16 on GB10 was not yet measured when this page was written.

## Method lessons

1. **A kernel that is faster alone can be slower in the server.** The one-warp expert pick was equal alone and 1.6
   times slower in the server. The fused hyper-connection kernel won 4.5 us alone and lost in the graph. Decide in the
   server.
2. **A faster kernel off the critical path gives nothing.** The split hyper-connection read-out halved its kernel
   time. C1 did not move. Check in a profile what the round waits for.
3. **Compute the best case first.** Expert balancing, two request groups and mixed passes were closed by a bound or a
   small test, before anybody built them.
4. **Kernel tracing adds gaps that do not exist.** A trace showed 96 us of idle time after a memset. Without the
   trace, the fix changed a round from 19.62 to 19.61 ms. Confirm a gap without tracing, on the same tokens.
5. **One changed token changes a whole C1 cell.** A prefill change seemed to cut C1 decode to 0.896. With 96 greedy
   and 96 sampled prompts in pairs, tokens per round changed by -0.21% and -0.14% (about 1.3% either way).
6. **Use a decode number without prefill in it.** At C4 and more, 51-73% of the aggregate decode window was prompt
   work. Compare time per round, or decode after the last prompt, as well.
7. **Requests that start together hide problems.** The matrix passed a rule that slowed staggered agent sessions from
   72.1 to 61.6 tok/s. Run the [agent-session replay][bench-replay] for each scheduling change.
8. **Measure GPU work with CUDA events, not with the host clock.** Host time included the prompt group before the
   round. The server then made prompt groups too small, and C4 prefill fell by 20%. The same error broke a draft
   chooser on Gemma.
9. **One run is a screen, not a result.** Depth 4 at three requests looked 3% faster. Three runs a side gave -2.7%.
10. **The quality text must reach the changed code.** A corpus whose longest document had 688 tokens could not test a
    path that starts at 1,024 rows. Check that the path ran.
11. **Set limits before the test, and keep them.** Strict memory accounting gave 2.9% more KV pages, but broke the 512
    MiB limit. It stayed out. Groups of 8 experts were faster, but the text scores were worse. They stayed out too.
12. **Test again when costs change, in both directions.** Drafting at C6-C8 was rejected on 2026-12-04 and adopted a
    day later. The 128-row expert kernels lost most of their lead after other work.
13. **A freed tensor does not always free memory.** Removing 400 MiB of live tensors did not change the lowest free
    memory. Look at the allocator's largest extent.
14. **Keep the machine quiet and the arms fixed.** With image builds on the host, one test pair said -5.5 / -7.3%
    (prefill / decode) and the next said +3.7 / +1.3%. A test that mounts a source tree which somebody edits proves
    nothing either.
15. **Limits belong to a region, and tools can lie.** 16 rows are right for LL sums at ETP4 and cost up to 9.6% at
    ETP1. The first explanation was wrong, because the trace tool gave every process the same device number.

[onecat-rejected]: ../records/trials/onecat-friend-v100-optimizations.md#6-rejected--failed-paths-do-not-repeat-without-new-evidence
[ds-w4]: ../records/deepseek-v41-v100-diary.md#measured-w4-threshold
[ds-w6]: ../records/deepseek-v41-v100-diary.md#faster-drafted-rounds-and-w6-drafting-2026-12-03
[ds-agent]: ../records/deepseek-v41-v100-diary.md#agent-session-regression-and-fix-2026-12-04
[ds-pool]: ../records/deepseek-v41-v100-diary.md#shared-verify-capture-pool-2026-12-04
[ds-gate]: ../records/deepseek-v41-v100-diary.md#router-gate-dense-rows-and-mhc-kernels-from-9-rows-2026-12-04
[ds-c8]: ../records/deepseek-v41-v100-diary.md#drafting-through-c8-and-decode-overlap-2026-12-05
[ds-topk]: ../records/deepseek-v41-v100-diary.md#rank-local-index-top-k-2026-12-05
[ds-direct]: ../records/deepseek-v41-v100-diary.md#prefill-experts-without-a-per-call-transcode-2026-12-05
[ds-fp16]: ../records/deepseek-v41-v100-diary.md#dspark-attention-banks-kept-fp16-2026-12-05
[ds-tc]: ../records/deepseek-v41-v100-diary.md#prefill-router-gate-and-compressor-on-tensor-cores-2026-12-06
[ds-pre2]: ../records/deepseek-v41-v100-diary.md#serving-results-prefill2-native-prompt-rope-and-growable-allocator-segments-2026-12-06
[ds-seg]: ../records/deepseek-v41-v100-diary.md#serving-results-prefill2-native-prompt-rope-and-growable-allocator-segments-2026-12-06
[ds-res]: ../records/deepseek-v41-v100-diary.md#prompt-reserve-fp32-wo_b-partials-fewer-fp16fp32-round-trips-and-an-iq1_m-tiling-2026-12-07
[ds-res2]: ../records/deepseek-v41-v100-diary.md#prompt-reserve-per-etp-degree-after-a-chunked-score-2026-12-08
[ds-c12]: ../records/deepseek-v41-v100-diary.md#drafting-through-c12-2026-12-08
[ds-rua]: ../records/deepseek-v41-v100-diary.md#fastrua-drafter-on-this-stack-2026-12-03
[ds-rua-d]: ../records/deepseek-v41-v100-diary.md#fastrua-fixed-depth-screening
[ds-rms]: ../records/deepseek-v41-v100-diary.md#fixed-order-prefill-rms
[pp2-banks]: ../records/optimization-validation.md#deepseek-v41-pp2-etp2-shared-expert-banks
[g-nov]: ../records/gemma4-sm70-throughput-20261115.md#results-and-limits-at-ef97c31d
[g-five]: ../records/gemma4-sm70-throughput-20261115.md#five-row-decode-follow-up
[g-recipe]: ../recipes/gemma-4.md#eight-v100s-tp8etp4
[g-conc]: ../records/gemma4-sm70-concurrency.md#memory
[f-rq]: ../records/v100-flashnext-validation.md#rotorquant-q4-on-v100
[f-close]: ../records/verification-sc117-optimization-closeout-20261115.md#decisions
[gb-n128]: ../records/gemma4-cuda-validation.md#fused-expert-up-n128-candidate
[gb-w8]: ../records/gemma4-cuda-validation.md#eight-warp-and-row-two-nt2-candidates
[gb-tail]: ../records/gemma4-cuda-validation.md#ordered-combine-to-moe-tail-prototype
[gb-attn]: ../records/gemma4-cuda-validation.md#raw-global-four-versus-eight-warps
[gb-qt8]: ../records/gemma4-cuda-validation.md#deferred-query-width8-prototype
[gb-rq]: ../recipes/gemma-4.md#original-aeon-nvfp4-on-cuda
[gb-gdn]: ../records/optimization-validation.md#isolated-gdn-candidates-on-gb10
[gb-sel]: ../records/optimization-validation.md#gb10-deployment-selection-2026-10-10
[bench-replay]: ../benchmarking.md#agent-session-replay
