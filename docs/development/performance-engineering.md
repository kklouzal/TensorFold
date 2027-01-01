# Performance engineering

How to make this engine faster, and how not to fool yourself on the way. The numbers come from work on DeepSeek-V4.1
on eight Tesla V100 SXM2 32 GB between 2026-12-20 and 2026-12-24.

* Each idea and its result: [what has been tried](experiments.md).
* The parts of the engine: [architecture guide](architecture.md).
* The rules a change must pass: [testing methodology](../testing-methodology.md).

If nothing else is said: 200 W a GPU, TP8/ETP4 (all weights over eight GPUs, each expert over four), RotorQuant Q4 KV,
a 1,048,576-token context, 8K prompts, drafting on. The words (stream, round, row, launch, SM, block, transition) are
explained in [how to read the experiments](experiments.md#how-to-read-this-page). "Alone" means: one kernel timed by
itself, not in the server.

## Part 1: Facts from measurement

### Where a round's time goes

Mean time of a round on 2026-12-24 (prompts of 8K tokens; `eef2e297`, two servers):

| Streams | 1 | 2 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|
| Milliseconds a round | 11.6 | 12.48 | 16.54 | 21.25 | 23.17 | 31.00 |

Logs of variants inside one server give a lower number for one stream, 10.96 ms: that is the *median* of the verify rounds alone.
Compare only numbers of the same method.

GPU time by kernel type, one GPU, microseconds a round. This is an older node trace (2026-12-23, source of
`00ddb46b`), so use it for shares, not for today's totals. Since then the experts, the indexer and the L2 work got
faster, and `ds41_attend_rows` is gone.

| Kernels | 1 stream | 4 streams | 8 streams |
|---|---|---|---|
| routed experts (`ds41_experts`) | 2,867 | 5,387 | 9,499 |
| transitions with the cross-GPU sums (`ds41_hc`) | 2,797 | 4,079 | 6,097 |
| dense projections (`dense_rows`) | 2,298 | 3,073 | 2,808 |
| merged attention (`ds41_attend_rows`, from 24 rows, now deleted) | - | - | 4,171 |
| query stage (`ds41_query`) | 1,595 | 2,069 | 2,913 |
| router (`ds41_route`) | 856 | 975 | 1,144 |
| attention scores and values (`ds41_sparse_attention`) | 864 | 1,264 | 51 |
| index selection: rank and scores; all small gathers | 603 | 734 | 951 |
| compressor (`ds41_compress`) | 227 | 244 | 280 |
| drafter: experts' first products, token steps | 209 | 342 | 523 |

* **In time order.** In a trace of `dd20ebbe` (2026-12-24) a round at one stream took 11.41 ms: 10.55 ms with a kernel
  on the main stream and 0.58 ms with no kernel at all. At 8 streams: 26.03, 24.68 and 0.49 ms. Between two graph
  replays there are only 13 to 16 us.
* **Outside the 40 layers.** About 10% of a round at one stream (1.23 of 12.04 ms): three drafter stages of 230 to 250
  us each, the target's output head 97, the drafter's head 97, the token steps 74, and small parts.
* **One layer's experts at one stream**, in us from the router's start: router 0 to 17.6, routed experts 18.6 to 87.3,
  shared expert on the second stream 10.6 to 87.4, next transition from 92.6.
* **100% utilization means nothing here.** Kernels that wait for other GPUs spin. In traces of 2026-12-21 a round was
  82% work, 7% transfer, 4% waiting for the slowest GPU and 7% idle at one stream. `nvidia-smi` showed 100%. Low power
  beside 100% utilization is a sign of waiting.

### The price of a launch

| What | Cost |
|---|---|
| gap between two launches in a captured graph | 0.85 to 1.0 us, whatever the kernel's size |
| start and end of a launch, when blocks fill and leave the GPU | 2 to 3 us |
| cold machine code | 1 to 4 us while it is still in L2; 5 to 11 us when it is not |
| fork to a second stream and join again | 6.6 us a layer at one stream: +2.4 at the fork, +4.2 at the join |
| all 80 blocks of a launch meet inside the kernel | full fences 1.21 to 1.29 us, acquire loads 1.04 to 1.12 |
| the same with 160 blocks | 1.44 and 1.27 to 1.28 us |

* `__threadfence()` is expensive on V100: a sequentially consistent barrier and an invalidation of the L1 cache.
  Release and acquire operations are cheaper (`ds41_meeting.cuh`).
* One launch that replaces several can save these costs. It paid off for steps that follow each other and are short:
  the query stage, the router, the experts, the indexer, the work between rounds. It did not pay off for work that
  already overlapped with something else, or where the merged kernel needed too many registers. See the [merging
  attempts](experiments.md#merged-launches-five-attempts-none-in-the-product).
* **Second streams.** Launch the side branch first. In a bench it cost 5.4 to 5.6 us a layer that way at one stream's
  sizes, and 16.9 us with the main line first. A stream that has uncaptured work cannot be waited for in a capture
  (`CUDA_ERROR_STREAM_CAPTURE_ISOLATION`): fork before you join. A side branch needs free SMs, too. Kernels that fill
  every SM make it wait until their blocks leave.

### L2 cache (6 MB)

Machine code and data compete for L2. A layer runs about 400 to 500 KB of machine code, and an SM's instruction cache
holds 128 KB. So the code of each kernel comes from L2 in every layer. Everything else that passes through L2 can push
it out.

* Code survives about 3 to 3.5 MB of ordinary reads and writes between two uses. From 4 MB it is gone.
* Data read with `ld.global.cs` (evict-first) or written with `st.global.cs` never pushes code out.
* An ordinary read of a line makes it a normal line again. An evict-first read of a normal line makes it evict-first.
  **So the last reader of a large buffer must read it evict-first.**
* A kernel's code cannot be read as data, so it cannot be fetched that way in advance.
* These operators are hints. They change no result and no memory ordering, and are not allowed with `.volatile`,
  `.relaxed` or `.acquire`.
* The compiler deletes a load whose value nobody uses, also inside `asm volatile`. A "release this line" helper did
  nothing for this reason. Use the value.

What it was worth:

| Change | Result |
|---|---|
| all once-read weights evict-first (traces, one visit each) | 1 stream 15.6 to 13.7 ms, 4 streams 21.7 to 20.0 |
| the index query matrix, which had been missed: 10.5 MB a round | 1 stream -2.55% (0.06) |
| selected key rows kept in L2 for the next layer | 1 stream **+2.69%** (0.11): other kernels got slower |

In the last case, the trace showed the cost in the query stage (+86 us a round), the transitions (+71), the experts
(+61) and the router (+40). A change in one kernel can make another one slower. **When you add a buffer, ask who reads
it last.**

Prefetching into L2 (`prefetch.global.L2`) compiles but did not help in any of our tests.

### Code placement

The address of a kernel's code changes the time of a round, probably because hot kernels conflict in the caches.

* The same router, byte for byte, loaded as a second module: -0.25% (0.09) and -0.35% (0.11) of a round at one stream
  in two runs. The same attention as a second module: +0.41% (0.11).
* All modules loaded at startup (`CUDA_MODULE_LOADING=EAGER`): +2.16% at one stream.
* So a changed kernel can look up to about 0.5% faster or slower only because it moved. Compare it with an unchanged
  copy that is loaded the same way, or switch the change on and off inside one kernel.

### Inside an SM

* **Registers.** 65,536 an SM, in four banks of 16,384. A warp lives in one bank. The experts use 384 threads with 168
  registers: 64,512. Check `ptxas` output after every change: one more parameter raised a dense kernel from 128 to 154
  registers and made it 3 to 11% slower. Spills of 48 to 128 bytes a thread ended the 448-thread variant.
* **Reads ahead.** A source that asks for the next weights before it multiplies does not show that the kernel does so. ptxas waits for a read at once when its
  register also gets a value on another path: a read inside an `if`, a placeholder such as `{}`, two register sets that take turns. Read a group as a whole, without
  a condition, into names of its own, and look in the machine code (`cuobjdump -sass`, the wait masks of the control words) at how many products stand between each
  read and the wait for it.
* **Pipes.** Cycles for one warp instruction, sustained:

  | Instructions | Cycles |
  |---|---|
  | `dp4a`, `imad`, `ffma`, `fadd`, `fmul` together | 0.50 |
  | `lop3`, `prmt`, shifts together | 0.51 |
  | one of each group | 0.32 to 0.43 a pair member (not 0.25) |
  | shared memory, 8-byte load without conflicts | 2.03 |
  | the same from one 4,096-entry table (random conflicts) | 6.16 |
  | 16-byte load that hits L1 | 4.1 |

  Shared memory, L1 and loads share one pipe of 128 bytes a clock. Integer to float conversion has a unit of its own.
* **Shared memory keeps old values.** A kernel that forgets to fill a table can still work, because an earlier launch
  left the table there ([case](#tests-that-could-not-fail)).
* **Tensor cores** take FP16 operands and add in FP32 with their own rounding. Results are exact when the operands
  have few bits: the index scores are bit-equal for this reason, in 0.16 of the time. For sharp softmax scores, a
  merged tensor-core kernel gave more FP16 results that differ from FP64 than the launches it was to replace (1.09
  against 0.46%).
* **The experts' launch** in us, fitted to exact counts (before the planes): a fixed part, plus a part for each
  distinct expert, plus a part for each route. For the most common type pair (IQ1_M): 15.5 + 1.45 x experts + 1.74 x
  routes. Why a route costs so much more than its instructions is not explained.

### Rows and steps

Cost does not grow evenly with the number of rows. Know the steps before you choose a row count.

* Dense passes work on tiles of 8 rows. With passes of 1, 2 or 4 tiles there were steps from 16 to 17 and from 32 to
  33 rows (28.6 ms at 16 rows, 32.5 at 18; 44.3 at 32, about 50 at 34; builds of 2026-12-22). Passes of three tiles
  made them smaller.
* One more verified row costs about 0.43 to 0.62 ms on today's kernels (1 stream: 11.27 ms at 6 rows, 15.95 at 16).
* A price measured across a step is wrong for all other places. The first row menus used 1.1 to 1.2 ms a row, measured
  across a step, and lost at 4 streams (tokens/s x0.977). A fit with separate terms (13.8 + 0.57 x rows + 1.2 x
  streams + 1.6 x (tiles - 1) ms) explained all measurements.
* The mailboxes have row limits, too, for example 34 rows for the hierarchical sum. Past a limit the engine takes
  NCCL.

### Between GPUs

* The eight GPUs are two fully connected groups of four, with one link from GPU *i* to *i* + 4.
* A sum of one row (5,120 values), inside a graph: 6.8 us with the three-hop sum, 9.5 to 11.3 with the older paths,
  26.2 with NCCL. NCCL changes its protocol between 40 and 48 rows.
* In the server a large part of a sum is waiting. At one stream the GPUs reach a transition 8.3 us apart on average,
  12.1 at 4 streams and 19.3 at 8. The average GPU waits for the last one for about 3% of a round. What is left comes
  from expert load and from differences between the cards.
* A card that reaches its power limit runs slower on every kernel (one card: +4 to 5% at 8 streams). Pair your
  comparisons by GPU.

### Graphs, streams and startup

* Conditional graph nodes work on V100. 1,500 kernels took 2.352 ms plainly and 2.633 ms inside a branch; a branch
  that is not taken costs 0.037 ms. A body cannot contain event waits, so it cannot contain NCCL calls. That is why
  menus end at 32 rows.
* 60 captured verify forwards take 456 MiB, because they share buffers.
* A pageable copy of more than 64 KB waits for the work already on the stream. Use pinned memory between rounds.
* On rank 0, count every copy to the host. Three copies and an upload delayed its first sum by 22 to 25 us a round.
* First start after a new image: loading took 83 s, because the page cache is cold. Later starts: 52 to 57 s.

## Part 2: Method lessons

The rules are in the [testing methodology](../testing-methodology.md). Here are the cases that taught them.

### Benches that pointed the wrong way

A bench starts one kernel again and again. Its code and its weights are then in the caches, and nothing runs beside
it. The server is different in both points.

| Idea | Alone | In whole rounds |
|---|---|---|
| merged attention from 24 rows (`ds41_attend_rows`) | 32 rows 130 to 108 us | 1.1 to 1.9% slower at 8 and 6 streams |
| `dense_spread` | faster from 17 or 21 rows | no better; -0.30% (0.13) without it |
| the attention sends the sum's first hop | 5 to 7 us faster at 16 to 32 rows | +0.4 to +1.0% |
| shared expert in the router's launch | 8 to 21 us faster at 6 to 16 rows | +0.48% (0.32) |
| drafter's attention and experts merged | 3 to 5 us faster, one request | the whole draft pass took 6 to 31% longer |
| query stage with products by token | equal up to 8 rows | +0.33% at one stream |

* A bench that reads other weights before each call is better, but it still put `ds41_attend_rows` ahead.
* A bench can also be right. The merged attention was slower at 6 rows in its bench (38.4 against 36.5 us), was tested
  in whole rounds anyway, and lost there, too. If a kernel loses alone, have a reason before you spend server time on
  it.
* Kernels that were equal alone lost 5 to 12 us a layer in the server. The reason is only partly known (L2,
  addresses).
* So: a bench picks what to try. [Variants that take turns in one server][turns] decide.

### Shortening what nobody waits for

A second stream or another GPU can hide work. Shortening hidden work gives nothing.

* The shared expert ran beside the experts. Three designs made it shorter or merged it; none made a round shorter.
* NCCL sums of the drafter looked expensive in a trace. A faster path changed nothing, because nobody waited for them.
* Before you write code, find in a trace what the next kernel on the main stream waits for.

### Differences between server processes

* Two processes with the same code can differ in expert placement, in memory addresses and in the replies they
  produce. In one day's runs the time of a round at one stream was 11.166, 11.161 and 11.151 ms in three servers. On
  another day, two sessions of one build differed by 0.15 and 0.3% at 12 streams. So differences below about 0.3% need
  variants inside one server.
* With variants in turns, the uncertainty is 0.04% (all widths pooled, many rounds) to 0.4% (one width). An earlier
  design with one server for each combination could not show an effect of -0.17% (it gave 0.9983 with an uncertainty
  of 0.0022). The turns showed it.
* Include a control: a variant with the same code. It must read zero. In our runs it was within 0.1 to 0.2%.
* Capture the variants in the same order on every rank. One experiment sorted a Python set. The ranks warmed up
  different graphs and waited for each other for ever.

### Tokens a second depend on the text

* A greedy reply that repeats itself drafts very well. One cell showed 11.8 tokens a round against 5.7 in the other
  arm. The build with shorter rounds looked slower in tokens a second.
* A change of the last bits changes the text, and with it the accepted drafts (0.86 to 1.29 times in four cells of one
  run).
* So judge a kernel by milliseconds a round. Judge a drafting change by tokens a second over many texts, in pairs.
* A test with a steady load does not see everything. Drafting at 13 to 16 streams gained 11 to 22% there and nothing
  in sessions with prompts between the rounds.

### Wrong comparisons

* **Different cards.** A kernel seemed 1.4% faster. The script had taken each arm's best time over its GPUs while half
  of the runs were missing, so it compared different cards. In pairs by GPU the kernel was 0.2% slower. The script for
  the next run refused to judge before all results were there.
* **Two changes at once.** Prompts were split at other places *and* rows were left out. The loss was +0.0002 with a
  wide interval [-0.0022, +0.0027]. With the same splits in both arms: +0.0002 [-0.0000, +0.0004]. The other chunk
  borders alone had moved the scores more than the change under test.
* **Another expert placement.** Prompt scores of a new build differed from older ones at 98% of the positions, by 0.27
  nats (root mean square). The build looked guilty. Under one placement, old and new gave the same bits at 4,497 of
  4,522 positions. Another placement adds up the experts in another order. Copy the same saved placement to every arm.
* **Not the code you think.** One test ran the old image in both arms. The new source was mounted but served only the
  tools. Compare the installed package with the source.
* **Order.** On one GPU, the variant measured second was 0.7 to 3% slower with identical code. Alternate the variants.
* **Unfinished state.** An arm that should move experts live did not, because its saved state had already passed that
  point.

### Tests that could not fail

* **The path was not used.** Prompt rows were checked without drafting. The bug was in the positions of the drafter.
* **An earlier launch had filled the memory.** A kernel left 256 of 4,096 table entries unset. The bench hid it,
  because a variant with more threads had left the full table in shared memory. A test with one variant a process
  found it.
* **The emulation accepted what the compiler refused.** Kernels passed in the interpreter and did not compile for the
  GPU.
* **A skipped test is not a pass.** A run with 214 passed tests had skipped all tests of the routed experts, because
  no model file was there. That kernel had changed since its last tested version. Read the list of skipped tests.
* **The checksums could not agree.** The inputs came from a generator without a seed, so each process had others.
* **The test was wrong, not the kernel.** The indexer's test reported 1 wrong result in 6,000. The rule was written
  first: with the missing wait between streams added, no result may differ. The result: 10 of 1,200 without it, 0 of
  487,200 with it.
* **The experiment tree is not the release.** The release branch missed half of a change and would not have started.
  Start a server from the exact commit that you release.

### Traces and wrong explanations

* Node tracing adds time to each launch. It overstates what a merge saves, and shows gaps that do not exist: about 917
  us at the start of each conditional graph body, and the gap after a memset. Confirm without tracing.
* The table of a profile once said "experts: bound by memory bandwidth, no waste". Nobody had measured it. In fact the
  kernel took about three times the time that its weights need (96 against 28 us a layer at 6 rows). The new kernel is
  one of the largest gains.
* A small loss at one stream was blamed on a new schedule table. The table was reverted, and the loss stayed. Test an
  explanation before you act on it, and call it a hypothesis until then.

### Noise that looked like a gain

* A menu of row counts at 4 streams gave +1.1% with 2.2 standard errors. A further run with two similar menus did not
  confirm it.
* A new router gave -0.57% in one run and +0.15% in the next, from the same source.
* With several variants and several stream counts, some cell will pass two standard errors by chance. Write the rule
  first, pool over the stream counts, and ask for three standard errors.
* Other work on the host's CPU overlapped a speed run. Repeat such a run; do not explain it away.

### Output quality

* This model's scores are very sensitive. Changing the lowest bit of *one* embedding value per token gives a KL
  divergence of 0.030 and changes 10% of the most likely tokens. A complete set of new kernels gave 0.021. So a
  comparison of scores cannot tell a slightly worse kernel from a slightly different one.
* Use two checks: the loss over much text with its interval, and each kernel's error against exact (FP64) products.
* 150,831 tokens of short prompts gave +0.0027 [-0.0026, +0.0081]: no answer. The error against exact products was the
  same to four digits. That settled it.
* The `score` tool runs prompt rows and rounds of one row. Drafted rounds have 6 to 40 rows and other kernels. Force
  known replies through such rounds ([quality gate](../recipes/deepseek-v41-v100.md#quality-gate)).
* For a change that must keep every bit: send the same requests in the same order to two fresh servers and compare. A
  server that has run for a while can give other bits. Its cache and state differ; the exact cause was not isolated.
* Run the gate on every release, and compare with an old release from time to time, so that small losses cannot add up
  unseen.

## Checklist for a new speed idea

1. **Look it up.** Read the entry in [what has been tried](experiments.md) and in [what was tried
   before](experiments-before-1214.md). If it failed, say what is different now.
2. **Find what waits.** Take a trace at 1, 4 and 8 streams. Is the work on the path that the round waits for?
3. **Compute the best case.** How many microseconds, times how many layers, in percent of a round? Below 0.3%, only
   simple changes are worth it. Label the number as an estimate.
4. **Check the limits.** Registers and spills (`ptxas`), shared memory, blocks an SM, row limits, a second stream's
   SMs, L2.
5. **Write the pass rule** with the stream counts, the control and the limit, before the first run.
6. **Write the kernel and its test.** Compare with the old kernel's bits, or with FP64 if the rounding changes. Ask
   how the test would fail. Test 1, 6, 8, 16, 24, 32 and 64 rows, and the sizes around each limit.
7. **Bench it alone**, in captured graphs, after reads of other weights, with alternating variants. Drop it if it
   loses.
8. **Decide in the server.** Let the variants take turns at 1, 2, 4 and 8 streams, and at every size where a limit
   changes. Include the control. Test a long chat (about 100K tokens) if the index or the L2 use changes.
9. **Read every stream count.** A mean must not hide a loss at one of them. Give a limit to a change that wins only in
   a region.
10. **Check the rest**: prompts alone and beside replies, the largest gaps between tokens, KV pages, free memory,
    startup.
11. **Check quality** if any bit changes.
12. **Clean up.** Delete the loser, also when it is the old kernel. No switches stay in the product.
13. **Have it reviewed**, then start a server from the exact release commit and repeat the short checks
    ([releasing](releasing.md)).
14. **Write it down.** Add the result to [what has been tried](experiments.md), above all if it failed: the number,
    its uncertainty, the conditions, and what would have to change.

[turns]: ../testing-methodology.md#best-method-variants-that-take-turns-in-one-server
