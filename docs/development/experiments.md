# What has been tried (DeepSeek-V4.1 on V100, since 2026-12-20)

Read this before you start on a speed idea. It lists what was tried, what came out, and why. It has two purposes:
nobody repeats an experiment that failed, and nobody removes a gain without knowing it.

* Work before 2026-12-20, and other models: [what was tried before](experiments-before-1214.md).
* The parts of the engine, with a glossary: [architecture guide](architecture.md).
* How to measure, and what the hardware does: [performance engineering](performance-engineering.md).
* What a change must pass: [testing methodology](../testing-methodology.md).

## How to read this page

**Conditions.** If an entry says nothing else, the numbers are from eight Tesla V100 SXM2 32 GB at a 200 W power
limit, eight tensor-parallel ranks with four ranks an expert group (TP8/ETP4), RotorQuant Q4 KV pages, a
1,048,576-token context, the 1214 checkpoint with its DSpark drafter, 8K-token prompts, and drafting on.

**Words.**

| Word | Meaning |
|---|---|
| stream | one request that is decoding |
| round | one decode step of all streams: draft, verify, accept |
| row | one token position in a round; a round *verifies* the last token of each stream and its drafts |
| rank | one GPU's process |
| launch | one kernel start on a GPU |
| SM, block | one of a V100's 80 processors; a group of threads that runs on one SM (a CUDA CTA) |
| alone | the kernel was timed by itself on one GPU (or on eight for a collective), not in the server |
| expert group | the four ranks that share one half of a layer's 384 experts at ETP4 (an EP group) |
| transition | the kernel between two layer halves (`ds41_hc`, hyper-connections); it also adds the GPUs' sums |
| shared expert | the dense part of a mixture-of-experts layer that every token uses |

**Results.** A percentage is the change of a round's time. Negative is faster. "(0.1)" after it is two standard
errors. Kernel times are microseconds (us). One kernel's time alone does not decide anything: see [method
lessons](performance-engineering.md#part-2-method-lessons).

**Status.**

* **Adopted**: in the product. The link shows the measurements.
* **Rejected**: measured, and worse, or no better at a higher cost.
* **Unproven**: measured or modeled, but no gain was shown. Not in the product. This does not mean that it is worse.
* **Ruled out**: a calculation or a small test showed that it cannot help enough.
* **Open**: worth a look. Not done.

**Commits.** A plain id is in the history of `python-0.6`, even when the code was removed later. An id with `(a)` is
only on the branch `archive/deepseek-experiments`; `docs/experiment-archive-manifest.tsv` on that branch lists the old
branch names.

## Quick index: ideas that did not work

| If you want to ... | Status | Section |
|---|---|---|
| merge the attention's launches | tried five times, none kept | [Attention](#attention) |
| hold or reorder weights to start loads earlier | mostly rejected | [Attention](#attention), [Experts](#experts) |
| merge the shared expert or the router into a neighbor launch | rejected each time | [Experts](#experts) |
| prefetch the next kernel's weights into L2 | rejected twice | [Cache](#l2-cache-and-code-placement) |
| keep data in L2 for the next layer | rejected | [Cache](#l2-cache-and-code-placement) |
| send a cross-GPU sum earlier, from the kernel before | rejected | [Sums](#cross-gpu-sums-and-transitions) |
| run a transition's mixes on another stream | rejected | [Sums](#cross-gpu-sums-and-transitions) |
| draft more than five tokens | rejected | [Drafter](#drafter-and-draft-depth) |
| verify the drafter's second choices too | ruled out | [Drafter](#drafter-and-draft-depth) |
| copy from the longest earlier match, or behind shorter ones | rejected | [Drafter](#drafter-and-draft-depth) |
| draft at 13 to 16 streams | not adopted | [Drafter](#drafter-and-draft-depth) |
| gather a prompt's rows beside the router or a product | rejected twice | [Prompts](#scheduling-and-prompts) |
| run fewer prompt rows through layers 20 to 39 | 128 to 512 rows rejected (quality); at most 640 rows adopted | [Prompts](#scheduling-and-prompts) |
| launch the next prompt group before the verify is collected | rejected | [Prompts](#scheduling-and-prompts) |
| load all kernel modules at startup | rejected | [Cache](#l2-cache-and-code-placement) |

## What each release brought

Each row compares with the release before it, in its own test. Do not multiply the rows.

| Merge | PR | Change | Main result |
|---|---|---|---|
| `0b4466a4` | #113 | [hierarchical sums][r-hier] | 1 stream -3.1 / -3.5% (greedy / sampled) |
| `b652c57a` | #115 | [64-row transition, fewer launches][r-dec21] | 1 stream -1.9 / -2.0% in the largest step |
| `8e26b279` | #116 | [index scores][r-scores], [prompt scans][r-scan] | 256K, 1 stream: -7.2%; 704K: -16.6% |
| `bd0bff7f` | #117 | bounded strings counted beside the grammar | [host side](#host-side) |
| `471e06a8` | #118 | [rows by confidence][r-rows], copied drafts | tokens/s, 6 streams: x1.121 / 1.065 |
| `99cdbc82` | #119 | [one launch a stage][r-one] | 1 stream 18.5 to 13.3 ms, 8 streams 44.3 to 30.2 ms |
| `00ddb46b` | #120 | [fuller launches, masks beside][r-full] | 1 stream 13.2 to 12.2 ms, 8 streams 30.1 to 29.0 ms |
| `44b8aeb7` | #121 | [lighter ordering, wider gathers][r-light] | -0.8 to -1.5% |
| `f4f7e425` | #122 | [planes][r-planes], [copies][r-copies], [indexer][r-indexer] | -5.6 to -8.9% |
| `46854163` | #126-#129 | image cache, prompt tail, [order of prompts][r-runs] | first tokens beside prompts |
| `9bb3850f` | #130 | [less left in L2][r-l2] | index projection alone: 1 stream -2.55% |
| `a62483a0` | #131 | [separate attention launches][r-apart], [index classes][r-class] | 6 streams -1.90%, 8: -1.09% |
| `9fcee292` | #132 | [prompt rows][r-prompt], [8-bit window][r-window] | 30K prompt 5,327 to 9,905 tokens/s |
| - | #150 | [prompt experts](#the-prompts-grouped-experts), shared Engram rows, [index rows](#index-selection-and-the-compressor) in one launch | prompts +11 to +16%; 300K, 1 stream: -1.4%; 65K: +0.7% |

## Cross-GPU sums and transitions

Every layer ends its attention and its experts with a sum over the eight GPUs. The next transition kernel adds the
parts.

### Adopted

| Idea | Result | More |
|---|---|---|
| sum in three hops over NVLink (`535a8114`) | 1 stream -3.1 / -3.5%, 4 streams -4.3 / -5.5% | [recipe][r-hier] |
| the same for 41 to 64 rows, bulk copies | 11, 12 streams -3.2%; 128-byte lines replaced it | [recipe][r-bulk] |
| add the experts' and the shared expert's FP16 parts in the sum's kernel | -0.1 to -0.2%, same bits | [recipe][r-add] |
| transition for up to 64 rows in one kernel (`6083fa8a`) | 11 and 12 streams -2.7 to -3.1% | [recipe][r-v3] |
| transition uses lines as they arrive (`030c4da8`) | 6 rows 24.9 to 21.1 us, 44: 70.7 to 61.5 | [recipe][r-full] |
| a sum's lines leave L2 when read (`1403b96a`) | 8 streams 30.85 to 30.51 ms (one visit each) | [recipe][r-full] |
| gathers on 128-byte lines | part of release #121 | [recipe][r-light] |

* **Four linked GPUs share the query launch's input projections** (`ca9d9051`, `05bb0586`). **Adopted** (2026-12-31, same bits). Every GPU used to
  compute all 56 tiles of QA and KV in all 40 layers. Now each computes 14, writes its sums as 128-byte lines into its three peers and goes on
  in the same launch as theirs arrive. Alone on eight GPUs, cold: 44.2 to 41.1 us at 6 rows, 54.6 to 50.4 at 12, 77.9 to 71.8 at 32; one GPU
  starting 10 us late changes nothing. Servers old, new, old, new, time of a round, greedy / sampled: x0.988 / 0.982 at 1 stream, 0.985 / 0.979 at 2,
  0.985 / 0.947 at 4, 0.992 / 0.971 at 8 (sampled rounds of one version differ by up to 5% between starts at 4 and 8 streams). Why it won
  where the attention's hop lost: it replaces the instance the layers run, and its exchange takes the place of a meeting of all blocks.

* **The query launch's window rows before its second meeting** (`d4313f9d`, `85c9d64d`). **Adopted** (2026-12-31, same bits). The launch's last phase waited for
  the few blocks that also make the window's row. They now do so while the others come to the second meeting. Alone on eight GPUs, cold: 40.8 to 39.3 us at
  6 rows, 50.4 to 48.6 at 12, 71.4 to 69.9 at 32. The first commit alone (up to 8 rows) loses 0.6 us at 12 and 16 rows; both together lose nowhere. In the
  same server: -0.90% (0.18), -0.48% (0.13), -0.31% (0.20), -0.25% (0.05) at 1, 2, 4, 8 streams.
* **The own sum for 81 to 320 prompt rows, FP16 on every hop** (`e19687d0`; `Collectives.sum_parts`, `sum_parts_pair`, `sum_experts`, `exact_sum_half`;
  `hier16_kernel`). **Adopted** (2027-01-01, eight GPUs, launched one by one behind a product that empties the caches, 48 rounds a cell); **output bits change, and the
  loss is not measured yet: the loss run of the release has to cover it.** NCCL added a layer's two partial results here. The three hops over 128-byte lines stopped at 80
  rows, because their FP32 lines need about 0.72 us a row; with FP16 on all hops a line carries twice the values.

  | us a sum (at most 80 blocks) | 81 rows | 129 | 216 | 312 | 320 | error, in units of one rounding's |
  |---|---|---|---|---|---|---|
  | attention's: NCCL / own | 82.7 / 56.3 | 104.9 / 77.3 | 120.9 / 90.3 | 152.9 / 119.7 | 156.4 / 122.1 | 2.16 to 2.20 / 1.47 |
  | the experts' two parts: NCCL and two launches / own | 89.6 / 55.4 | 118.5 / 80.3 | 132.1 / 88.3 | 164.0 / 116.2 | 169.4 / 121.6 | 2.43 to 2.47 / 1.75 |

  So 27 to 33 us (standard error at most 0.8) less for attention's sum and 34 to 49 (at most 1.1) for the experts'. Limits set before: at least 20 us at 129 and 216 rows, no size
  slower, the sums of decode rows in the larger mailbox not slower (0.0 and 0.1 us at 12 and 32 rows), the error not above NCCL's, and the named bits on
  every GPU and in every replay: all held. Since a prompt's experts run in one pass, one launch adds and rounds their two parts from 128 rows on, and the sum then
  takes attention's form, in place: at least attention's saving, and the launch that scaled the sum back. Its error is 1.85 (computed on the CPU, not measured). That
  makes 2.2 to 2.6 ms a prompt of 40 layers, added up from these times; no server has measured it. 6.4 MB more a GPU, 0.1% of the KV pages. Considered and left
  out: FP32 on the hop between the halves (error 1.4, but 70, 107 and 150 us at 129, 216 and 312 rows in a model of the links). Above 320 rows the own sum
  would gain too (next entry), for a larger mailbox; not built.
* **How many blocks that sum launches.** **Open; the times above, in the recipe and in the changelog change with it.** It launches what the rows need, at most half of
  the GPU's resident blocks, 80. In the same run 32 blocks of the same code were 15, 6 and 11 us faster at 129, 216 and 312 rows (attention's
  form only; this decided nothing):

  | us a sum | 16 blocks | 32 | 48 | 80 | NCCL |
  |---|---|---|---|---|---|
  | 129 rows | 75.7 | 62.1 | 63.2 | 77.3 | 104.9 |
  | 216 rows | 106.1 | 83.9 | 92.8 | 90.3 | 120.9 |
  | 312 rows | 144.8 | 108.5 | 113.1 | 119.7 | 152.9 |
  | 450 rows | - | - | 154.8 | 151.9 | 207.7 |
  | 575 rows | - | - | 196.7 | 187.6 | 215.3 |

  A block has 8 units of 4 line pairs on their way. A unit puts 8 lines on each link to the three GPUs of its half, 4 on the one to its partner, and some links within a half are only one
  NVLink wide. With 32 blocks a sum costs 29 us and 46 ns a unit, 5.8 ns a line: what 128 bytes and a 16-byte header take at 25 GB/s. So 32 blocks fill the narrowest links, 16
  do not, and more cannot make them faster. Why more are slower is not measured. The model of the links does not show it (58 and 57 us at 129 rows for 32 and 80 blocks), but it does
  not rule out the queue on the links either: for 32 blocks it gives 95 and 138 us at 216 and 312 rows, 13 and 27% too much. Another candidate are the waiting warps, which read all of
  their lines over and over until the flags arrive, and a third the last turn: at 129 rows 80 blocks take 640 of 710 units at once and the other 70 alone. To be measured: 24, 32, 40 and 48 blocks at eight sizes, for both forms. Rule set before: the number with the
  smallest mean time of those that are at no size more than two standard errors slower than the present one, if its mean is more than two standard errors faster.
* How much the place of the code alone moves a round, from copies of equal kernels in that server: standard deviation 0.24, 0.17, 0.27 and 0.07% at 1, 2, 4, 8
  streams. A comparison of one copy against one copy cannot show gains below about half a percent.

* **Each GPU of a linked group keeps only its own 1,280 of the 5,120 residual columns** (`ds41_hc_quarter`). **Adopted** (2027-01-01) for decode and verify
  steps of up to 64 rows. The largest single gain of a decode round since the one-launch stages.
  * *In one server, three copies of each form by turns* (time of a round, standard errors in brackets; tokens a second follow):

    | Streams | 1 | 2 | 4 | 8 |
    |---|---|---|---|---|
    | round | -0.9% (0.5) | -5.2% (0.4) | -7.9% (0.1) | -6.6% (0.1) |
    | tokens a second | +1.1% (2.1) | +5.0% (1.2) | +8.5% (0.8) | +6.9% (0.6) |

    By rows: 3 and 5 rows 0, 6 -1.7 to -2.0%, 8 -4%, 12, 16 and 24 -8 to -9%, 32 -5%. The gain is larger than the single launches had promised from 8 rows on and smaller below.
  * *Loss* on 133,884 tokens of known texts in rounds of 32, 12 and 6 rows: +0.0005 nats a token [-0.0003, +0.0012], the first 64 tokens +0.0013 [+0.0001, +0.0026] (limits +0.002 and +0.010).
  * *Where a transition's time goes.* Behind cold weights, with its sum, FP32 rows: 17.3, 18.9, 23.4, 29.1, 36.4 and 53.0 us at 1, 3, 6, 11, 16 and 32 rows. The sum's own
    launch takes 14.1, 15.7, 21.0 and 35.8 us at 1, 6, 16 and 32 rows, so the update, the next boundary's 24 dot products and the normalized row cost 3.2, 7.7, 15.4 and 17.2 us on top.
    A GPU reads and writes 82 KB of residual a row and reads 1.97 MB of mixing matrix a launch. Waiting for the slowest GPU, which no form of this kernel changes, is in
    none of these numbers: in a server's rounds it adds 361, 546 and 798 us to the 85 transitions together at 1, 4 and 8 streams.
  * *The form.* After the second hop each GPU has the sum of its own 1,280 columns. It updates these at once, and the third hop carries the collapsed columns and their squares
    in place of the sum: same lines, same bytes. Every GPU then only normalizes the whole row. A quarter of the residual, a quarter of the matrix. The dot products and the
    residual's squares become four partial sums, a 128-byte line a row, which the next transition adds up before it solves its mixes.
  * *The kernel, measured* (eight V100s, 2026-12-31, the two forms and a copy of each by turns in CUDA graphs, each launch behind reads that leave the L2 cache cold, mean of two
    kinds of operands; standard errors at most 0.05 us):

    | Rows | 1 | 3 | 6 | 8 | 12 | 16 | 24 | 32 |
    |---|---|---|---|---|---|---|---|---|
    | whole residual, us | 17.4 | 19.3 | 23.3 | 25.9 | 30.6 | 36.3 | 45.9 | 53.2 |
    | shared, us less | 1.07 | 2.52 | 5.23 | 7.01 | 8.30 | 10.61 | 13.03 | 10.95 |

    Where one GPU of a half starts late it is 3.0, 4.5 and 9.1 us less at 3, 6 and 16 rows. The rule, fixed before the run, asked for 1.5 us at 6 and at 16 rows and no count that loses 0.2.
    Another order of the sum's loads in the whole form saved 1.8 us at 1 row and 1.7 to 3.0 at 3 to 24 in the same run: more than the shared form at 1 row, less at all others. In whole
    rounds that order then lost at 4 streams and was rejected (above), so these single launches do not decide for the shared form either. The shared form with that order: not tried.
  * *Numbers.* The sum is no longer rounded to FP16 before it is added to the residual. After 41 transitions on the GPUs the normalized rows are as near to FP64 as with whole residuals (rms error 2.9e-4, the
    rounding of FP16), the residual's error is 5e-7 instead of 2.1e-4. The bits change.
  * *Who else read whole residual rows.* Two Engram layers' gates: now part of the transition before the layer, with one more exchange inside it (a line a row: the four streams' dot products and squares) in
    place of five launches. The draft taps of the last three layers: each GPU writes its columns in the transition, and one launch beside the head gathers all three. The drafter's confidences, a
    product with its last collapse: summed in its last transition, 22 partial sums a row. Router, query and heads read the normalized row. Nothing of a residual outlives a round.
  * *A transition waits for the lines of the one before it*, so a chain with a missing launch, or with another number of rows, would wait forever. The wrapper refuses both where the launches are made, and a step
    with a shared residual runs without a pause. Prompt chunks may pause between two layer halves and keep whole residuals; so do steps of more than 64 rows and ETP1 and ETP2.
  * *On eight emulated GPUs* (a CPU runs the kernel sources as they are, launches start apart, GPUs run at different speeds): chains of seven transitions with an Engram layer, draft taps and a probe.
    With equal speeds 1 to 64 rows passed. With unequal ones a fault showed: a GPU reads its own line of gate sums in the launch that writes it, and saw the line's flag before its numbers, so one GPU's
    gate was wrong and every later row with it (6 rows: 97 wrong results). That line's flag now follows by a release, as in the GPU's own stage-3 lines. Since then, at unequal speeds: the same bits on every
    GPU at 17 row counts from 1 to 64 (31, 32, 63 and 64 among them), and where one GPU leaves out a launch (seven cases) every wait ends by the abort.
  * *With the Engram rows made ahead* (`ENGRAM_AHEAD_ROWS`, adopted the same day): steps of 3 to 6 and from 24 rows on hand the projection that an earlier layer made to the gather before the transition; the
    others look up and project there. The row counts come from rounds with whole residuals. Not yet measured with a shared one.
  * *Not tried.* The Engram projections still go to all eight GPUs, although each needs a quarter of their columns: cut the other way at load, two GPUs would exchange them.

### Did not work

* **The drafter's taps projected beside layer 39 and gathered before the head** (`720ce0eb` (a), `7cacd5e4` (a)). **No gain.** -0.06% (0.04), +0.03% (0.06), +0.01% (0.08) and
  -0.02% (0.08) at 1, 2, 4 and 8 streams. A model had promised 0.35 to 0.5% at one stream.
* **Another order of loads in the transition that carries the sum** (`c045b43d` (a), `e46265ab` (a)): a poll pass loads all its lines together, and the weights come
  behind the second hop. **Rejected.** Alone it was 1.7 to 2.9 us faster at every row count. Whole rounds: -1.23% (0.50) and -0.52% (0.30) at 1 and 2 streams, **+0.52%
  (0.20) at 4**, -0.21% (0.13) at 8; by rows -1.7% at 3, -1.1% at 6, +0.85% (0.08) at 16, 0 at 24. Not traced. Its third commit stays: the sums are read by strong loads
  (ptxas had made the relaxed evict-first load a weak one, so a sum's freshness rested on an L1 miss).
* **Captured forks without the 42 dependency edges that say nothing new, of 668** (`31a6312b` (a), `7d52add8` (a)). **Unproven.** A graph of empty launches takes 77 us
  less a replay, 0.13 us a launch. Whole rounds: -0.17% (0.13), -0.05%, -0.06%, -0.05% at 1, 2, 4, 8 streams, -0.08% (0.07) on average.
* **The attention's last projection sends the sum's first hop itself** (`0f0d9d7f` (a)). **Rejected.** Alone it was
  faster at every size: 6 rows 33.4 to 31.0 us, 22 rows 56.5 to 49.1, 32 rows 66.3 to 60.8. Whole rounds were slower:
  +0.62% (0.13), +1.00% (0.10) and +0.36% (0.07) at 1, 2 and 4 streams. Hypothesis, not traced: the variant needed its
  own kernel instance, so its machine code was cold. Try again only if it can share an instance that already runs in
  the layer.
* **Move part of the shared expert's work from the busier expert group to the other** (`0f51ce66` (a)). **Rejected.**
  Round time x0.998 to 1.010 at 1 to 8 streams, x1.019 to 1.022 at 12. It cost 288 MB a GPU. A model had promised
  about 2%. Two copies of the busiest experts (below) do this job better.
* **The transition's mixes on a side stream** (`a5be5732` (a), `1f291806` (a)). **Rejected.** +0.3 to +0.7%, one cell
  +1.4%. The fork, the join and the extra kernel cost more than the shorter main kernel saved.
* **NCCL sums of the drafter's first stage in row pieces over the own path** (`f2266319` (a)). **Unproven.** -0.4 to
  +0.15% at 2 to 12 streams. Those sums were not on the critical path.
* **Drafter sums of 26 to 60 rows over the own path.** **Ruled out.** The fastest tenth of NCCL's calls in the server
  took 45.8 us, the isolated time is 41 us. The rest of their time is waiting for other GPUs.
* **ETP8, one expert group, so that no group waits for the other.** **Not measured**, project decision. An estimate
  gives 4 to 5% at best. `4dcfb2a6` (a) holds a switch that measures speed only (its outputs are wrong).
* **End the transition's Sinkhorn iterations early, or start them from the last result.** **Ruled out.** After its 20
  iterations the solve has not converged (distance 4e-3 to 5e-2), so either changes the model's result. All iterations
  together cost 4.8 us at one row.
* **Hyper-connection matrices in 16 bits.** **Ruled out.** All 80 matrices use their full 32 bits.

## Attention

Layers read a sliding window of 128 rows and, in compressed layers, 512 selected older keys. The product has two
launches for this, scores and values (`ds41_sparse_attention`), then two dense launches for the output projections.

### Adopted

| Idea | Result | More |
|---|---|---|
| query stage in one launch, `ds41_query`, with the index query | 6 rows 49.1 to 31.2 us | [recipe][r-one] |
| rows' cosines and sines once a frame (`9b21e13f`) | at 270K, 48 rows 71.0 to 63.2 us | [recipe][r-full] |
| `ds41_attend_rows` deleted, separate launches everywhere (#131) | 6 streams -1.90%, 8: -1.09% | [recipe][r-apart] |
| layers with the same selected keys share a table of places (#130) | -0.20% (0.09) at 1 to 8 streams | [recipe][r-l2] |

* **The prompt's attention rounds a page key's eight magnitudes once** (`688488be`). **Adopted** (2026-12-31, same bits). The kernel multiplied a centroid by the key's scale and
  rounded it for every value. The centroids are symmetric, so now each half group's eight magnitudes are made once and a byte permute picks the values and signs;
  codes and scales are read one to four steps ahead. Instructions for each tensor-core product: 36.4 to 16.6 in the scores, 32.1 to 19.4 in the values. All layers
  of a step, on what a real prompt gave them: 8,192 rows behind a long prompt 111.5 to 85.4 ms (-23%), the first 8,192 rows -32%, 1,800 rows -23%, 600 -29%, 380
  -23%, 160 and 128 -47 and -49%; layers without pages -1 to -13%. 0 of the outputs' words differ in 3,840 launches on eight GPUs.
* **Reads that leave together in the second attention launch** (`529438a2`). **Adopted** (2026-12-31, same bits). In the machine code of `split_values` a
  thread asked for a key's scale word, waited, asked for the second half of the key's scores, waited again, and went on to the next key: ptxas gave
  them all one register. Now all addresses, then all scale words and scores, then the codes leave together, each to a register of its own, within the
  same 64 registers. Alone, 6 rows: 22.0 to 19.3 us a layer with warm code, 30.2 to 28.4 cold; 32 rows 60.0 to 54.8. One server with the variants in
  turn, three copies of each, time of a round: -1.15% (0.18), -0.75% (0.13), -0.32% (0.20), -0.74% (0.05) at 1, 2, 4, 8 streams.
  * **Rejected:** the same for the split sums of `ds41_dense` from 9 rows on (`0288941d` (a)): 0.2 to 0.7 us slower when the weights come from L2. And for the
    first reads of `ds41_draft_attention` (`8ecf99e1` (a)): 0.3 to 1.1 us faster up to 8 rows, but 1.3 us slower at 16.
  * Chains of the same kind that are left, from the machine code, with an upper bound a round at 0.2 us a read from L2 and 0.5 from DRAM: the compressor's token
    blocks behind the sums (4 to 10 us), the draft tokens' first step (1 to 3 us), the staging of the draft experts' inputs (1 to 2 us). The [draft experts'
    weights](#did-not-work-or-open-1) were missing in this list.
* **The same permutes in the two decode launches** (`ea5ebf80`), **and their waits side by side** (`b7c6770f`). **Adopted** (2027-01-01, same bits). `split_scores` and
  `split_values` filled a table of 256 value pairs in shared memory in every block and read it 64 times a warp, with conflicts between its 32 banks. Now four constant
  words hold the eight magnitudes, and `rotor_values` picks eight values of a word of codes at a time. Shared-memory reads in the machine code: 113 to 49 in
  `split_values`, 114 to 50 in `split_scores`. The second change is about waits. ptxas had moved some of `split_scores`' read-only loads behind the
  block's first barrier, so that a tile went to memory twice, one after the other; and a warp's two maxima and two sums ran one behind the other, five shuffles each.
  64 registers at most, as before, and no spill any more. One server with the variants in turn, three copies of each, time of a round: -0.95% (0.50), -0.95% (0.30),
  -0.70% (0.20), -0.67% (0.13) at 1, 2, 4, 8 streams; shorter at every row count from 3 to 32.
  * Alone the two launches had not shown this: 0.55 us less a layer at 6 rows with the operands in L2, 5.8 at 32, but 0.25 slower up to 12 rows with everything cold. By
    the limit set for that bench the change would have been dropped.
  * Compiled for the CPU, both kernels give the same bits before and after: requests of 1 to 9 rows, with and without pages, unused keys of every kind, zero scales.
  * **Rejected** before any run, as they need more than 64 registers and spill: the scale and code reads of `split_values` before its softmax; plain loads of the
    window's codes, or all eight of them before the barrier, in `split_scores`.

### Merged launches: five attempts, none in the product

The idea looks obvious: a launch costs about 1 us, and a layer's attention has four. It failed each time.

| # | Attempt | Alone | Whole rounds, against separate launches |
|---|---|---|---|
| 1 | Triton kernels, split keys (`16b2acc8` (a)) | 6 rows 27.1 to 14.8 us | 2 streams +1.2 / +1.4% |
| 2 | scores, values, both projections, from 24 rows (`c04713e7`) | 32 rows 130 to 108 us | 6, 8 streams +1.9, +1.1% |
| 3 | the same at every row count (`04067e04`) | 6 rows 36.5 to 38.4 us | 1, 2, 4 streams +2.0, +3.2, +3.2% |
| 4 | repaired: tiles over more SMs, later weight loads | 6 rows 36.3 to 36.7 us | 1, 2, 4 streams +2.6, +4.1, +3.1% |
| 5 | scores and values, blocks wait (`d786e940` (a)) | 6 rows 17.4 to 17.1 us | 1, 2, 4 streams +1.7, +2.7, +2.9% |

* Attempt 2 was in the product from 2026-12-23 to 2026-12-24 because the kernel's own bench was better. That bench was
  the wrong judge: see [method lessons](performance-engineering.md#benches-that-pointed-the-wrong-way).
* Attempt 1 also lost accepted drafts: 3.92 against 4.73 tokens a round at one stream, greedy.
* Attempt 4 was measured again after the L2 cleanup of #130: +3.00% (0.13), +3.84%, +3.47% and -0.05% at 1, 2, 4 and 8
  streams. So dirty L2 was not the reason.
* The reason is not fully known. Part of it (hypothesis): fewer SMs work on each step, all blocks ask for the output
  weights at the same time, and the merged kernel's own machine code is cold more often.
* Try again only with a new idea about that cost, and only with an in-server test at 1, 2 and 4 streams.

### Other attempts

* **The query launch holds the next stage's weights in registers before its first meeting** (`28686769` (a),
  `12240408` (a)). **Rejected.** 12 rows 36.8 against 34.6 us, 16 rows 36.6 / 34.5, 32 rows 51.7 / 50.3. Level at 1 to
  8 rows.
* **The query launch stores products token by token** (`7feee712` (a)). **Rejected.** +0.183% (0.035), +0.325% at one
  stream. Alone it was equal up to 8 rows.
* **Keep selected key rows in L2 until the last layer that shares them has read them** (`2b068601` (a)). **Rejected.**
  +2.69% (0.11), +3.73%, +2.76% and +0.08% at 1, 2, 4 and 8 streams. Lines that stay push out machine code.
* **Sixteen copies of the lookup table in the merged attention** (`76ff9e64` (a)). **Rejected.** 8 streams +0.789%
  (0.053), although equal alone. The cause was not looked for. It used 35 KB of shared memory a block instead of 19.5.
* **The drafter's stage attention as one Triton launch** (`c4d8deb5` (a)). **Unproven**, not adopted. At most 36 to 60
  us a round (0.15%), slower at one request. More FP16 results differed from FP64 with sharp scores (1.09 against
  0.46%). The native `ds41_draft_attention` replaced the idea.
* **The native prompt RoPE kernels for decode rows.** **Unproven**, not adopted. Faster only from 44 rows; about 0.1%
  at 12 streams.
* **Projection inputs read evict-first** (`3f34ee9b` (a)). **Unproven.** -0.058% (0.082).

## Index selection and the compressor

Eight layers select keys. Four of them (2, 8, 14, 20) score all index keys of the request, four score a pool of
candidates. The compressor makes new index keys and compressed values as tokens arrive.

### Adopted

| Idea | Result | More |
|---|---|---|
| scores on the tensor cores, same bits | time x0.163 (geometric mean of 292 cells) | [recipe][r-scores] |
| candidate-pool layers score only the pool (`8d900150`) | 262K keys: 81.5 to 7.7 ms a chunk | [recipe][r-scan] |
| the pool's scores with the keys in registers, same bits | a layer that reads the pool: 23 to 31% less time; 0.13 to 0.40% of a chunk | below |
| whole decode indexer in one launch, `ds41_indexer` | rounds x0.982 at 1 to 8 streams | [recipe][r-indexer] |
| index classes 131,072 and 262,144, up to 4 streams (until 2026-12-30: the next row serves their rows) | ~100K chat -1.55% (0.16) at 1 stream | [recipe][r-class] |
| rows too long for the kernel's shared memory in one launch too: the GPUs exchange their own best 512 keys | 6 rows of 300,000 keys that make the pool: 209 to 105 us; 6 of 150,000: 99 to 63 | below |
| one verify class at 65,536 positions instead of 32,768, 131,072 and 262,144 | below 32K tokens the same time; 40,000 tokens, 32 rows with the pool: 190 to 115 us | below |
| `ds41_compress`, one launch | 6 rows, ratio 2: 77.8 to 50.4 us | [recipe][r-one] |
| the compressor asks for its key weights early (#130) | -0.107% (0.040) | [recipe][r-l2] |

### Did not work, or open

* **Pauses inside a long index scan, so that a decode round can run in between.** **Removed** (`ea0fdcf1`). After the
  scans became fast, decode rate, fill time and largest gaps were equal with and without them at about 750K tokens.
* **The candidate-pool kernel for the layer that publishes the pool, at short contexts.** **Restricted.** It loses at
  17K keys (11.4 to 16.3 ms) and wins from 49,152, so it starts there.
* **Read the compressor's 10.5 MB in address order.** **Ruled out.** 2 us at most.
* **Compressor key weights evict-first** (`3f34ee9b` (a)). **Unproven.** -0.079% (0.082). It is only 0.13 MB a launch.
* **Rows longer than 65,536 keys in one launch.** **Adopted** (2026-12-30, eight V100s at 200 W, kernels in CUDA graphs). Before,
  such a row took four launches in layers 2, 8, 14 and 20, except up to 262,144 positions at one to four streams. Now a row's
  parts each keep one GPU's best 512 keys, exchange them and choose again. The shorter classes above 65,536 lost their purpose, and with
  them went 18 captured forwards (120 MiB a GPU). Where a row fits, the older form stays: 8 rows of 30,000 keys with the pool take 49 us
  instead of 59. Time inside the new launch at 6 rows of 150,000 keys (us): queries 9, scores 24, own choice 11, exchange 4, order 5,
  last choice 8. The part that does not depend on the length is about 27 us in four launches a round: nothing there reaches 0.3%.
* **One chat between 65,536 and about 100,000 tokens lost a little by this.** Rounds take 0.7% (0.08 ms) longer at 65,536 tokens, 0.4% at
  100,000, against the release before with its class at 131,072 (2026-12-30, 13 replies each, at full clocks); from 125,000 on they are shorter, by
  1.4% at 300,000. About half of it is there at every length up to 50,000 too, and as large as what other code addresses do. **Open:** one more
  class at 131,072 for one stream, at most 0.3% there for about 20 MiB a GPU.
* **A bench whose rows are not alive misleads.** The first bench of this form reused the test's rows, of which one had no request. All its
  candidates tied and fell to one part, which made six rows look 40 us slower than they are.
* **Ask for the next keys while 32 keys are scored** (`ds41_indexer`). **Ruled out** up to about 500,000 tokens (2027-01-01). The loop over a block's keys reads 32
  keys a warp and waits for them without work, about 1 us a step (model of the machine code: 5,350 instead of 4,080 cycles). But the blocks of a row share its keys,
  so a block has few steps, and the first keys are read while the queries arrive. Waits that are left in the four launches of a round together: none at 8,000 tokens,
  1 at 100,000, 6 at 200,000, 16 at 524,288, 36 at 1,048,576. That is .01% of a round at 100,000 tokens and at most .15% at 500,000 and .3% at 1,048,576, at one
  stream. The kernel has used up its 128 registers; the room would be there only in the last quarter of a step, when the keys' own registers are free again.
* **The one-launch indexer for 8 rows of 262,144 keys and 16 of 131,072** (`714d77b5` (a)). **Unproven**, not
  adopted (eight GPUs at 150 W, 2026-12-26). With four chats of 100,000 tokens the former limit is 0.4% slower with an error of 0.5.
* **The pool's scores with the keys in registers** (`350f5079` (a), here without the scan's change below). **Adopted** (2027-01-01, one V100, same bits). The
  kernel staged its keys and its products in shared memory: 256 rows of a rank took 1.97 ms to choose in pools of 16,384 keys, and 1.01 with the scan among
  16,384 keys that lie in order. Now 32 threads load eight blocks of a pool into registers and wait for no others, and a program is longer the more rows there are.
  One rank's whole selection in a layer that reads the pool, ms, by the rows of the chunk in that layer (behind 192K tokens; 66 rows behind 120K, 399 behind 25K; random keys
  in the indexer's format, neighboring rows alike, the gathers as copies, L2 emptied before each call, 24 rounds by turns):

  | rows | 66 | 399 | 509 | 1,017 | 1,525 | 2,033 |
  |---|---|---|---|---|---|---|
  | before | 0.198 | 0.499 | 0.631 | 1.036 | 1.465 | 1.972 |
  | after | 0.148 | 0.367 | 0.471 | 0.777 | 1.098 | 1.459 |

  Layers that rank block maxima score their best 512 blocks with it too: 1.7 to 4.6% less. Added up over a chunk's layers, and as a share of its time in a
  profile: 0.53 to 2.04 ms of a prompt's last chunk of 399 to 6,777 rows (0.13 to 0.40%), 1.5 ms of a full chunk that ends at 123K or 172K tokens (0.2%). Four short last
  chunks behind a long context, 66 to 1,360 rows, gain 0.20 to 1.32 ms. Chunks that do not call it stay within two standard errors. Not
  measured in a server.
* **The first run of that bench was wrong, and its rule was changed.** It gave rows the pools of later rows, which breaks the kernels' contract: even two copies of
  the same kernels selected different keys. Its figures for the pool's scores are void; those for the scan are not touched by it. The second run gave every row its own
  pool and left the scan as it was. Its rule was written after the first run and before the second: every selection equal in every bit, faster by more than
  two standard errors in every chunk that reads a pool, and no kind of layer slower by more than two. The first two held; the script tested the third for whole chunks,
  where it held too. Of the single layers one missed it, by 0.007 ms (2.1 standard errors), and it does not call the scores: both arms ran the same kernels
  there. The equal copies missed it nine times. The first rule had asked for 1% of a chunk, which this does not reach.
* **A prompt's index scan with fewer waits** (`a2f80e45` (a)). **Rejected** (2026-12-31, one V100, same bits). Products that add to the same sums
  stand two apart in `ds41_index_scan`, and its machine code waits for a product 64 times a row; by its time the scan uses 40 to 51% of the tensor cores' speed. A model of one
  quarter of an SM expected x0.79 with eight products between two that depend on each other. Measured, the scan got slower: a layer that ranks every score takes 2.7 to
  3.1% longer in a full chunk, one that ranks block maxima 0.5 to 0.7%. Every chunk of the profile lost, 0.01 to 0.95 ms (0.01 to 0.12%). Why is not known; the
  model left out the keys' way from memory. What else that model judged was not built: the heads of a row combined beside the next row's products
  (244 to 254 registers, x0.96), queries loaded 64 bits at a time (x1.2).
* **Where block maxima begin** (`block_rank_min`). **Open.** With the former kernels 1,024 rows of a rank take 6.66 ms by all scores and 7.41 by block maxima at 32,768
  keys, 10.26 and 10.16 at 49,152, the limit today (2027-01-01). The new pool scores take about 0.5 ms from the second way, so by calculation the two are level near 38,000
  keys. That is worth at most 0.6 ms a layer, for three layers of the chunks that end between 75,000 and 98,000 tokens. At 256 rows of a rank and fewer the limits stay
  right. First step: the same table with the new pool scores.
* **Hangs to know about.** The one-launch indexer had two: a part without keys never met the others (`e71cbc63`), and
  an abort released only one part's wait (`c4a5b5f5`). In a host model 33 of 60 random aborts hung before the second
  fix, none after. The abort was not tested on hardware.

## Experts

A layer picks 6 of 384 routed experts for each token. The shared expert runs for every token, on a second GPU stream
beside the router and the routed experts. The routed experts are the largest part of a round.

### Adopted

| Idea | Result | More |
|---|---|---|
| `ds41_experts`, one launch for all routed experts (`19d6c310`) | x0.66 to 0.86 from 3 rows | [recipe][r-one] |
| weights in the order the kernel reads them (*planes*) | 1, 4, 8 streams -1.5, -5.4, -6.4% | [recipe][r-planes] |
| codebooks in half pages, one byte permute makes an address | kernel x0.974 (paired by GPU) | [recipe][r-planes] |
| each group holds the other's 2 busiest experts too (`2508f6b2`) | -1.0% (0.2) more | [recipe][r-copies] |
| release and acquire, not full fences, in the tile counters | kernel -1.0 to -2.4% | [recipe][r-light] |
| count the experts of verify rounds for the balancer | small cost at 1 stream, accepted | [recipe][r-place] |
| prefill reads the planes directly up to larger prompts | a layer's experts 1 to 6% faster | [recipe][r-planes] |
| prompt experts: weights decoded in the registers of the threads that multiply them, tiles of 8 to 48 rows | the whole call -12 to -41%, same bits, 224 MiB a GPU free | [below](#the-prompts-grouped-experts) |

### Merging with a neighbor: rejected each time

| Idea | Alone | Whole rounds |
|---|---|---|
| router, shared and routed experts in one (`fed580d8`) | 6 rows 112.6 to 117.4 us | not run; faster only at 1, 2 rows |
| shared expert in the routed experts' (`58e1ca35` (a)) | - | +0.2, +2.8, +0.9% at 1, 2, 4 streams |
| shared expert in the router's (`83c01a33` (a)) | 6 rows -8.4, 16 rows -18.7 us | +0.48% (0.32) at 1 to 16 streams |
| router in the transition before it (`e0c8617c` (a)) | 6 rows 27.2 to 28.5 us | not run; slower up to 22 rows |
| shared expert in the transition too (`bc288703` (a)) | 6 rows 27.2 to 50.0 us | not run |
| SwiGLU in the shared expert's first launch (`734214c4` (a)) | - | +0.018% (0.061); 4 streams +0.15% (0.10) |
| SwiGLU in blocks small enough to fit beside the experts (`7ddb49cf` (a)) | - | +0.096% (0.085) |

* The common reason (from traces): the shared expert already runs beside the router and the experts. Shortening it
  does not shorten the round, and moving it into the main line does lengthen it. Without the second stream, rounds
  were 1.2 to 3.2% longer at 4 to 10 streams.
* The experts' launch is full: 384 threads with 168 registers use 64,512 of an SM's 65,536. Added work waits or
  spills.
* In the last row the small blocks probably did not fit after all: an SM's registers are four banks, and a warp lives
  in one.
* Try again only if the experts' launch gets free registers, or if the shared expert becomes the last part to finish.
* **Join the shared expert by a flag in memory instead of a graph edge.** **Rejected** (2026-12-31, bench on two GPUs). The edge costs only 1.4 us a
  layer more than the flag. And the transition would hold every SM while it waits: if the shared expert's last launch starts late it finds no
  room, and the GPU would hang. That happened even at 6 rows; the bench had a time limit in its kernel.

### Other attempts inside the experts' kernel

* **Ask for a step's weights one step ahead.** **Rejected.** x1.015 (paired by GPU). A tile is limited by its instructions and table lookups, not by waiting for
  weights. An earlier version, loads one by one ahead, was 3 to 28% slower. The machine code fits that (2027-01-01): every read is waited for at once, but three
  warps share a scheduler and work meanwhile, and a step's 64 table lookups take the shared-memory pipe about 3,000 cycles for the three, several times as long as a
  read from memory. 64,512 of the SM's 65,536 registers are taken, so a second group of weights does not fit.
* **More threads.** **Rejected.** 512 threads were slower at every size. 448 do not fit: 48 to 128 bytes a thread
  spill.
* **Early tickets, early first weights, 16-row down items.** **Rejected.** 0 to +5.1% of the kernel's time.
* **Negative values in the lookup table** (`38825053` (a)). **Rejected.** -0.6 to -1.6%, while the simpler sign step
  alone gave -1.9 to -2.9%. Larger entries cost more traffic on the shared-memory pipe than they save in instructions.
* **Integer sums to FP32 with a constant instead of the conversion instruction, for IQ2_XS.** **Rejected.** x1.0044.
  The conversion has a unit of its own. IQ1_M and IQ2_XXS do use the constant.
* **The unrolled path for single routes at every size.** **Restricted** to launches of up to 24 units. Used everywhere
  it was x1.006 to 1.009 from 33 rows. An earlier verdict of "1.4% faster" was
  [wrong](performance-engineering.md#wrong-comparisons).
* **An expert's units take the same tile one after another** (`0dc691b5` (a)). **Rejected** (four GPUs at 150 W,
  2026-12-26). With a server's routes the launch takes 5.5% (0.4) longer at 24 to 48 rows and 7% at 64.
* **Prices of units and routes fitted at 150 W.** **Rejected.** Sampled tokens/s -0.86% (0.35) in one server.
* **Read weights with `__ldg`; keep IQ2 signs apart; 64-row down items.** **No gain**, not kept.
* **New schedule table for the older kernel `ds41_decode_moe`** (`09d41a1d` (a)). **Unproven**, not adopted. -0.1 to
  -0.3% at 2 to 9 streams, but +0.1 to +0.35% at one, in every window. The cause was not found. Today that kernel runs
  only 65 to 128 rows, so the question is mostly gone.
* **Start the tiles when the work before them is done, not when all 80 blocks are there** (2027-01-01). **Adopted**, measured
  with the next entry. The launch first rounds its input to 8 bits and groups the routes. Until now every block took a fixed part of that, and all waited for
  all: one block that got its SM late, because the shared expert's first launch still held it, kept the other 79 waiting. Now the blocks take
  the parts in the order in which they arrive and wait for finished parts, so a late block finds the work done. This saves at most the time
  between the first and the last SM that the shared expert frees. Most of the wait itself had another cause, the [router](#router).
  Same bits in an emulator of the launch on the CPU, also with up to 78 blocks that arrive after everything was ready and with threads
  that fall behind the others.
* **8 to 16 of the experts' blocks leave before the down tiles** (2027-01-01). **Adopted**, with the two changes above and the [router's](#router). From 25
  and 49 units on (a unit is four rows of one expert) the shared expert's last launch gets those SMs sooner. The layer's experts alone on one GPU, us less than
  before, with the first two changes / with all three: 3.4 / 3.5 at 3 rows, 5.6 / 6.3 at 6, 7.5 / 13.0 at 16 (standard errors 0.6 to 1.5). Whole rounds in one
  server, six copies of each side by turns, all three changes against none (same bits; standard errors in brackets):

  | Streams | 1 | 2 | 4 | 8 |
  |---|---|---|---|---|
  | round | -1.52% (0.29) | -1.63% (0.21) | -1.53% (0.12) | -0.37% (0.08) |

  By rows: 3 rows -1.1%, 5 to 16 rows -1.6 to -1.8%, 24 rows -0.7 to -0.9%, 32 rows -0.1 to -0.6%. One copy without the third change ran beside them: with it a round was
  0.2 to 0.8% shorter at 4 streams, 0.1 to 0.4% at 8, and about the same at 1 and 2.
* **A router with 80 registers a thread for up to 16 rows**, so that the shared expert's first blocks find room beside it on the same SM. **Rejected**
  (2027-01-01). On one GPU 6 to 10 us a layer slower than the adopted form at 3 to 16 rows.

* **One kernel for the nine pairs of weight formats** (`ccca0f8b` (a)), because eight variants are 1.65 MB of the 2.9 MB of machine
  code that a round loads. **Rejected** (2026-12-30): with formats as run-time values the code is 0.5 MB, but every cell was slower,
  +0.3 to +1.4% of a round against copies of the old kernels at other addresses.

### The prompt's grouped experts

From 128 rows on, a prompt's routed experts are matrix products grouped by expert (`ds41_lattice_moe`). Eight V100s at the 200 W limit,
2026-12-30; old and new in turns on the same GPU; all outputs have the same bits. The limit is power: with these kernels the GPUs run
at about 1,100 of 1,290 MHz, so a change counts by the work it removes.

| Idea | Result |
|---|---|
| a group's three magnitudes rounded once; a byte permute picks a weight pair (PRMT) | a tiling's time -10 to -17% (IQ2_XXS), 0 to -12% (IQ1_M): adopted |
| tiles of 8, 16 and 24 rows for small chunks | -9 to -29% at 128 to 768 rows (IQ2_XXS): adopted |
| the thread that multiplies a column loads and decodes it; no weights in shared memory, no conversion before the call | see below, adopted |
| tiles of 48 rows | the best from 4,608 rows on: adopted |
| one launch with tiles of 8, 16, 32 and 48 rows instead of one height by the chunk's rows | **adopted**, 12 to 25% off both products and the sums, see below |
| tiles of 40 rows; 24 x 32 and 48 x 32 for down | about 1% around 4,096 rows; no gain: not adopted |
| tiles of 64 rows | -4 to -16% at 8,192 rows with the old decode; with the new one 48 rows are better |
| tiles of 256 columns | won only for down from 6,144 rows on: not adopted |
| ask for a tile's blocks two steps ahead; hints that fetch them into L2 | nothing from 1,024 rows on; slower: rejected |
| skip the rows past an expert's last | +1 to +3%: rejected, empty rows cost little power |

The whole experts call of a layer, IQ2_XXS, before and after, ms: 128 rows 2.48 / 1.52, 512 3.03 / 2.16, 2,048 5.57 / 4.58,
8,192 16.60 / 12.83. The former buffer of 360 MiB for converted weights is now 136 MiB of plain scratch.

**One launch groups the routes** (2027-01-01, same bits). **Adopted.** The call used to order its routes with a stable
sort and five small launches around it. What a call does beside its two products, the SwiGLU and the sum included, took 101 to 150 us a
layer at 128 rows, 156 to 225 at 512 and 234 to 282 at 1,024 (2026-12-30). Now each block of one launch reads all routes and places those of
three experts, without a word between blocks. The places are those of the stable sort, so no bit of a result can change; the kernel's
text, run on a CPU, gave them in 37 chosen and 960 random cases of 1 to 16,384 rows. One V100, real weights, mean of four layers, us saved of a layer's call (standard
errors 0.8 to 4.4), and the grouping alone:

| Rows | 128 | 216 | 320 | 575 | 1,000 | 2,500 | 4,000 | 8,192 |
|---|---|---|---|---|---|---|---|---|
| a layer's call before, us | 914 | 1,046 | 1,382 | 1,889 | 2,567 | 4,781 | 7,308 | 13,706 |
| saved, us | 75 | 65 | 66 | 69 | 77 | 74 | 81 | 65 |
| the grouping alone, before / after | 57 / 8 | 53 / 8 | 54 / 9 | 58 / 10 | 78 / 13 | 83 / 25 | 92 / 39 | 105 / 74 |

The host sends a call in 80 to 114 us instead of 181 to 275. **Open:** at 8,192 rows the launch takes three times its estimate of 20 to 25 us, so up to 2 ms of a full chunk of 750 are left
in it. Not built, by estimates:

* a comparison of every route with every other: 590,000 at 128 rows against this launch's 200,000, and it grows with the square of the
  routes;
* keys of one byte written by a launch before: at most 10 us of a call of 13 to 33 ms at 8,192 rows, for 4 to 5 us more at small sizes;
* the sort for large chunks: above 682 rows it takes several launches, which read and write the routes more often than this one.

**The launch that groups the routes asks for more at once** (`990d58c2`, 2027-01-01, same bits). **Rejected.** By its machine code it waited for the memory at every word of 32 routes
that holds one of the expert. A form that asked for eight words at once in its first pass and read up to four probabilities at once in its second, with 976 instructions instead of 1,104, was
slower at every size: 73.6 to 84.0 us at 8,192 rows, 13.2 to 17.3 at 1,000. Two estimates from the machine code have now been wrong for this launch.

**One pass from the products to the links** (2027-01-01, same bits). **Adopted.** The gate and up product used to
write its FP32 sums, a launch turned them into the activation, and another one added a token's six routes into rows that a third added to the shared
expert's. Now the product's last step is the activation (SwiGLU) and writes its FP16 values; the shared expert's product writes into
the buffer that crosses the links, and the sum of the routes is added there and rounded once. At 8,192 rows that saves 113 MB written and as much read for the
activation, 168 MB for the sum, and two launches. The buffer of 226 MB for the FP32 sums is gone too, but the peak lies in the next product and stays. Every operation and rounding is the one of before, in the
same order. The machine code of the product shrinks: 2,744 instructions instead of 3,728 at 48 rows (IQ2_XXS), and no more registers. Measured with the next entry: 0.34 ms less of a layer's 14.2 at
8,192 rows, 0.05 at 1,000, nothing beyond the noise at 2,500 (-0.09 to +0.16 by layer).

**Tiles of four heights in one launch** (2027-01-01, same bits). **Adopted.** A tile multiplies rows of one expert, so an expert's last
tile is padded. With one height for a whole chunk the padding is large, because most experts of a prompt get few rows. Counted from a server's recorded
routes, with the times of every height as measured on 2026-12-30 (a model: a tile's time by its height, a row's, a launch's; it is off by 4 to 5% on average and by up to 24%):

| Rows | 128 | 320 | 575 | 1,000 | 2,500 | 4,000 | 5,000 | 8,192 |
|---|---|---|---|---|---|---|---|---|
| tiles until now, rows | 8 | 8 | 16 | 24 | 32 | 32 | 48 | 48 |
| padding, % of the tiles' rows | 46 | 29 | 39 | 41 | 29 | 20 | 25 | 16 |
| padding with four heights, % | 47 | 32 | 25 | 19 | 10 | 7 | 6 | 4 |
| both products, expected saving, % | 16-18 | 30-32 | 19-23 | 18-23 | 13-15 | 10-13 | 11-12 | 7 |

Now an expert's rows fill tiles of 48 rows, and its last tile is the lowest of 8, 16, 32 or 48 that holds the rest. A small launch lists the tiles, and one launch of
each product runs them all; its blocks choose the height's code. A launch for every height would lose more: a block of the gate and up product takes 230 to 410 us at every height, so by the model the end of each launch leaves
most of the GPU idle for about 130 us. For the same reason the short tiles come last. The list has no gaps: of the 102,400 blocks of down's launch at
8,192 rows about 24,400 had work. All blocks have the registers of the 48-row tile (at most 168 a thread, three blocks an SM),
where short tiles alone would fit five or six times. Three such blocks also take 74 KB of shared memory. An SM can set aside
64 or 96 KB for that, nothing between ([NVIDIA's guide for Volta](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html)), so at most 32 of its 128 KB are left for the L1 cache. What that costs is the open question of this entry. In the stored times of 30 kernels with two to six
blocks an SM, the time follows a block's instructions (4% off for gate and up, 6% for down), and adding the number of blocks to the fit does not improve it. But the fitted effect of that
number is not zero: an 8-row tile would take about 5% longer in gate and up and 11% in down. And low tiles always had few registers in these data, so the two cannot be
told apart well. The table above leaves this cost out. It matters most at 128 to 1,000 rows, where 84 to 45% of the tiles have 8 rows; there the change could have lost; it did not.
Nothing depends on the chunk's rows any more, so the table of heights
is gone, with TurboMind's scheduler and launcher. An older entry rejected a lower last tile ([decode kernels](experiments-before-1214.md)); that was
another kernel, with one to sixteen rows a pass.

Measured on one V100 with the recorded routes and the real weights of four layers, each state compiled twice, ms of a layer's whole experts call (grouping, both products, sums):

| Rows | 128 | 320 | 575 | 1,000 | 2,500 | 4,000 | 8,192 |
|---|---|---|---|---|---|---|---|
| saved by the four heights, % | 13.0 | 24.6 | 19.2 | 19.2 | 20.4 | 18.6 | 12.2 |
| with one pass, ms | 0.73 to 0.62 | 1.33 to 0.98 | 1.84 to 1.48 | 2.62 to 2.08 | 4.94 to 3.94 | 7.56 to 6.13 | 14.20 to 12.18 |

That is more than the model said from 1,000 rows on, and less at 128 and 320. Host time of a call 235 to 123 us at 8,192 rows, buffers 644 to 561 MB.
Tiles of 8, 16 and 32 rows only, whose blocks fit more often on an SM, save 1 to 3% more at 128 and 320 rows, the same at 575 and 2.7% less at 1,000: not worth a second
launch form. By the model a 24-row tile as a fifth height would save another 0.3% of both products at 8,192 rows and about 1% at 320 to 1,000. Not built.

### Copies and placement

* **Four copies instead of two** (`c1c22ec6` (a), `4adc3000` (a)). **Not adopted.** Another -0.24% for twice the
  memory (two copies take 174 MB a GPU and 2.1% of the KV pool).
* **Split one expert's routes between the groups.** **Ruled out** by simulation: nothing left to gain with two copies.
* **Place experts for a benchmark's decode load.** **Ruled out.** The busier group's share was 0.5006 on the data used
  for the fit (0.5 is ideal), but 0.613 on other data, against 0.595 with no placement at all. The load of an expert
  correlates weakly between workloads (r 0.17 to 0.23).
* **Place by co-activation of experts.** **Ruled out.** The imbalance of a round matches independent random picks.
* **One expert placement that is even for each recent period of prompts and of decoding.** **In the product, speed gain not shown.**
  Prompts and decoding, and also two kinds of work, overload opposite groups: in a saved history (epoch 73) prompts and decoding did
  so in 33 of 40 layers. One weighted sum hides that, and one fading average follows the latest work. Replay with the routes of ten
  kinds of work (code, prose, other languages and so on) that a server recorded on 2026-12-28; the plan saw other conversations than
  those it was scored on. Excess of the busier group over the mean, prompts / decoding, and the share of hours with a move:

  | Rule | Kinds mixed | Long stays | Light traffic | Kinds the plan never saw |
  | --- | ---: | ---: | ---: | ---: |
  | never move | 7.9 / 9.7% | 10.3 / 11.6% | 11.1 / 11.5% | 7.4 / 9.4% |
  | one average of the weighted sum (before) | 7.1 / 4.6%, 1.00 | 8.1 / 3.8%, 0.92 | 9.8 / 6.1%, 1.00 | 6.9 / 6.0%, 1.00 |
  | two averages, prompts and decoding | 4.4 / 3.9%, 1.00 | 4.7 / 3.0%, 0.99 | 7.5 / 5.2%, 1.00 | 5.8 / 5.4%, 1.00 |
  | **24 periods of each** | 2.2 / 1.3%, 0.51 | 3.1 / 1.7%, 0.65 | 4.8 / 2.6%, 0.48 | 5.2 / 5.0%, 0.33 |

  Periods of 32,768 routes, 32 of them, gain 0.1 to 0.4 points of decoding for about three times the swaps. Of the other settings, half
  the admission gain gives 0.1 to 0.2 points for 1.5 to 3 times the swaps; twice that gain, or at most two swaps a layer, lose up to
  0.5. Limits: ten kinds of synthetic work, and an hour of traffic is a short recording scaled up.
  The newest period weighs only as much as it is full: with its full weight from the start, 8 to 128 routes in it moved experts in 2 to
  11 of 12 layers in a simulation of unchanged work, and now in none.

  Speed of the new rule's placements against the old one's, two of each in turns in one server (eight GPUs at 200 W, 2026-12-28, 12 to
  16 turns, standard error in brackets): decode rounds +1.0% (1.0) at two streams and +0.3% (1.3) at six, prompts of about 12K tokens
  -1.0% (1.0). Free replies are too uneven to show the few tenths of a percent that the counts promise for decoding; the same
  comparison with forced replies is open. A live move held new requests for 0.17 s with 50 swaps and 0.19 s with 200 at four streams.
  The 188 moves of this test, of 331 to 1,134 swaps each, held them for 0.27 s in the median and 1.05 s at most. The moving itself took
  about 0.2 s of the longest ones; the rest was probably the wait for a begun prompt chunk.
* **Give a slower card less work, or more power.** **Declined**, project decision.
* **At a live placement, exchange only the copies that changed.** **Ruled out.** The moves take 0.1 s at most.

## Router

`ds41_route` (one launch, from 3 rows) is adopted: [recipe][r-one]. Without it, rounds were 7.4, 5.8, 5.0, 4.3 and
2.4% longer at 4, 6, 8, 10 and 12 streams.

* **Pick only among experts above a bound.** **Rejected**, tried in two forms. The first was -0.61% (0.10) at one
  stream and +0.15% (0.05) at 8. The second gave -0.57% in one window and +0.15% in the next, from the same source.
  The change of the kernel's address explains as much: see [code
  placement](performance-engineering.md#code-placement).
* **Load the gate in two halves of four instead of two and six** (`357fe4e3`). **Equal**, reverted.
* **`log1p` for softplus.** **Adopted** for accuracy: [recipe][r-soft].
* **Route the tokens on 8 blocks, not on one block each** (2027-01-01). **Adopted** together with the changes of the
  [experts' launch](#experts), where the measurements are. Until now each token kept an
  SM busy while it picked its experts: in node traces of 2026-12-22 to 24 the router ends 7 to 12 us after the first blocks of the shared
  expert's first launch have found an SM. That launch has 72 blocks, so from 9 rows on not all of them found one. The last had to wait for the
  router, and then the routed experts had to wait for them, because their launch needs all 80 SMs. In the same traces the shared expert's launch
  still runs for 5 to 10 us a layer after the experts' has started at 12 and 16 rows, 14 at 32, and 0 to 3 at 6 and 8 (means of a run). Now 8 blocks route
  four tokens each (more blocks above 32 rows), and the other 72 end as soon as they have stored their sums. All 384 threads of a block help to
  pick, by counting how many experts come before theirs. Same bits in an emulator of
  the launch on the CPU (more than 300 launches against the old kernel, among them equal scores and experts that are switched off).

## Dense projections

`ds41_dense` multiplies up to 64 rows with 5-bit and 8-bit weights. Adopted: one-buffer passes of 32 rows, passes of
three 8-row tiles (17 to 24 rows: 100-103 to 86-89 us a layer), and paired row halves from 41 rows
([recipe][r-dec21]).

* **Paired halves from 33 rows.** **Rejected.** 0.1 to 0.25% longer rounds at 8 to 10 streams.
* **The number of halves as a runtime parameter.** **Rejected.** It raised every instance's registers, one from 128 to
  154, and all instances ran 3 to 11% slower. It is a template parameter now (`c3cf61b1`).
* **`dense_spread`, products spread over more blocks.** **Deleted** in #131 ([recipe][r-apart]). It had won its bench.
  In whole rounds, the form without it was -0.30% (0.13).
* **The drafter's small projections with FMA instead of tensor cores.** **Rejected.** 10 to 20% slower at 5 rows, up
  to twice as slow at 16.

## Drafter and draft depth

DSpark drafts five tokens for each stream in one pass. The *row table* sets how many rows a round verifies at each
number of streams, and the streams share them by the drafter's confidence.

### Adopted

| Idea | Result | More |
|---|---|---|
| rows shared by confidence; *menus* of row counts (`48ed4717`) | tokens/s x1.04 at 2 and 3 streams | [recipe][r-rows] |
| at 8 streams the menu `16/24/32@.42` | tokens/s 949.7 (8.7) against 927.9 (7.3) | [recipe][r-table] |
| copied drafts at 1 to 4 streams (`f2d46922`) | one stream, agent turns x1.037 | [recipe][r-rows] |
| up to 31 copied drafts instead of 15, judged by the length of the copy | one stream: agent turns x1.037, rewriting a file x1.289; two streams x1.054 | [diary][r-long] |
| one stream picks 3, 5 or 6 rows for the drafter's own drafts | essays x1.046, answers x1.033, agent turns x1.004 | [diary][r-long] |
| new menus at 2, 4, 5, 7 and 12 streams | +0.3 to +3.2%, 12 streams -0.4 / +2.8% | [diary][r-long] |
| draft beside a long prompt, up to 5 others (`945cb3b7`) | 1 stream 14.7 to 26.7 tokens/s | [recipe][r-beside] |
| the drafter's shared expert on a second stream (#130) | -0.165% (0.085) | [recipe][r-l2] |
| the embedding's sum in the first transition, up to 6 rows (#130) | one stream -0.30% (0.09) | [recipe][r-l2] |
| the context rows stored in one launch (`379722ee`) | 113 to 53 us at 1 or 2 requests | - |
| ordinary rounds of up to 12 streams store the drafter's rows | beside prompts tokens/s +1.55% (0.54) | below |

**Ordinary rounds store the drafter's rows** (2026-12-31, eight GPUs at 150 W, 1M context). One server took turns of 10 s without and with it, and with
drafting on beside the prompt, while a 20K chat got a new prompt of 1,500 to 12,000 tokens every 2.5 s: 70 groups of three turns at 5, 6 and 8 replies, 36 at 11. Against without
(one standard error in brackets):

| replies | tokens/s | first token of the prompts |
|---|---|---|
| 5 | +1.45% (1.09) | -17 ms (9) |
| 6 | +0.72% (1.02) | +10 ms (12) |
| 8 | +1.73% (1.00) | +3 ms (9) |
| 11 | +2.99% (1.22) | -10 ms (15) |
| all | +1.55% (0.54) | -2 ms (6) |

An ordinary round takes at most 0.02 ms longer. An earlier run with fewer turns had shown +2.26% (1.29), which missed its rule. The fault that a
window start left behind by an earlier turn could hide the new rows was fixed after this run. The fixed code (`b7d65833`) then ran against `7d5a45b4` in whole sessions, A B B A:
steady decoding without prompts -0.50% (0.29) over 1 to 12 streams, **at six streams -2.2% (1.1)**, though no ordinary round ran in those windows, so the change was idle; `sessions.py` x1.002; no other
measure past its limit twice. One of about 130 did once, the 99th percentile gap of four streams beside a 2,000-token prompt (166 to 177 ms); in a second A B B A
it was 174 to 170. The least free memory of one build differs by up to 360 MiB between sessions, so it cannot show the 0.35 MiB.

### Did not work, or open

* **Drafting at 13 to 16 streams.** **Not adopted.** In a steady test it gave +22 / +11% (greedy / sampled) at 14 streams and
  +18 / +12% at 16, but agent sessions, with prompts between the rounds, do not finish sooner. One server, drafting on and off
  by turns, three pairs a cell, sampled, eight GPUs at 200 W, 2026-12-29 (one standard error in brackets):

  | sessions | whole test | first token | mean reply speed | slowest tenth of replies | longest gaps (p99) |
  |---|---|---|---|---|---|
  | 14, 8K chats | x1.006 (0.003) | x0.69 | x1.043 (0.011) | x0.832 (0.017) | x1.053 |
  | 16, 8K chats | x1.007 (0.002) | x0.75 | x1.062 (0.022) | x0.826 (0.018) | x1.000 |
  | 16, 100K chats | x0.999 (0.006) | x0.75 | x1.014 (0.025) | x0.864 (0.033) | x1.043 |

  First tokens come sooner, the slowest replies get 14 to 17% slower, and the whole takes as long. So 13 and more streams run
  without drafts (`6666842e`).

  Again on 2026-12-31 with rounds of 24 or 32 rows (`24/32@.50`) instead of 48 to 52, 16 sessions in one server by turns: turns took
  x0.969 (0.023) of the time at 8K and x0.991 (0.015) at 100K, replies were 8% faster on average and the slowest tenth x0.925 (0.031)
  and x0.881 (0.049), which misses the limit set before (5%). The whole work ended no sooner. A choice between the average and the slowest.
* **Six drafted tokens** (`1c237d4c` (a)). **Rejected.** Tokens/s x0.961 (0.016), x0.995 (0.006) and x0.998 (0.004) at
  1, 2 and 4 streams. The drafter was trained with five: the first five get slightly worse, and the sixth is kept
  21.5% of the time. Try again only with a drafter trained for longer blocks.
* **The drafter's experts multiply while the next weights are on their way** (2027-01-01). **Adopted**, with one down tile a warp. Same bits. The kernels of
  `ds41_draft_experts` read a group of weights, multiply it and read the next. The source asked for the next group first, but the machine code waited for a part of
  it at once: in the gate / up loop two of five reads had no product between the read and the wait for it and the others 80 of 128, in the down loop one of five had
  none. Now 112 of 128 products stand there for every read of the first, and all 192 in the down loop.
  * *Why.* A read inside an `if` of its own, or into a register that another path fills too, makes ptxas join two values, and it waits for the read first. So a group
    is now read as a whole, without a condition. The down kernel's 18 steps are three groups of six for that, not four groups of four and a rest of two. A group's
    scale fields share one word, 5 bits a step: 7.5 MiB less a GPU.
  * *On paper.* A model of a quarter of an SM (stall counts and waits of the machine code, a read of 800 cycles) gives 2,500 to 1,480 cycles for a group of the gate
    / up loop and 12,200 to 7,000 for a tile of the down loop. At one stream, where a GPU has about 7 units of routes, that is 12 to 18 us of about 50 and 6 to 9 of
    about 27 a stage, 0.5 to 0.7% of a round. From 4 streams on the reads themselves (3.1 and 1.5 MB a unit) take most of both kernels' time, so little is left to
    gain there.
  * *Tried in the machine code only.* Two sets of registers that take turns: ptxas gives both the same wait flags, and half of the reads wait at once again. Groups
    of eight steps: no gain in the model, 180 registers.
  * *One V100, a stage of 110, 151, 225 and 308 us at 5, 10, 20 and 40 draft rows* (1, 2, 4 and 8 streams), us saved: gate / up 11.0, 18.7, 28.8, 29.6 (standard errors
    0.5 to 2.1); down 4.5 and 5.5 at 5 and 10 rows with two tiles a warp, 6.8, 6.6, 10.7 and 14.5 with one, which fills more SMs; both 18.7, 24.9, 37.2 and 46.7.
  * *Whole rounds in one server*, old and new kernels by turns, six copies of each, change of a round in % (standard error):

    | Streams | 1 | 2 | 4 | 8 |
    |---|---|---|---|---|
    | gate / up | -0.27 (0.02) | -0.24 (0.03) | -0.27 (0.07) | -0.22 (0.06) |
    | down, one tile a warp | -0.15 (0.02) | -0.15 (0.03) | -0.03 (0.07) | -0.10 (0.06) |

    Together 44 to 67 us of a round. A drafted block has three such stages.
  * *The loop over one tile stays in the source.* Without it ptxas puts the reads of the weights under a condition, the form this change removes.
  * *Loops of this kind elsewhere*, read in the machine code at 3 to 32 rows, with the most that the wait can cost in a round. **Ruled out**: each is 0.15% of a
    round or less, or was measured before. From 9 rows on the router waits once for every further eight rows: 9 us at 9 to 16 rows, 26 (0.1%) at 32, at 0.2 us a
    read from L2 (the version that routes on 8 blocks has no such wait). The compressor asks two steps ahead up to 32 rows, but at few rows the products are done
    sooner than the read: 7 us. The split attention's launches have no loop over reads; two of the window's eight reads in `split_scores` leave late, with 52 and 66
    products before the wait: 10 to 17 us, and more registers than its 64 would make it spill. The [routed experts](#other-attempts-inside-the-experts-kernel) and
    the [indexer](#did-not-work-or-open) have entries of their own.
* **Fewer or more drafts by the number of streams.** The old fixed table was confirmed on 2026-12-20: five drafts are
  best at one stream (tokens/s 218.6 for five, 202.9 for four, 80.0 for none). A CPU model fitted to a small chat
  sample had wanted far fewer.
* **More menus.** 4 streams: `16/24@.42` 707.6 (10.7) against 715.5 (10.3) tokens/s; `12/16@.28` won once (+1.1%),
  then not again; `8/12/16@.3` equal. 6 streams: `16/24/32@.32` x1.009 (0.008). 9 to 11 streams: 1,015.6 (9.7) against about 1,022.
  **Not adopted** then; with the kernels of 2026-12-31 a small count pays at four, five and seven streams (table above).
* **Six streams choose between 16 and 24 rows** (`16/24@.36`, 24 before). **In the product.** Tokens/s, one standard error in brackets: new
  text +0.8% (0.3) greedy and +1.5% (0.3) sampled, rewriting +0.1% (0.1); 24,000 frames, the two settings by turns of 8 frames in one
  server, 2026-12-29. Two runs with the row choice before `85ad87a5` gave +1.6% (0.6) and, on other prompts, +1.4% (0.4). Its two captures
  reserve 32 MiB a GPU: 164,467 pages in the KV pool, before 165,084. In the same runs `24/32@.44` at 9 streams (+0.6%, 0.3) and 32 or 24/32
  at 12 gained too little.
* **Alternatives as a tree: verify the drafter's second choices too.** **Ruled out** (2026-12-31). Offline, a small tree had kept
  x1.047 (0.008) tokens a round with the same rows. But a row now has a price that the menus save when the drafts are weak. In
  11,209 recorded sampled rounds of one stream the drafter's best alternative was the target's token in 28% of the refused first
  drafts. Rows for it pay in no agent turn, and add at most 0.1% in answers and 0.6% in essays, before the cost of a visibility mask
  per row, page entries of their own and a commit that moves rows.
* **Copy from the earlier place with the longest match** (`442275a3`), not from the latest. **Rejected.** 99 greedy agent turns x0.9997,
  four rewritten files x1.011, essays equal. With matches from five tokens on instead of eight: x1.002, x1.011, equal. A simulation on
  public agent sessions had promised 6%: it let a staged copy improve the five drafts of the drafter, but where a copy is right the
  drafter predicts that text by itself.
* **24 or 32 rows at 9 to 11 streams** (`24/32@.50`). **Rejected.** 10 streams x0.993 (0.009) sampled, x1.006 (0.009) greedy.
* **8, 16 or 24 rows at three streams** (`@.32`). **Rejected.** x0.990 greedy, x1.028 sampled (0.012 each); `8/14/16` stays.
* **Rounds of two rows at one stream.** **Ruled out.** They take longer than three (11.8 against 10.1 ms), and would not pay at
  9.6 ms either: x0.997.
* **One switch node instead of a conditional node per row count.** **Not adopted.** A further count costs 7.5 us, a further branch of a
  switch nothing: at most 0.3% of a round, for a capture path beside PyTorch's.
* **Verify sampled drafts by rejection sampling, one by one** (2026-12-25). **Replaced**: verifying a round's drafts together (next
  entry) keeps more. Only streams at temperatures from 0.1 to below 0.2 still use it. Real agent traffic on one server at 150 W a GPU, 2,542 requests assigned by their random seed, about one million lane
  rounds: tokens a round 3.503 to 3.645 (all widths), 3.748 to 3.834 at one stream; the first draft kept 78.9 to 81.9%, the second
  74.4 to 76.5%, the others equal. By request: tokens a round +3.6% [-1.7, 8.8], tokens/s +8.6% [-0.2, 18.0]. 1,220 questions with known
  answers, asked under both rules: 90.0 and 90.2% right, difference +0.2 points [-0.9, 1.4]. Price: a sampled reply is no longer the
  undrafted one of its seed. DFlash on one GPU
  uses the same rule ([record](../records/rejection-sampling-validation.md)). Gemma 4 on eight V100s dropped separate draws for draft and
  target in November ([before 1214](experiments-before-1214.md#gemma-4-on-v100)); that result was not repeated here.
* **Verify a round's sampled drafts together** (block verification, 2026-12-25).
  **In the product, on by default.** Both rules against the keyed draw in one server, turns of 8 rounds, 66 windows of 25 s, eight GPUs at
  150 W, one standard error in brackets. Sampled tokens/s: one by one +1.86% (0.41), together +3.29% (0.43), together over one by one
  +1.43% (0.39); together at 1, 2, 4 and 8 streams +3.8, +3.0, +4.0 and +2.4%. An unchanged control +0.07% (0.45). Greedy frames took
  0.24% longer under either rule, for launches that did nothing there, which failed the adoption rule written before the run. Since then
  frames without tested drafts skip them. **Second run with that, all rules passed** (three variants, 66 windows): together +2.95% (0.37),
  control +0.01% (0.36), time of a greedy frame -0.015% (0.046), greedy tokens a frame +0.17% (0.34).
  `forced_decode` old and new: the same loss. 600 sampled tool calls a rule: 89.5% well formed undrafted, 91.0 and 90.5% (1.7 points).
  A repeat from the same cache state is identical, but a cold prompt and its cached repeat are not (0 of 9; keyed 9 of 9), because the
  drafter's window differs. `prompt_turns` missed the written limits on 2 of about 65 timings together and 4 one by one, different ones,
  with one or two repeats each. Repeated in the second run, two sessions of the old build around the new one: no timing apart. One of its
  four sessions had only read cached prompts; leaving it out changes nothing.
* **Choose a frame's rows step by step under rejection sampling** (`85ad87a5`). **In the product**: sampled tokens/s
  +0.55% (one standard error 0.18), the mean of 2, 3, 5, 7 and 8 streams on new and rewritten text; most at 2 streams that rewrite
  (+1.4%, 0.3) and 3 with new text (+1.6%, 0.7). Both rules took turns of 8 frames in one server, eight GPUs at 200 W, 2026-12-29. An
  earlier run between servers at 150 W showed +0.4% (0.34). The choice before it, from what the anchor alone tells, kept the law of the
  replies too (enumerated as in `tests/test_ds41_row_choice.py`); this one also sees the drafts already in the frame.
* **Draw drafts sharper (1.07) and towards the staged copy (+4).** **In the product.** Both laws took turns of 8 frames in one server, eight
  GPUs at 200 W, 2026-12-29. Sampled tokens/s, one standard error in brackets: rewriting +7.8% (1.2) at one stream, +2.4% (0.5) at 2 and 3,
  +0.8% (0.2) at 4, nothing at 5 and 8; new text +2.4% (1.2), +1.3% (0.6), -0.3% (0.8), +1.1% (0.5) at 1 to 4, and between -0.9% (0.5) and
  +0.5% (0.8) from 5 to 12. The mean of all 15 is +1.2% (0.17). 2,000 replies a rule to each of three prompts had the token
  frequencies of the keyed rule's (p 0.97, 0.31, 0.42). Two earlier runs between servers at 150 W: +4.2% (1.0) and +0.7% (1.3). All these
  builds also had the next entry's match, both laws alike in the run by turns.
* **Find copies by the last four tokens where the last eight occurred nowhere.** **Unproven**, left out: tokens/s x0.992 (0.016) with new
  text, x1.06 (0.07) with rewriting (one stream, 14 prompts by two seeds, 2026-12-29). It takes a second index of every prompt.
* **Feed the logits behind refused drafts into the next round's drafts.** **Rejected.** -0.66% (0.34) tokens/s in one server by turns, its
  control -0.87% (0.35); without stretches of repeating text +0.11% (0.25). 2026-12-29.
* **Copied drafts start behind four equal tokens instead of eight** (`1cd748e5` (a)). **Unproven**: no difference
  in one server, eight GPUs at 150 W, 2026-12-26.
* **The drafter's head writes FP32 itself, and its pre-mix takes one pass** (`82cf0f38`). **In the product**, with the same bits. The
  estimate is 3 to 8 us of a 12 ms round, too little for a server run to show.
* **Scale the noise that drafter and target share.** **Unproven.** Best case x1.017 (0.011) offline.
* **Depth that follows a stream's own history.** **Not pursued.** The confidence of the drafts predicts better.
* **The drafter's attention and its experts in one launch each** (`17670ee5`). **Rejected**, reverted. The whole draft
  pass took 1,511 instead of 1,234 us at 4 requests, although the new launches alone were 3 to 5 us faster at one
  request.
* **A 4-bit or cut-down output matrix for the drafter.** **Not pursued.** Estimate: at most 0.4% at one stream, and it
  would lose accepted drafts.
* **Search the next round's copy behind the drafts that are still being verified** (`eb9976e7` (a)). **Not adopted** (2026-12-31, one
  server by turns). The next launch waited 0.6 ms on average for those drafts, never too long. Rounds fell by 1.2%, but a round took 1.0%
  longer, because more of them carried 16 rows. Tokens/s: greedy agent turns x1.0024 (0.0030), sampled x1.0031 (0.0030), essays x1.0006
  (0.0006), rewrites of files x1.016 (0.009).
* **Drop the rows behind a lost draft halfway through the layers.** **Ruled out by numbers** (2026-12-31, offline). In 45,000 streams'
  parts of verify rounds, 24% of 102,000 drafts were lost. How well a lost draft is recognized (area under the curve): by the drafter's
  confidence alone 0.915, with the state before layer 20 0.926, with the last layer's state 0.939. At the best threshold the halfway state
  adds 0.1 to 0.25% tokens, and choosing the rows in the middle of a recorded graph costs about as much.
* **Copied drafts from other recent chats.** **Rejected** (2026-12-31, replay of 216 recorded replies of this model with its drafter). With the
  last 1 / 4 / 16 other chats as sources, rounds fall by 0.01 / 0.04 / 0.10%, and by 0.07 / 0.19 / 0.23% if the chats work on the same project.
  The time stays the same. Only stock phrases and tool tags match, and the drafter already knows them. A shared pool would also let one
  user's reply speed tell what another user's chat contains.
* **Text that a grammar forces, as copied drafts.** **Rejected** (2026-12-31). With tools that are not strict the longest forced run is five
  tokens, which is what the drafter drafts anyway, and it is right at 99.8% of them: 0% fewer rounds. If every tool were strict: 1.3% fewer
  rounds on recorded replies with a call, x1.007.
* **Copied drafts at five to eight streams.** **Not pursued.** By arithmetic +1.3% on agent text and about 0 on new text, for 40 to 80 MiB a GPU of
  recorded graphs.
* **Block verification under a grammar.** **Not pursued.** Replies with strict tools mostly run at temperature 0, where the test is plain
  equality, and the test would have to wait for the mask of every row.
* **The drafter's context rows behind the end of the round.** **Not pursued.** The graph still ends with them, so only the finishing launch is
  hidden: about 8 us of a round of 10 ms.
* **Turn the drafter off, or replace it.** Drafter kept, project decision.

## Scheduling and prompts

A prompt is computed in chunks of up to 8,192 rows, and a chunk in *groups* of layers, so that decode rounds can run
between two groups. The goal is a gap between a stream's tokens of at most 200 ms at the 99th percentile.

### Adopted

| Idea | Result | More |
|---|---|---|
| prompts take turns, groups of 80 ms (#129) | short prompts start sooner; a lone one +0.4 to 2% | [recipe][r-runs] |
| layers 20 to 39 run only the prompt rows still needed (#132) | 30K: 5,327 to 9,905 tokens/s | [recipe][r-prompt] |
| a slow layer no longer splits all groups (`238a544b`) | 65 to 79 groups a chunk, now 10 to 16 | [recipe][r-beside] |
| draw the first token on the GPU (`7b79ee30`) | the host needed 47 ms with `top_p` 1.0 | [recipe][r-beside] |
| each GPU reads an eighth of a step's Engram rows, the bytes go around | 8,192 rows: 34.6 to 4.8 ms a table, two tables a chunk | below |

### Did not work, or open

* **Fewer prompt rows in layers 20 to 39 than later rows read.** DeepSeek's report describes 128 rows. **Rejected**
  for quality. Loss against all rows, on 195 documents and 62,332 forced reply tokens (95% interval):

  | rows kept | change of loss, nats a token | verdict |
  |---|---|---|
  | exact number for each layer | +0.00022 [-0.00029, +0.00075] | adopted |
  | 1,024 | +0.00035 [-0.00024, +0.00096] | not adopted |
  | 512 | +0.00056 [-0.00012, +0.00121] | not adopted: the loss grows as the rows shrink |
  | 256 | +0.00121 [+0.00044, +0.00201] | fails |
  | 128 | +0.00184 [+0.00082, +0.00284] | fails; first 64 reply tokens +0.0045 |

  By prompt size the same run says more. 512 rows: +0.0021 [+0.0007, +0.0035] at prompts of 1,000 to 3,000 tokens, -0.0003 [-0.0014, +0.0008]
  at 3,000 to 9,000. 1,024 rows: +0.0009 [-0.0002, +0.0020] and +0.0003. That is 15,500 and 22,700 tokens, too few to judge a size alone.
* **A shorter halo, judged by prompt size** (`99fffee1` and the next commit; `HALO_STEP`, `HALO_MOST` in `target.py`). **Adopted:** at most 640 rows
  (2027-01-01); output changes a little. Most of the rows that layers 20 to 39 run serve windows of windows: a row reads 127 rows back in each layer,
  so what a row 640 before the end had after layer 20 reaches the last row over six layers' windows at least. All rows stay in the compressed KV,
  which every one of these layers reads. Known text after prompts in one engine, 314,624, 365,696 and 391,424 tokens in the three arms, loss against the exact number of rows in nats a token
  (95% intervals; limits set before the run: +0.002, first 64 tokens +0.010):

  | rows kept in layers 20 to 39 | all | first 64 tokens | 330 to 1,150 rows | 1,160 to 3,000 | 3,000 to 9,000 | more than 9,000 | later turns of a chat | verdict |
  |---|---|---|---|---|---|---|---|---|
  | at most 1,024 rows | -0.0001 [-0.0002, +0.0001] | -0.0004 [-0.0009, +0.0000] | same rows | -0.0001 [-0.0004, +0.0001] | -0.0001 [-0.0004, +0.0003] | -0.0001 [-0.0004, +0.0002] | +0.0000 [-0.0002, +0.0003] | holds |
  | at most 640 rows | +0.0001 [-0.0000, +0.0003] | +0.0006 [+0.0002, +0.0010] | +0.0004 [+0.0001, +0.0008] | +0.0000 [-0.0003, +0.0003] | +0.0000 [-0.0003, +0.0004] | -0.0000 [-0.0004, +0.0004] | +0.0002 [-0.0000, +0.0005] | holds |
  | 128 + 24 rows a layer | +0.0012 [+0.0010, +0.0014] | +0.0029 [+0.0023, +0.0035] | +0.0011 [+0.0008, +0.0015] | +0.0010 [+0.0006, +0.0014] | +0.0013 [+0.0009, +0.0018] | +0.0010 [+0.0006, +0.0015] | +0.0016 [+0.0012, +0.0020] | fails |

  Change of that difference with each turn of a chat: at most 1,024 rows +0.00004 [-0.00013, +0.00023], at most 640 rows +0.00001 [-0.00014,
  +0.00017], 128 + 24 rows a layer +0.00010 [-0.00020, +0.00037]. First token of new rows behind a 20K chat, prompt by prompt in one server, ms, exact
  / at most 1,024 rows / at most 640 rows: 450 rows 176 / 177 / 176, 800 rows 218 / 220 / 208, 1,045 rows 248 / 251 / 223, 1,500 rows 300 / 277 / 254,
  2,400 rows 390 / 344 / 323, 4,000 rows 519 / 467 / 443, 8,300 rows 925 / 872 / 852, 16,000 rows 1458 / 1385 / 1349. Mean gain over 1,045 to 16,000
  rows: at most 1,024 rows 38.1 ms (standard error 1.9), at most 640 rows 64.0 ms (standard error 2.5).

* **Split the index scan of 33 to 127 rows over the ranks, and a chunk's rows evenly** (`65535d7a`, `02ed7c6c`, `a5d9089f`). **Adopted.**
  GPU time of a prompt's new rows behind a long chat, before and after (eight GPUs at 150 W, 2026-12-26; before: 15 prompts
  of the faster of two sessions, after: 45 prompts of one session in a later window): 40 rows 60 to 37 ms,
  60: 76 to 44, 100: 164 to 106, 127: 191 to 123, 128 to 130: 2 ms less. 39 of 39 greedy replies are the same.
  **From 9 rows on: rejected** (eight GPUs at 200 W, 2026-12-28, medians of 10): 12 to 23 rows took 36.6 instead of 32.0 ms behind a 20K
  chat and 39.0 instead of 35.5 behind 180K. Up to 32 rows the unsplit scan is one tile; the 33rd starts a second, 46 instead of 40 ms.
* **Sequence parallel from 576 rows instead of 1,024** (`15e1655b`). **Adopted.** As above: 600 rows 260 to 206 ms, 1,000: 374 to 299,
  2,000: 497 to 489; 600 rows of a new chat 242 to 189. Last bits change. Loss of the forced texts +0.00026, interval to +0.00125; the
  rows after a cut at 576 to 1,023 rows +0.00104, interval to +0.00240, which **missed the limit of +0.002**. By a rule written before the
  repeat, 660 new documents: -0.00017, to +0.00093; old and new together +0.00051, to +0.00144.
* **End a reply before the frame behind it settles** (`04d6139e` (a)). **Nothing to gain.** `finish_reason` comes 0.7 ms
  after the last text at one stream, not the 13 ms that were expected.
* **Queue the next prompt group behind the verify, before its result is read** (`8e8feb0b`, removed in `bab36a73`).
  **Rejected.** Rounds x1.003, prompt x1.005, and the largest gap went from 190 to 241 ms.
* **Draft beside a prompt at more streams** (fill bypass width 7 or 13 instead of 6). **Not adopted.** At 7, six
  sessions took 459.3 against 461.8 s, but a first token took 6.5 instead of 3.7 s. At 13 the prompt lost 22 to 24% of
  its speed beside 8 streams. **Tried again at 13** (2026-12-31, the turns described under [the drafter](#drafter-and-draft-depth)): tokens/s +1.97% (0.54), but the first
  token of a prompt of 1,500 to 12,000 tokens comes 101 ms later (6). Against ordinary rounds that store the drafter's rows it gains 0.42% (0.52), so those were adopted instead.
* **The 99th percentile gap beside prompts.** **Fixed** (`db34b9f5`, 2026-12-31; same bits). With 16 agent sessions it was 252 ms, over the budget of
  200. Since #132 every trim of a prompt chunk built two numbers from a Python list, which is a blocking copy to the GPU: the main thread of
  each rank waited for all queued work, and finished rounds lay uncollected. The numbers are now made on the GPU. One server by turns, four
  runs each: p99 252.0 (1.1) to 180.2 (0.2) ms, gaps above 200 ms from 2.8 to 0.3%, a trim's time on the host from 28 to 1.6 ms (median), and
  the whole test as long as before. Look for such copies with PyTorch's `torch.cuda.set_sync_debug_mode`.
* **Pages for a reply as it grows, instead of its whole `max_tokens` at admission.** **Adopted** (2027-01-01).
  Clients that leave `max_tokens` at the rest of the window take about a million tokens of the pool each for replies of some hundred
  tokens: ten of them run, and the next waits. A request now gets its prompt and 16,384 tokens, then steps of 16,384. The rule that keeps
  every reply able to finish (the banker's rule over the requests in their order, with the proof) is in
  `families/deepseek_v4/cuda/reply_pages.py`. On the CPU, over a modelled GPU: the same launches in the same order as before where the pool
  holds every claim; 400 random loads, two thirds with a host tier, over pools of 1.5 to 6 windows end without a failed reply, a row past its pages or a wait
  without end. **Ruled out by reasoning:** moving a paused reply to host memory. The rule already lets the others finish without its
  pages, and the copy would cost both ways. **Measured:** 13 agent chats of 100K to
  250K tokens, five turns each, in one server that changed the rule by turns (six blocks each). Turns that waited over a second for pages: 90 of 390 (434 s in
  all) with the whole claim, 0 of 390 in steps (15 s). First token 2.90 to 2.19 s on average, 95th percentile 10.6 to 2.0 s. Tokens/s +7.6% with a standard
  error of 13.4: not shown. 99th percentile gap 207 to 185 ms. Four of the twelve blocks are slow on both sides, because chats lost their pages and were computed
  again (92 to 96% cached instead of 99). With a pool cut until five replies had to pause, the longest pause was 1.1 s and every reply came out right.
* **Prefix points inside a chunk.** **Not pursued.** A kept prefix point must end a chunk, so points split a chunk: a new prompt of
  700 to 2,700 tokens runs at 1,986 instead of 3,647 tokens/s with three points, a 32K prompt at 8,189 instead of 9,978. Storing
  the ring rows, the compressor's partial sums and the Engram history at an inner row would avoid that. But agent turns are not
  split: a turn that adds 1,360 tokens ran at 3,726 tokens/s in production, one that adds 33,850 at 9,630 (17,000 requests,
  2026-12-30). Try again if many short new chats of several messages arrive.
* **Short prompt chunks as recorded steps of 64 rows, with the reply kernels.** **Ruled out by numbers.** A reply round of 40 rows takes
  31 ms, so 64 rows need about 30 ms, 2,000 rows a second. A chunk of 300 to 500 rows runs as fast today (173 and 213 ms).
* **65 to 127 new rows in steps of 64, with the reply kernels** (`e97e2143`). **Unproven, not adopted** (2026-12-30). The first token came
  19 to 34 ms sooner (100 to 76 ms at 8K tokens), but the loss of 2,915 texts of 66 to 126 tokens rose by 0.0021 [-0.0012, +0.0053] nats a
  token, and the limit of +0.002 was set before the run. Try again with about four times as much text. Up to 192 rows the steps gained
  8 to 16 ms, but take FP16 activations from rows that have them today.
* **The decode rows' attention for 65 to 112 prompt rows** (`a37b5ca3`, `41fdbac4`; `SPLIT_MAX` in `target.py`). **Adopted** (2026-12-31; until 2027-01-01 up to 127).
  Several blocks compute a token and turn the output in the same launch. One V100 at 200 W, real weights, us a layer, one block a token
  and the native turn / split:

  | rows | 65 | 80 | 96 | 127 | 160 | 240 | 320 |
  |---|---|---|---|---|---|---|---|
  | layers 20 to 39 | 215 / 130 | 219 / 148 | 242 / 176 | 284 / 219 | 286 / 266 | 389 / 386 | 482 / 509 |
  | layers 0 and 1 | 44 / 37 | 44 / 42 | 46 / 47 | 49 / 59 | 50 / 69 | | |

  In a server, switched from prompt to prompt: the first token of 66 to 127 new tokens comes 2.2 ms (0.2) sooner, no size later. Last bits
  change: 220 short texts behind other text, 164,728 tokens, loss -0.0014 [-0.0041, +0.0011] nats a token (limit +0.002). Above 127 rows
  the layers with ratio 2 gain nothing. Measured with both limits at 127; layers 0 and 1 then went back to one block from 81 rows.
  * **One limit of 112 for all layers** (2027-01-01), after the split kernels had got faster. One V100, a prompt step on real operands behind 60,000 tokens, whole attention calls with their dense
    products, by turns. The split form saves a step 1.5 ms at 65 rows, 1.1 at 80, 1.0 at 96, 0.34 at 112, and loses 0.15 at 127, 0.7 at 160, 1.4 at 200 (40 layers). Layers 0 and 1 alone
    would gain 7 to 13 us more with a limit of 128, which is not worth a limit of their own.
* **Prompt rows share the reads of the transition's mixing matrix** (`31c489fb`, `ds41_hc_prompt`). **Adopted** (2026-12-31, same bits). Above 64
  rows each program of the residual transition read its part of the 24 x 20,480 mixing matrix for one row. Now a block holds 8 rows of
  256 columns in registers and reads that part once. One V100, real weights, us a transition, before / after: 65 rows 92 / 52, 128 134 / 75,
  256 227 / 127, 512 405 / 225, 1,024 784 / 399; 1,296 transitions bit for bit equal. A prompt has two in each layer: about 4% of the time of
  320 to 575 new rows and of a full chunk, by calculation. The decode kernel's form with more rows a program loses 6 to 39% there.
* **The shared expert's gate and up as one product of 576 columns** (`ccfaecba`, `e9281a13`). **Adopted** (2026-12-31); output bits change at some sizes. One product takes 16 to 26%
  less time than two (8,192 rows: 23%, about 1% of a full chunk, and every bit equal there). At the other sizes a third to a half of the outputs are equal; the error
  against FP64 stays at 2.9e-4 up to 1,024 rows, but rises from 2.9e-4 to 3.3e-4 at 1,800 and from 2.1e-4 to 2.9e-4 at 4,096. Loss against two products, nats a token with
  95% intervals: 250,236 forced tokens after 929 prompts +0.0004 [-0.0004, +0.0011], their first 64 tokens +0.0004 [-0.0011, +0.0019], 624,094 prompt tokens -0.0006
  [-0.0014, +0.0001]; perplexity 4.555 to 4.556 and 8.778 to 8.772. Limits set before: +0.002, +0.010, +0.002.
* **The native turn of prompt rows from 65 rows instead of 256** (`PROMPT_ROWS` in `kernels/rotor_rope.py`). **Adopted** (2026-12-31, same bits).
  One query launch, Triton / native, us: 65 rows 15.4 / 12.3, 127 23.5 / 11.8, 255 38.9 / 13.8. From these times, not measured in a server:
  0.1 to 0.5 ms of a prompt with 65 to 127 new tokens (one launch a layer) and 1 to 2 ms with 128 to 255 (two).
* **Engram rows of a decode round beside earlier layers** (`296fc89b`, `a6edb522`). **Adopted** (2027-01-01, same bits). Layers 1 and 14 add rows of a table in host memory; their
  projection now runs beside the attention of layers 0 and 9, and up to 6 rows their reads beside layers 0 and 8. One server by turns, ahead against not: -0.21% (0.13) at 1 stream,
  +0.04%, -0.02% and -0.17% (0.14) at 2, 4 and 8. By rows: 3 to 6 rows -0.55 to -0.8%, 24 and 32 rows -0.05 to -0.27%, but 8 to 16 rows +0.1 to +0.4% in an earlier run, so those keep
  today's place (`target.ENGRAM_AHEAD_ROWS`).
* **Engram rows shared by the GPUs.** **Adopted** (2026-12-30, same bits). A step's rows lie at random places of a 103 GiB table in 4 KiB pages.
  Past about 500 rows the V100 reads 5.3 of them a microsecond, alone or with the seven others: the limit is one address translation a
  row, not the PCIe link. All ranks used to read all rows, 10% of a full chunk's time. Us a table, in graphs, all rows / shared: 6 rows
  34 / 26, 16 79 / 31, 32 150 / 43, 64 291 / 65. **Open:** read both tables' rows ahead of layers 1 and 14 on a second stream (at most 1.2% of a
  chunk); decode a chunk's rows in pieces (72 MiB a GPU).
* **Smaller gathers in a prompt chunk.** **Open**, by numbers of a profile (2026-12-31), nothing built. Each GPU keeps an eighth of what these gathers bring: the
  projections of the two Engram layers, 2 x 4.7 ms of a full chunk of 750 ms; dropping rows at layers 20 to 36 of a prompt's last chunk, 14.6 of
  580 ms at 3,000 to 4,000 rows, 3.8 of 337 at 1,234, almost nothing in the chunks before it. Sending only the wanted rows in two hops over linked GPUs might save 0.7 to
  0.85% of a full chunk and 1.4% of such a last one. It needs NCCL connections between pairs of GPUs, whose buffers (estimated 32 to 128 MB a GPU) come out of the
  KV pool. Direct sends between GPUs without a link pass through host memory and would not win. The gather of the experts' inputs (0.86 ms a layer) has no such
  waste: nearly every GPU needs nearly every row.
* **Fewer restores of packed weights for a prompt's dense products.** **Ruled out by numbers** (2026-12-31). A layer's restores take 147 us: about 5% of a
  step of 65 to 127 rows, 2.9% at 300 to 419, 0.5% at 8,192. They already run at the speed of the GPU's memory. Keeping the restored weights
  takes about 55 MB a layer, 2.2 GB for 40. Restoring the next layer's beside the experts needs a second buffer of that size and shares the memory's speed with
  them. Products from the packed weights change bits and were rejected before.
* **The gather of the experts' inputs beside the router** (`Target.moe`; `fdf2fbc0`). **Rejected**, reverted (2027-01-01, eight GPUs, 48 rounds a cell, same bits). In
  chunks of 576 rows and more every GPU gathers the experts' inputs and then routes its own rows, which needs nothing of the gather. The gather ran on another
  stream meanwhile. Alone it takes 230, 235, 266, 447 and 856 us at 640, 879, 1,436, 3,500 and 8,192 rows, the router 102, 125, 160, 213 and 237 us. Together
  they took 37, 27, 76 and 177 us less than one after the other, but 170 us more at 8,192 rows: 35, 20, 44, 82 and -78% of the router hidden (lower 95% ends),
  where more than 50% was asked at every size, or from one size on. That is at most 1.5, 1.1, 3.1 and 7.1 ms of a chunk whose 40 layers all run so many rows, and
  6.8 ms lost in a full one; from the 20th on most layers run 640. Only the sizes around 3,500 rows pass, and a limit from both sides for them was not in the rule. Known before: a block
  of NCCL's gather needs 46,000 to 61,000 of an SM's 65,536 registers (read from the library's code), so it waits for an SM that the router has left, and at 8,192
  rows the GPUs run at their power limit. With the router on the other stream and the gather first: 47, 32, 54, 87 and -66%.
* **The gather of a chunk's window values beside the query's projection** (`Target._prompt_rows`; `252a30a0`). **Rejected**, reverted (2027-01-01, eight GPUs,
  48 rounds a cell, same bits). In chunks of 576 rows and more every GPU gathers two projections and then multiplies one of them, which needs nothing of the
  other. The second gather ran on another stream meanwhile. Alone it takes 77, 73, 95, 82 and 224 us at 640, 879, 1,436, 3,500 and 8,192 rows, the
  product 161, 249, 368, 707 and 1,560 us. Together they took 30, 32, 31 and 17 us longer than one after the other, and 52 us less at 8,192 rows: -42, -46, -35,
  -22 and 22% of the gather hidden (lower 95% ends), where more than 50% was asked at every size. The likely reasons, not measured apart: up to 6,000 rows this
  gather is the mailbox kernel's, whose waiting blocks hold SMs that the product needs, and a fork and a join cost about what so short a gather can give. With
  the product on the other stream instead: -26, -40, -14, -53 and -4%.
* **Prompt chunks wait for the host.** **Refuted** (2026-12-30): behind a GPU delay the layers take the served time within about 5%.
* **A new prompt's first group of layers before the next decode round, not behind it** (`f5856bbf`). **Adopted** (2026-12-31, one server by turns,
  prompts of 300 to 3,000 tokens behind a 20K chat). First token beside 1 / 3 / 8 replies: 15.9 (6.3), 19.4 (4.7) and 37.4 (5.0) ms sooner, of 400 to
  446 ms. The 99th percentile gap went from 148 to 142, 155 to 156 and 221 to 225 ms; rounds a second changed by +0.6 (0.9), +1.5 (1.0) and
  -0.4% (0.7). At most one group runs between two rounds, as before.
* **Prompt sums in FP16 instead of FP32** (`e9fbcf21`, `b14245f4`; `Collectives.scatter_sum_pair`, now `sum_experts`). **Adopted** (2026-12-31); output bits change. GPU time of a prompt's new rows behind
  a 20K chat, one server by turns, 59 pairs each, one standard error in brackets: 310 rows -3.25% (0.11), 1,010 -3.29% (0.20), 2,510 -4.11% (0.13), 8,010
  -3.52% (0.23). Loss against FP32 sums, nats a token with 95% intervals, limits set before: 250,236 forced tokens after 929 prompts -0.0006 [-0.0015,
  +0.0002], their first 64 tokens -0.0008 [-0.0024, +0.0008], 624,094 prompt tokens -0.0004 [-0.0021, +0.0014]; perplexity 4.555 to 4.552 and 8.778 to 8.775.
  The sums are 2.0 to 2.4 times less exact. **The first form failed its range rule**, a factor of 4 below FP16's 65,504: attention's running
  sums reach 797, the experts' 22,604. So the experts' parts now cross the links divided by 8: the largest value in 117,523 rows is 2,570, 25 times below.
* **Grouped experts from about 100 prompt rows instead of 128.** **Rejected** (2026-12-31, one GPU, a real layer a format). At 96 to 127 rows they are
  2 to 10% faster only with IQ2_XXS experts; with IQ1_M they are 8 to 20% slower and with IQ2_XS 4 to 14%.
* **Dense products of 96 to 450 prompt rows straight from the packed weights.** **Rejected** before a kernel was written: restoring the weights takes
  147 us a layer, of 391 to 666 us for the whole products. The limit set before was 250.
* **Where prompt chunks of 128 to 4,500 rows spend their time** (2026-12-31, from a stored profile). From the third layer on a GPU waits 5 to
  7% of a layer for the slowest one, because the experts' load differs; the experts take about 40%, dense products 12%, attention 11%, the
  sums 9%, the transitions 4%. No single operation stands out.
* **One gather for the drafter's three taps of a prompt, or only the owners' rows.** **Ruled out by numbers while `SP_MIN` is 576** (2027-01-01, from a stored
  profile). Three times every GPU sends 128 rows, of which at most 80 are its own. But only a last chunk of 576 to 636 rows gathers them at all: from 637 rows on, layers 36 to
  39 run at most 509 rows (`prompt_rows`), which every GPU holds whole, and the taps are read in place. In the profile's chunk of 576 rows a gather of 72 rows of the
  same width takes 80 us and one of 72 rows of 512 values 19, so the three take about 0.4 ms. The owners' rows alone would save about 0.16 ms, in one gather 0.18, of 204.
  **Open again if that limit falls to 509 rows or fewer:** then every longer prompt gathers them, at most 64 of the 128 rows are a GPU's own, and the same numbers give
  0.18 ms, in one gather 0.2, a prompt.
* **Chunks of 12,288 or 16,384 rows.** **Not pursued.** At most 5.1% faster on long prompts, by a straight line nobody measured above 8,192 rows,
  for about 16% of the KV pool. Turns with fewer new rows gain nothing.
* **Prompt rows on the second copies of the busiest experts.** **Not pursued.** The uneven load costs prompts 2.2 to 5.2% of the experts' time, so
  at most 0.8 to 2.0% of a prompt. Copies chosen by the decode load might reach half of it.
* **Send the first token before the bookkeeping at a prompt's end.** **Not pursued.** From the last layer to the token it takes 7 to 9 ms at every chat length;
  about a third of that could move. Looked at again on 2027-01-01 with a limit of 2 ms set before: the tables take 0.2 to 0.4 ms on the CPU and the calls that
  keep the prompt's state 0.4 to 1. Once every point is taken, as in a server that has run for a while, a next turn's end also gives one up and copies it to
  host memory: then the tables take 1 to 2.5 ms, and the end as a whole 15 to 17 there, where the processor makes the copy itself. They start right behind the
  launch of the prompt's last layers, so the GPU should still be computing them. How often it is, and the time in a server, are not yet measured.
* **Fill bypass by decoding replies instead of admitted requests.** **Not pursued.** First tokens would come 1 to 3% later in a simulation, the
  reason why widths 7 and 13 were refused.
* **Prepare very long chats faster.** **Not pursued** before 2027-01-01; then the parsing was ([host side](#host-side): "Parse only the new end"). Only a chat's new messages are rendered and tokenized. The next turn takes
  8 ms of CPU time at 56K tokens, 17 at 335K, 25 at 519K, of a first token after 240 ms or more.

## KV formats

* **8-bit sliding window instead of 4-bit** (`3b690efd`). **Adopted**: loss -0.0012 [-0.0022, -0.0002], speed equal:
  [recipe][r-window].
* **DeepSeek's own cache formats for pages and window.** **Not adopted.** Against RotorQuant 4-bit for both, the loss
  was -0.0011 [-0.0024, +0.0002] over 169,390 tokens: a tie. The 8-bit window alone reaches the same loss, so finer
  pages have nothing measurable left to gain, at least on these texts.
* **Old saved prefix caches.** A change of the window or page format must raise `target.KV_FORMAT`. The first start
  then deletes the saved image, and so does a rollback.

## L2 cache and code placement

The background is in [performance engineering](performance-engineering.md#l2-cache-6-mb).

### Adopted

| Idea | Result | More |
|---|---|---|
| weights read once leave L2 at once (`ld.global.cs`) | 1 stream 15.6 to 13.6 ms, 8: 31.3 to 30.5 | [recipe][r-one] |
| the same for the index query matrix (#130) | 1, 2, 4, 8 streams -2.55, -1.90, -0.43, -0.14% | [recipe][r-l2] |
| the same for index keys; drafter's vocabulary (#130) | ~100K chat -0.84% (0.12); -0.37% (0.12) | [recipe][r-l2] |

### Did not work, or open

* **Prefetch the next launch's weights into L2 while the GPUs wait for each other** (`5c1125b5`, reverted).
  **Rejected.** Query launch: -0.5 to +0.2 us up to 6 rows, +5.4 us at 16, +13 at 22. Experts: +0.3 to +9 us.
* **Prefetch the experts' next tile into L2.** **Rejected**, slower.
* **The first second after a long prompt.** **Closed, not a matter of code.** Rounds are 5% longer at first and normal after a second. The 200 W limit
  has lowered the clock to 1,160 to 1,230 MHz during the prompt, it climbs back to 1,290 only under load, and three seconds of rest do
  not raise it. Compare rounds after that second: a faster prompt keeps the GPUs busier, and its first rounds look slower.
* **Load all kernel modules at startup** (`CUDA_MODULE_LOADING=EAGER`). **Rejected.** 11.392 against 11.151 ms at one
  stream (+2.16%), +0.59% at 4. Probably an effect of other code addresses.
* **Load the hot kernels first, in the order a layer runs them.** **Rejected** (2026-12-30): +1.7 to +2.3% at 1 and 2 streams, -0.8 to
  -1.0% at 4. The same code at eight other places changed a round by -0.3 to +1.3%, and today's place is near the best: a chosen placement
  gives 0.2 to 0.3% at most. So two builds differ by up to about 1% through addresses alone; compare a new kernel with copies of the
  old one at new addresses.
* **Fewer kernels.** One transition kernel instead of several for the forms of its sum: **adopted**, equal at 1 stream, -0.5% at 2, -0.7% at 4.
  Two indexer kernels instead of five: **rejected**, +0.06 to +0.40%.

## Host side

* **Adopted: count the characters of bounded strings beside the grammar** (`3532db51`). A schema with `maxLength` 200
  had taken about 391 ms for each token mask. Now the median is 0.03 to 0.2 ms.
* **Adopted: masks beside the forward** and rounds that run ahead under an idle grammar (`9c11e8fa`). Rounds under a
  strict JSON schema at one stream: 14.8 to 11.9 ms ([recipe][r-full]).
* **Adopted: the balancer's bookkeeping releases Python's lock after each row** (`0e25d0e2`). It had held the lock for
  11 to 45 ms about once a minute. The scheduler's wake-up delay (99th percentile) fell from as much as 22.3 ms to 1.1
  ms.
* **Adopted: no pageable upload above 64 KB between rounds** (`c2fc608b`). Such a copy waits for the prompt group that
  is running on the GPU.
* **Adopted: the work between two rounds in three launches** (`ff357d9c`): finish 12.0 to 33.3 us for 6 to 48 rows,
  accept about 5.7, commit about 4.3. It replaced about 67 us of tensor operations and 22 to 25 us of delay on rank 0.
* **Adopted: prepared images are kept** (`1ca301cf`), and a conversation's next prompt starts from its last text
  (`2a83c3b5`). Five images 690 to 24 ms of CPU time; a 705K-token chat 250 to 72 ms ([recipe][r-runs]).
* **A spill to the one-copy host tier waits for nothing** (`1689785b`). **In the product, gain not measured.** Correct under pressure: 44
  chats took turns on the GPUs beside two decoding streams, with spills and restores in every round, and all 220 answers held the
  word hidden at their chat's start (2026-12-26).
* **Adopted: the next turn's prompt adds to the last one's tuple of ids** (`2d20e307`). `prepare` of a chat that goes on at 286,000
  tokens: 22.5 ms, before 28.6; a branch off an older turn, where nothing can be reused, 30.8, before 28.4 (medians of
  30, one server session each, eight V100s, 2026-12-26).
* **Adopted: long chats stay in host memory longest** (2026-12-31). See [the next section](#which-chats-stay-in-host-memory).
* **Four changes to the host work before a first token, in one server** (2027-01-01). **Adopted**: the next entries that name this one. Old and new code by turns, one request
  at a time, every text new, 18 to 180 pairs a size; ids, state bytes, bodies and digests compared on every rank, none differed. ms, before / after:

  | New tokens | 62 to 217 behind 8K | 1,000 | 4,400 | 16,000 | 64,000 | 62 behind 300K, counted first |
  |---|---|---|---|---|---|---|
  | prepare | 2.9 / 2.9 | 6.0 / 5.6 | 17.5 / 11.0 | 45.0 / 24.7 | 171.7 / 64.2 | 16.2 / 1.8 |
  | queue | 0.6 / 0.6 | 0.5 / 0.5 | 0.5 / 0.6 | 0.6 / 0.7 | 1.1 / 1.1 | 3.8 / 4.9 |
  | admission | 5.1 / 3.9 | 4.7 / 4.2 | 4.5 / 4.3 | 5.3 / 5.2 | 6.1 / 5.3 | 5.3 / 3.9 |
  | delivery | 0.4 / 0.3 | 0.6 / 0.5 | 0.6 / 0.5 | 0.7 / 0.6 | 0.7 / 0.5 | 0.5 / 0.4 |

  The rule fixed before the run would have rejected them together: no other stage may get longer, and at 300,000 tokens the queue takes 1.1 ms more. It judged a part: the same requests'
  preparation is 14.4 ms shorter and their first token 16.7 ms sooner (standard error 5.8). Probably the queue is now the first to read the chat's tokens, which the parse before used to
  bring into the processor's caches. At 16,000 and 64,000 tokens the prompts' GPU time scattered by 75 and 430 ms in so few pairs, so the first tokens there show nothing.
* **A long message encoded in pieces, all at once.** **Adopted** (the four changes above). A message's text was encoded on one CPU core, 3.2 ms for each
  1,000 tokens. Now a message of about 4,000 characters or more is cut behind line breaks into up to 8 parts. The ids are the same by the tokenizer's own rule
  (`SegmentEncoder._splits_lines` has the proof): a line break always ends a pre-token when a visible character follows. Two independent checks, 1.2 million
  random texts with 11 million cuts and every Unicode character behind a cut, gave the same ids. CPU ms of one message with the 1214 tokenizer, before / after,
  on 8 busy cores (2027-01-01, averages of 10 to 60 new texts, standard errors up to 5% of the difference and 11 ms at the last size): 1,000 tokens 4.9 / 3.7,
  4,400 17.6 / 8.2, 17,000 57 / 26, 70,000 220 / 87. Messages of up to 500 tokens stay whole: waking a thread costs as much there as it saves. They take less
  than 0.01 ms longer than before. A text without such a line break stays whole too.
* **Check the tokenizer by its parts.** **Adopted.** Whether a chat's next prompt may go on from the last one depends on the tokenizer's normalizer,
  model type and post-processor. The check wrote the whole tokenizer out as JSON (6 MB) to read them, twice in the first chat request after a start.
  Reading the three parts alone takes `App.prepare` of that request from 505 to 50 ms on the CPU, and the same check while a server starts from 0.28 to 0.04 s (2027-01-01).
* **A slot's state copied and cleared in one launch.** **Adopted** (the four changes above). What a conversation goes on from is 47 tensors, 2.7 MB a GPU:
  the window's 40 rings, the partial rows of the index layers and the Engram history. A resume copied them one by one, a new chat cleared 40 rings one by one.
  PyTorch's `_foreach_copy_` and `_foreach_zero_` take all of them in one launch when they are bytes. On the CPU, with the real tables and small tensors
  (2027-01-01, 80 requests a run): a resume makes 5 launches instead of 50 and takes 0.65 ms of calls instead of 0.94; a new chat 9 instead of 48.
* **Look for the slot a cold prompt would evict only when that can matter.** **Adopted.** A next turn goes on in its chat's slot unless that loses more kept
  tokens than a cold start. The comparison counted the chat that a cold start would evict, which takes a walk over all kept points, also when the turn loses
  nothing. Now the walk runs only when the turn loses more than its own start. Same decisions. The tables of an admission with 16 full slots take
  0.73 ms instead of 1.1 on the CPU (2027-01-01).
* **Where a short first token spends its time outside the prompt's GPU work** (2027-01-01). Medians of 324 lone requests with 62 to 217 new tokens from a server's
  log, which rounds to whole ms: prepare 3, queue 1, admission 5, from the GPU's end of the prompt to the chosen token 3, delivery 1; 13 ms together. Nothing on
  the way polls or sleeps. Up to the engine's call, 62 new tokens behind a chat of 8,000 take about 4 ms on the CPU: connection and thread 0.7, headers 0.2,
  parsing the body 0.4, the digest that finds the prepared prompt 0.4, template and encoding 1.2, the other checks and the reply's setup 0.7. The log's 5 ms of admission are not broken
  down yet: with the real tables and small tensors on the CPU, placing a next turn takes 2.2 ms, half of it tables, the other half the calls that copy the chat's
  state. With full slots it can also start the copy of an evicted chat to host memory. The only fixed wait is
  the one for Python's lock in the next entry.
* **The scheduler leaves Python's lock to the writing thread behind a first token.** **Adopted** (the four changes above)
  for 0.1 ms, less than the 0.5 ms that runs without GPUs promised. The thread that writes a token
  wakes when the scheduler hands it over, but the scheduler goes on with the next round and keeps Python's lock for its switch interval of 0.5 ms, more than once.
  Now it sleeps 0.1 ms once, behind a reply's first token only. From the token taken to its bytes written, real HTTP server and scheduler, no GPU, 200 requests a
  run: median 0.72 to 0.17 ms, mean 0.77 to 0.20 (standard errors 0.01 to 0.03). The scheduler gives up 0.11 to 0.17 ms a reply for it.
* **Parse only the new end of a long chat's body.** **Adopted** (the four changes above). A client sends its whole chat with each turn, and twice
  where it counts the prompt first. Now the server keeps the parsed messages of 8 long chats, as far as they stay below 32 MiB together, each bracket counted as
  64 bytes. Without that limit eight bodies of tiny values held up to 1.9 GB, and a full garbage collection with them stopped the server for 1.8 s; with it 0.4
  GB and 0.04 s. Eight ordinary chats of 1.3 MB hold about 35 MB, and collections took 20 ms in 480 turns instead of 236, since fewer objects are made. A body
  whose messages start with the bytes of a kept chat takes them over, and only the rest is parsed; the digest that finds a prepared prompt goes on from the kept
  one too. A body of 1.25 MB, 300,000 tokens, took 8 ms to parse and 5 to digest, more than the limit of 10 ms set before. Time of `prepare` for a 50-token turn
  there, counted first, through the real HTTP server without GPUs: 18.6 to 4.6 ms (standard error 0.1, 16 pairs, 2027-01-01). A chat's first body there takes
  0.5 ms longer than before. Below 128 KiB, about 30,000 tokens, nothing is kept: it would save less than 1 ms. Past 10,000 brackets, which a chat with many
  tool calls reaches, the check for deep nesting walks the whole text and takes 22 ms of its own at 1.7 MB; the new end alone stays below that.
* **Replace a captured `torch.zeros` by a copy.** Adopted with other small changes ([recipe][r-dec21]), but it gives
  no measurable gain by itself. A node trace showed 99 to 118 us without work after the memset at one stream. An
  earlier test without tracing gave [the same round
  time](../records/deepseek-v41-v100-diary.md#prompt-reserve-per-etp-degree-after-a-chunked-score-2026-12-08) with and
  without it. Do not chase this gap again.

### Which chats stay in host memory

**Adopted on 2026-12-31: older copies first, then the fewest tokens per idle second**
([the order](../components/deepseek-v41-prefix-cache.md#what-leaves-host-memory-first)). Before, a copy's value was its tokens times its
reuse count, halved every 1,800 s. Long chats that paused for some minutes were lost and computed again.

**These numbers are replays, not a server.** The product's own cache code ran on a CPU, without a GPU, through stored request logs (times and
sizes, no text), with a host tier of 16 GiB a GPU unless said otherwise. *Lost* tokens were in the cache before and are computed again. Two
replays that differ by 1% of the GPUs' pages can differ by a million lost tokens, so small differences mean nothing.

| A busy day of agents and long chats | Old order | Idle retention, one hour | New order |
|---|---|---|---|
| lost tokens, mean of seven sizes of the GPUs' pages | 13.2M | 4.1M | 3.2M |
| lost tokens, 165,084 pages | 11.05M | 3.12M | 2.29M |
| chats above 100K tokens lost, 165,084 pages | 24 | 2 | 1 |
| copied to host memory, 165,084 pages | 772 GB | 608 GB | 565 GB |
| lost tokens, host tier of 6 GiB a GPU | 25.8M | 10.6M | 6.1M |
| lost tokens, a log of several other days | 4.45M | 1.90M | 1.28M |

Three quiet logs hardly changed. The simulator `tools/prefix_retention_sim.py` was used for a chat of 644,000 tokens that pauses for one or two hours
beside a steady stream of short chats (four runs). With three questions a short chat, the old order computed 79.2M tokens again in all and the new one 0. Idle
retention lost the long chat in all four runs, also with one question a short chat.

A second replay of the busy day, with its own reader of the log, links between chats and memory reservations (165,084 pages), gives the same picture:
16.0M lost tokens in the old order, 5.3M with idle retention and 2.9M in the new order; 33, 11 and 3 chats above 100K tokens. On the log of several days it
gives less than the first one: 2.6M, 2.5M and 1.4M (161,045 pages).

What each part gives, lost tokens on the busy day with 165,084 pages (the first replay):

| Order | Lost |
|---|---|
| old order | 11.05M |
| old order, but only copies inside the run that comes free are dropped | 13.31M |
| tokens per idle second alone | 6.29M |
| older copies first, then the old value | 4.89M |
| older copies first, then tokens per idle second | 3.70M |
| the same, and only copies inside the run | 2.80M |
| **the same, and copies of chats that are on the GPUs second** | **2.29M** |

**Rejected:**

* **Idle retention** (`--prefix-host-retain`, a window in which a chat's newest copy is kept; it was never in a release). The new order is better in
  every busy replay and needs no window to choose. A spill that found only retained copies was skipped, so a stream of short chats could keep a long one out.
* **Least recently used first, behind the older copies**: 4.30M. With chats that never went on aged 16 times as fast: 2.84M. Both let a stream of short
  chats push out a long one.
* **A half-life of 600 s**: 5.57M. **Tokens per idle second squared**: 3.25M. **A chat's worth capped at 128K tokens**: 5.44M.
* **Never write a copy while its chat is on the GPUs**: 3.97M.
* **Other rules for the older copies** (second replay; 2.9M and 2.8M in the new order with 165,084 and 161,045 pages). Older copies outside the run go too:
  8.7M and 8.0M. A copy counts as older only if the longer one keeps a point in its upper half: 5.1M. Copies without such a point go behind the other older
  ones: 2.9M and 2.6M; behind the partial ones: 2.8M and 2.8M. The last two are within the noise, so the simpler rule stays.
* **A pin that holds only the copies with the pinned chat's longest point**: 2.8M and 3.1M, also within the noise.
* **Half the worth for a chat that never went on.** Beside a stream of large one-shot prompts (simulator, 8 GiB a GPU, a quarter of the GPUs' pages, four
  runs) other chats lose 0.6M tokens instead of 13.5M (old order: 20.4M). But a long chat asked only once stays up to half as long
  beside short ones, and the stored days gain nothing (3.0M and 3.0M on the busy day, 1.7M instead of 1.4M on the several-day log).

**On a server** (2027-01-01, one run of each order). Two chats of about 150,000 tokens, one asked once and one twice, paused with a host tier of 2 GiB a GPU, an eighth of the usual one.
Meanwhile 40 short chats of 12,000 tokens took 24 turns each and passed through the tier (5.1 times its size in the old order, 3.7 in the new one). Then both long chats asked again:

| | Old order | New order |
|---|---|---|
| tokens computed again, asked once / twice | 151,287 / 159,239 (all) | 0 / 0 |
| first token, asked once / twice | 14.4 / 15.6 s | 0.68 / 0.71 s |
| tokens of the short chats computed again | 14,151 | 0 |
| copies skipped for want of space | 24 | 0 |

**Unproven:** how often a real day brings such a pause; only the replays speak to that. The [limits of the order](../components/deepseek-v41-prefix-cache.md#limits-of-the-order) say when a chat is still
lost.

## Memory

* **Adopted: only one form of the experts' down weights for decode** (`a12efcdd`). KV pool 137,692 to 166,836 pages,
  together with the rest of that release.
* **Adopted: verify graphs share buffers.** 60 captured forwards take 456 MiB.
* **Adopted: the allowance for those graphs follows what they take** (2026-12-30, ETP4). It was 1,336 MiB for the built-in table and is
  880; the graphs without drafts went from 800 to 548. With the 120 MiB of the classes above, the KV pool grew from 156,795 to 170,365
  pages (+8.7%). The worst case, run twice (two new prompts of 1,040,000 tokens, two replies, four images, rerank pairs of 38,000 tokens), left at
  least 792 MiB free on every GPU; the floor is 512.

## Embedding model and reranker

* **Adopted: FP16 weights with FP32 sums** for EmbeddingGemma 2 and Qwen3-Reranker 0.6B. Compared on a CPU with the official FP32
  models: lowest similarity 0.999996, mean score change 0.00003. BF16, 8-bit and 4-bit weights were worse and have no faster
  arithmetic on a V100 ([table](../recipes/embedding-and-reranking.md#format)). Storing activations in FP16 too would be nearly
  as good (0.999837 at worst, for a sound), but the model's card warns of overflow and it saves nothing here.
* **Adopted: slices of 16 ms, at most a third of the time** (user decision), and a filling prompt's groups shorter by a slice.
  Beside DeepSeek-V4.1 on eight V100s constant traffic costs 11 to 23% of the reply speed at 4 to 16 replies, gaps stay under
  170 ms (p99), a prompt fills 20 to 24% more slowly ([numbers](../recipes/embedding-and-reranking.md#measured)).
* **Adopted: one kernel between two matrix products, and small sizes recorded** as CUDA graphs (`fused.py`, `recorded.py`). About 45 ms
  of every request did not depend on its length: launches. The kernels leave about 29 launches a layer instead of 115 for a text, 23
  instead of 76 for a rerank pair; a recorded pass is one launch. A short text went from 47 to 6 ms, 8,192 tokens from 124 to 70,
  seven rerank pairs from 60 to 37. Seven searches a second slow four replies by 4.1% (standard error 0.5) instead of about 10.
  The recordings take 78 MiB a GPU, 0.9% of the chats' pages: about 40 MiB for the first, 6 to 12 for each further size.
* **Which sizes are recorded.** 4 x 32 stays although 16 x 32 could take its place: two searches that wait together then cost 9.6 ms
  instead of 4.9, and the replies felt it. Rejected: rerank pairs (8 x 128 takes 17 ms, more than a slice, and the
  prompt alone fills most of 128 tokens; recorded in two parts it fits, for about 14 ms saved on tiny requests), 4 x 512 texts (18 ms,
  90 MiB).
* **Rejected for the sizes without a recording:** launching Triton's compiled kernels directly (3 of 32 ms), and sums cut into
  parts that fit the NVLink mailbox (a recorded 8 x 128 rerank pass 22 instead of 17 ms, 4 x 512 texts 25 instead of 18).
* **Code loaded before the KV pool is sized** (kernels, libraries: 174 MiB measured without the main model) is counted in the prompt reserve, which covers it when it loads
  later. Without that the pool lost twice as much as the recordings take.
* **Adopted: texts packed end to end into bins of rows, and the start that a rerank request's pairs share computed once a bin** (2026-12-30).
  No padding, and one recording serves any mix of lengths with its number of rows. Rerank requests -11 to -19%, bulk embeddings -20 to -23%.
* **Adopted: FP16 sums across the GPUs.** -13% for a pass of 2,048 rows. The largest value seen stays below FP16's limit, by 8 times
  for the reranker and by 50 for the embedding model.
* **Unproven, not adopted:** the keys and values of the reranker's fixed prompt start kept for good (about 0.3% of the replies' speed at
  7 searches a second).
* **Adopted: a batch is chosen with a look at what it leaves** (2026-12-31). The pass with the most tokens a millisecond ran first, whatever
  the rest then cost: eight documents took two passes and 58 ms beside two replies, now one and 31 ms. A request's inputs run longest first, and a pass
  takes each that still fits. Over 39 request sizes the GPU time fell by 12%, the latency by 8% alone and 16% beside two
  replies. Among requests of 2 to 20 texts of 200 to 1,000 tokens the average fell by 11% in a simulation, but 3% of them cost over 2% more, as one
  measured request did (3 to 5%).
  Rejected: shortest first, the order of arrival, and planning all passes ahead (1% less for one caller, up to 2% more for several).
* **Adopted: small requests overtake a long pass between its slices** (2026-12-31). Beside two replies and constant indexing a search took
  195 ms, now 52, seven documents to rerank 158 ms, now 64. Indexing is 8 to 10% slower beside seven searches a second and unchanged without;
  the replies' rounds are 0.4% longer, less than the runs differ.
* **Fixed: one slow moment ruled out the passes launched layer by layer until the next start.** Only the recorded passes were tried again after a slow measurement.
  Long lists then ran in passes of 2,048 rows instead of 8,192: 5.3 lists of 100 texts a second instead of 6.3, beside two replies 1.6 instead of 2.0.
  A first form pulled every pass's measured time back to the one of startup, the faster ones too, and long texts took four passes instead of two (63.6
  against 56.6 ms): only a pass that was slow recovers now.
* **Rejected: one slice ahead of the running one instead of two** while nobody replies. Searches and new prompts waited as long
  (59.3 against 60.5 ms and 128 against 134, within the runs' differences), and indexing beside searches was 1.1% slower.
* **Ruled out: recordings of 384, 768 and 1,536 rows.** At most 17% of a pass for requests that land in those ranges, for about 60 MiB, 0.7% of the
  chats' pages; a search gains nothing.
* **Adopted: a request's texts are tokenized in one call** (2026-12-31). One call a text took 41 ms for 100 texts of 250 tokens, before anything was queued,
  with the GPUs idle; now 6. The vectors' text takes 1.6 ms a hundred instead of 4. 100 texts of 1,000 characters: 301 to 263 ms. Earlier tests had
  sent token ids and so never showed it: measure with requests as clients send them. A first form tokenized everything before any length
  check, and a query of a million characters with 100 documents took 2.3 GB; a call now gets about a million characters.
* **Adopted: lanes of several widths for long batches** (2026-12-31). Lanes were 512 tokens wide or as wide as the longest input, so that texts of 280 tokens filled
  54% of them, and every batch was priced like the slowest shape. 8,192 rows take 43, 45, 47, 50 and 54 ms in lanes of 512, 1,024, 2,048, 4,096 and 8,192
  tokens (embedding), 62, 66, 73, 83 and 109 ms (rerank). Beside two and four replies a fixed job of 2,400 texts ends 25% sooner, the replies get 4.3%
  more rounds in the same time, and 20 long documents to rerank during indexing take 605 instead of 910 ms. While the job runs a round is up to 3% longer.
* **Rejected: embedding batches of 16,384 rows.** They take 12% less time than two of 8,192, and an indexing job ends 5 to 11% sooner. But what waits behind
  one waits longer: long reranks 17 to 24%. Only while no rerank waits: a search during indexing with nobody replying still took 54 ms instead of 35,
  seven documents to rerank 74 instead of 40.
* **Ruled out: recordings of 8,192 rows** (46 to 48 ms against 43 to 47 launched layer by layer; rerank 67 to 73 against 62 to 73). Of 4,096 rows
  the embedding model would gain 23% in that range for 40 to 90 MiB, the reranker nothing: not adopted.
* **Ruled out by bounds, not built: cheaper sums over the GPUs.** They are 32% of a long embedding batch and 39% of a rerank batch. An own sum could save half of
  that at best; two halves of a batch by turns are bound by the launches; two groups of four GPUs need the weights twice, 2.4% of the chats' pages.
* **Fixed, not of these models:** the first long prompt after a start paused the replies beside it once, for 0.4 to 0.7 s, because the
  kernels of a full 8,192-row chunk were loaded then. Startup runs such chunks now; the worst gap of that first prompt is 168 ms.

## What is left, in one list

None of these is worth building for speed today: the bounds come from measurements. They are here for another workload or other hardware.

| Lead | Bound | First step |
|---|---|---|
| split a prompt chunk's rows over the GPUs from about 200 rows instead of 576 | at most 0.45% of the GPUs' time in live traffic (2026-12-31), other output | first tokens at 200 to 600 new tokens, and the loss |
| one more verify class at 131,072 positions for one stream | at most 0.3% from 65,536 to about 100,000 tokens | both classes in one server, by turns |
| Engram rows read ahead on a second stream | at most 1.2% of a full chunk, 0.3% of the GPUs' time | both tables' eighths at the chunk's start |
| abort of the one-launch indexer on hardware | safety, not speed | a test that aborts a running launch |

[r-hier]: ../records/deepseek-v41-v100-diary.md#hierarchical-decode-sums-2026-12-21
[r-bulk]: ../records/deepseek-v41-v100-diary.md#bulk-variant-for-41-64-rows
[r-add]: ../records/deepseek-v41-v100-diary.md#fused-moe-partial-add
[r-v3]: ../records/deepseek-v41-v100-diary.md#v3-mhc-transition-through-64-rows
[r-dec21]: ../records/deepseek-v41-v100-diary.md#decode-launch-and-dense-kernel-reductions-2026-12-21
[r-scores]: ../records/deepseek-v41-v100-diary.md#index-scores-on-the-tensor-cores-2026-12-21
[r-scan]: ../recipes/deepseek-v41-v100.md#prompt-index-scans-at-long-context
[r-table]: ../recipes/deepseek-v41-v100.md#experimental-dspark-at-native-context
[r-beside]: ../records/deepseek-v41-v100-diary.md#drafting-beside-a-long-prompt-2026-12-22
[r-rows]: ../records/deepseek-v41-v100-diary.md#rows-by-confidence-2026-12-22
[r-long]: ../records/deepseek-v41-v100-diary.md#longer-copies-and-smaller-rounds-2026-12-31
[r-one]: ../records/deepseek-v41-v100-diary.md#one-launch-per-stage-of-a-decode-layer-2026-12-22
[r-full]: ../records/deepseek-v41-v100-diary.md#fuller-launches-and-masks-beside-the-forward-2026-12-23
[r-light]: ../records/deepseek-v41-v100-diary.md#lighter-ordering-and-wider-gathers-2026-12-23
[r-planes]: ../records/deepseek-v41-v100-diary.md#expert-weights-in-the-order-the-gpu-reads-them-2026-12-23
[r-copies]: ../records/deepseek-v41-v100-diary.md#a-second-copy-of-the-busiest-experts-2026-12-23
[r-indexer]: ../records/deepseek-v41-v100-diary.md#the-decode-indexer-in-one-launch-2026-12-23
[r-l2]: ../records/deepseek-v41-v100-diary.md#less-left-in-the-l2-cache-2026-12-24
[r-apart]: ../records/deepseek-v41-v100-diary.md#attention-in-separate-launches-again-2026-12-24
[r-prompt]: ../records/deepseek-v41-v100-diary.md#prompt-rows-of-the-decoder-layers-2026-12-24
[r-soft]: ../records/deepseek-v41-v100-diary.md#the-routers-softplus-2026-12-24
[r-class]: ../records/deepseek-v41-v100-diary.md#verify-graphs-per-index-class-2026-12-04
[r-window]: ../recipes/deepseek-v41-v100.md#the-sliding-windows-rows
[r-place]: ../recipes/deepseek-v41-v100.md#routed-expert-placement
[r-runs]: ../recipes/deepseek-v41-v100.md#what-runs
