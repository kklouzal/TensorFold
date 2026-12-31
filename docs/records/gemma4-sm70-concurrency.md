# Gemma 4 on eight V100s: up to 32 requests at once

Design, memory budget and tests of `--parallel 1` to `32` for the 26B-A4B lane on eight V100-SXM2 32 GB, November and December
2026. Outcome: adopted, it was the production server until 2026-12-20; the lane is paused since. How to start it: [Gemma 4
recipe](../recipes/gemma-4.md#eight-v100s-tp8etp4).

The eight-V100 Gemma 4 26B-A4B provider (`src/providerone/families/gemma4/sm70/`) serves up to 32 requests at once.
This note records the design, the memory budget, numerical contracts and validation status. Measurements are
listed with their source, image and configuration; anything not listed is unmeasured.

## Scheduling

Rank 0 runs the shared CUDA `Scheduler` (`providerone/cuda/scheduler.py`, also used by the Qwen CUDA engines):
the admission queue, background priority, cancellation of waiting/filling requests, and per-request token
delivery on the request's own thread. The provider's `Decoder` (`engine.py`) implements its decoder interface.
Each scheduler round is pipelined:

1. wait for the batched decode round in flight (one CUDA event wait that releases the GIL, so the requests'
   own threads detokenize and stream while the GPU runs) and decide each stream's tokens. Rank 0 reads the round's
   compact packet, proposals and device draws from pinned host copies queued behind the round (since 2026-12-09),
   not with a synchronous copy that also waited for the prompt group launched after it;
2. launch the next batched decode round at once for every stream that continues. Run-ahead (since 2026-12-09, as
   DeepSeek V4.1): when the round in flight can only continue unchanged, its successor is
   launched *before* step 1's wait, staged on the GPUs from the round's own outputs (`OP_AHEAD`,
   `graphs.Shape.advance`: each row's token by the host's greedy rule or the stream's device draw, the DFlash
   accepted count, the next anchor and positions, in one Triton program, `graphs._advance`, since 2026-12-20; about
   25 small torch kernels before), so the GPUs do not idle while rank 0 decides, delivers and
   stages. It applies when the same streams decode (none ended, joined or yielded since the launch), each decided on
   the GPU (greedy, or a device draw: no grammar, penalties, probabilities, forced reply or complete rows), each with
   more reply tokens left than its rows this round, no plain serial round of up to 16 rows (those gather complete
   rows), no last prompt chunk finishing, and the drafting mode unchanged. Rank 0 then fills the successor's
   positions and anchors from its own decision and checks them against the ones staged on the GPUs when it collects
   the successor; a difference stops the server (fail closed) instead of a reply leaving its serial chain. A stream
   that ends on an end token (or is stopped or yielded) meanwhile wastes the successor's rows: at most 2 x block - 2
   rows past its reply, inside its reserved capacity and short of the ring margin a kept reply point needs. Replies
   are unchanged (CPU trace rig: every row the device runs is on its stream's serial chain; live, 26 probes and 16
   token digests identical). Measured alone (on 05cfd715, 2+2 sessions): C1 decode +2.2-2.5%, aggregate decode tail
   +1.6%, no cell regressed;
3. while it runs, deliver the decided tokens and issue the next prompt chunk. Prompts fill round-robin (each
   waiting prompt's next fixed `--prefill-rows` chunk in turn, default 1,024 rows, a multiple of 256 up to 1,024;
   foreground first). Chunk boundaries are fixed per prompt, so a prompt's arithmetic never
   depends on load. Concurrent prompts finish together and their decode batches stay full, and every prompt
   chunk is followed by one batched decode round. A prompt's last chunk is read in the next round, after that
   round's decided tokens are delivered (since 2026-12-09, as DeepSeek V4.1): reading its logits waits for the
   chunk, which runs behind the batch just decided, so a decoding stream's tokens no longer wait for the chunk's last
   layer group as well (two groups and a round). That round then launches its batch with the new stream. It is the
   batch the earlier read launched: same streams and order, same rows, and the ranks run the same operations in the
   same order, so no value or token changes (a fake-engine trace of 115 operations over ten requests is identical to
   the previous code's, `tests/test_gemma4_sm70_rounds.py`). The decode-gap effect is not measured on the V100s yet.
4. while any stream decodes, a chunk runs in layer groups instead, one group per round, so the decode rounds
   ride inside the prompt pass: a decoding stream waits for one group plus its round instead of the whole chunk
   (decode stall during prefill). Groups are cut at layer boundaries by per-layer costs of measured chunks (CUDA
   events; each launched chunk's events queue until they complete and are then read, oldest first, never waiting:
   until 2026-12-09 a chunk still running when the next was planned, every chunk run whole under load, was dropped and
   the groups kept an older or the startup cost). Since 2026-12-09 the costs come from DeepSeek V4.1's two-anchor
   model (`providerone.cuda.geometry.UnitCosts`: a small and a large measured chunk, the startup warm-up first; linear
   between them, bounded beyond), not from the latest chunk's per-row cost scaled by the rows, which made a full chunk
   after a short resumed suffix look several times its cost and cut it into too many groups; a tail of at most 16 rows
   is always one group (it runs whole). Live run L18 (8x V100 TP8, 2 streams decoding, against image 05cfd715): after
   a burst of 29-118-row prompts the next 1,024-row chunk ran in 2 groups instead of 5; time to first token and
   prefill were equal or better (32K: 7.58 s against 7.84 s), gap p99 at most 150 ms, replies identical. The startup
   anchor is timed on a second 1,024-row warm-up forward (`Gemma4SM70Engine._warm_prompt`; the prompt transient is still
   measured around the first): in L18 it was the process's first prompt forward, inflated by first-use costs, and the
   first long prompt after startup ran in 29 groups, one per layer. L19 (8x V100 TP8, f729c3b5 against b1be3bbb): no
   measurable startup cost, KV budget unchanged; the first 34K prompt after startup ran its first chunk in 2 groups
   (base 15), TTFT 8.27 s against 8.38 s, gap p99 150.6 ms against 154.3 ms, replies identical. Groups are sized so that a group plus the recent decode
   round (its own GPU time) is at most about 160 ms (`Decoder.GAP_MS`, 175 ms until 2026-12-05; groups are added until none exceeds it, since a long-context
   full-attention layer is large). Measured with 7 decoding streams: gap p99 180 ms for 30K and 64K prompts
   (budget 200; before: 371 ms at 30K). The chunk's kernels, rows and boundaries do not change, so its arithmetic is bitwise the
   same for any grouping (the prompt's residual stream and drafter taps live in prompt-only scratch between
   groups). A paused chunk continues before any other prompt; a request that leaves mid-chunk drops it on every
   rank (its rows at or past the chunk start are rewritten before any read).

Requests without penalties draft with DFlash, greedy and sampled alike. Every verify row is sampled
from the target distribution by the request's own position-keyed sampler (`providerone.cuda.sampling.sample_rows`)
and a proposal survives only when it equals the token sampled at its row (`engine.draft_acceptance.accepted_prefix`).
Each emitted token is therefore exactly the token a serial step would have sampled at that position, so a sampled
reply is the serial reply (rejection sampling with a point-mass proposal: acceptance is the target probability of
the proposal) and drafted and `"draft": false` replies are equal. Latency-bound batches (padded
verify rows within one 16-row tile) always draft, as the C1 engine does. Wider batches compare the measured
cost of a DFlash round and of a serial step at that batch size, scaled by the observed tokens per round, and
re-probe DFlash every 32 serial rounds. Each group's cost is its own GPU time between CUDA events (since 2026-12-09,
as DeepSeek V4.1): it was the host time from the group's launch to its collection, which also
counted the prompt layer group queued ahead of it during fills. While a prompt fills long (a chunk paused across
rounds, or more than `--prefill-rows` rows left) and at least two requests are admitted (decoding and filling;
`PROVIDERONE_GEMMA_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH`, 1-32, overrides the two), drafting requests take serial rounds
that keep the drafter's taps (DeepSeek V4.1's fill bypass, since 2026-12-09): the cheaper round
leaves the prompt's layer groups more of the decode gap. `/stats` `dflash` reports `fill_bypass_width` and
`bypass_rounds` (`bypass_width` is null: Gemma has no steady bypass). Output does not depend on these choices.
Run-ahead, the GPU-timed costs and the fill bypass together (P2H, 2026-12-09: 8x V100 TP8, `--parallel 32`, image
of c72119be against c7a029e8, 10-cell greedy matrix C1/8/16/24/32 x 4K/16K, 512 tokens, 2+2 sessions A B B A):
aggregate decode tail +3.6% (95% interval 1.015-1.057), decode median +2.6% (1.012-1.041), prefill +0.8%
(1.002-1.015), C1 decode +2.1-2.4%, no cell regressed; with 7 requests decoding, a 16K newcomer's time to first
token 3.96 -> 3.67 s and the decoding streams' delivery gap p99 137.2 -> 132.3 ms. The screens behind each: the
fill bypass alone, C2/4/8 16K newcomers decode +2.4%, TTFT 3.92 -> 3.71 s; GPU-timed costs, C8-C32 prefill +3.1%
(serial rounds chosen more often at 4K C16-C32), C32 16K gap p99 185 -> 155 ms. A DFlash round's verify rows
depend on its batch bucket (since 2026-12-09, as DeepSeek V4.1's per-width DSpark depth): buckets of 8 or more
requests verify at most 2 rows per request, buckets of 3 to 6 at most 3 (since 2026-12-19), narrower ones
`--draft-rows` (`PROVIDERONE_GEMMA_EXPERIMENT_DRAFT_ROWS="r1,r2,..."`: the rows of a bucket of 1, 2, ... requests, the last for every
wider one, each 2 to `--draft-rows`). A bucket of 8 at 2 rows fills one 16-row tile, so it always drafts; the
measured tokens per round are kept per row count. Capacity, drafter rings and snapshots stay sized by `--draft-rows`.
Adaptive depth (since 2026-12-19): a bucket of 4 or more verify rows also has shallower rounds of every depth from 3 rows
(each its own captured graph shape, `MODE_DEPTH + r`); each round `Decoder._depth` takes the depth with the most
expected tokens per GPU-timed ms (the deeper on a tie), summing each drafting request's 1 + a + ... + a^(n-1) with a its recent draft acceptance (kept over kept
plus rejected drafts, decayed 0.9 per round from a prior of 2 kept to 1 rejected). A bucket's depth costs are its
startup calibration (position 0) scaled together by whichever depth its rounds time, so an untaken depth does not stay
at its cheaper calibrated cost as the context grows, while the depths' cost ratios stay the calibrated ones. A batch
that could run ahead (`_can_run_ahead`) keeps its depth unless another one still wins after paying the host decision a
round without run-ahead exposes (`decide_ms`, an EMA of the decode collection's host time). `--draft-rows` is the deepest
round (with the default 6, buckets of 1 or 2 requests choose 3 to 6 rows, buckets of 3 to 6 keep 3 and buckets of 8
or more keep 2; with `--draft-rows 3` no bucket adapts). D11 (2026-12-19, sampled, A B B A against 3 rows everywhere):
adaptive 3/4 rows decoded C1 +4.2% and C2 +6.9% but C4 -0.5% and C6 -2.8% (still C4 -1.3% and C6 -1.9% with the
scaled costs and the hysteresis below), and adaptive 2/3 at C1 0.997; static 6
and 8 rows at C1 lifted code and math 11-23% but cost story 21-30%. D11b (default 6 against 4, 2026-12-19, 8x V100 TP8 at 200 W, `--parallel 32`, prod flags, image of 2659afe1
against f9611a98, sampled defaults, 512 tokens): C1 (6 cases x 2 seeds, two sessions against three) +3.3%/+3.2%, C2
+5.3%/+5.3%, C3 1.000/0.998, C4 +0.5%/+0.5% (A B B A), all replies identical; greedy matrix C1 4K 1.002
(0.999-1.004), 16K 0.997 (0.980-1.014); KV 20.41 -> 20.37 GiB per rank, startup unchanged (47-48 s). Without the
scaled costs and the hysteresis the matrix C1 4K cell regressed 1.8%. Per-position acceptance at static 8 rows (C1)
is flat or rising with depth (code about 0.83 at every position).
Lookup rounds (prompt lookup, since 2026-12-19): buckets whose rounds fit one 16-row tile (1 request: 8 or 16 rows, 2
requests: 8) also hold lookup shapes (`MODE_LOOKUP + r`, `LOOKUP_ROWS`): each request's anchor and r - 1 host-staged
copy proposals (`lookup.CopyLookup`: the tokens after the most recent earlier occurrence of its last 5 tokens in its
prompt and reply; media prompts use their token ids), verified like a DFlash round (device draws, grammar rows, the
drafter taps appended) with no drafter proposals. A request's copy acceptance c (decayed kept/rejected counts, prior 1:1)
is learned at every collected round, DFlash and run-ahead ones included, from the proposal at that round's anchor; a
lookup round expects 1 + c + ... + c^L tokens a request (L its staged proposals) and `Decoder._depth` takes it only when
it beats every DFlash depth in total and leaves every request of the round at least its DFlash pace (a copy request
beside a story one otherwise doubled its own speed and slowed the pair 2-5%). Lookup and DFlash round
costs share the bucket's scale, moved by whichever round is timed. A run-ahead never continues a lookup round, and a
run-ahead check counts only the proposals the round in flight leaves after its expected tokens. A request's proposal is
made behind each launch (or at a run-ahead collection), so a round's choice counts one made at an earlier anchor as
full and pays for current proposals before its launch only when a lookup round wins with them. A 16-row segment attends in two 8-row parts of one tile each (`Layout`
`split`): the unsplit tiling (256-key chunks) differed from serial scores by up to 1e-3 and changed a screened reply,
while a single-GPU check of the native kernel (D512 linear and D256 ring caches) gives the split rows bitwise equal to
16 serial rows. D4 (8x V100 TP8 at 200 W, `--parallel 32`, prod flags, image of 0601fcae against 5e93500d, A B B A,
sampled defaults, 512 tokens): C1 over 8 cases x 2 seeds (the 6 above, a class rename that outputs a 9,000-character
module, a review quoting it) geomean 1.106/1.107, the rename 428 -> 982 tok/s (x2.29), the other 7 cases 0.984-1.011;
C2 1.002; two concurrent renames 635 -> 1050 tok/s, a rename beside a story 1.00 (before the pace rule 0.976-0.982);
greedy matrix C1 and C8 at 4K/16K no established change; all replies identical. 16 rows against 8 only: the rename
x2.24 against x1.75. 097e9d69 measured C1 geomean 1.105/1.109 against three prod sessions (the rename x2.27/x2.32),
greedy matrix C1 4K 0.998 and 16K 1.010, and the strict tool case 0.988/0.977 (six traced seeds 0.994: more host
decision a round, exposed where no run-ahead hides it). The final 4ea9d632 makes proposals behind the launch and trims
the GPU work between rounds (an nsys profile of C1 sampled rounds: 392 -> 286 us between graph replays): the
one-program run-ahead staging, device draws over a prefix of a shape's segments read views of its rows (no index
upload or copy; checks that are the whole compact packet land once), and the top-k keep computes its weights
lane-parallel. Measured (same setup, image of 4ea9d632 against 5e93500d, A B B A): C1 geomean 1.115/1.121 (the
rename x2.27/x2.32, story, code and math +0.9-1.5%, the strict tool case 1.001/1.004 and over six seeds 1.002/1.000),
C2 +1.4%/+1.2%, greedy matrix C1 and C8 at 4K/16K no established change, all replies identical; KV 20.37 -> 20.35 GiB
per rank, startup unchanged (46-48 s).
Native top-k draw (2026-12-20, 8x V100 TP8 at 200 W, `--parallel 32`, prod flags, sampled defaults, 512 tokens,
A B B A): the per-rank `torch.topk` and the Triton keep/draw programs (about 113 + 95 us a round) became the native
select and merge (25 + 24 us); between graph replays 286 -> 139 us at C1. Image of fcb77a5e against 36a9fa4e: C1
(8 cases x 2 seeds) geomean +2.2%/+1.7% (every case at least 1.002), the strict tool case over six seeds
+1.9%/+1.4%, C2 +1.3-1.7%, all replies identical. Round glue (image of dcc9f1e0, on it, against fcb77a5e, same
setup plus the greedy matrix C1/C8 at 4K/16K): the DFlash drafter's rank sum, residual and RMS norm in one kernel
(`residual_rms`) and its SiLU product in one (`silu_mul`); the target's and drafter's per-shard maxima in one kernel
each (`row_packet`) and the drafter's verify ids in one (`draft_verify`); `qkv_prep` stores K and V in separate
blocks; linear-cache attention stops at the first chunk past every query; draw policies upload once per distinct
words and run-ahead positions read the device starts. C1 geomean +3.3%/+3.6% (the code edit 0.991/1.017, its rounds mostly lookup rounds; every other case +2.5% or
more), the
strict tool case +4.0%/+4.0%, C2 +3.1-3.5%, greedy matrix decode median +3.0% (1.020-1.041) and tail +2.8%
(1.025-1.031; C8 16K tail a gain, no cell regressed), prefill 0.992 (0.975-1.010, no established change), greedy
trajectories identical (draft acceptance moves only within noise: the drafter's arithmetic changed, the target's
did not), all sampled replies identical; KV 20.35 -> 20.38 GiB per rank, startup unchanged (47-49 s).
Merge and GEMV trims (image of 050a60bc against 1e80e2aa, same setup, A B B A): `attn_merge` folds only the splits that hold keys (a decode row's linear cache leaves most of them empty; bitwise), `merge_draw` selects by rank counts, `row_packet` reads float4 rows, and the drafter's INT8 GEMV (`i8_rows`) converts bytes with an exact bit trick in 128-thread blocks (bitwise). C1 geomean +4.1%/+3.9% (every case +1.6% or more), the strict tool case +4.3%/+3.8%, C2 +3.3%, greedy matrix decode median +3.5% (1.034-1.037) and tail +3.7% (1.033-1.040), ms/round at C1 7.41 -> 7.00 (4K) and 8.11 -> 7.53 (16K), no cell regressed, prefill 0.995 (0.985-1.005, no established change), greedy trajectories and all sampled replies identical; KV 20.38 GiB per rank and startup (47-49 s) unchanged.
GEMV tile selection (image of 61539546 against d3f2ff15, same setup, A B B A; the review commits after it keep every launched kernel's SASS identical): few-row W4 calls take 2 outputs per subgroup in one-row tiles, the drafter's INT8 matrices 4 outputs in one-row tiles at 2-12 rows, six-row BF16 head calls one 8-row tile (all bitwise). C1 geomean +2.3%/+2.5%, the strict tool case +4.4%/+4.8%, C2 +2.4%, greedy matrix C1 decode +4.7% (4K, 1.035-1.059) and +5.0% (16K, 1.048-1.053), ms/round at C1 7.00 -> 6.62 (4K) and 7.55 -> 7.17 (16K), C8 unchanged (ms/round 0.994/0.996, uncertain), no cell regressed, prefill 1.000 (0.984-1.016, no established change), greedy trajectories and all sampled replies identical.
Attention load pipelining (image of 4c6e5d86's attention on 61539546 against 61539546, same setup, A B B A plus a reference window; the review commit after it keeps the SASS identical): `attn_split` over quantized full-attention caches issues a key tile's K loads for all four 128-value groups, and four key tiles' V loads, before converting the first (`PIPE`, 255 registers); one-tile launches (one decode stream's rows) load group by group (151-153 registers: the pipelined one-tile kernel took 57.9 us against 41.3 us in production, nsys). FP16 QK fragments unroll fully at D <= 256 and ring chunks keep their key positions in shared memory for the softmax mask. Same conversions and MMAs in the same order (bitwise). Greedy matrix ms/round C8 17.23 -> 17.02 (4K) and 21.04 -> 19.70 (16K, decode tail +6.9%), C1 6.61 -> 6.56 (4K) and 7.16 -> 7.03 (16K), verdict superior, no cell regressed, prefill 1.029 (0.987-1.073, uncertain); C1 sampled geomean +0.6%/+0.9%, C2 0.991-0.996 (2 prompts, uncertain: two-stream launches take `PIPE`); greedy trajectories and all sampled replies identical.

Attention latency (image of a95b4941 against 3bf7334e, same setup, A B B A; the review commit after it keeps the SASS identical): `attn_split` keeps its output accumulators in registers across chunks (a chunk's rescale multiplies each fragment element by its row's alpha, the rows learned once through the accumulator fragment type), so the 16 x D FP32 shared-memory output and its per-chunk rescale/reload/store are gone: the 64-key D 512 quantized kernels take 41 KB instead of 74 KB of shared memory (two blocks per SM) and the pipelined `PIPE` variant is removed (every launch loads group by group, 159-161 registers, no spills). The first processed chunk starts its accumulators at zero; the grid is (tiles, splits) so every tile's live leading splits reach distinct SMs first; `attn_merge` keeps the live splits' l values in shared memory; `attn_tail`/`ffn_tail` issue every load up front (two norms share one barrier pass). Same conversions, MMAs, multiplies and sums in the same order (bitwise). Microbench (split + merge against 3bf7334e): ring 0.73-0.92x, full attention C1 0.90 (1.5K) to 0.66 (32K), C2-C8 0.63-0.89. Greedy matrix ms/round C1 6.57 -> 6.39 (4K) and 7.03 -> 6.66 (16K), C8 17.13 -> 16.51 (4K) and 19.78 -> 18.82 (16K), verdict superior, no cell regressed, prefill +1.1% (1.003-1.020, gain); C1 sampled geomean +2.7%/+2.8%, strict tool +1.9%/+1.7%, C2 +2.1-2.5%; greedy trajectories and all sampled replies identical.

RotorQuant codec barriers (image of 8ba04ff8 against e151d212, same setup, A B B A; the review commit 9594658f keeps the SASS of every affected translation unit identical): the eight-bit centroid and lifting tables move from `__constant__` to global memory (each lane reads a different entry, which the constant cache serializes), `reduce_group` finishes the last levels of its 128- and 64-value trees with warp shuffles after one shared-memory level (`__shfl_down_sync`, same operand order), and quaternion stages whose blocks fit one warp exchange values by `__shfl_sync` without shared memory or barriers (`qkv_prep` barriers 183 -> 87 in SASS). Bitwise. Microbench against e151d212 (cold, graph replay): `qkv_prep` rotorquant8-norm 0.727-0.784x at 3-40 rows and 0.534x at 512 rows, the four-bit format 0.90-0.95x; attention unchanged (0.98-1.0). Production profile (nsys, same workload): `qkv_prep` 228.0 -> 212.2 us and `attn_merge` 180.3 -> 176.6 us per round. End to end the gain is below the A/B resolution: greedy matrix ms/round C1 6.39 -> 6.36 (4K) and 6.67 -> 6.65 (16K), C8 16.55 -> 16.58 and 18.67 -> 18.67, verdict uncertain, no cell regressed, prefill 0.999 (0.984-1.015); C1 sampled 1.000/0.9995, strict tool +0.6%/+0.6%, C2 0.998-1.003; greedy trajectories and all sampled replies identical. GPU suites (gemma4 kernels/exact five/kv quant/draws, RotorQuant, family, paged attention): the same 815 passed and the same 206 failures as e151d212, all of them Triton environment errors of the test image.
G9D (2026-12-09, 8x V100 TP8, `--parallel 32`, image of fd854fca, the table against 3 rows at every width, 10-cell
greedy matrix, 2+2 sessions A B B A): aggregate decode +3.4% (1.007-1.062), tail +2.8% (1.015-1.041), median +2.7%
(1.016-1.038), prefill 0.998 (0.986-1.011); C32 16K decode +6.5%, median +8.2%; C1 unchanged; no cell regressed;
C8 16K newcomer TTFT 3.68 s both, gap p99 131.7 -> 130.5 ms; replies identical. The 1-rep screen behind it: 2 rows
against 3 everywhere, 16K C8-C32 decode +4-8%, C1 -10%; 4 rows lost from C8 up. Requests with penalties take one
row per round. A grammar request (since 2026-12-19) drafts: the grammar keeps the proposals some path can take
(`Constraint.window`) and each kept row is sampled under its path's mask (`Decoder._verify_rows`, as DeepSeek
V4.1's `decide_sampled`); measured (D1, 2026-12-19, C1 sampled): strict-tool code request +51-57% decode, other
requests unchanged, replies identical. While a grammar request's grammar is idle at a round's launch (thinking,
before a close or tool opener activates it: `Constraint.idle`), its rows are unconstrained, so it is decided on the
device like a request without one (its draw, or the compact greedy choice); a chain stops at the first row the grammar
then constrains (`Decoder._idle_rows`), whose token needs the mask. Grammar requests never run ahead. Plain serial
batches of up to 16 rows
gather complete vocabulary rows inside their CUDA graph, as the C1 engine did. Other batches exchange
per-shard maxima (value, index, NaN/+inf flag) and gather complete rows only for the requests that need them
(requests whose grammar is active, penalty and scored requests, `top_k` above 128). Other sampled requests draw on the device after the round
(`Gemma4SM70Engine._draw`, `providerone.cuda.device_sampling`): every rank keeps its shard and takes the same
all-gathers; top-k off uses the keyed nucleus draw (exact fixed-point masses, a radix-selected top-p boundary), and
`top_k` 1-128 merges the ranks' top-k score keys into the exact global top k, then one block per row repeats the
host's `choose_rows` arithmetic in its order (NumPy's pairwise sum, a sequential cumulative sum, min-p, the keyed
Gumbel argmax). The top-k draw is native SM70 CUDA (`cuda/sm70/topk_draw.cu`, since 2026-12-20): each rank takes its
shard's top K (K = min(the batch's widest k, shard)) by a segmented register radix select over 8,192-score segments
and a second select over the segments' keys, and `merge_draw` replays `choose_rows` over the all-gathered sets. The OP_BATCH frame carries each such stream's policy words; rank 0 reads the tokens and the rows'
NaN/+inf checks after the round's done event. Plain serial batches draw on rank 0 over the rows they gathered. Draws
equal the host sampler's except for a last-bit difference of the device's FP64 log/exp at a near tie.

Followers mirror the control frames (attach, detach, prompt chunk, batch, stop and the prefix-cache operations below) over the existing same-host
control pipes and run identical kernels and collectives.

DFlash rounds carry no pending state. The round's drafter block writes K/V at positions `start..start+block-1`.
The target then verifies those rows, and the drafter appends every verified row's taps at the same positions.
Rows beyond the accepted prefix are rewritten by the next block, which starts inside that range, before any
read. Serial steps of drafting requests also append their taps. A stream can therefore switch between DFlash
and serial rounds in any round.

Readings (since 2026-12-09, as DeepSeek V4.1; host bookkeeping only, no added device wait): every reply's
`providerone` block decomposes its time to first token into `fill_wait_s` (admitted to the decoder's first turn to its
prompt), `prefill_wall_s` (from there to its last chunk's end on the GPU), `first_token_s` and `prefill_device_s`
(the GPU time of its chunks), read from the same per-layer CUDA events that size the groups, once they completed.
`/stats` `dflash` counts DFlash rounds by batch width (`verify_rounds_by_active`) and, per width, the streams whose
first k drafts were accepted (`accepted_by_active`, k = 0 .. rows - 1), the evidence for per-width drafting choices;
`lookup_rounds` and `lookup_tokens` count the requests' lookup rounds and the tokens they decided, `lookup_breaks` the
run-ahead rounds ended to take a lookup round.

## Prompt-prefix reuse

`prefix.py` keeps prompt states and resumes later requests from the longest kept point that prefixes their prompt,
with Flash Next's retention policy (`families/qwen4_exp/cuda/prefixes.py`: resume in place, fork a copy into a free
slot or the slot a cold placement would evict, a block-hash lookup index, node values of tokens saved x decayed reuse x recency, a chain ladder of spare
points; [deepseek-v41-prefix-cache.md](../components/deepseek-v41-prefix-cache.md) describes the shared index and values). Every request without media and with
drafting allowed reuses, at any temperature: the sampler does not change prompt state. A `"draft": false` request
neither borrows nor keeps. Usage reports the reused tokens as `prompt_tokens_details.cached_tokens`; `/stats`
`prefix_cache` and the Prometheus `prefix_cache_*` families report entries, lookups and hits/tokens by tier.

- Points: prefill chunk boundaries (multiples of `--prefill-rows`, default 1,024) at or before the chat template's message starts
  (`cuda.markers.resume_points`: the second message, the last assistant start and the last other message) and
  before the prompt end; each prompt's exact end (with its last-row logits), kept as the point one token before the
  end (`prefixes`' convention) whose state is at the end, so an exact repeat computes no prompt row and a prompt
  continuing it resumes at the end; the reply-start boundary (`prefix.turn_marks`): a prompt ending in the
  generation prompt's thought-channel opener (`<|channel>thought\n`, or `<|channel>thought\n<channel|>` without
  thinking) also keeps the point before it; and a finished reply's end (prompt + reply less its unfed last token,
  `keep_reply`, kept after the reply is sent: `Decoder.retain_finished`) when the next request can render the reply
  back token for token. A request resumes at a kept point's state wherever it is (2026-12-09, port item 11; the
  rules are DeepSeek V4.1's, which subclasses this owner). Prefills are chunked at multiples of `--prefill-rows`; a
  resume between two boundaries first computes up to the next one. A request resumed at a boundary of a chain
  prefilled from position 0 computes exactly the chunks a cold prefill computes and replies bitwise like the cold
  request; one resumed at an exact end, a reply-start boundary or a reply end (and the points it keeps after it)
  differs from its cold prefill only in the reductions' rounding (accepted by the user 2026-12-09). Until then
  every resume started on a boundary and recomputed up to one chunk less one row (1,023 rows at the default).
- What the deployed templates render back (`tests/test_gemma4_sm70_resume_points.py`, checkpoint tokenizer, Harness
  -t4 template, an agent session of two tool steps and a new user turn): thinking off, each agent step resumes past
  the previous step's reply (T2 renders the empty channel back); thinking on, at the previous step's reply-start
  boundary, or its exact end when the client returns the reasoning (returned reasoning renders as
  `reasoning + '\n<channel|>'` while the server's reasoning text is the model's verbatim, so the reply end is never
  shared and is not kept); with the -20261208-t4 template (T5: reasoning rendered as generated, detected by a probe
  render, `prefix.renders_reasoning_verbatim`) a step whose client returns the reasoning resumes past the previous
  reply, and reply ends with reasoning are kept; a new user turn resumes at the first step's reply-start boundary (the turn's
  channels and returned reasoning are no longer rendered), or, thinking on without returned reasoning, at the last
  step's. A reply that ends its turn (`<turn|>`) is rendered without its channel by the next turn, so its end is not
  kept. Google's 4d7ae498 template renders an OpenAI tool step's text after its results, so its next step shares
  neither the reply-start boundary nor the end of a step that follows a tool result.
- Reply-start boundaries and reply ends need no extra forward: the rings hold `--prefill-rows` rows past their
  window (target ring = window + `--prefill-rows`; the drafter's likewise), so the rows below a point a few tokens
  before the prompt end, or one token before a reply's end (DFlash writes at most `--draft-rows` rows past it),
  are still there when it is snapshotted. A reply end needs the drafter's context of every reply row: only a
  drafting stream (whose rounds always append their taps) keeps one. A yielded background stream keeps its reply
  end for its continuation (`Scheduler._yield`).
- State of a point: full-attention caches are linear, so the rows below a point stay valid while later rows are
  rewritten before any read. Sliding-window rings are overwritten as a slot moves on, so the ring rows a point needs
  (its last window + 1 positions: 25 target layers and the drafter's sliding layers, 29.7 MB per rank) are copied
  out when the prefill reaches the point (before the next chunk). The drafter ring is 3,072 rows at the default (window 2,048 +
  one chunk) so a chunk never overwrites the window behind the prompt end. Every prompt row feeds the drafter, so a
  kept point serves later drafting requests.
- Slots: `--parallel` live streams plus slots for idle kept conversations (plus one padding slot); each slot's
  rings exist from startup. By default all slots' target rings take 1/16 of the device memory free after the
  weights (the smallest rank's count, at least `max(8, --parallel)` kept): 26 kept-conversation slots at
  `--parallel 8` on 32 GB V100s, 33 at `--parallel 1` (measured startup lines). A fork copies the full-cache rows below the point and restores the
  snapshot; a resume in place restores the snapshot. A slot whose capacity is too small grows by copying its rows.
- Memory: attached full caches and snapshots are charged to the KV budget. A request that needs room first releases
  free slots' caches, then evicts the least valuable idle chains; it waits only for memory live streams hold.
- Host tier (`--prefix-host-bytes`; on by default since 2026-11-19: 64 GiB across the ranks, at most a quarter of
  MemAvailable, the smallest rank's choice; `0` disables): points `prefixes` drops are copied (full-cache rows below the
  chain's longest point and every point's snapshot) into one pinned slab per rank allocated at startup, in
  contiguous runs of 2 MiB blocks (least valuable entries evicted first), and restored byte-exactly into a free
  slot when a prompt extends a host point by at least 64 tokens beyond its best VRAM point. An exact repeat whose
  end only the host tier holds follows the same rule (a next turn restored at the previous prompt's reply-start
  boundary resumes it in place, leaving that prompt's exact end in host RAM only): with a VRAM point fewer than 64
  tokens before its end it resumes there and recomputes those rows. Flash Next and DeepSeek V4.1 restore such an end
  from host RAM instead; on Gemma the restore copies the chain's full-cache rows (402 MiB/rank for a 29.5K-token
  conversation), which cost more (2026-12-09, 8xV100 TP8, that conversation's exact repeat after a restart with 8
  streams decoding: host exact end 0.107 s TTFT and a 69 ms longest decode stall, the VRAM reply-start point with 4
  rows recomputed 0.061 s and 22 ms, the same reply; short conversations on par). Copies are ordered on the device
  stream; nothing is written to disk (except
  `--kv-persist-dir`). Every point whose state is at its length (boundaries, reply-start boundaries, reply ends) and
  every exact end is spilled; an exact end serves exact repeats and prompts that continue it.

## Memory

Per rank, every slot (live, kept and padding) has FP16 sliding-window rings from startup, for every `--kv-dtype`:

- target: 25 layers × 2,048 rows (window 1,024 + one 1,024-row chunk) × 256 × FP16 × K/V = 50 MiB;
- drafter sliding layers: 4 × 3,072 rows (window 2,048 + one chunk) × 128 × FP16 × K/V + positions = 6.0 MiB (rings
  replace the earlier full-context linear caches). Both grow with `--prefill-rows`.

A stream's full-attention caches are allocated (zeroed) at admission with capacity
`min(context, prompt + max_tokens + block)` rounded to 256 rows, and freed when it finishes:

- target: 5 global layers × 512 × FP16 × K/V = 10,240 B per token (`--kv-dtype bf16`, the CLI default), or
  5 × 528 B × K/V = 5,280 B with `--kv-dtype rotorquant8-norm` (Q8: 512 one-byte codes plus four per-128 FP32
  scales per row; the Compose default), or 5 × 272 B × K/V = 2,720 B with `rotorquant-iso64-norm4-h64` (Q4);
- drafter full layer: 128 × FP16 × K/V = 512 B per token (FP16 for every format).

Total 10,752 B/token/rank FP16, 5,792 Q8, 3,232 Q4. Admission takes bytes from a ledger. Its budget is the smallest, over all ranks, of
free device memory after loading, warm-up and graph capture, minus the measured prompt-chunk transient and
1 GiB. A request that does not fit waits (`NoRoom`, held first in line) until a stream finishes. A request
larger than the whole budget is refused.

The ledger is reported as DeepSeek V4.1's (one shared implementation, `prefix.PrefixOwner.usage`, since 2026-12-09):
`/stats` `kv` gives it in tokens (`pool_tokens`; `reserved_tokens`: live requests' admitted capacity plus the
snapshots kept on their slots, which cannot be evicted until they finish; `prefix_cache_tokens`, `free_tokens`,
`available_tokens`, `max_request_tokens`, `context_tokens`), `totals.memory_waits` counts admissions refused for room,
and every reply carries `usage.kv`. `active_bytes`, `usage_ratio` and `free_tokens_estimate` now count those pinned
snapshots as reserved. `kv.memory.device_free_min_bytes` is rank 0's lowest free device memory after any prompt chunk
since startup (one host query per chunk): the prompt reserve no transient touched, the evidence the 1 GiB margin's
review needs.

Since 2026-12-08 the caching allocator uses growable (expandable) segments from the first device allocation, as
DeepSeek V4.1 does, so small persistent tensors no longer strand split segments outside the budget's free-memory
sample. A teacher-forced (scored) prompt chunk projects the head and scores its rows in blocks of at most 256 rows,
so the persistent logits scratch is 32 MiB per rank instead of 128 MiB at the default 1,024-row prompt chunk;
scores are bitwise those of one whole-chunk block. The resulting budget change is not measured yet;
the budget quoted below predates both.

| Per-stream tokens (prompt + output) | FP16 KV per stream (MiB, rank) | Q8 KV per stream | FP16 streams | Q8 streams |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 + 1,024 | 52 | 28 | 32 (445 by bytes) | 32 (826) |
| 16,384 + 1,024 | 178 | 96 | 32 (130) | 32 (243) |
| 32,768 + 1,024 | 346 | 187 | 32 (67) | 32 (125) |
| 65,536 + 4,096 | 714 | 385 | 32 | 32 (60) |
| 131,072 + 4,096 | 1,386 | 747 | 16 | 31 |
| 262,144 | 2,688 | 1,448 | 8 | 16 |

Stream counts are for the 22.82 GiB budget measured at startup with `--parallel 8`, the full 262,144-token
context and 26 kept-conversation slots (rings are allocated at startup, outside the budget; 32 is the stream
limit). The server prints its own budget and slot count at startup.

Only the full-attention caches are quantized. Quantizing the rings as well (measured, not adopted) would halve their
50 MiB/slot target share but decoded 1-10% slower at C1-C8 (3 runs vs 1, 2026-11-20): every token reads the
25 sliding layers' rings. Q8 vs FP16 on the same snapshot (`--parallel 8`, 3 draft rows, greedy, prefill/decode
tok/s change): C1 4K -2.5/-4.6%, 16K -5.6/-3.2%, 64K -16.1/-9.4%; C4 4K -3.0/-0.7%, 16K -5.4/-6.7%; C8 4K
-0.7/+0.3%, 16K -5.1/-6.8%. Teacher-forced corpus-v2 NLL vs FP16 (268 documents): prefill d +0.0046 nats, CI95
[-0.0063, +0.0145]; decode d -0.0015, CI95 [-0.0092, +0.0053] (no measured loss beyond noise; the format is an
accepted lossy contract). Prefix reuse under Q8 replies identically to a cold Q8 prefill (188 exact repeats).

## Image and video input (`--vision`, 2026-12-19, CPU-tested; live on the V100 production server)

Source: `families/gemma4/sm70/vision.py` (tower, identity, chunk rules), `engine.py` (`OP_TOWER`, `F_VISION`,
`Decoder._encode`), `target.py` (`visual` rows), `gemma4.cu` (`attn_split` `BLK`).

- Tower: each rank holds its share of the checkpoint's 27-layer SigLIP-style tower (2 of 16 heads, 538 of 4,304
  MLP rows; output and down projections all-reduce in FP32 through the target's `AllReduce`) and the whole
  projector: 152,756,928 bytes per rank (FP16 matrices, FP32 norms and a position table cut to the 840 rows the
  processor's largest grid uses) against 1.15 GB for a resident BF16 tower on one GPU. Placement candidates: a
  resident tower on one rank (1.15 GB of that rank's KV budget, which sets every rank's budget: about 0.8 of a
  262,144-token Q8 stream, and the other ranks idle while it encodes) was rejected; the split costs about 0.13 GiB
  per rank (0.1 stream) plus the encode transient, which the startup warm-up measures on the largest grid and adds
  to the prompt transient. Projections use FP16 operands with FP32 accumulation (`torch.mm(..., out_dtype=float32)`);
  BF16 operands have no SM70 tensor-core path. CPU study (`oracle_tower.py`, 4 synthetic images, 2,160-2,457
  patches) against the FP32 tower: FP16 operands 0.28-0.62% relative L2 (minimum row cosine 0.9989-0.9999), the
  checkpoint's BF16 arithmetic 6.0-8.1% (0.929-0.941); the eight-rank split emulated on the CPU 0.30-0.65%, ranks
  identical; the largest projection operand was 128.9.
- Scheduling: rank 0 broadcasts a frame's patches and every rank runs `OP_TOWER` between decode rounds. Frames
  are encoded only for the prompt chunk about to run; while other streams decode, a round encodes whole frames up to
  the round-time target (`group_target`, at least one frame), so a 2,520-patch image is one indivisible tower call
  (its time is the warm-up's `patch-frame ms`; the decode-stall budget, p99 200 ms, is unmeasured for it). The
  features (FP32, 280 x 2,816 per image) live until their chunk's forward, so a stream holds at most one chunk's
  features. Cancelling a stream frees its encoded frames on every rank.
- Prompt: a chunk never ends inside an image or video-frame block (the chunk end moves back to the block start;
  `--prefill-rows` of at least 280 is required). The chunk's forward takes the prompt arithmetic, writes the soft
  tokens over the placeholder rows' embeddings (HF: `masked_scatter` of the projected features; the placeholders'
  token embedding is not used), and on sliding layers lets a visual row see keys up to its block's last row (HF
  Gemma 4: sliding = window AND (causal OR same vision group); full attention stays causal). The test compares this
  rule with transformers 5.22.2's mask functions. The existing `attn_split` instantiations' SASS is unchanged
  (the `BLK` variant is separate: 96/78 registers, no spills).
- Identity: the prompt the prefix cache, host tier and `--kv-persist-dir` see carries, at each media row, a word of
  a SHA-256 digest of the frame's preprocessed pixels, grid and soft-token count (`prefix_ids`, values above the
  vocabulary) instead of the placeholder; text rows keep their token ids, so text-only identities are unchanged and
  a text deployment's persisted KV restores under `--vision`. History and replies use the real token ids. Stops
  inside a media block resume at its start.
- Refused: prompt scoring of media prompts, `--vision-urls`, adjacent media blocks without text between them, a
  frame larger than the processor's grid.

## Numerical contracts

- Decode forwards use the C1 arithmetic for any number of rows by default. The W4/BF16/INT8 GEMVs and router run row
  tiles and outputs per warp chosen by row count and matrix shape (1 to 6 rows; 8 or 16 for BF16), with per-row
  arithmetic independent of the row count, the tile and the outputs per warp. Each stream's attention is its own
  segment, with its own KV slot, the C1 chunk size and the C1 split rule. Per-stream results are therefore bitwise equal to the same stream alone.
  Batches beyond one row tile are compute-bound on CUDA cores (FP32 GEMVs at about 2 TFLOP/s).
- A tensor-core decode path for wide batches (formerly `P1_GEMMA_WIDE_ROWS=N`) was evaluated and removed on
  2026-11-20 as an unproven candidate; recover it from git history. Its forwards of at least N rows split
  activations into FP16 hi + lo (about 22 significant bits), decoded weights exactly to FP16 and accumulated in
  FP32, grouped routed experts per local expert at 96 or more rows, used an exact per-row power-of-two-scaled
  FP16 copy of the BF16 head (DFlash proposal blocks wider than one row tile still use that head) and
  all-reduced partials. These forwards were not bitwise equal to C1. A stream's greedy reply can differ from its C1 reply once its padded batch is wide
  (observed: 1 of 8 replies at C8 and 3 of 32 at C32 diverged late in otherwise coherent text): a
  load-dependent numerical result. Quality: teacher-forced through the wide arithmetic at C1
  (`P1_GEMMA_WIDE_ROWS=1`) against the default arithmetic, `tools/quality_eval`, draft rows 3, `--repeat 2`:
  - corpus v1: prefill equivalent; decode d = −0.0049 nats/token, 95% interval [−0.0132, +0.0022],
    inconclusive;
  - BOS-sensitivity corpus: prefill equivalent; decode −0.0026 [−0.0154, +0.0076], inconclusive.

  Top-k MoE routing amplifies the small arithmetic differences: median |Δ log-probability| was 6e-4 nats, with
  rare outliers of 2–3.5 nats late in documents. Neither interval is within the predeclared 0.005 margin, so
  the wide arithmetic was never enabled. The default arithmetic's teacher-forced
  scores were identical to the previous engine's for every prefill and decode position of corpus v1.
- Prompt chunks keep the C1 prompt arithmetic and boundaries at multiples of `--prefill-rows`. A prompt resumed
  between two boundaries (an exact end, a reply-start boundary, a reply end) computes its rows in other chunks than
  its cold prefill: equal up to the reductions' rounding (user decision 2026-12-09).
- The drafter's sliding layers read rings instead of linear caches, which reorders their attention sums.
  Proposals can differ from the earlier implementation; verified output cannot.

## Validation (2026-11-19, image `4b2661d8`, eight V100-SXM2-32GB, `--context 262144`, INT8 DFlash 5 rows)

Evidence in the claude-perf ledger section "Gemma 4 V100 parity (g4p)"; one server session per row.

- Replies: 5 greedy and 9 seeded sampled chat replies (plus the 9 with `"draft": false`) equal the previous
  one-lane engine (`3f49a0b2`) at `--parallel 1` and `--parallel 8`, with and without the host tier.
- Prefix reuse: replies resumed in place, forked, from an exact repeat and from an extension (resumed at the chunk
  boundary below the kept end) equal the cold `"draft": false` reply bitwise (4 documents of quality corpus v2);
  a conversation evicted to the host tier and extended replies identically. Teacher-forced exact repeats score
  identically to cold (80 documents). Resuming an extension one token before its end without the boundary
  alignment was measured inconclusive against cold (decode d +0.0043 nats, 95% CI [-0.0165, +0.0229]); it was not
  used until the user accepted last-bit differences from cold prefill for resumed prompts on 2026-12-09 (port item
  11: resumes at exact ends, reply-start boundaries and reply ends; GPU validation pending).
- Chat (two interleaved conversations with 7-11K-token prompts, thinking on, T 1.0): later-turn time to first
  token 1.59 s cold, 0.19 s reused; exact repeat 0.013 s.
- C1 decode, 4K/16K prompts: greedy 268/238 tok/s, sampled 235/219 (previous engine 263/234 and 202/184);
  `--parallel 8` serves C1 at the same speed. Per-request decode at `--parallel 8`, greedy 4K: C2 139, C4 114,
  C8 62 tok/s (sampled 128, 86, 53): DFlash verify rows are compute-bound FP32 GEMV rows (about 0.85 ms per extra
  row), so batches gain less than serial batching would suggest.
- Measured row tiles and outputs per warp for the decode GEMVs, router and expert gate/up (2026-11-19; bitwise per
  row, golden 23/23 identical): round ms at position 2000, 8-rank graph replay, `3943baa1` -> this change: S1 5.12 ->
  4.60, S2 6.27 -> 5.86, S4 7.67 -> 7.11, S8 11.38 -> 9.97, R1 9.44 -> 9.00, R2 16.33 -> 12.23, R4 21.65 -> 18.73,
  R8 33.18 -> 31.06. Per-request greedy 4K decode at `--parallel 8` (A B B A means, one 4K cell each): C1 270.8 ->
  284.3, C2 138.7 -> 186.9, C4 112.7 -> 124.2, C8 62.6 -> 67.3 tok/s; prefill unchanged. Remaining per-row cost at
  R4/R8 is led by the routed experts and the NCCL all-gather of decode partials above the 256 KiB small-gather
  mailbox (2.6 / 7.0 ms of the 18.7 / 31.1 ms rounds).
- Rank-ordered FP32 bulk all-reduce of the decode partials (2026-11-20; bitwise per row, golden 23/23 identical):
  attention sums from 16 rows, FFN sums from 8 rows (`BULK_REDUCE_ROWS` in target.py); the tails take world=1.
  In-graph per call (gather vs bulk): attention 12/16/24/40 rows 32.1/40.9/52.5/73.1 vs 35.1/34.9/39.4/46.1 us,
  FFN 6/8/24/40 rows 32.2/40.9/75.8/105.7 vs 30.9/34.9/50.4/63.4 us. FFN bulk at 6 rows lost 1.2% at C2 in serving,
  hence 8. Calibrated rounds (DFlash 3 rows) R4 13.1 -> 12.2, R6 16.7 -> 15.3, R8 20.0 -> 18.5 ms. Per-request 4K
  decode at `--parallel 8`, B A A B means: greedy C4 128.0 -> 133.4, C8 78.0 -> 84.1; sampled C4 108.1 -> 114.3,
  C8 65.3 -> 68.8 tok/s; C1/C2 keep the gather path (unchanged within 0.3%).
  Since 2026-12-20 the low-latency FP32 row all-reduce takes attention sums of 4-25 rows and FFN sums of 2-12
  rows (`LL_REDUCE_ROWS`; the DFlash drafter's [rows, 2816] residual partials take the attention thresholds), and
  the bulk thresholds moved to 26 / 13 rows. In-graph per call (8 ranks, gather / LL / bulk, us, LL and bulk bitwise
  the gathered rank-order sum): attention 4/8/16/24 rows 13.6/22.5/38.7/48.4 vs 13.8/15.4/25.0/36.6 vs
  31.0/30.3/34.7/39.3, FFN 2/4/8/12 rows 13.3/22.4/38.8/48.5 vs 12.3/15.3/25.0/36.6 vs 22.5/30.1/34.7/39.3. Serving
  (8x V100 TP8, 200 W, prod flags, A B B A; image of 46a3dbe0 against the 8ba04ff8 codec image): C1 sampled geomean
  +4.0%/+3.9%, strict tool +5.1%/+5.0%, C2 +3.5-5.3%, greedy matrix ms/round C1 6.40 -> 6.27 (4K) and 6.67 -> 6.53
  (16K), C8 16.53 -> 16.45 and 18.50 -> 18.44, decode tail +2.6% (1.020-1.032), verdict superior, prefill 0.999
  (0.989-1.009). The drafter's residual sums (image of 4a21d377 against 46a3dbe0): C8 ms/round 16.52 -> 16.30 (4K)
  and 18.65 -> 18.36 (16K), C1 sampled +0.2-0.5%, strict tool +0.4-0.8%, C2 +0.6-0.9%, decode tail +0.5%
  (1.003-1.007), verdict superior, prefill 1.001 (0.976-1.026). Greedy trajectories and all sampled replies
  identical in both. GPU suites: tests/cuda/test_sm70_small_gather.py (FP32 LL bitwise eager and in a captured
  graph) and the collective tests pass.
- Eight and twelve concurrent thinking-on requests with `max_tokens` 200,000 at `--parallel 8`: all 200; eight
  ran at once, the rest queued.
- Robustness: three queued requests at `--parallel 1`, client disconnects during a 30K-token prefill and during
  decode, then a greedy reply equal to the reference; `/stats`, `/metrics` and `/v1/tokenize` respond.

<a id="validation"></a>

## Validation (source of the 2026-11-15 change, image `cf8c0ff6`, eight V100-SXM2-32GB)

- Native kernel tests (`tests/cuda/test_sm70_gemma4_kernels.py`, 55 passed): row tiles beyond 16 rows equal
  16-row calls bitwise (W4, BF16, INT8); several attention segments in one launch equal per-stream launches
  bitwise (linear, ring, 1/5/300 rows, D 128/256/512); the wide tensor-core projections and grouped experts
  match FP64 references.
- Server, `--parallel 8`/`32`, context 32,768, greedy chat (5 short prompts, 2 × 3,026-token prompts, 200 tokens):
  C1 replies identical to the `0913d721` engine; C3 (bitwise path) identical; C7/C8/C20 identical at 8
  streams (`--parallel 8`); C8/C32 at `--parallel 32` diverge as described above. Sampled (seeded) C7 and C16
  replies equal their sampled C1 replies. Eight streaming requests (half cancelled during prefill, half after
  three deltas) left no live lanes, and a following greedy C7 matched.
