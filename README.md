# TensorFold

**Serve local language models on Linux with NVIDIA GPUs through an
OpenAI-compatible API.**

TensorFold pairs model-specific kernels with speculative decoding and prefix
reuse. Select a recipe for your checkpoint to see which features it supports,
including tool calls, reasoning, vision, RAM-backed expert caching, and
RotorQuant KV storage.

[Quickstart](#build-and-run-the-nvidia-container) ·
[Model recipes](docs/recipes/README.md) ·
[API reference](docs/api.md) ·
[Measured performance](#measured-performance-and-tested-hardware)

## Start here

| Your setup | Where to start |
| --- | --- |
| **NVIDIA GPU** | [Choose a build and deployment guide](#build-and-run-the-nvidia-container) for your GPU and host architecture |
| **Already running a server** | [Connect an API client](docs/api.md) or check the [installation runbook](RUNBOOK.md#check-the-endpoint) |
| **Evaluating a model or format** | [Check supported models and formats](#supported-models-and-formats) |

Sampled requests follow OpenAI's seed semantics: a request that sends `seed` is reproducible for one server
configuration within the engine's determinism scope, and one without it draws a fresh random seed, so retries sample
independently ([API reference](docs/api.md#request-fields)). On DeepSeek-V4.1 that scope is the same request run
alone on the same running server with the same cache state and no expert rebalance in between; concurrent batching and drafting can change tokens, greedy
ones included ([reproducibility](docs/api.md#reproducibility-on-deepseek-v41-cuda)). Prompt-derived seeds and `TENSORFOLD_SEED_SALT` are gone.

## Build and run the NVIDIA container

| Target | Build and launch guide |
| --- | --- |
| DGX Spark / GB10 ARM64 | [GB10 container and service](deploy/gb10/README.md) |
| Discrete NVIDIA GPU | [Discrete GPU Compose deployment](deploy/discrete-gpu/README.md) |
| V100 / SM70 on AMD64 | [V100 deployment](deploy/v100/README.md) and [source-built CUDA 12 foundation](deploy/v100/source-foundation.md) |

The modern CUDA path defaults to compute capability 8.9 or newer. Some
operators and checkpoints require newer hardware. V100 uses a separate
source-built stack. The [NVIDIA build walkthrough](docs/fork-reference.md#build-and-run-the-nvidia-container)
covers the pinned inputs, and the [CUDA recipe](docs/recipes/cuda.md) maps
checkpoint formats to their hardware requirements.

### Required host settings for DeepSeek-V4.1 on V100

DeepSeek-V4.1 pins about 210 GB of host memory: the Engram table (about 103 GiB) and the host prefix tier
(`--prefix-host-bytes`). With the kernel defaults, proactive memory compaction and automatic NUMA balancing keep trying
to move these pinned pages. Every attempt fails, and each one sends TLB-flush interrupts to every rank process. On the
8x V100 host this added up to about 21 CPU-hours of `kcompactd` time in 58 hours and 13 billion failed page migrations.
Set the following before you start the container, and persist them in `/etc/sysctl.d/`:

```
vm.compaction_proactiveness = 0
kernel.numa_balancing = 0
```

Proactive compaction is off, so free memory fragments across container restarts. Compact once immediately before starting the container, after any previous one has exited (`sudo sysctl vm.compact_memory=1`, about 50 s). Without it, pinning the host prefix tier at startup slowed from 28 s to 147 s, and production KV restores grew from 77 s to 270 s over four restarts.

Measured over 45 minutes of serving, `kcompactd` used 90% less CPU, failed migrations fell from about 63,000/s to
14,000/s, and TLB shootdowns fell by 73%. The launcher already pins each rank and its memory to its GPU's NUMA node, so
NUMA balancing has no work to do. The effect on serving latency was not measured separately.

## Supported models and formats

The [recipe index](docs/recipes/README.md) lists checkpoint examples, drafting
support, and device limits for DeepSeek, Gemma, Qwen, Nemotron, GLM, and the
other supported families. CUDA loaders read compatible MLX-affine checkpoint
files. DeepSeek-V4.1-Flash GGUF is read in the ISTA layout (1017) or the upstream
llama.cpp `deepseek41` layout (Flash 1214 builds; checked on CPU fixtures and the
real 1214 headers, not yet run on this repository's V100 host). The [compatibility table](docs/fork-reference.md#supported-models-and-formats)
records the tested scope of specific combinations.

For service tuning, see [configuration and flags](docs/fork-reference.md#configuration),
[expert caching](docs/recipes/ram-experts.md),
[context sizing and RoPE](docs/fork-reference.md#context-rope-and-yarn),
[KV formats](docs/fork-reference.md#kv-cache-formats), and
[vision requirements](docs/vision.md) (image URL fetching is limited to 30 s per request; decoding is bounded by
bytes and pixels, on DeepSeek-V4.1 by 1 Gi source pixels and 64 MiB of encoded images per request, whose prepared
form is [kept for the conversation's next turns](docs/recipes/deepseek-v41-v100.md#image-input---vision)).
Gemma 4 26B-A4B (CT NVFP4) on one GPU accepts `--kv-dtype rotorquant8-norm` or `rotorquant-iso64-norm4` for its
full-attention KV (Q8 64%, Q4 33% of BF16's bytes; [Gemma recipe](docs/recipes/gemma-4.md#original-aeon-nvfp4-on-cuda));
GB10 GPU tests pass (131, Triton 3.9.0); GB10 serves Q8 since 2026-12-10: startup estimate 27.5 GiB instead of 37.5 (with a one-session prefix cache), decode -2.5% short to +16% at 169K tokens, cold 169K prefill -27%; the teacher-forced quality gate against BF16 is pending.
DeepSeek-V4.1 prompts are [TensorFold's version of DeepSeek's encoder](docs/recipes/deepseek-v41-v100.md#the-prompt),
built in: its output equals DeepSeek's production toolkit's on 20 stored requests. With tools, or with thinking off, a
conversation's next prompt or count renders and encodes
[only the messages after its last prompt](docs/recipes/deepseek-v41-v100.md#what-runs).
Gemma 4's recommended chat template for both lanes is
[`gemma4-chat-template-tensorfold-20261218.jinja`](deploy/gb10/gemma4-chat-template-tensorfold-20261218.jinja)
(`--chat-template`): tool declarations spell out JSON Schema (`$ref`, `anyOf`, type lists, enums of any type, bounds)
where Google's renderer wrote empty types, and prompts re-render replies as the model wrote them, so agent steps and,
with thinking off, new user turns extend the previous prompt
([what it changes](docs/gemma4-cuda-validation.md#chat-template-tensorfold-20261218)). CPU-tested; live-checked on
8x V100 with greedy agent scenarios; serving on the V100 production server since 2026-12-18 (now `fab3d03f`); not yet run on GB10.
`--thinking-loop-guard` (off by default; a request's `thinking_loop_guard` overrides it) closes a CUDA chat reply's
thought once its text repeats itself, as a thinking budget closes it, so a model looping in its reasoning (Gemma 4
26B-A4B can loop for 100K tokens or more) goes on to its answer; the reply reports the close in
`tensorfold.thinking_loop`, and `/stats` and `/metrics` count closes by rule
([thinking loop guard](docs/api.md#thinking-loop-guard)). Thresholds calibrated offline on recorded Gemma 4 roleplay
thoughts only (CPU-tested; enabled on the V100 production server since 2026-12-19 (now `fab3d03f`) for live trial, no loop
close observed or verified on GPU yet; coding/maths calibration pending).
On eight V100s, DeepSeek-V4.1, Gemma 4 and Flash Next (unique GPU histories with MTP drafting, its production
path) keep retained conversation prefix KV across a graceful restart with `--kv-persist-dir DIR` (and
`--kv-persist-max-bytes`, below which DeepSeek-V4.1 keeps the most recently used conversations and Gemma 4
the most valuable; [flags](docs/fork-reference.md#configuration)). DeepSeek-V4.1 can also keep idle long
conversations in its host tier for a window (`--prefix-host-retain SECONDS`, off by default; from kered59's
production, CPU-tested here, not measured on the V100s), and hold that tier as one copy all eight ranks map instead
of eight identical copies (`--prefix-host-shared`, off by default; from kered59's production, CPU-tested here, speed
not measured on the V100s; `tools/ds41_kv_image_to_shared.py` converts a per-rank KV image). Gemma 4's restart
ran on the V100s (2026-12-09, image of d1f4d294: 4 conversations, replies identical to a no-restart reference, 402 MiB/rank restored
in 1.6 s). Flash Next's first V100 restart discarded every image (a per-startup identity nonce, fixed since); its
restart and timings are not validated yet.
Gemma 4 26B-A4B on eight V100s accepts images and videos with `--vision` (tower split over the eight ranks with
FP16-operand, FP32-accumulated projections, about 146 MiB per rank; image KV keyed by pixel digests in the prefix
cache, host tier and `--kv-persist-dir`; text-only identities unchanged). CPU-tested and live-checked on the
V100 production server since 2026-12-19 (`fab3d03f`): KV budget 20.42 GiB/rank, still 14 streams of 262,144 tokens;
a 2,520-patch frame encodes in 71.4 ms; synthetic chart, shape and text images are answered as the FP32 CPU reference
answers them. Decode stall under image prefill, video and image-prefix restarts are not yet measured. The serving
image needs the torchvision/PyAV media layer
([recipe](docs/recipes/gemma-4.md#eight-v100s-tp8etp4), [details](docs/gemma4-sm70-concurrency.md)).
Gemma 4 on eight V100s reports DeepSeek-V4.1's capacity and timing readings: per-reply `usage.kv`, the KV pool in
tokens with `memory_waits` and the lowest free GPU memory after a prompt chunk in `/stats`, the time-to-first-token
decomposition, and DFlash acceptance by batch width ([API](docs/api.md#statistics),
[Gemma recipe](docs/recipes/gemma-4.md)); CPU-tested, not yet run on the V100s.
Its prompt layer groups are cut from DeepSeek-V4.1's two-anchor cost model (2026-12-09, 8x V100, 2 streams decoding,
against image 05cfd715): a 1,024-row chunk after short prompts ran in 2 groups instead of 5, time to first token and
prefill were equal or better (32K: 7.58 s against 7.84 s), decode gap p99 at most 150 ms, replies identical. The
startup cost anchor is now timed on a second warm-up forward: L19 (8x V100 TP8, image of f729c3b5 against b1be3bbb): no
measurable startup cost (rank-0 load 51.2/51.6 s against 52.1/51.4 s, KV budget unchanged); the first 34K prompt after
startup ran its first 1,024-row chunk in 2 groups (base 15, L18 29), TTFT 8.27 s against 8.38 s, gap p99 150.6 ms
against 154.3 ms, replies identical ([concurrent serving](docs/gemma4-sm70-concurrency.md#scheduling)).
It also takes DeepSeek-V4.1's run-ahead decode rounds, its drafting bypass while a prompt fills
(`TENSORFOLD_GEMMA_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH` overrides the width) and GPU-timed DFlash/serial costs. P2H
(2026-12-09, 8x V100 TP8, `--parallel 32`, image of c72119be against c7a029e8, 10-cell greedy matrix, 2+2 sessions):
decode tail +3.6%, decode median +2.6%, prefill +0.8%, C1 decode +2.1-2.4%, no cell regressed; a 16K newcomer's TTFT
3.96 -> 3.67 s and decode gap p99 137 -> 132 ms with 7 requests decoding; replies identical.
DFlash rounds of seven or more requests (buckets of 8 and up) verify at most 2 rows per request (one draft), rounds of 3 to 6 requests (buckets of 3, 4 and 6) at
most 3, and rounds of 1 or 2 requests `--draft-rows` (default 6 since 2026-12-19, previously 4, originally 3), as DeepSeek-V4.1 drafts
shallower at wider batches; `TENSORFOLD_GEMMA_EXPERIMENT_DRAFT_ROWS` overrides the rows by batch width. Rounds of 4 or
more verify rows adapt their depth (2026-12-19): each round takes those rows or any fewer down to 3, whichever the drafting
requests' recent draft acceptance and the round costs (calibrated, scaled by GPU-timed rounds) expect to yield more
tokens per ms; a run-ahead keeps its depth unless switching pays the host decision it would expose. D11b (default 6 against 4, 2026-12-19, 8x V100 TP8 at 200 W, `--parallel 32`, prod flags, image of 2659afe1
against f9611a98, sampled defaults, 512 tokens): C1 (6 cases x 2 seeds, two sessions against three) +3.3%/+3.2%, C2
+5.3%/+5.3%, C3 1.000/0.998, C4 +0.5%/+0.5% (A B B A), all replies identical; greedy matrix C1 4K 1.002
(0.999-1.004), 16K 0.997 (0.980-1.014); KV 20.41 -> 20.37 GiB per rank, startup unchanged (47-48 s). Without the
scaled costs and the hysteresis the matrix C1 4K cell regressed 1.8%. Per-position acceptance at static 8 rows (C1)
is flat or rising with depth (code about 0.83 at every position). Rounds of 1 or 2 requests also take lookup rounds
(prompt lookup, 2026-12-19): 8 or 16 verify rows (8 at 2 requests) of copy proposals, the tokens that followed the
most recent earlier occurrence of the request's last 5 tokens in its prompt and reply, chosen only when they expect
more tokens per ms than every DFlash depth and slow no request of the round; a 16-row round attends in 8-row parts, so
replies stay bitwise the serial ones. D4 (8x V100 TP8 at 200 W, `--parallel 32`, prod flags, image of 0601fcae against
5e93500d, A B B A, sampled defaults, 512 tokens): C1 (the 6 cases plus a class rename that outputs a 9,000-character
module and a review quoting it, 2 seeds) geomean 1.106/1.107, the rename 428 -> 982 tok/s (x2.29), the other 7 cases
0.984-1.011; C2 1.002; two concurrent renames 635 -> 1050 tok/s, a rename beside a story 1.00; greedy matrix C1 and C8
at 4K/16K no established change; all replies identical. The final 097e9d69 (run-ahead checks count only the proposals
the round in flight leaves) measured C1 geomean 1.105/1.109 against three prod sessions, greedy matrix C1 4K 0.998 and
16K 1.010, and a strict tool case 0.977-0.994 (more host time a round where no run-ahead hides it). The final 4ea9d632
makes copy proposals behind the launch and trims the GPU work between rounds (392 -> 286 us between graph replays at
C1: one-kernel run-ahead staging, device draws reading views, a lane-parallel top-k keep): C1 geomean 1.115/1.121
against 5e93500d (the strict tool case 1.001/1.004, six seeds 1.002/1.000), C2 +1.4%/+1.2%, greedy matrix C1 and C8
no established change, all replies identical; KV 20.37 -> 20.35 GiB per rank, startup unchanged. Native SM70
top-k draws and fused drafter/round glue (2026-12-20, same setup, A B B A; [details](docs/gemma4-sm70-concurrency.md#scheduling)):
image of fcb77a5e against 36a9fa4e C1 +2.2%/+1.7%, strict tool +1.9%/+1.4%, C2 +1.3-1.7%; image of dcc9f1e0 against
fcb77a5e C1 +3.3%/+3.6%, strict tool +4.0%, C2 +3.1-3.5%, greedy matrix decode median +3.0% and tail +2.8%, prefill
no established change (0.992, 0.975-1.010); all replies identical, KV 20.35 -> 20.38 GiB per rank. Merge and GEMV trims (image of 050a60bc against 1e80e2aa, same setup): C1 +4.1%/+3.9%, strict tool +4.3%/+3.8%, C2 +3.3%, greedy matrix decode median +3.5% and tail +3.7%, prefill no established change (0.995, 0.985-1.005); all replies identical, KV and startup unchanged. GEMV tile selection (image of 61539546 against d3f2ff15, same setup): C1 +2.3%/+2.5%, strict tool +4.4%/+4.8%, C2 +2.4%, greedy matrix C1 decode +4.7% (4K) and +5.0% (16K), C8 and prefill no established change; all replies identical. Attention load pipelining (image of 4c6e5d86's attention on 61539546 against 61539546, same setup): greedy matrix ms/round C8 17.23 -> 17.02 (4K) and 21.04 -> 19.70 (16K, decode tail +6.9%), C1 6.61 -> 6.56 (4K) and 7.16 -> 7.03 (16K), no cell regressed, prefill 1.029 (0.987-1.073, uncertain); C1 sampled +0.6%/+0.9%, C2 0.991-0.996 (2 prompts, uncertain); all replies identical. Attention latency (image of a95b4941 against 3bf7334e, same setup; the review commit keeps the SASS identical): register output accumulators (two blocks per SM for the 64-key quantized kernels, the pipelined variant removed), first-chunk zero start, merge l from shared memory and tail load hoisting; greedy matrix ms/round C1 6.57 -> 6.39 (4K) and 7.03 -> 6.66 (16K), C8 17.13 -> 16.51 (4K) and 19.78 -> 18.82 (16K), verdict superior, no cell regressed, prefill +1.1% (1.003-1.020); C1 sampled +2.7%/+2.8%, strict tool +1.9%/+1.7%, C2 +2.1-2.5%; all replies identical. RotorQuant codec barriers (image of 8ba04ff8 against e151d212, same setup; the review commit keeps the SASS identical): eight-bit tables in global memory, last reduction levels and small quaternion stages by warp shuffle; `qkv_prep` microbench 0.73-0.78x (rotorquant8-norm, 3-40 rows), production profile `qkv_prep` 228 -> 212 us and `attn_merge` 180 -> 177 us per round; end to end below resolution (greedy matrix ms/round 0.995-1.002, C1 sampled 1.000, strict tool +0.6%, C2 0.998-1.003, prefill 0.999, all uncertain); all replies identical. Low-latency FP32 row all-reduce (image of 46a3dbe0 against 8ba04ff8's codec image, same setup): attention sums of 4-25 rows and FFN sums of 2-12 rows move through the small-gather mailboxes as a reduce-scatter + all-gather with FP32 phase-2 lines (bitwise the tails' rank-order sums; in-graph FFN 4 rows 22.4 -> 15.3 us, attention 8 rows 22.5 -> 15.4 us); C1 sampled +4.0%/+3.9%, strict tool +5.1%/+5.0%, C2 +3.5-5.3%, greedy matrix ms/round C1 6.40 -> 6.27 (4K) and 6.67 -> 6.53 (16K), C8 0.995/0.997, decode tail +2.6% (1.020-1.032), verdict superior, prefill 0.999 (0.989-1.009); the DFlash drafter's residual sums on the same path (image of 4a21d377 against 46a3dbe0): C8 ms/round 16.52 -> 16.30 (4K) and 18.65 -> 18.36 (16K), C1 sampled +0.2-0.5%, C2 +0.6-0.9%, verdict superior, prefill 1.001; all replies identical. D11 (8x V100 TP8
at 200 W, `--parallel 32`, prod flags, image of 470ec7bf with `--draft-rows 4` against ad9c5306 at 3 rows, sampled
defaults, 512 tokens, A B B A): C1 (6 cases x 2 seeds) decode +4.2%/+4.1%, C2 +6.9%/+6.9%, but C4 -0.5% and C6 -2.8%,
so buckets of 3 to 6 requests keep 3 static rows; all replies identical; KV 20.42 -> 20.35 GiB per rank. The
selected rule (image of a921704a, also carrying D1b, against ad9c5306, same setup, A B B A): C1 +5.1%, C2 +5.1%, C3
-0.3% (bursts ending at one or two requests), C4 +2.5%, C6 +3.4-3.9%, all replies identical. G9D (2026-12-09, 8x V100 TP8, `--parallel 32`, image of fd854fca, the table
against 3 rows at every width, 10-cell greedy matrix, 2+2 sessions A B B A): decode +3.4% (1.007-1.062), decode
tail +2.8%, decode median +2.7%, prefill unchanged (0.998), C32 16K decode +6.5%, C1 unchanged, no cell regressed;
replies identical. Grammar requests (`response_format`, strict tools) draft too (2026-12-19): each kept verify row is
sampled under its grammar path's mask, the serial masked sampler's choice; while the grammar is idle (thinking,
before it activates) the request is decided on the device like one without a grammar, its chain stopping at the
first row the grammar constrains ([concurrent serving](docs/gemma4-sm70-concurrency.md)). D1 (2026-12-19, 8x V100 TP8 at 200 W, `--parallel 32`,
image of 8d015f9e against fab3d03f, C1, 512 tokens, 6 cases x 2 seeds, sampled defaults): a strict-tool code request
decoded 188/190 -> 284/299 tok/s (+51%/+57%), the five requests without grammar unchanged (1.000), all 12 replies
identical; greedy drafted and undrafted strict-tool replies identical in 6 of 6 (tool call, prose, code, thinking on
and off). D1b idle-grammar device decisions (2026-12-19, same setup, image of 76d555a4 against 8d015f9e): the
strict-tool request (thinking on) decoded +6.1%/+5.8%, the five requests without grammar unchanged (0.986-1.001), all 12
replies identical; greedy strict-tool identity 6 of 6.

## Measured performance and tested hardware

DeepSeek-V4.1 profile names below give the DSpark bypass width
(now built in; `TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH` overrides it): W*n* decodes ordinarily from
*n* admitted requests and may draft below that. The W8 profile in the first table
is therefore not the current deployment, which drafts below 13 streams
(bypass width 13; see [current configuration](#current-deepseek-v41-deployment)).

The matched DeepSeek-V4.1 W8 comparison on **eight 32 GiB V100s** at 185 W per
GPU used TP8/ETP4, RotorQuant Q4, 16 lanes, and a configured 1,048,576-token
context. Two visits per profile covered six greedy and sampled cells at C1,
C8, and C16, with cold 8,192-token prompts and 512-token replies.

| Metric | W8 versus stock |
| --- | ---: |
| Aggregate decode throughput | **+36.6%** |
| Aggregate prefill throughput | **+45.7%** |
| Standard teacher-forced scores | **7,167 identical** in each comparison |
| Sampled peak VRAM and fitted KV pages | **Unchanged** |

See the [verified 16-lane W8 profile](docs/recipes/deepseek-v41-v100.md#verified-16-lane-w8-profile)
for the source, runtime, confidence intervals, and validation scope. The
[measurement archive](docs/fork-reference.md#measured-performance-and-tested-hardware)
covers other hardware and historical deployments. New
[DeepSeek production comparisons](docs/benchmarking.md#deepseek-v41-production-matrix)
use 8,192-token prompts at C1, C2, C4, C8, C12, and C16 in greedy and sampled modes.

On this 12-cell workload, the W4 threshold improved aggregate decode by **3.54%**
and aggregate prefill by **4.98%** over W8, and W4 replaced W8 in production at
that time. The changes below then widened drafting step by step. All four visits fit 114,443 KV pages,
matched the 7,167 teacher-forced scores, and recorded the same sampled peak
outside the target KV pool and window rings.
[W4 measurements](docs/recipes/deepseek-v41-v100.md#measured-w4-threshold)

Cheaper drafted rounds (batched draft head, expert-major draft experts, verify run-ahead) let drafting run through
five concurrent requests: on the same 12-cell matrix, aggregate decode rose **8.0%** at ETP4, **7.2%** at ETP2 and
**7.6%** at ETP1 over W4, with prefill up 2.3-2.8% and unchanged KV pages.
[Drafted-round measurements](docs/recipes/deepseek-v41-v100.md#faster-drafted-rounds-and-w6-drafting-2026-12-03)
That build slowed staggered tool-calling agent sessions at long context, which the matrix does not exercise. The
fix drafts cached resumes from a restarted window and sizes prompt groups from drafted rounds' device time. Against
the previous deployment, it measured +7.6% aggregate decode and +1.5% prefill on the matrix, with no undrafted
replies in the new [agent-session replay](docs/benchmarking.md#agent-session-replay). Scores were unchanged.
[Regression and fix](docs/recipes/deepseek-v41-v100.md#agent-session-regression-and-fix-2026-12-04)
DSpark verify graphs now share one capture pool, which returned 272 MiB per GPU to the KV cache: **119,685 pages,
+4.6%**, at matrix and agent-replay parity with identical scores. One depth table, `5,3,3,3,2`, now serves ETP4,
ETP2, and ETP1. [Shared verify pool](docs/recipes/deepseek-v41-v100.md#shared-verify-capture-pool-2026-12-04)
Fusing the decode path's small PyTorch kernels and fixing a cuBLAS indexer product that ran on a single thread
block raised aggregate decode a further **6.2%**: +4.7% and +1.4% in two A B B A steps, with identical scores.
[Fewer kernel launches](docs/recipes/deepseek-v41-v100.md#fewer-kernel-launches-per-decode-step-2026-12-04)
DSpark verify graphs are now also captured at the decode indexer's 32,768-position class, so verify frames
within 32,768 positions no longer score the full 1M context. A screening run with both the 8,192- and
32,768-position classes measured 1.012x decode (1.009-1.015) on the 8,192-token matrix. The 8,192 class was then
dropped: those rows all pass position 8,192, so it added no measured gain for about 100 MiB of capture memory.
The verify-capture allowance grows from 568 to 688 MiB per GPU at a 1M context (116,871 KV pages, -1.9%). With
faster router-gate, dense-projection and mHC-transition kernels for frames of 9 or more rows, aggregate decode rose
**2.0%** (1.012-1.029) over the previous deployment at ETP4. Prefill was unchanged and there were no cell
regressions. Teacher-forced scores were equal or better (prefill nll -0.0009, decode -0.0023). Against verify classes
alone, the kernels added 1.1%.
[Verify index classes](docs/recipes/deepseek-v41-v100.md#verify-graphs-per-index-class-2026-12-04),
[decode kernels from 9 rows](docs/recipes/deepseek-v41-v100.md#router-gate-dense-rows-and-mhc-kernels-from-9-rows-2026-12-04)
Drafting now runs through eight concurrent requests (depths `5,3,3,3,2,3,3,3`). The shared expert runs on a forked
stream beside the routed experts, acceptance and sampling between verify replays are fused, and ordinary decode
sums take the low-latency all-reduce up to 16 rows (11 at ETP1). Over the previous deployment, aggregate decode rose **2.1%**
(1.018-1.024) at ETP4 and **1.2%** at ETP2, with no cell regressions and prefill unchanged. C6 and C7 rose 5-8%.
The wider drafting costs 4.3% of the KV pages (111,860 per GPU), including 52 MiB per GPU returned by compact Q8_0
scales and BF16 compressor coefficients; this trade was approved by the user. Prefill teacher-forced scores were
equivalent and decode was inconclusive (+0.0024 nll). A reply decoding while another request's prompt runs now
waits at most about 160 ms per prompt-layer group (was 175 ms).
[Drafting through C8](docs/recipes/deepseek-v41-v100.md#drafting-through-c8-and-decode-overlap-2026-12-05)
Decode index kernels now keep more SMs busy, with bit-identical selections: aggregate decode rose a further **1.1%** at ETP4, with no cell regressions. [Index pipeline](docs/recipes/deepseek-v41-v100.md#index-pipeline-occupancy-2026-12-05)
Fewer launches per attention layer and a rank-local index top-k (both bit-exact) made decode rounds 1-2% faster at C1, C2 and C8, and 1.0-1.2% faster on long-context agent sessions (40K-175K). [Results](docs/recipes/deepseek-v41-v100.md#serving-results-attention-layer-fusion-and-rank-local-top-k-2026-12-05)
Prefill routed experts no longer transcode every routed expert's GGUF rows per forward for chunks up to 2,112 rows
(and never for IQ1_M gate|up): the lattice GEMMs decode the GGUF fields in their load stage, bit-identically. In a
single-V100 layer microbenchmark summed over the 40 layers, rank-0 routed-expert time fell 32% at 512 rows, 23% at
1,024 and 15% at 2,048, and 1.8% at 8,192; the expert workspace shrinks from 540 to 360 MiB per GPU at ETP4. Serving
(ETP4, A B B A): KV pool **+3.1%** (111,860 -> 115,329 pages), agent-turn time to first token 8-10% lower, 8K matrix
neutral, outputs identical. [Prefill experts without transcode](docs/recipes/deepseek-v41-v100.md#prefill-experts-without-a-per-call-transcode-2026-12-05)
DSpark draft attention banks now stay FP16 and run on a tensor-core GEMM with FP32 chunk sums. Against FP64 it is
more accurate than the former FP32 sgemm in aggregate (mean error -11%, maximum -35%), though up to 8% worse in 6 of
the 15 bank and row-count cells; both are at FP32 rounding level. This frees about 119 MiB per GPU: KV pool **+2.5%**, aggregate
decode **+0.6%**, identical greedy outputs and unchanged acceptance. [DSpark FP16 banks](docs/recipes/deepseek-v41-v100.md#dspark-attention-banks-kept-fp16-2026-12-05)
Prompt rows now run the router gate and compressor on tensor cores (more accurate than the FP32 sgemm against FP64),
the H64 RoPE chains as native CUDA kernels, and fused glue; the allocator uses growable segments. Prefill rose
**5.8-6.2%** at every ETP, aggregate decode **+0.9%** (ETP4), **+2.3%** (ETP2) and **+2.5%** (ETP1), and the KV pool **+1.0-1.4%**. The
C8-C16 cohort output rate rose 3-5%, but mostly from the faster prefill inside its window: re-scored with the
post-prefill decode rate, those cells were unchanged within noise (0.985-1.047, all uncertain). Quality was equivalent and paired draft acceptance unchanged.
The A/B arms of this and the later comparisons below loaded the default expert placement, not production's
committed one, so their ratios are measured within that placement.
[Prefill2 serving results](docs/recipes/deepseek-v41-v100.md#serving-results-prefill2-native-prompt-rope-and-growable-allocator-segments-2026-12-06)
The host prefix tier now pins all of its memory at startup. Pinning each growth step while serving froze every stream
for 2.5-44 s when the eight ranks pinned 1 GiB each; at startup 2 GiB per GPU took 6.1 s. The sampled C6 cell's first
token came after 1.8-1.9 s instead of 3.7-7.3 s, with the 12-cell matrix unchanged (aggregate decode 0.999,
0.989-1.009). [Host tier pinning](docs/recipes/deepseek-v41-v100.md#launch)
A series of waste fixes then removed serving stalls, each checked on the same host against the deployed build; those
listed here left replies unchanged: Python garbage-collection pauses fell from 1.55-1.78 s to at most 14 ms, a live expert rebalance held
admissions for 0.1-11 s (0.1-0.2 s since 2026-12-22) instead of waiting for every running request (126 s once in production), the worst host-tier
spill fell from 756 to 7 ms, KV image persist and restore take about half as long (38.8 s instead of 75.8 s to
persist), the first `top_p < 1` and `json_object` requests no longer compile at serving time, the first image
request takes 0.067 s instead of 1.28 s, and a first start builds the parallel native extensions in 57 s instead
of 224 s. See the [changelog](CHANGELOG.md).
On 2026-12-22 a live rebalance stopped recapturing the decode graphs (three test placements under four streams held
admissions for 0.1-0.2 s), decode index scores moved to the tensor cores with identical bits, and DSpark verification
runs ahead while a request's reply grammar is idle. Against the previous production image (A B B A, 13 cells, eight
V100s at 200 W) decode rounds are 7-14% shorter at 256K context, 17% at 704K, 0.1-4% at 8K-64K, and 6-12% for
strict-tools requests while they think; no cell is slower
([measurements](docs/recipes/deepseek-v41-v100.md#index-scores-on-the-tensor-cores-2026-12-21)).
Verification now also runs ahead while a grammar constrains tokens: rounds under a strict JSON schema are 16-22% shorter at 1-4
streams, and other decode rounds about 4%
([measurements](docs/recipes/deepseek-v41-v100.md#fuller-launches-and-masks-beside-the-forward-2026-12-23)).
Lighter memory ordering in the decode kernels and 128-byte NVLink lines for the decode indexer's gathers then took another
0.8-1.5% off a decode round at 1-16 streams (8K prompts, eight V100s at 200 W), with identical results
([measurements](docs/recipes/deepseek-v41-v100.md#lighter-ordering-and-wider-gathers-2026-12-23)).
Decode rounds then became another 6% shorter at 1-2 streams, 9% at 4 and 8% at 8-16 (8K prompts, one run each side): the
expert weights lie in the order the GPU reads them, unchanged bit for bit
([planes](docs/recipes/deepseek-v41-v100.md#expert-weights-in-the-order-the-gpu-reads-them-2026-12-23)); at ETP4 with live
balancing each expert group also holds the other's two busiest experts of every layer, for 2.1% of the KV pool
([second copies](docs/recipes/deepseek-v41-v100.md#a-second-copy-of-the-busiest-experts-2026-12-23)); and an indexer layer
selects its keys in one launch
([indexer](docs/recipes/deepseek-v41-v100.md#the-decode-indexer-in-one-launch-2026-12-23)).
Since 2026-12-24 vectors of up to four streams also have verify graphs at index classes of 131,072 and 262,144 positions: their
rounds take 1.0-1.6% less time with ~100K-token chats (1M context, eight V100s at 200 W), with identical results
([classes](docs/recipes/deepseek-v41-v100.md#verify-graphs-per-index-class-2026-12-04)). Attention runs in separate launches again,
which made rounds of six streams 1.9% and of eight 1.1% shorter (8K prompts)
([launches](docs/recipes/deepseek-v41-v100.md#attention-in-separate-launches-again-2026-12-24)).
A prompt's rows pass the last 20 layers only where a later forward reads them, so a 32K prompt runs at about 8,300 tokens/s
instead of 5,300 (same server, one prompt alone), equal but for rounding
([prompt rows](docs/recipes/deepseek-v41-v100.md#prompt-rows-of-the-decoder-layers-2026-12-24)).
The same day the server took over counting `minLength`/`maxLength` strings from the reply grammar: a token mask inside
one fell from about 0.4 s (JSON) and 16 s (a raw DSML value) to a median of 0.03-0.2 ms (CPU, one core, this
model's 129,280 tokens), a wait that had held up every running reply. Served from commit `bd0bff7f` on eight V100s, a strict JSON schema
and a strict tool with such strings gave valid replies at 108-139 tokens/s (one greedy request at a time, 57-226 tokens)
([length bounds](docs/api.md#strict-function-tools)).

On 2026-12-07, five changes landed. The prompt reserve fell from 3 GiB to 2.25 GiB per GPU, after worst-case
runs at every ETP degree (cold 1M prompts, decoders, vision, resume and a 131K score) kept at least 833 MiB free.
That added **+12.3%** KV pages at ETP4 (120,071 -> 134,874), +11.4% at ETP2 and +10.5% at ETP1. The 40 MiB prompt restore chunk now borrows the lattice bank (+771
pages). Prompt wo_b writes its FP32 partial into the sum buffer (more accurate against FP64; aggregate decode +0.6%,
prefill +0.5%). The decode sums lost their FP16/FP32 round trips (identical outputs; decode time per round down
about 0.5% in every cell). IQ1_M gate|up uses a faster tiling at 8,192 rows (prefill +0.4-0.8% per cell). The last
three together gave aggregate decode **+0.5%** and prefill **+0.8%** over the build before them, with identical
greedy outputs and no regressed cell. [Results](docs/recipes/deepseek-v41-v100.md#prompt-reserve-fp32-wo_b-partials-fewer-fp16fp32-round-trips-and-an-iq1_m-tiling-2026-12-07)

On 2026-12-08, prompt Engram rows moved into the lattice bank and the prompt reserve fell by the freed 96 MiB to
2,208 MiB per GPU: **+1.37%** KV pages at ETP4 (134,874 -> 136,725), +1.21% at ETP2 and +1.13% at ETP1, with the same
worst-case margin (at least 953 MiB free on every GPU) and identical outputs. A packed router kernel takes 10.05
instead of 11.36 us per call in serving (bitwise equal). The 12-cell matrix showed no change in speed at any ETP
(aggregate decode 1.000-1.001). The 2026-12-07 changes, measured at every ETP against the start of that day, gave
aggregate decode +1.4% / +1.0% / +1.2% and prefill +1.0% / +0.3% / +0.4% at ETP4 / ETP2 / ETP1, with no regressed
cell. [Results](docs/recipes/deepseek-v41-v100.md#prompt-engram-rows-in-the-lattice-bank-and-a-packed-router-2026-12-08)

Later on 2026-12-08, a whole-run allocator trace of that worst case found its largest transient in the private
teacher-forced score (full-size log-sum-exp and top-k temporaries over an 8,192-row step's logits). Scoring 2,048
rows at a time (bitwise the same results) let the prompt reserve be set per ETP degree: ETP4 1,824 MiB and ETP2 1,984
MiB (ETP1, bound elsewhere, stays 2,208): **+5.41%** KV pages at ETP4 (136,725 -> 144,127) and **+2.80%** at ETP2
(154,458 -> 158,776), with at least 996 MiB free on every GPU in the worst case and identical outputs.
[Results](docs/recipes/deepseek-v41-v100.md#prompt-reserve-per-etp-degree-after-a-chunked-score-2026-12-08)

A separate TP4/PP2 ETP2 experiment saved **540 MiB per GPU** by sharing expert
workspace banks at the same KV capacity. Ordinary quality scores matched
exactly, and the timing comparison found no established change.
[Shared expert bank measurements](docs/optimization-validation.md#deepseek-v41-pp2-etp2-shared-expert-banks)

DeepSeek-V4.1's `--kv-dtype rotorquant-iso64-norm4-h64` stores its compressed latents at 4 bits and the last 128 rows of its
sliding window at [8 bits](docs/recipes/deepseek-v41-v100.md#the-sliding-windows-rows) (4 before 2026-12-24); perplexity falls by
0.12%, speed is the same, and the results below were measured with 4-bit windows.

### Current DeepSeek-V4.1 deployment

The deployed V100 service (TP8/ETP4, RotorQuant Q4, 200 W per GPU since 2026-12-08 (185 W before), `--draft-method dspark --mtp-drafts 5`)
drafts below 13 streams (since 2026-12-22 with the rows shared by confidence; before: one depth per stream count).
Every stream drafts five tokens, and the drafts the checkpoint's confidence head thinks likeliest to be kept share the
verify rows of the round: `6/16`, `8/12`, `8/14/16`, `16`, `16/24`, `24`, `24/32` and `16/24/32` rows for one to eight
streams (eight took 32 before 2026-12-24), where the device picks one of the listed counts each round, then 32 up to eleven
streams and 40 for twelve.
In rounds of up to four streams a reply that repeats earlier text of its own request also drafts on from that text, up
to 15 tokens ([Rows by confidence](docs/recipes/deepseek-v41-v100.md#rows-by-confidence-2026-12-22)). While a prompt
fills over several turns, rounds run ordinarily from six admitted requests
([Drafting beside a long prompt](docs/recipes/deepseek-v41-v100.md#drafting-beside-a-long-prompt-2026-12-22)). These
are the code defaults at every ETP degree, measured at ETP4 only, so production needs no environment settings for them;
the startup log prints the effective values. `TENSORFOLD_DS41_EXPERIMENT_DRAFT_ROWS`,
`TENSORFOLD_DS41_EXPERIMENT_COPY_DEPTH`, `TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH` and
`TENSORFOLD_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH` override them one by one for experiments
([DSpark settings](docs/recipes/deepseek-v41-v100.md#experimental-dspark-at-native-context)).
Past the candidate-pool cutoff the pool layers score a prompt row's pool only, not the whole context
([Prompt index scans at long context](docs/recipes/deepseek-v41-v100.md#prompt-index-scans-at-long-context)).
`--dspark-fixed-depth` calibration keeps its former bucket and runs without a bypass width. `--drafter` takes the FT
bundle directory or a llama.cpp DSpark GGUF file (the 1214 `DeepSeek-V4.1-Flash-1214-DSpark.gguf` loads bitwise equal
to DeepSeek's official 1214 head on CPU). The 1214 uncensored GSQ-RCO IQ2_XXS checkpoint with that drafter passed
the V100 serving checks (vision, parallel tool calls) with corpus-v1 perplexity 3.1287 / 2.1747 against the 1017
checkpoint's 3.2078 / 2.2388 ([The model](docs/recipes/deepseek-v41-v100.md#the-model)). On the V100 hybrid
cube mesh, the decode sums use a hierarchical all-reduce: a reduce-scatter inside each fully connected quad, an exchange
with the paired GPU of the other quad, then an all-gather inside the quad, so every hop is one NVLink
([Hierarchical decode sums](docs/recipes/deepseek-v41-v100.md#hierarchical-decode-sums-2026-12-21)). A decode layer of up
to 64 rows runs one kernel launch per stage, the DSpark head runs on the same kernels, and weights are read so that they
do not push the kernels' machine code out of the L2 cache. Against the build before (`a89552d8` against `471e06a8`, 8K
prompts, 1-16 requests) decode per stream is 16-40% faster, prefill between 0.3% slower and 4% faster by cell, and
the KV pool 21% larger. Teacher-forced prefill scores are equivalent; the decode scores' change (+0.0012 nats a token, 95% interval
-0.0034 to +0.0057) is inconclusive
([One launch per stage of a decode layer](docs/recipes/deepseek-v41-v100.md#one-launch-per-stage-of-a-decode-layer-2026-12-22)).
DSpark verify rounds feed the routed-expert balancer's decode loads without host waits on the serving stream; that left
decode within 0.2% at C1-C12
([Decode launch and dense-kernel reductions](docs/recipes/deepseek-v41-v100.md#decode-launch-and-dense-kernel-reductions-2026-12-21)).
The host also needs
the [required host settings](#required-host-settings-for-deepseek-v41-on-v100). Some project records call this
profile "W8 drafting"; by the naming above it is bypass width 9.

## Development governance and repository status

The maintained fork follows the `python-0.6` branch of
[upstream TensorFold](https://github.com/ashhart/TensorFold). Start with
[CONTRIBUTING.md](CONTRIBUTING.md) and [repository instructions](AGENTS.md).
The [documentation index](docs/README.md) links the
[ProviderOne design](ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md),
[implementation status](docs/providerone/implementation-status.md), and
[adaptive V100 evidence](docs/fork-reference.md#v100-sm70-adaptive-development-status).

## License and contributors

TensorFold is Apache-2.0 from 0.6.0. See [LICENSE](LICENSE), [NOTICE](NOTICE),
the [third-party notices](THIRD_PARTY_NOTICES.md), and the
[historical MIT notice](LICENSES/MIT.txt). Checkpoints and draft models are
subject to their own license terms.

Thanks to the [TensorFold contributors](docs/fork-reference.md#contributors).
