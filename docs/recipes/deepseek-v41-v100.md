# DeepSeek-V4.1-Flash on eight V100s (TP8/ETP4)

TensorFold's CUDA lane for DeepSeek-V4.1-Flash-1017 on eight V100 (SM70) GPUs, without a vLLM runtime: attention and
dense layers TP8, routed experts ETP4 x EP2. It serves the OpenAI-compatible server of the other V100 lanes.
Status: development lane, qualified on one host only (SC117: 8x V100 32 GB, 180 W cap). Image
`tensorfold-v100:py315-app-48c51356-pillow13` (`67b43e682057`).

## The model

- Backbone: GSQ-RCO IQ2_XXS GGUF (four shards, routed experts IQ2_XXS / IQ2_XS / IQ1_M, dense Q8_0 / Q5_K).
- Engram: the separate IQ4_NL Engram GGUF (103 GiB). It is mapped into **host RAM only** and registered read-only
  with every GPU. Only the rows a step uses reach the GPU, in a 96 MiB per-step working buffer. VRAM residency is 0 B.
- Model directory: the base `config.json` plus `quantization_config: {"quant_method": "gguf"}`,
  `gguf_file` (first backbone shard) and `engram_file`, with `tokenizer.json`, `tokenizer_config.json` and
  `chat_template.jinja` copied (not symlinked) into the directory. Paths outside the model root are refused.

## Launch

```sh
python tools/launch_cuda_tp.py --gpus 0,1,2,3,4,5,6,7 -- /models/ds41-tf --backend cuda \
  --name deepseek-v4.1-flash --parallel 32 --context 65536 --prefix-host-bytes 17179869184 --port 8000
```

The container needs `--ipc host --ulimit memlock=-1:-1 --cap-add IPC_LOCK` for the host-mapped Engram table and the
pinned prefix tier. With warm extension and page caches, the C24/C32 matrix server became ready in about 45 s.
The C1/C8/C16 server took about 85 s with disk reads during startup. The earlier startup study measured 47-48 s
warm, down from 144-375 s, and 126 s with model pages dropped, down from 166 s. Every rank maps the Engram table
read-only straight from the GGUF file (its page-cache pages are the one
host copy; no second 103 GiB copy) and registers it on a thread while the weights load through pinned staging
buffers; the host tier's slab pins beside the warm-up; the decode graphs take about 9 s. Each rank prints one
`startup (...)` line with every phase's start, wall time, CPU time and storage reads. A first start that has to
JIT-build the native extensions builds all six at once (about 210 s of compilation, measured on the CPU, against
713 s one after another). The model file must not be rewritten in place while a server runs: its pages are the
registered Engram table.

| Flag | DeepSeek-V4.1 SM70 |
| --- | --- |
| `--parallel N` | 1-32 concurrent streams. Requests beyond N wait in the queue. |
| `--context N` | Admitted context per stream (default: the model's maximum). The text-only matrix at `--context 65536 --parallel 32` reported 7,775,360 tokens in the shared KV pool. |
| `--prefix-host-bytes B` | Pinned host tier for evicted prefix points, shared across ranks (Gemma 4 SM70 sizing; `0` disables). |
| `--queue-timeout-s S` | Bounds the queue wait (503 after). |
| `--no-graphs` | Eager decode, for A/B checks only. |
| `--vision` | Image input (needs `mmproj_file` and `vision_bias_file` in `config.json`; see "Image input"). |

## What runs

- Decode: startup CUDA graphs for batches 1-16, 24 and 32. Capture happens at startup, never lazily. Each batch has
  index-score classes 8192 / 32768 / `--context`, sized by the batch's live maximum length. Decode also uses small
  all-gathers and an LL row all-reduce for small sums, a compact device greedy argmax with batched round sampling
  (one host wait per round), and expert-major routed experts (the friend's EM3 kernels, bit-exact with the per-6-row
  op) below 128 rows.
- Prefill: each routed-expert forward with 128–1,024 rows reads the original GGUF expert weights directly, using
  the same exact arithmetic as the TurboMind lattice. Larger forwards retain the canonical lattice path.
  Both exact paths keep FP32 gate and up projection results before SwiGLU. The Q8_1 activation path remains
  selected below 128 rows. Prefill also uses fused sparse attention (the friend's patch 181 at 8 heads per rank)
  and dmv13 dense GEMMs with exact FP32 Q5_K restore coefficients.
- Scheduling: decode runs during prefill in automatic layer groups under the 175 ms policy, with half-layer prompt
  units.
- Prefix cache: points are kept only at V4.1 message boundaries; 8192-token chunk ends are not kept. The newest
  conversation's last-message point is protected. Evicted points spill to the host tier and are restored
  byte-exactly. On a 13-turn agent session, total time was 16.3 s cached against 81.0 s cold.

## Measurements

10-cell matrix on SC117 (`tools/matrix_benchmark.py`, frozen `plan-ds41-v1`, 512 output tokens per request, greedy,
one repeat per cell, 180 W, `--parallel 32 --context 65536 --prefix-host-bytes 16G`, source `a7ba45a4`). C1/C8/C16
and C24/C32 used separate server sessions. Ten requests across five cells rendered 2 to 27 tokens above the
planned length. The reference is the frozen 1Cat-vLLM deployment on the same host at 180 W with its configured
1,048,576-token context and the same benchmark plan. The first three measurement columns show TensorFold vs 1Cat.
These measurements describe the tested deployments and workloads. One repeat per cell leaves between-session
uncertainty unresolved.

| Cell | Prefill tok/s | Decode tok/s per user | Output tok/s, whole run | TensorFold p99 token gap (ms) |
| --- | --- | --- | --- | ---: |
| C1 4K | 3850 vs 2383 | 71.1 vs 60.6 | 62 vs 50 | 15.6 |
| C1 16K | 4297 vs 3305 | 68.2 vs 59.0 | 45 vs 38 | 16.3 |
| C8 4K | 3526 vs 1484 | 36.1 vs 35.3 | 207 vs 127 | 168.7 |
| C8 16K | 4071 vs 1460 | 29.4 vs 32.0 | 96 vs 42 | 167.9 |
| C16 4K | 3371 vs 1719 | 22.1 vs 24.0 | 239 vs 164 | 170.8 |
| C16 16K | 3962 vs 1616 | 18.4 vs 27.1 | 102 vs 48 | 175.1 |
| C24 4K | 3214 vs 1839 | 16.1 vs 17.3 | 253 vs 183 | 171.6 |
| C24 16K | 3847 vs 1943 | 12.2 vs 16.4 | 103 vs 58 | 176.1 |
| C32 4K | 3075 vs 1936 | 13.2 vs 14.5 | 263 vs 196 | 174.5 |
| C32 16K | 3793 vs 1636 | 11.0 vs 27.2 | 104 vs 50 | 175.7 |

All admitted TensorFold replies streamed concurrently. Whole-run output rose in all ten cells, while median
per-user decode was lower in seven. The largest observed TensorFold token gap was 260.8 ms at C24 4K.

### Direct routed prefill experts

On SC117 at 180 W, image `67b43e682057`, `--parallel 32 --context 65536 --prefix-host-bytes 16G`, four
independent processes compared the published `1c093114` build with `2394c8a7` in A/B/B/A order. The short HTTP
test used greedy one-token completions over cold token-ID prompts and over prompts with a verified 4,096-token
cached prefix. At 128, 256, 512, 768, 1,023 and 1,024 uncached rows, equal weighting of cold and resumed cases
gave 12.04% lower time to first token (95% session interval 11.66–12.41% lower). All 360 short responses matched
by output hash. Seven independent native operator tests and 25 eight-rank full-logit comparisons passed, with
bitwise logits in the covered forward cases. The 96-row cold control and 1,025-row resumed control had higher
TTFT point estimates of 3.41% and 0.33%, respectively. Their familywise intervals included no change.

The same sessions ran all 10 greedy 4K/16K serving cells. C1 4K median decode went from 71.106 to 70.893 tok/s,
a 0.30% loss (familywise interval 0.17–0.43% lower) accepted for the short-prefill gain. C1 16K's point estimate
was 0.32% lower and its familywise interval included no change. The largest other decode point decrease was
1.77% at C16 16K, also within an interval that included no change. The aggregate prefill and decode intervals
included no change. The largest cell p99 token gap on the candidate was 177.7 ms, and the reported
text KV pool held 7,775,360 tokens in every session. A warm-extension candidate was ready in 50 s, compared with
55–56 s for the ordered reference sessions. The other candidate session took 150 s, including a 98.1 s build
of the unchanged small-gather extension. These measurements cover the stated greedy workloads and configuration.

In a separate `--vision` A/B pair, the first 16K prompt started while 23 other requests were decoding. The
background p99 token gap was 189.8 ms on the control and 183.7 ms on the candidate. Three subsequent mixes of eight
128–1,024-row prompts with one live decoder measured 15.77% higher aggregate prefill and 16.38% lower
per-request TTFT (geometric means). The observed maximum token gap within those prefill windows was
196.1/164.2/164.8 ms for the control and 193.6/192.7/193.8 ms for the candidate. With fewer than 100 gaps per
window and one server process per arm, these samples describe pacing in those workloads. Both builds passed
all seven image checks, served both extreme 1,024-token image orientations, and reported the same
6,677,248-token vision KV pool.

## Quality gate

Two `tools/quality_eval` repeats on `corpus-v1.ds41` were bitwise identical. Against the `e68d06a3` measurement
for the previous published lane, the 95% intervals for the NLL delta were [0, +0.00388] prefill and [0, +0.00112]
decode, both inside the predeclared 0.005 nats/token equivalence margin. Against the initial `p1` baseline,
prefill d was -0.00015
(CI [-0.00782, +0.00726]) and decode d was +0.00271 (CI [-0.00032, +0.00622]). Both comparisons with `p1` were
inconclusive at that margin. The known-answer check scored 9/10 with thinking off and 10/10 with thinking on.

## Image input (`--vision`)

`--vision` serves OpenAI `image_url` content parts (data URLs; public HTTPS URLs also with `--vision-urls`) in user
messages and tool results. The model directory's `config.json` names the mmproj and the vision router bias:

```json
"mmproj_file": "/models/ds41-gsq-rco/mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf",
"vision_bias_file": "/models/ds41-gsq-rco/exp_probs_b_vl.f32"
```

- Prompts: DeepSeek's V4.1 encoder renders each image part as one `<｜deepseek_image｜>` (id 129264) in block order,
  the message's parts joined with `\n\n`. Request text that spells the placeholder is refused. Each placeholder
  expands to the image's span, `[START] ([IMAGE] * w + [NEWLINE]) * h + [END]`, at most 1024 tokens per image
  (upstream's resize plan, Pillow `ImageOps.pad` with grey 127). Unlike the friend's server, EXIF orientation is
  applied before the plan. `--vision-max-images` (default 4) and `--vision-image-tokens` (default 4096) bound a
  request.
- Tower: the mmproj ViT (32 x 1024) and 3 x 3 aligner on GPU 0 of rank 0, the friend's patch-150 numerics (BF16
  weights widened exactly to FP16, FP16 GEMMs with FP32 accumulation, FP32 residual, norms and RoPE). It is loaded
  before the KV pool is sized and warmed at startup on the plan's 9,189-patch bound. Rank 0 encodes and broadcasts
  each prompt chunk's image rows to the other ranks. While other streams decode, an encode runs in groups of
  tower blocks under the 175 ms policy, as prompt chunks do.
- Backbone: image rows replace the image token's embedding. They route their experts with the vision bias
  (`exp_probs_b_vl`), and they are dead Engram n-gram members (`valid & ~image`), as upstream does. Text-only
  steps run exactly the text model's kernels.
- Prompt cache: an image span's positions carry ids derived from the image's pixels (sha256), so a kept point is
  reused only by a prompt with the same images. Points stay at message boundaries. Prompt scoring
  (`/v1/tensorfold/score`) stays text only.

Measured on SC117 (180 W, image `67b43e682057`, `--parallel 32 --context 65536 --prefix-host-bytes 16G --vision`,
source ds41-vision2 1921ae48):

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

## Not yet

DSpark drafting is not merged into the serving lane.
