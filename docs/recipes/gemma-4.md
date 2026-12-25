# Gemma 4 26B-A4B (`gemma4`)

The dense E2B model and DFlash2 companion have a separate
[CUDA integration recipe](gemma-4-e2b.md). The architecture, tokenizer template,
context and performance results on this page apply to 26B-A4B.

CUDA DFlash sampled requests use standard rejection sampling; greedy serial identity remains required. Fixed seed/configuration and cache reuse reproduce the drafted request, while sampled serial/drafted or different proposal-precision tokens may differ. Historical measurements below retain their source and scope. See [migration validation](../records/rejection-sampling-validation.md) for outstanding qualification gates.

## Native CUDA trial

The CUDA implementation reads original MLX affine 4/6-bit projections in groups of 64, including the original 6-bit tied embedding/head and expert down projections. It does not requantize the checkpoint. The separate `z-lab/gemma-4-26B-A4B-it-DFlash` companion retains BF16 weights by default (`--drafter-bits 16`). With a BF16 tied target head, as in the native CT profile below, `--drafter-bits 8` runs it on private FP8 copies (E4M3, one scale an output row) of its projections and head, changing proposals only. The original affine checkpoint's 6-bit tied head requires `--drafter-bits 16`. Proposals are verified by the target before publication, so replies retain their target semantics. CUDA currently requires `--parallel 1` and BF16 KV. Tensor/expert parallelism is outside this initial implementation. The separate native CT NVFP4 path below requires SM12.x.

For `--drafter-bits 8`, model initialization prepares the existing native prompt
and decode providers after constructing the validated private FP8 copies.
Compilation and module loading count toward startup; failures stop construction
before serving becomes ready. Preparation does not generate proposals or touch
KV history. BF16 proposal loading and the provider kernels are unchanged.
[Qualification](../records/optimization-validation.md#gemma-fp8-provider-preparation-2026-10-23)
records fresh ARM CPU/native and full-model checks. On the pinned native NVFP4
GB10 profile, six paired blocks selected prepared FP8 drafting: cached decode
improved 20.96% (pointwise 95% interval 15.27–26.94%), with positive bounds in all
eight required decode cells and 14.97% longer startup. The original affine
checkpoint with its quantized tied head still requires bits 16; earlier images
and measurements retain their separate scope.

For a local complete mixed4/6 snapshot and matching companion:

```sh
tensorfold serve /models/gemma4 --backend cuda --drafter /models/gemma4-dflash \
  --drafter-bits 16 --draft-rows 16 --parallel 1 --context 0 --vision \
  --host 0.0.0.0 --port 8888 --name gemma4-26b
```

For Harness, keep the bundled container entrypoint (`cuda_entrypoint.py` → `tensorfold_harness.py`)
and add `--thinking-budget 0` to delegate budgets to individual requests. The CLI enables thinking
by default, subject to a checkpoint-fixed template. Count-only image requests may exceed the
context window; generation enforces the context limit and both paths enforce media limits.

The checkpoint's chat template and generation metadata remain authoritative. The zecanard mixed4/6 template fixes thinking on; an explicit conflicting request is refused. Use a template override to select different behavior. Image/video inputs use the local standard Gemma processor, without executing checkpoint Python. Multiple clips in one request currently require equal sampled frame counts; unequal counts are refused before preprocessing. On GB10, configure `TENSORFOLD_MEMORY_RESERVE_GIB=16`; system `MemAvailable` governs unified-memory admission. Full-model CUDA startup, output and throughput checks for this mixed4/6 path remain pending; the original Apple implementation has separate historical results. The separate NVFP4 release has its own evidence below.

## Original AEON NVFP4 on CUDA

The current integration candidate captures text decode/verification graphs over persistent KV. Startup prepares the smallest attention grid for each width; larger grids capture on first use. Prefill and visual-block forwards remain eager. On GB10, runtime source `d19d807a` passed 460 installed CPU checks, 23 native DFlash checks and eight 512-token identity cases. Remaining numerical, full-context, media and comparative performance runs were waived for the accepted deployment; no new performance winner is claimed. Retain the source/image scope of the historical results below.

`AEON-7/Gemma-4-26B-A4B-it-Uncensored-NVFP4` stores individually calibrated compressed-tensors NVFP4 projections. TensorFold preserves the original FP4 code/block-scale bytes and input/weight global calibrations. It executes the declared FP4 activation math on SM12.x, with bounded GPU packing during load. The original BF16 tied embedding/head, custom BF16 router weights, vision tower and projector remain unquantized. `--precision full` is refused for this path rather than silently changing the declared activation math.

Use a complete local NVFP4 snapshot and the same BF16 DFlash companion:

```sh
tensorfold serve /models/gemma4-nvfp4 --backend cuda --precision checkpoint \
  --drafter /models/gemma4-dflash --drafter-bits 8 --draft-rows 5 \
  --parallel 1 --context 262144 --vision --host 0.0.0.0 --port 8888 \
  --name gemma4-26b --thinking --thinking-budget 0 \
  --chat-template deploy/gb10/gemma4-chat-template-google-4d7ae498.jinja
```

The checkpoint ships Google's launch template, which renders OpenAI tool results as a `<|turn>tool` turn and drops the thought of tool-call turns. `--chat-template` selects Google's current template (`google/gemma-4-26B-A4B-it@4d7ae498`, SHA256 `ae53464b…`). It renders tool results in the trained `<|tool_response>` format and keeps current-turn `reasoning_content` in tool-call turns. [Provenance and prompt differences](../records/gemma4-cuda-validation.md#chat-template-googles-current-template) list what changes. [`gemma4-chat-template-tensorfold-20261218.jinja`](../../deploy/gb10/gemma4-chat-template-tensorfold-20261218.jinja) is the recommended template for both lanes ([what it changes](../records/gemma4-cuda-validation.md#chat-template-tensorfold-20261218); live-checked on the V100 lane, not yet run on GB10, whose command above still selects Google's). The server renders Google's template and its four Harness derivatives in time linear in the message count: for these exact files the two forward scans stop at their first match (identical text, `tests/test_gemma4_chat_template_linear.py`); a 661-message tool session renders in 0.12 s instead of 0.93 s (CPU). For Harness, retain the standard compatibility container entrypoint described above. This template accepts the thinking switch. This profile enables thinking by default with no server-side thinking-token limit (`--thinking-budget 0`). Harness controls thinking and budgets per request; `chat_template_kwargs.enable_thinking=false` disables it for an individual request. EOS and sampling defaults come from its generation metadata. Gemma has no Flash Next n-gram tables to offload. The initial native path uses fixed row-independent FP4 K reductions, the publisher's BF16 router input order with FP32 logits/softmax, single-cast learned RMS norms, BF16 GeGLU activation/product boundaries, and ascending-expert BF16 weighted accumulation. Serial/DFlash equality is scoped to this TensorFold arithmetic; cross-engine bit identity is not claimed.

`--kv-dtype` selects this target's full-attention KV format (its five K=V layers): `bf16` (the default) stores each
position's raw key row and FP32 reciprocal RMS (1,028 B per KV head); `rotorquant8-norm` (RotorQuant Q8, 660 B) and
`rotorquant-iso64-norm4` (Q4, 340 B) store five 128-value RotorQuant groups per head: the unit-RMS value row in four
groups plus the RoPE'd rotary key columns, each packed Lloyd-Max codes with one FP32 scale (the Flash Next codecs).
At the native 262,144-token context the live full-attention KV is 2.51 GiB (BF16), 1.61 GiB (Q8) or 0.83 GiB (Q4),
and the default prefix archive (three copies of the live state) shrinks by three times that saving;
`--prepare-global-prompt` scratch is 0.625 GiB instead of 1.0 GiB. Sliding-window rings and the DFlash companion
stay BF16. Decode and DFlash verification read the codes inside the attention kernel; prompt chunks with
`--prepare-global-prompt` decode the prefix once per layer into the scratch (the same decoded bits). The kernels are
built so every forward split, rollback, prefix-archive restore and graph replay keeps one arithmetic, as with BF16;
the GPU tests asserting this (`tests/cuda/test_gemma_rotorquant_attention.py`, 131 with the BF16 regression set) pass
on GB10 (Triton 3.9.0; the prepared path reads its scratch as bytes so both paths get one MMA operand layout). Quantized formats
change output: the stored keys and values carry the codec's error, and queries fold the learned key-norm weight
before one BF16 rounding ([kernel contract](../../src/tensorfold/families/gemma4/cuda/rotor_attention.py)).
Only this compressed-tensors NVFP4 checkpoint accepts RotorQuant here; it is refused with Sparkulator
(`--spark-*`), ModelOpt or MLX-affine checkpoints, the dense E2B route and `rotorquant-iso64-norm4-h64` (the
`--tp 8` V100 format). GB10 production runs Q8 since 2026-12-10 (image of f6a55496, production flags, a one-session
prefix cache `--prefix-cache-bytes 3257925632`): startup estimate 27.49 GiB against BF16's 37.53 GiB with the default
three-copy archive (cap 40 -> 30 GiB); single-request greedy decode BF16 -> Q8 (one run each): no context 78.5 -> 76.5
tok/s, 5K tokens 67.8 -> 64.8, 42K 55.7 -> 57.3-58.7, 169K 32.2 -> 37.3; cold 169K prefill 168.5 -> 123.6 s. Model
quality against BF16 (teacher-forced corpus-v2) and long-context recall are pending; Q4 is unmeasured on GPU.

The GB10 [Compose profile](../../deploy/gb10/compose.gemma4.yaml) preserves the Harness entrypoint, LAN port 8888, model ID `gemma4-26b`, resident vision and BF16 KV without Docker RAM/CPU quotas. Its current defaults are a 16 GiB host reserve, ten compilation/OMP/MKL workers, cpuset `5-9,15-19`, prepared FP8 DFlash, five verification rows, one request lane and the native 262,144-token context. The bits8 selection is scoped to this native CT export's BF16 tied target head. These resource and context settings have explicit `TENSORFOLD_*` parameters in [gemma4.env.example](../../deploy/gb10/gemma4.env.example); set them for the actual host and retain the selected region's limits. The profile mounts the shipped Google template from its own directory read-only and passes it with `--chat-template`; keep the template beside a copied compose file. Copy the environment example to a host-owned file and set the qualified immutable image, complete pinned model/drafter directories, cache and GPU UUID:

```sh
docker compose --env-file /path/to/gemma4.env -f deploy/gb10/compose.gemma4.yaml config --quiet
docker compose --env-file /path/to/gemma4.env -f deploy/gb10/compose.gemma4.yaml up -d
```

The persistent service uses Docker's `unless-stopped` restart policy and its existing health check. A finite qualification worker closes its container at completion; do not use that worker or a short detached launch command as the lifetime owner of production serving. Preserve the host's VBoost and clock policy, acquire the maintained GPU admission for the deployment transition, and keep any faulty-image production hold until the fixed image's required gates close. A rendered configuration or successful startup does not establish full-context, output-quality or performance qualification.

The example's five rows permit four DFlash proposals. A bounded GB10 comparison of 3/5/11/16 rows selected five for the tested short code/chat workloads; longer prompts and other workloads require their own measurements. The final installed image passed 461 CPU and 50 CUDA cases, full-token serial/DFlash identity, Harness counting, streaming, image/video and enforced strict tools. Four 512-token coding requests observed 64.49–74.41 decode tok/s with DFlash versus 41.16–41.37 serially. A separate 200-request source comparison retained every reference token and observed about 76 code and 55 chat tokens/s through the warmed engine at context 4096. R16 head reuse clearly improved both source workloads over the original head; its ranking against R8 remains inconclusive, rather than equivalent. [Validation and immutable receipt](../records/gemma4-cuda-validation.md) record the exact checkpoint, image, workload and limits. Preserve the host's Docker affinity policy and verify actual process/cgroup affinity before measuring, as described in the [deployment guide](../../deploy/gb10/nvfp4.md). Current qualification uses ten CPUs; historical twenty-CPU results retain their original scope. Earlier affine smoke results and Apple measurements do not qualify this NVFP4 path.

## Eight V100s (TP8/ETP4)

The AEON compressed-tensors NVFP4 export also runs on eight V100-SXM2-32GB GPUs (SM70, one host) through
the separate provider in `src/tensorfold/families/gemma4/sm70/`, selected by `--tp 8`. Every rank is an
ordinary `tensorfold serve` process supervised by `tools/launch_cuda_tp.py`; rank 0 serves HTTP and drives
the others over same-host control pipes. The launcher starts each rank with its host threads bound to its GPU's
NUMA-node CPUs (`python -m tensorfold.cuda.numa_memory`; logged and left unbound when the NVIDIA PCI topology is
not observable). The binding's throughput effect on this lane is not measured.

Layout: sliding attention TP8 (two query heads and one KV head per rank), full attention two query heads
per rank with its KV head replicated over four ranks, dense MLP 272/256 rows per rank, routed experts
ETP4 x EP2 (64 experts per rank, intermediate slice 176). Decode rows all-gather FP32 partials and sum them
in rank order (from 16 attention rows / 8 FFN rows a rank-ordered FP32 bulk all-reduce, the same bits); prompt
rows all-reduce. From 3 decode rows the dense MLP runs on a second stream beside the router and routed experts
(parallel branches inside the round graphs, joined before the FFN sum: the same kernels and bits), as DeepSeek V4.1
runs its shared expert. Measured on 2026-12-19: never using the second stream gave 0.984 of the C1 speed, using it from one row 0.999, so three rows stay. The DFlash companion is split the same way (four query heads, one
KV head, MLP 704 per rank) and borrows the vocabulary-parallel BF16 target head.

Arithmetic (`gemma4-sm70-w4a16-v1`): exact original FP4/E4M3 weights decoded in-kernel, FP16 activations
into projections (W4A16; the checkpoint's FP4 activation calibration requires SM12 FP4 tensor cores),
FP32 residual stream, norms and reductions, FP16 KV, WMMA split-key attention, BF16 head with the final
softcap once. Decode/verify rows use FP32-activation GEMVs; prompt rows use exactly dequantized FP16
weights on cuBLAS tensor cores. Bit identity with GB10 is not claimed.

```sh
TF_SMALL_GATHER_BYTES=262144 python tools/launch_cuda_tp.py --gpus 0,1,2,3,4,5,6,7 -- /models/gemma4-nvfp4 --backend cuda \
  --precision checkpoint --drafter /models/gemma4-dflash --drafter-bits 8 \
  --parallel 8 --context 262144 --name gemma4-26b-a4b --thinking --thinking-budget 0 \
  --chat-template deploy/gb10/gemma4-chat-template-tensorfold-20261218.jinja --host 0.0.0.0 --port 8000
```

Gemma 4 26B-A4B sometimes loops inside its thought for 100K tokens or more ("Actually, '...' Final. Actually,
'...'"). Add `--thinking-loop-guard` to either lane's command (GB10's `tensorfold serve` above or this launcher's
arguments after `--`; it reaches every rank's `serve`, and rank 0's server applies it) to close a looping thought as
a thinking budget would; it is off by default, a request's `thinking_loop_guard` overrides it, and a reply it cut
reports `tensorfold.thinking_loop` ([API](../api.md#thinking-loop-guard)). Its thresholds were calibrated offline
on recorded roleplay thoughts of this model (no ordinary thought cut, every recorded loop caught); coding and
mathematics thoughts are not calibrated. The V100 production server runs it since 2026-12-19 (now `fab3d03f`, live trial;
no close verified yet); GB10 has not run it.

`TF_SMALL_GATHER_BYTES=262144` selects the NVLink small all-gather for the per-layer FP32 partial exchanges
(measured 6.2 -> 5.0 ms per serial decode step); the provider sets it by default, so the prefix is optional. `--drafter-bits` is `8` (private per-row INT8 W8A16 copies, the default since 2026-11-19) or `16` (original BF16 companion);
at 3 rows and `--parallel 8`, 4K, two repeats, greedy/sampled per-request decode at C1 and C8 measured 283/251 and
80/64 tok/s with INT8 against 277/243 and 79/66 with BF16;
`--draft-rows` 2-16 (default 6 since 2026-12-19: rounds of 1 or 2 requests choose 3 to 6 verify rows per round from
recent draft acceptance and GPU-timed costs, rounds of 3-6 requests verify 3 and wider ones 2; the static-rows history
below predates adaptive depth); greedy DFlash replies equal serial replies bitwise for 2-8 rows (wider
verify blocks use 256-key attention chunks). Rounds of 1 or 2 requests also take lookup rounds of 8 or 16 rows when a
reply copies its prompt or itself (prompt lookup, no flag; 16-row rounds attend in 8-row parts, so their replies stay
bitwise the serial ones): a reply that rewrites a 9,000-character module decoded 2.29x faster at C1 (README D4). On the C1 greedy serving matrix (4K-64K prompts, `--context 66048`)
scored with the server session as the unit, `--draft-rows 3` decoded 3.8% faster in aggregate than 5 with
identical replies and no prefill regression, and 0.5% faster than 4; 4 rows decoded 3.3% faster than 5 but one
4K prefill cell scored 1.3% slower, and 2 rows were slower (see the
[README results](../records/measurement-archive.md#gemma-4-26b-a4b-aeon-nvfp4-on-eight-v100s-2026-11-15)). A 2026-11-19 sweep on the current engine
(`--parallel 8`, 4K prompts, two repeats, greedy / sampled per-request decode tok/s at C1 and C8) confirmed 3:
2 rows 261/234 and 82/66, 3 rows 284/252 and 80/67, 4 rows 283/244 and 76/64, 5 rows 269/241 and 67/57,
6 rows 241/217 and 60/52. Greedy and sampled requests draft: every verify row is sampled from the target with the
request's position-keyed sampler and a proposal is kept only when it equals the sampled token, so a sampled reply
is exactly the serial (`"draft": false`) reply. Requests with grammar constraints (`response_format`, strict
tools) draft too: the grammar keeps the proposals some path can take and each kept row is sampled under its path's
mask, the serial masked sampler's choice. Requests with penalties decode serially.
Sampled decode rows draw on the GPUs: a positive-temperature request without grammar, penalties, log probabilities or
a forced reply takes each verify row's keyed draw on the device, each rank on its vocabulary shard
(`tensorfold.cuda.device_sampling`, shared with DeepSeek V4.1). Top-k off uses DeepSeek V4.1's keyed nucleus draw.
`top_k` 1-128 (the checkpoint default is temperature 1.0, top-p 0.95, top-k 64) all-gathers each rank's top-k score
keys, takes the exact global top k (equal scores in token order) and replays the host sampler's top-p and min-p
arithmetic term by term before the same keyed Gumbel draw. Verify rounds and wider serial rounds no longer gather
complete 262,144-entry FP32 rows; plain serial rounds of up to 16 rows already gather them inside the graph and draw
on rank 0's GPU; neither waits for rank 0's CPU sampler. A larger `top_k`, grammar, penalties (including
`logit_bias`), log probabilities and a prompt's first token keep the host sampler. A seed gives the same tokens as the
host sampler except where the GPU's FP64 `log` (the Gumbel noise) or `exp` (top-p weights) differs from the host's in
the last bit at a near tie, the contract DeepSeek V4.1's device draw already has. CPU tests (Triton interpreter, up to
eight simulated ranks) match every draw and support with the host sampler; GPU speed and seeded-reply checks are
pending.
`--no-graphs` selects eager execution.

Prompt-prefix reuse is automatic: a request resumes from the longest kept prompt state its prompt extends (a
previous turn of the conversation, a shared system block, an edited later message), at any temperature, and
reports the reused tokens as `usage.prompt_tokens_details.cached_tokens`. States are kept at prefill chunk
boundaries (multiples of `--prefill-rows`, default 1,024) at or before the template's message starts and the prompt
end, at each prompt's exact end, at its reply-start boundary (before the generation prompt's
`<|channel>thought\n` opener, or the empty channel without thinking: the templates render earlier model messages
without it) and at the end of a tool-call reply without reasoning (the Harness templates render it back in the
agent's next step). A next turn or agent step resumes at whichever its re-rendered prompt still shares, instead of
the chunk boundary below it (up to 1,023 prompt tokens, plus the previous reply where it is rendered back). A request
resumed at a chunk boundary computes exactly the chunks a cold prefill would; one resumed at an exact end, a
reply-start boundary or a reply end may differ from its cold prefill in the last bits (accepted 2026-12-09, as on
DeepSeek V4.1), and an exact repeat computes no prompt row and replies exactly as the original request did. The
exception: an exact repeat whose end is only in host RAM, while a VRAM point lies fewer than 64 tokens before it,
resumes at that point (restoring the end copies the whole conversation's rows from host RAM, measured slower: see
[concurrent serving](../records/gemma4-sm70-concurrency.md#prompt-prefix-reuse)).
With thinking on, Google's template and the -20261119 Harness files render returned reasoning as
`reasoning + '\n<channel|>'`, never as the model wrote it, so an agent step resumes at the previous step's
reply-start boundary (or its exact end) and recomputes the previous reply and the tool results. The -20261208 Harness
files (T5, and `deploy/gb10/gemma4-chat-template-tensorfold-20261218.jinja`, this lane's template) render it as generated: a
client that returns `reasoning_content` then resumes past the previous reply, and the server keeps reply ends with
reasoning only with such a template.
A thinking-budget or required-call continuation of one request (its prompt holds the reply so far) resumes the request's kept prefix but keeps no state of its own. The prompt is hashed, and its message starts found, on the HTTP thread before it queues; kept states hold their token ids as compact arrays, not lists. A chat that follows its own `/v1/tokenize` reuses the counted token ids (`/stats` `prompt_reuse`). A streamed reply's reasoning/answer split and call hiding read only each round's new text unless it holds a `<`.
Kept conversations live in extra slots (sized at startup so their rings take 1/16 of the free device memory: 26 at
`--parallel 8`, at least `max(8, --parallel)`) and in the KV budget; the least valuable idle ones are
evicted when a request needs room. A pinned host-RAM tier (on by default: 64 GiB across the eight ranks, at most a quarter of MemAvailable;
`--prefix-host-bytes BYTES` sets it, `0` disables) keeps evicted points and restores them on a later hit. See
[concurrent serving](../records/gemma4-sm70-concurrency.md#prompt-prefix-reuse) for the design and measurements.
The tier is pinned whole at startup. On a host with proactive compaction off (the
[DeepSeek V4.1 host settings](../../README.md#required-host-settings-for-deepseek-v41-on-v100) are host-wide), compact
once just before each start (`sudo sysctl vm.compact_memory=1`): for DeepSeek V4.1's tier on the same host this cut
the startup pin from 147 s to 28 s. Gemma's own pin time with and without it is not measured.

`--kv-persist-dir DIR` (off by default; `--kv-persist-max-bytes BYTES` bounds the image per GPU, default the host
tier's share) keeps the retained conversations across a graceful restart, as on DeepSeek V4.1 (same image format and
code, `tensorfold.cuda.kv_persist`): at shutdown every kept chain is spilled into the host tier and each rank writes its
tier blocks (full-attention rows, FP16 ring snapshots, DFlash drafter rows and snapshots, rank 0's exact-end logits,
reply ends included) to DIR; the next startup restores them into the host tier before the first request, so a returning
conversation resumes from host RAM instead of prefilling again. A restored point is a byte copy of the host-tier point,
so it resumes exactly as it would have before the restart. The image restores only when the checkpoint and drafter
files (path, inode, size, times) and configurations, `--drafter-bits`, `--kv-dtype`, `--prefill-rows`, `--context`, the
KV writer format (`sm70/target.KV_FORMAT`) and the cache geometry match; otherwise every rank discards it and starts
cold. DIR is created 0700 and must be owned by the server user; rank 0 holds `DIR/.lock` while it runs (one server
per directory), and a rejected image is deleted, so use one directory per deployment, never DeepSeek V4.1's.
The write takes time at shutdown: the launcher waits drain (45 s) + 15 s + 30 s + 1.25 x the image bound per GPU at
100 MiB/s (DeepSeek V4.1's measured worst case) and logs it; with the default 64 GiB tier that is 192 s, so stop the
container with `docker stop -t 203` (`deploy/v100/compose.gemma4.yaml` sets `stop_grace_period: 203s`; Docker's 10 s
default would cut even the drain). Startup reads the image after the round calibration. Gemma's persist and restore
times are not measured yet (estimate from DeepSeek V4.1's rate: about 25 s each for a full 8 GiB-per-GPU tier), and the
restart has been tested on CPU only, not yet on the V100s.

`--parallel N` (1-32; `auto` means 1) serves up to N requests together through the shared CUDA scheduler
(`--parallel 8` is the tested setting: one request decodes as fast as with `--parallel 1`, and eight requests
of up to 200,000 reply tokens fit the KV budget at the full 262,144-token context): prompts prefill in
fixed 1,024-row chunks (`--prefill-rows N`, a multiple of 256 up to 1,024, the most the SM70 prompt kernels take, changes the chunk), round-robin
across waiting prompts, with one batched decode round (all decoding streams, padded to a graph bucket) between
chunks. While any stream decodes, a chunk runs in layer groups with a decode round between groups, so a
decoding stream waits for one group (target 160 ms with its round; 175 ms until 2026-12-05) instead of the whole chunk; the prompt's
arithmetic is unchanged (2026-11-20, a 30K prompt arriving with 7 decoding streams: decode gap p99 371 -> 180 ms,
the decoding streams progressed 2x faster, and that prompt's time to first token grew 14%; p99 at most 180 ms up
to 64K prompts, greedy and sampled). Since 2026-12-09 the groups are cut from DeepSeek V4.1's two-anchor prompt
cost model instead of the latest chunk's per-row cost: with 2 streams decoding on the V100s, a 1,024-row chunk after a
burst of short prompts ran in 2 groups instead of 5, time to first token and prefill were equal or better (32K:
7.58 s against 7.84 s), gap p99 at most 150 ms and replies identical. Its startup anchor is now timed on a second
warm-up forward, not the process's first, which had cut the first long prompt into one group per layer; L19 (8x V100
TP8, image of f729c3b5 against b1be3bbb): no measurable startup cost (rank-0 load 51.2/51.6 s against 52.1/51.4 s, KV
budget unchanged); the first 34K prompt after startup ran its first 1,024-row chunk in 2 groups (base 15, L18 29), TTFT
8.27 s against 8.38 s, gap p99 150.6 ms against 154.3 ms, replies identical. Startup captures a serial, a
serial-with-drafter-taps and a
DFlash round graph per bucket (1, 2, 3, 4, 6, 8, 12, ... up to N) and prints the per-rank KV budget. Each
admitted request reserves full-attention KV for its prompt plus `max_tokens`; one that does not fit waits for a
stream to finish. Every decode batch keeps the C1 arithmetic per stream (bitwise); see
[concurrent serving](../records/gemma4-sm70-concurrency.md) for the memory table, numerical contract and validation.
As on DeepSeek V4.1, each reply carries `usage.kv` (this conversation's context, the KV pool, what is reserved,
what a request can reserve now and the largest request that fits, in tokens) and its time to first token decomposed
(`fill_wait_s`, `prefill_wall_s`, `first_token_s`, `prefill_device_s`); `/stats` adds the pool in tokens,
`memory_waits`, `kv.memory.device_free_min_bytes` (the lowest free GPU memory after a prompt chunk) and a `dflash`
block with DFlash rounds and accepted drafts by batch width ([API](../api.md#statistics),
[concurrent serving](../records/gemma4-sm70-concurrency.md#memory)). A prompt's last chunk is read one round later, after the
decoding streams' tokens are delivered, so they no longer wait for its last layer group; outputs are unchanged.
Three more DeepSeek V4.1 scheduling changes are in, replies unchanged; together they measured decode tail +3.6%,
decode median +2.6% and prefill +0.8% on the 10-cell `--parallel 32` matrix, no cell slower
([concurrent serving](../records/gemma4-sm70-concurrency.md#scheduling)): run-ahead decode rounds (the next
round is staged on the GPUs from the current one's outputs and launched before rank 0 waits, where no host decision
is needed), drafting streams decoding serially while a prompt fills long with two or more requests admitted
(`TENSORFOLD_GEMMA_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH` overrides the width), and DFlash-versus-serial costs from each
round's own GPU time. DFlash rounds of eight or more requests verify at most 2 rows per request (narrower rounds keep
`--draft-rows`; `TENSORFOLD_GEMMA_EXPERIMENT_DRAFT_ROWS` overrides the rows by batch width): decode +3.4%, C32 16K
+6.5%, C1 and prefill unchanged, no cell slower, replies identical (G9D, 10-cell `--parallel 32` matrix).
`--kv-dtype` selects the full-attention KV format (K and V alike): `bf16` keeps FP16 caches (the CLI default,
10,752 B/token/rank), `rotorquant8-norm` stores RotorQuant Q8 (5,792 B/token: 16 instead of 8 full 262,144-token
streams fit; the Compose default) and `rotorquant-iso64-norm4-h64` Q4 (3,232 B/token). Sliding-window rings stay
FP16. Q8 measured no NLL loss beyond noise and is 0-16% slower than FP16 (most at 64K); see
[concurrent serving](../records/gemma4-sm70-concurrency.md#memory).
`--vision` accepts images and videos (`image_url`/`video_url` data URLs; `--vision-urls` is refused, as on the
single-GPU lane) with the Gemma processor's standard preprocessing: an image is at most 280 soft tokens (2,520
16-pixel patches), a video frame 70, a request at most 4 images across its history unless `--vision-max-images` /
`--vision-image-tokens` raise it, and 2 videos. The serving image needs torchvision (and PyAV for video): build the
media layer of [`deploy/v100/Dockerfile.media`](../../deploy/v100/Dockerfile.media) on the source SDK first (the production image
`fab3d03f` is the application wheel on `b6c3cbac` plus that layer, built from the current producer files: media
build receipts from older producer files are refused). Startup refuses `--vision` with
`--prefill-rows` below 280 (an image block is attended in one prompt chunk).

```sh
python tools/launch_cuda_tp.py --gpus 0,1,2,3,4,5,6,7 -- /models/gemma4-nvfp4 --backend cuda --precision checkpoint \
  --drafter /models/gemma4-dflash --drafter-bits 8 --parallel 32 --context 262144 \
  --kv-dtype rotorquant8-norm --name gemma4-26b-a4b --thinking --thinking-budget 0 --vision \
  --chat-template deploy/gb10/gemma4-chat-template-tensorfold-20261218.jinja --host 0.0.0.0 --port 8000
```

The vision tower is split over the eight ranks like the text attention (two of its 16 heads and 538 of its 4,304
MLP rows per rank, FP32 all-reduce of the output and down projections; 146 MiB per rank instead of 1.15 GB on one
GPU). Its projections take FP16 operands with FP32 accumulation on the tensor cores (SM70 has no BF16 tensor
cores); norms, rotary positions, softmax attention, pooling and the residual stay FP32. On the CPU against an FP32
reference the FP16-operand tower differs by 0.3-0.6% (relative L2, minimum row cosine 0.9989) where the
checkpoint's own BF16 arithmetic differs by 6-8% (cosine 0.93); the load refuses a tower weight FP16 cannot hold
(overflow, or a rounding error above 2^-25; the checkpoint's BF16 weights convert within it). Frames are encoded between decode rounds, grouped to the round time while other
streams decode, and only for the prompt chunk about to run; the soft tokens replace the placeholder rows in that
chunk, and sliding layers let a visual row see its whole image (HF Gemma 4's bidirectional vision-group mask;
full-attention layers stay causal). A chunk never ends inside an image. The prefix cache, host tier and
`--kv-persist-dir` key an image's tokens by a SHA-256 digest of its preprocessed pixels and grid, so a later turn
or an identical request resumes past the image, a different image never reuses its KV, and text-only prefixes keep
their identities (persisted KV of a text-only deployment still restores). DFlash drafts after a media prompt as
after text. Prompt-scoring (`echo` with log-probabilities of the prompt) is refused for media prompts. Status: the
tower, masks, identity and scheduling are CPU-tested (TP tower equal to the resident tower; sliding rule equal to
HF's masks; kernel SASS of the existing attention variants unchanged) and live-checked on the V100 production
server since 2026-12-19 (`fab3d03f`): KV budget 20.42 GiB/rank, still 14 streams of 262,144 tokens; a 2,520-patch
frame encodes in 71.4 ms; synthetic chart, shape and text images are answered as the FP32 CPU reference answers
them. Decode stall under image prefill, video, cancel mid-encode and an image-prefix `--kv-persist-dir` restart are
not yet measured.

Refused on this provider:
`--parallel` above 32, `--kv-key-dtype`/`--kv-value-dtype`, and the GB10-only options
`--delta4-head`, `--prepare-global-prompt`, `--dflash-head-w4a16`, `--clip-sampled-verification`,
`--lossless-head`, `--prefix-cache-bytes` (the GB10 archive; this provider's cache is automatic),
`--spark-global-gqa` and `--spark-sampled-q`. See [the README results](../records/measurement-archive.md#gemma-4-26b-a4b-aeon-nvfp4-on-eight-v100s-2026-11-15)
for the measured scope.

The [2026-11-15 throughput checkpoint](../records/gemma4-sm70-throughput-20261115.md)
records exact prompt-kernel and streaming-parser optimizations, matched HTTP
measurements and their source/validation limits. Its five-row follow-up also
specializes native target and drafter projections without changing arithmetic
or the five-row default. It adds no serving flag or
numerical-profile change; full native-context qualification remains pending.

## Experimental exact Delta4 tied table

The native CT constructor accepts `delta4_head=False` by default. Explicit
`delta4_head=True` is an internal investigation that replaces the original
BF16 embedding/output allocation with one exact packed authority; it does not
change checkpoint calibration, target arithmetic, KV, vision or the tokenizer.
`delta4_reuse` is an explicitly bounded constructor choice from 1/2/4/8/16,
provisionally 16, with no measured policy selected. The CLI exposes the table as
`--delta4-head` (Gemma 4 CT NVFP4 MoE, fixed reuse 16, not combinable with
`--lossless-head`); it does not change the ModelOpt-only `lossless_head` path.

The owned Delta4 CPU encoder/descriptor/validator is independent of the protected
private prototype files. Lookup returns original unscaled BF16 words; the target
keeps its existing BF16 sqrt(hidden) multiplication and applies its final logit
softcap once. FP8 DFlash construction reads bounded raw lookup chunks and retains
the existing quantization recipe. Original raw GPU storage is not retained.
Ordinary prefill projects only its final hidden row; large prompt lookup and
the existing 17+ direct-head API use the same original numerical contracts,
without adding a different prompt-head GEMM.

This remains unselected. The immutable GB10 `f913d5f0` capture passed installed
CPU, native/failure, word/FP8/graph and same-image full-model equivalence gates.
Its process CUDA allocation observations are scoped to that image; they do not
establish total physical RAM savings or speed. API/media, ordinary EOS, full
context and uncontaminated end-to-end prefill/decode gates remain pending. A
later documentation-only checkpoint is not a newly tested image. See the
[validation scope](../records/gemma4-cuda-validation.md#experimental-delta4-tied-table-integration).

## Historical Apple Silicon results

The earlier MLX measurements and test conditions remain in the
[pre-removal recipe](https://github.com/kklouzal/TensorFold/blob/ffc4fa7f6c3def9d8e046078994a702a37f8a5bd/docs/recipes/gemma-4.md#what-decides-the-speed).
