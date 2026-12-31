# GB10 deployments, October 2026

What ran on the GB10 (DGX Spark, SM 12.1) in October 2026 and which checks each cutover passed: Qwen3.8 Flash Next with several KV
formats, then Gemma 4. All of it has been replaced; "now" in an entry means its date. The Flash Next deployments come first,
newest to oldest, then the [Gemma 4 E2B baseline](#gemma-4-e2b-deployment-baseline) of 2026-10-31 and [older checks and status
notes](#older-checks-and-status-notes). The receipts are in [`receipts/`](receipts/). To build or start a GB10 container, use the
[GB10 guide](../README.md).

## GB10 NVFP4 checkpoint validation

Installed ARM source `bd1f0e9d` passed four protocols for
[`dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4`](https://huggingface.co/dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4)
revision `be794b990578ef3031eccf9f28e675a289a09ee9`, on the GB10's SM 12.1 GPU.
The ModelOpt export declares static-input NVFP4 W4A4 for routed experts and
retains its native MTP head and vision tensors in BF16. The tested profile kept
routed weights resident, used `--ple-on-ssd`, `--vision`, `--parallel 4` and
`--kv-dtype rotorquant-iso4`, and compared native MTP0/3/6. All cold/warm/quartet
512-token outputs matched exactly. SSD-scale, image/video, cancellation/recovery
and a separate public CLI strict-tool run also passed.

With an explicit 4096 MiB graph budget, MTP6 observed 43.27–43.50 warm single-request
and 143.80 aggregate completed-HTTP-body tok/s. The [validation note](../../../docs/records/gb10-nvfp4-validation.md)
and [receipt](../../../docs/records/receipts/verification-gb10-nvfp4-20261018.json) bind exact images,
math, provider proof, timings and the sampled 8 GiB host-free floor. These are the
highest observations among those fixed-budget profiles, not a balanced performance
selection. The later `297e8487` composition also passed installed MTP0/6 model
protocols with AUTO graph sizing and 580 focused CPU cases. MTP6 captured all
192 graph keys; its warm/quartet requests reused 45 of 46 prompt tokens.
[Separate AUTO results and cache conditions](../../../docs/records/gb10-nvfp4-validation.md#source297-auto-graph-protocols)
keep correctness qualification distinct from the later comparison. The nine-case
native fixture follow-up also passed; its original 151-pass/1-fail run remains
preserved. The [controlled eight-start record](../../../docs/records/gb10-nvfp4-validation.md#controlled-eight-start-comparison-and-user-selection)
now records the user-selected GPU20/split/common MTP6 AUTO four-stream profile
at 144.17–144.26 aggregate HTTP tok/s, with B/D’s observed single-request edge
retained and no all-region superiority claim. Further E/F work was stopped;
this is not a deployment receipt. The 483-node RQ/KV selection now has
[composite coverage](../../../docs/records/gb10-nvfp4-validation.md#rqkv-selection--completed-composite):
192 earlier named passes plus 290 new passes and one optional-extension skip;
the interrupted whole run remains incomplete. Long-context capacity and two-GPU
execution remain separate. This does not
replace the recorded deployed service or inherit the older profile's capacity assumptions.

New builds from the maintained `python-0.6` integration use ProviderOne **0.6.6**.
The Harness checks both the installed package version and module version,
validates its preparation interfaces, and binds the CUDA HTTP factory and its
server export together. Native authentication also covers `/v1/tokenize`.
The historical deployment receipts below identify their original images;
qualify each new build's launcher, model behavior and performance separately.

The Python integration has passed native installed-package, launcher and
synthetic CUDA checks, including all 256 ordered KV-format pairs on both GB10
and RTX PRO 2000 Blackwell, with complete receipt and retirement reinspection.
Isolated GDN candidates also passed native correctness checks at SM 121;
full-model performance selection remains pending. The user authorized deployment
of the qualified Python image on 2026-10-12, based on these completed gates.
The live deployment and rollback details are recorded below. Controlled
baseline/performance comparisons remain separate and unrun. See the
[source/image-specific qualification](../../../docs/records/optimization-validation.md#python-line-integration-2026-10-11).

## Decode-bandwidth round 2 deployment, 2026-10-14

The service runs source `a05c3219` (deploy commit `ff20feba`) in image `sha256:506b3913…`, container `875a8b95…`,
with `rotorquant8-norm` K/V, an 8 GiB reserve and kernel cache `cache-python-0.6-bw-a05c3219`. Attention value prep,
the eight-bit encoder, RoPE and the merge changed; the DeltaNet chain trees return to 8 value rows a warp on this chip
(4 on the RTX PRO 2000); the lane matmul and expert window launches are unchanged here (their new per-chip tables hold
only RTX PRO 2000 entries). Every reply keeps the previous build's tokens. On GB10 a staged test container reproduced
the reference replies at ~30k through ~650k, and a container A/B against the replaced build measured decode +1.2 to
+2.0% (geometric mean +1.7%), prompt passes +0.2 to +0.7%. After the swap, reference replies at ~30k and ~150k
matched, live tokenization, thinking-off, thinking and tool-call checks passed, and Harness reports the provider
compatible. Every Triton kernel run since the swap has machine code already run on this GB10. The replaced container
(`52b8f229`) is retained stopped as `qwen38-flash-next-p1-rollback-bw-20261014`. See
[the deployment receipt](receipts/deployment-bw2-20261014.json) and the
[selection evidence](../../../docs/records/optimization-validation.md).

## Decode-bandwidth build deployment, 2026-10-14

From 21:46Z to 23:01Z the service ran source `52b8f229` (deploy commit `1314ca05`) in image `sha256:6c528ff6…`, container `16c40da8…`,
with `rotorquant8-norm` K/V and a new kernel cache (`cache-python-0.6-bw-52b8f229`). Six- and eight-bit decode
attention, the decode hyper-connection read-outs and the DeltaNet chain trees changed; every reply keeps the previous
build's tokens. On GB10 a staged test container reproduced the previous build's replies at ~30k, ~150k, ~300k and
~650k, and a container A/B measured decode +5.9% (5.4 to 6.5%) and prompt passes 1.44 to 1.59x. After the swap,
reference replies at ~30k and ~150k matched, live tokenization, thinking-off, thinking and tool-call checks passed,
and Harness reports the provider compatible. Every Triton kernel run since the swap has machine code already run on
this GB10. The replaced container is retained stopped as `qwen38-flash-next-p1-rollback-rq8-20261014`. The
memory reserve then rose from 6 to 8 GiB (owner decision): 110.11 GiB startup budget, 28.4 GiB for stream caches. See
[the deployment receipt](receipts/deployment-bw-20261014.json) and the
[selection evidence](../../../docs/records/optimization-validation.md).

## RotorQuant 8 KV restart, 2026-10-14

By owner decision the service stores keys and values as `rotorquant8-norm`
again (it ran `rotorquant6-norm` from 2026-10-13). The image (`da53a063…`,
source `fd0205a0`), environment, binds and kernel cache are unchanged; only
`--kv-dtype` differs (compose `298054a4`). Container `145d4b86…` started at
04:35:32Z and was healthy by 04:38:02Z: startup estimate 100.01 GiB within
111.95 GiB, 30.0 GiB free for stream caches and 17.47 GiB for one stream at the
full 1,048,576 window. Live tokenization, thinking-off, thinking and tool-call
checks passed, and Harness reports the provider compatible. This source's
RotorQuant 8 KV kernels (42 of the 44 Triton entries compiled after the restart)
had not run on this GB10 before. A host monitor and `memguard.sh` (4 GiB floor)
watch the service. The GB10 had gone down at 02:57:49Z under the RotorQuant 6
service on a host-wide out-of-memory (NVRM `NV_ERR_NO_MEMORY`, then the kernel
OOM killer) while one conversation stood at ~608k tokens. RotorQuant 8 keys and
values take about 32% more memory per token. The RotorQuant 6 container is
retained stopped as `qwen38-flash-next-p1-rollback-rq6-20261014`. See
[the deployment receipt](receipts/deployment-rq8norm-20261014.json).

## Performance build deployment, 2026-10-14

The service now runs source `fd0205a0eb7959ebd71cfa83da56c53c4a17d09e` in ARM64
image `sha256:da53a063ac505851a60457b9bfdf03fff59c448e30c2c062189649a83042148d`
(`providerone-gb10-fork:local`), container `86d986371bdc…`, cut over at
2026-10-14T00:53:11Z. It adds the decode and prompt-pass stages that the
[2026-10-13 GB10 A/B](../../../docs/records/optimization-validation.md) kept: one-launch
and multi-CTA sparse-attention select, static round tables with captured CUDA
graphs, one host wait a step, late n-gram reads, programmatic dependent launch
and the RotorQuant 6 prompt-pass gather. Its kernel sources equal the A/B
image's. Only the image and a new kernel-cache bind
(`cache-python-0.6-perf-20261013`) changed; that release used the then-default
512 MiB `PROVIDERONE_MULTI_GRAPH_MIB` and `PROVIDERONE_MEMORY_RESERVE_GIB=6`. Startup
reported 96.76 GiB within the 112.31 GiB budget, 31.0 GiB for stream caches,
14.22 GiB for one stream at the full 1,048,576 window, and 61 verify and 30 MTP
step graphs in 504 MiB. A same-configuration test container and then the
service returned the reference tokens for warmup, ~30k and ~150k prompts; four
concurrent streams returned their one-stream tokens. Every Triton kernel they
compiled has machine code that had already run on this GB10. Live tokenization
metadata, thinking-off, thinking and tool-call checks passed, and Harness
reports the provider compatible. Four-stream throughput at the default graph
budget, full-model quality and filled-window capacity remain unmeasured. The
replaced container is retained stopped as
`qwen38-flash-next-p1-rollback-perf-20261013` (image `sha256:ca62f894…`,
audit cache directory). See
[the deployment receipt](receipts/deployment-perf-20261014.json).

## Audit build and RotorQuant 6 deployment, 2026-10-13

The service now runs source `cadcae5ce7e729cc4e6eadae44552f9b02dd1985` in ARM64
image `sha256:ca62f8944734e5526b099a4cd1801d58a043af372e32196a01f747276f136e74`
(`providerone-gb10-fork:local`), container `3a8d027f2753…`. It adds the audit
waves (reply correctness, fp32 logits, prefix-cache retention and kept points,
keepalive/cancel) and, by owner decision, stores keys and values as
`rotorquant6-norm` instead of `rotorquant8-norm`, with a new kernel-cache bind.
Startup reported 96.25 GiB within the 112.28 GiB budget and 14.22 GiB of cache
for one stream at the full 1,048,576 window. Live tokenization matched the previous
service's count and discovery metadata; short thinking-off, thinking and tool-call
checks passed, and Harness resolved its thinking profile. Full-window and
RotorQuant 6 quality and performance comparisons remain unrun. The replaced
container is retained stopped as `qwen38-flash-next-p1-rollback-audit-20261013`
(image `sha256:55a38d89…`, `rotorquant8-norm`, old cache directory). See
[the deployment receipt](receipts/deployment-audit-rq6-20261013.json).

Before this replacement the GB10 hung on unified-memory exhaustion. Unified GPU
allocations are not charged to the container's memory limit, so observe host
memory as well.

## Harness discovery bridge deployment, 2026-10-12

The service now runs source `9acb28c395683a7b2fddc70904942396f902c7ca` in ARM64
image `sha256:55a38d8985529e21370a6fd2acd4b7f8c88106661c01b7224f41e671d502d71f`
(`providerone-gb10-fork:local`), container
`d58000d027c802b00cca345b24022cf0e7eb40ff2bde7e56ed0305a9c7146847`. It changes
only the Harness launcher: `/v1/tokenize` replies now carry the discovery
metadata ([API](../../../docs/api.md)). The installed ProviderOne package, entrypoint scripts,
dependencies, Compose arguments, environment, binds and limits are unchanged.
Live tokenization returned the fingerprint of the served template and its
reasoning efforts, with tokens identical to the previous service; a complete
generation passed, and Harness resolved its thinking profile from the metadata.
The replaced container's exact configuration is retained, stopped and outside
Compose ownership, as `qwen38-flash-next-p1-rollback-bridge-20261012` (image
`sha256:8e1fe707…`); that image lacks the metadata, so Harness refuses its
thinking-off maintenance against it. See
[the deployment receipt](receipts/deployment-harness-bridge-20261012.json).

## Python integration deployment, 2026-10-12

The service ran **ProviderOne 0.6.6**, source
`2edfaa515d85ca48a57365552f38a97a17123c3c`, in qualified ARM64 image
`sha256:8e1fe707502d99e8565af2900bd862847141a9da30779b208c239cbb21ee44be`.
Later qualification-only documentation does not substitute a different image.
Container `612a761a5b98d8fab842cdb0b05c6a8d04edbfd33527ede6e3471cc64fc1f2f6`
serves the same model at `http://GB10_HOST:8888/v1`.

The replacement preserves the model revision, 1,048,576 context, YaRN-4,
RQ8-norm K/V, four slots, MTP-4/confidence 0.5/copy mode, 2,048 prefill rows,
vision/thinking, 114 GiB/no-extra-swap, CPU set, PID limits, health check and
all 81 effective environment values. The derived kernel-cache host bind is
isolated as described below. Local and LAN health/model identity, the installed
module/package version, Unicode tokenization, the independent answer 391 for
23 × 17, complete HTTP/SSE bodies and full token-ID sequences passed. Target-only,
MTP and warmed MTP produced the same 64 tokens; four concurrent 64-token requests
and their warmed repeats passed with exact fixed-seed sequences.

First-use MTP/shared batches were slow; their raw observations are retained.
Warmed functional repeats completed in approximately 1.00 s for one 64-token
reply and 2.03 s for four 64-token replies. These are finite functional
observations, not a controlled baseline comparison, statistical throughput gain
or full-window quality/capacity result. The same process stayed healthy with
zero restarts and the observed container flag `OOMKilled=false`. Image/video/tool/grammar
queries and filled-1M stress were not part of this deployment batch.

The exact previous image/configuration/cache is retained in
`qwen38-flash-next-p1-rollback-python-20261012`, created and stopped, outside
Compose ownership. Its immutable image is
`sha256:5b6627ba69d9cd7107016b55e37503a356e108a1ef5ec91bf6ce7740b478efec`.
Stop and verify retirement of the active service before starting that rollback
on the same port. Manage the service through this maintained Python
checkout's Compose file; the default `providerone-gb10-fork:local` tag now points
to the bridge image above. Keep both image IDs and cache directories.
See [the deployment receipt](receipts/deployment-python-20261012.json) for exact identities,
settings, successful checks and coverage limits.

## Last Flash Next YaRN-4 / RotorQuant8-norm configuration

This `qwen38-flash-next-tf` service was retired on 2026-10-18 (see the
[NVFP4 deployment](../nvfp4.md)); port 8888 has since served the Gemma 4 deployments
recorded in the `deployment-gemma4-*` [receipts](receipts/).

The service at **GB10_HOST:8888** used **YaRN factor 4**, a configured
**1,048,576-token prompt-plus-reply limit**, and **`rotorquant8-norm` for both
keys and values**. The model revision, four slots, sampler, MTP/copy, SSD reads,
vision/video, thinking and resource limits were preserved. Its last image was
the qualified Python deployment above. This configuration was introduced by
three Compose argument changes on 2026-10-10; the Python image replacement on
2026-10-12 retains those values. The existing Compose project name
`providerone-gb10-yarn2` is retained to preserve service ownership.

Startup identifies the two effective KV formats and **1.1386294** rotary
amplitude. The runtime reports **17.47 GiB** for one complete full-window growing
cache, versus the calculated INT8 forecast of 17.88 GiB at the same new context.
This forecast includes scales, BF16 indexer/pooled state and MTP; it excludes
weights, recurrent state, snapshots and transient prompt workspace. It is not
observed peak memory. Four slots do not imply four full windows fit.

See [the configuration-change receipt](receipts/deployment-rq8norm-yarn4-20261010.json)
for bounded functional/restart results, the initial verification rollback,
cold media timeout and remaining qualification limits. No matched current-image
INT8/RotorQuant speed comparison or filled-million-token quality claim is made.
Consumed JSON/SSE, same-policy draft/serial identity and positive prefix reuse
with a matching fresh reference passed before restart. The same-container
restart retained its ID/image/arguments, changed the process start and returned
healthy. After restart, shared-service validation passed image/video recognition
and counting, the typed `add_tags` call, xgrammar `TFOK` and four synchronized
short SSE arithmetic clients. The first image trial reached a 60-second client
watchdog; subsequent media checks used 180-second deadlines and retained exact
output oracles. No new resource failure was observed in the captured snapshots.
Individual cancellation retirement could not be attributed under shared traffic
and remains unqualified; no global-idle or four full-window claim follows.
The prior INT8/YaRN-2 qualification below retains its original scope.

## Earlier ARM64 redeployment with INT8 and YaRN-2

On **2026-10-10**, the GB10 at **GB10_HOST:8888** was redeployed from the
maintained fork with the same affine **4-bit/group-32** Flash Next checkpoint,
revision `2b170fa6309d5d1ee380b35636075fac7945f286`. Its approximately 113.2 GB
of checkpoint assets include the SSD-backed n-gram table; disk size is not a
resident-memory figure. The selected built artifacts are:

| Artifact | Recorded identity |
| --- | --- |
| Built source commit | `5fe0e89d4697cf2c2f152a720df7de1c0d90ec8c` |
| Native ARM64 runtime image | `sha256:5b6627ba69d9cd7107016b55e37503a356e108a1ef5ec91bf6ce7740b478efec` |
| Application wheel SHA256 | `4ea0280726172616432a20f770ffd4fdbd98be7ceadf1d1915267ae2ebbae391` |

All **465 packaged source files** were audited. The selected image is tagged
`providerone-gb10-fork:local`; the immutable image ID above identifies the tested
build rather than a later documentation commit or rebuild.
The maintained [deployment receipt](receipts/deployment-20261010.json) records the exact
configuration, measurements, completed checks and evidence identities.

That earlier plain Compose deployment preserved **four slots**, **524,288 configured
prompt-plus-reply tokens**, **YaRN-2**, INT8 K/V, MTP-4/confidence 0.5,
`PROVIDERONE_MTP_COPY=1`, SSD n-gram reads, vision/video, thinking and the existing
sampler defaults. The memory and swap limits remain **114 GiB** with no extra
swap budget. The CPU set `5-9,15-19` retains the ten fast cores. Selected changes
are **2,048 prefill rows** and **20 compiler jobs**; a job limit does not prove
all workers remain busy. This resident unified-memory deployment does not
enable RAM-backed expert offload.

Startup observations reported **28.8–29.1 GiB of cache room** and **8.94 GiB
for one full window**. Caches grow under the runtime memory gate; this does not
establish that four simultaneously full windows fit. No new filled-524k prompt
was exercised on this image. The historical 523,882-token retrieval below
belongs to its earlier image.

Actual short greedy HTTP/SSE generations kept the checkpoint, INT8 KV and
request settings fixed. Three 128-token draft/serial pairs matched their serial
targets and the earlier 512-row baseline outputs. One concurrent warmup was
excluded before three consumed batches of four 128-token replies:

| Selected 2,048-row workload | Observed client tokens/s |
| --- | ---: |
| One MTP request, median of three | 57.40 |
| One serial request, median of three | 36.21 |
| Four concurrent MTP requests, median aggregate | 115.16 |

The three concurrent samples were **115.16, 115.98 and 114.63 aggregate
tokens/s**. Completion usage includes reasoning tokens, and timings cover the
complete consumed HTTP response. They are not GPU emission timestamps or each
concurrent user's rate. The original four-draft configuration measured 114.23
aggregate tokens/s and its repeat measured 116.10, so these trials do **not**
establish a short-decode throughput improvement. Six drafts gave no repeatable
gain; disabling copy drafts gave about a 1% gain that did not survive the
baseline repeat, so four drafts and copy drafts remain selected.

For a fresh **1,886-token prompt plus 64 reply tokens**, serial requests reported
zero cached tokens. The 512-row baseline's reported prefill time was about
0.98 s; the selected 2,048-row confirmation median was **0.2355 s**, with samples
**0.2413, 0.2341 and 0.2355 s**, and the recorded output hash matched. This
prefill observation has a different timing scope from complete-response rates.
These are small, warm-cache samples from the recorded starts, with no
population-confidence or sustained full-context quality/performance claim.

The current image passed six feature groups: image and video recognition,
their generation-free `/v1/tokenize` counts (150 and 302), media capability
reporting, the required typed `add_tags` call (integer 42, list and boolean true),
and xgrammar's exact `TFOK` result. An ordinary thinking-enabled LAN arithmetic
request completed with **888** for 37 × 24. A same-container restart passed:
the container ID/image stayed fixed, its start time changed, Docker health
became healthy, and LAN health advertised the configured 524,288 context and
four slots. Restart loading took **25.9 s**, including **1.6 s** prompt warming.
**All six feature groups passed again after restart**, and a fresh ordinary
thinking-enabled LAN arithmetic request again completed with **888**. Final
observations showed no container OOM kill, zero container swap and **33.42 GiB
host MemAvailable**. Unified GPU allocations are not fully charged to the
cgroup, so host memory must also be observed; this one observation is not a
guaranteed free-memory floor. This record does not relabel the earlier exhaustive
AMD64 or historical GB10 checks as new runs.

## Gemma 4 E2B deployment baseline

On 2026-10-31 the complete BF16 E2B target and BF16 DFlash2 companion were deployed as
`gemma4-e2b-tf` on port `8888`; the [receipt](receipts/deployment-gemma4-e2b-baseline-20261031.json)
records the client model alias `gemma4-26b`, which the tracked `compose.gemma4-e2b.yaml`
does not set. The [E4B cutover](receipts/deployment-gemma4-e4b-20261101.json) and the 26B-A4B
deployments ([2026-11-01](receipts/deployment-gemma4-26b-a4b-20261101.json),
[AEON, 2026-11-02](receipts/deployment-gemma4-aeon26b-20261102.json)) later replaced it on that port.
The baseline enables native image/video/audio input, text output, eight
verification rows and a 131,072-token configured context, with the checkpoint's
own template. The former 26B container was stopped and retained for rollback.
The [E2B recipe](../../../docs/recipes/gemma-4-e2b.md),
[validation record](../../../docs/records/gemma4-e2b-validation.md) and
[immutable baseline receipt](receipts/deployment-gemma4-e2b-baseline-20261031.json)
record the scope.

Installed-image CPU/native processor and HTTP/Harness qualification passed.
The full native-context run used source-mounted code through the same protected
SDK before wheel installation; do not describe it as an installed-wheel 131K
exercise. All older bare-entrypoint GPU runs remain debugging evidence only.
The BF16/eight-row baseline has not won a comparative prefill/decode performance
selection. Keep the protected CUDA/Harness launch and provider checks intact;
do not carry the 26B checkpoint's template or performance claims into E2B.

<a id="older-checks-and-status-notes"></a>

## Older checks and status notes

These paragraphs stood in the GB10 guide until 2026-12-25. They are kept as they were written, so "this guide", "current" and "pending" mean the
guide and the state of their date. Only the links were adapted. The two status notes of November were overtaken: GB10 later ran images built from the
re-locked ARM64 inputs ([foundation status](../foundation.md#status-of-the-selected-inputs)). The first native ARM64 resolution (`476fbeea`) used the AMD64 manifest
as its `--constraints-manifest`.

### November 2026: service and interpreter status

Deployed service: ARM64 candidate `e0bdd6b4` / source UID `1c166686`
passed installed CPU and selected AEON 26B/DFlash functional/media/cancellation/
full 262,144-token context checks. It is deployed on port 8888 as `0aa83b4b` after
explicit user approval with comparative P3 deferred. Exact profile/gold 4/4/cache
reuse 23/23 passed; `7ea` is retained stopped for rollback. No performance
gain/equivalence is claimed; AMD64 native execution is unrun. Exact identities
and coverage limits are recorded in the refresh ledger.

CPython 3.15.2 port status (2026-11-17): the AMD64 inputs come from a native
3.15.2 resolver report, and the AMD64 `verification` and `runtime` targets built
natively on a non-GB10 x86 host, passing every Dockerfile gate (selection,
interpreter and add-on checks, owned pyyaml/xgrammar builds, seal, full audits,
`pip check`, the installed ProviderOne/xgrammar import). In-image CPU tests,
native-provider proof and any GPU execution (Blackwell sm_121 included) are
unrun. The ARM64 inputs were generated natively
on GB10 (`476fbeea`) and re-locked on 2026-12-01 ([ARM64 refresh](foundation-refresh-20261201.md));
their image build and qualification are pending. The deployed ARM64 runtime `e0bdd6b4` and its qualification remain CPython 3.12.

### Source-capture tool checks

The final local source/fault suite passed **58 cases** with no failures or skips:
30 capture, 15 controller and 13 progress cases on the Linux host with
CPython 3.14.4 and pytest 9.0.2. All nine source files matched before and after
the run. This includes the corrected traceback-independent ownership and
exhaustion checks, full mode-bit preservation including SGID, publication faults
and deterministic capture identities. The original failed run and the passing
pre-style source remain preserved with their own identities.

Ruff still reports seven unchanged inherited controller diagnostics outside the
changed spans; those are separately triaged. The changed source and tests add no
remaining diagnostic, but this is not an overall Ruff-clean result. The actual
new source capture, transfer, ARM image build and downstream qualification remain
**UNRUN**. These tool checks do not transfer earlier model/runtime/performance
qualification to a new capture or image. Prior capture artifacts remain
historical records.

### Foundation input preparation

The preparation/acquisition excerpt was exercised on AMD64 at source
`16ae6dfc`; independent checks matched all six copied inputs and both complete
DEBs against the selected metadata. That component check excluded Docker build,
package installation, GPU and model execution.

### Images of 2026-10-06: libraries, caches and host driver

The frozen AMD64 verification image passed its built-image update and public-permissions checks without a checkout mount: 343 passes and
eight explicit skips in the separate baked batch. The earlier qualified-fixture CPU results retain their original scope; this does not
establish a new ARM64/GB10 run.

In those earlier images, cuDNN used the complete hash-pinned wheel provider. Build-time aliases in
`/opt/providerone-cudnn` cover its major, minor and full-version SONAME lookups;
that directory leads the library search path. The NGC inference base has a
reduced cuDNN library set, so ordinary wheel-directory precedence can mix
providers and omit the precompiled Conv3d engine needed by the vision tower.
Neither dependency tree is modified.

The historical CUDA 13.4.1 image defaults put compiled artifacts under
`/cache/cu1341-torch216-dev20261006-triton39-aad2a60d/arm64/` or the sibling
`/amd64/`, separate from each other and older Torch/CUDA caches. This GB10's
Compose profile once pinned **ARM64-only, unsuffixed**
`/cache/cu1341-torch216-dev20261006-triton39-aad2a60d/` directories for Torch
extensions, Triton, CUDA, Inductor and XDG caches; the tracked `compose.yaml` no
longer sets those variables. Its default host bind (`KERNEL_CACHE`) is
`$HOME/services/qwen3.8-flash-next/cache-python-0.6-bw-a05c3219`,
separate from the earlier images' `cache-python-0.6-perf-20261013`,
`cache-python-0.6-audit-20261013`, `cache-python-0.6-2edfaa51` and `cache` binds.
Retain those old directories for their recorded rollback images. Refreshed
managed images derive cache identity from the sealed foundation and installed
ProviderOne wheel; do not force them into these old override paths. Use a new
`KERNEL_CACHE` directory for each subsequent image replacement; matching ABI or module names alone do not
establish native artifact compatibility. These deployment overrides do not
change the generic image defaults or authorize sharing native caches with AMD64.

The 2026-10-06 GB10 check used host driver 580.178.04. A fresh container check demonstrated
NGC's enabled CUDA forward compatibility with user-mode driver 615.71.09 and
the nightly's CUDA tensor operations on SM 12.1. No host driver change was made.
The project CUDA launcher reruns NVIDIA's shipped compatibility probe on each
startup and refuses probe failure before executing the original NGC entrypoint.
This preserves its validation across restarts, when NGC's cached marker survives
but its process environment loses the probe result.

### Deployment of 2026-10-06 and its checks

The historical pinned image was deployed on this GB10 on 2026-10-06 at native 262,144
tokens/four slots. Full-model startup, 17 API checks before and after a real
same-container restart, four simultaneous requests, 20 repeated requests, tool
result round trips, two-image input and MP4 video recognition passed. The final
library/launcher fix passed 111 CUDA regressions and eight launcher boundary
tests. The previous container and image were retained stopped for rollback.
These are bounded functional checks; 512k YaRN quality/capacity and sustained
memory/performance validation remain separate.

That earlier image's factor-2 profile also passed startup, 17 short API checks and four concurrent
requests. One 523,882-token prompt plus 18 reply tokens retrieved the exact
synthetic passphrase at 60% depth without truncation. The trial took 442 seconds
and included three simultaneous short requests, all correct in about 2.3 seconds
while the large prompt was prefilling. This single retrieval is a bounded
capacity/quality check; it does not establish uniform long-context accuracy.

On 2026-10-06, the pinned nightly image passed 1,543 CPU checks with 21
platform/fixture skips and all 88 synthetic CUDA checks on the GB10. Five
generation-free cases using the actual checkpoint tokenizer matched the running
service's prompts, token arrays and counts exactly, including tools and thinking.
An additional 19 CUDA grammar cases passed against an independent CPU matcher
oracle across FP32, BF16 and FP16 logits. These checks establish component
behavior; full-model startup and expanded
context quality, memory and performance are still deployment gates.

The nightly Triton bindings emitted nanobind reference warnings at interpreter
shutdown after the CUDA suite, which exited successfully. Small isolated compiler
and GPU probes did not reproduce them. Sustained full-model memory behavior still
needs validation; the warnings are retained rather than suppressed.

### Cutover of 2026-10-10 and the retained rollback containers

That Compose project is named `providerone-gb10-yarn2`, separating the
retained native fork container from the managed service. After its controlled
cutover, the service was managed from this repository with
`docker compose -f deploy/gb10/compose.yaml up -d`, or restarted with
`docker restart qwen38-flash-next-tf`. A simple rename of a
Compose-owned old container is not safe rollback preservation: its Compose
ownership labels can still cause replacement or removal. During the historical
2026-10-10 cutover,
the old container was renamed and then removed by that label match. The saved
old image `sha256:089bfba448433506ec3e2fe6332848824c299e7358f76996af44e4e6b6df389f`
and exact saved container/host configuration were used to recreate
`qwen38-flash-next-p1-rollback-20261010`, with only Compose ownership labels
removed. It is retained in **Created/stopped** state. Stop the current service
before starting a rollback on the same ports; validate its health and complete
generations. Capture the previous configuration before future replacements,
and keep rollback containers outside the active Compose ownership labels.
For that Python deployment, use the old `5b6627ba…` image and
`qwen38-flash-next-p1-rollback-python-20261012` identified in
[the 2026-10-12 deployment section](#python-integration-deployment-2026-10-12).
The earlier recipe and Harness launch scripts manage their captured images;
use this fork's Compose configuration for the new deployment.

### YaRN context and cache room, October 2026

YaRN is an optional CUDA text-RoPE policy for Flash Next. The CLI option
`--yarn-factor 2 --context 524288` requests a 2× window without modifying the
shared model snapshot. Native operation omits that option. A full 512k validation
must measure memory and long-context quality; four full 512k streams are not
assumed to fit. Four slots are retained for mixed workloads. The historical
startup logged 29.8 GiB of cache room; the current startup observations above
reported 28.8–29.1 GiB. One full window needs 8.94 GiB; four full windows need
about 35.8 GiB before transient copies. Runtime growth/eviction/admission and
resource failure handling remain active. The singleton growth path can exceed
the soft memory gate, so reserves are not an unconditional headroom floor.
