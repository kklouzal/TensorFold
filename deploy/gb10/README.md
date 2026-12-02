# GB10 Flash Next deployment

The [2026-11-11 foundation refresh ledger](foundation-refresh-20261111.md)
records the active dependency upgrade and its pending image/native/model gates;
the [2026-12-01 ARM64 re-lock](foundation-refresh-20261201.md) supersedes its ARM64 wheel selection.
The refresh uses the NGC CUDA development base with protected original SDK and
compiler/runtime packages. It preserves the selected production Gemma model and
profile; this historical Flash Next Compose example is not the live Gemma
deployment configuration.


This guide separates the current selected image inputs and source-specific
checkpoint validation from the dated deployment records below. The build uses NGC
CUDA **13.4.3 cuDNN development**, CPython 3.15.2 (pinned python-build-standalone
`20261110` archive per architecture) and genuine official nightlies.
ARM64 selects Torch `2.17.0.dev20261201+cu134`, TorchVision
`0.30.0.dev20261201+cu134` and the 2026-11-27 republished Triton
`3.9.0+gitb7ddcf86` wheel ([2026-12-01 ARM64 refresh](foundation-refresh-20261201.md));
AMD64 still selects Torch/TorchVision `20261111` and the same Triton version's pre-republish wheel hash. The protected installer is pip 26.3. [ARM64 pins](nightly-pins.json)
and [AMD64 pins](nightly-pins-amd64.json) contain their separate authoritative
child/index references and whole-wheel hashes. The cu134 wheel tag identifies a
CUDA minor line; actual compiler and loaded-provider evidence establishes the
selected toolkit patch. ARM64 candidate `e0bdd6b4` / source UID `1c166686`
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
`pip check`, the installed TensorFold/xgrammar import). In-image CPU tests,
native-provider proof and any GPU execution (Blackwell sm_121 included) are
unrun. The ARM64 inputs were [generated natively](foundation.md#first-arm64-generation-after-the-cpython-315-port)
on GB10 (`476fbeea`) and re-locked on 2026-12-01 ([ARM64 refresh](foundation-refresh-20261201.md));
their image build and qualification are pending. The deployed ARM64 runtime `e0bdd6b4` and its qualification remain CPython 3.12.

Use the [fresh-checkout input preparation](foundation.md#prepare-the-tracked-selected-inputs)
to stage the seven tracked files and fetch the interpreter archive and two native
runtime addons from those pins. Ordinary builds do not require a new resolver report or private
experiment directories. The managed loader selects native core providers and
only the exact protected TorchVision bundled-runtime exceptions permitted by
the [foundation contract](foundation.md).

The earlier CUDA 13.4.1 / 2026-10-06 pin and lock inputs are archived under
[history/20261006](history/20261006/README.md). The dated GB10 deployment and AMD64
measurements below keep their original source, image, checkpoint and cache
identities. They do not qualify the refreshed foundation. The recorded Compose
profile uses YaRN factor 4, a 1,048,576-token prompt-plus-reply window,
`rotorquant8-norm` K/V and four slots. Do not carry its capacity assumptions into
a different checkpoint; four simultaneous full windows are not assumed to fit.

The separate [ModelOpt producer workflow](calibration/README.md) builds a pinned
source wheel and admits an isolated additive dependency prefix. Its ARM64 CPU
API and integrity checks pass without changing the original SDK; model
calibration, CUDA kernels and quantized E4B serving remain unqualified. This
producer is separate from the serving image and does not install on the host.

## Local model and authentication paths

The Compose profile defaults `HF_CACHE` to `/models/hf`, the shared local Hugging
Face store. It binds that directory at the existing in-container HF home. The
private token remains outside the model store: `HF_TOKEN_FILE` defaults to the
original deployment host's `.cache/huggingface/token` path (see `compose.yaml`) and is mounted separately, read-only,
with `create_host_path: false`. Provision the existing token file before creating
the container, or override the path for your host. Override `HF_CACHE` when your
shared model store uses another location.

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
and 143.80 aggregate completed-HTTP-body tok/s. The [validation note](../../docs/gb10-nvfp4-validation.md)
and [receipt](../../docs/verification-gb10-nvfp4-20261018.json) bind exact images,
math, provider proof, timings and the sampled 8 GiB host-free floor. These are the
highest observations among those fixed-budget profiles, not a balanced performance
selection. The later `297e8487` composition also passed installed MTP0/6 model
protocols with AUTO graph sizing and 580 focused CPU cases. MTP6 captured all
192 graph keys; its warm/quartet requests reused 45 of 46 prompt tokens.
[Separate AUTO results and cache conditions](../../docs/gb10-nvfp4-validation.md#source297-auto-graph-protocols)
keep correctness qualification distinct from the later comparison. The nine-case
native fixture follow-up also passed; its original 151-pass/1-fail run remains
preserved. The [controlled eight-start record](../../docs/gb10-nvfp4-validation.md#controlled-eight-start-comparison-and-user-selection)
now records the user-selected GPU20/split/common MTP6 AUTO four-stream profile
at 144.17–144.26 aggregate HTTP tok/s, with B/D’s observed single-request edge
retained and no all-region superiority claim. Further E/F work was stopped;
this is not a deployment receipt. The 483-node RQ/KV selection now has
[composite coverage](../../docs/gb10-nvfp4-validation.md#rqkv-selection--completed-composite):
192 earlier named passes plus 290 new passes and one optional-extension skip;
the interrupted whole run remains incomplete. Long-context capacity and two-GPU
execution remain separate. This does not
replace the recorded deployed service or inherit the older profile's capacity assumptions.

New builds from the maintained `python-0.6` integration use TensorFold **0.6.6**.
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
[source/image-specific qualification](../../docs/optimization-validation.md#python-line-integration-2026-10-11).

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
(`52b8f229`) is retained stopped as `qwen38-flash-next-tf-rollback-bw-20261014`. See
[the deployment receipt](deployment-bw2-20261014.json) and the
[selection evidence](../../docs/optimization-validation.md).

## Decode-bandwidth build deployment, 2026-10-14

From 21:46Z to 23:01Z the service ran source `52b8f229` (deploy commit `1314ca05`) in image `sha256:6c528ff6…`, container `16c40da8…`,
with `rotorquant8-norm` K/V and a new kernel cache (`cache-python-0.6-bw-52b8f229`). Six- and eight-bit decode
attention, the decode hyper-connection read-outs and the DeltaNet chain trees changed; every reply keeps the previous
build's tokens. On GB10 a staged test container reproduced the previous build's replies at ~30k, ~150k, ~300k and
~650k, and a container A/B measured decode +5.9% (5.4 to 6.5%) and prompt passes 1.44 to 1.59x. After the swap,
reference replies at ~30k and ~150k matched, live tokenization, thinking-off, thinking and tool-call checks passed,
and Harness reports the provider compatible. Every Triton kernel run since the swap has machine code already run on
this GB10. The replaced container is retained stopped as `qwen38-flash-next-tf-rollback-rq8-20261014`. The
memory reserve then rose from 6 to 8 GiB (owner decision): 110.11 GiB startup budget, 28.4 GiB for stream caches. See
[the deployment receipt](deployment-bw-20261014.json) and the
[selection evidence](../../docs/optimization-validation.md).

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
retained stopped as `qwen38-flash-next-tf-rollback-rq6-20261014`. See
[the deployment receipt](deployment-rq8norm-20261014.json).

## Performance build deployment, 2026-10-14

The service now runs source `fd0205a0eb7959ebd71cfa83da56c53c4a17d09e` in ARM64
image `sha256:da53a063ac505851a60457b9bfdf03fff59c448e30c2c062189649a83042148d`
(`tensorfold-gb10-fork:local`), container `86d986371bdc…`, cut over at
2026-10-14T00:53:11Z. It adds the decode and prompt-pass stages that the
[2026-10-13 GB10 A/B](../../docs/optimization-validation.md) kept: one-launch
and multi-CTA sparse-attention select, static round tables with captured CUDA
graphs, one host wait a step, late n-gram reads, programmatic dependent launch
and the RotorQuant 6 prompt-pass gather. Its kernel sources equal the A/B
image's. Only the image and a new kernel-cache bind
(`cache-python-0.6-perf-20261013`) changed; that release used the then-default
512 MiB `TENSORFOLD_MULTI_GRAPH_MIB` and `TENSORFOLD_MEMORY_RESERVE_GIB=6`. Startup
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
`qwen38-flash-next-tf-rollback-perf-20261013` (image `sha256:ca62f894…`,
audit cache directory). See
[the deployment receipt](deployment-perf-20261014.json).

## Audit build and RotorQuant 6 deployment, 2026-10-13

The service now runs source `cadcae5ce7e729cc4e6eadae44552f9b02dd1985` in ARM64
image `sha256:ca62f8944734e5526b099a4cd1801d58a043af372e32196a01f747276f136e74`
(`tensorfold-gb10-fork:local`), container `3a8d027f2753…`. It adds the audit
waves (reply correctness, fp32 logits, prefix-cache retention and kept points,
keepalive/cancel) and, by owner decision, stores keys and values as
`rotorquant6-norm` instead of `rotorquant8-norm`, with a new kernel-cache bind.
Startup reported 96.25 GiB within the 112.28 GiB budget and 14.22 GiB of cache
for one stream at the full 1,048,576 window. Live tokenization matched the previous
service's count and discovery metadata; short thinking-off, thinking and tool-call
checks passed, and Harness resolved its thinking profile. Full-window and
RotorQuant 6 quality and performance comparisons remain unrun. The replaced
container is retained stopped as `qwen38-flash-next-tf-rollback-audit-20261013`
(image `sha256:55a38d89…`, `rotorquant8-norm`, old cache directory). See
[the deployment receipt](deployment-audit-rq6-20261013.json).

Before this replacement the GB10 hung on unified-memory exhaustion. Unified GPU
allocations are not charged to the container's memory limit, so observe host
memory as well.

## Harness discovery bridge deployment, 2026-10-12

The service now runs source `9acb28c395683a7b2fddc70904942396f902c7ca` in ARM64
image `sha256:55a38d8985529e21370a6fd2acd4b7f8c88106661c01b7224f41e671d502d71f`
(`tensorfold-gb10-fork:local`), container
`d58000d027c802b00cca345b24022cf0e7eb40ff2bde7e56ed0305a9c7146847`. It changes
only the Harness launcher: `/v1/tokenize` replies now carry the discovery
metadata described below. The installed TensorFold package, entrypoint scripts,
dependencies, Compose arguments, environment, binds and limits are unchanged.
Live tokenization returned the fingerprint of the served template and its
reasoning efforts, with tokens identical to the previous service; a complete
generation passed, and Harness resolved its thinking profile from the metadata.
The replaced container's exact configuration is retained, stopped and outside
Compose ownership, as `qwen38-flash-next-tf-rollback-bridge-20261012` (image
`sha256:8e1fe707…`); that image lacks the metadata, so Harness refuses its
thinking-off maintenance against it. See
[the deployment receipt](deployment-harness-bridge-20261012.json).

## Python integration deployment, 2026-10-12

The service ran **TensorFold 0.6.6**, source
`2edfaa515d85ca48a57365552f38a97a17123c3c`, in qualified ARM64 image
`sha256:8e1fe707502d99e8565af2900bd862847141a9da30779b208c239cbb21ee44be`.
Later qualification-only documentation does not substitute a different image.
Container `612a761a5b98d8fab842cdb0b05c6a8d04edbfd33527ede6e3471cc64fc1f2f6`
serves the same model at `http://192.168.1.50:8888/v1`.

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
`qwen38-flash-next-tf-rollback-python-20261012`, created and stopped, outside
Compose ownership. Its immutable image is
`sha256:5b6627ba69d9cd7107016b55e37503a356e108a1ef5ec91bf6ce7740b478efec`.
Stop and verify retirement of the active service before starting that rollback
on the same port. Manage the service through this maintained Python
checkout's Compose file; the default `tensorfold-gb10-fork:local` tag now points
to the bridge image above. Keep both image IDs and cache directories.
See [the deployment receipt](deployment-python-20261012.json) for exact identities,
settings, successful checks and coverage limits.

## Last Flash Next YaRN-4 / RotorQuant8-norm configuration

This `qwen38-flash-next-tf` service was retired on 2026-10-18 (see the
[NVFP4 deployment](nvfp4.md)); port 8888 has since served the Gemma 4 deployments
recorded at the top of this guide and in its `deployment-gemma4-*` receipts.

The service at **192.168.1.50:8888** used **YaRN factor 4**, a configured
**1,048,576-token prompt-plus-reply limit**, and **`rotorquant8-norm` for both
keys and values**. The model revision, four slots, sampler, MTP/copy, SSD reads,
vision/video, thinking and resource limits were preserved. Its last image was
the qualified Python deployment above. This configuration was introduced by
three Compose argument changes on 2026-10-10; the Python image replacement on
2026-10-12 retains those values. The existing Compose project name
`tensorfold-gb10-yarn2` is retained to preserve service ownership.

Startup identifies the two effective KV formats and **1.1386294** rotary
amplitude. The runtime reports **17.47 GiB** for one complete full-window growing
cache, versus the calculated INT8 forecast of 17.88 GiB at the same new context.
This forecast includes scales, BF16 indexer/pooled state and MTP; it excludes
weights, recurrent state, snapshots and transient prompt workspace. It is not
observed peak memory. Four slots do not imply four full windows fit.

See [the configuration-change receipt](deployment-rq8norm-yarn4-20261010.json)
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

On **2026-10-10**, the GB10 at **192.168.1.50:8888** was redeployed from the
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
`tensorfold-gb10-fork:local`; the immutable image ID above identifies the tested
build rather than a later documentation commit or rebuild.
The maintained [deployment receipt](deployment-20261010.json) records the exact
configuration, measurements, completed checks and evidence identities.

That earlier plain Compose deployment preserved **four slots**, **524,288 configured
prompt-plus-reply tokens**, **YaRN-2**, INT8 K/V, MTP-4/confidence 0.5,
`TENSORFOLD_MTP_COPY=1`, SSD n-gram reads, vision/video, thinking and the existing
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

## Build the current selected image

### Freeze immutable build inputs

Audit workflows can create the existing schema4 source-and-named-context
handoff with the canonical stdlib command below. It reads a clean, explicit
commit; it does not edit that checkout, compile code, run Docker, or execute
checkpoint Python. The capture host requires native Linux filesystem APIs and
a Python build with the public tar data filter. Runtime/build target selection
remains explicitly `arm64` or `amd64`; this command does not emulate a builder.

First prepare the selected immutable foundation inputs as described below.
Choose new output and bytecode-prefix paths and keep all input trees immutable
through capture, transfer, build and audit:

```bash
TF_CAPTURE_REPO=/path/to/clean/TensorFold
TF_CAPTURE_REVISION="$(git -C "$TF_CAPTURE_REPO" rev-parse HEAD)"
TF_CAPTURE_OUTPUT=/path/to/new/capture
TF_CAPTURE_PYCACHE_PREFIX=/path/to/absent/pycache
python3 -I -S -B -X "pycache_prefix=$TF_CAPTURE_PYCACHE_PREFIX" tools/gb10_capture.py \
  --architecture "$TF_BUILD_ARCH" --repo "$TF_CAPTURE_REPO" \
  --revision "$TF_CAPTURE_REVISION" --output "$TF_CAPTURE_OUTPUT" \
  --foundation-pins "$TF_FOUNDATION_PINS" \
  --foundation-artifacts "$TF_FOUNDATION_ARTIFACTS"
```

Successful output contains the clean-commit `source.tar` and extracted `payload`,
two `named-contexts/*/context.tar` archives and payloads, `source.json`, and
`capture-status.json`. SOURCE_UID still hashes the sorted source files,
symlinks and modes; BUID still binds that source archive, declared platform and
exactly the two named-context identities. Named-context entries remain regular
files/directories only. Their original modes, deterministic archive member
order and zero archive timestamps are preserved. The source Git archive keeps
its existing safe in-tree symlink contract through Python's data filter.

File reads/copies retain descriptor identity checks. Raw outputs handle partial
writes, and publication happens only after successful stream retirement.
Archive abort, adapter/descriptor close and status-publication failures preserve
the original operation object and independent cleanup roots. A slotted
`RetirementFailure` cause is allocated before resource acquisition. It retains
the original native cause, context and suppression flag, failed resource,
cleanup error and transport outcome even if `contextlib` removes a generator
traceback or later diagnostics cannot allocate. The canonical cleanup transport
enriches this carrier without replacing the original operation exception.
A failed attempt stays in its new directory; do not retry
or adopt it because partial files exist. Require successful command completion,
a complete status, and the existing archive/payload identity verification before
the separate transfer/build/audit steps. This is process-completion evidence,
not an added crash-durability guarantee.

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

First run [input preparation](foundation.md#prepare-the-tracked-selected-inputs)
from the repository root with `TF_BUILD_ARCH=arm64` for a native GB10 builder.
Keep its exported variables in the same shell; no `generated-arm64` or
`artifacts-arm64` directory is assumed to exist. Use a separate candidate tag
until the final composed-source qualification closes:

```bash
docker buildx build --platform "linux/$TF_BUILD_ARCH" --load --target runtime \
  --build-context "foundation_pins=$TF_FOUNDATION_PINS" \
  --build-context "foundation_artifacts=$TF_FOUNDATION_ARTIFACTS" \
  --build-arg "BASE_IMAGE=$TF_BASE_IMAGE" \
  --build-arg "PYTHON_SHA256=$TF_PYTHON_SHA256" \
  --build-arg "SOURCE_REVISION=$TF_SOURCE_REVISION" \
  --build-arg "MAX_JOBS=$TF_BUILD_JOBS" \
  --tag tensorfold-gb10-fork:candidate --file deploy/gb10/Dockerfile .
docker compose -f deploy/gb10/compose.yaml config --quiet
```

The earlier qualified Dockerfile used NVIDIA's NGC CUDA DL inference development base, pinned by
its immutable multiarchitecture OCI index. It selects the original ARM64 child
or the audited AMD64 child, then validates the actual Linux/Python architecture
before installing the matching locks. That supplies NVCC, CUDA headers and forward-compatibility
libraries. Python 3.15 and upstream nightly packages live in an isolated venv;
NGC's tightly coupled PyTorch plugins are not part of this image. All Python
runtime dependencies are pinned to wheel URLs and SHA256 hashes, including the
nightly's required CUDA libraries and Triton. The inference base's sparse/solver
development headers are supplied by those wheels; `CPATH` makes their audited
include directories available to NVCC and C++. Transformers, tokenizers, the Hub
client, xgrammar and core model-input dependencies retain their deployed pins
where compatible. The native reader's C++ source is included in the fork wheel.
The verification target adds its own pinned pytest tools, Git for the isolated editable-update regression, maintained tests, `CHANGELOG.md` and the API reference used by the statistics documentation checks, all readable by unprivileged workers, and contains no weights. Full foundation audits bracket its Git installation. It also includes the synthetic RAM-expert startup and cache-policy benchmarks in `tools/`. The frozen AMD64 verification image passed its built-image update and public-permissions checks without a checkout mount: 343 passes and eight explicit skips in the separate baked batch. The earlier qualified-fixture CPU results retain their original scope; this does not establish a new ARM64/GB10 run.
The opt-in, general CUDA host-RAM expert mode is documented in
[the RAM-expert recipe](../../docs/recipes/ram-experts.md); this ARM64 image
and its AMD64 counterpart use the model family's existing CUDA target. Hardware
architecture is selected from the actual GPU when owned CUDA extensions build.

For AMD64, repeat input preparation with `TF_BUILD_ARCH=amd64` on its native
builder, then use the same Dockerfile:

```bash
docker buildx build --platform "linux/$TF_BUILD_ARCH" --load --target runtime \
  --build-context "foundation_pins=$TF_FOUNDATION_PINS" \
  --build-context "foundation_artifacts=$TF_FOUNDATION_ARTIFACTS" \
  --build-arg "BASE_IMAGE=$TF_BASE_IMAGE" \
  --build-arg "PYTHON_SHA256=$TF_PYTHON_SHA256" \
  --build-arg "SOURCE_REVISION=$TF_SOURCE_REVISION" \
  --build-arg "MAX_JOBS=$TF_BUILD_JOBS" \
  --tag tensorfold-fork:amd64 --file deploy/gb10/Dockerfile .
```

For a persistent service on a separate-VRAM AMD64 host, use the
[discrete-GPU Compose profile](../discrete-gpu/README.md). Its context, slots
and expert-cache allocation have their own qualification scope.

The GB10 Compose profile contains its real local paths and model options. Select
paths, model, memory pool and context for the target machine using actual
admission and measured peaks. A 16 GiB card does not inherit the GB10's available
memory or the original MLX checkpoint's host-fit assumptions.

In those earlier images, cuDNN used the complete hash-pinned wheel provider. Build-time aliases in
`/opt/tensorfold-cudnn` cover its major, minor and full-version SONAME lookups;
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
longer sets those variables. Its default host bind (`KERNEL_CACHE`) is the original deployment host's
`services/qwen3.8-flash-next/cache-python-0.6-bw-a05c3219` directory,
separate from the earlier images' `cache-python-0.6-perf-20261013`,
`cache-python-0.6-audit-20261013`, `cache-python-0.6-2edfaa51` and `cache` binds.
Retain those old directories for their recorded rollback images. Refreshed
managed images derive cache identity from the sealed foundation and installed
TensorFold wheel; do not force them into these old override paths. Use a new
`KERNEL_CACHE` directory for each subsequent image replacement; matching ABI or module names alone do not
establish native artifact compatibility. These deployment overrides do not
change the generic image defaults or authorize sharing native caches with AMD64.
The Dockerfile defaults `MAX_JOBS` to eight. Set `--build-arg MAX_JOBS=N` when
building or `-e MAX_JOBS=N` when running to choose a bounded compiler worker
count appropriate to that host's CPU and memory. This setting does not prove
that a compiler used every worker. The verification examples below leave
container CPU and RAM quotas unset. New Torch versions use OS advisory
locks: a persistent unlocked `lock` file is normal and must not be deleted as a
recovery step. TensorFold emits old stale-file guidance only for the audited
FileBaton implementation.

The 2026-10-06 GB10 check used host driver 580.178.04. A fresh container check demonstrated
NGC's enabled CUDA forward compatibility with user-mode driver 615.71.09 and
the nightly's CUDA tensor operations on SM 12.1. No host driver change was made.
The project CUDA launcher reruns NVIDIA's shipped compatibility probe on each
startup and refuses probe failure before executing the original NGC entrypoint.
This preserves its validation across restarts, when NGC's cached marker survives
but its process environment loses the probe result.
Full model startup, memory, long-context quality and performance require their
own deployment validation.

NVIDIA's forward-compatibility support covers data-center GPUs, selected NGC
Server Ready RTX models and Jetson. A desktop GeForce Blackwell with an older
driver cannot assume the GB10's compatibility-library path. Confirm that target's
native driver and the fresh CUDA probe; a failed probe stops startup. See
[NVIDIA's compatibility contract](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html).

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

`compose.yaml` preserves the retired Flash Next service's sampler, MTP, vision and
model/cache mounts, request slots, memory/swap settings, CPU set, health checks, and
restart policy. Its container name and port are those of that retired
`qwen38-flash-next-tf` service. Rendering the
configuration is read-only; applying it is a service replacement and belongs to
the deployment step after validation.

That Compose project is named `tensorfold-gb10-yarn2`, separating the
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
`qwen38-flash-next-tf-rollback-20261010`, with only Compose ownership labels
removed. It is retained in **Created/stopped** state. Stop the current service
before starting a rollback on the same ports; validate its health and complete
generations. Capture the previous configuration before future replacements,
and keep rollback containers outside the active Compose ownership labels.
For that Python deployment, use the old `5b6627ba…` image and
`qwen38-flash-next-tf-rollback-python-20261012` identified in
[the 2026-10-12 deployment section](#python-integration-deployment-2026-10-12).
The earlier recipe and Harness launch scripts manage their captured images;
use this fork's Compose configuration for the new deployment.

The Harness endpoint counts the native rendered prompt and supported media expansion
without generation or the engine lane. It permits histories beyond the served
context while retaining request validation and independent media safety checks.
Launch thinking values remain defaults: positive launch budgets are supported,
and explicit request `thinking_budget: 0` means unlimited. The model directory's
own template is selected by default; `--chat-template` remains an optional operator
override. `compose.gemma4.yaml` no longer forces the bundled Google reference.

Each successful reply preserves `harness_tokenizer_version: 1`, the requested
served model/alias, count and context window. Default/tool-use capability probes
run against the actual public renderer at handler construction, twice per sample.
Only common verified on/off and reasoning-replay facts are advertised. Replay
probes distinguish older non-tool reasoning from the current tool-call turn;
unknown, unstable, fixed or conflicting evidence does not become a switch/replay
claim. `preserve_reasoning: false` means current-turn replay, not no replay;
`reasoning_replay_field` is present only when its input field is observed working.
The probes establish rendering behavior, not model output quality.

The active source fingerprint and per-route effort/provenance metadata remain
captured rather than re-read from checkpoint files. Provenance identifies loaded
Python bytecode, tokenizer serialization and render-probe evidence; it is not a
native-kernel or retained-state identity. Changing active model/template state
requires a restart and new discovery evidence.

Counting accepts fixed-length or bounded chunked HTTP/1.1 framing (96 MiB body,
64 KiB aggregate chunk metadata), rejecting Content-Length/Transfer-Encoding
ambiguity. An absolute 30-second body deadline checks each actual `read1`,
including headers and trailers; cancellation checks occur between I/O. A timed-out
socket reader is not retried. Inspection is bounded by 96 MiB serialized JSON
bytes instead of 16,384 tokens. JSON is fully encoded before headers, using one
bounded output buffer and bounded string-escaping pieces. The single preparation
slot remains owned through serialization/write and prepared-media closure.
Count-only avoids diagnostic decode/token-array serialization. Native tokenizer
workspace still follows the selected model/library; these limits are not a
universal opaque-library allocation proof. Queue, framing, cleanup, real-model
rendering and installed HTTP verification remain explicit release gates.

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

Qwen's [official model guidance](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices)
documents factor 2 for 524,288 tokens and factor 4 for approximately one million
tokens. Static YaRN can affect shorter-context quality. A frequency/kernel oracle
does not establish full-model quality at the expanded limit; long-context
retrieval and representative Harness tasks must be checked separately.

New builds resolve supported [model metadata](../../docs/model-metadata.md)
before loading, including quantization sidecars, tokenizer EOS and named templates.
Explicit launch flags retain precedence. Online preflight verifies the Hub file
inventory at an exact revision; offline operation requires the complete local
ancillary files. Historical deployment/image receipts retain their original
configuration and validation scope.

CPU verification, from the repository root after the same selected input preparation:

The verification target provisions Git for real repository/update fixtures,
with full foundation audits before and after installation. Git-provisioned ARM
verification images have since been rebuilt and audited; source `16ae6dfc`'s
missing-Git failure remains historical. The later broad CPU run and focused
fixture repairs have [separate results](../../docs/gb10-nvfp4-validation.md#composite-checks-and-remaining-scope).
A clean full-suite rerun for the final composed source remains pending. The
runtime service image does not need this test tool.

```bash
docker buildx build --platform "linux/$TF_BUILD_ARCH" --load --target verification \
  --build-context "foundation_pins=$TF_FOUNDATION_PINS" \
  --build-context "foundation_artifacts=$TF_FOUNDATION_ARTIFACTS" \
  --build-arg "BASE_IMAGE=$TF_BASE_IMAGE" \
  --build-arg "PYTHON_SHA256=$TF_PYTHON_SHA256" \
  --build-arg "SOURCE_REVISION=$TF_SOURCE_REVISION" \
  --build-arg "MAX_JOBS=$TF_BUILD_JOBS" \
  --tag tensorfold-gb10-fork:verification --file deploy/gb10/Dockerfile .
docker run --rm --network none --entrypoint python3 \
  -e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  tensorfold-gb10-fork:verification /opt/tensorfold-pins/foundation_guard.py run -- \
  python3 -m pytest -o pythonpath=tests \
  tests/test_native_ssd.py tests/test_harness_tokenizer.py \
  tests/test_qwen4_exp_yarn.py -q
```

The `pythonpath` override selects the installed wheel while retaining test
helpers. The development setting adds `src`, which would shadow the wheel's
native extension in this container. The native SSD tests use synthetic, isolated files and an independent byte
oracle. Harness tests use the native request preparation with a small tokenizer,
including oversized counts, image expansion, validation, framing, and bounded
preparation, plus discovery metadata: template fingerprint precedence;
rejection of changed, invalid, unreadable or missing source and of changed
blocks or bindings; effort defaults; and code provenance. YaRN tests compare frequencies against the pinned Transformers
reference and test context/memory admission.

Synthetic CUDA verification runs through the project CUDA launcher
(`/opt/harness/cuda_entrypoint.py`) to enable the same driver compatibility setup
as the runtime image. It allocates no full model weights:

```bash
docker run --rm --network none --gpus all \
  -e MAX_JOBS="$TF_BUILD_JOBS" -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 \
  --entrypoint python3 \
  tensorfold-gb10-fork:verification /opt/harness/cuda_entrypoint.py python3 -m pytest \
  -o pythonpath=tests \
  tests/cuda/test_flashnext_yarn.py tests/cuda/test_flashnext_vision.py \
  tests/cuda/test_flashnext_forward.py tests/cuda/test_grammar_mask.py \
  tests/cuda/test_vision_patch_conv.py -q
```

These tests cover native byte equality, large-position YaRN, INT8/INT4 KV,
vision/MRoPE, concurrent forward paths, MTP and CUDA graphs. Full-model checks
require the checkpoint and an isolated validation slot or maintenance window.

On 2026-10-06, the pinned nightly image passed 1,543 CPU checks with 21
platform/fixture skips and all 88 synthetic CUDA checks on the GB10. Five
generation-free cases using the actual checkpoint tokenizer matched the running
service's prompts, token arrays and counts exactly, including tools and thinking.
An additional 19 CUDA grammar cases passed against an independent CPU matcher
oracle across FP32, BF16 and FP16 logits. These checks establish component
behavior; full-model startup and expanded
context quality, memory and performance are still deployment gates.

Later native AMD64 installed-origin CPU qualification completed 25 successful chunks against the
normal Source06 verification image: 6,214 non-skipped passes, zero failures/errors and 155 explicit
skips over its qualified 386-path Linux inventory. These counts retain that source-bound snapshot before the new maintained Rotor7 native GPU test; the changed runtime has separate qualification. The qualified read-only test fixture preserved installed
package/native origins; its full 1,033-file native UID-1000 hashes matched before and after.
The dated GB10 counts above retain their original scope. Current source/image identities, default-prefetch
generation observations and completed current CLI/API qualification are recorded in the
[README](../../docs/fork-reference.md#verification-and-development) and
[optimization validation](../../docs/optimization-validation.md). The tested notification and full-request optional expert-arena alternatives retain the original notification and fixed-cache policies. The seven-bit decoder lookup was selected only for the [controlled AMD64 serial/MTP region](../../docs/fork-reference.md#controlled-rotorquant7-decoder-comparison), without a new public flag; it does not change the full-prefetch Compose profile. The separate aggregate-room-clipping diagnostic was inapplicable in its measured workload, so no arena-lending/clipping path is retained. The frozen AMD64 shipping build/native audits, baked packaging and fresh seven-group API qualification are complete; [the shipping results](../../docs/fork-reference.md#frozen-source-shipping-qualification) name commit `07f4294…` and its actual image/wheel identities. These AMD64 results do not add GB10 performance or context coverage; the closing documentation-only update leaves qualified runtime code unchanged.

The nightly Triton bindings emitted nanobind reference warnings at interpreter
shutdown after the CUDA suite, which exited successfully. Small isolated compiler
and GPU probes did not reproduce them. Sustained full-model memory behavior still
needs validation; the warnings are retained rather than suppressed.

For current foundation refreshes, follow [the schema3 generation, build and audit procedure](foundation.md).
The original schema1 inputs are archived under `history/20261006` with their
source commit and byte hashes. They retain historical evidence; reproducing
them requires their original tooling revision.

For an intentional refresh, use actual reports produced for that selection and
the maintained [external-output generation workflow](foundation.md#refresh-selected-dependencies).
The archived 2026-10-06 report can reproduce only its original profile/tooling;
it is not an input to current schema3 generation. Owned sdist builds need a native
report per architecture. The following command shape uses explicit new
report/output paths:

```bash
# On an AMD64 host; the archive is the pins' downloaded interpreter.
python3 deploy/gb10/resolve_dependencies.py --architecture amd64 \
  --archive "$TF_FOUNDATION_ARTIFACTS/cpython-3.15.2+20261110-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz" \
  --constraints-manifest deploy/gb10/foundation-manifest-amd64.json \
  --output new-reports/resolver-amd64.json
python3 deploy/gb10/lock_dependencies.py --architecture amd64 \
  --pins deploy/gb10/nightly-pins-amd64.json \
  --report new-reports/resolver-amd64.json --output-directory new-generated/amd64

# On an ARM64 host with the ARM64 archive. The constraints input is the ARM64
# foundation-manifest.json with the intentionally refreshed distributions removed
# (see foundation-refresh-20261201.md).
python3 deploy/gb10/resolve_dependencies.py --architecture arm64 \
  --archive "$TF_FOUNDATION_ARTIFACTS/cpython-3.15.2+20261110-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz" \
  --constraints-manifest "$TF_ARM64_CONSTRAINTS" \
  --output new-reports/resolver-arm64.json
python3 deploy/gb10/lock_dependencies.py --architecture arm64 \
  --pins deploy/gb10/nightly-pins.json \
  --report new-reports/resolver-arm64.json --output-directory new-generated/arm64
```

The generator checks wheel architecture/ABI, Python versions, approved origins,
nightly hashes and the full target dependency closure, including transitive
extras. A cross report requires explicit declaration and retains its actual
resolver architecture; kernel-dependent markers require native resolution.
The new report must preserve the relevant genuine pip metadata and its original
byte hash. Dependency selection/provenance does not replace native
image installation, payload hash verification or CUDA/model checks.
Update the image/cache identifiers with the pins and rerun CPU, GPU and model
gates. Do not hand-edit generated requirement locks.

## Deployment upkeep

`compose.yaml` is the captured **GB10 Flash Next deployment profile**. Its memory limit,
CPU set, local model path, context and slot configuration are specific to that
recorded deployment. It does not substitute the source-specific NVFP4 validation above.
Start a different machine with its own model, resource budget and context using
the standalone command in the [fork README](../../README.md).
The runtime image's default entrypoint already invokes the CUDA compatibility
launcher and Harness; pass `serve` and its model/options after the image name.

The images default to the container's root user. Model files must be readable,
and the persistent `/cache` directory must be writable by the user selected for
the container. Keep a local model mount read-only when downloading is not
needed. Changing `--user` requires checking those paths and the runtime's home
directory; the verification stage makes its public project files readable to
unprivileged test workers. No model or kernel cache belongs in a source checkout.

For the GB10 profile, set `HF_CACHE`, `KERNEL_CACHE`, and `TENSORFOLD_IMAGE` for
the selected paths and built image, then use:

```bash
docker compose -f deploy/gb10/compose.yaml config --quiet
docker compose -f deploy/gb10/compose.yaml up -d
docker compose -f deploy/gb10/compose.yaml ps
docker compose -f deploy/gb10/compose.yaml logs --tail 100 -f tensorfold
curl -fsS http://127.0.0.1:8888/health
curl -fsS http://127.0.0.1:8888/v1/models
curl -fsS http://127.0.0.1:8888/stats
docker compose -f deploy/gb10/compose.yaml stop tensorfold
docker compose -f deploy/gb10/compose.yaml start tensorfold
```

The profile sets `TENSORFOLD_FAILURE_CAPTURE_DIR=/cache/failure-captures`, inside the kernel-cache bind, so on the
host it is the `failure-captures` directory under `KERNEL_CACHE`. The server writes there only when a reply fails in
a way it names: a reply that ended at an end token with its think block still open (finish `stop`, reasoning and
no answer) prints one warning line with its request id, and is captured there with its request (image and video parts
redacted), generated token IDs and statistics. A normal reply's request is never logged or captured (its `done` line
carries its request id, counts, timings and a token hash only). The directory holds at most 32 files and 256 MiB; a
capture that would pass either is skipped with a line saying so, so remove captures once read. Files are readable by
the container's user only; the captured prompts are the user's data. Remove the variable to keep the warning line
alone.

`GET /stats` (JSON) and `GET /metrics` (Prometheus) report load, KV memory, prefix-cache occupancy and totals for
monitoring and for Harness's background-work gating; neither is logged when it succeeds.

When updating this service alongside Harness, deploy the consumer's
[explicit tool-enforcement selection](https://github.com/kklouzal/Harness/commit/410bbbf8222c8f75e469b5a019dc88c712e54b66)
first. Older consumers mark every tool strict, including schemas with unsupported string-length constraints; the
enforcing server returns HTTP 400 for those requests. The updated consumer keeps every schema and execution-time
validator, explicitly relaxes only the audited ordinary tools, and retains strict private submissions. TensorFold
never retries a strict request without enforcement. The 2026-10-17 qualification uses the local AMD64 host; it does
not replace the dated GB10 deployment receipts or perform a GB10 rollout.

Initial kernel compilation and full-model loading can take minutes. Read startup
logs and use the health endpoint to establish readiness before sending requests.
The profile's health check allows a 15-minute initial startup period. `stop` and
`start` retain the container; `restart tensorfold` restarts it. After rebuilding
with a new source commit and image tag, set `TENSORFOLD_IMAGE` and run `up -d`
to replace the service, then repeat health, model, generation and restart checks.
Retain the previous image tag for rollback until those checks pass. Updating
packages inside a running container would discard the build's recorded identity.

When changing features, flags, defaults, pins, deployment settings, or qualified
performance/validation results, update the root README and affected guide in the
same change. Follow [CONTRIBUTING.md](../../CONTRIBUTING.md) for source validation
and upstream merges. Documentation changes to `README.md` also change the wheel's
package metadata, so publish a fresh source capture and image identity while
reusing native compilation evidence only where its actual inputs still match.

## Gemma 4 E2B deployment baseline

On 2026-10-31 the complete BF16 E2B target and BF16 DFlash2 companion were deployed as
`gemma4-e2b-tf` on port `8888`; the [receipt](deployment-gemma4-e2b-baseline-20261031.json)
records the client model alias `gemma4-26b`, which the tracked `compose.gemma4-e2b.yaml`
does not set. The [E4B cutover](deployment-gemma4-e4b-20261101.json) and the 26B-A4B
deployments ([2026-11-01](deployment-gemma4-26b-a4b-20261101.json),
[AEON, 2026-11-02](deployment-gemma4-aeon26b-20261102.json)) later replaced it on that port.
The baseline enables native image/video/audio input, text output, eight
verification rows and a 131,072-token configured context, with the checkpoint's
own template. The former 26B container was stopped and retained for rollback.
The [E2B recipe](../../docs/recipes/gemma-4-e2b.md),
[validation record](../../docs/gemma4-e2b-validation.md) and
[immutable baseline receipt](deployment-gemma4-e2b-baseline-20261031.json)
record the scope.

Installed-image CPU/native processor and HTTP/Harness qualification passed.
The full native-context run used source-mounted code through the same protected
SDK before wheel installation; do not describe it as an installed-wheel 131K
exercise. All older bare-entrypoint GPU runs remain debugging evidence only.
The BF16/eight-row baseline has not won a comparative prefill/decode performance
selection. Keep the protected CUDA/Harness launch and provider checks intact;
do not carry the 26B checkpoint's template or performance claims into E2B.

An application-only rebuild can reuse an already qualified owned runtime with
the required pinned dependencies. Build from a clean source capture with
`Dockerfile.application`, supplying `APPLICATION_BASE_IMAGE` and `SOURCE_REVISION`
explicitly and selecting `--target runtime` or `--target verification`. Record
the resolved immutable base image ID before and after the build. This path
rebuilds the complete owned wheel and native extension, replaces the previous
TensorFold package through the existing guarded installer, and audits the
protected foundation. It preserves the base's CUDA launcher/provider policy;
dependency changes require the full foundation workflow above. Qualify the
installed result before a live cutover.
