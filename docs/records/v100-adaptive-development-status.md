# V100 adaptive development status, October to December 2026

What the ProviderOne work on eight V100s had implemented, tried and qualified, one entry for each increment. The target was Qwen3.8 Flash Next
(SC117); that lane has been paused since November 2026. Entries describe the source and the images of their date.

See also the [design](../../ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md) and the
[map from design to source](providerone-implementation-status.md).

## V100 (SM70) adaptive development status

The V100 path is being refactored against the
[adaptive inference specification](../../ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md):
full-context capacity planning, unique GPU histories, bounded execution and live
controls. [Implementation and qualification boundaries](v100-adaptive-validation.md)
separate source checks from the pending eight-V100 model, quality and performance
gates. The historical [Flash Next V100 results](measurement-archive.md#flash-next-mixed-gguf-on-eight-v100s) keep their original source and layout.

### Model target, formats and positional contracts

The revised initial target is the pinned SC117 `IQ3_S` split checkpoint in the
specification. Its mixed tensor inventory includes Q2_0, Q6_K, IQ2_S, IQ3_XXS,
IQ3_S and IQ4_XS; the host and SM70 decoders preserve those original blocks.
Independent pinned GGML wire checks cover the host decoders. New SM70 device,
full-model, media and capacity qualification remains pending; historical model
results in [Flash Next mixed GGUF on eight V100s](measurement-archive.md#flash-next-mixed-gguf-on-eight-v100s) do not qualify this target.
The GGUF recurrent importer preserves stored FP32 `A_neg=-exp(A_log)` and its
coupled value-head permutation; the FP16 chain consumes that representation
directly. HF-backed providers retain their `A_log` representation. Source
import/recurrence controls are separate from pending V100 numerical qualification.

The V100 model recipe now matches the governing design's first packed MTP
candidate: the pinned Unsloth shared-Q8 companion, sharing the target vocabulary
weights with explicit QSA 4/2048. This corrects a stale guide reference to a
different SC117 companion; it does not select a qualified model or drafter
winner. See [artifact identities](../../deploy/v100/README.md).

The revised design's shared-GGUF MTP importer preserves the selected target
embedding/head, validates the ordered token-ID mapping, and declares QSA ratio
four with a 2,048-token complete-group budget. Import controls do not qualify
MTP execution, acceptance, quality, or performance on the new V100 stack.

The unique GPU-history source path keeps completed pooled indexer keys and a
bounded four-row raw tail with coordinates, protected append/proposal state and
cut snapshots. [Compact indexer contracts](../components/compact-indexer.md) describe
rollback, prefix reuse and the pending device qualification.
Its new positional profiles initially require unique history and use issued,
generation-bound coordinate frames before computation. Replicated execution
keeps its existing native/YaRN policy; new explicit profiles are refused there.
These source contracts do not qualify extended context or media execution.
The optional attention preparation policy can use fixed four rank KV-head
groups; full TP8 weights and canonical indexer selection remain unchanged.
Selected source foundation CCCL/CUTLASS headers are verified and included in
native build identities. These additions have no new V100 performance claim.

Opt-in [serving profiles](../serving-profiles.md) implement model/context/KV/method
transitions on the existing worker and communicator, including unavailable-state
load retry. Host protocol/lifetime checks are separate from pending actual
eight-V100 loading, quality and performance qualification. Prepared profiles
bind the resolved target/companion position receipt and complete source closure
for the adaptive TP8 unique-history layout. Other maintained layouts retain
legacy source/CLI behavior. Explicit native/YaRN candidates remain unqualified
until their runtime, method, media, capacity and quality gates pass.
The initial compact Q4 candidate is the distinct `rotorquant-iso4-sm70-v1`
format; `rotorquant-planar4-sm70-v1` remains its later equal-memory comparison.
Wire/source checks and reference-stack compilation do not qualify either
candidate's V100 quality, long-context execution or performance.

The V100 State separates its admitted logical token/position lifetime from
physical cache storage, including method guard rows. Full-window reservation
continues to allocate and charge every physical row; guards do not extend
context or positional validity. Clone, recovery and retention preserve both
limits.

### Deployment, NUMA and capacity

The V100 Compose profile now starts the measured production path by default: the
owned-routed parent with native TP8/ETP4 experts, an execution-profile manifest
generated into tmpfs at container start (native owner families and the 227-key
exact-graph catalogue, captured at startup), RotorQuant Q4 `rotorquant-iso64-norm4-h64`
KV and 32 complete 262,144-token windows. The previous default (ordinary launcher,
FP16 KV, Torch reference experts) took 266 s to the first token of a 2,014-token
prompt; it remains available as `P1_V100_LAUNCH=reference` for teacher and
qualification tools. Thinking-on requests (the default) are admitted on all 32 lanes:
HTTP host payload grows with each reply instead of reserving the whole 262,144-token
window up front (32 simultaneous thinking requests ran at once). Numbers and limits: [production launch](../../deploy/v100/README.md#production-launch-compose-default).

Personal V100 deployment profiles cap Q8 KV at 24 concurrent requests and the
SM70 Q4 profiles (`rotorquant-iso64-norm4-h64`, the default, and `rotorquant-iso4-sm70-v1`)
at 32, retaining the full context and VRAM headroom.
These are administrator ceilings; the engine's capacity checks remain in force.
See [the profile configuration](../../deploy/v100/README.md#personal-concurrency-ceilings).

The eight-V100 deployment now requires a sealed NUMA placement plan and a
worker seccomp profile derived from the running Docker default. Each rank binds
CPU cores and host-memory allocation to its GPU's PCI-local node before exec of
Torch/CUDA, then verifies actual placement again after CUDA and startup. The
unprivileged container permission, eight-rank CPU/exec and actual eight-GPU
Torch/CUDA/NCCL/page/thread placement gates pass. The frozen Source18 ProviderOne
reference, maximal 1Cat combination and capture-only GDN Value8 variant passed
the bounded full-model NUMA gate with TP8/ETP4,
24 full 262,144-token Q8 windows, MTP4 and a paid graph catalogue. Its six requests
include exact 64-token serial/MTP agreement and matching complete IDs across
those three variants; broader quality and matched performance
qualification remain pending. The private campaign accepts the required NUMA settings and forwards
the sealed plan to its supervisor. Both GPU-history and RAM-archive deployment
recipes require the worker-purpose profile. See [V100 deployment](../../deploy/v100/README.md).

Verification-only NUMA capture has a separate fixed CAP40 role. It authenticates
the owned launcher image and actual UID/GID1000 process with only
`CHECKPOINT_RESTORE`, then extends that independently captured Docker default
with the existing narrow worker BIND/self-query rules. Ordinary default-capability
archive/worker profiles remain separate. CPU role and syscall checks do not
qualify the next application image or model; regenerate its matching authority.
See [verification capture](../../deploy/v100/source-foundation.md#fixed-cap40-numa-capture).

The private generic native-contract Host accepts optional paired resource fields
`cpuset_cpus` and `cpuset_mems`: nonempty sorted distinct nonnegative integer ID
lists, bounded to 4,096 entries each. It passes both masks to Docker before worker
start and checks the inspected CPU/memory cgroup allowance. Omitted fields keep
the existing quota-only behavior. The prepared model NUMA route retains its
separate sealed-plan authority and rejects these competing fields. These masks
restrict CPU and memory-node eligibility; they do not prove per-allocation NUMA
residency or qualify a native GPU workload. The immediate required region is the
owned SM70 component gate; other host topologies require actual resource admission.

The same installed private profile subsequently computed and physically allocated
27 full-context resident slots on every V100 with automatic session/window
selection. Both arithmetic MTP/cold-serial smoke responses matched exactly and
retirement was clean. This verifies allocation at context 262,144; simultaneous
activity, populated near-full histories and throughput remain separate gates.
See [the resident allocation result](v100-adaptive-validation.md#automatic-resident-allocation-on-eight-v100s).

A separate maintained full 32 ISO4 capacity gate uses the ordinary installed
API and shared capacity producer. It requires 32 actual native-context State
owners per rank, MTP4/E160 and all 40 graph keys, retaining the original 36. It
does not widen the24-Q8 C8 teacher or infer populated-history correctness,
independent CAP40 origins, model quality or P3. The native v3 run produced all
eight valid full 32 capacity receipts, captured all 40 keys and reached ordinary
READY with zero inference requests. Its post-close SDK audit was interrupted
during shutdown, so v3 remains an overall failure. The corrected v4 run passed
all eight capacity/READY proofs and full SDK postchecks, exited 0 and retired
with unchanged GPU health. This verifies the declared capacity/lifecycle region,
not populated-history correctness, quality or throughput; see
[its contract](optimization-validation.md#full32-iso4-capacity-gate).
The gate preserves the declared absolute model namespace inside its container
so generated GGUF metadata retains its sealed target and MTP paths.
Its import-origin checks distinguish authenticated installed application modules
from tool imports when filenames coincide.
Full 32 retirement pays the required post-close SDK audit within the existing
operation deadline; expiry and cleanup failures remain failed outcomes.

Automatic graph admission for the complete resident SC117 region now derives
its allowance from observed worst-rank headroom after 24 Q8 or 32 Q4 full-context
windows and all remaining service promises. Unused startup reserve can fund
graphs; required workspace, snapshots, copy overlap and absolute grants remain
protected. The Q4 v3 run supplies scoped physical-capacity/graph evidence;
positive Q4 lifecycle closure is verified. The Source40 Q8 forced-prefix pair
also completed: all 528 target-logit vectors matched bitwise, while recorded MTP
probabilities differed. Unforced MTP quality and matched performance remain
pending. See
[admission scope](optimization-validation.md#full-window-graph-headroom).
Personal profiles use explicit 24/32 ceilings. Uncapped automatic capacity still
maximizes sessions; graph fit depends on the headroom left by that selection.

The private C8 teacher can request `capacity_contract=full-window-physical-headroom-v1`.
Its versioned startup and HTTP capacity records bind the complete native windows,
speculative tail, eight physical rank baselines, unchanged service workspace,
all-rank graph minimum, settled private graph ownership and issued retention.
The shared proof validator distinguishes full 24-slot Q8 and 32-slot Q4 capacity;
the C8 teacher operation remains explicitly 24-slot Q8. Focused CPU contract controls pass;
actual Source37 capacity, numerical quality and performance remain separate gates.

The V100 image runs on [CPython 3.15.2](../../deploy/v100/python315-runtime.md), built by
the source foundation: the pinned python-build-standalone 3.15.2 archive at
`/opt/python3.15`, the owned PyTorch source rebuilt for cp315, and owned source builds
of Triton 3.2.0 (with a compatibility patch), PyYAML and xgrammar, which have no
usable cp315 wheels. The serving image also carries the hash-pinned Pillow 13.0.0 cp315
wheel for the image loader (`Dockerfile.pillow`; image `py315-app-48c51356-pillow13`). On 8×V100 (SC117 IQ3_S, TP8/ETP4, MTP4, `--context 262144
--parallel 24`, manifest `m-bdec-pad35`, greedy, 512 output tokens), two sessions per
arm of the pipeline-built image against the CPython 3.12.3 image `cf8c0ff6` measured
prefill geomean 1.004 (0.998–1.010) and per-stream decode geomean 1.003 (0.983–1.024)
over 4K/16K × C1/8/16/24 with no cell regression (C32 needs 32 lanes); golden-vg2 and
the ten long greedy prompts were identical in every fresh process, and warm startup was
91 s versus 97 s. An earlier 32-lane comparison with manifest `m-profile7h32` measured
decode geomean 1.041 (1.019–1.063), including C32.

### Serving, admission and startup

Ordinary V100 HTTP admission now binds the actual FIFO scheduler, request-limit
owner and plain ByteLevel tokenizer before using the pinned CPython payload
projection. It separately pays completed HTTP continuations, default-cache
clones and one-shot JSON encoding. Profile-managed Apps keep conservative accounting
through profile publication. This retains the physical/cgroup guard,
full context, MTP and existing route limits. A proven native encoder allocation
failure poisons the HTTP owner and notifies cohort retirement before any encode
retry. The installed `d48e96a1`/`f4cbd945` diagnostic then served one controlled
HTTP chat request successfully: `OK`, two completion tokens, `finish_reason: stop`.
It retained configured context 262,144, TP8/PP1/ETP4 and shared-Q8 MTP depth 6,
then retired normally. Persistent compiler caches were retained. Whole-profile
quality, capacity, performance and private owned-native qualification remain open.
The source default is now MTP depth 4; the successful historical run used depth6.
See [the HTTP envelope scope](v100-adaptive-validation.md#ordinary-http-host-envelope).

The V100 source now has one App-owned host-payload pool with grants before
allocation and ownership through worker, socket and error retirement. Its C27
joint-reservation control passes with unchanged service limits; 591 distinct
CPU test nodes and 21 subtests passed across the explicitly scoped runtime
environments. The installed successor subsequently loaded the model, materialized
32 full-window Q4 States on each rank and completed the [partial phase benchmark](measurement-archive.md#sc117-adaptive-path-measurements).
See [the host-credit scope](v100-adaptive-validation.md#ordinary-http-phase-credit-integration).
Generation credit is sized by each prepared request's prompt plus output
extent rather than the configured context (thinking/tool/grammar requests keep
a full-context output envelope); SC117 at `--context 262144 --parallel 24`
(image `cf8c0ff6`) now admits 24 simultaneous plain 4K or 64K-prompt requests
with 512 output tokens instead of refusing 20 of 24 with HTTP 503.
Output presentation (decoded text, reply/tool graphs and their future encoding)
is now paid by each reply's actual decoded bytes instead of 262,144 tokens at the
tokenizer's worst decoded piece (128 bytes), which was 84% of a thinking/tool/grammar
envelope (about 44.7 GB each, so only about four fit). On the concurrent FIFO
scheduler the token-proportional owners (Stream/follower/mailbox lists, RPC and ID
forecasts) grow with the reply too: a generation pays its prompt plus 4,096 reply
tokens and a 64 KiB text allowance; the scheduler holds each reply to its paid token
ceiling (every emission window is reserved from the mailbox), and the HTTP owner
raises the ceiling at least 2,048 tokens ahead of the reply and the text allowance by
actual decoded bytes, each by half again. Other engines keep the whole extent up
front. A growth that does not fit
waits ahead of new requests for at most `--queue-timeout-s`, then ends only that
request with `server_is_overloaded` (an error event and `[DONE]` on a stream; nothing
is appended); a prepared request's first grant now waits in the FIFO until the queue
deadline instead of refusing. `/stats` reports the pool (`host_payload`). On 8x V100
with the production Compose (Q4, 32 x 262,144 windows, thinking on), 32 simultaneous
thinking requests (4,000-token prompts, 1,024-token replies) all ran at once (32
decoding, none waiting; about 0.5 GB of pool each against a 34.8 GB pool with the
host prefix tier charged), 48 were all served (16 queued), and a 20,000-token
thinking reply grew past its first allowances without errors. A request whose prompt
and reply together reach the full 262,144 tokens still holds about 4.3 GB plus its
decoded text at that point, so the pool bounds how many such long sequences can grow
at the same time; the others wait, then fail as above.

Ordinary TP admission now releases completed RPC frame payloads after a
recoverable `NoRoom`, preserving the original exception and queued Stream data.
Source checks cover leader and seven-peer retries without cyclic GC; managed
profiles retain their existing retirement certifier. Installed/model integration
and the host-admission successor remain pending. See
[the lifetime evidence](v100-adaptive-validation.md#ordinary-tp-admission-error-lifetimes).

Prompt-encoding helpers now accept optional request-local allocation callbacks
before token-ID conversion, literal expansion, segment-cache access and rendered
part construction. An isolated source check passed 78 CPU tests with no skips;
the complete host-credit integration remains pending. See
[the callback scope](v100-adaptive-validation.md#prompt-encoding-allocation-boundaries).

Progress fixtures now verify the existing internal polling and coalesced-delivery
contract while keeping wire progress opt-in. All 33 stats tests passed against
the unchanged installed V100 runtime. See
[the fixture reconciliation](v100-adaptive-validation.md#progress-fixture-contract-reconciliation).

Source startup diagnostics now separate the existing GGUF target-load interval,
stock-MTP attachment, vocabulary binding and surrounding engine setup. They
report host elapsed/submission time without extra device synchronization or
changing the existing warmup milestone. An installed probe measured substantial
pre-weight and target-load costs. The planner reuses validated
GGUF inventories while preserving authoritative JSON, RoPE and EOS handling.
Inventory-only and compact-row prepared CPU plans are byte-identical to the
prior reference. The combined CPU model-plan mean fell from 16.024 s to 6.114 s;
the private native functional run below also exercised that planner checkpoint.
No integrated startup gain is claimed; further startup optimization is deferred.

The V100 finite backend caller admits one logical text request at a time through
the same model, native-buffer and tensor-parallel host commitment authority before
submission. Its bounded token/result consumer adds no HTTP, metadata or Responses
cache route. The owned ByteLevel payload helper binds the actual tokenizer/native
artifact and selected Python runtime; valid FIFO child metadata has an enforced
versioned schema. Wheel `f17b5d8c` passed 182 focused normal-installed resource and
FIFO checks. Actual target admission/output, the complete HTTP envelope, model
quality, capacity and performance remain separate pending qualification gates.

Adaptive startup drains the synthetic warmup request through every bounded
prefill pass and its decode before publishing FIFO admission. Its temporary
prompt/order owners retire before that policy transition; warmup errors stop
startup instead of publishing an unwarmed slot. Actual model output and
performance qualification remain pending.

The adaptive unique-history modes share an owned synchronous Store selected at
startup for request-scoped, GPU-retained and RAM-retained operation. CPU checks
cover listener ownership, rank agreement, cleanup and conditional resource
composition. Existing legacy and other hardware paths retain their transport
selection.

### Source foundation, SDK and media

The revised V100 foundation is a
[CUDA 12.9 source-build candidate](../../deploy/v100/source-foundation.md).
The historical cu126 wheel image is reference evidence and does not qualify
the selected combined dependency stack.
Its [process-issued software binding](../components/sm70-software-binding.md) verifies
sealed source-stack inputs without granting compiler/device/model qualification.
Its combined source/media authority also checks the protected CPU processor and
decoder closure; a source-only record cannot satisfy the combined verifier.
The additive [CPU media source image](../../deploy/v100/media-foundation.md) supplies
the pinned TorchVision/Transformers processors and PyAV/FFmpeg decoder stack.
The internal [bounded CPU media frontend](../components/sm70-media-frontend.md) adds
explicit encoded replay ownership, fresh supervised CPU workers, actual-PTS
metadata and lazy whole-image/temporal-pair FP32 pixel leases. It requires an
admitted envelope and canonical token planner; it adds no default service activation.
CPU software controls remain distinct from pending media service, SC117/mmproj,
V100 resource/quality/performance and compiler qualification.
A [bounded mmproj vision component](../components/sm70-vision.md) maps the selected GGUF
weights into the pinned Qwen4Exp FP16 encoder and requires the combined software
authority. Pinned-HF CPU import/output controls pass, and installed CPU checks
cover the composed media frontend and TP8 serving source path. Actual V100/TP8
media execution, model quality, capacity and performance remain unqualified.
Measured execution profiles use a separate
[content-verified identity and evidence manifest](../components/execution-profile-manifest.md).
A manifest-selected [software NVFP4 SM70 candidate](../components/sm70-nvfp4.md) now
retains supported original packed weights and decodes bounded FP16 tiles through
the shared family engine. It requires an explicit numerical/source manifest and
`--precision full`; artifact quality, actual V100 execution and performance
remain unqualified. Existing Blackwell paths retain their current selection.
CPU/source controls cover bounded hashing, operand ownership and descriptor
device boundaries. Protected source-SDK SM70 compile/link/import checks pass;
actual device and model gates remain open.
Its optional native preparation section builds bounded partial attention graphs
before admission; explicit qualification trials remain unqualified until the
source-built V100 stack and actual device/model gates pass.

The explicit `--media-profile-manifest` candidate combines the bounded CPU
frontend, one fixed encoder, shared TP input rows and target/MTP ownership. It
requires `--vision --no-graphs` and an explicit complete resource envelope; see
the [media integration contract](../components/sm70-media-frontend.md#serving-integration).
Source-composition checks are separate from actual V100 qualification.

The genuine source-built SM70 SDK is now installed in immutable image
`sha256:a24a579e3ffd2a1ead0def6b0d68947d94796135c00c946e8440ebe1f47c5015`
from `e90caf58`. Its protected software audit and two runtime CPU tests passed.
On GPU0 of `V100_HOST`, the normal guarded native ETP4 loader then compiled and
passed all 49 component cases, with no skips. These results qualify the recorded
software/component boundaries; full-model TP8/ETP4 quality, capacity, performance
and compiler issue6111901 disposition remain open. The reference serving path
remains selected. See [installed SDK and native execution](v100-adaptive-validation.md#installed-sm70-sdk-and-native-etp4-component).

Standalone primitive, library and synthetic reconvergence probes have now passed
40 single-device runs across all eight V100s on `V100_HOST`, plus 12 Compute
Sanitizer runs on GPU0. These 52 jobs establish the recorded component-fixture
results; native expert, multi-rank NCCL, model and installed SDK evidence have
separate identities. See [physical component evidence](v100-adaptive-validation.md#physical-standalone-component-campaign).

The corrected four/eight-rank SM70 collective fixture passed both physical GPU
cases with no skips on `V100_HOST`, following 42 passing CPU status-cohort controls.
It verifies the explicit legacy Store/origin policy, word/status exchanges and
side-stream graph replay. The first fixture failure remains preserved; these
communication checks do not qualify NCCL throughput, native ETP4, models or the
final SDK. See [communication evidence and limits](v100-adaptive-validation.md#collective-fixture-store-backend).

The subsequent protected installed image `a24a579e` also passed both four- and
eight-rank collective cases with no skips. All 12 worker traces, initialized
library paths, post-process software audit and retirement checks passed. This
is communication correctness evidence; scheduler, distributed ETP4 model and
throughput qualification remain separate. See
[installed-image results](v100-adaptive-validation.md#installed-sm70-sdk-and-native-etp4-component).

The V100 source-build workflow can now reacquire its frozen APT/Python inputs
with verified hashes, durable cache reuse, an explicit Ubuntu snapshot option
and a staging byte cap.
The earlier 197-input acquisition and offline source-builder success retain their
dated receipts. The refresh's191-DEB bundle and newly generated Python closures
have separate build/integrity evidence in the shared refresh ledger. These are
dependency preparation results; they do not qualify the SDK or native model
execution. See [input staging](../../deploy/v100/source-foundation.md#reacquire-the-frozen-build-inputs).

The V100 source and CPU media producers support explicit `MAX_JOBS=1..64`,
preserving default 4 and matching CMake/OMP limits. Larger target builds require recorded container
CPU/memory budgets and a fresh producer/environment receipt; this does not
change source pins or imply a measured build-speed gain. See the
[build resource contract](../../deploy/v100/source-foundation.md#build-stages).
Future media stages durably record intent before build effects and atomically
publish completed job facts, requiring a new producer checkpoint; this does not relabel or restart an already-running SDK build. See
[media resource receipts](../../deploy/v100/media-foundation.md#build-resource-contract).
Future PyAV builds also pass an owned, hashed `DIST_EXTRA_CONFIG` to pinned
setuptools so `build_ext` selects the declared C/C++ extension job count.
This preserves the vendor Make command and flags, does not parallelize Cython,
and does not relabel the completed frozen media build or claim a speed gain.

Active V100 producer/media dependencies select fixed Ninja 1.13.2, with pinned
wheel-to-executable ownership proof and an explicit CMake tool binding. The
interrupted old-tool wheel remains held; a successful exit alone cannot certify
its completion. Actual signal/build evidence and final SDK gates stay separate.
See [the fixed-tool contract](../../deploy/v100/source-foundation.md#fixed-ninja-producer-boundary).

Fresh SDK bootstrap now stages the exact owned source patch, prepares its native
prerequisites and produces a genuine editable-build compilation database before
required lint and commit finalization. Final SDK capture rejects bootstrap-only
outputs. Native AMD64 checks passed 112 producer/input/install tests and 17
subtests, with two selected-SDK-receipt skips. The actual native editable
framework build, full five-path Spin checks, exact source-commit finalization,
postcommit metadata rebuild and CPU-load readback have also passed. The TP8/ETP4
native operator separately passed offline SM70 compilation and diagnostic
loading with unchanged inputs; no GPU kernel was invoked in that earlier run.
A subsequent genuine final source build/export and installed-SDK software audit
passed; the earlier interrupted-tool generation remains quarantined. Full-model
V100 qualification remains pending. The owner has
directly authorized the necessary pinned builds and tests; permission is no
longer the blocker for that work. See the
[source-build evidence](../../deploy/v100/source-foundation.md#executed-fresh-bootstrap).

The V100 audit policy separates the pinned Torch build from current CPU dispatch
and conditional CUDA metadata; current images are captured under that version-2
policy by the source pipeline (the CPython 3.12 rebind recipe was retired with the
3.15.2 port); see the
[portable audit record](../../deploy/v100/source-foundation.md#portable-build-and-host-audit-policy).
Software identity, actual V100 execution and compiler/model qualification remain
separate gates.

The source audit classifies the observed non-executable shared-anonymous
`/dev/zero` backing as runtime data. Code/provider/source artifact retirement
remains a fatal software-integrity failure; the
[versioned mapping policy](../../deploy/v100/source-foundation.md#portable-build-and-host-audit-policy)
keeps data allocation observations separate from software authority.

Source-built V100 runtimes retain the reference attention path. The private
cu126 attention candidate queries its wheel-specific cuBLAS metadata only for
its exact historical Torch/git/CUDA build; other builds keep their actual
math/workspace/device descriptor and remain ineligible for that candidate.

### Architecture increments A1–A7

Shared artifact I/O now has a neutral source boundary: bounded GGUF inventory
and path resolution live in `providerone.gguf_file`; common safetensors/JSON
file checks live in `providerone.tensor_file`. Flash Next still owns its model
configuration, architecture admission and decode recipes. Reading another GGUF
architecture's inventory does not add inference support. The move preserves
existing format and numerical contracts. Focused boundary controls and static
checks passed. A fresh built-image check verified installed neutral-module origins
and no source overlay: 1,264 tests passed, 12 pre-existing failures remain
unqualified, and four tests were skipped. This is scoped I/O qualification,
not an all-green suite or a new hardware/model/performance claim. Production
was not changed. See
[the A1 boundary and remaining gates](v100-adaptive-validation.md#neutral-artifact-io-boundary-a1).

Initial adaptive Flash Next TP8 unique-history serving now selects an explicit
fixed degree-four ownership map; ownership never changes while serving (the live
attention-degree migration prototype was removed 2026-11-20). Prefix/COW, restore,
recovery, replacement and other workspaces keep their separate charges.
Affected source and fresh installed-image controls pass. Each broader batch
recorded 367 passed, four existing ABI/version failures and 12 frontend-version
skips; those target gaps remain unqualified. This is not a measured capacity
or performance gain or physical V100 qualification. See the
[fixed initial ownership contract](v100-adaptive-validation.md#fixed-initial-unique-history-a2).

The PP1 expert-partition implementation has source and fresh installed CPU coverage. The preparation-only
`--expert-tensor-parallel-size 8|4|2` option selects routed-expert tensor parallelism
within a Flash Next GGUF TP8 stage. Nonexpert operators and shared experts remain
TP8; the MoE MTP companion uses the target's partition. New ETP4/2 paths use
explicit reference execution. Each integrated batch recorded 1,217 passed,
29 inherited fixture failures and one optional-fixture skip. Those failures remain
explicit limits; this is not a qualified V100 profile or a production change.
See [PP1 expert partitions](v100-adaptive-validation.md#pp1-expert-partitions-a3).

Canonical SM70 TP8 GPU-history startup now binds one host kernel and eight
distinct V100 SXM2 32GB device identities before NCCL initialization and model
admission. All TP8 ranks use one preflight envelope, so mixed canonical/legacy
participation refuses before dependent waits. This basic identity check does
not qualify the GPU mesh or model performance. Source and fresh installed CPU
batches each recorded 1,458 passes, 37 inherited fixture failures and one optional
skip. See [physical stage admission and limits](v100-adaptive-validation.md#pp1-physical-stage-admission-a4).
A source correction adapts the pinned Torch `_CUuuid` property only at its
trusted capture boundary; untrusted rank records retain strict UUID validation.
The first full-model attempt's pre-weight failure is preserved. A later attempt
reached MTP warm-up but stopped at a read-only Triton cache before readiness.
The original Triton 3.8 scalar/FMA partial is retained after real-shape exact
oracle checks; the maintainer describes best-effort pre-Ampere support, not a
blanket V100 guarantee. Its fused rounding differs from the retained separate
Torch reference. Keep host-backed Triton and native compiler caches across
restarts; no 3.2 downgrade or runtime arithmetic change is selected. See
[FP32 warm-up dispatch and limits](v100-adaptive-validation.md#sm70-fp32-moe-partial-dispatch).

The A5 fixture repair restores those 37 inherited cases without changing runtime
code or removing their assertions. The scoped source and installed batches now
each pass 1,498 tests with one optional companion-fixture skip. Historical A3/A4
counts above retain their original meaning; the new coverage does not establish
V100/model/performance qualification. See [fixture contracts](v100-adaptive-validation.md#restored-fixture-contracts-a5).

Private PP2 components now import only their owned 24-block target slice and
execute a complete four-stream HC boundary using the existing operators.
Input embedding/PLE and output mixer/head have separate owners; global block
identities remain intact. This is internal groundwork, with no PP2 serving flag.
Endpoint services, speculative transactions and full admission/qualification
remain required. A private two-leader transfer component now preserves full HC
and row metadata with bounded ring credits, stream completion and quarantined
failure ownership. It has no serving integration or public flag; actual CUDA/NCCL
and two-server qualification remain pending. See
[stage import and execution](v100-adaptive-validation.md#private-pp2-stage-components-a6).
Source and fresh installed component/regression batches each pass 1,600 CPU
tests with one optional-fixture skip; these controls do not qualify CUDA model
execution or two-server serving. The A7 transfer increment's final scoped source
and fresh installed-image batches each pass 1,670 tests with the same optional
skip; all 782 installed runtime files match the frozen source. See
[transfer contracts and remaining gates](v100-adaptive-validation.md#private-two-leader-hc-transfer-a7).

### TP8/ETP4 expert execution

Current delivery work prioritizes one-server TP8/ETP4 before further PP2 work.
The V100 Compose profile accepts the explicit
`P1_EXPERT_TENSOR_PARALLEL_SIZE=4` setting while preserving unset defaults.
An owned-expert native ETP4 component separates routed and shared widths and
uses bounded caller-owned scratch; it remains unselected pending target/method
admission and actual SM70/model qualification. The existing reference path stays
selected. At typed-component checkpoint `1066e1cc`, scoped source and fresh
installed-image controls each passed 1,692 CPU tests with one optional fixture
skip; this does not establish native CUDA execution. See
[current contracts and limits](v100-adaptive-validation.md#tp8etp4-one-server-native-component).

A private qualification-only engine path now prepares exclusive native ETP4
execution across target, prompt and MTP calls, and can compose the target with
the existing dense TP8 DFlash profile. It reuses activation/output
storage and accounts for the new route arenas within the already-paid routing
reservation. Reference fallback is refused under this policy; default serving
keeps the reference path. At the MTP/none checkpoint, scoped source and fresh
installed-image batches each passed 1,735 CPU tests with one optional fixture
skip. The subsequent DFlash composition passed 1,850 scoped source CPU tests
with two optional large-artifact skips and 194 required controls. Installed
package and native-target evidence are tracked separately; actual SM70 execution
and full-model qualification remain open.
See [prepared execution and remaining gates](v100-adaptive-validation.md#prepared-tp8etp4-execution-and-workspace).

A [maintained private qualification procedure](../../deploy/v100/history/sc117-qualification-2026-10.md#private-owned-routed-qualification-procedure)
now connects that constructor policy to the existing rank supervisor and normal
CLI/frontend/API. Actual per-rank bank, arena and numerical-binding receipts
must complete before listening. The actual SC117 run now matches selected
reference behavior across all 15 requests, including cold serial/MTP and SSE
parity. Known quality remains five of seven; general quality, capacity and
performance remain open, with no default selection. See [the bounded milestone](v100-adaptive-validation.md#private-native-owned-sc117-functional-milestone).

An internal SM70 expert entry point accepts caller-prepared gate/up activations
and reuses the existing grouped down-projection and shared-output publication.
Serving dispatch is unchanged; model qualification remains separate from the
component contract checks.

The private TP8/ETP4 expert comparison now selects ProviderOne or 1Cat gate/up
and down paths independently, including direct raw-IQ2 gate/up. The 1Cat down
candidate uses explicit Q8_1 activation quantization; its output differences are
measured separately from throughput. Stock MTP retains its original FP32 expert
provider and defaults to depth4. Larger target verifier batches and optional
candidate prefill use bounded 32-row panels without reducing admitted concurrency.
The finite teacher controller treats unused prepaid cleanup slots as successful
statuses and preserves the original failure plus every real cleanup error.
CPU lifetime and error controls cover this transport; model and quality
qualification remain separate.

The private [ordered Half partial trial](v100-adaptive-validation.md#ordered-half-moe-partial-component-checkpoint)
passed component checks and has per-rank policy attestation; default policy
and other operators remain unchanged. The current combined-selector candidate
passed 371 installed CPU checks; model and performance qualification remain pending.
The [balanced short Half pilot](trials/sc117-benchmark-trials.md#balanced-ordered-half-partial-pilot)
observed higher mean decode at C1/C8; its partial coverage and prefill variability
do not qualify a new default.

Two further private candidates cover [grouped expert down projection and
reference Tile128 preparation](v100-adaptive-validation.md#private-grouped-down-and-reference-tile-preparation).
The integrated source passed 408 CPU and 17 updated GPU checks; component
results and memory accounting remain separate from installed-model quality,
performance selection and deployment defaults.
The combined application image also passed 744 distinct installed CPU controls
after a startup-fixture correction; enabled full-model performance qualification remains pending.
A separate [private grouped gate/up source component](trials/sc117-benchmark-trials.md#private-grouped-gateup-source-component)
passed 388 pinned CPU controls and 49 strict paired cases on one SM70 GPU, with
zero skips. Its typed two-/four-row trial retains the incumbent default;
full-model quality, capacity and performance qualification remain pending.

### Attention trials

The private `aten-cutlass-q8-normalized-lse-owner-v1` attention trial now has
an opt-in owner integration: bounded Q8/QSA gather, fixed masked 2051-key panels,
normalized FP16 local outputs and FP32 LSE with ordered four-rank weighting.
It reuses the compatible operator in the pinned owned Torch SDK; no xFormers
wheel is installed. Its arithmetic differs from the reference's globally
normalized FP16 probabilities. Aggregate persistent packing and operator
temporaries require explicit admission. On the owned CUDA 12.9 SDK and V100,
45 focused CPU checks and 13 native owner component controls pass, including
changed-KV/mask graph replay and a live-row bit-invariance fixture. TP8 owner
transport, model/MTP, quality, capacity and performance remain pending. See
[validation scope](optimization-validation.md#private-aten-normalized-attention-owner).

An optional `aten_tiles.query_layout: fixed12-head-as-query-lse-v1` private trial
views each packed query's twelve heads as compute rows in that same ATen
operator. It retains required LSE, the shared visible-key mask, empty/nonfinite
publication and conservative resource credit. Other tile regimes keep native
GQA. It is a separate numerical layout selection; no new library or provider
is introduced. Its Source33 native component gate passed all 54 cases; actual
model/quality/P3 qualification remains pending.
Its maintained native controls now cover both layouts, shared QSA visibility,
LSE head order, streams/capture and decoded codec operands. These added controls
passed on GPU0 with the protected runtime. The ATen owner retains its Q8-only
admission contract; decoded codec operands do not qualify an Iso4 owner.

The explicit private `flash-v100-q8-normalized-lse-owner-v1` trial now has typed
preparation and sealed campaign staging. `flash_tiles` binds a panel size,
aggregate tensor credit and exact native manifest/SHA; the campaign stages its
closed artifact tree read-only at `/operator/flash-v100`. Each role owns one
fixed-size compacted primitive, with compute-only ghost tails and live State
rows. Cold library residency is included before State admission, and worker
handoff precedes serving. This retains the separate normalized-Half/F32-LSE
numerical profile and its mass-loss limitation. Frozen Source20 passed a bounded
eight-V100 TP8/ETP4 model run with panel16, all 24 full-context Q8 windows,
MTP4, paid graph replay and all 24 NUMA receipts. Six complete outputs match the
Source19 ProviderOne reference; broader numerical quality and matched P3 remain pending. See the
[Flash contract](optimization-validation.md#private-sealed-flash-attention-owner).

The private startup receipt now checks the retained Q8 preparation capability
against the actual RN, ATen or Flash decode owner and its prepared family.
The first Source19 Flash model attempt stopped at an RN-only receipt guard
after graph capture; that failure is retained. The correction changes only
cold qualification metadata validation. The subsequent Source20 run passed;
the failed Source19 record retains its original scope.

The private preparation flag `owned_q8_window_prepare: true` selects an
unqualified, uncaptured original-Q8 decode/MTP window candidate. It dispatches
the existing one-row kernel once per row and retains one compact-indexer
transaction per window. The binding now admits the actual MTP layer `-1`;
this requires a new owned native build. Defaults, prefill and the independent
Torch oracle remain unchanged. Native window parity, full-model quality and
matched performance remain pending. See the [window contract](optimization-validation.md#private-q8-window-preparation).

With that trial selected, `owned_q8_window_dispatch: grid-v1` requests a
separate one-launch window candidate. It shares the leaf arithmetic and adds
row addressing plus a guard against overlapping active physical rows. Omitting
the selector retains `leaf-loop-v1` and its existing identity. Both candidates
remain available; the grid requires its own native build, parity, model and
matched performance gates before selection.

The default-off [reference ATen arithmetic islands](trials/sc117-benchmark-trials.md#private-reference-aten-arithmetic-islands-source-component)
passed 330 pinned CPU checks and 35 SM70 GPU cases with no skips. These synthetic
component results do not qualify an application image, deployment memory budget,
full-model quality, performance gain or default release.

The separate [reference-query packing source candidate](trials/sc117-benchmark-trials.md#reference-query-packing-source-candidate)
passed 40 CPU and 15 strict SM70 GPU controls, with no skips. It has no new
application image, full-model result, performance gain or default promotion.

The [batched reference global normalization](v100-adaptive-validation.md#batched-reference-global-normalization-source-candidate) component
passed 169 pinned-runtime CPU checks; 15 SM70 GPU controls matched the unchanged
scalar oracle. Broader model-quality, performance and default-release gates remain open.

### GDN trials

An explicit [GDN chunk64 component trial](trials/gdn-chunk64-component.md) now
preserves the original FlashQLA SM70 TileLang generators behind an owned,
prefill-only API. It is a separate numerical candidate with no serving hook.
Protected-toolchain component compilation and finite native controls passed;
integrated model quality and performance qualification remain pending. It adds no default dependency
or runtime selection. Its fixed native trial includes 128-row and 129-row
continuations split after row65; both completed in the historical Source36
component run, without establishing an accepted error bound.

The private G3 component now has explicit, default-off owned Half frontend and
epilogue boundaries: unscaled Half q/k, direct FP32 raw gates, Half-rounded beta
and a separately funded raw output. The incumbent GDN path remains selected.
The explicit component also binds funded maximum-row spans and segmented State
cuts without a serving hook or request-time compilation. Source38 passed 42 native
Half-boundary diagnostics and 19 Value8 compatibility controls. Source39 passed
the seven bounded span/State cases and controlled host-failure probe. These
finite component results do not establish full-model quality, a general error
bound or performance selection; see the [integration contract](trials/gdn-chunk64-prefill-integration.md).

A separate default-off private `g3_prefill` preparation policy now connects the
candidate to explicit accepted target-prefill frames, using one funded slab and
one pass-boundary retirement across packed States/layers. It preserves the final
codec check, existing decode/MTP paths and retained cuts. This group integration
is unqualified; native group, full 24/full32 model/quality/resource and performance
gates remain pending. See the [integration contract](trials/gdn-chunk64-prefill-integration.md).

The maintained G3 trial also has an authored `spans-state` native diagnostic
phase for bounded cuts, real State banks and exact copy/retirement checks. Its
matching Source39 native run completed on image `59d619d0` (source `361cb6b1`)
with retained generated sources/cache, positive retirement and unchanged GPU
health. This does not qualify the new group integration, historical 18 numerical
cases or stream profiler in that phase, full-model quality, capacity or P3.

The GDN chunk64 compiler now requires an explicit immutable owned-TileLang
attestation, retained wheel and cold hashing credit. It verifies the installed
package members, protected FFI 0.1.16, compiler/header identity and a dedicated
cache namespace before TileLang import. The unpatched public 0.1.10/FFI0.1.16
tuple is refused after its observed import abort. The owned build and matching
derived application images have actual CPU identity/import admission evidence;
Source39 also completed the scoped native State controls above. Whole-model
quality/performance selection remains pending. See the [artifact contract](trials/gdn-chunk64-component.md#owned-artifact-admission).

The closed G3 attestation v2 additionally distinguishes native-build provenance
from the reviewed Python-only DictAttrs derivation. It verifies the retained
base/derived wheels, exact member delta, metadata/RECORD and embedded provenance
before import. V1 remains unchanged. A matching application image and explicit
actual artifact/native gates are required before this path can be used.

The private [Value8 registered-batch candidate](trials/value8-c32.md) now admits
up to 32 States and 160 verification rows in source. It reuses the existing paid
GDN Q workspace and retains the same per-State arithmetic. The candidate stays
default-off. Source41 passed 73 native component cases, including32-State frames
and captured accepted prefixes, with independent incumbent/kernel provenance
and clean retirement. Integrated model/quality and performance gates remain pending.

The maintained packed-group G3 native test now authors real Q8/ISO4 State,
actor-handoff, pending-codec, cut-copy and one-slab controls against the matching
Source41 GDN artifact. Its native suite passed 12 packed frames, 472 State/layer
measurements and 808 exact cut-layer copies, with loaded-binary provenance and
clean retirement. TP8 model adoption, quality and performance remain pending. The
[finite native contract](trials/gdn-chunk64-prefill-integration.md#packed-group-native-diagnostics)
preserves the separate standalone seven-case oracle.

The standalone GDN native trial has a maintained resource/cache envelope in
`tools/v100_gdn_native_envelope.py`. It preserves kernel failures through
resource, cache-retention and report-publication failures. Its native V100
execution remains a separate component gate.
Its initial-state preservation checks compare FP32 storage bits, including
signed zero, through the alias-refusal control.
The numerical helper defaults to `--phase full`; `--phase nondefault-stream`
isolates the same stream diagnostic and reports main numerical cases as unrun.
A stream-only result does not qualify the complete component.

The first matching Source35 GDN native trial stopped before GDN compilation:
the selected TileLang API requires structured target options. The caller now
uses an explicit CUDA/SM70 dictionary; actual CPU parser and 64 controls pass.
Native kernel, model-quality and performance qualification remain pending.
The rebuilt Source36 component completed all 18 main native cases with finite
outputs and preserved initial-state bits, including both split continuations.
The subsequent stream diagnostic stopped on duplicate declarations of the same
CUDA symbol. After its unique-name parser correction, a separate native stream
run passed the producer/core/consumer ordering controls with three G3 kernels
on one recorded nondefault stream. The original failed full CLI remains failed;
numerical/model/performance acceptance remains pending.

### Preparation, staging and router trials

An explicit private `preparation.coordinate_staging=owned-host-int64-coordinates-v1`
trial (`v100_onecat_campaign.py inputs --coordinate-staging owned-host-int64-coordinates-v1`)
retains paid pinned int64 text-coordinate staging per execution role and
copies into the existing final GPU coordinate owner. CPU rewriting waits for its
own H2D completion; mixed media and deferred MTP boundary coordinates keep their
issued-source contracts. The trial removes fresh text GPU int32 intermediates;
native/model, resource and matched performance gates remain pending. It requires
one Buffers owner per role; defaults retain ordinary issuance.

A prepared decode/MTP M32 trial can now compose with the existing named dense
vendor owner for **prefill only** (`cublas`, `cublaslt` or `cutlass`). Overlapping
decode roles and BitBLAS combinations remain refused. Both owners bind serially
before States with each opaque commitment counted once; actual distinct MTP
faces on prefill absorption keep their original provider. Complete aligned
prefill M32 inputs can borrow the existing sealed plan without a staging copy;
tails and unsupported alignments retain paid staging. This is an unqualified
numerical combination, including fused Concat faces, with no speed/bit-identity
claim. [Composition contract](trials/owned-prepared-m32.md#vendor-prefill-composition).

A separate default-off `preparation.prepared_linears=owned-prepared-m32-v1`
RN-owner trial extends existing prepared Dense/Concat M32 buffers to any
positive logical decode/MTP row count (120 at 24 lanes, 160 at 32 lanes with
MTP4), including an active C1 prefix on a full owner. Paid physical extents
round up to a multiple of 32, with bounded panel views and original full-N
per-part GEMMs. Generic and prefill providers stay selected outside those paid
views. Native GDN registration validates the exact padded projection owner and
its layer stride. This is an unqualified numerical candidate; native/model,
MTP/graph, capacity, quality and matched throughput gates remain pending.
[Contracts and forecast](trials/owned-prepared-m32.md).

A private, default-off `preparation.native_family=owned-native-family-v1` RN-owner
trial now binds the existing native HC, RMS, PLE, attention-output gate, MTP add,
MoE partial and short-window shift operations per Weights/Buffers. It preserves
the selected TP8/ETP4 expert, paged-attention and dense providers. Entry-point
warmup and physical residency accounting precede State admission; the manifest
records separate numerical identity. This changes the family arithmetic and
requires native operator, full-model quality, MTP/graph, capacity and matched
throughput qualification. It does not establish a speedup or enable the broader
optimized profile. [Trial contract and pending gates](trials/owned-native-family.md).

Token staging now retains NumPy views of its existing host ID buffers. Target
and MTP keep their original conversions, DMA fences and buffer payloads. Focused
CPU contracts and local host-fill comparisons pass; full-model performance
selection remains pending. Span-filling alternatives that regressed tested
CPU regions were rejected. See [validation scope](optimization-validation.md#token-staging-host-view-reuse).

The explicit private [descriptor upload ring trial](trials/descriptor-upload-ring.md)
adds a second cold, paid pinned host slot while retaining the same GPU descriptor
slab and attention math. It waits on a slot only when that host storage is reused.
The default remains one slot; native/model/NUMA, output quality and matched
performance qualification of the trial are pending.

An explicit private [gathered sampling readback trial](trials/gathered-readback.md)
retains paid pinned packet and int64 ID storage for target/MTP sampling. It
preserves blocking readback and the original sampling/fallback rules. The
candidate is default-off; native, model quality and matched performance gates
remain pending.

The opt-in gathered sampler readback now reserves controlled header/forecast
metadata, cold setup overlap and observation scratch alongside live packet/ID payloads. Payload-only
credit is insufficient. The chooser is unchanged; the new runtime image and
actual CUDA header-bound gate remain pending.

An explicit private [canonical row sampling scratch trial](trials/row-sampling-scratch.md)
reuses a cold aligned FP32 score row and writes standard Torch top-k/ID/LSE
outputs into the existing candidate packet. Default sampling and all codec
status/readback checks remain unchanged. The focused 193-control CPU gate and
13 Source28 SM70 packet/map/changed-input graph cases pass; actual eight-rank
collectives, model quality and matched performance qualification remain pending.

SM70 decode router logits use the native multi-row serial kernel by default for
1–256 rows (up to eight rows per CTA share one register copy of the FP32 router
tile; each row keeps the serial operation sequence, so logits are bitwise the
per-row FP32 GEMV reference at every row count, `tests/cuda/test_sm70_router_rows.py`
and `tests/cuda/test_sm70_router_logits.py`). Prefill keeps the batched reference
GEMM, and other devices, geometries and layouts keep the per-row reference. The
former private selectors for the same arithmetic, the
`PROVIDERONE_PRIVATE_SM70_ROUTER_LOGITS` environment variable and the
`prepared_router: owned-serial-router-v1` preparation field (with the campaign's
`--prepared-router`), are removed; manifests carrying the field are rejected as
unknown preparation. The private launcher records the selector as absent
(`legacy-inherited`) and rejects an explicit request. History:
[serial-router trial](v100-adaptive-validation.md#independent-serial-router-trial).

The private launcher can also [select Dense alone for a controlled trial](trials/sc117-benchmark-trials.md#prepare-once-load-once-run-the-complete-short-matrix),
with per-rank selection receipts; this does not promote a new runtime default.
The private M32 Dense candidate passed its GPU component checks; integrated
[performance and graph qualification remain separate](v100-adaptive-validation.md#private-dense-m32-component-checkpoint).

The default-off [empty-first-page shortcut](v100-adaptive-validation.md#private-shortcut-for-an-empty-first-page)
passed 368 integrated CPU checks and eight eight-rank GPU cases. Its image
packaging then passed 582 CPU checks; enabled-mode model and performance
qualification remain pending.

The [private qualification selector bridge](trials/sc117-benchmark-trials.md#private-qualification-selector-bridge)
separately passed 459 pinned source CPU checks with zero skips. The later
[installed combined and receipt checkpoint](trials/sc117-benchmark-trials.md#prepared-feature-retirement-receipts)
passed 690 CPU controls and 84 SM70 GPU cases, with zero skips.

The private launcher can also [prepare a larger MTP verification envelope](trials/sc117-benchmark-trials.md#private-verification-row-envelope-trials)
before loading; memory and throughput qualification remain required.

The newer qualification-only
mapped-ELF observer passed its installed CPU check and the eight-rank owner
cases with and without the extra head communicator. The funded fixture passed
all 36 cases and recorded all 16 required child origins. Its earlier 64 MiB
preparation refusal remains preserved; the positive fixture uses the existing
2 GiB caller workspace allowance and physical admission checks. Complete model,
physical resource and numerical gates remain separate. The current installed
Q03 prepared/graph run passed 53 of
57 cases with zero skips; four strict numerical failures remain open. The
callback/growth repairs passed, and distributed cases now reach their numerical
checks. Parent native-origin proof does not establish distributed-child origins.
The separate [NativeRN component trial](v100-adaptive-validation.md#nativern-current-source-component-qualification)
passed 52 SM70 operator cases with independent decoded-operator enclosures.
After a view-allocation cleanup, a fresh image passed 255 installed CPU cases
and 42 owner-fixture cases, including four eight-rank GPU cases and all 32
child origins, with zero skips. This bounded RN-H1/toy-Q8 graph evidence does
not establish full-model quality, full-window capacity or throughput. The trial remains unselected and existing defaults are unchanged;
the four Q03 numerical failures receive no waiver.
An isolated SM70 top-512 selector candidate adapts 1Cat's integer radix selection
to existing FP32 scores, retaining numeric tie order and ascending logical IDs.
Its 24 SM70 cases pass. It is not connected to serving dispatch; integrated
serving and performance qualification remain pending.
An owned SM70 HC writeback/PSS candidate combines that operation into one native
launch while preserving the generic route. Its CPU controls and 13 strict SM70
cases pass. A 52-input/four-step model replay matched all 993,280 FP32 logit
values bit-for-bit against the RN-H12 control; broader quality, performance
qualification and production adoption remain pending.
An unselected C1/R1 HC readout graph candidate captures the existing M32 readout
program at startup. It requires joint graph funding without reducing full-State
admission and honors `--no-graphs`. Its selected-target checks passed 546 CPU
tests and two SM70 graph tests; full-State serving resources, model and
performance qualification remain pending.

The isolated C06 preparation candidate passed 163 installed CPU and 50 SM70
cases against unchanged indexed references. It is not applied canonically;
full-method/context/resource, model-quality and performance gates remain open.

The separate default-off `native_hc_writeback_target_eager` preparation trial
extends the existing HC4/D2560/TP8 modes0/3 operator to target decode eager work,
including misses in a graph-enabled private profile. Captured execution keeps
its existing capture selector; MTP and prefill routes retain their previous
policies. The operator and workspace are unchanged. Model, numerical quality
and matched unprofiled performance qualification remain pending. See the
[target-eager HC contract](optimization-validation.md#private-target-eager-hc-writeback).

### Library candidates

The additional V100 candidate inventory covers 1Cat's TurboMind/LMDeploy,
CUTLASS, GGML, FlashAttention-V100 and FlashQLA mechanisms, plus separate
cuBLAS/cuBLASLt, BitBLAS and compatible ATen attention trials. The reference
TP8/ETP4 model has completed bounded eager and paid-catalog graph MTP4 smoke
runs. Matched throughput and held-out quality qualification remain open. The isolated Triton 3.2
profile uses explicit PTX 8.3 with the real CUDA 12.9 compiler. Its ordered FP32 kernel and changed-input
graph replay passed on V100, alongside a Volta MMA dot-product probe. The frozen
Source19 NUMA model also passed TP8/ETP4, 24 allocated full-context Q8
windows, MTP4 and paid graph replay; all six complete output-ID sequences match
the fresh reference. Broader workload coverage, quality and performance gates
remain open. The optional dense
owner's worker-start handoff has CPU lifecycle coverage; native/model selection
is still pending. A separate private paid-subset graph policy can declare
which exact keys to capture while retaining ordinary eager execution for other
shapes. Its model and performance qualification remains pending. An additional
private HC writeback capture trial reuses the existing native modes0/3 operator
only inside exact decode captures; its eager and prefill paths retain Torch.
Component capture controls pass; model and performance gates remain pending. The private
`bitblas-hc` dense selector now binds the sealed HC-only reference through the
same prepared-owner lifecycle, with a read-only ten-file operator bundle.
Its model and performance selection remains pending.
The maintained HC native gate now defines 15 cases through the real typed factory,
with target E120/P256 windows and explicit full-path VMA-backed FD checks for
all three HC libraries and protected cudart. The new native run remains pending;
component diagnostics are not full-model quality or performance acceptance.
See [candidate status](development-checkpoint.md#additional-v100-library-candidates).

### CUDA graph policies

The unique-history graph
candidate captures expert, linear and HC GPU pieces around live attention,
recurrent-state and PLE handoffs. The frozen source15 ProviderOne reference
passed bounded MTP4 serving with a paid graph catalog, all 24 full-context
windows admitted, and exact 64-token serial/MTP agreement. Full 1Cat model
quality and matched performance qualification remain pending. The frozen repaired image
passed 679 installed CPU tests plus 11 subtests and 163 actual V100 component tests,
including 37 raw-IQ2 and 12 Q8-slot cases. Later prefill-selection changes retain
their separate source and verification scope. These are private trials,
not selected serving defaults. See the [development checkpoint](development-checkpoint.md).

The private `observed-demand-v1` exact-graph policy can request bounded
ragged row totals and participant counts absent from the original 30-key
catalogue. Cold preparation seeds real compact State segments; runtime State
handoffs remain live. Default and `paid-subset-v1` catalogues are unchanged.
The Source30 loaded-model component gate passed both `(28,8)` layouts on all
eight GPUs, with 24 full-context allocations and all 32 requested keys fitting
the unchanged AUTO grant. Other shapes, full-history execution, conditional
quality and performance remain pending. See [demand capture](trials/observed-graph-demand.md).

A controlled [native ragged replay oracle](trials/observed-graph-demand.md)
now compares actual `ExactStateGraphs` target/MTP `(28,8)` replay against eager
execution on the same idle TP8 decoder using ordinary State reset/restaging and
bounded short-prefix CPU references. The Source30 all-eight-rank gate passed;
this adds no full-history, model-quality or performance qualification.

The private ragged component receipt now includes all eight ranks' bounded
capture/settlement and full-window accounting through the existing per-rank
oracle path, with separately timed quiescent CUDA samples. The actual Source30
gate retained all 32 keys within the original budget and passed its exact replay
checks; broader shape, quality and performance gates remain open.

The private [standalone ragged gate controller](../../tools/v100_ragged_replay_gate.py)
uses the existing owned-container, NUMA and readiness procedures without an
inference client, benchmark or observer mix. It requires a sealed operation,
separately bound current-boot Root GO and the exact installed source/image.
Host boundary checks remain distinct from the recorded Source30 all-eight native
component result. No inference client or throughput measurement ran in that gate.

The private [v2 ragged component gate](trials/observed-graph-demand.md#version2-hot-mtp-component-extension)
retains the qualified Source30 `(28,8)` cases and adds controlled MTP single-row
groups with 3, 5, 6 and 7 participants. Its closed catalogue requires all previous
32 keys plus those four. The Source32 all-eight-GPU component gate passed its
exact replay and fit checks; full-history behavior, conditional quality and
performance remain pending. Application/kernel bytes and ordinary service
defaults are unchanged.

### Qualification, teacher and quality tooling

The private V100 campaign input producer accepts complete preparation DATA via
`inputs --preparation PATH --preparation-sha256 SHA`. The installed runtime
validates and normalizes it before model hashing; it cannot be mixed with the
four existing preparation flags. This exposes existing opt-in candidate fields,
not quality/performance acceptance or G3 selection. See
[the producer contract](optimization-validation.md#campaign-preparation-data).

The [short V100 diagnostic lifecycle helper](../../tools/v100_short_container.py)
retains the owned container ID before logging and retires clients before
reporting failures. Its 11 CPU fault controls pass; this does not qualify model
quality or serving performance.

The maintained [installed-contract driver](../../deploy/v100/source-foundation.md#installed-contract-driver)
has 46 passing standard-library controls, including inert multiprocessing
imports and a CPU route that never queries CUDA. The paired controller has
47 passing CPU controls; its earlier version passed 32 controls on the real
V100 host. The pair ran the 16-case CUDA/host lifetime module successfully
and preserved real frontend failures and generation-bound cancellations.

The installed-component verifier reconciles pytest 9's JUnit totals with actual
typed subtest reports and separately checks the collected testcase count.
Subtest failures and skips remain qualification failures; an unexplained count
difference is rejected. This reporting support does not qualify model performance.

The private comparison controller accepts `model --smoke-before-matrix` to run
the existing finite serial/MTP checks and then the ordinary throughput matrix
in one resident model. Both clients retain separate logs and outcomes; use the
same preceding checks and warmup on both arms. This workflow adds no model
quality or performance qualification. It cannot precede a finite instrumented
window plan.

The private closed teacher tooling now describes all 21 expert combinations and
compares complete conditional score outputs through the guarded Host/driver
lifecycle. Its versioned NUMA/CAP40 bridge binds the sealed policy, all 24
placement receipts and the actual worker identities. CPU controls pass;
matching-image native execution and actual model quality runs remain pending.
It defines no accepted error tolerance or held-out accuracy
claim. Its [CPU verification procedure](optimization-validation.md#private-expert-teacher-cpu-checks)
keeps injected protocol fixtures separate from installed-runtime checks.

The private C8 teacher preflight requires the execution profile's complete target,
MTP and runtime frontend size/SHA inventory to match its held asset descriptors
before launch. Frontend preparation's `ready.json` is excluded from runtime metadata.

A separate closed C8 teacher contract, `source33-aten-q8-layouts-v1`, admits a
canonical RN12 reference and paid panel16 ATen default/native-GQA/head-row
profiles. It binds actual runtime numerical/retention identities and protected
Torch provider VMAs; it does not turn attention into a transport boolean.
Existing RN12 teacher versions remain strict. All-eight-rank ATen model/quality,
capacity and matched performance qualification remain pending.

The [private teacher diagnostic](trials/sc117-benchmark-trials.md#private-reference-first-teacher-diagnostics)
has 284 passing x86 CPU controls. Its first region supports NONE/greedy text
only, with MTP4 explicitly unsupported; actual capture evidence follows below.
The [closed teacher-model operation](../../deploy/v100/source-foundation.md#closed-owned-teacher-model-operation)
now has 358 x86 unit controls: 115 standalone synthetic protocol tests and 243
canonical runtime controls. Its first actual reference capture returned `372`, matching the frozen
arithmetic gold, and sealed four full-vocabulary FP32 frames with all eight
workers closed. All 24 logical 262,144-row windows were materialized; only one
short request ran. A matched four-step reference replay also passed the complete
operation and shutdown gates. Broader quality and performance remain unqualified.
The closed operation also implements matched reference replay with read-only
capture inputs and positive outer-controller completion evidence. The adapter
passed 125 x86 protocol checks.
The offline matched-control comparator reports full-logit bit differences, raw
token choices and diagnostic error metrics without inherited quality margins.
Its 132 x86 CPU controls passed. The actual paired control matched all 993,280
logits bit-for-bit across four steps, with identical original token selections.
This short reference check does not qualify broader quality or performance.
The private qualification client can admit longer socket intervals only when
its whole timeout plus an in-flight socket tail fit the actual remaining
outer work budget. Its 76 x86 driver controls pass. The first 65,472-input
reference capture timed out waiting for response headers after the declared
3,000-second socket interval, with no answer or logit frames. Long-input
quality and performance gates remain open.
The maintained `tools/v100_quality_data.py` producer can capture a distinct
current frontend identity and verifies all 27 preserved long-request token
counts and hashes before publication. Its 42 x86 CPU controls pass. Genuine
x86 capture/generation also passed without Torch: all 27 original long-prompt
token counts/hashes matched, and all 82 request/gold payloads reproduce the
historical bytes.
Historical DATA is preserved; model-quality qualification remains separate.

The private `tools/v100_numerical_teacher.py` v3 protocol adds explicit
`native_family`, `prepared_linears` and `owned_q8_window_prepare` trial axes to
the existing CAP40/NUMA full-vocabulary teacher, retaining the 21 expert
selectors. This intermediate protocol uses C1/NONE/P256/E24 with all 24 native
context windows allocated. It reports forced-prefix conditional KL/NLL/PPL;
it supplies no tolerance, model-accuracy acceptance or throughput claim.
The separate v4 `tools/v100_target_window_teacher.py` protocol adds explicit
C8/MTP4/P256/E120 forced target windows and proposal conditioning, using the
production decoder and graph owners. It streams complete target-vocabulary
rows and preserves original target/MTP samples separately from diagnostic gold
choices and keep paths. Native matching-image execution and model quality remain
unverified; configured depth is distinct from observed proposal/graph coverage.
Focused source CPU controls verify gold proposal continuation under deliberately
wrong low-confidence samples and actual eight-State MTP staging IDs/coordinates.
The first actual reference pilot stopped before POST at an exact stack-limit
guard; the verified CAP40 runtime uses8MiB soft/64MiB hard. The correction
accepts finite positive soft limits within the unchanged64MiB funded bound;
actual quality capture remains pending.
An explicit versioned RN12 preparation contract also describes the current
observed-demand catalogue, router/sampling/coordinate/descriptor transport and
Q8 grid/vendor numerical trials; source controls remain separate from native
and model quality qualification.
See [optimization validation](optimization-validation.md) for the controls,
resource bounds and evidence limits.

The maintained [one-loaded-session correctness client](../../deploy/v100/README.md#one-loaded-session-correctness)
can run seven bounded known-answer cases, cold serial/MTP token parity and SSE
checks against one existing service. It records its own tool/case identity
without rebuilding or reloading that runtime. Its canonical pilot completed all
15 exchanges with baseline-identical outputs/IDs, while preserving the two
known-answer failures (five of seven cases pass); independent same-GGUF CPU
llama references reproduce both wrong answers. This is not a quality pass.
`P1_PREFILL_ROWS=256` now exposes an opt-in measured development configuration;
unset/empty retains the backend plan. [Pilot observations](v100-adaptive-validation.md#prefill-row-development-pilot)
and the A-B-B-A control select 256 for the recorded eager development workflow,
with 73.785% less mean readiness time; no global default or long-prompt claim changes.

The explicit [supplied-long client scenario](../../deploy/v100/README.md#supplied-long-correctness)
adds independent request/oracle data, cold serial/MTP/SSE parity and reported
`N/R/L` prompt-floor observations. Runtime readings remain advisory: strict
simultaneous populated-C ownership is Unsupported, not a qualified capacity result.
A source-only private worker attestation and offline acceptor now provide a
separate path to coherent logical-owner evidence, bound to the actual client
service/run; they have not yet qualified an installed long-context run.
The C27/H28 attempt failed host admission before HTTP; see the
[recorded scope](v100-adaptive-validation.md#supplied-long-client-and-host-admission).

The [preserved-request repro diagnostic](trials/sc117-benchmark-trials.md#preserved-raw-completion-reproducibility-diagnostic)
checks baseline batch/serial repeatability without treating differences as
quality acceptance or performance measurements.
The unchanged baseline completed all 28 diagnostic exchanges and showed
context-dependent output variants; [the evidence and operator failure](v100-adaptive-validation.md#unchanged-baseline-reproducibility)
remain separate from candidate qualification.
The private [router-row capture](trials/sc117-benchmark-trials.md#private-router-row-capture)
records four actual prompt-tail inputs and logits for numerical diagnosis;
its blocking copies and file I/O are excluded from performance measurements.
The completed capture found identical sampled inputs but different router logits
between solo and concurrent runs; routing-weight and output attribution remain open.
GPU replays reproduced the sampled batch-context differences without changing
the derived expert choices or rounded routing weights.

Private C8 setup failures publish the bounded qualification journal before the
supervisor can retire the worker. Exact graph completeness compares unique
requested membership while retaining the real capture/accounting sequence.
The retired Source37 attempt completed C36 capture but produced no teacher rows;
its first setup exception was not retained, so no quality baseline is claimed.

Opt-in shared execution binding retains bounded immutable source/library content
metadata on each rank. Rank zero alone owns issued descriptor authority and
hashes bytes; followers validate the current shared projection and their opened
file identities. Projection retention and rebind overlap are paid before host
admission. CPU controls pass; a fresh application image and model gates remain
required before any new C8 reference claim.

The private shared-content reader requires plain integer pass, reuse, byte and
retention counters; JSON booleans cannot satisfy those fields. Its closed
registration includes the advertised content and selected capacity projections.

The private C8 HTTP reader distinguishes uncaptured OwnerPreparation bucket
graphs (`graph_rows=0`) from the decoder's separately proven E120/C36 step
graphs. Retained actual Source40 HTTP telemetry covers the full service and
fresh-registration reader contract; app telemetry and graph execution are unchanged.

The private C8 bounded file reader accepts the existing cooperative read control.
Ordered-admission failures are published to the owning supervisor before HTTP
cancellation and drain; accepted callbacks retain their owners until completion.
CPU lifecycle controls do not establish a model or quality result.

C8 admission receipts publish complete bounded JSON with an atomic exclusive
hard link. The client cannot observe an in-progress final receipt, and an
existing receipt is never replaced. Other teacher output writes are unchanged.

The private C8 teacher permits FIFO cold prefill only after all eight requests
are admitted. Joined decode waits for a separate complete forced-window boundary;
scheduler readiness can reach that boundary before the window is enabled.

The private C8 native-retirement observer binds the installed WindowTeacher.
Its exact planned case set, rounds, frame count and failure state decide capture
completion before post-close native/SDK observation; positive engine retirement
and graph coverage remain separate required checks. Legacy teacher behavior is unchanged.

### Diagnostics

The private campaign runner's
`--diagnostic-graph-pieces` records signed startup allocations at capture-piece
boundaries without synchronizing each piece. Those observations can include
asynchronous allocation effects and are excluded from performance qualification.

The private campaign also accepts `--scheduler-diagnostic-grants` for five
actual scheduler windows: one C1 prefill-containing round, two warmed C1 decode
rounds and two warmed C8 decode rounds. Explicit host, device-headroom, trace
disk, native-log and in-flight CUPTI grants are required. Trace exports are
bounded while streaming; incomplete native collection is rejected. These are
instrumented diagnostics, never throughput evidence. CPU controls pass; actual
GPU profiling remains pending. The first Source21 pilot produced CPU events
only: its CPU-only initialization selected Kineto's process-lifetime CPU mode.
The corrected setup initializes the configured CPU+CUDA backend and requires
actual native CUDA kernel/runtime activity in every window. Three fresh-process
V100 controls reproduced CPU-first failure and verified CUDA events with both
the corrected setup and the public CUDA control, with exact known-answer math.
A fresh model capture remains required. See the [diagnostic contract](optimization-validation.md#private-five-window-scheduler-diagnostic).

The existing private benchmark trace can now select a late C1 prefill cursor
and verify the actual prepared geometry. Its 275 x86 CPU controls pass; no
late profiler or model activation is qualified by those controls.
A closed benchmark-diagnostic path is implemented around the existing matrix
client, owned launcher and worker-origin observer. Its five integrated x86 CPU
suites passed 571 checks with zero skips and clean diagnostics. Model/profiler
execution, physical resource qualification and performance remain separate.

The existing finite commit diagnostic also supports an explicit
[graph-attempt histogram](trials/sc117-benchmark-trials.md#bounded-graph-attempt-histogram):
role, total rows, participants, hit/miss/error reason, and replay API call/return
counts. A versioned binding credit keeps host/SDK grants identical and rejects
underfunded runtime footprints before allocation. It binds only the selected
diagnostic instance, adds no CUDA/profiler operations, and leaves ordinary graph dispatch unchanged. Host counters do not
prove GPU completion; native diagnostic integration remains pending.
Private [scheduler diagnostics](trials/sc117-benchmark-trials.md#bounded-scheduler-diagnostics)
capture finite CPU/CUDA windows without Python stacks and report export sizes
separately from clean performance comparisons.
Active captures label reference-attention and HC dispatch work for attribution;
the updated hook passed 205 selected-x86 CPU checks. Diagnostic traces remain
separate from performance comparisons.

### V100 CPU and installed-software checkpoints

The published adaptive CPU checkpoint passed **5,582 installed checks and 144
subtests across 183 modules**, with nine documented optional/platform skips.
All 707 installed code files matched frozen source tree `ff188313`, without a
source overlay or input drift. The [checkpoint receipt](receipts/verification-v100-adaptive-cpu-20261026.json)
records the exact image, source, fixtures and evidence boundaries. This covers
FIFO, retained-state, standard API and conditional native/Python resource
composition; actual physical feasibility remains unqualified.
The corrected owned native SDK now selects Torch `04cf2557`, replacing that
checkpoint's defective `5ab14ac` socket formatter. Its immutable rebuild and
native CPU failure-path/ABI controls pass; the application now requires that
exact revision. A fresh run on the corrected source/media/client stack passed
**5,582 installed checks and 144 subtests across 183 modules**, with nine
documented skips and all 707 code files equal to frozen tree `21a12df3`.
The [corrected-stack receipt](receipts/verification-v100-sdk-rebind-cpu-20261026.json)
identifies image `e99c7284` and the complete input/audit evidence.
At that checkpoint, the V100 host source audit exposed runtime-dependent CPU
metadata; the separate audit-policy successor has its own evidence below. Actual
V100 execution, compiler disposition, model quality, capacity and performance
remain unqualified by these CPU checks.
The portable-policy application independently passed **5,707 installed checks
and 144 subtests across 187 modules**, with nine documented skips, on image
`f8f66a9d`. The later mapping-policy image `6daae245` reuses that exact application
wheel and passed 66 affected controls plus an actual shared-memory/software
authority check. The [policy receipt](receipts/verification-v100-portable-policy-cpu-20261027.json)
separates those scopes; it does not label the full 187-module run as a new-image
run. Actual successor target acceptance after GPU work remains pending.
A later source-only audit correction separately classifies validated temporary
POSIX semaphore mappings as mutable IPC data, retaining retired software and
executable guards and the maintained host-IPC profile. Its versioned observations
and explicit successor-image procedure are documented in the
[source audit policy](../../deploy/v100/source-foundation.md#portable-build-and-host-audit-policy).
This does not qualify a rebuilt image, identify the original scheduler mapping,
or establish new target/model results.
The later source-built attention metadata fix uses whole application wheel
`6fac3438` and image `96f69617`. Its [affected software receipt](receipts/verification-v100-attention-runtime-cpu-20261027.json)
records 116 runtime checks plus 24 subtests and 33 new-native-FD checks plus five
subtests. The private cu126 candidate stays ineligible. This is scoped new-image
verification; it does not transfer the full 187-module result or establish model
readiness.
The later logical-context fix keeps the admitted 262,144-row domain separate
from physical speculative guard storage. Image `a19233f2`, whole wheel
`b9839482`, passed three [affected CPU suites](receipts/verification-v100-logical-context-cpu-20261027.json)
of 158, 1,177 and 231 tests. The target passed the former State-domain refusal
point but later startup still failed before readiness and remains under
investigation; these software checks establish no model or performance result.
The subsequent startup-order fix publishes public Scheduler/FIFO admission
after synthetic warmup, retaining early TP ownership and real public validation.
Whole wheel `86a04dee`/image `30fda46a` has a [scoped CPU receipt](receipts/verification-v100-startup-order-cpu-20261027.json):
68 direct controls, a corrected lifetime leaf of 15 tests plus two subtests,
and 23 separately reused additional cases. A live target diagnostic passed the
former rank-0 failure boundary with all eight ranks; model loading/readiness and
complete-output acceptance remain separately owned and unqualified here.
The later FIFO shutdown fix lets an idle backend retire while the caller retains
its between-subrun input credit, and drains controls accepted before close. Its
48 installed CPU controls on source SDK image `30fda46a` cover that protocol;
they make no live-target shutdown, resource-admission or performance claim.
The earlier media/frontend/MTP checkpoint at `64b24dd5` passed 4,365 installed
checks and 124 subtests; tree `413e132b` passed 5,214 checks and 144 subtests.
Those historical results retain their original source and workload scope.
