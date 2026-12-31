# Optimization and release tests, October 2026 to December 2026

Tests of single optimizations, integrations and releases on GB10, RTX PRO 2000 and V100, one section for each. Each section names
its own outcome; many "private" V100 sections are candidates that were never selected. Verdicts in one line each: [before the 1214
checkpoint](../development/experiments-before-1214.md) and [since](../development/experiments.md). How to test today: [testing
methodology](../testing-methodology.md).

Each optimization has a declared workload, platform, precision and sampling
mode. A result applies to that region while its checkpoint, source, compiler,
runtime, configuration and relevant cache state match. Rebuild or revalidate
when those inputs change.

Keep the README's measured-results summary and this validation document current
in the same change whenever a retained optimization, configuration, supported
region, or qualification result changes. Identify the tested checkpoint,
hardware, runtime, workload and uncertainty alongside each result. Historical
generation evidence keeps its original build identity; it does not qualify a
later release automatically. Task artifacts referenced during development are
local evidence unless published with an accessible validation receipt.

Preserve functionality, authorization, data integrity, memory ownership and
the numerical contract before comparing speed. Quantization options have their
own explicit quality tradeoffs; changing an optimization must not silently
change the user's selected precision or sampling policy.

## DeepSeek V4.1 RotorQuant Q4 layout qualification plan

The single-host campaign covers layouts that can meet DeepSeek V4.1's
correctness and capacity requirements on eight 32 GiB V100s. Qualify and
optimize each feasible layout so users can choose for aggregate decode,
single-request latency, sustained prefill, or usable context capacity. Use
aggregate decode throughput as the highest-weighted metric for the production
default, subject to the quality and capacity requirements.

Resume the existing optimization work from its checkpoint, carrying forward
its pending checks and usable evidence. Expand into additional layouts as the
measurements, profiles, or capacity findings make each relevant. The full
matrix is a coverage plan for the campaign.

The starting matrix uses all eight GPUs and places each expert group within
one pipeline stage. ETP and EP are shown per stage. These are candidates for
qualification. See the [V100 serving recipe](../recipes/deepseek-v41-v100.md)
for current launch options.

| Target layout | Routed-expert layouts per stage |
| --- | --- |
| TP8 × PP1 | ETP1 × EP8, ETP2 × EP4, ETP4 × EP2, ETP8 × EP1 |
| TP4 × PP2 | ETP1 × EP4, ETP2 × EP2, ETP4 × EP1 |
| TP2 × PP4 | ETP1 × EP2, ETP2 × EP1 |
| TP1 × PP8 | ETP1 × EP1 |

Assess other feasible layouts, including mixed attention and expert groups and
independent DSpark and vision placement, against the same requirements. Exclude
layouts that require substantial duplication of weights in VRAM. Small
replicated tensors such as norms and routing metadata are acceptable. Check the
actual tensor placement and account for replicated weights in both total and
worst-rank non-KV VRAM, including any overlap during loading or execution.

For each feasible layout, verify native correctness and compare against a
production-equivalent reference with matched usable KV capacity. Use the
[DeepSeek production matrix](../benchmarking.md#deepseek-v41-production-matrix)
at C1, C2, C4, C8, C12, and C16 in greedy and sampled modes, with 8,192 rendered
prompt tokens and 512 generated tokens per request. C16 is the ceiling for
production throughput qualification. Apply the same workload across feasible
layouts and draft settings, including DSpark D0–D5 and FastRUA D0–D7. Record
unsupported or capacity-limited cells with their reasons. Report aggregate
decode, sustained prefill, paired teacher-forced perplexity, and peak non-KV
VRAM together. Measure maximum usable KV capacity separately and check
applicable context boundaries. Record the evidence for retaining or ruling
out each candidate, and reprofile and check interactions after meaningful
changes. Publish the measured tradeoffs for the layouts that pass qualification.

## DeepSeek V4.1 PP2 ETP2 shared expert banks

An experimental TP4/PP2 ETP2 D0 comparison on eight 32 GiB V100 SXM2 GPUs at
185 W each kept the DeepSeek V4.1 checkpoint, RotorQuant Q4 KV, and all
20,600 KV pages per rank fixed. The 32-slot fit funded one 1,048,576-token
window and 31 windows of 8,704 tokens. Both arms used runtime image
`67b43e682057` and driver 580.178.04. The four visits ran in
separate/shared/shared/separate order, with 86 timed requests and two warmups
per visit on the cold 8K/512 production matrix. [Tested source `03ace3a4`](https://github.com/kklouzal/ProviderOne/commit/03ace3a480bba768b3d50f89134853b118de1a55)

| Metric | Shared versus separate |
| --- | --- |
| Aggregate decode throughput | +0.02% (95% CI −1.25% to +1.31%) |
| Aggregate prefill throughput | −0.21% (95% CI −0.97% to +0.56%) |
| Peak sampled VRAM outside packed KV and window rings | 540 MiB lower on every GPU in both pairs |
| Ordinary teacher-forced perplexity | 3.23346 prefill and 2.23701 decode in both arms |

The separate greedy C1 quality comparison matched every scored value across
4,522 prefill and 2,645 decode positions in 16 documents. The timing intervals
leave the direction and magnitude of any throughput change uncertain. Loaded
quality, admission with additional KV pages, and serving qualification remain
open.

## DeepSeek V4.1 TP8 vision

The [DeepSeek V4.1 vision qualification](deepseek-v41-v100-diary.md#tp8-serving-qualification) records the
eight-V100 rank-0 versus TP8 comparison on image `67b43e682057`. Source `51acced7` passed the per-image accuracy,
text parity, cache, and extreme-orientation checks with `--vision --parallel 32 --context 65536`. Reversed
server sessions established the image TTFT gains and recorded uncertainty in the accompanying text matrix.
Those measurements precede the sequence-parallel routing repair. Corrected source `aef6e42a` passed the
vision coverage and the text serving matrix on the same eight-V100 profile. It retained 7,697,600 shared KV
tokens and the 235 MiB worst-rank tower warm-up transient.

The [paired v2 quality comparison](deepseek-v41-v100-diary.md#quality-checks-with-the-served-harness) of `aef6e42a` versus the historical
`fa3ca06e` build found a prefill NLL increase concentrated in longer prompts. Overall early-decode NLL met the
equivalence criterion. The corpus, continuation cap, row counts, and prompt-band intervals are there.

## Gemma 4 five-row SM70 decode

The [2026-11-15 Gemma checkpoint](gemma4-sm70-throughput-20261115.md#five-row-decode-follow-up)
records the selected five-row W4/BF16/INT8/router specializations against
`db80d763`. On eight V100-SXM2-32GB GPUs, TP8/ETP4, C1, 32K allocation and
five-row DFlash, the final matched INT8 pair measured 6.4–9.2% higher engine
decode throughput across five workloads; the BF16 pair measured 4.9–7.6%.
The note retains the earlier INT8 repeat, separate request/prefill metrics,
sample limits, source digest and pinned runtime. Both formats matched reference
quality scores and replies; 94 native cases passed. This is source-mounted
qualification with the recorded pre-existing communication changes, not a clean
installed-image, full-262K, concurrency or SC117 capacity qualification.

## Current HC typed-factory native gate

`tests/cuda/test_sm70_bitblas_hc.py` defines 15 component cases. The original
physical-M32 dyadic/row-law, independent Torch reference and random/actual-GGUF
controls remain. Target decode now includes rows1/5/32/40/120 and prefill
rows1/5/32/40/256; the two random/GGUF cases use the full E120/P256 capacities.
Three additional cases select decode, prefill or both through the real
`owner_preparation._dense_backend` and current HC `Owner.prepare`, bind and
adopt lifecycle, including mixer-down320 and layer-down324/up faces. No
runtime, vendor export or observer implementation changes accompany this gate.
The 97 HC inventory still repeats dyadic/random or actual block0 HC3 weights;
it is not evidence for 97 distinct real model matrices.

The both-role factory case uses the existing `v100_native_contract_driver`
observer with three exact HC ELF paths and the protected cudart path. Full
path/byte/SHA and kernel VMA-backed FD identity are required; the three files
named `library.so` remain distinct. The frozen observer source must be declared
in the native DATA. A qualified UID/GID1000 CAP40-only purpose is required for
this provider proof. The bundle stays a dedicated read-only10-file mount;
no BitBLAS wheel install, filename-prefix allowance or loader fallback is used.
Manifest/SHA and actual-GGUF environment selections must be supplied explicitly;
qualification requires all 15 cases with zero skips.

Graph consumers are fenced and retired before buffers or owners close. Failed
fence/reset borrows remain retained and poisoned; primary and cleanup failures
are transported by the existing cleanup helper. Runtime source, original
matrix/row oracle, Half publication and per-owner funding remain unchanged.
CPU controls and native collection are separate from actual device execution.
The new native run, genuine current factory/model admission, closed-C8 HC
63-row comparison authority, all-rank model quality and matched performance
remain separate gates. No numerical tolerance or performance gain is claimed.

## Private expert teacher CPU checks

The Host/tool and installed-application cleanup transports accept nullable
prepaid status slots. They select the first actual failure when no primary
exists, preserve an existing primary and its native roots, and exclude only
`None` from diagnostics/groups. Real failures remain observable after child
retirement, cancellation and signal-handler restoration. The original C8 pilot's
stack-policy admission failure remains a separate required fix; correcting
cleanup transport does not authorize a model retry or relax that guard.

The closed prepared-teacher component covers the incumbent plus 20 expert
selectors in its P256/NONE region (decoder E24, expert preparation R32). CPU
coverage validates the control protocol and complete conditional score reader;
it does not qualify model accuracy, NUMA/CAP40 execution or throughput.

Run these two groups in separate fresh Python processes inside the matching
application image, after its installed-wheel and SDK audits. Mount the frozen
source read-only at `/source` and use `/source` as the working directory. The
protocol group injects temporary application/runtime namespaces. Disable the
unrelated Metal conftest for that group: preloaded real ProviderOne modules would
correctly fail the injected application's origin checks. Keep those guards and
all assertions enabled.

```bash
/opt/venv/bin/python -B -m pytest --noconftest -c /dev/null \
  --rootdir=/source -o pythonpath=/source -p no:cacheprovider -q \
  /source/tests/test_v100_native_contract_driver.py \
  /source/tests/test_v100_native_contract_host.py \
  /source/tests/test_v100_prepared_teacher_contract.py

/opt/venv/bin/python -B -m pytest -c /verification/pytest.ini \
  -o 'pythonpath=/source/tests /source' -p no:cacheprovider -q \
  /source/tests/test_v100_owned_qualification.py \
  /source/tests/test_v100_owned_teacher_comparison.py \
  /source/tests/test_v100_rotorquant_quality.py \
  /source/tests/test_v100_prepared_teacher_comparison.py \
  /source/tests/test_v100_numa_qualifier_forwarding.py
```

The second group imports the installed application and genuine native FD
extension. `/source` supplies tools and test fixtures; do not add `/source/src`
to its import path. Permission-sensitive native NUMA tests additionally need
the derived policy and writable cache described by the V100 deployment recipe.

## Private bounded graph-attempt diagnostic

A tools-only mode of the existing finite commit observer records exact graph
attempt shapes/outcomes and replay API calls/returns under explicit event and
host storage credit. It preserves production graph source and default dispatch.
Focused CPU controls exercise the actual graph forward method with replay
doubles, bounded exhaustion, original failure propagation, retirement/binding
restoration and source-bound closed-rank histogram collection. These do not
qualify real CUDA graph-object interception or native model execution. Actual
supervised all-rank diagnostic integration remains pending; no GPU activity,
accuracy cause, performance gain or new capture selection is established.
[Procedure and interpretation](trials/sc117-benchmark-trials.md#bounded-graph-attempt-histogram).

## Private five-window scheduler diagnostic

The campaign's optional `model --scheduler-diagnostic-grants PATH` selects a
separate, instrumented C1/C8 diagnostic. It derives one canonical C1 warmup
(1024 input/16 output), then C1 and C8 cohorts (1024 input/128 output). The
rank-zero scheduler profiles at most one actual C1 prefill-containing callback,
two warmed C1 decode callbacks and two warmed C8 decode callbacks. The original
callback executes once; other calls and rank processes continue their existing
execution. The historical closed prefill-only trace contract stays separate.

The JSON DATA has exactly `schema: providerone.scheduler-five-window-diagnostic-v1`,
`scope: c1-prefill-c1decode2-c8decode2-v1` and five positive integer byte grants:
`host_obligation_bytes`, `device_headroom_bytes`, `disk_bytes`,
`cupti_inflight_buffer_bytes` and `native_log_bytes`. Administrators provide
these allowances; the procedure supplies no guessed default. CUPTI credit must
be an integral 4 MiB, and host credit must include it plus the two fixed IO
buffers. Host credit is charged before States. Entry checks use actual free
device memory and the existing graph service-spare reader after the unchanged
floor, full-window and workspace commitments. It is minimum-free headroom,
not a reservation or proof of peak native usage.

This boundary is pinned to owned Torch source `05adb434bd30d298eb408a72420b0496ee05f8e3`
and CUDA 12.9. Its supported Python Chrome exporter streams to an owned pipe;
a drained fixed-buffer task refuses excess trace bytes before they reach the
file. Five traces and their metadata share the cumulative `disk_bytes` quota.
Producer, sink and cleanup errors remain failures, with no retry after uncertain
retirement. The pinned Kineto configuration limits **in-flight** CUPTI host
buffer blocks. Completed buffers and CPU event records are library-managed;
this is not a total profiler RSS or GPU-byte ceiling. The explicit whole-container
cgroup limit supplies hard process-memory containment; cgroup current/peak/OOM
events and process usage are recorded, and memory exhaustion invalidates the
diagnostic. No device floor or service workspace is borrowed to fund profiling.

Native logging uses only this container's
[Docker local-driver rotation settings](https://docs.docker.com/engine/logging/drivers/local/):
one file, compression off and `max-size` set from `native_log_bytes`. This is a
rotation target with driver framing/final-record overhead, not an exact daemon
file-byte ceiling. The retired `docker logs` export has a separate hard
`native_log_bytes` payload quota and bounded client retirement. Missing initial
Kineto configuration evidence, reordered/missing capture markers, native
activity loss or early stop makes the traces incomplete; retained rotated logs
cannot establish complete window evidence without all required markers.

After clean model retirement, the collector requires exactly the five trace
and receipt pairs plus inventory and prefill selection. It binds every capture
to the validated NUMA rank-zero worker PID, checks entry/exit resource evidence
and immutable locality, and rejects partial exports. Each stopped window also
records the pinned SDK's actual native trace-activity categories, using the same
retained `ProfilerResult.trace_activities()` source as its Python exporter.
Positive kernel and CUDA runtime/driver events are mandatory. CPU events,
device-properties headers and CUDA version metadata do not satisfy this gate.
Actual exported coverage, correlations and critical-path attribution still need
post-run analysis. Inputs and results bind
the diagnostic helper to the frozen worker source inventory;
a separately updated host controller may run only with the exact helper bytes.
Host-helper mismatch fails before any Docker inspection or output creation.
Inputs, results and
receipts carry `P3_valid: false`; measured instrumented durations are not speed
or winner evidence. CPU controls include the actual pinned SDK's CPU exporter,
quota exhaustion, reader drain, primary-error retention, origin/PID boundaries
and existing scheduler semantics. Actual V100 profiling, loss/overhead and
integrated resource qualification remain pending.

The first Source21 model pilot completed its work and bounded exports but all
five traces contained CPU events only. Its initial empty CPU-only setup caused
the pinned Kineto singleton to retain `cpuOnly=true` for the process lifetime;
later CPU+CUDA requests could not enable GPU collection. The project setup now
uses the same explicitly configured CPU+CUDA profiler for that first session,
with no model call, and verifies headroom and memory events before and after
the cold backend preparation. The original CPU-only traces remain failure
evidence for GPU coverage. No vendor patch, SDK rebuild or inference change is
part of this correction. Three fresh-process GPU0 controls on the genuine
Source21 SDK confirmed the boundary: the original CPU-first setup produced zero
native/exported CUDA events; the corrected configured setup and a bare public
CPU+CUDA control each recorded one kernel, eight runtime events and two memory
copies. Native categories matched the actual exported JSON. All three completed
the exact 512x512 FP32 known answer (ones times twos equals 1024), UUID and
component NUMA checks. Containers retired cleanly; GPU health and all 48 links
were unchanged, with no new Xids. The component uses node0 CPU/memory placement
without claiming a one-rank model plan or full State admission. The corrected
tools have not yet passed a newly installed image and model-level five-window
GPU capture; those remain separate gates.

## Gathered readback host metadata

The readback packet and int64 ID payload forecast remains unchanged. For the
C8 role envelope 120 decode plus 120 MTP rows it is 990,720 bytes per rank; that
number excludes metadata. The owner now derives a controlled-header bound from
the pinned runtime's actual Python/Torch/NumPy types using zero-logical-payload
CPU prototypes and the same complete cold initializer as real owners. It
includes the distinct NumPy `words.base` Tensor header, actor/dictionary/lock,
cost and signature objects, weakref and device headers. Identity/pointer
integers use native pointer width, packet-storage extent uses `size_t`, and
packet shape is explicitly one-dimensional. Borrowed weights, communicator
and device packet are excluded; shared aliases are counted once. No CUDA
context or packet payload is constructed by the forecast.

The retained forecast and runtime owner-map headers are separately counted;
actual owner-map shape/capacity is checked after allocation. Admission covers the maximum
of sequential constructor/prototype overlap while prior roles remain live and
all persistent payload/headers plus the largest header/forecast traversal
scratch. Post-materialization checks, bind and record observation therefore do
not replace live payload with their temporary bookkeeping. The engine charges eight times that
one-rank allowance exactly once before materialization; the explicit
`host_budget_bytes` must cover it. Actual post-materialization and post-bind
headers must fit the admitted bound or startup fails and the owner is poisoned.
Different observed per-rank header sizes may share one verified bound; their
raw observations remain retained. This adds no metadata traversal to borrowing
or sampling. Existing copy, domain, tie, fallback and lifetime rules remain.

These are controlled Python/NumPy/Tensor headers, not a bound on native
allocator/interpreter/copy internals or the original chooser's per-row
temporaries. A new runtime image, actual CUDA header checks and whole-model
resource/quality gates remain required before adoption. The fixed default
without readback is unchanged. Source-component CPU checks over the genuine
Source40 SDK pass133 controls through affected reruns, including real CPU owners and maximum native
pointer/storage-size metadata domains. Only three owned runtime modules are
source-mounted; the installed FD owner is loaded first and source-matched.
The initial 121-test pass was followed by a pre-existing Ruff F821 on a valid
synchronous exception callback; explicit default capture clarifies that
lifetime, with the seven existing startup-failure controls and one new malformed
peer control passing. Scoped Ruff is clear. Neither these checks nor the
zero-payload prototypes qualify actual CUDA headers or an installed new app.
The first accounting checkpoint omitted traversal scratch concurrent with all
materialized roles. D13 found that peak; it is corrected and retained as a
historical defect. The 45-control readback batch includes all-live role and
forecast walks plus scratch exhaustion; unrelated passed controls are reused.
An isolated cold-first test then exposed setup estimates depending on prior
same-class split-dictionary history. The prototype now uses an unshared complete
field dictionary and a representation-capacity check/copy-overlap bound; the
failure and cold-to-warm stability controls are retained.

## Campaign preparation DATA

`v100_onecat_campaign.py inputs --preparation PATH --preparation-sha256 SHA`
accepts one complete preparation object from the existing execution-manifest
schema. Both arguments are required together and exclude `--native-family`,
`--prepared-linears` and `--coordinate-staging`; omitting
them retains the existing default and three independent flag paths (a fourth,
`--prepared-router`, has since been removed). The request
uses the existing16-MiB execution-manifest bound, a regular non-symlink file and
an external lowercase SHA256. The CPU input container receives a read-only
mount and authenticates the exact bytes before model discovery/hashing. The
installed strict JSON reader rejects duplicate/nonfinite/malformed DATA, then
`owner_preparation.parse_preparation` owns selection and normalization. There is
no alternate runtime parser or profile implementation.

The producer writes the normalized preparation into its generated profile and
retains the request bytes/hash and normalized selection in input evidence. It
rechecks the original request and retained copy after production. Complete
objects can describe existing dense, attention, capture and paid transport
trials while preserving the runtime's overlap/family/role refusals. Explicit
tensor/host credits remain caller authority; successful input generation does
not establish actual residency, capacity, capture support, quality or P3.
BitBLAS/Flash exports still require the existing model-stage sealed bundles
and fixed `/operator/...` paths. G3 DATA remains explicitly refused until its
separate integration and quality authority is admitted.

This path leaves the expert 21 selector set, teacher schemas and numerical
acceptance gates unchanged. Q8 retains its 24 full windows and required
C1/2/4/8/16/24 regions; Q4/ISO4 retains its separate 32-window/C32 region. Matrix,
profile, provider and workload identities remain distinct and must match in
later comparisons. Generate model metadata using the same model namespace that
the campaign will serve; another route's `config.json` hash is not reusable.
The source-mounted producer contracts pass64 CPU controls and 38 subtests using
the genuine Source40 installed parser/strict JSON reader. Artifact/matrix
inputs in these checks are explicitly bounded metadata fixtures, not model or
SDK qualification. The first AST publication-boundary fixture failure remains
recorded; only its 11 affected controls were rerun after correction. New
native/quality/performance combinations remain pending.

## Full32 ISO4 capacity gate

`tools/v100_full32_q4_gate.py` is a separate versioned ordinary-API capacity
operation. Its fixed region is SC117 TP8/ETP4, ISO4
`rotorquant-iso4-sm70-v1`,32 resident 262,144-token logical windows with the
actual MTP4 physical tail, P256 and E160. The C40 catalogue contains every C36
key plus verify/MTP32-row32-participant and 160-row32-participant keys. No key,
context, resident slot or required workspace is silently removed to fit.
The independent original numerical provider profile and explicit grouped 4
expert path are retained. This is not a numerical-equivalence or Q4 quality
certificate, and the existing C8 teacher remains24-Q8.

The closed operation pins the application image/source/installed-check/wheel,
the separate current read-only tools source, exact profile/model paths, ordinary
NUMA authority, resources, health baseline and output. The shared capacity
producer/consumer comes from the newly bound tools snapshot; the literal
Source37 application image can remain unchanged. `--validate` checks DATA only.
`--run` additionally requires a separately sealed Root GO for the exact
operation SHA, image, both source identities and current boot. Internal worker
and supervisor modes are fixed launcher boundaries, not alternate execution
plans or arbitrary Python entrypoints.
The declared `models_root` is mounted read-only at that same absolute container
path, and both target and MTP arguments retain it. Shortening `/models/hf/hub`
to `/models` changes generated GGUF `config.json` path content and cannot reuse
the original profile hash. Model roots cannot shadow runtime mounts or protected
application paths. The original mismatched DATA packet remains blocked.
Tool-origin checks retain every observed helper and alias. A colliding
`providerone.*` module must match its logical path under the selected installed
wheel root and that wheel's exact member content; host validation separately
uses authenticated frozen application sources. A shared basename alone never
grants tool or application authority. Whole-wheel/FD/SDK checks remain required.

Each worker enters the installed CLI's existing typed qualification hook with
E160. Before the ordinary listener, it records the actual 32 distinct State
owners and full materialization, all-rank allocation baselines and future
service promises, C40 captures/settlement/private storage/current usable memory,
exact KV codec, retention, real startup provider binding, process PID/UID/GID
and source origins. Whole installed application/wheel, FD and protected SDK
checks precede the ordinary constructor; application identity is rechecked
after its positive close. The real shared32-Q4 validator consumes this proof.
No header or eight-active snapshot substitutes for 32 actual owners.

The callback then returns normally: followers enter their ordinary follow
loop and rank0 reaches ordinary HTTP READY with zero inference requests. The
Host consumes all eight proofs, binds all 24 bootstrap/post-CUDA/ready NUMA
receipts to their actual worker PIDs, verifies capability-zero process facts,
then uses the existing owned supervisor/child graceful retirement. Nonzero
close, timeout, cleanup, changed evidence/source or result publication failures
cannot become a pass. All model resources must retire before owned removal.
Setup failure is durably journaled with the existing bounded qualification
failure publisher before fatal notification; journal and notification errors
remain attached to the original failure. Requested and captured key sets must
be identical, while per-key accounting retains actual capture order. The final
tool snapshot must include that corrected shared consumer; an old CPU fixture
with both lists sorted cannot authorize native DATA.

Full 32 retirement includes the mandatory whole-application/FD/protected-SDK
postcheck after ordinary resource close. The fixed supervisor receives the
host-established operation deadline and verifies that both processes share
the same Linux boot and kernel monotonic offset before sharing that clock. Its private
grace is the remaining operation allowance at entry, with an absolute deadline
failure probe; the Host's final wait uses the actual remaining allowance at
retirement. No new full timeout is granted after expiry. Timeout preserves a
failure and uses the existing exact-CID containment path.
An expired operation is refused before entering the launcher; the existing
acquisition stop probe also prevents further rank acquisition if it expires
during startup. Acquired ranks still retire through the original supervisor.
Other launcher and
short-container callers retain their 30/90-second defaults. A full 32 run that
reached capacity/C40 and READY but was interrupted during its postcheck remains
an overall failure; successful allocation is only a separately named subclaim.

The earlier assessment's independent kernel `map_files` origin requirement
belongs to later CAP40 teacher acceptance. This allocation/graph-fit gate uses
ordinary capability-zero source-bound origins, as the existing ragged transport
does; it never relabels those as CAP40/VMA proof. Native full 32/C40 fit, actual
history contents, model/codec quality, teacher acceptance and matched P3 retain
their distinct gates. CPU DTO/fault tests do not qualify hardware capacity.

The actual 2026-11-13 v4 operation
`88d142f541c3b7905873796d3141a89ea769d25641af7c55fec9f4dd97d254e0`
completed on the installed Source37 image `119b8595...` with separately sealed
tools source `6429243b` and UID `7a2f9450...`. All eight ranks supplied validated
32-State receipts: logical context 262,144, physical capacity 262,149, ISO4
key/value identity, all 40 keys/314 pieces, and ordinary READY with zero inference
requests. Each rank charged 3,128,950,784 graph bytes within 8,327,872,512 bytes.
The retained plan preserved 2,147,483,648 workspace bytes and 4,138,123,264 total
future-service bytes; rank0's sampled physical free memory was 9,318,170,624 bytes.
All 24 NUMA stage receipts matched actual worker PIDs and ordinary Cap0 facts.

The full worker SDK postchecks and graceful close completed. The owning CLI
and container exited 0 after 601.76 seconds, with no OOM, primary or cleanup
errors. The exact container was removed, frozen evidence remained held, and
all eight GPUs' health and empty-context checks matched the pre-run baseline.
The owning receipt is `Root-actual-complete-milestone-v1.json` in build-cache
packet `full32-q4-native-DATA-20261113-v4`. Prior v3 remains failed. This closes
the declared allocation/graph-fit/ordinary-lifecycle gate; it does not certify
populated maximum-length histories, model/codec quality, teacher acceptance,
prefill/decode token/s or a selected implementation winner.

## Full-window graph headroom

The 2026-11-13 user authority permits otherwise unused memory to fund graphs
after the required 24 Q8 or 32 Q4 sessions retain the model-advertised262,144-token
logical context and actual MTP physical tail. In that scoped automatic,
resident SM70 unique-GPU-history NONE/MTP region, post-materialization admission
uses current physical free memory and the remaining absolute project grant,
with complete service promises charged once. It retains at least 2 GiB of
execution workspace, actual snapshot retention and replacement/copy overlap;
fully materialized windows have zero remaining growth. Every rank validates
its materialization and reports its allowance; the minimum governs capture.
The personal profiles bind explicit ceilings of 24 Q8 or 32 Q4. With no session
ceiling, automatic capacity retains its existing maximum-capacity semantics;
extra resident sessions can consume headroom, so graph fit remains conditional
on the resulting physical proof. This policy does not silently cap that API.

The scoped cold capacity calculation also omits the unused floor, so it cannot
reject the required feasible capacity before materialization. It still applies
the complete geometry, loading overlap and absolute grant; fewer than the
required 24/32 full-context slots is an explicit failure. Other cold routes keep
their previous floor. Historical floor-based receipts remain historical.
The actual initial allocation baseline and header estimates remain in the
receipt. The enclosing project ceiling derives from each baseline's actual
pre-target physical free and remaining absolute grant, never by adding already
materialized owners. After capture, private allocator spare remains unavailable
to ordinary service, and graph residency outside the allocator is charged in
the absolute-cap domain without charging reserved allocator bytes twice.
Unknown ownership cannot grant absolute-cap credit. Explicit graph ceilings,
partial/nonfull-window profiles, other hardware and existing RAM policies keep
their previous contracts. Source accounting is not evidence that physical Q4
capacity and all required graph keys have passed native qualification.

This change does not alter numerical providers, graph keys or replay order.
The S32 C36 functional proof selected owned native family/prepared M32, whereas
the failed S34 teacher selected the independent Torch reference. Their different
graph residency is not allocator-variance evidence. One graph pool was already
shared. The pinned Torch contract permits pool sharing under nonconcurrent,
capture-order replay; arbitrary new sharing requires its own live-allocation
proof and is not introduced here. Native all-rank capacity, full C36 graph fit,
serial/MTP outputs and matched performance remain required gates.

## Token staging host view reuse

The target and MTP stages cache full NumPy borrowers of the existing
`Buffers.ids_host` and `last_host` tensors. These host tensors and their storage
must retain their original identity and extent for the Buffers lifetime; the
owning source creates them once and does not resize or rebind them. The previous
`staged` event still retires DMA before host writes, and the next record remains
after the same transfers. MTP overlap snapshots and rollback ordering are
unchanged. Flat token lists and original NumPy/int coercion remain: tested
per-segment and all-scalar alternatives regressed required CPU shapes.

On the historical owned CUDA 12.9 SDK, Python 3.12.3, Torch 2.16 git 05adb and
NumPy 2.5.4, 75 focused CPU checks pass. Fifteen randomized paired host-fill
blocks cover C1, C8, P256,120 rows/24 segments, 256 singleton segments and 4096
rows/16 segments. Cached-view median costs are below the reference in each
tested region; this is local CPU evidence, not tokens/s or a full-model P3
result. The containers used UID1000, two CPU credits on CPUs20–21/52–53 with
memory-node1,4GiB, offline and GPUs hidden. This does not qualify later installed
model images or asynchronous CUDA transfers.

Each Buffers retains 368 bytes of measured object-header payload:224 bytes for
two NumPy headers and 144 bytes for their two Tensor base wrappers, independent
of the tested row count. The existing host/pinned/device backing payload is
shared unchanged. Three roles retain 1104 header bytes; Python attribute/dict
and allocator/RSS effects remain separate fixed engine obligations, not new
per-session history. The broader S26 factory counts are not driver allocation
counts; its warmed trace's absence of named cudaMalloc/free events does not
make the remaining factory/copy operations free.

## Private ATen normalized attention owner

The explicit trial family `aten-cutlass-q8-normalized-lse-owner-v1` uses the
owned Torch 2.16 CUDA 12.9 `_efficient_attention_forward` operator with its
xFormers0.0.30-compatible schema. This is source/operator reuse, not an
installation of the Torch 2.7 xFormers wheel. The default remains unchanged.

Its preparation requires `trial: true`, owner `graph_family: uncaptured`, zero
owner graph allowance and `aten_tiles` containing an explicit `panel_rows` and
`tensor_budget_bytes`. The credit must cover the sum of retained packing across
all actual decode/MTP/prefill roles plus the largest serially used operator
temporary. Runtime allocator, driver and outer graph costs remain separate.
The preparation contract, source/native origins and numerical selection bind
the existing coordinate/State/prefix identity and all-rank agreement.

Queries use the original four-rank head group. A native producer gathers only
authoritative selected, visible, locally owned Q8 keys/values in original order
into contiguous Half panels and reports validity independently. Every panel
uses the same 2051-key mask envelope; empty/unowned slots contribute zero mass.
Nonfinite valid producer data latches the existing State status. Local results
are normalized Half output plus Float32 natural-log LSE. The statistics gather
combines LSE with independent nonempty flags, then weights local outputs in
Float32 before the original ordered value gather, inverse Q8 basis and Half
publication. This is a different numerical family from global normalization
followed by Half probability rounding; no equivalence or accepted PPL margin is
claimed. In particular, Float32 LSE can lose relative shard mass at large common
scores. The retained adversarial counterexample is not waived by source-derived
normalized-domain bounds.

The genuine owned Torch 2.16/CUDA12.9 SDK passes45 focused CPU controls and
CPU-only native compile/import with explicit SM70. The new native component
passes13 cases on V100: four logical shards materialized by copies, both head
groups, empty owners, stale generations, nonfinite status, changed Q8 bytes and
selected masks under capture, and exact output/LSE bits for the tested live-row
embedding/reordering fixture. An unequal-mass fixture records maximum absolute
error 0.0037984178511116795 against its mathematical output; this is diagnostic
data without an accepted tolerance. The packet is
`build-cache/aten-owner-native-20261112-v1`; actual TP8 collectives, owner State
admission, whole-model MTP4 outputs/quality, complete capacity accounting and
matched serving P3 remain unrun. Neither these controls nor the five earlier
decoded-tile CUDA passes qualify those integration gates.
Outer exact graph pieces still keep owner attention as a live handoff; this
family adds no padded State envelope or admission reduction.

The optional private ATen tile selector
`aten_tiles.query_layout: fixed12-head-as-query-lse-v1` keeps the same protected
operator and numerical family. The default omits this field and retains native
GQA. For checked Half `[B,1,12,256]` queries, one KV head and an explicit shared
`[B,1,S]` selected-visible-key mask, the candidate views queries as
`[B,12,1,256]` and the same aligned mask backing as `[B,1,12,S]` with zero row
stride. K/V and logical batch/State/position ownership do not change. Other
query/head/mask regimes retain the existing request; dropout remains zero,
window/implicit causal masking remain absent, and the selected QSA mask still
supplies actual visibility.

The operator still computes LSE. Its `[B,1,32]` LSE allocation contributes only
its first twelve query rows, remapped to `[B,12,1]`; padded entries never enter
rank normalization. Half output views back to `[B,1,12,256]`, then the existing
empty/nonfinite publication and ordered owner merge run unchanged. All retained
arenas and original conservative temporary credit remain paid; no capacity or
allocation-free claim is made. The layout binds the existing preparation and
State numerical identity. This source candidate is not a transport toggle or
an installation of the xFormers wheel. The Source33 native component result
below covers the selected numerical/stream/capture controls. Whole-model/MTP/
quality, actual all-rank residency and matched P3 gates remain pending. The
existing raw LSE mass-loss counterexample remains required.

The maintained native gates in `tests/cuda/test_sm70_attention_backends.py` and
`tests/cuda/test_sm70_aten_owner_attention.py` now include the original and
fixed 12 layouts. They retain the existing exact integer/uniform-value oracle
and within-layout live-row bit contract, add singleton LSE head-order and
future-poison QSA visibility checks, and record cross-layout random differences
without a fitted tolerance. Capture/nondefault-stream and output storage checks
remain component gates. Registered Q8 and codec10 decoded working operands are
covered at the primitive boundary; this does not widen the Q8-only ATen owner
to Iso4. These cases passed in the matching Source33 installed component gate
below. That operation uses the builtin protected ATen mechanism and does not
admit or import the separate owned G3 dependency.

### Source33 actual ATen layout component result

The installed Source33 gate passed all **54 cases**, 27 decoded primitive and
27 owner cases, with zero failures, errors or skips. It used source `6a5a8aa7`,
immutable image
`sha256:5214d917f766b22552a29de698354c9f96da828d9473ab15bf921017c7c9f6cb`,
and frozen UID `573bf7b0fb1d65f1ffc471c4c06409cee8bcb28c829e4a793dd82743fa0fcbb0`.
All 849 installed members, FD source/ELF, protected SDK and dependency checks
held without an application overlay. The prerequisite focused installed batch
passed 184 CPU tests. Native execution used GPU0 V100/SM70, protected Torch git
`05adb434bd30d298eb408a72420b0496ee05f8e3`, CUDA 12.9 and the exact efficient
attention operator schema. The standard frozen component procedure added only
pre-Torch NUMA setup and outcome metadata; it applied no test filter, mock,
kernel patch or tolerance change.

The original within-layout exact integer/live-row, singleton LSE head-order,
QSA visibility, inactive/future-poison, empty/nonfinite, output storage,
nondefault-stream and graph-replay controls passed. Sampled cross-layout output
and LSE bit differences were zero for those fixtures only. This is not general
numerical or P3 equivalence. Both layouts recorded the same maximum absolute
difference, 0.0037984178511116795, versus the Float64 ideal in the unequal-local-
mass diagnostic. The separate raw LSE mass-loss counterexample remains required.
The singleton-head LSE observation
`0.8750000596046448` versus analytic `0.875` remains recorded; no acceptance
margin was fitted to it.

The JUnit test phase took 108.107 seconds; full container duration was
235.798741 seconds. Neither is a serving-performance measurement. GPU UUID,
CapEff0, static NUMA0 BIND, anonymous and pinned placement, actual source and
native-binary identities reconciled. All 2,589 frozen files and 34 sealed
packet/external inputs held. The owned container exited 0 without OOM or cleanup
error, was explicitly removed once, and the GPU lease was released. The eight
GPUs' ECC/retired-page, 48-link, link-error, Xid and empty-context health baseline
was unchanged. A finalizer's case-sensitive missing-container message assertion
failed after successful removal; that reporting diagnostic is retained and was
resolved against the existing exit/missing-object records, without a second
removal or native rerun.

Raw records and the independent actual audit are retained in the private
`onecat-integration-20261113-v33/aten-head-native54-v1` packet and its sibling
milestone/retirement/source-hold records. This result qualifies the declared
single-GPU component controls only. TP8 owner transport, full model/MTP,
capacity, conditional quality, Iso4-owner support and matched P3 still need
their own evidence. Ordinary service defaults remain unchanged.

The independent C8 preparation contract `source33-aten-q8-layouts-v1` uses
teacher scope `aten-q8-p256-e120-c8-mtp4-layouts-v1`. It accepts only a canonical
RN12 attention reference or the ATen Q8 family with panel16 and explicit tensor
credit; absent layout, explicit `native-gqa-v1` and
`fixed12-head-as-query-lse-v1` retain their actual distinct profile identities.
The existing three numerical axes stay off in this attention-only version;
legacy RN12 versions retain their three axes and all 21 expert selectors.
No Flash/BitBLAS bundle or unrelated preparation option is admitted by a flag.

Both arms retain the original C8/MTP4/full24/context262144/P256/E120 corpus,
raw full-vocabulary logits, coordinates, keep schedule, proposal samples,
output grants and all-rank source/NUMA/FD closure. Runtime owner parsing must
match the exact manifest, and actual paid tile records, operator identity and
numerical selection must match the declaration. Family and layout changes are
explicit numerical variables. Comparison removes only those declared fields
and verified family-specific packing charges from copied comparison views;
raw profiles, rank allocation lists, issued retention hashes and unknown fields
remain intact and available for review. Other graph/credit/context changes fail.

The existing bounded child observer additionally requires the genuine loaded
Torch `_C` and `libtorch_cuda.so` VMA/held-FD identities for this version. Their
source33 sizes fit its unchanged ELF/host reserve; no library is force-loaded
and no new observer budget is granted. SDK/provider facts must match the
actual issued library inventory. This contract implementation does not supply
an ATen model result, numerical tolerance, accuracy acceptance or P3 result.
The separately captured RN12 pilot DATA and its immutable authorities are not
converted into an ATen reference by this extension.

## Private sealed Flash attention owner

`flash-v100-q8-normalized-lse-owner-v1` is an explicit unqualified attention
family for the bound NONE/MTP coordinate region and original homogeneous Q8
histories. It accepts only uncaptured owner execution, `trial: true`, zero
owner graph allowance, and a `flash_tiles` object with exactly these fields:

| Field | Contract |
| --- | --- |
| `panel_rows` | Integer 1..256, fixed before preparation |
| `tensor_budget_bytes` | Explicit integer credit covering the complete aggregate role forecast |
| `native_manifest` | `/operator/flash-v100/manifest.json` in the private campaign |
| `native_manifest_sha256` | Exact lowercase SHA256 returned by the trusted seal producer |

Compute the aggregate credit as the sum of
`flash_owner_requirements(rows, panel_rows)['persistent_bytes']` over the actual
decode/MTP/prefill role envelopes. No budget or quality margin is inferred. Each
role has one fixed `P=min(role_rows,panel_rows)` native owner, including source
and private compacted KV, Q/output/LSE, lengths and mask/status scratch. Cold
extension loading, warmup, allocator reserve and driver residency are measured
before State admission; zero operator temporary does not mean zero opaque cost.
Ghost query/mask rows pad only private compute. Descriptor gathering and output
publication retain their active prefixes and original State failure authority.

Build the exact pinned component with `tools/build_flash_v100_forward.py`, then
use `--source-root FOREIGN --seal-from BUILD/result.json --seal-output NEWDIR`
in the matching GPU-hidden SDK to seal its existing compiled ELF. The seal
includes twenty unchanged foreign inputs, runtime primitive/bridge sources,
ELF, compile receipt and current seal producer. The original compile-producer
hash and seal-derived static Torch/CUDA ABI metadata remain distinct. The
authoritative Torch-absent validator authenticates the manifest, sources,
binary and profile before native import; cold runtime checks actual SDK ABI and
requires the operator mount read-only. The manifest/profile identities enter
the all-rank preparation contract and State/prefix numerical identity.

For the private campaign, supply `settings.flash_v100_exports` as the absolute
host seal directory. The execution profile must bind the fixed operator path
above. The campaign authenticates the validator from its frozen source
inventory, validates the exact closed tree, copies bounded verified payloads
and rechecks both source and copy. Unused or incomplete exports are refused.
No wheel install, vendor patch, SDK replacement or runtime source search occurs.

Prepared roles hand off to the scheduler worker after a positive cold fence.
Graphs and role consumers retire before role buffers and artifact FD journals;
Python/CUDA extension maps may remain process resident after close. The
attention family does not change the stock MTP expert, linear or GDN providers
or the independent reference oracle. Explicit Flash selection also covers its
MTP attention owner role; there is no silent MTP attention-family exception.
Local normalized Half output and Float32 LSE differ from the original globally
rounded Half probabilities. The large-common-score LSE mass-loss counterexample
is retained. Primitive/owner component passes remain separate from typed
factory/campaign, actual eight-rank transport, model serial/verify consistency,
PPL, complete capacity and matched NUMA/P3 acceptance.

The first Source19 Flash model attempt reached full 24 graph preparation and
then failed its private retained-Q8 startup receipt: that observer still
required the RN family even though the actual owner prepares the same Q8
capability for RN, ATen and Flash. The corrected receipt binds the actual
owner, serving buffers and preparation specification to the same supported
family. RN retains its top-level record check; ATen/Flash additionally require
their exact live retained tile owner and nested family record. The original
Q8 codec, state/role identity and module checks remain mandatory. This is a
cold tool correction, with native implementation and sealed inputs unchanged;
it does not qualify the failed model attempt or replace the fresh model gate.

The fresh frozen Source20 run passed on eight V100s with Triton 3.2/PTX8.3 and
CUDA 12.9: TP8/ETP4, panel16, P256/E120, all 24 allocated 262144-token Q8 windows,
MTP4 and the 10-key paid graph catalogue. The exact role tensor forecast was
205383960 bytes; cold residency and allocator costs were admitted separately.
Captured graphs used 848 MiB within the remaining 1245 MiB allowance, preserving
the original floor and workspace. All 24 placement receipts validated before
generation and all eight ranks closed with 75 verify/62 MTP serving graph hits.
Six complete texts and token-ID arrays match the Source19 Triton 3.2 ProviderOne reference,
including the 64-token serial/MTP pair. The long Flash MTP request accepted
31 of 67 drafted tokens; the reference accepted 32 of 70. Matching finite
outputs does not establish identical intermediate numerics or general quality.

This result binds source UID
`c4f5ef650c504645b2a50a214eeaab01eae7304fac348908ef8770de0b3add68`, image
`sha256:9036e2da131ee7ae38f00afa6b9b5ec611454663416df9d6324cbef6c16dbd18`
and native seal `cf3e318ab62cfae974c2b0ba6fc7fc70ca59fac0650d09da41f834c306135392`.
The container exited cleanly without OOM or cleanup errors; its GPU contexts
retired. Actual conditional-score quality, broader workloads, panel selection
and matched serving performance remain pending. Smoke-request timings are not
a throughput comparison.

## Private target-eager HC writeback

The explicit boolean `preparation.native_hc_writeback_target_eager` defaults to
false and is omitted from the prepared identity when false. It selects the
already-owned resident HC writeback modes0/3 for target decode eager calls in
the fixed graph-enabled private SM70 NONE/MTP region: Half HC4/D2560, TP8/ETP4,
GPU histories, no cached-expert, vision or managed execution. Other model and
hardware profiles remain outside this trial. An unavailable request fails cold
before States; actual decode buffers additionally require rows1–256, the prepared
capability and an actual successful binding. The existing no-graphs region
already selects native eager writeback and does not need this extension flag.

The capture and target-eager selectors are independent. Target eager requires
the actual decode owner, nonprefill buffers and the ordinary `split is None`
boundary. Existing exact capture selection remains controlled by
`native_hc_writeback_capture`; MTP eager and prefill keep their previous routes.
Modes1/2/4 and operands outside the retained capability domain keep the original
generic operation. No capture-status query, State padding, new native kernel,
GPU workspace, tensor materialization or global family switch is introduced.
The existing all-rank cold agreement includes both requested and eligible bits.
Function residency remains prepared before physical admission, and the bound
operator retains its original tensors/module through their owner lifetime.

The reused kernel's numerical contract is unchanged: mode0 copies residual Half
bits; mode3 sums rank0–7 Float32 partials in order with `--fmad=false`, rounds
the update to Half, rounds the injected product to Half and rounds the residual
sum to Half. PSS uses the pinned ATen contiguous Float32 vector 4 reduction tree
for 256-element chunks. At HC4/D2560 and rows1–256 there are at least 40 outputs,
so the source's virtual reduction width remains 32. Each CTA writes and reads
its own 256-element residual chunk across its local barrier; source and PSS
storages remain disjoint and the current-stream launch preserves ordering.
The retained mode0/3 native, changed-input, signed-zero/NaN and mutation-version
oracles remain independent evidence; their finite passes do not prove general
cross-SDK bit identity. No error tolerance is introduced.

This candidate is motivated by actual Source22 eager C8 launch/HC scopes, not
a causal speedup conclusion. It eliminates only the eligible writeback chain;
normalization, mixing, activations, other modes and other work remain. Actual
new-profile serving, full-capacity and MTP4 behavior, conditional output quality,
and unprofiled matched end-to-end prefill/decode/tail measurements are required
before selection. Preserve the original floor, workspace, full 24 context and
all other required candidates during those comparisons.

## DFlash logits graph investigation

The subsequent default-off `dflash_graph=True` constructor candidate changes
companion logits execution separately from prompt consumption. It retains one
replaceable graph, preserves fresh owning FP32 returns, and adds a conservative
tensor-payload admission estimate. Tested capture source `2c3d7b0e`, runtime
`d83610b5` and verification `5a9521b5` passed 519 source CPU tests (15 documented
CUDA skips), 188 installed CPU tests and 37 native GPU tests without skips.
Same-image OFF/ON matched all 11 progressive real prefills through committed
position 131071, 17 proposal/logit/q/state probes, two target-teacher comparisons
and 13 generation cases, with all required witnesses and no gaps; both workers
retired safely. These immutable image/source identities precede this
documentation-only update; runtime/test bytes remain unchanged. Earlier07d
evidence is not inherited.

HTTP/media/cancellation and usable full-window reply-room qualification remain
pending. Production traffic during correctness (requests 147 to 152) excludes
performance inference, and private completed-cache copies confound startup
comparisons. Allocator observations are not total physical UMA residency or
capacity proof. No speed, execution-neutrality, production deployment or winner
is claimed. See [DFlash graph scope and contracts](trials/gemma4-dflash-graphs.md).

## Persistent Gemma CT prompt-consumption investigation

After canonical checkpoint257ee662, the separate default-off
`global_cache_prompt=True` option uses already-appended K/KV for prompt/prefill.
No added persistent buffers or full-history workspace are introduced. Redundant
shared prepared-prompt/trig combinations are refused only when this option is
enabled. Fresh GB10 source `07d1664f`, runtime `f9e04667` and verification
`40296aeb` passed 489 source CPU tests (15 documented CUDA skips), 158 installed
CPU tests and all 36 GPU component tests without skips. Fresh NONE, K/KV
decode-only and K/KV prompt-enabled model processes matched full valid prefill
raw/inverse/sliding/companion state and saved-logit fingerprints on the two64K
cases, plus complete numerical/q/replay/generation gates across all three cases.
Prompt on/off pairs retain identical application-controlled persistent-State
bytes; allocator observations are not total physical UMA RAM proof.

New prompt-enabled KV individual API/media, 14 directed regressions, tool history,
cache transitions, usable 131056+16 greedy/seeded replay and strong active
cancellation/recovery gates passed. K independently passed media/Responses
parity, full-context/replay, cache and active cancellation/recovery. The original
short-SSE cancellation-counter assertion remains failed/incomplete, not waived.
Wire/server cancellation is not independent physical GPU-retirement proof, and
media execution is not general vision-semantic quality. Both shadows retired
safely; production is unchanged.

P3 remains unmeasured for this new feature. Traffic invalidated the earlier6a1a
comparison; new07d V4 six-config/twelve-process scripts have source reviews and
34 CPU controls only, with no timing launch or quiet-window permission assumed.
No integrated speed, equivalence or winner is claimed. Earlier6a1a/3867 results
retain their original scope; later documentation-only changes are not a new
image. See the [full source/image scope](trials/gemma4-persistent-global-cache.md#prompt-consumption-qualification-07d1664f).

## Persistent Gemma CT global cache investigation

The default-off constructor K-only/K+V candidates retain raw-only snapshots and
allocate derived buffers only for live States. They prepare every append and
consume derived attention only for decode/verification when the separate prompt
option is off. Immutable GB10 source `6a1a9716` / runtime image `38670db4`
passed 459 source CPU tests (15 documented CUDA skips), 128 installed CPU tests,
34 GPU component tests without skips, and fresh NONE/K/KV full-model equivalence
with Delta4 R16, raw attention and FP8 DFlash depth four. These overlapping
suites are separate evidence, not an additive test total. Full lookup/private
FP8 fields, teacher words/effective p, actual q, greedy identity, seeded replay,
cache ownership and poisoned-derived/raw-restore regeneration passed.

Private KV service API/media checks, directed reasoning/tool/bias regressions,
cache transitions, active decode/prefill cancellation plus recovery, and usable
131,056-prompt-token + 16-output-slot greedy/seeded replay checks passed their
individual contracts. K independently passed full-context, cache, cancellation
and exact KV media-response/usage parity; unchanged App/Harness protocol evidence
is explicitly reused rather than described as a complete K API-suite rerun.
The original short-SSE cancellation-counter case remains failed/unproven; its
stronger observed-active diagnostics are separate results. Media execution is
not general vision-semantic quality; audio remains unsupported.

P3 remains incomplete. One V2 comparison failed on tuple/list graph-key
representation despite identical retained JSON projections; the defect was
corrected in a separately reviewed private V3 operator, preserving the failed
run. A fresh V3 sequence then stopped during B warmup when actual production
traffic invalidated it. No complete eight-process/final-A comparison exists,
and no integrated gain, equivalence or production winner is selected. The
[qualification checkpoint](trials/gemma4-persistent-global-cache.md#qualification-checkpoint-2026-11-03)
records full identities, allocator/physical-memory distinctions and remaining
gates. These results retain their immutable image scope; later documentation
changes do not constitute a new tested image.

## Adaptive V100 software evidence, 2026-10-26

The published composed CPU checkpoint is frozen source tree `ff1883131180963a1de18bb00c74d6777466dcb9`
and local image ID `sha256:fb0ac861483f0bc14bef1f73535d07d358c196c7e9358f76da3390f1434813a8`: **5582 installed tests and
144 subtests**, with 9 documented skips across 183 modules.
All 707 installed code files matched the frozen 2,012-input source capture
without a source overlay or within-run drift. The final resource producer
separately passed 236 CPU checks. These software checks establish no
optimization or physical-capacity gain.
The [CPU software receipt](receipts/verification-v100-adaptive-cpu-20261026.json)
binds application commit `7d3ddbb9d066fe7451769ad9a36739619ce2d618` to this installed result.

Current source implements DFlash2 through the shared Engine, standard
Responses/Conversations, FIFO/catalog/prefix/RAM lifecycle and live requeue,
the canonical key/value wake relay, owned synchronous Store provenance for all
new unique profiles with no explicit retention or with GPU/RAM retention, and
explicit State/FD/host lifetimes and payload obligations. That checkpoint's
source envelope binds CPython 3.12.3, Torch5ab, GCC 13 build/ABI and recorded
GCC 14 runtime content. Current source instead requires corrected owned
Torch04cf2557 with the same proved headers/layouts and actual ABI/runtime
content; it rejects the defective predecessor. A conservative generic
96-MiB RPC graph bound can refuse an otherwise practical host workload; no
physical insufficiency or tested capacity maximum follows from that refusal.

The intermediate tree
`045446b572d9be7a8aa08ef9f1fde125e77b38f8`/image
`sha256:c903e72e3edb5e50bf26bac22acdd697fa444844b90dd639a56ddf48a69a5fe3`
retains its 16 failed/5,564 passed result. The independent native bytes-contract
proof justified a shared test-fixture producer correction; shipping ACK
validation was preserved. The successful successor has separate evidence.

The prior 5,214/9/144 candidate remains tree
`413e132bf977625f485fffedf2011cc4bfc02f07`, image
`sha256:05eca41e61a9410660d2a38c2c4d9ced06124efec64d635cb21580bcbb399323`.
The published 4,365/4/124 media baseline and historical 3,277/4/105 text/core
evidence retain their own identities. Scoped
checks for copy applicability (50), caller paths (138) plus three focused cases
and later resource/lifetime suites overlap and are not added to the
installed count. [The validation record](v100-adaptive-validation.md#current-v6-source-and-cpu-evidence)
preserves the exact boundaries and final receipt.

The previous native SDK endpoint-formatter P1 failure/race concern on
`getnameinfo` failure remains retained evidence. The corrected owned SDK has
passed native formatter/failure-path and actual-wheel IPv4 Store/endpoint
controls, plus its immutable-image ABI/content witness. Actual IPv6 Store
execution is unrun on the development host. The [foundation record](../../deploy/v100/source-foundation.md)
identifies that component evidence; it does not transfer the old application's
5,582 installed passes to the corrected source/media stack. A fresh corrected
ordinary application image `e99c7284`, frozen tree `21a12df3`, independently
passed 5,582 installed checks, nine documented skips and 144 subtests across
183 modules in 559.91 seconds. All 707 code files and 2,024 captured inputs
matched without an overlay; the [corrected CPU receipt](receipts/verification-v100-sdk-rebind-cpu-20261026.json)
records its actual evidence. Target source auditing exposed runtime-dependent
CPU/configuration display metadata; the separate policy successor has its own
software evidence below. Compiler issue 6111901 remains open. V100/TP8/NCCL/full-model
numerics, quality, physical capacity, allocator/RSS/NUMA, native wall deadlines
and representative end-to-end performance remain unqualified. Historical
measurements/failures below retain their original source/workload identities.

The portable-policy application at `fc5e6dd4`/image `f8f66a9d` independently passed
5,707 installed checks, nine documented skips and 144 subtests across 187 modules
in 555.98 seconds, with 707 code files and 2,028 fixture inputs unchanged. The
mapping-only producer successor `a39646d1`/image `6daae245` reuses the exact
application wheel and passed 66 affected controls plus actual 2-MiB shared-map
and source/header/native/combined-media authority checks. These are software
correctness results, with no optimization gain or full-new-image 187-run claim.
The [policy receipt](receipts/verification-v100-portable-policy-cpu-20261027.json) keeps
actual target post-GPU acceptance and broader qualification pending.

## Flash Next V100 live measurements, 2026-10-24

This section preserves the historical campaign chronology. Intermediate
pending/failure labels describe their named checkpoints; later closeouts in
this document retain their own evidence scope.

The unchanged installed SM70 candidate 3 passed a repeated live-request matrix
on eight V100s: three uncached trials at each of 128/1,024/2,048 prompt tokens,
with 64-token replies and immediate repeats. Median prefill was 32.6–35.7
tokens/s and decode 3.94–4.28 tokens/s under INT8 KV/MTP2/eager execution and
the host's existing 200 W power limits (SM clocks reached 1,530 MHz). This is bounded functional and
throughput evidence, without an optimization comparison or a full-window claim.
[Exact image, workload, cache-hit counts, formulas and observed ranges](v100-flashnext-validation.md#repeated-live-requests-2026-10-24).
One separate six-client batch produced 384 tokens in 62.48 s: 6.15 aggregate
end-to-end tokens/s including prefill, with 1.51–1.57 tokens/s individual decode.
All seven bounded live API cases passed, including mixed MTP/reference
concurrency and cancellation. No runtime changes were made for these tests.

Subsequent native optimization is a separate qualification campaign. Packed
experts passed the initial full-model gate; combined candidate 5 failed its
predeclared mean-KL limit. Exact-math candidate 7 passed the same 325-step gate
with Torch prompt attention and native decode attention. Private
candidate 12 measured 59.7–64.2 decode tokens/s on three quiet 512-token replies
and passed 2,029 CPU tests, 228 family/routing and 209 GGUF GPU checks, a native
four-rank cohort, all 12 baseline responses and all nine serial/drafted
comparisons. Its decoder preserves serial router
rounding after full-model tracing exposed a row-dependent expert-weight change.
A separate cold/cached repeat differs at token 46. Candidate 13 subsequently
passed the same 325-step numerical gate (mean KL 0.00008817, perplexity ratio
0.9990703, all top-1 predictions unchanged) and eight-rank forced-history
logit/state/candidate checks. Candidate 14 adds GPU greedy draft handoffs and
prepared matrix buffers; its installed image passed 2,090 CPU tests, 332 GPU
checks and four/eight-rank state/error checks. All nine sequential serial/drafted
comparisons and 12 baseline responses passed. Its three quiet 512-token replies
measured 62.1–69.3 decode tokens/s; all benchmark IDs match candidate 12, with
per-request GPU handoff/readback/context-bucket checks passing. Cold 128-token
prefill regressed to about 4.6 seconds. The small measurement set has no confidence
interval, and further profiling is underway. The original installed candidate 3
reproduces the known prompt-layout variation; its full cold and split-prompt
logit vectors each match candidate 14 exactly. Broader prompt-chunk quality remains
open. Default providers remain unchanged, and the requested
100 single-request tokens/s remains unmet.
[Exact checkpoint and numerical gates](v100-flashnext-validation.md#native-optimization-checkpoint).

Candidate 15's exact router batches and fused GPU draft gather subsequently
passed 2,118 selected/common CPU controls, 201 installed GPU controls,
four/eight-rank state/packet gates, all 12 baseline responses and nine sequential
serial/drafted pairs. Three quiet 512-token replies measured 69.46, 71.23 and
74.15 decode tokens/s with the same model/TP8/six-slot/INT8/context237,598/
depth3/confidence0/full-draft-head configuration. All four benchmark replies
matched candidate 12's complete IDs/messages; actual native handoff and graph
usage were verified. Cold 128-token prefill was about 3.56 seconds in this run.
These are bounded workload/cache observations without confidence intervals;
100+ tokens/s and final promotion remain pending.

A later serving-factory audit corrected earlier draft-head labels: GGUF CLI
serving forced the full 248,320-token draft head for candidate 12/14/15 HTTP
measurements. Direct-engine studies/Nsight probes have their separately recorded
head selections. The measured rates and response identities are unchanged.

Candidate 16 subsequently passed 2,151 installed CPU and 235 installed GPU
checks, the unchanged 325-step numerical gate, and eight-rank deep/120-row
state/logit/proposal checks. It contains admitted adaptive reference-math
prefill and the factory draft-vocabulary correction; the direct-engine gate
observed the 79,591-token draft map. All nine sequential serial/drafted pairs
and 12 baseline API responses subsequently passed. Quiet decode measured
69.39–73.99 tokens/s and cold128 prefill about 2.13 seconds; all benchmark
IDs/messages match candidate 15. Broader quality and promotion remain pending,
as does a distinct mixed-prompt/cache-history correctness issue found
in the layout study. The expanded 24-request paired affinity comparison found
no verified gain and restored original masks. See the [candidate 16 scope and
closeout inventory](v100-flashnext-validation.md#candidate-16-and-closeout-inventory).

The additional nine-case/389-step teacher suite has since completed and failed
the fixed KL/top-1 gates (0.0003104521 and 0.9897172), while perplexity ratio
1.0000344 passed. This supersedes the broader-quality pending label above;
operator isolation is underway and candidate 16 remains unpromoted.

## Gemma FP8 provider preparation, 2026-10-23

The candidate prepares the existing native prompt and lane providers during
Gemma DFlash initialization only for `--drafter-bits 8`, after metadata, weight
copy validation and private head construction. Native sources, compiler flags,
request arithmetic and the default BF16 proposal path are unchanged. Factory
failures propagate before model readiness; no proposals, KV warmup or fallback
are added. All preparation belongs to the production loading interval.

Source `16b4c087` / DFlash `03643eab` passed twelve source AMD64 and twelve fresh
installed ARM CPU cases, with no skips, including seven mocked-provider
constructor coordination cases. Six real native cases passed on both SM120 and
SM121. The ARM runtime is
`sha256:e9b1197703b72a8c1875ae89f4bb332be22e0cda989599cff0040e2f33124278`;
its verification image is `sha256:4ad13068032a5894aa9361d2e9c083c906352e22659973440d382bfef16490e3`.
Both installed images had the same 564-file product manifest `d323ecb6`.
The own-model gate and every comparison process passed complete token, prompt,
cache, source, loaded-origin, foundation and owner-retirement checks.

The fixed comparison used one GB10 (SM121), VBoost0/CPU boost1, cpuset
`5-9,15-19`, actual Torch 10 intra-op/10 inter-op threads, 16 GiB host reserve,
zero optional CUDA reserve, context 262144, BF16 target KV, one request lane and
five verification rows. The unchanged local target is
`AEON-7/Gemma-4-26B-A4B-it-Uncensored-NVFP4@90c8601b1a439497bc15d8fba9e52990b45ea0cb`;
the companion is `z-lab/gemma-4-26B-A4B-it-DFlash@77d4202772dfe50b2396ec7bac9cfffc7b9e7057`.
A is accepted runtime `2443…` / source `259b4238`, bits 16; F8 is the prepared
runtime above, bits 8. No target/checkpoint activation precision changed.

There were exactly six paired whole blocks / 24 fresh processes, alternating
`A,F8,F8,A` and `F8,A,A,F8`. Each arm/block had its own new compiler cache:
one cold process followed by one warm process using that same physical cache.
Each process generated all 64 greedy IDs for short and 8,451-token history
prompts, both uncached and fully cached; cached-token counts were 0/48/0/8451.
All 6,144 IDs matched the fixed complete reference sequences. BF16 retained its
exact counter oracle; FP8 used its declared positive, conserved proposal counts.
This qualifies these greedy cases, not universal model quality or sampled
throughput. Earlier pilots and the incomplete A/S cohort were not pooled.

The predeclared scalar equally weights log cached throughput across short/history
and compiler cold/warm. F8/A was **1.2096133**, with all six block effects positive
and pointwise two-sided 95% t5 interval **[1.1526604,1.2693803]**. All eight required
decode-cell intervals had positive lower bounds. These are pointwise intervals,
not simultaneous family bounds; the independent representative block model
remains an assumption. No equivalence margin or magnitude cutoff was used.

| Prompt | Prompt cache | Compiler cache | BF16 tok/s | FP8 tok/s | F8/A pointwise 95% interval |
| --- | --- | --- | ---: | ---: | --- |
| Short | Uncached | Cold | 42.559 | 46.141 | 1.08078–1.08760 |
| Short | Uncached | Warm | 74.156 | 87.520 | 1.16996–1.19055 |
| Short | Full | Cold | 75.386 | 91.976 | 1.20826–1.23198 |
| Short | Full | Warm | 75.971 | 91.995 | 1.19396–1.22815 |
| History | Uncached | Cold | 43.791 | 48.127 | 1.09175–1.10633 |
| History | Uncached | Warm | 51.714 | 62.051 | 1.00227–1.43646 |
| History | Full | Cold | 62.410 | 72.135 | 1.14274–1.16907 |
| History | Full | Warm | 56.200 | 70.458 | 1.03795–1.51427 |

Rates are six-process geometric means per arm/cell. Fully cached decode is
64/settled-generation-wall; uncached decode is 63/(settled-wall−first-callback),
using the same clock. Request preparation, all compilation and deferred CUDA
work are retained in their applicable intervals; no observer warmed providers,
tensors or KV. The independent own-model gate observed both FP8 provider caches
already populated at readiness through passive cache metadata.

The startup tradeoff is explicit: A/F8 whole-child ready latency was 0.8698024,
so F8 took **14.97% longer** (inverted pointwise 95% interval: **8.84–21.44%**
longer). The adopted decode objective ranks this below throughput, with the
existing resource/deadline gates retained. Uncached TTFT improved by latency
ratio A/F8=1.0771764, and all prepared-request wall latency by 1.1439377.
These secondary measures do not establish higher-priority equivalence.

The native NVFP4 GB10 profile now selects bits 8; affine exports with a quantized
tied head still require bits 16. No global CLI default, target arithmetic or
sampling contract changed. [Public receipt](receipts/verification-gemma-fp8-20261023.json)
contains the frozen protocol, complete analysis, all 24 raw timing/control rows,
source/image hashes and scope. It does not qualify other hardware, prompts,
concurrency, precision or cache distributions. Further sampler, head, MoE and
graph candidates remain separate investigations.

## Qwen3.8-27B AEON mixed NVFP4, 2026-10-19

Source: the per-channel FP8 loader and kernels, `--tokenizer` and the Qwen3.8 dense static YaRN policy (branch
`campaign-qwen38-20261018`, measured from `35b61ae4`; the rebased commits are patch-identical). Checkpoint
`AEON-7/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-NVFP4-MIXED` revision `282e6775`, drafter `z-lab/Qwen3.8-27B-DFlash2`
revision `50307d4c`, and the `tokenizer.json` of `Qwen/Qwen3.8-27B` revision `1d4bf0f2` through `--tokenizer`; one
DGX Spark (GB10, SM 12.1), `--precision checkpoint`, bf16 KV, one stream. Its 232 FP8 projections are ModelOpt
`FP8_PER_CHANNEL_PER_TOKEN`; see the [27B recipe](../recipes/qwen3.8-27b.md#aeon-mixed-nvfp4-export).

- Numerics: the per-token quantizer matches a PyTorch reference byte for byte, scales included; the FP8 GEMMs (decode
  lanes, split-K, prompt GEMMs, W8A16 under `full`) match float64 references of the declared math within the retained
  empirical product-magnitude regression envelopes; those thresholds are not deterministic error bounds. A separate
  integer cancellation oracle has zero rounding error in fp32 for any accumulation order. Rows, chunks and split-K
  parts are bit-invariant. 205 GPU checks passed on the GB10,
  the checkpoint's own included; the kernel and synthetic-model suites also pass on an RTX PRO 2000 Blackwell (SM
  12.0). A 60 s FP8 GEMM stress at the export's shapes stayed within 0.0018-0.0027 relative error of an fp32
  reference.
- Exactness on the checkpoint (context 4,096): drafted replies equal serial ones token for token, greedy and two
  seeds, under `checkpoint`, `full` and the FP8-only math SM 8.9-10.x GPUs run. Through `providerone serve` (512
  tokens, both thinking modes, short and 4,096-token prompts), each greedy reply resumed from a cached prompt equals its
  cold run (seven cells).
- Decode, 512 tokens: on the engine path at an 8,192-token context, 76.4 (code), 30.5 (chat), 81.1 (JSON) and 11.1
  (Hindi) tok/s greedy and 70.7 / 26.6 / 79.9 / 11.0 sampled (T 0.6, top-k 20, top-p 0.95), against 11.2-12.2
  serially; a 16-row verify round took 96-97 ms and a draft 8-10 ms. Through `providerone serve` (one run a cell):
  greedy 31.0-48.3 tok/s with thinking and 32.8-52.6 without, at short and 4,096-token prompts. Hindi drafts almost
  nothing: the drafter scores only the vocabulary's first 98,304 ids and its control tokens.
- Prefill on the engine path, each prompt cold: 1,745-1,753 / 2,574-2,581 / 2,221-2,327 tok/s at 4,096 / 16,384 /
  32,768 tokens; through the server a 4,096-token prompt took 1.56-1.57 s.
- YaRN code on the default path: one interleaved pair against the build before it, at the default 262,144-token
  window, gave the same tokens (serial and drafted, greedy and sampled) and prefill replies at 4,096 and 16,384 tokens,
  at 0.999-1.005x the speed. The second pair is pending.
- GB10 observations: a 32,768-token prompt draws 87-95 W with SM clocks at 2,288-2,350 MHz and no clock-event reason
  (boost backing off on power), and takes the hottest thermal zone to about 94 C within 15 s. After minutes of decode
  near 52 W, prompt bursts reached the firmware's SW thermal slowdown, and the GB10 stopped responding twice at the
  start of such a burst (2026-10-18 23:33Z and 2026-10-19 10:20Z, memory flat). The cause is under investigation, and
  further runs on the GB10 are on hold.
- Pending: the strict and non-strict tool suite, needle recall, 32k and longer server cells, KL and agreement against
  the BF16 export, and the extended YaRN window (1,048,576 positions).

## Qwen MoE CT NVFP4, 2026-10-17

Installed source `099eb4d0` ran the original pinned Heretic 35B-A3B compressed-tensors
export and its separate BF16 DFlash v1 model on the 16 GB RTX PRO 2000 Blackwell.
The [qualification](qwen36-ct-nvfp4-validation.md) and
[receipt](receipts/verification-qwen36-ct-nvfp4-20261017.json) identify actual immutable
images, native numerical checks, serial/drafted/seeded identity, strict tools,
streaming, cancellation and four concurrent complete replies. Tests used no
container CPU/RAM/PID quota, zero optional VRAM reserve and an 8 GiB available
host-RAM floor. Required future state and loading reservations remain admitted.

At context 4,096 with eight BF16 draft rows and registered authority, the selected
profile reached about 37 decode tok/s. Nine rotating symmetric blocks compared
54 complete 512-token replies with identical tokens, work and fixed expert pool;
prepared eight-row vocabulary projection was consistently faster than the
four-row and original singleton policies in that experiment. Reported median
intervals are conditional on independent representative block effects; no
unconditional population-confidence or global-optimum claim follows. The earlier
four-row policy ordering and BF16-versus-four-bit drafter speed ordering remain
unresolved. Four concurrent requests in a separate four-row profile completed at
57.70 aggregate client tok/s, which excludes final device retirement and is not
an isolated speculative-decoding speedup comparison.

## Smaller pretrained NVFP4, 2026-10-17

The ordinary installed desktop image `c74633ad…`/runtime `b551e68f` ran
`surogate/Qwen3.5-9B-NVFP4` revision `3410fbc4…`. Its full weight SHA256 matched
the publisher. Native FP4 activations and BF16 activations against the same
NVFP4 weights were qualified separately: three identical 512-token replies
per mode, supported HTTP/SSE/strict-JSON checks and concurrent/solo identity.
The observed single-request rates were 24.06–24.27 and 34.41–34.73 tok/s;
different output contracts preclude a quality-preserving speedup claim.

The [record](small-nvfp4-validation.md) and
[receipt](receipts/verification-small-nvfp4-20261017.json) retain the explicit stop policy,
original default-EOS failure, family-specific unsupported feature refusals,
and composite live-capture/offline validation. The recorded host minimum was
53,324,820,480 available bytes against an 8 GiB floor. This dense checkpoint
has no routed experts or n-gram tables; it cannot qualify the reported full
Flash Next ModelOpt offload path. No application/model/dependency changes or
new deployment were needed.

## Desktop report remediation, 2026-10-17

Runtime `b551e68f` implements admitted optional registered expert authority,
asymmetric same-host NCCL expert ranks, explicit shared KV reservation, bounded
affine persistence and original-arithmetic NVFP4 offload/SSD reads. The
[desktop contracts and performance record](desktop-report-remediation.md)
identify each selected design and measured region. Registered DMA, packed
warm starts and common NVFP4 grouping improved their controlled workloads.
Complete advisory-prefetch and device-residency designs regressed required
regions and do not ship; the established serial-only prefetch gain remains
explicitly blocked on full-scale input and dispatch/retirement qualification.

The [installed receipt](receipts/verification-desktop-report-20261017.json) identifies
the serving image, unchanged application layers and separate corrected test
captures. The full CPU rerun passed 7,994 cases. The full non-matrix CUDA run's 2,046 passes
plus the complete 12-case accounting-fixture rerun cover 2,049 distinct passing
cases; the original three failures and nine overlapping passes are accounted
explicitly. This is not a single clean full-suite rerun. No runtime defect or
numerical tolerance was hidden by those fixture corrections.

Both trained local EXL3 registration policies passed the fixed strict-tool,
serial/MTP/concurrent and streaming API checks and clean shutdown. Their token
sequences and the three-format long-context token/KV hashes match the prior
qualified runtime. Native one-rank NCCL/model and the installed Harness child
passed; this one-GPU host cannot qualify actual multi-GPU or SM89 execution.
The reported full affine checkpoint, full pretrained ModelOpt/vision, fresh
exhaustive KV matrix and new ARM64/Apple execution remain outside this record.
No desktop-report speed estimate or additive combined gain is claimed.

## CUDA failure remediation, 2026-10-17

The remediation follows source `0240cefea90fcd83a593384259b7346875e3603c` and preserves the previous
41 failing and 45 error IDs and their logs. Focused checks identify separate causes: Qwen MoE's missing
private-cache arena origin; compiler-dependent Triton/native operation order; a one-ULP defect in the Torch
PLE sum comparator; generic weighted BF16 expert mode differing from GLM's declared combine; stale GLM
vocabulary/token-type fixtures; and an obsolete FileBaton expectation under pinned Torch advisory locks.
No production validator, numerical tolerance, exact-token assertion or optional-check prerequisite is weakened.

Frozen runtime/test/build source `a7b9feed34a814d62bf944de646ac3ed7bf3149e` produced runtime image
`sha256:1528158f426991935c05adfc61a949734a2ccb2b1dba56cd53349b80627b3328`, verification image
`sha256:3d6a57cf578884d60ad360d632dc6be98a082aaceb8a6f869fd39a74752a9cb6`, and wheel
`c50a39c6735dbd546317d7f5bbb1319c25b5b5612b0381e91619bb4837afe8fa`.
The ordinary installed-package gates passed **7,642 CPU tests** (168 explicit skips), **2,012 CUDA tests**
(97 explicit skips), and **231 unprivileged public controls** (six explicit skips), with zero failures/errors.
All 41 earlier failures and 45 setup errors are remediated. The killed-build case now verifies the actual
lock protocol under its updated name. Two CPU and 28 CUDA warnings are existing Torch allocator API
deprecations, retained without suppression. The installed audit matched all 501 owned files; three omitted
README files contain no runtime code. No source overlay supplied the qualified package.

The same RTX PRO 2000 Blackwell/SM120 host and pinned Python 3.12/Torch 2.16-dev/CUDA 13.4/Triton 3.9
stack passed fresh three-format exactness: two streams, 64 outputs each, RotorQuant8-norm/8/6-norm,
aggregate hash `67a762f3ac80e419`. The actual Flash Next EXL3 checkpoint passed the installed HTTP gate
at context 16,384/four slots, RQ8-norm, BF16 prompts and MTP 4/confidence 0.5 under the recorded 56 GB/no-swap
profile. Strict tools, the actual 31-tool catalog, unsupported-schema refusal, repeat/serial/drafted tokens,
SSE usage/progress, four concurrent versus solo replies, final zero logical owners and SIGINT exit 0/no OOM
passed. Nine fixed sequential replies match the previous build by request position; four concurrent replies
match with each prompt's solo oracle, and the text SSE choices/token IDs also match exactly. No failure
capture was produced. These fixed inputs do not establish general answer quality or all-configuration bits.

The whole CUDA nonmatrix run excludes the unchanged KV-pair matrix module. Its earlier 1,666-pass subset retains
its original `2dd77a9a`/image identity: an independent source/dependency proof covers exactly seven unchanged
preparation/encoder/oracle families, not the 3,430 deselected cases or a fresh exhaustive matrix run.
An initial cold CUDA run was deliberately interrupted near 54% and preserved with exit 2; only the complete
restarted run qualifies. Standard compiler-cache reuse kept original keys/metadata and the same pinned ABI;
it makes no cold-compilation or startup timing claim.

The [machine-readable receipt](receipts/verification-cuda-remediation-20261017.json) records source, images,
counts, baseline provenance, limits and evidence hashes. Raw development evidence remains in
`/home/USER/providerone-remediate-20261017`; preceding failed logs and receipts remain unchanged.
This closing documentation update preserves qualified runtime/test/build bytes; a future rebuild has its
own wheel metadata and image identity.

The numerical correction preserves selected native CUDA arithmetic. Legacy Triton/untiled results can
change where implicit contraction differed. GLM's current model forward already used its family combine;
the corrected generic weighted BF16 API now honors the same rounding. Default Flash Next FP32 expert
arithmetic remains unchanged. The PLE production implementation was correct for the independently checked
fixtures; its old Torch sum oracle was off by one ULP. See [contracts](../components/cuda-kernel-contracts.md).

Pinned Torch uses OS advisory build locks: killing the owner releases the lock even when its marker file
remains. Do not delete that persistent marker to recover a build. Legacy FileBaton recovery instructions
apply only to a runtime actually using FileBaton, after its owners have stopped. The Linux-native test
keeps child identity until all session members retire; its pidfd and waitid/WNOWAIT prerequisites were
verified on the recorded Linux 7.0.0-31 host. This changes test supervision, not runtime platform support.

Component EXL3 timings retain exact outputs but do not qualify model-wide throughput or equivalence.
Existing API/statistics readout-performance limitations below remain separate; this remediation makes no
new overall monitoring-overhead claim. Apple, real two-GPU execution and fresh GB10 qualification remain
outside the owner-selected local-host run.

## API/statistics and strict tools: local qualification, 2026-10-17

Runtime source `2dd77a9a794a9d2349c43adf487b12f21a0a5d0f` integrates the interrupted cleanup,
API/statistics and strict-function work. Subsequent qualification documentation changes leave its runtime,
test and build files unchanged. The immutable AMD64 runtime is
`sha256:0768e447d8b135089a1f2a185398d1c9aa0a9fcfcc14711478d990c74cb3a1c3`;
verification is `sha256:9f1004f96f51ee9e21c39d661dc6bf64fc44856224a9c033ac4a4303dd61abe0`.
README changes affect future wheel metadata; these image IDs identify the tested artifacts, not a later rebuild.
The [machine-readable receipt](receipts/verification-api-stats-20261017.json) records inputs, gate scope and evidence hashes.
Raw local evidence is retained in `/home/USER/providerone-resume-20261017`; it is not part of the ordinary build.

The host is Linux AMD64, RTX PRO 2000 Blackwell 16 GB (SM120), approximately 62 GiB host RAM,
70 W GPU power cap. The normal installed Python 3.12.3 image uses the existing CUDA 13.4.1 pins:
Torch `2.16.0.dev20261006+cu134`, Triton `3.9.0+gitaad2a60d`, xgrammar 0.2.8,
tokenizers 0.23.1, Jinja 3.1.6 and NumPy 2.1.0. The NVIDIA compatibility userspace driver is
615.71.09 over host kernel driver 595.91.07. Other GPU workloads were stopped during qualification;
GPU tasks used one shared lock. This local scope was explicitly selected by the owner; no GB10 service was changed.

| Gate | Result and scope |
|---|---|
| Final installed affected CPU | 476 passed, one MLX-only skip; API/error/schema/reader, statistics, metrics, deployment and packaging contracts |
| Earlier full installed CPU at `8583d43b` | 7,596 passed, 168 skipped, two failures; both defects corrected and covered by the final affected gate (optional build-label oracle and packaged API reference) |
| Unprivileged installed controls at `8583d43b` | 231 passed, six explicit platform/control skips; final packaging changes also covered above |
| Final installed GPU | 29 passed; statistics/progress, mask and staging-lifetime oracles, strict synthetic lanes/two-rank/MoE and real-checkpoint four-layer serial/MTP equality |
| Final installed KV preparation/encoder/oracles | 1,666 passed, 3,430 deselected; one kernel-cache write warning retained in the full log |
| Final installed synthetic three-format exactness | RQ8-norm/RQ8/RQ6-norm reference `ALL 67a762f3ac80e419` unchanged |
| Broad CUDA non-matrix at `05d053c1` | 1,871 passed, 97 skipped, 41 failed, 45 errors; exact comparison with pristine `1a2836b0` has zero new failure/error IDs and five resolved cases |
| Installed runtime audit | 501 owned source files hash-identical; zero mismatches; three README-only omissions and native file-owner extension recorded |
| Harness at `410bbbf` | 323 affected tests passed, zero failures/skips; build and scoped formatting passed |

The broad CUDA gate's retained failures belong to existing numerical/family tests and a build-lock fixture; its 45 errors are old
invalid-vocabulary TP fixtures. This remains a failing broad suite, not an all-GPU pass. Detailed identities and
baseline comparisons are retained; no tests were disabled to change those results. Five old cases resolve with
isolated memory-limit execution and exclusive GPU capacity. Earlier unchanged passing coverage is reused only
with its actual source/configuration identity; the final affected checks qualify later fixes. The KV gate warned that its configured Torch disk-kernel cache directory could not be created. It completed
all selected correctness cases with disk caching disabled for that kernel path; it supplies no timing claim.

The ordinary PID-1 CLI served the actual local EXL3 Flash Next checkpoint with automatic RAM experts,
RQ8-norm KV, BF16 prompts, context 16,384, four slots, MTP-4/confidence 0.5, requests explicitly disabling thinking,
HTTP/pending caps 32/8, six CPUs, 56 decimal GB RAM/no swap and 2 GiB shared memory. It loaded in 142.4 s
and reserved all four slots and 24 snapshots within its startup plan. Models/list/retrieve/unknown-model 404,
native tokenization, Responses input counting, JSON/SSE usage and request IDs, progress, exact repeated/serial/drafted
token IDs, a forced strict call, unsupported-bound HTTP 400, the actual 31-tool Harness prompt (8,225 tokens),
four concurrent replies matching solo references, statistics and Prometheus all passed. Final logical owners were
zero and normal requests produced no failure captures. SIGINT/container retirement passed with exit zero and no OOM.
These bounded requests do not establish filled-context capacity or broad model quality.

ProviderOne never weakens an active strict request. Unsupported strict schemas and active grammar plus
`ignore_eos: true` are refused before generation/SSE. The consumer change
[Harness `410bbbf`](https://github.com/kklouzal/Harness/commit/410bbbf8222c8f75e469b5a019dc88c712e54b66)
keeps every schema and execution validator, explicitly chooses non-strict decoding for 22 audited executable tools,
and retains strict decoding for nine foreground tools, all five private function submissions and four memory JSON
requests. Generation, counting and runtime probes share that choice; other providers retain their prior payloads.
The curator's `anyOf` replaces disjoint `oneOf` branches with identical accepted values (required, distinct action
constants). All actual exported requests pass the server validator; the full vocabulary/template and mixed-tool
stream checks pass. Deploy this consumer before the enforcing server: older Harness marks unsupported schemas strict.
No Harness deployment or provider-database change was performed here.

String-length candidates remain rejected: native fast JSON bounds do not preserve the required escape/control-character
domain; an exact escape-aware grammar took approximately 0.4 s per token and a raw-string DFA approximately 3.1 s per
mask in the recorded prototypes. Those candidates remain private evidence, not production paths. Finite uniqueness
for arrays over at most ten distinct string enum values uses the exact selected grammar. General unsupported
constraints still fail explicitly. No new decoder/kernel optimization is selected by this qualification.

The statistics readout experiment compares no background scraping against `/v1/stats` at 2 Hz plus `/metrics` at 1 Hz
on the same warm installed service, with the unchanged actual tool catalog and equal output token IDs.
One-request and four-request regions have separate, nonoverlapping paired ABBA/BAAB blocks, fixed prompts/seeds and a 16-token
maximum with normal EOS. The objective measured here is the geometric full-batch wall-latency ratio; it does not
measure the entire instrumentation change against an older release, nor claim arithmetic mean decode-round equivalence.
The initial 20-block pilots are retained separately. Confirmation uses 80 fresh blocks per region, fixed in advance,
97.5% Student-t intervals for a two-look alpha budget, and the larger of IID variance and a fixed Bartlett HAC
bandwidth-four variance (finite-sample correction included). The unchanged acceptance interval is [0.995, 1.005].
Order parity and lag correlations are reported; no observations are removed. The completed fresh-connection
confirmation is **unqualified**: n1 ratio 1.002389, 97.5% interval [0.999304, 1.005484]; n4 ratio 1.006104,
interval [1.001793, 1.010435]. Positive overhead is established in n4; neither interval proves the declared bound.
ABBA/BAAB point ratios are 1.002702/1.002076 (n1) and 1.008774/1.003442 (n4). Fixed lag-four HAC widens n4's
interval; it does not establish absence of longer-range dependence. Immediate polling at every short B-batch start
made realized n1 rates approximately 2.67/1.78 Hz (stats/metrics) and n4 2.16/1.08 Hz, above nominal timer rates.
All 640 measured batches (1,600 generation requests) completed with equal tokens; retirement passed exit zero/no OOM.

A separate, predeclared consumer-shaped steady-state region follows authoritative Harness source: shared stats-only
reads, at least two seconds after the preceding fetch completes, with one warmed reusable HTTP/1.1 connection
retained idle in A. The same fixed 80 blocks, margin, conservative interval method and quality settings apply.
This region excludes first connection, factory-handler rotation and native .NET reader execution. It cannot qualify
or erase the failed fresh-connection stress or the unrun source-instrumentation comparison. Its results are recorded
below. The closing validator independently checks sample order/counts, token identity, interval arithmetic,
connection count, completion spacing and the actual reader's two-second timeout.

The consumer-shaped n1 ratio is 0.9997535875, with 97.5% interval [0.9980131859, 1.0014970240]: it meets the
unchanged criterion. The n4 ratio is 0.9981978676, with interval [0.9947211719, 1.0016867149]: it remains
**inconclusive for two-sided equivalence**, since its lower edge is below 0.995. The upper edge is +0.169%, but
that is not a pass of the declared two-sided criterion. Neither region establishes a speedup. Order-parity point
ratios are 1.0002331189/0.9992742860 (n1) and 0.9989578556/0.9974384578 (n4); lag correlations remain in the
receipt. Exactly one monitoring connection recorded 446 post-setup reads (440 measured and six workload-warmup reads),
after two unrecorded setup reads. The recorded reads have minimum completion-to-next-start spacing
2.000028673 s and maximum duration 0.002016093 s. All 640 measured batches/1,600 generation requests
preserved their token sequences; the server retired exit zero/no OOM.

Local functional integration is verified; the general overhead qualification remains incomplete. Fresh-connection
stress shows positive n4 overhead, while the narrow consumer-shaped n4 interval lacks the precision required by
the symmetric margin. No additional samples, exclusions, changed margins, production optimization or rollout are
used to declare a pass. A future performance qualification needs a new predeclared study with enough power and
its required hardware/workload, preserving these outcomes.

Apple/MLX native execution, new ARM64/GB10 qualification, actual multi-GPU execution, exhaustive model quality and
large/full-context performance remain unrun for this source. Historical deployment and performance records below
retain their original source, images, hardware and workloads.

## Python-line integration, 2026-10-11

The integration joins fork `2f8089a7b59588875d639a7efa860117168a29d0` with
upstream Python `ed78d6fc204d89d90b045bf033d6551e7714f3a1`. This records Git
lineage, not a new performance result. The selected fork cache geometry, sampler,
attention ordering, eager shared rounds, CUDA support floor and relevant memory
policies are retained. New source corrections include defined EXL3 no-bias loads,
bounded HTTP framing, authentication file/counter ownership, and whole-request
decision admission. Applicable gates must run on the combined source.

Reviewed source `dfb4669d6b98f26de9ecfd75d3ccf7e90ec747bf` also aligns the
Harness with installed ProviderOne 0.6.6, binds its two HTTP factory exports, and
validates label IDs before CUDA indexing. The ordinary probability arithmetic
and kernels are retained. Native test corrections preserve collective startup
and the fork's single shared EXL3 reader, with independent failure retirement.

The following locally built images use that exact committed archive:

| Native target | Verification image | Serving image |
| --- | --- | --- |
| ARM64 / GB10 | `sha256:605b5b0282d39bbb1608f5dea48312d89dd0cc82f0ffb6e52e82fde1b4baf94d` | `sha256:fa86511d30356f5386b49c83c198403f924fd7a978a2a36edf67176a4837359d` |
| AMD64 / RTX PRO 2000 Blackwell | `sha256:c8894f478938ef08ab105692b6d3b0d5f85a6bb55a9ca8961ad7e60f77bcb044` | `sha256:56a7fc80b0851b37847b8ed3703d5dbe0d092b78679aed9919587c31f1c3dae4` |

Each fresh installed CPU suite passed **7,320 checks**, with 177 explicit skips,
zero failures/errors and two inherited pinned-Torch allocator warnings. Each
run used CPython 3.12, the architecture's hash-locked dependencies, UID 1000,
no GPU/network, and 3 GiB with no extra swap. The 490 wheel files, 484 required
package sources, 1,133 qualified source/baked-script records and 261 loaded
module origins passed before/after checks. Imports resolved to the normal
installation. Each serving image passed 13 CLI/Harness checks, including its
actual baked launcher; the ordinary OCI entrypoint with its GPU also passed
`serve --help`. This is startup qualification, not loaded-model generation.
The no-GPU collection policy omits CUDA modules from both pass and skip counts.

Follow-up source `2edfaa515d85ca48a57365552f38a97a17123c3c` changes four
documents and two family-error diagnostic URL constants. All other family AST
nodes, runtime sources, build/pin/launcher inputs and maintained tests match
`dfb4669d…`. Its own normal installed images passed 36 affected maintained
checks per host, 13 standard CLI/Harness checks and one owned-link diagnostic,
without failures or skips. Both ordinary GPU-bearing OCI launchers passed
`serve --help`. The full CPU suite was not rerun at this revision; the recorded
structural proof bounds reuse of the earlier full-suite/native evidence.

| Native target | `2edfaa51…` verification image | `2edfaa51…` serving image |
| --- | --- | --- |
| ARM64 / GB10 | `sha256:3bf2b74adf623afa61fd496aa63157fc5a0c9b2c9bec03ecb091610b04c576cd` | `sha256:8e1fe707502d99e8565af2900bd862847141a9da30779b208c239cbb21ee44be` |
| AMD64 / RTX PRO 2000 Blackwell | `sha256:fb50d549a8758cf109e2b0fbc5ab48649428325d7900b7f28feb55772b67f835` | `sha256:aaa93b1ee89b0faff53d4d6c99dea18399bf08b3f8ddeaa44d572faddf9721a7` |

The owned Python branch and `archive/main-before-python-20261011` are published;
the archive preserves `cb2ebf0540f42604e2759b2ddef497861e928248`. GitHub still
uses `main` as default because the settings API returned HTTP 403. Removing the
old branch remains pending that settings change and guarded ref verification.

Each architecture separately passed the following native gates in its
`dfb4669d…` verification image. Source `2edfaa51…` reuses this evidence only
for the unchanged native/runtime contracts within their recorded region:

| Native module | Passed | Scope |
| --- | --- | --- |
| Tensor parallel | 22 | Two threads on one actual GPU; collective initialization, tokens and retirement. |
| Probability capture | 38 | Existing probability controls and independent label/LSE, range and callback checks. |
| Public label scoring | 2 | Synthetic model, retained prefix and following generation. |
| Explicit memory limit | 2 | Derived real allocation bound, refusal below the bound, positive boundary and recovery. |
| FP8 n-gram table | 7 | Admission, exact BF16 staging and full logits/serial/MTP tokens against converted BF16 weights. |
| RAM EXL3 engine | 12 | Serialized synthetic checkpoint, cache behavior and two independent failed-load retirements. |

The exhaustive composed KV gate at `dfb4669d…` passed **all 256 ordered pairs
on each host**, with exact coverage and completed-run retirement reinspection. The maintained test compares each
pair's sparse multistream execution with its same-pair solo contract, including
YaRN and vision inputs. It retains all 16 formats, assertions, seeds and quality
settings. The GB10 run uses 64 processes with four cases each. Both hosts retain
UID 1000, 4 GiB/no extra swap, two CPUs and one compiler job. Original combined
processes were killed by the 4 GiB cgroup OOM limit and remain failed evidence.
The AMD64 four-case run completed 184 cases before a later process exceeded its
900-second diagnostic client bound. Independent Docker logs, wait and daemon
events proved all four cases passed (pytest reported 1,040.28 seconds), followed
by actual exit 0 and retirement; its original timed-out producer remains failed.
The reviewed recovery reused only the 184 completed producer successes and
passed the remaining 72 cases in 36 two-case processes with the same 900-second
bound. Exact mixed coverage, producer receipts and actual retirement passed
completed-only reinspection, without rerunning GPU work. Each case reconstructs
its model with a local seed-72 generator, vision with a separate seed-41
generator and stateless seed-59 sampling keys; grouping preserves its inputs.
Partitioning changes process lifetime and cache/resource state, not the cases
or their numerical contracts. This synthetic
comparison does not establish BF16 equivalence, pretrained-model quality,
filled-context capacity or performance.

### Isolated GDN candidates on GB10

The shared-GDN representation candidate `a2fe672cec14653eee1c55aca2808accbf44da7e`
and Flash history/read-ahead candidate `2905dfde32b834f03a253443115348a92bc5dbcd`
each use `2edfaa51…` as parent and change one CUDA source file. They remain on
separate evaluation branches and are not selected in the maintained runtime.
Their normal ARM64 package/launcher audits and ordinary GPU OCI startup passed;
each passed **56 fresh synthetic native checks**, with 46 unrelated cases
deselected. The verification images are respectively
`sha256:659d40ab9dc9b1263be9c0c880cb24ea7c04dd25151e63f00cf95d17fee29c6e`
and `sha256:0ea65811f9c8fafd427d7082d1ee5ef29e45530afefe58ec1023bf49a8c4444c`.
The corresponding serving images are
`sha256:6e265f880754377dcd38971153d1514b1b734cff9412928122d2639f55594cf6`
and `sha256:281578a6539bd943dd0b8066cf8fa5bd0151df7565f76542b917a2e998bacd90`.

At the actual automatic SM 121 target, pinned CUDA 13.4 compiler and supported
`-O3 --fmad=false` flags, all six compiled providers match their earlier
candidate or baseline references in 58 kernels' GPU instruction words, resources
and recognized argument layouts.
The Flash candidate's monolithic family provider is byte-identical. The other
five providers differ only
in two or three nonallocated temporary-filename metadata bytes; executable and
loaded bytes match. The CUDA 13.1 inspection tool leaves newer metadata fields
undecoded, although the opaque GPU ELF bytes also match. An older IO cache lacks
an original recorded binary hash; its current sealed bytes are compared without
retroactively claiming that identity for earlier runs. Fresh native checks
independently qualify the current IO path.

Earlier donor packets retain their own sources: 428 finite tensors and 5,294
exceptional tensors matched their reference under the independent controls.
Source/header/compiler closure and compiled-provider comparisons support scoped
reuse; they do not establish whole-model or runtime performance equivalence.
The deployed four-slot/vision decode uses shared GDN. Flash read-ahead applies
to a separate supported one-slot, text-only region; the engine requires at
least two slots for vision. The wide upstream specialization needs SM 12.0
and at least 96 SMs: neither GB10 SM 12.1 nor the available SM 12.0/34-SM RTX
PRO 2000 meets that gate. Full-model quality and performance selection for
applicable candidates remain pending.

### Remaining qualification and retained policies

Earlier integrated native packets also passed 173 numeric cases with one
second-device skip per architecture; Flash forward 54, multistream 28,
NVFP4 loader 40, YaRN 11, vision 23 and RAM affine 9 passed per architecture.
Their source/image receipts remain separate; these counts are not combined
with overlapping packets. All use synthetic weights/buffers and bounded
resources. They do not establish pretrained-model quality or performance.
Pinned Triton interpreter teardown diagnostics are retained and triaged using
type names and matching dependency binaries. Printed function lists are
truncated, so equal counts do not prove complete identity or absence of leaks.

An earlier optional-TUI frozen-source snapshot passed 7,332 checks with 172
skips; its source manifests matched before/after. It remains a distinct result.
Maintained tests of unselected GPU optimizations are preserved with their
evaluation packets. Actual pretrained-model/API and controlled performance
comparisons remain pending. Apple execution, true multi-GPU NCCL and additional
GPU architectures remain unrun where hardware is unavailable.

Grouped attention is rejected under the existing numerical contract: a finite
BF16 input produces different output under its changed reduction association.
Other unverified CUDA/MLX kernel, scheduling, prebuild, pinning and distributed
Flash Next alternatives remain isolated evaluation packets. Source-only
operation-order reasoning does not establish their integrated performance.

Flash Next's concurrent rounds read a step's codec status words in its sampling
packet's host wait, read a window's n-gram rows behind the layers before their
layer, run on static round tables at a fixed launch geometry, replay CUDA graphs
captured within `PROVIDERONE_MULTI_GRAPH_MIB`, launch their decode kernels with
programmatic dependent launch on GB10, and score and select every stream's
sparse-attention blocks in one launch, long contexts' with an exact multi-CTA
select. A GB10 A/B selected them on 2026-10-13: image `arm64-runtime-263d7203`
served the deployed Flash Next snapshot (`2b170fa6…`) with the production flags
(`rotorquant6-norm`, `--parallel 4`, MTP depth 4 at confidence 0.5, copy drafts)
except `PROVIDERONE_MULTI_GRAPH_MIB=1024` (keys captured with and without PDL;
the default is 512 MiB), each alternative behind a benchmark-only switch in that
one container. A cell ran every arm in mirrored order on one resumed
(prefix-cached; at 300k each cell's first arm prefilled ~43k tokens first)
public-text prompt of ~30k, ~150k, ~300k or ~650k tokens (explain and rewrite
tasks, 650k explain only; seeds 11/22/33; up to 1,536 tokens at reasoning effort
low), one stream at a time (6 cells a context, 3 at 650k) or in two four-stream
mixes (12 streams in 3 groups each); a 650k rerun (seeds 44/55/66, 10 GiB memory
reserve) repeated the host-wait, n-gram, packet, PDL and suffix arms. Every
arm's tokens were identical. Each figure below is the removed path's decode
tok/s against the kept one (mean paired log-ratio, 95% bootstrap CI; negative:
the removed path was slower):

- one-launch and multi-CTA select: one stream +0.48% [-0.26, +1.24] at 30k,
  below the multi-CTA threshold, -1.54% [-2.01, -1.04] at 150k, -4.16%
  [-4.76, -3.47] at 300k and -7.99% [-8.77, -6.57] at 650k; per stream in the
  mixes -3.77% [-4.96, -2.79] and -4.76% [-5.44, -4.04].
- captured rounds on static tables: one stream -2.15% [-2.62, -1.54], -1.73%
  [-2.39, -1.01] and -2.30% [-3.02, -1.10] at 150k, 300k and 650k, and -1.59%
  [-2.18, -0.92] per stream in the second mix; at 30k (-12.20%) and in the
  first mix (-16.70%) the removed path's first requests also compiled its
  kernels within their decode.
- late n-gram reads: one stream pooled over 30k to 300k -0.35% [-0.79, +0.10];
  650k -0.36% [-1.17, +0.85], in the rerun -1.00% [-1.71, -0.27].
- one host wait a step: one stream pooled -0.02% [-0.43, +0.43]; the second
  mix's aggregate +0.99% [+0.12, +1.63] (3 groups; per stream +0.08%
  [-0.54, +0.68]).
- PDL: one stream pooled -0.01% [-0.62, +0.60]; per stream in the mixes -0.59%
  [-1.54, +0.24] and +0.64% [-0.01, +1.29] (the second mix's 150k streams
  +0.88% [+0.05, +1.76]).

The host-wait and PDL intervals above zero are single unreplicated exclusions
among many comparisons; the predeclared independent rerun of such a bucket did
not run before testing closed. A percentile bootstrap of three groups or six
streams under-covers: paired-t 95% intervals of the same rows are -0.95 to
+2.92% (host wait, the mix's 3 aggregates) and -0.36 to +2.12% (PDL, the 6
streams), so neither is a measured regression, and both stages are kept under
the owner's rule (keep unless a measured regression), without an established
gain. Lean sampling packets were rejected: the original path was faster, one
stream pooled +0.41% [+0.07, +0.77] (paired-t [+0.01, +0.80]) and per stream
in the second mix +0.74% [+0.07, +1.45], with the same sign at every
one-stream context (30k to 650k) and in that mix's aggregate. The A/B's base
arm also ran a cost-aware draft rule and a session suffix drafter; both were rejected, so drafting keeps the confidence
rule, and this combination of kept stages is not itself measured. Prompt
passes also launch with the decoder's PDL policy; prompt throughput under the
kept round stages was not A/B-measured. Captured keys' memory is measured from
host available memory, which moves with page-cache state on unified memory, so
the captured set can differ between starts; which keys the default 512 MiB
captures on GB10 is unmeasured. RotorQuant 6 prompt passes decode centroids by
register gather: a separate GB10 container A/B (`5e81802c` against
`32b4ab99`, two starts each, ABBA, cold ~30k and ~150k prompts) measured
prompt throughput +33.8 to +37.7% (95% bootstrap CIs within +32.1 and +38.8%)
with identical tokens; decode kernels are unchanged. The switches are removed
from this source, whose kernel sources equal the A/B image's. Its
synthetic-model CUDA suites pass on an RTX PRO 2000 Blackwell (sm_120, 894
tests: each stream's tokens equal its solo run, and the static tables and graph
replays equal the per-stream forward bit for bit) except five prompt-attention
bit tests that fail identically on the production source, and a synthetic
two-stream RotorQuant 6 decode hashes its tokens and caches as before. Its
installed image (`fd0205a0`) qualified on GB10 and serves there since
2026-10-14 ([deployment](../../deploy/gb10/history/deployments-2026-10.md#performance-build-deployment-2026-10-14)):
reference tokens at ~30k and ~150k, four concurrent streams equal to their
one-stream tokens, and only machine code already run on the GB10. Its
full-model quality comparison and four-stream throughput at the default
512 MiB graph budget (which captures every one- to three-stream key and the
first four-stream keys) remain unmeasured.

Decode-bandwidth build (`52b8f229`, deployed 2026-10-14 with RotorQuant 8-norm K/V, the canonical format): exact
changes, every one keeping each output's arithmetic, selected on an RTX PRO 2000 Blackwell (sm_120, 34 SMs) with a
real-shape synthetic four-layer Flash Next round (`tools/bench_decode_round.py`) and qualified on GB10.
Six- and eight-bit RotorQuant decode chunks decode 64-column quarters with table centroids
([contract](../components/cuda-kernel-contracts.md)); decode hyper-connection read-outs run the separate kernels with scales and
biases loaded ahead and the stored padding rows masked; DeltaNet chain trees run 4 value rows a warp. On sm_120
(600 rounds, interleaved ABBA against `18a7c448`, identical tokens in every run) the round median fell 11.3% at one
stream and 150k (pairs 0.894, 0.876, 0.892), 9.4% at four streams (0.907, 0.904) and 10.6% at 400k (0.895, 0.894);
150k prompt fill rose 1.65x. On GB10 (container A/B against the `fd0205a0` image, two starts each, ABCCBA, prompts
of ~30k to ~300k, 512-token replies) every reply equalled the previous build's tokens, decode rose 5.4 to 6.5%
(mean +5.9%) and prompt passes 1.44 to 1.59x; the same build reproduced the previous build's reply tokens at
~30k, ~150k, ~300k and ~650k. On GB10 the trees' 8 x 4 shape decoded 0.1 to 0.5% faster than 4 x 4 in each of the
five requests (mean +0.3%); this build runs 4 x 4 on every chip, and later sources pick the chain shape by chip
(`CHAIN_ROWS` in `src/providerone/cuda/kernels/gdn.py`: 4 on sm_120 with 34 SMs, else 8, the shape before this build).
Rejected: one pooled-key tile load per stream in concurrent index scoring (no measured gain: a tile's row programs
already share it through L2). Full-model quality is unchanged by construction (identical tokens); four-stream
throughput on GB10 was not measured.

Decode-bandwidth round 2 (`a05c3219`, deployed 2026-10-14 over `52b8f229`;
[receipt](../../deploy/gb10/history/receipts/deployment-bw2-20261014.json)): exact changes, selected with the same sm_120 round bench
(rotorquant8-norm, 150k, 600 rounds, interleaved ABBA, identical tokens in every run) and qualified on GB10. The
attention chain preps each head's value side separately, encodes eight-bit K/V against a threshold table
(`AttnScratch.thresholds`), skips RoPE angles past the rotary dims and merges one query head a program: round 0.986x
at one stream (pairs 0.985, 0.987, 0.986), 0.998x at four, 0.990x with rotorquant6-norm (four pairs); in-round
profiles show the prep launch 33.8 to 7.1 us. The lane matmul's block and cluster choice and the decode expert window
tiles come from per-chip tables (`qmm.LANE`, `experts.WINDOW_TILES`) whose only entries are sm_120's: round 0.970x at
one stream (three pairs), 0.960x at four (two pairs); the LM head's 17- to 32-row entry (block 5) measured 0.987,
0.986 and 0.994 in an isolated four-stream A/B and is kept. DeltaNet chain trees take their rows a warp from
`gdn.CHAIN_ROWS` (4 on sm_120 with 34 SMs, else 8). Against the deployed `52b8f229` source the combined build ran the
round 0.954x at one stream (0.954, 0.952, 0.957) and 0.946x at four (0.944, 0.947), prompt fill unchanged. On GB10
(container A/B against the `52b8f229` image, ABBA, prompts of ~30k to ~300k, 512-token replies) decode rose 1.2 to
2.0% (geometric mean +1.7%, every new-build start above every old one per request), prompt passes 0.2 to 0.7%, with
identical tokens; the build reproduced the reference reply tokens at ~30k, ~150k, ~300k and ~650k. GB10 lane and
expert-tile table candidates (ABCDDCBA, one and four streams) were inconclusive (base pass-to-pass spread 1.5% at one
stream, 2.8% at four), so the GB10 keeps its previous launches. The 2026-10-15 follow-up closed the lane/tile
candidates without selection: full lane+tile regressed one-stream verify time, tile alone remained inconclusive, and
the lane table restricted to at most four rows established no complete-round gain across both regions. The original
launches remain selected. Rejected on sm_120: a router decode tile of 16 experts (no in-round gain; reverted),
prefetching shared-expert weights into L2 during routing (1.006 to 1.018x slower), and a fused top-k plus plan kernel
(1.7 to 3.5x slower). Left open below round A/B resolution (< ~0.1% of a round each): alternative lane blocks for the
attention output, DeltaNet/attention 17- to 20-row and per-layer-embedding projections. Full-model quality is
unchanged by construction; four-stream GB10 throughput was measured only in the synthetic table bench.

Current deployed RQ8-norm/YaRN-4 functional receipts and historical INT8/YaRN-2,
EXL3, startup and transport comparisons keep their original image, target and
workload scope. Actual integrated native/device/model/performance qualification
is reported separately; CPU or fake controls do not certify missing targets.

## GB10 Python deployment, 2026-10-12

The user authorized permanent replacement based on the completed source/native
qualification. ARM64 runtime `8e1fe707…`, source `2edfaa51…`, now serves the
unchanged pinned Flash Next model and 1M/YaRN-4/RQ8-norm/four-slot configuration.
It uses a new derived cache host directory; the old image's full configuration
and old cache are retained in an independent stopped rollback container.

Actual local/LAN health, model identity, package/module 0.6.6, Unicode
`/v1/tokenize`, independent arithmetic, full HTTP/SSE consumption and complete
returned token arrays passed. Target-only/MTP/warmed MTP match for all 64 IDs;
four concurrent replies and their warmed repeats match at their fixed seeds.
All 12 requests across six batches completed, yielding 718 output tokens. The
process remained healthy, with zero restarts and observed `OOMKilled=false`.
First-use MTP/shared delays and repeated requests remain separate observations;
there is no controlled baseline or population performance conclusion. Filled
1M quality/capacity and live image/video/tool/grammar queries remain outside this
finite deployment batch. Exact source/image/settings and rollout scope are in
[the deployment receipt](../../deploy/gb10/history/receipts/deployment-python-20261012.json).

## GB10 deployment selection, 2026-10-10

The [earlier GB10 measurements](measurement-archive.md#earlier-gb10-deployment-with-yarn-2)
use runtime image `5b6627ba…`, built from `5fe0e89d…`, with the unchanged
Flash Next affine 4-bit/group-32 checkpoint at revision `2b170fa6…`, INT8 K/V,
524,288-token YaRN-2 context, four slots, vision and thinking. The selected
profile retains MTP-4/confidence 0.50/copy mode and increases prefill rows from
512 to 2,048. Three fresh logical 1,886-token prompts with 64 generated tokens,
target-only decoding and zero cached tokens measured 0.9786/0.9848/0.9795
seconds of engine prefill with 512 rows versus 0.2413/0.2341/0.2355 with 2,048.
All three same-format output token hashes matched. This is integrated
medium-prompt evidence, not a general long-context throughput claim.

Selected warm solo MTP/target-only medians were 57.40/36.21 client tokens/s;
four simultaneous 128-token replies yielded 115.16/115.98/114.63 aggregate
tokens/s over three measured batches. Counts include reasoning and timing
includes whole HTTP/SSE consumption; one warmup was excluded. The original
four-request profile and its repeat measured medians of 114.23 and 116.10.
Six drafts and disabling copy mode did not demonstrate a repeatable short-decode
gain. Retain the original draft/copy policy and attribute the selected
improvement to the measured medium-prompt prefill region. Small samples, warm
kernel caches and one selected process limit uncertainty claims. Greedy
sample comparisons and concurrent references passed; they do not establish
BF16 equivalence or general accuracy for this quantized model.

The 114 GiB cgroup limit and equal memory-plus-swap limit remain unchanged.
Unified GPU memory is not fully charged to the cgroup, so host MemAvailable is
required for accounting. Four configured slots do not imply four full context
windows fit. Latest-image full-524k stress was not run; the earlier retrieval
retains its original image scope. Deployment restart and feature receipts are
recorded with the [GB10 deployments of October 2026](../../deploy/gb10/history/deployments-2026-10.md).

## Acceptance

Record complete requests, generated token IDs and the required intermediate
state oracle. Use the same accepted requests, prompt/context sizes, sampling
keys, cache lifetime and minimal instrumentation in both arms. A microbenchmark
supports investigation; adoption requires evidence in the affected complete
workload. Diagnostic or profiler timings do not establish serving superiority.

Compare balanced run orders and retain each region's distribution and
uncertainty. Evaluate throughput, first-token latency, decode latency, tails,
startup and resource peaks according to the region's ordered objective. Never
hide a required-path regression in an aggregate or subtract estimated overhead.
There is no minimum gain threshold. Keep a path only where repeated evidence
shows an improvement while all required semantics and budgets hold.

Four simultaneous requests are a separate region from serial generation.
Expert weights are shared, while KV state, scratch buffers and captured plans
consume additional memory. Compare natural capacity and the actual resulting
cache/copy traffic. A captured path that loses in four-request service is not
promoted in that region on the strength of a serial microbenchmark.

Record GPU allocated and reserved peaks, observed CPU/cgroup memory, swap,
OOM events, copy counters and teardown. A memory estimate is admission planning;
it does not replace observed whole-operation peaks. All accepted tasks must
retire before releasing the model, streams, graphs or borrowed file state.

## File and snapshot evidence

The POSIX descriptor owner uses a valid closed slot published before native
acquisition. See [descriptor ownership](../components/fd-ownership.md). Root's current native
qualification passed 15 primitive controls and 13 common-file/publisher controls
with zero skips. The consumer result binds the exact source and private binary;
it does not qualify a later installed wheel or another platform automatically.

Snapshot source controls exercise explicit initialized cache schemas, bounded
metadata, expected token prefixes, content identity, private copies and failure
retirement. Disk class strings cannot select executable code. Successful cleanup
preserves ordinary exception suppression, so malformed cache data can remain a
cache miss. Real cleanup failures remain operation failures with their original
primary error and secondary context.
Disk indexing, restoration, eviction, spilling and shutdown apply the same
failure classification. An outer recovery handler cannot convert failed
resource retirement into a successful cache miss.

FORMAT2's masked whole-file SHA detects accidental byte corruption. It is not
authentication of an attacker-controlled snapshot. Restore verifies bytes while
making its private copy. A bounded unchanged-file memo may suppress a redundant
write verification; it cannot suppress restore verification.

The complete-byte cost job measures 8, 64 and 256 MiB payloads with balanced
raw-copy and integrity-copy orders. Input generation and initial sealing are
reported separately. These inputs have observed warm cache state; the job makes
no cold-disk claim. Both arms consume complete bytes and include private-copy
retirement. Results describe byte-copy/hash cost, not model token throughput.
The recorded Linux run completed all 24 copies and three seals. Its independent
oracle binds generated bytes before sealing; it does not reuse the sealer's
digest algorithm as its expected result.

The real NumPy restore job uses a declared synthetic cache schema and F32, F16
and I32 words through the canonical capture, publisher, seal, registry and restore
code. It checks bitwise storage, metadata refusal before the loader, corruption,
selected-prefix binding and private-file retirement. It does not emulate MLX or
qualify built-in family cache layouts, lazy arrays, resumed model state or output
quality. Those require the corresponding runtime and model.
The recorded run passed five checks across three tensors, four schema refusals
and two actual array-loader calls. Its short duration produced no host polling
distribution. These are source-bound results; a later installed wheel must pass
its own current-source and native-library verification.

## Generated table and fault evidence

The generated table fixture passed actual Linux execution across four layouts
and 32 files totaling 702,569,794 bytes: eight PLE lifecycle controls, Python and
native C++ SSD gather oracles, and four matched IO comparisons with 16 records
each. Separate native fault controls passed for mapping, production prefetch,
Python SSD and native SSD ownership. These results establish their bounded
byte and lifetime contracts; they do not select an IO performance winner or
qualify full-model serving, an installed wheel, or Apple execution. The
per-worker file-reuse alternative remains an unselected task artifact. Its
correctly armed native fault control also passed: the injected close failure
retired its published owner without retrying or closing the replacement
descriptor. This proves the tested fault contract, not a performance win.

## Historical Flash Next generation evidence

The compact-cache comparison below used prefetch disabled in both arms. Its original image was
`sha256:afed8f340bba01d2333d2408faeb2daf9d3209c7411cc0a87482bccf7bed0387`;
the compact image was `sha256:fb20eb4c7c55018c93f889c1705bdc4b8d56a3dd2845f3dc4e509b45eedc5fdc`.
An alternating baseline/candidate/candidate/baseline comparison on the RTX PRO
2000 Blackwell used the pinned EXL3 checkpoint described in the
[system RAM expert recipe](../recipes/ram-experts.md), four slots, a 2,048-token
context, INT8 KV, and YaRN factor 2. Each region had 20 matched trials. Across
240 timed requests, all 64-token outputs matched the unchanged teacher exactly.

| Region | Baseline median tokens/s | Candidate median tokens/s | Paired geometric ratio |
| --- | ---: | ---: | ---: |
| Serial greedy | 8.09 | 11.64 | 1.439 |
| Serial greedy with MTP | 12.76 | 21.95 | 1.717 |
| Four simultaneous greedy requests, aggregate | 48.82 | 81.71 | 1.677 |

These rates include complete timed request execution; they are distinct from
decode-only rates. Observed first-token and emission-stall tails improved in
all three regions. Expert bytes copied per output token fell by 52.3%, 60.9%,
and 61.4%, respectively. Constructor time increased from 225–228 seconds to
280 seconds, a 52–55-second startup cost. The declared objective prioritizes
sustained serving throughput over startup while retaining the memory and
startup limits.

The observations are nested within four fresh processes, with only two starts
per arm. Their paired uncertainty is conditional on those observations; it is
not a population tail bound or a guarantee for other prompts. The candidate
was built from an intermediate source snapshot. Later builds require the
relevant source/runtime provenance and final installed API checks before
reusing this evidence.

A separate 82-generation run checked seven sampling policies, grammar and
log-probability outputs, four concurrent mixed-policy requests, mapped draft
heads, and exact draft confidence. It passed 83 scalar, 754 stream, 16 mapped,
and 280 draft-confidence comparisons, with 1,117 source-byte preservation
checks. The draft head used the model's actual 79,591-entry nonidentity map.
An earlier failure came from a test oracle that normalized concurrent rows one
at a time instead of preserving the production batched operation. The corrected
oracle kept exact bit comparisons and passed a fresh run; production arithmetic
was unchanged. These checks cover the declared INT8 region, not every optional
KV format or an unrelated model family.

## Current default-prefetch Flash Next reference

A separate completed qualification used normal Source06 image
`sha256:cf99e0cf0ab8007f0cfcad962c7df3aac8a845f743619fa9e3616239b8847a08`,
source UID `0b6aa865d82a70e5b2633e90c6ad3e8c7670579f45a078b235f904e81ca48c2e`
and wheel `80f1c23f390da93ead7a88928f3b19b0448508567c5e95464c7b9940d8c9842e`.
The same pinned EXL3 model ran with automatic compact expert caching,
configured context 2,048 with four slots, INT8 KV, YaRN-2, eager execution and full default
n-gram prefetch. MTP requests used depth 4 and confidence 0.5. Stock-policy
median complete generation rates were 11.74 tokens/s for serial greedy,
21.94 for one MTP request, and 82.39 aggregate across four concurrent MTP
requests. These are 20 warmed short-prompt trials from two stock-policy
starts per region, with 64 output tokens per request. They measure consumed
public `Engine.generate` work with synchronized GPU completion and callback
first-token/stall timings, not HTTP client performance.

All four starts, including the two private notification-alternative starts,
completed full prefetch, refused optional table pins, reproduced the original
64-token teacher for all 308 requests, and retired cleanly. The jobs held
the 56 decimal GB/no-swap RAM budget and 15,868,952,576-byte GPU grant;
observed sampled cgroup RAM and Torch allocated/reserved peaks were 46.595, 14.002 and
14.321 GB. The original notification policy remains selected in all three
regions. The guarded alternative's positive MTP estimate did not establish
repeatable superiority across process starts; this is an uncertain result,
not an equivalence or regression claim. The current reference does not imply
a gain over the historical comparison or qualify other policies,
HTTP serving, future images, general answer quality or sustained full-context
capacity. See the [README reference](measurement-archive.md#current-default-prefetch-reference)
for observed first-token and emission-stall summaries.

The current notification comparison is closed with the original policy retained. A separate full-request optional expert-arena comparison also retained the fixed expert-cache policy in serial, MTP and four-request workloads: it did not establish a repeatable improvement, and no successfully active arena loan was observed in the timed trials. The separate aggregate-room-clipping diagnostic completed 1,320 observations: one allocation success, 1,319 classified native OOM refusals, no aggregate precheck refusal and no positive strict-partial-room opportunity. Its formula selected the original requested size in every case, so clipping was inapplicable in this measured region and no arena-lending/clipping implementation is retained. No smaller arena was allocated. This single-process diagnostic does not identify the underlying refusal cause, hypothetical smaller-allocation success or other-region behavior, and it carries no throughput credit. These decisions do not change the current stock observations above.

The maintained source integrates the selected `rotorquant7` lookup decoder only within its existing controlled Blackwell/recorded-runtime, plain symmetric codec-4/head-256, one-request ordinary foreground, unconstrained/no-logprob greedy serial/MTP region, with no waiting/copy/background/owed-token/carry states. Native and composed source/image provenance passed; all 128 quality tokens and 1,352 ordered same-format score/state/attention/pending/confidence records matched exactly. Four balanced performance starts with 20 matched 64-token pairs per workload showed gains in both run-order halves. Only two starts per arm were measured, and independent two-process-contrast intervals include 1; selection does not assert population confidence or universal superiority. The [README controlled comparison](measurement-archive.md#controlled-rotorquant7-decoder-comparison) identifies the exact images, settings, medians and paired ratios. Full default-prefetch, concurrent requests, other formats/settings/hardware and BF16 quality remain outside this selection, and no new public flag is added. Frozen selected-source shipping audits, baked packaging and fresh API qualification are complete; the controlled performance comparison retains its original image and region scope.

## Completed installed-origin Linux CPU qualification

The normal verification image `sha256:aeef439e98eb2c885e5c131105e2d9b612410e81336d6fa63c36078eb6522b64`
used the same Source06 wheel `80f1c23f390da93ead7a88928f3b19b0448508567c5e95464c7b9940d8c9842e`,
Python 3.12 and pytest 8.4.2. A qualified read-only fixture supplied maintained tests/tools;
package and native-provider imports remained the normal installed copies. The qualified Source06 manifest
contained 387 modules. Its complete 386-path Linux inventory finished in 25 successful chunks:
6,369 cases, with 6,214 non-skipped passes, zero failures/errors, and 155 explicit skips.
The separate Apple-only module contains two off-target tests. Skips remain unrun for their targets;
source/fake CPU controls do not qualify GPU/model math, Apple or true two-GPU execution.

The combined result reuses 16 original successful chunks and eight corrected-fixture reruns,
then adds the final Dense EXL3 cleanup-fixture rerun. Each retains its actual source and fixture
identity; earlier failed receipts are preserved. Native UID-1000 checks verified all 1,033
qualified fixture files before and after the final rerun. This closes the scoped Linux CPU lane;
current baseline model generation and CLI/API results are recorded separately. The selected Rotor7 decoder and new maintained native GPU test are not blanket-certified by this earlier CPU snapshot; their native/model evidence and completed frozen shipping-image/packaging qualification are separate.
See [verification and development](../fork-reference.md#verification-and-development).

## Completed current installed CLI/API qualification

The ordinary installed PID-1 CLI and HTTP server in the normal Source06 `cf99…` image above
completed seven functional groups. The configuration used full default n-gram prefetch,
automatic expert caching, four slots, context 2,048, INT8 K/V, YaRN-2, eager execution,
BF16 prompts and MTP-4/confidence 0.5. Its positive limits were five unfinished requests
and 32 HTTP connections, rather than new defaults.

Repeated serial/drafted token-ID and exact log-probability results, the legacy endpoint,
xgrammar `TFOK` followed by actual EOS, a 16-token `ignore_eos` length result, and invalid
requests refused as JSON400 before SSE passed. Four occupied lanes and a FIFO fifth request
were observed; a sixth streaming POST received JSON503 before SSE with the original owners
preserved. Cancellation admitted the queued request and recovery completed. Final request ownership
was zero; the live engine was idle with no running jobs or active streams. The health socket still counted toward HTTP ownership.
SIGINT returned zero; the server/client/container retired cleanly. The `ignore_eos` case
does not prove suppression of an unobserved EOS.

The 360.63-second whole operation included startup and first native compilation. Sampled
cgroup RAM peaked at 47.386 GB within 56 GB with no swap. This is the completed current
baseline API gate, not an API throughput/tail comparison, all-format/model quality proof
or 524k-context qualification. Future changed code/images require their relevant source,
model/API and resource qualification. See the [README API qualification](measurement-archive.md#earlier-installed-cliapi-qualification).

The final frozen-source shipping gates are also complete for commit `07f4294306aba4cc6e1851b9c774fbf89d234900`, runtime UID `e7a15d7331560e25bc31bcd5caedf27c6c81c7dbc6d19b2f74d281c78534daba`: serving image `sha256:b091954b6556a540123d2872d30fe86905344f4b24a6ff47e8361269916f7117`, verification image `sha256:46f16ad6498378a3d9a186dcbfc671c1459e86765a2ee21b950291517968455f`, and shared wheel `4d79339aa56286d6d5863e1d37c6584abacb79938ca97c75386649f62f32fbd2`. Both normal Python 3.12 installed native/source audits passed 15 controls without skips. The separate baked CPU24 packaging batch passed 343 cases, with eight explicit skips, over 16 modules as UID 1000 without a checkout mount; genuine CHANGELOG/update/public-permissions checks passed. These counts do not replace or extend the historical Source06 full CPU snapshot.

The initial same-serving-image GPU probe reported 15,868,952,576 free bytes/16,584,343,552 total and zero Torch allocated/reserved bytes, not loaded-model occupancy. Fresh ordinary installed PID-1 CLI/API qualification then passed all seven functional groups under the same recorded INT8/default-prefetch/four-slot/context-2048/YaRN-2/auto-expert settings and test caps 5/32, with FIFO/pre-SSE refusals/cancel recovery/zero final logical owners/SIGINT zero and clean process/container retirement. Its 359.99 s includes startup/warmup/first request compilation; 349 running samples observed a cgroup peak of 46.036 GB under 56 decimal GB/no swap with no sampled swap/OOM event, ending before final retirement. No new throughput/tail/full-context/all-codec/quality conclusion follows. This final documentation-only result update leaves qualified runtime code unchanged; frozen artifact IDs are not aliases for later HEADs or rebuilds. See [the shipping results](measurement-archive.md#frozen-source-shipping-qualification).

## Final release checks

The service-limit inventory in this section records the earlier Linux and MLX
integration checkpoint. See the [current Linux configuration](../fork-reference.md#service-generation-and-admission)
for the maintained serving flags.

Serving can optionally bound CPU request ownership with three positive integer
flags. Their default is unset, preserving the existing admission and dispatch.
These controls change capacity policy; they do not alter model arithmetic or
discard generated tokens.

- `--max-http-connections` caps retained HTTP handler/socket owners. At capacity,
  the server pauses acceptance and leaves unaccepted connections in the existing
  listen backlog of 128. Completed owners wake acceptance; shutdown wakes a
  saturated wait. Idle keepalive and monitoring connections count toward this
  cap, so allow room for health and metrics clients as well as generation.
- `--max-pending-requests` caps unfinished logical generation requests, including
  queued, running, and canceled work whose engine ownership has not retired.
  Background continuations and replay retain their request's admission. A new
  request at capacity receives HTTP 503 before SSE begins. Configured streaming
  replies open their headers after admission, when output or completion is known.
- `--max-engine-calls` caps queued or running calls on the MLX engine thread,
  including calls whose waiting caller timed out. A timeout does not release a
  callback still owned by the engine. Unsupported backends refuse this flag.

Choose counts for the deployment's request sizes and RAM budget; model slot
count does not determine an HTTP worker or waiting-request cap. `/health`
reports configured limits and their owned counts under `admission`. `/metrics`
reports HTTP connection ownership and configured request/RPC limit gauges.
Source controls exercise real owned sockets and threads, including saturation,
retirement, shutdown, and pre-SSE refusal. Installed runtime and complete model
generation checks remain separate release gates. On Linux, a reused HTTP
connection enables TCP_NODELAY once; its first operation retains the stock socket
setting. Paired complete `/v1/models` requests on `.250` reduced reused-connection
medians from 40.8–41.1 ms to 0.25–0.52 ms across both codecs, with 20 balanced pairs
per region and equal complete responses. Fresh-connection effects remained within
measurement uncertainty; other platforms retain stock parsing. These measurements
cover HTTP metadata handling and do not establish LLM generation speeds.

Final release requires current installed source/wheel/native provenance,
affected model and API generations, cancellation/shutdown/resource checks,
controlled performance comparisons, and a post-change bottleneck review.
Linux native file composition does not qualify Apple execution. Record unavailable
hardware gates explicitly; source controls and substituted runtimes are not
runtime passes. Retain rejected candidates and failed controls with their exact
inputs until final reconciliation establishes which evidence remains applicable.


DSpark C19 target-graph execution improved three quiet single-client512-token
requests from C18's26.86/28.10/27.23 to 43.16/45.19/44.27 decode tokens/s on the
same 8×V100/depth3/confidence0 settings. All benchmark choices and 9+12live
cases matched; actual target replay hits and DSpark counters were observed.
This is experimental evidence, not a qualified backend promotion: the separate
389-step numerical failure still requires expert and attention math repair.
Proposal-body GPU capture has passed three bounded component cases; common
graph-owner, TP and actual-checkpoint validation are pending. Retain both stock
MTP and DSpark and compare their real accepted-token latency; see the
[full validation record](v100-flashnext-validation.md).

C20's full-block greedy DSpark proposal graph increased the same three
512-token screens to 58.12/60.74/59.93 decode tokens/s, with unchanged acceptance
and complete output IDs/messages, one readback per captured proposal, and 9+12
live cases passed. It keeps C19 target arithmetic, so the broader 389-step
numerical failure remains a promotion blocker. DSpark method selection and
shared engine/State/graph ownership are now maintained; optimized defaults are
still pending numerical qualification.


C21 repaired-target quality passed the unchanged 325/389 teacher suites
independently: KL0/PPL1/top1all and KL0.0000254874/PPL1.00004297/top1all.
Actual native attention was observed at6k contexts. The remaining measured
long-case variation is recorded explicitly; this is not universal byte identity.
The optimized profile is now a normal engine selection through
`PROVIDERONE_SM70_PROFILE`, with reference default, pinned TP8 geometry and
65–8192 native attention scope/original Torch fallback. Live/API/performance
selection and the separate expert-parallel full-model comparison remain pending.

C22 integrated serving repairs passed2679CPU/338GPU checks and actualTP8
DSpark six-client R24 identity, 9 serial/draft pairs, 12 baselines, streaming,
cancellation and prefix recovery. Its capped attention scratch changes
allocation/validation only; target arithmetic remains the C21-qualified code.
Full-context physical allocation and quiet method/depth performance are pending;
see the [current validation](v100-flashnext-validation.md#c22-serving-and-capacity-closeout).

C22 finite closeouts are complete through actual full-window MTP acceptance:
three 262144-token windows, all eight ranks materialized, full R12 concurrency/
SSE/cancel/prefix and 9+12live checks PASS. Best measured stockMTPdepth3
single-client128-input/512-output decode 52.86/53.29/58.93 tokens/s; DSpark remains
selectable (best depth3 in 2/3/7 screen). NativeR32/component+R24serving PASS;
EPfull714 quality FAIL/unselected; TP4graph-budget trial unqualified/closed.
The plain shipping service is healthy on port 8000: same 607runtimehashes,
all 4 benchmark outputs+3concurrent complete responses exact. Quiet 128-input/
512-output decode 54.04/54.42/59.78 tokens/s. All four closeouts complete;
100single-request tokens/s remains unmet and optimization pauses as agreed.

## Private Q8 window preparation

`owned_q8_window_prepare` is a strict boolean preparation field, default false;
true requires an explicit numerical trial with uncaptured RN, ATen or Flash
owner attention. Each non-prefill role prepares its own immutable decode/MTP
capability before State admission. Only original floor-Q8 key/value codecs,
three local query heads, D256, rows1–256 and issued position/coordinate profiles
are admitted. An unavailable explicit request fails cold. This operation-owned
choice does not select the global native family. Existing prefill, graph
policies, single-row selection and `_prepare_reference` remain available.

The candidate reuses the single-row CUDA kernel in row order/current stream,
with contiguous views and no per-row data copy or new GPU workspace. It makes
N native dispatches for N rows, rather than introducing a fused multirow kernel.
The binding's layer domain expands from nonnegative target layers to include
exactly MTP `-1`, preserving `-2` as the unset error sentinel and rejecting lower
values. CUDA math, generation/page guards and ABI remain unchanged, but the
changed binding requires a new native source/build identity and actual target
execution; historical binaries do not prove the new admission contract.

The raw-IK guard runs once per window. Query/IQ version publication occurs once
per window; sticky status has 20 reference publications (eight guards and two
quantizer status pairs), independent of row count. Two come from the retained
raw-IK guard and 18 are published after native dispatches. Each cache tensor
advances once per owned page span, including page-boundary crossings, rather
than once per native launch. Foreign pages still compute Q/IQ and input/status
validation. Full-window disjointness excludes cross-row aliases before any
launch. Unsupported autograd/inference contexts retain the original fallback.

Target uses `state.kc`/`state.pos`; MTP uses `mtp_kc`/`mtp_len`. Both retain the
incumbent compact append/pool once per window and generation tuple; MTP also
retains prepare_commit/publish_commit once. The operation does not advance
State.pos or mtp_len; target tentative length becomes pos+rows. Existing caller
commit/rollback owns accepted-prefix and generation transitions. Capability
receipts identify role, maximum rows and one-row dispatch geometry; they remain
cold selection evidence, never actual invocation or performance evidence.
The existing single-row model witness rejects this distinct window profile;
its retained single-row oracle is not represented as new-window validation.

Focused CPU tests check row views/counts, reference-derived publication deltas,
transaction ordering, explicit cold rejection and fallback boundaries. Native
oracles additionally cover exact output/cache/status bytes and versions across
owned/foreign/page-crossing target and real negative-layer MTP windows, adverse
operands, generation poisoning, and rejection below -1. Those native tests,
new owned build, full 24/MTP4 functional/conditional quality and matched
unprofiled prefill/decode/tail measurements are pending. Kernel-count reduction
is motivation, not a causal speedup or adoption result; budgets, full context,
capacity, floor and workspace are unchanged.

### One-launch Q8 grid candidate

With `owned_q8_window_prepare: true`, the optional versioned selector
`owned_q8_window_dispatch: grid-v1` selects one native two-dimensional launch
for the whole window. The omitted selector and explicit `leaf-loop-v1` normalize
to the previous preparation identity and keep the N-launch loop candidate.
Any selector without the window flag, or an unknown selector, fails cold.
The selected module must expose the new native entry before residency is
committed. This does not extend prefill or change a default numerical profile.

The native binding shares validation between its old single-row entry and the
new window entry. The old entry still requires N=1; the new entry admits only
N1–256 and requires the entire logical span to fit before launch. Full-window
contiguous input/output/control storage and alias checks remain shipping checks.
Grid X selects the original query/key/value/index-query head; grid Y selects a
row. Only P/coordinate/Q/IQ pointers and logical start advance by that row.
The leaf normalization, rotary, Half rounding, Hadamard and original floor-Q8
arithmetic remain one shared source body. Every row uses the same layer ID,
including MTP -1, so commutative sticky error flags and compare-exchange of the
same first-error layer introduce no row-order selection. A native build and
sensitive exact-byte oracles are still required; shared source is not a
cross-compiler bit-identity or performance result.

The original Y1 launch performs no collision scan. For larger windows every
CTA's thread 0 checks its validated physical destination's preimage in each
active logical page. It considers only 0<=page_offset<=destination before
subtraction; page and logical arithmetic use bounded int64 values. If a forged
page table maps another active logical row to that destination, all CTAs of
both colliding rows poison32 and return before writing Q/IQ or cache data.
The predicate is read-only and symmetric; it needs no inter-CTA wait, prepass
or GPU workspace. At N<=256 this inspects at most 3 pages for the actual 128-token
page geometry (at most 65 under the native 4-token minimum), including partial
last pages. Foreign pages retain input/status/Q/IQ work and mask only cache
stores. The same-stream caller lease keeps the table and generation metadata
stable throughout. The guard remains enabled during measurements.

Raw IK, compact append/pool/commit and manual publication counters remain once
per window, independent of dispatch geometry. The cold receipt identifies the
actual role and one dispatch/window for grid; it explicitly supplies no
invocation or P3 evidence. Whole-model Q8 selection cannot be inferred from
that receipt alone.

The maintained native gate retains all 52 leaf-loop/single-row cases and adds
grid/reference exact bytes and versions, explicit loop-versus-grid changed-input
nondefault-stream comparison, sticky first-error preservation, invalid range
and cross-row alias rejection, stale generations, extreme/invalid offsets,
and symmetric exact/partial-page collision containment. These native cases,
the new owned build, installed full 24/MTP4 functional/conditional quality and
matched unprofiled end-to-end comparisons are pending. Neither fewer launches
nor shared leaf source selects a winner or justifies dropping the loop candidate.

## Private numerical teacher v3 intermediate protocol

`tools/v100_numerical_teacher.py` selects exactly three boolean preparation
axes: `native_family`, `prepared_linears`, and `owned_q8_window_prepare`. Their
eight combinations retain the expert 21 selector. Old v1/v2 expert contracts
remain closed. The control has every numerical axis disabled and the incumbent
expert selector. Candidate replay consumes its complete positively retired
reference, forced tokens, raw full-vocabulary vectors, original model/frontend,
source/image and NUMA/CAP40 closure. Each side names its own exact manifest;
no manifest SHA or numerical identity is aliased to the control.

The same Host/Driver, Engine, forced-token frame writer and F64 metric reader
own the work. Before teacher hooks install, genuine retained native, prepared
projection and Q8 role capabilities must match the trial. Startup receipts bind
the actual numerical registration and raw canonical retention fingerprint input;
closed kernel-VMA records retain native providers. Comparisons require the
same immutable source/image, arithmetic outside the explicit selections,
full-context retention and raw complete vectors. Capability binding is not an
invocation counter. Raw changed resource/capability records remain evidence.

The intermediate execution region is one active NONE request, P256 prefill,
E24 target buffers, R32 expert preparation and 24 resident 262,144-row windows.
The protocol's MAX64 frame bound is unchanged. It does **not** exercise C8
MTP4 target verification, MTP proposals, graph replay or the generated trajectory
of a speculative request. The separate v4 source protocol below owns that required capture region; actual native execution remains pending.
Synthetic repeated prompts are diagnostic inputs, not a held-out quality corpus.
Conditional KL/NLL/PPL are measurements, without a chosen error tolerance or
model-quality acceptance rule.

CPU checks use the matching installed application/SDK and genuine FD extension,
with the changed pure retention fingerprint helper mounted read-only when the
image predates this source. Run in separate fresh processes as required by the
existing teacher controls:

```bash
/opt/venv/bin/python -B -m pytest --noconftest -c /dev/null \
  --rootdir=/source -o pythonpath=/source -p no:cacheprovider -q \
  /source/tests/test_v100_numerical_teacher.py \
  /source/tests/test_v100_prepared_teacher_numa.py \
  /source/tests/test_v100_prepared_teacher_comparison.py
```

This is CPU protocol and metric validation only. Fresh matching-image CAP40
capture/admission, full teacher execution, complete native/content/CLI retirement,
actual capacity and numerical quality remain required before deployment claims.


## Private C8/MTP4 forced-window teacher v4

`tools/v100_target_window_teacher.py` and its sharded evidence reader extend the
existing Host/Driver/Engine/NUMA/CAP40 owners. The older expert 21 and C1 schemas
remain closed. The v4 region retains all 24 native 262144-token Q8 windows, P256
prefill, E120 target/MTP buffers, TP8/ETP4 and the pinned shared-Q8 MTP companion.
The same three numerical axes and 21 expert selectors remain explicit. It does
not select a dataset, error tolerance, quality acceptance rule or performance
winner.

The SHA-bound plan contains eight explicit prompt/gold sequences (at most 128
outputs each), per-window widths 1..5 and keep paths, model/frontend/profile
identities, confidence and the diagnostic proposal policy. All eight requests
admit before prompt work begins. Their sampler still runs: raw original target
choices and MTP choices/confidence values are recorded. Diagnostic gold tokens
then drive target acceptance, MTP refresh and every proposal-step input. A
separately labelled continuation decision exhausts the production reply/context/
row cap at requested depth4. Counterfactual acceptance is computed against the
forced proposals/prefix, not represented as the normal generated trajectory.
Ordinary serving methods and confidence remain unchanged outside this operation.

Before each compute, the observer checks actual host-staged IDs and text/cache
coordinates against the immutable plan. MTP checks also read the staged device
IDs and validate the existing coordinate owner's actual issued frame before
comparing all text coordinate rows. Focused source CPU controls exercise the
production serial and batched draft loops with deliberately wrong low-probability
original samples, plus actual eight-State MTP staging and rejected input, device-ID
and coordinate drift. These retain the full 248320 vocabulary contract and do not
establish GPU execution. Every target row retains case/absolute
position, input/gold token, window and packed row, slot/generation and method
metadata. The existing bounded Float32 NPY writer owns vectors. A dedicated
993280-byte per-rank gather destination is charged before original capacity
admission; live target rows are never borrowed for it. GPU copy consumers retire
before the CPU vector is reused. Each vector is fsynced, hashed and closed before
its reference publishes.

Partial keeps deliberately preserve overlapping and uncommitted target rows.
The 128-token/keep1 maximum is 5008 vectors, about 4.97GB of raw payload, plus
explicit bounded metadata. Summaries own sharded window/MTP-stage/MTP-pick
indices. Readers open and retire one file at a time; comparisons retain at most
three Float32 vocabulary vectors. Frame, metadata, disk and time grants are
explicit. Exhaustion, incomplete rows, changed generations, missing native/PID
proof or uncertain retirement fails the operation rather than dropping data.

Corpus NLL/PPL uses the predeclared first observation of each unique
`(case_id,absolute_position,gold_token)`. A separate all-window-row metric retains
all overlaps, including prefill singleton rows; these are dependent rollback/
row-shape observations, not independent corpus samples. Per-window metric shards
retain both physical layouts and original samples. Synthetic repeated prompts
remain diagnostic inputs, not held-out assistant-quality evidence.

Graph coverage uses the genuine exact-graph owner's per-call serving counters,
actual participant/row shapes and positive retirement. C1 graph hits do not
satisfy C8 coverage. PAID10 lacks the required C8 keys; the v4 manifest must name
legal eight-participant target/MTP keys and prove their actual fit/replay without
borrowing the device floor, service workspace or context capacity. Configured
maximum depth4, actual cap/chain execution, original confidence values and MTP
head accuracy are separate facts. Target-logit KL/NLL/PPL does not qualify the
MTP head, free generation or normal acceptance.

Run source CPU controls inside the matching installed SDK/application with
genuine FD ownership; when testing source newer than the image, mount only the
explicit changed owned Python helpers read-only and label the result as source
protocol evidence. A built installed matching image is required for native use.
Use disk-backed test scratch with an explicit grant for the full-vocabulary
fixtures; the small default container `/tmp` is insufficient. The broader
qualifier controls require `pythonpath=/source/tests /source`, as documented
above. CPU fixtures are never native, model-quality or throughput evidence.

Actual capture requires a fresh matching source/image CAP40 layer and role
capture, both mandatory mapped providers, complete CPU Host/Driver admission,
D13 review, the exact operation gate and an exclusive eight-GPU lease. Old
Source22/preboot authority is not authority for this protocol. Complete native
capacity, forced-corpus metrics and candidate selection remain unrun until those
gates complete.


### Versioned C8 preparation investigation contract

`preparation_contract: source30-rn12-candidates-v1` is an explicit extension on
both the operation and its client. Omitting it preserves the original closed
v4 preparation validation, three numerical booleans and 21 expert selectors.
The extension retains RN12, uncaptured inner attention, TP8, all 24 native
windows, P256/E120 and the separate outer ExactStateGraphs owner. Its canonical
observed-demand catalogue uses the actual24-State, 120-row,depth4 envelope;
configured keys and evidence hashes do not establish capture, replay or fit.

The finite options cover prepared serial routing, row sampling scratch, int64
coordinate staging, the pinned descriptor ring and Q8 grid dispatch, plus the
existing native-family/M32/Q8 axes, target-eager HC, GDN Value8 and supported
cuBLAS/cuBLASLt/CUTLASS dense roles. Prepared M32 only composes with vendor
prefill. Transport contract labels state the intended arithmetic contract;
they do not certify bit identity or quality. Vendor and other numerical choices
remain distinct numerical trials. The actual runtime owner parser and numerical
selection must match the source-bound profile and issued registration.
The extension requires a newly canonicalized manifest from the actual runtime
`parse_preparation` result, including explicit owner defaults and sorted graph
keys. Preserve any deployed raw manifest as provenance and bind the new manifest
SHA in both plan and operation; the raw Source30 profile omits `row_buckets`
and is not silently accepted as canonical DATA.

Paired comparison preserves raw profiles, retention payloads, source identities,
provider VMAs and paid resources in both positive owners. Only declared finite
preparation differences are excluded when checking unrelated invariants; changed
axes are reported explicitly. Unknown fields and unrelated catalogue, geometry
or retention changes fail. Flash/BitBLAS external bundles are excluded: campaign
staging is not a closed teacher asset/lifetime authority. ATen/Flash numerical
families require their own explicit contract rather than a transport toggle.
Native, installed-image and actual quality gates remain separate.


### CAP40 effective stack bound

The first Source32 reference pilot failed before model workers, HTTP POSTs or
raw vectors because its client required effective soft and hard stack limits
to equal the64MiB admission. An actual same-image/file-capability CPU probe found
8MiB soft, 64MiB hard and Python's default thread-stack policy before and after
runtime imports. The client now requires a finite positive effective soft limit
at most the unchanged64MiB hard limit and the default thread policy. Host DATA
still declares64MiB soft/hard and pays64MiB for each of eight HTTP owners.
This corrects an upper-bound check; it changes no model math, precision,
forcing, vocabulary, scheduling or required output. The failed pilot remains
failed, with no valid baseline/completion or quality result.

The Source37 C8 capacity consumer increment adds an explicit versioned contract
without changing application code, graph pools, numerical providers or precision.
Legacy records remain legacy; an undeclared or arbitrary zero floor cannot
become a full-window proof. The new projection retains measured rank, graph and
private-pool fields, while paired retention comparison includes only validated
unchanged capacity/recovery promises. Focused CPU contract and preserved legacy/reader controls pass on genuine Source37
SDK/application origins without an application overlay. Native/model capacity and
quality remain unrun; no physical capacity or performance result is inferred.

## Generic native Host CPU and memory-node allowance

The existing `providerone.native-contract-host-v1` resources may include both
`cpuset_cpus` and `cpuset_mems`, using sorted distinct integer ID lists (1–4,096
IDs each, nonnegative signed-64-bit range). The pair is optional; a partial pair,
invalid values, or an attempt to override the prepared model's sealed `numa`
plan fails before Docker effects. The same Host create/inspect admission owns
these masks for generic CPU and CUDA routes. Docker must admit the actual host
CPU/node IDs; this software contract does not claim arbitrary hardware support
or per-tensor placement. Source controls cover malformed masks, command binding,
inspect mismatches and unchanged default/model behavior. Actual component GPU
execution remains a separate gate with its own immutable image and authorization.

The teacher setup failure path now uses the existing atomic diagnostic publisher
before fatal TP notification. A retained Source37 C36 fixture reproduces the
requested-versus-captured ordering mismatch: membership is unordered, while
per-key accounting remains tied to the actual capture order and byte chain.
Duplicate/missing keys and reordered accounting remain failures. The historical
first exception is unknown; this source correction does not authorize a retry.

The shared content projection corrects the C8 consumer assumption that every
rank owns a local issued authority. The supported same-host protocol hashes on
rank zero, broadcasts verified content, and checks every rank's opened identities.
The immutable projection preserves that ownership split, checks current binding
identity/generation and input lifetime, and refuses closed or poisoned state.
Its bounded old/new retention forecast is included in ordinary host workspace
before admission; no new collective, hash pass or materialized memory credit is
introduced. Actual Source37 failure journals remain unchanged; their nullable
unused diagnostic ledger fields are not the live integer-only ledger.

A tool-only shared-content reader correction rejects boolean-as-integer
provenance and validates the complete producer registration shape. The reviewed
application source is unchanged; this guard does not require another image.

Source40 reached all eight typed full-window/shared-content setups, C36 capture,
NUMA ready and the listening server, then failed before POST on a reader
assumption. OwnerPreparation reports zero bucket-graph rows for its explicitly
uncaptured graph family; that field does not describe MultiDecoder step graphs.
The corrected tool reader keeps the separate typed E120/C36 proof and validates
every remaining service/registration predicate against portable actual captured
HTTP fields. No app change, row truncation or missing graph check is introduced.

C8 client lifecycle: the actual bounded immutable-file reader now accepts the
cooperative control used by admission and final completion reads, checking before
and after the bounded storage read. In-flight storage reads remain cooperative,
not forcibly interruptible. Main admission failures become visible to the cohort
supervisor before draining accepted HTTP callbacks. The retained Source40 r2
admission failure remains failed; a new tool/DATA review and Root GPU authority
are required for another model attempt.

C8 admission publication uses the existing bounded JSON writer in an exclusively
owned staging directory, closes and syncs that payload, then links it atomically
to the final receipt without replacement and syncs the parent directory. Cleanup
preserves primary and retirement failures. The link shares the same payload
blocks; no second JSON payload is retained. A paused real-writer control checks
that the client-visible final path remains absent until the record is complete.
Historical failed model attempts and partial files remain unchanged.

C8 FIFO liveness separates cold-prefill eligibility from forced-decode eligibility.
The original decoder predicate remains authoritative for each phase. Before all
eight admissions no prompt work runs; filling prompts then retain original FIFO
readiness. Joined streams stay blocked while any peer fills and inside the final
prefill transaction. Between rounds the complete cohort advertises readiness so
the next teacher boundary can prepare all eight forced windows. Scheduler and
MultiDecoder algorithms, graph policies and numerical contracts are unchanged.

C8 teardown uses its actual target-window observer rather than the legacy frame
observer. Capture completeness requires the exact planned eight case IDs, all
rounds and frames, and no recorded capture failure. The native/source/SDK
observer runs after actual resource fences but before outer close marks the
engine and teacher closed. Required graph replay coverage, positive retirement
and primary/cleanup transport remain enforced. The failed r4 run retained all
prefill/window data but is not a complete baseline or quality result.

### Source40 completed forced-prefix pair

The fresh r5 reference and candidate both completed on application source
`991c0282`, purpose image `8e9d2a5b`, and tool source `e3d82e0e`. Both retained
24 Q8 windows at 262,144 logical positions plus the speculative tail, TP8/ETP4,
MTP depth4 and the C36 catalogue. Eight active requests used 256-token prompts
and 16 forced continuation positions each. The reference disabled native-family,
prepared-M32 and owned-Q8 preparation; the candidate enabled those declared
preparation changes. Both kept incumbent GU, ProviderOne down and ProviderOne
prefill. This pair does not select among the other expert/backend combinations.

Both owning CLIs and containers exited zero, with all eight closed, nonfailed
worker summaries, native/provider postchecks and 24 NUMA receipts. Source/seal
holds, container removal and unchanged GPU health completed positively. The
canonical CPU comparison streamed all 528 full-vocabulary Float32 vectors and 128
unique gold positions: all target vectors matched as UInt32 bits, top1 agreement
was 1, KL and NLL delta were 0. On that small repository-document continuation
corpus, both arms had mean NLL3.8534560981935453 and perplexity 47.155756853146215.
These are forced-prefix diagnostic measurements, not held-out accuracy or
populated maximum-history qualification.

The 400 original MTP token observations also matched, but all 400 recorded
probabilities differed in binary64. Mean absolute probability delta was
0.001381911440091322 and maximum was 0.11561892707657417. No recorded pair
crossed the configured 0.7 confidence boundary; forced continuation nevertheless
does not establish ordinary proposal trajectories, acceptance rates or MTP-head
equivalence. Source/axis and MTP-head investigation remains required before
unforced quality or performance acceptance. The CPU comparison stayed within
its 4 GiB hard limit without OOM; its actual peak was not captured. No matched
token/s result or candidate adoption follows from this diagnostic pair.
