# Merging and retiring 606 branches, November 2026

Which work of old branches went into `python-0.6` (items C01 to C08 and the GLM protocol), what stayed out, and the checks on
V100s and CPU. Outcome: the selected changes were merged and the 606 branches deleted from the remote after a verified backup. C06
was not adopted in this step ([its later component run](v100-adaptive-validation.md)). The open items Q03, Q05, Q06 and Q-GLM:
outcome not recorded here. How to contribute today: [CONTRIBUTING](../../CONTRIBUTING.md).

The consolidation starts from `python-0.6` at
`66b86f7e71d462f1eb63db8fd833966ee6790739`, preserving the eight commits after
the review's `105c152dc641335ef390678978c1f1356667bde8` snapshot. In particular,
leader-first TP shutdown, paid reference-query packing, normalization evidence
and private grouped/reference-arithmetic trials remain intact.

The target then advanced to
`0b31aed59cfbf65e023b12bd8c7914c88e50a31f`. Its prepared-feature execution and
retirement receipt tool, tests and documentation are retained as the publication
base; the final source checks include that caller of the publisher helper.

## Source integration

| Candidate | Source donor and selected scope | Qualification boundary |
| --- | --- | --- |
| C01 | `33578d83ea35d96b074674604da238ead2d01691`: final benchmark-output helper and its complete independent failure controls | Report stream/FD/path ownership and error publication only; no numerical or performance policy change. |
| C02 | `f80c4f87c662085a32e2737835b981011df5abf0`: raw string/nonblank new tool-definition names and focused endpoint controls | Existing tool output/replay, supported names and shared reserved-template-kwargs refusal remain intact. |
| C03 | `7459b4af3f516e8977d71dd6fb5dfa592e69b17f` / `d339fe707035c71a3dcf2d76e5e37654fe4b2a27`: native 32 wrapper eligibility and raw-copy mutation publication | Source correctness repair only; unchanged eligible CUDA math, f76 M32 reuse and default reference selection. Direct/prepared calls have their own contracts. Actual SM70/installed/model/capture and private-selector wrapper-cost checks remain pending. |
| C04 | `d3314e2ffdea1a3eac888f61873c53c0dc8ebdec`: reserved claims snapshot only during shutdown | Lifecycle controls cover the source change. No matched serving speedup or deployment qualification is claimed. |
| C05 | `c9284c500dd9c983a9673f42ad6061ef190dc591`: retained host-word view in the existing explicitly prepared native owner, with ndarray/base-Tensor metadata accounting | Same pinned payload, device copy, stream/event and retirement frontiers. Ordinary reference owners do not stage native descriptors. Actual DMA/SM70/installed/model/physical resource and performance qualification remains pending. Python header sizes do not bound native allocator or RSS overhead. |
| C07 | `80f2402d9dc89a0eb428a87aecb99167b7e4f1ca` then `a5fd784f35f64d2ebe8fa3933c65b1ad9f97068d`: separate finite projection fixture, generator/provenance and CLI/CPU controls | Original full-range corpus and known overflow evidence remain intact. K2560/K80 fixture bounds do not qualify other widths, native kernels or models. |
| C08 | `add6042394c2279a1d4f5f38eadc3ad4c242d897`: current optional cache publication/accounting failure invariant | Current insert-all/trim LRU ordering, key/renderer authority, borrowed hits and oversized-entry refusal remain intact. No early scoring-refusal policy is imported. |
| GLM protocol | Current CUDA wrapper delegates encoding and render options; CUDA and HF/Mac share the provenance-aware thinking-off transform | Caller literals, control/renderer/codec authority, UTF8 ceiling and preallocation credit are preserved. The transform builds one final prompt and funds old/new logical and media views plus per-run metadata. No device math or plain-string helper policy changes. |

Historical source branches also contain old profiles, loading/GDN/graph trials,
resource formulas and benchmark stacks. None is selected by association with
these narrow donors. The final publisher pair is used; its intermediate WIP is
excluded. No complete branch merge is performed.

## Qualification candidates

C03 is integrated as a host dispatch/mutation correctness repair. Its normal
reference and WMMA branches do not execute the new native 32 predicate. Native 32
requires an explicit existing private selector; publication uses PyTorch's
documented version API without extra GPU payload work. This does not select or
qualify that private trial. Native/graph/model checks remain pending, including
the 14 added GPU cases, rather than being inferred from CPU controls.

C05 implements the existing explicitly prepared owner component without selecting
that private native-attention trial. Host int64 words fill the same mirror after
the prior upload fence and before the same device copy. The retained view and
its base stay owned through the same positive retirement frontier. Its native,
physical-resource, installed/model and performance checks remain open.

C06's contiguous Tail/Pool preparation remains in a separate qualification patch.
It would replace GPU preparation in ordinary serving and needs actual-target
numerical, lifetime/resource and matched model/performance evidence before
adoption. Current query packing and reference arithmetic graph work are preserved
by the proposed patch. No old profile ladder, extra serving stack or default is
added by these source implementations.

The other research and diagnostic families remain recoverable historical work.
Opening a study requires its current bottleneck/contract justification and
fresh qualification; preserving it is not a production selection.

## Validation and branch retirement

The local controls use CPython 3.12, official Torch `2.14.1+cpu`, NumPy `2.2.6`,
pytest `9.0.2`, Triton `3.8.0` for imports, and the unchanged project-owned CPU
FD extension built from this source with GCC. This is a substitute host
environment, not the owned Torch/CUDA12.9/SM70 image. Native, installed-image,
actual-model and matched performance checks remain separate requirements.

The final combined 29-module CPU batch passes 1,338 tests and 9 subtests, with
three declared skips: one unavailable real GLM checkpoint and two optional
torchvision processor cases. It includes current prepared-feature receipts and
194 deployment/permission controls. Focused Dense controls pass 168 tests;
descriptor and prepared-owner controls pass 92, with 54 caller controls. The
shared GLM protocol batch passes 538 tests with the same three skips.

The actual GLM wrapper encoding gap and shared thinking-off caller-text mutation
are corrected. Resource probes retain the original failing case and confirm the
new cardinality-derived grant covers the tested Python object peaks; they do
not establish native allocator/RSS or serving performance bounds. The constructor
fixture uses the real empty host-qualification default and current 11-field
agreement schema, retaining all capacity/error assertions; all 124 tests pass.
The zero-byte stop fixture accepts the actual gated-callback protocol and retains
its output/precommit assertions. Historical failures remain in the evidence.

New tests and prompt helpers pass Ruff; unchanged source advisories retain their
baseline dispositions. Cleanup and policy reviews have no outstanding source
finding. CUDA-only collection skips cleanly on the CPU substitute; mandatory
actual-target tests must execute on the owned SM70 image before qualification.

The earlier consolidation record reports that all 607 original branch refs and
their Git object closure were bundled before source integration, and an
independent bare restore matched all 607 refs with strict integrity checks.
The recorded bundle's
SHA256 is
`8bc5d09a5e23bbc50f861d8ffc3bbedfb60cf60cf419adf16ff95198bb5d1317`.
Those historical checks do not replace the required current restore-availability
and expected-tip checks before deletion. External untracked server evidence is
outside that archive's verified scope.

## Remaining work

Keep `python-0.6`. Validated checkpoint
`4b35d4478a4b5d1583bcf1a181fc3b24fd49e02b` includes execution basis
`e5ff14a0e22a8fbb361ff2bcdb41ae3f28019fdc` and the subsequent authorized changes.
The initial complete application at `d3fb277d` produced image
`sha256:031b609d6ae1aa0709f1b23a4d30c571839d8e45db90c0d69793b5dafcf58d14`;
its 786 installed runtime files match the expected inventory, retaining owned
Torch `04cf2557` and the protected CUDA 12.9/SM70 foundation. All 654 affected
installed CPU tests passed without skips. Actual component results are Dense
native 32 131, pinned descriptor 6, paged attention 42, query packing 15 and
reference arithmetic 18 tests, each with zero skips. These results are scoped
component evidence, not complete release or performance qualification.
The separate installed lifetime module also passed all 16 cases (5 host and
11 CUDA), with zero skips and clean retirement. Its sampled allocator, cgroup
and RSS values remain observations rather than admission or physical bounds.

The subsequent genuine `18e37982` application image is
`sha256:f1da8349738b53de9cb3825827ea2afc1f9a8af2629dd1052d63c15d742df259`.
Its 786 runtime files have exactly the two reviewed GLM Python changes; protected
Torch/SDK/FD identities remain unchanged. The base text image passed 251 CPU
checks and retained two missing-TorchVision failures. An isolated verification
layer, `f019c258173c6702302b72157fd756e03bc5e404caa3c10ebab8820545ff5dc4`,
adds the matching owned CPU-only wheel and three pinned codec packages. All
253 checks then passed with zero skips and clean retirement. The original
dependency failures remain recoverable; this establishes frontend/CPU behavior,
not GPU vision, model quality, MLX or serving performance.

The original prepared run retains 39 passes and four fixture failures. The
initial reviewed applicability repairs were exercised in the subsequent run
below, preserving strict numerical/state assertions and real MTP
multirow/truncated-prefix coverage. The newer API/growth repairs passed the
current-image run described below; strict numerical qualification remains open.
Owner-graph orchestration failures and the subsequent unresolved participant
timeout at its unchanged 600-second deadline remain in the evidence. The other
cohort case was interrupted after preserving that failure. No cohort pass is
inferred from worker startup or device visibility. The retained defaults are
unchanged.

The repaired Q03 test-input attempt subsequently executed 57 cases: 49 passed
and eight failed, with zero skips. Two strict int8 numerical differences remain
unresolved; the other cases expose stale instrumentation/method fixtures and a
missing writable Triton import-cache setting. The original eager oracle and
zero tolerances are retained. A separate parent-ELF observation error is not
evidence that child kernels failed or never executed.

Worker diagnostics now identify the owner fixture's primary error on all eight
ranks: `State.set_pos(129)` is called without a produced compact-indexer span.
The compact commit guard remains intact. Selected NCCL source also confirms
that communicator release waits for its captured graphs to die; the fixture's
failure cleanup must retire graphs and borrowers first. Reviewed source repairs
produce real spans and preserve sticky errors and failure ownership; their
actual eight-rank check without the extra head communicator now passes. The
initial extra-head case stopped before numerical checks because measured preparation
residency is 96 MiB against its 64 MiB test guard. These are observed costs,
not worst-case physical bounds. A separately funded positive fixture now passes
34 CPU and both eight-rank GPU cases, with zero skips and all 16 required
child-origin records. It uses the existing 2 GiB caller workspace allowance, joint
admission and before-phase resource checks; full physical bounds and model
admission remain open. The original 64 MiB refusal and independent insufficient-
budget control remain preserved.

A bounded current-image TCPStore probe succeeded in both default libuv and
explicit non-libuv modes. It contradicts the older unavailable-backend
explanation in the foundation notes and does not establish the cause of the
eight-rank stall. Reviewed worker diagnostics preserve the original assertions
and deadline; maintained host/driver repairs must retain lifetime-safe
cancellation and exact device/process ownership. The explicit qualification-only
mapped-file observer now verifies actual native mappings using retained VMA
file descriptors, including all eight ranks in the passing owner case. Its
limited capability mode does not change service or production privileges.

A separate conditional numerical diagnostic reproduces the strict prepared
int8 failure: 512 of 3,072 logits differ, with maximum absolute difference
`4.041939973831177e-6`. In its instrumented rerun, repeated eager results agree,
and padded eager and graph results agree; changing the context extent first
changes four retained FP16 attention outputs. The original prestate was not
proved identical to this instrumented rerun. These observations neither
establish the first arithmetic cause nor qualify numerical quality or speed.
The original zero-tolerance assertions remain unchanged.

The complete current `18e37982` installed prepared/bound-graph run then executed
57 cases: 53 passed, four failed numerically, and none skipped. All four repaired
callback/growth cases passed. Correct cache setup allowed the world-4 and
world-8 cases to reach strict numerical comparisons, where they also failed.
Together with prepared-int8 and six-slot MTP failures, four numerical gates
remain open. The parent native mapping is verified; distributed child mappings
were not independently recorded, so full cohort provenance remains open. The
failed run retired cleanly without OOM or residual GPU contexts.

| Open item | Remaining action |
| --- | --- |
| Q03 | Complete repaired prepared/bound-graph tests, then actual SC117 native 32 selector, wrapper and complete-request cost/quality checks on immutable identities. |
| Q05 | Complete release-image qualification, physical allocation/admission and repeated-lifecycle checks, and the actual native-owner model/performance gates. The corrected graph fixture passed all 36 CPU/GPU cases with all 16 child-origin records; this does not establish complete physical bounds or model admission. The 16-case lifetime module passed on the bound image; Python header sizes still do not bound native metadata, allocator pages or RSS. |
| Q06 | The exact seven-path C06 packet (`3ce6e830bed4db18b9fe33123330bf45229ac2dcbe9a363ed80712b86887aee7`) is recovered and independently restored. The isolated candidate passed 163 installed CPU and 50 SM70 component cases against unchanged indexed references. Complete full-method/context/capacity, quality, resource and matched serving gates before adoption. No adoption or extra runtime switch is selected. |
| Q-GLM | Preserve legacy raw-tokenizer compatibility, as explicitly selected by the user, and complete actual model/context/stop serving checks for available platform/checkpoint pairs. The capitalization/complete-header frontend repairs passed the bound installed 253-test verification; full checkpoint CUDA and applicable MLX inference remain unqualified without their actual inputs. |

The earlier bounded accessible-path search did not locate the personal-library
recovery artifacts or C06 packet; that was not a claim of global absence. The user subsequently supplied the full patch text.
Extracting only its seven C06 sections reproduces the exact required digest
`3ce6e830bed4db18b9fe33123330bf45229ac2dcbe9a363ed80712b86887aee7`;
its separate packet archive restores independently and the isolated current-
branch applicability check passes. The other eight sections are excluded: seven
are already integrated, and one Dense test has diverged. Nothing from this
patch is reapplied canonically. The user-approved fresh Git archive replaces
the original recovery set; C06 qualification and adoption remain open.

A supplemental current-head bundle (`ecdc578cdfd119241169658160a66ad7afd9a59fe5b3decb7cd32ad336f14ea8`)
independently restores all 607 original branch names and exact captured tips,
without alternates, and passes strict integrity checks. A separate parser of the
actual user message verifies all 606 queued names/full SHAs, 69 ancestral and
537 divergent entries, with no drift in the captured fresh remote read. This is
the user-approved replacement for the inaccessible personal-library recovery
set. The user changed the default to `python-0.6`, verified through the live
GitHub API. All 69 ancestral names, including `main` last, were then retired
serially with exact-SHA guards and live full-ref checks before and after each
deletion. The verified final set contains 538 heads: the retained target and
537 divergent names. All 537 were subsequently retired serially, including
the 14 C06-flagged names last, with the exact packet and recovery archive
checked throughout. The complete 606-name queue is now retired. Independent
final checks found only `python-0.6`, confirmed it as default and verified
the execution basis in its retained history. The self-contained archive passes
strict integrity checks and restores all 606 original non-target tips; its
607-head restore also retains the original target tip. The exact C06 packet
and independent packet archive remain hash-verified and recoverable. Tags,
releases and local recovery refs were outside these mutations. B1–B4 are closed
for the remote-branch scope; this does not qualify C06 or complete ProviderOne. Legacy raw-tokenizer compatibility is retained
by explicit user decision, without a protected-interface qualification claim.
