# Measurement archive

Results by model and hardware, and the validation checkpoints, as they were recorded between September and December 2026. Each entry keeps
its source, image, hardware, workload and quality settings. A later image or configuration needs its own measurement, and "current" in an
entry means current on its date.

Today's numbers are in the [README](../../README.md#measured-performance-and-tested-hardware); how the lanes got there is in the
[performance and status history](performance-history.md).

## Measured performance and tested hardware

Each result below keeps its recorded source/image, hardware, workload and quality
settings. A later image or configuration requires its own qualification.

### GB10 Gemma 4

#### GB10 Gemma 4 26B-A4B deployment checkpoints

Current production on port `8888` is container `0aa83b4b`, runtime `e0bdd6b4` /
source UID `1c166686`, from the [2026-11-11 foundation refresh](../fork-reference.md#pinned-container-stack)
with the [shared-prefix cache replacement](#gemma-shared-prefix-cache). It keeps the
same fixed profile: the accepted W4A16 DFlash D4 policy with sampled-verification
clipping (`production-current` selects `deploy-w4-clipping-20261105-v1`). Comparative
P3 for that cutover was explicitly deferred by the user; no gain or equivalence is
claimed. The replaced shared-prefix service `7ea` (runtime `d992ac68`) is retained
stopped for rollback.

That policy was first activated in container `3cc80341`, image `b579387b`, source UID
`ae8d40be`, config fingerprint `1e7d619d`, restored 2026-11-06T05:35:53.382963622Z. The ordinary native CLI
explicitly enables `--dflash-head-w4a16 --drafter-bits 8` alongside
`--prepare-global-prompt --delta4-head --clip-sampled-verification` (reuse16).
Companion transformer FP8,
BF16 KV, 131072 context, original model/drafter revisions, aliases, port, vision,
thinking and Google template are preserved; A8 and proposal graphs remain disabled.
At that activation the prior W4 container `4b15d567` and earlier Shared/FP8
container `ffd9c363` were stopped and retained for rollback, and both speech
services remained healthy. NativeReady, math4 and actual header/CLI
readback establish activation of the existing policy.

The earlier 723 W4 CLI bridge passed 441 existing source checks and 31 new flag checks, static/diff
checks and combined review; the new same-SDK installed image passed 462 checks
and exact 777-file inventory. All 14 directed production checks passed. A full
API/cache/media suite then passed 16 individual checks and failed its seventeenth
cancellation-counter assertion; aggregate passed/complete remain false and
exit1 is retained. The raw stream had already completed its 256-token length
limit before the client stopped parsing, so that attempt did not witness an
active cancellation. A separate 4096-budget thinking-enabled witness observed six generated tokens
and running health before disconnect, cancellation counter 0→1 plus idle, and
a consumed recovery answer 4. It passed its bounded wire/server contract;
the original full-suite aggregate remains false, without a physical GPU-retirement claim.
The earlier idle-precondition refusal and historical failures are preserved.

At the earlier Shared512 cutover, the owner accepted its prefill/retained-memory
tradeoff. That historical `/v1/stats` comparison increased estimated cache workspace
and serving peak by 536870912 bytes each; startup estimate is unchanged.
The one 512 MiB BF16 K/V pair is inferred structurally from verified source,
CLITrue forwarding, admitted 131072 context and NativeReady, not measured by
an HTTP scratch-byte field or as physical VRAM. No new throughput, equivalence,
VRAM-saving or global-optimality claim follows. The CLI flag defaults off for
other launches and only supports Gemma4 CT NVFP4/ModelOpt MoE CUDA; it does not
enable trig, persistent cache, draft graphs, clipping or native-A8 proposals.
See [deployment evidence and estimates](gemma4-cuda-validation.md#shared-global-prompt-scratch-cli).

#### Gemma 4 selection screens

**Expert N32 experiment closed without selection:** the separate immutable
`b21b70f8` candidate passed native compilation and the corrected 30-test SM121
component suite, the paired focused full-model quality bridge, and eight semantic
comparisons across the four-process pilot. Its initial plan-order test-oracle failure remains preserved. The
four-process performance pilot, on Shared512 + Delta4/R16 + DFlash depth4,
showed lower cached primary throughput in all six regions in both paired
halves: the N32/N64 aggregate points ranged from −0.078% to −0.478%. Cold-prefix
primary points were also lower (−0.52% to −1.22%); startup/prefill observations
were mixed and Torch memory counters were identical. These are exploratory
n=2 observations per arm, without a formal confidence/equivalence claim.
N32 was not selected: source runtime files are restored exactly to accepted
`2200ff86`/EECB N64 bytes, with no N32 selector or ABI retained. Independent
plan-order, intermediate quantizer and Gemma word/replay oracles remain as N64
baseline coverage. Post-cleanup checks passed 227 CPU tests and all 26 retained
SM121 GPU oracles without skips on accepted EECB's byte-identical 777-file
runtime inventory; this is not a new build or a new full-model/P3 gain.
No N32 production deployment or performance gain is claimed. See [kernel contracts](../components/cuda-kernel-contracts.md).

**Private W4A16 head: user-accepted mixed trade, deployed.**
The audited D4 screen on Shared512/Delta4-R16/N64/DF8-D4 improved all T0
cold/cached primary rates in both halves (cached code/prose/short
+6.915/+2.475/+2.514%). Cached T1 code was lower by 2.146% and cold T1 short
by 1.570%; other cells and lifecycle costs retain their recorded mixed scope.
The owner explicitly accepted this disclosed overall trade and directed
promotion before further tuning. This is not all-region superiority or a new
blanket regression tolerance. `--dflash-head-w4a16` now exposes the existing
head-only implementation for Gemma4 CT NVFP4/ModelOpt MoE CUDA with enabled
DFlash and `--drafter-bits 8`; public default is off and omitted false kwargs
preserve prior launches. It does not enable A8, clipping, draft graphs or change
target/transformer/vision/KV math. Source/installed/component/model/P3 evidence
for the prior internal policy is retained. The new frontend build, installed
checks and actual production readback are complete as recorded above; the
full API failure and separate cancellation witness are scoped above.
See [CLI policy and qualification](gemma4-cuda-validation.md#w4a16-private-head-cli).

**W4A16 depth2/3 screen (not selected for broad production):** the current
723221fd runtime completed three full cache preparations and six fresh
processes in D4–D2–D3–D3–D2–D4 order, with all 15 semantic checks passing.
D3 retained gains in several long-context cells but repeatedly lost short
workloads and cold sampled prose; D2 lost five of six cached cells. Accepted
W4D4 remains deployed. The D3/D2 sampled-short loss ends higher-depth
exploration under the predeclared adjacent rule, without a global inferiority
claim. See [regional results and limits](gemma4-cuda-validation.md#w4a16-depth-2-and-3-screen).

**Sampled-verification clipping (accepted and deployed):**
`--clip-sampled-verification` explicitly enables the existing per-instance policy
for Gemma4 MoE CUDA with DFlash. Default off/omitted preserves prior launches;
unsupported families/backends, dense E2B and disabled DFlash are rejected.
Full proposal sampling/readback remains intact. On the exact GB10 AEON/zlab
Shared512/R16/N64/W4D4 source723/2dff matched quartet, cold T1 prose/short
primary decode improved 1.063165%/1.151823% in both halves. Cached T1 code/short
regressed 0.052156%/0.172528%; cached prose+0.042425% had mixed halves. The owner
accepted this specific trade, including cold-prose whole-request+0.188945%
and prefill+0.305197% duration costs, +194560 Torch allocated bytes and mixed
startup. No causal T0 gain, memory saving, equivalence or universal superiority
is claimed. The public CLI bridge passed 650 installed checks and exact 777-file
inventory on the newae8d/b579 image; only five Python CLI/constructor files
changed, with native/sampler and 772 other runtime files unchanged. Actual
production room-one sampled verification, 14 directed checks, math4, aliases,
pointer and speech health passed; deployment receipt050a/READY1a3b and D13a3be
retain the exact cutover proof.
These checks do not relabel the earlier 723 full-API aggregate failure or its
observed-active cancellation witness as new-image coverage.
See [scope and qualification](gemma4-cuda-validation.md#sampled-verification-clipping-accepted-trade).

**Fused expert-up N128 screen (not selected):** the four-warp CT specialization
passed source385, installed 277 and native 57 checks plus corrected exact
full-model parity. Its four-process matched screen lost five cached decode
regions in both halves; all six cached geometric means were negative. Cold
T0-prose decode improved 0.347% and long-prefix prefill time improved 0.09–0.27%,
with better startup observations but no Torch memory gain. These benefits do
not justify this design's decode trade under the current objective. At that closeout, canonical
runtime and the 26 independent N64 oracles were restored to the accepted baseline;
prototype source, tests, failures and results remain archived. Accepted W4D4/N64
production then used the separately qualified clipping CLI image ae8d/b579. See [results and limits](gemma4-cuda-validation.md#fused-expert-up-n128-candidate).

**Eight-warp NT2 investigation (not selected):** source6dea/imageef88 passed 63
native cases and exact real-trained-bank chain checks. M2 chain latency was
lower in both rotations, but M3–M5 were higher; broad activation was not selected.
A subsequent row-two-only candidate passed exact clip-on full-model and actual
M2 dispatch checks, then the matched accepted-v5 BASE/CAND/CAND/BASE screen.
Cached T1 code/prose throughput fell 0.328606%/0.096298% in both paired halves;
long-prefix prefill duration increased 0.084–0.372% in both halves, with identical
Torch memory counters. T0 code improved 0.390367% in both halves, but its full 256
warm request had no M2 exposure, so that gain is retained without causal credit
to NT2. Other mixed regions remain uncertain. Row-two eight-warp is not selected;
this establishes no global inferiority, equivalence or noise claim. At that closeout, the seven
runtime files and maintained 26 independent N64 oracles were restored to accepted
bea344 bytes, with only experiment-specific CPU controls removed. Accepted production then remained ae8d/b579 W4D4/N64 with clipping enabled. Historical Git,
images, fixtures, failures and results remain intact; row-two four-warp N128
remained open at that closeout. See [results and limits](gemma4-cuda-validation.md#eight-warp-and-row-two-nt2-candidates).

**N128 row-two investigations closed without selection:** both the a411
four-warp variant and e1cc variant with default Python-work elimination
completed their declared numerical/dispatch and matched request checks. The
latter lost cached sampled prose/short in both halves (-0.523022%/-0.946780%).
Its observed greedy-prose +0.446718% and cold greedy-short decode +0.942411%
remain recorded with their costs and attribution limits. Root retained accepted
ae8d/b579 W4D4/N64/clipping-ON production. Canonical runtime and boundary tests
are restored to the accepted baseline; the private selector/role flags and
transient selector controls are removed. Native N64 and independent glue
oracles, prototype source/images/fixtures and all results/failures are retained.
This is scoped nonselection, not global N128 inferiority or exhaustion. See
[both quartet results and limits](gemma4-cuda-validation.md#row-two-four-warp-n128-investigation).

**Raw-global attention launch screen (four warps retained):** all exact causal,
serial, graph-position and controlled-sensitivity/input-restoration checks passed
before timing. Eight warps were slower 10.95–32.73% across M1–5, including ordered
merge, with every paired block slower. This synthetic SM121/64K operator result
is not a full-model throughput or occupancy claim; no model/P3 advance occurred.
[Evidence and limits](gemma4-cuda-validation.md#raw-global-four-versus-eight-warps).

**Native A8 DFlash head investigation (default not selected):** a default-off internal
constructor policy can run only the private FP8 proposal vocabulary head with
existing dynamic per-token E4M3 activations and explicit FP32 output/single
softcap. Its code/column-scale tensors alias the original private copy; target
weights/math and other companion projections are unchanged. Initial scope is
SM121, FP8 DFlash/depth4, hidden 2816/vocabulary262144, with DFlash graph disabled;
there is no CLI flag or production activation. Eager activation/output admission
and provider readiness are part of the prototype. Changed proposal q must feed
the existing rejection law: cross-policy greedy target IDs remain an oracle,
but greedy work counts may change; cross-policy sampled IDs/q/counters need not
match. The private b4 candidate passed 407 source and 407 installed CPU checks
(15 existing CUDA-only skips each), all 35 SM121 component checks without skips,
and the bounded OFF/ON full-model policy-quality bridge. The same-image GB10
OFF–ON–ON–OFF pilot completed, with two fresh processes per policy. On the
Shared512/Delta4-R16/DFlash-D4 base, cached T1 code/prose throughput had
descriptive geometric-mean losses of 2.207%/4.940%, with losses in both halves
and identical observed Torch memory maxima;
the broad ON default was not selected. Scoped T0-code/T1-short pilot changes
were +0.674%/+0.956%; these are not established wins or regional offsets.
Narrower policy evidence remains open. There is no CLI or HTTP activation,
and production was unchanged.
See [kernel contracts](../components/cuda-kernel-contracts.md).

The ordered combine-to-MoE-tail prototype completed exact component 59 and
compiler-resource checks but is **not advanced to model/P3**: its one-process
synthetic CUDA-graph tail screen had per-M paired geometric latency
increases of 33–85% across M1–5, with all paired blocks slower. At that closeout, the four runtime files were restored to the accepted baseline;
useful independent legacy-combine BF16-order/FP32-routing/word oracles remain.
Prototype source, images, raw results and failures are preserved. This is a
scoped negative diagnostic, not global inferiority or a model-performance
measurement. See [results and limits](gemma4-cuda-validation.md#ordered-combine-to-moe-tail-prototype).

The private global-attention query-width8 prototype is **deferred and
unqualified** following the ProviderOne roadmap reprioritization. Source and
installed checks passed 435 cases each with six CUDA-required skips and CUDA
inactive, including the default 16 proof. No QT8 GPU words, lowering or timing
were qualified; this is not a mathematical-inferiority or performance verdict.
Attention and its original tests are restored to the pre-prototype default 16
baseline; cleanup checks passed 418 cases with six CUDA-required skips and
clean static/Ruff/diff checks. Prototype source, controls, images and failure/
probe evidence remain preserved. See [scope and disposition](gemma4-cuda-validation.md#deferred-query-width8-prototype).

#### Gemma shared-prefix cache

A [shared-prefix cache replacement](../components/gemma-shared-prefix-cache.md) for Gemma 4
MoE on CUDA now has a byte-funded shared index, State/DFlash range transport,
request-input checkpoints and canonical accepted-output publication. On GB10,
source `ef30337d` / runtime `d992ac68` passed 292 installed CPU checks and both
seven-stage serving sweeps at native context 262144, a 12,667,846,656-byte cache,
40 GiB CUDA allocator cap and 16 GiB host reserve, using the pinned AEON W4/DFlash
profile. Matching fixed-output and native-capacity requests preserved output IDs.
Seventeen of eighteen descriptive two-observation HTTP median groups remained
slower than the old snapshot service; replay-seed and complete-cell costs are
reported separately. The user prioritizes full caching and accepts the observed
small cold-request delay; this is not an equivalence or whole-feature speedup
claim. Those observations retain their `d992ac68` identity. The public service
now runs it on refreshed runtime `e0bdd6b4`; see
[current production](#gb10-gemma-4-26b-a4b-deployment-checkpoints). The
prior 256-entry snapshot mitigation remains an unselected historical checkpoint.

The replacement reuses compatible partial prefixes, retains separate conversation
branches and publishes the actual completed conversation through its renderer.
Its storage allowance includes payload and metadata, with no prompt-entry
ceiling. `--prefix-cache-bytes` selects an explicit allowance (zero disables),
subject to full memory admission while preserving the requested or native
context. The default remains context-derived. Changing cache capacity does not
extend the model's per-request context or promise arbitrary old sliding-window
cuts after their state is evicted. Dense Gemma and other backends retain their
separately scoped cache contracts.

The archive statistics distinguish published payload, reserved/uncertain bytes,
metadata obligations and indexed tokens from safely restorable matches. Retained
frontier, complete-input checkpoint and provisional-media counts remain separate;
selected payload bytes count shared retained groups once. Legacy
point counts without a valid equivalent are null; Prometheus omits those gauges.
Bounded component eviction history exposes token ranges, byte counts and reason,
without prompt text or token IDs. These source capabilities are not a deployment
or measured performance claim.

#### Default-off Gemma constructor investigations

- The CT Gemma constructor has a default-off `delta4_head` path with bounded internal
  `delta4_reuse=1/2/4/8/16`; public `--delta4-head` uses fixed 16. One owned lossless BF16 table supplies raw embedding lookup and the original
  ordered vocabulary projection; the DFlash FP8 copy still comes from unscaled original rows. This is
  an explicit CT MoE CUDA CLI option, separate from ModelOpt Sym8. Header admission reserves worst-case escapes and
  CPU/upload overlap, while the loader reports actual packed bytes and retains no raw GPU table.
  The immutable GB10 `f913d5f0` capture passed installed CPU, native word/lookup/tiling/FP8/graph,
  isolated failure, and same-image full-model equivalence gates. Recorded process CUDA allocation
  counters were lower. The later `6a1a9716`/`38670db4` capture also passed the new-source component,
  same-head full-model and scoped K/KV service quality gates described below. This is not a total physical RAM or speed claim.
  See the historical [Delta4 numerical/memory scope](gemma4-cuda-validation.md#experimental-delta4-tied-table-integration)
  and the [later quality and incomplete performance scope](trials/gemma4-persistent-global-cache.md#qualification-checkpoint-2026-11-03).
- CT Gemma has a separate default-off constructor investigation, `global_cache="k"` or `"kv"`,
  retaining raw snapshots and fixed live derived global caches. Its initial policy prepares every append
  and consumes derived data only for decode/verification. No CLI, deployment or winner is selected;
  source `6a1a9716` passed installed CPU, 34 GPU component tests and fresh same-head NONE/K/KV
  full-model equivalence. Private KV service checks and independent K full-context, cache, cancellation
  and media follow-up passed with their recorded limits. The original short-SSE cancellation check
  remains failed; separate observed-active cancellation/recovery checks passed. The matched performance
  sequence is incomplete after production traffic invalidated an attempt, so no end-to-end gain,
  equivalence or winner is claimed. See the [exact scope and lifecycle](trials/gemma4-persistent-global-cache.md).
  A newer default-off `global_cache_prompt=True` option consumes these same active buffers during
  prefill without new persistent bytes; it rejects redundant shared prompt scratch/trig owners.
  Fresh source `07d1664f` / image `f9e04667` passed 489 source CPU tests (15 documented CUDA skips),
  158 installed tests, 36 GPU component tests, all five same-head full-model variants and scoped
  prompt-enabled K/KV service quality. The original short-SSE counter probe remains failed; independent
  observed-active cancellation/recovery passed. P3 remains unmeasured/traffic-blocked and no winner is
  selected. [Exact qualification and limits](trials/gemma4-persistent-global-cache.md#prompt-consumption-qualification-07d1664f).

- Gemma has a separate default-off internal `dflash_graph=True` constructor candidate for private-FP8
  DFlash blocks2..16. It captures only unchanged companion logits, retains one replaceable exact-geometry
  graph and returns a fresh owning FP32 clone; actual-q/readback/draws/accepted append remain outside.
  Header admission charges graph tensor payloads and the return copy. Tested capture source `2c3d7b0e`
  / runtime `d83610b5` passed 519 source CPU tests (15 documented CUDA skips), 188 installed CPU tests
  and 37 native GPU tests without skips. Same-image graph OFF/ON matched 11 real prefills through
  committed 131071, 17 probes, two target-teacher comparisons and 13 generation cases with no witness gaps;
  both workers retired safely. HTTP/media/cancellation, usable full-window reply room and controlled
  performance remain pending. Production traffic during correctness and private-cache reuse exclude
  speed/startup comparisons; no production deployment or winner is selected.
  See [DFlash graph ownership and pending gates](trials/gemma4-dflash-graphs.md).

#### 2026-11-01 ModelOpt 26B-A4B checkpoint

Production later moved to the AEON compressed-tensors NVFP4 export described above;
these ModelOpt notes retain their original scope.

The 2026-11-01 standalone production checkpoint on port `8888` ran
[`llmfan46/gemma-4-26B-A4B-it-qat-q4_0-uncensored-heretic-NVFP4`](../recipes/gemma-4-26b-modelopt.md)
revision `a9e81e26ed81f541ec1d7314e72c61237a24566f`, **without a drafter**.
Only routed experts use native ModelOpt NVFP4 W4A4. Attention, shared MLP,
routers, tied embeddings/head, vision and KV retain BF16. Native image/video,
tools, schema output, Responses, streaming and both thinking settings are enabled;
the model has no audio tower. The server defaults thinking on and retains the
publisher's sampling defaults: temperature 1, top-k 64, top-p 0.95 and EOS
`[1, 106, 50]`.

The configured **131,072-token** window preserves the prior production contract.
An actual 131,056-token prompt plus 16 output tokens completed. Native model
metadata remains 262,144; the exploratory full-window request exceeded its
600-second HTTP timeout, so native-window latency/capacity is not qualified by
that attempt. No model weights were modified or invalid values replaced.

Image `1d53fa83` contains the whole owned application wheel from source UID
`2f9d0c1e…` and the unchanged allocator adapter. All 760 installed code files
matched the captured source; runtime foundation dependencies were preserved.
The capture includes task integration code beyond its Git base: use the source
UID and [deployment record](../../deploy/gb10/history/receipts/deployment-gemma4-26b-a4b-20261101.json)
to identify it. Both weight shards matched publisher SHA256; all FP8 scales,
FP32 calibration globals and retained BF16 tensors passed finite checks.

The candidate passed 14 API checks, configured-window execution and nonstream
running-before-output cancellation/counter/idle/recovery checks. Production
health, all four aliases, consumed chat generation and Responses passed after
cutover. The old E4B container/image/model/cache remain stopped for rollback.
Unrelated image/audio/speech services were preserved.

Controlled greedy 64-token exploratory runs observed roughly **33–38 decode
tokens/s** across short code/prose and 8k/32k inputs with a configured 262k
window; these are not a production-131k throughput or universal fastest claim.
An experimental prepared-attention path matched 63 GPU operator cases and all
144 whole-model request outputs/prefill fingerprints, and shortened long TTFT,
but decode-first performance remained inconclusive. It stays **disabled**.

Native vision comparisons matched six first/last-frame feature boundaries
bitwise. A directed motion question correctly identified the moving red square
and stationary blue circle. The generic caption was inaccurate, and a greedy
thinking request exhausted its 768-token budget without a final answer; these
limitations remain recorded rather than being called a general quality pass.

The B01 development candidate pairs equal-width BF16 local K/V and shared
gate/up through existing B16 operators. It passed 23 CPU checks, four actual GPU
checks and 128 exact whole-Engine output comparisons. A four-process, 131k
screen covered greedy and seeded temperature-1/top-k64/top-p0.95 requests:
eight decode point estimates improved by 0.458–1.649%, but only the short-code
production-like setting had a conditional throughput-ratio interval above one
(1.004576, interval [1.000053133, 1.009119458]); the other seven were inconclusive.
B01 remains **unselected**, with no equivalence or inferiority conclusion.
Production image `1d53fa83` was retained for that checkpoint.

The initial standalone experimental Sym8 BF16 operator passed 20 installed CPU
checks and four actual GPU checks, including full tied-head bit reconstruction,
GEMV rows 1–8, lookup and changed-input CUDA graph replay. Its actual logical
packed payload is 830,472,192 bytes versus 1,476,395,008 raw bytes, with no
fallback groups; this is not a serving, VRAM or throughput gain. Isolated invalid
ID/metadata probes failed fatally as required. See the
[qualification receipt](../../deploy/gb10/history/receipts/gemma26b-sym8-qualification-20261101.json).
The installed lossless-head integration also passed exact whole-Engine text,
cache, cancellation and image checks. Its table saved 645,922,816 logical bytes;
observed peak allocated memory fell by 626,524,160 bytes. The limited comparison
was 1.03–2.87% slower, not a tokens/s win. The owner accepted that small measured
tradeoff for the head-memory saving and requested it for both drafter evaluations
and the eventual deployment; this does not authorize larger future regressions.
See the [integration receipt](../../deploy/gb10/history/receipts/gemma26b-sym8-integration-20261101.json).
Source CLI now offers explicit `--lossless-head` for Gemma ModelOpt MoE CUDA,
with default off. The latest SDK capture, source UID `4bf0ba0a…`
(runtime `b2a…`, verification `fd7…`), passed 474 installed CPU checks in
5.64 seconds without CUDA initialization; model/drafter gates remain separate.
It performs lossless runtime storage preparation, not checkpoint quantization.
Production image `1d53fa83` was retained while the replacement's gates were pending.

The AEON compressed-tensors baseline keeps its original exact BF16
embedding/output head. Its head exceeds the Sym8 raw-pool format limit and would
expand by at least 408 MiB, so that codec is not selected for this checkpoint.
Original CT calibrated attention/shared-MLP/expert arithmetic and BF16 routers
and vision remain intact. Existing ModelOpt lossless support is unchanged.
The separate `--delta4-head` flag activates the existing lossless Delta4
table on Gemma CT NVFP4 MoE CUDA, at fixed reuse16 and default off. It is mutually
exclusive with ModelOpt's `--lossless-head`. The owner accepted the observed
decode/CPU-startup tradeoff and authorized the completed 2026-11-03 native CLI cutover (see [deployment checkpoints](#gb10-gemma-4-26b-a4b-deployment-checkpoints)); independent performance confirmation remains separate.
See the [AEON validation scope](../recipes/gemma-4-26b-modelopt.md#aeon-compressed-tensors-replacement-under-validation).

ModelOpt MoE source admits an explicitly supplied DFlash companion with normal
metadata/tap and capacity checks; automatic drafting remains off. On baseline
source `04f9…`, 128 forced-history target comparisons passed: widths 1–16,
eager/graph versus serial, including a 64k prefix and complete selected
probability bytes, hidden states, taps and logical KV. This does not qualify
complete drafter generation, rejection/cache behavior or performance.

The DF8 private head built from bounded raw Sym8 chunks passed two actual GPU
checks in 62.80 seconds: FP8 payload/scales, FP32 logits at rows 1–16 and raw-row
lookup matched the original BF16-source quantization reference bitwise. Peak
allocated memory was 4.733 GB in that operator test. No model-q, cache/replay or
throughput selection follows from this primitive gate.

Sparkulator's recorded cold-64k native-head oracle passed 108 stage comparisons
and proposal-prefix IDs at counts 2/4/6/15. It uses its own assistant weights/head
and final normalized main hidden state. Live bridge, restore/cache and media
integration remain pending. Default-off `--spark-global-gqa` has passed forced
efficient-provider checks at 64k/131k (16 bitwise observations). The new SDK's
recorded-64k whole-head GQA gate also passed 108 bitwise field comparisons in
20.134 seconds. A subsequent Engine startup exposed an unsupported-slot planner
probe; the source fix bounds searches to the selected profile while preserving
the model native window. Its installed checks and live Engine/cache/media,
actual-q and performance gates remain
pending. `--spark-sampled-q` reuses bounded actual-q sampling with target p
unchanged, but its model-law/cache/performance gates also remain pending.
These are historical experimental checkpoints, not a universal speed claim.
The operator subsequently selected DFlash FP8 at depth 4 (`--draft-rows 5`)
with the lossless head enabled for the Gemma 4 26B A4B ModelOpt deployment,
and stopped further tuning. The selected configuration retains 131,072 context,
BF16 KV, native vision, thinking controls and the served model aliases. Its
replacement image must pass the Harness remediation and installed/live release
checks; the earlier source-specific measurements do not qualify a later image.

#### Dense 31B exploratory adapter

The standard AEON NVFP4-AWQ 31B source adapter remains exploratory. Its pinned
published weights contain 60 nonfinite FP8 scales across 35 layers. The
publisher's workaround zeros 960 weights; it was not enabled. The attempted GPU
load rejected invalid scales, and the user selected 26B-A4B instead. See the
[31B development record](../recipes/gemma-4-31b.md); no 31B serving qualification
or repaired-checkpoint quality claim is made.

#### Historical GB10 E4B deployment: 2026-11-01

The prior service on port `8888` used the mixed-precision E4B DECKARD V2
checkpoint with Google's unchanged BF16 assistant: three proposals/four
verification rows, BF16 KV, native 131,072-token context, image/video/audio input
and checkpoint-fixed thinking. Both client aliases `gemma4-26b` and
`gemma4-e2b` are preserved. The former E2B container, image and cache are stopped
and retained for rollback; unrelated image/audio/speech services are unchanged.
The E4B container is now also stopped and retained as the immediate 26B rollback.

The immutable installed runtime is image `2326daf1`, built as a complete owned
wheel from source UID `98ce434f…` plus the recorded allocator adapter. The capture
includes uncommitted integration code; a Git commit alone does not identify the
runtime. **P01 scalar preparation was archived/reverted before capture and is
not in production.** The [deployment record](../../deploy/gb10/history/receipts/deployment-gemma4-e4b-20261101.json)
and [E4B recipe](../recipes/gemma-4-e4b.md) give exact identities and settings.

Installed-image checks exercised 131,056 prompt tokens plus 16 output tokens,
with actual drafting, while the old E2B was still running. This was a capacity
exercise, not long-context retrieval quality or throughput evidence. Image,
audio and video requests executed with serial/drafted reply-hash parity;
**the video fixture's motion answer was wrong**, so execution parity is not a
video-quality pass. Schema, tools, Responses, SSE, tokenization, cancellation
and recovery, thinking-off rejection and post-cutover alias/health checks passed.
Final quality acceptance, broader workloads and comparative optimization remain
open. Three proposals are the balanced deployment choice from exploratory
measurements, not a universal fastest-setting claim. Optimization continues.

`providerone quantize plan ./original-bf16-model` remains a header-only
[planning command](../quantization.md#offline-nvfp4-planning), not a public
conversion command. The separate experimental producer completed the
1,024-sample E4B conversion used here: 258 active attention/MLP projections use
calibrated ModelOpt NVFP4 W4A4; embeddings, PLE, tied head, modality tensors and
KV retain their original precision. All 1,872 retained BF16 payloads matched
the source byte for byte. No quantized assistant or FP8-table deployment is
claimed. The [producer evidence](../../deploy/gb10/calibration/EVIDENCE.md) retains the
earlier development-source checks and failures; the dated deployment record
separately describes the subsequent installed runtime.

On E4B, omitted API sampling fields remain greedy because the selected checkpoint
has no `generation_config.json`. The benchmark's `sampled_hf_defaults` region
uses explicit conditional library sampling settings; it is not a publisher
recommendation. The shipped template fixes thinking on, and explicit requests
to disable it return HTTP 400. See the [API contract](../api.md#reasoning).

The retained Gemma 4 E2B/DFlash2 rollback image was deployed as a correctness
baseline with complete BF16 target weights and KV, a BF16 companion, and eight
verification rows. The protected installed image passed CPU, native processor
and HTTP/Harness checks, including image, video and audio input. Native
131,072-token execution passed separately through the protected source-mounted
runtime; it was not repeated as an installed-wheel context test. The checkpoint's
own template is retained. Comparative prefill/decode tuning remains pending;
this baseline is not a performance winner. See the
[E2B recipe](../recipes/gemma-4-e2b.md) and
[validation scope](gemma4-e2b-validation.md). Historical 26B measurements
retain their original checkpoint and runtime scope.

#### Earlier Gemma CUDA results (October 2026)

**Gemma4 CUDA trial (2026-10-18):** Native paths read original MLX affine mixed4/6 weights or the original AEON compressed-tensors NVFP4 export, with BF16 DFlash, BF16 KV, and the model's image/video processor and thinking/tool syntax. The NVFP4 path requires SM12.x and retains its declared FP4 activation calibrations; the tied embedding/head, router and vision weights stay BF16. This initial path serves one request at a time. The installed GB10 image passed **461 CPU and 50 CUDA checks**, full-token serial/DFlash identity, Harness counting, streaming, image/video and strict tools. Its 512-token coding requests observed **64.49–74.41 decode tok/s** with five verification rows, versus **41.16–41.37** serially. [Source/image, conditions and limits](gemma4-cuda-validation.md) distinguish these observations from the separate head comparison and unresolved R8/R16 ranking. The GB10 profile now selects Google's current Gemma 4 chat template (`4d7ae498`) with `--chat-template`, replacing the checkpoint's launch template. That template renders tool results in the trained format and keeps tool-turn thoughts; [its provenance and prompt changes](gemma4-cuda-validation.md#chat-template-googles-current-template) are recorded, and full-model GB10 verification of the switch is pending. See the [Gemma recipe](../recipes/gemma-4.md) and [GB10 Gemma profile](../../deploy/gb10/compose.gemma4.yaml).

**Gemma4/MoE integration candidate (2026-10-19):** Gemma text decode and DFlash verification now use CUDA graphs over the lane's persistent KV state; prefill and visual blocks remain eager. Startup captures each verification width at the smallest attention grid; larger grids capture on first use and retain their outputs until engine retirement. The accompanying Qwen CT graph path shares its fixed attention buffers with prefill and retained prompt states, with separately owned copies when conversations switch. These changes remain pending final integrated native GB10, full-context, quality and HTTP performance qualification under VBoost 0. Historical results below keep their original source, image and host configuration. See [the candidate's validation scope](gemma4-cuda-validation.md#integration-candidate-2026-10-19).

Gemma CUDA prompt-progress frames count cached tokens in `processed`, matching
the documented `cache <= processed <= total` contract during warm prompt reuse.
Source `ed24272a` passed 100 source CPU checks and 100 fresh installed ARM64
checks. Its GB10 runtime passed cold and warm SSE validation with thinking
enabled and unlimited thinking budget: the 1,333-token prompt reused 1,316 tokens
and reported `processed` 1,330 then 1,333. The launch profile and speech services
were preserved. Separate Harness integration verified two declared speech-tool
cycles, each with two model turns and one TTS call; the positive-reasoning case
replayed all pre-tool reasoning and kept continuation reasoning separate from
the answer. The Harness rollout and its final release checks are verified.
These checks do not establish universal tool coverage or a new numerical or
performance result.
[Source, images and evidence](../../deploy/gb10/history/receipts/deployment-gemma4-progress-20261020.json).

Gemma DFlash committed prompt projections keep prompt arithmetic through tiny
cache suffixes, so seeded sampled continuations use the same proposal state
after warm and cold prefill. Decode appends retain their existing lane kernels.
On GB10, runtime source `d19d807a` passed 460 installed CPU checks and 23 native
DFlash checks, including BF16/FP8 committed K/V and full proposal-logit invariance.
Eight 512-token identity cases also passed. Remaining numerical, full-context,
media and comparative performance qualification was waived for the accepted
deployment; no new performance winner is claimed.

**Performance development paused (2026-10-21):** the GB10 container was verified healthy on the latest validated runtime, including a live HTTP generation. No new optimization from the resumed campaign completed all model/performance gates. Experimental work is checkpointed separately. [Current runtime verification and resume status](performance-pause-20261021.md).

**Gemma sampled-proposal optimization (2026-10-21):** unpenalized requests with positive `top_k` through 256
bind proposal extraction to that request's top-k support before probability normalization. Boundary ties retain
complete-row repair and deterministic token-ID ordering. Other proposal regions retain their 256-candidate
support. A 32-score guard avoids unnecessary full-vocabulary repairs; remaining complete-row repairs use exact
partial selection. The candidate passed 495 installed ARM64/CUDA checks and a 146-request full-model comparison
on GB10 with identical probabilities, complete token sequences and acceptance counts. The 64-token screen
observed about 35 to 70 decode tok/s on code and 20 to 45 on an 8,451-token chat prompt. The selected image
then passed all 60 checks in a six-seed, 256-token holdout: warm complete-request latency fell from
6.622 to 2.912 seconds on code and 10.939 to 4.743 seconds on chat, with identical output IDs at fixed seed
and configuration. Pooled decode rates were about 39 to 88 and 23 to 54 tok/s, respectively. These results
cover the stated workloads. The deployed runtime passed all 12 live checks, including complete SSE replies,
counting, default thinking, and a tool-call/result cycle. Further launch tuning was canceled at the user's
request, preserving the existing launch parameters. [Deployment receipt](../../deploy/gb10/history/receipts/deployment-gemma4-throughput-20261021.json).
Target precision and the
request's sampling and thinking settings are unchanged. [Conditions and limits](gemma4-cuda-validation.md#sampled-proposal-cpu-repair-2026-10-21).

On GB10, prepared FP8 Gemma DFlash improved the registered cached-decode
throughput objective by **20.96%** (pointwise 95% interval **15.27–26.94%**) over
BF16 drafting. All eight required decode cells had positive interval bounds;
all 6,144 generated token IDs matched the four fixed greedy reference sequences.
Startup took **14.97% longer**, including provider preparation. The native NVFP4
GB10 Compose profile selects `--drafter-bits 8`; the general CLI default remains
`16`, required for the original affine checkpoint's quantized head.
[Conditions, tradeoffs and raw receipt](optimization-validation.md#gemma-fp8-provider-preparation-2026-10-23).

### GB10 Flash Next and Qwen

#### GB10 Flash Next configuration: YaRN 4× and RotorQuant8-norm

Before the GB10 service moved to [Gemma 4](#gb10-gemma-4), the retired Flash Next
service at **`http://GB10_HOST:8888/v1`** selected **1,048,576 prompt-plus-reply
tokens, YaRN factor 4, four request slots and `rotorquant8-norm` for both keys and
values** on the affine 4-bit/group-32 checkpoint. Both native INT8 and RotorQuant
reconstruct BF16 operands for attention; selecting the cache format does not
select native INT8/FP8 attention. Its startup observations, functional/restart
results and limits are maintained in the
[GB10 guide](../../deploy/gb10/history/deployments-2026-10.md#last-flash-next-yarn-4--rotorquant8-norm-configuration)
and its [configuration-change receipt](../../deploy/gb10/history/receipts/deployment-rq8norm-yarn4-20261010.json).

#### Earlier GB10 deployment with YaRN 2×

The 2026-10-10 INT8/YaRN-2 deployment (524,288 tokens, four slots, MTP-4 at
confidence 0.50 with copy drafting, 2,048 prefill rows; image
`sha256:5b6627ba…`, source `5fe0e89d`) measured a median 57.40 tokens/s for one
MTP request, 36.21 serial and 115.16 aggregate for four concurrent requests, and
cut a 1,886-token prompt's prefill from about 0.98 s (512 rows) to 0.2355 s. The
complete record, measurement scope and identity checks are in the
[GB10 guide](../../deploy/gb10/history/deployments-2026-10.md#earlier-arm64-redeployment-with-int8-and-yarn-2)
and its [deployment receipt](../../deploy/gb10/history/receipts/deployment-20261010.json).

#### Flash Next NVFP4 on GB10

Flash Next now selects ModelOpt routed-expert activation math from each
projection's declaration. Checkpoint precision uses declared static group-16 A4
on native SM12 GPUs, preserving the original direct input and weight scales.
Explicit full precision and nonnative devices retain W4A16. An expert group
selects one policy before loading; mixed native/nonnative ranks use W4A16.
Resident A4 banks retain live GPU routing and graph capture. Installed ARM source
`bd1f0e9d` passed native A4/extent checks, full-checkpoint serial/MTP identity,
four concurrent 512-token replies, SSD n-grams, image/video and public CLI strict
tools on GB10. Its MTP6/4096 MiB graph profile observed 43.27–43.50 warm single-request
and 143.80 aggregate completed-HTTP-body tok/s. [Conditions and receipt](gb10-nvfp4-validation.md)
keep those fixed-budget observations separate from later composition results.
Source `297e8487` also passed MTP0/6 AUTO graph model protocols and 580 focused
CPU cases. MTP6 captured all 192 graph keys and observed 43.2464–43.3762 warm
single-request and 143.4139 aggregate HTTP tok/s, with 45/46 prompt tokens cached.
A nine-case test-only native fixture follow-up also passed. A subsequent balanced
A B C D D C B A comparison recorded **144.17–144.26 aggregate HTTP tok/s** for
GPU20/split/common MTP6 AUTO, the user-selected four-stream profile. B/D retained
a slight observed warm single-request edge; this is no all-region superiority
or equivalence claim. [Comparison and limits](gb10-nvfp4-validation.md#controlled-eight-start-comparison-and-user-selection)
retain all observations. Further E/F work was stopped. The 483-node RQ/KV
selection has composite coverage: 192 earlier named passes plus 290 new passes
and one optional-extension skip; the interrupted whole run remains incomplete.
The [live deployment receipt](../../deploy/gb10/history/receipts/deployment-nvfp4-20261018.json) records
the subsequently launched immutable runtime and its LAN acceptance checks.

#### Qwen3.8-27B AEON mixed NVFP4 on GB10

**2026-10-19:** the CUDA engine reads `AEON-7/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-NVFP4-MIXED` as it ships: NVFP4 MLPs under their static FP4 activation scales, and FP8 projections with a scale per output channel whose rows are quantized a token at a time onto the FP8 tensor cores (ModelOpt `FP8_PER_CHANNEL_PER_TOKEN`). `--tokenizer` admits the upstream `tokenizer.json` this export altered. On one GB10 with DFlash2, drafted replies equal serial ones token for token, and 512-token replies decoded at **76.4 (code), 30.5 (chat) and 81.1 (JSON) tok/s** greedy on the engine, against 11.2-12.2 serially. The tool, needle and KL gates are pending. [Conditions, prompt rates and GB10 thermal observations](optimization-validation.md#qwen38-27b-aeon-mixed-nvfp4-2026-10-19); see the [27B recipe](../recipes/qwen3.8-27b.md#aeon-mixed-nvfp4-export).

### RTX PRO 2000 Blackwell (16 GB VRAM / 64 GB RAM)

The principal separate-VRAM trials used **RTX PRO 2000 Blackwell (SM 120), nominal 16 GB VRAM / 64 GB system RAM**, on native AMD64 Linux. Observed physical GPU memory was 16,584,343,552 bytes; one intermediate-image startup probe reported 15,868,952,576 bytes available to the job. Available memory changes with other users and allocations.

#### Full native context deployment

On **2026-10-10**, the RTX PRO 2000 Blackwell / 64 GB RAM host deployed the
[discrete-GPU Compose profile](../../deploy/discrete-gpu/README.md): **262,144 native
prompt-plus-reply tokens, two slots, `rotorquant-iso3` K/V, `--vram-experts auto`,
MTP disabled (`--mtp-drafts 0`), BF16 prompt activations, default n-gram prefetch,
thinking enabled and checkpoint sampling defaults**. No YaRN override is used.
The default reply limit is 32,768 tokens; HTTP/pending-request caps are 32/8.
The model is [turboderp/Qwen3.8-Flash-Next-exl3](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3),
branch `2.05bpw_h4_ng4`, revision `65c895314393431c09050b2e04e250836b3a6eb4`.
This selects the Flash Next backbone at 2.05-bpw checkpoint precision rather
than reducing the model architecture. Weight and three-bit KV quantization
are explicit accuracy/memory tradeoffs.

The deployed runtime image is
`sha256:b091954b6556a540123d2872d30fe86905344f4b24a6ff47e8361269916f7117`,
wheel `4d79339aa56286d6d5863e1d37c6584abacb79938ca97c75386649f62f32fbd2`,
source UID `e7a15d7331560e25bc31bcd5caedf27c6c81c7dbc6d19b2f74d281c78534daba`.
Its 465 installed package sources and non-documentary runtime/build pins match `1ea26a4`;
the deployment-documentation changes do not alter runtime code. Reusing this
verified image does not relabel an older build as a new source identity.

Startup reported **28.24 GiB of pageable expert authority** and a **1.92 GiB GPU
expert pool, 1,631 resident entries and 1,583 experts per lease**. Mandatory
weights, attention/recurrent state and scratch remain on the GPU. Automatic
sizing reserves both complete context windows, ten retained snapshots, resize
overlap and 512 MiB headroom. Consequently, idle VRAM can include room reserved
for future KV growth. The service has a **56,000,000,000-byte RAM limit with no
additional swap**. Same-container restart and subsequent complete generations
passed, including the arithmetic answer `888`. The observed cgroup peak at the
final receipt was **53.148 GB**, with no OOM or swap event. That recorded image did not support NVFP4 expert offload; Blackwell's FP4
instructions alone do not make a resident Flash Next NVFP4 export fit 16 GB.

Actual HTTP/SSE generations used public sky, arithmetic and evaporation prompts,
greedy decoding, seed 777, thinking enabled and 128 generated tokens per request.
Across one-slot MTP, two-slot MTP and two-slot MTP-disabled starts, all three
matched draft/serial pairs produced the same sampled token hashes and text under
this EXL3/ISO3 contract. Two simultaneous requests also matched their solo outputs.
Each concurrent comparison excluded one warmup and consumed three complete
256-token batches. Rates include prompt processing and complete HTTP response
consumption; they are aggregate client throughput, not each user's decode rate.

| Full configured context, two concurrent requests | Median aggregate tokens/s | Three warm samples |
| --- | ---: | --- |
| MTP-4, confidence 0.5; 1.28 GiB expert pool | 10.25 | 10.22, 10.33, 10.25 |
| MTP disabled; 1.92 GiB expert pool — deployed | 11.20 | 11.20, 11.05, 11.28 |

Single-request complete-response medians across the three prompts were 6.43
(tokens/s, MTP enabled) and 7.79 (MTP-disabled serial requests) on two slots;
individual prompt and cache state affected rates. An earlier 64-token warm
single-slot example measured 10.42–10.52 server decode tokens/s with MTP and
8.91–8.99 without; these are different timing scopes and workloads. MTP can
help particular prompts, and remains available by changing the profile and
rechecking admission. The selected default favors the measured concurrent
workload and the larger expert cache.

Three slots with the lowest supported KV footprint and MTP disabled were
refused by normal automatic-cache admission: the full service workspace left
no room for one expert cell. Four requires still more memory under the same
resource budget and was ruled out by source arithmetic, not a physical run.
INT4 KV without MTP fitted one slot but was slower in the bounded warm example
(8.64–9.01 server decode tokens/s). These are small, sequentially collected
samples from one start per comparison configuration, without population
confidence or sustained full-window quality/performance claims. The context
was admitted and reserved; **a filled 262,144-token prompt was not tested**.

#### Current default-prefetch reference

A later qualification used the normal installed Source06 image **`sha256:cf99e0cf0ab8007f0cfcad962c7df3aac8a845f743619fa9e3616239b8847a08`**, source UID `0b6aa865d82a70e5b2633e90c6ad3e8c7670579f45a078b235f904e81ca48c2e`, and wheel `80f1c23f390da93ead7a88928f3b19b0448508567c5e95464c7b9940d8c9842e`. It used the same pinned EXL3 checkpoint below, automatic expert caching, configured context **2,048**, **four slots**, **INT8 KV**, **YaRN factor 2**, eager forwards, **full default n-gram prefetch**, and MTP-4 with confidence 0.5 when drafts were enabled.

Rates measure the complete, consumed public `Engine.generate` operation with synchronized GPU completion; first-token and stall timings come from its generation callbacks. HTTP client timings require their own benchmark.

| Consumed Engine generation workload | Observed median tokens/s | Observed first-token p95 | Observed emission-stall p99 |
| --- | ---: | ---: | ---: |
| Serial greedy, drafts off | 11.74 | 0.796 s | 0.089 s |
| One MTP request | 21.94 | 0.104 s | 0.152 s |
| Four concurrent MTP requests, aggregate | 82.39 | 0.170 s | 0.157 s |

Each row describes **20 warmed short-prompt trials across two stock-policy process starts**, with 64 output tokens per request. The four-request rate is aggregate throughput, not each user's rate. All 308 requests across the four qualification starts matched their original teacher under the chosen INT8/EXL3 contract. Each start completed full n-gram prefetch; optional table pinning was refused and the table remained pageable. The jobs stayed within the **56 decimal GB RAM / no-swap budget** and **15,868,952,576-byte GPU grant**, and retired their engine, cache, scheduler and process owners cleanly.

The observed sampled cgroup RAM peak across those starts was approximately **46.595 GB**; Torch reported peaks of **14.002 GB allocated** and **14.321 GB reserved** GPU memory. The two stock-policy constructors took **244.37 s** and **241.21 s**. These short, warmed observations do not establish a speedup over the historical comparison below, sustained full-context capacity, broad answer quality or performance for a future image. That Source06 image's completed CLI/API qualification is recorded below. The notification comparison retained the original policy for all three tested workloads. A separate full-request optional expert-arena comparison also retained the fixed expert-cache policy: no repeatable improvement was established, and the timed trials did not contain a successfully active arena loan. The separate aggregate-room-clipping diagnostic was inapplicable in the measured workload: its formula selected the original full size in all 1,320 observations, with one allocation success, 1,319 classified native OOM refusals, no aggregate precheck refusal and no positive strict-partial-room opportunity. No smaller arena was allocated, and the underlying refusal cause was not diagnosed. The original fixed-cache policy remains selected; no arena-lending or clipping path is retained. The selected seven-bit decoder comparison below uses a separate controlled workload; its results are not added to these stock figures. Frozen selected-source shipping and packaging qualification is complete below; these stock observations retain their Source06 identity.

#### Controlled RotorQuant7 decoder comparison

The same RTX PRO 2000 Blackwell/SM 120 system and pinned runtime compared the Source06 original image above with lookup image `sha256:91c52073a666411b208befc775ecd09ebdce6cb23d0a4e02f2459454dd95a9e6`, source UID `26e9246f33df05a961cd9162615c9e5222a9359a908186cc9bff612ebea89af0`, wheel `113b2359ec603ef79f9b77ba36959abe9628b912bf5960a261ba3beb60ad88c0`. This is a completed controlled comparison with its own image identity, separate from the frozen shipping artifacts below.

The selected region is **plain symmetric `rotorquant7` (codec 4), 256-value heads**, the pinned EXL3 checkpoint, automatic expert caching, context **2,048**, four allocated slots but **one logical request**, YaRN-2, MTP-4/confidence 0.5 when drafts are enabled, eager forwards, **prefetch disabled**, one GPU, no vision and ordinary foreground, unconstrained generation without logprobs under the canonical greedy policy (`sampling=None`). The existing request predicate also excludes waiting, copy, background, owed-token and carry states. Other runtimes/hardware, shapes, asymmetric or other codecs, concurrent requests, sampling policies, graphs and default-prefetch operation retain the original decoder. There is no public prefetch-disable or decoder-selection flag.

| Complete-request Engine generation workload | Original median tokens/s | Lookup median tokens/s | Paired geometric TPS ratio |
| --- | ---: | ---: | ---: |
| Serial greedy, drafts off | 11.3018 | 11.6589 | 1.0330718 |
| One MTP request | 22.2929 | 22.8707 | 1.0223724 |

Each row uses **20 matched 64-token trials across four balanced process starts, two per arm**. Complete-request and consumed-decode gains appeared in both run-order halves, with unchanged expert-cache traffic and all declared resource/retirement gates passed. The quality gate matched **128 generated tokens and all 1,352 ordered same-format score/state/attention/pending/confidence records exactly** under actual serial/MTP dispatch; native and composed source/image provenance also passed. This is not BF16 equivalence or a general answer-quality comparison.

Only two starts per arm were measured. Trial-level conditional intervals do not establish population confidence; independent two-process-contrast t1 intervals include 1: **0.999460–1.067814 serial** and **0.966796–1.081144 MTP**. The selection is confined to the measured existing policy, with no universal gain, four-concurrent or full default-prefetch claim. Frozen selected-source shipping build/audit, packaging and API qualification is complete below; the performance table retains its measured comparison identities.

#### Historical compact-cache comparison

The model was `turboderp/Qwen3.8-Flash-Next-exl3` revision **`65c895314393431c09050b2e04e250836b3a6eb4`**. The intermediate compact-cache comparison used the pinned CUDA 13.4 nightly stack, configured context **2,048**, four slots, **INT8 KV**, **YaRN factor 2**, eager forwards, **prefetch disabled in the controlled comparison**, and MTP-4 with confidence 0.5. This differs from current default-prefetch operation. RAM was capped at 56 decimal GB with no swap; the prompt was 46 tokens and each measured reply 64 tokens.

| Complete-request workload | Original median tokens/s | Compact cache median tokens/s | Paired geometric mean gain | Conditional 95% ratio interval |
| --- | ---: | ---: | ---: | --- |
| Serial greedy, drafts off | 8.09 | 11.64 | 43.9% | 1.4316–1.4458 |
| Serial MTP | 12.76 | 21.95 | 71.7% | 1.7089–1.7261 |
| Four concurrent requests, aggregate | 48.82 | 81.71 | 67.7% | 1.6687–1.6847 |

The original image was `sha256:afed8f340bba01d2333d2408faeb2daf9d3209c7411cc0a87482bccf7bed0387`; the compact image was `sha256:fb20eb4c7c55018c93f889c1705bdc4b8d56a3dd2845f3dc4e509b45eedc5fdc`. These are historical comparison identities, not the current final image.

All **240 timed requests** matched their **64-token serial teacher** exactly under the chosen INT8/EXL3 contract. There were 20 paired trials per workload inside four ABBA-ordered processes, with only two process starts per arm. The intervals assume independent paired log-errors, are conditional on those starts and do not account for process clustering; the three intervals are unadjusted, not population guarantees. Observed first-token p95 fell from 1.230→0.800 s, 0.138→0.102 s and 0.210→0.173 s respectively; observed emission-stall p99 fell from 0.133→0.090 s, 0.288→0.153 s and 0.289→0.160 s.

The compact arm's observed **sampled cgroup RAM peak** was approximately **45.213 GB**; Torch reported peaks of **14.002 GB GPU allocations** and **14.321 GB reserved GPU memory**. It reduced transferred expert bytes per output token by 52.3%, 60.9% and 61.4% in those workloads. Constructor startup was slower in that comparison: original 225–228 s versus compact about 280 s. These results do not establish cold-prefill speed, BF16-versus-quantized answer quality, sustained four-full-context capacity or latest-image performance.

Separate completed controls include same-format sampling/drafting/grammar/logprob equality, a header-only EXL3 constructor comparison with a **17.17%** conditional reduction, and complete HTTP metadata operations where Linux reused connections improved while fresh-connection differences remained uncertain. They use distinct workloads/source identities and must not be added together as one speedup. The transport result is not model throughput. Exact conditions, intervals, startup costs and remaining gates are in [optimization validation](optimization-validation.md) and [RAM experts](../recipes/ram-experts.md).

Earlier native ARM64 **GB10/SM 121** trials appear in the [deployment records](../../deploy/gb10/history/deployments-2026-10.md). The [Qwen recipe](../recipes/qwen3.8-27b.md#a-64-gb-m5-pro-on-0351) retains the 64 GB M5 Pro memory results from ProviderOne 0.3.5.1 with MLX 0.31.2. Two-GPU execution, full KV pairing and head-shape coverage, and general 524k-context quality require separate CUDA checks.

#### Additional exercised checkpoints

These checks identify their executed image and scope. Each row retains its recorded qualification; it does not establish coverage or generation speed for other models.

| Checkpoint and revision | Hardware / tested image | Completed scope |
| --- | --- | --- |
| `mlx-community/Qwen3.5-9B-MLX-4bit`, `938d8919941c6e7efd3c7150eff7fe9d12afa631` | RTX PRO 2000 Blackwell; intermediate `fb20…` image above | Original CUDA replay/profile, context 512, row widths 1 and 16. No full-generation/TPS claim. |
| `turboderp/Qwen3.8-27B-exl3`, `5fce94d8233690102891329ac3dfca626ece4807`, selected `2.00bpw` | Same separate-VRAM host and `fb20…` image | Original CUDA replay/profile with native per-tensor codebook widths, context 512, row widths 1 and 16. No full-generation/TPS claim. |
| `RishabhSinha/Qwen3.5-9B-NVFP4`, `d51f8fa57a09df7d91a2d84017b7f7cb310887da` | RTX PRO 2000 Blackwell, 16 GB VRAM / 64 GB RAM; normal Source06 `cf99…` image above | Public constructor without admission/loader/precision hooks, context 512, one stream, max row width 16, drafts off, BF16 KV, FP8 prefill off and the default 4 GiB reserve. Each of `full` and `checkpoint` produced nine 64-token generations exactly matching its own-mode prior teacher. Checkpoint/model bytes remained unchanged; model allocations and reservations returned to zero on close. `full` disabled native FP8/NVFP4 math; `checkpoint` enabled both. No paired speedup, cross-precision equality or broader quality claim. |
| `surogate/Qwen3.5-9B-NVFP4`, `3410fbc4f4075661f58f6b222d05b6dde646b8c1` | RTX PRO 2000 Blackwell; installed desktop `c746…` image/runtime `b551e68f` | Real ModelOpt export, full file matched publisher SHA256. Four slots, configured context 16,384, BF16 KV, drafts/FP8 prefill/thinking off, 2 GiB reserve. Each precision mode completed three identical 512-token coding replies; ordinary API, SSE, strict JSON and concurrent/solo identity passed through composite verification. Explicit chat-end stop required; XML strict-tool/catalog requests correctly refused. [Receipt and limits](small-nvfp4-validation.md). |
| Same pinned Surogate NVFP4 9B export | RTX PRO 2000 Blackwell; installed `a440…` image/source `8cf97219` | Automatic precision/EOS/template/reply defaults now pass without a request stop workaround; explicit overrides pass separately. Each mode's three 512-token replies match its prior same-precision reference. Container RAM/CPU/PID caps removed, 8 GiB host floor and zero optional VRAM reserve. A separate omitted-context startup fitted 118,149 tokens and completed a short reply. **1,423 installed CPU and 114 native checks passed**; 12 missing-model/drafter skips, no two-GPU or Apple qualification. [Receipt and limits](model-metadata-validation.md). |
| `turboderp/Qwen3.8-Flash-Next-exl3`, `65c895314393431c09050b2e04e250836b3a6eb4` | Same installed `a440…` image/source `8cf97219` | Four slots, context 16,384, RotorQuant8-norm KV, MTP-4, pageable experts; 3.55 GiB automatic pool with zero optional margin. Strict tools/catalog, repeated/drafted/serial, concurrent/solo and streaming checks passed against recorded reference outputs. Required KV/workspace reservations retained; no paired speedup claim. [Qualification](model-metadata-validation.md). |
| `TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP`, `2b170fa6309d5d1ee380b35636075fac7945f286` | GB10/SM 121, 128 GB unified memory; historical deployment | Resident-weight API/restart, four-concurrent/repeated, tool/vision/video checks. YaRN-2 had one bounded 523,882-token prompt plus 18-token retrieval; see the deployment guide for limits. |

The GB10's **`AEON-7/Qwen3.6-35B-A3B-heretic-NVFP4`** checkpoint was copied
to the 16 GB Blackwell host and verified against every pinned publisher hash.
The historical `8cf97219` CLI refusal remains recorded. The new installed
`099eb4d0` reader successfully ran the full model with RAM-backed experts:
one padded upload per missed expert and the same grouped native FP4 activation
math as resident banks. Routed payload alone is 16.88 GiB. This is a 35B-A3B
model, distinct from Qwen3.8-27B dense. See the
[qualification and reproducible profile](qwen36-ct-nvfp4-validation.md).

#### Qwen MoE CT NVFP4, smaller NVFP4 and desktop integration

**Qwen MoE CT NVFP4 qualification (2026-10-17):** the original `AEON-7/Qwen3.6-35B-A3B-heretic-NVFP4` export now runs with RAM-backed experts and its separate DFlash v1 model on the 16 GB RTX PRO 2000 Blackwell. Installed source `099eb4d0` completed serial/drafted identity, strict tools/JSON, streaming, cancellation and four concurrent 512-token replies. The eight-row BF16 draft profile reached about **37 tok/s** in the balanced single-request comparison; four concurrent requests completed at **57.70 aggregate client tok/s** in a separate profile. [Conditions, immutable images and limits](qwen36-ct-nvfp4-validation.md) retain the numerical contracts and conditional performance analysis. Existing affine native-MTP execution keeps its own arithmetic and defaults.

**Smaller pretrained NVFP4 (2026-10-17):** the same installed container ran `surogate/Qwen3.5-9B-NVFP4` in native FP4-activation and BF16-activation modes on this 16 GB Blackwell. Observed 512-token decode rates were 24.06–24.27 and 34.41–34.73 tok/s respectively; the modes have different output contracts. Repeat/concurrent identity, SSE, strict JSON output and explicit strict-tool refusal were verified, with a sampled system-RAM minimum of about 49.7 GiB. This export requires an explicit chat-end stop option. [Conditions, capability limits and composite evidence](small-nvfp4-validation.md) distinguish this dense model from Flash Next offload.

**Desktop integration (2026-10-17):** Flash Next CUDA adds optional expert-authority registration, shared KV-window reservation, affine packed-expert persistence, ModelOpt NVFP4 RAM-backed experts and format-aware SSD n-gram reads. Same-host NCCL expert ranks can partition affine/NVFP4 routed experts while rank zero retains the backbone, concurrent requests and supported vision. Registration and persistence remain opt-in. [Contracts, deployment and validation scope](desktop-report-remediation.md) distinguish implementation from installed-image, full-checkpoint and multi-GPU qualification. Historical results below retain their recorded source/image identities.

#### Earlier installed CLI/API qualification

The ordinary installed PID-1 CLI and HTTP server in the same Source06 `cf99…` image passed seven functional groups on the 16 GB Blackwell / 64 GB RAM host. This used automatic expert caching, full default prefetch, context **2,048**, **four slots**, **INT8 K/V**, YaRN-2, eager execution, BF16 prompts and MTP-4/confidence 0.5. The configured admission limits were **five unfinished requests** and **32 HTTP connections**; these are test values, not the defaults.

The checks covered repeated serial/drafted generations with token IDs and exact log-probabilities, the legacy completion endpoint, xgrammar's `TFOK` choice followed by actual EOS, a 16-token `ignore_eos` request, and malformed/incompatible requests rejected as JSON HTTP 400 before SSE. The `ignore_eos` case demonstrates the recorded length result; it does not prove suppression of an EOS that never occurred.

Four occupied lanes, a FIFO fifth request, and a sixth streaming request refused as JSON HTTP 503 before SSE were observed with the original owners preserved. Cancellation opened the FIFO request, which recovered; all queued/running request owners then retired. Final health reported zero request/running/stream owners and no busy engine; its own HTTP socket still counted. SIGINT exited with status zero, and the server, client and container were reaped without cleanup errors.

The operation took **360.63 s**, including constructor and first native compilation, and its sampled cgroup RAM peak was **47.386 GB** within the 56 GB/no-swap budget. This is bounded functional API evidence, not a throughput/tail comparison, all-KV-pair qualification, 524k-context test or general quality claim. A changed shipping runtime still requires its relevant source/model/API requalification.

#### Frozen source shipping qualification

The completed shipping checks apply to frozen source commit **`07f4294306aba4cc6e1851b9c774fbf89d234900`** on the same RTX PRO 2000 Blackwell / 64 GB RAM Linux host. These identities name the actual built artifacts, not a later documentation HEAD or rebuild:

| Artifact | Exact identity |
| --- | --- |
| Runtime source UID | `e7a15d7331560e25bc31bcd5caedf27c6c81c7dbc6d19b2f74d281c78534daba` |
| Serving image | `sha256:b091954b6556a540123d2872d30fe86905344f4b24a6ff47e8361269916f7117` |
| Verification image | `sha256:46f16ad6498378a3d9a186dcbfc671c1459e86765a2ee21b950291517968455f` |
| Shared application wheel SHA256 | `4d79339aa56286d6d5863e1d37c6584abacb79938ca97c75386649f62f32fbd2` |

Both images passed **15 installed native/source controls with zero skips** through their normal Python 3.12 package/native copies; the verification image used pinned pytest 8.4.2. Its baked packaging batch passed **343 of 351 cases**, with **eight explicit skips**, across 16 modules as UID 1000, **without a checkout mount**. It exercised the genuine copied `CHANGELOG.md`, update checks and public permissions. This separate batch is not added to or substituted for the earlier Source06 6,214-pass CPU snapshot.

An initial CUDA-context probe on the serving image reported **15,868,952,576 bytes free** out of **16,584,343,552 total**, with Torch allocated/reserved bytes both zero. This is available startup memory, not loaded-model VRAM occupancy.

The fresh ordinary installed PID-1 CLI/API run passed all **seven functional groups** above with automatic expert caching, **full default prefetch**, four slots/context 2,048, INT8 K/V, YaRN-2, eager forwards, BF16 prompts, MTP-4/confidence 0.5 and test caps of five unfinished requests/32 HTTP connections. It reproduced token-ID/logprob repeats, legacy completion, `TFOK` then actual EOS, the recorded 16-token `ignore_eos` length result, pre-SSE JSON 400/503 refusals, four occupied lanes/FIFO fifth/cancellation recovery and final zero logical owners. SIGINT and both children exited zero; processes/container retired without cleanup errors.

That functional operation took **359.99 s**, including model startup, prompt warmup and first request-kernel compilation. **349 running samples** observed a cgroup peak of **46.036 GB** within the **56 decimal GB/no-swap budget**, with no sampled swap/OOM events; sampling ended before final retirement, so this is not a full-shutdown peak claim. The expert GPU pool held 4,632 cells. This is functional/source/resource evidence, not a new tokens/s or tail comparison, full-context/all-codec qualification, BF16-equivalence or broader answer-quality claim. Default INT8/full-prefetch serving retains the original decoder policy.

All scoped candidate, source, build, native, packaging and fresh API gates are complete. The performance tables retain their original Source06/private comparison identities and limits. This closing result update changes documentation only; it leaves the qualified runtime code unchanged. A subsequent rebuild must record its own artifact IDs rather than reuse these digests as aliases.

### Eight V100s (SM70)

#### DeepSeek-V4.1-Flash on eight V100s (2026-11-21)

Long-context and strict-tool decode (2026-11-28): at C1, sampled DSpark decode
measured 85.0 tok/s at 4K and 77.7 at 1M context (base 83.8 and 64.7), and
single-row decode measured 62.0 tok/s at 1M. Strict-tool requests no longer
take the host sampling path while their grammar is idle; one measured 30.7 to
112.5 tok/s. See the [DeepSeek recipe](../recipes/deepseek-v41-v100.md#experimental-dspark-at-native-context).
The recipe also records a private DSpark scheduler comparison setting; the
[verified 16-lane W8 profile](deepseek-v41-v100-diary.md#verified-16-lane-w8-profile) records its measured selection.

The SM70 target follows the checkpoint's hierarchical decoder indexer.
Layer 20 publishes candidate blocks for later reindexing layers. Source
`4fc31cf2` passed native startup and cutoff checks for both KV modes on eight
V100s at 185 W with ETP4 and 128K context. The RotorQuant quality comparison
had seven equivalent and five inconclusive checks, with no established
regression. The complete 8K throughput comparison was deferred.
[Decoder indexing](../recipes/deepseek-v41-v100.md#decoder-indexing)

The development profiler `tools/ds41_profile.py` takes its text input from `--corpus TEXT_FILE`. Its ranks start
through the same NUMA pre-exec (`RANK_NUMA_EXEC`) and device selection as `tools/launch_cuda_tp.py`, so profiles
run under the production rank placement.

The optional native-context RotorQuant profile at `20862048` funded nine
1,048,576-token windows on eight V100s at 185 W with TP8/ETP4. The native
engine completed a full history and the live API passed context and short
streaming checks. [Native-context profile](../recipes/deepseek-v41-v100.md#experimental-native-context-window-funding)

The same full-window profile supports the TP8 vision tower. The planner
sizes the pool after loading the tower and drafter. Experimental DSpark
remains available for eligible greedy and sampled requests, including
grammar-constrained output, background requests and image input. Up to five
streams share one verify vector, with the depth set by how many share it
(5, 4, 3, 2, 1 drafts for one to five streams; `--mtp-drafts 5` or omitted).
Above five decoding streams, five draft at depth 1 (foreground first) and the
rest decode ordinarily. A stream that decoded ordinarily drafts again when it
regains a seat, with a restarted draft window. `/v1/stats` reports accepted
draft counts per vector width. The eight-GPU measurement of this policy is
pending. The eight-V100 vision deployment
funded seven native-context lanes and passed a 25-image API smoke test with one
shared context budget for image, text and reply tokens.
[DSpark admission diagnostics](../recipes/deepseek-v41-v100.md#experimental-dspark-at-native-context)
can identify request-local exclusions while the server is using ordinary decoding.
[Launch and validation scope](../recipes/deepseek-v41-v100.md#image-input---vision)

The expert-balancing development branch accepts an explicit per-layer placement
for ETP1, ETP2, and ETP4 before startup graph capture. Native quality and
performance qualification is pending. [Expert placement recipe](../recipes/deepseek-v41-v100.md#routed-expert-placement)

Live expert balancing is the DeepSeek TP8 serving default in this
development branch. It applies eligible placements at an in-service
maintenance boundary, at most hourly, with decode weighted three times prefill
and route counts that persist across restarts and are shared by every ETP
degree. Once the saved routes cover one half-life, startup applies a placement
planned from them before the expert weights load; `/stats` reports its imbalance
and progress. `--no-expert-balance` disables it. The `dcce7d0c`
ETP4 transition passed with the generic 2,048 MiB allowance. [Live placement settings](../recipes/deepseek-v41-v100.md#routed-expert-placement)

The integrated candidate uses a 1,536 MiB allowance for the exact
ordered 48-capture catalogue in the 32-lane native-YaRN 128K H64 text profile
with an explicit 16 GiB host prefix tier. The 2.5 GiB prompt reserve stays
separate. The standalone `f9606970` test observed 11,554,240 KV tokens.
Live-placement, pressure, quality and serving verification with live balancing
and this allowance are pending. [Graph expansion and qualification steps](../recipes/deepseek-v41-v100.md#experimental-decode-graph-memory-allowance)

New CUDA lane for DeepSeek-V4.1-Flash-1017 GGUF (GSQ-RCO IQ2_XXS backbone; the IQ4_NL Engram table stays in host RAM),
TP8 attention/dense and ETP4 x EP2 routed experts, up to 32 streams. It uses startup decode graphs, the friend's EM3
decode experts and TurboMind lattice prefill experts (with an exact weight decode), fused sparse prefill attention,
prefix points at message boundaries with the pinned host tier, and the 175 ms decode-during-prefill policy. On SC117
(180 W, image `67b43e682057`, source `aef6e42a`, `--parallel 32 --context 65536`), the 10-cell greedy screen measured
30% to 177% higher prefill and higher whole-run output in every cell against the frozen 1Cat-vLLM deployment.
Median per-user decode was higher at C1 and C8 4K and lower in the other cells. At C32 16K it measured 10.1 vs
27.2 tok/s per user, with all 32 replies streaming concurrently on ProviderOne and at most two in the reference run.
The largest cell p99 inter-token gap was 177.5 ms. The standard short-prompt NLL test was bitwise unchanged
after correcting sequence-parallel expert routing. On the larger 268-document corpus, prefill NLL rose by
0.00190 nats/token against the historical `p1` build, with the increase concentrated in prompts of 1,024 tokens
or more. Overall early-decode NLL met the equivalence criterion. The [recipe](../recipes/deepseek-v41-v100.md)
gives the intervals and measurement scope. DSpark drafts were not part of that screen; later DSpark results are in the dated sections above.

The normal CUDA server exposes exact chat token counts, renderer capabilities and request
statistics to [Harness and other API clients](../recipes/deepseek-v41-v100.md#launch).
Development source also accepts strict function tool schemas in the native DSML format through
the standard CUDA API. The [verified W8 deployment checks](deepseek-v41-v100-diary.md#verified-16-lane-w8-profile) covered strict-tool output on the full checkpoint.
[Strict function tools](../api.md#strict-function-tools)

The native DeepSeek-V4.1 renderer tells clients discovering through
`/v1/tokenize` to retain assistant `reasoning_content` when both replay routes
verify. Plain thinking requests still prune older reasoning, while requests
that advertise tools keep it. [CUDA tokenizer discovery](../api.md)

The CUDA DeepSeek-V4.1 chat path preserves multipart tool results and explicit
tool namespaces. Unconstrained replies use the generated token IDs to recognize
DSML and thinking controls. Ordinary token sequences that spell those controls
remain text. [Messages and tools](../api.md#messages-and-tools)

On the same eight-V100 setup, fixed-order prefill RMS raised geometric mean prefill throughput **1.21%** across
the ten text cells against `aef6e42a`. Target log probabilities matched bit for bit across all twelve scoring
checks. The accepted C1/16K median decode tradeoff was **0.13% slower** over eight matched sessions. The C32/16K decode
comparison remains inconclusive. [Fixed-order RMS measurements](deepseek-v41-v100-diary.md#fixed-order-prefill-rms)

Image input (`--vision`, the mmproj named in `config.json`) is served through OpenAI `image_url` parts. The TP8
tower gathers FP16 features so each projection accumulates over its full input dimension in FP32. In repeated
SC117 sessions at 32 lanes and a 65,536-token context before the sequence-parallel routing correction, median cold image TTFT fell from about 1.15 s to 0.68 s
for one 994-token image and from 3.86 s to 1.98 s for four. The shared KV pool grew from 6.68M to 7.70M tokens.
Both extreme image orientations and all seven image checks passed. The greedy chat and private text scoring
receipts matched the rank-0 tower build exactly. The [vision qualification](deepseek-v41-v100-diary.md#tp8-serving-qualification)
records the C32 decode timing and mixed-stream results.

#### Gemma 4 on eight V100s: prompt reuse, sampled drafts, `--parallel` (2026-11-19)

The eight-V100 Gemma 4 provider now serves through the shared CUDA scheduler (`--parallel N`, batched decode
rounds), reuses prompt prefixes automatically and drafts sampled requests with DFlash
([recipe](../recipes/gemma-4.md#eight-v100s-tp8etp4), [design](gemma4-sm70-concurrency.md)).
Measured on eight V100-SXM2-32GB (image `4b2661d8`, `--context 262144`, INT8 DFlash 5 rows, Harness T4 template,
thinking on; previous engine `3f49a0b2` vs this change, one session each):

| | previous | this change |
| --- | ---: | ---: |
| C1 sampled decode, 4K / 16K prompts (tok/s) | 202 / 184 | 235 / 219 |
| C1 greedy decode, 4K / 16K (tok/s) | 263 / 234 | 268 / 238 |
| C1 prefill, greedy 4K / 16K (tok/s) | 5,917 / 5,452 | 5,816 / 5,404 |
| Multi-turn chat, later-turn TTFT median (two interleaved conversations, 7-11K-token prompts) | 1.59 s | 0.19 s |
| Exact repeat TTFT | 1.48 s | 0.013 s |
| Chat decode median (thinking text, T 1.0) | 190 tok/s | 290-300 tok/s |

Replies are unchanged: greedy and seeded sampled chat replies equal the previous engine's (23/23), drafted sampled
replies equal `"draft": false` replies, and replies resumed from a kept prefix (in place, forked, exact repeat,
extensions) equal cold replies bitwise, because kept states sit on prefill chunk boundaries. Teacher-forced exact
repeats score identically to cold on quality corpus v2. Multi-request results are listed in the
[concurrency note](gemma4-sm70-concurrency.md#validation). Later the same day, measured row tiles for the
multi-row decode kernels (replies unchanged, 23/23) raised per-request greedy 4K decode at `--parallel 8` from
271 / 139 / 113 / 63 to 284 / 187 / 124 / 67 tok/s at C1 / C2 / C4 / C8 (A B B A, same image).
The two per-layer cross-rank sums of decode rows (attention output [rows, 2816], FFN [rows, 2, 2816]) take a
rank-ordered FP32 bulk all-reduce from 16 attention rows and 8 FFN rows instead of the all-gather of every rank's
FP32 partials: the same rank-0-first FP32 adds the tail kernels performed on the gathered partials, so the sums are
bitwise unchanged per row (signed zeros, NaN, infinities and subnormals included; the tails then read one summed
input). Fewer rows kept the gather, which measured faster there (since 2026-12-20 the low-latency FP32 row
all-reduce takes attention 4-25 and FFN 2-12 rows, and the bulk thresholds are 26 / 13 rows: C1 sampled
+4.0%, C2 +3.5-5.3%, prefill unchanged, details in docs/records/gemma4-sm70-concurrency.md). Per-request decode at `--parallel 8`, INT8 DFlash 3 rows, 4K prompts (B A A B on python-0.6
`11b01918`, image `4b2661d8`): greedy C1 / C2 / C4 / C8 294.0 / 199.6 / 128.0 / 78.0 -> 294.3 / 199.0 / 133.4 /
84.1 tok/s, sampled 252.9 / 173.8 / 108.1 / 65.3 -> 253.3 / 173.8 / 114.3 / 68.8; prefill unchanged; greedy and
seeded sampled replies identical (23/23).

#### Gemma 4 26B-A4B AEON NVFP4 on eight V100s (2026-11-15)

The [throughput checkpoint](gemma4-sm70-throughput-20261115.md) adds exact
vectorized prompt-weight decoding, ordered expert-output fusion, regional expert
packing, captured decode-input copies and faster streaming markup scans. Against
`98c535f6` with the same pre-existing local communication changes, three matched
HTTP requests per case measured 78.7%/75.2% higher complete-request throughput
at 4,010/16,010 prompt tokens with DFlash, and 86.4%/79.2% with serial decoding.
All 15 replies and token counts matched in each mode. Quality acceptance uses
the project's nats/perplexity comparisons; identical output is not a requirement.
These are warmed-model, fresh-prompt
measurements at 32K allocated context, not cold-start or full-context qualification.
The note records source identity, runtime, numerical checks and outstanding work;
the older measurements below retain their original scope.

A subsequent DFlash context-KV packing change measured additional matched HTTP
gains of 0.08–2.64% with the INT8, five-row drafter and 0.55–4.28% with the BF16,
16-row drafter. Its [separate validation](gemma4-sm70-throughput-20261115.md#dflash-context-kv-follow-up)
records quality, added memory and mixed synthetic timing results; these gains
are not folded into the earlier checkpoint percentages above.

The [five-row decode follow-up](gemma4-sm70-throughput-20261115.md#five-row-decode-follow-up)
specializes the native W4, BF16, INT8 and router kernels while retaining their
arithmetic and other row-count paths. It adds no serving flag or precision change.
The validation note separates complete-request, prefill and decode timings,
records both drafter formats, and retains the source-mounted qualification limits.

Throughput candidates are now judged on the whole
[serving matrix](../benchmarking.md#serving-matrix-prefill-and-decode-across-concurrency-and-prompt-length)
(`tools/matrix_benchmark.py`): 8,192-token prompts at C1, C2, C4, C8 and C16,
using greedy and default sampling. `plan --deepseek-v41` uses the native CUDA
encoder, `compare --aggregate-decode` adds cohort decode to the scoring rule,
and `summary --gaps --json` reports stream delivery gaps from saved runs.
The predeclared per-cell scoring rule rejects any cell regression. The
[`0913d721` baseline](../benchmarking.md#gemma-4-sm70-baseline-at-0913d721-2026-11-15)
at `--context 66048` measured C1 prefill of 4,970 → 3,862 tok/s and greedy
DFlash decode of 235 → 183 tok/s from 4K to 64K prompts (sampled serial decode
186 → 153 tok/s); C > 1 cells await multi-lane serving.

A DFlash depth sweep on the historical 4K–64K matrix (source `cd227249`, same server settings,
C1 greedy, five repeats a session; acceptance and engine round time shown from
4K to 64K) selects `--draft-rows 3` under the session scoring rule:

| `--draft-rows` | Decode tok/s 4K / 8K / 16K / 32K / 64K | Accepted per round | DFlash round, ms |
| --- | --- | --- | --- |
| 2 | 229.1 / 220.0 / 215.5 / 203.2 / 189.9 | 0.66 → 0.59 | 7.25 → 8.35 |
| 3 | 241.7 / 227.9 / 221.4 / 211.2 / 192.7 | 1.03 → 0.84 | 8.40 → 9.55 |
| 4 | 241.1 / 229.3 / 219.6 / 210.0 / 189.8 | 1.22 → 0.96 | 9.22 → 10.33 |
| 5 (previous default) | 236.1 / 222.1 / 212.6 / 203.2 / 182.0 | 1.30 → 1.02 | 9.76 → 11.08 |

Rows 3–5 are geometric means over two server sessions (ten repeats); rows 2
over one. Scored with the server session as the unit (each arm's sessions plus
the other identical-configuration sessions as calibration) and swept upward to
the first slower setting: 3 rows beat 2 (aggregate decode 1.034, 95% interval
1.030–1.039), and 4 rows decoded 0.995 (0.992–0.999) of 3 rows, so the sweep
stops at 3 rows; 5 rows decoded 0.968 (0.964–0.973) of 4. Against 5 rows, 3 rows
decoded 1.038 (1.033–1.042) faster with every decode cell a gain and no prefill regression
(superior); 4 rows decoded 1.033 (1.028–1.037) faster, but its 4K prefill cell
scored 0.987 (familywise 0.975–0.999), so that pair is mixed. Prefill
aggregates stayed within 0.992–1.003 with intervals including 1. The first
scoring of this sweep paired repeats inside one server process, called 3 and 4
rows tied and scored process-to-process prefill shifts of about 1% as
regressions; it is superseded. Every greedy reply was token-identical to the 5-row baseline
(2–8 rows keep DFlash equal to serial decoding); sampled requests decode serially
and do not use the drafter. The SM70 provider's default is now 3 rows.
Scope: long-prompt summaries at C1 only; short chats, C > 1 and the 262,144-token
context were not re-scored.

`AEON-7/Gemma-4-26B-A4B-it-Uncensored-NVFP4` (revision `90c8601b`) with
`z-lab/gemma-4-26B-A4B-it-DFlash` (`77d42027`) runs on the eight-V100-SXM2-32GB
host through `tools/launch_cuda_tp.py` and `--tp 8`
([recipe](../recipes/gemma-4.md#eight-v100s-tp8etp4)). Numerical profile
`gemma4-sm70-w4a16-v1`: original FP4 codes and E4M3 block scales decoded exactly
in-kernel, FP16 prompt-projection inputs and FP32 small-row GEMV inputs (the
checkpoint's calibrated FP4 activation math is SM12-only), FP32 residual stream,
norms and cross-rank sums, FP16 KV, original BF16 tied head and router.

Measured on source `6979425e` (working-tree snapshot in image `cf8c0ff6`),
`TF_SMALL_GATHER_BYTES=262144`, C1, greedy, `--parallel 1`, context 32768,
streaming chat with thinking off (decode = (N-1) / first-to-last content delta,
512 tokens); single runs, descriptive rather than qualified:

| Path | Decode tok/s | Cold prefill tok/s |
| --- | --- | --- |
| Serial, CUDA graphs | 189 (prose), 190 (list) | 2,388 at 4K, 2,414 at 16K |
| DFlash depth 4 (`--draft-rows 5 --drafter-bits 8`) | 320 (code), 210 (prose), 202 (list) | same |
| DFlash `--draft-rows 8` | 307 (code), 174 (prose), 166 (list) | same |
| 1Cat-vLLM v1.5.2, TP1 (its only loading layout), no drafter | 65 | 527 at 4K |

The earlier `eda379e2` measurement (non-streaming timing) was 98-112 serial and
146-300 DFlash tok/s.
Greedy serial and DFlash replies were identical on five prompts x 256 tokens;
staged one-row and five-row target forwards produce bitwise-equal logits and
taps. On the Gemma-tokenized quality corpus (7,517 teacher-forced tokens), mean
per-token |log-probability difference| from an independent exact FP32 W4A16
reference is 0.364 (chat 0.105) versus 1Cat's 0.434 (chat 0.144). Chat and raw-completion SSE stream per verified round (a raw prompt that ends
inside an opened channel keeps the chat holdback; [API](../api.md)). Pending:
image/video input, `--parallel` above 1 and native 262,144-token qualification
(`--parallel` superseded 2026-11-19: 1-32, see above).
Sampled requests decode serially (superseded 2026-11-19: sampled requests draft with DFlash, see above): a
rejection-sampled DFlash trial (seeded
replies reproducible) measured 187/123/112 tok/s (code/prose/list) against
171/154/179 serially, and an adaptive switch to serial did not beat serial
either, so it was not adopted. `--no-graphs` serves eagerly with the same greedy
replies.

#### Flash Next mixed GGUF on eight V100s

These Flash Next (Huihui GGUF) results predate the SC117 adaptive target below and
keep their original source, image and configuration.

**Flash Next on eight V100s (2026-10-24):** the native mixed-GGUF SM70 provider
uses the existing CUDA engine, scheduler and HTTP API, with FP16 execution and
FP32 recurrent state. The selected C22 configuration uses **stock MTP depth 3,
INT8 KV, and three equal 262,144-token context windows**, fully allocated on all
eight ranks with `--parallel 3 --kv-full-windows 3`. The existing 4 GiB device
floor and 2 GiB serving workspace remain protected. `/stats.capacity_plan`
reports admission and actual rank allocations.

Quiet single-client 128-input/512-output replies measured **54.04/54.42/59.78
decode tokens/s** with MTP. Cold 128-token prefill measured 58.2–58.6 tokens/s;
a repeated prompt reused 127 tokens with 0.139 s TTFT. These are short-prompt
measurements with a full reserved window, not262K generation measurements.
**100 single-request decode tokens/s remains unmet.**

DSpark remains maintained and selectable through `--draft-method auto|mtp|dspark`
and `--drafter /path/to/checkpoint`. Its best tested depth in the bounded 2/3/7
screen was 3, measuring 50.41/53.92/54.67 decode tokens/s with two fully allocated
262,140-token windows. MTP's three-slot run retained a repeated prefix that the
two-slot DSpark run evicted; these screens do not isolate a method-only gain.
Compose exposes method/checkpoint/depth/confidence and equal full-window counts.

The C21 target arithmetic passed the unchanged 325 + 389 teacher suites, with
mean KL 0/0.00002549, perplexity 1/1.00004297 and full top-1 agreement. C22 changes
allocation, validation and scheduling while retaining that arithmetic. Its
installed checks passed 2,679 CPU and 338 GPU cases. Actual three-window MTP and
six-slot DSpark serving passed all 9 serial/draft pairs, 12 baselines, complete
concurrent responses, SSE, cancellation and prefix recovery. This is relative
INT8-cache quality evidence, not FP16/HF equivalence or full262K quality coverage.
The expert-parallel trial failed quality gates; the TP4 graph-memory trial
refused startup budget. Both are closed and unselected.

At that closeout the plain installed service was healthy on port 8000; all four benchmark outputs
and three simultaneous complete responses matched the qualified candidate. The
four closeouts were complete; the optimization goal was paused at the agreed
stopping point with 100 tokens/s unmet.

[Build and selected configuration](../../deploy/v100/README.md),
[quality, allocation, workload and experiment evidence](v100-flashnext-validation.md).

**RotorQuant Q4 on V100 (2026-10-25):** native SM70 now supports the existing
`rotorquant-signed128-4` and `rotorquant-signed64-norm4` cache formats,
independently for K/V. Both preserve the fork's packed descriptors and use fused
preparation, packed native attention, FP16 working operands and FP32 reductions.
Four equal **262,144-token windows** were physically allocated on every rank.

The signed128 mode passed 21 live serial/MTP comparisons, four concurrent
replies, SSE, cancellation and recovery. Its quiet 128-input/512-output replies
measured **50.24–51.25 decode tokens/s**. Q4 uses cold prompt preparation:
cross-request prefix borrowing is unqualified and disabled; per-request KV
caching and MTP remain active. INT8/FP16 borrowing policies are preserved.

Q4 is a lossy choice, not quality-equivalent to INT8. On the fixed broader
389-step suite, signed128 Q4 measured perplexity ratio **1.00652** and top-1
agreement **97.43%**; norm-preserving Q4 measured **1.00804** and **97.69%**.
Both completed all 714 teacher steps but failed the old INT8 comparison gates.
The host then selected INT8. [Q4 evidence and limitations](v100-flashnext-validation.md#rotorquant-q4-on-v100).

The optional `--indexer-history ram` path keeps raw FP16 indexer history in
NUMA-local system memory, with bounded GPU ring/staging buffers; pooled indexer
keys and attention KV stay on the GPU. TP8 live checks passed four full INT8
windows and eight Q4 windows of 260,060 tokens, including exact same-format
replies, concurrency, streaming, cancellation and recovery. This establishes
capacity and those output checks, not a throughput gain or full-context payload
qualification. At that checkpoint the host selected **INT8, GPU history, three full
262,144-token windows** at the user's request. See the
[archive deployment procedure](../../deploy/v100/README.md#numa-local-indexer-archive).

#### SC117 adaptive path measurements

The standard [V100 phase benchmark](../benchmarking.md) reuses one loaded
service across levels 1, 2, 4, 8, 16, 24 and 32, within each profile's cap.
It reports prefill/decode CUDA-stream envelopes, separate native/client timings,
and coherent backend-owner overlap evidence. The first Q4 reference completed
levels 1–16 with verified active-owner overlap; 24 was intentionally cancelled
and 32 was not run so shared-path profiling could take priority. This does not
qualify a complete sweep or 32 simultaneously active requests. See the
[measured reference and limits](trials/sc117-benchmark-trials.md#first-sc117-q4-reference).

A later [complete grouped/reference short curve](trials/sc117-benchmark-trials.md#complete-grouped-and-reference-tile-short-curve)
completed all seven levels with matching backend-owner peaks. At 32 requests it
observed 19.9860 prefill and 8.6503 aggregate decode token/s (HTTP-wall 8.6590).
This single short-prompt run remains far below the earlier interim 4,500/450 goals; it is
not a matched gain, populated-long-history, quality or deployment-default qualification.
The [governing performance targets](trials/sc117-benchmark-trials.md#governing-performance-targets)
separately require over 250 C1 and over 600 C24 aggregate decode tokens/s with
Q8/native context, plus over 3,500 prefill tokens/s under a bound workload.
These short Q4 results do not qualify those workloads.

A subsequent [batched-normalization trial](trials/sc117-benchmark-trials.md#batched-global-normalization-trial-selection-held)
observed higher rates at all seven levels, but selection is held: only 74/87
outputs and 72/87 proposal-work records match the baseline. The cause is
unresolved; this is not an accepted gain, quality result or default promotion.
A private [same-input normalization witness](trials/sc117-benchmark-trials.md#private-same-input-normalization-parity-witness)
is available for diagnosis; its comparison fences invalidate all performance
timings. After the first run failed retirement verification, a leader-first
shutdown rerun passed all 87 HTTP requests and produced all eight closed,
nonfailed summaries with zero same-input/result/status mismatches across
47,872 helper calls. This observed parity does not explain the prior 13 output
differences; selection remains held.

The [first combined Graph/gate-up short curve](trials/sc117-benchmark-trials.md#combined-graph-islands-and-grouped-gateup-short-curve)
completed all 87 requests and seven levels through 32 active owners, with all eight
ranks' three Graph roles exercised and closed under the provisional trial budget.
C32 recorded 26.0115 prefill and 10.8023 aggregate decode token/s. This is one
descriptive run, far below the earlier interim 4,500/450 goals; historical prompt-aligned outputs
still differ, and unmatched warmups prevent a controlled comparison. Quality,
matched resource/performance selection and default promotion remain pending.

The [balanced C1 grouped-expert/R4096 trial](trials/sc117-benchmark-trials.md#grouped-expert-and-larger-prefill-c1-comparison)
recorded 3.06 times the control's prefill rate on 1,024/32 requests. Decode
remained uncertain near two tokens/s; quality and deployment gates remain open.

Native owner-attention controls passed on V100, but nonuniform comparisons are
not bit-exact; [full-model qualification remains open](v100-adaptive-validation.md#shared-owner-attention-diagnostics).
The [first matched owner-attention pilot](trials/sc117-benchmark-trials.md#matched-owner-attention-pilot)
records higher trial rates and changed concurrent outputs; repeatability and
quality acceptance remain pending.

With an `observed-demand-v1` catalogue that captures full-width keys
`(participants * (depth + 1), participants)`, multi-request decode pads verify
and batched MTP-refresh windows whenever the round's exact key is absent, up to
the smallest captured key of at most depth + 1 rows per window (full-width or an
intermediate key), so variable draft counts replay captured graphs instead of
running eagerly. Padded rows are never accepted; see
[full-width frames](trials/observed-graph-demand.md#full-width-multi-request-frames).
Adding intermediate verify `(ceil(3.5p), p)` and MTP-refresh `(3p, p)` keys for
p = 2..24 (125 keys) raised the greedy serving-matrix decode_median aggregate
1.089x (95% 1.047-1.132; C1/C8/C16/C24 x 4K/16K, two sessions per arm, no
regressed cell, C1 unchanged) on 8x V100 TP8/ETP4 MTP4 conf 0.7, INT8 KV,
24 x 262,144 windows ([intermediate row keys](trials/observed-graph-demand.md#intermediate-row-keys)).
Roles whose attention captures inside the round graph now capture each key once
(no separate piecewise program), about halving exact-graph memory (the 125-key
catalogue took 4,458 MiB per rank with both captures; a 129-key superset now
takes 2,416 MiB). With verify `(3p, p)` and `(4p, p)` keys added for every
p = 2..24 (171 keys, 3,794 MiB) the greedy serving-matrix decode_median aggregate
rose 1.032x (95% 1.011-1.052; 4K/16K x C1-C24 on the CPython 3.15 image, two
sessions per arm, no regressed cell, C1 unchanged); 32 lanes still cannot cover every
participant count in its 822 MiB grant, so 24 lanes remains the production
configuration ([round-only capture](trials/observed-graph-demand.md#round-only-capture)).
The selected 171-key catalogue and native preparation ship as a tracked packet
with a manifest generator for an actual checkpoint
([measured SC117 configuration](../../deploy/v100/history/sc117-qualification-2026-10.md#measured-sc117-configuration)).
Descriptive single runs (Source40 `cf8c0ff6` + overlays, 8x V100 TP8/ETP4, MTP4
conf 0.7, 64-token prompts, 400 greedy tokens, 79-key catalogue) moved aggregate
decode from 47.3/25.2/35.0/52.4/73.1 tok/s to 47.3/58.6/77.0/103.0/127.7 tok/s at
C1/C2/C4/C8/C24 (C16 124.2). The C1 greedy oracle is unchanged; concurrent
outputs were not C1-identical before or after (batch-dependent numerics).
A one-launch-per-State GDN accepted-prefix replay (`cuda/sm70/gdn_replay_many`,
bitwise the per-layer replay) and a vectorized greedy gathered-candidate chooser
then gave 48.7/61.7/82.7/112.5/129.7/142.7 tok/s at C1/C2/C4/C8/C16/C24 on the
same setup (C1 oracle unchanged).

SM70 GDN prompt chunks of 64 or more rows (outside graph capture) now run
`cuda/sm70/gdn_prefill_split.cu`, a three-kernel form of the serial chain kernel
that spreads each value head's state rows over the whole GPU instead of one
1024-thread block per head. Its outputs, sums, final state and replay saves are
bitwise the serial kernel's (isolated V100 check over four chained 1024-row chunks
and edge cases; maintained by `tests/cuda/test_sm70_gdn_split.py`, which passes on
V100 in the SM70 image); a TP8 1024-row chunk takes 0.64-0.72 ms instead of
4.6-5.4 ms (GPU-state dependent; 6.4-8.2x in the same run). Shorter
decode chains and captured graphs keep the serial kernel. Descriptive cold C1
prefill on the setup above (seeds 601/602/611, 1024-row chunks) rose from
1468/1517/1502 to 1686/1782/1842 tok/s at 4K tokens and from 2054/2101/2094 to
2505/2514/2533 tok/s at 16K; the C1 greedy oracle is unchanged.

SM70 GGUF startup (2026-11-14, SC117 IQ3_S TP8/ETP4 MTP4 with an execution-profile
manifest, 8x V100, warm page cache and extension cache) fell from about 445 s to 124 s to
ready. Pre-weight setup went from 58.8 s to 17.4 s (the GGUF header is parsed from memory and
reused in process only after an exact header-byte and size check; the Triton library digest
runs outside the shared driver lock; cheaper header audit). Weight loading went from 39.3 s to
16.8 s (pinned page-cache staging with byte-exact row selection on the device). The 79-key
exact-graph capture now takes about 50 s (n-gram prime constants are cached instead of
recomputed per State reset). `--execution-profile-manifest` no longer SHA-256-hashes GGUF
payloads (previously ~170-270 s on the 55 GB shard): GGUF artifacts are bound by size, opened
file identity and the digest of their exact header bytes; metadata, source and loaded
libraries are still content-hashed. Manifests must declare `{size, header_sha256}` for `.gguf`
artifacts. Nothing is cached on disk; golden output identical; C1 decode and 4000-token
prefill unchanged or faster.

Tensor-parallel scheduler control frames now travel over same-host FIFOs
(`cuda/control_pipes.py`): rank 0 sends each command and collects each follower's
acknowledgment through one FIFO pair per follower; the rendezvous Store is used once at
startup, followers on another host keep the Store protocol, and a closed pipe end reports a
departed rank (including a leader that dies before its first command) instead of waiting.
The per-operation state digest uses the C JSON encoder. Descriptive same-day runs (Source40
`cf8c0ff6` + overlays, 8x V100 TP8/ETP4, MTP4 conf 0.7, 64-token prompts, 400 greedy tokens,
seeds 501/601/602/611, two passes each) moved C1 decode from a mean of 49.1 to 52.9 tok/s with
every seed/pass pair improving; C8 unchanged; the C1 greedy oracle is unchanged.

SM70 decode verify kernels: the MoE router computes up to eight rows per CTA from one register
copy of the FP32 router weights, bitwise equal to the per-row FP32 GEMV reference, and is
selected by default. Decode-sized expert grouping is one kernel. The RN decode attention QK pass
spreads key tiles over 16 CTAs per row and replays the serial (m, l) recurrence in its original
order (bitwise; 5.6-13x faster per layer from 200 to 2048 keys). The TP8 shared expert runs as a
two-launch FFN (`cuda/sm70/shared_ffn`) with the reference operation boundaries; only the FP32
summation order changed, and its error against FP64 equals the cuBLAS program's. Descriptive runs
(same setup): verify graph 28.1 -> ~20.4 ms and 2730 -> 1567 kernels; C1 about 49.5 -> 56 tok/s;
C8 115 -> 134-137; 3000-token prompts 55 -> 75 tok/s. The C1 greedy oracle is unchanged by the
bitwise parts; the shared-expert change alters one of six oracle prompts after 90 characters
(coherent); teacher-forced quality comparison pending.

Text coordinate frames (decode verify, MTP refresh and each MTP draft step) are written
directly into the compact indexer's coordinate storage: each window is validated as in the
paid host-coordinate stage, then written with one asynchronous H2D copy without a stream
synchronization, and its proof is bound to the written storage after all writes; media frames
keep issued device sources and the packed copy. Same-server A/B on 3db2bc68 (m-profile7h):
C1 decode over seeds 501/601/602/611 x2 rose from 58.97 to 62.28 tok/s (8/8 pairs positive),
C8 from 143.5/138.2 to 152.9/150.6 tok/s; greedy golden outputs identical.

Per-layer tensor-parallel partials of 5-22 rows are reduced with a small row all-reduce on the
NVLink mailboxes (`comm.all_reduce_rows`: rank-ordered FP32 sums rounded once to FP16, bitwise the
gathered consumer's result) instead of being all-gathered as FP32; `TF_SMALL_ALLREDUCE=0` keeps
the gather. Single runs on 8x V100 TP8/ETP4: C4 113/109 -> 118/121 tok/s, C8 144/146 -> 148/148,
C1 unchanged, greedy oracle identical. The all-reduce admits rows while its mailbox regions fit
`TF_SMALL_GATHER_BYTES` (rows <= 22 at 131072, <= 45 at 262144); with 262144 it also covers C8's
40-row verify, and one A/B on the same HEAD snapshot (d7a90544, m-profile7h, new 56-core host) gave
C8 153.3 vs 147.7 tok/s mean of 5 and 4 runs (C1 and C4 unchanged within noise, greedy oracle
identical), so 262144 is the measured choice for SC117 TP8 serving with the all-reduce.

Decode partials of 33 or more rows (C8's 40-row verify, C16/C24/C32's 80/120/160 rows, which previously
fell back to an NCCL FP32 all-gather past the LL mailboxes) use a bulk row all-reduce on the same
NVLink routes: the same rank-ordered FP32 reduce-scatter and single FP16 rounding (bitwise the
gathered consumer's result), but payload moves as plain 16-byte stores in four row chunks, each
published by a flag with the system-scope release/acquire pattern (`fence.acq_rel.sys`,
`ld.acquire.sys`). Prompt rows keep their existing sums. `TF_SMALL_ALLREDUCE_BYTES` sets its per-rank
FP32 partial ceiling (default 1,638,400 = 160 x 2560 rows, rounded to a multiple of 16 x world; `0`
disables; at most 8 MiB); it applies only where `TF_SMALL_GATHER_BYTES` enables the mailboxes, and only
the tensor-parallel communicator allocates it (14.1 MiB per GPU at the default on the 8x V100 cube
mesh). That allocation happens when the engine opens the communicator, before it samples device memory
for admission, so admission's physical-free sample already excludes it. In-graph on 8x V100-SXM2
(image `4b2661d8`, [rows, 2560], 8 processes), bulk vs LL: 17/24/28 rows 33/36/40 vs 23/30/34 us,
32 rows 40.3 vs 40.4 (tie, LL kept), 36/39/40 rows 41/42/45 vs 46/51/52 us; past the LL mailbox,
64/80/120/160 rows 52/60/77/94 us vs 82/94/132/150 us for the NCCL all-gather alone (gather plus an
8-partial sum 110/124/162/195 us). One fast pair on SC117 TP8/ETP4 MTP4 with the first version
(threshold 40 rows, 120-row ceiling; base d718cc9b, `fb-base-t07a642cb4063-prod` vs `fb-dec8-bulk`):
decode geomean +1.96% (trimmed +1.45%), C16 4K/16K +1.3/+5.6%, C24 +4.9/+2.3%, C8 +1.5/-0.6%, C1
+0.4/+0.6%, prefill +0.05%; greedy golden identical. The 33-row threshold and the 160-row ceiling are
bitwise extensions justified by the in-graph timings above (C32 is not yet in the fast decision run).
`tests/cuda/test_sm70_small_gather.py` checks it bitwise against the gathered oracle (5-160 rows,
eager, in-graph, near generation wrap). A communicator opened with `row_reduce=True, fp32_rows=True` (the
eight-V100 Gemma 4 provider's) sizes its phase-2 slots for FP32 sums as well (15.6 MiB per GPU at the default
ceiling) and also serves `NCCL.all_reduce_rows_f32`: the bulk kernel's FP32 instance
(`bulk_allreduce_kernel<true>`), with the FP32 sums as its output (16-byte phase-2 words), bitwise the gathered
partials summed rank 0 first. The test checks it at 1-73 rows of 2816 and 5632 columns with signed zeros, NaN,
infinities and subnormals, eager and in-graph. The FP16 bulk, LL all-reduce and small-gather kernels compile to the
same SASS as before (sm_70, image `4b2661d8`), so Flash Next's collectives are unchanged.

The [2026-11-15 pending-experiment closeout](verification-sc117-optimization-closeout-20261115.md)
retains the verified runtime: quantized dense and fused-HC prototypes were not adopted, and the
device draft chooser had identical measured quality but mixed workload performance. Its queued
A/B used 131072-byte mailboxes and does not qualify the recommended 262144-byte configuration.

SM70 decode-size (<=32-row) grouped MoE down projections now take the staged
integer path on the rank-sliced ETP4 banks that SC117 actually holds. A 160-column
slice of a 640-column IQ4_NL or Q2_0 row is 90 or 54 bytes, a stride that is 2
mod 4, so every such bank previously fell back to the one-warp WMMA kernel
(`expert_down160_grouped`, ~3.2 ms per C1 verify on one rank); halfword-aligned
staging admits these strides. IQ4_NL (and other non-Q2_0 kinds) keep the int16
activation/dp4a path; Q2_0, whose FP16 coefficients were already exact, forms
exact FP32 coefficients and multiplies unquantized activations so its error does
not rise. Isolated V100 check on sliced banks (FP32 output, error vs FP64 on the
kernel's own activation): IQ4_NL 2.1e-4 -> 3.0e-5, Q2_0 3.3e-7 -> 1-2e-7; down
time per call at 1/5/32 rows 31-36/102/717-733 us -> 8.2-8.6/31-32/130-146 us
(`tests/cuda/test_sm70_decode_down_slices.py` bounds sliced IQ4_NL/Q2_0/Q8_0
outputs against FP64). Descriptive single runs on the setup above
(seeds 501/601/602/611, C1) moved decode from 49.5/49.6/50.0/41.6 to
51.5/48.6/52.4/43.7 tok/s; C8 (rows above 32 keep the prefill kernel) was
119.7/113.1 before and 116.8/114.8 after. As first committed, a token's down output
depended on its call's row count (Split 4 at 1-2 rows and Split 1 at 3-32 rows summed
K in different orders), so time-adaptive draft counts made C1 greedy output differ
between runs on one server (3 golden passes: 2 of 3 differed in two prompts). Both
splits now form the same four-part summation tree, so outputs are bitwise
independent of the row count (`test_decode_rows_do_not_depend_on_the_call_row_count`)
and three golden passes on one server are identical; Split 4 now serves up to 9 rows.
Down time per call at 3/5/9/10/20/32 rows moved from 20/33/61/70/102/146 us to
15/30/63/72/106/150 us (IQ4_NL) and from 20/26/57/61/91/129 us to 15/27/58/74/109/149 us
(Q2_0). The C1 greedy oracle differs from the pre-change record late in two of six
prompts (coherent; re-recorded).

**Cold and cached repeats (2026-11-16).** A repeated prompt now gets its first
request's greedy reply. A drafting prompt keeps its state one token before its end
(for a next turn); a repeat used to recompute that last row as a one-row prompt
pass, which rounds differently from the same row inside the first request's larger
pass, so 9 of 10 long cold/repeat pairs differed, first in that row's head logits.
The concurrent decoder now keeps the first request's prompt end with that state (the
state after the last row, its head-logit row and stream row), and an exact repeat
joins the rounds from it without a prompt pass (its `cached_tokens` is the whole
prompt). The end is kept only for drafting prompts outside DFlash2/DSpark and without
a retention policy (whose recovery pool admits one snapshot per prefix entry), and
it is dropped when another prompt resumes its point in place (that rewrites its last
row); a repeat then recomputes the last row as before. On 8× V100 TP8/ETP4, MTP4, INT8 KV (image `cf8c0ff6` with the source
overlaid, `m-profile7h`, 1,024 prefill rows): cold and repeat replies are identical in
all 20 cases of the long-context oracle (336–6,190-token prompts, two rounds, recorded
and re-checked in a fresh server); mean repeat TTFT fell from 0.54 to 0.10 s (4K, 3
prompts) and from 0.59 to 0.21 s (16K, 2 prompts); corpus-v1 teacher-forced NLL is
bitwise unchanged and cold TTFT is unchanged within cross-session noise (4K 2.25 vs
2.19 s, 16K 8.38 vs 8.24 s; one session each). Still open: concurrent replies differ from C1 replies (batch
numerics), a prompt that extends a kept point (a next turn, a shared prefix) is still
cut into different pieces than its cold prefill, and the single-request engine
(`--parallel 1`) still recomputes the last row. The serving matrix sends unique
prompts, so its cells contain no cache hits.

**Prefix cache: positive temperature, host-RAM tier, metrics (2026-11-19).** On
the optimized SM70 profile a positive-temperature request now reuses kept prompt
state like a greedy one (it used to prefill cold); cached-versus-cold NLL is
equivalent on decode rows for Q4 and INT8 KV ([API notes](../api.md)). A prompt
point the GPU cache drops by value (a slot reused, a point past the kept limit, a
resume in place rewriting longer points) is copied into pinned host RAM
(`--prefix-host-bytes`, on by default since 2026-11-20) and restored into a free slot
with the same history-page ownership when a later prompt extends it by at least 64
more tokens than any GPU-resident point; restored state is bit-identical to the
resident point. On 8x V100 (production Compose, a 4,883-token greedy prompt evicted
by 24 longer prompts) the repeat's first token came after 0.061-0.078 s from host
RAM against 1.80-1.82 s recomputed and 0.026-0.030 s still resident, for Q4 and INT8;
replies matched the cold one and a concurrent stream's decode gaps were unchanged. On the
production fastbench (unique prompts, so every eviction spills and nothing is
restored) 64 GiB cost prefill -1.1% and decode -0.9% geomean against the tier off even
with its copies on a side stream. Since 2026-11-20 a spill copies one run per layer
tensor instead of one per history page (coordinator ~3 ms per spill) and the tier is
on by default (64 GiB, at most a quarter of MemAvailable; `--prefix-host-bytes 0`
disables): the remaining cost, measured over two prod pairs, is prefill -0.9% and
decode -1.9% (trimmed geomeans; rq4: -0.7% / +0.1%), accepted for restores that take
0.16 s instead of 3.8 s for an 11.4K-token prompt.
Shared host rows (2026-11-20; image 4b2661d8 + python-0.6, 8x V100). The tier is
on by default, and a spill no longer copies rows the tier already holds for the same
conversation. On the Flash Next production fastbench, spill traffic fell from 48.1 to
36.6 MB/rank per spill, and the tier kept 188 entries in 6.9 GiB/rank instead of 169
in 8.0 GiB/rank. Throughput was unchanged within noise over two pairs (trimmed
-0.14% prefill, -0.16% decode). A host restore of a 12K-token, 8-turn conversation
reads up to 4 row extents: 75.1 ms median against 72.9 ms when every spill held all
its rows, with replies identical. On Gemma 4 (live configuration, 40 conversations x 3
turns), spill bytes fell 30% and the tier kept 107 entries instead of 66. Later-turn
TTFT median fell from 0.183 to 0.149 s.
A temperature-0.7 extension of a 14.6K-token prompt now starts after 0.31 s (5.16 s
cold). `/stats` `prefix_cache` reports lookups and hits/tokens by tier (resumed in
place, forked into another slot, restored from host) and the host tier's record;
Prometheus has `prefix_cache_tier_hits_total`, `prefix_cache_tier_tokens_total` and
`prefix_host_*`. Raising the GPU kept-point limit (8) was not adopted: a host restore
costs milliseconds, while each GPU point costs 14.6 MB per rank at 32 full windows.

**HTTP payload pool: per-configuration TP frame and header bounds (2026-11-19).**
The fixed host obligations behind the HTTP payload pool were sized for a 96 MiB TP
command/acknowledgment frame and the stdlib header parser's own limits (101 lines of
64 KiB): about 102 GB of RPC working set, 5 GB of native values and 28.5 GB of header
proofs at TP8 with 65 connections. The TP decoder now derives its command bound from
its logical context (1 MiB + 44 B/token + four times a 2 MiB grammar budget: about
20.6 MB at 262,144 tokens; media keeps 96 MiB) and caps acknowledgments at 64 KiB,
enforced before publication (an oversize request fails alone with a named error; a
structured-output/tool grammar above about 2 MiB of source is refused this way) and by
the control-pipe receivers before allocation; the certified HTTP handler reads at most
64 KiB of header fields (more gets HTTP 431). On 8x V100 (production Compose, Q4/32,
32 GiB prefix tier) the pool rose from 121.5 to 234.7 GB; `/stats` `host_payload`
lists the named obligations. The pinned prefix tier is also credited as materialized
now (it had been counted twice). Structured output and tool calls still run over TP.

**Prompt-pass host cost and rank placement (2026-11-16).** Three changes to the
Flash Next tensor-parallel path. (1) Each rank now binds all of its host threads to
the CPUs of its GPU's NUMA node at startup (skipped when a sealed NUMA plan already
placed the worker; logged and left unbound when the NVIDIA PCI topology is not
observable). Unbound rank threads migrated across both sockets. (2) Prompt-pass
tensor-parallel partials larger than the small-gather mailbox are summed by one NCCL
FP32 all-reduce and rounded once to FP16, instead of all-gathering every rank's FP32
partials (each rank moves about a quarter of the bytes and the write-back reads one
FP16 row set). The FP32 sum order is NCCL's rather than rank order; decode rounds and
small prompt pieces are unchanged. (3) Owner-attention descriptor rows are packed per
lane with NumPy instead of a per-row Python loop. On 8× V100 TP8/ETP4, MTP4, INT8 KV
(image `cf8c0ff6` with the source overlaid, `m-profile7h`, 1,024 prefill rows, 24 lanes at
262,144 context), the greedy serving matrix (two server sessions per arm, two repeats,
A B B A) scores *superior*: prefill aggregate 1.196× (1.179–1.212), decode aggregate
1.260× (1.252–1.268), no regressed cell; C1 prefill 4K 1,843 → 2,284, 16K 1,906 → 2,371,
64K 1,793 → 2,104 tok/s; C8 prefill 4K 847 → 973, 16K 1,318 → 1,549 tok/s (C8 cells
include the client's 503 resends); C1 decode 4K 52.5 → 65.7, 16K 40.0 → 56.5, 64K 39.1 →
55.7 tok/s; C8 decode per request 4K 21.3 → 23.8, 16K 12.7 → 14.2 (uncertain cells). Corpus-v1 teacher-forced NLL:
decode equivalent (+0.0012, CI [−0.0008, +0.0036]); prompt rows inconclusive (+0.0013,
CI [−0.0036, +0.0066]); golden-vg2 greedy replies identical; long cold/repeat replies
still identical to each other (their reference record predates the new prompt sums).

**Captured owner attention at every context (2026-11-16).** Decode verify and MTP
round graphs captured owner attention only up to 16,384 tokens of context: the
single-block indexer selector sorted at most 4,096 pooled groups, so past 16K every
verify and MTP step replayed piecewise with eager owner attention per layer (Torch
FP32 matmul scores and a stable argsort over all groups). The captured selector now
scores the pooled groups over up to 160 blocks per row (each group's arithmetic
unchanged) and takes the top 512 with `qsa_select512`'s exact radix selection
(numeric order, lower group first) from the decode buffers' existing score slab, so
the round graphs serve the whole context. Up to 16K its selections are bitwise the
previous ones; above 16K the native score order replaces the eager Torch order (no
less accurate against an FP64 evaluation, `tests/cuda/test_sm70_qsa_select_owned.py`).
One selector call costs 24-37 us at 4K instead of 330-400 us. The RN value kernel now
resolves a row's local keys once, stages each 32-key V tile through shared memory and
skips tiles holding only other owners' pages, and the RN score tiles skip such tiles
too; both are bitwise the previous kernels (432 randomized cases with Q8/RQ4 values,
foreign pages, invalid P and nonfinite inputs) and 1-row/5-row value passes take
80/179 instead of 204/237 us. Same host and configuration as above, base `c081340d`,
greedy matrix C1 at 4K/64K and C8 at 4K/32K (two sessions per arm, two repeats, A B B A):
*superior*, decode aggregate 1.200× (1.067–1.350), prefill 0.984× (uncertain); C1
decode 4K 67.0 → 77.7, 64K 55.2 → 75.0 tok/s (means of four repeats); C8 decode per request 4K 17.3 → 18.9,
32K 12.2 → 14.6 (uncertain cells); golden-vg2 identical. Other GPU work and CPU builds ran
on the host during the second session pair. Long cold/repeat replies agree with each
other, but the base itself changes them between server processes (its NCCL prompt sums),
so they do not compare the two arms.

**Faster RN owner attention and router logits, bitwise unchanged (2026-11-17).** The RN
owner-attention kernels issue page-offset loads in batches, record each block's own
key tiles during the fault scan, read K and V as packed 16-value runs and load the
next K tile while the current one is scored; calls of at most 8 rows spread keys over
32 blocks per row instead of 16. The value pass is one block per row and 16 columns for
all 12 heads, so each V value is decoded once for every head. The router's logit GEMV
loads the next weight tile during the current tile's FMAs, and calls of at most 20 rows
use 4 outputs per block. Every row's FMA and addition order is unchanged: a
base-versus-candidate harness (image `cf8c0ff6`) found 0 of 1,152 RN cases (Q8 and RQ4 values, descriptor
faults, inactive rows, 1/4/12 heads per block) and 0 router cases differing. Packed K/V
payloads must now start on a 16-byte boundary; binding a State whose payload does not
is rejected. Per layer at 1/5/20 rows (same harness), RN took 152/172/425 instead of 257/342/770 us.
On 8× V100 TP8/ETP4, MTP4, INT8 KV, image `4b2661d8` with the source overlaid,
`m-bdec-pad35`, 1,024 prefill rows, 24 lanes, base `ace76993`, greedy matrix C1/C8/C16/C24
at 4K and 16K (one server session per arm and pass, two repeats, A B B A): *superior*,
decode aggregate 1.052× (1.036–1.068) with no regressed cell (lowest 1.020×), prefill
1.004× (0.994–1.015); C1 decode 4K 84.2 → 85.9, 16K 86.1 → 88.4 tok/s; C24 decode per
request 4K 11.5 → 12.4, 16K 11.2 → 12.0 tok/s; golden-vg2 identical. C32 was not run.

**Fixed: prompt pieces above 1,638 rows left hyper-connection rows unwritten (2026-11-17).**
The SM70 family kernels for hyper-connection normalization, stream mixing, the
attention output gate and per-layer embeddings write one element per thread, but
their launch grid was clamped to 65,535 blocks of 256 threads. Elements past
16,776,960 per call were never written, and their rows kept stale buffer contents:
normalization (rows × 4 streams × 2,560) past 1,638 rows in one prompt piece, the gate
past 4,095 and stream mixing past 6,553. The deployed default prompt piece is 2,048
rows (`PROVIDERONE_PREFILL_ROWS` unset), so every SC117 prompt longer than 1,638 tokens
was affected: its later prompt rows, the KV/DeltaNet history built from them, and the
MTP drafter reading those streams. Short prompts were unaffected (golden-vg2 replies
were identical before and after). The grids are now exact.
`tests/cuda/test_sm70_family_large_rows.py` checks 2,048- and 8,192-row calls bitwise
against the same rows computed in two halves; it fails on the previous kernels and
passes with the fix.

Server check: 8× V100 TP8/ETP4, MTP4, INT8 KV; image `4b2661d8` with the source
overlaid; `m-bdec-pad35`; 24 lanes. On six long raw-text corpus-v2 documents
(50,285 teacher-forced prompt rows), prompt-row NLL was 1.755 at 1,024, 1,280 and
1,536 rows, but 2.57, 3.11, 3.29 and 3.54 at 1,792, 1,920, 1,984 and 2,048 rows. With
the fix it is 1.755 at both 2,048 and 1,792 rows. MTP acceptance on 4K prompts went
from 26/64, 18/76 and 23/50 accepted drafts to 50/52, 49/53 and 47/51. Measurements
from configurations with prompt pieces above 1,638 rows before this fix (2,048- and
4,096-row trials and the deployed default) do not represent the model. The V100
measurements in this section set `PROVIDERONE_PREFILL_ROWS=1024`, below every affected
size, so they stand. Other kernels' launch grids were audited for the same clamp: every
other clamped grid loops over its elements.

**Native KV preparation for target prompt rows; one exact selector past 16K (2026-11-17).**
Target prompt rows now use the native owned-Q8 window preparation that decode and MTP
rows already used. It runs in windows of at most 256 rows at consecutive cache
positions, and each prompt piece publishes its raw indexer keys in one compact-indexer
transaction. Before, each piece took about 15 Torch operations per attention layer.
The MTP head's absorb of the prompt kept the reference preparation until 2026-11-20
(with the native window there too, this matrix measured decode 0.991× and prefill
1.011× against target rows alone); see below.

Eager indexer selection no longer uses a stable Torch argsort:
- Prompt windows keep the Torch score arithmetic and select with `qsa_select512`'s
  exact radix top 512 at every context. The selection is bitwise the previous one,
  and one 256-row call takes 0.92 ms instead of 3.14 ms at 64K.
- Decode-shaped eager rows run the captured round selector's score and radix bodies
  (the single-block kernel up to 4,096 groups), so an eager step selects exactly
  what a round graph would.

These routes follow the SM70 extension, not the optimized-profile switch. The first
version gated them on that switch, so the measured `reference` profile kept the
Torch sort, and the matrix gain below comes from the KV preparation alone. The
captured round selector is native in both profiles. Prefill MoE routing follows the
same rule (`routing_native.route`, bitwise the Torch reference). A State without a
KV status word (symmetric FP16 KV without unique-history placement, which has no round
graphs either) keeps the Torch selection wherever the native route would need that word
to report a failure. Measured with them
on (fast pair, base `987ce177`, `m-bdec-r2b-24`, 24 lanes, 4K/16K at C1–C24):
- prefill +1.9%, decode −0.4% (worst cell −1.7%);
- golden-vg2 identical; golden_long identical to the base.
- A selector failure (nonfinite score, context past the score slab) latches the
  State's structural status.

GPU tests (`tests/cuda/test_sm70_qsa_rows_long.py`) cover:
- scores equal to the single-block kernel's, bitwise, up to 262,139 positions;
- ids equal to an exact FP64 lexicographic top 512;
- equality with the single-block kernel inside its envelope;
- the prompt route equal to the stable-sort reference, bitwise;
- status latching.

Quality on 8× V100 TP8/ETP4, MTP4, INT8 KV, image `4b2661d8` with the source
overlaid, `m-bdec-pad35`, 1,024 prefill rows: corpus-v2 raw-text prompt rows d
−0.0007 (CI −0.0020, +0.0007) and decode rows d −0.00002 (CI −0.0018, +0.0018),
both *equivalent*; golden-vg2 identical.

Performance on the standard 10-cell greedy matrix (4K and 16K prompts at C1, C8, C16,
C24 and C32; 32 lanes, `m-profile7h32`; base `a8bc6834`, two server sessions per arm):
- *superior*: prefill aggregate 1.035× (1.033–1.038), decode aggregate 1.001×
  (0.994–1.009), no regressed cell;
- C1 prefill 4K 2,407 → 2,488, 16K 2,437 → 2,529 tok/s;
- C32 prefill 4K 2,010 → 2,074, 16K 2,189 → 2,268 tok/s.

The two candidate sessions ran after the four reference and first-candidate
sessions, not interleaved; the two reference sessions, first and fourth in that
order, agree within 0.5%.

**The MTP head's prompt absorb uses the native window too (2026-11-20).** The absorb's
reference preparation was about 435 small Torch operations per 1,024-row piece (guards,
RMS, M-RoPE, Hadamard, INT8 quantizers), host-bound at about 18 µs each: the GPU sat
idle about 8 ms per piece (16-20 ms on a prompt's first piece). The native owned-Q8
window takes those rows in 256-row windows like target prompt rows. Profile (C1 4K):
absorb GPU idle 8.3-20.3 ms → 1.4-2.1 ms, absorb wall 22-39 ms → 13-22 ms. The window
normalizes each row the way MTP decode rows do, so the MTP head's prompt rows change
bits (the batched ATen RMS reduction differs); target outputs do not (golden-vg2
identical), and draft acceptance on the matched long-prompt requests held (72.5% →
72.6%). Fast protocol, 8 cells against 301ecd58: prefill +1.96% (trimmed +1.85%, every
cell +0.8 to +2.7%), decode +0.23% (worst cell -2.43%, within the run-to-run noise of
the overlap cells).

**Prompt-sized MoE experts: staged IQ decode and vector publication (2026-11-18, bitwise).**
Owned SC117 expert calls above `DECODE_MAX_ROWS` rows were bound by per-CTA serialized
weight-decode latency, not bandwidth (about 67 GB/s at 1,024 rows) or tensor-core work: each
of the gate/up kernel's 40 K-steps waited on its own packed-byte and codebook loads. Three
changes in `gguf_ops.cu`, all producing the same bits:
- the prefill gate/up and down kernels are instantiated per admitted kind (gate/up IQ3_XXS,
  IQ3_S, IQ2_S, IQ4_XS; down IQ4_NL, Q2_0) via `decode8_fixed<Kind>`, with the runtime switch
  kept for other kinds;
- for word-aligned gate/up banks (offset 0), the CTA's 64 packed rows of each 256-column
  block are copied to shared memory with word loads issued one block (4 K-steps) ahead, then
  decoded from there by the same `decode8_block` expressions; the FP16 tiles and MMA order
  are unchanged;
- prompt-sized calls publish shared/foreign/invalid slots with `publish_owned8` (8 outputs
  per thread, 16-byte stores, int32 indices) instead of one element per 64-bit-indexed thread.

On real SC117 banks (one rank, 256 resident experts, random top-10 + shared, FP16 output,
one layer per kind combination weighted by the model's 48-layer mix; `pf3/tools/h/moe_pf.py`):
1,024 rows 1,992 → 1,495 us per layer (gate/up 1,056 → 829, publication 206 → 61), with output
and activation hashes equal to the previous kernels at 96, 256 and 1,024 rows. Not adopted:
64-row down spans (down 573 → 640 us), register-prefetched down slices (no gain), and a
second step of activation prefetch in gate/up (no gain). One fast pair on 8x V100 TP8/ETP4
(base `4bc07085`, `fb-base-t1f4e957b4063-prod` vs `fb-pf3-g2p`): prefill +5.3% geomean
(trimmed +5.2%, every cell +4.9 to +5.8%), decode +2.3% (worst cell -0.5%); golden-vg2 identical.

Follow-up (2026-11-19): the staged rows use a pitch of 24 or 40 words (was 22/26/29/35), so a
warp's four decode rows start 8 banks apart. Gate/up 820-831 -> 812-814 us per layer at 1,024 rows
over three interleaved pairs, bits unchanged; about 0.1-0.2% of a 1,024-row pass, below what a
fast pair resolves. Not adopted: an M + 4 C-epilogue pitch in both kernels (no change) and the
down kernel's next-slice register prefetch (down 578-585 -> 610 us, measured twice).

**32 lanes with mixed resident windows (2026-11-18).** `--parallel 32 --kv-full-windows 20
--kv-short-window 40960` serves 32 resident lanes: 20 complete 262,144-token windows plus 12
windows of 40,960 tokens, every State materialized at startup at its own limit and charged by the
worst-rank memory solver. A request takes the free slot with the shortest window that holds its
prompt + `max_tokens` + MTP guard rows and waits in FIFO order otherwise. SC117 8x V100 TP8/ETP4
MTP4 INT8 KV, 227-key C32 graph catalogue (5.23 GiB, all captured): 24 full windows leave too
little for it even with 8 x 8,192-token short windows, so 20 is the largest full count; 16 full +
16 x 94,208 measured the same on the grid. Fast serving matrix, 1 rep, golden-vg2 identical
(prefill aggregate / decode median tok/s): C32 4K 2495 / 12.33, C32 16K 2655 / 11.91; C1-C24
cells equal the 24-lane configuration. The 24-lane configuration's code path is unchanged.

<a id="rotorquant-kv-on-v100-sm70"></a>
**RotorQuant KV on V100 (SM70), Q8 for 24 lanes and Q4 for 32 lanes (2026-11-18).** The
unique-history TP8 owner path now serves RotorQuant caches end to end: the fused owned KV writer
rotates the query into the stored basis and encodes K/V per 128 values (bitwise equal to the
reference rotate/encode kernels), the native sparse (RN) attention and the tensor-core prompt
attention read the packed codes directly (centroids from a shared-memory table, the per-128 scale
applied in FP32, the inverse basis applied once to the merged output), and decode rounds stay
captured. Selected formats, same precision on K and V:
`--kv-dtype rotorquant8-norm` (Q8, 264 bytes per 256-value K or V head, INT8 272) for 24 full
262,144-token windows, and `--kv-dtype rotorquant-iso64-norm4` (Q4, 136 bytes) for **32 full
262,144-token windows** with the whole 227-key C32 graph catalogue captured (5.35 of 7.64 GiB);
INT8 fits only 20 full + 12 x 40,960-token windows at 32 lanes. INT8 stays available and unchanged
(golden-vg2, golden-long and the teacher-forced scores bitwise identical).

Quality is teacher-forced NLL on the SC117 corpus-v2 (`tools/quality_eval`, 96 text documents'
prompt rows / 268 documents' decode rows, one server per arm, deltas against INT8 in nats, mean
KL against INT8): rotorquant8-norm +0.0002 / +0.0001 (equivalent; KL 0.0069 / 0.0024);
rotorquant8 +0.0015 / +0.0008 (KL 0.0072 / 0.0024). Four-bit, all 136 bytes:
iso64-norm4 +0.0054 / -0.0026 (KL 0.029 / 0.010), signed64-norm4 +0.0067 / +0.0015 (KL 0.029 /
0.011), signed128-4 +0.0069 / +0.0015 (KL 0.032 / 0.012), iso4 (FP32 RMS) -0.0011 / +0.0056
(KL 0.040 / 0.015), planar4 +0.0055 / +0.0069 (KL 0.044 / 0.019), compact
`rotorquant-iso4-sm70-v1` +0.0172 / +0.0214 (KL 0.063 / 0.033) and compact planar4 +0.025 / +0.021
(KL 0.069 / 0.038); NLL deltas carry roughly +-0.004 CIs, so the paired KL decides among the
norm-corrected variants. Equal bytes and equal reader cost (RN microbenchmark within 1% of INT8 at
24 rows) leave quality, and with it MTP acceptance, as the deciding term: iso64-norm4 is the
lowest-loss existing format (a signed Iso128 norm4 variant built for this comparison measured KL
0.0285 / 0.0100, a tie, and was not kept). rotorquant8-norm and rotorquant8 tie; the norm variant
is kept (lower prompt-row NLL, the GB10 production format).

Fast serving matrix (8x V100 TP8/ETP4, MTP4, image `4b2661d8` + source, 1 rep; prefill aggregate /
decode median tok/s): Q8 at 24 lanes vs INT8 prod (`fb-base-td16278c34063-prod`): prefill -1.0%,
decode -1.1% geomean, MTP acceptance equal (C24 4K 2506 / 15.50, C24 16K 2632 / 14.80). Q4 at 32
full lanes vs INT8 32 lanes mixed windows: prefill -0.5%, decode -4.0% geomean (C32 4K 2477 / 11.81,
C32 16K 2637 / 11.48); per-round cost is equal and the decode gap is MTP acceptance (0.691 vs 0.720
accepted per draft, 2.31 vs 2.43 tokens per round). Before the prompt attention port, rotor
prefill ran on the RN decode kernels and was 30% slower. Owned RotorQuant formats borrow prompt
state exactly as INT8 does in this layout (golden-long cold == repeat on every case).
Fastbench configs `rq8` / `rq4` (`KVD` selects the format).

**Q4 RotorQuant with per-64 scales at the same bytes (2026-11-18).** `rotorquant-iso64-norm4-h64`
keeps iso64-norm4's Iso64 basis and 136 bytes per 256-value head but normalizes and norm-corrects each
64-value half group on its own, storing the two FP16 corrected scales in the four-byte word that
iso64-norm4 fills with one FP32 scale. Against INT8 on corpus-v2: text prompt rows +0.0025 nats
(iso64-norm4 +0.0054), decode rows -0.0017, mean KL 0.0279 / 0.0096 (iso64-norm4 0.0292 / 0.0101);
paired against iso64-norm4 the prompt rows improve by 0.0029 nats (95% CI -0.0057 to -0.0001).
Serving matrix at 32 full lanes (`fb-rq4h64-g3` vs `fb-rq4n64-a7`): equal to iso64-norm4 within
noise (prefill -0.4%, decode -0.1%; 2.32 vs 2.31 tokens per round; C32 4K 2477 / 11.83, C32 16K
2625 / 11.42). Equal bytes, equal speed and lower loss make it the selected Q4 format (`rq4`
default); iso64-norm4 remains admitted.

**Batched PLE n-gram staging across a round's windows (2026-11-18, bitwise).** Each decode
frame computed every PLE layer's n-gram row ids once per window and staged each window's table
rows separately. `NGram.ids_many` now computes all windows in one batched pass (windows
right-padded; a row's ids read only earlier positions) and the frame's rows stage with one call
per PLE layer. Same ids as the per-window path (400 random rounds with EOS resets). SC117 8x V100
TP8/ETP4 MTP4, C24 4K, rank 0: verify-frame staging 2.77 -> 0.45 ms and late PLE row staging
2.40 -> 0.79 ms per round, round median 139.2 -> 135.3 ms; fast serving matrix (base `d7e4d777`,
two pairs) decode +0.88% (C24 +2.0 to +2.9%), golden-vg2 and golden_long identical.

**GGUF n-gram (PLE) rows decoded on the GPU (2026-11-18).** The SC117 GGUF n-gram
table is IQ4_NL. The host used to decode each round's gathered rows with NumPy and cast
them to FP16 (0.14/0.87/2.55 ms per rank at 5/40/120 rows). It now only gathers the
packed rows into pinned staging. The SM70 family kernel `ple_embed_iq4nl` decodes them
as the GGUF reference does (FP16 of the FP32 product scale × codebook) and applies the
existing embedding arithmetic, so the result is bitwise the previous path's
(`tests/cuda/test_sm70_fused_family.py`). Rows whose values could overflow FP16 are
still checked against the reference decode on the host and refused. One fast-protocol
session per arm (8× V100 TP8/ETP4, MTP4, INT8 KV, image `4b2661d8` with the source
overlaid, `m-bdec-r2b-24`, 24 lanes, base `bf70dddb`, 4K/16K × C1–C24, one repeat):
prefill +4.77% (every cell +1.2% to +6.7%), decode +2.16% (C8 4K +11.9%, C24 16K −2.3%,
other cells within ±2.5%); golden-vg2 identical. The decode figure comes from a single
pair and rests mostly on one cell, so treat its size as uncertain.

**Tensor-parallel followers spin briefly for the next command (2026-11-18).** A
follower rank that slept in `poll()` for the leader's next command woke late when it ran
on the leader's other socket (41–51 µs vs 1–7 µs, then a slower start), so ranks 4–7
launched every verify about 0.33 ms after ranks 0–3. `ControlPipes.receive`
(`src/providerone/cuda/control_pipes.py`) now polls without blocking for up to 20 ms
(`RECEIVE_SPIN_SECONDS`) before it falls back to the blocking poll with the remaining
timeout. Leader departure and timeouts are detected exactly as before. Each follower
therefore keeps one CPU core busy for up to 20 ms after its previous command; an idle
cohort sleeps after that. With 4 ranks on each 28-core NUMA node, at most 4 cores per
node spin. 20 ms covers the gap between commands in a decode round (C1 round median
about 27 ms) and was the only value measured. Verify launch spread fell from a median of
334 µs to 61 µs, and the C1 round median from 27.2 to 26.8 ms. One fast-protocol session
per arm (same setup and base as above): decode +2.26% (+1.83% with the best cell
dropped; C24 16K −2.25%), prefill +0.58%; golden-vg2 identical.

**Tensor-parallel operations that fail on some ranks only now fail closed (2026-11-18).**
A follower whose scheduler operation raised a recoverable error (`ValueError`, `NoRoom`)
used to acknowledge and wait for the next command without logging it. When only that
rank failed, the other ranks were already inside a collective it skipped. The leader then
never reached the acknowledgment comparison, so the cohort hung indefinitely (seen at C8
with an owner-local compact-indexer refusal on rank 7). Now the leader confirms each
follower that raised once every acknowledgment matches, and
`src/providerone/families/qwen4_exp/cuda/tp_scheduler.py` bounds both waits:
- A follower without that confirmation within `ERROR_AGREEMENT_S` (120 s) poisons the
  cohort. The supervisor then ends every rank.
- A leader whose own operation raised waits for acknowledgments for the same bound,
  then poisons the cohort.

Every rank that poisons its cohort, for this or any other reason, logs one line naming
the failure and its cause (`[providerone] rank N: tensor-parallel cohort poisoned by
<type>: ... (cause <type>: ...)`), since the supervisor's retirement carries no reason.

Failures raised alike on every rank keep their per-request outcome; the confirmation
costs one Store write per failed operation. The error-free path is unchanged. On 8x
V100 (prod, 24 lanes, eight 4K streams; `4b2661d8` with the fe709301 source and this
change overlaid), a diagnostic overlay made rank 7 raise before a round's collectives.
Rank 7 logged its local failure 120 s later and the cohort was retired at once; the same
failure previously hung. CPU coverage is `tests/test_tp_rank_local_failure.py`.

**Greedy MTP draft picks on the GPU (2026-11-18).** Each greedy tensor-parallel MTP
proposal step used to read back its gathered candidate packet in a second blocking copy
after the step's KV-status wait, then chose the draft with NumPy (about 0.28 ms per step at
C1). The SM70 family kernel `draft_pick` now applies the host chooser's packet checks and
its greedy rule (maximum real FP32 score, lowest global ID among exact ties) on the
device. Its few result words are copied into pinned memory before the status check's
wait, so the pick needs no readback of its own
(`src/providerone/families/qwen4_exp/cuda/draft_pick.py`). Errors keep the host chooser's
precedence, and a possibly truncated tie falls back to the original chooser with its
full-vocabulary repair. The confidence uses the same FP64 operations, so tokens and
confidences are bitwise those of the host chooser (`tests/cuda/test_sm70_draft_pick.py`,
129 differential cases). Sampled requests keep the host path. Two fast-protocol pairs
(8x V100 TP8/ETP4, MTP4, INT8 KV, image `4b2661d8` with the source overlaid,
`m-bdec-r2b-24`, 24 lanes, 4K/16K x C1-C24, one repeat each; bases `987ce177` and
`597869cb`): decode +1.53% (+1.42% with the best cell dropped), every decode cell between
+1.07% and +2.33% combined over both pairs (the first pair alone had C8 4K −2.75%),
prefill +0.01%; golden-vg2 identical.

**Faster QSA selection on V100, same selections (2026-11-18).** The SM70 QSA selector
picks each verify or draft row's top 512 pooled key groups. The captured round selector,
eager long decode rows, and prompt selection past 4096 groups share its radix selection
(`select_greater` in `src/providerone/cuda/sm70/qsa_select512.cuh`). Two changes there:
- Each radix pass now finds its bin with a parallel scan over the 256 bin counts, instead
  of one thread walking them.
- The final emission uses one block scan over contiguous per-thread segments, instead of
  one scan per 1024 scores.

The round and eager scorers (`src/providerone/cuda/sm70/family.cu`) gain a second body
with one thread per pooled group and no warp shuffles. It keeps the key in registers and
the row's query in shared memory, and replays `warp_sum`'s reduction tree in registers.
Half×half products are exact in FP32, so the scores are bitwise identical. Each row
chooses on the GPU: the existing warp-per-group body below 8192 completed groups (32K
context), the new body at or above. A captured graph and the eager path therefore choose
the same way for every context. The new body still launches below the threshold and
exits at once, which costs about 2–3 µs per layer.

Measured on V100 GPU0 (image `4b2661d8` with the change overlaid; 4×128 indexer;
CUDA-graph µs per layer, base → new):

| Context | Rows | Base | New |
|---|---|---|---|
| 4K | 5 | 28.2 | 22.4 |
| 16K | 5 | 56.2 | 41.6 |
| 64K | 5 | 167.5 | 105.2 |
| 128K | 5 | 327 | 241 |
| 262K | 5 | 577 | 437 |

Selections, scores and counts were bitwise identical on all 22 shapes measured. The QSA
GPU tests fail the same 16 cases in `test_flashnext_qsa_select.py` as the base; these
predate this change.

End to end on 8× V100 (prod config, 24 lanes):
- **Fast protocol, one session per arm:** decode +0.21% (−0.20% with the best cell
  dropped), prefill +0.11%; golden-vg2 identical. Outputs are bitwise identical, so the
  4K/16K differences are noise. C8 moved −3.6%/+3.1%; two base runs of the same tree
  differ by +4.2%/+3.0% there.
- **C1 at 64K, sessions in order A B B A, two prompts:** decode 79.92/79.80 →
  80.52/80.42 and 85.75/85.68 → 86.23/86.50 tok/s (about +0.7%). The gain is specific to
  long contexts.

**MTP host work overlapped with GPU steps (2026-11-18).** In tensor-parallel decode, two
pieces of host work now run while a GPU step executes, before its status wait:
- **Staging the next MTP proposal frame.** It is staged during the producing step, with
  placeholder IDs. The picked IDs are published just before launch. If a different set of
  streams continues, the frame is restaged.
- **The round's per-stream target commits.** They run during the MTP refresh step.

Two contract changes make this safe. First, `compact_indexer.Staging` registers the
compact-indexer spans of each role's current frame. A frame staged early first moves them
into their own storage (`Staging.retain`: one stream-ordered copy on the owning rank).
Without this, the early frame's new staging epoch makes the producing frame's span
unreadable. That span is still read by a padded multi-stream refresh's commit, round-end
snapshots and prefix clones. Before this change the read raised on the owning rank only and
hung the cohort at C8 (the dec4 attempt). Second, compact commits are split by role:
`State.set_pos` commits only the attention layers' entries, and `set_mtp_len` only the MTP
head's. The other role was always a no-op under the previous order. During the overlapped
commits, `State.kv_check(inflight=True)` skips the readback of the running MTP step's
pending status; that step's own status check follows and also covers the commits' writes.

Single-device decode, DSpark, the device greedy handoff and RAM indexer history keep the
previous order. Compact-indexer stream waits now compare raw stream handles instead of
building a `torch.cuda.current_stream()` object on each call.

Evidence: CPU coverage is in `tests/test_compact_indexer.py` (padded refresh after an early
frame, abandoned early frames, two-State frames, role-split commits) and
`tests/test_flashnext_commit_overlap.py`. First, a C8/C24 screen ran: golden identical, no
stall. Then one fast-protocol pair: 8x V100 TP8/ETP4, MTP4, INT8 KV, image `4b2661d8` with
the source overlaid, `m-bdec-r2b-24`, 24 lanes, 4K/16K x C1-C24, one repeat, base
`d718cc9b`. Decode was +3.73% (+3.43% with the best cell dropped) and every decode cell
gained between +2.46% and +5.85% (C1 4K/16K 87.7/89.0 → 90.6/92.0 tok/s). Prefill was
+0.59%. golden-vg2 and golden-long4 round 0 were identical. The same outputs are expected,
because the change only reorders host work and copies. The staging change alone measured
+1.59% (+0.90% trimmed, uncertain) on one earlier pair against `3a99113a`.

**Faster SM70 GDN decode chains, same outputs (2026-11-18).** `chain_body` in
`src/providerone/cuda/sm70/gdn.cu` runs every decode, verify and draft row through the
GDN layers, via `chain_kernel` and `batch_chain_kernel`. It used to process each row
completely before starting the next, with five block barriers per row. Only the
delta-rule state update and the read-out depend on the recurrent state. Rows now run in
tiles of 8, in three phases:
1. For every row in the tile, in parallel: the convolution and SiLU, the q/k L2 norms
   and the gates.
2. Row by row: only the register-resident update and read-out, with no barrier per row.
3. The gated RMSNorm output, 128 threads per row.

Each value uses the same expression as before, so outputs, sums, the final state and
the replay saves are bitwise unchanged. Hashes of all of these matched over 70 cases:
rows 1–40, all keep-row variants and both decay forms.

Microbenchmark on V100 GPU0 (6 value heads per rank, µs per launch, base → new):

| Rows | Base | New |
|---|---|---|
| 5 | 35.2 | 26.0 |
| 8 | 49.6 | 33.7 |
| 17 | 92.9 | 64.1 |
| 40 | 203.6 | 130.9 |

End to end on 8× V100 (prod config, 24 lanes):
- **In-graph profile (`4bc07085` base vs this change, 4K):** at C1 the 5-row verify
  graph's GDN time fell from 1.136 to 0.882 ms, and its median span from 23.41 to
  23.19 ms. At C24 the GDN time fell from 2.72 to 2.41 ms per verify graph; the C24 span
  (about 111 ms) is too noisy at 8–9 samples to resolve that.
- **Fast protocol, one session per arm on `d718cc9b`:** decode +0.80% (+0.22% with the
  best cell dropped; worst cell C16 4K −1.25%), so not established by itself;
  golden-vg2 identical. The change is accepted on the bitwise identity and the in-graph
  saving.

**Decode windows ride prompt passes under tensor parallelism (2026-11-20).** While prompts
are filling, a tensor-parallel round no longer runs a separate decode/MTP-verify forward
after each prompt pass. The round's verify window joins the next prompt pass instead, as
extra rows (`compute_merged` in `families/qwen4_exp/cuda/forward.py`).
- **Shared:** every row-wise operation runs once over the pass's rows plus the window's
  rows, on the prompt kernels. That covers the embedding, n-gram branch,
  hyper-connections, projections, router, owned experts and their NCCL sums.
- **Separate:** each frame keeps its own sequence mixers. The window's attention and
  DeltaNet chain run on the decode owner and buffers, with tentative per-row states, so
  acceptance, commits, sampling and MTP drafting are unchanged.
- **Row budget:** the window's rows come out of the pass's prefill rows, so there is no
  new memory. A 32-lane RotorQuant Q4 configuration starts unchanged.
- **Numerics:** the window's rows take the prompt pass's arithmetic, not the decode
  kernels' bits. That is the same computation every prompt row gets.
  - Quality was checked with `quality_eval` teacher-forced scoring while a background
    prompt load kept passes filling (85 corpus-v2 documents, 64 continuation tokens
    each, 5,355 decode rows). Decode rows were equivalent: d −0.00011,
    CI95 [−0.00214, +0.00181], margin 0.005.
  - Single-request replies never merge; golden-vg2 is identical.
- **Not used for:** one-GPU converged rounds keep sharing only the expert launch.
  Draft-feature runtimes (DFlash/DSpark), RAM indexer history and EXL3 keep separate
  rounds. `--decode-share` no longer sizes merged passes.

Fast protocol on 8× V100, `f5259ac6` base vs this change:

| Config | Prefill geomean | Decode geomean | Notable cells |
|---|---|---|---|
| prod: 24 lanes, INT8 KV, two pairs | +0.88% | +5.29% | C16/C24 decode +9 to +12%; worst cell C1 16K decode −1.16% |
| rq4: 32 lanes, RotorQuant Q4, 10 cells | +1.77% | +6.60% | C32 4K +4.9% prefill / +13.0% decode; worst cell C8 4K prefill −0.67% |

While a prompt fills (one session, stall workload), the live decode gap fell:

| Workload | Gap p50, before → after | Gap p99, before → after |
|---|---|---|
| C8 4K, one prompt every 1.5 s | 397 → 377 ms | 474 → 406 ms |
| C24 4K, all prompts sent together | 457 → 358 ms | 605 → 592 ms |

**Replies keep decoding while prompts fill (2026-11-20).** While any reply decodes, a
prompt pass whose estimated cost exceeds the target runs in groups of layers, one group per
round, with an ordinary decode round after each. A reply then waits about one group plus
one round (target 175 ms, the same constant as Gemma 4's layer groups) instead of the whole
pass. There is no setting:
- **Automatic:** groups are cut from measured per-layer GPU time (CUDA events) and the
  round's time beside its group. Every rank cuts the same layers, from the leader's
  estimates. A pass with no live reply, or one that fits the target, runs whole (merged
  rounds, above).
- **Numerics:** a grouped pass runs the standalone pass's kernels in the same order, so its
  prompt rows are the standalone pass's rows; the rounds between groups are ordinary decode
  rounds. golden-vg2 is identical.
- **Trade (intended):** prompt throughput while prompts and replies overlap, for replies
  that never stall behind a whole pass.

Fast protocol on 8× V100 (prod, 24 lanes), tip `ea4988e3` base vs this change. C1 cells
(no overlap) are neutral (prefill −0.4/−0.6%, decode −0.7/−0.1%). In the overlap cells:

| Cell | Prefill | Decode median | Gap while prompts fill, p50 / p99, before → after |
|---|---|---|---|
| C8 4K | −17.8% | −0.9% | 373 / 408 → 160 / 191 ms |
| C8 16K | −13.2% | +7.4% | 382 / 413 → 159 / 193 ms |
| C16 4K | −22.0% | −4.6% | 359 / 536 → 160 / 198 ms |
| C16 16K | −6.7% | −8.4% | 361 / 418 → 162 / 209 ms |
| C24 4K | −25.6% | −2.4% | 356 / 531 → 167 / 218 ms |
| C24 16K | −8.3% | −4.1% | 360 / 585 → 169 / 250 ms (max 609 → 256) |

The decode median is a per-request average from first to last token. Before, almost every
request in a sync cell got its first token at the end of all prompt fills and then decoded
with nothing filling. Now replies start as their prompts finish and decode partly beside
prompts still filling, so the average falls at C16/C24 although no round is slower and no
reply stalls.

## Validation checkpoints

Cross-cutting software checkpoints, newest first. V100-specific checkpoints are in
[V100 CPU and installed-software checkpoints](v100-adaptive-development-status.md#v100-cpu-and-installed-software-checkpoints).

**Verification checkpoint (2026-10-19):** source `808408aa` passed all four ARM64/AMD64 installed-image audits and 10,357 installed ARM64 CPU tests (206 documented skips). The GB10 component batch passed 426 tests with four skips on `5cc6dbe3`, whose production and native-test bytes equal `808408aa`. AMD64 CPU and desktop native runs were interrupted when work stopped; full-model API, context, quality and performance qualification remain pending. [Exact checkpoint and limits](receipts/verification-rejection-checkpoint-20261019.json).

**Installed integration checkpoint (2026-10-19):** source `cefd26d3` passed 10,164 installed CPU tests on each of ARM64 and AMD64, and 303 native checks on GB10 (204 documented CPU skips per host; two deliberate-device-trap skips on GB10). All five installed 4k HTTP profiles also completed their identity/mechanics controls: 48 benchmark replies of 512 tokens, 12 greedy and 12 sampled serial/draft comparisons, and 36 repeated pairs. Completed-answer/tool quality, longer context and comparative performance remain pending. Current GB10 runs use VBoost 0 and the host's ten-CPU container partition. Preserve that affinity policy; historical twenty-CPU results keep their recorded conditions.

**Desktop installed checks (2026-10-17):** installed local checks passed **7,994 CPU cases** and cover **2,049 distinct CUDA cases** through the full non-matrix run and complete corrected module. Both trained EXL3 registration policies, strict tools, concurrent replies, three-format exactness and the installed Harness launcher passed. The [desktop receipt](receipts/verification-desktop-report-20261017.json) records the corrected fixtures and exact images. Actual two-GPU and mixed-architecture execution require separate hardware qualification.

**CUDA correctness remediation (2026-10-17):** Qwen MoE private cache copies retain their attention arena identity. Stored-layout Triton QMM and prompt attention now express the selected CUDA FMA order explicitly; legacy Triton results can change where compiler-dependent contraction broke the promised parity. GLM weighted BF16 experts retain their family's separately rounded slot sum, while Flash Next's default FP32 FMA path stays unchanged. The Flash Next n-gram sum test uses independent exact arithmetic and checks the consuming kernel. GLM fixtures now exercise distinct vocabulary shards with native integer token IDs, and interrupted-build tests follow the pinned Torch lock protocol. [Arithmetic and buffer contracts](../components/cuda-kernel-contracts.md) describe the affected boundaries; source/image-specific [verification](optimization-validation.md#cuda-failure-remediation-2026-10-17) records the gates and limits. Final installed-image checks passed **7,642 CPU and 2,012 CUDA tests**, plus full-checkpoint API and three-format exactness checks; the [receipt](receipts/verification-cuda-remediation-20261017.json) identifies the qualified source and images.

**Earlier API/statistics qualification (2026-10-17):** the API/statistics/strict-tool integration at source `2dd77a9a` passed affected installed CPU, focused GPU, three-format exactness and full-checkpoint HTTP checks on the RTX PRO 2000 Blackwell host. ProviderOne enforces requested strict schemas or refuses unsupported constraints; the paired [Harness change](https://github.com/kklouzal/Harness/commit/410bbbf8222c8f75e469b5a019dc88c712e54b66) explicitly relaxes only audited tools with execution-time validation. Deploy that consumer change first. [Qualification and limits](optimization-validation.md#apistatistics-and-strict-tools-local-qualification-2026-10-17) identify the exact images, test results and retained baseline CUDA failures. The aggressive fresh-connection monitoring case did not meet the declared ±0.5% confidence bound; the warm consumer-shaped four-request result also remains inconclusive for two-sided equivalence. No overall instrumentation-overhead claim is made. No GB10 rollout, fresh ARM64 qualification or Apple execution was performed for this change.

**Earlier Python integration qualification (2026-10-11):** source `dfb4669d6b98f26de9ecfd75d3ccf7e90ec747bf` passed the full installed Linux CPU suite on both native ARM64 and AMD64: **7,320 passed, 177 skipped, no failures or errors per host**. Source `2edfaa515d85ca48a57365552f38a97a17123c3c` subsequently passed affected installed-package, CLI, Harness and actual GPU startup checks on both hosts; unchanged runtime/build/test bytes support scoped reuse of the earlier results. Native CUDA component and synthetic model checks passed on GB10 and RTX PRO 2000 Blackwell.

All **256 ordered KV-format pairs passed on both GB10 and RTX PRO 2000 Blackwell**, with completed-run receipt and container-retirement checks. Isolated GDN candidates passed fresh native checks on GB10 and remain unselected pending full-model performance evidence. The [detailed qualification](optimization-validation.md#python-line-integration-2026-10-11) identifies the images, workloads and limits. That checkpoint left pretrained-model and performance comparisons open. The historical 2026-10-12 GB10 deployment ran the qualified Python **0.6.6** image with its 1M-context/four-slot profile. [Deployment verification](../../deploy/gb10/history/receipts/deployment-python-20261012.json) records actual startup, complete generation, tokenization, serial/MTP identity and concurrent-request checks. Source `9acb28c3` then replaced only the Harness launcher so `/v1/tokenize` reports template fingerprint, reasoning-effort and provenance metadata; its [receipt](../../deploy/gb10/history/receipts/deployment-harness-bridge-20261012.json) records the live checks.

Native build-preparation IO passed **58 source/fault controls** on the Linux
host with CPython 3.14.4 and pytest 9.0.2: 30 capture, 15 controller and 13 progress
cases, with no failures or skips. The checks cover preallocated retirement
ownership, transport exhaustion, file modes and schema4 capture identities.
Seven inherited controller Ruff diagnostics outside the changed spans remain
triaged; no whole-tool Ruff-clean result is claimed. The actual new source
capture and ARM build remain **UNRUN**. This is no model or performance result.
[Capture contract](../../deploy/gb10/README.md#freeze-immutable-build-inputs).
[Controller IO contract](../components/gb10-controller-io.md) records its separate
durability and process-retirement behavior.

Managed CUDA toolkit-state reads preserve the original read error and an
independent close failure. Thirteen targeted host checks passed; the same
64 MiB limit, file-opening behavior and toolkit validation remain in force.
[Scope and pending image qualification](../components/cuda-managed-state-io.md).

## Results from the reference page (October to December 2026)

These paragraphs stood in the [reference](../fork-reference.md) between its instructions until 2026-12-25. They are results of the named
sources and images, not a description of today's build.

### Small all-gathers on eight V100s

`TF_SMALL_GATHER_BYTES=N` routes small all-gathers through a peer-mailbox kernel instead of NCCL. On 8x V100-SXM2 (image `cf8c0ff6`,
standalone 8-process check, in-graph median per call) per-rank medians were:

| Bytes per rank | Mailbox kernel | NCCL |
| --- | --- | --- |
| 8 B | 3.7-4.4 us | 15.4-16.5 us |
| 50 KiB | 16.0-16.3 us | 28.9-29.6 us |
| 128 KiB | 35.4 us | 40.6 us |
| 256 KiB | 58.7 us | 58.7 us |

NCCL is faster beyond 256 KiB, so N=131072 was the measured choice for gathers alone; with the small row all-reduce N=262144 measured
faster at C8. Bitwise equality with NCCL and 1,000 varying-data graph replays passed in that check. Later, each launch was limited to half
of the device's resident blocks so that the spinning gathers of two communicators stay co-resident. This lowers the per-row block count only for
payloads above about 50 KiB; the latencies above predate that bound and were not measured again. DeepSeek-V4.1 opens a second mailbox for its
decode gathers: 9.0 MB per GPU, 128-byte lines with 120 payload bytes, for gathers of up to 529,920 bytes per rank. A descriptive SC117
TP8/ETP4 C1 serving run (2026-11-14, with the small-M dense and prompt-attention kernels) used N=131072; it is not a qualification
receipt. The maintained GPU check, `tests/cuda/test_sm70_small_gather.py`, had not been run when this was written.

### Captured decode rounds on GB10

Earlier fixed-budget GB10 measurements of Flash Next found 1.6 to 2.4% faster decode with captured rounds, no established difference from
programmatic dependent launch, up to 8.7% faster long-context decode from the multi-CTA sparse-attention select and 34 to 38% faster
RotorQuant 6 prompt passes; see [optimization validation](optimization-validation.md) for those sources, workloads and uncertainty.
Automatic sizing of the graph memory passed the [source297 installed GB10 model
protocols](gb10-nvfp4-validation.md#source297-auto-graph-protocols) and focused CPU contracts; the
[user-selected four-stream profile](gb10-nvfp4-validation.md#controlled-eight-start-comparison-and-user-selection) has a separate
controlled comparison.

### Software checks

- **GLM prompts:** all 253 CPU controls of the prompt adapter (literal origins in thinking-off transformations, Unicode capitalization, removal of
  complete effort headers) passed on a rebuilt application with a matching CPU TorchVision layer. GPU vision and complete model execution were
  not run.
- **Prompt cancellation:** the 248 focused CPU checks and the updated image's accepted/running cancellation and recovery checks passed. The
  black-box check does not establish when a GPU chunk first ran, nor instant physical retirement.
- **V100 media image:** the 103 preparation and ownership controls and six CPU build/export stages passed; the final core and media images passed
  protected audits, 25 installed and 88 frontend/replay controls ([media foundation](../../deploy/v100/media-foundation.md)).
- **V100 source stack:** Q8 TP8/ETP4/MTP4 startup and two exact short text requests passed with NCCL 2.32.6 on all eight ranks. Full
  SC117 multimodal, full-history and performance coverage was not run.
- **Linux CPU qualification of Source06:** its 1,033-file read-only fixture passed native UID-1000 readability and hash checks before and after
  the final rerun ([results](optimization-validation.md)).
- **Host prefix tier of DeepSeek-V4.1:** a deployment with 16 lanes [restored 23 saved entries](deepseek-v41-v100-diary.md#verified-16-lane-w8-profile)
  at startup.
- **GB10, October 2026:** forty retired ProviderOne containers were removed with their logs preserved. The
  [deployment receipt of 2026-10-18](../../deploy/gb10/history/receipts/deployment-nvfp4-20261018.json) records the Flash Next service that
  Gemma 4 replaced.

### Gemma 4 SM70 baseline at `0913d721` (2026-11-15)

Source `0913d721` exported with `git archive` and mounted read-only into image
`cf8c0ff6…`; eight V100-SXM2-32GB (150 W cap, driver 580.178.04, governor
`powersave`), TP8/ETP4, `--parallel 1`, `--context 66048`, FP16 KV, DFlash
`--drafter-bits 8 --draft-rows 5`, `TF_SMALL_GATHER_BYTES=262144`, plan `plan-v1`
(SHA-256 `b88d3803…`, corpus `a7de57cc…`). Five repeats after one warmup request
per mode and length; geometric means with 95% intervals over repeats. All 50
measured requests matched planned token counts with zero cached prompt tokens.

| Mode | Metric | 4K | 8K | 16K | 32K | 64K |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| greedy (DFlash) | prefill tok/s | 4,970 (4,925–5,016) | 4,885 (4,768–5,005) | 4,807 (4,747–4,868) | 4,460 (4,377–4,545) | 3,862 (3,814–3,910) |
| greedy (DFlash) | decode tok/s | 235.0 (219.8–251.3) | 222.3 (214.4–230.6) | 213.4 (196.9–231.4) | 204.9 (194.4–215.9) | 182.6 (172.6–193.2) |
| sampled (serial) | prefill tok/s | 5,084 (4,926–5,248) | 4,950 (4,852–5,050) | 4,749 (4,696–4,802) | 4,473 (4,431–4,515) | 3,926 (3,895–3,958) |
| sampled (serial) | decode tok/s | 185.7 (181.5–190.0) | 177.3 (174.8–179.8) | 173.8 (171.9–175.7) | 165.3 (165.0–165.5) | 152.8 (152.5–153.2) |

C = 2–32 were not measured: at `0913d721` the Gemma 4 SM70 engine served one lane. Greedy decode
varies with each repeat's prompt content (draft acceptance), which the paired
comparison removes while both arms generate the same tokens; sampled decode varies by about 1%. Client and engine decode
rates agreed within 0.1 tok/s. These are warmed, fresh-prompt C1 measurements of
a source-mounted tree, not an installed-image qualification.

A second process of the same source and configuration (A/A, five more repeats
of the same prompts) scored `uncertain` against this baseline: aggregate ratios
0.999 (0.994–1.004) for prefill and 0.997 (0.994–1.000) for decode; per-cell
familywise intervals spanned about ±1–3% for most cells and ±4–9% for greedy
32K prefill, sampled 4K–32K prefill and sampled 4K/8K decode (driven by single
slow repeats). Effects smaller
than these per-cell widths need more repeats or rely on the aggregate interval.
These intervals came from the former repeat-paired rule; under the session rule
one session per arm has 0 df, and this pair now serves as a `--calibration` group.

## Results from the API reference (October to December 2026)

These paragraphs stood in the [API reference](../api.md) until 2026-12-25. "Source" and "installed" name the build of that time.

### Priority of foreground prompts on one Spark

Under `--parallel`, Qwen3.8-27B and Qwen3.6 prefill a background prompt 1,024 rows a step. On one Spark, a short foreground request 0.3 s
into a background prompt's ~1 s prefill waited 0.57 s on Qwen3.6, against 0.70 s without the priority and 0.04 s alone (the 27B: 0.69-0.89 s
against 2.98-3.66 s).

### Thinking loop guard: calibration

The thresholds were calibrated offline on recorded Gemma 4 26B-A4B roleplay
thoughts. Replayed through the shipped detector (with a word-piece stand-in for the tokenizer), none of 121 ordinary
thoughts would have been cut and all 53 looping ones were caught, every one by `single` (median after about 9,400
characters, roughly 2,300 tokens; at most about 21,000 characters); only 3 lines of those ordinary thoughts were 64
tokens or longer, so long paragraphs are barely represented. Synthetic loops were caught too: a 30-line block at its
third copy (`triple`), a repeated word, and an unbroken 17-token sentence after six copies (`single`). Coding and
mathematics thoughts have not been calibrated, and the guard has not yet been run on a GPU server.

### Prompt reuse with positive temperature on Flash Next, eight V100s

On the optimized SM70 profile, positive-temperature requests borrow kept
prompt state like greedy ones (since 2026-11-19): a cached suffix is computed
as its own prompt pieces, so it rounds differently from a cold prefill, but it
is not less accurate. Measured with `tools/quality_eval/quality_eval.py
cachecheck` (corpus-v2, 185 documents with prompts of at least 64 tokens,
Q4 `rotorquant-iso64-norm4-h64`, 8x V100): a prompt extending a kept first
half has decode NLL equivalent to cold (+0.0015, 95% CI [-0.0010, +0.0040],
margin 0.005) and text-prefill NLL -0.0015 (CI [-0.0053, +0.0032]); an exact
repeat is equivalent too (+0.0007, CI [-0.0004, +0.0018]) and bitwise
identical on 157 of 185 documents. With INT8 KV the extension's decode NLL is
equivalent (+0.00002, CI [-0.0013, +0.0013]); its text-prefill rows are
+0.0011 (CI [+0.0002, +0.0022]), worse within the 0.005 margin. These are the
numerics greedy prefix reuse already had; positive temperature now shares
them. Drafting remains enabled. Raw FP16/INT8 and
the owned Rotor Q4 formats borrow prompt state; other SM70 Rotor Q4 sides
prepare cold for either sampler. Independent cold prompts
retain separate prefill passes while decode windows still batch.

The legacy `rotorquant-signed128-4` and `rotorquant-signed64-norm4` sides prepare cold. Native and same-format live checks of those
two legacy sides passed, and actual allocation supported four full 262,144-token
windows. Same-format functional checks do not imply
INT8 quality equivalence; measured quality/performance tradeoffs are documented in the
[V100 validation record](v100-flashnext-validation.md).

### Strict tools and structured output

Verification at source `2dd77a9a` on the local RTX PRO 2000 Blackwell 16 GB uses the installed images in the
[2026-10-17 qualification](optimization-validation.md#apistatistics-and-strict-tools-local-qualification-2026-10-17).
The affected CPU gate passed 476 tests (one MLX-only skip); the focused GPU gate passed 29, including synthetic
strict lanes/two-rank/MoE cases and the real Flash Next checkpoint's tokenizer/vocabulary with a four-layer model
cut. Drafted, concurrent and resumed replies match their serial references in those checks. The ordinary full-model
HTTP server also completed a forced strict call, refused an unsupported string bound before generation, and accepted
the actual Harness 31-tool catalog with its nine strict tools and 22 explicitly non-strict tools. All five private
function requests and four strict JSON requests pass the shared boundary validator. These results do not establish
exhaustive model quality, actual two-GPU execution, ARM64/GB10 behavior or execution of the former MLX backend.

The later installed Heretic CT NVFP4 qualification at source `099eb4d0` exercises
the actual checkpoint's XML `True`/`False`/`None` scalar template. Ordinary and
streamed strict calls preserve booleans, nulls and the literal strings `"True"`
and `"None"`; strict JSON, prefix reuse, cancellation/recovery and four concurrent
512-token replies also pass. The [model-specific record](qwen36-ct-nvfp4-validation.md)
keeps this single-GPU CUDA scope separate from the earlier Flash Next results.

## Text moved from recipe and component pages, 2026-12-25

The pages named below held these notes until 2026-12-25. They are unchanged, so "current", "now", "production" and "pending" mean the day of
writing, and "above" and "below" refer to the old page. For what is true today, read the [recipes](../recipes/README.md).

### From `qwen3.8-flash-next.md`

Local Flash Next GGUF TP8 serving accepts the preparation-only option
`--expert-tensor-parallel-size 8|4|2`. EP is derived as `8/ETP` within the single
eight-rank stage. Routed banks use the corresponding expert subset and
intermediate slice; shared experts and all nonexpert operators remain TP8.
The shared-GGUF MoE MTP companion follows the target's selection. ETP4/2 does not
support the separate floating MTP import. The default omission preserves
existing profiles; `--expert-ranks` and RAM expert pools are separate modes and
cannot be combined with this option.

Select the degree before startup on every rank, alongside the existing model,
context, method, FIFO and retention options. This does not enable runtime ETP
retuning or a PP2 pipeline. Rebuild the image from this source before using the
new option; historical images below predate it. Source and fresh installed CPU
checks cover the partition and integration. New ETP4/2 uses explicit reference
execution and remains unqualified on actual V100 hardware. See the
[implementation and evidence limits](v100-adaptive-validation.md#pp1-expert-partitions-a3).

The V100/SM70 provider reads the original mixed-GGUF shards through the same
family engine, with FP16 activations and FP32 recurrent state. It supports
TP1/2/4/8, including complete-group KV-head replication, and TP concurrency
through the existing scheduler. The packed model requires enough aggregate GPU
memory; the local host uses eight 32 GB V100s. GGUF defaults to raw
`--kv-dtype fp16`; `int8` and mixed FP16/INT8 sides use the existing cache descriptor.
The SM70 path also admits the registered RotorQuant cache formats, independently
on keys and values (see [KV cache](../recipes/qwen3.8-flash-next.md#kv-cache)); the V100 production launch uses
`rotorquant-iso64-norm4-h64`. Modern BF16 checkpoint providers retain their own admission.
Use `--no-drafts` for a baseline, or `--drafter /path/to/matching/stock-mtp` with
`--mtp-drafts 4` for the matching separate stock head. The original GGUF is never
rewritten. Tokenizer/config sidecars are staged in the runtime cache. See the
[V100 serving profile](../../deploy/v100/README.md) and its
[validation scope](v100-flashnext-validation.md) before selecting a deployment.

`--indexer-history ram` selects a bounded GPU raw-indexer working set plus a
lossless asynchronous NUMA-local RAM archive on this GGUF/SM70 provider.
`--indexer-history gpu` retains the default full GPU history. Pooled indexer
keys and attention KV remain on the GPU; KV precision and drafting flags retain
their own contracts. Use the [NUMA deployment procedure](../../deploy/v100/README.md#numa-local-indexer-archive).
The archive path passed TP8 stock-MTP live checks with four full INT8 windows
and eight 260,060-token Q4 windows. These are physically allocated capacities
and same-format response checks, not full-context payload or throughput
equivalence claims. The RAM/DSpark combination remains unqualified.

| Checkpoint | Weights | bf16 prompts against `--prefill-fp8` |
| --- | --- | --- |
| `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4` (`925d7be6`), a mirror of local-inference-lab's export | NVFP4 routed experts, MXFP8 elsewhere and in the n-gram table | the next row's kernels; not timed on its own |
| `local-inference-lab/Qwen3.8-Flash-Next-NVFP4` (`7c4f1bc1`) | NVFP4 routed experts, MXFP8 elsewhere | 0.94-1.03x from 2k to 64k |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` (`7b719225`) | NVFP4 routed experts, bf16 elsewhere | unchanged: no FP8 prompt kernel |
| `turboderp/Qwen3.8-Flash-Next-exl3` (`3.05bpw_h5_ng5`) | EXL3 | unchanged: EXL3 prompts never took FP8 activations |
| `TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP` | MLX affine 4-bit | unchanged: its prompts were already bf16 |

The CLI flag overrides the checkpoint's factor without editing its files. A checkpoint can instead
set `text_config.rope_parameters.rope_type` to `yarn`, `factor` to `2.0`, and
`original_max_position_embeddings` to `262144`, retaining its existing `rope_theta`,
`partial_rotary_factor`, `mrope_interleaved`, and `mrope_section`. The original native window is reported
separately from the effective RoPE limit. An omitted `--context`, or `--context 0`, admits the largest
window memory allows up to that limit; an explicit window that cannot fit fails before loading weights.
The same memory reserve, KV precision, MTP cache, vision workspace and concurrent-stream accounting apply.

YaRN frequencies and rotary amplitudes apply to text attention queries and keys, sparse indexer queries
and pooled keys, and MTP. Image prompts retain interleaved text M-RoPE with the scaled frequencies; the
vision tower retains axial RoPE. The native policy keeps its original frequency arithmetic and compiles
without amplitude multiplications. Unsupported text RoPE modes are refused.
YaRN constructs inverse frequencies and rotary amplitudes in float32, with normalized/rotated tensors
stored as bf16. Parameters must fit that representation; an invalid correction range, nonfinite amplitude,
or nonpositive/nonfinite inverse frequency fails before checkpoint tensor loading. Position indices and
the effective context limit fit signed 32-bit integers. These checks do not relax KV precision or other
model arithmetic.

[Qwen's model guidance](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices) recommends factor 2
for 524,288 tokens and warns that static YaRN can affect shorter-context quality. The frequency and
amplitude implementation follows
[Transformers' YaRN initializer](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py).
The implementation alone does not establish long-context model quality or four-stream capacity on a
particular host. Validate retrieval/quality, short prompts, MTP against serial decoding, image prompts,
memory and throughput before enabling the extension in a deployed service. Caches belong to one loaded
RoPE policy and must not be reused across policy changes.

The example requires enough host RAM for the export's packed routed experts and
enough VRAM for its resident backbone, shared experts, MTP head, sequence state
and workspace. It is not a fit or throughput claim for a 16 GB card. Each cache
entry retains the original E2M1 codes, e4m3 block-scale bytes and per-expert FP32
global scales. The shared expert keeps its resident BF16 or MXFP8 representation;
MTP's BF16/FP8 experts retain their existing draft-only NVFP4 conversion, one
expert at a time. Weight-only declarations and explicit full precision use
W4A16. Under checkpoint precision, declared static group-16 A4 projections use
native SM12 math with their original direct input/weight calibrations. Mixed
native/nonnative expert ranks negotiate W4A16 for the whole group. Resident A4
banks consume live GPU routing plans; host-backed banks decline graph capture.
The [numerical contract](../recipes/cuda.md#nvfp4-precision) and each mode's validation
scope remain separate; activation quantization alone is not a throughput claim.

With `--ple-on-ssd`, affine, BF16, FP8 and NVFP4 n-gram shards use their own
validated row layouts and bounded positional reads. The decoded BF16 bits and
table-scale behavior match the mapped readers; Linux disables read-ahead but
does not promise that the OS will retain no file pages. The reader drains
accepted lookups before closing its descriptors. The pinned
`dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4` GB10 checkpoint passed actual
installed resident-expert, SSD, native-MTP, vision and four-request protocols at
bd1 and AUTO source297. [Exact sources, images and limits](gb10-nvfp4-validation.md)
record the user-selected four-stream comparison. SM89 execution, full-context
capacity and broader model quality remain unqualified by these GB10 checks.

The loader reads each linear by its tensors. An NVFP4 weight is an E2M1 code times its e4m3 scale (a block of 16
inputs) times the tensor's fp32 `weight_scale_2`; an MXFP8 weight is an e4m3 byte times a power of two (a block of
32). Both products fit bf16 exactly, so decode multiplies them in bf16 MMAs, adds each block's products times its
scale in block order and applies the tensor's scale once; the K split depends on the shape alone, so drafted
windows keep serial decoding's bits. Prompts run the MXFP8 linears on bf16 rows and the stored bytes, each byte
times its power of two exact in bf16 and one fp32 sum over the inputs (`--prefill-fp8`: the FP8 prompt matmul).
Tests check the kernels against an fp64 reference built by an independent numpy dequantizer
(`providerone/cuda/nvfp4/format.py`). Both exports store their RMSNorm weights centred (gamma - 1), and the loader
tells centred from uncentred norms by their stored values. An n-gram table's shards must share one layout, or the
load stops.

Block-scaled FP8 linears (ModelOpt `FP8_PB_WO`, the DeepSeek-style layout: e4m3 bytes and an fp32 `weight_scale_inv`
per 128x128 block) are read too. Decode keeps the e4m3 bytes in the FP8 GEMM's fragment order and each (64 inputs,
column)'s block scale as fp32; the lane matmul multiplies a 64-input stage in bf16 MMAs (e4m3 fits bf16 exactly) and
adds the stage's products times its scale in stage order, so the stored weight is exact and rows stay independent of
the row count, as for the other formats. Prompts take the same lane matmul (bf16 activations, the stored bytes, fp32
sums); `--prefill-fp8` runs the FP8 prompt matmul over the same bytes with the block scales as bf16 group scales. A
projection stack that mixes block FP8 with bf16 (`in_proj_b` and `in_proj_a` beside `in_proj_qkv` and `in_proj_z`;
the indexer's projection beside q/k/v) runs each part on its own kernel into its columns. A block-FP8 `lm_head`
stays on the lane matmul with its stored bytes, for decode rows and a prompt's head rows; the draft head's rows are
dequantized and requantized to 4 bits, as for every NVFP4 checkpoint (drafts only). Checked on a local ModelOpt
export with NVFP4 experts, block-FP8 DeltaNet and attention projections, an FP8 n-gram table and NVFP4 MTP experts:
drafted replies equal `"draft": false` ones (six pairs, 2k-16k-token prompts, greedy and sampled), resumed prompts
equal fresh ones, and each reply of 2 and 4 concurrent requests equals the same request alone. On one Spark, one
request, it decodes 6-27% faster than the same weights dequantized to bf16 on the bf16 path (code 59.2 against 49.1
tok/s greedy, chat 36.6 against 34.6 greedy and 41.6 against 32.8 sampled).

The routed experts run on a grouped NVFP4 kernel that reads the step's routing plan on the GPU, so a decode graph
captured for one step's experts replays another step's. A test decodes a checkpoint whose expert picks change every
step with graphs on and off and compares the tokens; on local-inference-lab's and RadixArk's exports, replies with
the decode graphs equal replies without them.

local-inference-lab's and RadixArk's exports were served with `providerone serve` and checked: drafted replies equal
`"draft": false` ones (nine pairs, 2k-16k-token prompts, greedy and sampled), resumed prompts equal fresh ones, and
each reply of concurrent requests (`--parallel 4`) equals the same request alone. Mia-AiLab's mirror loads and serves
through the same code; its replies have not been checked on their own.

Not supported here:
- `--tp 2` on an NVFP4 checkpoint stops at startup. Same-host `--expert-ranks` distributes only routed experts;
  it has a separate [setup and qualification scope](desktop-report-remediation.md).
- `ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4` (186 GB; bf16 linears and n-gram table) has the RadixArk layout apart
  from its bf16 table, which the loader reads, but the whole checkpoint has not been loaded or served here, so it
  is not listed as tested.

- Dense projections (attention, DeltaNet, the MTP head's fc layers, the head) run on the row-invariant EXL3
  linear (`cuda/exl3/linear.py`). Routed experts and the shared expert (as expert 512 of the same table) run on
  the grouped EXL3 expert kernel (`cuda/exl3/experts.py`), each expert matrix at its own width. The fp32 router,
  its top-k with id tie-break, and the write-back in slot order are the MLX path's.
- The tensors a pack leaves unquantized (hyper-connection down / inject / up, DeltaNet `in_proj_a/b`, the n-gram
  key and value) run on an fp16 Triton matmul whose tiles and K split depend only on the shape. No cuBLAS.
- The packs store every centred RMSNorm weight as gamma - 1: the hyper-connection norms, q/k norms, the
  indexer's, the n-gram branch's three and the MTP head's two input norms. The loader detects this and adds 1
  in fp32. Checked tensor by tensor against the MLX checkpoint: after the offset the largest difference is
  0.031 (hyper-connection norms) and 0.004 (n-gram norms). DeltaNet's gated norm, `A_log`, `dt_bias`, the conv weights and the router equal the MLX values.
- The 128 `ple.ngram_embedding.shard_*` tensors are named `.trellis` but are not EXL3 tiles. They use
  ExLlamaV3's n-gram row codec: a row is one fp16 scale followed by 160 values of K bits in a tail-biting mul1
  trellis, and each head has an fp16 bias. The engine decodes a window's rows as ExLlamaV3's `ngram_dequant`
  does, bit for bit (tested at 2 to 8 bits). The rows stay in the checkpoint, memory-mapped.
- turboderp's pack keeps the MTP head's final mixer in `mtp_hyper_connection_mixer_patch.safetensors`,
  outside the index, and the reader loads it from there. A pack that carries the MTP layer drafts with it.
  For the draft head, the head's rows for the draft vocabulary are decoded through the EXL3 linear and
  requantized to 4-bit groups of 32. This affects only which drafts are proposed; verification uses the full
  EXL3 head.
- Prompt chunks decode each dense projection's weights once a chunk and multiply with a fixed-tile GEMM, so a
  prompt's rows do not depend on its chunking; routed experts run the grouped kernel in 1,024-row windows.

#### Against ExLlamaV3 on the same pack

These comparisons were made when the path was written, on the 0.3.4.1 engine, with two packs: turboderp's
3.05 bpw and SAGE, a mixed-K 4.15 bpw pack the contributor built (2 to 8 bits a matrix; not published).

The first comparison is teacher-forced over 2,048 positions: the first 2,049 tokens of ExLlamaV3's
`eval/eval_texts`, all fed in one pass. ProviderOne decodes in 64-row windows. ExLlamaV3 is the fork at 249f22a
with its mixed-K expert path. The token ids are the same for all three checkpoints, which share one
tokenizer.

| | top-1 agreement | ProviderOne NLL | ExLlamaV3 NLL | ProviderOne top-1 acc | ExLlamaV3 top-1 acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| SAGE 4.15 bpw (mixed-K, 2-8 bits) | 0.954 | 1.0640 | 1.0642 | 0.718 | 0.720 |
| turboderp 3.05 bpw | 0.959 | 0.8510 | 0.8506 | 0.774 | 0.779 |
| ProviderOne, MLX 4-bit (same tokens) | | 1.0574 | | 0.726 | |

The two engines' mean NLLs agree within 0.0005. The positions where they pick different tokens are close
calls. Where ExLlamaV3's top two logits are at least 0.5 apart, the engines agree on 98.8% (SAGE) and 99.1%
(3.05) of positions; at a gap of at least 1.0 they agree on 99.7%. ExLlamaV3 is no closer to itself when the
batch shape changes: rerunning the first 1,025 tokens alone, instead of as part of all 2,049, it agrees with its
own full pass on 96.4% (SAGE) and 97.2% (3.05) of positions. At the same positions ProviderOne agrees with
ExLlamaV3's full pass on 95.5% and 97.0%. The per-position NLL difference has a median of 0.018 and 0.011.

On ProviderOne's side, `tests/cuda/test_qwen4_exp_exl3.py` checks the following against the pack that
`PROVIDERONE_EXL3_FLASHNEXT` names, cut to 4 layers plus the head and the MTP head:

- a window of 1 to 128 rows gives one-row steps' logits bit for bit;
- MTP-drafted decoding gives serial decoding's tokens, eager and in CUDA graphs, greedy and sampled;
- a real layer's experts match an fp64 reference and are row-invariant.

Through `providerone serve` on the full packs, each reply was requested with `"draft": false` and again with
drafts. The prompts were the benchmark's two, the raw prompt as chat, and two 256-token chats, each greedy and
with seeds 1234 to 1238. On both packs, 30 of 30 replies had identical token-id SHA-256s. A drafted round
emitted 2.93 tokens on average on SAGE and 3.16 on 3.05.

#### Serial speed against ExLlamaV3

These are decode tokens per second after the first token, on one Spark. Each cell is one stream, 64-token replies,
and the median of seeds 1234 to 1238 after one warm-up. Every engine went through the same client:
`python tools/bench_openai.py http://127.0.0.1:PORT MODEL --tokens 64 --reps 5`. All ProviderOne rows ran in
one exclusive GPU session, with every pack's page cache dropped before each server started. ExLlamaV3 ran behind a
minimal OpenAI shim around its `Generator`, serially: batch size 1, an 8,192-token cache, n-gram tables in host
RAM, no drafts. The ExLlamaV3 SAGE row comes from a second session. In that session it first failed to load
("Insufficient VRAM in split") while the previous server's pack was still in the page cache. The second session
also re-measured ProviderOne on SAGE serially at 34.6 / 34.4 / 34.8 / 34.6, within 3.5% of the table.

| | Code, sampled | Chat, sampled | Code, greedy | Chat, greedy |
| --- | ---: | ---: | ---: | ---: |
| ExLlamaV3, SAGE 4.15 bpw, serial | 22.3 | 22.2 | 22.3 | 22.2 |
| ProviderOne, SAGE 4.15 bpw, serial | 34.3 | 34.0 | 34.5 | 33.5 |
| ExLlamaV3, turboderp 3.05 bpw, serial | 37.0 | 36.9 | 37.1 | 36.9 |
| ProviderOne, turboderp 3.05 bpw, serial | 34.9 | 34.9 | 35.1 | 35.0 |
| ProviderOne, MLX 4-bit, serial | 36.8 | 36.7 | 37.0 | 36.8 |

Serially on the mixed-K pack, ProviderOne is 1.51-1.55x ExLlamaV3. On the uniform 3.05 bpw pack
ProviderOne's serial path is 5-6% behind ExLlamaV3's, and on both EXL3 packs it is 5-9% behind its own MLX path.
With drafts on the current engine (the table above), the 3.05 bpw pack decodes 1.6-2.2x ExLlamaV3's serial speed.

On one GPU, `--parallel N` shares forwards across up to N requests: pure
decode rounds replay CUDA graphs captured at startup within
the remaining admitted memory by default. It preserves the chosen context,
one full window's growth, resize overlap, bounded snapshots, vision/serving
workspace and the configured memory floor; additional streams' context growth
still shares memory through the gate. `PROVIDERONE_MULTI_GRAPH_MIB=N` sets an
explicit MiB ceiling (`0` disables capture). Live checks can stop capture with
a recorded reason; they do not reserve memory against other processes.
Other rounds run eagerly with the same bits. Automatic sizing passed the
[source297 installed GB10 model protocols](gb10-nvfp4-validation.md#source297-auto-graph-protocols);
the [four-stream comparison and user choice](gb10-nvfp4-validation.md#controlled-eight-start-comparison-and-user-selection)
retain observed single-request tradeoffs. `--parallel auto` selects one
request. Tensor-parallel two-rank Flash Next retains serial text
serving through the established communicator and rendezvous store. Concurrent
requests and supported media stay on rank zero in the separate
[same-host expert-rank implementation](desktop-report-remediation.md);
actual two-GPU qualification remains pending. Persistent lone-stream graph
selection remains an isolated candidate with its own gates.
For prefix reuse, the single-request engine and concurrent decoder keep prompt
states; a follow-up prefills the reply again. A kept state stops one token before its prompt's end, so the
same prompt sent again resumes, and so does a next chat turn that renders the generation prompt's `<think>`
and newline as `<think>` and two newlines. The concurrent decoder also keeps the prompt's end with that state (the
state after the last row and that row's logits), so the same prompt sent again joins from it with no prompt pass and
replies exactly as the first request did (not with DFlash2/DSpark or a retention policy, and not after another prompt
resumed that state in place); the single-request engine recomputes the last row. Both also keep states at the second message's start (a shared system
block) and the last assistant turn's start; the concurrent decoder adds the last other message's start (a user turn
or tool result that a client may rewrite next time), and its prompt passes hold up to three such points without an
extra pass (a fourth ends the pass); in the single-request engine each point ends a prefill chunk. Past its eight kept
states, the concurrent decoder first drops the points a conversation's ladder does not need (it keeps the chain's
end, its first point and one point a doubling of distance from the end, from 4,096 tokens), then the least valuable:
a state is worth the tokens it saves x (1 + its decayed reuse count) x 0.5^(age / 120 s) (the shared prefix index,
docs/components/deepseek-v41-prefix-cache.md), so a reused conversation outlives short side requests while an unused one still
ages out. A prompt whose client leaves while it prefills keeps
the state its passes committed. Stream caches grow within the startup window as memory allows;
inspect the reported capacity.

On eight V100s (unique TP8 GPU histories with MTP drafting, the production path) the host-RAM prefix tier
(`--prefix-host-bytes`) can also outlive a restart: `--kv-persist-dir DIR` (off by default) writes it at a graceful
shutdown, after the drain, every kept state spilled into it first, and restores it after the next startup's warmup,
before the first request. Each rank writes its own share (its history pages and indexer pools, MTP rows, recurrent,
convolution and PLE state, compact-indexer and MTP tails, prompt ends) and rank 0 the tier's table, which every rank
reads back; entries keep their order, values and blocks, so a conversation restored from the image resumes with the
same bytes as it would have before the restart. The image restores only under the same checkpoint and MTP companion
files, stored format, KV codec, `--prefill-rows`, history placement (page size, attention degree), layer geometry and
arithmetic selections (execution dtype, `PROVIDERONE_SM70_PROFILE`, `--precision`, prompt FP8, the execution
preparation's numerical selection, an NVFP4 source's family manifest), and only when each entry's KV identity (logical context, position profile,
expert reduction, owned expert plan; not the per-startup coordinate activation, which no stored byte depends on)
matches the slots; otherwise every rank discards it and the server starts cold. `--kv-persist-max-bytes` bounds the image per rank (the
most valuable entries first). DIR is created 0700 and must belong to the server's user; one server and one deployment
per directory (`DIR/.lock`; a mismatched image is deleted). The retention policy's RAM tier, vision and serving
profiles have no host prefix tier and refuse the flag. Allow the write in the stop timeout: `tools/launch_cuda_tp.py`
logs its allowance (192 s with the default drain and 8 GiB/rank tier, so `docker stop -t 203`). CPU-tested only: the
V100 restart and its persist and restore times are not measured yet.

With `--parallel N`, a prompt prefills inside the rounds: each round runs the live replies' windows and the next
prompt pass (up to 2,048 rows, several prompts packed) in one forward, and each layer's experts once for both. Every
reply still equals its solo run. The cost is decode speed while prompts fill: a pass of more than ~500 rows reads
most of the experts, so live replies decode at about a tenth of their usual rate during a burst's prefill (2.6-3.2
of 32-41 tok/s on one Spark) instead of stopping. `--decode-share S` sizes the passes so a round's decoding takes
that share of the pass's time: 0.25 about doubles decode during a prefill and roughly halves prompt speed. The
default, 0, keeps whole passes. On tensor-parallel targets, where a round's window rides the prompt pass's rows,
the share is forced to 0; while replies decode, passes run in automatic layer groups with a decode round after each
(about 160 ms per group and round since 2026-12-05; 175 ms from 2026-11-20).

Prompt piece sizing retains the fork's admitted workspace plan. The default
chunk geometry is 2,048 rows (1,024 on V100/SM70); the runtime can select a smaller fitting plan.
`serve --prefill-rows N` or `PROVIDERONE_PREFILL_ROWS=N` (256 through 16,384; the flag overrides the
environment) explicitly sizes prompt buffers and enters the capacity estimate. Shared-round pacing retains its 128-row floor
and bounds each pass by the prepared prompt workspace. The current GB10 profile
explicitly selects 2,048 rows. Choose a value from matched complete-request
measurements on the actual host; an upstream auto-calibration policy is not
selected by this integration.

N-gram tables are file-backed host data. On unified-memory GPUs they compete with weights and cache
allocations for RAM, so a checkpoint's GPU allocation alone does not describe its memory requirement. An explicit
`--context` that leaves them no room is reported at startup; their lookups then page from disk, a cost of about 1.3x
on prompts.

`--ple-on-ssd` selects bounded demand reads for supported affine, BF16, FP8
and NVFP4 n-gram layouts. EXL3 uses its native mapped table. The earlier
[Apple Silicon memory and throughput measurements](https://github.com/kklouzal/ProviderOne/blob/ffc4fa7f6c3def9d8e046078994a702a37f8a5bd/docs/recipes/qwen3.8-flash-next.md#serving)
describe the former MLX implementation.

`--draft-method auto` (the default) selects from the checkpoint passed through
`--drafter`. Use `--draft-method mtp --drafter /path/to/mtp` or
`--draft-method dspark --drafter /path/to/dspark` to require a method explicitly.
A mismatched checkpoint is rejected before target payload loading. Included
MTP heads on other Flash Next CUDA formats remain supported; DSpark currently
requires the GGUF SM70 text provider and its full target vocabulary.
`--mtp-drafts` controls proposal depth for either method, `--mtp-confidence`
controls its stopping threshold, and `--no-drafts` selects serial execution.
DSpark uses the existing position-keyed target verifier and shared scheduler.
Its proposal graphs use the explicit admitted optimized profile; current host
evidence and numerical qualification limits are recorded in the [V100 note](v100-flashnext-validation.md).

`--draft-method dflash2 --drafter /path/to/dflash2 --tp 8` selects the implemented
four-row DFlash2 candidate through this same engine and scheduler. It requires
the resident GGUF SM70 text profile, GPU history, and
`--execution-profile-manifest /path/to/manifest.json` with a complete
`draft_pairing` section. That section binds exact target/draft/prepared-tokenizer
content, completed HC feature taps/transforms, actual token IDs, FP16 draft
weights/window, selector probabilities, and target numerical policy. Geometry
or a repository name alone cannot authorize this pairing. Content verification
finishes before CUDA allocation; one leader reads the shared immutable payload
and every rank validates its own opened files. The default `auto` also detects
this architecture and requires the same manifest.

For DFlash2, `--mtp-drafts` is a maximum from zero through three. Positive
proposal counts retain the four-row draft computation; counts are chosen from
the current frozen operation's reply/context/row budgets before drawing.
An enabled request with runtime proposal length zero maintains the bounded
conditioning window. Request `draft:false` selects the serial reference and
skips draft capture/conditioning; its inactive draft snapshot cannot initialize
a later enabled request. A background request that yields its lane continues
from its prompt plus its already-published token IDs, prefilled as its context,
and draws only the fresh suffix under the current proposal policy. Sampling uses standard rejection with
the actual conditional selector probabilities. `--mtp-confidence` does not
truncate DFlash selector paths. Target graphs are disabled for this initial
feature-capture implementation. Other DFlash architectures, TP geometries,
vision, RAM history and startup proposal depths above three refuse explicitly.
This is an **unqualified candidate**: CPU/source controls do not qualify actual
TP8 HC parity, the new SM70 stack, selected-target quality, acceptance, resource
peaks or V100 performance. The current design selects SC117 IQ3_S and separately
requires image/video-to-text plus multimodal method gates; this text-only
implementation has not completed those required extensions. Earlier Huihui
controls remain scoped references. These model/device gates remain unrun.

For the qualified eight-V100 geometry, `PROVIDERONE_SM70_PROFILE=optimized` selects
the canonical SM70 operators before admission/loading; Compose uses
`TF_SM70_PROFILE`. The reference profile remains the general default. Native
attention has an explicit 65–8192real-query-end scope with original Torch
fallback elsewhere. This operator profile is independent of `--draft-method`.

For resident GGUF concurrent serving, reserve equal full windows with
`--context LIMIT --parallel N --kv-full-windows N`, N≥2. Choose LIMIT near the
model maximum, then the largest count admitted with workspace and graph room.
This flag covers target and selected drafter caches. V100 Compose exposes
`TF_KV_FULL_WINDOWS` and defaults it to `TF_PARALLEL`. Counts have no parity
restriction. The default CLI shared growth policy is unchanged.

The selected eight-V100 C22 configuration is stock MTP depth3/confidence0,
INT8 K/V, `--context 262144 --parallel 3 --kv-full-windows 3`. All eight ranks
preallocate three complete windows; full-window concurrency/SSE/cancel/prefix
and 9+12live quality cases passed. DSpark's bounded best depth was 3 with two
262140-token windows. See the validation note for measured workload/quality
limits; these allocations are not a full262K numerical benchmark.

For native V100 Q4, select `--kv-dtype rotorquant-signed128-4` or
`--kv-dtype rotorquant-signed64-norm4`; both use the existing registered
128-component/group, four-bit payload/FP32-scale descriptors with distinct
basis/norm identities. Four full 262144-token windows were materialized on the
eight-V100 host. These two legacy Q4 sides do not borrow prompt prefixes: serial
and concurrent requests prefill cold while retaining request-local KV and MTP.
The owned unique-history formats, including `rotorquant-iso64-norm4-h64`, borrow
prompt state like FP16/INT8 ([API](../api.md#flash-next-cuda-proposal-and-cache-options)).
Both legacy modes completed 714 teacher steps; their broader PPL ratios 1.00652/1.00804
versus INT8 mean they are explicit lossy choices, not quality-equivalent defaults.
See the V100 validation before selecting a production format.

### From `ram-experts.md`

On a GPU with separate VRAM, use `--vram-experts auto` to size the expert cache from the VRAM remaining after
the model's other allocations. Attention and routing weights, KV caches,
recurrent state, and compute buffers stay on the GPU. Model weights and the
expert pool are shared by all parallel slots; each slot needs separate sequence
state. Automatic sizing accounts for the configured context, KV formats, MTP,
all configured parallel slots' scratch and sequence state, retained prompt
states, and transient workspace before choosing
whole expert cells. The chosen size is fixed for the engine's lifetime and is
reported at startup. It leaves allocation headroom rather than treating every
physically free byte as usable expert storage.

Automatic sizing materializes EXL3's lazy prompt workspaces before measuring
free VRAM and uses one 512 MiB allocation margin in addition to the explicitly
budgeted future state and workspace. It sizes the pool once before the first
expert lease; it does not compete with requests for memory at runtime. Unified
memory devices retain the existing numeric-budget behavior and reject `auto`.

On a dedicated discrete-GPU host, explicitly setting
`PROVIDERONE_CUDA_MEMORY_RESERVE_GIB=0` removes that optional margin. Positive
values replace it with the specified GiB reserve. The selected value is captured
once and shared by pool planning, final admission and the runtime memory gate,
including expert followers. Required future KV, snapshots and workspace remain
reserved. `PROVIDERONE_MEMORY_RESERVE_GIB=8` independently retains 8 GiB of host
admission headroom; the discrete-only override never lowers unified RAM reserves.

An explicit `PROVIDERONE_CUDA_MEMORY_LIMIT_GB` is an absolute allocation cap:
automatic sizing subtracts existing allocations and retains its future workspace
and selected margin within that cap as well as physical free memory.
`--kv-full-windows N` can reserve fewer full windows than concurrent slots with
`--vram-experts auto`; the slots then share an enforced growth budget. Requests
can wait or fail explicitly under pressure. Omit it to retain every slot's full
window reservation. Existing memory-wait/stop metrics expose that pressure.

`--vram-experts-pin off|auto|on` defaults to `off`. The other modes admit the
complete page-backed host allocation geometry against host and cgroup room,
then register model-owned authority in separate allocations. `auto` retains
pageable storage on a declared resource/capability refusal; `on` requires
registration. Unknown CUDA failures stop loading. Registered sources upload
directly; pageable sources retain pinned staging. Startup identifies actual
pinned, pageable or mixed authority and retains its admission receipt.
Pages stay registered until all copy/compute consumers retire.

An earlier fixed-cell RTX PRO 2000 Blackwell run (16 GB VRAM, 64 GB RAM) with
`turboderp/Qwen3.8-Flash-Next-exl3` at revision
`65c895314393431c09050b2e04e250836b3a6eb4`, INT8 KV, a 2,048-token context,
four slots, and YaRN factor 2 chose 2,341 expert cells: 5,753,241,600 bytes
(5.36 GiB). It left 134,469,952 bytes for full-window KV growth and its copy
overlap, 1,387,954,176 bytes for retained/in-flight states, and 2,068,480 bytes
for prompt temporaries, plus the 512 MiB margin. Less than one expert cell
remained after those reservations. The final compact arena holds 4,632 resident
cells, with at most 4,583 arbitrary experts borrowed by one lease, within the
same 5,753,241,600-byte (5.36 GiB) expert-storage budget. Its packed GPU storage
uses 5,752,012,800 bytes after whole-cell rounding. This changes cell geometry; the
four full-context slots' scratch and sequence-state reservation remains
separate from the pool. The original expert payload authority occupies
30,948,556,800 bytes (28.82 GiB) in pageable host RAM, before other host allocations.

For the baseline arena's repeated 128-token greedy reply, a 0.5 GiB pool measured
6.28–6.33 decode tokens/s without drafts and 7.34–7.35 with warmed MTP.
Automatic sizing measured 9.21 and 11.96–12.00 respectively, with identical
output tokens. Warm MTP reused 45 prompt tokens. The serial request's expert
hit rate rose from 24.03% to 67.49%. These are observations for this model,
runtime, and prompts, rather than throughput guarantees or measurements of the
final compact arena.

A historical controlled comparison of the baseline and compact arena, with
prefetch disabled in both arms, completed 20 matched trials per region in alternating baseline/candidate/candidate/baseline
order. Complete request medians were 8.09→11.64 tokens/s for serial greedy,
12.76→21.95 with MTP, and 48.82→81.71 aggregate tokens/s for four simultaneous
requests. All 240 timed requests produced the exact 64-token teacher output.
Expert bytes copied per output token fell by 52.3%, 60.9%, and 61.4%, respectively.
Constructor time increased from 225–228 seconds to 280 seconds. These results
apply to the tested 2,048-token INT8/YaRN-2 region and intermediate source build;
they do not prove that a full 524,288-token window fits this GPU. See
[optimization validation](optimization-validation.md) for the run-order,
uncertainty, exact sampling checks, and remaining final-build gates.

Current normal Source06 qualification on the same RTX PRO 2000 used image
`sha256:cf99e0cf0ab8007f0cfcad962c7df3aac8a845f743619fa9e3616239b8847a08`,
source UID `0b6aa865d82a70e5b2633e90c6ad3e8c7670579f45a078b235f904e81ca48c2e`
and wheel `80f1c23f390da93ead7a88928f3b19b0448508567c5e95464c7b9940d8c9842e`.
It retained the compact arena and the same checkpoint, 2,048-token context,
four slots, INT8 KV, YaRN-2 and MTP-4/confidence 0.5, with eager execution
and full default n-gram prefetch. Stock-policy median complete generation
rates were 11.74 tokens/s for serial greedy, 21.94 for one MTP request, and
82.39 aggregate across four concurrent MTP requests. Each rate describes
20 warmed short-prompt trials from two stock-policy process starts, with
64 output tokens per request. These consumed `Engine.generate` operations
include synchronized GPU completion; first-token and stall timings come
from generation callbacks, not HTTP clients.

All 308 requests across the four qualification starts reproduced the original
teacher. Each start completed the selected n-gram table's full prefetch,
refused optional table pinning, and retired all engine, cache, scheduler and
process owners. Sampled cgroup RAM peaked at 46.595 decimal GB under the
56 GB/no-swap limit; Torch peaks were 14.002 GB allocated and 14.321 GB
reserved under the 15,868,952,576-byte GPU grant. The two stock constructors
took 244.37 and 241.21 seconds. These observations do not establish a new
speedup, general answer quality, HTTP performance or sustained four-full-context
capacity. The original notification policy remains selected; its guarded
alternative did not establish repeatable superiority across independent
starts. The current normal installed CLI/API baseline also passed its seven functional groups;
see the [README API qualification](measurement-archive.md#earlier-installed-cliapi-qualification).
Final candidate decisions and changed shipping-runtime requalification remain separate.
See the [current reference in the README](measurement-archive.md#current-default-prefetch-reference).

A separate earlier batch of four simultaneous requests with 1,805–1,808
prompt tokens and 64 output tokens also completed. The GPU-thread observer saw all four slots active; minimum
observed free VRAM was 1,042,087,936 bytes, with no OOM or swap use. This first
long-prompt batch included prompt work and was the first batch of that shape;
compilation overhead was not isolated. It is not a warm four-request throughput
measurement. All measurements used the pinned
PyTorch `2.16.0.dev20261006+cu134`/CUDA 13.4 runtime.

The affine loader reads two experts' projections at a time directly into CPU memory and
packs its existing bits into the CUDA kernel layout. It never uploads the full
expert stacks first and never dequantizes or requantizes them. A single fixed GPU
pool is shared across main and MTP layers. By default, two expert-sized pinned buffers stage
cache misses and cold expert weights stay pageable. Explicit host registration uses direct uploads instead.

Weight-only ModelOpt NVFP4 routed experts read original packed codes and E4M3 scales on the
selected CUDA device, permute their original bits there, then synchronously copy
the result into CPU authority. Global-scale conversion stays on CPU and retains
the existing arithmetic. Only one expert's raw payload and packing temporaries
are live at a time; their loading allowance is charged even without an MTP
bank. This does not quantize activations or change Flash Next's W4A16 math.
Startup performance qualification of the CUDA packing change remains pending.

Declared static group-16 ModelOpt A4 has a separate native SM12 adapter under
checkpoint precision. It preserves both direct FP32 calibrations per projection;
main A4 and draft-converted W4A16 MTP have separately admitted six/four-field
layouts in the shared fenced pool. Resident A4 uses live GPU routing plans and
supports graph capture; host-backed leases still decline capture. Explicit full
precision and the negotiated nonnative expert-group policy retain W4A16. See
[the precision contract](../recipes/cuda.md#nvfp4-precision). Full-model and startup
performance qualification of this new path remains pending.

NVFP4 admission counts the Reader's two pinned allocations with their allocator
bucket rounding (a 256 MiB backing bound on the pinned runtime), alongside the
larger of buffered source bytes and a subsequent CPU field publication. This is
host allowance; it does not add 256 MiB to device packing scratch.
The expert upload staging allocation uses the same pinned bucket bound. Staged
Windows reads instead reserve their cached pinned read buckets alongside CPU
publication; their actual execution qualification remains separate.

For EXL3, CPU authority contains compact original trellis bytes without padding.
Fixed GPU cells are sized for the largest gate/up/down bundle in the model. With
numeric budgets or `--vram-experts auto`, final startup sizing can use smaller routed cells when all
routed bundles have one size and every named shared bundle has one larger size.
It reserves a cell for each shared expert and uses the remaining space for routed
experts, within the original packed-weight and publication-device budgets. Other
distributions retain fixed cells. Diagnostics distinguish resident cell capacity
from the maximum number of arbitrary experts that one lease can safely borrow.
Numeric pools are finalized after loading, before the first lease, using a
single bootstrap cell so arena replacement never duplicates a full pool.
Prepared
FP16 scales, logical pointer/width tables, bounded pointer-publication buffers,
and wave controls are admitted separately from the packed-weight pool. Original
codebook markers and scale payloads are validated at loading; nonfinite scales
are rejected before becoming GPU metadata.

The EXL3 loader batches complete expert bundles into bounded reads of at most
16 MiB, borrowing views until their copies finish. Larger bundles use sequential
projection reads. Read failures drain outstanding work and preserve the original
error before releasing the loader's resources.

The cache uses bounded aging frequency counters, with recency and physical slot
as deterministic tie breakers. Frequently reused experts can remain resident
across layer calls. The distribution can change: counters age, and every selected
expert remains eligible for execution. The router's choices, top-k weights,
quantization, pair ordering, and reductions remain unchanged. A request cannot
restrict routing to cached experts.

Larger pools rank missing routed experts together. A bounded private startup
calibration selects between exact repeated scans and partition selection; it
retains raw timings and runtime provenance. Both preserve frequency, recency,
aging, protected entries, and physical-slot tie order. Small pools and single
misses retain their original selection path. Original ranking also remains
available when a large pool's representative
calibration cannot fit its optional startup budget. This does not limit the
supported pool size or invent a ranking cutoff. Single-wave EXL3 execution uses the
original GPU routing table after validating the host snapshot, avoiding a second
routing-table upload.

A prompt or mixed batch can select more experts than the pool holds. Execution
windows the existing grouped plan items and remaps their expert IDs to cache
slots. Each window finishes gate/up and down before its slots may be reused.
Transfer staging and stream changes are ordered with CUDA events. The ordinary
writeback runs once after all selected experts finish. Single-request decode,
concurrent decode/prefill, vision's text layers, MTP, and YaRN use the same path.
Host-coordinated forwards run eagerly; full-forward CUDA graphs are disabled.

The EXL3 adapter preserves native logical expert IDs and row/slot order. Each
wave publishes leased pointers, executes its selected pairs, and retains the
other slots' outputs until all waves finish. It then performs the native weighted
combination once. Duplicate valid expert IDs within a row are rejected before
native grouping; the existing native limit is 32 route slots including shared.

CPU expert payloads and aliases are immutable for the cache's model lifetime.
The cache bounds storage, frequency history, resident metadata, and staging;
explicit close waits for outstanding consumers. Failed scheduling contains the
affected cache instead of continuing with partly installed entries. Consumer
errors propagate while completion events keep outstanding work ordered.

CUDA n-gram page locking is optional. Startup keeps its existing device-room
check and independently checks available host RAM and each exposed cgroup
limit. Anonymous expert copies, kernel storage and already pinned pages remain
charged. Only an observed childless current cgroup with no protection along
its visible ancestry supplies clean file-LRU credit; ancestors may use only
that same leaf credit, capped by the selected payload. Unsupported counter or
protection capabilities deny optional pins. The selected tables' complete
page footprint is charged once. Shared-memory service growth and the
existing host reserve retain their room. A denied admission or refused lock
leaves the complete prefetch enabled and its mappings evictable. The startup
capacity receipt records this decision under `ngram_pin_admission`; resource
snapshots do not reserve memory against other processes.
NVFP4 n-gram tables retain their existing `lock()` refusal and remain evictable.

The checked-in tests use independent CPU packed-byte oracles and the unchanged
resident CUDA execution as an oracle, including forced eviction, shared experts,
MTP, mixed requests, stream ordering, mutation/resource failures, and memory
bounds. A complete trained EXL3 checkpoint also passed 32 paired resident/cache
checks on GB10: all 25,137 bundles and 30,948,556,800 original trellis bytes matched,
as did routing, full-vocabulary logits, greedy and seeded MTP, n-gram rows, prefix
restoration, and storage growth. That run used 109 cells in a 267,878,400-byte pool,
with no container swap and at least 18.39 GiB of sampled available host RAM.
A separate 33-check run also matched a 112×112 image prefill through the original
BF16 vision tower, with at least 17.31 GiB of sampled available host RAM. These
functional runs do not establish language quality, broad vision accuracy, or
discrete PCIe performance. Those require separate measurements. The GB10 recipe uses resident
experts, YaRN 2x, and four request slots.

The grouped kernels reuse weight tiles across up to 16 routed rows in decode
and 64 rows in prefill. Additional tiles and later requests can reuse an expert
again. The current miss path uploads immutable packed weights, using direct DMA
for registered authority or pinned staging for pageable authority, before the
consuming kernels. Ordinary CPU tensors cannot be passed to
these kernels: they require CUDA weight tensors. Direct access would require a
validated mapped allocation/alias and matching lifetime rules, or hardware and
driver support for another host-access mode. Unified-memory page faults may
trigger migration, as described in the
[CUDA memory guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html).

A possible hybrid would stream genuinely cold, single-use experts from mapped
host buffers and promote experts when reuse justifies it. Reading remotely and
immediately uploading the same weights can move their bytes twice. That choice
needs a complete miss/decode/prefill comparison on the intended discrete GPU,
including mapping, staging, promotion and memory costs. GB10's shared-memory
measurements cannot establish that PCIe tradeoff. The flag rename changes the
budget's name; the validated upload-and-cache policy remains the same.

The earlier NGC/nightly build recorded in the linked receipt passed 1,666
applicable Linux CPU checks
(six platform/fixture skips) and 194 affected CUDA checks. The built verification
image also passed all 28 feature checks with bytewise tensor comparisons.
Complete synthetic startup and cache-policy replays matched native packed
weights, generated tokens, logits and residuals. Recorded conditions, numerical
oracles, paired timings and limits are in
[the validation receipt](receipts/ram-experts-validation.json).

The option is now `--vram-experts`; its Python budget keyword and admission
receipt key are `vram_experts`. The previous spelling is refused. The earlier
rename qualification recorded in its receipt passed 1,669 packaged Linux CPU checks (six skips) and both actual CUDA cold
load/YaRN/MTP cases; runtime help and source/dependency audits passed. See the
[rename validation receipt](receipts/vram-experts-rename-validation.json). The original
performance receipt above records its own earlier source revision.

### From `cuda.md`

The shared [metadata resolver](../model-metadata.md) reconciles recognized
quantization sidecars before format preflight. NVFP4 activation selection follows
per-projection declarations and validated scales; W4A16 remains weight-only even
when a stored input scale exists. Explicit precision flags remain authoritative.
Reply EOS also includes the tokenizer's declared EOS, and template file/name
overrides use the same captured source for rendering, probes and counting.

Mia-AiLab's checkpoints on Hugging Face (30 Sep 2026):
- Loaded and served here: `Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw` (two Sparks; a byte-identical re-host of Brandon M.
  Music's `brandonmusic/GLM-5.3-Flash-tr3-4bpw`, under his ShapleyMCG License 1.0) and
  `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4` (found by its `model_type`, `qwen3_8_flash_next`).
- Not tried yet: `Mia-AiLab/Qwen3.8-27B-EXL3`, `Mia-AiLab/Qwen3.8-27B-EXL3-2.0bpw`,
  `Mia-AiLab/Qwen3.8-27B-EXL3-3.5bpw`, `Mia-AiLab/Qwen3.8-27B-DFlash2-EXL3-5.0bpw` (a drafter),
  `Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw` and `-3.0bpw` (DeepSeek-V4 then had no CUDA engine; the later
  [DeepSeek-V4.1 V100 lane](../recipes/deepseek-v41-v100.md) reads GGUF, not EXL3).
- Not readable: the GGUF repositories (`Qwable-3.6-27b`, `Qwable-3.6-27b-MTP`, `Qwable-3.6-35b`,
  `Gemmable-4-12B-MTP-GGUF`, `Gemmable-4-31B-MTP-GGUF`); ProviderOne then read no GGUF. Its later GGUF readers
  are the V100 Flash Next and DeepSeek-V4.1 lanes; the former GLM MLX recipe converted Q8_0 GGUF files offline
  ([historical GLM recipe](https://github.com/kklouzal/ProviderOne/blob/ffc4fa7f6c3def9d8e046078994a702a37f8a5bd/docs/recipes/glm-5.3-flash.md#8-bit-from-a-q8_0-gguf-without-loss)).

Prompts take bf16 activations by default. What that costs against the FP8 prompt path (`--prefill-fp8`), by
format ([prompt precision](../recipes/cuda.md#prompt-precision)):
- EXL3, every family: nothing; EXL3 prompts never took FP8 activations.
- NVFP4: about level on Flash Next (0.94-1.03x from 2k to 64k on local-inference-lab's export; RadixArk's has no
  FP8 prompt kernel, so nothing changes). The 27B's NVFP4 export runs its prompts in its own math by default
  ([NVFP4 precision](../recipes/cuda.md#nvfp4-precision)): 6,296-7,484 tok/s from 2k to 32k on an RTX PRO 6000, 0.95-0.97x vLLM's;
  at `--precision full` its bf16 prompts run 3,005-3,267 tok/s.
- MLX 4-bit: 0.73-0.82x on the 27B and 0.90-0.96x on Qwen3.6 from 2k to 128k; `--prefill-fp8` gives that speed
  back at FP8's precision. Flash Next's, GLM's and Nemotron's MLX 4-bit prompts were already bf16, so nothing
  changes for them.

On Flash Next's NVFP4 checkpoint (MXFP8 attention and DeltaNet layers), bf16 prompts run 0.94-1.03x the FP8 ones
from 2k to 64k. Most of the 27B's prompt time is matmuls, four fifths of a chunk at short context. At bf16 they run at
about 88 TFLOPS, 84% of the GB10's practical bf16 rate, against about 130 for the FP8 kernel.

Flash Next ModelOpt routed experts follow their per-projection declarations:
weight-only projections stay W4A16; declared static group-16 A4 uses native math
on SM12. A routed bank must have uniform activation declarations; mixed A4 and
weight-only projections require `--precision full`. Its `input_scale` and
`weight_scale_2` are direct dequantization scales.
ProviderOne uses explicit FP32 round-to-nearest operations and multiplies the
original scales for alpha, without a reciprocal roundtrip. This defines its
native arithmetic; it does not promise bit identity with ModelOpt training
fakequant or another runtime's approximate-reciprocal kernel. Shared experts,
backbone and MTP retain their own declared representations and draft exclusions.
An expert group negotiates one math policy before expert payload allocation: all-native ranks
can use A4; a group containing a nonnative rank uses W4A16 throughout.

Installed ARM source `bd1f0e9d` ran the full Flash Next ModelOpt export
`dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4` on GB10 with resident routed
experts, SSD n-grams, native MTP, vision and four concurrent slots. The
[source-specific validation](gb10-nvfp4-validation.md) records exact 512-token
serial/MTP/concurrent identity, image/video and strict-tool checks, observed HTTP
rates and remaining final-composition/performance gates.

The normal public constructor was exercised on `RishabhSinha/Qwen3.5-9B-NVFP4` revision
`d51f8fa57a09df7d91a2d84017b7f7cb310887da`, a compressed-tensors `nvfp4-pack-quantized` export,
on the RTX PRO 2000 Blackwell with 16 GB VRAM and 64 GB RAM. The Source06 image identified in the
[README](measurement-archive.md#additional-exercised-checkpoints) completed nine 64-token generations each for
`full` and `checkpoint`, exactly matching each mode's prior teacher. The runs used context 512, one stream,
max row width 16, BF16 KV, drafts off, `--prefill-fp8` disabled and the default 4 GiB reserve, through the
public constructor without admission, loader or precision hooks. Checkpoint/model bytes remained unchanged,
and model allocations and reservations returned to zero on close. This coverage does not establish other
export layouts, drafted or concurrent decoding, cross-precision equality or broader quality.

The current installed desktop image also ran the real ModelOpt export
`surogate/Qwen3.5-9B-NVFP4`, revision `3410fbc4f4075661f58f6b222d05b6dde646b8c1`,
in both precision modes with four slots and a configured 16,384-token window.
Each mode reproduced three 512-token coding replies and passed supported
API/concurrent/strict-JSON checks through composite verification. This export
needs explicit `stop: ["<|im_end|>"]`; its JSON-call template correctly refuses
XML-only strict function tools and the strict Harness catalog. The
[qualification](small-nvfp4-validation.md) gives exact observed rates,
resource limits, images and retained failed test assumptions. It does not
qualify Flash Next's RAM-backed experts or new drafting/vision configurations.

`nvidia/Qwen3.8-27B-NVFP4` ran on an RTX PRO 6000 Blackwell Max-Q and a DGX Spark (GB10). The SM 8.9, 9.0 and 10.0
builds are compiled, and their math is checked on Blackwell: the SM 8.9-10.x choice served with drafted == serial,
and the split-K reduction those GPUs take without clusters bit for bit against the clusters' one. They have not run
on those cards yet.

CUDA `--parallel auto` serves one request at a time, except Flash Next GGUF GPU histories, which compute equal
full-context capacity. Set an explicit `--parallel N` above one for shared rounds: Qwen3.8-27B on one or two ranks,
Flash Next on one rank, Flash Next GGUF/SM70 on TP1/2/4/8, Gemma 4 on eight V100s (`--tp 8`, 1-32) and Qwen3.6 on
one rank; Nemotron and GLM remain serialized. The shared
scheduler admits requests between decode rounds, then verifies each active stream's drafts together and commits
each stream independently. On the 27B, a new prompt prefills 1,024 tokens a round while the other streams keep
decoding, and its state is kept at message starts (the second message and the last assistant turn), so prompts that
share a system prompt or extend a conversation resume there with a fresh prefill's bits.

Cache capacity is fixed at startup and bounds prompt plus reply.
A positive context that exceeds the startup budget is refused; automatic capacity is an estimate.
The budget grants a discrete card its free memory less a floor of a tenth of the card, at least 4 GiB, for the
CUDA context and workspace memory the estimate does not count. `PROVIDERONE_MEMORY_RESERVE_GIB` moves that floor
(at least 2 GiB), and `PROVIDERONE_CUDA_MEMORY_LIMIT_GB` caps the grant from above in GiB, an absolute budget like
the MLX one. A floor close to the smallest can end requests with CUDA errors mid-reply
(`PYTORCH_CUDA_ALLOC_CONF` `=` `expandable_segments:True` reduces fragmentation near the cap).
`PROVIDERONE_CUDA_MEMORY_RESERVE_GIB` separately sets the discrete GPU reserve,
accepting finite values from zero to the device's size. It overrides the global
reserve for discrete CUDA admission and the automatic expert cache's usual
512 MiB margin, without subtracting it twice. Unset retains existing defaults.
For a dedicated host with an 8 GiB RAM reserve and all available VRAM, set
`PROVIDERONE_MEMORY_RESERVE_GIB=8` and `PROVIDERONE_CUDA_MEMORY_RESERVE_GIB=0`,
leave absolute memory-cap variables unset, and launch without container CPU/RAM
caps. Mandatory allocations and future KV/workspace reservations still apply.
Host admission observes available RAM at its boundary; it cannot reserve that
headroom against other processes. The local qualification additionally monitors
`MemAvailable` and stops its owned validation server if it falls below 8 GiB.
Unified-memory GPUs share physical RAM with host buffers and file-backed model data. Admission uses the
host's available memory, reclaimable page cache included, less a floor of a tenth of RAM (at least 4 GiB) that
`PROVIDERONE_MEMORY_RESERVE_GIB` can move, and considers mapped-table residency when sizing an automatic
window. It accounts for stream count and retained caches where concurrency is enabled.

Two-rank Flash Next, Nemotron and GLM requests finish on both ranks after a client disconnects, keeping the
collective sequence aligned. `--name` sets the served model ID and `--alias` adds IDs it also answers to. `--thinking`,
`--reasoning-effort`, `--thinking-budget` and `--thinking-loop-guard` set the defaults a request's
`chat_template_kwargs.enable_thinking`, `reasoning_effort`, `thinking_budget` and `thinking_loop_guard` override
([thinking loop guard](../api.md#thinking-loop-guard)).

Qwen3.8-27B and Qwen3.6-35B-A3B keep each attention layer's keys and values in an arena of CUDA virtual memory
([`kv_arena.py`](../../src/providerone/cuda/kv_arena.py): `cuMemAddressReserve`, `cuMemCreate` and `cuMemMap` through
`libcuda`). An arena reserves addresses once for the rows its cache may hold and maps physical memory at its end,
in the driver's allocation granules, as the cache grows: rows never move, so growth copies nothing. Admission rounds
each cache's rows up to 2 MiB; a supported driver's actual mapping granule divides that bound. A dropped cache's memory goes back to the driver, not to PyTorch's caching allocator, once
the work queued before it finishes, so `torch.cuda.memory_allocated` leaves it out while `nvidia-smi` shows it. A GPU
or driver that does not report virtual memory management, or whose granularity does not divide 2 MiB, is refused at
startup before weight loading. Admission rounds each independent retained lineage's K/V mappings separately;
the current lineage and its clones share their arenas, while MoE MTP graphs retain separate buffers. The NVFP4 MoE
expert-pool reservation uses the same rounded mappings for live lanes and retained prefixes, with no growth-copy
allowance. Shared live-memory checks count queued arena releases as allocated until the driver frees them; reading
the budget does not synchronize or reap caches. The arena implementation was checked on an RTX PRO 2000 Blackwell (2 MiB granules); final composed-source
GPU checks and GB10 qualification are pending.

If a cache finalizer cannot establish CUDA completion, the driver retains its mappings and reports the original
failure at the next startup, arena or memory-budget operation. It refuses further ownership operations without
freeing memory that may still have consumers; restarting the process ends that failed driver's lifetime.

### From `qwen3.6-moe.md`

#### Heretic NVFP4 host check

The GB10 held `AEON-7/Qwen3.6-35B-A3B-heretic-NVFP4` at revision
`3d05c6063e82cdae8dd1b9362116ea71be8d1439`. Its 11 files, including the unchanged
23,354,242,448-byte safetensors file and ancillary metadata, were copied to the
RTX PRO 2000 Blackwell host and fully verified against the publisher's pinned
hashes. This is the 35B-A3B Heretic model, not the dense Qwen3.8-27B.

The ordinary installed runtime `a44085dc…`, application source `8cf97219`,
correctly refused `compressed-tensors nvfp4-pack-quantized` at capability
preflight. That recorded image read MLX affine 4-bit/group-64 weights on CUDA;
the refusal is retained as historical evidence before the new reader below.

Headers show **18,119,639,040 bytes (16.88 GiB)** of routed expert payload,
before shared experts, backbone, state or KV. Fully resident execution therefore
cannot fit the 16 GB card. The historical image lacked this family's NVFP4 MoE
reader and RAM-expert path. The installed CLI test exposed no GPU and stopped before weight
loading. No decoder, GPU admission, OOM, model-quality or throughput pass is
claimed by that historical run. The [receipt](receipts/verification-heretic-a3b-20261017.json) preserves the
input identities, installed refusal, size evidence and verification limits.

When resident experts cannot fit the minimum admitted state, omitted
`--vram-experts` selects RAM-backed experts automatically. A numeric GiB budget or
`auto` explicitly selects the bounded pool; `--vram-experts-pin off|auto|on` controls
authority registration. The pool reserves future KV, retained states, draft
contexts and runtime scratch before choosing its final size. It requires discrete
VRAM, a fresh native CUDA allocator and stable allocator configuration through
startup. Reused/unproved allocator state fails explicitly. Resident execution may
use unified memory. Resident banks group each layer's routes on the GPU (no host
read of the picks) and run staged native FP4 activation kernels that also compute
the layer's shared expert as the bank's last cell when it has the routed experts'
A4 storage (otherwise it keeps its own projections); cached banks plan host windows
from the picks. Tests compare both paths bit for bit. With one resident stream,
verification rounds that form a chain (serial steps, DFlash v1 and copy proposals)
replay CUDA graphs captured at startup for the smallest context span (larger spans
on first use). The graphs' attention buffers are reserved at the full context once
and are the stream's only attention cache: every prefill extends them in place and
kept prompt states share them; a new conversation moves the previous one's kept
states to buffers sized to their rows (or drops them when the cache budget has no
room) and resuming one copies it back. Grammar-pruned trees, image prompts,
concurrent streams and RAM-backed experts run eagerly. Admission charges one
attention cache, the graphs' recurrent copy, their retained outputs and the
device-plan scratch.
The affine native-MTP graph path remains separate. Cached authority stores one
16-byte-aligned U8 record per expert, including its three packed projections and
four calibration fields. A miss
uploads that record once. Native field views are prepared before the pool's
first borrow and rebuilt transactionally when startup sizes the pool. For this
checkpoint, each record is 1,769,536 bytes, including 40 bytes of initialized
padding; admission charges the padding and host registration geometry.

Loading validates original block-scale bytes and scalar calibration on CPU and
retains the original one-projection CPU byte permutation. GPU loading candidates
did not establish an improvement in the controlled component/startup region;
they are not a production backend or fallback.

The shared NVFP4 estimator owns the Reader's physical host-ring reservation.
The offload plan adds CPU authority and projection workspace without charging
that same ring again. Ring accounting does not change the Reader's span size or
the GPU scratch allowance.

The cache owns the CPU authority and GPU pool. Cached banks retain geometry and
cache identity, with no separate CPU calibration copies. A lease fences native
consumers before reuse or close. Failed allocation or view preparation before
replacement commit preserves the existing pool; interrupted publication aborts
startup and retires owned resources. Failed retirement retains its owners for
explicit cleanup. Calls after a
successful close fail before native execution or output mutation.

Installed source `099eb4d0` passed native component checks and full-model serial,
drafted and seeded token identity on the RTX PRO 2000 Blackwell. The eight-row
BF16 profile reached about 37 tok/s with a 7.29 GiB expert pool. A balanced
54-reply comparison retained identical 512-token outputs and work counts across
the original and prepared vocabulary heads. The conditional paired analysis and
its assumptions, source/image identities, API coverage and limitations are in
the [qualification](qwen36-ct-nvfp4-validation.md). These results establish
same-target execution identity, rather than general answer quality or parity
with another runtime.

Concurrent prompt prefill runs the routed MoE over the aggregate batch with the
same BF16 post-attention boundary as separate prefills. Each stream retains its
own convolution, recurrent, attention and DFlash context. The scheduler bounds
the aggregate prompt rows by the admitted forward limit, including while other
streams decode. Routed batched prefill supports one GPU. Fresh installed checks cover the aggregate row bound, independent
per-stream state, and four concurrent 512-token replies equal to the serial
reference. That separate four-slot/four-row profile completed 2,048 tokens at
57.70 aggregate client tok/s; it is not the single-request profile above.

#### Historical Apple Silicon results

The following table is historical upstream evidence from
[`python-0.6` at ed78d6fc](https://github.com/ashhart/TensorFold/blob/ed78d6fc204d89d90b045bf033d6551e7714f3a1/docs/recipes/qwen3.6-moe.md).
Its MTP row includes upstream policies from that revision.

On an M3 Ultra (60-core GPU, MLX 0.32.3), greedy, median of three after a warm-up. mlx-vlm 0.7.4 serves the same
weights with `mlx-community/Qwen3.6-35B-A3B-MTP-4bit` (two drafts a round). The short prompts are about 85 tokens
with 384 generated; the long one is 28,400 tokens of Python's `typing.py` with 128 generated.

| tok/s | Short prose | Short code | Short, thinking on | 28,400-token prompt | First token at 28,400 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upstream ProviderOne, MTP | 173.4 | 244.7 | 196.4 | 124.0 | 15.9 s |
| ProviderOne, `--no-drafts` | 118.5 | 119.2 | 119.3 | 92.7 | 15.9 s |
| ProviderOne, `--drafter z-lab/Qwen3.6-35B-A3B-DFlash` | 156.1 | 288.2 | 183.1 | 87.5 | 15.7 s |
| mlx-vlm 0.7.4, MTP | 111.9 | 141.8 | 120.7 | 85.6 | 14.8 s |
| mlx-vlm 0.7.4 | 106.4 | 105.7 | 107.5 | 88.0 | 14.7 s |

Upstream reports the same token SHA-256 in all three ProviderOne modes in this trial. MTP rounds verify 4 to 5 rows and keep about
three tokens. DFlash's 16-row blocks keep more on short code, and fall behind plain decoding at the long prompt.

### From `qwen3.8-27b.md`

The CUDA engine reads NVIDIA's ModelOpt export of the model (`nvidia/Qwen3.8-27B-NVFP4`: NVFP4 MLP and head, FP8
attention and DeltaNet projections, bf16 embedding and gates) as it ships. The reader also takes
compressed-tensors NVFP4 and FP8 exports, and ModelOpt mixed exports whose FP8 layers keep a scale per output channel
with dynamic per-token inputs ([AEON's](../recipes/qwen3.8-27b.md#aeon-mixed-nvfp4-export)). The `RishabhSinha/Qwen3.5-9B-NVFP4` packed export
has the bounded public-constructor qualification described in [NVFP4 precision](../recipes/cuda.md#nvfp4-precision); other
export layouts
retain their separate validation scope. Each projection is read by its tensors: NVFP4 codes with their e4m3 block scales and
FP8 bytes go to the device unchanged. Under `--precision full`, the lane matmuls turn them into exact bf16 operands
(an e2m1 code times
its block scale fits bf16), so greedy drafted replies equal `"draft": false` ones and prompts keep their bits in any
chunking. `--parallel` serves concurrent requests as on the MLX checkpoint, each reply equal to the same request
alone. One GPU: `--tp 2` stops at startup (two ranks read the MLX checkpoint), and so does `--vision` until image
input is qualified on this checkpoint. The default `--precision checkpoint` selects the checkpoint activation math
described in [NVFP4 precision](../recipes/cuda.md#nvfp4-precision).

Under `--precision full`, prompts take bf16 rows on a prompt GEMM that reads the stored bytes: each FP8 byte and each NVFP4 code times its
block scale is exact in bf16, summed in fp32 over the inputs, the tensor scale last. `--prefill-fp8` restores the FP8
prompt matmul (FP8 projections as stored, NVFP4 ones staged to e4m3 once a chunk, a step that rounds by 2^-4 at most,
and e4m3 activations). Decode, measured on one DGX Spark (GB10) through `providerone serve` against the MLX 4-bit
checkpoint on the same engine and box, alternating (MLX, NVFP4, NVFP4, MLX), 64 tokens, five seeds, medians:

The tokenizer results come from CPU comparisons of the two files. In the historical coupled-sampler qualification on one DGX Spark (GB10) with the upstream tokenizer,
the default `--precision checkpoint` and DFlash2, drafted replies equal serial ones token for token (greedy and seeded,
also under `full`), and a reply resumed from a cached prompt equals a cold one. 512-token replies decoded at 76.4
(code), 30.5 (chat), 81.1 (JSON) and 11.1 (Hindi) tok/s greedy on the engine at an 8,192-token context, against
11.2-12.2 serially, and at 31-53 tok/s through `providerone serve` at short and 4,096-token prompts. Prompts ran at
about 1,750 / 2,580 / 2,300 tok/s at 4k / 16k / 32k tokens. The tool, needle and KL gates are pending;
[the validation record](optimization-validation.md#qwen38-27b-aeon-mixed-nvfp4-2026-10-19) has the conditions,
including the GB10's thermal observations at long prompts.

Verify windows use the row-invariant EXL3 linear, so greedy drafted replies equal `"draft": false` ones; prompts use the
EXL3 prompt path (W_q decoded once a chunk, a fixed-tile GEMM), whose bits do not depend on chunking, so the
engine keeps prompt ends as it does for the MLX checkpoint. The drafter reads the target's 6-bit head over its
draft vocabulary by slicing the head's 128-column strips as stored: its logits are the target's, bit for bit.

Checked so far: the frequencies come from the shared policy that is tested against Transformers', the q/k rotation
kernel is tested against a float reference with the amplitude, and a synthetic-model GPU test checks that every forward
path rotates with it. A full-model run at the extended window (long-context retrieval, the quality gates, memory and
speed) is pending.

<a id="a-64-gb-m5-pro-on-0351"></a>

#### Historical Apple Silicon results

A contributor measured these on a 64 GB M5 Pro with ProviderOne 0.3.5.1 for issue #70.
The issue's first comment has the archived logs, request bodies and fixture builder.

| | |
| --- | --- |
| Machine | MacBook Pro Mac17,9, Apple M5 Pro, 20-core GPU, 64 GB, macOS 26.5.2 (25F84), on AC power |
| Budget | 44.8 GiB: 70% of 64 GB, under the 55 GiB Metal working set (`iogpu.wired_limit_mb=56320`) |
| Runtime | ProviderOne 0.3.5.1 (`beddbb7`, from the tag), Python 3.12.13, mlx and mlx-metal 0.31.2, mlx-lm 0.31.3 |
| Checkpoints | `TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac`, `z-lab/Qwen3.8-27B-DFlash2@50307d4c`, `TensorFold/Qwen3.8-27B-oQ2@8cf0a7da` |
| Launch | `providerone serve <model> --name bench`, plus `--drafter none` or `--no-drafts` where named |
| Peak memory | `ri_lifetime_max_phys_footprint` from `proc_pid_rusage` |

| Configuration | Fitted context | Peak footprint | Workload that set the peak |
| --- | ---: | ---: | --- |
| Qwen3.8-27B + DFlash2 | 140,288 | 43.69 GiB | prompts up to 139,922 tokens, cold and resumed |
| Qwen3.8-27B, `--drafter none` | 152,576 | 39.87 GiB | a 152,210-token prompt, cold and resumed |
| Qwen3.8-27B-oQ2 + DFlash2 | 172,032 | 43.81 GiB | a 171,667-token prompt, cold and resumed |

Long prompts used the source of `ggml-org/llama.cpp@90c26fcd` (`src/*.cpp`, then `ggml/src/*.c*`, sorted),
tokenized by the served model and cut to N tokens behind a nonce line. Replies were 64 tokens, greedy, with
`ignore_eos` and thinking off; the resumed request adds one assistant and one user turn.

| Rendered prompt | Cold TTFT | Prefill | Decode at depth | Resumed: cached, TTFT |
| ---: | ---: | ---: | ---: | --- |
| 8,224 | 19.5 s | 423 tok/s | 25.5 tok/s | 8,192, 0.25 s |
| 16,417 | 41.0 s | 401 tok/s | 29.8 tok/s | 16,384, 0.31 s |
| 32,800 | 90.5 s | 363 tok/s | 24.4 tok/s | 32,768, 0.37 s |
| 65,569 | 221.6 s | 296 tok/s | 20.5 tok/s | 65,536, 0.61 s |
| 98,337 | 395.1 s | 249 tok/s | 15.8 tok/s | 98,304, 0.69 s |
| 131,106 | 578.4 s | 227 tok/s | 15.7 tok/s | 0, 574 s (#71) |
| 139,922 | 640.5 s | 219 tok/s | 16.3 tok/s | 0, 644 s (#71) |

Decode medians from the [public benchmark command](../recipes/README.md#measurements), in tok/s for code sampled, chat
sampled, code greedy and chat greedy: 62.8, 45.9, 61.2 and 56.2 with DFlash2; 16.6, 16.1, 16.2 and 16.3 with
`--no-drafts`; 16.2, 16.2, 16.6 and 16.4 with `--drafter none`; 41.8, 37.2, 92.1 and 47.9 for oQ2 with DFlash2.
`tools/bench_concurrent.py --alone --serial` at 1, 2, 4 and 8 streams found all 180 concurrent replies equal to
their solo runs and every solo run equal to `"draft": false` (60 of 60 for oQ2 at 1 and 4). Code greedy served
78.9, 117.7, 158.2 and 201.4 tok/s in aggregate at 1, 2, 4 and 8 streams. The release checks (drafted against
serial, resumed against fresh, by `token_sha`) matched on 8 of 8 short-prompt cells and 4 of 4 cells at 8,192
tokens with a real resume, and replays after a restart matched too. A conversation grown by 6,144 tokens a turn
to the 140,288 window kept swap at 653 to 656 MB, with a 43.57 GiB peak footprint.

The [former calibration procedure](https://github.com/kklouzal/ProviderOne/blob/ffc4fa7f6c3def9d8e046078994a702a37f8a5bd/docs/recipes/qwen3.8-27b.md#calibration-and-checks)
is part of the historical MLX results.

### From `cuda-indexed-header-startup.md`

On the RTX PRO 2000 Blackwell host with 64 GB system RAM, the actual
Qwen3.8-Flash-Next EXL3 index contained 304,105 entries. Eight alternating paired
header calls consumed identical complete dictionaries. Mean relative latency
decreased 84.81%; the conditional paired 95% interval was 83.61–86.01% faster.

Four fresh unprofiled public constructors ran in baseline/candidate/candidate/
baseline order with four slots, context 2,048, YaRN factor 2, int8 K/V, automatic
expert caching, eager execution, and prefetch disabled. Initial private compiler
caches were empty. Constructor times were 277.232/231.081/230.387/279.883 seconds.
The candidate/baseline geometric latency ratio was 0.8283; its conditional
paired 95% interval was 0.7650–0.8969. This is two starts per arm and two paired
log ratios, with an independence/normality assumption; it supplies no population
tail guarantee.

All four runs had identical capacity plans and 1,767 initialized weight records
covering 36,063,143,264 observed tensor bytes. Both serial and MTP 64-token
teacher outputs matched in each run. The byte scope excludes mapped PLE payload,
mutable scratch, dynamic pointers and cache storage; tensor aliases can be
counted twice. Resource budgets, no-swap/OOM checks and clean retirement passed.
This qualifies indexed-header startup in that configuration, without a
generation-throughput or unrelated loader-lifecycle claim.
