# Gemma 4 on a GB10: tests and trials since October 2026

Kernels, drafting, chat templates and deployments of Gemma 4 26B-A4B NVFP4 on one GB10, one section for each step, not in order of
date. Adopted: Delta4 head, W4A16 DFlash head, clipping of sampled verification, shared scratch for global prompts, and the
template of 2026-12-18. Not selected: eight-warp and NT2 expert kernels, ordered combine, raw-global warps, query width 8. Text
from the old recipes is at the end. Guide: [Gemma 4 recipe](../recipes/gemma-4.md).

## Private W4A16 head D4 screen

The default-off internal `dflash_head_w4a16` prototype passed source and
installed-wheel430 CPU checks (17 explicit CUDA-only skips in each suite),
all 5 native cases, and the actual paired OFF/ON model-law qualification.
The head uses original BF16 checkpoint bytes, existing whole-tensor NVFP4
quantization and `Fp4Linear(act=None)` with FP32 logits/single softcap;
OFF retains the selected private FP8 head. No public CLI or default changes.

The exploratory OFF–ON | ON–OFF screen used NVIDIA GB10 (SM121), source UID
`5d2c930b5e483c93d92f2d30d2dcd53e808b2a1357a1dc339228d5642dfaa485`,
runtime image
`sha256:8e4757e14a4a7c31775e74275f4765767533029136432749a87c0b454b93b0b2`
and verification image
`sha256:e983dda7c32ec10a2101240a960225fa9380cafa79e36ceb96ecc47a70c4a12f`.
Target `AEON-7/Gemma-4-26B-A4B-it-Uncensored-NVFP4` revision
`90c8601b1a439497bc15d8fba9e52990b45ea0cb` and drafter
`z-lab/gemma-4-26B-A4B-it-DFlash` revision
`77d4202772dfe50b2396ec7bac9cfffc7b9e7057` were fixed.
Both arms used Shared512 MiB prompt scratch, Delta4/R16, N64, private FP8
transformer, DFlash8/depth4, target graphs, BF16 KV, context 131072, vision,
thinking and the owned Google template. Draft graphs, clipping, persistent
cache, trig and native-A8 were off. Each fresh process had its own compatible
compiler-cache copy, six 32-token compiler warmups and 42 full 256-token untimed
warm requests before 42 measured requests. The six regions were T0 and T1
(temperature 1/top-k64/top-p0.95), each on short-native/code64k/prose64k;
one logical-cold prefix plus six seeded cache hits per region consumed all 256
outputs with EOS ignored. Logical cold prefix does not mean cold compiler
cache. Production was stopped, both speech services remained resident, and
all workers used CPU quota 0/cpuset10,20 GiB CPU memory, 40 GiB CUDA cap and
16 GiB resource floor. All four processes retired safely with valid stopped
receipts; two same-policy and four cross-policy T0-ID checks passed.

Primary throughput is 255 post-first outputs divided by the drained interval
from first callback, not an Engine rounded decode timer. The following are
descriptive geometric means of the two paired-half ON/OFF ratios for six-hit
median throughput; the two processes per policy are the replication units,
with requests/seeds correlated (T0 seeds repeat deterministic work).

| Region | Cached primary throughput change |
| --- | ---: |
| T0 code64k | +6.915% |
| T0 prose64k | +2.475% |
| T0 short-native | +2.514% |
| T1 code64k | −2.146% |
| T1 prose64k | +2.780% |
| T1 short-native | +9.182% |

Cold T1 short primary throughput also regressed 1.570%, repeated in both
halves, as did the cached T1 code regression. Gains in other regions do not
offset these losses under the initial constrained objective: broad all-request
D4 ON was initially **not selected**. The user subsequently accepted this
specific disclosed trade and directed promotion; see the [current CLI policy](#w4a16-private-head-cli).
This does not establish all-region superiority or erase the losses. Observed
Torch allocated/peak allocated fell 309 MiB and reserved/peak reserved 636 MiB;
these are allocator observations, not total physical memory savings. The two
ON constructor-and-drain intervals increased 3.671s and 4.375s against their
paired OFF processes, and CPU memory was higher. Cold TTFT was mixed. The
report retains all cold/hit, work, startup, memory, callback-batch tails and
endpoint drift evidence without correction or pooled regional offsets.
No CI, equivalence, noise dismissal, winner or global-inferiority claim is
made. Narrower request policies and other depths remain credible; prototype,
oracles and all failures are preserved rather than treating this screen as
exhaustive selection.

Private audit evidence under
`/home/USER/audit-artifacts/gemma-aeon26b-optimization-20261102`:
`df-w4a16-report-v1/summary.json` SHA256
`38f2bb292e054164ae92682c20b75ca52028cee572da0c95825283e4af2b1c31`;
`df-w4a16-pilot-final-packet-v1.json` SHA256
`5235ebe506dafbdb1df3d3323a471bdde86f83c71d5aff573721061febf6db50`;
`df-w4a16-actual-report-d13-review-v1.json` SHA256
`77bb26dcfa2296ed6f168e4356f7f6e3ed5335f03f168c3dbeaae548ddd1c248`.
These are local retained receipts, not public benchmark downloads. The accepted
production remains FFD9/58a/7ac/config928d, restored healthy at
2026-11-05T00:21:58.133243316Z; the candidate was not deployed.

## Experimental Delta4 tied-table integration

The CT-only path is default-off (`delta4_head=False`), with bounded internal
`delta4_reuse` choice 1/2/4/8/16. Public `--delta4-head` activates the existing path
at fixed reuse16 on Gemma CT NVFP4 MoE CUDA; it does not select an alternative
activation precision. The owner accepted the observed decode/CPU-startup tradeoff
and authorized deployment without making independent confirmation a prerequisite.
CLI wiring leaves backend math unchanged. The 2026-11-03 native CLI cutover is
complete and healthy on port 8888: container
`d1436c99ede93c41cd3b403895c6957b73be7c4717c1427daa781604e6bb8714`,
image `sha256:98f6b664df48775bd92df3e615387904538f4ee8efa7daa1933202d369e6f807`,
source UID `eecb4bbf61d1a8ba9b0d648eb7776a20f844309574ed88b33f4bcd92b992d0de`,
source commit `93ab8ba241da2ce195626332832d135b1552cf46`.
These deployed build identities precede this documentation-only update;
runtime/test bytes remain unchanged. The existing raw R16 CT path and ModelOpt/Sym8 investigation remain
separate and unchanged by default.

The ordinary native command explicitly adds only `--delta4-head`/reuse16,
preserving DFlash8/depth4, context 131072, BF16 KV, vision, thinking/aliases and
the owned Google template. DFlash graphs, clipping, shared/persistent caches and
trig remain off. `production-current` selects `deploy-delta4-cli-20261103-v1`;
old container `099563af`/image `8da9dff3` and its volumes remain stopped for rollback.
Both speech services retained their original running instances.

The new source passed 408 CPU checks and 214 installed checks, plus 14 probe CPU
controls and actual native typed Delta4/R16/no-raw-facade/loader-retirement,
capacity and generation/drain checks. Ordinary native CLI shadow testing passed
16 individual API/media actions, 14 directed regressions and independent
observed-active decode/prefill cancellation and recovery. The original weak
short-SSE cancellation-counter assertion remains failed/incomplete; the API
packet's overall flag remains false. After cutover, 14 directed production
tools/bias/reasoning checks and exact plain/SSE math output passed.

The final receipt `delta4-cli-cutover-v1/deployment-final.json` has SHA256
`97f6f6c09ba759d1d1d5cd854b1cbb86f37794f5bea278776b3fef82c38167be`.
The user accepted CPU peak/startup costs and explicitly authorized deployment
before independent confirmation. Performance evidence remains the stopped 07d/f9
exploratory screen; no confirmed shipping-image gain, global fastest result or
exhaustion follows. Earlier source/image results below retain their own scope.

One owned `providerone.bf16.delta4.v1` descriptor stores 64-word groups in 100 base
bytes plus 128 raw bytes when the exponent span exceeds 15. Encoding preserves
every BF16 bit, including signed zeros and exceptional payloads. The maintained
path imports no protected untracked prototype module. Those original files
remain an independent historical oracle, not a release dependency.

CT loading reads the original tied table on CPU, packs it in bounded 512-row
chunks, and uploads only the encoded fields. The caller-owned transfer status
retains every source/destination and original failure until successful retirement
or terminal process teardown. A failed copy/fence forbids any outer CUDA fence,
reader-close or alias-release retry. The successful model owns one packed GPU
table for both lookup and projection, without a `.weight` facade or incumbent
raw allocation. Native lookup returns unscaled BF16 rows; existing target
sqrt(hidden) scaling, ordered FP32 FMA/XOR/final-BF16 projection and single
softcap stay at their original boundaries. Private FP8 DFlash construction uses
the same row quantizer on bounded original-word lookup chunks.

Ordinary engine prefill uses `output_logits=False` and projects only the final
hidden row. Its 1024-row chunks still need large embedding lookup. The direct
head's17+ row contract uses bounded native ordered tiles, without a new prompt
TensorCore arithmetic. Packed addresses remain fixed throughout graph lifetime;
State/KV/prefix snapshot formats and cache identity are unchanged.

Admission reserves worst-case valid escapes and the complete CPU encoding/
reader/upload overlap, including UMA accounting. It never assumes the favorable
AEON census from headers. For the pinned90c8601b original tied table, the earlier
standalone census found 1,476,395,008 raw bytes and 1,158,125,312 packed bytes, a
potential318,269,696-byte payload reduction. That is not a measured integrated
VRAM saving: allocator granularity, graph pools, private FP8 copies, constructor
transients and steady/peak retained memory require actual measurement.

### Qualification checkpoint, 2026-11-03 UTC

These results belong to an immutable dirty application capture, not to a later
documentation-only tree or an unbuilt image:

| Identity | Value |
| --- | --- |
| Application source UID | `f913d5f0974bc5701492361d7e4962d2c84ee3e69cafc049c28f82a978234c71` |
| Runtime image | `43bc1cc12cbf2ed83efe9d0f09563b211013858ba88c49437e7642202d565872` |
| Verification image | `73d349f84f7be5d1dbbd19957a94b41498586d5d3d44b797fafae1321faf8b8e` |
| Hardware/runtime | GB10 SM12.1, CUDA 13.4.3 / nvcc 13.4.92, PyTorch 2.16.0.dev20261014+cu134 |
| Main/draft revisions | AEON `90c8601b1a439497bc15d8fba9e52990b45ea0cb` / DFlash `77d4202772dfe50b2396ec7bac9cfffc7b9e7057` |

The final source checks passed 508 CPU tests with 15 existing CUDA-only skips;
the final test-only alias-release correction passed 45 affected tests. The
installed wheel passed 102 CPU tests with immutable test-support provenance.
All 16 actual GPU positives passed without skips: literal BF16 words, lookup,
projection reuse and long-row tiles, alignment/refusals, full pinned head,
FP8-copy and graph replay. Eight fresh poisoned contexts independently proved
the native malformed-metadata and lower/upper-ID assertions, retaining actual
owners until exact-container SIGKILL; no CUDA recovery was attempted.

Fresh RAW and explicit Delta4R16 processes then passed full-model equivalence
with raw attention, BF16 target/KV, FP8 DFlash depth4, vision enabled and the
same Google template. Context was configured at 131072; the exercised long
prefixes contained 65536 tokens, with fixed 256-output ignore-EOS generation and
a native short case. Every original unscaled vocabulary word, full private FP8
code and scale fields, teacher hidden/logit/tap/effective-probability manifests,
actual proposal distributions, complete output IDs, counters and cache fields
matched. The candidate had one typed packed authority, no raw-weight facade,
and retired loader owners.

At each recorded stage, process Torch allocated and peak-allocated counters
were 319,526,912 bytes (304.724609MiB) lower than RAW; reserved and peak-reserved
counters were 314,572,800 bytes (300MiB) lower. The logical table difference was
318,269,696 bytes (303.525635MiB). CPU resident high-water usage increased, while
current RSS varied by stage. These are separate observations, not a net
physical GPU/RAM saving claim. RAW included cold native compilation; the
candidate used a verified private copy of its completed compatible cache.
Concurrent client traffic and a production restart of unknown cause also
confound host-memory and startup/timing comparisons. No speed conclusion is
drawn from these correctness runs.

Those original f913 numerical/resource runs did not establish API/media or shipping
performance. The later eecb/98f6 native CLI/API qualification and user-authorized
cutover are recorded above; earlier counts and image identities are not relabeled.
The parser remains default off, with production explicitly selecting Delta4R16.
Independent shipping-image performance confirmation and further optimization
remain open; no numeric prefill tolerance or decode-regression margin is invented.

## Sampled proposal CPU repair, 2026-10-21

The original installed image `5be0e0fa` spent substantial sampled decoding time repairing tied BF16 draft
scores on the CPU. A profile of that immutable image observed 591 full-vocabulary proposal repairs out of
644 possible rows; canonical candidate ordering consumed 6.75 seconds of CPU self time across warmup and
the profiled request. Profiler timings diagnose execution and do not establish throughput.

Candidate source `cda5d48e`, verification image `sha256:16bf28a03ea568c63334b551696a9d4707a1727a6d17e58a5b7b48e74bf44599`,
passed 495 installed ARM64/CUDA tests without skips. Qualification tool source `e2abb4eb` then compared twelve
combinations of canonical proposal support (256 or request top-k64), extra candidate guard (1/8/32), and
complete-row repair (full lexsort or exact partial selection). The selected source policy uses bounded
support, 32 extra scores, and partial repair. Every combination retained the same normalized q bytes,
complete generated sequences, and round/acceptance counts. A plateau wider than the guard still repairs
from the complete immutable row; validation and probability normalization remain intact.

The screen used the original AEON NVFP4 and BF16 DFlash revisions recorded below, CUDA 13.4.3/Torch nightly cu134,
ten fast GB10 CPU cores, VBoost0, context 262144, BF16 target head/KV, vision loaded, five verification rows,
one lane, and the pinned Google template. Global thinking stayed enabled; these requests explicitly disabled
thinking and used T1/top-k64/top-p0.95/seed7, 64 output tokens, and ignored EOS. Prompt lengths were 48 and 8451.
Both voice containers remained resident. All 146 cold/proof/warm/timed requests passed. Each of two mirrored
timing positions per policy followed a full warm request; proof observers were removed during timing.

| Workload | Original q256/G1/full-sort decode tok/s | q64/G32/partial decode tok/s |
| --- | --- | --- |
| Code, 48-token prompt | 34.84 | 70.23 |
| Chat history, 8,451-token prompt | 20.42 | 44.85 |

These are arithmetic means of two observations in a finite screen, not confidence bounds or a universal
hardware rate. The selected arm required no draft full-row repairs across 248 proposal rows, versus 217
repairs with the incumbent; two
target repairs remained in the history request. Partial selection's synthetic all-tied contiguous-ID rows
can cost more than lexsort; this screen qualifies the stated model/workloads and makes no universal repair
speed claim.

The selected source `259b4238` and verification image
`sha256:97d6defcbdd69f3e38a9a142d9514c23f6cf46d7176ee56d35f8d2785578a0f7`
passed the subsequent 256-token holdout: two cold, eight proof, two warm and 48 timed requests, with no failures.
Each workload used six seeds (13/31/47/83/101/127), two observations per policy per seed, and alternating
ABBA/BAAB orders. Prompt prefixes and compiled kernels were warm; identical completions were not prewarmed
between timed positions. Both policies retained the same full output IDs and acceptance counts in each
block. Probability-byte proof remained the separate seed 7 check. The original container was restored and
the owned test container retired; both voice containers were preserved.

| Workload | Original mean complete wall, seconds | Selected mean complete wall, seconds | Pooled decode tok/s, original → selected |
| --- | --- | --- | --- |
| Code, 48-token prompt | 6.622005 | 2.912488 | 38.515 → 87.596 |
| Chat history, 8,451-token prompt | 10.939156 | 4.743466 | 23.325 → 53.833 |

All six paired-block mean latencies improved in each region. The predeclared sign gate's familywise bound
is 2/64, conditional on each regional null assigning at most one-half win probability given prior blocks;
sequential measurements do not establish that assumption, and correlated drift can invalidate the bound.
Diagnostic geometric selected/original wall ratios were 0.439975 and 0.433653. Unadjusted 95% paired-log
t intervals were [0.430454, 0.449707] and [0.431091, 0.436231], assuming independent identically normal block
log effects. This reporting method was specified after collection but before the analyzer owner accessed
the results; it did not alter the predeclared selection gate. Rates use 255 decode steps per request;
the objective uses all 256 tokens and settled complete-request wall time. No universal rate or 200 tok/s
claim follows. Runtime image
`sha256:244312373625cacc8bd82af1372b058eec8af5d19ee217a6bc628b62b027896d`
is deployed and passed all 12 live checks: nine complete 256-token cold/warm SSE requests with native-reference
IDs, counting/template/context parity, default reasoning and answer separation, and a named tool call with
synthetic-result continuation. Prefill progress is validated when emitted; a fully cached prompt needs no
prefill pass or progress frame. Global thinking remains enabled with unlimited server thinking budget,
both speech containers are unchanged, and old model containers were retired. Two earlier rollout attempts
were restored after defective deployment-check assumptions; their failures and the independently justified
metadata/full-cache corrections remain preserved in the
[deployment receipt](../../deploy/gb10/history/receipts/deployment-gemma4-throughput-20261021.json).
The user canceled further launch tuning;
the existing five-row, BF16 drafter and R16 head launch remains selected. Prepared launch-comparison
packets were not executed and establish no additional performance or correctness result.

Raw traces, complete reports, source freezes and failures remain in the task evidence ledger.

## Original deployment, 2026-10-18

The installed ProviderOne runtime serves the original `AEON-7/Gemma-4-26B-A4B-it-Uncensored-NVFP4` revision `90c8601b1a439497bc15d8fba9e52990b45ea0cb`, with BF16 `z-lab/gemma-4-26B-A4B-it-DFlash` revision `77d4202772dfe50b2396ec7bac9cfffc7b9e7057`. All fourteen target files passed their publisher hash checks. Checkpoint Python was not executed. Original FP4 codes, block scales and global calibrations remain authoritative; BF16 embedding/head, router and vision weights are retained. CUDA loading packs projections on the GPU.

Runtime image `sha256:2b6a6d7cc496d518553d824eec7fb5cd955e20f8b87a8f2861952de79dc072b6` and verification image `sha256:ff43aee142f4d885395a69f4213ffa0945c2fddea61ef83ee5ea6abfe3069e6b` share application source capture `0752d5a6+aeon.22d1450991182980` and wheel SHA256 `863d7a5e48e7e91d31566012c377f72a3ff7246f5f5de5acaf4867dd28372f28`. All 27 affected installed package files matched that capture. Later README/recipe and receipt publication updates leave execution unchanged. An excess EOF blank line in Gemma value parsing was also removed; module bytecode matched the image capture at all three Python optimization levels. The [machine-readable receipt](../../deploy/gb10/history/receipts/deployment-gemma4-nvfp4-20261018.json) retains the source hashes, pinned foundation, raw evidence identities and limitations.

The protected ARM64 foundation uses NVIDIA CUDA 13.4.3, official Torch `2.16.0.dev20261014+cu134` and Triton 3.9.0. Foundation audits and dependency checks passed; no Torch build or vendor patch was used. The profile serves one request lane, native context 262,144, BF16 KV, vision, five verification rows and four proposals. Thinking is explicitly off by default and remains request-selectable. The Harness compatibility entrypoint and model ID `gemma4-26b` remain on `http://GB10_HOST:8888/v1`. Docker RAM/CPU quotas are absent, all 20 CPUs were granted before Torch initialized, the host reserve is 8 GiB, and the optional VRAM reserve is zero. The cached-extension start reported a 19.1-second model load.

Installed-package checks passed 461 CPU cases and all 50 CUDA cases. Two Apple-only thinking-note tests were skipped on this host. Full-model checks passed greedy 512-token and sampled 64-token serial/DFlash identity, exact SSE greeting/usage/DONE, generation-free Harness/native count parity, image/video color fixtures and a schema-enforced function call preserving boolean/null types. The short greeting counts 19 tokens; a 6,013-token history is retained without the checkpoint's saved 4,096-token truncation. Counting and generation use an unpadded, untruncated tokenizer and the server retains context admission.

The installed HTTP workload was the report's LRU-cache coding prompt, maximum 512 output tokens, temperature 0, seed 7, thinking off, sequential serial/DFlash/DFlash/serial. All four replies contained the same 512 token IDs. The first prompt was uncached; later requests reused 48/48 prompt tokens. Engine decode rates exclude the initial token:

| Mode | Decode tok/s, observed runs |
| --- | --- |
| Serial | 41.16, 41.37 |
| DFlash, five verification rows | 64.49, 74.41 |

Both drafted observations are retained. This four-request check is not a confidence bound or a general throughput guarantee.

A separate source campaign at context 4,096 compared original and exact R2/4/8/16 BF16 head weight reuse. It used 128-token interval-merging code and 32-token sky-explanation replies, greedy/thinking-off, complete warmed prefixes, ten balanced forward/reverse blocks per workload and 200 complete matching outputs. R16 observed median full-engine request rates 75.64 code and 54.63 chat tok/s, versus 39.78 and 30.02 with the original head. Its block-paired latency improved in all ten blocks of each workload; the predeclared conditional sign analysis has familywise p upper 0.0390625 across 20 comparisons. No other GPU workload or build ran concurrently; 330 memory samples retained at least 100.27 GiB MemAvailable. These source observations differ from the installed HTTP workload above.

R8 versus R16 remains **ranking verification-blocked**, rather than equivalent or inferior: median paired R8/R16 latency ratios were 1.00134 code and 1.00922 chat, with R16 faster in 6/10 and 7/10 blocks. R16 is selected as a verified improvement over the original head, without a unique-optimum claim. The exploratory 3/5/11/16-row comparison favored five on both tested workloads; it is not independent proof of universal depth superiority. Different GPUs, concurrent lanes, larger/longer prompts, other models and cross-engine numerical identity require separate qualification. Native CT arithmetic and retained MLX arithmetic remain separate contracts.

## Chat template: Google's current template

The GB10 profile now renders prompts with Google's current Gemma 4 template rather than the checkpoint's own copy. AEON's `chat_template.jinja` (SHA256 `2dfbfc7d538912f4ea11d29d85b4e25d7bc26386e53f57529f1d707c28b5828c`) is byte-identical to Google's launch template, commit `47b6801b`. It renders an OpenAI `role: "tool"` message as a `<|turn>tool` turn instead of the trained `<|tool_response>response:NAME{…}<tool_response|>` block, and never renders `reasoning`/`reasoning_content`, so a tool-call turn loses its thought. The card requires that thought to be kept.

[`deploy/gb10/gemma4-chat-template-google-4d7ae498.jinja`](../../deploy/gb10/gemma4-chat-template-google-4d7ae498.jinja) holds the unmodified `chat_template.jinja` of `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` (Apache-2.0). Its git blob is `4741bf6e4132ba23a5537f9d6e74e9a6d613d7cd` and its size 18,683 bytes. It was last changed by commit `35b4173cf6211bf5ee1f4c3c8d97cf2a0d89c122` on 2026-07-15 ("null handling, reasoning preservation, turn-tag balance, input validation"). The shipped bytes, SHA256 `ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4`, were fetched from that pinned revision on 2026-10-18 and matched both its `main` revision and Hugging Face's recorded blob ID. [`compose.gemma4.yaml`](../../deploy/gb10/compose.gemma4.yaml) mounts the file read-only and passes it with `--chat-template`. That flag replaces checkpoint templates for rendering, strict-call discovery and Harness counting together; there is no fallback to the checkpoint template. Copy the template beside the compose file when deploying from another directory, because Compose resolves the relative mount from the compose file's directory. Startup prints the selected template's source and SHA256, and the Harness bridge reports the same fingerprint.

[`deploy/gb10/gemma4-chat-template-harness-20261119.jinja`](../../deploy/gb10/gemma4-chat-template-harness-20261119.jinja) (SHA256 `c59098e2887e6739a3a64aa74fd2dd5e2e98ab3fbf27937a34e0421f2f4fed33`) is the GB10 production template since 2026-11-19, derived from the Google template above. With thinking off, Google's template prompts the empty thought channel (`<|channel>thought\n<channel|>`) only after a user turn; after a tool result gemma then opened a thought channel itself and filled it with stray text, which ProviderOne correctly returned as `reasoning_content` (Harness production: 2 of 28 tool continuations in 10 days, and literal empty channels in replies before reasoning was split). The derived template (T1) prompts the same empty channel after a tool result, (T2) re-renders it in current-turn model messages so each tool step's prompt extends the previous prompt plus the model's output, and (T3) renders an OpenAI-form message's text before its tool calls and keeps a turn ending in tool results open (Google's rendered that text after the results and closed the turn, so the next generation started outside a turn). Thinking-on renders and earlier turns are Google's except T3; [the tests](../../tests/test_gemma4_chat_template_harness.py) check this against Hugging Face's renderer. Harness pins this fingerprint with the same thinking contract as Google's.

[`-20261208.jinja`](../../deploy/gb10/gemma4-chat-template-harness-20261208.jinja) (SHA256 `1529267f…`; until 2026-12-31 `4577701d…`) and
[`-20261208-t4.jinja`](../../deploy/gb10/gemma4-chat-template-harness-20261208-t4.jinja) (SHA256 `f3749721…`; until 2026-12-31 `6e40d062…`) add T5 to
the two files below and above (2026-12-08, not deployed yet): returned reasoning (a current-turn model message's
`reasoning_content`, where the thought gate renders it) is rendered as the model generated it,
`<|channel>thought\n` + reasoning + `<channel|>`. Google's template and the -20261119 files add a newline before the
close; ProviderOne returns the text between the channel's opener and its close verbatim, and the model ended every
closed thought of the 2026-12-08 V100 smoke (AEON 26B-A4B, greedy, 4 of 4, two of them tool steps) without one, so a
tool step returned with its
reasoning never re-rendered as generated and the next step could not resume past it. Renders without returned
reasoning are byte-identical ([the tests](../../tests/test_gemma4_chat_template_harness_t5.py): a generated corpus
against the source file with the reasoning marked, and Hugging Face's renderer). A client that returns reasoning
stripped of a newline the model wrote now sees it without that newline. Harness pins template fingerprints: deploying
these files needs its pins updated.

[`-20261119-t4.jinja`](../../deploy/gb10/gemma4-chat-template-harness-20261119-t4.jinja) (SHA256 `c9bfe97c…`) adds T4: with thinking on, the generation prompt after a user turn opens the thought channel, as the template already does after a tool result. In a long multi-turn conversation (earlier model turns render without thoughts) this checkpoint opened a channel without the `thought` name, wrote its reply inside and never closed it: an empty answer, or an unbounded channel that degenerated into repetition. GB10, 8 prompt seeds each, raw token ids: that conversation 0/8 well-formed before, 8/8 closed thinking and the correct tool call with T4; a short conversation 8/8 either way (its own first tokens are `<|channel>thought\n`). Thinking-off renders are unchanged.

Serving differences that change prompts, and therefore outputs:

- A tool result continues the model turn as `<|tool_response>response:NAME{value:<|"|>…<|"|>}<tool_response|>`. `tool_call_id` names it from the matching call, falling back to the message `name`. String results are rendered as `value` strings exactly as Hugging Face renders them; JSON text is not reparsed. After tool results, the generation prompt opens no new turn. With thinking on, it ends with `<|channel>thought\n`, so the reply begins inside the thought channel. With thinking off, it appends nothing.
- `reasoning` or `reasoning_content` of assistant messages after the last user message renders as `<|channel>thought\n…\n<channel|>`. Earlier thoughts are dropped, unless `chat_template_kwargs.preserve_thinking` keeps those of tool-call turns.
- Thinking on renders `<|think|>\n` at the start of the system turn. Thinking off after a user message still ends with the empty `<|channel>thought\n<channel|>` channel.
- Call arguments render JSON `null` instead of Python `None`. String arguments are refused by the template; the server already decodes OpenAI's JSON-string arguments to objects.

Two server changes keep replies correct with this template. When the rendered prompt ends inside an open thought channel, the CUDA server reads the reply from inside that channel: reasoning ends at the first `<channel|>`, and calls after it are parsed. Strict Gemma tools discover the template's null word, `None` or `null`, and constrain and read only that spelling. Checkpoints served with the launch template keep `None`.

Verification status: `tests/test_gemma4_chat_template.py` pins the shipped bytes and the profile's selection. It compares the server's renders with Hugging Face's `render_jinja_template` for ten conversation/thinking cases, asserts the trained tool formats, and checks the CUDA server's parsing of prompt-opened channels and strict `null` calls with a scripted engine. Live GB10 HTTP check (2026-10-18, production flags plus `--chat-template`, source 63415861 lineage, greedy): a thinking-off tool call returned `get_weather{city: Paris, unit: celsius}` and, after the `role: "tool"` result, the answer from it; with thinking on the call carried 83 reasoning tokens, the follow-up rendered the preserved thought before the call and a `<|tool_response>` block (no `<|turn>tool`), reused the 92-token prompt prefix and answered with separated reasoning; a strict call rendered `unit: null`; a plain thinking-on reply kept reasoning and content apart. This is a functional check, not a quality benchmark.

## Chat template: providerone-20261218

[`deploy/gb10/gemma4-chat-template-providerone-20261218.jinja`](../../deploy/gb10/gemma4-chat-template-providerone-20261218.jinja)
(SHA256 `d0be0d74235ca0f6d79ca24c2ae9319ee354589b7bb6782d28c763b304985d11`; until 2026-12-31, when a comment in it named TensorFold, `53d20f4dc498f213651adef960c881291bb3627240dbc4310b108ee261f691fa`) is the -20261208-t4 file (T1-T5) with four more changes (its header lists them):

- T6, tool declarations: one recursive JSON Schema renderer. Google's renderer wrote `type:""` for `$ref`, `allOf`,
  `anyOf`/`oneOf` and `const`, Python list text for JSON type lists, dropped enums of non-string types, `default`,
  `format`, `pattern` and bounds, rendered a free-form object's `additionalProperties` as a property of that name, and
  left braces unbalanced (and a trailing comma) for parameters without a root `type`. The new renderer resolves
  `#/$defs/NAME` and `#/definitions/NAME` of the declaration's root (a reference to a reference too; a recursive one is
  cut at its repeat, any other pointer renders its kind). A definition expands at each use, so a few hundred bytes of
  chained definitions could expand exponentially (a 2 KB payload rendered 4.4 M characters in 14-20 s, on the HTTP
  thread): expansions share a budget of 131,072 characters per render (each costs its length + 256, nested ones
  once), past which a reference renders its kind; the worst adverse case measured renders in 0.33 s. `allOf` parts
  merge (the schema's own keys win, then earlier parts; `properties` and `required` unite), turns a null member
  of `anyOf`/`oneOf` or of a type list into `nullable:true` (one remaining member is the schema itself, several are
  `anyOf:[...]`), writes `const` as a one-value enum, infers a missing type from `properties`, `items` or a string
  enum, writes every key of Gemini's schema subset in alphabetical order (as Google's does), and omits an absent tool
  description. Over 500 generated schemas inside the subset Google's renderer wrote correctly (types, descriptions,
  string enums, `nullable`, `items`, nested objects, `required`) the declarations are byte-identical
  (`tests/test_gemma4_chat_template_providerone.py`); empty descriptions (Google's wrote `description:""` for a tool
  and inside `items`) and keys outside Gemini's subset (Google's wrote any key inside `items`, such as `title`) are
  omitted.
- T7, model text verbatim: Google's template trims a model message's text, so a reply that wrote `text\n` before its
  `<|tool_call>` re-rendered without the newline and the next agent step's prompt left the reply there. The CUDA server
  also returns a non-streamed Gemma reply's text before its calls verbatim now (`verbatim_prose`; streaming already
  did); text after calls still joins the text before them, stripped, as before.
- T8, thinking off: the empty thought channel that T2 renders in the current turn is rendered in every turn, as the
  model generated each reply after it. A new user message now extends the previous prompt instead of re-rendering the
  previous turn from its first model message (thinking on is unchanged: earlier turns' thoughts drop, as Google's
  template contract has it, so a new user turn re-renders the previous turn).
- T9: the two forward scans stop at their first match in the file itself (`{% break %}`), so rendering is linear without
  the server's SHA-keyed rewrite.

Render time (CPU, production image, mean of 30-40 renders; server with the trusted-literal memo below): 25 flat agent
tools (2-6 string/integer/enum/array arguments) render in 7.8 ms with one message and 15.4 ms in a 62-message tool
session (-20261208-t4: 6.7 and 15.0 ms); 40 tools of 8 nested arguments (anyOf/null, objects, arrays) in 53 ms
(-t4: 41 ms). The extra time reads the keys the old renderer ignored (about 0.5 ms of the flat set). Rendering
evaluates every template literal as a new trusted origin string; `prompt_origin.origin_environment` now builds each
once per environment (the literals of its compiled templates: a bounded key set, immutable values), which takes
-t4 itself from 9.4/20.0 ms to 6.7/15.0 ms on the flat set and this template from 13.9/24.2 to 7.8/15.4 ms. Tried and
not kept: one macro call per schema list instead of per schema (no change), and gating the rarely used keys behind
one membership filter (slower).

Verification status: `tests/test_gemma4_chat_template_providerone.py` (CPU) pins the bytes, compares declarations with
Google's renderer over generated schemas and spells out the cases above, checks the prefix contract over generated
agent sessions (every step's render extends the previous render + the reply as the model wrote it, spelled by the
server's Gemma value writer; with thinking off also across user turns), compares the thinking-off render with the T5
file's once empty channels are removed, the scan stops against the full scans, and the server render against Hugging
Face's `render_jinja_template`. Live check (2026-12-18, 8x V100 production c202173f, greedy through raw
`/v1/completions` with prompts rendered by the server's own renderer; 8 agent scenarios x thinking on/off; for
thinking on, `/v1/completions` withholds the reasoning of a prompt-opened channel, so generations replay without it
and the returned-reasoning path is checked render-only): against -20261208-t4, a `$ref` argument the model sent as a
string is now an object (both modes); prefix breaks within a turn 2 -> 0; thinking-off prefix breaks at new user
messages 4 -> 0; every other task check, a 40-turn chat and a 12-step tool history answered the same (rerun on the
final file: identical checks).

Deployed 2026-12-18 22:09Z on the V100 production server (python-0.6 `aa78474d`, image
`providerone-v100:deepseek-w4-exp-prod-aa78474d`, flags as before apart from `--chat-template`; 56 persisted prefix
entries restored). Served checks through the chat API (greedy), against the previous deployment (`c202173f`, -t4):
`/v1/tokenize` advertises this file's SHA256 and `reasoning_effort_aliases: {}`; a non-streamed reply's text before
its call now equals the streamed text (`...available.\n\n`; before: stripped); an agent step's cached prompt tokens
rose from 104 of 163 to 136 of 164 with thinking off and from 105 of 245 to 219 of 246 with thinking on (the reply is
now reused, not only the previous prompt); with thinking off a new user turn reuses the whole previous prompt (22 of
22; before 18 of 22). Not yet run: the GB10 lane.

Redeployed 2026-12-19 04:42Z on the V100 production server (python-0.6 `af4d1e10`, image
`providerone-v100:deepseek-w4-exp-prod-af4d1e10`, the `aa78474d` flags plus `--thinking-loop-guard`; 32 persisted prefix
entries restored). The deployment smoke test (greedy short/thinking/tool/long-conversation/streamed replies, a seeded
sampled reply, concurrent requests) gave the same replies as on `aa78474d`, apart from the random tool-call ids;
`/stats` gained `thinking_loop_guard` (enabled, no closes). The guard's close has not yet been observed on GPU.

Redeployed 2026-12-19 07:08Z (python-0.6 `fab3d03f`, image `providerone-v100:deepseek-w4-exp-prod-fab3d03f-vision`:
the application wheel on `providerone-v100:deepseek-w4-b6c3cbac-media`; the `af4d1e10` flags plus `--vision`; 32
persisted prefix entries restored). KV budget 20.42 GiB/rank (14 streams of 262,144 tokens, as before); vision tower
146 MiB/rank, 2,520-patch frame 71.4 ms, transient peak 104 MiB. The text smoke test gave the same replies as on
`af4d1e10` apart from the random tool-call ids. Image smoke (synthetic, thinking on, sampled): bar chart "Thursday has
the tallest bar, and its value is 9.", both shape images listed correctly, the text image read as "PROVIDERONE
202 / seven blue apples", which the FP32 CPU reference also answers (the last digit is dropped by the model, not
the port). The first deploy of `5581964d` refused `--vision` at startup (`vision_urls`/`vision_offload` option
keys, fixed in #98) and rolled back automatically.

## Integration candidate, 2026-10-19

The current source combines persistent Gemma KV, sliding/global attention and prompt/glue changes, shared device-planned native A4 experts, shared FP8 proposal requantization, and target-forward CUDA graphs. Text decode and verification replay on the lane's persistent state; prefill and visual-block forwards stay eager. Startup captures each width's smallest attention grid only. A larger grid captures on its first request, so first-use capture time remains part of that request's latency. Graph outputs and the private pool remain live with the engine and are included in admission.

The shared Qwen CT chain runner uses its fixed attention buffers for prefill and decoding. Switching conversations moves still-kept prefixes to private buffers only when the stream's memory budget admits the copy beside a resumed conversation's buffers; otherwise those other prefixes are evicted. Resumed prefixes remain live through copy-in, and the runner refuses inconsistent sharing before changing buffers. This eliminates a duplicate full attention cache without weakening prefix-cache independence.

Final integration qualification is pending. Earlier native tests, golden v1s comparisons and engine timings apply to their recorded source revisions and host configuration; they do not qualify this composition or the GB10's new VBoost 0 setting. Required remaining gates include native ARM64/SM12.1 tests, multi-chunk calibrated quality comparisons, deterministic/cache-independent model checks, greedy drafted/serial identity, full-context prefill and decode with admission/peak-memory traces, and repeated HTTP comparisons at the declared sampling settings. The existing production image's known long-prompt KV-growth failure is retained as historical evidence and does not qualify long-context serving.


## Shared global-prompt scratch CLI

Accepted Shared512 is deployed through the maintained native CLI on2026-11-04:
container `ffd9c363af4f59a46139dc7b8d8e6fff900ce233ab1562d3a6d3f743ad59cda5`, source UID `7ac9307b39430169cf60a15db6d1d3ce47f455dd9758f70ae7cabd8bc20309d1`,
runtime image `58a280bb171adefcabdbeabc4fc9f6fc96dea33447a38ea0d4c730b3f00c5315`.
Production became NativeReady/healthy after starting at
`2026-11-04T14:37:39.75804538Z` (observed PID1843019, configuration fingerprint928d1572…);
previous `d1436c99` is retained stopped for rollback. `production-current`
points to `deploy-shared-prompt-cli-20261104-v1`; both speech services remain healthy.

The explicit production options include `--prepare-global-prompt --delta4-head`
with existing reuse16/private FP8 DFlash/depth4, BF16 KV, 131072 context,
AEON90c860/DFlash77d420, thinking, vision and owned Google template/settings.
The new flag forwards existing `prepare_global_prompt=True` through native
CLI/server/family validation to Gemma4Engine. It defaults off for other
launches; other families/backends, dense Gemma and affine formats are refused.
CT NVFP4 and ModelOpt MoE retain their existing header/admission/native math.
No additional hardware/context/precision requirement or candidate activation
is introduced by this frontend exposure.

Source tests passed 441 without skips/warnings; all-F/diff checks and combined
review passed. Owned runtime/verification builds preserved the SDK. The runtime
passed 115 installed checks and its 777 installed source files matched the
capture, without a source overlay. All 14 directed new-production checks and 16
individual full API/cache/media functional checks passed. The seventeenth
known short-SSE cancellation-counter assertion failed again; aggregate is
false/exit1. Preserve that failure: it is neither dismissed as flaky/false
positive nor represented as complete API/cancellation qualification. Strong
older observed-active shadow checks and the P0 cooperative-stop/recovery proof
remain evidence only for their recorded sources/workloads; no new strong HTTP
cancellation pass is inferred here.

Actual `/v1/stats` planner values (bytes, estimates rather than physical memory):

| Planner field | Prior Delta4/R16 | Shared512 + Delta4/R16 | Difference |
|---|---:|---:|---:|
| Cache workspace |13,102,320,516|13,639,191,428|536,870,912|
| Serving peak |31,842,231,432|32,379,102,344|536,870,912|
| Startup peak |27,514,210,564|27,514,210,564|0|

The source/CLI/admitted-context/NativeReady proof implies one BF16 pair of
shape 131072×2×512 for keys and values:536870912 bytes total, once across
layers. This is a structural allocation inference; HTTP has no dedicated
scratch-byte readback and planner values are not measured allocator residency,
physical RAM/VRAM saving or runtime peaks. It is prompt workspace, not a
persistent derived KV cache. Prior source-bound model/integrated Shared evidence
supports unchanged target words/output/cache semantics; the owner accepted its
prefill/retained-memory tradeoff. No new performance confirmation, statistical
equivalence or global-optimum claim follows from deployment.

The tested/captured CLI source and image identities precede this docs-only
status update. Runtime/CLI/test bytes remain those verified before cutover;
these later prose edits do not imply a rebuild or change the running image.

Private immutable evidence manifest: `shared-prompt-cli-deployment-final-v1.json`,
SHA256 `4b6eb49960dc8debdb986eab96a79836c41bc8aca223b180bbeb061990675a07`.
It links the source/installed/source-transfer/build and actual deployment checks.
The directed 14 summary `shared-prompt-cli-production-directed-v1/summary.json`
is SHA256 `3a4b3fc33b7dc2cd6769ad94142a7119ed76e7230bf51a095fd7d559dfcc3631`.
The complete API packet summary is SHA256
`dd337443771055fb578c0f0f0f62e5e35cec210f8c52de5c31a59c0707bb91d7`;
its aggregatefalse/exit1 and failed seventeenth probe are retained alongside
all 16 passing individual functional results. These are bounded deployment
records, not a new benchmark or a claim that every API/cancellation gate passed.

## W4A16 private-head CLI

The native `--dflash-head-w4a16` option forwards explicit true to the existing
head-only Engine policy. It requires CUDA Gemma4 CT NVFP4 or ModelOpt MoE,
an enabled DFlash companion, `--drafter-bits 8` and an admitted original BF16
checkpoint head. Dense/affine/other families, disabled drafting and wrong
precision fail before model loading; existing header admission owns source
dtype/shape/index checks. DefaultFalse is omitted when forwarding. No target
quantization, native SDK/kernel, activation calibration or new dispatch policy
is introduced. Other production flags/settings remain separately explicit.

The user accepted the audited broad D4 trade: cached T0 code/prose/short
+6.915/+2.475/+2.514% (both halves positive), with real cached T1 code−2.146%
and cold T1 short−1.570%. Report38f2/final5235/review77bb describe the complete
prior internal-policy scope; they do not establish all-region superiority or
equivalence. This specific accepted trade is not permission to hide later
regressions. The CLI bridge passed 441 existing source and 31 new flag checks;
the same-SDK installed image passed 462 checks and exact 777-file inventory,
with static/diff and combined reviews clear. Actual production now runs
container `4b15d567`, image `2dff55cd`, source `723221fd`, configuration
`d95ecbff`, started2026-11-05T02:17:39Z, with NativeReady, math4 and all 14
directed production checks passing. Original model/drafter revisions,
context 131072/BF16KV, aliases/port, vision/thinking/Google template, Shared512,
Delta4R16/N64/DF8D4 and disabled clipping/A8/proposalgraph remain preserved.
The active pointer selects `deploy-w4a16-head-cli-20261104-v1`; the previous
Shared/FP8 container `ffd9c363` is stopped and retained as rollback, with speech
services unchanged. New launches still default off unless the flag is explicit.

The initial full API attempt refused its idle precondition before testing.
A later single suite started at natural idle and passed 16 functional/API/cache/
media checks, then failed `cancel-retirement`: aggregate passed/complete are
false, exit1 is retained. Its raw stream already contained the normal 256-token
`length` completion before the client stopped parsing; it therefore did not
exercise an observed-active disconnect. This establishes neither a server
cancellation defect nor a cancellation pass. A separate stronger active witness then passed: visible thinking output and
running health at six generated tokens, well below 4096, before disconnect;
cancellation counter 0→1 and idle within the bounded cleanup contract; consumed
recovery 4 with normal EOS and final idle. Its summary SHA256 is
`c92917b9bb2d3aa78a88b636bbddd4c6a8ef86534c8276a8508ad34a904d3d34`.
This is wire/server evidence, not independent GPU-inflight or physical-retirement
proof. The original full-suite assertion and aggregate remain failed and unchanged.
Fresh suite summary SHA256 is
`9a13d4f3fd629bfeec2b4e345616ea67ffd7e0f813334579788d8a178e378537`.
The earlier checkpoint `d5401c73`, actual review `f0f40a84` and closeout
`1cc74288` remain dated records of the preceding state. Capacity deltas returned
by stats are planner estimates, not physical RAM proof. The image/source/test
artifacts predate this docs-only status update; no new build is implied.


## W4A16 depth 2 and 3 screen

The deployed723221fd runtime/image2dff55cd on GB10 SM121 was compared with
all heads W4A16: accepted D4, then D2, D3, D3, D2, D4. Three genuine current-
runtime cache producers each completed 6 compiler and 42 full 256-token workloads;
each of the six fresh CPU-unrestricted measured processes rebuilt its own
CUDA graphs through 6 compiler and 42 full warmups before 42 measurements.
The actual current69f4 compiler context was copied with its original keys;
old5d2 model-law evidence retained its original identity and transferred only
through the audited four-frontend source delta. No old warm producer was relabeled.

All three same-policy and 12 cross-policy T0-ID checks passed. Same-policy
q/p, outputs, work and cache witnesses were exact; cross-depth T1 q/IDs/work
were allowed to differ and all actual work remained charged. Accepted W4D4
production was restored and checked before report analysis.

The following cached primary rates are geometric means of two process-level
six-hit medians (tokens/s), using unchanged e51 metrics. Seeds within a process
are correlated; there are two fresh processes/config, not 12 independent replicates.

| Region | D4 | D2 | D3 | D2/D4 | D3/D4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| T0/code64k | 71.952 | 68.877 | 73.699 | -4.274% | +2.429% |
| T0/prose64k | 86.967 | 79.564 | 88.732 | -8.513% | +2.030% |
| T0/short-native | 121.824 | 100.712 | 115.873 | -17.330% | -4.885% |
| T1/code64k | 68.766 | 68.894 | 74.372 | +0.187% | +8.152% |
| T1/prose64k | 83.916 | 74.485 | 84.133 | -11.238% | +0.259% |
| T1/short-native | 106.493 | 97.519 | 96.978 | -8.427% | -8.935% |

Neither D2 nor D3 is selected for broad production. D3's cached T0-short and
T1-short losses repeated in both halves (geometric deltas−4.885%/−8.935%);
its cold T1-prose primary rate fell 17.004% in both halves and whole-request
duration rose 1.947%. Cached T1 prose was mixed (−0.075%/+0.595%), despite its
+0.259% geometric point. D2's small repeated cached T1-code gain (+0.187%)
coexisted with cold-code loss and five other cached-cell losses. Gains do not
offset the required-region conflicts under this screen's objective; they are
preserved as scoped evidence, without a generic prompt/length classifier.

Cold D3 T1-short decode improved 8.454% and whole-request duration fell 7.584%,
while TTFT rose 1.164%; those distinct costs are retained. All other cold/whole/
TTFT, callback tails, raw work and end/start drift remain in the full report.
D3/D2 cached T1-short was lower in both halves (−0.696490%/−0.412556%,
geometric−0.554624%): the zero-margin adjacent rule stops higher-depth
exploration. D4 was the incumbent reference, not a new upward exploration;
no D5, equivalence, noise or global depth-inferiority claim follows.

Observed Torch allocated maxima were lower than D4 by 16,200,704 bytes for D2
and 8,709,120 for D3; peak-reserved maxima were 20,971,520 bytes lower for both.
These allocator observations do not prove total physical-memory savings and
cannot offset the regional losses. Constructor-plus-drain seconds were
D4[34.434,35.096], D2[32.314,34.026], D3[32.214,32.828]; CPU high-water marks
were mixed. Per-request graph keys/dispatch and 48 warm q/p witnesses/process
were retained, with no measured main-graph growth or causal timing attribution.

Report SHA256 `c5f36920466baf29a0f6e0b52763c62ab931ebd8a658acb648c2cd75ba9b6af4`,
63-link final packet `b90a942b`, actual review `38ebe8dc`, final 15-check result
`5a1a37d1` and exact production restoration `3aecc53e` record this finite scope.
The depth-screen disposition itself changes no runtime/test behavior or depth
deployment. The separate N128 screen below completed without production selection.


## Fused expert-up N128 candidate

The archived four-warp candidate specialized CT (`direct_input=False`) GEGLU,
width704/dims2816, rows1..5 decode/verification, retaining SK1/BF16 arithmetic
and explicit prompt-role separation. Source385 checks (one documented existing
GPU-assisted loader skip), installed 277 checks/exact777 inventory, native 57
independent cases and corrected full-model teacher/q/p/IDs/work/cache parity
passed. Initial metadata/setup failures and the original full-model B1
live-tuple versus JSON-list penalty-bias rejection remain preserved; lossless
container normalization fixed that harness boundary without changing kernel
math, numerical tolerances or the failed records. Fresh B2 passed.

Four fresh processes ran BASE/CAND | CAND/BASE, each with six compiler 32,
42 full 256 warm requests and 42 measured requests. All retired safely, and
same-role/cross-role semantic checks passed before reporting. Primary rates
measure 255 post-first outputs through explicit drain. Two processes per arm
are exploratory evidence; requests/seeds are correlated, and drift/tails remain
in the raw report.

| Region | Cached N128/N64 change, halves | Cached geometric mean | Cold decode geometric mean |
| --- | ---: | ---: | ---: |
| T0 code64K | -0.338260% / -0.720464% | -0.529546% | -0.683235% |
| T0 prose64K | -0.219341% / -0.223367% | -0.221354% | +0.347168% |
| T0 short | -0.633563% / -0.407337% | -0.520515% | -0.130997% |
| T1 code64K | -0.213179% / -0.404491% | -0.308881% | -0.685053% |
| T1 prose64K | -0.184264% / +0.083235% | -0.050604% | -0.237648% |
| T1 short | -0.708961% / -0.443528% | -0.576333% | -0.438038% |

Long-prefix prefill times improved 0.09–0.27%; constructor+drain observations in
cohort order were 39.488447/34.624802/33.781945/35.048457s. The four Torch
allocated/reserved/peak counters and logical capacity maxima were identical;
these counters do not establish total physical VRAM residency. Cold whole,
TTFT, callback tails, CPU/cgroup memory and drift remain separately recorded.

**Broad four-warp N128 is not selected.** Five repeated cached losses and the
sixth negative mixed aggregate do not justify its retained cold/prefill/startup
benefits under decode > prefill > VRAM > cache > other. This is not global
inferiority, equivalence or a noise claim. At that closeout, the exact six runtime files and 26
independent N64 oracles were restored to accepted preprototype `c8318787` bytes;
only N128-specific selector controls are removed. Prototype Git `d0d44a50`,
build capturea538, immutable fixture and private audit history remain intact.
No performance gain is claimed from source cleanup, and no rebuild/restart is
needed for exact runtime restoration. Accepted 723/2dff W4D4/N64 production
was restored healthy at2026-11-05T08:43:20.49196889Z with unchanged configd95.

Audit artifacts: `expert-n128-p3-v1/report-v1/summary.json` SHA256
`f2caa0b85d7f035ef5965f088440a39da937828559236736a8f454e8817036b8`,
final packet `55d58aaf`, actual D13 `afb6d61c`, disposition `a00b13d8`;
cleanup hashes are recorded separately in `expert-n128-cleanup-v1`.


## Sampled-verification clipping accepted trade

The owner accepted the current W4D4/N64 mixed trade, superseding earlier broad
clipping nonselection only for this measured profile. Four fresh processes
OFF/ON | ON/OFF used GB10 AEON26+zlab, source723/image2dff, context 131072,
Shared512/Delta4R16/N64/DF8D4, original64K code/prose+short T0/T1, full 256
outputs, cold/hit and matched warm/capture sequences. P0 pair54ba, strict
quartet finalpacket30acae17/reportcbf38f2b/D139f02b2af bind the evidence.
Cold T1 prose/short primary decode improved 1.063165%/1.151823%, both halves;
cached T1 code/short regressed 0.052156%/0.172528%, while cached prose+0.042425%
had mixed halves. Cold-prose full-request and prefill durations worsened
0.188945%/0.305197%. T0 fluctuations receive no causal credit. The extra 194560
Torch allocated bytes are a cost, not a memory saving; startup is mixed.
Two processes per arm are descriptive evidence, not equivalence/CI/global
superiority. Ordered graph-key histories are observed insertion order, not
proof of performance causation.

The maintained `--clip-sampled-verification` bridge is explicit/default-off.
It forwards only true and prepares the existing instance policy after actual
DFlash companion classification, before weights/allocation. False/unset keeps
the existing class/subclass policy untouched. Dense E2B and other families or
backends are refused; no format/precision/geometry restriction is invented.
Generation/rejection, full q sampling/readback, target math and native kernels
are unchanged. Only the pre-existing physical verification width/work change
is activated; accepted/drafted ratios are not proposal-quality gains. The bridge
passed its source gates and 650 installed checks with an exact 777-file inventory
on owned ae8d/b579. Actual production activation passed room-one sampled
verification, 14 directed checks, math4, aliases, pointer and speech health;
closeout050a/READY1a3b and D13a3be retain the cutover evidence. The measured 723/2dff
performance remains historical and does not establish new-image HTTP throughput
or startup performance. A8, proposal graphs, trig and persistent cache remain off.


## Eight-warp and row-two NT2 candidates

The isolated eight-warp NT2 source6dea/imageef88 prototype passed 63 native
cases with zero skips and full-word real-trained-bank chain comparisons.
Same-image N64/four-warp/eight-warp diagnostics used 60 real groups, all 30 trained
expert banks and two rotations totaling 120 measured events per role. Eight-warp M2 latency was
lower 3.2502%/4.6215% than N64; M3–M5 were higher in both rotations. These eager
whole-chain events include fixture-pick staging and exclude routing; they do
not establish serving gain, occupancy or independent process uncertainty.
Broad eight-warp activation was not selected.

The subsequent row-two-only candidate retained the kernels/oracles and changed
only Target dispatch: opt-in AND nonprompt AND actual rows==2. Exact clip-on
full-model/own-q/p/teacher/IDs/work/cache/replay and actual M2 dispatch passed.
Four fresh processes ran accepted ae8d/b579 v5 BASE/CAND/CAND/BASE, each with
42 full 256 warm and 42 measured requests; all four safely retired and eight
finite semantic comparisons passed. Primary points use each process's six-hit
median and the geometric mean of two process rates per policy.

| Region | Cached throughput halves | Geometric change |
| --- | ---: | ---: |
| T0 code64K | +0.283621% / +0.497226% | +0.390367% |
| T0 prose64K | -0.051114% / +0.092132% | +0.020483% |
| T0 short | -0.416043% / +0.617584% | +0.099436% |
| T1 code64K | -0.464044% / -0.192985% | -0.328606% |
| T1 prose64K | -0.124489% / -0.068099% | -0.096298% |
| T1 short | -0.536525% / +0.359303% | -0.089615% |

Long-prefix prefill duration increased 0.084–0.372%, with both paired halves
higher. The four Torch allocated/reserved/peak counters were identical; these
are not physical UMA equality or saving proofs. Cold/whole-request/TTFT/tails
and process drift remain in the report. Constructor observations include the
untimed dispatch observer and are not shipping startup evidence. The full 256
warm T0 code/prose requests had zero M2 exposure; cold T1 prose/short also had
zero exposure, so their retained apparent gains cannot be credited to NT2.
Mixed cells are uncertain, not equivalent or automatically noise.

**Row-two eight-warp is not selected for current production.** Under decode >
prefill > VRAM > cache > other, these results do not justify replacement of
accepted W4D4/N64/clip-on ae8d/b579. This is not a global inferiority claim.
At that closeout, seven runtime files and 26 maintained independent N64 oracles were restored to
accepted bea344 bytes; only experimental selector CPU controls are removed.
All prototype Git/images/fixtures/native63/raw results and failures remain
preserved, including the pre-model producer-guard refusal and its metadata-only
correction. Row-two four-warp N128 remained open at that closeout. No gain is claimed
from source restoration, and no rebuild/restart is needed for byte-exact reuse.

Audit: `expert-n128-row2-p3-v1/report-v1/summary.json` SHA256
`16de6dc9184438ac85ac755a408195966bfb0b091e2888516b136bf6f3ddcde7`,
final packet `a691c9ed`, final audit `d0e`; restoration evidence is retained in
`expert-n128-row2-cleanup-v1`. Exact production was restored healthy with
room-one/math/aliases/pointer/speech checks (receipt `ef73`) before analysis.


## Ordered combine to MoE tail prototype

The archived sourcec137/runtime0a6/verify384 prototype fused ordered expert-slot
combine into the MoE tail for CT128-expert/704/2816/top8 decode M1–5. It passed
source444 checks with six explicit CUDA-required skips (the expert CUDA module
was outside that source batch), installed 709 checks/exact777 inventory, and
59 actual component cases with exact both-output byte words, changed-route
replay/workspace lifetime and actual compiler-resource checks. No native C++
ABI, SDK or precision change was made. Initial dependency-origin guard failure,
pre-execution ownership repair and the first STOP-transport rejection remain
preserved with their original statuses; they are not numerical passes or
silently reclassified CUDA failures.

The finite diagnostic used one process on GB10, synthetic resident BF16
slots/residual/dense/norm/scalar data, FP32 routing and INT32 picks. Four banks
of 30 residual-dependent tails formed each 120-tail CUDA graph; each M1–5 used
four warm replays per arm and eight ABBA blocks with 32 graph replays per timed
CUDA-event sample. All 160 samples completed. Both output words for every
layer were checked outside all timed intervals after warmup and each block.

| M | Retained combine→tail graph ms, median | Fused graph ms, median | Paired eight-block geometric latency change |
| --- | ---: | ---: | ---: |
| 1 | 0.399453 | 0.532358 | +33.0555% |
| 2 | 0.442979 | 0.652937 | +46.8274% |
| 3 | 0.521235 | 0.939424 | +84.7388% |
| 4 | 0.661323 | 1.080607 | +62.4660% |
| 5 | 0.725472 | 1.120780 | +52.6218% |

Positive latency change is slower. Every M and all eight paired blocks were
slower, including both first-four and last-four block groups. This current
variant is **not advanced to model/P3**. Correlated single-process operator
samples do not establish token rates, actual-model critical-path effects,
cache-distribution realism, equivalence or global inferiority. The rotating
input budget was128MiB; graphs, owners and outputs were retained until the
successful per-M fence. Memory observations describe combined process/graph
state and cumulative Torch peaks, not per-arm or physical VRAM savings.

The earlier source723/W4D4/clipOFF profile3302 recorded only 4.4–5.7ms combine
GPU work per cached 256-output request; it never predicted end-to-end or CPU
launch savings. Cold-prefix totals included prefill. The unfavorable graph
screen does not establish a causal explanation or justify blind grid tuning;
a later alternative requires a new bounded source/profile contract.

At that closeout, four canonical runtime files were restored byte-for-byte to accepted
b85235c7/bea34487 behavior. Fusion-only wiring/borrow tests are removed, while
all 26 independent native N64 cases, existing glue ROUND/norm tests and the
new independent Torch ordered-BF16/cancellation/FP32-routing/uint8 oracle for
legacy combine remain. Git4123602a/1430d492, c137 images/build capture,
immutable fixtures, component 59, raw screen samples and failure history remain
available. Cleanup is not a runtime performance claim and requires no rebuild,
GPU run or production restart when restored 777 identity is verified.

Accepted b579/ae8 N64/W4D4/clipping-ON production was restored healthy at
2026-11-05T21:26:31.501396705Z with room-one/math/aliases/pointer/services
checks (restore0599b667). Operator report
`expert-fused-moe-tail-screen-v1/descriptive-report-v2.json` SHA256
`4db1f8e4660f827db763a27746413b93c99e2195fda567edac41fc4b8a09235e`
preserves all raw ratios and descriptive metric definitions. Component binding
527150b3/resources e460 and cleanup `expert-fused-moe-tail-cleanup-v1` retain
their separate evidence scopes. No model/P3 run or production selection of
this fusion occurred; exploration beyond this finite variant remains open.


## Raw-global four versus eight warps

Actual installed attention math and ordered merge were reused directly, with
only `_global` launch metadata changing four/eight warps. SM121 used the actual
AEON H16/globalHK2/G8/D512 config, 64K history and 131072 admitted context. All 35
causal/serial, 20 graph advance/backward and five controlled stale-position/input-
restoration checks passed before 160 finite graph samples including merge.

| Query rows | Eight/four latency paired geometric change |
| --- | ---: |
| 1 | +10.948635% |
| 2 | +11.695224% |
| 3 | +22.139827% |
| 4 | +20.064186% |
| 5 | +32.734240% |

Every paired block was slower. Four warps remain selected; no model/P3 advance
occurred. These are synthetic normalized projections and correlated operator
samples, not trained-request throughput, critical-path shares or achieved
occupancy. The earlier random-sensitivity guard failure and scalar-int32 byte-
view API defect remain preserved; corrected source6616 passed exact words and
restored original inputs before timing. Exact accepted production was restored
healthy with room-one/math/aliases/pointer/services checks (restore6a2b).
`gemma-raw-global-warp8-v1/descriptive-report-v1.json` retains raw metrics,
resources and scope; the source LAUNCH remains four warps.

## Row-two four-warp N128 investigation

**Closed without selection.**

The a411/ba1a private policy used the retained v6 four-warp NT2 primitive only
for nonprompt Target rows==2. It completed source496/five CUDA-required skips,
installed 471/exact777, actual native 57, fresh exact full-model reference/
candidate P0 and a mirrored quartet. A later e1cc/7c7b variant removed redundant
default Python selector work and false adapter keywords. Its source547/five
CUDA-required skips and static checks passed; installed/current-provider
qualification and explicit native LOAD-byte closure were followed by fresh
short M1..5/q4p5/penalty/room-two/anchor/dirty-warm/cache checks. Historical full
model/native proofs retained their own identities: the latter variant did not
claim a new native 57 or fresh 12-generation/3-serial campaign. Both quartets ran
full six compiler 32 +42 full 256 warm +42 measured requests in each of four
fresh processes, with safe retirements and all eight finite semantic checks.

Both comparisons used accepted ae8d/b579 W4D4/N64/clipping-ON as reference.
Cached metrics are each process's six-hit median, with two processes per arm.
Percentage changes below are candidate/reference throughput; positive is
faster. Raw cold/cache/whole/TTFT/tails, memory, drift and costs remain separate.

| Region | a411 halves | a411 geometric change | e1cc halves | e1cc geometric change |
| --- | --- | ---: | --- | ---: |
| T0 code64K | -0.236485% / +0.423181% | +0.092804% | +0.055276% / -0.309095% | -0.127076% |
| T0 prose64K | -0.060690% / -0.024947% | -0.042820% | +0.037210% / +0.857902% | +0.446718% |
| T0 short | -0.431426% / -0.244716% | -0.338115% | -0.010097% / -0.276478% | -0.143376% |
| T1 code64K | -0.901270% / +0.075901% | -0.413883% | +1.026010% / -0.657725% | +0.180605% |
| T1 prose64K | -0.376889% / +0.089571% | -0.143931% | -0.934081% / -0.110258% | -0.523022% |
| T1 short | -0.132634% / +0.069541% | -0.031598% | -1.518877% / -0.371360% | -0.946780% |

Positive cold observations remain evidence. For a411, T1-short decode improved
0.533685% in both halves and whole-request duration fell 0.510397%, while
prefill/TTFT durations rose 0.436404%/0.343286%. That cold workload had zero M2
exposure, so its gain receives no causal credit to the specialization. For
e1cc, cold T0-short decode improved 0.942411% (+1.212619%/+0.672924% halves)
and whole-request duration fell 0.820387%, while TTFT/prefill durations rose
2.435649%/2.526104%. Cached T0-prose improved 0.446718% in both halves; its
full 256 warm traffic had zero M2 (one M2 frame was compiler 32-only). No gain is
attributed to N128 where exposure is zero. Constructor 120 M2 native
observations stay separate from workload graph-frame counts.

Warmed `Graphs.forward` replay bypasses Target staging/layers and the edited
Python selector path. The complete e1cc source/image comparison therefore
does not causally isolate skipping that Python call. All four Torch allocated/
reserved/peak observations matched; this is neither physical UMA equivalence
nor memory saving. Instrumented constructor times include observer bookkeeping
and do not qualify shipping startup. Two processes per arm and correlated
requests support descriptive results, not noise dismissal, equivalence or
global N128 inferiority.

Root dispositionsea17b524 and875d1eed retained accepted production: the later
variant's repeated sampled prose/short and greedy-short losses outweighed its
retained gains under decode > prefill > VRAM > cache > other. No candidate
cutover occurred. Exact accepted production was restored healthy at
2026-11-06T03:42:14.24927315Z with API/room-one/math/aliases/pointer/services
checks (restore 14939017). Report hashes:

- a411: `652274fe65c01e75e8aa0e3473d187f1be87228a5dc548efc4709727ae7fbc94`, packetd496212e, D1385e7940e.
- e1cc: `59fdc68807132715cce24c1ede2a27ca64096d9db2c9240b4b1f414400ff1aba`, packetf0111d28, D132107afe8.

Prior raw failures and corrections retain original statuses: first full-model
live-tuple/JSON-list penalty representation refusal, source/fixture corrections,
metadata/compiler-only guard failures, and stale prelaunch file-count transport
metadata. No numerical tolerance, source/payload, producer, guard or measurement
protocol was weakened or rerun to bless those failures. Current P0 composition
is explicit rather than relabeling old images as fresh execution.

Canonical runtime 7 and expert native/boundary tests are restored exactly to
accepted8034c85 bytes. Only transient N128 selector controls are deleted; all 26
independent native N64 cases, the independent legacy-combine BF16/cancellation/
FP32-routing/uint8 oracle and existing glue norm/ROUND tests remain. Attention's
measured SM121 comment is byte-unchanged; the accepted AE8 runtime comparison
has 776 exact files and one AST-identical attention comment difference. Cleanup
checks passed 443 actual CPU cases (418 main plus 25 host), five explicit
CUDA-required skips, all-F static/full deployment Ruff/diff, with CUDA
uninitialized. Three unchanged slow scalar cases were carried structurally,
not counted as fresh passes. No
new image/build/GPU/restart or cleanup speed claim is required by this source
restoration. Candidate13 before-files, new inline fixtures, original immutable
native fixtures, Git364200/e1cc, images/captures and all historical numerical/
model/P3 proofs remain preserved. Broader candidate exploration is not exhausted;
any next candidate requires its own bounded evidence and authorization.


## Deferred query-width8 prototype

The private QT8 candidate is **DEFERRED / UNQUALIFIED** after ProviderOne roadmap
reprioritization, not rejected for mathematical inferiority or a measured loss.
Checkpoint `b45198c6529944220cbe573588c11199e423aad6`, source UID `c51ee503`,
produced private runtime `a9541209` and verification image `32a5d12d`. Source
checks passed 435 cases and installed checks passed 435 cases, each with six
CUDA-required skips and CUDA inactive. Installed inventory/default16 proofs
established source and interface identity only.

No successful QT8 GPU catalogue, lowering/resource inspection, exact-word,
serial/replay or timing result exists; zero QT8 GPU tests executed. The retained
operator protocol `0e69d5bb` is a procedure, not execution evidence. The failed
pre-CUDA collection/cache-metadata attempts remain historical failures. The
latest actual online bootstrap/cache probe (original session 9113, receipt
`ad835fe7`) exited 0 and passed SDK entrypoint/cache admission without tensor,
JIT, pytest, operator or STOP work. It supplies no numerical or speed evidence.

Canonical attention and the original CUDA attention tests are restored exactly
to pre-prototype `b08380e6`; only the transient query-shape source/fixture-control
suite is removed. All prototype source, controls, raw failures, receipts, images,
caches and Git history are retained. Default 16/four-warps, original float64,
row-split, visual, sequential and rollback oracles and unrelated work remain.
Accepted production `3cc80341`/`b579387b`/source `ae8d40be` was restored healthy
at2026-11-06T05:35:53.382963622Z with API/pointer/service checks. This cleanup
changes no selected default 16 behavior and requires no new GPU build/restart.
Cleanup source checks passed 418 cases with six explicit CUDA-required skips,
CUDA inactive, and clean static/full Ruff/diff checks. No new GPU result, QT8
gain, equivalence or global-optimality claim follows.

## Text moved from the recipe pages, 2026-12-25

The Gemma 4 recipe pages held the notes below until 2026-12-25. They are unchanged, so "current", "now", "production" and "pending" mean the
day of writing, and "above" and "below" refer to the old page. For what is true today, read the
[26B-A4B recipe](../recipes/gemma-4.md).

### From `gemma-4.md`: one GPU

For `--drafter-bits 8`, model initialization prepares the existing native prompt
and decode providers after constructing the validated private FP8 copies.
Compilation and module loading count toward startup; failures stop construction
before serving becomes ready. Preparation does not generate proposals or touch
KV history. BF16 proposal loading and the provider kernels are unchanged.
[Qualification](optimization-validation.md#gemma-fp8-provider-preparation-2026-10-23)
records fresh ARM CPU/native and full-model checks. On the pinned native NVFP4
GB10 profile, six paired blocks selected prepared FP8 drafting: cached decode
improved 20.96% (pointwise 95% interval 15.27–26.94%), with positive bounds in all
eight required decode cells and 14.97% longer startup. The original affine
checkpoint with its quantized tied head still requires bits 16; earlier images
and measurements retain their separate scope.

The current integration candidate captures text decode/verification graphs over persistent KV. Startup prepares the smallest attention grid for each width; larger grids capture on first use. Prefill and visual-block forwards remain eager. On GB10, runtime source `d19d807a` passed 460 installed CPU checks, 23 native DFlash checks and eight 512-token identity cases. Remaining numerical, full-context, media and comparative performance runs were waived for the accepted deployment; no new performance winner is claimed. Retain the source/image scope of the historical results below.

`AEON-7/Gemma-4-26B-A4B-it-Uncensored-NVFP4` stores individually calibrated compressed-tensors NVFP4 projections. ProviderOne preserves the original FP4 code/block-scale bytes and input/weight global calibrations. It executes the declared FP4 activation math on SM12.x, with bounded GPU packing during load. The original BF16 tied embedding/head, custom BF16 router weights, vision tower and projector remain unquantized. `--precision full` is refused for this path rather than silently changing the declared activation math.

The checkpoint ships Google's launch template, which renders OpenAI tool results as a `<|turn>tool` turn and drops the thought of tool-call turns. `--chat-template` selects Google's current template (`google/gemma-4-26B-A4B-it@4d7ae498`, SHA256 `ae53464b…`). It renders tool results in the trained `<|tool_response>` format and keeps current-turn `reasoning_content` in tool-call turns. [Provenance and prompt differences](gemma4-cuda-validation.md#chat-template-googles-current-template) list what changes. [`gemma4-chat-template-providerone-20261218.jinja`](../../deploy/gb10/gemma4-chat-template-providerone-20261218.jinja) is the recommended template for both lanes ([what it changes](gemma4-cuda-validation.md#chat-template-providerone-20261218); live-checked on the V100 lane, not yet run on GB10, whose command above still selects Google's). The server renders Google's template and its four Harness derivatives in time linear in the message count: for these exact files the two forward scans stop at their first match (identical text, `tests/test_gemma4_chat_template_linear.py`); a 661-message tool session renders in 0.12 s instead of 0.93 s (CPU). For Harness, retain the standard compatibility container entrypoint described above. This template accepts the thinking switch. This profile enables thinking by default with no server-side thinking-token limit (`--thinking-budget 0`). Harness controls thinking and budgets per request; `chat_template_kwargs.enable_thinking=false` disables it for an individual request. EOS and sampling defaults come from its generation metadata. Gemma has no Flash Next n-gram tables to offload. The initial native path uses fixed row-independent FP4 K reductions, the publisher's BF16 router input order with FP32 logits/softmax, single-cast learned RMS norms, BF16 GeGLU activation/product boundaries, and ascending-expert BF16 weighted accumulation. Serial/DFlash equality is scoped to this ProviderOne arithmetic; cross-engine bit identity is not claimed.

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
before one BF16 rounding ([kernel contract](../../src/providerone/families/gemma4/cuda/rotor_attention.py)).
Only this compressed-tensors NVFP4 checkpoint accepts RotorQuant here; it is refused with Sparkulator
(`--spark-*`), ModelOpt or MLX-affine checkpoints, the dense E2B route and `rotorquant-iso64-norm4-h64` (the
`--tp 8` V100 format). GB10 production runs Q8 since 2026-12-10 (image of f6a55496, production flags, a one-session
prefix cache `--prefix-cache-bytes 3257925632`): startup estimate 27.49 GiB against BF16's 37.53 GiB with the default
three-copy archive (cap 40 -> 30 GiB); single-request greedy decode BF16 -> Q8 (one run each): no context 78.5 -> 76.5
tok/s, 5K tokens 67.8 -> 64.8, 42K 55.7 -> 57.3-58.7, 169K 32.2 -> 37.3; cold 169K prefill 168.5 -> 123.6 s. Model
quality against BF16 (teacher-forced corpus-v2) and long-context recall are pending; Q4 is unmeasured on GPU.

The GB10 [Compose profile](../../deploy/gb10/compose.gemma4.yaml) preserves the Harness entrypoint, LAN port 8888, model ID `gemma4-26b`, resident vision and BF16 KV without Docker RAM/CPU quotas. Its current defaults are a 16 GiB host reserve, ten compilation/OMP/MKL workers, cpuset `5-9,15-19`, prepared FP8 DFlash, five verification rows, one request lane and the native 262,144-token context. The bits8 selection is scoped to this native CT export's BF16 tied target head. These resource and context settings have explicit `PROVIDERONE_*` parameters in [gemma4.env.example](../../deploy/gb10/gemma4.env.example); set them for the actual host and retain the selected region's limits. The profile mounts the shipped Google template from its own directory read-only and passes it with `--chat-template`; keep the template beside a copied compose file. Copy the environment example to a host-owned file and set the qualified immutable image, complete pinned model/drafter directories, cache and GPU UUID:

The persistent service uses Docker's `unless-stopped` restart policy and its existing health check. A finite qualification worker closes its container at completion; do not use that worker or a short detached launch command as the lifetime owner of production serving. Preserve the host's VBoost and clock policy, acquire the maintained GPU admission for the deployment transition, and keep any faulty-image production hold until the fixed image's required gates close. A rendered configuration or successful startup does not establish full-context, output-quality or performance qualification.

The example's five rows permit four DFlash proposals. A bounded GB10 comparison of 3/5/11/16 rows selected five for the tested short code/chat workloads; longer prompts and other workloads require their own measurements. The final installed image passed 461 CPU and 50 CUDA cases, full-token serial/DFlash identity, Harness counting, streaming, image/video and enforced strict tools. Four 512-token coding requests observed 64.49–74.41 decode tok/s with DFlash versus 41.16–41.37 serially. A separate 200-request source comparison retained every reference token and observed about 76 code and 55 chat tokens/s through the warmed engine at context 4096. R16 head reuse clearly improved both source workloads over the original head; its ranking against R8 remains inconclusive, rather than equivalent. [Validation and immutable receipt](gemma4-cuda-validation.md) record the exact checkpoint, image, workload and limits. Preserve the host's Docker affinity policy and verify actual process/cgroup affinity before measuring, as described in the [deployment guide](../../deploy/gb10/nvfp4.md). Current qualification uses ten CPUs; historical twenty-CPU results retain their original scope. Earlier affine smoke results and Apple measurements do not qualify this NVFP4 path.

### From `gemma-4.md`: eight V100s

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

Gemma 4 26B-A4B sometimes loops inside its thought for 100K tokens or more ("Actually, '...' Final. Actually,
'...'"). Add `--thinking-loop-guard` to either lane's command (GB10's `providerone serve` above or this launcher's
arguments after `--`; it reaches every rank's `serve`, and rank 0's server applies it) to close a looping thought as
a thinking budget would; it is off by default, a request's `thinking_loop_guard` overrides it, and a reply it cut
reports `providerone.thinking_loop` ([API](../api.md#thinking-loop-guard)). Its thresholds were calibrated offline
on recorded roleplay thoughts of this model (no ordinary thought cut, every recorded loop caught); coding and
mathematics thoughts are not calibrated. The V100 production server runs it since 2026-12-19 (now `fab3d03f`, live trial;
no close verified yet); GB10 has not run it.

`P1_SMALL_GATHER_BYTES=262144` selects the NVLink small all-gather for the per-layer FP32 partial exchanges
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
[README results](measurement-archive.md#gemma-4-26b-a4b-aeon-nvfp4-on-eight-v100s-2026-11-15)). A 2026-11-19 sweep on the current engine
(`--parallel 8`, 4K prompts, two repeats, greedy / sampled per-request decode tok/s at C1 and C8) confirmed 3:
2 rows 261/234 and 82/66, 3 rows 284/252 and 80/67, 4 rows 283/244 and 76/64, 5 rows 269/241 and 67/57,
6 rows 241/217 and 60/52. Greedy and sampled requests draft: every verify row is sampled from the target with the
request's position-keyed sampler and a proposal is kept only when it equals the sampled token, so a sampled reply
is exactly the serial (`"draft": false`) reply. Requests with grammar constraints (`response_format`, strict
tools) draft too: the grammar keeps the proposals some path can take and each kept row is sampled under its path's
mask, the serial masked sampler's choice. Requests with penalties decode serially.
Sampled decode rows draw on the GPUs: a positive-temperature request without grammar, penalties, log probabilities or
a forced reply takes each verify row's keyed draw on the device, each rank on its vocabulary shard
(`providerone.cuda.device_sampling`, shared with DeepSeek V4.1). Top-k off uses DeepSeek V4.1's keyed nucleus draw.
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
[concurrent serving](gemma4-sm70-concurrency.md#prompt-prefix-reuse)).
With thinking on, Google's template and the -20261119 Harness files render returned reasoning as
`reasoning + '\n<channel|>'`, never as the model wrote it, so an agent step resumes at the previous step's
reply-start boundary (or its exact end) and recomputes the previous reply and the tool results. The -20261208 Harness
files (T5, and `deploy/gb10/gemma4-chat-template-providerone-20261218.jinja`, this lane's template) render it as generated: a
client that returns `reasoning_content` then resumes past the previous reply, and the server keeps reply ends with
reasoning only with such a template.
A thinking-budget or required-call continuation of one request (its prompt holds the reply so far) resumes the request's kept prefix but keeps no state of its own. The prompt is hashed, and its message starts found, on the HTTP thread before it queues; kept states hold their token ids as compact arrays, not lists. A chat that follows its own `/v1/tokenize` reuses the counted token ids (`/stats` `prompt_reuse`). A streamed reply's reasoning/answer split and call hiding read only each round's new text unless it holds a `<`.
Kept conversations live in extra slots (sized at startup so their rings take 1/16 of the free device memory: 26 at
`--parallel 8`, at least `max(8, --parallel)`) and in the KV budget; the least valuable idle ones are
evicted when a request needs room. A pinned host-RAM tier (on by default: 64 GiB across the eight ranks, at most a quarter of MemAvailable;
`--prefix-host-bytes BYTES` sets it, `0` disables) keeps evicted points and restores them on a later hit. See
[concurrent serving](gemma4-sm70-concurrency.md#prompt-prefix-reuse) for the design and measurements.
The tier is pinned whole at startup. On a host with proactive compaction off (the
[DeepSeek V4.1 host settings](../../README.md#required-host-settings-for-deepseek-v41-on-v100) are host-wide), compact
once just before each start (`sudo sysctl vm.compact_memory=1`): for DeepSeek V4.1's tier on the same host this cut
the startup pin from 147 s to 28 s. Gemma's own pin time with and without it is not measured.

`--kv-persist-dir DIR` (off by default; `--kv-persist-max-bytes BYTES` bounds the image per GPU, default the host
tier's share) keeps the retained conversations across a graceful restart, as on DeepSeek V4.1 (same image format and
code, `providerone.cuda.kv_persist`): at shutdown every kept chain is spilled into the host tier and each rank writes its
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
[concurrent serving](gemma4-sm70-concurrency.md) for the memory table, numerical contract and validation.
As on DeepSeek V4.1, each reply carries `usage.kv` (this conversation's context, the KV pool, what is reserved,
what a request can reserve now and the largest request that fits, in tokens) and its time to first token decomposed
(`fill_wait_s`, `prefill_wall_s`, `first_token_s`, `prefill_device_s`); `/stats` adds the pool in tokens,
`memory_waits`, `kv.memory.device_free_min_bytes` (the lowest free GPU memory after a prompt chunk) and a `dflash`
block with DFlash rounds and accepted drafts by batch width ([API](../api.md#statistics),
[concurrent serving](gemma4-sm70-concurrency.md#memory)). A prompt's last chunk is read one round later, after the
decoding streams' tokens are delivered, so they no longer wait for its last layer group; outputs are unchanged.
Three more DeepSeek V4.1 scheduling changes are in, replies unchanged; together they measured decode tail +3.6%,
decode median +2.6% and prefill +0.8% on the 10-cell `--parallel 32` matrix, no cell slower
([concurrent serving](gemma4-sm70-concurrency.md#scheduling)): run-ahead decode rounds (the next
round is staged on the GPUs from the current one's outputs and launched before rank 0 waits, where no host decision
is needed), drafting streams decoding serially while a prompt fills long with two or more requests admitted
(`PROVIDERONE_GEMMA_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH` overrides the width), and DFlash-versus-serial costs from each
round's own GPU time. DFlash rounds of eight or more requests verify at most 2 rows per request (narrower rounds keep
`--draft-rows`; `PROVIDERONE_GEMMA_EXPERIMENT_DRAFT_ROWS` overrides the rows by batch width): decode +3.4%, C32 16K
+6.5%, C1 and prefill unchanged, no cell slower, replies identical (G9D, 10-cell `--parallel 32` matrix).
`--kv-dtype` selects the full-attention KV format (K and V alike): `bf16` keeps FP16 caches (the CLI default,
10,752 B/token/rank), `rotorquant8-norm` stores RotorQuant Q8 (5,792 B/token: 16 instead of 8 full 262,144-token
streams fit; the Compose default) and `rotorquant-iso64-norm4-h64` Q4 (3,232 B/token). Sliding-window rings stay
FP16. Q8 measured no NLL loss beyond noise and is 0-16% slower than FP16 (most at 64K); see
[concurrent serving](gemma4-sm70-concurrency.md#memory).
`--vision` accepts images and videos (`image_url`/`video_url` data URLs; `--vision-urls` is refused, as on the
single-GPU lane) with the Gemma processor's standard preprocessing: an image is at most 280 soft tokens (2,520
16-pixel patches), a video frame 70, a request at most 4 images across its history unless `--vision-max-images` /
`--vision-image-tokens` raise it, and 2 videos. The serving image needs torchvision (and PyAV for video): build the
media layer of [`deploy/v100/Dockerfile.media`](../../deploy/v100/Dockerfile.media) on the source SDK first (the production image
`fab3d03f` is the application wheel on `b6c3cbac` plus that layer, built from the current producer files: media
build receipts from older producer files are refused). Startup refuses `--vision` with
`--prefill-rows` below 280 (an image block is attended in one prompt chunk).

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

The [2026-11-15 throughput checkpoint](gemma4-sm70-throughput-20261115.md)
records exact prompt-kernel and streaming-parser optimizations, matched HTTP
measurements and their source/validation limits. Its five-row follow-up also
specializes native target and drafter projections without changing arithmetic
or the five-row default. It adds no serving flag or
numerical-profile change; full native-context qualification remains pending.

### From `gemma-4-26b-modelopt.md`: ModelOpt deployment and candidates of 2026-11-01

`gemma4-26b-a4b-tf` served port `8888` using
[llmfan46/gemma-4-26B-A4B-it-qat-q4_0-uncensored-heretic-NVFP4](https://huggingface.co/llmfan46/gemma-4-26B-A4B-it-qat-q4_0-uncensored-heretic-NVFP4),
revision `a9e81e26ed81f541ec1d7314e72c61237a24566f`.
It runs alone, without a drafter, at the explicitly configured **131,072-token**
window, with BF16 KV and native image/video input. Client IDs `gemma4-26b-a4b`,
`gemma4-26b`, `gemma4-e4b` and `gemma4-e2b` all resolve to this service.
The preceding E4B container and image remain stopped and preserved for rollback;
unrelated services were not replaced.

The immutable production image is
`sha256:1d53fa836eb9e98c0c6dc04a2ba9e7295cab0f9a035fe0c4be14a587309ebe29`,
with source UID
`2f9d0c1ef280377b0976dcc3e23dbb6c20cb078247e99de6d94d14f194099948`.
It contains the installed application and owned allocator adapter, with no
serving source overlay or installed vendor patch. Source capture includes
uncommitted integration work; a Git commit alone is not its source identity.
The actual CUDA allocator ceiling is 40 GiB. Keep the protected bootstrap,
ordinary capacity admission and host reserve active.

Both shards (18,788,485,588 bytes total) matched their pinned publisher SHA256.
All 11,520 FP8 block-scale tensors, 23,040 FP32 calibration globals and 953 BF16
exception tensors passed the payload checks. CPU processor preparation matched
native image/video inputs and both thinking settings. Six actual GPU vision
feature comparisons matched native outputs bitwise.

The installed candidate passed 14 sequential API checks covering normal text,
thinking on/off, context recall and cached replay, tokenization, SSE, strict
schema output, tools, Responses history, image/video execution, unsupported
audio and cancellation/recovery. A separate configured-window capacity exercise
completed 131,056 prompt tokens plus 16 output tokens with EOS ignored. This
proves execution capacity, not retrieval quality or real-EOS output quality.
A nonstream disconnect check observed a request accepted/running before output,
then a server cancellation-counter increment, idle state and a reply of `4` to
a recovery request. Those observations alone do not prove a GPU chunk executed
before disconnect or independently establish physical CUDA retirement.
Post-cutover checks passed all four aliases, ordinary chat/EOS/no-draft behavior,
Responses and healthy idle state.

Native checkpoint metadata allows 262,144 tokens. An earlier raw-attention
262,128-plus-16 capacity request did not finish within the 600-second HTTP
inactivity timeout and the candidate was subsequently stopped cleanly. That
larger window is **not qualified or deployed**; improving its prefill remains
ongoing. This initial cutover preserves the preceding production window.

Earlier controlled 64-token greedy checks at a different, 262,144-token
configured context observed approximately 33–38 output tokens/s. They are
limited diagnostic measurements, not production throughput guarantees or a
universal fastest-model claim. The prepared-global-KV prompt candidate remains
**disabled and unselected**: 63 GPU operator checks and 144 full-model
output/logit comparisons were exact, and long-prompt TTFT improved, but the
highest-priority decode comparison remained inconclusive. Production uses the
raw-attention path.

B01 pairs equal-width BF16 local K/V and shared gate/up projections using the
existing B16 pair operators, original weights and arithmetic. It passed 23 CPU
checks, four actual GPU checks and 128 exact whole-Engine output comparisons.
A four-process screen at the configured 131,072-token window covered greedy
and seeded temperature-1/top-k64/top-p0.95 requests. All eight decode point
estimates improved by 0.458–1.649%; only the short-code production-like setting
had a conditional throughput-ratio interval above one: ratio 1.004576,
interval [1.000053133, 1.009119458]. The other seven remained inconclusive.
This limited screen establishes neither equivalence nor inferiority; B01
remains **unselected** and has not changed production image `1d53fa83`.
The [screen receipt](../../deploy/gb10/history/receipts/gemma26b-b16-pair-screen-20261101.json)
retains per-process medians, image/source identities and marginal 95% paired-log
Student-t intervals with only two process pairs (one degree of freedom).
The three cycles within a process are correlated; these conditional intervals
are not simultaneous confidence or a general performance guarantee.

The separate **unconnected** Sym8 prototype (`providerone.bf16.sym8.v1`)
passed 20 installed CPU checks, its owned native build, and four actual GPU
checks. These covered full original-head CPU bit reconstruction, direct BF16
GEMV at rows 1–8 against the independent raw B16 operator, raw/packed row lookup,
and changed-input/ID CUDA graph replay. The actual tied head occupies
830,472,192 logical packed bytes versus 1,476,395,008 original BF16 bytes, with
zero raw-fallback groups. This is format/operator evidence, not a serving,
allocator-residency or tokens/s improvement. The
[qualification receipt](../../deploy/gb10/history/receipts/gemma26b-sym8-qualification-20261101.json)
records the source/image, seeded inputs and validation results.

Sym8 retains exact BF16 words through an eight-magnitude palette, packed
indices and versioned metadata; ineligible groups retain original raw words.
Its fields must remain immutable and owned through stream retirement and the
entire lifetime of a captured graph and every future replay. Transfer status
retains owners on failure; invalid device IDs/metadata are process-fatal,
not clamped or retried. Separate fresh-worker probes produced the required
`CUDA_ERROR_ASSERT` failures. The subsequent installed integration passed four warmups and eight whole-Engine
text comparisons exactly, plus phased image, cancellation and cache checks.
The table saved 645,922,816 logical bytes; measured peak allocated memory fell
by 626,524,160 bytes. Observed decode was 1.03–2.87% slower, not faster, in a
limited process comparison. The owner accepted this small measured tradeoff for
head-memory savings and requested lossless heads for both drafter evaluations
and final deployment. This is not blanket acceptance of larger regressions.
The [integration receipt](../../deploy/gb10/history/receipts/gemma26b-sym8-integration-20261101.json)
retains image/source identities, conditions and comparison limits.

The source CLI now exposes `--lossless-head` for Gemma ModelOpt MoE CUDA
(default off). It supplies one packed table for embedding and projection while
preserving separate scaling and softcap; no `.weight` facade or decoded GPU
mirror is created. Header admission uses generic valid-format bounds, not the
measured all-compressed size. CPU raw/encoded preparation owners are charged;
unsafe nested transfer prevents outer retirement retries. The R16 primitive
gates passed; full speculative execution remains a separate gate. This prepares
runtime storage without modifying or quantizing the checkpoint. The production image remains
unchanged until the replacement is qualified.

The latest installed SDK capture is source UID `4bf0ba0a…` (runtime `b2a…`,
verification `fd7…`): 474 CPU checks passed in 5.64 seconds without CUDA
initialization. This is installed source/API evidence, separate from actual
model and optional-candidate gates below.

A separate source increment permits explicit BF16 z-lab DFlash opt-in for the
ModelOpt target after complete companion metadata, matching dimensions/taps and
normal admission. The existing five-layer decoder, six target layer outputs,
committed append/cache snapshots and actual-q verification are reused. No
companion is selected automatically, and the standalone production command
above is unchanged. FP8 proposal copies with a lossless target head remain
a separate prototype: the existing FP8 backend builds a private proposal head
from bounded, unscaled Sym8 lookup chunks using the existing quantizer. Original
target storage/probabilities remain unchanged; no full decoded GPU main-head
mirror is retained. New chunk owners and the intentional FP8 proposal copy are
charged. Two actual GPU tests passed on the new `4bf0ba0a…` SDK in 62.80 seconds
(82.146 seconds including the outer worker): FP8 payload/scales, FP32 logits
for rows 1–16 and raw lookup matched the original BF16-source reference bitwise.
Operator peak allocated memory was 4.733 GB; this is not whole-model residency
or a throughput result. Actual model-q cache/replay and performance gates
remain pending; BF16 remains the baseline. Lossless target verification is
explicitly bounded to 16 rows.

Baseline `04f9…` completed 128 actual target row-law comparisons, including
64k history: widths 1–16 in eager and graph modes matched the serial oracle
for hidden/logits, six taps, logical KV/state and complete selected probability
bytes. Rejection rollback, complete drafter cache/replay and fair 64k
end-to-end comparisons remain separate pending gates. No draft performance or
quality claim follows from removing the previous startup restriction.

Sparkulator is selected separately by its native assistant metadata. It retains
its own trained BF16 assistant table/head and exactly decoded CT INT4 baseline
projections, rather than borrowing the main table. The engine supplies scaled
main embeddings and accepted final normalized hidden rows, binds the actual
main state after allocation, and suppresses unused target tap collection.
Admission includes live derived donor KV, hidden-only snapshots and conservative
native SDPA repeat/FP32 workspace. A recorded cold-64k native-head oracle passed
108 bitwise stage comparisons
(pre-projection, native hidden/logits and post-projection), with proposal-prefix
IDs matching at counts 2/4/6/15. This does not establish live bridge/history,
restore/cache or media behavior; those and the fair 64k comparison remain
pending. No configured window is reduced merely to make the baseline fit;
resource refusal is recorded.

Video execution is not blanket semantic-quality qualification. Directed
red-object/rightward-motion and fixed-blue-object questions passed; a generic
caption was inaccurate, and a thinking-on diagnostic exhausted its 768-token
budget without a final answer. These limits remain recorded.

Two additional source prototypes remain default off. `--spark-global-gqa`
selects only the global Spark attention wrapper, with actual ModelOpt26B target
geometry and an explicit context no greater than 131,072; other heads/pairs are
refused before weights. The selected profile charges its separate bounded
workspace while the native default retains its full MATH repeat/upcast bound
(16 GiB at 131k plus the declared small owners). Forced efficient-SDPA provider
checks at 64k and 131k passed all 16 bitwise observations. The new `4bf0ba0a…`
SDK's recorded-64k whole-head GQA gate passed 108 bitwise field comparisons in
20.134 seconds. A subsequent Engine startup refused before weights because the
planner probed beyond the selected 131k profile. The source correction bounds
that search without changing the model native window or workspace formula;
installed verification is pending. Live Engine/cache/media, actual-q and model-performance gates
remain pending.

`--spark-sampled-q` selects the existing recurrent proposal sampler, with
verification width at most 16. It uses proposal temperature factor 1 and caps
q top-k at 256 (or the smaller positive target top-k), without changing target
p or its original sampling identity. Admission adds one-step effective-sampler
workspace and immutable q probabilities/IDs/headers beside target extraction;
no phase-reuse credit is assumed. Greedy requests retain the native delta-q
path. Actual cache/replay, law and end-to-end performance gates remain pending;
neither source option changes current production.

The earlier AEON dense 31B attempt is not the current deployment target. Its
publisher checkpoint contained a nonfinite scale; no NaN repair or weight-block
scrubbing was enabled. See the [historical 31B investigation](../recipes/gemma-4-31b.md)
and [preserved E4B rollback deployment](../recipes/gemma-4-e4b.md).

### From `gemma-4-26b-modelopt.md`: first AEON deployment, 2026-11-02 and 2026-11-03

The 2026-11-02 replacement is `AEON-7/Gemma-4-26B-A4B-it-Uncensored-NVFP4`,
with the same z-lab DFlash companion. Its pinned headers use the existing CT
NVFP4 layout, original BF16 tied embedding/head, routers and vision tower;
attention and shared MLP projections use calibrated CT NVFP4 rather than the
ModelOpt checkpoint's BF16 exceptions. Native context remains 262,144. Actual
publisher generation EOS IDs are `[1, 106, 50]`; the card's historical extra
channel-stop workaround is not applied.

The AEON baseline uses its original exact BF16 tied embedding/output head;
`--lossless-head` remains a ModelOpt-only option. Actual AEON preparation rejected
the Sym8 24-bit raw-pool limit. Even without that limit its fallback count proves
at least 408 MiB expansion over the native table, so the CT codec extension was
withdrawn and its failure evidence retained. This Sym8 result is distinct from
the subsequently qualified lossless Delta4 path below.
DFlash retains its raw embedding callback and one target softcap. The model's
actual publisher EOS IDs are retained without the card's extra channel-stop
workaround. Loader retirement improvements preserve pending native owners on
unknown CUDA failure and report primary failures without a cleanup retry.

Native `providerone serve ... --delta4-head` now enables the existing CT-only
lossless Delta4 tied table at fixed reuse16 (default off). Keep the same model,
`--drafter-bits 8 --draft-rows 5 --context 131072 --vision` and owned Google
template arguments; append only `--delta4-head` to activate the table. The flag
is not supported by ModelOpt/dense Gemma or MLX and conflicts with the separate
ModelOpt Sym8 `--lossless-head`. It does not enable persistent caches, shared
prompt/trig tables, DFlash graphs or clipping. The owner accepted the observed
2-4% decode versus CPU-peak/startup tradeoff and requested deployment; independent
confirmation was not a cutover prerequisite. Production now runs this native
CLI selection in container `d1436c99`, image `98f6b664`, source UID `eecb4bbf`,
source commit `93ab8ba2`. These image/source identities precede this docs-only
update; runtime/test bytes remain unchanged. `production-current` points to
`deploy-delta4-cli-20261103-v1`; old container `099563af`/image `8da9dff3` and
its volumes remain stopped for rollback. No confirmed shipping-image speed gain
or global fastest/exhaustion claim follows from the earlier 07d/f9 pilot.

The new capture passed 408 source and 214 installed CPU checks, 14 probe controls and
actual typed Delta4/R16/load/drain verification. Ordinary native CLI shadow
testing passed 16 individual API/media checks, 14 directed regressions and strong
observed-active decode/prefill cancellation and recovery. Its original weak
short-SSE counter assertion remains failed/incomplete, so the overall API packet
is not labeled fully passed. Post-cutover 14 directed tools/bias/reasoning and
exact plain/SSE math checks passed. Both speech services remain healthy.

This checkpoint's full payload matched its publisher SHA, and the actual header
inventory passed CT/vision validation. The preceding 2026-11-02 deployment used
image `8da9dff3…`, source UID `6f3e809f…`. Current `98f6b664` serves port `8888`
with BF16 KV, the configured 131,072-token
window and private FP8 DFlash at depth four. The deployment explicitly binds the
owned Google template `gemma4-chat-template-google-4d7ae498.jinja`; its SHA256 is
`ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4`.
The native AEON template and checkpoint remain unchanged. This override preserves
the existing OpenAI tool-history and current-turn reasoning replay contract.

The following checks retain the preceding 8da9/6f3 capture's scope, separate from
the current Delta4 cutover above. Installed-source checks passed 2,356 CPU cases with five MLX skips and twelve
explicit off-target SM70 deselections. The actual candidate passed text, SSE,
tools, structured output, thinking controls, image/video execution, Responses,
greedy serial/speculative equality and sampled cache replay. Four consumed
production alias generations and an observed-running nonstream cancellation,
counter/idle/recovery check passed after cutover. A synthetic ignore-EOS request
completed 131,056 prompt tokens plus sixteen outputs in 142.93 seconds; this is
capacity evidence, not retrieval quality or representative throughput. The short
SSE cancellation diagnostic completed generation before cancellation-counter
publication and remains inconclusive. The independent installed-image target-row
probe passed all seventy eager/graph versus serial comparisons at widths one
through five, with prefixes spanning the 1,024-token main window and 2,048-token
drafter window. Hidden states, logits, taps, logical KV and selected probability
bytes matched. Five bounded greedy/sample/cache requests also passed for the
actual private FP8 drafter at depth four; this is not a performance comparison.

Fourteen directed production regressions passed for native channel-close token
101 after backticks, plain/SSE identity, never-opened thought content with plain,
tool and strict-schema requests, active logit bias/cache restoration, and strict
or ordinary required tools. The tools/backtick fixture needed 839 generated
tokens before its natural close: its legacy 700-token run remains recorded as
budget-limited, while the same assertions passed in the normal 4,096-token reply
envelope. No server thinking setting or checkpoint was changed to force a close.

The [operational receipt](../../deploy/gb10/history/receipts/deployment-gemma4-aeon26b-20261102.json)
records exact images, source/configuration identities, checks and remaining
limits. The prior ModelOpt container, image, model and cache remain stopped and
preserved for rollback. Earlier results above retain their original checkpoint
and image scope; native 262,144-token execution and general media quality are not
qualified by this replacement.

### From `gemma-4-e4b.md`

Previously, `gemma4-e4b-tf` served port `8888` using the 1,024-sample mixed NVFP4/BF16 E4B
export and the original BF16 Google assistant. Three proposals/four verification
rows are the balanced deployment setting. BF16 KV, one request lane, the native
131,072-token context and image/video/audio input remain enabled. Thinking is
fixed on by the checkpoint. Both previous client IDs, `gemma4-26b` and
`gemma4-e2b`, remain aliases. This is a deployed setting, not a universal
performance winner; further optimization continues.

The canonical derived model is
`/models/local/gemma4-e4b-deckard-v2-strong-nvfp4-nlh1024-v3`, mounted read-only
as `/models/e4b`. It was moved atomically without recopying or changing file
inodes, sizes or bytes; the original BF16 source remains separate. Its manifest
SHA256 is `7ba166232ab502830beed25fccd255c4975aa6dc767c20a792367dde20effdb6`.
Image
`sha256:2326daf164b0cf0598dcbdde987f07bd499dc1206cec61d0568aa3a76bb78927`
contains the complete installed wheel and an owned allocator adapter. Exact
source UID and adapter hash are in the
[deployment record](../../deploy/gb10/history/receipts/deployment-gemma4-e4b-20261101.json).
The source capture includes uncommitted integration code, so commit `d0ad6c24`
alone does not reproduce it. P01 scalar preparation was archived/reverted
before capture and is not part of this deployment. No serving source overlay or
installed vendor patch is used.

Retain the protected CUDA bootstrap and baked allocator adapter; invoking raw
Python bypasses their contracts. The configured Torch CUDA ceiling is 32 GiB,
the CPU cgroup is 20 GiB with no extra swap, and the normal host reserve is
16 GiB. Ordinary admission remains active; no blanket 76 GiB free-memory
requirement is imposed. Actual installed-candidate execution consumed 131,056
prompt tokens plus 16 generated tokens with 13 drafted and 10 accepted proposals,
while E2B was still running. Minimum observed host availability was 25.09 GiB.
EOS was ignored only for that capacity exercise; this is neither retrieval
quality nor a throughput benchmark.

Installed API checks passed schema output, tools, Responses, SSE, tokenization,
cancellation/recovery and explicit thinking-off HTTP 400. Image/audio/video
requests executed and serial/drafted reply hashes matched. The video fixture
answered the motion question incorrectly: parity and pipeline completion do
not establish video quality. Post-cutover health and a legacy-alias request
returning `4` passed. The old `gemma4-e2b-tf` container, image, cache and launch
configuration are stopped and preserved for rollback. Other services were not
changed. Broader quality acceptance and optimization are ongoing.

These two heads are distinct architectures; neither is DFlash or an E2B DFlash2
companion. The native assistant uses the pinned HF implementation and the
verifier's committed hidden/shared-KV state. EAGLE3 consumes three auxiliary
states (embedding-inclusive indices 2/21/39, decoder blocks 1/20/38), uses its
own full embedding and reduced 32K head, and maps draft IDs into target IDs
using the checkpoint's `draft_id + d2t[draft_id]` offsets. Its `t2d` tensor is a
membership mask. The EAGLE checkpoint does not declare a weight license; these
notes do not grant redistribution rights. Model files remain external to the
source tree.

This snapshot ships no `generation_config.json`. Omitted API sampling controls
therefore retain the application's greedy defaults. Benchmark preparation with
`--generation-policy hf-defaults` records the pinned library's conditional
sampling settings in the explicit `sampled_hf_defaults` region. Those values are
an experiment configuration, not a publisher recommendation or a change to
omitted API settings. Use thinking on for that checkpoint.

HF 5.17 emitted a Mistral-regex warning because the tokenizer metadata lacks a
root `transformers_version`, triggering its heuristic. The complete tokenizer's
structural identity with the official Gemma4 base was verified; the warning was
dispositioned as a false positive. No regex, tokenizer or checkpoint mutation
was applied in response.

The original source checkpoint has 2,130 BF16 tensors; this paragraph describes
that source, not the mixed-precision deployed artifact. Actual metadata and header checks confirmed
complete audio and vision towers, the audio projector from 1536 encoder features
to text width 2560, and the vision projector from 768 to 2560. Native processor
checks passed 38 cases with no skips against the actual checkpoint metadata.

Managed source-mounted GB10 checks through the protected SDK passed short
native-model logits, verification widths and cache replay. The native Google
assistant separately passed native proposal/shared-KV/hidden comparisons at
prompt lengths 511/512/513, serial/drafted 64-token identity and sampled cache
replay. EAGLE3 actual-weight GPU qualification and comparative performance are
still pending; CPU contract checks alone do not establish either result.

Selected image/audio/video fixtures completed through the protected managed
source-overlay runtime. Image and audio output IDs matched native HF generation;
the image answer identified the correct shapes and positions, while ASR had
transcription errors. Video final answers differed: the adapter identified the
known motion on this fixture, while the native batched reference did not. The
adapter's reasoning also invented an overlap absent from the fixture. These
observations establish neither general quality superiority nor numerical
identity between different encoder batching shapes. Cold/cache replay IDs agreed.
No incidental token rate is presented as an optimization winner.

Those earlier results were source-mounted/overlay checks, not installed-wheel
or live-service qualification. The subsequent installed checks and retained
limitations are recorded in the deployment section above. Preserve the
protected CUDA entrypoint/provider checks and the E2B rollback artifacts.

`providerone quantize plan ./original-e4b-bf16` prints the versioned, local
header-only NVFP4 plan. Its initial quality recipe retains the embedding tables,
multimodal components, norms, output head and KV at their existing precision.
The assistant plan initially selects only 22 ordinary projections; its custom
ordered vocabulary head remains BF16. These are explicit mixed-precision plans,
not uniform four-bit exports. FP8 component alternatives require their own
calibration, packed-consumer and quality gates.

The same dense CUDA engine accepts a complete local E4B export with
`quant_method=modelopt`, `quant_algo=NVFP4`, native static W4A4 calibration,
all 258 active text attention/MLP projections packed, and the schema1
`providerone_quantization_manifest.json`. All exported tensor and consumed
metadata hashes are checked by the existing dense loader before publication.
The 54 unused shared-tail tensors must follow the manifest's explicit omitted
or retained-original-BF16 policy. Embeddings, PLE, tied head, media encoders and
projectors, learned norms, RoPE and KV retain the original BF16/native contract.
FP8 projection/table variants and transformed/quantized-KV exports are refused.
Packed preparation is restricted to the original E4B vision/audio allocation
profile. It checks the complete native META topology against headers, then
binds actual checkpoint payloads into the parameter skeleton without a full
CPU BF16 parameter or tied-head mirror. Nonpersistent native buffers use real
native initialization; META values are never used as semantic model data.

Use `--precision checkpoint`; this path does not support BF16 projection
arithmetic overrides or whole-weight dequantization. It shares the original
single-lane engine, native processor/template, assistant interface and prefix
lifetime. A target `native_reference()` context preserves the packed weights
while using native HF attention/norm routing; it is not a BF16-weight oracle.

The installed deployment above passed bounded speculative-law, capacity and
API checks; these do not establish every workload's quality or a performance
winner. Header capacity estimates include prepared packed buffers, simultaneous
packing and validation owners, bounded read/metadata scratch, and real native
nonpersistent buffers. The current META loader allocates no full CPU parameter
or tied-head placeholder. These bounds grant no allocator-reuse credit;
allocator/driver/runtime overhead still requires live host/CUDA admission and
the configured allocation ceiling. Dated deployment results above retain their
original image and loading-evidence scope.

### From `gemma-4-31b.md`

Target: [AEON standard 31B NVFP4](https://huggingface.co/AEON-7/Gemma-4-31B-it-DECKARD-HERETIC-Uncensored-NVFP4)
at revision `c9f11f3cbeb8efc93d5afcb5dc1b33abee1f09ba`.
The profile has 60 layers, hidden size 5,376, intermediate size 21,504,
32 query heads, 16 local and four global KV heads, head dimensions 256/512,
and a 1,024-token sliding window. Global attention uses raw K for V, with
separate normalization. There is no PLE or shared KV. Native context is
262,144 tokens. The native vision encoder has width 1,152 and 27 layers;
visual attention blocks are bidirectional. The model has no audio encoder.
This deployment uses the main model alone, with drafting disabled.

Source reuses the dense engine, public HF model/mask/RoPE components and packed
projection operators. Publisher identities, complete headers, streamed payloads,
AWQ input scaling and native buffer initialization remain checked. META model
construction avoids allocating a full BF16 parameter mirror.

The broad CPU integration gate passed 1,331 checks with 39 optional/backend skips.
The final publisher-authority correction passed 62 focused checks, and the
MATH-SDPA allocation-bound correction passed 111. Pinned HF 5.17 constructor
warnings about removal of the `device` argument in 5.18 remain visible.
The first installed-image GPU load rejected a nonfinite FP8 scale in
`model.language_model.layers.10.mlp.down_proj.weight_scale`. The file matches
the pinned publisher SHA256. The publisher's patched loader zeros NaN scale
bytes, discarding the corresponding 16-weight blocks. That workaround is not
enabled here, and its quality impact has not been established. Full loading,
numerical correctness, quality, media, capacity and installed HTTP qualification
remain blocked or pending. The candidate retired without OOM; production
remains healthy at its existing 131,072-token context.

Use a new whole-wheel image containing this source. Bind `/models/hf` read-only
and a separate writable kernel cache. The initial test uses a 40 GiB Torch
allocator ceiling, matching `PROVIDERONE_CUDA_MEMORY_LIMIT_GB=40`, with normal
capacity admission and `PROVIDERONE_MEMORY_RESERVE_GIB=16`. The estimate for its
8,192-token serving owners is about 30.09 GiB; actual runtime use remains to be
measured. The serving process uses the existing sealed SDK.

The 8,192-token diagnostic does not qualify the requested 131,072-token
production context. Longer contexts require actual capacity evidence, including
growing KV, retained prefix snapshots and prompt-attention workspace. Native
262,144-token metadata is retained. Existing E4B production and rollback artifacts
remain available during validation. No 31B performance winner is claimed.

### From `gemma-4-e2b.md`

The shared native CUDA adapter also has an E4B integration candidate for the
original BF16 42-layer, width-2560, two-KV-head profile. E2B's DFlash2 model is
incompatible with that decoder. E4B companion research and separate full-model
qualification are ongoing; the deployed E2B results below do not qualify E4B.

This integration reads the complete original BF16 Gemma 4 E2B conditional
generation checkpoint. It uses the native Transformers 5.17 model, including
per-layer embeddings, shared KV, clipped projections, vision and audio encoders.
The 26B MoE implementation and companion are separate architectures.

The [E4B deployment](../recipes/gemma-4-e4b.md) replaced this service on 2026-11-01; the
container, image and cache were stopped and preserved for rollback. At its
deployment, the GB10 service `gemma4-e2b-tf` served port `8888` and retained the API model alias
`gemma4-26b` for existing clients. The loaded weights are the E2B pair above.
The baseline uses BF16 target weights, BF16 KV and a BF16 DFlash2 companion with
eight verification rows (seven proposals), one request lane, the native
131,072-token context and this checkpoint's unchanged chat template. Image,
timestamped video and audio input are enabled; output is text.

The installed immutable runtime passed **1,423 CPU checks** with **50 documented
skips**, followed by **38 native processor checks with no skips**. The latter
exercise the 17 opt-in processor cases omitted in the earlier CPU run. All
**23 HTTP/Harness checks** passed, including stored audio/video, thinking,
tools/schema, SSE and cancellation. Production readiness and the retained alias
passed four additional checks.

Managed source-mounted execution through the same protected SDK passed complete
target/companion loading, exact target logits at verification widths 1–8,
greedy identity and seeded cache replay. It also exercised the native context
with 131,040 prompt tokens plus 32 generated continuation tokens in serial and
drafted greedy calls and sampled new/replay calls. EOS stopping was disabled
for this capacity diagnostic. A separate teacher-forced comparison of the first
eight generated IDs found hidden states, logits and all four draft taps identical
at verification widths one and eight. That native-context test preceded the
wheel build and used a source mount: it is **not** an installed-wheel 131K test.
The installed package's source identity supports carrying the result within
that recorded scope. This capacity diagnostic does not prove long-context
retrieval quality or performance. Earlier bare-entrypoint GPU runs are debugging
evidence only. See the [validation record](gemma4-e2b-validation.md) for immutable
identities and the distinction between these checks.

Comparative prefill/decode performance selection remains pending. BF16/eight-row
settings are a validated correctness baseline, not a measured optimum. The
explicit FP8 companion candidate remains outside this baseline. Historical 26B
results do not establish E2B throughput.

## Gemma text moved from the component pages, 2026-12-25

The pages named below held these notes until 2026-12-25. They are unchanged, so "current", "now", "production" and "open" mean the day of writing,
and "above" and "below" refer to the old page. For what is true today, read the [shared-prefix cache](../components/gemma-shared-prefix-cache.md)
and the [kernel contracts](../components/cuda-kernel-contracts.md#gemma-private-copies-of-the-drafters-head).

### From `gemma-shared-prefix-cache.md`

Reviewed 10 November 2026: [vLLM prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/)
provides the shared-block and contextual identity reference;
[vLLM hybrid cache manager](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/)
identifies distinct full/sliding-window residency requirements;
[SGLang radix cache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py)
is a structural comparison candidate. These are architectural references, not
proof that the current ProviderOne kernels support their layouts unchanged.

The six affected utility/test files passed 118 source CPU controls in the owned
AMD64 source-unit image `11c89e2c` with zero skips, after final fixture cleanup.
A dedicated review found no component blocker. These controls exercise the
maintenance protocol through doubles; installed/native cache implementation and
full-model qualification remain pending. The exact command, six file hashes and
full log are retained in the remote task artifact `maintenance-tools-cpu.json`
and `maintenance-tools-cpu.log` under `audit-artifacts/gemma-shared-prefix-design-v1`.

Six source CPU cases passed with explicit canonical module origins, checking
unique BF16/FP32 words, ring wrap, interior offsets, source detachment, guard
regions, fixed addresses, byte counts, invalid frontiers and partial-copy failure.
Dedicated component review is clear. The first attempt loaded old installed
classes before pytest configured the source path; its six failures remain in
`state-ranges-cpu-v1.log` and are excluded. The corrected source run and three
file hashes are in `state-ranges-cpu-v2.json`; the frozen source packet is
`state-range-component-v1/hold-v1.json`. These are source transport checks, not
GPU/full-model/archive coverage or permission to publish an incomplete restore.

#### Shared index checkpoint

The Torch-free shared-prefix index is implemented with immutable, shared payload
spans, arbitrary interior cuts, independently resident required groups and
explicit read/write/temporary leases. Token and media identity determine the
prefix; actual group coverage determines the reusable cut. Capacity is byte
credit, including index/lease metadata, with no prompt-entry ceiling. Eviction
uses dependent-prefix work plus aging; freed bytes are a tie-break, not a
work-per-byte ratio. Component history is bounded to 32 events.

Actual CPython 3.12 container controls passed 26 tests plus 13 subtests with no
Torch import, alongside Ruff and syntax checks. Dedicated review's writer
registration, borrowed-planning and cleanup-bookkeeping failure findings were
remediated with preserved reproducers. The final unused helper and duplicate
public count were removed. The last removal is independently AST-equivalent;
its final hold is `cf6c7616` and source SHA starts `d4301c9d`. These controls prove
only the source index/ownership contracts; GPU copies, application integration,
physical resources, full-model quality and serving performance remain open.

#### Byte admission and endpoint-retention successor

An integrated 40K retention control exposed that all KV groups could remain
resident while the final hidden row was evicted. The preserved 73-pass/2-failure
run was remedied by valuing complete-prefix availability for that component.
The exact original byte allowance and strict 40,000-token endpoint assertions
remain unchanged. The new policy is
`complete-prefix-availability-aging-bytes-tiebreak-v2`; it is an availability
proxy with aging and a bytes tie-break, not measured marginal recompute time.
The full 75-case Engine/archive cohort then passed without skips.

Explicit archive byte credit now replaces the old allowance exactly once in
capacity planning. None retains the existing default algebra; zero disables.
An explicit allowance pins the requested or native context rather than silently
shortening it to fit. Core, capacity and Engine preflight share the same minimum
constructible index-budget check, before Torch/header effects for explicit
invalid credit. All 78 source CPU tests plus 22 subtests passed in CPython 3.12;
review verified unchanged workspace/math and the original constructor boundary.
Eleven style diagnostics in an unmodified old test helper are baseline-proven;
there are no new static findings. These are source admission/retention gates,
not installed-image, GPU/model, physical capacity or performance qualification.

#### Integrated production-backed source checkpoint, 11 November 2026

The immutable production-backed source ran in the existing owned ARM64 SDK
verification image with Transformers 5.17, qualified Torch and the exact FD addon:
512 tests passed, five optional OpenAI client-SDK cases were skipped because that
client is absent, and no tests failed. All four required xgrammar cases and five
qualified-Torch GQA cases executed successfully. SDK, source, installed-origin
and NoCUDA guards passed; the CPU container retired without OOM. The optional
Python client pairing remains explicitly unqualified, not counted as a pass.

#### Installed and actual CUDA transport checkpoints, 11 November 2026

The production-backed assembly was built as a genuine offline application wheel
with the existing qualified SDK and native inputs. Runtime image `bcb8d744` and
verification image `9bf137ec` contain the unchanged `e9701a8f` application source.
The wheel SHA256 is
`3faf3210d701931b1d583d674baf3bd6570b80dbb5c0c88d99bbb0df731214c3`.
Installed-origin controls passed 644 tests with five explicitly unavailable
optional OpenAI client-SDK cases skipped. All four required xgrammar cases and
five qualified-Torch GQA cases passed. Exact 783-member application, FD, SDK,
source and NoCUDA guards passed before and after execution. The installed
production tokenizer configuration also qualified the incremental encoder.
A first fixture-only collection failure remains preserved; adding its exact
read-only tool dependencies changed neither package nor assertions.

Twelve actual GB10 SM121 controls then passed against the installed candidate:
interior and wrapped paired state rows, fixed graph addresses and replay,
delayed-event pins, partial-copy failure retention, and native-262144 tail
transport. No checkpoint or model was loaded. All source/origin/resource guards
and retirement checks passed, with zero skips, no OOM and final allocator usage
zero. Observed maximum allocated/reserved bytes were 154941952/167772160 under
the separate 2 GiB allocator allowance; these observations are not physical
worst-case or full-model admission bounds. Production remained running during
the successful twelve-case run.

#### Target findings and complete-frontier retention

The `15893f8a` cancellation revision passed actual GB10 decode and prefill
cancellation, consumed recovery and strict zero-obligation checks. After six
decode tokens, and after 1024 of 65536 prefill tokens, native pins, pending
batches, temporary credit and metadata owners reached zero. Cancellation alone
now retires through a real fence after the producer stops; ordinary requests do
not acquire that fence. Failed native retirement remains sticky with its pins
retained. The original failed receipt remains recoverable.

That revision completed one native-capacity cell: 262128 input tokens, `READY`,
two accepted output tokens and ordinary EOS. It took 775.02 seconds: 385.80
seconds of prefill and 388.61 seconds of publication. Publication reported no
matched prefix and recomputed all 262130 canonical rows. Only one of eight
capacity cells completed; the repeat was halted without a result, and timing
and A2 remained unrun. This is capacity evidence for that cell, not a completed
native gate or acceptable performance.

The retained cache contained about 12.59 GB and had evicted required full-history
groups while retaining later sliding-history groups. Independent physical-owner
geometry showed that the latest complete frontier required about 4.45 GB under
the unchanged 12.67 GB allowance; all historical cuts required about 63.22 GB.
The missing current frontier was therefore a dependency-retention defect, not
proof that its necessary state could not fit.

The next revision configures the actual full/window/endpoint requirements and
funds frontier descriptors and group memberships from byte credit. Soft
retention is separate from active reader pins. Pressure removes surplus first,
then relinquishes whole inactive frontiers; shared dependencies are retained
once. A provisional frontier protects data through an atomic media span without
making an interior cut reusable. Interrupted provisional frontiers yield before
valuable complete ones after real pins retire. Branch, abort, failed cleanup,
container growth and early configured-budget checks remain mandatory.

Final source controls passed 191 tests and 22 subtests. Bounded CPU controls also
preserved both the latest frontier and the original 262128-token endpoint after
separate additions of two and sixteen rows. The original endpoint has some
resident groups without soft retention: its immediate hit is verified, not a
promise against arbitrary future pressure.

Two paired valid CPU metadata comparisons measured incremental maintenance at
10.93/11.08 seconds versus optimized reconstruction at 16.10/14.73 seconds with
identical coverage, owner oracle and accounting. Final-source sanity measured
11.53 seconds. These are CPU metadata results; they do not establish GPU,
complete-serving or general performance superiority. Immutable reference modules
are test evidence, not alternate shipping modes.

The derived source is `2f63c731`; only the four held runtime files and declared
test closure change over `15893f8a`. App cancellation cleanup, all 102 native
files, SDK, checkpoint, drafter, profile, context and byte allowance remain
unchanged. The exact runtime image starts `6619cadc` and verification image
`0eda4b55`. Installed checks and a fresh full affected model sweep must qualify
this revision. Earlier core/protocol/media/cancellation passes remain bound to
their own images. Production still uses the original four-entry snapshot image.

#### Completed serving comparison and input checkpoints

Later target execution exposed two additional defects, both preserved with their
original failures. A partially matched radix label was incorrectly treated as a
fully covered ancestor, allowing the original conversation endpoint to lose its
hidden row. Requiring matched-depth ancestry restored the unchanged 945/945
conversation-reuse check after the full core pressure sequence. Structural
metadata pricing also omitted some new child dictionaries, separately rounded
insertion chains and two splits within one label. Tight public-API controls now
price those allocations before mutation; the reservation guard and byte budget
remain unchanged.

Revision `dd06c137`, runtime `f3e502b0`, completed all seven stages on candidate B
and the original-image A2 control: core, protocol, media, both cancellation
phases, fixed-output timing and native capacity. All 36 measured primary request
and output-ID tapes matched across arms; all eight native output-ID tapes also
matched. Publication reused 262128 already computed prompt rows and computed
only the two canonical output rows, rather than replaying the entire prompt.
Both private models retired with positive context closure and the original
service was restored healthy. This completes the exercised functional suite for
that revision, not performance acceptance or public promotion.

Every one of the 18 two-observation HTTP median groups was slower on B, with
ratios from 1.00738 to 1.13657. Replayed 64K Chat seed requests frequently missed
on B and took about 33 seconds, while A2 usually reused them in about two
seconds. These seed costs remain included in complete-cell results. Repeated
input hashes are labelled as replays within the timing chronology; they are not
all novel-context growth. Raw completion wire first/last-visible timestamps are
unavailable and remain null; server timing is not substituted for client wire
TTFT or token pacing. No equivalence margin or retention benefit cancels these
regional losses.

The next source increment retains actual request-input and canonical endpoints
as separately funded, soft checkpoints. Intermediate capture progress remains
replaceable. The seed input is a true token ancestor of its completed history,
but later template rendering clears thinking history; token ancestry alone does
not preserve the older window and endpoint state needed to replay that input.
Checkpoint touches use radix path and media identity, including fresh equivalent
list tapes, without duplicating owners or permanently pinning entries.

For an already complete canonical entry, publication checks metadata, performs
the existing completion fence and positive reap, retains the boundary, then
rechecks complete identity. Only that final authoritative check permits a cached
publication result without importing payload into private working state. An
entry lost during funding falls through to the existing prefill path. Fatal
cleanup and cancellation behavior remain intact.

The combined source controls cover 216 unique passing tests and 22 subtests:
215 unchanged passes from the combined run plus a targeted passing correction
to one new test's expected error wording. This is carried coverage, not a claim
that a final 216-test cohort was rerun. Final Core/Archive and Engine source holds
are immutable; installed-image and fresh paired serving checks remain required.

This release targets the fixed 12,667,846,656-byte cache and 40 GiB GPU/16 GiB
host-reserve profile. Very small manually configured budgets are unqualified:
for example, 20 MiB can pass metadata admission but cannot hold a planned
1024-row window group, which the capture caller currently misclassifies as a
fatal value error. That separate caller-classification follow-up is deferred;
this ledger makes no claim that all positive configured budgets are qualified.

The checkpoint/publication revision is source `ef30337d`, runtime `d992ac68`,
verification image `b452563c`. Its installed cohort passed 292 tests with zero
skips or failures, including the actual installed media source-contract check.
Fresh B and A2 execution then completed all seven stages per arm, including all
36 measured fixed-output cells and all eight native-capacity cells. Exact
primary inputs and output tapes matched across arms. Both timing windows used
the same prospective timing-before-native order.

All repeated 64K seed inputs on B now fully reused 65536 tokens in 1.63–2.23
seconds; the prior roughly 33-second replay misses were removed. First-seen code
and prose seeds still cost 32.96/33.36 seconds and remain in the record. However,
17 of 18 descriptive two-observation primary HTTP median groups remained slower
on B, up to a ratio of 1.15936; short T0 warm was about 0.9924. The code T1
complete-cell gain reflects an A2 replay-seed miss, not novel growth. All costs,
including new canonical output materialization, remain visible. The original
snapshot cache lacks that new output-publication contract, so this comparison
is not proof of a same-contract whole-feature winner or equivalence.

#### Public cutover

The reviewed cutover completed with runtime `d992ac68` / source `ef30337d` on
the existing public service name and port 8888. Two identical bounded arithmetic
requests returned `4` with ordinary stop; the second reused all 23 prompt tokens.
At the verified idle snapshot, pins, pending work, temporary credit and metadata
owners were settled, and charged storage was 6,326,816 bytes within the unchanged
12,667,846,656-byte allowance. Context remains 262144 with no entry ceiling.
The persistent compose file selects the qualified image/profile. The original
container remains stopped under its rollback name, and the safely rejected
first candidate remains retained. No recovery container was deleted.

### From `cuda-kernel-contracts.md`

SM70 Rotor Q4 prompt-prefix borrowing is not yet numerically qualified. A real
cold serial/MTP pair matched all 128 IDs while a cached 127 suffix first differed
at 61; no particular floating-point operator was proved responsible. The request
policy therefore denies borrowing for registered Rotor sides in both supported
SM70 profiles, without changing codec math or drafting. Serial/twin selection
applies the same qualification before `_resume`/peer request sharing. Immutable
ordered format ownership and the versioned prefix policy participate in worker
agreement. Raw/INT8 policies are preserved. This explicitly costs cached-prompt
latency; no superiority claim includes that unqualified warm-cache route.

The separate N32/two-warp candidate preserved the original N64-packed source
and passed the corrected full 30-test SM121 component suite, the paired focused
full-model quality bridge, and eight semantic comparisons across the four-process pilot. Its initial grouped-plan test-oracle
layout failure remains preserved. The exploratory four-process pilot (n=2 per
arm) had lower cached primary throughput in all six required regions in both
paired halves, with aggregate N32/N64 points −0.078% to −0.478%, and lower
cold-prefix primary points; this is not formal confidence or equivalence
proof. No N32 performance win or deployment was selected.

At the N32 closeout, source was restored to the accepted N64/four-warp runtime
and `providerone_nvfp4_experts_a4_v5` ABI; no N32 runtime path remains. The separate archived eight-warp NT2 investigation below used a newv7 ABI;
its closeout restores the accepted v5 source without changing the serving image. The 16/64-pair planner item policy, original packed banks,
SK1/BF16 Gemma math, calibration, graph owners and admission remain unchanged.
Retained baseline tests independently check grouped-order intermediate down
codes/scales, per-slot and combined BF16 words, and actual-shape Gemma GELU
replay with changed routing. Intermediate scratch uses grouped plan indices;
`members` maps these to original flattened row/slot IDs. Tests validate its
bijection and invert only this address mapping; expected values still come
from independent checkpoint linears and the CPU CT quantizer.
Post-cleanup validation passed 227 CPU checks and all 26 retained SM121 GPU
oracles without skips using accepted EECB's byte-identical 777-file runtime
inventory, not a new SDK/application build or a new full-model/P3 gain.

#### Private DFlash native-A8 head investigation: default not selected

The default-off internal `dflash_head_native_a8` Engine/DFlash/admission option
selects only a new `requant.TokenFp8Head`. It aliases the already-constructed
private FP8 head's fragment bytes and FP32 column scales through a new token
metadata descriptor. It neither mutates the old descriptor nor re-quantizes,
reorders or replaces target Delta4 bytes. Ordinary `Head`, other private linears,
accepted-KV append and `requant.KINDS` retain their original behavior/history.

The adapter calls existing `checkpoint.matmul(A8, ..., f32=True)` and returns
owning FP32 logits with one original softcap. Generic token `Fp8Linear.__call__`
uses BF16-default output, even with a supplied FP32 buffer, and is not this head
contract. Existing `quant8_token` and native FP8 lane math/ABI remain authoritative;
no kernel or calibration changes are introduced. Inputs are BF16 M1–4 rows on
the weight device; the initial Engine policy requires an actual FP8 DFlash D4
companion, hidden 2816/vocabulary262144 and SM121. Unsupported opt-ins and
DFlash-graph combinations fail explicitly; defaults and target graphs remain
unchanged. The loader prepares the checkpoint provider and device shape metadata
before ready. Untimed candidate-image qualification exercised the actual
N262144/K2816 head shape in the OFF/ON full-model bridge.

Eager admission charges M*(3K+4) activation bytes (possible BF16 normalization,
E4M3 codes and FP32 row scales), plus a bound of three simultaneous FP32
head/softcap tensors. At M4/K2816/V262144 these are 33808 and 12582912 bytes.
The head/logit arithmetic bound takes a maximum with target transient arithmetic,
not a sum: `Chains._readback` synchronously completes publication and clears its
GPU source/owners, then `Engine.generate` sets `chains=None` before target
verification. Earlier target results borrow retained graph outputs, whose
separate graph-payload admission remains charged. Quantizer allowance is added
conservatively without allocator-reuse credit. N262144 chooses splitK1, hence no
new native partial buffer. No activation cache or borrowed reusable output is
introduced; logical payload accounting is not physical allocator/VRAM evidence.
DFlash graph remains unsupported until its no-quantizer estimator and capture
ownership are separately adapted/qualified. Unknown native failures preserve
actual owners/exception frames; no profiler/fence/native retry is added.

Only proposal policy changes. Actual normalized q, filters and path-aware
penalties flow through the existing immutable `ChainPacket` and rejection/
positive-residual algorithm. Target p is unchanged for identical histories;
changed histories are not expected to have identical p. Cross-policy greedy
committed IDs must agree, but proposal acceptance, rounds and drafted work may
change even for greedy requests. Sampled IDs/q/counters are not cross-policy
equality oracles. Same-policy seed/cache/rollback reproducibility, grammar,
EOS/room and failure contracts remain required.

Use existing independent token-quantizer/product and FP32-cancellation oracles
plus targeted alias/output/softcap/readiness/admission and actual-q integration
checks. Existing empirical product envelopes are not universal error bounds;
no tolerance is weakened. CPU source/control, actual SM121 native components,
focused full-model proposal-law quality and matched complete-request P3 gates
are separate. Private source b4/image8ed/verification213 passed 407 source and
407 installed CPU checks (15 existing CUDA-only skips each) and all 35 SM121
component checks without skips. Both fresh OFF/ON processes passed three fixed
teacher/proposal cases, 12 cold/hit generation checks and targeted grammar,
penalty, EOS and cooperative-stop/recovery checks; fixed-history target teachers,
payloads and greedy committed IDs matched under the policy contracts above.
The same b4/image8ed/verification213 candidate completed a GB10 SM121 four-process
OFF–ON–ON–OFF pilot on Shared512/Delta4-R16/N64/DFlash-D4, target graphs enabled,
BF16 KV and context 131072. Each process completed six compiler warmups, 42 full
workload warmups and 42 measured 256-token requests across greedy/sampled
code64k, prose64k and native short prompts. Two same-policy comparisons and four
cross-policy greedy committed-ID comparisons passed. Private report `8b44b0ce`,
final packet `917f2aac` and closeout `f75deaa2` retain raw costs, work, cold/hit
state, both halves, startup, memory, endpoint drift and the independent D13 audit.
The inputs were AEON-7 Gemma NVFP4 revision
`90c8601b1a439497bc15d8fba9e52990b45ea0cb` and z-lab FP8 DFlash revision
`77d4202772dfe50b2396ec7bac9cfffc7b9e7057`, with CUDA allocation capped at40GiB,
CPU memory/swap20GiB and the production ten-core CPU set without a CPU quota.
Compiler preparation was untimed; production was stopped during measurement.

The broad ON default was not selected: cached sampled code/prose post-first
drained throughput had descriptive geometric-mean losses of 2.207%/4.940%,
with losses in both halves and identical
observed Torch allocation/reservation/peak maxima. Cold results and whole-request
latencies were mixed. Scoped greedy-code and sampled-short cached pilot changes
were +0.674%/+0.956% in both halves; these are not established wins and do not
offset required-region losses. There are only two fresh processes per policy;
requests/seeds are correlated, callback packets are batches and observed maxima
are not worst-case bounds. No confidence, equivalence or global-optimality claim
is made. A T0-only sampling-flag policy remains blocked on admission/readiness and
integrated regional evidence; text/length-based sampled-short routing is outside
the declared support contract. Retain those hypotheses and historical evidence.
The exact production container was restored unchanged; the internal option stays
default off, with no CLI or HTTP activation. No production speed/memory gain or
new deployment capability is claimed. Other candidates and narrow-policy checks
remain open.

#### Private DFlash W4A16 head prototype

The default-off internal Engine/DFlash/admission option `dflash_head_w4a16`
selects only the proposal vocabulary head. Other companion matrices remain
FP8, and target Delta4/lookup/vision/KV/math do not change. Existing
`SafeTensors.get(..., cpu)` returns a typed view of an OWNED full CPU byte
allocation, not mmap. The authoritative original model directory/index selects
`model.language_model.embed_tokens.weight`; BF16 dtype/shape are admitted
before model allocation. One complete CPU `nvfp4_rows` call computes ONE
tensor-wide FP32 global scale. It never re-quantizes FP8 fields or invents
activation calibration. `Fp4Linear(act=None)` uses W4A16 reconstructed BF16
MMA, with existing `Head` allocating FP32 logits and applying one softcap 30.
No kernel, quantizer, native ABI, CLI or SDK path is added.

A successful pre-CPU fence finishes preceding transformer FP8 conversion;
unknown fence/native errors escape without retry. CPU source and quantizer
temporaries retire before final code/scale upload, while CPU destination fields
stay live through upload/packing completion. Reader close preserves a primary
CPU failure; native failure frames retain actual uploaded operands.

Admission distinguishes read, CPU quantization and GPU packing phases. For
N262144/K2816, the returned CPU source is1408MiB; a valid unaligned direct read
can temporarily hold backing plus clone, bounded by2816MiB+3*4096B. CPU
quantization is2013MiB+4B, including396MiB returned fields and bounded 4096-row
FP32 temporaries. GPU packing uses the existing1111MiB bound; its final396MiB
head is subtracted once from additional staging. The existing two block-scale
copy terms (n*k/8 bytes) dominate the three packing dummy terms (3*n*k/32),
without adding another guessed full bank. UMA admission takes the maximum of
these staged lifetimes; allocator/physical peaks still require measurement.
New head logical storage396MiB versus705MiB FP8 is not a measured RAM saving.
Owning FP32 output/two softcap intermediates remain charged (12MiB atM4).

Only enabled FP8 DFlash without draft graphs/native-A8 is admitted; the original
BF16 CT/ModelOpt checkpoint head and shared existing native provider constraints
remain authoritative. Defaults omit new forwarded kwargs and plan metadata.
Target law/greedy committed IDs must remain exact. Sampled seeded coupling,
proposal quality and work may change: actual normalized new q must flow through
unchanged rejection/residual verification. Same-policy cache/seed/rollback,
grammar/EOS/cancellation and actual target-p on identical histories require
qualification. Canonical-source and installed-wheel verification each passed 430
CPU tests with 17 explicit CUDA-only skips; all 5 native cases passed, including
the two K2816 supplemental cases. The actual OFF/ON model-law gate passed:
actual normalized q and target p on each arm's own history are retained,
same-policy reproducibility/cache/rollback remains strict, and cross-policy
T0 committed IDs match. Cross-policy T1 IDs/q/work need not match.

The matched GB10 D4 screen completed OFF–ON–ON–OFF, two fresh processes per
policy, with strict two same-policy and four cross-T0 comparisons. Broad
all-request ON was initially not selected under the constrained objective:
cached T1 code and cold T1 short repeatedly regressed despite other regional
gains. The user subsequently accepted this specific disclosed overall trade
and directed promotion via `--dflash-head-w4a16`; see the [current CLI policy](gemma4-cuda-validation.md#w4a16-private-head-cli). Lower observed Torch allocated and
reserved peaks do not prove a physical-memory reduction; CPU memory/startup
costs remain charged. See [the source/image/workload pins and regional results](gemma4-cuda-validation.md#private-w4a16-head-d4-screen).
The public flag defaults off. The accepted policy is now active on
`4b15d567`/image `2dff55cd`/source `723221fd`/config `d95ecbff`, with native
CLI/header readback, NativeReady, math4 and 14 directed production checks.
The bridge passed 441 existing source plus 31 new flag checks; installed 462
and exact 777 inventory/static/diff/combined review are clear. The later full
API suite passed 16 checks and failed its cancellation-counter assertion;
aggregatefalse/exit1 remain preserved. The stream had already completed 256
tokens before the client stopped parsing, so no active abort was witnessed.
A separate thinking-enabled4096-budget witness passed with live progress 6,
running health, counter 0→1 plus idle, and consumed recovery 4. This closes only
its bounded wire/server cancellation contract; it does not rewrite the failed
full-suite result or prove physical GPU retirement/all-region superiority. The previous
Shared/FP8 service is stopped and retained for rollback, settings/speech
preserved. Returned planner estimates are not physical-memory measurements.
This docs-only status update does not change the recorded image/source. The implementation and independent oracles remain
because narrower policies and other depths are still credible
candidates; this screen establishes neither global inferiority nor exhaustion.

The subsequent current-runtime W4 depth2/3 screen passed genuine own-depth
warm q/p/work validation, all six complete processes and 15 finite semantic
checks. Neither depth is selected for broad production: repeated short-case
losses and D3 cold sampled-prose loss remain. The adjacent D3/D2 sampled-short
loss ends higher-depth exploration under the declared rule. Accepted W4D4
remains deployed; the independent depth oracles and raw regional gains remain
useful evidence. No depth selector is introduced. See [the complete screen
scope](gemma4-cuda-validation.md#w4a16-depth-2-and-3-screen).

The archived four-warp fused-up N128 CT decode/verification candidate completed
source385, installed 277/exact777, native 57 and corrected full-model parity
qualification. Its matched four-process screen did not justify selection:
five cached decode losses repeated in both halves, all six cached aggregates
were negative, and Torch memory counters were unchanged. Cold T0-prose decode
+0.347%, long-prefix prefill time improvements0.09–0.27% and startup benefits
remain evidence rather than being discarded. No global inferiority,
equivalence or noise claim follows. At that closeout, six canonical runtime files
and 26 retained independent N64 oracles were restored byte-for-byte to accepted preprototype
`c8318787`; only N128-only CPU selector controls are removed. The complete
prototype, native ABI v6, tests and failures remain in Git/build/immutable audit
captures. Production now uses the separately qualified ae8d clipping CLI image
with W4D4/N64. See [screen evidence and
limits](gemma4-cuda-validation.md#fused-expert-up-n128-candidate).

#### Archived eight-warp and row-two NT2 investigations

**Closed without selection.** Broad eight-warp N128 activation and the
row-two-only NT2 dispatch were not selected. Seven runtime files and the 26
maintained independent N64 oracles were restored byte-for-byte to accepted
`bea344`/`ae8d`/`b579`, including the v5 native ABI and the original Target/caller
signatures; only experiment-specific CPU selector controls were removed. No
eight-warp constructor policy or native path remains in canonical runtime. The
prototype sources, its 63 native tests and every regional result are retained;
see [Eight-warp and row-two NT2 candidates](gemma4-cuda-validation.md#eight-warp-and-row-two-nt2-candidates).

#### Row-two four-warp N128 investigation

**Closed without selection.** Neither the `a411`/`ba1a` nor the `e1cc`/`7c7b`
row-two four-warp policy was selected. Canonical runtime (7 files) and the
baseline expert boundary/native tests are restored exactly to accepted `8034c85`;
native ABI v5/N64 is the maintained path, with no fallback or compatibility shim
for the removed private row-two flags/selector/helper. The 26 native N64 oracles,
per-slot CT quantization/ordered BF16 combine checks and the independent
legacy-combine word/cancellation/FP32-routing oracle remain. Packed banks,
ordered K/alpha/BF16/GELU/per-16 quantization, native arguments, routing and
combination semantics are unchanged. Qualification scopes, regional results and
retained gains are in
[Row-two four-warp N128 investigation](gemma4-cuda-validation.md#row-two-four-warp-n128-investigation).

#### Deferred query-width8 prototype

QT8 is deferred and unqualified because the roadmap prioritized ProviderOne; this
is not a mathematical-inferiority or measured-performance conclusion.
`attention.py` and its original CUDA test module are restored byte-for-byte to
pre-prototype `b08380e6`, and the private `QUERY_ROWS` parameters are removed from
maintained code. Ordinary query tiles remain 16, with the selected four-warp
launch, original chunk arithmetic, ordered merge, ownership and workspace
contracts unchanged. The float64, default/split-row, visual, sequential and
rollback oracles remain. Checkpoint, check counts and the zero-GPU-test status are
recorded in [Deferred query-width8 prototype](gemma4-cuda-validation.md#deferred-query-width8-prototype).
