# TensorFold on eight V100 GPUs

| Model | Start here |
| --- | --- |
| DeepSeek-V4.1-Flash (current work) | [`ds41/`](ds41/README.md): scripts to build, start and replace the server |
| Gemma 4 26B-A4B | [below](#gemma-4-26b-a4b-on-the-same-eight-v100s) |
| Qwen3.8 Flash Next (SC117) | the rest of this page |
| The base image from sources | [source foundation](source-foundation.md), then the [media layer](media-foundation.md) |

The rest of this page is about **Flash Next** unless a section says otherwise.

## Production launch (Compose default)

`docker compose -f deploy/v100/compose.yaml up -d` starts the measured SC117
production path (`TF_V100_LAUNCH=production`, the default). Besides `MODEL_ROOT` and
`GGUF_FILE`, the Compose file requires the sealed NUMA plan inputs `TF_NUMA_PLAN`,
`TF_NUMA_PLAN_SHA256`, `TF_NUMA_CPUSET`, `TF_NUMA_SECCOMP` and `TF_GPU_UUIDS`
([GPU-local placement](#gpu-local-cpu-and-host-memory-placement)). The launch selects:

- the owned-routed parent `tools/v100_owned_qualification.py` instead of
  `launch_cuda_tp.py`: native TP8/ETP4 routed experts (`--expert-tensor-parallel-size 4`,
  `--grouped-gate-up-rows 4`, `--execution-rows` = parallel x (MTP depth + 1));
- an execution-profile manifest generated at every container start from the tracked
  preparation packet `execution-profiles/sc117-tp8etp4-mtp4-p32.preparation.json`
  (or `-p24` for the Q8 profile; `TF_EXECUTION_PREPARATION` overrides) by
  `tools/v100_execution_manifest.py`. Generation reads only the GGUF/drafter headers
  (about 2 s) and writes into the `/run/tensorfold-v100/runtime` tmpfs; nothing
  prepared is cached on disk. The manifest selects the native owner families
  (paged RN attention, owned family operations, prepared linears, owned KV window
  prepare/dispatch, GDN/HC capture) and the 227-key exact-graph catalogue, all
  captured during startup (no lazy capture);
- RotorQuant Q4 KV `rotorquant-iso64-norm4-h64` (136 bytes per 256-value K or V
  head, half of INT8) with 32 complete 262,144-token windows, stock MTP depth 4 at
  confidence 0.7, 64 pending requests (32 running, 32 queued), 65 HTTP connections,
  a 603,981,568-byte FIFO input credit and a 900 s queue timeout (the personal Q4 profile);
- `TENSORFOLD_PRIVATE_SM70_GROUPED_DOWN=grouped-v1`, `TF_SMALL_GATHER_BYTES=262144`
  and the default 1,024-row prompt pieces.

Prefix caching: each of the 32 windows keeps its finished conversation until the
slot is needed, so a repeated or extended prompt reuses its cached prefix. The
explicit retention tiers (`--retention-tier`, below) remain opt-in.

The production launch refuses, before Python starts, a non-MTP drafter, RAM indexer
history, an expert degree other than 4, or a codec without a personal profile
(INT8, `rotorquant-iso4-sm70-v1` and `rotorquant-iso64-norm4-h64` have one). A parallel count other than 24/32 needs an explicit
`TF_EXECUTION_PREPARATION` packet whose graph catalogue matches it. Use
`TF_V100_LAUNCH=reference` for those configurations, for teacher/qualification
tools, and for FP16 KV: it runs the ordinary launcher with the Torch reference
experts and family operations, whose prompts are orders of magnitude slower
(SC117, FP16 KV, context 8,192: 266 s to first token for a 2,014-token prompt,
7.6 prompt tokens/s, 3.0 decode tokens/s).

Measured on 8x V100 (150 W cap, SC117 IQ3_S + shared Q8_0 MTP, this Compose
service rendered by `docker compose config` and run without the host-specific
NUMA plan, which the maintained Compose file now requires; image 4b2661d8 with the
current source overlaid):

| Measure | Result |
| --- | --- |
| Startup to ready (manifest + load + 227 graphs) | 203 s cold; 111 s with warm caches; graph capture 53.4 s, 5,354 of 7,638 MiB graph headroom |
| Windows | 32 resident full 262,144-token windows (administrator ceiling; memory admits more) |
| C1, 2,014-token prompt | TTFT 0.70 s, prefill 2,895 tokens/s, decode 104 tokens/s |
| C1, 6,014-token prompt | TTFT 2.10 s, prefill 2,866 tokens/s, decode 131 tokens/s |
| Same 6,014-token prompt again (prefix reuse) | TTFT 0.054 s |
| C32, 32 x 2,014-token prompts at once, thinking off | all 32 admitted, last TTFT 27.2 s, aggregate prefill 2,373 / decode 702 tokens/s (12.5 per stream) |
| Serving matrix (thinking off), C1 4K / 16K | prefill 2,801 / 2,768 tokens/s, decode median 87.2 / 87.8 |
| Serving matrix, C32 4K / 16K | prefill 2,475 / 2,633 tokens/s, decode median 11.70 / 11.66 (fastbench rq4: 2,477 / 2,637, 11.81 / 11.48) |
| golden_long (10 cases, 336-6,190 tokens) | cold == repeat on all 10, full-prompt cache hits |
| golden-vg2 (short greedy prompts) | differs from the INT8 reference on 4 of 6 prompts (lossy Q4 KV; see RotorQuant quality below) |

Admission and queueing: `TF_MAX_PENDING_REQUESTS` defaults to 64 (32 running plus
32 waiting in FIFO order), `TF_MAX_HTTP_CONNECTIONS` to 65 and the input credit to
64 x 9,437,212 bytes; `TF_QUEUE_TIMEOUT_S` (default 900) bounds a request's wait, and
only a full queue returns HTTP 503. Thinking stays on by default (`TF_THINKING=off`
starts the server with `--no-thinking`; a request can still set
`chat_template_kwargs.enable_thinking`). HTTP host payload grows with each reply:
a request pays its prompt plus 4,096 reply tokens and 64 KiB of decoded text, the
scheduler holds the reply to its paid token count, and the server pays more (by half
again) ahead of it. Measured: 32 simultaneous thinking requests (4,000-token prompts,
1,024-token replies) all decoding at once with about 0.5 GB of pool each (Q4; INT8
at 24 lanes: 24 running, 8 queued), 48 simultaneous ones all served (16 queued). A
request whose prompt and reply reach the full 262,144 tokens holds about 4.3 GB plus
its decoded text, so the pool bounds how many can be that long at the same time: a
growth that does not fit waits up to `TF_QUEUE_TIMEOUT_S`, then that request alone
ends with `server_is_overloaded` (an error event and `[DONE]` on a stream; no
truncated success). The queue timeout also covers a queued request's first payload
grant. Requests with thinking off: 64 simultaneous ones were all admitted (32
running, 32 queued, last TTFT 51 s) and the 65th-72nd received 503 "request capacity
reached".

Host-RAM prefix tier (on by default) and its trade-off: `TF_PREFIX_HOST_BYTES` empty uses
the server default (64 GiB across the 8 ranks, at most a quarter of MemAvailable; a
default slab that cannot be pinned starts without the tier), `0` turns it off and any
other value sets it explicitly (written to disk only with `--kv-persist-dir`, below): prompt points the GPU prefix cache evicts are kept in pinned host RAM
and restored on a hit. Measured (Q4, a 4,883-token greedy prompt evicted by 24 longer
prompts): the repeat's first token after 0.059-0.075 s from host RAM against 1.82 s
recomputed with the tier off (0.027-0.032 s while still in GPU memory); replies
identical to the cold one. Its cost: under a stream of unique prompts every eviction
spills and nothing is restored; on the production fastbench 64 GiB costs prefill -0.9%
and decode -1.9% (trimmed geomeans over two pairs, 2026-11-20), accepted for the
restores repeated or shared prefixes (chat sessions, agent loops, common system prompts
or documents) get; set `TF_PREFIX_HOST_BYTES=0` for pure unique-prompt traffic. The tier is
a fixed host obligation that comes out of the HTTP payload pool thinking replies grow
into: at Q4/32 the pool measured about 269 GB with the tier off, 234.7 GB with 32 GiB
and 199.8 GB with 64 GiB (INT8/24 is larger). A thinking request is admitted with about
0.5 GB and grows by roughly 16 KB per token of prompt plus reply and about 4 KB per
generated token of decoded text, so a full 262,144-token sequence holds about 5.5 GB:
even with 64 GiB all 32 sessions can reach the full window at the same time (about 176
GB) with about 24 GB to spare. A 4,883-token point takes about 36 MB per rank (mostly
its two recurrent-state snapshots), so 64 GiB holds about 220 such points. `/stats`
reports `prefix_cache.host` and `host_payload` (with the named fixed obligations). Add `--kv-persist-dir /kv` (with
a bind of a 0700 directory owned by the server's uid at `/kv`, one per deployment) to keep the tier across a graceful
restart ([recipe](../../docs/recipes/qwen3.8-flash-next.md#serving)); the write needs up to the launcher's logged
allowance (132 s for the default tier) on top of the drain, so raise `stop_grace_period` to 203s with it. CPU-tested
only so far.

The ordinary fixed-profile HTTP source path now derives a shared host-payload
allowance from the existing physical/cgroup guard after fixed obligations.
Existing request/socket/body/cache/context limits remain in force. Phase grants
precede allocation; worker, response and error owners retain credit until their
consumers retire. The maintained CLI initializes one App exclusively before
publishing its listener; concurrent App construction on one engine is unqualified.
This source checkpoint still needs an installed-image admission/smoke test before
the short throughput run. See [source checks and limits](../../docs/v100-adaptive-validation.md#ordinary-http-phase-credit-integration).

Source and fresh installed CPU controls cover PP1 routed-expert partitioning. Startup may select
`--expert-tensor-parallel-size 8|4|2` with local Flash Next GGUF TP8, resident
expert banks and GPU histories. Every rank must use the same effective degree;
nonexpert/shared-expert work stays TP8 and shared-GGUF MoE MTP follows the target.
New ETP4/2 reference execution is not a qualified deployment or a performance
result. The Compose production default (above) uses ETP4 with the owned native
provider, not this reference provider; the option does not introduce PP2 or the
separate RAM expert-follower mode. Rebuild
from this source before using the option; these software checks do not qualify
an eight-V100 deployment. See
[A3 qualification status](../../docs/v100-adaptive-validation.md#pp1-expert-partitions-a3).

Flash Next CUDA and this Compose candidate now default to four MTP drafts
(`TF_DRAFTS=4`); explicit `--mtp-drafts`/`TF_DRAFTS` values remain overrides.
Other model families use their own defaults. The first controlled HTTP
success used explicit depth 6 on source `d48e96a1`, before this default change;
it does not qualify the new depth 4 profile. See [the installed diagnostic](../../docs/v100-adaptive-validation.md#first-controlled-sc117-http-success).

With `TF_V100_LAUNCH=reference`, `TF_EXPERT_TENSOR_PARALLEL_SIZE=4` passes one
argument to the existing server option; the CLI validates supported degrees and
compatible resident-GGUF/GPU-history ownership before model loading. Leaving it
unset or empty there preserves the implicit degree. Explicit `8` and `2` are also
accepted by the source option. On the reference launch this selects the Torch
reference provider, not the owned native one below. The production launch adds
`--expert-tensor-parallel-size 4` itself and refuses any other degree.

An explicit owned-expert native ETP4 component now separates routed width160
from shared-expert TP8 width80. It maps global router IDs on device and supports
the caller's FP16 or FP32 slot storage before the existing FP32 partial/reduction
boundary, with caller-owned route/activation scratch. The Compose production launch selects it
through the owned-routed parent below; the plain `tensorfold serve` CLI has no flag for it.
Target/method peak admission, selected-SDK integrated compilation and native
SM70 execution, model quality, capacity and matched performance remain required
before selection. A separate offline component compile/load is recorded in the
[source-build evidence](source-foundation.md#executed-fresh-bootstrap). Whole-model
graphs remain disabled for the reference ETP4 and unique-history paths. See
[the current TP8/ETP4 work](../../docs/v100-adaptive-validation.md#tp8etp4-one-server-native-component).

Internal qualification callers can prepare the same engine with
`_owned_expert_native=True`. The maintained private procedure below reaches that
constructor through the ordinary CLI/frontend; the Compose production launch
runs this parent, and there is no separate product CLI flag. It requires adaptive resident GGUF TP8/ETP4,
an actual SM70 device/build, stock shared-GGUF MTP, dense TP8 DFlash or no method,
and bounded prepared row/slot geometry. Administrator profile transitions and
DSpark remain unsupported by this private mode; normal reference behavior is
unchanged. DFlash prepares and votes the native numerical facts inside its
existing CPU pairing preflight, before CUDA allocation or hashing model payloads.
It publishes the plan only after successful pairing and phase retirement. An old
reference pairing cannot authorize the native target. None/MTP preparation still
follows common rank agreement; actual banks and arenas must match the prepared
facts before native execution. Dense DFlash retains its own feature/window
resources and has no expert-parallel axis or native MTP arena.
The prepared owner reuses existing slot/activation storage and refuses reference
fallback; no whole-model graphs are enabled. See
[workspace ownership and qualification limits](../../docs/v100-adaptive-validation.md#prepared-tp8etp4-execution-and-workspace).

### Private owned-routed qualification procedure

Use an application image containing the private CLI/factory hook. Stage the
canonical `v100_owned_qualification.py`, `launch_cuda_tp.py` and
`benchmark_output.py` together as a read-only tool directory. Keep tool source
hashes/commit separate from the immutable application image and provider
provenance. Reuse the candidate Docker recipe's model/cache mounts, ordinary
serve arguments, full context and explicitly admitted resource limits; replace
only its command with this supervised parent, and provide a writable receipt
parent directory:

```bash
python /qualification-tools/v100_owned_qualification.py \
  --gpus "$TF_RANK_GPUS" --out /qualification-output/new-native-run \
  -- "${serve_args[@]}" --expert-tensor-parallel-size 4
```

#### Measured SC117 configuration

The SC117 serving-matrix measurements (Qwen3.8 Flash Next IQ3_S target with the
shared Q8_0 MTP drafter, TP8/ETP4, MTP4 confidence 0.7, INT8 KV, 24 x 262,144
windows) use this parent with an execution-profile manifest whose `preparation`
selects the native owner families and the exact-graph key catalogue. The tracked
packet `deploy/v100/execution-profiles/sc117-tp8etp4-mtp4-p24.preparation.json`
holds that preparation; its 171 keys are `tools/v100_execution_manifest.py
catalogue --lanes 24 --depth 4` (full-width and intermediate row keys, see
[observed graph demand](../../docs/observed-graph-demand.md#intermediate-row-keys)).
A manifest also binds the exact checkpoint inventory, so generate it once per
checkpoint with the serving image and the serving `TF_GGUF_ASSETS_DIR`:

```bash
python tools/v100_execution_manifest.py manifest \
  --target /models/SC117-IQ3_S-00001-of-00002.gguf --drafter /models/sc117-mtp \
  --preparation deploy/v100/execution-profiles/sc117-tp8etp4-mtp4-p24.preparation.json \
  --out /operator/sc117-profile.json
```

and add `--execution-profile-manifest /operator/sc117-profile.json` to the serve
arguments. The measured runs also used, before `--`, `--execution-rows 120
--grouped-gate-up-rows 4`; serve arguments `--context 262144 --parallel 24
--kv-full-windows 24 --kv-dtype int8 --indexer-history gpu
--expert-tensor-parallel-size 4 --draft-method mtp --mtp-drafts 4
--mtp-confidence 0.7 --no-prefill-fp8 --no-thinking --max-pending-requests 24
--max-http-connections 25 --max-waiting-input-bytes 226493088`; and the environment
`TENSORFOLD_SM70_PROFILE=reference TENSORFOLD_PRIVATE_SM70_GROUPED_DOWN=grouped-v1
TF_SMALL_GATHER_BYTES=262144 TENSORFOLD_PREFILL_ROWS=1024`. The packet is a
preparation (`trial: true`), not a qualification receipt; without the manifest
none of this preparation (native owner families, exact-graph catalogue) is
selected.

The output child directory must be new. The parent stays Torch/CUDA-free and
uses the existing follower-first supervisor, failure pipe, signal handling and
process retirement. Workers use the shared parser, `cmd_serve`, CUDA factory,
API and teardown. A typed Python-only capability selects the constructor's
existing guarded policy; ordinary launcher commands and serving defaults are
unchanged. There is no hot bank toggle or public native flag.

Before any follower/listener publication, each rank checks its actual SC117
plan, 48 target banks and optional shared-MTP bank, exclusive native policy,
post-warm arenas/resource receipt, coordinate/cohort identity and State numerical
markers. Atomic per-rank JSON receipts precede the existing all-rank ready phase.
A failed check poisons the engine and notifies the supervisor before shared CLI
cleanup, so peers cannot remain stranded. The expert implementation label changes
only after actual bank binding. Attention and other kernel-family labels retain
their own meanings; these receipts do not claim a fully native model, correctness,
quality or performance qualification. See [the completed bounded functional run](../../docs/v100-adaptive-validation.md#private-native-owned-sc117-functional-milestone).

For controlled populated-history qualification, the source tool additionally accepts
`--history-input /data/history-witness.json` before `--`. This private DATA object
has exactly `C`, `N`, `R`, `L` and `prompt_token_ids_sha256` (C distinct lowercase
SHA-256 strings). Use the same compact JSON integer-array hashes as the supplied-long
client/corpus, with `N+R=L`; no prompts, gold or executable callbacks are accepted
in this file. Actual admitted C and context must match before listener publication.
The bounded observer obligation is paid once in both original loading and serving
host commitments, with no materialized credit or catalog rebinding.

Only that private worker selects an instance wrapper around its existing round.
It snapshots C distinct active non-done Stream/State owners at a coherent pre-round
boundary, requiring cached position >=N and actual prompt hashes, wire IDs,
slot generations and coordinate/native identities. The original round
runs exactly once. A successful return permits one durable per-rank receipt;
then the original method is restored. Failure poisons/notifies the existing
supervisor. Normal workers and shipping round implementations are unchanged.
No GPU fence is added: this establishes logical owner/device-stream ordering,
not wall-clock simultaneous GPU execution. The diagnostic round/publication is
excluded from any later performance comparison.

The supervised parent generates one fresh run identity shared by all eight
workers; receipts also bind the actual rank-zero stats service instance. After
the existing supplied-long client finishes, run from the canonical checkout:

```bash
python tools/v100_owned_qualification.py --accept-history \
  --out /qualification-output/new-native-run \
  --client-report /path/to/long-client-output/suite.json
```

This offline acceptor requires all eight same-prefix/input/native/coordinate/owner
facts and the matching completed service's independent gold, exact mode parity,
cold serial and positive actual MTP work. Successful ordinary request retirement
provides the existing TP finish acknowledgment, rather than a new collective.
It writes a separate fresh `history-acceptance.json`; it never rewrites an advisory
client report into a pass. Missing receipts or no qualifying C-owner boundary
remain unsupported. Stage the normal tool dependency closure for offline use.
The source controls do not establish an installed/actual long-context pass;
that run remains blocked by the recorded frontend host admission until its
separate successor is verified.

Canonical SM70 TP8 GPU-history startup also requires the basic
[A4 physical-stage binding](../../docs/v100-adaptive-validation.md#pp1-physical-stage-admission-a4)
before NCCL/model admission. Expose the intended physical GPU as device zero
in each rank process. Reusing one GPU across ranks, mixing host kernels or
using a different GPU SKU is refused. Supported Docker rank containers use the
shared kernel boot identity, independently of container machine-id. This is
not an NVLink/P2P, NUMA, numerical or performance qualification. Source and fresh
installed CPU controls passed within the documented inherited-fixture limits;
rebuild from the current source before using this admission behavior.

Optional [prepared serving profiles](../../docs/serving-profiles.md) use
`--serving-profile-root` and the existing runtime endpoint for in-process
model/context/KV/method changes. All-rank readiness and request leases guard
replacement; expected load refusal after retirement remains unavailable until
an explicit retry. This source behavior still requires actual V100 A-to-B-to-A,
quality, capacity and performance qualification on the selected runtime stack.

The [adaptive implementation](../../docs/v100-adaptive-validation.md) changes
GGUF GPU-history admission to computed full-context capacity. Its unique-history
and compact-Planar4 paths require new native/model/quality/performance
qualification; historical live receipts below describe their original layouts.
The [governing specification](../../docs/v100-adaptive-inference-design.md)
defines the complete stage and acceptance gates.

The revised initial SC117 `IQ3_S` target retains its original mixed GGUF bytes:
BF16, F32, F16, Q2_0, Q4_K, Q5_K, Q6_K, Q8_0, IQ2_S, IQ3_XXS, IQ3_S,
IQ4_NL and IQ4_XS. Bounded CPU imports and native row/expert decode accept these
formats without whole-bank FP16 conversion. The new six-format host controls
use fixtures produced by unmodified GGML dequantizers at revision
`b3fa69955ea81c3b60e77e3c1e2224c4a826ffb9`. Actual SM70 decode, integrated model
quality/performance and the revised full-context/media resource envelope remain
unqualified. Run `tests/test_gguf_mixed_formats.py` for the host wire controls and
`tests/cuda/test_sm70_gguf_mixed_formats.py` on an actual V100.

The recurrent importer keeps GGML's stored negative exponential in FP32 rather
than reconstructing a logarithm. Its projection, convolution, decay/bias and
output-column plans restore the coupled value-head order before TP partitioning.
`tests/test_flashnext_gdn_decay.py` checks import bits, all supported TP planning
geometries and the analytic zero-key recurrence/replay control. Run
`tests/cuda/test_sm70_gdn_decay.py` on V100 for captured native direct-decay
controls. These source controls do not transfer historical model-quality results
to the revised arithmetic; full reference parity remains required.

This AMD64 development profile builds the installed TensorFold wheel with the
SM70 FP16 provider. Original GGUF encodings remain separate from affine/EXL3/
NVFP4 readers. The same family engine, scheduler, HTTP server, prefix states,
sampling and cleanup contracts are used. Full-model validation is recorded in
[the qualification note](../../docs/v100-flashnext-validation.md); do not infer
quality or throughput from the component matrix alone.

Choose finite CPU request and HTTP connection limits explicitly. Adaptive GPU
session capacity does not determine a safe endpoint backlog. The CLI refuses a
missing `--max-pending-requests` or `--max-http-connections` before loading the
model; other providers keep their existing optional limits. A full generation
request limit returns HTTP503 with the existing retry header.

## Gemma 4 26B-A4B on the same eight V100s

[compose.gemma4.yaml](compose.gemma4.yaml) serves the AEON compressed-tensors NVFP4 Gemma 4 26B-A4B with the z-lab
DFlash drafter for Harness, in the configuration the V100 trial server runs: `--parallel 8`, the native 262,144-token
context, RotorQuant Q8 KV (`--kv-dtype rotorquant8-norm`), INT8 drafter copies with 3 draft rows, thinking on, automatic prompt-prefix reuse, and every rank started
through the Harness entrypoint ([gemma4_tp_harness.py](gemma4_tp_harness.py)) so `/v1/tokenize` and Harness model
metadata work. It needs the whole GPU set (stop the SC117 service first) and no NUMA plan.

```sh
sudo sysctl vm.compact_memory=1    # once, after any previous container has exited (see below)
GEMMA4_MODEL_PATH=/models/.../AEON-7--Gemma-4-26B-A4B-it-Uncensored-NVFP4/snapshots/<rev> \
GEMMA4_DRAFTER_PATH=/models/.../z-lab--gemma-4-26B-A4B-it-DFlash/snapshots/<rev> \
GEMMA4_TEMPLATE=/path/to/chat-template.jinja docker compose -f deploy/v100/compose.gemma4.yaml up -d
```

Requests beyond `--parallel` queue for a free lane; one that no lane took within `--queue-timeout-s` (900 s
by default) gets HTTP 503 instead of waiting without bound. `GEMMA4_PARALLEL`, `GEMMA4_CONTEXT`,
`GEMMA4_DRAFT_ROWS`, `GEMMA4_KV_DTYPE` (`bf16` for FP16 KV), `GEMMA4_QUEUE_TIMEOUT_S`, `GEMMA4_BIND_ADDRESS` and `GEMMA4_PORT` override the defaults. The host-RAM prefix tier is on by default (64 GiB across the ranks, capped at a quarter of MemAvailable); add `--prefix-host-bytes 0` to the command to disable it. The tier is pinned at startup, and this host runs with proactive compaction off ([host settings](../../README.md#required-host-settings-for-deepseek-v41-on-v100)), so compact once just before each start as above (for DeepSeek V4.1's tier: startup pin 147 s without, 28 s with; Gemma's pin time is not measured). The compose file stops with `stop_grace_period: 203s`: the drain (45 s), close and, when you add `--kv-persist-dir /kv` with a bind of a 0700 directory owned by the server's uid at `/kv` (one per deployment), the KV image write (launcher allowance 132 s for the default tier). The image keeps retained conversations across restarts ([Gemma recipe](../../docs/recipes/gemma-4.md#eight-v100s-tp8etp4)); its restart is CPU-tested only so far. Design, memory and
measurements: [Gemma 4 recipe](../../docs/recipes/gemma-4.md#eight-v100s-tp8etp4) and
[concurrent serving](../../docs/gemma4-sm70-concurrency.md). The Compose file is validated with `docker compose
config`; the trial server itself runs the same arguments from a source snapshot overlay.

## Current v6 source candidate

The current specification is the normalized maintained copy of the home v6
design (home SHA256 `7c9f724346866cfb89382ee2e30d60d9d827222c347610783b37683ba04e5a8c`).
The published composed CPU application is frozen source tree
`ff1883131180963a1de18bb00c74d6777466dcb9`, local image ID `sha256:fb0ac861483f0bc14bef1f73535d07d358c196c7e9358f76da3390f1434813a8`. Its ordinary installed-wheel
gate passed 5582 tests and 144 subtests (9 documented skips)
across 183 modules, with 707 installed code files equal to the frozen source.
See the [validation record](../../docs/v100-adaptive-validation.md#current-v6-source-and-cpu-evidence).
The [CPU software receipt](../../docs/verification-v100-adaptive-cpu-20261026.json)
binds application commit `7d3ddbb9d066fe7451769ad9a36739619ce2d618` to the tested source and image.
The historical source SDK `413c39b1` and media environment `dc85d796` remain
component inputs for that checkpoint with their original scope.

This is a CPU/software qualification candidate, not a released V100 serving
configuration. At that checkpoint the source selected the corrected owned Torch 04cf2557 SDK
(current source pins owned Torch 05adb434 in `source-pins.json`);
its native CPU failure-path and actual ABI/content controls pass. A fresh
corrected-stack ordinary application image
`sha256:e99c7284234376f43634c7103fcd6fe313fee4b61c073ad79965a100b2b1baef`
from frozen tree `21a12df376313d5e95bbae5e269b32ae31ad2d14` passed 5,582 installed
checks, nine documented skips and 144 subtests across 183 modules. All 707 code
files and 2,024 captured inputs matched before/after without a source overlay.
The [corrected CPU receipt](../../docs/verification-v100-sdk-rebind-cpu-20261026.json)
binds commit `2c0b4c4a51fbf2f8370fcccd2980c3e3a77ede2b` and actual client/media/source
identities. The later [portable-policy software checkpoint](../../docs/verification-v100-portable-policy-cpu-20261027.json)
records a separate 5,707/9/144 run across 187 modules on image `f8f66a9d`, followed
by a mapping-only producer successor at `a39646d1`/image `6daae245`. That successor
reuses the exact application wheel and passed 66 affected controls plus actual
shared-map/software-authority checks; it did not rerun the full 187 modules.
Actual successor target acceptance after GPU work, compiler issue 6111901 and
the hardware/model, quality, physical allocation and performance gates remain open.

After `docker load --input /path/to/reviewed-image-archive.tar`,
`TF_V6_IMAGE` may be the verified local image ID (`sha256:...`). An actual
registry reference (`repository@sha256:...`) is also accepted when published.
A Docker image archive is separate from the frozen source archive; its actual
checksum must be recorded if exported for transfer.
A local Docker `.Id` is the daemon's immutable local image reference. Do not
assume it is the OCI config digest or convert it into an invented registry
RepoDigest. Verify the selected local
image with `docker image inspect --format '{{.Id}}' "$TF_V6_IMAGE"` before
using the recipes; pull a real registry reference first when choosing that
transport. No registry publication is implied by this local image.

The initial artifacts come from
[`SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF`](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/tree/90a3350cd800ec1fe0d1660a38414ad9e985782f),
revision `90a3350cd800ec1fe0d1660a38414ad9e985782f`:

| Local artifact at that revision | File bytes | Expected complete-file SHA256 |
| --- | ---: | --- |
| `IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf` | 55,063,448,064 | `40f369eca301ec6ea318dbb671b3132c26a2f0b89aa5458a7051b33215ee296c` |
| `IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00002-of-00002.gguf` | 28,800,138,432 | `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` |
| `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | 907,542,944 | `2e788f8c511d8093c7b43cb87b2fd7e14228340318057f8fb20c86df2efe2355` |

The governing design's first packed MTP candidate comes from
[`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/766911a6b7369840a91dbcd95f9f997acaab6cd6/MTP),
revision `766911a6b7369840a91dbcd95f9f997acaab6cd6`:

| Companion artifact | File bytes | Expected complete-file SHA256 |
| --- | ---: | --- |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | 2,786,568,256 | `5ff54097406a905cf3a724c709124ceb0e3e10235ee862298969e91c96fa96e6` |

Verify complete payloads and directories at installation. Both target shards
are required. This shared-Q8 companion has 32 core tensors, containing
2,775,621,632 payload bytes, and no duplicate vocabulary tensors. Execution uses the actual retained target
embedding and output tensors, without additional persistent vocabulary weights.
MTP uses the declared QSA compression four and complete-group budget 2,048.
Ordered token-ID compatibility remains required; the unused companion template
does not replace the selected target template. The distinct SC117 companion
`mtp-Qwen3.8-Flash-Next-Q8_0.gguf` (4,137,429,312 bytes, SHA256
`713b16d7e97246858ebd9a6dec403b1cfc3407d8a539f65401948e20b38b0f91`)
contains two additional vocabulary copies; it is not the first candidate pinned
by the governing design. BF16 and other companion controls need their own
import, quality and performance evidence; no exclusive winner is implied here.

### Explicit endpoint and queue policy

New FIFO admission applies to actual adaptive TP8 unique GPU histories with an
implemented position profile: target-only, stock MTP or the independently
selected DFlash path. Enabled DSpark retains legacy admission and rejects
FIFO-only options. Actual provider/layout/method checks precede device allocation.

| Option | Current contract |
| --- | --- |
| `--max-pending-requests` / `--max-http-connections` | Explicit positive request/socket limits for the adaptive endpoint. |
| `--max-waiting-input-bytes` | Required positive input credit for the new FIFO profile; includes queued and reserved live/readmission input through caller/backend retirement. |
| `--max-pending-requests-per-principal` | Optional positive unfinished-request cap; requires the global request limit and actual configured API keys. |
| `--max-waiting-input-bytes-per-principal` | Optional positive authenticated-principal input credit; no inferred value or restriction that it be at most the global byte cap. |
| `--output-queue-tokens` | Optional positive per-request output credit, including delivery callbacks in flight. Omitted/`None` preserves the existing full-reply mailbox bound. |
| `--queue-timeout-s` | Optional positive finite queue deadline within the runtime wait range. FIFO alone supplies no hard wait SLO. |

These process settings also participate in prepared-profile identity. They
cannot be changed by putting constructor overrides in a runtime HTTP request
or profile JSON. See [serving profiles](../../docs/serving-profiles.md).
Output credits must preserve already-drawn proposals and allow legal progress
even below the maximum speculative width; configuring a cap is not evidence
that producer, cancellation and slow-client gates passed on V100.

### Candidate launch

Supply resource budgets, context, codec and remaining method choices from the
intended qualification profile. Stock MTP depth uses the user-selected default 4
unless explicitly overridden. The personal INT8/ISO4 deployment ceilings below
resolve their existing environment settings before this argument array is built:

```bash
: "${TF_V6_IMAGE:?Set the verified local sha256 image ID or actual registry digest reference}"
: "${MODEL_ROOT:?Set the host directory containing the verified local artifacts}"
: "${GGUF_FILE:?Set the first target shard path under /models}"
: "${MTP_FILE:?Set the verified shared-Q8 MTP companion path under /models}"
: "${TF_CACHE_DIR:?Set a dedicated host cache directory}"
: "${TF_RANK_GPUS:?Set eight physical GPU IDs or UUIDs in rank order}"
: "${TF_KV_DTYPE:?Set the selected supported KV codec}"
source deploy/v100/personal_profile.sh
tf_v100_personal_profile || exit $?
: "${TF_CONTEXT:?Set the declared prompt-plus-reply context}"
: "${TF_PARALLEL:?Set auto or an explicitly qualified session ceiling}"
: "${TF_KV_FULL_WINDOWS:?Set auto or an explicitly qualified full-window ceiling}"
: "${TF_DRAFTS:=4}"
: "${TF_DRAFT_CONFIDENCE:?Set the declared MTP confidence policy}"
: "${TF_MAX_PENDING_REQUESTS:?Set the finite unfinished-request limit}"
: "${TF_MAX_HTTP_CONNECTIONS:?Set the finite HTTP connection limit}"
: "${TF_MAX_WAITING_INPUT_BYTES:?Set the positive FIFO input credit}"
: "${TF_PORT:?Set the candidate HTTP port}"
: "${TF_MODEL_NAME:?Set the served model identity}"

serve_args=("$GGUF_FILE" --backend cuda --host 0.0.0.0 --port "$TF_PORT"
  --name "$TF_MODEL_NAME" --context "$TF_CONTEXT" --parallel "$TF_PARALLEL"
  --kv-full-windows "$TF_KV_FULL_WINDOWS" --kv-dtype "$TF_KV_DTYPE"
  --draft-method mtp --drafter "$MTP_FILE" --mtp-drafts "$TF_DRAFTS"
  --mtp-confidence "$TF_DRAFT_CONFIDENCE" --no-update-check
  --max-pending-requests "$TF_MAX_PENDING_REQUESTS"
  --max-http-connections "$TF_MAX_HTTP_CONNECTIONS"
  --max-waiting-input-bytes "$TF_MAX_WAITING_INPUT_BYTES")
if [[ -n ${TF_OUTPUT_QUEUE_TOKENS:-} ]]; then
  serve_args+=(--output-queue-tokens "$TF_OUTPUT_QUEUE_TOKENS")
fi
if [[ -n ${TF_QUEUE_TIMEOUT_S:-} ]]; then
  serve_args+=(--queue-timeout-s "$TF_QUEUE_TIMEOUT_S")
fi

docker run --rm --gpus all --ipc host \
  -p "127.0.0.1:$TF_PORT:$TF_PORT" \
  -e PYTHONUNBUFFERED=1 -e TENSORFOLD_NO_UPDATE_CHECK=1 \
  -e TENSORFOLD_PREFILL_ROWS="${TF_PREFILL_ROWS:-}" \
  -e TF_GGUF_ASSETS_DIR=/cache/gguf_assets \
  -e TRITON_CACHE_DIR=/cache/triton \
  -e TORCH_EXTENSIONS_DIR=/cache/sm70-source-cu1292-torch2141-cccl35-nccl2323 \
  -v "$MODEL_ROOT:/models:ro" -v "$TF_CACHE_DIR:/cache" \
  "$TF_V6_IMAGE" /src/tools/launch_cuda_tp.py --gpus "$TF_RANK_GPUS" -- "${serve_args[@]}"
```

Use the endpoint's existing key-file authentication before enabling either
principal cap or exposing a non-loopback endpoint. Append the principal options
with explicit values and mount the restricted key file read-only; do not put
key contents in recorded command lines. Image/video input additionally requires
the explicit `--vision --no-graphs --media-profile-manifest` source-bound media
recipe and its complete processor/decoder/placement/replay resource envelope.
The text command above does not qualify those media gates.

The maintained Compose profile accepts `TF_MAX_WAITING_INPUT_BYTES` and appends
that one flag as quoted data. Set it explicitly for a new FIFO profile. Leave it
unset for legacy DSpark, which must omit FIFO-only flags. A missing value in a
new FIFO configuration is still refused by ordinary CLI preflight, without an
inferred fallback. Detailed retention/API launches use explicit argument arrays
as described below and in the serving-profile guide.

### Refreshed source-SDK cache profile

For the refreshed source SDK, use the base profile plus the explicit overlay:

```bash
export TENSORFOLD_V100_IMAGE="${TENSORFOLD_V100_IMAGE:?Set the selected source SDK image}"
docker compose -f deploy/v100/compose.yaml \
  -f deploy/v100/compose.source-sdk.yaml config --quiet
# After the selected SDK/model qualification and resource checks:
docker compose -f deploy/v100/compose.yaml \
  -f deploy/v100/compose.source-sdk.yaml up -d
```

The overlay requires an explicit nonempty `TENSORFOLD_V100_IMAGE` and clears
only the legacy `TRITON_CACHE_DIR` override with Compose's
`!reset` support, allowing the new image's SDK/runtime-lock-bound cache and
protected CUDA 12.9 compiler bindings to apply. It keeps the existing writable
`/cache` volume. Exact render and create/inspect-only environment proof belong
to the refresh evidence before GPU/model launch. The base profile alone and
the explicit old-image command above retain their legacy cache behavior.

The refreshed Triton 3.9 restricted FP32 MoE partial passed actual SM70 component
checks through R160 against an independent ordered-FMA oracle using protected
CUDA 12.9 ptxas/libdevice. The final installed SDK passed all six scoped cases
with persistent checked bindings, and actual Compose render/create-only proof
confirmed cache inheritance without starting a GPU/model process. Other
native/collective and full model qualification remain separate; this does not
establish general Triton-on-Volta support. See the
[refresh ledger](../gb10/foundation-refresh-20261111.md) for exact scope and status.

### Triton/V100 compatibility and persistent caches

The legacy 04cf source-SDK profile keeps its recorded Triton 3.8 scalar/FMA path.
Its old explicit cache command above is a legacy launch, not a command for the
refreshed SDK; use the new overlay for that image.
Its broad hardware matrix lists CC8.0+, but
[maintainers distinguish the best-effort pre-Ampere FMA path from MMA-v1 removal](https://github.com/triton-lang/triton/pull/5066).
Actual V100 real-shape partial checks support that specific path, not every
Triton kernel or the full SC117 model. Preserve the original fused operation
contract; the separate-rounding Torch reference is not an equivalent substitute.
Triton 3.2's older CC7.0 matrix is a deferred alternative needing its own
compatible dependency/ABI/numerical qualification, not an in-place SDK swap.
See [the scoped source and operator evidence](../../docs/v100-adaptive-validation.md#sm70-fp32-moe-partial-dispatch).

The candidate launch above binds the dedicated host `TF_CACHE_DIR` to `/cache`.
Reuse that same host directory across container restarts. The maintained
Compose profile likewise sets `/cache/triton` and keeps `/cache` in its named
`tensorfold-v100-cache` volume across container recreation. Ordinary cleanup
must retain that volume and the host cache directory; do not delete them or
run `docker compose down --volumes` as routine restart cleanup. Set
`TRITON_CACHE_DIR=/cache/triton` before any Triton driver/utility import; retain
its C helpers, PTX/cubin and metadata. The legacy 04cf launch above uses
`TORCH_EXTENSIONS_DIR=/cache/sm70-source-cu1292-torch2141-cccl35-nccl2323`; the
refreshed image's Dockerfile default is an identity-named
`/cache/volta-sm70-source-<identity>` directory. Either cache includes
staged source/header/build metadata and native modules. Retain the entire cache
trees, plus `/cache/gguf_assets`, rather than copying only binaries. Ensure the
rank UID can write the cache and load its verified shared modules. Do not rely
on in-image HOME caches or a throwaway container layer, and do not clear or
replace mapped artifacts while workers run. Framework/compiler/source changes
require the existing cache-identity checks and fresh qualification; persistence
is not permission to borrow another stack's evidence.

### Retention and logical API storage

All retention inputs unset means request-scoped execution. A GPU tier requires
`--retention-tier gpu`, `--retained-sessions` and `--retention-lifetime-s`.
A RAM tier requires all seven declared inputs. Insert this snippet before the
launch command when testing that explicit tier:

```bash
serve_args+=(--retention-tier ram
  --retained-sessions "${TF_RETAINED_SESSIONS:?Set the retained-session limit}"
  --retention-lifetime-s "${TF_RETENTION_LIFETIME_S:?Set the absolute lifetime}"
  --retention-ram-bytes "${TF_RETENTION_RAM_BYTES:?Set the global host backing budget}"
  --retention-chunk-bytes "${TF_RETENTION_CHUNK_BYTES:?Set the transfer chunk bound}"
  --retention-progress-bytes "${TF_RETENTION_PROGRESS_BYTES:?Set the global host progress budget}"
  --retention-overlap-bytes "${TF_RETENTION_OVERLAP_BYTES:?Set the per-rank additional GPU overlap budget}")
```

No field is inferred. Progress validates the pinned/ordinary chunk lower bound;
additional native, RPC, control, descriptor and State/FD obligations are paid
in the global source envelope. Two chunks per rank is not the total host cost.
Overlap may explicitly be zero for serialized copies. Session count, RAM
backing, GPU slots and queued requests are distinct limits. These are complete-state source
candidates, not increased GPU compute capacity or process-crash durability.
Resource finalization binds the actual loaded vocabulary and effective decoder
to its supported size bounds; an unbounded decoder override cannot supply that promise.
Native structured-output work has no qualified CPU envelope: RAM-retention
generation is refused before native constraint compilation, while GPU-tier
computed-retained operations are refused there. Ordinary nonretained/count-only
behavior remains separate.

Durable logical API records use paired `--api-record-store` and
`--api-record-limits` paths, plus the existing explicit HTTP connection cap.
The limits file must supply the complete versioned
`tensorfold.api-record-limits` schema; there is no quota/path/retention default.
Mount its private service-owned database directory read-write and the quota
file read-only. The store retains JSON and canonical items for standard
Responses/Conversations references. It does not itself reserve computed model
state; the separately configured typed retention policy supplies that contract.
The App binds actual tokenizer, resolved-history/materialization/operation
limits, route-body bounds and HTTP count before accepting work. See the
[API reference](../../docs/api.md); no private handle/header protocol is added.

### Testing handoff and open gates

All new unique profiles (no explicit retention, GPU tier and RAM tier) select
the plain owned synchronous Store and canonical key/value wake path with the
same process-fixed transport identity. Generic legacy defaults remain separate.
Source runtime binding is exact CPython 3.15.2 (python-build-standalone 20261110)/owned Torch 05adb434/GCC 13 build/ABI and
recorded GCC 14 runtime content; these checks do not qualify allocator/RSS/NUMA
or native wall deadlines. The conservative generic graph projection at 96 MiB
can reject a declared host envelope without proving practical physical RAM
insufficiency or a qualified session maximum.

The previous native SDK has a retained `getnameinfo` failure finding:
an incorrect pointer/address cast can access an invalid object and
corrupt endpoint diagnostics, with a shared-flag race concern. Fault-injected
native CPU diagnostics reproduced the corruption; data round trips passed,
without a crash/race/performance claim. Owned-FD nonce provenance remains
independent of those diagnostic strings. The corrected owned 04cf SDK fixes
that formatter/flag in canonical source and passes direct native IPv4/IPv6
formatter/concurrency controls, actual-wheel IPv4 Store/endpoint failure-path
controls and immutable-image ABI/content checks. Actual IPv6 Store execution is
unrun on the IPv6-disabled development host. The current application guard
rejects old5ab; all native size equations and remaining exact guards are retained.
See the [source foundation record](source-foundation.md) for exact artifacts.
The complete application CPU gate on the corrected source/media/client stack
passed at the exact scope recorded above. The later portable and shared-anonymous
mapping policies have separate software evidence and retain all immutable
source/provider checks; see the [audit policy record](source-foundation.md#portable-build-and-host-audit-policy).
Actual mapping-successor target acceptance after GPU work remains pending.
Local CPU GREEN does not close that target gate. Compiler issue 6111901 remains
separate below.

Record final source/image, actual complete asset hashes, GPU UUID/rank mapping,
driver/runtime/native binaries, host/cgroup/NUMA/locked-memory limits and the
full command/configuration before device work. Use a fresh evidence directory
and preserve raw failures. Source/CPU checks and old measured layouts do not
qualify the revised source, media, retention or output-credit profile.

With the final image selected, ordinary installed-wheel checks can use the
source-relative fixtures shipped in that image:

```bash
docker run --rm --network none -e PYTHONPATH=/src "$TF_V6_IMAGE" \
  -m pytest -c /verification/pytest.ini -q \
  /src/tests/test_cli_retention_options.py /src/tests/test_flashnext_gguf_mtp.py \
  /src/tests/test_retention_wake.py
docker run --rm --gpus all --ipc host "$TF_V6_IMAGE" \
  -m pytest -c /verification/pytest.ini -q \
  /verification/tests/cuda/test_flashnext_sm70_family.py \
  /verification/tests/cuda/test_flashnext_sm70_mtp.py \
  /verification/tests/cuda/test_flashnext_sm70_collectives.py
```

The CUDA tests use small component/model fixtures. They are not full SC117
answers, full-window capacity, required media/retained-state parity, a quality
comparison or an end-to-end performance result. Inventory and matrix helpers
under `tools/v100_adaptive_qualification.py` produce observations/test plans;
`v100_adaptive_exercise.py` is text-only and its retained-slot exercises do not
certify complete RAM checkpoints. The existing benchmark clients do not supply
authentication, so they cannot exercise an authenticated-principal region.
Use authenticated ordinary clients and frozen explicit request data for those
separate gates.

Actual eight-V100 native/extended Q8 and RotorQuant profiles, SC117 MTP aliases
and text/visual conditioning, separately selected DFlash, complete retention
save/restore/failure, principal fairness, slow clients/output credits,
A-to-B-to-A transitions, native/RSS/NUMA peaks, quality and integrated
latency/throughput remain required. NVIDIA compiler issue 6111901 also remains
open for the selected CUDA 12.9 SM70 paths until an applicable supported fix,
non-applicability proof or validated mitigation is established. Successful
compilation, a cubin inventory or component smoke tests do not close it.
See the governing specification's Sections 21–25.

## Selected source foundation and historical reference

The governing specification now selects the coherent
[source-built CUDA 12.9 stack](source-foundation.md). Its source producer,
compile receipts and remaining V100 gates are separate from the historical
wheel-based configuration (removed; see below). A successful old cu126 import or model test
does not qualify the new framework/library combination. No serving-time
dependency fallback is provided.

The additive [CPU media source image](media-foundation.md) builds the exact
TorchVision/Transformers/PyAV/FFmpeg processor and decoder closure while preserving
the selected source Torch/native providers. Its software inventory and installed
controls do not qualify SC117 vision, service media policies, capacity or V100
execution. It now builds on the CPython 3.15.2 SDK; see its
[recorded CPython 3.15.2 build](media-foundation.md#cpython-3152-build).

Build the selected development image with the external source artifact context:

```bash
docker build --network=none \
  --build-context source_artifacts=/path/to/foundation-state/release \
  --target verification -f deploy/v100/Dockerfile -t tensorfold-v100:source-development .
docker run --rm --network none tensorfold-v100:source-development \
  /opt/tensorfold-pins/source_foundation.py audit
```

The [source foundation procedure](source-foundation.md) prepares that bundle and
records the remaining device/compiler/model gates. The historical wheel-based
reference build was removed (see [Historical cu126 reference](#historical-cu126-reference)).

The adaptive native source candidate targets the source-built foundation in
the governing specification. When its protected source installation receipt is
present, owned SM70 JIT modules use its explicitly ordered CCCL/CUTLASS include
roots and actual content/flags cache identity. See the
[preparation and header binding contract](../../docs/execution-profile-manifest.md#opt-in-native-preparation-and-qualification-trials).
The removed wheel-based reference build's source/CPU or compile checks do not
qualify the new source-built stack.

## Prefill rows (prompt-piece size)

`TF_PREFILL_ROWS=N` forwards `TENSORFOLD_PREFILL_ROWS=N` through this Compose profile or
the candidate Bash recipe; `tensorfold serve --prefill-rows N` sets the same value and
takes precedence over the environment. The backend accepts 256–16,384 rows and refuses
malformed or out-of-range values. When neither is set, Flash Next on V100 (SM70) now
uses 1,024 rows; it used the engine's own plan (2,048) before 2026-11-18. This is
prompt-piece geometry, not a change to logical context, MTP depth or a serving memory
budget.

The size trades prefill and time to first token against the decoding of replies
already running. Since 2026-11-20, while replies decode, a prompt piece on the TP8
target runs in automatic layer groups, so replies wait about one group (175 ms target
with its decode round) instead of the whole piece. Measured before layer groups, when
replies paused for each whole piece, on SC117, 8× V100 TP8/ETP4, MTP4, INT8 KV, 24
lanes, on the 8-cell greedy grid (4K and 16K prompts at C1, C8, C16, C24), 2,048
against 1,024 rows:
- prefill +10%;
- time to first token 10–25% lower;
- total output tokens per second over each cell +4–8%;
- per-stream decode about 5% slower at C8 and above, worst cell −12%.

4,096 rows matched 2,048 on prefill with more decode loss. Choose 2,048 when prompt
throughput and first-token latency matter more than per-reply decode speed under
concurrency.

Reproduce the measured profile with the same recorded flags and resources.
For the Bash recipe, append the existing flags before its Docker invocation:

```bash
serve_args+=(--no-graphs --no-prefill-fp8 --no-thinking)
```

The prefill-row passthrough alone does not qualify graph-enabled or other
profiles. Preserve INT8 KV, full configured context, default MTP depth 4 and the
H1/resource settings below.

The opt-in 256 pilot used the same immutable 05f24dc7 runtime, eager reference
experts, INT8 KV, full configured 262,144 context, TP8/PP1/ETP4, MTP depth 4, one stream,
H1/P1 and 16 MiB input credit. All 15 canonical generation exchanges preserved
baseline outputs/IDs, including the two known wrong answers; quality remains
five of seven cases. A-B-B-A startup controls select 256 for this eager development
workflow: mean readiness 657.139 s at original-unset 2048 versus 172.268 s at 256,
73.785% less time. Keep `TF_PREFILL_ROWS=256` in the Compose project's `.env` or
exported launch environment for repeated dev use. Longer-prompt/inference
performance and other profiles are not qualified. See [the measured scope](../../docs/v100-adaptive-validation.md#prefill-row-development-pilot).

## One-loaded-session correctness

Keep one admitted immutable service loaded while checking compatible request
cases. The canonical client scenario attaches to its existing URL; it does not
build, launch, reload or change model/runtime settings:

```bash
python tools/v100_adaptive_exercise.py --url "$TF_URL" \
  --out /path/to/new-correctness-output --scenarios correctness --cycles 1 \
  --response-mib 1 --sse-line-kib 64 --timeout 300 --operation-timeout 300
```

Use a fresh output directory for each run. The opt-in scenario preserves the
reviewed seven cases and 32 distractor lines: arithmetic, ordered updates,
strict integer JSON, string filtering, actual assistant history and sentinel
retrieval. It sends 15 generation requests sequentially on the same service,
alternating MTP/serial pair order, then compares structured SSE with its
nonstream reply. Every generation has temperature 0 and a 64-token reply
allowance; tokenizer IDs must prove the entire allowance fits the configured
context. Text answers allow surrounding whitespace only; JSON keys/values must
match exactly, including integer types.

Token IDs, messages and stop finishes must agree, and the comma-separated
ID SHA is recomputed independently. Serial replies must have zero cached prompt
tokens and no draft work; MTP must actually propose tokens across the batch.
Positive acceptance is reported without becoming an invented correctness gate.
Raw exchanges, comments/SSE frames, case/tool hashes and observed service
identity are retained. Image/PID/provider provenance remains the launch
operator's separate evidence. The output is a bounded correctness record, not
general quality, full-context capacity or performance qualification.

The client limits above preserve the reviewed 1 MiB response/64 KiB SSE-line
contract and cooperative per-call body deadlines capped by an 1800 s batch
deadline. An in-flight read may last its socket timeout; this is not a whole-wall bound
on DNS/status/header acquisition. Existing request/call budgets and cleanup
failure propagation remain active. Unexpected transport/service failures stop
the affected batch; semantic mismatches remain recorded with their diagnostic
mates. Other exercise scenarios still require explicit request files and keep
their existing defaults. No Q4-specific qualification guard is relaxed.

## Supplied-long correctness

The explicit `--scenarios supplied-long --cycles 1` mode uses the existing
client against an already loaded immutable service. Supply exactly its reported
resident capacity C named `--request NAME=JSON_FILE` and matching
`--oracle NAME=JSON_FILE` entries. Each oracle contains only
`{"expected_text":"independent gold"}` or a flat integer `expected_json` object.
Text semantics use `observed_content.strip() == expected_text`; declared gold is
unchanged. ID, message and finish parity remains exact. Request and oracle file
hashes are retained separately from runtime identity; each data collection uses
the existing `--request-mib` cumulative bound. Use a fresh output directory.

All requests must preserve their explicit greedy settings and common reply
allowance R. One tokenizer intake records each distinct actual ID-history hash
and count N, requiring `N + R = L` for the actual context L. The report names
N/R/L: this equality alone does not imply a near-full prompt (R may be large).
Correct EOS before R is valid for semantics; exact context exhaustion remains
UNRUN here. The separate `context` scenario still requires its exact boundary
and rejects early EOS as unsupported.

The run sends 3C generations: alternating cold serial/nonstream MTP pairs,
then C concurrent MTP SSE requests. Each SSE reply equals its cold serial oracle;
the preceding pair gives transitive SSE/nonstream parity without another C
long-prefill calls. It retains actual per-mode cached/draft counters; serial must
be cold, while MTP/SSE may reuse prefixes. Positive actual proposal work is
required for the MTP-work axis. There are C tokenizer calls, C per-case stats
reads, setup/final reads and concurrent polls. At C27 this is 81 generations;
choose sufficient explicit `--timeout`, `--operation-timeout`,
`--poll-timeout`, `--max-calls` and response/SSE bounds for the intended workload. Existing
cooperative body/socket deadline limitations apply; there are no automatic
retries or prompt trimming. Monitoring also needs frontend capacity H >= C+1.

Raw runtime `reading_contract`, active slot IDs, generations and cached lengths
are retained as advisory observations. The runtime does not publish them under
one ownership lock, so even a single response showing C populated active slots
cannot establish strict simultaneous ownership. That axis and the overall
scenario remain Unsupported (exit 2), while semantic/parity and observed MTP
work can pass independently. A separate coherent worker attestation is needed
before claiming populated all-C qualification. Existing defaults and Q4 guards
are unchanged; this client-only addition does not rebuild or reload the service.

## Historical cu126 reference

The earlier CUDA 12.6 wheel reference recipe (`Dockerfile.cu126-reference`, its `pins.json`,
foundation manifest/constraints and `requirements-*-amd64.lock` files) pinned CPython 3.12 Torch
2.14.1+cu126 wheels that have no CPython 3.15 build. It never qualified the selected source-built
stack and was removed with the CPython 3.15.2 move; its recorded results remain historical evidence
in git history. Build and verify V100 images through the
[source foundation](source-foundation.md#build-stages) instead.

## GPU-local CPU and host-memory placement

New eight-V100 deployments require a sealed NUMA rank plan and a worker-purpose
seccomp profile. Use a matching image containing `tensorfold.cuda.rank_placement`.
The old unbound A/B runs describe their old placement only; they do not qualify
this configuration. No service, clock, daemon or affinity changes are applied to
an already running benchmark.

Select **full GPU UUIDs in rank order**, never inferred CUDA/NVML ordinal
correspondence. The planner reads NVIDIA's kernel UUID/PCI inventory, sysfs NUMA
nodes and the container's CPU/memory allowances. It assigns disjoint physical
core groups, including their allowed SMT siblings, to GPUs on the same node.
Missing or excluded GPU-local nodes/cores fail startup; node0 is not a fallback.

```bash
export TF_IMAGE=tensorfold-v100:verified
export TF_GPU_UUIDS=GPU-full-uuid-0,GPU-full-uuid-1,GPU-full-uuid-2,GPU-full-uuid-3,GPU-full-uuid-4,GPU-full-uuid-5,GPU-full-uuid-6,GPU-full-uuid-7
export TF_NUMA_DIRECTORY=/absolute/new/numa-inputs
mkdir -p "$TF_NUMA_DIRECTORY"
# CPU-only metadata: no Torch, CUDA initialization or model allocation.
docker run --rm --runtime runc --network none --user 1000:1000 \
  -e NVIDIA_VISIBLE_DEVICES=void --entrypoint /opt/venv/bin/python \
  -v "$TF_NUMA_DIRECTORY:/numa:rw" "$TF_IMAGE" \
  -m tensorfold.cuda.rank_placement plan --gpus "$TF_GPU_UUIDS" --output /numa/plan.json
```

Record the returned SHA256 and CPU/memory-node unions as
`TF_NUMA_PLAN_SHA256`, `TF_NUMA_CPUSET` and `TF_NUMA_MEMSET` (Docker list syntax,
for example `0-63` and `0,1` on the audited host). Set `TF_NUMA_PLAN` to the
absolute host `plan.json`. Generate the permission profile from the actual
running Docker default for the intended image and capability envelope:

```bash
docker run -d --name tf-numa-default --network none --user 1000:1000 \
  --entrypoint /bin/sleep "$TF_IMAGE" 300
sudo python3 tools/generate_numa_seccomp.py --container tf-numa-default \
  --purpose worker --output-directory "$TF_NUMA_DIRECTORY/seccomp"
docker rm -f tf-numa-default
export TF_NUMA_SECCOMP="$TF_NUMA_DIRECTORY/seccomp/seccomp.json"
```

The worker profile preserves the captured default and archive rules, adding
only `set_mempolicy` with `MPOL_BIND|MPOL_F_STATIC_NODES` (32770). UID1000 with
zero effective capabilities passed real node0/node1 affinity, policy readback,
local anonymous-page and fork/exec inheritance checks; Docker's unmodified
filter returned EPERM. This needs neither `SYS_NICE`, privilege, unconfined
seccomp nor a package installation on the audited image (`libnuma1` is present).
A different image/capability/default policy requires fresh derivation and
validation. Do not substitute a profile derived for a different native-host
capability envelope.

The common launcher binds CPU **and memory policy before exec** of each original
worker, retaining its PID and failure pipe. It requires
`NCCL_IGNORE_CPU_AFFINITY=0`; NCCL may narrow, never broaden, the assigned mask.
After CUDA initialization and again before admission, the engine checks actual
CUDA UUID, memory policy, owned anonymous and pinned pages, and every current
worker/helper-thread affinity. Bounded receipts are written to a fresh
`TENSORFOLD_NUMA_RECEIPT_DIR`. The actual eight-GPU Torch/CUDA/NCCL placement
gate passes. The frozen Source18 TensorFold reference also passed six bounded
requests with all 24 full 262,144-token Q8 windows, MTP4 and paid graph replay:
all 24 placement receipts validated before generation and remained unchanged
through clean retirement. The same image/NUMA authority also passed maximal
1Cat and capture-only GDN Value8 checks with matching complete six-case IDs.
The source/image identities and remaining quality
and performance gates are recorded in the [development checkpoint](../../docs/history/development-checkpoint.md#required-numa-deployment-region).
Shared file-cache pages and necessary TP8
cross-socket/NVLink traffic are not claimed to disappear.

The base Compose profile requires `TF_GPU_UUIDS`, `TF_NUMA_PLAN`,
`TF_NUMA_PLAN_SHA256`, `TF_NUMA_CPUSET` and `TF_NUMA_SECCOMP`. It creates a fresh
receipt directory per container start. Compose's service schema has no standard
`cpuset_mems` field: its inherited allowed memory nodes are checked by bootstrap;
for an explicit memory-node cgroup union use the direct Docker recipe below
(`--cpuset-mems`) or the qualified campaign. Regenerate/requalify after changes
to GPU identity/order, topology, CPU/memory allowances, image or security policy.

## Serve the original checkpoint

Stop the existing GPU consumer before loading a second full model. Keep its
container and immutable image for rollback. Replace the example model path with
the first shard (a metadata-only first shard is supported); all sibling shards
must be present. The model mount remains read-only.

```bash
: "${TF_MAX_PENDING_REQUESTS:?Set a positive finite unfinished-request limit}"
: "${TF_MAX_HTTP_CONNECTIONS:?Set a positive finite HTTP connection limit}"
: "${TF_NUMA_PLAN:?Generate the sealed target-image plan first}"
: "${TF_NUMA_PLAN_SHA256:?Set the sealed plan hash}"
: "${TF_NUMA_CPUSET:?Set the plan CPU union}"
: "${TF_NUMA_MEMSET:?Set the plan memory-node union}"
: "${TF_NUMA_SECCOMP:?Generate the worker-purpose policy first}"
TF_NUMA_RECEIPTS=$(mktemp -d /absolute/writable/numa-receipts.XXXXXXXX)
docker run -d --name tensorfold-flash-next --gpus all --ipc host \
  --cpuset-cpus "$TF_NUMA_CPUSET" --cpuset-mems "$TF_NUMA_MEMSET" \
  --security-opt "seccomp=$TF_NUMA_SECCOMP" \
  --ulimit memlock=-1:-1 --ulimit stack=67108864 --ulimit core=0 \
  -p 127.0.0.1:8000:8000 \
  -e PYTHONUNBUFFERED=1 -e TENSORFOLD_NO_UPDATE_CHECK=1 \
  -e TF_GGUF_ASSETS_DIR=/cache/gguf_assets -e NCCL_IGNORE_CPU_AFFINITY=0 \
  -e TENSORFOLD_NUMA_RECEIPT_DIR=/numa-receipts \
  -v "$TF_NUMA_RECEIPTS:/numa-receipts:rw" \
  -v "$TF_NUMA_PLAN:/run/tensorfold-v100/numa/plan.json:ro" \
  -v tensorfold-v100-cache:/cache -v /path/to/models:/models:ro \
  "$TF_IMAGE" /src/tools/launch_cuda_tp.py --gpus "$TF_GPU_UUIDS" \
  --numa-plan /run/tensorfold-v100/numa/plan.json --numa-plan-sha256 "$TF_NUMA_PLAN_SHA256" -- \
  /models/Flash-Next-00001-of-00004.gguf --backend cuda \
  --host 0.0.0.0 --port 8000 --name flash-next \
  --max-pending-requests "$TF_MAX_PENDING_REQUESTS" \
  --max-http-connections "$TF_MAX_HTTP_CONNECTIONS" \
  --context 4096 --parallel 1 --no-drafts --kv-dtype fp16 --no-update-check
```

`launch_cuda_tp.py` supervises ordinary CLI rank processes, exposes one GPU to
each, supplies a shared rendezvous, and retires all ranks on a worker failure or
termination. Rank zero serves HTTP. Use the existing endpoint authentication
options before changing the loopback-only host port publication.

GGUF tokenizer/config assets are reconstructed from the checkpoint into the
cache. The original four files are neither copied nor rewritten. Large routed
experts retain original packed bytes on GPU; bounded decoded tiles feed FP16
matmuls with FP32 accumulation. Ordinary projections are decoded once at load.
PLE remains a bounded, read-only host mapping. At TP8 the actual checkpoint
retains approximately 12.59 GiB of weight tensors per rank, before cache,
workspace, framework allocator and communication overhead.

The baseline command deliberately starts with a bounded context. Admission
uses the smallest rank budget, includes complete quantization blocks at partial
shards and accounts for replicated KV heads. Increase `--context` and
`--parallel` only with the resulting capacity and workload evidence. The explicit optimized profile and its graph qualification are described below.
A graph microtest alone does not establish full-model graph readiness.

For a matching separate stock MTP head, replace `--no-drafts` with
`--drafter /models/mtp-stock --mtp-drafts 2`. The loader accepts the existing
floating checkpoint directory or a shared-target GGUF companion entrypoint.
The current design's first packed candidate is the Unsloth shared-Q8 companion
at the revision and complete-file identity in the current source recipe above.
The distinct SC117 companion and BF16-derived controls require independent
qualification. Verify size and SHA256 in the
[specification](../../ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md#stock-mtp).
Reads and decode staging are bounded. Routed GGUF banks retain their packed
bytes, small projections execute in FP16, and the target embedding/head remain
shared. This importer explicitly selects QSA compression four and token budget
2,048 from the inspected model-config/SGLang policy. The shared companion's
final MTP compression entry is zero; interpreting it as dense attention would
select a different algorithm. The declared QSA policy must be verified against
the reference. Ordered target/draft token IDs must match.
`/stats.capacity_plan.mtp_import` identifies the import policy. CPU import
controls are separate from pending SM70 execution, target-conditioned refresh,
BF16-control comparison, quality, and performance qualification.

Prepare the official BF16 MTP control from only its indexed tensor ranges:

```bash
PYTHONPATH=src python tools/v100_mtp_prepare.py \
  --repository Qwen/Qwen3.8-Flash-Next \
  --revision de4b8e4d43b917e7706784d8bb445c9af86a3540 \
  --out /models/mtp-stock-bf16
```

Run this from the checkout in the verification environment, with exclusive
ownership of the destination. `--source-dir /models/original` instead reads an
immutable local checkpoint. The tool copies original `mtp.*` bytes with an
8 MiB transfer bound, emits tensor/file checksums and source-header identities,
and resumes verified complete tensors from its `.partial` directory. It reads
source metadata and MTP ranges; complete target shards are unnecessary. Its
preparation envelope allows up to 16 GiB of selected payload and temporarily
holds both tensor fragments and the assembled control. The initial official
control contains 31 tensors and 5,214,301,696 payload bytes. Import preparation
does not establish QSA execution parity or transfer quality qualification from
the BF16 control to the quantized companion.
`--kv-dtype int8`, or mixed `--kv-key-dtype`/`--kv-value-dtype` FP16/INT8 pairs,
select the existing INT8 H32 codec and its scales; they do not mean FP8 or
RotorQuant. The `rotorquant-signed128-4` and `rotorquant-signed64-norm4` SM70 paths use
their existing signed bases, packed four-bit centroid indices and FP32 scales.
They have separate measured quantization-quality tradeoffs; see below. Other formats fail before allocating model weights
on SM70.

The maintained [Compose profile](compose.yaml) runs the
[production launch](#production-launch-compose-default) by default: stock MTP,
RotorQuant Q4 KV, 32 complete 262,144-token windows. Set `MODEL_ROOT` to the
host model directory and `GGUF_FILE` to its container first-shard path, export the
[NUMA plan variables](#gpu-local-cpu-and-host-memory-placement), then:

```bash
MODEL_ROOT=/path/to/models GGUF_FILE=/models/Flash-Next-00001-of-00004.gguf \
  docker compose -f deploy/v100/compose.yaml up -d
```

`TF_CONTEXT`, `TF_PARALLEL`, `TF_KV_DTYPE`, `TF_PORT`, `TF_BIND_ADDRESS`,
`TF_MODEL_NAME`, `MTP_DIRECTORY`, `TF_CACHE_VOLUME` and `TENSORFOLD_V100_IMAGE`
configure that profile. With `TF_V100_LAUNCH=reference`, codecs outside the personal
profiles keep `auto` parallel/full-window settings (and an 8,192-token default
window) and require explicit positive `TF_MAX_PENDING_REQUESTS` and
`TF_MAX_HTTP_CONNECTIONS`. Numeric overrides constrain automatic capacity rather
than forcing allocation. Personal INT8/ISO4 settings are resolved by the shared
read-only deployment helper before Python starts; they work with an already-built
verified image and require no SDK rebuild.
GGUF GPU-history slots reserve their full prompt-plus-reply windows.
The optional legacy RAM-indexer path requires explicit numeric settings and
retains its separately documented accounting; it does not inherit unique GPU
history capacity. Other providers' shared-growth contracts remain separate.

## Implementation and evidence

Native operators cover FP16 RMSNorm/RoPE, mixed-GGUF decode and GDN chain/replay.
Shared FP16 family paths cover HC, PLE, routing, causal indexed attention and
cache reads/writes, while preserving FP32 recurrence. Dense/expert adapters
retain the existing weights and forward interfaces. TP8 uses the ordinary NCCL
communicator and per-peer control acknowledgements. Concurrent TP uses the
existing scheduler and per-request state ownership.

Rebuild the image after source changes and validate the installed wheel.
Independent scalar/FP64 oracles, real checkpoint slices, tiny family execution,
and full-model answers have separate evidence scopes in the
[qualification note](../../docs/v100-flashnext-validation.md).

An earlier qualified host deployment used the same profile with `TF_CONTEXT=237598`,
`TF_PARALLEL=6` and `TF_KV_DTYPE=int8`. Its checks exercise bounded real prompts,
not a complete 237,598-token quality benchmark or six simultaneous full windows.
The operator environment pins image digest
`sha256:b223074bfe57d6a4c9a706a49b0eb97ecc0ed73d37ff93170ba419470f655d8d`.
The original service is preserved as a stopped rollback container. During first
startup, `/dev/sda` reported real SATA/Btrfs errors; see the qualification note.


## Select the drafter

Flash Next CUDA accepts `--draft-method auto|mtp|dspark`. `auto` preserves
checkpoint-based selection; explicit methods reject a checkpoint of the other
kind before loading the target. `--drafter` supplies the checkpoint directory.
DSpark currently uses the GGUF SM70 text provider, the complete target vocabulary
and the existing position-keyed target verifier. Stock MTP and DSpark remain
separate providers in the same engine and scheduler. `--no-drafts` selects serial
execution; `--mtp-drafts` controls proposal depth for either provider.

For Compose, keep the stock defaults or set (DSpark needs the reference launch,
since the production launch accepts only stock MTP):

```dotenv
TF_V100_LAUNCH=reference
TF_DRAFT_METHOD=dspark
DRAFTER_DIRECTORY=/models/dspark-checkpoint
TF_DRAFTS=3
TF_DRAFT_CONFIDENCE=0
```

`DRAFTER_DIRECTORY` overrides the legacy `MTP_DIRECTORY` variable; both paths
refer to directories inside the read-only model mount. DSpark checkpoint metadata
and tensor shapes are checked before target payload loading. Greedy, confidence 0,
full-depth proposal blocks may use the admitted graph path; stochastic sampling,
short final blocks and declined graph keys use the ordinary proposal provider.
The target sampler remains the authority in each case. Experimental throughput
and outstanding numerical qualification are recorded in the
[validation note](../../docs/v100-flashnext-validation.md).


## Historical replicated-layout operator profile

Set `TENSORFOLD_SM70_PROFILE=optimized` before starting the ordinary CUDA
launcher, or `TF_SM70_PROFILE=optimized` for Compose. The general default remains
`reference`. The optimized profile checks the pinned Torch/cuBLAS/workspace and
Volta identity plus TP8 Flash Next geometry before admission and payload loading.
Its operator/runtime policy participates in the existing worker agreement.
These qualification results belong to the original replicated history layout.
The adaptive unique-history path currently declines graph capture and retains
its own source/native/model qualification gates.
It selects canonical `packed_exact` experts (R≤32), original shared Dense math,
prepared linears, native family operations and the admitted graph paths for
DSpark and MTP. Native attention is qualified only for local H3/KV1/D256 and
real query ends 65–8192. Other decode windows use the original Torch operator at
each query's actual end and decline unsupported graphs before binding; the
allocated KV window and ordinary context limit remain unchanged.

C21 passed both fixed target-distribution suites 325/389 independently, with
full top-1 agreement; see the [quality record](../../docs/v100-flashnext-validation.md).
Live method/depth performance and final service selection were then still in progress;
the current selection is the [production launch](#production-launch-compose-default).

## Equal full context windows

For adaptive resident GGUF with GPU history on TP1/2/4/8, use
`--parallel auto --kv-full-windows auto`, or supply an integer ceiling.
Every selected lane allocates the same complete admitted window, including MTP or DSpark
auxiliary KV. Normal prefix retirement keeps these allocations. The existing
4GiB device floor remains, with explicit 2GiB serving workspace and protected
cache replacement; graph publication cannot spend those reservations.

For codecs outside the personal profiles below, Compose defaults both
`TF_PARALLEL` and `TF_KV_FULL_WINDOWS` to `auto`.
Counts need not be even or powers of two. The legacy RAM-indexer path uses
explicit numeric counts with N≥2 and its separate admission policy. Modern
providers and the one-GPU automatic expert-pool mode retain their existing
growth/full-window contracts.

## Personal concurrency ceilings

The personal deployment and benchmark launch recipes cap **INT8/Q8 at 24** and
the Q4 profiles (`rotorquant-iso64-norm4-h64`, the Compose default, and the earlier
`rotorquant-iso4-sm70-v1`) at **32** complete windows.
These are administrative ceilings for VRAM headroom, not changes to the generic
hardware solver or evidence that either count is qualified. The solver and
ordinary memory guards can select/refuse a smaller capacity.

| Profile | KV codec | Parallel/full-window ceiling | Default P/H/W at L262144, MTP4 |
| --- | --- | --- | --- |
| Personal Q8 | `int8` | 24 | 48 / 49 / 452986176 bytes |
| Personal Q4 (default) | `rotorquant-iso64-norm4-h64` | 32 | 64 / 65 / 603981568 bytes |
| Personal Q4 (earlier compact) | `rotorquant-iso4-sm70-v1` | 32 | 64 / 65 / 603981568 bytes |

Use the maintained environment example with the same Compose recipe:

```bash
# Set MODEL_ROOT, GGUF_FILE, the NUMA plan variables and the verified image reference separately.
docker compose --env-file deploy/v100/personal-q8.env.example -f deploy/v100/compose.yaml config
docker compose --env-file deploy/v100/personal-q8.env.example -f deploy/v100/compose.yaml up -d
# personal-q4.env.example spells out the default Q4 production profile.
```

`personal_profile.sh` maps missing/`auto` parallel and full-window settings to the
codec's finite ceiling. Explicit positive lower settings remain lower; explicit
values above 24/32 fail before Python/model loading. The effective GPU ceiling is
the minimum of the two settings. Default P is twice that effective count (one
bounded FIFO queue as deep as the active windows); explicit P may be lower, or
higher up to twice the personal ceiling. Queued requests
are not simultaneous active windows. H defaults to P+1 for a monitor; explicit
positive H/W settings remain subject to the existing guards and benchmark
preflight, without a new universal HTTP cap.

Only the pinned SC117 GPU-history full-context262144/MTP4 `mtp`/`auto` profile gets the default
W=P×9437212, using its actual full-prompt input claim. Other contexts/methods must
supply their existing explicit qualified input credit; the helper invents no
input-size formula for them. Context 262144 and MTP depth4 remain these personal
profiles' defaults; explicit context/draft settings are retained. Other codec
profiles are unchanged. Source the same helper before constructing raw Docker or
benchmark server arguments, as in the maintained full-context Bash recipe above.
The Compose helper is a read-only deployment-config bind, not an application,
header or SDK overlay. Never append conflicting ceiling flags afterward.

Native attention scratch is capped at its qualified 8192-token dispatch range,
while KV remains allocated at the full context limit. Longer queries retain
original Torch attention. Targeted large-cache/refusal/replay and fallback
allocation controls passed. Actual full-service allocations and short-prompt
timing are recorded in the C22/Q4 sections below.

## Measured full-window host configuration (C22)

The context-first candidate on this eight-V100 host uses stock MTP depth3,
confidence 0, INT8 KV and three complete 262144-token windows. All eight ranks
materialized three 262148-slot target/MTP caches (8833339008 owned cache bytes
per rank). The R12 concurrent graph workload retained 653821400 bytes within
692445232 bytes of graph room, with no context or reserve reduction.

After building the pinned image and setting existing model/cache variables (this
three-window MTP3 configuration has no tracked production packet, so it uses the
reference launch):

```bash
export TF_V100_LAUNCH=reference
export TF_SM70_PROFILE=optimized TF_CONTEXT=262144 TF_PARALLEL=3
export TF_KV_FULL_WINDOWS=3 TF_KV_DTYPE=int8 TF_DRAFT_METHOD=mtp
export DRAFTER_DIRECTORY=/models/mtp-stock TF_DRAFTS=3 TF_DRAFT_CONFIDENCE=0
docker compose -f deploy/v100/compose.yaml up -d
```

DSpark remains maintained and selectable. Its best depth in the bounded 2/3/7
screen was 3: use `TF_V100_LAUNCH=reference`, `TF_DRAFT_METHOD=dspark`,
`DRAFTER_DIRECTORY=/models/dspark-shadowpa-3f74bdfa`, `TF_DRAFTS=3`,
`TF_PARALLEL=2`, `TF_KV_FULL_WINDOWS=2`, and `TF_CONTEXT=262140`.
The model root must contain the matching pinned checkpoint. Actual memory
admission, native profile pins and rank agreement remain authoritative; these
counts are specific to this checkpoint/host/configuration. Full-window cache
allocation is not a full262K generation or numerical-quality benchmark.

For the same 128-input/512-output quiet greedy screen, MTP D3 measured
52.86/53.29/58.93 decode tokens/s; DSpark D3 measured 50.41/53.92/54.67.
MTP retained 127 prompt tokens on its final repeated prompt; DSpark's two-slot
configuration evicted that prefix. These are configuration screens, not an
isolated-method causal gain or a statistical equivalence claim.100single-request
decode tokens/s remains unmet. All final full-window API cases and plain service restoration/verification
passed; the [validation record](../../docs/v100-flashnext-validation.md)
tracks their final status.

At that checkpoint the plain shipping service was healthy on port 8000 with three
equal 262,144-token windows. Its 128-input/512-output quiet decode measured 54.04/54.42/59.78 tokens/s;
all complete benchmark outputs and three simultaneous responses matched the
qualified candidate. Existing C3 remains stopped for rollback. The finite
closeouts are complete; 100 single-request tokens/s remains unmet.

## RotorQuant Q4 validation

Use `--kv-dtype rotorquant-signed128-4` for both sides, or combine it with
`--kv-key-dtype` / `--kv-value-dtype` to select independent FP16/INT8/Q4 sides.
The descriptor and codec identity are unchanged from the existing fork format.
The V100 implementation uses FP16 working Q/K/V operands with FP32 reductions
and inverse value rotation; it does not invoke Triton or reinterpret INT4 bytes.
Native/same-format live checks and actual four-window allocations passed;
full 714 quantization comparisons and quiet throughput are reported below.
The result is not INT8 quality equivalence.

### Q4 configuration and acceptance

Build/select a Q4-capable verified image first. The old C22 INT8 rollback
image rejects Q4; an existing host `.env` can otherwise keep that old image
pinned. The signed128 Q4 live configuration had four equal full native windows;
`rotorquant-signed128-4` has no personal profile, so it needs the reference launch
and explicit request/connection limits (here the personal profiles' rule: twice the
windows, plus one connection):

```bash
export TF_V100_LAUNCH=reference
export TENSORFOLD_V100_IMAGE=local/tensorfold-v100:rotor-q4-r5
export TF_SM70_PROFILE=optimized TF_KV_DTYPE=rotorquant-signed128-4
export TF_CONTEXT=262144 TF_PARALLEL=4 TF_KV_FULL_WINDOWS=4
export TF_MAX_PENDING_REQUESTS=8 TF_MAX_HTTP_CONNECTIONS=9
export TF_DRAFT_METHOD=mtp DRAFTER_DIRECTORY=/models/mtp-stock
export TF_DRAFTS=3 TF_DRAFT_CONFIDENCE=0
docker compose -f deploy/v100/compose.yaml up -d
```

Each rank materialized four 262148-slot caches (context plus speculation),
8069964032 owned bytes, with the 4 GiB device floor and 2 GiB workspace preserved.
Use `TF_KV_DTYPE=rotorquant-signed64-norm4` for the existing norm-preserving
variant. Both formats force cold preparation in serial and concurrent serving
until prompt-prefix reuse meets same-format identity checks. Request-local KV
caching, MTP, cache precision, copy/resize and mixed-side interfaces remain.
Repeated prompts therefore have cold TTFT rather than the INT8 prefix-hit cost.

Signed128 Q4 passed 21 serial/draft pairs, 4 concurrent replies,SSE,cancellation and
recovery. Short 128-input/512-output greedy decode measured 51.2476/50.2409/
50.2750 tokens/s, with coldprefill1.6512/1.6418/1.6255s. These are descriptive
configuration screens; format/output/cache state differs from the INT8 screen,
so no isolated speed gain/equivalence or global optimum is claimed.
The broader quality suite measuredPPLratio1.006522/top1agreement.974293 for
signed128, versus 1.008041/.976864 for signed64norm; old numerical comparison
gates failed for both. Their native implementation gates passed separately.
Production selection remains subject to the user's quality/latency preference.

The canonical live procedure compares against fresh replies in the SAMEformat,
not old INT8 IDs, and explicitly enforces the current prefix capability:

```bash
python tools/v100_rotorquant_live.py --url http://127.0.0.1:8001 \
  --cases-dir /path/to/frozen-request-data --output-dir /path/to/new-results \
  --parallel 4 --tokens 128 --context 262144 \
  --kv-dtype rotorquant-signed128-4 --prefix-reuse cold
```

For source-relative tool tests inside the verification image (installed wheel
imports, matching `/src` fixtures), use:

```bash
docker run --rm -e PYTHONPATH=/src tensorfold-v100:verified -m pytest \
  -c /verification/pytest.ini -q /src/tests/test_v100_rotorquant_quality.py \
  /src/tests/test_v100_rotorquant_live.py
```

A `/verification/tests` invocation alone lacks the tool-source fixtures; do not
repair installed code to compensate. Build from canonical source and preserve
the source/image identities reported by the quality and live tools.

Q4 DSpark was also checked through real requests. Three full 262140windows
left too little graph room for the longer corpus and the cohort was retired.
The bounded compatible configuration uses3equal245713-token windows with
1GiBgraph allowance, preservingtheexisting4GiBfloor/2GiBworkspace, and passed
all 27 serial/draft/concurrent/SSE/cancel/recovery checks. It is not a claim of
three simultaneous full262KDSpark workloads or of better output quality.

## NUMA-local indexer archive

`--indexer-history ram` replaces full raw GPU indexer history with a bounded
GPU ring and staging buffers plus a lossless FP16 archive in local system RAM.
`--indexer-history gpu` is the default. Attention KV and all pooled indexer
keys remain on the GPU. The archive is independent of the selected KV format
and drafter. TP8 stock-MTP live checks passed four full INT8 windows and eight
260,060-token Q4 windows, including frozen same-format output comparisons,
concurrency, SSE, cancellation and recovery. These are allocation and bounded
workload checks; full-context payloads and RAM/DSpark remain unqualified.
At that checkpoint the host ran INT8 with GPU history and three full native windows;
the preceding throughput measurements use their named configurations.

Each rank resolves its actual GPU UUID/PCI device to a NUMA node, binds owned
anonymous allocations before first write, verifies every backing page, and
registers only bounded transfer stages. CPU archive copies run on that node's
CPUs. Missing placement capabilities fail explicitly. CPU affinity alone does
not establish memory locality. On this host GPUs0–3 attach to node0 and
GPUs4–7 to node1; runtime discovery also supports CUDA ordinal remapping.

Docker's ordinary default seccomp policy blocks the required NUMA operations.
Generate the narrow override from a temporary CPU-only container using this
host's actual default policy and the intended immutable TensorFold image:

```bash
docker run -d --name tf-numa-default --network none \
  --entrypoint /bin/sleep "$TF_IMAGE" 300
sudo python3 tools/generate_numa_seccomp.py --container tf-numa-default \
  --purpose worker --output-directory /absolute/new/numa-profile
docker rm -f tf-numa-default
```

For the new rank-bound V100 recipe use `--purpose worker`, which retains the
archive mapping/query rules and additionally permits only physical static
thread BIND. The archive-only default purpose does not authorize worker
`set_mempolicy` and is insufficient for this recipe. No migration is granted.
It requires neither extra capabilities nor unconfined seccomp. Regenerate and
requalify after changes to Docker/runtime defaults, capabilities or CPU/node
allowances. Keep the selected node in the container's allowed memory set.

For a direct run, add `--security-opt
seccomp=/absolute/new/numa-profile/seccomp.json` to Docker and
`--indexer-history ram` to the TensorFold command. For Compose:

```bash
export TF_V100_LAUNCH=reference  # the production launch requires GPU indexer history
export TF_INDEXER_HISTORY=ram
export TF_PARALLEL=4 TF_KV_FULL_WINDOWS=4
export TF_NUMA_SECCOMP=/absolute/new/numa-profile/seccomp.json
docker compose -f deploy/v100/compose.yaml up -d
```

Use an archive-capable image built from the matching canonical source. The base eight-V100 profile requires worker binding even in GPU-history mode;
its worker-purpose seccomp policy already retains the archive rules for RAM history. Startup reports host
archive/pinned staging reservations separately from GPU cache storage. Preserve
the existing device floor and workspace while selecting equal context windows;
saved raw-history bytes alone do not establish how many full windows fit.

With automatic graphs and every RAM window already materialized, startup may
refine graph room from the minimum physical spare across ranks after the same
device floor and future workspace/copy/snapshot promises. The original header
receipt is retained beside `observed_graph_admission`. Explicit graph ceilings
and GPU-history behavior retain their existing admission policy. This does not
make all graph shapes fit or guarantee unchanged throughput.
