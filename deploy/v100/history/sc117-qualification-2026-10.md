# SC117 on eight V100s: qualification records, October and November 2026

Procedures, candidates and open gates of the Qwen3.8 Flash Next (SC117) lane while it was qualified. The images and environment variables
named here belong to those checkpoints. To serve SC117 today, use the [V100 guide](../README.md#production-launch-compose-default).

**On this page**

- October and November 2026, as written then: [owned-routed qualification](#private-owned-routed-qualification-procedure),
  [v6 source candidate](#current-v6-source-candidate), [source foundation and historical reference](#selected-source-foundation-and-historical-reference),
  [cu126 reference](#historical-cu126-reference), [replicated layout](#historical-replicated-layout-operator-profile),
  [full windows, C22](#measured-full-window-host-configuration-c22)
- [Moved from the V100 guides on 2026-12-25](#text-moved-from-the-v100-guides-on-2026-12-25): [launch and expert layouts](#launch-and-expert-layouts-from-the-v100-guide),
  [prefill rows](#prefill-rows-the-256-row-pilot), [NUMA](#numa-placement-what-was-checked), [Triton 3.8](#triton-38-in-the-first-images),
  [signed Q4](#signed-q4-formats-live-checks), [indexer archive](#indexer-archive-live-checks),
  [source foundation](#source-foundation-identities-and-earlier-stacks-from-the-source-foundation-page),
  [contract driver](#contract-driver-host-controller-and-cap40-verification-the-full-contract),
  [media image](#media-image-builds-and-checks-from-the-media-foundation-page)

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
  --gpus "$P1_RANK_GPUS" --out /qualification-output/new-native-run \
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
[observed graph demand](../../../docs/records/trials/observed-graph-demand.md#intermediate-row-keys)).
A manifest also binds the exact checkpoint inventory, so generate it once per
checkpoint with the serving image and the serving `P1_GGUF_ASSETS_DIR`:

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
`PROVIDERONE_SM70_PROFILE=reference PROVIDERONE_PRIVATE_SM70_GROUPED_DOWN=grouped-v1
P1_SMALL_GATHER_BYTES=262144 PROVIDERONE_PREFILL_ROWS=1024`. The packet is a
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
quality or performance qualification. See [the completed bounded functional run](../../../docs/records/v100-adaptive-validation.md#private-native-owned-sc117-functional-milestone).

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
[A4 physical-stage binding](../../../docs/records/v100-adaptive-validation.md#pp1-physical-stage-admission-a4)
before NCCL/model admission. Expose the intended physical GPU as device zero
in each rank process. Reusing one GPU across ranks, mixing host kernels or
using a different GPU SKU is refused. Supported Docker rank containers use the
shared kernel boot identity, independently of container machine-id. This is
not an NVLink/P2P, NUMA, numerical or performance qualification. Source and fresh
installed CPU controls passed within the documented inherited-fixture limits;
rebuild from the current source before using this admission behavior.

Optional [prepared serving profiles](../../../docs/serving-profiles.md) use
`--serving-profile-root` and the existing runtime endpoint for in-process
model/context/KV/method changes. All-rank readiness and request leases guard
replacement; expected load refusal after retirement remains unavailable until
an explicit retry. This source behavior still requires actual V100 A-to-B-to-A,
quality, capacity and performance qualification on the selected runtime stack.

The [adaptive implementation](../../../docs/records/v100-adaptive-validation.md) changes
GGUF GPU-history admission to computed full-context capacity. Its unique-history
and compact-Planar4 paths require new native/model/quality/performance
qualification; historical live receipts below describe their original layouts.
The [governing specification](../../../ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md)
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

This AMD64 development profile builds the installed ProviderOne wheel with the
SM70 FP16 provider. Original GGUF encodings remain separate from affine/EXL3/
NVFP4 readers. The same family engine, scheduler, HTTP server, prefix states,
sampling and cleanup contracts are used. Full-model validation is recorded in
[the qualification note](../../../docs/records/v100-flashnext-validation.md); do not infer
quality or throughput from the component matrix alone.

Choose finite CPU request and HTTP connection limits explicitly. Adaptive GPU
session capacity does not determine a safe endpoint backlog. The CLI refuses a
missing `--max-pending-requests` or `--max-http-connections` before loading the
model; other providers keep their existing optional limits. A full generation
request limit returns HTTP503 with the existing retry header.

## Current v6 source candidate

The current specification is the normalized maintained copy of the home v6
design (home SHA256 `7c9f724346866cfb89382ee2e30d60d9d827222c347610783b37683ba04e5a8c`).
The published composed CPU application is frozen source tree
`ff1883131180963a1de18bb00c74d6777466dcb9`, local image ID `sha256:fb0ac861483f0bc14bef1f73535d07d358c196c7e9358f76da3390f1434813a8`. Its ordinary installed-wheel
gate passed 5582 tests and 144 subtests (9 documented skips)
across 183 modules, with 707 installed code files equal to the frozen source.
See the [validation record](../../../docs/records/v100-adaptive-validation.md#current-v6-source-and-cpu-evidence).
The [CPU software receipt](../../../docs/records/receipts/verification-v100-adaptive-cpu-20261026.json)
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
The [corrected CPU receipt](../../../docs/records/receipts/verification-v100-sdk-rebind-cpu-20261026.json)
binds commit `2c0b4c4a51fbf2f8370fcccd2980c3e3a77ede2b` and actual client/media/source
identities. The later [portable-policy software checkpoint](../../../docs/records/receipts/verification-v100-portable-policy-cpu-20261027.json)
records a separate 5,707/9/144 run across 187 modules on image `f8f66a9d`, followed
by a mapping-only producer successor at `a39646d1`/image `6daae245`. That successor
reuses the exact application wheel and passed 66 affected controls plus actual
shared-map/software-authority checks; it did not rerun the full 187 modules.
Actual successor target acceptance after GPU work, compiler issue 6111901 and
the hardware/model, quality, physical allocation and performance gates remain open.

After `docker load --input /path/to/reviewed-image-archive.tar`,
`P1_V6_IMAGE` may be the verified local image ID (`sha256:...`). An actual
registry reference (`repository@sha256:...`) is also accepted when published.
A Docker image archive is separate from the frozen source archive; its actual
checksum must be recorded if exported for transfer.
A local Docker `.Id` is the daemon's immutable local image reference. Do not
assume it is the OCI config digest or convert it into an invented registry
RepoDigest. Verify the selected local
image with `docker image inspect --format '{{.Id}}' "$P1_V6_IMAGE"` before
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

### Candidate launch

Supply resource budgets, context, codec and remaining method choices from the
intended qualification profile. Stock MTP depth uses the user-selected default 4
unless explicitly overridden. The personal INT8/ISO4 deployment ceilings below
resolve their existing environment settings before this argument array is built:

```bash
: "${P1_V6_IMAGE:?Set the verified local sha256 image ID or actual registry digest reference}"
: "${MODEL_ROOT:?Set the host directory containing the verified local artifacts}"
: "${GGUF_FILE:?Set the first target shard path under /models}"
: "${MTP_FILE:?Set the verified shared-Q8 MTP companion path under /models}"
: "${P1_CACHE_DIR:?Set a dedicated host cache directory}"
: "${P1_RANK_GPUS:?Set eight physical GPU IDs or UUIDs in rank order}"
: "${P1_KV_DTYPE:?Set the selected supported KV codec}"
source deploy/v100/personal_profile.sh
p1_v100_personal_profile || exit $?
: "${P1_CONTEXT:?Set the declared prompt-plus-reply context}"
: "${P1_PARALLEL:?Set auto or an explicitly qualified session ceiling}"
: "${P1_KV_FULL_WINDOWS:?Set auto or an explicitly qualified full-window ceiling}"
: "${P1_DRAFTS:=4}"
: "${P1_DRAFT_CONFIDENCE:?Set the declared MTP confidence policy}"
: "${P1_MAX_PENDING_REQUESTS:?Set the finite unfinished-request limit}"
: "${P1_MAX_HTTP_CONNECTIONS:?Set the finite HTTP connection limit}"
: "${P1_MAX_WAITING_INPUT_BYTES:?Set the positive FIFO input credit}"
: "${P1_PORT:?Set the candidate HTTP port}"
: "${P1_MODEL_NAME:?Set the served model identity}"

serve_args=("$GGUF_FILE" --backend cuda --host 0.0.0.0 --port "$P1_PORT"
  --name "$P1_MODEL_NAME" --context "$P1_CONTEXT" --parallel "$P1_PARALLEL"
  --kv-full-windows "$P1_KV_FULL_WINDOWS" --kv-dtype "$P1_KV_DTYPE"
  --draft-method mtp --drafter "$MTP_FILE" --mtp-drafts "$P1_DRAFTS"
  --mtp-confidence "$P1_DRAFT_CONFIDENCE" --no-update-check
  --max-pending-requests "$P1_MAX_PENDING_REQUESTS"
  --max-http-connections "$P1_MAX_HTTP_CONNECTIONS"
  --max-waiting-input-bytes "$P1_MAX_WAITING_INPUT_BYTES")
if [[ -n ${P1_OUTPUT_QUEUE_TOKENS:-} ]]; then
  serve_args+=(--output-queue-tokens "$P1_OUTPUT_QUEUE_TOKENS")
fi
if [[ -n ${P1_QUEUE_TIMEOUT_S:-} ]]; then
  serve_args+=(--queue-timeout-s "$P1_QUEUE_TIMEOUT_S")
fi

docker run --rm --gpus all --ipc host \
  -p "127.0.0.1:$P1_PORT:$P1_PORT" \
  -e PYTHONUNBUFFERED=1 -e PROVIDERONE_NO_UPDATE_CHECK=1 \
  -e PROVIDERONE_PREFILL_ROWS="${P1_PREFILL_ROWS:-}" \
  -e P1_GGUF_ASSETS_DIR=/cache/gguf_assets \
  -e TRITON_CACHE_DIR=/cache/triton \
  -e TORCH_EXTENSIONS_DIR=/cache/sm70-source-cu1292-torch2141-cccl35-nccl2323 \
  -v "$MODEL_ROOT:/models:ro" -v "$P1_CACHE_DIR:/cache" \
  "$P1_V6_IMAGE" /src/tools/launch_cuda_tp.py --gpus "$P1_RANK_GPUS" -- "${serve_args[@]}"
```

Use the endpoint's existing key-file authentication before enabling either
principal cap or exposing a non-loopback endpoint. Append the principal options
with explicit values and mount the restricted key file read-only; do not put
key contents in recorded command lines. Image/video input additionally requires
the explicit `--vision --no-graphs --media-profile-manifest` source-bound media
recipe and its complete processor/decoder/placement/replay resource envelope.
The text command above does not qualify those media gates.

The maintained Compose profile accepts `P1_MAX_WAITING_INPUT_BYTES` and appends
that one flag as quoted data. Set it explicitly for a new FIFO profile. Leave it
unset for legacy DSpark, which must omit FIFO-only flags. A missing value in a
new FIFO configuration is still refused by ordinary CLI preflight, without an
inferred fallback. Detailed retention/API launches use explicit argument arrays
as described below and in the serving-profile guide.

### Refreshed source-SDK cache profile

For the refreshed source SDK, use the base profile plus the explicit overlay:

```bash
export PROVIDERONE_V100_IMAGE="${PROVIDERONE_V100_IMAGE:?Set the selected source SDK image}"
docker compose -f deploy/v100/compose.yaml \
  -f deploy/v100/compose.source-sdk.yaml config --quiet
# After the selected SDK/model qualification and resource checks:
docker compose -f deploy/v100/compose.yaml \
  -f deploy/v100/compose.source-sdk.yaml up -d
```

The overlay requires an explicit nonempty `PROVIDERONE_V100_IMAGE` and clears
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
[refresh ledger](../../gb10/history/foundation-refresh-20261111.md) for exact scope and status.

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
See the [source foundation record](../source-foundation.md) for exact artifacts.
The complete application CPU gate on the corrected source/media/client stack
passed at the exact scope recorded above. The later portable and shared-anonymous
mapping policies have separate software evidence and retain all immutable
source/provider checks; see the [audit policy record](../source-foundation.md#portable-build-and-host-audit-policy).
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
docker run --rm --network none -e PYTHONPATH=/src "$P1_V6_IMAGE" \
  -m pytest -c /verification/pytest.ini -q \
  /src/tests/test_cli_retention_options.py /src/tests/test_flashnext_gguf_mtp.py \
  /src/tests/test_retention_wake.py
docker run --rm --gpus all --ipc host "$P1_V6_IMAGE" \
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
[source-built CUDA 12.9 stack](../source-foundation.md). Its source producer,
compile receipts and remaining V100 gates are separate from the historical
wheel-based configuration (removed; see below). A successful old cu126 import or model test
does not qualify the new framework/library combination. No serving-time
dependency fallback is provided.

The additive [CPU media source image](../media-foundation.md) builds the exact
TorchVision/Transformers/PyAV/FFmpeg processor and decoder closure while preserving
the selected source Torch/native providers. Its software inventory and installed
controls do not qualify SC117 vision, service media policies, capacity or V100
execution. It now builds on the CPython 3.15.2 SDK; see its
[recorded CPython 3.15.2 build](../media-foundation.md#cpython-3152-build).

Build the selected development image with the external source artifact context:

```bash
docker build --network=none \
  --build-context source_artifacts=/path/to/foundation-state/release \
  --target verification -f deploy/v100/Dockerfile -t providerone-v100:source-development .
docker run --rm --network none providerone-v100:source-development \
  /opt/providerone-pins/source_foundation.py audit
```

The [source foundation procedure](../source-foundation.md) prepares that bundle and
records the remaining device/compiler/model gates. The historical wheel-based
reference build was removed (see [Historical cu126 reference](#historical-cu126-reference)).

The adaptive native source candidate targets the source-built foundation in
the governing specification. When its protected source installation receipt is
present, owned SM70 JIT modules use its explicitly ordered CCCL/CUTLASS include
roots and actual content/flags cache identity. See the
[preparation and header binding contract](../../../docs/components/execution-profile-manifest.md#opt-in-native-preparation-and-qualification-trials).
The removed wheel-based reference build's source/CPU or compile checks do not
qualify the new source-built stack.

## Historical cu126 reference

The earlier CUDA 12.6 wheel reference recipe (`Dockerfile.cu126-reference`, its `pins.json`,
foundation manifest/constraints and `requirements-*-amd64.lock` files) pinned CPython 3.12 Torch
2.14.1+cu126 wheels that have no CPython 3.15 build. It never qualified the selected source-built
stack and was removed with the CPython 3.15.2 move; its recorded results remain historical evidence
in git history. Build and verify V100 images through the
[source foundation](../source-foundation.md#build-stages) instead.

## Historical replicated-layout operator profile

Set `PROVIDERONE_SM70_PROFILE=optimized` before starting the ordinary CUDA
launcher, or `P1_SM70_PROFILE=optimized` for Compose. The general default remains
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
full top-1 agreement; see the [quality record](../../../docs/records/v100-flashnext-validation.md).
Live method/depth performance and final service selection were then still in progress;
the current selection is the [production launch](../README.md#production-launch-compose-default).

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
export P1_V100_LAUNCH=reference
export P1_SM70_PROFILE=optimized P1_CONTEXT=262144 P1_PARALLEL=3
export P1_KV_FULL_WINDOWS=3 P1_KV_DTYPE=int8 P1_DRAFT_METHOD=mtp
export DRAFTER_DIRECTORY=/models/mtp-stock P1_DRAFTS=3 P1_DRAFT_CONFIDENCE=0
docker compose -f deploy/v100/compose.yaml up -d
```

DSpark remains maintained and selectable. Its best depth in the bounded 2/3/7
screen was 3: use `P1_V100_LAUNCH=reference`, `P1_DRAFT_METHOD=dspark`,
`DRAFTER_DIRECTORY=/models/dspark-shadowpa-3f74bdfa`, `P1_DRAFTS=3`,
`P1_PARALLEL=2`, `P1_KV_FULL_WINDOWS=2`, and `P1_CONTEXT=262140`.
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
passed; the [validation record](../../../docs/records/v100-flashnext-validation.md)
tracks their final status.

At that checkpoint the plain shipping service was healthy on port 8000 with three
equal 262,144-token windows. Its 128-input/512-output quiet decode measured 54.04/54.42/59.78 tokens/s;
all complete benchmark outputs and three simultaneous responses matched the
qualified candidate. Existing C3 remains stopped for rollback. The finite
closeouts are complete; 100 single-request tokens/s remains unmet.

## Text moved from the V100 guides on 2026-12-25

The guides now describe how to use what exists. The results, build identities and open gates that stood between the instructions are
below, in the words of their time. "Current", "now" and "pending" mean the day the text was written, and "above" and "below" the page it came from.

### Launch and expert layouts (from the V100 guide)

The Compose service that gave the [measured table](../README.md#measured) ran the source of that day on image 4b2661d8.

The ordinary fixed-profile HTTP source path now derives a shared host-payload
allowance from the existing physical/cgroup guard after fixed obligations.
Existing request/socket/body/cache/context limits remain in force. Phase grants
precede allocation; worker, response and error owners retain credit until their
consumers retire. The maintained CLI initializes one App exclusively before
publishing its listener; concurrent App construction on one engine is unqualified.
This source checkpoint still needs an installed-image admission/smoke test before
the short throughput run. See [source checks and limits](../../../docs/records/v100-adaptive-validation.md#ordinary-http-phase-credit-integration).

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
[A3 qualification status](../../../docs/records/v100-adaptive-validation.md#pp1-expert-partitions-a3).

Flash Next CUDA and this Compose candidate now default to four MTP drafts
(`P1_DRAFTS=4`); explicit `--mtp-drafts`/`P1_DRAFTS` values remain overrides.
Other model families use their own defaults. The first controlled HTTP
success used explicit depth 6 on source `d48e96a1`, before this default change;
it does not qualify the new depth 4 profile. See [the installed diagnostic](../../../docs/records/v100-adaptive-validation.md#first-controlled-sc117-http-success).

An explicit owned-expert native ETP4 component now separates routed width160
from shared-expert TP8 width80. It maps global router IDs on device and supports
the caller's FP16 or FP32 slot storage before the existing FP32 partial/reduction
boundary, with caller-owned route/activation scratch. The Compose production launch selects it
through the owned-routed parent below; the plain `providerone serve` CLI has no flag for it.
Target/method peak admission, selected-SDK integrated compilation and native
SM70 execution, model quality, capacity and matched performance remain required
before selection. A separate offline component compile/load is recorded in the
[source-build evidence](#executed-fresh-bootstrap). Whole-model
graphs remain disabled for the reference ETP4 and unique-history paths. See
[the current TP8/ETP4 work](../../../docs/records/v100-adaptive-validation.md#tp8etp4-one-server-native-component).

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
[workspace ownership and qualification limits](../../../docs/records/v100-adaptive-validation.md#prepared-tp8etp4-execution-and-workspace).

### Prefill rows: the 256-row pilot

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
73.785% less time. Keep `P1_PREFILL_ROWS=256` in the Compose project's `.env` or
exported launch environment for repeated dev use. Longer-prompt/inference
performance and other profiles are not qualified. See [the measured scope](../../../docs/records/v100-adaptive-validation.md#prefill-row-development-pilot).

### NUMA placement: what was checked

The worker profile preserves the captured default and archive rules, adding
only `set_mempolicy` with `MPOL_BIND|MPOL_F_STATIC_NODES` (32770). UID1000 with
zero effective capabilities passed real node0/node1 affinity, policy readback,
local anonymous-page and fork/exec inheritance checks; Docker's unmodified
filter returned EPERM. This needs neither `SYS_NICE`, privilege, unconfined
seccomp nor a package installation on the audited image (`libnuma1` is present).
A different image/capability/default policy requires fresh derivation and
validation. Do not substitute a profile derived for a different native-host
capability envelope.

The actual eight-GPU Torch/CUDA/NCCL placement gate passes. The frozen Source18 ProviderOne reference also passed six bounded
requests with all 24 full 262,144-token Q8 windows, MTP4 and paid graph replay: all 24 placement receipts validated before generation
and remained unchanged through clean retirement. The same image/NUMA authority also passed maximal 1Cat and capture-only GDN Value8
checks with matching complete six-case IDs. The source/image identities and remaining quality and performance gates are recorded in the
[development checkpoint](../../../docs/records/development-checkpoint.md#required-numa-deployment-region). Shared file-cache pages and
necessary TP8 cross-socket/NVLink traffic are not claimed to disappear.

### Triton 3.8 in the first images

Its old explicit cache command above is a legacy launch, not a command for the
refreshed SDK; use the new overlay for that image.
Its broad hardware matrix lists CC8.0+, but
[maintainers distinguish the best-effort pre-Ampere FMA path from MMA-v1 removal](https://github.com/triton-lang/triton/pull/5066).
Actual V100 real-shape partial checks support that specific path, not every
Triton kernel or the full SC117 model. Preserve the original fused operation
contract; the separate-rounding Torch reference is not an equivalent substitute.
Triton 3.2's older CC7.0 matrix is a deferred alternative needing its own
compatible dependency/ABI/numerical qualification, not an in-place SDK swap.
See [the scoped source and operator evidence](../../../docs/records/v100-adaptive-validation.md#sm70-fp32-moe-partial-dispatch).

### Operators and an earlier deployment

Native operators cover FP16 RMSNorm/RoPE, mixed-GGUF decode and GDN chain/replay.
Shared FP16 family paths cover HC, PLE, routing, causal indexed attention and
cache reads/writes, while preserving FP32 recurrence. Dense/expert adapters
retain the existing weights and forward interfaces. TP8 uses the ordinary NCCL
communicator and per-peer control acknowledgements. Concurrent TP uses the
existing scheduler and per-request state ownership.

An earlier qualified host deployment used the same profile with `P1_CONTEXT=237598`,
`P1_PARALLEL=6` and `P1_KV_DTYPE=int8`. Its checks exercise bounded real prompts,
not a complete 237,598-token quality benchmark or six simultaneous full windows.
The operator environment pins image digest
`sha256:b223074bfe57d6a4c9a706a49b0eb97ecc0ed73d37ff93170ba419470f655d8d`.
The original service is preserved as a stopped rollback container. During first
startup, `/dev/sda` reported real SATA/Btrfs errors; see the qualification note.

### Signed Q4 formats: live checks

`rotorquant-signed128-4` and `rotorquant-signed64-norm4`, before the `iso` formats replaced them. Image of the time:
`local/providerone-v100:rotor-q4-r5`; the older C22 INT8 image refuses Q4.

- The implementation uses FP16 working Q/K/V operands with FP32 reductions and inverse value rotation; it does not use Triton.
- Each rank materialized four 262148-slot caches (context plus speculation), 8069964032 owned bytes, with the 4 GiB device floor and
  2 GiB workspace preserved.
- Signed128 Q4 passed 21 serial/draft pairs, 4 concurrent replies, SSE, cancellation and recovery.
- Short 128-input/512-output greedy decode measured 51.2476/50.2409/50.2750 tokens/s, with cold prefill 1.6512/1.6418/1.6255 s. These
  are descriptive configuration screens; format, output and cache state differ from the INT8 screen, so no isolated speed gain,
  equivalence or global optimum is claimed.
- The broader quality suite (714 comparisons) measured PPL ratio 1.006522 / top-1 agreement .974293 for signed128, against 1.008041 /
  .976864 for signed64-norm. The old numerical comparison gates failed for both; their native implementation gates passed separately.
  The result is not INT8 quality equivalence.
- Both formats prepare every prompt cold, in serial and concurrent serving, until prefix reuse meets same-format identity checks. The
  live procedure compares against fresh replies in the same format, not old INT8 ids.
- Q4 DSpark was also checked through real requests. Three full 262140-token windows left too little graph room for the longer corpus and
  that run was stopped. The bounded compatible configuration uses 3 equal 245713-token windows with a 1 GiB graph allowance, keeps the
  4 GiB floor and 2 GiB workspace, and passed all 27 serial/draft/concurrent/SSE/cancel/recovery checks. It is not a claim of three
  simultaneous full 262K DSpark workloads or of better output quality.
- Native attention scratch is capped at its qualified 8192-token dispatch range, while KV remains allocated at the full context limit.
  Longer queries retain original Torch attention. Targeted large-cache/refusal/replay and fallback allocation controls passed.

### Indexer archive: live checks

TP8 stock-MTP live checks passed four full INT8 windows and eight 260,060-token Q4 windows, including frozen same-format output
comparisons, concurrency, SSE, cancellation and recovery. These are allocation and bounded workload checks; full-context payloads and
RAM/DSpark remain unqualified. At that checkpoint the host ran INT8 with GPU history and three full native windows. On this host GPUs 0-3
attach to node 0 and GPUs 4-7 to node 1.

With automatic graphs and every RAM window already materialized, startup may
refine graph room from the minimum physical spare across ranks after the same
device floor and future workspace/copy/snapshot promises. The original header
receipt is retained beside `observed_graph_admission`. Explicit graph ceilings
and GPU-history behavior retain their existing admission policy. This does not
make all graph shapes fit or guarantee unchanged throughput.

### Source foundation: identities and earlier stacks (from the source foundation page)

The active [2026-11-11 GPU foundation refresh](../../gb10/history/foundation-refresh-20261111.md)
now includes this `volta-sm70` CUDA12.x source pipeline. It is separate from the
`modern-cuda13` GB10/discrete workflow even when both hosts are AMD64.
New source/SDK candidates and pristine-base protection changes remain pending
their own build/native/model qualification; the historical receipts below retain
their original identities. Preserve original base SDK/compiler bytes during the
refresh rather than applying the older NCCL-removal step without its replacement
provider/capture contract.

The original foundation research and producer pins recorded specification SHA256
`479727e5e112995c3f4edff88747365efc33da2fe676d4e58dd7faf32b31991a`.
The corrected rebind follows the [current adaptive-inference specification](../../../ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md):
home SHA256 `7c9f724346866cfb89382ee2e30d60d9d827222c347610783b37683ba04e5a8c`,
maintained normalized SHA256 `5ccbbb27cdd1ccbf2d04fb63b1036937aa304b1bc9af93cf6bb01c80f2f0519a`.
The stack is a source-build candidate. Compilation, metadata import, native
SM70 object coverage and device/model qualification are separate evidence.
No old cu126 wheel result qualifies this combination.

The earlier R580.196.07 driver was an investigated historical candidate, not a
selected host update or a claim of the latest driver. No host driver installation
is part of this refresh.

The new owned source candidate is
`05adb434bd30d298eb408a72420b0496ee05f8e3`, rebasing the recorded
[owned ATen/socket corrections](../framework-patches/0001-owned-aten-and-socket-corrections.patch)
onto the exact published nightly source. The actual 64-job bootstrap compilation
graph, cold setup and five-path Spin/lintrunner checks passed; the maintained
finalizer produced this exact owned Git HEAD with exit0 and post-source capture.
Post-commit wheel/Git-metadata rebuild and final SDK/device/model gates remain
separate. Arbitrary later main380126 is not selected: it removes the required
synchronous TCPStore backend. The selected published09b29 retains that backend.
Genuine upstream dependency metadata, including six, remains intact.

The corrections preserve relocatable ATen CMake installation and use the actual
socket address/host-order port, local lookup results and a relaxed atomic DNS
policy flag for diagnostics. They do not address compiler issue6111901. New
framework/native resources, actual loaded providers and selected model behavior
still require their own source/runtime/device evidence; changing a version
string is not ABI qualification.

The previous owned `04cf2557f315a350e7eea7ab064288def65db75a` over upstream
v2.14.1 remains the historical installed-SDK control. Earlier `5ab14ac` and BF65
candidates and their rejected socket/source-workflow evidence remain preserved.
The [shared refresh ledger](../../gb10/history/foundation-refresh-20261111.md) binds exact
source comparisons, fork/patch inventories, failures and current gates.

New source-SDK model launches use
`docker compose -f deploy/v100/compose.yaml -f deploy/v100/compose.source-sdk.yaml`
after their required qualification/resource checks. The overlay clears only the
old explicit Triton cache override so the new image's checked namespace applies;
the legacy base profile/recovery cache stays intact. See the
[new source-SDK launch profile](#refreshed-source-sdk-cache-profile).
Compose render and create/inspect-only environment checks must precede target
launch; image construction does not imply model qualification.

#### Triton 3.9 and the lint tools of the first builds

`Dockerfile.source-builder` supplies build tools, profilers and the pinned CUDA base.
The Python build lock is generated by `source_foundation.py render-build-tools`
from an actual native pip report. Its bootstrap lock comes from that same report.
Binary Torch/TorchVision/Triton/NVIDIA wheel providers are rejected from this
source-build tool closure. The refreshed runtime closure selects Triton 3.9.
The preserved MTP FP32 MoE partial is an actual restricted Triton GPU consumer;
its original ordered-FMA route needs pinned-source and SM70 real-shape
qualification. Import success or the native Half family selector does not qualify
that route, and regular upstream CC8+ support is not a blanket Volta claim.
Actual restricted-FMA component checks through R160 passed bitwise against an
independent C99 fmaf oracle with protected 12.9 ptxas/libdevice. The final installed
SDK also passed all six scoped cases with its checked persistent compiler/cache
bindings. Full model and other native/collective qualification remain separate.
The closure has no binary Torch/TorchVision or NVIDIA/CUDA provider wheels. The framework wheel
is produced from canonical source with the selected native providers. The text
profile does not require TorchVision; its old CUDA 12.6 provider is not imported.

Lint tooling has a separate pinned environment. The historical SDK used the
following tooling; the refresh's lint interpreter is now the pinned CPython 3.15.2
(`lint_python` in `source-pins.json`), and its earlier Python 3.11.18 tool-lock
selection and actual lint execution remain recorded in the shared ledger. Historical Spin 0.18 requires Click below
8.4, whereas the application's HF Hub requires at least 8.4.2. The lint environment
uses Spin 0.18, UV 0.11.15, lintrunner 0.12.7, cmakelint 1.4.1 and the pinned host
codegen prerequisites. The supported `spin quicklint -- -a <paths>` dispatches
actual `lintrunner -a` on the uncommitted patch before a fork commit. Its managed
Python 3.10.20 interpreter (20260510 build) has separate URL/bytes/SHA256 pins.
The builder installs the selected CPython 3.15.2 standalone archive unchanged at
`/opt/python3.15` (see [the 3.15 runtime notes](../python315-runtime.md)); its producer
venv (`/opt/source-venv`), the Spin lint venv, the framework build and the runtime
`/opt/venv` all use it, and the bundle no longer carries Ubuntu's Python 3.12. The
separate [media image](../media-foundation.md#cpython-3152-build) uses the same interpreter.

The refreshed `lint-prepare` uses UV's supported local registry to select the
exact pinned HTTPS PBS CPython 3.15.2 (build 20261110) URL and whole-file hash from
`source-pins.json` `lint_python`.
That managed-Python preparation requires bounded HTTPS access or an already
verified UV-managed cache before the offline finalizer/lint phase. Merely staging
the archive in the release bundle does not make UV install it offline; the
maintained workflow does not directly unpack it into UV internals. The source
image's offline APT/wheel construction remains separately enforced.

#### Acquiring the inputs: receipts

The historical acquisition below explicitly used Ubuntu's25 October2026 snapshot
because an original live archive URL returned 404. The refreshed recipe uses the
actual selected manifest URLs; an older snapshot cannot supply newer packages.
When needed, an explicit `--ubuntu-snapshot` changes only Ubuntu APT acquisition
URLs while preserving names, byte counts and hashes. NVIDIA and Python inputs
retain their recorded URLs. The receipt records each
original/effective URL and timestamp, including which artifacts were cache hits.
There is no automatic source or version substitution. See the
[official snapshot service](https://snapshot.ubuntu.com/) for its UTC URL format.

Bootstrap staging and existing producer/inventory/install controls passed 86
containerized tests with two selected-SDK-receipt skips; required deployment
controls passed 194 cases. Configured Ruff passed. The CPU verification image
uses an explicitly supplied read-only Git 2.43 tool and the producer's declared
`MAX_JOBS=4`; these tool prerequisites do not change source guards. Actual
pinned-payload acquisition, SDK build and native/device qualification remain
separate gates. Commands, initial missing-tool/build-environment failures and
the final passing controls are retained under
`providerone-alignment-20261106/native-sdk-v1`.

Actual staging at source checkpoint `3139be4e` verified all 197 destinations,
1,476,052,040 logical bytes. The maintained CLI was exercised against 196
verified cache entries and a missing CA package, which it downloaded from the
explicit snapshot and verified afresh. The receipt SHA256 is
`b9f86a8e7d79bc8db4b9b2e2fe9c416855a79b908820a9226f6d7702cdfc1b1d`;
its source-input hashes and original/effective URL mapping are preserved in
`native-sdk-v1/remote-acquisition-v2`. The preceding full acquisition and Ubuntu
recovery records remain separately identified. This proves the staged input
bytes and recovery path, with no SDK or native execution claim.

The subsequent offline source-builder image build completed successfully in
164.41 seconds from checkpoint `3139be4e`, using the verified local bundle and
the unchanged generated Dockerfile. Its local image ID is
`sha256:9344978748e6eac9b9323b332b2feadb71e151ed217e0984466161f1a24dc451`.
The pinned base was observed as AMD64 with nvcc 12.9.86 and GCC 13.3.0. This
reproduces the builder environment; framework/NCCL source builds, exported SDK
audit, native compilation and real V100 qualification remain separate work.

#### Build jobs and resources of the prototype

The earlier development prototype used 4 CPU cores and 36 GiB RAM. The 64-job ceiling followed the build target; it is not a universal
hardware limit or a measured speed result.

#### The fixed Ninja

Active V100 source build/runtime/lint and media closures select the official
Python distribution `ninja==1.13.2`. Its AMD64 wheel is 183,365 bytes, SHA256
`65a24341b5ac09fcadcc37082660be40a94174e51a937fabf6e2cae26225fa2c`.
[Ninja 1.13.2](https://github.com/ninja-build/ninja/releases/tag/v1.13.2)
contains [fix 2690](https://github.com/ninja-build/ninja/pull/2690): interrupted
waits set a failure status, and the command-result status is initialized.
Ninja 1.13.0 could instead report success after interruption. The observed
interrupted framework wheel/export remains held; its formal exit 0 does not
establish a completed graph or a valid replacement SDK. Historical receipts
retain their original scope and are not rewritten.

Regenerate the build-tool, runtime, lint and lint-script closures from actual
native AMD64/CPython 3.15 resolver reports, with all other exact pins retained (`render-build-tools`
and `render-runtime` take `--pins`). The rest of this paragraph records the
historical CPython 3.12 Ninja-only update. `render-build-tools --constraints`
also emits the media build constraints from the same report. Bootstrap locks
contain only packaging/pip and must remain byte-identical for this Ninja-only
update; the generated source-builder Dockerfile is unchanged. Reusing its
existing image therefore does not claim a new baked-in Ninja: the selected
build tool is installed into the owned `/work/venv` by `prepare`, with fresh
actual provider receipts. Final runtime/media images consume their updated
full locks and retain their normal artifact/audit gates. Installed binaries or
vendored sources are not patched in place.

The isolated native tool gate passed with the exact 370,448-byte executable,
SHA256 `08639e194fffa7f08b259fc4abfa4803aff66b64de52549cee42ec527d55cea6`,
and the authentic CLI string `1.13.2.git.kitware.jobserver-pipe-1`. The package
version remains 1.13.2; the suffix is recorded, not mistaken for another tool.
A normal `-j2` graph exited 0, while real SIGINT/SIGHUP/SIGTERM cases each
exited 130, retained a completed dependency, removed both active partial outputs
and retired all owned children. These are isolated tool regressions, not a
24-job framework build or final SDK pass. The earlier bare-version assertion
failure stopped before cases ran and is retained as a fixture correction,
with no installed-binary or guard patch.

Actual native AMD64/Python 3.12 reports regenerated all five closures without
changing any non-Ninja package row. Both bootstrap locks and all three generated
Dockerfiles stayed byte-identical, preserving the source-builder image `934497`
input contract. Full report/tool proof is retained in
`ninja-fixed-tool-v1/fixed-tool-native-prerequisite-gate-v1.json`, SHA256
`c45da7c920ab43aa41f8ade675570781fff39b6b10bc675ff3317673959db0a5`.
The canonical `verify-ninja` CLI also passed against that private native tool
with unchanged helper/report bytes; its actual tool receipt SHA256 is
`be65b5bcdf047d16c74ad555ecaeec5c85b0b9ef9d7aa049e7ae9f8541b2953d`.
No SDK environment or source cache was mounted or changed by these checks.
A new completed framework/SDK artifact is still required before promotion.

The fresh-bootstrap repair passed 59 affected tests on native AMD64 tooling.
The broader five-module producer/input/install batch passed 112 tests and 17
subtests, with two selected-SDK-receipt skips; required deployment controls
passed 194 cases. Ruff and shell syntax checks passed. Real temporary Git
repositories and a small independently configured CMake/Ninja project exercise
resume, inventory and finalization contracts; external Spin execution is a test
boundary stand-in. These controls do not replace the actual upstream editable
build, lint or final SDK audit. Initial executable-fixture failures on a `noexec`
test tmpfs and the unchanged-source retry are retained in
`native-sdk-bootstrap-v1` under the private audit root.

#### Executed fresh bootstrap

The following records the earlier bootstrap checkpoint. A subsequent genuine
final source build/export from `e90caf58` produced the protected installed SM70
SDK image `sha256:a24a579e3ffd2a1ead0def6b0d68947d94796135c00c946e8440ebe1f47c5015`.
Its installed software audit and two runtime CPU tests passed; the normal
guarded native ETP4 loader then passed 49 component cases on `V100_HOST` GPU0.
The earlier interrupted-tool generation remains quarantined. This advances
software/component evidence, not full-model or compiler-issue qualification.
See [the exact final artifacts and remaining gates](../../../docs/records/v100-adaptive-validation.md#installed-sm70-sdk-and-native-etp4-component).

The fresh producer was then exercised with driver commit
`9d65b43df4fe1667ae38a96382801858f108e450` on native AMD64. All four source
closures passed their pinned byte inventories. NCCL 2.32.3 compiled successfully;
its library contains 56 SM70 objects and 20 upstream specialized SM100 objects.
The genuine editable framework build completed
in 8,742.35 seconds. Full Spin checks on all five patched paths passed before
the producer created the exact `04cf2557f315a350e7eea7ab064288def65db75a`
commit and verified all four final source inventories.

Spin regenerates Python version metadata before that commit, so those files
alone do not establish a postcommit native build. At that checkpoint,
release-wheel execution was held for instruction clarification. Rerunning the
permitted `framework-bootstrap` stage under the finalized commit refreshed genuine
CMake, Git and CUDA metadata without clearing the bootstrap export barrier. This
postcommit editable build completed a 17-step incremental graph in 212.49
seconds. A separate canonical `capture-sources` then refreshed the actual
generated-input receipt. Both source and installed version metadata report
`2.14.1+tfcu129sm70`, Git `04cf2557` and CUDA 12.9; the generated native macros
and compiled configuration also report that commit.

A subsequent containerized CPU readback passed in 8.84 seconds with CXX11 ABI
enabled, the exact CPU result `[2, 3, 4]`, and CUDA uninitialized throughout.
Mapped library hashes matched the owned NCCL library and pinned C++ runtime.
The canonical TP8/ETP4 `gguf_ops.cpp` and `gguf_ops.cu` also passed a separate
offline diagnostic compile/load in 112.79 seconds through public
`torch.utils.cpp_extension.load`, using the runtime math flags and explicit
SM70 code generation. The extension exported `experts_owned` and contained an
SM70 cubin. Complete source/header/tool identities matched before and after,
and all 58 common and 11 required mapped library identities matched the CPU
gate. CUDA remained uninitialized and no kernel was invoked. Normal ProviderOne
device checks and runtime loaders were unchanged. Standalone `ldd` could not
resolve five Torch libraries in its separate process; the actual
Torch-preloaded Python process resolved every required identity. This
diagnostic extension is not a self-contained deployment artifact. The earlier
manifest/Ninja identity refusal and its measured-environment correction remain
preserved alongside the accepted attempt.

The private audit root retains the full logs and immutable earlier build
metadata; the principal receipt identities are:

| Receipt in `native-sdk-bootstrap-v1` | SHA256 |
| --- | --- |
| `executor-framework-bootstrap-gate-v1.json` | `616245c1638c78e09173baa63c12f9f9404eeb0ac3af334c2b67286b255b4ff3` |
| `executor-finalize-gate-v1.json` | `46d89789d97d886b80abb348dfee909919b5a6bf6038d140a00f9b95374b129c` |
| `executor-framework-postcommit-gate-v1.json` | `fdd7a17a8beee67c75edae47bcaf3d0f9fa07ee25d953eaca9b65a8ea8977108` |
| `executor-postcommit-cpu-readback-gate-v1.json` | `2063724d2dbd7cc6b82a5f20c08e09a699255f791314fa3dcfe7ccd7b73d5c93` |
| `executor-diagnostic-compile-gate-v2.json` | `ffb2d4820f742c7f69fa22f54025d4ad45987b9af7dd691aeb1c306a5dd570fe` |

These were native build, source and CPU-load results. At that checkpoint the bootstrap
marker remained present and no final release Torch wheel had been produced. They do
not establish final installed-SDK audit, compiler-issue disposition, V100 kernel
correctness, model quality, capacity or performance. Retained compiler/layout,
link-hygiene and pinned-tool deprecation advisories are not suppressed; later
consumers must preserve the compatible compiler/layout contract.

The initial producer bootstrap used the pinned CUDA image and recorded Ubuntu
24.04 APT inputs to acquire the tool environment. Its exact added package bytes
were then frozen in the artifact bundle and the generated builder was rebuilt
with networking disabled. Python URL/hash locks retain resolver provenance;
their generated offline counterparts select the same local wheel bytes.
`source_foundation.py render-dockerfiles` owns both selected Dockerfiles.
The old CUDA 12.6 wheel recipe was removed with the CPython 3.15.2 move (see git history).

The [additive media procedure](../media-foundation.md) retains the original build
receipt and audited provider bytes while applying a separately identified audit
policy for source-built CPU consumer extensions. It preserves the previous
producer/installation evidence and verifies it before publishing the new audit
manifest. This does not claim that the existing framework was rebuilt under the
new audit producer or transfer any compiler/device/model qualification.

At that checkpoint, the corrected 04cf framework build recorded the then-current
producer directly; it does not inherit that historical strict-policy build identity. Its complete
source inventory SHA256 is
`7a44b2fe45b25ea967f869bd94abc7c18d218f4575b6c031d008dee4fb6d4112`.
The 222,923,385-byte whole wheel has SHA256
`7bb0c6cf42736ef4abcaa58c962423c65315f91c124353b5b46ddc76d82faac6`;
the completed-build receipt SHA256 is
`779ce85651c6236be2874a9b478d04ac1c8560a712b8632bd300792e83cd4c24`.
The corrected source SDK is local image ID
`sha256:eb09ff449dba6acc89d7207547a10b767adde592f47fef839f33dc98f269df28`
(`providerone-v100:source-socket-04cf2557`), 23,004,442,479 uncompressed bytes.
This is its observed local OCI index identity, with no registry publication claim.
The consumer recipe `Dockerfile.binding-verification` that rebuilt the
application wheel onto that SDK was retired with the CPython 3.15.2 port: its
cp312 base cannot install the cp315 wheel, and the pipeline's
`Dockerfile.application-wheel` now builds the application image.
Upstream Spin/lintrunner, direct native normal/failed IPv4/IPv6 formatter and
concurrent controls passed. Actual new-wheel IPv4 Store SET/GET/delete and
normal/forced numeric endpoint checks matched independent kernel endpoints.
Actual IPv6 Store execution remains unrun on the development host, whose IPv6
socket creation returns `EAFNOSUPPORT`. The immutable SDK's actual CPython
3.12.3, GCC 13.3, CXX11 ABI1, Linux x86_64/64-bit pointers and exact loaded
2,592,224-byte GCC14 runtime content match the retained guard. These CPU controls
do not transfer the earlier application's installed CPU result or clear any
V100/compiler/model/resource/quality/performance gate.
The fresh [corrected application CPU receipt](../../../docs/records/receipts/verification-v100-sdk-rebind-cpu-20261026.json)
records its independent 5,582/9/144 installed result on this stack. That image's
target source audit rejected runtime-dependent CPU/configuration display
metadata (AVX2 development host versus AVX512 target). The separate
[portable policy](../source-foundation.md#portable-build-and-host-audit-policy) retains the historical
failure and all original bytes; its software evidence does not authorize an
audit bypass, AVX2 forcing or mutation of a previously sealed manifest.

The first source configuration using inherited NCCL 2.27.3 was stopped after
inspection established the wrong provider. Its log and cache remain reference
evidence. The corrected attempt links the owned 2.32.3 source output. It is not
valid to repair the old binary by overriding a library after wheel installation.

#### Collective fixture and Store backend

The maintained four/eight-rank collective fixture now passes `use_libuv=False`
explicitly and verifies the owned Store/cohort through the existing comm API.
This matches the adaptive SM70 engine's owned native-listener contract. It does
not establish that the default backend is unavailable. The earlier fixture
explanation attributed its failure to `USE_LIBUV=OFF` and a `True` constructor
default; that explanation must not be applied to the current installed image.
On immutable application image
`031b609d6ae1aa0709f1b23a4d30c571839d8e45db90c0d69793b5dafcf58d14`,
with owned Torch `04cf2557` and the unchanged protected foundation, a CPU-only
single-rank loopback probe successfully constructed and used both the default
Store (`libuvBackend=True`) and explicit `use_libuv=False` Store
(`libuvBackend=False`). Both containers retired normally without CUDA
initialization. This is measured constructor/set/get behavior, not a compiler
flag audit, eight-rank proof or explanation of the unresolved owner-graph stall.
No SDK pin, runtime default or oracle is changed. After independent
status-fixture defaults were repaired, 42 CPU controls and both physical
four/eight-rank GPU cases passed with no skips using the editable Torch closure.
The first fixture failure remains preserved. This is communication correctness
and retirement evidence, not NCCL throughput, model/native ETP4 or final SDK
qualification. See [fixture evidence and limits](../../../docs/records/v100-adaptive-validation.md#collective-fixture-store-backend).

#### Physical standalone component campaign

The 2026-11-07 campaign on `V100_HOST` (Ubuntu 26.04.1,
driver 580.178.04) passed 40 ordinary single-device runs, five on each of eight
V100s, plus 12 GPU0 sanitizer runs. The three unmodified standalone probes cover
CCCL sizes 1/33/1,048,576, eager/captured library integer oracles and 3,072
synthetic reconvergence cases per device. Source `c0b11f0e` and the exact
`934497` builder image identify these results; full hashes, binary identities,
commands, scratch sizes and remaining gates are in the
[component qualification record](../../../docs/records/v100-adaptive-validation.md#physical-standalone-component-campaign).

The accepted `sm-v100-component-plan-v1/all8-component-gate-v1.json` receipt is
SHA256 `3082ccfc0b728bd2db511fcece386af3ebdcb765b78cdb58e5c444c093ebe04e`.
All 52 jobs exited 0 and retired; recorded source/prefix bytes, binary identities
and GPU health counters remained unchanged. This campaign executes standalone
fixtures, not the Torch/native expert operator, multi-rank NCCL or a full model.
It does not clear the bootstrap export barrier, final installed-SDK audit or
the compiler issue below. No performance gain or production selection follows.

#### Compiler issue 6111901: vendor statements

NVIDIA's CUDA 13.2.2 release notes identify a reconvergence defect introduced in
CUDA 12.8 for two or more nested divergence levels where convergence instructions
were elided. The public statement does not establish SM70 applicability or a
supported 12.x backport. CUDA 13's fix does not restore SM70 offline compilation.

The 2026-11-07 documentation refresh retains a vendor-scope discrepancy.
[R615 driver notes](https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-615-71-09/index.html)
describe a Blackwell reconvergence correction and exempt applications built
with NVCC 13.2.2 or newer, without naming issue 6111901. The
[current CUDA features archive](https://docs.nvidia.com/cuda/cuda-features-archive/)
lists a similar description under CUDA 13.3 as issue 6156910. Those statements
do not explicitly equate the identifiers or resolve NVCC 12.9.86/SM70
applicability, and do not establish a supported 12.x correction. The driver
recompilation control described for Blackwell is not an established V100
mitigation. No compiler pin or driver policy changes on this evidence.

The `reconvergence_6111901` probe covers the actual selected-position control
class: a partial ten-ID tile, invalid/owned/unowned/partial pages, initialized
registers, four component branches, and exact integer/count oracles. It compares
ordinary nested control flow with an explicit-warp-convergence candidate.
This is a synthetic fixture, not NVIDIA's private reproducer. SASS BSSY/BSYNC
inventory and successful compilation do not prove correct reconvergence or a
validated mitigation. The recorded standalone V100 campaign passed this
synthetic fixture; a justified vendor/toolchain disposition is still required
before release. A concrete unresolved gate remains
visible; the producer does not silently select an older serving library.

Primary references for the historical 04cf SDK (CUDA 12.9.2, PyTorch 2.14.1, NCCL 2.32.3; the current
selection is in `source-pins.json`): [CUDA 12.9.2 components](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-toolkit-release-notes/index.html),
[PyTorch 2.14.1 release](https://github.com/pytorch/pytorch/releases/tag/v2.14.1),
[CCCL 3.5.0](https://github.com/NVIDIA/cccl/releases/tag/v3.5.0),
[NCCL 2.32.3](https://github.com/NVIDIA/nccl/releases/tag/v2.32.3-1),
[compiler defect statement](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-toolkit-release-notes/index.html),
[R580.196.07 support](https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-580-196-07/index.html),
[exact driver kernel-module support](https://download.nvidia.com/XFree86/Linux-x86_64/580.196.07/README/kernel_open.html).

#### Host audit policy: versions and receipts

Torch 2.14.1's `__config__.show()` contains the current CPU dispatch and includes
CUDA/cuDNN display sections only when a device is available. It is not solely a
build descriptor. The original image audit sealed its complete hash, so the
same unchanged image refused an AVX512 host after construction on AVX2.
The failure and original images remain retained.

The `torch2141-build-host-v1` policy uses install-manifest version 2. Its immutable
projection preserves all non-host configuration lines, compiler and complete
build settings, and independently binds the installed `CUDAConfig.h` and its
NVCC architecture flags. A visible NVCC display must match that sealed header.
The complete current CPU/CUDA configuration remains a fresh host observation
in every audit and its runtime digest. Artifact, wheel, source, provider and
loaded-library checks remain mandatory; current-process audit API version 1
is unchanged. No CPU dispatch override or CUDA visibility restriction is added.

The historical version-1 conversion (`revise-runtime-policy`, its policy input
and the generated `Dockerfile.audit-policy`) rebound the CPython 3.12 Torch
04cf2557 images. It was removed with the CPython 3.15.2 port: those bases cannot
install the cp315 application wheel, and every current image is captured as
version 2 by the source pipeline.

The historical `shared-anonymous-data-v1` policy recognizes `/dev/zero
(deleted)`, exactly `rw-s`, offset zero, device `00:01` and a positive inode.
The source-only `shared-runtime-data-v2` correction preserves that predicate
and additionally classifies the observed glibc temporary semaphore data role:
`/dev/shm/sem.` plus exactly six ASCII alphanumeric characters and ` (deleted)`,
exactly `rw-s`, offset zero, a positive inode, and one aligned native page.
It checks the actual `/dev/shm` directory device against both the map and its
tmpfs mount. Device numbers are namespace observations, not fixed host constants.
Counts describe the trusted kernel snapshot, not current liveness or memory
authority: normal Queue retirement after capture does not invalidate the snapshot. Private, read-only,
executable, library/provider, unrelated-path and mismatched-shape retired
mappings remain fatal. This is a data-role classification within the trusted
owned process, not a general deleted-file exemption or a content signature.

[glibc 2.39 `sem_open`](https://github.com/bminor/glibc/blob/glibc-2.39/sysdeps/pthread/sem_open.c#L111)
creates, shares and unlinks the temporary name; the object remains valid while
opens remain, as specified by
[`sem_unlink`](https://man7.org/linux/man-pages/man3/sem_unlink.3.html).
No executable-mount assumption, extra privilege or process-memory read is
required. The maintained host-IPC profile remains supported: the measured V100
host's `/dev/shm` is tmpfs without `noexec`. A legal semaphore count can contain
ELF magic, so bytes do not distinguish this mutable data from software.

Host data observation schema `providerone.host-shared-data-mappings` version 2
reports `shared_anonymous` and `posix_semaphores` counts/bytes separately.
These observations do not identify software or stale its opaque authority when
allocation changes. Raw runtime identity and CLI audits expose them; callable
source proofs retain software identity only. The new mapping policy requires
an explicitly constructed successor manifest; runtime never silently accepts
the predecessor mapping policy.

`revise-audit-policy` remains the image-construction step that
`Dockerfile.media` uses to rebind the SDK audit to the current producer. It
archives and authenticates the original producer, manifest, build receipt and
all software/provider bytes before publishing the new mapping-policy identity.
An unknown predecessor policy, changed original producer or substituted sealed
library is refused. Repeated revisions whose current producer no longer equals
the original build producer are not authorized.

This correction has source/CPU test scope until a successor image and its
actual current-process/target diagnostics pass. Retain the original Queue
failure and traceback. The independent Queue diagnostic does not identify the
unknown original scheduler mapping path retroactively, and no scheduler GPU,
model, quality or performance result is established by this source change.

The [portable-policy CPU receipt](../../../docs/records/receipts/verification-v100-portable-policy-cpu-20261027.json)
binds the independent 187-module installed result (5,707 passed, nine documented
skips, 144 subtests) to application image `f8f66a9d` and source `fc5e6dd4`.
The mapping-policy source `a39646d1` reuses the exact same whole application wheel.
Its immutable image
`sha256:6daae245155c890edd24ae9fc3ba699a3009d2ae57ede24ee271f85309cf44bf`
is 23,553,308,281 uncompressed bytes. It passed 66 affected controls and actual
before/during/after 2-MiB native shared-map checks with stable source/media opaque
authorities, selected headers and native ABI. This is a scoped policy-image
verification, not a full 187-module run on that successor. Actual target
post-GPU/new-policy acceptance and model/compiler/resource/quality/performance
qualification remain pending and separately owned.

#### Triton 3.2 runtime profile: first checks

The private `sm70-triton32-v1` runtime candidate uses
[the exact Triton 3.2.0 wheel input](../source-runtime-triton32-input.json).
`render-runtime-profile` accepts the prior runtime receipt, a matching resolver
report, that profile input and the downloaded wheel; it emits a new runtime
lock/receipt and `Dockerfile.runtime-profile`. Its prepare/apply stages preserve
the original framework producer identity and all non-Triton dependency and
protected native/compiler bytes. The current runtime auditor is recorded
separately. The generated image must pass the complete audit as the actual
nonroot worker; inaccessible owned directories are fatal, not repaired during
serving. The rebuilt SDK `db6f0d55` passed this nonroot binding gate.

Triton 3.2 retains the inspected Volta MMAv1 compiler, but its automatic PTX
version table rejects CUDA 12.9. The owned launch boundary explicitly selects
its supported PTX 8.3 option for this profile in cold FMA preparation, live
FMA, and the conformance probes. The real CUDA 12.9.86 assembler identity stays
visible and audited; no vendor compiler code or reported CUDA version changes.
That assembler accepted a CPU-only SM70/PTX8.3 compilation. Application image
`4a4a2229` subsequently passed the actual ordered FP32 production FMA oracle,
changed-input graph replay and a 64x64 FP16/Float32 Volta MMA probe. A bounded
MTP model run subsequently passed on frozen Source19 UID
`216adcab1716d9b72f97eb9232604a388433e46f35ccee75c78a9b6cd3756f55`, image
`sha256:bade98770b97f00d1c582c631893bdce81d37ff078dbffd50d7eccabc1ff248e`:
eight V100s, TP8/ETP4, 24 allocated 262144-token Q8 windows, MTP4,
prefill 256/execution120 and the 10-key paid graph catalogue. All 24 NUMA receipts
validated before generation, all eight ranks recorded verify/MTP serving hits
and closed cleanly, and six complete output-ID sequences match the fresh
reference, including the 64-token serial/MTP pair. The actual installed compiler
is Triton 3.2.0 with PTX 8.3 and the real CUDA 12.9 assembler; native compilation
remained bound to that SDK. Broader quality, workloads and matched performance
remain pending. This finite result does not replace other qualified runtime
regions by assumption.

Private owned SM70 startup prepares Triton's CUDA driver helper under a shared
lock inside the existing SDK/runtime-bound cache before any rank warms kernels.
The pinned Triton 3.9 cold publisher can replace a helper already mapped by a
peer: an actual eight-process `CudaUtils` control retained seven deleted maps;
the owned initialization retained none. Its normal CUDA launcher reuses this
helper rather than publishing a separate per-kernel host launcher.
The lock covers startup preparation only, with the existing startup allowance;
inference, cache identity and installed Triton code are unchanged. The execution
profile's deleted-library refusal stays fatal and now reports bounded path and
mapping context.

The helper verifies its persistent cache path, held-file hash and unchanged
file identity against its live executable mapping. A one-byte private mapping
from the held descriptor supplies the actual backing device/inode: OverlayFS
can expose a different stat device from its backing mapping. The probe does not
write the file and retires before preparation returns. Actual installed-helper
controls passed on the current V100 SDK; full-model startup and quality remain
separate gates. See [the helper](../../../src/providerone/cuda/sm70/triton_driver.py).

#### Application images of November 2026

`providerone-v100:py315-app-48c51356-pillow13` (`sha256:67b43e68…`) is the
48c51356 application (the same whole wheel `ec0650f4` as `4b2661d8`) on
`py315-pillow-48c51356` (`5cdbd3f3`); its installed distributions differ from
`4b2661d8` only by `pillow==13.0.0`, and its image configuration is identical.
On 8x V100 (2026-11-21, snapshot `rb-7a06a5a5` overlaid) it passed Flash Next
golden-vg2 (prod INT8 session, IDENTICAL; the session's protected source binding
audit included) and Gemma 4 golden_g4 (live configuration, 23/23 keys IDENTICAL,
drafted == undrafted 9/9). The CPU suite (`tests/` minus `tests/cuda`) on the
same tree went from 408 failed / 23,505 passed / 22 errors on `4b2661d8` to
391 / 23,886 / 2: the media/vision modules that failed to collect without Pillow
now run; five tests that Pillow had skipped now fail on stale fixtures
unrelated to the image.

The refresh's final repaired core `829ebca2` and media `a817b9a4` images passed
actual source binding/pip checks, protected SDK/media audits, 25 installed
controls and 88 frontend/replay checks. The standalone native socket fixture
compiled the selected owned source and passed CTest 1/1. These bounded repairs
change caller/interface handling, not framework/native arithmetic. Full SC117
multimodal/full-history/performance and the existing Q03 limits remain
unqualified future work; no new manifest or campaign is implied.

The recorded attention-metadata candidate used the same complete-wheel/checksum/
no-deps/check operations through an explicitly authorized clean-container update
and Config-preserving immutable image commit; it is not labelled an executed
Dockerfile build. Whole wheel `6fac3438` produces image `96f69617`, retaining the
full 70-layer base and protected SDK/media/policy bytes. The
[affected software receipt](../../../docs/records/receipts/verification-v100-attention-runtime-cpu-20261027.json)
records 116 runtime checks plus 24 subtests and 33 actual new-native-FD checks
plus five subtests. The old private cu126 attention candidate remains ineligible;
the descriptor retains actual source-build math/workspace/device settings.
The new whole wheel and rebuilt native extension are separately identified.
These are scoped software checks, with no full 187-module run or model/readiness
claim for the successor.

The later logical-context application update uses whole wheel `b9839482` and
image `a19233f2`, with the exact FD4a06 binary and protected base retained. It
separates admitted logical context from physical MTP/speculative guard-backed
storage without changing the window or removing allocations/accounting/position
guards. The [affected CPU receipt](../../../docs/records/receipts/verification-v100-logical-context-cpu-20261027.json)
records separate suites of 158, 1,177 and 231 tests, including preserved negative
fixture evidence and the justified fixture-only correction. No new full
187-module, framework or FD-binary test claim is made. The actual target moved
past the former State-domain refusal but later startup remained unready and
under investigation; model/compiler/resource/quality/performance gates remain
separately owned.

The later startup-order application update uses wheel `86a04dee` and image
`30fda46a` on the exact protected a192 base. It keeps early TP ownership while
deferring public Scheduler/FIFO configuration until private synthetic warmup
finishes; real public admission validation is not bypassed. The
[affected CPU receipt](../../../docs/records/receipts/verification-v100-startup-order-cpu-20261027.json)
separates 68 direct controls, a 15-test/two-subtest lifetime rerun and 23 unchanged
additional cases. The fixture repair retains logical 2,048, physical 2,053/depth
four and all original lifecycle assertions; original failures remain archived.
All package/protected/Config bytes and FD4a06 identities are bound separately.
The live target crossed the former rank-0 failure boundary with all ranks, but
model health/output/serving qualification remains separately owned.

### Contract driver, host controller and CAP40 verification: the full contract

The [guide](../source-foundation.md#installed-contract-driver) has the commands and the main rules.

#### The driver

Use the maintained [`v100_native_contract_driver.py`](../../../tools/v100_native_contract_driver.py)
inside the controlled immutable application image. The host owns container,
device, cgroup and descendant retirement; this inner driver does not launch or
retire containers. Stage its exact canonical bytes and unchanged
`benchmark_output.py`/`worker_lifetime.py` helpers read-only. Supply an operator
spec with schema `providerone.v100-native-contract.v1`, complete installed-file
and selected-test inventories, source/image/SDK/FD/Torch identities and the
explicit CPU or CUDA route. The source's `validate_spec` defines the closed
schema; caller-provided byte length and SHA256 bind the complete JSON before use.

```bash
python tools/v100_native_contract_driver.py \
  --spec "$P1_CONTRACT_SPEC" --spec-sha256 "$P1_CONTRACT_SPEC_SHA256" \
  --spec-bytes "$P1_CONTRACT_SPEC_BYTES" --source "$P1_CONTRACT_SOURCE" \
  --evidence "$P1_CONTRACT_EVIDENCE"
```

The source/test snapshot must match the declared inputs and must not replace
the installed application. Each declared module executes in full, with exact
pytest root/module identities; qualification rejects skips and retains the
first failure. Fixed `--capture=no` keeps child diagnostics live; external
`PYTEST_ADDOPTS` is refused rather than allowing hidden selection changes.
CUDA-context-fatal results stop remaining affected work. The CPU
route never queries CUDA and cannot qualify a native case. Sampled resource
observations are separate from allocator/admission bounds and serving timings.
Import, `__mp_main__` and `--help` have no runtime/spec/evidence side effects.
The current driver has 46 standard-library source controls, including real
spawn; the paired host has 47. Source controls, actual CPU integration and each
native cohort remain separate evidence.

Native origin evidence uses the kernel's VMA-backed file descriptors, not just
pathnames or Python's module registry. On the observed Btrfs subvolume, the raw
device number in `/proc/self/maps` differed from pathname `fstat` even for the
same object. The observer retains those raw facts but does not equate them to
FD identity. It opens each observed VMA backing through
`/proc/self/map_files`, reopens the namespace-visible pathname, and
compares the opened objects' metadata, mount identity and hashes in the same
FD domain. Mapping, mount-namespace and access changes or unreadable backing
objects fail; there is no guessed device alias or copied-file substitute.

Python's registry is supplementary: Torch JIT extensions need not register
there. The observer never loads an extension to manufacture evidence. Parent
requirements describe only parent mappings. Spawned workers must call
`record_native_elfs` after their own native use and emit exclusive durable
rank/PID/tag/observer-source records. Stage the exact driver at
`/operator/v100_native_contract_driver.py` so workers import the same inert
observer. The controlled CUDA driver owns and restores its fresh child-evidence
setting. Acceptance must check every required cohort/tag/rank record, not infer
children from the parent or a subset: both eight-rank owner-graph cases require
16 records, eight per tag. A record proves that process's mappings at its call
site, not continuous execution, another rank's use or numerical correctness.
Keep the original numerical, status, lifecycle and graph assertions.

#### Host controller and cancellation

The paired [`v100_native_contract_host.py`](../../../tools/v100_native_contract_host.py)
consumes a hash/byte-bound JSON spec with schema
`providerone.native-contract-host-v1`. Its source `validate_spec` defines the
closed resource, image, device, mount, environment and input contract. Use one
new evidence directory per attempt; do not rewrite Python for different cases.

```bash
set -e
python -B -m tools.v100_native_contract_host \
  --spec "$P1_HOST_SPEC" --spec-sha256 "$P1_HOST_SPEC_SHA256" \
  --spec-bytes "$P1_HOST_SPEC_BYTES" --out "$P1_HOST_EVIDENCE" --validate-only
python -B -m tools.v100_native_contract_host \
  --spec "$P1_HOST_SPEC" --spec-sha256 "$P1_HOST_SPEC_SHA256" \
  --spec-bytes "$P1_HOST_SPEC_BYTES" --out "$P1_HOST_EVIDENCE"
```

Launch only after validation succeeds. Validation alone does not establish the
Docker configuration: the controller checks the actual created container before
starting it. Bind daemon-provided limits explicitly from current inspection;
the observed host `nofile=1048576` is not a universal default or permission to
change another host's limits. Keep the ordinary persistent `/cache` mount and
declare `TORCH_EXTENSIONS_DIR` and, where imported, `TRITON_CACHE_DIR` beneath it.
A writable Triton import cache does not qualify SM70 Triton execution.

Structured spec/source-manifest JSON remains bounded at 8 MiB, and cancellation
control JSON at 4 KiB. Raw inputs such as the 20 MiB tokenizer are streamed in
64 KiB chunks against their exact declared byte length, SHA256 and stable
regular-file identity. They are not omitted from provenance or accumulated in
an in-memory payload map.

Retain the `run_token` from `controller-identity.json` at launch. To cancel that
operation, use the retained token, not a freshly guessed or checked numeric PID:

```bash
python -B -m tools.v100_native_contract_host \
  --out "$P1_HOST_EVIDENCE" --cancel-token "$P1_RETAINED_RUN_TOKEN"
```

Request publication is not retirement. Inspect the owning `host-result.json`,
container terminal state, descendant/GPU observations, source/health comparisons
and all primary/cleanup errors. Earlier regular-mode evidence includes 32
standard-library host controls on the Python 3.14.4 V100 host and the 16-case
lifetime run. Those historical counts do not replace the current 47-host /
46-driver source controls or qualify later source and cohorts. Real frontend
failures and interrupted diagnostics remain preserved.

#### Isolated VMA-FD verification mode

Ordinary workers, service deployments and specs without `verification_launcher`
retain the existing capability-zero route. The explicit
`map-files-cap40-v1` mode is solely for isolated native-origin verification.
It does not select production privileges, another numerical profile or a
performance optimization.

Build its dedicated launcher derivative from an exact already-verified
application image reference by digest using the maintained
[`Dockerfile.mapfile-capability`](../Dockerfile.mapfile-capability) and
[`native_mapfile_cap_launcher.c`](../../../tools/native_mapfile_cap_launcher.c):

```bash
docker build --pull=false --network=none \
  --build-arg "QUALIFICATION_BASE_IMAGE=${P1_QUALIFICATION_BASE_IMAGE:?Supply the verified immutable base reference}" \
  -f deploy/v100/Dockerfile.mapfile-capability \
  --iidfile "${P1_QUALIFICATION_IIDFILE:?Supply a fresh owned output path}" \
  -t "${P1_QUALIFICATION_TAG:?Supply a fresh verification-only tag}" .
```

This builds only the owned launcher, not Torch, Python, SDK providers or the
application. Record the actual image ID and launcher source/binary/build/xattr
facts. Never place file capabilities on protected Python or patch installed
packages. Use the paired controller above; a standalone privileged `docker run`
is not the qualification procedure.

Host and inner JSON must carry the **identical** optional closed
`verification_launcher` object. Their current `validate_spec` functions are
the schema authority:

| Field | Required binding |
| --- | --- |
| `mode` | Exactly `map-files-cap40-v1` |
| `base_image_id` | Exact genuine application base; the host checks the purpose image's RootFS layer prefix |
| `launcher` | Fixed `/opt/qualification/bin/native-mapfile-cap-launcher`, binary bytes/SHA, source bytes/SHA and exact cap-40 xattr |
| `python` | Fixed `/opt/venv/bin/python3`, unchanged bytes/SHA and protected resolved origin |
| `providers` | Actual required mapped `.so` paths and bytes/SHA, including native FD and Torch C cores; no forced load to satisfy this list |

The reviewed source pair is host `91e641d3` / driver `a2358590`. The host's
container contract drops **ALL** capabilities and adds **only
CAP_CHECKPOINT_RESTORE (40)**, with UID/GID 1000, a private PID namespace,
read-only root, `Privileged=false`, no extra network or groups, and the declared
resource/IPC envelope. IPC may remain the declared host profile needed by
NCCL; this mode does not silently change it. Root, SYS_ADMIN, host PID,
unconfined isolation and writable protected-image mounts are not substitutes.
The root-owned read-only launcher validates its file capability and unchanged
Python before carrying only cap 40 through exec; it performs no UID transition.

Keep the operator directory and its exact hash-bound flat input closure frozen
read-only. Unmanaged Python neighbours, protected-path shadow mounts and unsafe
Python/loader startup variables are refused. The source fixture stays bound to
its genuine base application; the purpose image is bound separately. Do not
rewrite an old manifest or reseal the SDK to make the derivative pass.

#### Fixed CAP40 NUMA capture

The serving/default generator role still accepts only Docker's ordinary default
capabilities and security options, with separate `archive` and `worker` purposes.
It cannot authorize the verification envelope by assuming capability-zero and
CAP40 filters are equivalent. Use the generator's explicit
`verification-cap40-v1` capture role for the verification-only branch.

Its closed authority JSON contains exactly `image_id` and the existing native
Host `verification_launcher` contract. The source must be a CPU-only container
of that exact trusted derivative, with UID/GID1000, read-only root, private PID,
network `none`, no user mounts/devices or nonprimary groups, default builtin
seccomp, `cap_drop ALL` and only `cap_add CHECKPOINT_RESTORE`. It must execute
the owned launcher followed by `generate_numa_seccomp.CAP40_CAPTURE_ARGS`: an
isolated `-I -S` Python signal-wait program. This dedicated capture process
imports no Torch and creates no model/CUDA work. The authority comes from the
verified purpose-image build, not an arbitrary launcher or capability list.

On the Linux Docker host, retain its CID and run the generator with read access
to its OCI bundle:

```text
tools/generate_numa_seccomp.py --container CID --capture-role verification-cap40-v1
  --verification-contract AUTHORITY.json --purpose worker --output-directory NEWDIR
```

The generator independently records and checks the actual CID/host PID/cgroups,
PID generation, exact resolved OCI capability-conditioned default filter and
UID/GID, plus the post-launcher Python argv and all five actual capability sets.
Only 40 is accepted, with no-new-privileges0 and seccomp active. The protected
read-only launcher/source/Python bytes, file-capability xattr and exact trusted
base-image layer prefix are verified. Environment contents and full OCI
configuration are not published.

CAP40 output uses `schema_version: 2`, capture role
`verification-cap40-v1` and purpose
`providerone-numa-verification-cap40-worker`. Its three files remain
`baseline-seccomp.json`, `seccomp.json` and `manifest.json`. The pure authority
call is `render(baseline, provenance, purpose='worker',
capture_role='verification-cap40-v1')`; the Host must regenerate and compare all
bytes using the frozen generator. The ordinary role rejects CAP40 provenance.
The only added rules are the existing static physical BIND modes for
`set_mempolicy`/`mbind` (migration flags 0), `get_mempolicy` and `move_pages`
self-query with PID0/nodesNULL/flags0. No additional capability, privilege,
unconfined option or generic syscall switch is introduced.

The prepared-teacher Host may stage these three authorities as flat
`numa-baseline-seccomp.json`, `numa-seccomp.json` and
`numa-seccomp-manifest.json`, alongside the independently validated
`numa-plan.json`. Those transport names do not alter their hashed content or
replace actual rank-placement receipts. Historical CPU-only capture/placement
proof applies only to its exact image/runtime; the next application-derived
verification image must recapture and requalify its own CAP40 profile before
model or quality claims.

Before any CUDA query or pytest execution, the trusted inner validates current
UID/GID, E/P/I/A/B cap-40-only state, launcher/Python origins, installed App/SDK /
FD/Torch identities and actual provider VMA-FD records, then rechecks access and
publishes `verification-launcher-preflight.json`. The host validates that exact
receipt and, while live, checks its pidfd-bound init's status and cgroup.
Missing/changed evidence, denied active-process access or incompatible providers
are owning failures, not reasons to bypass PID guards. File-capability execution
strips loader environment: actual `LD_LIBRARY_PATH` must be absent. Do not
restore it or inject code to manufacture provider compatibility. Cancellation,
resource, source/health and primary/cleanup gates remain unchanged.

The isolated mode has actually passed the 29-case CPU integration with the
reviewed pair, unchanged protected SDK/FD/App origins and no CUDA query. The
full-TP8 owner-graph case (`head4=False`) also passed on eight V100s with all
eight matching child records. The separate head-communicator case
(`head4=True`) initially failed its 64 MiB graph-budget gate. The corrected
positive fixture uses the existing 2 GiB caller workspace allowance with joint admission
and phase resource checks; its 34 CPU cases and both GPU cases passed with
zero skips and all 16 required child records. The original insufficient-budget
result remains preserved. These caller checks do not establish complete
physical peak bounds or full-model admission. These are scoped workflow/component results,
not regular cap-zero equivalence, complete native/model/quality admission,
serving readiness, performance or a deployment-default release.

#### Closed owned-teacher model operation

The separate `providerone.v100-owned-teacher-operation-v1` schema with mode
`owned-teacher-model-v1` uses the maintained Host/driver lifecycle for an actual
model operation. Its shared stdlib-only schema and fixed argv live in
[`v100_owned_model_contract.py`](../../../tools/v100_owned_model_contract.py).
It has no test-module/JUnit selection and is not a generic command runner.
Existing CPU/CUDA component schemas and default launch behavior are unchanged.
The canonical driver/data entrypoint stays fixed; supply the exact closed
model spec through that existing interface.

The initial region fixes eight SM70 ranks, TP8/ETP4/PP1, ordinary Q8 KV,
262,144-row context, 24 full-window States, NONE with no loaded MTP, reference
SM70 policy, no graphs and one cold greedy raw-ID completion. The 64-token
request is a maximum budget; valid EOS can end it earlier. Readiness GETs bind
the actual fresh rank0 server instance and service/materialization facts;
there is exactly one completion POST and no benchmark/warmup POST. Actual C24
admission must succeed; neither queued requests nor a smaller context/capacity
can substitute. This operation does not make NativeRN effective merely because
its code is present in the application.

Matched replay retains that same reference-only region. Add the optional
`reference` object in the operation DATA: fixed read-only `/reference`, the
original teacher authority and its complete bounded rank/startup/vector file
manifest, the original `host-result.json`, and separately pinned
`/operator/reference-capture-completion.json`. The completion DATA binds the
externally observed Host CLI exit to that exact Host result and authority;
container or attach success alone does not prove CLI completion. These hashes
bind reviewed operator evidence and are not signatures for arbitrary inputs.
The shared contract rejects declared writable source-path aliases of the
reference tree; resolved or indirect aliases retain their separate DATA-admission
check. All consumed reference and completion files join the parent's held
content pass.

The existing canonical teacher-plan loader validates the original capture.
Replay must preserve its profile, 52 rendered input IDs and finite frozen
output sequence; `max_frames` equals that sequence's actual length (four for
the first control). Capture retains its separate 64-frame ceiling and cannot
import a replay reference. Neither branch enables a candidate kernel family.
The replay adapter passed 125 x86 protocol controls (71 Driver and 54 Host),
with no skips. Source and protocol checks alone do not qualify actual replay
or performance.

Model/front assets are separately read-only and hash-bound. The parent streams
one full descriptor content pass before launching ranks, retains source handles,
then validates path/stat identity and closes them before marking content binding
complete. Normal `gguf_assets.prepare` must hit the bound prepared frontend;
the operation cannot quietly regenerate files in a writable cache. Keep the
frontend mount separate from writable JIT/runtime cache and forbid protected
image/process shadow mounts.

The parent imports the verified installed runtime but must not create a CUDA
context before or after delegation. Actual workers supply SM70/rank/profile and
native-use evidence. This route uses the explicit verification launcher contract;
the existing inactive/default service capability policy is not changed.
Model-only observer bounds and their prepaid host reservation are explicit:
4 GiB globally covering eight workers and accounted parent overlap, derived from
bounded maps/mount/module/segment/path and serialization projections. These are
controlled resource reservations, not a measured allocator or RSS bound.

The operation calls the canonical owned qualifier once. Its one client Task
uses the existing bounded HTTP reader and rank-supervisor normal/fatal shutdown
paths. All eight positive worker summaries/startup bindings, child VMA-FD records,
client report and sealed teacher authority are required. The typed inner result
and outer Host completion are separate gates; a file or parent mapping cannot
stand in for worker provenance or successful retirement. Forced-prefix replay
is diagnostic data, not candidate free-generation quality or a P3 denominator.

Unit validation passed 64 standalone Driver and 51 standalone Host protocol
tests in separate fresh interpreters on the owned x86 image; their synthetic App
fixtures intentionally precede any genuine App import. The Owned client suite
passed 243 controls through the canonical installed-runtime CPU route. All 358
passed without skips. Earlier attempts under an outer pytest admission wrapper
are retained as failed arrangements: genuine imports conflict with synthetic
roots and native unittest subtests change JUnit aggregates. No origin/count
guard was relaxed and no real module registry was cleared to obtain a pass.
These unit results do not execute a model or qualify actual asset/cache paths,
physical C24 capacity, model quality, capture/replay, throughput or deployment.

The first actual reference capture subsequently passed the closed operation on
all eight V100s using operator `30dd2f19`, App `d736ab78`, verification derivative
`efb4cb8f` and genuine current frontend `61ea346c`. All 24 States per rank had
262,144-row logical windows plus physical anchor storage. One 52-ID cold NONE/
reference request returned `372` and four frames including EOS; all eight
startup/native/closure, parent no-CUDA, asset/cache, CLI and outer Host gates
passed with normal retirement. See the [receipt and strict scope](../../../docs/records/trials/sc117-benchmark-trials.md#first-actual-reference-teacher-capture).
This qualifies that short capture operation, not replay, 24 active requests,
long-context quality, physical worst-case bounds or performance.

The matched four-frame replay also passed on clean operator `3e582361`, using
its unchanged committed teacher helper and the same application, frontend,
Q8/C24/NONE/reference profile and native identities. All eight workers and
outer CLI/Host gates retired positively. The separate maintained offline
comparison matched all four vectors bit-for-bit, with all 132 current x86
controls passing. See the [actual replay receipt](../../../docs/records/trials/sc117-benchmark-trials.md#actual-matched-reference-replay).
No candidate family, broader quality or performance gate is selected by this
bounded control.


#### Closed benchmark-diagnostic workflow

The sibling closed benchmark schema/mode reuses the owned model Host/driver
admission and installed-source/SDK checks. It binds a canonical matrix plan,
finite client bounds, explicit trace grants and fixed qualifier argv, then uses
the existing matrix client through the owned Task/supervisor lifecycle. It
requires actual eight-rank startup, resource admission, closed native origins
and typed client/trace/result evidence. Teacher-mode trace exclusions and suite
behavior remain unchanged.

The integrated implementation passed all 571 pinned x86 CPU controls across
five isolated suites, with zero skips and clean diagnostics/retirement. The
CPU-generated plan remains DATA only; neither result is model/profiler or
physical-resource qualification. See [the closed diagnostic contract](../../../docs/records/trials/sc117-benchmark-trials.md#closed-benchmark-diagnostic-operation)
for the initial region, cooperative cancellation, exact byte-unit conversion,
headroom-versus-reservation distinction and outstanding activation gates. No

### Media image: builds and checks (from the media foundation page)

The Transformers source archive is reference-only. No separate Transformers
build stage or third replacement wheel is installed. Prepare/export/install
receipts bind its 2,810 inherited payload files, whole METADATA and genuine
Requires-Dist before/after. The two-wheel role validator refuses stale extra
Transformers wheels without deleting historical files. The input/configuration
manifest and exact source revisions remain in [media-pins.json](../media-pins.json).
Current preparation/ownership controls passed 103 cases and six CPU build/export
phases completed with exit0. Final application/media images passed protected
audits, real software binding, 25 installed controls and 88 frontend/replay checks.
Full SC117 multimodal/full-history/performance qualification remains future
work, separate from these bounded software checks and historical receipts.

The earlier home-design checkpoints `14fda300` and `72972474` retain their
recorded processor/stack scope; they do not qualify this refreshed candidate.

Recorded CPU build, 2026-11-17: SDK `providerone-v100:py315-sdk-3a8c8ea2`
(`sha256:b25a7af2fa0236e8afe9a4b826d8c54eedbe6adf0acc988e676956c22191cddd`),
producer snapshot `45e95d38`, `MAX_JOBS=56` on 56 host CPUs. All seven
`media_build.sh` phases exited 0 in under two minutes, with the FFmpeg warning count
unchanged from the CPython 3.12 build. The resulting
`providerone-v100:py315-media-45e95d38` is local image ID
`sha256:39844d6a40c7b497f6440aff0f21b4197947e923baeeaf601eb93a515f6f7693`,
23,812,513,423 bytes, 22 layers and 132,702,561 bytes over that SDK. Its build
ran the policy rebind, media install capture/audit, processor probe and source
process audit. Afterwards the media audit passed over 3,611 artifacts (the same
inventory size as the CPython 3.12 image), the probe passed, including dav1d AV1
pixels against the libaom oracle, and the source process audit passed.
`test_v100_media_foundation.py` (103), `test_v100_media_runtime.py` (5),
`test_media_frontend_runtime.py` (26) and `test_media_work_runtime.py` (3)
passed in the image, as did `test_sm70_software_binding.py` with
`test_sm70_media_software_binding.py` (54).
`test_sm70_media_software_binding_runtime.py` fails all four cases: the SDK's
protected `/opt/providerone-pins/foundation-sdk-pattern.txt`, `foundation_sdk.sh`
and `source-apt-amd64.sha256` are mode 0664 (copied with the build-context
mode). The CPython 3.12 media-binding image `a817b9a4` fails the same four cases
identically, so this SDK file-mode defect predates the port and remains open.
These are CPU software checks only; the pending gates below are unchanged.

#### Independent input acquisition checkpoint

Input acquisition and extraction can run before the final SDK exists. They
require Python 3.12 or newer (the CPython 3.15.2 SDK supplies it, `packaging`
and curl 8.5.0), `packaging` and curl 8.4 or newer for the
[in-transfer size limit](https://raw.githubusercontent.com/curl/curl/curl-8_5_0/docs/cmdline-opts/max-filesize.d);
installation, source compilation and
installed-media auditing still require their separately specified SDK/builder
prerequisites. The inspected source-builder and GB10 verification images lacked
curl. A separate existing acquisition-only image supplied Python 3.12.3 and
curl 8.5.0, with an exact cached `packaging` 25 wheel mounted read-only on
`PYTHONPATH`, without installing it or changing the SDK. The actual local tool
image ID was
`sha256:944aadd4f84258d1594ed9aa8b08514d664e3a00b46e0dddc6790103d191d70b`;
this is measured tool provenance, not a registry-pull or target-SDK claim.

Canonical producer/pins from commit
`9b651b8f456fadadec71d493351c6768b7190058` acquired all 70 exact files:
eight source/configuration/fixture artifacts, eleven Debian packages and 51
support wheels, totaling 395,910,778 logical artifact bytes. Forty-one wheels
were verified copies from the read-only SDK cache; ten new wheels totaled
13,023,907 bytes, with lengths recorded before transfer. All completed inputs
and parent directories were rehashed/fsynced. All five extracted source closures
passed canonical verification and durability checks. Producer/pin files and the
existing SDK were untouched; no model weights or host-package installation was
involved.

The first FFmpeg transfer timed out with curl exit 28. Its retained record does
not establish a more specific network cause. One explicit canonical retry
succeeded with the original URL, size and hash. A separate instruction-packet
collector initially rejected Transformers' legitimate `AGENTS.md` symlink to
`.ai/AGENTS.md`; canonical extraction/source verification had already accepted
it. Read-only follow-up verified the archive-declared alias and its regular
target inside the source closure, then completed instruction inspection and
fsync without changing source bytes or the link. Earlier failed/incomplete
records remain intact.

The completion receipt is
`native-media-foundation-v1/acquisition-completion-v2.json`, SHA256
`917f053a3ae808c7369aa284bd74d54939b111ebca11dcb587d8a91727f9f455`,
under the private audit root. It records input completion only, with
`release_qualified=false`. No `prepare`, source build, export, final image or
installed-media probe ran. Full native media/application controls, physical
V100/model quality and performance remain separate unfinished gates. Inspect
the captured applicable source instructions again before the future build;
input readiness does not waive them or the exact SDK/audit boundary.

Current preparation/source-build/export and final image/software-control
receipts pass. Full model qualification remains separate. Historical 04cf
image/producer receipts remain reference evidence; do not mix that older SDK
with refreshed native/provider inputs.

#### Media builds before the parallel PyAV settings

PyAV alone uses environment-receipt version 2, adding the actual config
path/size/SHA256, pinned setuptools version and parsed `effective_parallel`.
The durable pending record is intent; configuration is then written and fsynced
before compiler work. Setuptools discovery and the canonical `build_ext` flags
are parsed before and after the stage; a changed file, wrong parser version or
mismatched effective setting leaves the pending gate and refuses completion.
Export verifies the completed config/facts without inferring them from its own
job environment. These are parser-selection facts, not measured active workers.
Other stages retain their version-1 environment records.

The completed frozen `8e6c89` media build remains its actual serial-PyAV
reference: its logged extension command had `parallel=None`, despite inherited
MAX/CMake/OMP24. Its vendor bytes, wheel/export receipts, warnings and timing
history are retained. The corrected configuration requires a fresh canonical
producer/state and separately recorded execution; it is not a hotpatch or
relabel of that completed build, nor a new installed-media qualification.

The earlier four-CPU/24 GiB example above retains its historical scope. For a
new 24-job media invocation, set `-e MAX_JOBS=24` when creating a separately
resource-budgeted container and retain its actual resource receipt. Use a new
producer checkpoint and owned state. The active e90 SDK snapshot/build and
its receipts remain immutable; they are not relabelled or requalified by this
follow-on. No dependency, model, runtime, generated Dockerfile or framework
source pin changes are implied, and no actual media build is established by
shell-driver unit controls.

#### Media images and audits before CPython 3.15

The historical original source audit rejected every TorchVision mapping, including these
CPU consumer extensions. The additive image retains that failure and the old
producer, installation manifest and actual cold-audit output under protected
`/opt/providerone-pins/audit-history`. Its explicit `revise-audit-policy` step
checks every original installed byte against that retained inventory, preserves
the original framework build receipt, and records separate original-build and
current-audit producer identities. The new policy accepts ordinary consumer
extensions under the existing process audit while still refusing bundled
accelerator-provider roots and substituted known library families. Exact CPU
TorchVision bytes and `CUDA=-1` remain the media audit's responsibility.
At that checkpoint, the corrected 04cf source SDK recorded the then-current source
producer directly; its build does not inherit the earlier strict-policy producer identity. Rebinding
the media image to that corrected SDK reuses the exact pinned media wheel and
native-prefix bytes with their original build receipts, followed by fresh
consumer/source audits and controls. This does not claim a clean media source
recompile against the corrected framework or transfer earlier application tests.
The original recorded media build used
`providerone-v100:software-binding-final@sha256:413c39b178688fba6890afb61264da11f2fc175054b6689241a1d5d5aee5de69`;
that predecessor and its strict-policy failure remain historical evidence.

The corrected rebind is local image ID
`sha256:f1c72b97ae8949a0aab0b1407edd4fc320671fb129e104e39095eb602ce2e94f`
(`providerone-v100:media-socket-04cf2557`), 23,316,923,844 uncompressed bytes.
It preserves all 34 corrected SDK layers and adds 312,481,365 bytes. The
maintained offline recipe completed the exact-wheel installation, retained
baseline/source policy rebind, media audit, official processor probe and source
process audit. Fresh separate media/source audits passed over 4,211/15,634
artifacts, as did the processor probe and 110 installed controls across nine
modules, with zero skips or warnings in 325.85 seconds. These component checks
remain distinct from the fresh complete application CPU gate recorded in the
[corrected-stack receipt](../../../docs/records/receipts/verification-v100-sdk-rebind-cpu-20261026.json).
The later [portable-policy software receipt](../../../docs/records/receipts/verification-v100-portable-policy-cpu-20261027.json)
records a separate 187-module application run on f8 and affected mapping-policy
checks on 6da using the unchanged whole application wheel and media bytes.
Actual successor target acceptance after GPU work, compiler/device/model/
resource/quality and performance gates remain open.
The consumer recipe `Dockerfile.media-binding-verification` that installed the
application wheel onto that cp312 media image was retired with the CPython 3.15.2
port; the media binding tests now run on the media image with the source tree
mounted (see the CPython 3.15.2 build section). The former defaults, including
`providerone-v100:media-dav1d-candidate@sha256:7c547c67e4783f3767b0cb2f88587331b61cef6b4adb595548f7a19deab8ef91`,
remain historical component identities, with no registry publication claim.
Framework metadata queries materialize their own lazy cuDNN component before
collecting mapped-library identity. This changes audit observation order, not
framework/provider binaries. A fresh-process regression compares consecutive
queries; a same-process media/base binding control covers actual warm imports.

The first source builds predated the maintained preflight wrapper. Their exact
archive inputs were independently verified after the builds; subsequent complete
generated-cache receipts record that observation. This does not retroactively
claim that the new preflight checks ran. Historical failed PyAV Make flag quoting
is retained in the private evidence; the supported caller quoting was corrected
without editing PyAV source. A clean independent rebuild remains separate.

Alpha/grayscale/orientation parity, complete advertised-format fixtures, decoded
resource bounds, frame/FPS policy, service integration, actual SC117/mmproj
conversion, full-model/media quality, V100 execution/resources/performance and
compiler issue 6111901 remain separate pending gates. This image establishes no
resident session count or production media qualification. The GB10/Blackwell and
other platform paths are unchanged.

### CPython 3.15 images: first candidate (from the Python 3.15 page)

The measurements on the [3.15 page](../python315-runtime.md#measured-evidence) came from an experimental image assembled outside the
pipeline (FROM the 3.12 image, separate caches). That recipe is superseded and not maintained.
