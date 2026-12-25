# SC117 on eight V100s: qualification records, October and November 2026

Procedures, candidates and open gates of the Qwen3.8 Flash Next (SC117) lane while it was qualified. The images and environment variables
named here belong to those checkpoints. To serve SC117 today, use the [V100 guide](../README.md#production-launch-compose-default).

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
[observed graph demand](../../../docs/records/trials/observed-graph-demand.md#intermediate-row-keys)).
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

This AMD64 development profile builds the installed TensorFold wheel with the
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
  --target verification -f deploy/v100/Dockerfile -t tensorfold-v100:source-development .
docker run --rm --network none tensorfold-v100:source-development \
  /opt/tensorfold-pins/source_foundation.py audit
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
passed; the [validation record](../../../docs/records/v100-flashnext-validation.md)
tracks their final status.

At that checkpoint the plain shipping service was healthy on port 8000 with three
equal 262,144-token windows. Its 128-input/512-output quiet decode measured 54.04/54.42/59.78 tokens/s;
all complete benchmark outputs and three simultaneous responses matched the
qualified candidate. Existing C3 remains stopped for rollback. The finite
closeouts are complete; 100 single-request tokens/s remains unmet.
