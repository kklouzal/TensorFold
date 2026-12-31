# ModelOpt calibration image

An experimental container image with NVIDIA ModelOpt, for turning a BF16 checkpoint into NVFP4 on a GB10. It only produces
checkpoints. It does not serve models, and serving does not need it: to serve a model, use the [GB10 guide](../README.md).

**Status.** Built and used in October 2026 for one conversion: Gemma 4 E4B with 1,024 calibration samples. That model served on
the GB10 from 2026-11-01 and was then replaced ([recipe](../../../docs/recipes/gemma-4-e4b.md)). No later conversion and no
comparison of its quality with the BF16 model on held-out data is recorded here. What ran and what did not:
[evidence](EVIDENCE.md).

**You cannot rebuild it from this repository alone.** The image extends one exact verification image, `sha256:2a772b06…` (CPython
3.12, 2026-10-30), which is not published and has the folder and module names
of before 2026-12-31. [`role.py`](role.py) checks that ID. For a new base image, change the ID there and
repeat all steps.

There is no public command for a conversion: `providerone quantize plan` only writes a plan
([guide](../../../docs/quantization.md#offline-nvfp4-planning)). The code that ran the conversion is in
[`src/providerone/offline_quantization`](../../../src/providerone/offline_quantization/).

| Page or file | Content |
| --- | --- |
| [Prepare the inputs](#prepare-native-metadata-before-installation) | baseline, wheel builder, ModelOpt wheel, resolver report, lock |
| [Build the image](#build-and-api-admission) | the Docker build and its checks |
| [Rules for GPU runs](#rules-for-gpu-runs) | caches, entrypoint, import paths |
| [GPU test environment](TEST-ENV-INTEGRATION.md) | a separate image that runs ModelOpt's own GPU tests |
| [ModelOpt patch](modelopt-fork/README.md) | why ModelOpt is patched, and how to rebuild the patched source |

## The ModelOpt source

The image uses fork commit `a851b028ecbd5f843eb1fc05b93cc2d0abed0de3`. It exists only in the
[bundle](modelopt-fork/modelopt-triton39.bundle) in this repository (SHA256
`adfee7d91e371c90eebe8c4da33c4eb1572760322187d8f67662990c34a9221d`), not on NVIDIA's or ProviderOne's remote. It is based on
NVIDIA's `e352caca3c36236fc15adea2627a9d42788380c4`. The [source record](modelopt-fork/source.json) has all hashes.

- Its Hugging Face extra accepts Transformers `>=5.5,<5.19`, which includes the `5.17.0` of the base image used in October 2026; stable
  ModelOpt 0.47 excludes 5.17. Today's ARM64 pins have 5.22.2, which is outside that range.
- The full extra also adds DeepSpeed and diffusion packages that are not needed, so only the base wheel is installed. The smoke test
  imports quantization and the unified Hugging Face export. If it needs another package, resolve that package explicitly.
- The base image's own packages keep their versions and metadata.

<a id="prepare-native-metadata-before-installation"></a>

## Prepare the inputs

### Conditions

The operator runs all commands in the **exact base image**, CPU only, with no
NVIDIA devices, the original `foundation_guard.py run` CPU activation, network
only for metadata/wheel acquisition, bounded memory/no swap and a two-CPU quota.
Record the CPU set that the container really gets; a host service may change the requested one.
The original runtime's constraints remain in force. The source checkout/archive
and built wheel are operator-provided immutable inputs, not an editable copy of
ProviderOne. Preserve the exact archive SHA256, source commit, wheel SHA256,
build-tool versions/command/log and actual checkout-derived wheel version.
Do not invent a release number or edit ModelOpt metadata. Its setuptools build
requires `setuptools>=80` and `setuptools-scm>=8`; missing build dependencies
need their own constrained, hashed isolated build-tool solution. Do not install
them in the sealed baseline or use build isolation that silently changes Torch.

This exact base contains an older ProviderOne application. The initial smoke
tests ModelOpt APIs without claiming the new producer pipeline is installed.
Before building a runnable new ProviderOne producer, update the owned application
wheel first through `Dockerfile.application`, retain its image/source identity,
then capture a new baseline and explicitly admit that image in this role's
versioned base pin. Updating ProviderOne after the producer seal invalidates its
baseline. A source-mounted development run must be labeled separately.

### Bootstrap the wheel builder

The base already has setuptools 81 and wheel 0.47. The missing build requirement
is setuptools-scm; the optional `build` frontend is not needed.
First capture the baseline with `role.py snapshot --output /work/baseline`. In that same native
CPU environment run the full binary-only resolver (no installation):

```bash
python3 -m pip install --dry-run --only-binary=:all: \
  --report /work/build-tools-resolver.json \
  --constraint /work/baseline/constraints.txt 'setuptools-scm>=8'
```

Acquire those report-selected wheels and write source provenance containing the
pinned ModelOpt `source_commit` and actual `source_archive_sha256`. Generate
the same independently audited role with `role.py prepare --kind build-tools`
and all five preparation flags below. This explicit kind permits only
setuptools-scm>=8 and its reviewed vcs-versioning dependency; any further
dependency requires a concrete review. The actual 2026-10-31 native report
selects setuptools-scm 10.3.4 and vcs-versioning 2.6.0. The latter's packaging>=26.2
is satisfied by unchanged baseline 26.3. Hashes come from that actual report;
these descriptions do not substitute for the generated lock.

Use the generated build-tools context with the same Dockerfile/named context
and `--target build-tools`. Its CPU smoke imports public backend APIs without
building source or importing ModelOpt.

### Add Git to the wheel builder

The original base has **no Git executable**, and setuptools-scm needs one to build the source. So a reviewed Git add-on goes into
the build-tools image only. Use authenticated Ubuntu 24.04/ARM64 metadata, simulate no-recommends/no-upgrade, reject any proposed
replacement of an installed package, and retain the exact new DEB closure (Depends/Pre-Depends, architecture, versions, URLs and
SHA256). Materialize only reviewed artifacts offline; preserve every old dpkg version, SDK/provider/Python baseline and seal added
files/links. Git does not belong to the final ModelOpt producer image. No host binary mount or SCM override is a replacement for
this prerequisite.

The read-only archive inspection command is:

```bash
python3 /producer-tools/git_os.py plan \
  --metadata /work/git-metadata-v1 --debs /work/git-debs-v1 \
  --acquisition /work/git-deb-acquisition-v1.json \
  --manifest /work/git-os-plan-v1.json
```

Execute it in the exact native container; it writes only the report and temporary
container inspection files. Review the complete control scripts, dependencies,
ELF SONAME/NEEDED entries, symlinks and existing-path collisions before install.
The report binds its inspector source SHA. The actual 14-artifact report contains
1,273 payload entries and 27 ELF files with no old non-directory collisions.
Expected maintainer effects include the shared `ldconfig` cache; original SDK
provider files and package versions remain protected independently.

The approved Git context contains `manifest.json` (that exact reviewed plan)
and `debs/`. Add these arguments **only** to the build-tools image command:

```bash
--target build-tools --build-arg CALIBRATION_PARENT=git-sdk \
--build-context git-inputs=/ABSOLUTE/REVIEWED_GIT_CONTEXT
```

The `git-sdk` stage materializes the 14 artifacts offline through dpkg, checks
every old package's version/configuration status, and seals added files/links.
Both the pre/post SDK audits and complete configuration are required; a failed
install never publishes an OS seal. Python tools and dependency prefixes are
sealed afterward. The producer's default parent is `sdk`, so it inherits no Git.
The prerequisite checker verifies the Git OS seal before executing Git itself.

The base's dpkg configuration excludes man pages, translations and
most documentation, while reincluding copyright and `changelog.*`. Schema2
inspection pins the exact configuration-file hashes and those five ordered
rules. It declares every potentially filtered non-runtime path before install;
the OS seal records each actual omission and its rule. Missing executables,
ELF libraries, helpers, conffiles or reincluded documentation remain errors.
Present optional symlinks are sealed normally. No baseline filter is changed.
This follows dpkg's documented last-match path-filter semantics; dpkg may retain
extra directory/symlink entries to support included children.
[Ubuntu 24.04 dpkg path filters](https://manpages.ubuntu.com/manpages/noble/man1/dpkg.1.html).

### Build the ModelOpt wheel

Before the source build, run the prerequisite
check in the same CPU environment/user as the forthcoming build:

```bash
python3 /opt/providerone-calibration/tools/wheel_preflight.py \
  --source /source/Model-Optimizer --output /work/new-wheel-output
```

It checks the selected Git path and real version, source and Git-metadata
permissions, and the new output path's writable parent. It creates no output
directory and imports no build backend. The build consumer repeats the checks
at use and imports Setuptools only after them; it records the actual Git path
and version. A preflight pass is not a source/build/SCM-version qualification.

Then build the wheel in CPU mode:

```bash
python3 /opt/providerone-calibration/tools/role.py run \
  /opt/providerone-calibration/tools/build_wheel.py \
  --source /source/Model-Optimizer --output /work/new-wheel-output \
  --source-archive-sha256 ACTUAL_ARCHIVE_SHA256
```

Execute that command through `foundation_guard.py run` with no NVIDIA devices,
bounded CPU resources and no network. Use the checkout owner's UID/GID and
writable user-owned output; keep Git's ownership checks intact. The source must
be the clean exact pinned Git checkout with sufficient history/tags, reconstructed
from the recorded upstream and owned bundle. Normal backend generated outputs are
allowed; uncommitted tracked changes and SCM pretend-version
overrides are rejected. The public PEP517 backend executes in the same managed
interpreter, retaining the append-only build-tools prefix. The wheel version is
whatever genuine setuptools-scm derives. Output `source.json` records the real
wheel version/hash, exact fork commit, upstream/bundle provenance and build-tool
versions for the subsequent producer solution.
Both static build requirements and the public backend's dynamic
`get_requires_for_build_wheel()` requirements must already be satisfied; no
implicit installation is allowed. Backend code execution is root-reviewed and
network-isolated; CPU API imports alone do not prove absence of compilation.
This build-tools image is not the final producer image and does not become a new
dependency baseline: producer dependencies are resolved against the original
exact baseline, using the built wheel as input.

### Resolve and lock the additions

The steps are ordered so that a dependency conflict fails before installation:

1. Mount the canonical `deploy/gb10/calibration` read-only as `/producer-tools`
   and an empty writable evidence directory as `/work`.
   Run `python3 /producer-tools/role.py snapshot --output /work/baseline`, or reuse
   the exact unchanged baseline snapshot already captured for the builder.
2. With the source-pinned ModelOpt wheel in `/work/wheels`, run the full resolver:
   `python3 -m pip install --dry-run --report /work/resolver.json
   --only-binary=:all: --constraint /work/baseline/constraints.txt /work/wheels/EXACT_MODELOPT.whl`.
   Do not use `--no-deps`, `--ignore-installed`, `--upgrade`, or fake platform
   metadata in this resolution. Keep the full report and failure log.
3. Acquire each report-selected wheel exactly (no sdist dependency builds),
   verify the report's SHA256 and wheel tags, and retain it in `/work/wheels`.
   Write `/work/source.json` with `source_commit`, `source_archive_sha256`,
   `wheel_sha256` and the build provenance above. No unrecorded network inputs.
4. Generate the role from the actual report, not handwritten package pins:

   ```bash
   python3 /producer-tools/role.py prepare \
     --baseline /work/baseline/baseline.json --report /work/resolver.json \
     --wheels /work/wheels --provenance /work/source.json --output /work/generated
   ```

The generator validates the complete active dependency closure, including edges
satisfied by unchanged baseline packages and transitively requested extras.
The generated manifest records baseline-satisfied versions separately from new
distributions. Local artifacts are permitted only for the source-pinned ModelOpt
wheel. All other origins require HTTPS, wheel hashes and real native resolution.

<a id="build-and-api-admission"></a>

## Build the image

Have somebody else review the source, the report and the generated files.
Put `manifest.json`, `requirements.lock` and `wheels/` into one directory, the named context, and build:

```bash
set -euo pipefail
P1_CALIBRATION_BASE=local/providerone-e2b-verification-base:20261030
P1_CALIBRATION_BASE_ID=sha256:2a772b064f593ae9a4436562c4c26ceaa60cec55709992cbf966b74b16bc649c
test "$(docker image inspect --format '{{.Id}}' "$P1_CALIBRATION_BASE")" = "$P1_CALIBRATION_BASE_ID"
# Use the inspected default docker driver; a separate docker-container builder
# does not inherit this engine's local image store. Do not retag concurrently.
docker buildx build --builder default --pull=false --load --network=none \
  --build-arg CALIBRATION_BASE_IMAGE="$P1_CALIBRATION_BASE" \
  --build-context producer-inputs=/ABSOLUTE/GENERATED_INPUT_CONTEXT \
  -f deploy/gb10/Dockerfile.calibration -t local/providerone-calibration:candidate .
test "$(docker image inspect --format '{{.Id}}' "$P1_CALIBRATION_BASE")" = "$P1_CALIBRATION_BASE_ID"
```

Retain both inspected IDs and the complete build log. The tag is a local lookup
handle; it is not an invented registry digest. Its actual config ID must match
the fixed baseline before and after the build. The same checks and
`--pull=false` apply when selecting `--target build-tools`. Missing/mismatched
images, an unavailable selected builder or failed audits stop qualification.
The generated baseline payload hashes and original full SDK/provider audits
remain mandatory; local tag checks alone are not stack verification.

Installation uses `--no-deps` only to materialize the **already fully resolved,
independently checked**, hash-locked addition set offline. Both preinstallation
wheel validation and postinstallation union checks are mandatory. Baseline
packages cannot be reinstalled, shadowed or upgraded. `.pth`, site customization,
and bundled replacement CUDA/driver/C++ provider libraries are rejected. Only
the named Python ModelOpt/NVML binding distributions have an explicit exception
to the conservative `nvidia-*` package-name rule; they receive the same payload
checks. An independent file-content seal covers the complete new prefix; the
old foundation audit still covers exactly its original surfaces.
The independent seal also covers the role's executable tools and requirements
lock. Consumer script arguments are forwarded literally after the script path.

The CPU smoke imports quantize/export and the selected NVFP4 recipes, checks
effective combined dependencies, verifies mapped providers, and requires zero
CUDA initialization. It loads no model and executes no NVFP4 GEMM/calibration.
ModelOpt's optional real-GEMM TensorRT-LLM backend is not an implicit dependency
or a promised capability. Any ModelOpt JIT operator later needs separately
reviewed exact source/cache/compiler identity, bounded workspace and original
qualified SDK/provider proof before execution.

## Rules for GPU runs

The protected startup mapping supplies the effective compiler/cache paths and
overrides raw cache environment requests. Isolate producer caches with a
dedicated host backing mounted at `/cache`, preserving that logical namespace.
Record compiled source, compiler flags, binary hashes, effective paths and
provider checks. A build-body receipt is not successful final qualification:
require the enclosing role's final audits and exit status as well. The bounded
FP8 helper has passed CPU build/load checks and ran in the guarded synthetic GPU
calibration ([evidence](EVIDENCE.md)); that small run does not qualify its full-model
numerical behavior.

For a GPU run, keep the **original** chain of CUDA entrypoint, NVIDIA entrypoint and
`foundation_guard.py checked-run`, and pass
`python3 /opt/providerone-calibration/tools/role.py run SCRIPT` as the final
consumer. Never substitute a bare Python entrypoint. The producer appends its
prefix only after managed foundation activation. Actual weights, calibration
data, resource guard, recipe/export coverage and quality gates remain separate.

The consumer owns a temporary import namespace. Sealed Setuptools 81 normally
appends its `_vendor` fallback; that exposes its bundled wheel 0.46.3 metadata
alongside installed wheel 0.47.0 without changing the effective public import.
The role allows only that exact append after the selected paths and checks the
loaded origins of the five adopted public build APIs. A public `wheel` or
`packaging` alias to vendored code remains an error. On every outcome the role
restores the entire original `sys.path` before independent package/file/provider
audits; it does not discard distinct-distribution errors by package name.
An actual fresh base-container control verified original public wheel 0.47.0
and packaging module paths and the namespace restoration. It does not replace
the subsequent two-wheel role-image smoke or actual source-wheel build gates.
