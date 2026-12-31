# Managed CUDA foundation

How the container images for GB10 (ARM64) and modern discrete NVIDIA GPUs (AMD64) are built: which CUDA, PyTorch and Triton
versions they use, how to prepare the pinned inputs, how to build, what the build protects, and how to move to newer versions.
V100s need a different stack: [source-built foundation](../v100/source-foundation.md).

- [Selected versions and their status](#status-of-the-selected-inputs)
- [Prepare the tracked selected inputs](#prepare-the-tracked-selected-inputs)
- [Build and audit](#build-and-audit)
- [What the image protects](#what-the-image-protects)
- [Interpreter, owned source builds and native add-ons](#interpreter-owned-source-builds-and-native-add-ons)
- [Refresh selected dependencies](#refresh-selected-dependencies)

<a id="status-of-the-selected-inputs"></a>

## Selected versions and their status

| | ARM64 | AMD64 |
| --- | --- | --- |
| Pin file | [nightly-pins.json](nightly-pins.json), 2026-12-01 | [nightly-pins-amd64.json](nightly-pins-amd64.json), 2026-11-16 |
| Base image | NVIDIA CUDA 13.4.3 cuDNN development, Ubuntu 24.04 | the same |
| CPython | 3.15.2 | 3.15.2 |
| Torch | `2.17.0.dev20261201+cu134` | `2.16.0.dev20261111+cu134` |
| TorchVision | `0.30.0.dev20261201+cu134` | `0.30.0.dev20261111+cu134` |
| Triton | `3.9.0+gitb7ddcf86`, the wheel republished on 2026-11-27 | the same version, the wheel before it was republished |
| Native add-ons | cuSPARSELt 0.10.0.12-1, NVSHMEM 3.8.0-1 | the same |
| What ran | the [changelog](../../CHANGELOG.md) names two GB10 production images from December: source `77c7cf6f`, the commit of these pins, then `f6a55496`. Their build records are not in this repository | the `runtime` and `verification` images built on 2026-11-17 and passed all build checks; no CPU tests in the image, no GPU run |

- **The AMD64 wheels were not checked again.** PyTorch replaced the ARM64 Triton wheel under the same name, which broke the pinned
  hash ([record](history/foundation-refresh-20261201.md)). If the AMD64 build stops with a hash mismatch, [refresh the
  selection](#refresh-selected-dependencies).
- cuSPARSELt and NVSHMEM are installed because Torch links them. Distributed runs with NVSHMEM were never tested.
- `cu134` in a wheel name is the CUDA minor version. The pin file and the build checks decide the exact toolkit.
- How the versions were chosen: [refresh of 2026-11-11](history/foundation-refresh-20261111.md) and [ARM64 re-lock of
  2026-12-01](history/foundation-refresh-20261201.md).

## Prepare the tracked selected inputs

An ordinary build uses the seven files already tracked for its architecture:
the pin file, four locks, the constraints and the manifest. It does not need a
new resolver report or a private wheel collection. The pin file is
the authority for immutable base references, the CPython interpreter archive,
official wheel identities, owned source builds and the two required native
runtime addons. [`platform_pins.py`](platform_pins.py) maps each architecture to its files.

Run the following from the repository root in Bash with Git, Python 3.11+, curl,
GNU coreutils and Docker Buildx available. Choose `amd64` for a native AMD64
builder or `arm64` for a native ARM64 builder. A client can use a remote native
builder; the platform flag alone does not establish native hardware execution.
For a remote builder, set `TF_BUILD_JOBS` from that builder's available CPU count,
rather than the client's `nproc`.

This prepares minimal named contexts outside the checkout and prints their
retained path before any metadata or network step can fail. The addon URLs and
whole-file hashes are read from the selected pin JSON; do not copy their values
into another configuration file.

```bash
set -euo pipefail

TF_BUILD_ARCH=amd64       # Use arm64 with the corresponding native builder.
TF_BUILD_JOBS="$(nproc)"  # Available CPUs for this local native builder.
TF_BUILD_INPUTS="$(mktemp -d -t providerone-foundation.XXXXXXXX)"
printf 'Foundation build inputs: %s\n' "$TF_BUILD_INPUTS"
TF_FOUNDATION_PINS="$TF_BUILD_INPUTS/pins"
TF_FOUNDATION_ARTIFACTS="$TF_BUILD_INPUTS/artifacts"
mkdir -p "$TF_FOUNDATION_PINS" "$TF_FOUNDATION_ARTIFACTS"

# Copy the seven existing selected files using their maintained filename mapping.
# The same pin JSON supplies the base reference, the interpreter archive and both
# exact addon identities; all three downloads use the same checked loop below.
python3 - "$TF_BUILD_ARCH" "$TF_FOUNDATION_PINS" \
  "$TF_BUILD_INPUTS/base-image.txt" "$TF_BUILD_INPUTS/python-sha256.txt" \
  > "$TF_BUILD_INPUTS/native-addons.tsv" <<'PY'
import json
from pathlib import Path
import shutil
import sys

source = Path("deploy/gb10").resolve()
sys.path.insert(0, str(source))
from platform_pins import platform_pins

target = platform_pins(sys.argv[1])
destination = Path(sys.argv[2])
for field in ("pins", "foundation", "runtime", "verification", "constraints", "manifest", "build"):
    filename = getattr(target, field)
    shutil.copyfile(source / filename, destination / filename)
pins = json.loads((destination / target.pins).read_text())
Path(sys.argv[3]).write_text(pins["base"] + "\n")
Path(sys.argv[4]).write_text(pins["interpreter"]["sha256"] + "\n")
for addon in [*pins["native_addons"], pins["interpreter"]]:
    print(addon["artifact"], addon["url"], addon["sha256"], sep="\t")
PY

git rev-parse HEAD > "$TF_BUILD_INPUTS/source-revision.txt"
sha256sum "$TF_FOUNDATION_PINS"/* > "$TF_BUILD_INPUTS/pin-inputs.sha256"

# Download only the two addon records and the interpreter archive declared by the
# current selected pins. A canonical name is published only after the complete
# checksum succeeds.
while IFS=$'\t' read -r TF_DEB_NAME TF_DEB_URL TF_DEB_SHA; do
  TF_DEB_TMP="$(mktemp "$TF_FOUNDATION_ARTIFACTS/.${TF_DEB_NAME}.XXXXXXXX")"
  curl --fail --show-error --location --proto '=https' --proto-redir '=https' \
    --output "$TF_DEB_TMP" "$TF_DEB_URL"
  printf '%s  %s\n' "$TF_DEB_SHA" "$TF_DEB_TMP" | \
    sha256sum --check | tee -a "$TF_BUILD_INPUTS/native-addon-checks.log"
  mv -- "$TF_DEB_TMP" "$TF_FOUNDATION_ARTIFACTS/$TF_DEB_NAME"
done < "$TF_BUILD_INPUTS/native-addons.tsv"

TF_BASE_IMAGE="$(cat "$TF_BUILD_INPUTS/base-image.txt")"
TF_PYTHON_SHA256="$(cat "$TF_BUILD_INPUTS/python-sha256.txt")"
TF_SOURCE_REVISION="$(cat "$TF_BUILD_INPUTS/source-revision.txt")"
export TF_FOUNDATION_PINS TF_FOUNDATION_ARTIFACTS TF_SOURCE_REVISION TF_BUILD_JOBS TF_PYTHON_SHA256
```

A failed transfer or checksum ends the shell before the file gets its final
name. Keep the printed input directory and its checksum records
for diagnosis. The image build verifies the hashes and the Debian
metadata again.

## Build and audit

Stay in the shell of the preparation block, because the command uses its variables.
The two input directories go to Docker as named contexts. This is the maintained build command
for every target and architecture; other guides link here rather than
repeating it. The example builds the verification target:

```bash
docker buildx build --platform "linux/$TF_BUILD_ARCH" --load --target verification \
  --build-context "foundation_pins=$TF_FOUNDATION_PINS" \
  --build-context "foundation_artifacts=$TF_FOUNDATION_ARTIFACTS" \
  --build-arg "BASE_IMAGE=$TF_BASE_IMAGE" \
  --build-arg "PYTHON_SHA256=$TF_PYTHON_SHA256" \
  --build-arg "SOURCE_REVISION=$TF_SOURCE_REVISION" \
  --build-arg "MAX_JOBS=$TF_BUILD_JOBS" \
  --tag providerone-fork:verification --file deploy/gb10/Dockerfile .
```

| Target | Use | Tag in the guides |
| --- | --- | --- |
| `runtime` | serving | [discrete GPU](../discrete-gpu/README.md): `providerone-fork:local`; [GB10](README.md#full-build): a tag of your own until the image is tested |
| `verification` | the same image with Git, pytest, the tests and the tools | `providerone-fork:verification` |

Compose can run the same `runtime` build with the overlay [`compose.build.yaml`](compose.build.yaml). It reads the variables that
the preparation block exports, plus the service profile's own (for
the discrete GPU profile, its `.env` file):

```bash
docker compose --env-file deploy/discrete-gpu/.env -f deploy/discrete-gpu/compose.yaml \
  -f deploy/gb10/compose.build.yaml build
```

Check the built image without a GPU. `foundation_guard.py run` skips the driver check but activates the
foundation; `-o pythonpath=tests` makes pytest test the installed wheel instead of `src`:

```bash
docker run --rm --network none -e NVIDIA_VISIBLE_DEVICES=void \
  --entrypoint python3 providerone-fork:verification \
  /opt/providerone-pins/foundation_guard.py audit
docker run --rm --network none -e NVIDIA_VISIBLE_DEVICES=void \
  --entrypoint python3 providerone-fork:verification \
  /opt/providerone-pins/foundation_guard.py run -- \
  python3 -m pytest -o pythonpath=tests
```

GPU tests go through the normal entrypoint `cuda_entrypoint.py` with the same `-o pythonpath=tests`; the [GB10
guide](README.md#test-an-image) has the command. A new foundation changes compiler and kernels, so results from an older image do
not carry over: run CPU, GPU and model checks again and record the image with them.

`providerone update` refuses in-place mutation in a managed image. Rebuild with
the selected audited foundation inputs to update the application; unmanaged
editable/developer installations retain their existing update behavior.

## What the image protects

| Part | Where | Who may change it |
| --- | --- | --- |
| CUDA headers, compiler, tools, cuDNN, NCCL | the base image | nobody: package versions are held, files are hashed |
| Torch, TorchVision, Triton, pip and everything they need | `/opt/providerone-foundation` | nobody after the build seals it |
| ProviderOne, its dependencies and the test packages | `/opt/providerone-venv` | the guarded installer of the build |

The protection covers normal installation and startup. It does not stop a root user who changes files on purpose. Keep the
upstream dependency metadata of the wheels: do not remove a CUDA requirement to make a wheel fit a newer SDK, but choose a base
image that fits. A patch of vendor source needs an explicit decision first.

Before any apt/Python preparation, the image records the original native SDK
and compiler/runtime package versions, file SHA256s and symlink targets, and
holds those packages. Nonheld OS packages are upgraded before Python preparation;
the original state is checked immediately afterward and again after native
add-ons and dependency installation. Held packages are never unheld to satisfy
a new dependency closure.
It seals protected Python files, native providers, compiler dependencies and
artifact identities. App and test installers accept only their disjoint generated
locks, install with hashes and `--no-deps`, and perform full before/after content
audits. The app wheel receives a separate owned-package/payload check. `pip check`
continues to validate genuine upstream dependency metadata.
The C++ runtimes come from the protected compiler-package inventory; private
copies bundled with SDK tools remain protected but cannot supply that runtime.

`nccl_provider` explicitly selects `native` (default) or protected
`nvidia-nccl-cu13`. The image binds `TF_NCCL_LIB` to that physical library,
refuses a conflicting override, verifies its native version against the exact
nightly dependency when present, and refuses a second physical NCCL provider.
An older base NCCL cannot silently satisfy a newer nightly requirement.

At every start:

- The application environment sets the compiler tools and the cache location from a sealed mapping before any native import, also
  for direct Python and test commands.
- The launcher checks package origins and versions, the mode, size, time and real path of the files, the SDK's own links and the
  CUDA libraries that are really loaded. It loads TorchVision's native and image extensions and checks their registered CUDA image
  operators; it does not decode a JPEG on the GPU.
- It tests the driver API in a fresh process. The base image's forward-compatibility libraries are used only after a successful
  probe of the actual device; an old compatibility marker counts for nothing. NVIDIA's entrypoint still runs, and the final
  library check comes after it.
- The process that serves loads the sealed core libraries before Torch and keeps them. `TORCH_USE_RTLD_GLOBAL` stops Torch from
  loading the copies in its own wheels. The helper processes of the launcher skip this step.
- One exception: the CUDART and NVJPEG libraries bundled in the official TorchVision wheel may load as well, if they match the
  wheel's own file list. So not every component uses only the base runtime.
- Triton's compiler, tools and libdevice are compared with the files that were really used. A compiler wrapper puts the
  selected SDK headers first; Triton's source is unchanged.

Files are hashed completely only during the build, a managed installation and an explicit audit. The checks at startup compare
sizes and times and assume that nobody changes the files; they are no proof against somebody who restores timestamps. All caches
include the sealed runtime, package, native-provider, compiler and tool/header identities plus the actual installed ProviderOne
wheel SHA256. A changed foundation requires a fresh namespace and requalification.

Before sealing, the build normalizes owned/copied regular-file timestamps to
whole seconds, the precision retained by the verified image-layer export.
Owned JSON publications use the same preparation. Original SDK files and alias
targets are left unchanged. Startup still compares exact nanosecond timestamps;
it does not round a changed file's timestamp or relax content-hash audits.

## Interpreter, owned source builds and native add-ons

Ubuntu 24.04 has no CPython 3.15. The image installs the pins' python-build-standalone `install_only_stripped` archive at
`/opt/python3.15` (contents unchanged; its group-writable modes are reduced to the usual 0755/0644) after checking the
`PYTHON_SHA256` build argument; the selector binds that argument, the archive name and the running version to the pins, and the
seal records the archive with the native add-ons. The interpreter tree itself is not sealed (the earlier apt interpreter was not
either). Its sysconfig names clang; owned builds use GCC, and runtime extension builds use the sealed compiler wrappers.

`owned_builds` lists selected versions without a target wheel: pyyaml 6.0.3 and
xgrammar 0.2.9 have no cp315 wheels. Each record pins the PyPI sdist URL and
SHA256, its build requirements (the sdist's declared ones plus, for xgrammar,
the CMake 3.18+ and Ninja that scikit-build-core requests from a build host
without them) and at most `CFLAGS`/`CXXFLAGS`.
xgrammar builds with `CXXFLAGS=-Wno-error=odr`: GCC 13 LTO reports `-Wodr` for
`std::variant` across its C++17 core and C++20 tvm-ffi bindings, and upstream
`-Werror` makes it fatal (the warning stays visible). The resolver keeps these
sdists in the manifest's runtime role, not in the runtime lock. The discarded
`owned-builds` stage installs the build lock's wheels into a separate venv and
runs `owned_builds.py`, which fetches each sdist by hash and builds it with
`--no-build-isolation --check-build-dependencies --no-index`; nothing unpinned is
downloaded. The guard then installs the locked runtime wheels and exactly one
built wheel per owned record, with full audits, and records the wheel SHA256s in
the foundation state. pyyaml builds without libyaml headers in the base, so its
optional C loader is absent (ProviderOne does not use it). On CPython 3.15 the
Torch metadata no longer requires `cupti-python` or `cuda-bindings`; ProviderOne
imports neither and uses the base SDK's CUPTI.

Put any explicitly declared native add-on `.deb` artifacts and acquisition
receipts in a minimal regular-file artifact directory.
`native_addons` records each artifact's SHA256, Debian package and exact version.
Only these artifacts are installed; missing Debian dependencies fail the build
rather than resolving another toolkit. Add-ons cannot replace installed base
packages.

## Refresh selected dependencies

Only needed to move to newer wheels, a newer base image, or when a pinned wheel no longer exists. The order:

1. Edit the pin file of the architecture (`nightly-pins.json` or `nightly-pins-amd64.json`): base image digest, interpreter
   archive, exact Torch, TorchVision and Triton wheel URLs and SHA256s, `foundation_roots`, `owned_builds` and a new `cache_key`.
2. Resolve on a native machine of that architecture (`resolve_dependencies.py`).
3. Generate the locks from the report (`lock_dependencies.py`). Never edit a generated lock by hand.
4. Copy the generated files into `deploy/gb10/`, commit them with the pin file and the report, and write a dated record in
   [history](history/).
5. Prepare the inputs, build, and repeat the CPU, GPU and model checks.

`resolve_dependencies.py` verifies the downloaded interpreter archive against the pins, extracts it into a temporary directory and
writes one pip dry-run report for the foundation, application, verification and owned-build roots. Only the owned packages may
resolve to sdists. `--constraints-manifest` keeps every version an earlier manifest records, so the packages to refresh must be
removed from it first. Binary wheel acquisition remains official HTTPS, including the official `download-r2.pytorch.org` redirect
host; local file wheel reports are refused. Run both tools with Python 3.12+ and `packaging` installed, after the [input
preparation](#prepare-the-tracked-selected-inputs), which downloads the interpreter archive:

```bash
# ARM64. For AMD64: foundation-manifest-amd64.json and nightly-pins-amd64.json.
TF_MANIFEST=deploy/gb10/foundation-manifest.json
TF_PINS=deploy/gb10/nightly-pins.json
TF_REFRESH="$(mktemp -d -t providerone-refresh.XXXXXXXX)"

# Keep every version except Torch, TorchVision, Triton and their CUDA wheels.
jq '.roles |= map_values(with_entries(select(.key as $k | ($k|IN("torch","torchvision","triton","cuda-toolkit") or startswith("nvidia-")) | not)))' \
  "$TF_MANIFEST" > "$TF_REFRESH/constraints.json"

python3 deploy/gb10/resolve_dependencies.py --architecture "$TF_BUILD_ARCH" \
  --archive "$(ls "$TF_FOUNDATION_ARTIFACTS"/cpython-*-install_only_stripped.tar.gz)" \
  --pins "$TF_PINS" --constraints-manifest "$TF_REFRESH/constraints.json" \
  --output "$TF_REFRESH/resolver-$TF_BUILD_ARCH.json"
python3 deploy/gb10/lock_dependencies.py --architecture "$TF_BUILD_ARCH" \
  --pins "$TF_PINS" --report "$TF_REFRESH/resolver-$TF_BUILD_ARCH.json" \
  --output-directory "$TF_REFRESH/generated"
```

The generator still accepts a declared `--cross-report` for wheel-only selections,
but pip's cross-platform mode cannot select the owned sdists, so the current
selection needs native reports. The outputs are separate foundation, runtime,
test and build locks, exact protected constraints and a provenance manifest. Do
not hand-edit generated locks. The selector validates the base, interpreter and
every relationship between pins, manifest and all locks before publishing the
native selection. The old pins and locks under [history/20261006](history/20261006/README.md) are
evidence and a test oracle, not a deployment fallback.

The generator checks wheel architecture/ABI, Python versions, approved origins,
nightly hashes and the full target dependency closure, including transitive
extras. A cross report requires explicit declaration and retains its actual
resolver architecture; kernel-dependent markers require native resolution.
The new report must preserve the relevant genuine pip metadata and its original
byte hash.

<a id="first-arm64-generation-after-the-cpython-315-port"></a>

### On a builder without Python 3.12

Take the pinned interpreter for the tools, too. After the input preparation:

```bash
TF_TOOLS="$(mktemp -d -t providerone-tools.XXXXXXXX)"
tar -xzf "$TF_FOUNDATION_ARTIFACTS"/cpython-*-install_only_stripped.tar.gz -C "$TF_TOOLS"
"$TF_TOOLS/python/bin/python3.15" -m venv "$TF_TOOLS/venv"
grep '^packaging @' deploy/gb10/requirements-runtime.lock > "$TF_TOOLS/packaging.lock"
"$TF_TOOLS/venv/bin/python" -m pip install --require-hashes --no-deps -r "$TF_TOOLS/packaging.lock"
```

Then run the two tools above with `"$TF_TOOLS/venv/bin/python"` instead of `python3`.
