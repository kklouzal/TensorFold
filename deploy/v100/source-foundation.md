# Native V100 source foundation

How the base image for eight V100s is built: CUDA 12.9, and PyTorch, NCCL and Triton compiled from sources for SM70 (the V100's
architecture). Every V100 server of this project runs on an image made this way.

**You rarely need this page.** To change ProviderOne itself, put a new wheel on an existing image:
[application wheel updates](#whole-application-wheel-updates), or for DeepSeek [`ds41/build.sh`](ds41/README.md#start-it). Build the
foundation only to change CUDA, PyTorch, NCCL, Triton or Python.

The target is Linux AMD64, Ubuntu 24.04 in the container, CPython 3.15.2 and V100 SXM2 GPUs. GB10 and newer discrete GPUs use
[CUDA 13 images](../gb10/foundation.md) with their own inputs.

**On this page**

- [What is in it](#what-is-in-it)
- Build: [build stages](#build-stages), [Python packages built here](#owned-cpython-315-builds),
  [fetching the inputs](#reacquire-the-frozen-build-inputs), [Ninja](#fixed-ninja-producer-boundary), [changing a pin](#changing-a-pin)
- From the foundation to a serving image: [the image chain](#the-image-chain),
  [application wheel updates](#whole-application-wheel-updates)
- Check: [software audit](#portable-build-and-host-audit-policy), [probes on the GPU](#required-primitive-and-library-gates),
  [compiler issue 6111901](#compiler-issue-6111901-remains-a-release-gate)
- Verification tools: [contract driver](#installed-contract-driver), [cancelling a run](#host-controller-and-cancellation),
  [CAP40 mode](#isolated-vma-fd-verification-mode), [teacher operation](#closed-owned-teacher-model-operation)
- Records:
  [builds and receipts of October and November 2026](history/sc117-qualification-2026-10.md#text-moved-from-the-v100-guides-on-2026-12-25)

## What is in it

[source-pins.json](source-pins.json) holds the exact versions, commits, sizes and hashes.

| Component | Version | Notes |
| --- | --- | --- |
| Base image | `nvcr.io/nvidia/cuda:12.9.2-devel-ubuntu24.04` | pinned by digest; brings nvcc 12.9.86, cuBLAS 12.9.2.10, Nsight Compute 2025.2.1.3 and Compute Sanitizer 12.9.79 |
| PyTorch | 2.16.0.dev20261111, commit `09b29f3a`, with [one patch](framework-patches/0001-owned-aten-and-socket-corrections.patch) | the patch keeps the ATen CMake install relocatable and corrects the socket addresses in diagnostics |
| NCCL | 2.32.6-1 | installed at `/opt/providerone-native`; the base image's 2.27.3 stays installed and unused |
| CCCL (CUB, Thrust, libcu++) | 3.5.0 | replaces the toolkit's older headers |
| CUTLASS | 4.8.1 | for ProviderOne's own kernels; PyTorch uses its own 4.8.0 internally |
| cuDNN | 9.10.2.21 | CUDA 12 package |
| Triton | 3.2.0 with [one patch](framework-patches/triton-3.2.0/0001-python315-compatibility.patch) | still has the compiler path for Volta (MMAv1) |
| CPython | 3.15.2, build 20261110 | standalone build, unchanged, at `/opt/python3.15` ([why 3.15](python315-runtime.md)) |
| Nsight Systems | 2025.3.2.474 | package |

- CMake's CUDA architecture and Torch's architecture list both select SM70 only.
- CCCL 3.5 officially starts at SM75. Its use on SM70 is this project's own risk and is covered by
  [the probes](#required-primitive-and-library-gates), not by NVIDIA.
- The build does not install or change a host driver.
- There is no TorchVision here. The image needs none for text; [the media image](media-foundation.md) adds it.

## Build stages

You need Docker, network access for the first download, and a folder outside the project for the state: sources, object files, receipts
and the bundle (`release/`). The build itself runs offline. The scripts state no memory need; an early prototype ran with 36 GiB.

**1. Fetch the inputs** into `release/` ([below](#reacquire-the-frozen-build-inputs)).

**2. Build the builder image.** It installs 181 exact Debian packages ([list](source-apt-amd64.json)) and CPython from the bundle:

```bash
docker build --network=none \
  --build-context source_artifacts=/path/to/foundation-state/release \
  -f deploy/v100/Dockerfile.source-builder -t providerone-v100:source-builder-cu1292 .
```

**3. Run the stages** in one container of that image, with the state at `/work` and the project at `/src`. Keep the container until the
last stage: `/opt/providerone-native` and `/opt/python3.15` live in it.

```bash
docker run -d --name tf-foundation-build --entrypoint sleep -e "MAX_JOBS=${MAX_JOBS:-4}" \
  -v /path/to/foundation-state:/work -v "$PWD:/src:ro" providerone-v100:source-builder-cu1292 infinity
for stage in lint-prepare acquire-bootstrap prepare-bootstrap owned-wheels nccl-bootstrap \
    framework-bootstrap finalize framework probes export; do
  docker exec tf-foundation-build bash /src/deploy/v100/source_build.sh "$stage" || break
done
```

| Stage | What it does |
| --- | --- |
| `lint-prepare` | makes PyTorch's lint environment. It needs HTTPS once, for UV's own Python, or a UV cache that already has it |
| `acquire-bootstrap` | clones the pinned repositories with all submodules, stages the owned patch |
| `prepare-bootstrap` | checks CPython, makes the build environment, installs the CCCL and CUTLASS headers and the licenses |
| `owned-wheels` | builds PyYAML, xgrammar and Triton. The framework stages need this PyYAML, so it comes before them |
| `nccl-bootstrap` | builds NCCL for SM70 |
| `framework-bootstrap` | an editable PyTorch build, which gives the lint step its real compilation database |
| `finalize` | runs PyTorch's lint checks (Spin) and makes the owned commit with a fixed identity |
| `framework` | the final PyTorch wheel, with fresh Git and version metadata |
| `probes` | compiles the three [probes](#required-primitive-and-library-gates) |
| `export` | writes the receipt of the build and copies wheels, native libraries, probes and receipts into `release/` |

- **Jobs:** `MAX_JOBS` is 1 to 64; empty means 4. It also sets `CMAKE_BUILD_PARALLEL_LEVEL` and `OMP_NUM_THREADS`. Give the container
  CPUs and memory to match.
- **After a stop,** run the stage again. A half-applied patch is resumed; other changes in the sources are refused, never overwritten.
  `export` refuses while a bootstrap is unfinished.
- **Sources** must match their recorded inventory. Unexpected files, changed files and foreign symlinks stop the build.
- `acquire`, `prepare` and `nccl` without `-bootstrap` do the same for sources that already have the owned commit.

**4. Build the image** and check what is in it:

```bash
docker build --network=none \
  --build-context source_artifacts=/path/to/foundation-state/release \
  --target verification -f deploy/v100/Dockerfile -t providerone-v100:source-development .
docker run --rm --network none providerone-v100:source-development \
  /opt/providerone-pins/source_foundation.py audit
```

This image has PyTorch and NCCL from sources, but the official Triton 3.9 wheel, and ProviderOne from the current source. The
[image chain](#the-image-chain) makes a serving image from it.

Keep the bundle. It holds exact copies of packages that may disappear from the archives.

### Owned CPython 3.15 builds

Three packages have no wheel for CPython 3.15 in the version we use. `owned_python_builds` in [source-pins.json](source-pins.json) pins
their official sources, and `source_build.sh owned-wheels` builds them offline:

| Package | Source | Special |
| --- | --- | --- |
| PyYAML 6.0.3 | PyPI | also installed into the build environment |
| xgrammar 0.2.9 | PyPI | `CXXFLAGS=-Wno-error=odr`, because GCC 13 reports `-Wodr` between its C++17 core and C++20 bindings |
| Triton 3.2.0 | GitHub tag, the owned patch and the LLVM `86b69c31` prebuilt that Triton names | `TRITON_OFFLINE_BUILD=1`, no Proton. It carries the base image's `ptxas`, `cuobjdump`, `nvdisasm` and headers instead of downloaded ones |

At run time Triton uses the base image's tools, which `TRITON_PTXAS_PATH` and `TRITON_LIBDEVICE_PATH` name.

### Reacquire the frozen build inputs

`fetch_source_artifacts.py` downloads exactly the pinned files: Debian packages, Python wheels, CPython and the source archives. It
resolves and installs nothing. It needs Linux and Python 3 with the standard library only (Python 3.12 was used for the recorded run),
the project read-only at `/src`, and a private folder that nobody else writes to:

```bash
python3 -I -B /src/deploy/v100/fetch_source_artifacts.py \
  --source-directory /src/deploy/v100 \
  --destination /work/release \
  --max-total-bytes "${TF_SOURCE_INPUT_BYTE_CAP:?Set a positive logical input-byte cap}" \
  --timeout-seconds 60 --total-seconds 7200 > /work/artifact-staging.json
```

- Every file is checked against its SHA256 before it appears under its name. After a stop, run the command again; finished files are
  checked and reused.
- The byte limit counts files that are already there, and files that go to two places twice.
- The receipt on standard output is valid only after exit code 0.
- `--total-seconds` can be late while a system call runs. Put a container or process limit around it if the time matters.
- If Ubuntu no longer has a file, `--ubuntu-snapshot YYYYMMDDTHHMMSSZ` takes the Ubuntu packages from the
  [snapshot service](https://snapshot.ubuntu.com/) of that time. Names, sizes and hashes stay the same. There is no automatic change of
  source or version.

### Fixed Ninja producer boundary

All build environments use `ninja==1.13.2`. Ninja 1.13.0 could report success after it was interrupted
([fix](https://github.com/ninja-build/ninja/pull/2690)), so an unfinished build looked complete. `source_foundation.py verify-ninja`
checks the package, its wheel and the binary before each framework or media build, and the framework build names that binary
explicitly. There is no fallback to a system Ninja.

### Changing a pin

1. Change [source-pins.json](source-pins.json).
2. Make new pip reports on AMD64 with CPython 3.15, and render the locks from them: `source_foundation.py render-build-tools`,
   `render-runtime`, `render-lint-tools` and `render-lint-script-tools`, then `offline-lock`. `capture-apt` does the same for Debian
   packages. Never edit a lock by hand.
3. Render both Dockerfiles: `source_foundation.py render-dockerfiles`. `Dockerfile` and `Dockerfile.source-builder` are generated.
4. If the build tools or shared packages change, render the [media locks](media-foundation.md#changing-a-pin) too.
5. Run `tests/test_v100_source_*.py`.

`source_foundation.py COMMAND --help` lists the arguments.

## The image chain

| Step | Recipe | Adds |
| --- | --- | --- |
| 1 | `Dockerfile` | the foundation, with Triton 3.9 |
| 2 | generated `Dockerfile.runtime-profile` | Triton 3.2.0, the profile `sm70-triton32-v1` |
| 3 | [`Dockerfile.pillow`](Dockerfile.pillow) | Pillow, for images |
| 4 | [`Dockerfile.application-wheel`](Dockerfile.application-wheel) | ProviderOne; repeat only this for each code change |

The [media layer](media-foundation.md) reads images and video, holds Pillow too and replaces step 3. The recorded media builds put it
on the image of step 1.

**Step 2.** `source_foundation.py render-runtime-profile` writes the build folder and its Dockerfile:

```bash
python deploy/v100/source_foundation.py render-runtime-profile \
  --pins deploy/v100/source-pins.json \
  --base-runtime deploy/v100/source-runtime-amd64.json \
  --profile deploy/v100/source-runtime-triton32-input.json \
  --report /path/to/pip-report.json \
  --wheel /path/to/foundation-state/release/wheels/triton-3.2.0-cp315-cp315-linux_x86_64.whl \
  --directory /path/to/new/runtime-profile
docker build --network=none --build-arg RUNTIME_BASE_IMAGE=providerone-v100:source-development \
  --build-context runtime_profile=/path/to/new/runtime-profile \
  -f /path/to/new/runtime-profile/Dockerfile.runtime-profile -t providerone-v100:py315-triton32 .
```

The pip report must install exactly that local wheel and nothing else, on CPython 3.15.
[source-runtime-triton32-input.json](source-runtime-triton32-input.json) names the wheel's size and SHA256; a wheel that you built
again needs its own values there. The build ends with a full audit as user 1000, so every file must be readable for that user.

Triton 3.2 does not know CUDA 12.9 and would refuse it. ProviderOne selects PTX 8.3 for this profile, which it supports; the real CUDA
version stays visible in the audit.

**Step 3:**

```bash
docker build --network=none \
  --build-arg SOURCE_IMAGE=providerone-v100:py315-triton32 \
  --build-context pillow_wheels=/path/to/dir-with-pillow-13.0.0-cp315-wheel \
  -f deploy/v100/Dockerfile.pillow -t providerone-v100:py315-pillow .
```

It installs the `pillow==13.0.0` wheel that the [media lock](requirements-media-runtime-offline-amd64.lock) names, and checks JPEG,
zlib and WebP.

### Whole application wheel updates

`Dockerfile.application-wheel` replaces ProviderOne and nothing else. It needs one wheel with its `application-wheel.sha256`, and as
build context the source that the wheel was built from.

```bash
docker build --network=none \
  --build-arg "APPLICATION_IMAGE=${TF_APPLICATION_IMAGE:?Set the image to update}" \
  --build-context application_artifacts=/path/to/folder-with-the-wheel \
  -f deploy/v100/Dockerfile.application-wheel -t providerone-v100:app .
```

Always set `APPLICATION_IMAGE`; the default in the file is an old image. The recipe checks the checksum and that the wheel's files
equal the source, installs without dependencies or network, renews `/src` and `/verification`, and runs `pip check` and the audits.
`ds41/build.sh` builds the wheel and calls this recipe.

## Portable build and host audit policy

The image carries a manifest of its own software, `/opt/providerone-pins/v100-source-foundation.json`. Two commands compare the image
with it:

| Command | Use |
| --- | --- |
| `source_foundation.py audit` | in a fresh process, after an image build |
| `source_foundation.py audit-process` | also lists the libraries that a running process has loaded |

- **What it proves:** the files, the loaded libraries, PyTorch's build settings and the NCCL that ProviderOne really uses are the
  recorded ones. The result says `software_integrity=passed`.
- **What it does not prove:** `release_qualified` is always false. A correct image can still give wrong or slow answers; that needs a
  model run.
- **The host may differ.** The CPU, the visible GPUs and the driver's libraries are recorded for each run and not compared, so an image
  built on one machine passes on another.
- **Deleted files in memory** are refused, because a library that was replaced on disk looks like that. Two kinds of shared data are
  allowed: `/dev/zero`, and semaphores of the C library in `/dev/shm`.
- `revise-audit-policy` lets a later image carry a newer audit script. `Dockerfile.media` uses it; it keeps and checks the old script
  and manifest.

`TF_NCCL_LIB=/opt/providerone-native/nccl-2.32.6/lib/libnccl.so.2` makes ProviderOne use the NCCL built here. PyTorch's own library path
does not do that for it.

Tools can report another version than their package: Nsight Compute 2025.2.1.3 calls itself 2025.2.1.0 (build 35987062), and Compute
Sanitizer 12.9.79 calls itself 2025.2.1.0 (build 35969825).

## Required primitive and library gates

Three small programs in `/opt/providerone-probes` check the parts below PyTorch on a real V100:

```bash
docker run --rm --network none --gpus '"device=0"' --entrypoint /opt/providerone-probes/cccl-primitives \
  providerone-v100:source-development --run 1048576
docker run --rm --network none --gpus '"device=0"' --entrypoint /opt/providerone-probes/libraries-probe \
  providerone-v100:source-development --run
docker run --rm --network none --gpus '"device=0"' --entrypoint /opt/providerone-probes/reconvergence-6111901 \
  providerone-v100:source-development --run
```

| Probe | Checks, each against exact integers |
| --- | --- |
| `cccl-primitives` | scan, stable sort, compaction and reduction, at once and in a CUDA graph. The argument is the number of elements, up to 1,048,576 |
| `libraries-probe` | cuBLAS, cuBLASLt and CUTLASS: FP16 products with FP32 sums, at once and captured |
| `reconvergence-6111901` | nested branches that the compiler defect below could break |

`--metadata-only` runs without a GPU. Exit code 77 means that no V100 was there and nothing was tested. For a new foundation, also run
the probes under Compute Sanitizer (memcheck, racecheck, initcheck, synccheck), the SM70 tests in `tests/cuda` and the four- and
eight-GPU NCCL tests. Results for another stack do not count. They show correctness of the parts, not speed or model quality.

The [campaign of 2026-11-07](history/sc117-qualification-2026-10.md#physical-standalone-component-campaign) ran the probes on all eight
V100s, on the builder image of that time.

## Compiler issue 6111901 remains a release gate

NVIDIA describes a defect in its CUDA compiler since 12.8: with two or more nested levels of divergence, the instructions that bring
the threads together again can be missing
([release notes of 13.2.2](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-toolkit-release-notes/index.html)). CUDA 13 has the fix but
cannot compile for the V100. NVIDIA does not say whether the V100 is affected, and there is no fixed 12.x.

So nvcc 12.9.86 stays. The `reconvergence-6111901` probe tests our pattern of branches and has passed, but it is our own test, not
NVIDIA's. A compiler or driver change needs it again.
[What NVIDIA wrote, and where](history/sc117-qualification-2026-10.md#compiler-issue-6111901-vendor-statements).

## Installed contract driver

[`v100_native_contract_driver.py`](../../tools/v100_native_contract_driver.py) runs chosen test modules inside an unchanged application
image and records which native libraries each process really used. Its partner on the host,
[`v100_native_contract_host.py`](../../tools/v100_native_contract_host.py), starts and stops the container. Normal test runs do not
need them; they were made to qualify SC117.

This section has the commands and the main rules. The
[full contract](history/sc117-qualification-2026-10.md#contract-driver-host-controller-and-cap40-verification-the-full-contract) has
the rest, and `validate_spec` in each tool defines its JSON file.

- The JSON file names the source, the image, the SDK and the tests, and is itself given with size and SHA256.
- Each named module runs completely. Skipped tests count as failures, and the first failure is kept.
- The CPU route never touches CUDA and proves nothing about a GPU.
- Each worker process must write its own record of loaded libraries (`record_native_elfs`). A record of the parent does not stand for
  its children.

```bash
python tools/v100_native_contract_driver.py \
  --spec "$TF_CONTRACT_SPEC" --spec-sha256 "$TF_CONTRACT_SPEC_SHA256" \
  --spec-bytes "$TF_CONTRACT_SPEC_BYTES" --source "$TF_CONTRACT_SOURCE" \
  --evidence "$TF_CONTRACT_EVIDENCE"
```

### Host controller and cancellation

Check first, then run, with a new evidence folder for each attempt:

```bash
set -e
python -B -m tools.v100_native_contract_host \
  --spec "$TF_HOST_SPEC" --spec-sha256 "$TF_HOST_SPEC_SHA256" \
  --spec-bytes "$TF_HOST_SPEC_BYTES" --out "$TF_HOST_EVIDENCE" --validate-only
python -B -m tools.v100_native_contract_host \
  --spec "$TF_HOST_SPEC" --spec-sha256 "$TF_HOST_SPEC_SHA256" \
  --spec-bytes "$TF_HOST_SPEC_BYTES" --out "$TF_HOST_EVIDENCE"
```

To cancel, use the `run_token` from `controller-identity.json` of that run, never a process number:

```bash
python -B -m tools.v100_native_contract_host \
  --out "$TF_HOST_EVIDENCE" --cancel-token "$TF_RETAINED_RUN_TOKEN"
```

The request alone does not mean that the run has ended. `host-result.json` says how it ended and lists every error.

### Isolated VMA-FD verification mode

To prove which file a library came from, the driver opens `/proc/self/map_files`. That needs the capability `CAP_CHECKPOINT_RESTORE`
(40). The mode `map-files-cap40-v1` gives it to an isolated test container and to nothing else; servers and ordinary runs have no
capabilities.

```bash
docker build --pull=false --network=none \
  --build-arg "QUALIFICATION_BASE_IMAGE=${TF_QUALIFICATION_BASE_IMAGE:?Supply the verified immutable base reference}" \
  -f deploy/v100/Dockerfile.mapfile-capability \
  --iidfile "${TF_QUALIFICATION_IIDFILE:?Supply a fresh owned output path}" \
  -t "${TF_QUALIFICATION_TAG:?Supply a fresh verification-only tag}" .
```

This adds a small launcher ([source](../../tools/native_mapfile_cap_launcher.c)) to an exact application image. The container drops all
capabilities and adds only this one, runs as user 1000 with a read-only root, and is started by the host controller, never by hand.
Both JSON files carry the same `verification_launcher` object. Do not give capabilities to Python and do not change installed packages.

### Fixed CAP40 NUMA capture

Such a container needs its own seccomp profile. Start a container of the derived image as the
[full contract](history/sc117-qualification-2026-10.md#fixed-cap40-numa-capture) describes, and make the profile on the host:

```bash
sudo python3 tools/generate_numa_seccomp.py --container CID --capture-role verification-cap40-v1 \
  --verification-contract AUTHORITY.json --purpose worker --output-directory NEWDIR
```

`AUTHORITY.json` holds exactly `image_id` and the `verification_launcher` object. The profile of a server
([NUMA plan](README.md#gpu-local-cpu-and-host-memory-placement)) is made without `--capture-role` and cannot be used here, nor this one
there. Make it again for every new image.

### Closed owned-teacher model operation

The mode `owned-teacher-model-v1` uses the same two tools for one real model run: eight ranks at TP8/ETP4, Q8 KV, 24 streams with
262,144 tokens each, reference operators, no drafter and one greedy request of at most 64 tokens. It records every rank's state so that
a later run can be compared with it. [`v100_owned_model_contract.py`](../../tools/v100_owned_model_contract.py) defines it. A replay
names an earlier capture as `reference` and must keep its profile, its 52 input tokens and its output.

A sibling mode does the same for a benchmark with trace data
([contract](../../docs/records/trials/sc117-benchmark-trials.md#closed-benchmark-diagnostic-operation)). Results:
[capture](../../docs/records/trials/sc117-benchmark-trials.md#first-actual-reference-teacher-capture),
[replay](../../docs/records/trials/sc117-benchmark-trials.md#actual-matched-reference-replay).

<a id="executed-fresh-bootstrap"></a>

## Earlier builds

The first complete build, the stack before the 2026-11-11 refresh and their receipts are in the
[record](history/sc117-qualification-2026-10.md#executed-fresh-bootstrap). The refresh itself, for all platforms, is in
[another](../gb10/history/foundation-refresh-20261111.md).
