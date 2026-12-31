# Media layer of the V100 image

How to build the image layer that lets a V100 server read images and video on the CPU: TorchVision, PyAV, FFmpeg and dav1d, compiled
from sources. It goes on the [source foundation](source-foundation.md) and changes none of its CUDA, PyTorch or NCCL files.

DeepSeek-V4.1 reads images with Pillow alone, for which [`Dockerfile.pillow`](source-foundation.md#the-image-chain) is enough. Gemma 4
with `--vision` needs TorchVision, and PyAV for video, so it needs this layer.

**On this page:** [what is in it](#what-is-in-it), [build](#reproduce-the-source-build), [jobs and receipts](#build-resource-contract),
[check](#installed-identity-and-controls), [changing a pin](#changing-a-pin), [limits](#limits)

## What is in it

[media-pins.json](media-pins.json) holds the exact versions, commits and hashes.

| Component | Version | Notes |
| --- | --- | --- |
| TorchVision | 0.30.0.dev20261111, commit `8d995a16` | CPU only: no CUDA operators, no NVJPEG. The processors use its FP32 transforms |
| PyAV | 19.0.2 | on the FFmpeg below |
| FFmpeg | 9.0.2 | decoders and demuxers only: no hardware decoding, encoders, muxers or devices; nothing under the GPL or non-free |
| dav1d | 1.5.4 | AV1 on the CPU. FFmpeg's own `av1` decoder needs hardware |
| Pillow | 13.0.0 | official wheel |
| Transformers | 5.22.2 | already in the foundation; checked, not replaced |

The vision model itself runs on the GPU and belongs to the model's code, not to this layer.

<a id="cpython-3152-build"></a>

It uses the foundation's CPython 3.15.2 (`/opt/venv`). TorchVision builds a `py3-none` wheel, PyAV a `cp315` wheel; the other packages
have official wheels for 3.15.

## Reproduce the source build

You need the foundation image, a copy of the project that nobody edits while it builds (a read-only mount does not stop edits on the
host), and an empty state folder outside the project.

```bash
set -euo pipefail
: "${P1_MEDIA_SDK_IMAGE:?Set the explicit immutable source SDK image}"
: "${P1_MEDIA_PROJECT:?Set the immutable current producer snapshot path}"
: "${P1_MEDIA_STATE:?Set a new owned external media state directory}"
: "${P1_MEDIA_CPUS:?Set the actual CPU quota}"
: "${P1_MEDIA_MEMORY:?Set the actual container memory limit}"
mkdir -p "$P1_MEDIA_STATE/native"

docker run -d --name providerone-v100-media-build --runtime runc \
  --cpus "$P1_MEDIA_CPUS" --memory "$P1_MEDIA_MEMORY" --network bridge \
  -e "MAX_JOBS=${MAX_JOBS:-4}" -e NVIDIA_VISIBLE_DEVICES=void \
  -e CUDA_VISIBLE_DEVICES=-1 --entrypoint sleep \
  --mount type=bind,src="$P1_MEDIA_STATE",dst=/media \
  --mount type=bind,src="$P1_MEDIA_PROJECT",dst=/src,readonly \
  "$P1_MEDIA_SDK_IMAGE" infinity
docker exec providerone-v100-media-build ln -s /media/native /opt/providerone-media
docker exec providerone-v100-media-build bash /src/deploy/v100/media_build.sh acquire
docker exec providerone-v100-media-build bash /src/deploy/v100/media_build.sh prepare
docker network disconnect bridge providerone-v100-media-build
docker exec providerone-v100-media-build bash /src/deploy/v100/media_build.sh torchvision
docker exec providerone-v100-media-build bash /src/deploy/v100/media_build.sh dav1d
docker exec providerone-v100-media-build bash /src/deploy/v100/media_build.sh ffmpeg
docker exec providerone-v100-media-build bash /src/deploy/v100/media_build.sh pyav
docker exec providerone-v100-media-build bash /src/deploy/v100/media_build.sh export
docker build --network=none --build-arg "SOURCE_IMAGE=$P1_MEDIA_SDK_IMAGE" \
  --build-context "media_artifacts=$P1_MEDIA_STATE" \
  -f "$P1_MEDIA_PROJECT/deploy/v100/Dockerfile.media" \
  -t providerone-v100:media "$P1_MEDIA_PROJECT"
docker image inspect providerone-v100:media --format '{{.Id}}'
```

| Stage | What it does |
| --- | --- |
| `acquire` | downloads the pinned files and unpacks one folder for each source. Needs curl 8.4 or newer. Only complete, checked files are kept |
| `prepare` | checks the Debian packages (the foundation has all eleven), installs the locked build tools, and checks that Transformers did not change |
| `torchvision`, `dav1d`, `ffmpeg`, `pyav` | offline builds. FFmpeg needs dav1d, and PyAV needs FFmpeg |
| `export` | records sources, wheels, native files and settings in `media-build.json` |

- An unpacked source must match its archive. Files that a build made are recorded; anything else stops the next build, and you need a
  fresh folder.
- After a change of any input, run `export` again. `Dockerfile.media` refuses a build record from other versions of the project's build
  files.
- The stages took under two minutes in all with 56 jobs on 56 CPUs
  ([record](history/sc117-qualification-2026-10.md#media-image-builds-and-checks-from-the-media-foundation-page)).

## Build resource contract

- **Jobs:** `MAX_JOBS` is 1 to 64; empty means 4. It also sets `CMAKE_BUILD_PARALLEL_LEVEL` and `OMP_NUM_THREADS`, and the `-j` of Make
  and Ninja. PyAV's extension compiler ignores these, so its stage writes a setuptools file (`build/pyav-build-ext-N.cfg`, through
  `DIST_EXTRA_CONFIG`) with the same number.
- **Receipts:** each stage first writes a pending marker, and on success `receipts/build-environment-STAGE.json` with its settings and
  hashes.
- **After a failure** the marker stays and blocks new builds and `export`. Look at the log, then start with a fresh state folder. An
  older receipt is never used for a new build.

## Installed identity and controls

```bash
docker run --rm --network none providerone-v100:media \
  /opt/providerone-pins/media_foundation.py audit \
  --pins /opt/providerone-media-pins/media-pins.json
docker run --rm --network none providerone-v100:media \
  /opt/providerone-media-pins/media_probe.py --configs /opt/providerone-media-pins
docker run --rm --network none --cpus 4 --memory 24g --entrypoint python \
  --mount type=bind,src="$PWD",dst=/source,readonly providerone-v100:media \
  -m pytest -c /verification/pytest.ini -o 'pythonpath=/source/tests /source' \
  -p no:cacheprovider -q /source/tests/test_v100_media_foundation.py \
  /source/tests/test_v100_media_runtime.py
```

1. **The audit** compares every added file with the record in `/opt/providerone-media-pins`. Like the
   [foundation's audit](source-foundation.md#portable-build-and-host-audit-policy) it says which software is there, not that a model
   works: `release_qualified` is false.
2. **The probe** runs the processors with their real configurations, decodes a small video and a small AV1 file whose pixels are known,
   and runs a tiny random vision model.
3. **The tests** cover the build tools and the installed layer.

`media-install.json` in that folder lists every decoder and container that FFmpeg has. A name in the list is not proof that every file
of that kind works, nor is it what the server accepts: the server decides that and refuses the rest.

## Changing a pin

1. Change [media-pins.json](media-pins.json).
2. Limit pip to the versions of the foundation with `source_foundation.py runtime-constraints`, and make new pip reports on AMD64 with
   CPython 3.15.
3. Render the locks with `source_foundation.py render-media-build-tools` (its `--constraints` writes `media-build-constraints.txt`),
   `render-media-runtime-support` and `offline-lock`. Do not edit the generated files.
4. Build with a new state folder.

A new foundation needs this too, because the media locks name its packages.

## Limits

- Not checked: that transparent, grey and rotated images give the same result as the reference, files of every format, and memory
  limits for decoding.
- `test_sm70_media_software_binding_runtime.py` failed its four cases on the recorded images, because three files in
  `/opt/providerone-pins` were writable for the group. The Dockerfile now sets them to 0444; no repeat of the test is recorded.
- What a model accepts and how well it sees: [Gemma 4 recipe](../../docs/recipes/gemma-4.md),
  [Flash Next recipe](../../docs/recipes/qwen3.8-flash-next.md).
