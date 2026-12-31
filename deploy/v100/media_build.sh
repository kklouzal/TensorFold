#!/usr/bin/env bash
# CPU processor/decoder source builds in the selected Torch image, sources at /media.
set -euo pipefail

p1_media=${P1_MEDIA_STATE:-/media}
p1_project=${P1_PROJECT_ROOT:-/src}
p1_media_prefix=${P1_MEDIA_PREFIX:-/opt/providerone-media}
p1_jobs=${MAX_JOBS:-4}
if ! [[ "$p1_jobs" =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]]; then
    echo "media source MAX_JOBS must be 1..64" >&2
    exit 2
fi
export MAX_JOBS="$p1_jobs" CMAKE_BUILD_PARALLEL_LEVEL="$p1_jobs" OMP_NUM_THREADS="$p1_jobs"
mkdir -p "$p1_media/build" "$p1_media/logs" "$p1_media/receipts" "$p1_media/wheels"

p1_stage=${1:-}
if [[ "$p1_stage" == pyav ]]; then
    # setuptools consumes this supported final config path in Make and wheel builds.
    export DIST_EXTRA_CONFIG="$(cd "$p1_media/build" && pwd -P)/pyav-build-ext-$p1_jobs.cfg"
fi
if [[ "$p1_stage" =~ ^(torchvision|ffmpeg|pyav|dav1d)$ ]]; then
    python "$p1_project/deploy/v100/source_foundation.py" verify-ninja \
        --tools "$p1_project/deploy/v100/media-build-amd64.json" \
        --wheels "$p1_media/support-wheels" --output "$p1_media/receipts/ninja-toolchain.json"
    python "$p1_project/deploy/v100/media_foundation.py" verify-source \
        --pins "$p1_project/deploy/v100/media-pins.json" --downloads "$p1_media/downloads" \
        --sources "$p1_media/sources" --source-name "$p1_stage" \
        --receipt "$p1_media/receipts/source-$p1_stage.json"
    # A failed attempt leaves its marker and cannot reuse an older completed
    # environment receipt. Publication follows the successful source receipt.
    python "$p1_project/deploy/v100/media_foundation.py" begin-build-environment \
        --pins "$p1_project/deploy/v100/media-pins.json" --state "$p1_media" --source-name "$p1_stage" \
        --producer-script "${BASH_SOURCE[0]}"
fi

case "$p1_stage" in
acquire)
    python "$p1_project/deploy/v100/media_foundation.py" fetch \
        --pins "$p1_project/deploy/v100/media-pins.json" --downloads "$p1_media/downloads"
    python "$p1_project/deploy/v100/media_foundation.py" extract \
        --pins "$p1_project/deploy/v100/media-pins.json" --downloads "$p1_media/downloads" --sources "$p1_media/sources"
    ;;
prepare)
    python "$p1_project/deploy/v100/media_foundation.py" snapshot-inherited-provider \
        --pins "$p1_project/deploy/v100/media-pins.json" \
        --base-runtime /opt/providerone-pins/source-runtime-amd64.json \
        --receipt "$p1_media/receipts/base-transformers-before.json"
    python "$p1_project/deploy/v100/media_foundation.py" verify-native-requirements \
        --pins "$p1_project/deploy/v100/media-native-apt.json" \
        --foundation-pins /opt/providerone-pins/source-pins.json
    python -m pip download --no-deps --require-hashes \
        -r "$p1_project/deploy/v100/requirements-media-build-amd64.lock" --dest "$p1_media/support-wheels"
    python -m pip download --no-deps --require-hashes \
        -r "$p1_project/deploy/v100/requirements-media-runtime-amd64.lock" --dest "$p1_media/support-wheels"
    python -m pip install --no-index --find-links "$p1_media/support-wheels" --require-hashes \
        -r "$p1_project/deploy/v100/requirements-media-build-offline-amd64.lock" \
        -r "$p1_project/deploy/v100/requirements-media-runtime-offline-amd64.lock"
    python -m pip check
    python "$p1_project/deploy/v100/media_foundation.py" verify-inherited-provider \
        --pins "$p1_project/deploy/v100/media-pins.json" \
        --base-runtime /opt/providerone-pins/source-runtime-amd64.json \
        --receipt "$p1_media/receipts/base-transformers-before.json"
    ;;
torchvision)
    # The pinned official processor consumes CPU FP32 torchvision transforms.
    # No CUDA op, NVJPEG or alternate backend is selected by this profile.
    export CUDA_VISIBLE_DEVICES=-1 FORCE_CUDA=0 TORCHVISION_USE_NVJPEG=0
    export TORCHVISION_USE_PNG=1 TORCHVISION_USE_JPEG=1 TORCHVISION_USE_WEBP=1
    export BUILD_VERSION
    BUILD_VERSION=$(python - "$p1_project/deploy/v100/media-pins.json" <<'PY_VERSION'
import json
from pathlib import Path
import sys
pins = json.loads(Path(sys.argv[1]).read_text())
print(next(row["version"] for row in pins["artifacts"] if row["name"] == "torchvision") + "+tfcpu")
PY_VERSION
    )
    python -m pip wheel --no-build-isolation --no-deps "$p1_media/sources/torchvision" \
        --wheel-dir "$p1_media/wheels"
    ;;
ffmpeg)
    mkdir -p "$p1_media/build/ffmpeg"
    cd "$p1_media/build/ffmpeg"
    export PKG_CONFIG_PATH="$p1_media_prefix/dav1d-1.5.4/lib/pkgconfig"
    "$p1_media/sources/ffmpeg/configure" --prefix="$p1_media_prefix/ffmpeg-9.0.2" \
        --disable-doc --disable-programs --disable-static --enable-shared --enable-pic \
        --disable-autodetect --disable-hwaccels --disable-encoders --disable-muxers --disable-devices \
        --disable-cuda --disable-cuvid --disable-nvenc --disable-libnpp --disable-vulkan \
        --disable-gpl --disable-nonfree --enable-zlib --enable-runtime-cpudetect --enable-libdav1d \
        --extra-ldflags="-Wl,-rpath,$p1_media_prefix/dav1d-1.5.4/lib"
    make -j"$p1_jobs"
    make -j"$p1_jobs" install
    mkdir -p "$p1_media_prefix/licenses/ffmpeg"
    cp "$p1_media/sources/ffmpeg/"COPYING* "$p1_media/sources/ffmpeg/LICENSE.md" \
        "$p1_media_prefix/licenses/ffmpeg/"
    ;;
dav1d)
    meson setup "$p1_media/build/dav1d" "$p1_media/sources/dav1d" \
        --prefix="$p1_media_prefix/dav1d-1.5.4" --libdir=lib --buildtype=release \
        --default-library=shared --wrap-mode=nodownload \
        -Denable_tools=false -Denable_examples=false -Denable_tests=false -Denable_docs=false \
        '-Dc_args=-march=x86-64 -mtune=generic'
    ninja -C "$p1_media/build/dav1d" -j"$p1_jobs"
    meson install --no-rebuild -C "$p1_media/build/dav1d"
    mkdir -p "$p1_media_prefix/licenses/dav1d"
    cp "$p1_media/sources/dav1d/COPYING" "$p1_media/sources/dav1d/doc/PATENTS" \
        "$p1_media_prefix/licenses/dav1d/"
    ;;
pyav)
    export PKG_CONFIG_PATH="$p1_media_prefix/ffmpeg-9.0.2/lib/pkgconfig"
    export LD_LIBRARY_PATH="$p1_media_prefix/ffmpeg-9.0.2/lib:${LD_LIBRARY_PATH:-}"
    export CFLAGS='-O3 -DNDEBUG'
    export LDFLAGS="-Wl,-rpath,$p1_media_prefix/ffmpeg-9.0.2/lib"
    export PIP_NO_INDEX=1 PIP_FIND_LINKS="$p1_media/support-wheels"
    export PIP_CONSTRAINT="$p1_project/deploy/v100/media-build-constraints.txt"
    cd "$p1_media/sources/pyav"
    # Follow its source AGENTS build command; the supported PYAV_PIP override
    # keeps Make's dependency preparation inside the exact offline lock.
    make -j"$p1_jobs" PYAV_PYTHON=python PYAV_PIP='python -m pip' \
        CFLAGS="\"$CFLAGS\"" LDFLAGS="\"$LDFLAGS\""
    python -m pip wheel --no-build-isolation --no-deps . --wheel-dir "$p1_media/wheels"
    ;;
export)
    python "$p1_project/deploy/v100/media_foundation.py" capture-build \
        --pins "$p1_project/deploy/v100/media-pins.json" --state "$p1_media" --project "$p1_project" \
        --base-runtime /opt/providerone-pins/source-runtime-amd64.json
    ;;
*)
    echo "media_build.sh requires acquire, prepare, torchvision, dav1d, ffmpeg, pyav or export" >&2
    exit 2
    ;;
esac

if [[ "$p1_stage" =~ ^(torchvision|ffmpeg|pyav|dav1d)$ ]]; then
    python "$p1_project/deploy/v100/media_foundation.py" record-source \
        --pins "$p1_project/deploy/v100/media-pins.json" --downloads "$p1_media/downloads" \
        --sources "$p1_media/sources" --source-name "$p1_stage" \
        --receipt "$p1_media/receipts/source-$p1_stage.json"
    python "$p1_project/deploy/v100/media_foundation.py" complete-build-environment \
        --pins "$p1_project/deploy/v100/media-pins.json" --state "$p1_media" --source-name "$p1_stage"
fi
