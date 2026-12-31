#!/usr/bin/env bash
# Run only inside Dockerfile.source-builder with the state mounted at /work.
set -euo pipefail

p1_state=${P1_SOURCE_STATE:-/work}
p1_project=${P1_PROJECT_ROOT:-/src}
p1_prefix=${P1_SOURCE_PREFIX:-/opt/providerone-native}
p1_jobs=${MAX_JOBS:-4}
if ! [[ "$p1_jobs" =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]]; then
    echo "source foundation MAX_JOBS must be 1..64" >&2
    exit 2
fi
export MAX_JOBS="$p1_jobs" CMAKE_BUILD_PARALLEL_LEVEL="$p1_jobs" OMP_NUM_THREADS="$p1_jobs"
export PATH="$p1_state/venv/bin:$PATH"
p1_configuration=$(python "$p1_project/deploy/v100/source_foundation.py" source-configuration \
    --pins "$p1_project/deploy/v100/source-pins.json")
eval "$p1_configuration"
p1_lint_prefix="$p1_state/lint-venv/$p1_lint_tools_sha256"
python "$p1_project/deploy/v100/source_foundation.py" verify-pristine-base
export UV_CACHE_DIR="$p1_state/lint-cache/uv/$p1_lint_python_sha256" \
    UV_PYTHON_INSTALL_DIR="$p1_state/lint-python/$p1_lint_python_sha256" \
    UV_PYTHON_CPYTHON_BUILD="$p1_lint_python_build" \
    UV_PYTHON_DOWNLOADS_JSON_URL="$p1_state/receipts/lint-python-downloads-$p1_lint_python_sha256.json" \
    UV_FIND_LINKS="$p1_state/release/lint-wheels" UV_NO_INDEX=1
mkdir -p "$p1_state/build" "$p1_state/logs" "$p1_state/receipts" "$p1_state/wheels"

p1_capture_sources() {
    local p1_capture=capture-sources
    if [[ ${1:-} == *-bootstrap ]]; then
        p1_capture=verify-bootstrap-sources
    fi
    python "$p1_project/deploy/v100/source_foundation.py" "$p1_capture" \
        --pins "$p1_project/deploy/v100/source-pins.json" --directory "$p1_state/sources" --receipts "$p1_state/receipts"
}

case ${1:-} in
lint-prepare)
    if [[ ! -x "$p1_lint_prefix/bin/python" ]]; then
        "$p1_runtime_python_prefix/bin/python$p1_runtime_python_minor" -m venv --without-pip "$p1_lint_prefix"
    fi
    /opt/source-venv/bin/python -m pip --python "$p1_lint_prefix" install --no-index \
        --find-links "$p1_state/release/lint-wheels" --require-hashes \
        -r "$p1_project/deploy/v100/requirements-source-lint-offline-amd64.lock"
    # PyYAML 6.0.3 has no cp315 wheel: build its verified sdist offline with the locked
    # build tools in a disposable environment, then install that wheel into the lint venv.
    python "$p1_project/deploy/v100/source_foundation.py" verify-owned-sources \
        --pins "$p1_project/deploy/v100/source-pins.json" --release "$p1_state/release" \
        --patches "$p1_project/deploy/v100/framework-patches"
    eval "$(python "$p1_project/deploy/v100/source_foundation.py" owned-build-configuration \
        --pins "$p1_project/deploy/v100/source-pins.json")"
    p1_lint_yaml="$p1_state/build/lint-pyyaml"
    rm -rf "$p1_lint_yaml" && "$p1_runtime_python_prefix/bin/python$p1_runtime_python_minor" -m venv "$p1_lint_yaml/venv"
    grep -E '^(setuptools|cython)==' "$p1_project/deploy/v100/requirements-source-build-offline-amd64.lock" \
        > "$p1_lint_yaml/build-tools.lock"
    "$p1_lint_yaml/venv/bin/python" -m pip install --no-index --find-links "$p1_state/release/python-wheels" \
        --require-hashes -r "$p1_lint_yaml/build-tools.lock"
    SOURCE_DATE_EPOCH=$p1_owned_source_date_epoch "$p1_lint_yaml/venv/bin/python" -m pip wheel --no-deps \
        --no-build-isolation --no-index --no-cache-dir --wheel-dir "$p1_lint_yaml/wheel" \
        "$p1_state/release/source-archives/$p1_pyyaml_artifact"
    /opt/source-venv/bin/python -m pip --python "$p1_lint_prefix" install --no-index --no-deps "$p1_lint_yaml/wheel/"pyyaml-*.whl
    python "$p1_project/deploy/v100/source_foundation.py" render-lint-python-registry \
        --pins "$p1_project/deploy/v100/source-pins.json" --output "$UV_PYTHON_DOWNLOADS_JSON_URL"
    "$p1_lint_prefix/bin/uv" python install "$p1_lint_python_version"
    p1_lint_interpreter=$("$p1_lint_prefix/bin/uv" python find "$p1_lint_python_version")
    python "$p1_project/deploy/v100/source_foundation.py" capture-lint-python \
        --pins "$p1_project/deploy/v100/source-pins.json" --executable "$p1_lint_interpreter" \
        --install-directory "$UV_PYTHON_INSTALL_DIR" --registry "$UV_PYTHON_DOWNLOADS_JSON_URL" \
        --output "$p1_state/receipts/lint-python-runtime.json"
    ;;
acquire|acquire-bootstrap)
    p1_acquire_args=()
    if [[ $1 == acquire-bootstrap ]]; then
        p1_acquire_args+=(--stage-only)
    fi
    python "$p1_project/deploy/v100/source_foundation.py" acquire-sources \
        --pins "$p1_project/deploy/v100/source-pins.json" --directory "$p1_state/sources" \
        --lint-tool "$p1_lint_prefix/bin/spin" "${p1_acquire_args[@]}"
    p1_capture_sources "$1"
    ;;
finalize)
    python "$p1_project/deploy/v100/source_foundation.py" finalize-sources \
        --pins "$p1_project/deploy/v100/source-pins.json" --directory "$p1_state/sources" \
        --receipts "$p1_state/receipts" --lint-tool "$p1_lint_prefix/bin/spin"
    ;;
prepare|prepare-bootstrap)
    # The builder image installs the selected runtime interpreter; prove it is unchanged.
    python "$p1_project/deploy/v100/source_foundation.py" install-runtime-python \
        --pins "$p1_project/deploy/v100/source-pins.json" \
        --archive "$p1_state/release/runtime-python/$p1_runtime_python_artifact" --target "$p1_runtime_python_prefix"
    if [[ ! -x "$p1_state/venv/bin/python" ]]; then
        "$p1_runtime_python_prefix/bin/python$p1_runtime_python_minor" -m venv "$p1_state/venv"
    fi
    /opt/source-venv/bin/python -m pip --python "$p1_state/venv" install --no-index \
        --find-links "$p1_state/release/python-wheels" --require-hashes \
        -r "$p1_project/deploy/v100/requirements-source-build-offline-amd64.lock"
    python "$p1_project/deploy/v100/source_foundation.py" verify-native \
        --pins "$p1_project/deploy/v100/source-pins.json" --directory "$p1_state/release/build-debs"
    p1_capture_sources "$1"
    cmake -S "$p1_state/sources/cccl" -B "$p1_state/build/cccl" -DCCCL_SKIP_BUILD_CHECKS=ON \
        -DCMAKE_INSTALL_PREFIX="$p1_prefix/cccl-3.5.0"
    cmake --install "$p1_state/build/cccl"
    mkdir -p "$p1_prefix/cutlass-4.8.1/include"
    cp -a "$p1_state/sources/cutlass/include/." "$p1_prefix/cutlass-4.8.1/include/"
    mkdir -p "$p1_prefix/licenses/cccl/cub" "$p1_prefix/licenses/cccl/thrust" \
        "$p1_prefix/licenses/cccl/libcudacxx" "$p1_prefix/licenses/nccl" "$p1_prefix/licenses/cutlass"
    cp "$p1_state/sources/cccl/LICENSE" "$p1_prefix/licenses/cccl/"
    cp "$p1_state/sources/cccl/cub/LICENSE.TXT" "$p1_prefix/licenses/cccl/cub/"
    cp "$p1_state/sources/cccl/thrust/LICENSE" "$p1_prefix/licenses/cccl/thrust/"
    cp "$p1_state/sources/cccl/libcudacxx/LICENSE.TXT" "$p1_prefix/licenses/cccl/libcudacxx/"
    cp "$p1_state/sources/nccl/LICENSE.txt" "$p1_prefix/licenses/nccl/"
    cp "$p1_state/sources/cutlass/LICENSE.txt" "$p1_prefix/licenses/cutlass/"
    ;;
nccl|nccl-bootstrap)
    p1_capture_sources "$1"
    make -C "$p1_state/sources/nccl" -j"$p1_jobs" src.build \
        BUILDDIR="$p1_state/build/nccl" CUDA_HOME=/usr/local/cuda \
        NVCC_GENCODE='-gencode=arch=compute_70,code=sm_70'
    /usr/local/cuda/bin/cuobjdump --list-elf "$p1_state/build/nccl/lib/libnccl.so.$p1_nccl_version" \
        > "$p1_state/receipts/nccl-cubins.txt"
    ;;
probes)
    p1_nvcc=/usr/local/cuda/bin/nvcc
    p1_probe_source="$p1_project/deploy/v100/probes"
    "$p1_nvcc" -std=c++17 -O3 --fmad=false -arch=sm_70 \
        -I"$p1_prefix/cccl-3.5.0/include" "$p1_probe_source/cccl_primitives.cu" \
        -o "$p1_state/build/cccl-primitives" > "$p1_state/logs/cccl-primitives-build.log" 2>&1
    "$p1_nvcc" -std=c++17 -O3 --fmad=false --expt-relaxed-constexpr -arch=sm_70 \
        -I"$p1_prefix/cccl-3.5.0/include" -I"$p1_prefix/cutlass-4.8.1/include" \
        -I"$p1_prefix/nccl-$p1_nccl_version/include" "$p1_probe_source/libraries.cu" \
        -L"$p1_prefix/nccl-$p1_nccl_version/lib" -Xlinker -rpath -Xlinker "$p1_prefix/nccl-$p1_nccl_version/lib" \
        -lcublas -lcublasLt -lcudnn -lnccl -o "$p1_state/build/libraries-probe" \
        > "$p1_state/logs/libraries-probe-build.log" 2>&1
    "$p1_nvcc" -std=c++17 -O3 --fmad=false -arch=sm_70 "$p1_probe_source/reconvergence_6111901.cu" \
        -o "$p1_state/build/reconvergence-6111901" > "$p1_state/logs/reconvergence-build.log" 2>&1
    for p1_probe in cccl-primitives libraries-probe reconvergence-6111901; do
        "$p1_state/build/$p1_probe" --metadata-only > "$p1_state/receipts/$p1_probe-metadata.json"
        /usr/local/cuda/bin/cuobjdump --list-elf "$p1_state/build/$p1_probe" \
            > "$p1_state/receipts/$p1_probe-cubins.txt"
        /usr/local/cuda/bin/cuobjdump --dump-sass "$p1_state/build/$p1_probe" \
            > "$p1_state/receipts/$p1_probe-sass.txt"
        sha256sum "$p1_state/build/$p1_probe" > "$p1_state/receipts/$p1_probe-binary.sha256"
    done
    ;;
export)
    # This is an export-time observation, not a reconstructed pre-build baseline.
    # Publish only a complete successful dpkg-query result before receipt capture.
    dpkg-query -W -f='${binary:Package}\t${Version}\t${Architecture}\n' \
        > "$p1_state/receipts/builder-dpkg.txt.pending"
    mv -- "$p1_state/receipts/builder-dpkg.txt.pending" "$p1_state/receipts/builder-dpkg.txt"
    python - "$p1_state/receipts/builder-dpkg.txt" "$p1_state/receipts/builder-dpkg-observation.json" <<'PY_PACKAGES'
import hashlib
import json
from pathlib import Path
import sys

source, output = map(Path, sys.argv[1:])
with source.open("rb") as stream:
    raw = stream.read(16 * 2**20 + 1)
if not raw or len(raw) > 16 * 2**20:
    raise ValueError("builder package observation exceeds its document bound")
rows = raw.decode("utf-8").splitlines()
if any(len(row.split("\t")) != 3 or any(not value for value in row.split("\t")) for row in rows):
    raise ValueError("builder package observation requires package/version/architecture columns")
receipt = {"schema": "providerone.v100-builder-package-observation", "version": 1,
    "stage": "export-time package database observation; no pre-build claim",
    "rows": len(rows), "inventory": {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}}
temporary = output.with_name(output.name + ".pending")
temporary.write_text(json.dumps(receipt, sort_keys=True) + "\n")
temporary.replace(output)
PY_PACKAGES
    python "$p1_project/deploy/v100/source_foundation.py" capture-build \
        --pins "$p1_project/deploy/v100/source-pins.json" --state "$p1_state" --project "$p1_project" \
        --output "$p1_state/receipts/source-build.json"
    mkdir -p "$p1_state/release/build-inputs" "$p1_state/release/wheels" \
        "$p1_state/release/native" "$p1_state/release/probes" "$p1_state/release/python-wheels" "$p1_state/release/build-debs"
    cp -a "$p1_prefix/." "$p1_state/release/native/"
    cp "$p1_state/wheels/"torch-*.whl "$p1_state/wheels/"{pyyaml,xgrammar,triton}-*.whl "$p1_state/release/wheels/"
    cp "$p1_state/receipts/source-build.json" "$p1_state/receipts/"*-source-inventory.json \
        "$p1_state/receipts/"*-metadata.json "$p1_state/receipts/"*-cubins.txt "$p1_state/receipts/"*-binary.sha256 \
        "$p1_state/receipts/builder-dpkg.txt" "$p1_state/receipts/builder-dpkg-observation.json" \
        "$p1_state/release/build-inputs/"
    cp "$p1_state/sources/pytorch/build/CMakeCache.txt" "$p1_state/release/build-inputs/"
    for p1_probe in cccl-primitives libraries-probe reconvergence-6111901; do
        cp "$p1_state/build/$p1_probe" "$p1_state/release/probes/"
    done
    python -m pip download --no-deps --no-index --find-links "$p1_state/release/python-wheels" --require-hashes \
        -r "$p1_project/deploy/v100/requirements-source-runtime-offline-amd64.lock" \
        --dest "$p1_state/release/python-wheels"
    ;;
owned-wheels)
    # Owned builds for selected versions without a usable CPython wheel. Inputs are
    # pinned archives/patches verified before use; no network or dependency resolution.
    python "$p1_project/deploy/v100/source_foundation.py" verify-owned-sources \
        --pins "$p1_project/deploy/v100/source-pins.json" --release "$p1_state/release" \
        --patches "$p1_project/deploy/v100/framework-patches"
    eval "$(python "$p1_project/deploy/v100/source_foundation.py" owned-build-configuration \
        --pins "$p1_project/deploy/v100/source-pins.json")"
    export CC=gcc CXX=g++ PIP_NO_INDEX=1 SOURCE_DATE_EPOCH=$p1_owned_source_date_epoch
    p1_owned="$p1_state/build/owned"
    rm -rf "$p1_owned" && mkdir -p "$p1_owned" "$p1_state/wheels"
    rm -f "$p1_state/wheels/"{pyyaml,xgrammar,triton}-*.whl
    python -m pip wheel --no-deps --no-build-isolation --no-cache-dir --wheel-dir "$p1_state/wheels" \
        "$p1_state/release/source-archives/$p1_pyyaml_artifact" > "$p1_state/logs/owned-pyyaml.log" 2>&1
    # The framework build needs PyYAML; install the owned wheel into the build environment.
    python -m pip install --no-deps --no-cache-dir "$p1_state/wheels/"pyyaml-*.whl
    CXXFLAGS="$p1_xgrammar_cxxflags" python -m pip wheel --no-deps --no-build-isolation --no-cache-dir \
        --wheel-dir "$p1_state/wheels" "$p1_state/release/source-archives/$p1_xgrammar_artifact" \
        > "$p1_state/logs/owned-xgrammar.log" 2>&1
    tar -xzf "$p1_state/release/source-archives/$p1_triton_artifact" -C "$p1_owned"
    tar -xzf "$p1_state/release/source-archives/$p1_triton_llvm_artifact" -C "$p1_owned"
    p1_triton_source="$p1_owned/triton-$p1_triton_version"
    patch -d "$p1_triton_source" -p1 --forward --batch < "$p1_project/deploy/v100/framework-patches/$p1_triton_patch"
    # TRITON_OFFLINE_BUILD forbids Triton's own downloads. The CUDA tools and the
    # CUDA runtime/driver headers it would fetch come from the pinned CUDA 12.9 base
    # (production also selects TRITON_PTXAS_PATH/TRITON_LIBDEVICE_PATH from it);
    # the base's CCCL/NVTX headers are not part of that set. Proton is not built.
    p1_triton_backend="$p1_triton_source/third_party/nvidia/backend"
    mkdir -p "$p1_triton_backend/bin" "$p1_triton_backend/include"
    cp /usr/local/cuda/bin/ptxas /usr/local/cuda/bin/cuobjdump /usr/local/cuda/bin/nvdisasm "$p1_triton_backend/bin/"
    find /usr/local/cuda/include/ -mindepth 1 -maxdepth 1 ! -name cub ! -name thrust ! -name cuda ! -name nv \
        ! -name nvtx3 -exec cp -a {} "$p1_triton_backend/include/" \;
    (cd "$p1_triton_source/python" && TRITON_OFFLINE_BUILD=1 TRITON_BUILD_PROTON=OFF \
        LLVM_SYSPATH="$p1_owned/$p1_triton_llvm_directory" TRITON_HOME="$p1_owned/home" \
        python -m pip wheel --no-deps --no-build-isolation --no-cache-dir -v --wheel-dir "$p1_state/wheels" . \
        > "$p1_state/logs/owned-triton.log" 2>&1)
    python "$p1_project/deploy/v100/source_foundation.py" capture-owned-wheels \
        --pins "$p1_project/deploy/v100/source-pins.json" --directory "$p1_state/wheels" \
        --output "$p1_state/receipts/owned-wheels.json"
    ;;
framework|framework-bootstrap)
    python "$p1_project/deploy/v100/source_foundation.py" verify-ninja \
        --tools "$p1_project/deploy/v100/source-build-tools-amd64.json" \
        --wheels "$p1_state/release/python-wheels" --output "$p1_state/receipts/ninja-toolchain.json"
    p1_ninja=$(type -P ninja)
    p1_capture_sources "$1"
    p1_framework_phase=$1
    test -f "$p1_prefix/cccl-3.5.0/include/cub/version.cuh"
    test -f "$p1_state/build/nccl/lib/libnccl.so.$p1_nccl_version"
    mkdir -p "$p1_prefix/nccl-$p1_nccl_version/include" "$p1_prefix/nccl-$p1_nccl_version/lib" "$p1_state/wheels"
    cp -a "$p1_state/build/nccl/include/." "$p1_prefix/nccl-$p1_nccl_version/include/"
    cp -a "$p1_state/build/nccl/lib/"libnccl.so* "$p1_prefix/nccl-$p1_nccl_version/lib/"
    export USE_CUDA=1 USE_CUDNN=1 USE_DISTRIBUTED=1 USE_NCCL=1 USE_SYSTEM_NCCL=1 USE_STATIC_NCCL=0
    export USE_FLASH_ATTENTION=0 USE_XPU=0 USE_NVSHMEM=0 USE_CUDSS=0 USE_CUSPARSELT=0 USE_MSLK=0 BUILD_TEST=0
    export CUDA_HOME=/usr/local/cuda CUDNN_ROOT=/usr TORCH_CUDA_ARCH_LIST=7.0
    export NCCL_INCLUDE_DIR="$p1_prefix/nccl-$p1_nccl_version/include" NCCL_LIB_DIR="$p1_prefix/nccl-$p1_nccl_version/lib"
    export NCCL_VERSION="$p1_nccl_version"
    export PYTORCH_BUILD_VERSION="$p1_torch_wheel_version" PYTORCH_BUILD_NUMBER=1 PYTORCH_EXTRA_INSTALL_REQUIREMENTS=""
    # Source checkouts belong to the host UID. Trust only these pinned build
    # inputs in this disposable container, never every repository on the host.
    git config --global --fixed-value --get-all safe.directory "$p1_state/sources/pytorch" >/dev/null || \
        git config --global --add safe.directory "$p1_state/sources/pytorch"
    git -C "$p1_state/sources/pytorch" submodule foreach --recursive \
        'git config --global --fixed-value --get-all safe.directory "$PWD" >/dev/null || git config --global --add safe.directory "$PWD"'
    export SOURCE_DATE_EPOCH
    SOURCE_DATE_EPOCH=$(git -C "$p1_state/sources/pytorch" show -s --format=%ct HEAD)
    p1_environment_receipt=framework-build-environment.json
    if [[ $p1_framework_phase == framework-bootstrap ]]; then
        p1_environment_receipt=framework-bootstrap-environment.json
    fi
    python - "$p1_state/receipts/$p1_environment_receipt" <<'PY'
import json
import os
import sys
from pathlib import Path

names = (
    "CC", "CXX", "CUDAHOSTCXX", "NVCC_CCBIN", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS",
    "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CUDA_HOME", "CUDNN_ROOT", "TORCH_CUDA_ARCH_LIST",
    "NCCL_INCLUDE_DIR", "NCCL_LIB_DIR", "NCCL_VERSION", "MAX_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL",
    "OMP_NUM_THREADS", "SOURCE_DATE_EPOCH", "PYTORCH_BUILD_VERSION", "PYTORCH_BUILD_NUMBER",
    "PYTORCH_EXTRA_INSTALL_REQUIREMENTS", "USE_CUDA", "USE_CUDNN", "USE_DISTRIBUTED", "USE_NCCL",
    "USE_SYSTEM_NCCL", "USE_STATIC_NCCL", "USE_FLASH_ATTENTION", "USE_XPU", "USE_NVSHMEM", "USE_CUDSS",
    "USE_CUSPARSELT", "USE_MSLK", "BUILD_TEST",
)
Path(sys.argv[1]).write_text(json.dumps({name: os.environ.get(name) for name in names}, sort_keys=True) + "\n")
PY
    cd "$p1_state/sources/pytorch"
    p1_framework_args=(
        --config-settings="cmake.args=--fresh;-UNCCL_VERSION_DEFINED"
        --config-settings="cmake.define.CMAKE_MAKE_PROGRAM=$p1_ninja"
        --config-settings="cmake.define.CUB_INCLUDE_DIR=$p1_prefix/cccl-3.5.0/include"
        --config-settings="cmake.define.CMAKE_CUDA_FLAGS=-I$p1_prefix/cccl-3.5.0/include"
        --config-settings="cmake.define.CMAKE_CUDA_ARCHITECTURES=70"
        --config-settings="cmake.define.CMAKE_CXX_FLAGS=-I$p1_prefix/cccl-3.5.0/include"
        --config-settings="cmake.define.NCCL_ROOT=$p1_prefix/nccl-$p1_nccl_version"
        --config-settings="cmake.define.NCCL_VERSION=$p1_nccl_version"
        --config-settings="cmake.define.NCCL_INCLUDE_DIRS=$p1_prefix/nccl-$p1_nccl_version/include"
        --config-settings="cmake.define.NCCL_LIBRARIES=$p1_prefix/nccl-$p1_nccl_version/lib/libnccl.so"
        --config-settings="cmake.define.CMAKE_REQUIRED_INCLUDES=/usr/local/cuda/include"
        --config-settings="cmake.define.CMAKE_INSTALL_RPATH=$p1_prefix/nccl-$p1_nccl_version/lib;/usr/local/cuda/lib64"
        --config-settings="cmake.define.BLAS=OpenBLAS"
    )
    if [[ $p1_framework_phase == framework-bootstrap ]]; then
        cp "$p1_state/receipts/bootstrap-sources.json" "$p1_state/receipts/framework-bootstrap-active.json"
        python -m pip --log "$p1_state/logs/pytorch-bootstrap-pip-details.log" install -e . -v \
            --no-build-isolation --no-deps "${p1_framework_args[@]}"
        p1_capture_sources "$p1_framework_phase"
    else
        python -m pip --log "$p1_state/logs/pytorch-pip-details.log" wheel -v --no-deps --no-build-isolation \
            --wheel-dir "$p1_state/wheels" "${p1_framework_args[@]}" .
        rm -f "$p1_state/receipts/framework-bootstrap-active.json"
    fi
    ;;
*)
    echo "source_build.sh requires lint-prepare, acquire[-bootstrap], prepare[-bootstrap], owned-wheels, nccl[-bootstrap], framework[-bootstrap], finalize, probes or export" >&2
    exit 2
    ;;
esac
