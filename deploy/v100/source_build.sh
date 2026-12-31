#!/usr/bin/env bash
# Run only inside Dockerfile.source-builder with the state mounted at /work.
set -euo pipefail

tf_state=${TF_SOURCE_STATE:-/work}
tf_project=${TF_PROJECT_ROOT:-/src}
tf_prefix=${TF_SOURCE_PREFIX:-/opt/providerone-native}
tf_jobs=${MAX_JOBS:-4}
if ! [[ "$tf_jobs" =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]]; then
    echo "source foundation MAX_JOBS must be 1..64" >&2
    exit 2
fi
export MAX_JOBS="$tf_jobs" CMAKE_BUILD_PARALLEL_LEVEL="$tf_jobs" OMP_NUM_THREADS="$tf_jobs"
export PATH="$tf_state/venv/bin:$PATH"
tf_configuration=$(python "$tf_project/deploy/v100/source_foundation.py" source-configuration \
    --pins "$tf_project/deploy/v100/source-pins.json")
eval "$tf_configuration"
tf_lint_prefix="$tf_state/lint-venv/$tf_lint_tools_sha256"
python "$tf_project/deploy/v100/source_foundation.py" verify-pristine-base
export UV_CACHE_DIR="$tf_state/lint-cache/uv/$tf_lint_python_sha256" \
    UV_PYTHON_INSTALL_DIR="$tf_state/lint-python/$tf_lint_python_sha256" \
    UV_PYTHON_CPYTHON_BUILD="$tf_lint_python_build" \
    UV_PYTHON_DOWNLOADS_JSON_URL="$tf_state/receipts/lint-python-downloads-$tf_lint_python_sha256.json" \
    UV_FIND_LINKS="$tf_state/release/lint-wheels" UV_NO_INDEX=1
mkdir -p "$tf_state/build" "$tf_state/logs" "$tf_state/receipts" "$tf_state/wheels"

tf_capture_sources() {
    local tf_capture=capture-sources
    if [[ ${1:-} == *-bootstrap ]]; then
        tf_capture=verify-bootstrap-sources
    fi
    python "$tf_project/deploy/v100/source_foundation.py" "$tf_capture" \
        --pins "$tf_project/deploy/v100/source-pins.json" --directory "$tf_state/sources" --receipts "$tf_state/receipts"
}

case ${1:-} in
lint-prepare)
    if [[ ! -x "$tf_lint_prefix/bin/python" ]]; then
        "$tf_runtime_python_prefix/bin/python$tf_runtime_python_minor" -m venv --without-pip "$tf_lint_prefix"
    fi
    /opt/source-venv/bin/python -m pip --python "$tf_lint_prefix" install --no-index \
        --find-links "$tf_state/release/lint-wheels" --require-hashes \
        -r "$tf_project/deploy/v100/requirements-source-lint-offline-amd64.lock"
    # PyYAML 6.0.3 has no cp315 wheel: build its verified sdist offline with the locked
    # build tools in a disposable environment, then install that wheel into the lint venv.
    python "$tf_project/deploy/v100/source_foundation.py" verify-owned-sources \
        --pins "$tf_project/deploy/v100/source-pins.json" --release "$tf_state/release" \
        --patches "$tf_project/deploy/v100/framework-patches"
    eval "$(python "$tf_project/deploy/v100/source_foundation.py" owned-build-configuration \
        --pins "$tf_project/deploy/v100/source-pins.json")"
    tf_lint_yaml="$tf_state/build/lint-pyyaml"
    rm -rf "$tf_lint_yaml" && "$tf_runtime_python_prefix/bin/python$tf_runtime_python_minor" -m venv "$tf_lint_yaml/venv"
    grep -E '^(setuptools|cython)==' "$tf_project/deploy/v100/requirements-source-build-offline-amd64.lock" \
        > "$tf_lint_yaml/build-tools.lock"
    "$tf_lint_yaml/venv/bin/python" -m pip install --no-index --find-links "$tf_state/release/python-wheels" \
        --require-hashes -r "$tf_lint_yaml/build-tools.lock"
    SOURCE_DATE_EPOCH=$tf_owned_source_date_epoch "$tf_lint_yaml/venv/bin/python" -m pip wheel --no-deps \
        --no-build-isolation --no-index --no-cache-dir --wheel-dir "$tf_lint_yaml/wheel" \
        "$tf_state/release/source-archives/$tf_pyyaml_artifact"
    /opt/source-venv/bin/python -m pip --python "$tf_lint_prefix" install --no-index --no-deps "$tf_lint_yaml/wheel/"pyyaml-*.whl
    python "$tf_project/deploy/v100/source_foundation.py" render-lint-python-registry \
        --pins "$tf_project/deploy/v100/source-pins.json" --output "$UV_PYTHON_DOWNLOADS_JSON_URL"
    "$tf_lint_prefix/bin/uv" python install "$tf_lint_python_version"
    tf_lint_interpreter=$("$tf_lint_prefix/bin/uv" python find "$tf_lint_python_version")
    python "$tf_project/deploy/v100/source_foundation.py" capture-lint-python \
        --pins "$tf_project/deploy/v100/source-pins.json" --executable "$tf_lint_interpreter" \
        --install-directory "$UV_PYTHON_INSTALL_DIR" --registry "$UV_PYTHON_DOWNLOADS_JSON_URL" \
        --output "$tf_state/receipts/lint-python-runtime.json"
    ;;
acquire|acquire-bootstrap)
    tf_acquire_args=()
    if [[ $1 == acquire-bootstrap ]]; then
        tf_acquire_args+=(--stage-only)
    fi
    python "$tf_project/deploy/v100/source_foundation.py" acquire-sources \
        --pins "$tf_project/deploy/v100/source-pins.json" --directory "$tf_state/sources" \
        --lint-tool "$tf_lint_prefix/bin/spin" "${tf_acquire_args[@]}"
    tf_capture_sources "$1"
    ;;
finalize)
    python "$tf_project/deploy/v100/source_foundation.py" finalize-sources \
        --pins "$tf_project/deploy/v100/source-pins.json" --directory "$tf_state/sources" \
        --receipts "$tf_state/receipts" --lint-tool "$tf_lint_prefix/bin/spin"
    ;;
prepare|prepare-bootstrap)
    # The builder image installs the selected runtime interpreter; prove it is unchanged.
    python "$tf_project/deploy/v100/source_foundation.py" install-runtime-python \
        --pins "$tf_project/deploy/v100/source-pins.json" \
        --archive "$tf_state/release/runtime-python/$tf_runtime_python_artifact" --target "$tf_runtime_python_prefix"
    if [[ ! -x "$tf_state/venv/bin/python" ]]; then
        "$tf_runtime_python_prefix/bin/python$tf_runtime_python_minor" -m venv "$tf_state/venv"
    fi
    /opt/source-venv/bin/python -m pip --python "$tf_state/venv" install --no-index \
        --find-links "$tf_state/release/python-wheels" --require-hashes \
        -r "$tf_project/deploy/v100/requirements-source-build-offline-amd64.lock"
    python "$tf_project/deploy/v100/source_foundation.py" verify-native \
        --pins "$tf_project/deploy/v100/source-pins.json" --directory "$tf_state/release/build-debs"
    tf_capture_sources "$1"
    cmake -S "$tf_state/sources/cccl" -B "$tf_state/build/cccl" -DCCCL_SKIP_BUILD_CHECKS=ON \
        -DCMAKE_INSTALL_PREFIX="$tf_prefix/cccl-3.5.0"
    cmake --install "$tf_state/build/cccl"
    mkdir -p "$tf_prefix/cutlass-4.8.1/include"
    cp -a "$tf_state/sources/cutlass/include/." "$tf_prefix/cutlass-4.8.1/include/"
    mkdir -p "$tf_prefix/licenses/cccl/cub" "$tf_prefix/licenses/cccl/thrust" \
        "$tf_prefix/licenses/cccl/libcudacxx" "$tf_prefix/licenses/nccl" "$tf_prefix/licenses/cutlass"
    cp "$tf_state/sources/cccl/LICENSE" "$tf_prefix/licenses/cccl/"
    cp "$tf_state/sources/cccl/cub/LICENSE.TXT" "$tf_prefix/licenses/cccl/cub/"
    cp "$tf_state/sources/cccl/thrust/LICENSE" "$tf_prefix/licenses/cccl/thrust/"
    cp "$tf_state/sources/cccl/libcudacxx/LICENSE.TXT" "$tf_prefix/licenses/cccl/libcudacxx/"
    cp "$tf_state/sources/nccl/LICENSE.txt" "$tf_prefix/licenses/nccl/"
    cp "$tf_state/sources/cutlass/LICENSE.txt" "$tf_prefix/licenses/cutlass/"
    ;;
nccl|nccl-bootstrap)
    tf_capture_sources "$1"
    make -C "$tf_state/sources/nccl" -j"$tf_jobs" src.build \
        BUILDDIR="$tf_state/build/nccl" CUDA_HOME=/usr/local/cuda \
        NVCC_GENCODE='-gencode=arch=compute_70,code=sm_70'
    /usr/local/cuda/bin/cuobjdump --list-elf "$tf_state/build/nccl/lib/libnccl.so.$tf_nccl_version" \
        > "$tf_state/receipts/nccl-cubins.txt"
    ;;
probes)
    tf_nvcc=/usr/local/cuda/bin/nvcc
    tf_probe_source="$tf_project/deploy/v100/probes"
    "$tf_nvcc" -std=c++17 -O3 --fmad=false -arch=sm_70 \
        -I"$tf_prefix/cccl-3.5.0/include" "$tf_probe_source/cccl_primitives.cu" \
        -o "$tf_state/build/cccl-primitives" > "$tf_state/logs/cccl-primitives-build.log" 2>&1
    "$tf_nvcc" -std=c++17 -O3 --fmad=false --expt-relaxed-constexpr -arch=sm_70 \
        -I"$tf_prefix/cccl-3.5.0/include" -I"$tf_prefix/cutlass-4.8.1/include" \
        -I"$tf_prefix/nccl-$tf_nccl_version/include" "$tf_probe_source/libraries.cu" \
        -L"$tf_prefix/nccl-$tf_nccl_version/lib" -Xlinker -rpath -Xlinker "$tf_prefix/nccl-$tf_nccl_version/lib" \
        -lcublas -lcublasLt -lcudnn -lnccl -o "$tf_state/build/libraries-probe" \
        > "$tf_state/logs/libraries-probe-build.log" 2>&1
    "$tf_nvcc" -std=c++17 -O3 --fmad=false -arch=sm_70 "$tf_probe_source/reconvergence_6111901.cu" \
        -o "$tf_state/build/reconvergence-6111901" > "$tf_state/logs/reconvergence-build.log" 2>&1
    for tf_probe in cccl-primitives libraries-probe reconvergence-6111901; do
        "$tf_state/build/$tf_probe" --metadata-only > "$tf_state/receipts/$tf_probe-metadata.json"
        /usr/local/cuda/bin/cuobjdump --list-elf "$tf_state/build/$tf_probe" \
            > "$tf_state/receipts/$tf_probe-cubins.txt"
        /usr/local/cuda/bin/cuobjdump --dump-sass "$tf_state/build/$tf_probe" \
            > "$tf_state/receipts/$tf_probe-sass.txt"
        sha256sum "$tf_state/build/$tf_probe" > "$tf_state/receipts/$tf_probe-binary.sha256"
    done
    ;;
export)
    # This is an export-time observation, not a reconstructed pre-build baseline.
    # Publish only a complete successful dpkg-query result before receipt capture.
    dpkg-query -W -f='${binary:Package}\t${Version}\t${Architecture}\n' \
        > "$tf_state/receipts/builder-dpkg.txt.pending"
    mv -- "$tf_state/receipts/builder-dpkg.txt.pending" "$tf_state/receipts/builder-dpkg.txt"
    python - "$tf_state/receipts/builder-dpkg.txt" "$tf_state/receipts/builder-dpkg-observation.json" <<'PY_PACKAGES'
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
    python "$tf_project/deploy/v100/source_foundation.py" capture-build \
        --pins "$tf_project/deploy/v100/source-pins.json" --state "$tf_state" --project "$tf_project" \
        --output "$tf_state/receipts/source-build.json"
    mkdir -p "$tf_state/release/build-inputs" "$tf_state/release/wheels" \
        "$tf_state/release/native" "$tf_state/release/probes" "$tf_state/release/python-wheels" "$tf_state/release/build-debs"
    cp -a "$tf_prefix/." "$tf_state/release/native/"
    cp "$tf_state/wheels/"torch-*.whl "$tf_state/wheels/"{pyyaml,xgrammar,triton}-*.whl "$tf_state/release/wheels/"
    cp "$tf_state/receipts/source-build.json" "$tf_state/receipts/"*-source-inventory.json \
        "$tf_state/receipts/"*-metadata.json "$tf_state/receipts/"*-cubins.txt "$tf_state/receipts/"*-binary.sha256 \
        "$tf_state/receipts/builder-dpkg.txt" "$tf_state/receipts/builder-dpkg-observation.json" \
        "$tf_state/release/build-inputs/"
    cp "$tf_state/sources/pytorch/build/CMakeCache.txt" "$tf_state/release/build-inputs/"
    for tf_probe in cccl-primitives libraries-probe reconvergence-6111901; do
        cp "$tf_state/build/$tf_probe" "$tf_state/release/probes/"
    done
    python -m pip download --no-deps --no-index --find-links "$tf_state/release/python-wheels" --require-hashes \
        -r "$tf_project/deploy/v100/requirements-source-runtime-offline-amd64.lock" \
        --dest "$tf_state/release/python-wheels"
    ;;
owned-wheels)
    # Owned builds for selected versions without a usable CPython wheel. Inputs are
    # pinned archives/patches verified before use; no network or dependency resolution.
    python "$tf_project/deploy/v100/source_foundation.py" verify-owned-sources \
        --pins "$tf_project/deploy/v100/source-pins.json" --release "$tf_state/release" \
        --patches "$tf_project/deploy/v100/framework-patches"
    eval "$(python "$tf_project/deploy/v100/source_foundation.py" owned-build-configuration \
        --pins "$tf_project/deploy/v100/source-pins.json")"
    export CC=gcc CXX=g++ PIP_NO_INDEX=1 SOURCE_DATE_EPOCH=$tf_owned_source_date_epoch
    tf_owned="$tf_state/build/owned"
    rm -rf "$tf_owned" && mkdir -p "$tf_owned" "$tf_state/wheels"
    rm -f "$tf_state/wheels/"{pyyaml,xgrammar,triton}-*.whl
    python -m pip wheel --no-deps --no-build-isolation --no-cache-dir --wheel-dir "$tf_state/wheels" \
        "$tf_state/release/source-archives/$tf_pyyaml_artifact" > "$tf_state/logs/owned-pyyaml.log" 2>&1
    # The framework build needs PyYAML; install the owned wheel into the build environment.
    python -m pip install --no-deps --no-cache-dir "$tf_state/wheels/"pyyaml-*.whl
    CXXFLAGS="$tf_xgrammar_cxxflags" python -m pip wheel --no-deps --no-build-isolation --no-cache-dir \
        --wheel-dir "$tf_state/wheels" "$tf_state/release/source-archives/$tf_xgrammar_artifact" \
        > "$tf_state/logs/owned-xgrammar.log" 2>&1
    tar -xzf "$tf_state/release/source-archives/$tf_triton_artifact" -C "$tf_owned"
    tar -xzf "$tf_state/release/source-archives/$tf_triton_llvm_artifact" -C "$tf_owned"
    tf_triton_source="$tf_owned/triton-$tf_triton_version"
    patch -d "$tf_triton_source" -p1 --forward --batch < "$tf_project/deploy/v100/framework-patches/$tf_triton_patch"
    # TRITON_OFFLINE_BUILD forbids Triton's own downloads. The CUDA tools and the
    # CUDA runtime/driver headers it would fetch come from the pinned CUDA 12.9 base
    # (production also selects TRITON_PTXAS_PATH/TRITON_LIBDEVICE_PATH from it);
    # the base's CCCL/NVTX headers are not part of that set. Proton is not built.
    tf_triton_backend="$tf_triton_source/third_party/nvidia/backend"
    mkdir -p "$tf_triton_backend/bin" "$tf_triton_backend/include"
    cp /usr/local/cuda/bin/ptxas /usr/local/cuda/bin/cuobjdump /usr/local/cuda/bin/nvdisasm "$tf_triton_backend/bin/"
    find /usr/local/cuda/include/ -mindepth 1 -maxdepth 1 ! -name cub ! -name thrust ! -name cuda ! -name nv \
        ! -name nvtx3 -exec cp -a {} "$tf_triton_backend/include/" \;
    (cd "$tf_triton_source/python" && TRITON_OFFLINE_BUILD=1 TRITON_BUILD_PROTON=OFF \
        LLVM_SYSPATH="$tf_owned/$tf_triton_llvm_directory" TRITON_HOME="$tf_owned/home" \
        python -m pip wheel --no-deps --no-build-isolation --no-cache-dir -v --wheel-dir "$tf_state/wheels" . \
        > "$tf_state/logs/owned-triton.log" 2>&1)
    python "$tf_project/deploy/v100/source_foundation.py" capture-owned-wheels \
        --pins "$tf_project/deploy/v100/source-pins.json" --directory "$tf_state/wheels" \
        --output "$tf_state/receipts/owned-wheels.json"
    ;;
framework|framework-bootstrap)
    python "$tf_project/deploy/v100/source_foundation.py" verify-ninja \
        --tools "$tf_project/deploy/v100/source-build-tools-amd64.json" \
        --wheels "$tf_state/release/python-wheels" --output "$tf_state/receipts/ninja-toolchain.json"
    tf_ninja=$(type -P ninja)
    tf_capture_sources "$1"
    tf_framework_phase=$1
    test -f "$tf_prefix/cccl-3.5.0/include/cub/version.cuh"
    test -f "$tf_state/build/nccl/lib/libnccl.so.$tf_nccl_version"
    mkdir -p "$tf_prefix/nccl-$tf_nccl_version/include" "$tf_prefix/nccl-$tf_nccl_version/lib" "$tf_state/wheels"
    cp -a "$tf_state/build/nccl/include/." "$tf_prefix/nccl-$tf_nccl_version/include/"
    cp -a "$tf_state/build/nccl/lib/"libnccl.so* "$tf_prefix/nccl-$tf_nccl_version/lib/"
    export USE_CUDA=1 USE_CUDNN=1 USE_DISTRIBUTED=1 USE_NCCL=1 USE_SYSTEM_NCCL=1 USE_STATIC_NCCL=0
    export USE_FLASH_ATTENTION=0 USE_XPU=0 USE_NVSHMEM=0 USE_CUDSS=0 USE_CUSPARSELT=0 USE_MSLK=0 BUILD_TEST=0
    export CUDA_HOME=/usr/local/cuda CUDNN_ROOT=/usr TORCH_CUDA_ARCH_LIST=7.0
    export NCCL_INCLUDE_DIR="$tf_prefix/nccl-$tf_nccl_version/include" NCCL_LIB_DIR="$tf_prefix/nccl-$tf_nccl_version/lib"
    export NCCL_VERSION="$tf_nccl_version"
    export PYTORCH_BUILD_VERSION="$tf_torch_wheel_version" PYTORCH_BUILD_NUMBER=1 PYTORCH_EXTRA_INSTALL_REQUIREMENTS=""
    # Source checkouts belong to the host UID. Trust only these pinned build
    # inputs in this disposable container, never every repository on the host.
    git config --global --fixed-value --get-all safe.directory "$tf_state/sources/pytorch" >/dev/null || \
        git config --global --add safe.directory "$tf_state/sources/pytorch"
    git -C "$tf_state/sources/pytorch" submodule foreach --recursive \
        'git config --global --fixed-value --get-all safe.directory "$PWD" >/dev/null || git config --global --add safe.directory "$PWD"'
    export SOURCE_DATE_EPOCH
    SOURCE_DATE_EPOCH=$(git -C "$tf_state/sources/pytorch" show -s --format=%ct HEAD)
    tf_environment_receipt=framework-build-environment.json
    if [[ $tf_framework_phase == framework-bootstrap ]]; then
        tf_environment_receipt=framework-bootstrap-environment.json
    fi
    python - "$tf_state/receipts/$tf_environment_receipt" <<'PY'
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
    cd "$tf_state/sources/pytorch"
    tf_framework_args=(
        --config-settings="cmake.args=--fresh;-UNCCL_VERSION_DEFINED"
        --config-settings="cmake.define.CMAKE_MAKE_PROGRAM=$tf_ninja"
        --config-settings="cmake.define.CUB_INCLUDE_DIR=$tf_prefix/cccl-3.5.0/include"
        --config-settings="cmake.define.CMAKE_CUDA_FLAGS=-I$tf_prefix/cccl-3.5.0/include"
        --config-settings="cmake.define.CMAKE_CUDA_ARCHITECTURES=70"
        --config-settings="cmake.define.CMAKE_CXX_FLAGS=-I$tf_prefix/cccl-3.5.0/include"
        --config-settings="cmake.define.NCCL_ROOT=$tf_prefix/nccl-$tf_nccl_version"
        --config-settings="cmake.define.NCCL_VERSION=$tf_nccl_version"
        --config-settings="cmake.define.NCCL_INCLUDE_DIRS=$tf_prefix/nccl-$tf_nccl_version/include"
        --config-settings="cmake.define.NCCL_LIBRARIES=$tf_prefix/nccl-$tf_nccl_version/lib/libnccl.so"
        --config-settings="cmake.define.CMAKE_REQUIRED_INCLUDES=/usr/local/cuda/include"
        --config-settings="cmake.define.CMAKE_INSTALL_RPATH=$tf_prefix/nccl-$tf_nccl_version/lib;/usr/local/cuda/lib64"
        --config-settings="cmake.define.BLAS=OpenBLAS"
    )
    if [[ $tf_framework_phase == framework-bootstrap ]]; then
        cp "$tf_state/receipts/bootstrap-sources.json" "$tf_state/receipts/framework-bootstrap-active.json"
        python -m pip --log "$tf_state/logs/pytorch-bootstrap-pip-details.log" install -e . -v \
            --no-build-isolation --no-deps "${tf_framework_args[@]}"
        tf_capture_sources "$tf_framework_phase"
    else
        python -m pip --log "$tf_state/logs/pytorch-pip-details.log" wheel -v --no-deps --no-build-isolation \
            --wheel-dir "$tf_state/wheels" "${tf_framework_args[@]}" .
        rm -f "$tf_state/receipts/framework-bootstrap-active.json"
    fi
    ;;
*)
    echo "source_build.sh requires lint-prepare, acquire[-bootstrap], prepare[-bootstrap], owned-wheels, nccl[-bootstrap], framework[-bootstrap], finalize, probes or export" >&2
    exit 2
    ;;
esac
