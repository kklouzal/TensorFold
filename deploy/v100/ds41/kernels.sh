#!/usr/bin/env bash
# kernels.sh IMAGE: compiles the lane's CUDA kernels of IMAGE into DS41_KERNELS ahead of a start. No GPU is used.
#
# Kernels are stored by content: unchanged ones are not built again. Without this step the first start builds them while
# nobody is served.
set -euo pipefail
image=${1:?usage: kernels.sh IMAGE}
kernels=${DS41_KERNELS:?set DS41_KERNELS}
mkdir -p "$kernels/ext" "$kernels/triton"
docker run --rm --network none --cpus "${DS41_BUILD_CPUS:-8}" -v "$kernels:/kernels" -e TORCH_EXTENSIONS_DIR=/kernels/ext \
  -e PYTHONDONTWRITEBYTECODE=1 --entrypoint /opt/venv/bin/python "$image" -c '
import importlib, time
from concurrent.futures import ThreadPoolExecutor

import torch

torch.cuda.get_device_capability = lambda *a: (7, 0)      # build for Volta without a GPU
torch.cuda.get_arch_list = lambda: ["sm_70"]
from providerone.families.deepseek_v4.cuda.startup import EXTENSIONS

start = time.time()
with ThreadPoolExecutor(8) as pool:
    list(pool.map(lambda name: importlib.import_module(name).extension(), EXTENSIONS))
print(len(EXTENSIONS), "kernel modules ready after", round(time.time() - start, 1), "s")'
