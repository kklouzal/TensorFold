# New ARM64 nightly pins, 2026-12-01

Why the GB10 image moved to the Torch and TorchVision nightlies of 2026-12-01, and how the versions were chosen. Outcome: adopted,
these are the [pins of today](../foundation.md#status-of-the-selected-inputs). At this commit no image had been built with them
yet; later GB10 images are in the [changelog](../../../CHANGELOG.md).

## Why
The ARM64 runtime build from `b6c3cbac` failed `pip install --require-hashes`:
PyTorch republished `triton-3.9.0+gitb7ddcf86-cp312-abi3-linux_aarch64.whl`
under the same name (Last-Modified 2026-11-27 07:06 GMT). The pinned SHA256 was
`9239eaaf…`; the server now serves `32749a7a…`. The new wheel's RECORD shows
different `libtriton.so`, `libproton.so`, plugin libraries and `gsan.ll`, and it
drops the `proton`/`proton-viewer` scripts. The earlier `a9cfea0b` image only
built because the pip cache still held the old wheel. The old wheel is no longer
published, so the user chose a full nightly re-lock over a hash-only patch.

## Selection
- Torch `2.17.0.dev20261201+cu134` (`10d68de7…`) and TorchVision
  `0.30.0.dev20261201+cu134` (`377b8333…`): the newest date with both cp315
  aarch64 wheels. Torch 20261130 and 20261201 both still require
  `triton==3.9.0+gitb7ddcf86`, so every current nightly needs the republished wheel.
- Torch now requires `cuda-toolkit==13.4.3`, which matches the NGC base CUDA
  13.4.3. That moves the torch-owned `nvidia-*` wheels (cuDNN 9.28.1.4,
  NVSHMEM 3.8.0, CUDA runtime/NVRTC/CUPTI/NVTX 13.4.92, cuFFT 12.4.0.43,
  cuFile 1.19.1.55, cuSPARSE 12.8.6.72).
- Native resolve on the GB10 with the pinned CPython 3.15.2 archive. The
  constraints manifest was the previous `foundation-manifest.json` with only
  `torch`, `torchvision`, `triton`, `cuda-toolkit` and `nvidia-*` freed, so
  every other version stays as before.
  Reproduce the input with
  `jq '.roles |= map_values(with_entries(select(.key as $k | ($k|IN("torch","torchvision","triton","cuda-toolkit") or startswith("nvidia-")) | not)))'`
  applied to the previous `foundation-manifest.json` (sha256 `263eb5d8…`). The
  compact-JSON input actually used had sha256 `a298cd48…`. Runtime, build and test locks came out
  byte-identical.

## Scope and status
- AMD64 pins are unchanged. Its Triton wheel was not re-checked, and it needs
  its own native re-lock.
- Pending gates (unrun at this commit): image build plus the production cutover checks (health, 262,144
  context, template hash, deterministic 17×23 smoke) on the AEON 26B/DFlash
  profile. Full CPU/CUDA suites and comparative performance are not run for
  this refresh.
