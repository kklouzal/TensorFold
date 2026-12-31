"""SM70 foundation admission and the native FP16 component probe.

``_native`` validates the Volta device, sm_70 PyTorch wheel and CUDA 12.x
toolchain once and builds the primitive extension; every SM70 extension loader
retains that admission and folds its module name into its own identity.
``SM70Provider`` exposes the native RMSNorm/RoPE components for probes.
No existing BF16 provider or public serving admission is changed.
"""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import subprocess

SM70 = (7, 0)


@lru_cache(maxsize=1)
def _native():
    import torch
    from torch.utils import cpp_extension
    from providerone.cuda import build

    if torch.cuda.get_device_capability() != SM70:
        raise RuntimeError("the SM70 provider requires a Volta compute-capability 7.0 device")
    if "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("this PyTorch wheel has no sm_70 kernels; select a Volta-enabled foundation")
    if not torch.version.cuda or not torch.version.cuda.startswith("12."):
        raise RuntimeError("the SM70 provider requires a CUDA 12.x PyTorch foundation")
    from .foundation_headers import selected_headers

    selected_headers()  # NVCC environment options files are consumed even by --version.
    build._toolkit()  # Retain the existing managed-foundation validation and toolkit selection.
    if cpp_extension.CUDA_HOME is None:
        raise RuntimeError("the SM70 provider requires a native CUDA 12.x compiler")
    compiler = subprocess.check_output([str(Path(cpp_extension.CUDA_HOME) / "bin/nvcc"), "--version"])
    if b"release 12." not in compiler:
        raise RuntimeError("SM70 native compilation requires CUDA 12.x")
    host_compiler = subprocess.check_output([os.environ.get("CXX", "c++"), "--version"])
    root = Path(__file__).parent
    sources = [root / "bindings.cpp", root / "primitives.cu"]
    header = root.parent / "kernels" / "tensor_contracts.cuh"
    flags = ["-O3", "--fmad=false"]
    host_flags = ["-O3"]
    identity = hashlib.sha256()
    from .source_cache import stage_sources, update_source_digest

    update_source_digest(identity, [*sources, header])
    identity.update(repr((flags, host_flags, torch.__version__, torch.version.cuda,
                          torch._C._GLIBCXX_USE_CXX11_ABI)).encode())
    identity.update(compiler + b"\0" + host_compiler)

    return build.load("tf_sm70_" + identity.hexdigest()[:20], stage_sources(sources, headers=[header]), need=SM70,
                      extra_cuda_cflags=flags, extra_cflags=host_flags)


@dataclass(frozen=True)
class SM70Provider:
    """Component API, not a full-model engine; recurrence state is always FP32."""

    activation_dtype: str = "float16"
    accumulator_dtype: str = "float32"
    state_dtype: str = "float32"

    def __post_init__(self):
        if (self.activation_dtype, self.accumulator_dtype, self.state_dtype) != ("float16", "float32", "float32"):
            raise ValueError("SM70 precision policy is FP16 activations with FP32 accumulation/state")

    def prepare(self):
        """Compile and import before graph capture or model execution."""
        return _native()

    def rms_norm(self, x, weight, eps=1e-6):
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("RMSNorm epsilon must be finite and positive")
        return _native().rms_norm(x, weight, eps)

    def rope(self, x, inv_freq, positions):
        """Text rotary: pair the two halves of the rotary prefix; preserve its tail."""
        return _native().rope(x, inv_freq, positions)
