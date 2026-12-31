"""Triton entry points for the vendored DeepSeek-V4.1 kernels (replaces vllm.triton_utils).

Provenance: replaces 1Cat-vLLM 4d57473db67eb77a13018d179e4d95169e82044f vllm/triton_utils/__init__.py
(blob not vendored; ProviderOne-owned). Apache-2.0 SPDX of the users is kept in each module.

``INTERPRET``, ``tldevice`` and ``jit`` (the SM70 profile launch options, the Triton 3.2.0 cached launch and the
CPU interpreter shim) are the family-neutral ``providerone.cuda.triton_launch``'s, re-exported here for the vendored
kernels. ``on_triton_device`` is ``tensor.is_cuda`` in compiled runs; under the interpreter it also admits CPU
tensors so the wrappers that choose between a Triton kernel and a CPU torch path exercise the kernel on CPU.
``fma_dot`` is the vendored kernels' ``tl.dot`` as the friend's Triton 3.6 runs it on SM70: Triton >= 3.3 has no
MMAv1 (Volta) lowering and computes an FP16 dot as FP32 FMAs, K in order. Triton 3.2 would pick MMAv1, whose
results it cannot reduce on SM70 (tl.sum/tl.max of any MMAv1 dot result aborts: "Failed to compute parent layout
for slice layout" / ReduceOpConversion "Unexpected srcLayout", m1i/m1j and the CPU compile probe). FP16 operands
are exact in FP32, so the FP32 IEEE (FMA) dot is the same arithmetic.
"""

import functools

from providerone.cuda.triton_launch import INTERPRET, jit, tl, tldevice, triton


@triton.jit
def fma_dot(a, b):
    return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")


@triton.jit
def fma_dot_acc(a, b, acc):
    return tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="ieee")


def on_triton_device(tensor):
    return tensor.is_cuda or INTERPRET


@functools.cache
def _multiprocessors(index):
    import torch

    return torch.cuda.get_device_properties(index).multi_processor_count


def multiprocessors(device) -> int:
    """SM count of a CUDA device, for launch sizing (80, V100's count, for the CPU interpreter's tensors)."""
    if device.type != "cuda":
        return 80
    import torch

    return _multiprocessors(device.index if device.index is not None else torch.cuda.current_device())


__all__ = ["INTERPRET", "fma_dot", "fma_dot_acc", "jit", "multiprocessors", "on_triton_device", "tl", "tldevice",
           "triton"]
