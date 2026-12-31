"""Family-neutral Triton launch entry points: ``jit`` with the SM70 profile options and the interpreter shim.

``INTERPRET`` mirrors Triton's own ``TRITON_INTERPRET`` switch, read once at import exactly as Triton 3.2's
``triton.jit`` does. Compiled (GPU) runs use the real libdevice. The Triton 3.2 interpreter has no libdevice, so
there ``tldevice.exp`` / ``log`` / ``floor`` are ``tl.exp`` / ``tl.log`` / ``tl.floor`` (NumPy's, at the operand's
precision) and ``log1p`` is made of them: a CPU-test capability only, never a compiled path.
``jit`` is ``triton.jit`` whose launches (``kernel[grid](...)`` and ``warmup``) also pass the process-lifetime
``providerone.cuda.sm70.triton_options.COMPILER_OPTIONS`` (the explicit SM70 Triton 3.2 profile's ``ptx_version=83``;
Triton 3.2 cannot derive a PTX version from CUDA 12.9's ptxas). Explicit launch options take precedence. Under
Triton 3.2.0 a launch of an already compiled specialization takes ``_cached_launch`` (Triton's own cache-hit steps
without the per-launch backend construction: the same compiled kernel and arguments). Under the interpreter it is
exactly ``triton.jit``. Options do not change kernel arithmetic.

Users: the vendored DeepSeek-V4.1 kernels (through ``families.deepseek_v4.cuda.kernels.triton_utils``) and the
shared keyed device sampler (``providerone.cuda.device_sampling``).
"""

import os

import triton
import triton.language as tl

from providerone.cuda.sm70.triton_options import COMPILER_OPTIONS

INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"

if INTERPRET:

    @triton.jit
    def _interpreter_exp(x):
        return tl.exp(x)

    @triton.jit
    def _interpreter_log(x):
        return tl.log(x)

    @triton.jit
    def _interpreter_log1p(x):          # Kahan's form: the rounding of 1 + x cancels in log(u) / (u - 1)
        u = 1.0 + x
        return tl.where(u == 1.0, x, tl.log(u) * x / tl.where(u == 1.0, 1.0, u - 1.0))

    @triton.jit
    def _interpreter_floor(x):
        return tl.floor(x)

    class _InterpreterDevice:
        exp = _interpreter_exp
        log = _interpreter_log
        log1p = _interpreter_log1p
        floor = _interpreter_floor

    tldevice = _InterpreterDevice()
else:
    import triton.language.extra.libdevice as tldevice


def jit(fn=None, **options):
    def decorate(function):
        kernel = triton.jit(function, **options)
        if not INTERPRET and (COMPILER_OPTIONS or triton.__version__ == _LAUNCH_VERSION):
            kernel.run = _cached_launch(kernel, kernel.run)  # __getitem__ and warmup dispatch through self.run
        return kernel

    return decorate if fn is None else decorate(fn)


_LAUNCH_VERSION = "3.2.0"     # the JITFunction.run whose cache-hit steps _cached_launch restates


def _cached_launch(kernel, run):
    """``kernel.run`` for launches of an already compiled specialization: Triton 3.2's ``JITFunction.run`` steps
    for a cache hit (the same binder, cache key, kernel cache, global-value check, grid canonicalization, stream and
    ``CompiledKernel.run`` call), without the per-launch target / backend construction (``make_backend``,
    ``get_current_target``: device capability and properties) that only a compile needs. A miss, a warmup, a pre-run
    hook or an unbuilt binder go through Triton's own ``run`` (which compiles and caches). The launched kernel and its
    arguments are identical. Pinned to Triton 3.2.0's ``JITFunction.run`` (ds41-short K36: about 0.5k Triton
    launches per DS41 prompt forward)."""
    from triton.runtime.driver import driver

    devices = []      # the active driver's (current device, current stream), resolved at the first launch: importing
    not_present = object()   # the kernels must not need a GPU driver (CPU tests and tools import them)
    cached = triton.__version__ == _LAUNCH_VERSION   # another Triton: its own run (plus the profile options)

    def launch(*args, grid, warmup, **kwargs):
        if COMPILER_OPTIONS:
            kwargs = {**COMPILER_OPTIONS, **kwargs}
        if not cached or warmup or kernel.binder is None or kernel.pre_run_hooks:
            return run(*args, grid=grid, warmup=warmup, **kwargs)
        kwargs["debug"] = kwargs.get("debug", False) or os.environ.get("TRITON_DEBUG", "0") == "1"
        if not devices:
            devices.extend((driver.active.get_current_device, driver.active.get_current_stream))
        current_device, current_stream = devices
        device = current_device()
        bound_args, sig_and_spec, constexpr_vals, non_constexpr_vals, excess_kwargs = kernel.binder(*args, **kwargs)
        compiled = kernel.cache[device].get(''.join(sig_and_spec) + str((constexpr_vals, excess_kwargs)))
        if compiled is None:
            return run(*args, grid=grid, warmup=False, **kwargs)
        for (name, _), (val, globals_dict) in kernel.used_global_vals.items():
            if (new := globals_dict.get(name, not_present)) != val:
                raise RuntimeError(
                    f"Global variable {name} has changed since we compiled this kernel, from {val} to {new}")
        if callable(grid):
            grid = grid(bound_args)
        size = len(grid)
        stream = current_stream(device)
        compiled.run(grid[0], grid[1] if size > 1 else 1, grid[2] if size > 2 else 1, stream, compiled.function,
                     compiled.packed_metadata, compiled.launch_metadata(grid, stream, *non_constexpr_vals),
                     kernel.CompiledKernel.launch_enter_hook, kernel.CompiledKernel.launch_exit_hook,
                     *non_constexpr_vals)
        return compiled

    return launch


__all__ = ["INTERPRET", "jit", "tl", "tldevice", "triton"]
