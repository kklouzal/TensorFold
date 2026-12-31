"""Private exact SM70 greedy packet epilogue, with no tensor allocation."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def extension():
    from .provider import _native
    from .source_cache import load_extension

    prepared = _native()
    root = Path(__file__).parent
    sources = [root / "greedy_bindings.cpp", root / "greedy.cu"]
    header = root.parent / "kernels/tensor_contracts.cuh"
    flags = ["-O3", "--fmad=false"]
    return load_extension("tf_sm70_greedy_", sources, [header], seed=prepared.__name__.encode() + repr(flags).encode(),
                          cuda_flags=flags, source_root=root.parent)
