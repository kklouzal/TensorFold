"""Native device top-k draw kernels (topk_draw.cu), built once per source identity through providerone.cuda.build."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def extension():
    import torch

    from providerone.cuda.device_sampling import KMAX

    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("the device top-k draw kernels require an actual SM70 device")
    root = Path(__file__).parent
    # nvcc's default precise math (no --use_fast_math); every FP64 operation of the draw carries its rounding
    flags = ["-O3"]
    module = load_extension("tf_sm70_topk_draw_", [root / "topk_draw_bindings.cpp", root / "topk_draw.cu"], [],
                            seed=repr(flags).encode(), cuda_flags=flags)
    if module.kmax != KMAX:
        raise RuntimeError("native top-k draw width differs from device_sampling.KMAX")
    return module
