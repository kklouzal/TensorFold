"""``fork``: a second stream goes on from where the main one is.

A captured stream's next launch follows what the stream waited for and the stream's own last launch. If the main line
has joined that launch since, this edge orders nothing, but it lies beside the whole main line from one fork to the next.
In recorded decode rounds a launch between two forks began .93 us after the one before it had ended, in a graph that is a
single line .46 us after; NVIDIA describes a faster launch for graphs of a single line only.
"""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def extension():
    from providerone.cuda.build import load

    return load(name="p1_ds41_fork_v1", sources=[str(Path(__file__).with_suffix(".cpp"))], need=(7, 0), with_cuda=True,
                extra_cflags=["-O3"])


def fork(side, main):
    """``side`` waits for ``main``, the current stream. In a capture ``side``'s next launch then has no edge from a launch
    that ``main``'s last one follows anyway; the order of all launches is the same."""
    from providerone.families.deepseek_v4.cuda import ab    # experiment only: the other variants keep these edges

    side.wait_stream(main)
    if ab.on("edges") and torch.cuda.is_current_stream_capturing():
        extension().trim(side.cuda_stream, main.cuda_stream)
