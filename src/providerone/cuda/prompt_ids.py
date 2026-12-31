"""Prompt token ids for the tensor-parallel engines (Gemma 4 SM70, DeepSeek V4.1): validated in C-level passes into
the int64 copy their prefix hashing and message points read (``PrefixOwner.prepare_prompt``)."""

from __future__ import annotations

import array
import operator

import numpy as np


def vocabulary_ids(prompt, vocab: int, compact=None):
    """``prompt`` as an int64 array when it is a nonempty list or tuple of Python ints (bools and numpy integers
    excluded) in ``[0, vocab)``, else None. C-level passes instead of a per-token Python loop (~35 -> ~21 ms at 510K
    tokens): an identity count of the element types, then the range of an int64 copy (values beyond int64 are out of
    range). The copy also serves the prompt's prefix hash and message points (``prepare_prompt``).

    ``compact``: the same tokens as one ``array('i')`` (``generate``'s ``prompt_ids``: the server's encoder made the
    list from it, so its elements are ints): only its range is checked, over its int32 view, and it is widened to
    int64 (~2 ms instead of ~25-35 ms at 600K tokens: no pass over the list, each of which holds the GIL)."""
    if not isinstance(prompt, (list, tuple)) or not prompt:
        return None
    if compact is not None:
        if type(compact) is not array.array or compact.typecode != "i" or len(compact) != len(prompt):
            raise ValueError("prompt_ids must be the prompt's own token ids as one array('i')")
        narrow = np.frombuffer(compact, dtype=np.int32)
        return narrow.astype(np.int64) if int(narrow.min()) >= 0 and int(narrow.max()) < vocab else None
    if operator.countOf(map(type, prompt), int) != len(prompt):
        return None
    try:
        values = np.frombuffer(array.array("q", prompt), dtype=np.int64)
    except OverflowError:
        return None
    return values if int(values.min()) >= 0 and int(values.max()) < vocab else None
