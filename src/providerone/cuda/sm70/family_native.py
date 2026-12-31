"""Capture-safe fused FP16 family operations behind the shared family ABI.

Staged indexer entrypoints are internal owner-mediated operations. History,
State and Weights construct their writable stage/ring/pooled tensors in
separate allocations from position/status/live/origin and model norm/frequency
reads, then retain those storages through stream/graph completion. These
immutable ownership facts are established at construction, not re-proved on
every native launch; direct internal callers must preserve the same contract.

qsa_select512 consumes existing Float32 score rows and int32 causal
complete-group lengths. It returns ascending logical group IDs in caller-owned
[R,512] int32 output (short prefixes pad -1) and deterministic row status:
0 finite success, 1 nonfinite valid-prefix score, 2 invalid length. Caller must
check status after positive stream/graph completion BEFORE using IDs (or consume
it on the device stream before the IDs). Masked suffix values are ignored;
read/write spans must be disjoint and remain owned until completion. The captured
owned selector (qsa_select_owned) and eager decode-shaped rows past 4096 groups
(qsa_rows_long) run the same selection body over their score slabs; eager prompt
windows past 4096 groups call qsa_select512 on the Torch reference scores and
latch a nonzero row status into the State's kv_status word on the device.
"""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def extension():
    from .provider import _native
    from .source_cache import load_extension
    from .rotorquant_q4_tables import verify

    verify()
    prepared = _native()
    root = Path(__file__).parent
    sources = [root / "family_bindings.cpp", root / "family.cu"]
    headers = [root / "torch_reduce.cuh", root.parent / "kernels/tensor_contracts.cuh",
               root / "rotorquant_q4.cuh", root / "rotorquant_q4_tables.cuh", root / "qsa_select512.cuh",
               root / "paged_attention_descriptor.cuh"]
    return load_extension("tf_sm70_family_", sources, headers, seed=prepared.__name__.encode(),
                          cuda_flags=["-O3", "--fmad=false"])
