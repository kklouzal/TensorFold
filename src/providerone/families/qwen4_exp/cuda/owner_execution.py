"""Execution-family names shared by preparation, profile scope and TP plans.

Availability means that the native owners and buffers were prepared at startup;
it is not hardware/quality/performance qualification. Production selection still
requires the content-verified profile evidence contract.
"""

from types import MappingProxyType

from providerone.cuda.sm70.paged_attention import (
    KERNEL_FAMILY as KERNEL_FAMILY, RN_KERNEL_FAMILY as RN_KERNEL_FAMILY,
    RN_GRAPH_FAMILY as RN_GRAPH_FAMILY,
)
from providerone.cuda.sm70.attention_backends import OWNER_FAMILY as ATEN_KERNEL_FAMILY
from providerone.cuda.sm70.flash_v100_artifact import FAMILY as FLASH_KERNEL_FAMILY

REFERENCE_KERNEL = "torch-reference"
UNCAPTURED = "uncaptured"
GRAPH_FAMILY = "owner-attention-v1"
FULL_COLLECTIVE = "tp8-allgather-v1"
HEAD_COLLECTIVE = "head4-allgather-v1"
NATIVE_FAMILIES = frozenset({KERNEL_FAMILY, RN_KERNEL_FAMILY, ATEN_KERNEL_FAMILY, FLASH_KERNEL_FAMILY})


def graph_family_for(kernel):
    if type(kernel) is not str or kernel not in NATIVE_FAMILIES:
        raise ValueError("unsupported native numerical family")
    if kernel in (ATEN_KERNEL_FAMILY, FLASH_KERNEL_FAMILY):
        raise ValueError('ATen/Flash owner tiles expose only the explicit uncaptured owner handoff')
    return RN_GRAPH_FAMILY if kernel == RN_KERNEL_FAMILY else GRAPH_FAMILY


FAMILY_FIELDS = frozenset({"kernel_family", "graph_family"})
REFERENCE = MappingProxyType({"kernel_family": REFERENCE_KERNEL, "graph_family": UNCAPTURED})


def row_buckets(rows, requested=None):
    """A bounded padded-operation policy shared by eager and captured native work."""
    if type(rows) is not int or rows < 1:
        raise ValueError("owner execution rows must be a positive admitted bound")
    if requested is None:
        return tuple(1 << power for power in range(rows.bit_length()) if 1 << power < rows) + (rows,)
    if (not isinstance(requested, (list, tuple)) or not requested
            or any(type(value) is not int or not 1 <= value <= rows for value in requested)
            or any(left >= right for left, right in zip(requested, requested[1:]))
            or requested[-1] != rows):
        raise ValueError("owner buckets must be distinct increasing rows covering the exact endpoint")
    return tuple(requested)
