"""Nemotron-H on CUDA with identical serial and verify-window rows."""

DRAFTS = 3           # MTP drafts a round
CONFIDENCE = 0.2      # verify the drafts while their running head confidence stays at or above this
CONTEXT = 16384       # prompt plus reply tokens when --context is not given (snapshots copy whole caches)
