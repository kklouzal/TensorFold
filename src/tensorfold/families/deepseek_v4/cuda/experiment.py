"""Temporary A/B switches of the decode-overhead campaign (TENSORFOLD_DS41_EXPERIMENT=hc,attn,route,dense,sums,draft): each
name turns one new kernel on. Removed with the losing paths before the campaign's branch is merged."""

import os

ON = frozenset(filter(None, os.environ.get("TENSORFOLD_DS41_EXPERIMENT", "").split(",")))
if ON - {"hc", "attn", "route", "dense", "sums", "draft"}:
    raise ValueError(f"unknown TENSORFOLD_DS41_EXPERIMENT names in {sorted(ON)}")
