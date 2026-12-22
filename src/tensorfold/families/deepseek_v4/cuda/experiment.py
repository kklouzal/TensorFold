"""Temporary A/B switches of the decode-overhead campaign (TENSORFOLD_DS41_EXPERIMENT=hc,attn,query,route,dense,sums,draft,tokens,engram,experts): each
name turns one new kernel on (experts needs sums, tokens needs draft and the hierarchical all-reduce's topology). Removed with the losing paths before the campaign's branch is merged."""

import os

ON = frozenset(filter(None, os.environ.get("TENSORFOLD_DS41_EXPERIMENT", "").split(",")))
if ON - {"hc", "attn", "query", "route", "dense", "sums", "draft", "tokens", "engram", "experts"}:
    raise ValueError(f"unknown TENSORFOLD_DS41_EXPERIMENT names in {sorted(ON)}")
