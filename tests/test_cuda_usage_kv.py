"""CUDA replies carry the engine's shared KV-pool reading in usage.kv."""
from tensorfold.cuda.http import usage_of


def test_usage_carries_kv_reading_only_when_reported():
    base = {"prompt_tokens": 10, "completion_tokens": 3, "cached_tokens": 8, "reasoning_tokens": 1}
    assert "kv" not in usage_of(base)
    kv = {"context_tokens": 13, "pool_tokens": 6400, "reserved_tokens": 64, "available_tokens": 6336,
          "max_request_tokens": 6336}
    usage = usage_of({**base, "kv": kv})
    assert usage["kv"] == kv and usage["total_tokens"] == 13
