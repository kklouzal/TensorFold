"""Synthetic telemetry for UI testing and preview."""
import math
import time

from .telemetry import Sample
from .view import Node, View


def demo_view(tick: int = 0) -> View:
    now = time.monotonic()
    rates = [110 + 24 * math.sin(i / 6) + 7 * math.sin(i * 1.7) for i in range(tick, tick + 70)]
    sample = Sample(now, True, "ready", "Qwen · demo fixture", {"generation": 24000, "prompt": 72000,
                    "drafted": 30000, "accepted": 24400}, {"generation": "simulated live counter"},
                    running=3, waiting=1, memory=21.6 * 1024**3, cache=2.4 * 1024**3, peak=24.0 * 1024**3,
                    context=32768, kv_ratio=0.42, acceptance=0.813, ttft_mean=0.38)
    return View([
        Node("qwen", "http://127.0.0.1:8080", sample, {"generation": rates[-1], "prompt": 1482.0}, rates),
        Node("glm", "http://127.0.0.1:8081", Sample(now, phase="offline")),
        Node("spark", "http://192.0.2.10:8080", Sample(now, True, "warming")),
    ], demo=True, notice="DEMO MODE · simulated telemetry · no network requests")
