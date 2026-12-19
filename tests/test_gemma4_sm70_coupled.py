"""Gemma 4 SM70 coupled DFlash proposals (``coupled.coupled_packet``) against the host keyed Gumbel rule
(``exact_sampling.uniform``): keyed rows take the maximum of the temperature-scaled, row-centered score plus the
target sampler's noise at the row's position over this shard's global ids (within the tail cut); greedy rows keep
the plain maximum. CPU, under the Triton interpreter."""

import math
import os
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")


def reference(logits, seeds, inverse, positions, first, cut):
    from tensorfold.engine.exact_sampling import uniform
    out = []
    for row, seed, inv, pos in zip(logits, seeds, inverse, positions):
        ids = np.arange(first, first + row.size, dtype=np.int64)
        if inv <= 0:
            out.append((float(row.max()), first + int(row.argmax())))
            continue
        scaled = (row.astype(np.float64) - float(row.max())) * inv
        score = (scaled - np.log(-np.log(uniform(int(seed), int(pos), ids)))).astype(np.float32)
        score[scaled < cut] = -np.inf
        out.append((float(score.max()), first + int(score.argmax())))
    return out


def test_coupled_packet_is_the_keyed_gumbel_maximum_under_the_interpreter():
    if os.environ.get("TRITON_INTERPRET") != "1":       # Triton reads the switch at import: run in a fresh process
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", __file__, "-k", "interpreter"],
                                env={**os.environ, "TRITON_INTERPRET": "1"}, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        return
    from tensorfold.families.gemma4.sm70 import coupled
    rng = np.random.default_rng(3)
    V, first = 5000, 40000                               # more than one BLOCK; a shard that starts past id 0
    logits = (rng.standard_normal((4, V)) * 3).astype(np.float32)
    logits[2, 17] = logits[2, 4011] = 30.0               # a greedy tie: the lowest index
    seeds = np.array([7, -5, 9, 2 ** 62 + 11], dtype=np.int64)
    inverse = np.array([1.0, 1.0 / 0.7, 0.0, 1.0])
    positions = np.array([12, 13, 14, 1 << 20], dtype=np.int64)
    for cut in (-math.inf, math.log(0.01)):
        packet = coupled.coupled_packet(torch.from_numpy(logits), torch.from_numpy(seeds),
                                        torch.from_numpy(inverse), torch.from_numpy(positions), first, cut)
        want = reference(logits, seeds, inverse, positions, first, cut)
        assert [int(i) for i in packet[:, 1].tolist()] == [i for _, i in want]
        assert packet[:, 0].tolist() == pytest.approx([v for v, _ in want], rel=1e-6)
    assert int(packet[2, 1]) == first + 17
