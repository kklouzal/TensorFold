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


def reference(logits, seeds, inverse, positions, cut, shards):
    """Per row: the whole row's keyed maximum (``shards`` [(first, width)] each cut below its own maximum)."""
    from tensorfold.engine.exact_sampling import uniform
    out = []
    for row, seed, inv, pos in zip(logits, seeds, inverse, positions):
        if inv <= 0:
            out.append(int(row.argmax()))
            continue
        wide = row.astype(np.float64)
        score = (wide * inv - np.log(-np.log(uniform(int(seed), int(pos), np.arange(row.size))))).astype(np.float32)
        for first, width in shards:
            part = slice(first, first + width)
            score[part][(wide[part] - wide[part].max()) * inv < cut] = -np.inf
        out.append(int(score.argmax()))
    return out


def test_coupled_packet_is_the_keyed_gumbel_maximum_under_the_interpreter():
    if os.environ.get("TRITON_INTERPRET") != "1":       # Triton reads the switch at import: run in a fresh process
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", __file__, "-k", "interpreter"],
                                env={**os.environ, "TRITON_INTERPRET": "1"}, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        return
    from tensorfold.families.gemma4.sm70 import coupled
    rng = np.random.default_rng(3)
    shards = [(0, 2500), (2500, 2500), (5000, 2500)]    # more than one BLOCK each; shard maxima differ by row
    logits = (rng.standard_normal((5, 7500)) * 3).astype(np.float32)
    logits[:, 2500:5000] += 4.0                          # the middle shard holds the row maxima
    logits[2, 17] = logits[2, 5011] = 30.0               # a greedy tie across shards: the lowest index
    logits[4] = 0.0                                      # a flat row: the noise alone decides
    seeds = np.array([7, -5, 9, 2 ** 62 + 11, 3], dtype=np.int64)
    inverse = np.array([1.0, 1.0 / 0.7, 0.0, 1.0, 1.0])
    positions = np.array([12, 13, 14, 1 << 20, 5], dtype=np.int64)
    args = [torch.from_numpy(x) for x in (seeds, inverse, positions)]
    for cut in (-math.inf, math.log(0.01)):
        packets = [coupled.coupled_packet(torch.from_numpy(np.ascontiguousarray(logits[:, f:f + w])), *args, f, cut)
                   for f, w in shards]
        stack = torch.stack(packets)                     # the round graph's all-gather: first rank of the maximum
        best = stack[:, :, 0].argmax(0)
        chosen = [int(stack[best[r], r, 1]) for r in range(len(seeds))]
        assert chosen == reference(logits, seeds, inverse, positions, cut, shards)
    assert chosen[2] == 17
