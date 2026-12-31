"""Gemma 4 SM70 run-ahead staging (``graphs._advance`` through ``Shape.advance``) under the Triton CPU interpreter:
the device decision equals the host's acceptance and the staged tables equal the host's ``stage`` of that round.

Run: TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= pytest tests/test_gemma4_sm70_advance_interpret.py
"""

import itertools
import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET", "0") != "1",
                                reason="Triton interpreter (TRITON_INTERPRET=1) required")
torch = pytest.importorskip("torch")
pytest.importorskip("triton")

sys.path.insert(0, str(Path(__file__).parent / "cuda" / "deepseek_v41"))
from v41_interpreter import install  # interpreter harness fixes before any kernel runs

install()

from providerone.engine.draft_acceptance import accepted_prefix
from providerone.families.gemma4.sm70.graphs import Shape
from providerone.families.gemma4.sm70.target import Layout

MASK = 77


def shape(n, count, heads, slots, starts, anchors):
    s = object.__new__(Shape)
    s.n, s.count = n, count
    s.lay = staged(n, count, heads, slots, starts, anchors)
    s.scratch = torch.empty(n * count, dtype=torch.int64)
    return s


def staged(n, count, heads, slots, positions, anchors):
    lay = Layout("cpu", n, count, heads)
    ids = [MASK] * (n * count)
    ids[0::n] = anchors
    lay.stage(slots, positions, ids)
    lay.upload()
    return lay


def test_advance_decides_as_the_host_acceptance():
    """Every 3-row verify of a small alphabet: the greedy rule over two ranks' packets (ties: the first rank; NaN
    above every number), device draws replacing some rows (out of range draws embed 0)."""
    n = 3
    cases = list(itertools.product(range(3), repeat=2 * n - 1))[:32]        # the widest bucket of segments
    k = len(cases)
    tokens = torch.tensor([c[:n] for c in cases]).reshape(-1)
    proposals = torch.tensor([c[n:] for c in cases]).reshape(-1)
    compact = torch.zeros((2, k * n, 3))
    compact[0, :, 0], compact[1, :, 0] = 1.0, 1.0                          # a tie: the first rank's column wins
    compact[0, :, 1], compact[1, :, 1] = tokens.float(), 7.0

    def advance(drawn=None, vocab=0):
        s = shape(n, k, (2, 4), list(range(k)), [100] * k, [0] * k)
        starts, anchors = s.advance(k, compact, proposals, drawn, vocab)
        return (starts - 100).tolist(), anchors.tolist()
    counts, anchors = advance()
    for i, c in enumerate(cases):
        chosen = accepted_prefix(list(c[:n]), [9, *c[n:]], 99, ())
        assert (counts[i], anchors[i]) == (len(chosen), chosen[-1])
    compact[1, :, 0] = 2.0                                                 # the second rank holds every maximum
    assert advance() == ([1] * k, [7] * k)
    compact[0, :, 0] = float("nan")                                        # the first NaN wins, as torch's argmax
    assert advance() == (counts, anchors)
    compact[0, :, 0], compact[1, :, 0] = 1.0, float("nan")
    assert advance() == ([1] * k, [7] * k)
    compact[1, :, 0] = 0.0
    index = torch.tensor([0, 1, 2, 5])                                     # segment 0, and segment 1's last row
    drawn = torch.tensor([4, 5, -1, 10 ** 9])
    counts, anchors = advance((index, drawn), vocab=6)
    assert (counts[0], anchors[0]) == (1, 4)                               # 4 != the first proposal
    assert anchors[1] == accepted_prefix([0, 0, 0], [9, 0, 0], 99, ())[-1] == 0


@pytest.mark.parametrize("n,heads", [(3, (2, 4)), (1, (2,))])
def test_advance_stages_the_host_s_next_round(n, heads):
    """``Shape.advance`` writes the device tables the host's ``stage`` would write for the next round (positions
    moved on by each segment's accepted count, the decided anchor), the rest untouched."""
    count, k = 4, 3
    slots, starts = [5, 2, 9, 0], [40, 17, 300, 0]
    s = shape(n, count, heads, slots, starts, [11, 12, 13, 0])
    tokens = [[21, 22, 23], [31, 32, 33], [41, 42, 43]][:k]
    proposals = [[21, 22], [31, 99], [98, 42]] if n > 1 else None
    compact = torch.zeros((1, count * n, 3))
    compact[0, :k * n, 0] = 1.0
    compact[0, :k * n, 1] = torch.tensor([t for row in tokens for t in row[:n]], dtype=torch.float32)
    flat = None if proposals is None else torch.tensor([p for row in proposals for p in row] + [0] * (n - 1))
    new, anchors = s.advance(k, compact, flat)
    counts = [3, 2, 1] if n > 1 else [1, 1, 1]
    want = [a + c for a, c in zip(starts[:k], counts)]
    assert new.tolist() == want and anchors.tolist() == [tokens[g][counts[g] - 1] for g in range(k)]
    assert torch.equal(s.lay.dev, staged(n, count, heads, slots, want + starts[k:], anchors.tolist() + [0]).dev)


def test_advance_draws_serial_rows_of_fewer_streams():
    """Serial rows (n = 1, no proposals) of fewer streams than the shape's segments, two of them drawn out of order
    (an out of range draw embeds 0): each start moves on by one, the anchor is the row's token, the rest untouched."""
    count, k = 4, 3
    slots, starts = [5, 2, 9, 0], [40, 17, 300, 0]
    s = shape(1, count, (2, 4), slots, starts, [11, 12, 13, 0])
    compact = torch.zeros((2, count, 3))
    compact[0, :, 1] = torch.tensor([21.0, 31.0, 41.0, 51.0])
    compact[1, :, 0] = -1.0
    new, anchors = s.advance(k, compact, None, (torch.tensor([2, 0]), torch.tensor([8, 6])), vocab=8)
    assert new.tolist() == [41, 18, 301] and anchors.tolist() == [6, 31, 0]
    assert torch.equal(s.lay.dev, staged(1, count, (2, 4), slots, [41, 18, 301, 0], [6, 31, 0, 0]).dev)
