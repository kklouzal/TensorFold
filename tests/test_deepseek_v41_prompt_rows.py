"""Which prompt rows DeepSeek-V4.1's decoder layers run (``target.prompt_rows``), against the reads of each layer."""
import random

import numpy as np
import pytest

LAYERS, WINDOW = 40, 128


def _model():
    from tensorfold.families.deepseek_v4.cuda import target
    return target


class _Rings:
    """What is exact after each chunk: per layer, the positions whose window row holds the full forward's value. A row's
    output is exact when its input and those of the 127 rows before it are; the chunk's rows and the ring's are read."""

    def __init__(self, positions):
        self.exact = np.zeros((LAYERS, positions), bool)

    def run(self, start, stop, after, target):
        rows = target.prompt_rows(stop - start, after, LAYERS)
        inputs = np.ones(stop - start, bool)                 # of the rows still running
        keys = 0
        for i, left in enumerate(rows):
            if left < len(inputs):
                keys = len(inputs) if i == target.DECODER_FIRST else keys
                assert i in target.DECODER_TRIMS and (i > target.DECODER_FIRST or inputs.all())
                inputs = inputs[len(inputs) - left:]
            if not left:
                return None
            if after is not None and i in target.DECODER_TRIMS:
                floor = target.window_from(i, stop, left, after, LAYERS)
                assert 0 <= floor <= stop - left
            elif i < target.DECODER_FIRST:
                floor = 0
            first = stop - left
            known = np.concatenate([self.exact[i, :first], inputs])
            read = known.copy()
            read[:floor] = True                              # masked keys are not read ...
            missing = np.cumsum(np.concatenate([[0], ~read]))
            at = np.arange(first, stop)
            whole = missing[at + 1] == missing[np.maximum(at + 1 - WINDOW, 0)]
            whole &= (np.maximum(at + 1 - WINDOW, 0) >= floor)     # ... and a window without them is incomplete
            self.exact[i, :] = False                         # the ring keeps the last 128 positions
            self.exact[i, max(0, stop - WINDOW):stop] = known[max(0, stop - WINDOW):stop]
            if i in (37, 38, 39):
                self.taps = {**getattr(self, "taps", {}), i: (first, inputs.copy())}
            inputs = inputs & whole
        return inputs                                        # exact outputs of the last layer


def _check(chunks, points, resume=0):
    """``chunks``: their ends; ``points``: the ends among them whose state must serve."""
    target = _model()
    rings = _Rings(chunks[-1] + 1)
    rings.exact[:, max(0, resume - WINDOW):resume] = True    # a resume restores whole rings
    start = resume
    for stop in chunks:
        after = next(p for p in points if p >= stop) - stop
        out = rings.run(start, stop, after if stop - start > 64 else None, target)
        if not after:
            assert out is not None and out[-1]
            assert rings.exact[:, max(0, stop - WINDOW, 0):stop].all()
            for first, inputs in rings.taps.values():        # the drafter's rows of this chunk
                tapped = inputs[max(0, max(start, stop - WINDOW) - first):]
                assert tapped.all() and len(tapped) == min(stop - start, WINDOW)
        start = stop


@pytest.mark.parametrize("n", [1, 5, 64, 65, 200, 700, 1100, 2541, 2600, 2700, 8192])
def test_one_chunk_leaves_the_states_of_a_full_forward(n):
    _check([n], [n])


def test_chunks_leave_the_states_of_a_full_forward_wherever_one_is_needed():
    rng = random.Random(5)
    for _ in range(60):
        chunks, points, at = [], [], rng.choice([0, 0, 1, 100, 5000])
        resume = at
        for _ in range(rng.randint(1, 4)):                   # points, with chunk caps before some of them
            for _ in range(rng.choice([0, 0, 1, 2])):
                at += rng.choice([2048, 8192])
                chunks.append(at)
            at += rng.choice([rng.randint(1, 64), rng.randint(65, 600), rng.randint(601, 3000), 8192])
            chunks.append(at)
            points.append(at)
        _check(chunks, points, resume)


def test_the_rows_of_each_layer_and_unit():
    target = _model()
    rows = lambda *a: target.prompt_rows(*a, LAYERS)
    assert rows(8192, None) == [8192] * LAYERS
    assert rows(8192, 0) == [8192] * 20 + [2541] * 4 + [2033] * 4 + [1525] * 4 + [1017] * 4 + [509] * 4
    assert rows(8192, 2541) == [8192] * 20 + [0] * 20                    # the next chunks run all that is needed
    assert rows(8192, 2540) == [8192] * 20 + [128] * 4 + [0] * 16        # at least TRIM_MIN rows
    assert rows(600, 0) == [600] * 40 and rows(700, 0) == [700] * 36 + [509] * 4
    units = target.unit_rows(8192, 8192, 2 * LAYERS)
    assert units == [8192] * 41 + [0] * 39                               # layer 20 still stores its compressed KV
    assert target.unit_rows(8192, 0, 2 * LAYERS)[38:44] == [8192] * 3 + [2541] * 3


def test_unit_costs_follow_the_rows_of_each_unit():
    from tensorfold.families.deepseek_v4.cuda.schedule import ChunkCosts
    costs = ChunkCosts(100, [1.0, 1.0, 1.0])
    costs.add([8192, 2048, 0], [80.0, 20.0, 0.01])
    assert costs.predict([8192, 2048, 0]) == [80.0, 20.0, 0.0]
    assert costs.predict([8192, 4096, 100]) == [80.0, 40.0, 1.0]


def test_a_chunk_ends_with_its_last_unit_that_has_rows():
    from types import SimpleNamespace

    from tensorfold.families.deepseek_v4.cuda.engine import Decoder
    from tensorfold.families.deepseek_v4.cuda.schedule import ChunkCosts, PromptTurns
    d = object.__new__(Decoder)
    d.e, d.streams, d.turns = SimpleNamespace(units=8), {}, PromptTurns()
    d.costs = ChunkCosts(100, [25.0] * 8)
    s = SimpleNamespace(background=False)
    rows = [100] * 3 + [0] * 5
    assert d._stop(s, rows, 0, []) == 8                                  # one group (75 ms) and nothing after it
    assert d._stop(s, [100] * 4 + [0] * 4, 0, []) == 2 and d._stop(s, [100] * 4 + [0] * 4, 2, []) == 8
