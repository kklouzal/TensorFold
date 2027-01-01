"""Which prompt rows DeepSeek-V4.1's decoder layers run (``target.prompt_rows``), against the reads of each layer: with the
rows that a layer reads (EXACT) the states of a full forward, with fewer only rows that are there."""
import random
from types import SimpleNamespace

import numpy as np
import pytest

LAYERS, WINDOW = 40, 128
EXACT = 127, 2541                                            # rows a layer more, rows at most


def _model():
    from providerone.families.deepseek_v4.cuda import target
    return target


def _halo(monkeypatch, step, most):
    monkeypatch.setattr(_model(), "_needed", lambda layer, layers: min(WINDOW + step * (layers - 1 - layer), most))


@pytest.fixture
def exact(monkeypatch):
    _halo(monkeypatch, *EXACT)


class _Rings:
    """What is exact after each chunk: per layer, the positions whose window row holds the full forward's value. A row's
    output is exact when its input and those of the 127 rows before it are; the chunk's rows and the ring's are read."""

    def __init__(self, positions):
        self.exact = np.zeros((LAYERS, positions), bool)

    def run(self, start, stop, after, gap, target):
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
                floor = target.window_from(i, stop, left, after, LAYERS) if gap or left < stop - start else 0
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
        out = rings.run(start, stop, after if stop - start > 64 else None, start not in (resume, *points), target)
        if not after:
            assert out is not None and out[-1]
            assert rings.exact[:, max(0, stop - WINDOW, 0):stop].all()
            for first, inputs in rings.taps.values():        # the drafter's rows of this chunk
                tapped = inputs[max(0, max(start, stop - WINDOW) - first):]
                assert tapped.all() and len(tapped) == min(stop - start, WINDOW)
        start = stop


@pytest.mark.parametrize("n", [1, 5, 64, 65, 200, 700, 1100, 2541, 2600, 2700, 8192])
def test_one_chunk_leaves_the_states_of_a_full_forward(n, exact):
    _check([n], [n])


def test_chunks_leave_the_states_of_a_full_forward_wherever_one_is_needed(exact):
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


PRIME = 1021            # exact integers in FP16, FP32 and every product below: one wrong row changes what reads it


class _Forward:
    """``Target.begin`` / ``layers`` / ``end`` over integer stand-ins for the kernels. Attention reads the 128 window rows
    up to each row, from the chunk and from a ring that holds what the chunks before left there, as the kernels do; a ring
    row left out before (another position's, or no value at all) must be masked."""

    def __init__(self, monkeypatch):
        import torch

        from providerone.families.deepseek_v4.cuda.kernels import band, mhc, mhc_fused
        T = _model()
        g = torch.Generator().manual_seed(3)
        draw = lambda *shape: torch.randint(1, PRIME, shape, generator=g)
        ints = lambda x: x.long()

        def mixes(hidden, fn, scale, base):
            s = ints(hidden).sum(-1) * fn % PRIME
            return s * scale % PRIME, (s + base) % PRIME, (s * 3 + 1) % PRIME

        def collapse(hidden, pre, norm):
            return (ints(hidden) * ints(pre)[..., None]).sum(1) * norm % PRIME

        def transition(hidden, y, post, comb, pre, norm, fn=None, scale=None, base=None):
            hidden.copy_((ints(hidden) + y[:, None] * post[..., None] + comb[..., None]) % PRIME)
            return collapse(hidden, pre, norm), None if fn is None else mixes(hidden, fn, scale, base)

        def draft_tap(hidden, rows, out):
            return out.copy_(ints(hidden).index_select(0, rows).sum(1) % PRIME)

        monkeypatch.setattr(mhc, "hc_mixes", mixes)
        monkeypatch.setattr(mhc, "collapse_hc", collapse)
        monkeypatch.setattr(mhc_fused, "hc_transition", transition)
        monkeypatch.setattr(band, "draft_tap", draft_tap)
        monkeypatch.setattr(T, "SP_MIN", 1 << 30)                # one rank holds every row
        self.t = t = object.__new__(T.Target)
        params = ("attn_fn", "attn_scale", "attn_base", "ffn_fn", "ffn_scale", "ffn_base")
        t.w = SimpleNamespace(norm=5, head=None, layers=[SimpleNamespace(
            index=i, engram_wkv=None, ratio=0, owns_kv=i == T.DECODER_FIRST, attn_norm=i + 2, ffn_norm=i + 3,
            hc=dict(zip(params, draw(6).tolist(), strict=True))) for i in range(LAYERS)])
        t.g = SimpleNamespace(hidden=2, hc=4)
        t.device, t.native_hc, t.rotor_cache, t.engram_trace = torch.device("cpu"), False, None, None
        t.compressed_rope = t.window_rope = None

        class Hashes:
            def __call__(self, *_):
                return None

            def commit_all(self, *_):
                pass

        table = draw(1000, 2)
        t.hash_state, t.hc_pre0 = Hashes(), draw(1, 4).float()
        t.embed = lambda ids, transition: table[ids]
        t._linear = lambda rows, head: rows
        t.moe = lambda ly, x, *_: (x * 7 + ly.index) % PRIME
        t._store_kv = lambda ly, x, step, *_: self.stored.extend(zip(step.positions.tolist(), x.tolist(), strict=True))
        weights = draw(LAYERS, WINDOW)
        self.rings, self.stored = torch.zeros(LAYERS, WINDOW, 2, dtype=torch.long), []
        self.held = torch.full((LAYERS, WINDOW), -1)             # the position of each ring row

        def attention(ly, x, step, table, shared, shard):
            i, first = ly.index, int(step.positions[0])
            assert step.positions.tolist() == list(range(first, first + len(x)))
            if ly.owns_kv and not step.kv_stored:
                t._store_kv(ly, x, step)
            before = torch.arange(first - WINDOW + 1, first)
            rows = torch.cat([self.rings[i, before % WINDOW], x])
            read = before >= max(0, step.window_from)
            assert torch.equal(self.held[i, before % WINDOW][read], before[read])
            rows[:WINDOW - 1][~read] = 0                         # masked keys
            tail = step.positions[-WINDOW:]
            self.rings[i, tail % WINDOW], self.held[i, tail % WINDOW] = x[-WINDOW:], tail
            return (x * 11 + rows.unfold(0, WINDOW, 1) @ weights[i]) % PRIME

        t.attention = attention

    def run(self, ids, chunks, points, cuts=()):
        """The state at each of ``points``: the last row's logits, the rings and the drafter's taps of the 128 positions
        before the prompt's end. ``points`` None: every row runs every layer, and the state is read at every chunk's end."""
        import torch

        T, t, start, states, taps = _model(), self.t, 0, {}, []
        for stop in chunks:
            rows = stop - start
            after = None if points is None or rows <= 64 else next(p for p in points if p >= stop) - stop
            gap = points is not None and start not in (0, *points)
            step = T.Step(ids=ids[start:stop], positions=torch.arange(start, stop), valid=torch.ones(rows, dtype=torch.bool),
                          token_req=torch.zeros(rows, dtype=torch.int32), qsl=torch.tensor([0, rows], dtype=torch.int32),
                          qsl_cpu=[0, rows], num_reqs=1, req_slot=torch.zeros(9, dtype=torch.int32), decode_index=None,
                          block_table=torch.zeros(1, 1, dtype=torch.int32),
                          prefill=[(0, 0, rows, stop - 1)] if rows > T.DECODE_MAX else [], gap=gap)
            st = t.begin(step, after)
            tapped = torch.arange(min(rows, max(0, chunks[-1] - WINDOW - start)), rows)
            out = torch.zeros((len(tapped), 6), dtype=torch.float16)
            for cut in (*cuts, t.units):
                if len(tapped):
                    t.layers_with_draft_taps(st, cut, tapped, out)
                else:
                    t.layers(st, cut)
            taps.append(out)
            if points is None or stop in points:
                states[stop] = t.end(st, torch.tensor([rows - 1])), self.rings.clone()
            start = stop
        return states, torch.cat(taps), self.stored


CHUNKS = [
    ([3000], [3000], ()),
    ([700], [700], (40, 72, 73, 74)),                                   # the first rows left out: layer 36
    ([2048, 4096, 4100], [4100], (1, 40, 41, 47, 48, 49, 75)),          # two chunks before the last leave rows to it
    ([2048, 2700, 4748, 5400, 5440], [2700, 5440], (13, 56)),           # a kept point inside, a short last chunk
    ([1500, 1540, 2440, 2441], [1540, 2440, 2441], (66,)),
    ([4096, 6144, 6700], [6700], ()),                                   # the first ends after layer 20's compressed KV
]


@pytest.mark.parametrize("chunks, points, cuts", CHUNKS)
def test_the_layers_compute_what_a_full_forward_computes(monkeypatch, exact, chunks, points, cuts):
    import torch

    ids = torch.randint(0, 1000, (chunks[-1],), generator=torch.Generator().manual_seed(chunks[0]))
    full, full_taps, full_kv = _Forward(monkeypatch).run(ids, chunks, None)
    states, taps, kv = _Forward(monkeypatch).run(ids, chunks, points, cuts)
    assert kv == full_kv and len(kv) == chunks[-1]                      # every row's compressed KV
    assert torch.equal(taps, full_taps)
    assert list(states) == points
    for point, (logits, rings) in states.items():
        want, want_rings = full[point]
        assert torch.equal(logits, want) and torch.equal(rings, want_rings), point


@pytest.mark.parametrize("halo", [(127, 1024), (127, 640), (24, 2541)])
@pytest.mark.parametrize("chunks, points, cuts", [
    *CHUNKS, ([8192, 8192 + 700], [8192 + 700], ()), ([640, 1152, 1400], [640, 1400], ()), ([4096, 4096 + 64], [4096 + 64], ()),
    ([4096, 4096 + 1], [4096 + 1], ()), ([2048, 2048 + 150, 2048 + 150 + 30], [2048 + 150 + 30], ())])
def test_fewer_rows_read_only_rows_that_are_there(monkeypatch, halo, chunks, points, cuts):
    # (_Forward's attention refuses a ring row of another position, as a stale one would be.)
    import torch

    _halo(monkeypatch, *halo)
    ids = torch.randint(0, 1000, (chunks[-1],), generator=torch.Generator().manual_seed(chunks[0]))
    forward = _Forward(monkeypatch)
    states, taps, kv = forward.run(ids, chunks, points, cuts)
    assert len(kv) == chunks[-1] and len(taps) == WINDOW and list(states) == points     # every row's compressed KV
    assert (forward.held.sort(1).values == torch.arange(chunks[-1] - WINDOW, chunks[-1])).all()     # whole rings at the end


@pytest.mark.parametrize("halo", [(127, 1024), (127, 640), (24, 2541)])
def test_a_chunk_that_leaves_no_row_out_reads_the_whole_rings_behind_it(monkeypatch, halo):
    import torch

    _halo(monkeypatch, *halo)
    first = 190 if halo[0] < 127 else 600                    # no more than every layer runs
    chunks = [first, 2 * first, 2 * first + 90]
    assert _model().prompt_rows(first, 0, LAYERS) == [first] * LAYERS
    ids = torch.randint(0, 1000, (chunks[-1],), generator=torch.Generator().manual_seed(7))
    full, _, _ = _Forward(monkeypatch).run(ids, chunks, None)
    states, _, _ = _Forward(monkeypatch).run(ids, chunks, chunks)
    for point, (logits, rings) in states.items():
        assert torch.equal(logits, full[point][0]) and torch.equal(rings, full[point][1]), point


@pytest.mark.parametrize("after", [0, 1, 300, 8192])
def test_the_rows_that_the_server_runs_reach_the_next_state(after):
    rows = _model().prompt_rows(8192, after, LAYERS)
    assert rows[:20] == [8192] * 20 and rows == sorted(rows, reverse=True)
    assert all(r == 0 or r >= WINDOW for r in rows) and (after or rows[-1] >= WINDOW)
    assert all(r <= 2541 for r in rows[20:])
    assert _model()._needed(36, LAYERS) >= 127 + 64         # a chunk of up to 64 rows behind this one reads whole windows


def test_the_rows_of_each_layer_and_unit(exact):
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
    from providerone.families.deepseek_v4.cuda.schedule import ChunkCosts
    costs = ChunkCosts(100, [1.0, 1.0, 1.0])
    costs.add([8192, 2048, 0], [80.0, 20.0, 0.01])
    assert costs.predict([8192, 2048, 0]) == [80.0, 20.0, 0.0]
    assert costs.predict([8192, 4096, 100]) == [80.0, 40.0, 1.0]


def test_a_chunk_ends_with_its_last_unit_that_has_rows():
    from providerone.families.deepseek_v4.cuda.engine import Decoder
    from providerone.families.deepseek_v4.cuda.schedule import ChunkCosts, PromptTurns
    d = object.__new__(Decoder)
    d.e, d.streams, d.turns = SimpleNamespace(units=8), {}, PromptTurns()
    d.costs = ChunkCosts(100, [25.0] * 8)
    s = SimpleNamespace(background=False)
    rows = [100] * 3 + [0] * 5
    assert d._stop(s, rows, 0, []) == 8                                  # one group (75 ms) and nothing after it
    assert d._stop(s, [100] * 4 + [0] * 4, 0, []) == 2 and d._stop(s, [100] * 4 + [0] * 4, 2, []) == 8
