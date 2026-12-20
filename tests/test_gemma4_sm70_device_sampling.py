"""Gemma 4 SM70 device sampling: which streams draw on the device, the OP_BATCH frame every rank parses, the rows and
positions each draw uses, and how rank 0 hands the drawn tokens to their streams. CPU; the draw against the host
sampler runs under the Triton interpreter (TRITON_INTERPRET=1), the rest without it."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tensorfold.cuda import device_sampling as ds  # noqa: E402
from tensorfold.engine.exact_sampling import Sampling  # noqa: E402
from tensorfold.families.gemma4.sm70 import engine as E  # noqa: E402
from tensorfold.families.gemma4.sm70.graphs import MODE_ROUND  # noqa: E402
from tensorfold.families.gemma4.sm70.ops import OP_BATCH  # noqa: E402

VOCAB = 262144
GEMMA_DEFAULT = Sampling(7, temperature=1.0, top_k=64, top_p=0.95)      # the checkpoint's generation_config


def test_host_weight_sum_is_the_order_the_device_top_k_replays():
    """The native top-k draw (``sm70/topk_draw.cu``, merge_draw) replays ``choose_rows``' ``probs.sum(axis=-1)`` as
    NumPy's pairwise float64 add.reduce of at most KMAX terms (below eight: one sequential sum; else eight strided
    accumulators, then the tail). NumPy is not pinned, so the installed one must still reduce in that order (the GPU
    draw tests are not sensitive to the last bit of the sum). Rows mix magnitudes, so a sequential sum differs in most of them."""
    np = pytest.importorskip("numpy")

    def pairwise(row):
        n, total = len(row), 0.0
        if n < 8:
            for x in row:
                total += x
            return total
        r, whole = list(row[:8]), n - n % 8
        for i in range(8, whole, 8):
            for j in range(8):
                r[j] += row[i + j]
        total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        for i in range(whole, n):
            total += row[i]
        return total

    rng = np.random.default_rng(5)
    for k in range(1, ds.KMAX + 1):
        values = -np.sort(np.abs(rng.standard_normal((3, k))) * rng.choice([0.01, 1.0, 30.0], (3, 1)), axis=-1)
        weights = np.exp(values - values[:, :1])
        total = weights.sum(axis=-1, keepdims=True)
        assert [pairwise(list(row)) for row in weights] == total[:, 0].tolist()


def test_draw_records_route_each_policy():
    assert E.draw_record(GEMMA_DEFAULT, VOCAB) == [E.DRAW_TOP_K, *ds.top_k_words(GEMMA_DEFAULT, VOCAB)]
    keyed = Sampling(7, temperature=0.7, top_k=0, top_p=0.9)
    assert E.draw_record(keyed, VOCAB) == [E.DRAW_KEYED, *ds.row_words(keyed)]
    assert E.draw_record(Sampling(7, temperature=1.0, top_k=ds.KMAX + 1), VOCAB) is None     # the host samples
    for record in (E.draw_record(GEMMA_DEFAULT, VOCAB), E.draw_record(keyed, VOCAB)):
        assert len(record) == E.DRAW_RECORD - 1                                            # + the segment


def stream(sid, sampling, *, constraint=None, history=None, probabilities=None, forced=None, out=(5,)):
    s = SimpleNamespace(sid=sid, sampling=sampling, constraint=constraint, history=history, probabilities=probabilities,
                        forced=forced, out=list(out), prompt=list(range(10)), slot=sid, done=False, count=100,
                        stop_eos=False, drafts=True, counted=lambda n: None, acceptance=E.ACCEPT_PRIOR,
                        lookup=None, copied=E.LOOKUP_PRIOR, proposal=(None, []), staged=[], anchor=None)
    s.greedy = s.sampling is None or s.sampling.temperature <= 0 or s.forced is not None
    s.full = not (s.greedy and s.constraint is None and s.history is None and s.probabilities is None)
    s.draw = None
    if s.full and not s.greedy and s.history is None and s.probabilities is None:
        s.draw = E.draw_record(s.sampling, VOCAB)
    return s


class Recorder:
    """Rank 0's engine for ``_launch``: every frame goes through the followers' parser (``_run``)."""

    def __init__(self):
        self.streams, self.block, self.batches = 8, 3, []

    def announce(self, op, a=0, b=0, c=0, d=0, ids=()):
        assert op == OP_BATCH
        return E.Gemma4SM70Engine._run(self, op, a, b, c, d, list(ids))

    marks = [0.0] * 3

    def _batch(self, mode, count, entries, full, drawn=(), proposals=None):
        self.batches.append((mode, count, entries, full, drawn))
        return None, None, None, False, None


def test_launch_frame_carries_host_rows_and_device_records_in_draw_order():
    d = object.__new__(E.Decoder)
    d.depth_keys, d.decide_ms, d.lookup_buckets = {}, 0.0, frozenset()
    d.draft_counts = {"lookup_rounds": 0, "lookup_tokens": 0, "lookup_breaks": 0}
    d.e, d.inflight = Recorder(), []
    d.events, d.flip = [[SimpleNamespace(record=lambda: None)] * 3] * 2, 0
    d._mode = lambda count: MODE_ROUND
    keyed = Sampling(9, temperature=0.5, top_k=0, top_p=0.9)
    group = [stream(0, GEMMA_DEFAULT), stream(1, None), stream(2, keyed),
             stream(3, GEMMA_DEFAULT, history=object()), stream(4, Sampling(1, temperature=1.0, top_k=500))]
    group[3].drafts = False                                     # penalties: a serial group of its own
    d._launch(group, {})
    (mode, count, entries, full, drawn), (_, _, _, serial_full, serial_drawn) = d.e.batches
    assert mode == MODE_ROUND and [e[0] for e in entries] == [0, 1, 2, 4]
    assert entries[0] == (0, len(group[0].prompt), 5)          # the anchor's position and token
    # top_k 500 > KMAX (segment 3) and the penalty stream keep host rows; device records: keyed first, then top-k
    assert full == [3] and drawn == [(2, E.DRAW_KEYED, ds.row_words(keyed)),
                                     (0, E.DRAW_TOP_K, ds.top_k_words(GEMMA_DEFAULT, VOCAB))]
    assert serial_full == [0] and serial_drawn == []
    assert [g[5] for g in d.inflight] == [[2, 0], []]


def checks_packet(rows, bad=()):
    packet = torch.zeros((1, rows, 3))
    packet[0, :, 0] = 1.0
    for r in bad:
        packet[0, r, 2] = 1.0
    return packet


def test_collect_hands_device_draws_to_their_streams_and_fails_a_bad_row_alone():
    n, bucket = 3, 4
    d = object.__new__(E.Decoder)
    d.depth_keys, d.decide_ms, d.lookup_buckets = {}, 0.0, frozenset()
    d.draft_counts = {"lookup_rounds": 0, "lookup_tokens": 0, "lookup_breaks": 0}
    d.e = SimpleNamespace(block=n, round_rows={bucket: n}, marks=[0.0] * 3)
    d.round_ms, d.costs, d.tokens_per_round, d.eos, d.trace = 1.0, {(MODE_ROUND, bucket): 1.0}, {n: 2.0}, (), {}
    d.verify_rounds_by_active, d.accepted_by_active = [0] * 5, [[]] + [[0] * n for _ in range(4)]
    group = [stream(0, GEMMA_DEFAULT), stream(1, None), stream(2, GEMMA_DEFAULT)]
    d.streams = {s.sid: s for s in group}
    proposals = torch.tensor([10, 11, 20, 21, 30, 31, 0, 0])            # 2 per segment
    compact = torch.zeros((1, bucket * n, 3))
    compact[0, :, 0] = 1.0
    compact[0, 3:6, 1] = torch.tensor([20.0, 21.0, 22.0])               # the greedy stream accepts both proposals
    tokens = torch.tensor([10, 99, 98, 30, 31, 32])                     # segments 0 then 2 (draw order)
    draws = (tokens, checks_packet(6, bad=(4,)))                        # a NaN in stream 2's second row
    entries = [(s.slot, 12, 5) for s in group]
    event = SimpleNamespace(synchronize=lambda: None, elapsed_time=lambda done: 1.0)
    d.inflight = [(MODE_ROUND, bucket, group, entries, [], [0, 2], (compact, proposals, None, False, draws, None), 0.0,
                   (event, event), [0.0] * 3)]
    decided = dict((s.sid, chosen) for s, chosen in d._collect())
    assert decided[0] == [10, 99]                   # proposal 10 kept, 99 replaces 11
    assert decided[1] == [20, 21, 22]
    assert decided[2] is None and isinstance(group[2].error, ValueError)
    # one DFlash round of width 3: stream 0 kept one draft, stream 1 both; the failed stream is not counted
    assert d.verify_rounds_by_active == [0, 0, 0, 1, 0] and d.accepted_by_active[3] == [0, 1, 1]


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET", "0") != "1", reason="Triton interpreter required")
def test_draws_use_each_segments_rows_and_positions(monkeypatch):
    """``_draw`` on rank 0 of one simulated rank (complete rows): mixed keyed and top-k segments of a DFlash shape
    against the host sampler on the same rows and positions."""
    sys.path.insert(0, str(Path(__file__).parent / "cuda" / "deepseek_v41"))
    from v41_interpreter import install
    install()
    from tensorfold.cuda import sampling as host
    from tensorfold.cuda.tp_rows import compact_packet

    n, bucket, vocab = 3, 4, 256
    g = torch.Generator().manual_seed(3)
    local = (torch.randn((bucket * n, vocab), generator=g) * 2).contiguous()
    engine = object.__new__(E.Gemma4SM70Engine)
    engine.vocab, engine.rank = vocab, 0
    engine.sampler = ds.DeviceSampler(None, rank=0, world=1, shard=vocab, device="cpu")
    shape = SimpleNamespace(n=n, gather_all=False, local=local)
    compact = compact_packet(local, 0)[None]
    keyed = Sampling(5, temperature=0.5, top_k=0, top_p=0.9)
    policies = {0: GEMMA_DEFAULT, 2: keyed, 3: Sampling(6, temperature=1.3, top_k=3, top_p=0.5)}
    entries = [(g, 40 + 9 * g, 1) for g in range(bucket)]
    drawn = sorted(([g, *E.draw_record(s, vocab)] for g, s in policies.items()), key=lambda r: r[1])
    drawn = [(r[0], r[1], r[2:]) for r in drawn]
    tokens, checks, index = engine._draw(shape, compact, drawn, [e[1] for e in entries])
    check = host.validate_policy
    monkeypatch.setattr(host, "validate_rows", lambda logits, positions, sampling: check(positions, sampling))
    want = []
    for g, _, _ in drawn:
        want += host.sample_rows(local[g * n:(g + 1) * n], [entries[g][1] + 1 + r for r in range(n)], policies[g])
    assert tokens.tolist() == want
    assert checks.shape == (1, len(drawn) * n, 3)
    assert index.tolist() == [g * n + r for g, _, _ in drawn for r in range(n)]
    # a run-ahead round's draws take the segments' starts as a device tensor: the same positions, the same draws
    again, _, _ = engine._draw(shape, compact, drawn, torch.tensor([e[1] for e in entries]))
    assert again.tolist() == want


class ChainGrammar:
    """A reply grammar over a verify chain: keeps the anchor and the first proposal (the second is no path's token)
    and constrains row 1 to ``allowed`` (``Constraint.window``/``mask`` contract)."""

    def __init__(self, allowed):
        self.allowed, self.windows, self.advanced = allowed, [], []

    def window(self, tokens, parents):
        self.windows.append((list(tokens), list(parents)))
        return SimpleNamespace(tokens=list(tokens[:2]), parents=[-1, 0], rows=[1])

    def mask(self, logits, window):
        keep = logits[1, self.allowed].clone()
        logits[1].fill_(float("-inf"))
        logits[1, self.allowed] = keep
        return logits

    def advance(self, tokens):
        self.advanced.extend(tokens)

    def idle(self):
        return False


def test_collect_verifies_a_grammar_stream_on_its_masked_path(monkeypatch):
    """A grammar stream drafts: its chain is cut where the grammar loses it, each kept row is sampled under its
    path's mask (the serial masked choice), and the complete rows themselves stay the target's scores."""
    from tensorfold.cuda import sampling

    def greedy_rows(logits, positions, policy):         # the host sampler's greedy rule, on CPU rows
        assert policy is None and len(positions) == logits.shape[0] and positions[0] == 13
        return logits.argmax(-1).tolist()

    monkeypatch.setattr(sampling, "sample_rows", greedy_rows)
    n, bucket, width = 3, 1, 16
    d = object.__new__(E.Decoder)
    d.depth_keys, d.decide_ms, d.lookup_buckets = {}, 0.0, frozenset()
    d.draft_counts = {"lookup_rounds": 0, "lookup_tokens": 0, "lookup_breaks": 0}
    d.e = SimpleNamespace(block=n, round_rows={bucket: n}, marks=[0.0] * 3)
    d.round_ms, d.costs, d.tokens_per_round, d.eos, d.trace = 1.0, {(MODE_ROUND, bucket): 1.0}, {n: 2.0}, (), {}
    d.verify_rounds_by_active, d.accepted_by_active = [0] * 2, [[], [0] * n]
    grammar = ChainGrammar(allowed=7)
    s = stream(0, None, constraint=grammar)
    assert s.full and s.draw is None and E.Decoder._records([s]) == ([0], [])   # complete rows reach the host
    d.streams = {0: s}
    rows = torch.zeros((n, width))
    rows[0, 10] = 5.0                                   # row 0 picks proposal 10
    rows[1, 3], rows[1, 7] = 9.0, 1.0                   # unmasked row 1 would pick 3; the grammar allows only 7
    rows[2, 12] = 9.0                                   # beyond the kept chain: never read
    before = rows.clone()
    proposals = torch.tensor([10, 11])
    event = SimpleNamespace(synchronize=lambda: None, elapsed_time=lambda done: 1.0)
    d.inflight = [(MODE_ROUND, bucket, [s], [(0, 12, 5)], [0], [], (None, proposals, rows, True, None, None), 0.0,
                   (event, event), [0.0] * 3)]
    decided = d._collect()
    assert decided == [(s, [10, 7])]
    assert grammar.windows == [([5, 10, 11], [-1, 0, 1])] and grammar.advanced == [10, 7]
    assert torch.equal(rows, before)                    # masked on a copy
    assert d.accepted_by_active[1] == [0, 1, 0]         # one leading draft kept


class IdleGrammar:
    """A grammar not yet constraining (thinking): idle; a chain reaching it constrains its rows from ``first`` on."""

    def __init__(self, idle=True, first=None):
        self.is_idle, self.first, self.windows = idle, first, []

    def idle(self):
        return self.is_idle

    def window(self, tokens, parents):
        self.windows.append((list(tokens), list(parents)))
        rows = [] if self.first is None else list(range(self.first, len(tokens)))
        return SimpleNamespace(tokens=list(tokens), parents=list(parents), rows=rows)

    def advance(self, tokens):
        pass


def test_an_idle_grammar_stream_is_decided_on_the_device_until_its_grammar_constrains():
    """While a stream's grammar is idle its rows are unconstrained: it draws on the device (sampled) or takes the
    compact greedy choice like a stream without a grammar; an active grammar takes complete rows. No grammar stream
    runs ahead (a chosen token may activate it). A device-decided chain stops at the first row the grammar then
    constrains: that row's token needed the mask."""
    idle = stream(0, GEMMA_DEFAULT, constraint=IdleGrammar())
    active = stream(1, GEMMA_DEFAULT, constraint=IdleGrammar(False))
    greedy_idle, greedy_active = stream(2, None, constraint=IdleGrammar()), stream(3, None, constraint=IdleGrammar(False))
    assert E.Decoder._records([idle, active, greedy_idle, greedy_active]) == (
        [1, 3], [[0, E.DRAW_TOP_K, *ds.top_k_words(GEMMA_DEFAULT, VOCAB)]])
    n, bucket = 3, 1
    d = object.__new__(E.Decoder)
    d.depth_keys, d.decide_ms, d.lookup_buckets = {}, 0.0, frozenset()
    d.draft_counts = {"lookup_rounds": 0, "lookup_tokens": 0, "lookup_breaks": 0}
    d.e = SimpleNamespace(block=n, round_rows={bucket: n}, marks=[0.0] * 3, streams=1)
    d.streams, d.inflight = {0: idle}, [(MODE_ROUND, bucket, [idle], [(0, 12, 5)], [], [0], None)]
    d._mode = lambda drafting, commit=True: MODE_ROUND
    assert not d._can_run_ahead()
    d.round_ms, d.costs, d.tokens_per_round, d.eos, d.trace = 1.0, {(MODE_ROUND, bucket): 1.0}, {n: 2.0}, (), {}
    d.verify_rounds_by_active, d.accepted_by_active = [0] * 2, [[], [0] * n]
    event = SimpleNamespace(synchronize=lambda: None, elapsed_time=lambda done: 1.0)
    compact = torch.zeros((1, n, 3))
    compact[0, :, 0] = 1.0
    for first, want in ((None, [10, 11, 99]), (2, [10, 11]), (1, [10])):
        idle.constraint = IdleGrammar(first=first)
        draws = (torch.tensor([10, 11, 99]), checks_packet(3))
        d.inflight = [(MODE_ROUND, bucket, [idle], [(0, 12, 5)], [], [0],
                       (compact, torch.tensor([10, 11]), None, False, draws, None), 0.0, (event, event), [0.0] * 3)]
        assert d._collect() == [(idle, want)]                  # proposals 10, 11 accepted up to the stop
        assert idle.constraint.windows == [([5, 10, 11], [-1, 0, 1])]
