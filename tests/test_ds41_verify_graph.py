"""DSpark graph-owner boundaries, with independent target and head witnesses."""

import math
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tensorfold.families.deepseek_v4.cuda.dspark_graph import (
    FixedVerifyOwner, SpecShape, VerifyCommit, VerifyEntry, VerifyOutput, refuse_poisoned,
)
from tensorfold.families.deepseek_v4.cuda.graphs import SlotPages
from tensorfold.families.deepseek_v4.cuda.schedule import RoundCosts
from tests.cpu_sampling_fixture import effective_rows_on_cpu  # noqa: F401 - pytest fixture

# DSparkHead's host ring bookkeeping for decoder fakes (no rows held: short tails stay blocked).
_RING_HEAD = SimpleNamespace(note_rows=lambda *args: None, covers=lambda *args: False, masks=lambda *args: False)
_THREE = {"depth_for": lambda _count: 3, "tokens_for": lambda count: 4 * count}     # an owner of depth 3 throughout


def clean(compact):
    """A fake gathered packet plus every rank's clean status row (SpecShape appends it)."""
    return torch.cat((compact, torch.zeros((compact.shape[0], 1, 3))), 1)


def deferred(owner, announce):
    """DS41Engine's deferred-commit hooks for decoder fakes: the owner records a vector's counts (``decide``);
    ``settle_draft`` announces them as the acknowledged commit. Returns ``settle_draft``."""
    from tensorfold.families.deepseek_v4.cuda.engine import OP_DRAFT_COMMIT_BATCH

    owner.decided = owner.device_settled = None

    def decide(sequence, decisions):
        owner.decided = sequence, decisions

    def settle():
        if owner.decided is not None:
            (sequence, decisions), owner.decided = owner.decided, None
            announce(OP_DRAFT_COMMIT_BATCH, sequence, len(decisions), ids=[v for row in decisions for v in row])

    owner.decide = decide
    return settle


def owners(device):
    events = []
    slots, width, context = 6, 3, 16_384
    scratch = slots - 1
    pages = SlotPages(slots, width, device)
    owned = {0: [0, 1, 2], 2: [9, 10, 11], 3: [12]}
    for slot, row in owned.items():
        pages.set(slot, row)

    class Target:
        units = 80
        index_context = context
        c = SimpleNamespace(ll_max=16 * 5120)
        g = SimpleNamespace(hidden=2, head_dim=512)
        hash_state = SimpleNamespace(max_tokens=16, err=torch.zeros(1, dtype=torch.int32, device=device))
        c2 = {}
        pool = SimpleNamespace(owned=owned)
        w = SimpleNamespace(head=object())

        def begin(self, step):
            events.append(("begin", self.index_context, step.qsl_cpu))
            self.last, self.begin_ll_max = step, self.c.ll_max
            return step

        @staticmethod
        def layers_with_draft_taps(step, stop, tap_rows, out):
            assert stop == Target.units
            assert step.qsl.numel() == step.num_reqs + 1
            values = (step.ids + step.positions).half()
            out.copy_(values.index_select(0, tap_rows)[:, None].expand_as(out))

        @staticmethod
        def end(step, tap_rows):
            return torch.stack((step.ids, step.positions, step.ids + step.positions), 1).float()

        @staticmethod
        def embed(ids):
            return ids[:, None].half()

        @staticmethod
        def _linear(value, weight):
            assert weight is Target.w.head
            return value

    target = Target()
    target.device = device

    class Spec:
        def validate_step(self, owner, step):
            if owner is not target:
                raise ValueError("DSpark verify state belongs to another target")
            assert step.spec in (self, None)

        def commit(self, slots, counts):
            # A capture records the real commit kernels; reading device values there would synchronize the capture.
            if slots.device.type != "cuda" or not torch.cuda.is_current_stream_capturing():
                events.append(("commit", slots.tolist(), counts.tolist()))

    spec = Spec()
    spec.slots, spec.max_rows = scratch, 16
    spec._target = target

    class Head:
        ring = torch.full((slots, 3, 256, 512), -1, dtype=torch.float16, device=device)
        rotary = torch.full((slots, 256), -1, dtype=torch.int64, device=device)

        @staticmethod
        def draft(anchors, positions, owner, embed, project, *, depth, noise=None, out=None):
            events.append(("draft", depth))
            target.draft_ll_max = target.c.ll_max
            tokens = project(embed(anchors)).long() + torch.arange(1, depth + 1, device=device)
            return tokens if out is None else out.copy_(tokens)

        def insert_context(self, owners, out, pos, *, padding):
            slot, rows = padding
            destinations = torch.where(owners == slot, rows, pos % 256)
            self.ring[owners, 0, destinations, 0] = out[:, 0]
            self.rotary[owners, destinations] = pos

    def gather(packet, out):
        out.copy_(packet[None].expand_as(out))

    engine = SimpleNamespace(target=target, rank=0, world=8, streams=4, slots=slots, context=context,
                             slot_pages=pages, geometry=SimpleNamespace(bos=1, vocab=101),
                             comm=SimpleNamespace(all_gather=gather))
    return engine, Head(), spec, events


def inspect(shape, output, head, wanted_ids, wanted_positions):
    step = shape.step
    assert step.qsl.tolist() == list(range(0, shape.bucket * shape.rows + 1, shape.rows))
    assert step.ids.view(shape.bucket, shape.rows)[:len(wanted_ids)].tolist() == wanted_ids
    assert step.positions.view(shape.bucket, shape.rows)[:len(wanted_positions)].tolist() == wanted_positions
    assert step.valid.tolist() == [True] * (len(wanted_ids) * shape.rows) + [False] * (
        (shape.bucket - len(wanted_ids)) * shape.rows)
    assert (step.block_table[len(wanted_ids):] == -1).all()
    assert output.local_logits[:, 2].long().tolist() == (step.ids + step.positions).tolist()
    assert output.compact.shape == (8, shape.bucket * shape.rows + 1, 3)
    assert output.compact[:, -1].tolist() == [[0., 0., 0.]] * 8     # every rank's clean status row
    refuse_poisoned(output.compact)
    # An anchor at position zero ties columns 0 and 2, so the first wins.
    assert output.compact[0, :-1, 1].long().tolist() == [0 if p == 0 else 2 for p in step.positions.tolist()]
    n = len(wanted_ids) * shape.rows
    assert head.rotary[shape.scratch, n:n + shape.rows].tolist() == list(range(shape.rows))


def test_verify_frame_checked_prefix_commit_and_depth_zero():
    engine, head, spec, events = owners(torch.device("cpu"))
    shape = SpecShape(engine, head, spec, 4, 3, 8192)
    entries = [VerifyEntry(0, 65, 11, VerifyCommit(63, 4, 2)), VerifyEntry(2, 14, 31)]
    output = shape.run(entries)
    assert events == [("commit", [0, 5, 5, 5], [2, -1, -1, -1]), ("draft", 3),
                      ("begin", 8192, [0, 4, 8, 12, 16])]
    assert engine.target.index_context == engine.context
    # The frame's sums (drafter and target) select with the verify limit; the ordinary limit is back afterwards.
    from tensorfold.families.deepseek_v4.cuda.collectives import LL_MAX, VERIFY_LL_MAX
    assert engine.target.draft_ll_max == engine.target.begin_ll_max == VERIFY_LL_MAX == 11 * 5120
    assert engine.target.c.ll_max == LL_MAX == 16 * 5120
    assert shape.step.spec is spec and not shape.step.single_token_slots
    inspect(shape, output, head, [[11, 12, 13, 14], [31, 32, 33, 34]], [[65, 66, 67, 68], [14, 15, 16, 17]])
    assert shape.step.block_table[:2].tolist() == [[0, 1, 2], [9, 10, 11]]

    events.clear()
    serial = SpecShape(engine, head, spec, 4, 0, 8192)
    output = serial.run([VerifyEntry(2, 14, 31, VerifyCommit(14, 4, 0))])
    assert events == [("commit", [2, 5, 5, 5], [0, -1, -1, -1]), ("begin", 8192, [0, 1, 2, 3, 4])]
    assert serial.step.spec is None and serial.step.single_token_slots and output.drafts.shape == (4, 0)
    inspect(serial, output, head, [[31]], [[14]])


@pytest.mark.parametrize("depth", (1, 2, 3, 4, 5))
def test_fixed_shape_has_two_real_requests_and_one_pad(depth):
    from tensorfold.families.deepseek_v4.cuda.engine import MAX_TOKENS

    engine, head, spec, events = owners(torch.device("cpu"))
    engine.target.hash_state.max_tokens = MAX_TOKENS
    shape = SpecShape(engine, head, spec, 3, depth, engine.context)
    entries = (VerifyEntry(0, 65, 11), VerifyEntry(2, 14, 31))
    output = shape.run(entries)
    inspect(shape, output, head, [list(range(11, 12 + depth)), list(range(31, 32 + depth))],
            [list(range(65, 66 + depth)), list(range(14, 15 + depth))])
    assert output.drafts.shape == (3, depth)
    assert events[:2] == [("commit", [5, 5, 5], [-1, -1, -1]), ("draft", depth)]   # nothing pending: all skipped


def test_fixed_bucket_coverage_for_every_active_count():
    from tensorfold.families.deepseek_v4.cuda.graphs import DecodeGraphs, buckets, shape_keys

    graphs = DecodeGraphs.__new__(DecodeGraphs)
    graphs.sizes = buckets(32)
    capture_keys = set(shape_keys(32, 131_072))
    expected_buckets = [*range(1, 17), *([24] * 8), *([32] * 8)]
    for active, expected in enumerate(expected_buckets, 1):
        bucket = graphs.bucket(active)
        assert bucket == expected and (bucket, 131_072) in capture_keys


def test_verify_uses_the_installed_embedding_when_requested(monkeypatch):
    engine, head, spec, _ = owners(torch.device("cpu"))
    original = head.draft

    def draft(anchors, positions, owners, embed, project, *, depth, noise=None, out=None):
        assert embed is None
        return original(anchors, positions, owners, engine.target.embed, project, depth=depth, out=out)

    monkeypatch.setattr(head, "draft", draft)
    shape = SpecShape(engine, head, spec, 1, 3, engine.context, use_prepared_embedding=True)
    output = shape.run([VerifyEntry(0, 65, 11)])
    assert output.drafts.tolist() == [[12, 13, 14]]
    assert shape.step.ids.tolist() == [11, 12, 13, 14]


def test_refuses_invalid_frames_before_target_or_commit():
    engine, head, spec, events = owners(torch.device("cpu"))
    shape = SpecShape(engine, head, spec, 4, 3, 8192)
    for entries in ([VerifyEntry(0, 65, 11)] * 2, [VerifyEntry(5, 0, 11)], [VerifyEntry(3, 61, 11)],
                    [VerifyEntry(4, 0, 11)], [VerifyEntry(0, 0, 101)], [VerifyEntry(0, -1, 11)],
                    [VerifyEntry(0, 65, 11, VerifyCommit(63, 4, 1))],
                    [VerifyEntry(0, 65, 11, VerifyCommit(59, 4, 6))]):
        with pytest.raises(ValueError):
            shape.run(entries)
    # a bucket past the streams, depths outside 0..5, a context that is no index class, rows past the budget
    for args in ((5, 2, 8192), (4, -1, 8192), (4, 6, 8192), (4, 2, 8191), (3, 2, 4096), (4, 5, 8192)):
        with pytest.raises(ValueError):
            SpecShape(engine, head, spec, *args)
    assert events == []


def test_rejects_wrong_same_extent_owner_and_foreign_static_storage():
    device = torch.device("cpu")
    engine, head, spec, events = owners(device)
    other, _, _, other_events = owners(device)
    with pytest.raises(ValueError, match="belongs to another target"):
        SpecShape(other, head, spec, 4, 0, 8192)
    with pytest.raises(ValueError, match="belongs to another target"):
        SpecShape(other, head, spec, 4, 3, 8192)

    original_ring = head.ring
    head.ring = torch.empty_like(original_ring, device="meta")
    with pytest.raises(ValueError, match="prepared draft ring"):
        SpecShape(engine, head, spec, 4, 3, 8192)
    head.ring = original_ring[:, :, :, :1]
    with pytest.raises(ValueError, match="prepared draft ring"):
        SpecShape(engine, head, spec, 4, 3, 8192)
    head.ring = original_ring
    engine.slot_pages.table = engine.slot_pages.table.long()
    with pytest.raises(ValueError, match="contiguous device page storage"):
        SpecShape(engine, head, spec, 4, 0, 8192)
    assert events == other_events == []


def test_capture_prewarms_only_scratch_with_live_commit_buffers(monkeypatch):
    engine, head, spec, events = owners(torch.device("cpu"))
    shape = SpecShape(engine, head, spec, 4, 3, 8192)
    active, commits = [], []
    with torch.inference_mode():
        target_scratch = torch.ones(1)
    begin = engine.target.begin

    def clear_target_scratch(step):
        # Ordinary warm-up has already allocated the target's shared scratch.
        target_scratch.zero_()
        return begin(step)

    monkeypatch.setattr(engine.target, "begin", clear_target_scratch)
    current = SimpleNamespace(wait_stream=lambda stream: None)
    startup = SimpleNamespace(wait_stream=lambda stream: None, synchronize=lambda: None)

    @contextmanager
    def choose(stream):
        active.append(stream)
        try:
            yield
        finally:
            assert active.pop() is stream

    class Graph:
        @staticmethod
        def replay():
            events.append(("replay",))

    original = spec.commit

    def commit(slots, counts):
        assert slots is shape.commit_slots and slots.dtype == torch.int32
        assert counts.data_ptr() == shape._staged[3].data_ptr() and counts.dtype == torch.int64
        assert slots.stride() == counts.stride() == (1,)
        commits.append((active[-1] if active else current, slots.tolist(), counts.tolist()))
        original(slots, counts)

    monkeypatch.setattr(spec, "commit", commit)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(torch.cuda, "stream", choose)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", lambda graph, **kwargs: nullcontext())

    shape.capture(None, startup)
    assert target_scratch.item() == 0
    assert not torch.is_inference_mode_enabled() and not shape._staged.is_inference()
    # The warm-up body, then the captured one: the graph's first kernels commit the staged rows.
    assert commits == [(startup, [5, 5, 5, 5], [-1, -1, -1, -1]), (current, [5, 5, 5, 5], [-1, -1, -1, -1])]
    assert events[0] == ("commit", [5, 5, 5, 5], [-1, -1, -1, -1])

    events.clear()
    shape.run([VerifyEntry(2, 16, 33, VerifyCommit(14, 4, 2))])
    assert shape._staged[3:5].tolist() == [[2, -1, -1, -1], [2, 5, 5, 5]]
    shape.run([VerifyEntry(0, 65, 11)])
    assert shape._staged[3:5].tolist() == [[-1, -1, -1, -1], [5, 5, 5, 5]]
    assert len(commits) == 2 and events == [("replay",), ("replay",)]     # no eager commit outside the graph


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph required")
def test_captured_shape_replays_changed_live_slots_and_commits_once():
    with torch.inference_mode():
        engine, head, spec, events = owners(torch.device("cuda", torch.cuda.current_device()))
        shape = SpecShape(engine, head, spec, 4, 3, 8192)
        shape.capture(torch.cuda.graph_pool_handle(), torch.cuda.Stream())
        events.clear()
        first = shape.run([VerifyEntry(0, 65, 11), VerifyEntry(2, 14, 31)])
        inspect(shape, first, head, [[11, 12, 13, 14], [31, 32, 33, 34]], [[65, 66, 67, 68], [14, 15, 16, 17]])
        assert events == []
        second = shape.run([VerifyEntry(2, 16, 33, VerifyCommit(14, 4, 2))])
        inspect(shape, second, head, [[33, 34, 35, 36]], [[16, 17, 18, 19]])
        assert events == [] and shape._staged[3:5].tolist() == [[2, -1, -1, -1], [2, 5, 5, 5]]
        assert first.compact.data_ptr() == second.compact.data_ptr()
        assert first.local_logits.data_ptr() == second.local_logits.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph required")
def test_a_captured_menu_runs_the_row_count_its_confidences_choose():
    """Each replay of one graph runs the forward the eager CPU frame chooses, over any order of sizes, with captures of
    other shapes in the same pool before and after it; every body has the target's second stream to itself."""
    import random

    menu, entries = ((4, 7), 0.3), [VerifyEntry(0, 65, 11), VerifyEntry(2, 14, 31), VerifyEntry(3, 9, 50)]
    rng, seen = random.Random(3), set()
    with torch.inference_mode():
        shapes, scores = [], torch.zeros(3, 3)
        for device in (torch.device("cpu"), torch.device("cuda", torch.cuda.current_device())):
            engine, head, spec, _ = owners(device)
            confidences = scores.to(device, copy=True)
            plain, end = head.draft, engine.target.end
            head.draft = lambda *args, confidence=False, plain=plain, confidences=confidences, **options: (
                (plain(*args, **options), confidences) if confidence else plain(*args, **options))
            if device.type == "cuda":
                side = torch.cuda.Stream()

                def forked(step, rows, end=end, side=side):     # the shared expert's fork and join
                    main = torch.cuda.current_stream()
                    side.wait_stream(main)
                    with torch.cuda.stream(side):
                        doubled = step.ids * 2
                    main.wait_stream(side)
                    return end(step, rows) + (doubled - 2 * step.ids)[:, None]

                engine.target.end = forked
            shapes.append((SpecShape(engine, head, spec, 3, 3, engine.context, tokens=12, menu=menu), confidences))
            if device.type == "cuda":
                pool, stream, outer = torch.cuda.graph_pool_handle(), torch.cuda.Stream(), torch.cuda.Stream()
                around = [SpecShape(engine, head, spec, width, 3, engine.context) for width in (4, 2)]
                around[0].capture(pool, stream, outer)
                shapes[-1][0].capture(pool, stream, outer)
                around[1].capture(pool, stream, outer)
        for trial in range(40):
            scores = torch.tensor([[rng.gauss(rng.choice((-2, 0, 3)), 1.0) for _ in range(3)] for _ in range(3)])
            outputs = []
            for shape, confidences in shapes:
                confidences.copy_(scores)
                if shape.graph is not None and trial % 3 == 0:
                    around[trial % 2].run(entries[:2])          # its temporaries share the pool
                output = shape.run(entries)
                outputs.append((shape._flags.tolist(), output.drafts.tolist(), output.local_logits.tolist(),
                                output.compact.tolist()))
            assert outputs[0] == outputs[1]
            seen.add(outputs[0][0].index(True))
        assert seen == {0, 1, 2}


@pytest.mark.parametrize("active", (1, 2, 3))
def test_fixed_vector_owner_settles_once_and_omits_scratch_from_commit(active):
    engine, head, spec, events = owners(torch.device("cpu"))
    shape = SpecShape(engine, head, spec, 3, 3, engine.context)
    owner = FixedVerifyOwner(shape)
    assert events.pop() == ("commit", [5, 5, 5], [-1, -1, -1])
    slots = (0, 2, 3)[:active]
    entries = tuple(VerifyEntry(slot, 3, 11 + slot) for slot in slots)
    owner.verify_batch(0, entries)
    assert owner.pending == (0, slots)
    with pytest.raises(ValueError, match="verify sequence"):
        owner.verify_batch(0, entries)
    with pytest.raises(ValueError, match="pending vector's commits"):
        owner.verify_batch(1, entries)
    with pytest.raises(ValueError, match="pending slots"):
        owner.commit_batch(1, tuple((slot, 1) for slot in slots))
    counts = (2, 0, 4)[:active]
    decisions = tuple(zip(slots, counts, strict=True))
    owner.commit_batch(0, decisions)
    assert events[-1] == ("commit", [*slots, *([5] * (3 - active))], [*counts, *([-1] * (3 - active))])
    assert owner.pending is None and owner.next_sequence == 1
    with pytest.raises(ValueError, match="commit owners"):
        owner.commit_batch(0, decisions)


def test_invalid_native_commit_does_not_read_an_unowned_candidate():
    from tensorfold.families.deepseek_v4.cuda.kernels.mu_state import (
        ERR_CONTINUE, _mu_commit_c2_accepted, _mu_commit_history_accepted,
    )
    from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET

    if not INTERPRET and not torch.cuda.is_available():
        pytest.skip("Triton interpreter or a CUDA device is required")
    device = "cpu" if INTERPRET else "cuda"
    width, candidates = 8, 10
    history = torch.full((2, 4), 17, dtype=torch.int64, device=device)
    choice = torch.zeros((2, candidates, 4), dtype=torch.int64, device=device)
    lengths = torch.tensor([0, 3], dtype=torch.int64, device=device)
    slots = torch.arange(2, dtype=torch.int32, device=device)
    counts = torch.tensor([0, 1 << 35], dtype=torch.int64, device=device)
    errors = torch.zeros((), dtype=torch.int32, device=device)
    _mu_commit_history_accepted[(2,)](history, choice, lengths, slots, counts, errors, S=2, J=candidates)
    assert (history == 17).all() and errors.item() == ERR_CONTINUE
    partial = torch.full((2, 2, width), 17.0, device=device)
    positions = torch.full((2,), 17, dtype=torch.int64, device=device)
    vectors = torch.zeros((2, candidates, 2, width), device=device)
    offsets = torch.zeros((2, candidates), dtype=torch.int64, device=device)
    errors.zero_()
    _mu_commit_c2_accepted[(2,)](partial, positions, vectors, offsets, lengths, slots, counts, errors,
                                  S=2, J=candidates, D=width, BLOCK=width)
    assert (partial == 17).all() and (positions == 17).all() and errors.item() == ERR_CONTINUE


@pytest.mark.parametrize("sticky_owner", ("engram", "compressor"))
def test_verify_refuses_poisoned_rank_before_commit_writes(sticky_owner):
    engine, head, spec, events = owners(torch.device("cpu"))
    engine.target.c2[0] = SimpleNamespace(err=torch.zeros(1, dtype=torch.int32))
    shape = SpecShape(engine, head, spec, 3, 3, engine.context)
    owner = FixedVerifyOwner(shape)
    owner.verify_batch(0, (VerifyEntry(0, 3, 11),))
    events.clear()
    error = engine.target.hash_state.err if sticky_owner == "engram" else engine.target.c2[0].err
    error.fill_(4)

    with pytest.raises(RuntimeError, match="poisoned verification state"):
        owner.commit_batch(0, ((0, 0),))
    assert owner.pending == (0, (0,)) and events == []
    # A commit carried by the next verify runs in that graph; rank 0 reads the poisoned rank's status row in the
    # packet before publishing anything decided from it.
    output = owner.verify_batch(1, (VerifyEntry(0, 3, 11, VerifyCommit(3, 4, 0)),))
    assert events[0] == ("commit", [0, 5, 5], [0, -1, -1])
    assert output.compact[0, -1].tolist() == ([1., 4., 0.] if sticky_owner == "engram" else [1., 0., 4.])
    with pytest.raises(RuntimeError, match="poisoned verification state"):
        refuse_poisoned(output.compact)


def test_verify_commit_does_not_release_local_pending_on_post_commit_failure(monkeypatch):
    engine, head, spec, events = owners(torch.device("cpu"))
    owner = FixedVerifyOwner(SpecShape(engine, head, spec, 3, 3, engine.context))
    owner.verify_batch(0, (VerifyEntry(0, 3, 11),))

    def fail(*args):
        engine.target.hash_state.err.fill_(4)

    monkeypatch.setattr(spec, "commit", fail)
    with pytest.raises(RuntimeError, match="DSpark commit failed"):
        owner.commit_batch(0, ((0, 0),))
    assert owner.pending == (0, (0,))


@pytest.mark.parametrize("broken_ack", (False, True))
def test_engine_waits_for_exact_followers_before_completing_vector_commit(monkeypatch, broken_ack):
    import array

    from tensorfold.cuda import cohort
    from tensorfold.families.deepseek_v4.cuda.engine import (
        _HEAD, DS41Engine, OP_ATTACH, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_BATCH,
    )

    notices, echoes, commits = [], [], []
    monkeypatch.setattr(cohort, "notify_failure", lambda: notices.append(True))
    peers = []

    def ack(payload):
        echoes.append(payload)

    class Verifier:
        bucket = 3
        pending = decided = settle_rooms = None

        def __init__(self, rank):
            self.rank = rank

        def verify_batch(self, sequence, entries):
            self.pending = sequence, tuple(entry.slot for entry in entries)
            return self.pending

        def commit_batch(self, sequence, rows):
            assert self.pending == (sequence, tuple(slot for slot, _ in rows))
            commits.append((self.rank, sequence, rows))
            self.pending = None

    def run_followers(frame):
        payload = array.array("i")
        payload.frombytes(frame[_HEAD.size:])
        header = _HEAD.unpack_from(frame)
        for peer in peers[1:]:
            peer._run(*header, payload)

    def join():
        assert {row[0] for row in commits} == set(range(8))
        assert all(frame == echoes[0] for frame in echoes)
        return echoes[:-1] if broken_ack else echoes

    for rank in range(8):
        owner = DS41Engine.__new__(DS41Engine)
        owner.rank, owner.world, owner.part = rank, 8, None
        owner._draft_verify = Verifier(rank)
        owner.pipes = SimpleNamespace(send=run_followers, acknowledge=ack, acknowledgments=join, broken=False)
        peers.append(owner)
    leader = peers[0]
    assert leader.announce(OP_DRAFT_VERIFY_BATCH, 2, 2, ids=iter((0, 39, 4, 2, 18, 8))) == (2, (0, 2))
    with pytest.raises(RuntimeError, match="pending vector"):
        leader.announce(OP_ATTACH, 4)
    if broken_ack:
        with pytest.raises(RuntimeError, match="acknowledgment"):
            leader.announce(OP_DRAFT_COMMIT_BATCH, 2, 2, ids=iter((0, 0, 2, 3)))
        assert leader.pipes.broken and notices == [True]
    else:
        leader.announce(OP_DRAFT_COMMIT_BATCH, 2, 2, ids=iter((0, 0, 2, 3)))
        assert not leader.pipes.broken and notices == []
    assert all(row[2] == ((0, 0), (2, 3)) for row in commits)


def test_continuing_vector_commits_inside_the_next_verify_and_an_ending_one_settles_first():
    import array

    from tensorfold.families.deepseek_v4.cuda.engine import _HEAD, DS41Engine, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_BATCH

    frames, echoes, ranks = [], [], []

    def send(frame):
        frames.append(frame)
        payload = array.array("i")
        payload.frombytes(frame[_HEAD.size:])
        ranks[1][0]._run(*_HEAD.unpack_from(frame), list(payload))

    for rank in range(2):
        engine, head, spec, events = owners(torch.device("cpu"))
        owner = FixedVerifyOwner(SpecShape(engine, head, spec, 3, 3, engine.context))
        leader = DS41Engine.__new__(DS41Engine)
        leader.rank, leader.world, leader.part, leader._draft_verify = rank, 2, None, owner
        leader.pipes = SimpleNamespace(send=send, acknowledge=echoes.append, acknowledgments=lambda: echoes[-1:],
                                       broken=False)
        ranks.append((leader, owner, events))
    leader, owner, _ = ranks[0]
    leader.announce(OP_DRAFT_VERIFY_BATCH, 0, 1, ids=(0, 3, 11))
    owner.decide(0, ((0, 2),))
    # Slot 0 continues at 3 + 2: the counts ride at the end of the next verify frame; no commit frame or echo.
    leader.announce(OP_DRAFT_VERIFY_BATCH, 1, 1, ids=(0, 5, 13))
    assert frames[1] == _HEAD.pack(OP_DRAFT_VERIFY_BATCH, 1, 1, 0, 0) + array.array("i", (0, 5, 13, 0, 2)).tobytes()
    assert echoes == []
    for _, rank_owner, events in ranks:
        assert rank_owner.shape._staged[3:5].tolist() == [[2, -1, -1], [0, 5, 5]]
        assert rank_owner.pending == (1, (0,)) and rank_owner.decided is None
        assert ("commit", [0, 5, 5], [2, -1, -1]) in events
    # A slot that does not continue at its committed position settles with the acknowledged commit first.
    owner.decide(1, ((0, 1),))
    leader.announce(OP_DRAFT_VERIFY_BATCH, 2, 1, ids=(0, 9, 13))
    assert [_HEAD.unpack_from(frame)[0] for frame in frames[2:]] == [OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_BATCH]
    assert echoes == [frames[2]] and len(frames[3]) == _HEAD.size + 3 * 4
    for _, rank_owner, events in ranks:
        assert ("commit", [0, 5, 5], [1, -1, -1]) in events            # the eager, checked commit
        assert rank_owner.pending == (2, (0,)) and rank_owner.shape._staged[3:5].tolist() == [[-1] * 3, [5] * 3]
    # The frame must carry exactly the pending vector's commits, in its order.
    with pytest.raises(ValueError, match="pending slots"):
        ranks[1][0]._run(OP_DRAFT_VERIFY_BATCH, 3, 1, 0, 0, [0, 9, 13, 2, 1])


def _host_acceptance(compact, drafts, sampled, rooms, stops, eos, staged, rows):
    """Independent oracle of ``SpecShape.accept``: per lane, the first maximal rank's token (a NaN ranks above
    any number), row errors, keyed draws, then the leading continued rows, in plain Python."""
    import math

    world = len(compact)
    counts, staged = [], [list(row) for row in staged]
    for i, room in enumerate(rooms):
        tokens, errors = [], []
        for j in range(rows):
            row = i * rows + j
            best = 0
            for r in range(1, world):
                v, b = compact[r][row][0], compact[best][row][0]
                if v > b or (math.isnan(v) and not math.isnan(b)):
                    best = r
            tokens.append(int(compact[best][row][1]))
            errors.append(any(compact[r][row][2] != 0 for r in range(world))
                          or not math.isfinite(compact[best][row][0]))
        if i in sampled:
            tokens = sampled[i]
        count = 1
        while (count < rows and tokens[count - 1] == drafts[i][count - 1]
               and not any(stops[i] >> e & 1 and tokens[count - 1] == end for e, end in enumerate(eos))
               and count < room):
            count += 1
        failed = any(errors[:count]) or room <= 0
        counts.append(0 if failed else count)
        if not failed:
            staged[0][i] = tokens[count - 1]
        staged[1][i] += counts[-1]
        staged[3][i] = counts[-1]
        staged[4][i] = staged[2][i]
    return counts, staged


def test_device_acceptance_matches_the_host_rule_on_adverse_packets():
    """``SpecShape.accept`` (the fused kernel on CUDA or under the Triton interpreter, torch ops on the CPU) against
    the plain host rule: rank ties, NaN/+inf maxima and flags, each lane's own end tokens, rooms, keyed lanes."""
    import random

    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    engine, head, spec, _ = owners(device)
    rng = random.Random(7)
    special = (float("nan"), float("inf"), float("-inf"))
    for bucket, depth in ((3, 3), (1, 5), (3, 1)):
        shape = SpecShape(engine, head, spec, bucket, depth, engine.context)
        rows = shape.rows
        for trial in range(150):
            n = rng.randint(1, bucket)
            compact = [[[float(rng.choice((0, 1, 2, 3))), float(rng.randrange(12)),
                         float(rng.random() < 0.03)] for _ in range(bucket * rows + 1)] for _ in range(8)]
            for _ in range(rng.choice((0, 0, 1, 2))):
                compact[rng.randrange(8)][rng.randrange(n * rows)][0] = rng.choice(special)
            eos = rng.sample(range(12), rng.choice((0, 1, 2, 3)))
            stops = [rng.randrange(1 << len(eos)) for _ in range(n)]
            rooms = [rng.choice((0, 1, 2, 3, 5, 9)) for _ in range(n)]
            keyed = sorted(rng.sample(range(n), rng.randint(0, n)))
            sampled = {i: [rng.randrange(12) for _ in range(rows)] for i in keyed}
            # drafts mostly follow the row tokens, so lanes continue
            argmax = torch.tensor(compact)[:, :, 0].nan_to_num(nan=float("inf")).argmax(0)
            follow = [[int(compact[int(argmax[i * rows + j])][i * rows + j][1]) for j in range(rows)]
                      for i in range(bucket)]
            drafts = [[(sampled.get(i) or follow[i])[j] if rng.random() < 0.8 else rng.randrange(12)
                       for j in range(depth)] for i in range(bucket)]
            for row in drafts:                  # a vector with shared rows left the lane's last drafts unverified
                cut = rng.randint(0, 3 * depth)
                row[cut:] = [-1] * len(row[cut:])
            staged = [[rng.randrange(100) for _ in range(bucket)] for _ in range(7)]
            shape._staged.copy_(torch.tensor(staged))
            picks = [keyed.index(i) if i in keyed else -1 for i in range(n)]
            vector = lambda v: torch.tensor(v, dtype=torch.int64, device=device)
            output = VerifyOutput(torch.tensor(compact, device=device), vector(drafts), None)
            counts = shape.accept(output, vector([t for i in keyed for t in sampled[i]]) if keyed else None,
                                  vector(picks), vector(rooms), vector(stops), vector(eos), n)
            want, want_staged = _host_acceptance(compact, drafts, sampled, rooms, stops, eos, staged, rows)
            assert counts.tolist() == want, (bucket, depth, trial)
            assert shape._staged.tolist() == want_staged, (bucket, depth, trial)


@pytest.mark.parametrize("expert_sampled", (False, True))
def test_startup_eager_warm_writes_only_scratch_copies_and_end_tokens_are_bounded(expert_sampled):
    """``SpecShape.warm_eager`` (the device kernels on CUDA or under the Triton interpreter; nothing on the CPU)
    leaves the shape's staged frame, packet and output buffers as they were (rank 0's flag row included); the device
    acceptance refuses more end tokens than its fixed block compares."""
    from tensorfold.families.deepseek_v4.cuda.dspark_graph import MAX_END_TOKENS
    from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import on_triton_device

    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    engine, head, spec, _ = owners(device)
    if expert_sampled:
        engine.target.expert_usage = object()
    shape = SpecShape(engine, head, spec, 3, 3, engine.context)
    shape.warm_eager()                                  # not captured: no buffers to copy
    shape._outs = (torch.zeros((shape.bucket, shape.depth), dtype=torch.int64, device=device),
                   torch.zeros((shape.bucket * shape.rows, 4), device=device))
    rows = shape._staged.shape[0]
    assert rows == 7 + expert_sampled
    shape._staged.copy_(torch.arange(rows * shape.bucket).view(rows, shape.bucket))
    shape.compact.fill_(1.5)
    live = (shape._staged, shape.compact, *shape._outs)
    before = [t.clone() for t in live]
    shape.warm_eager()
    assert all(torch.equal(a, b) for a, b in zip(before, live, strict=True))
    if on_triton_device(shape._staged):
        n = shape.bucket
        lanes = torch.zeros(n, dtype=torch.int64, device=device)
        output = VerifyOutput(shape.compact, shape._outs[0], None)
        with pytest.raises(ValueError, match=f"at most {MAX_END_TOKENS} end tokens"):
            shape.accept(output, None, lanes - 1, lanes, lanes,
                         torch.zeros(MAX_END_TOKENS + 1, dtype=torch.int64, device=device), n,
                         lanes[:1] if expert_sampled else None)
    with pytest.raises(ValueError, match="exactly on rank 0"):
        shape.accept(VerifyOutput(shape.compact, shape._outs[0], None), None, *[torch.zeros(3, dtype=torch.int64,
                     device=device)] * 4, 3, None if expert_sampled else torch.zeros(1, dtype=torch.int64,
                                                                                    device=device))


def test_device_decision_needs_one_keyed_draw_per_row_of_each_keyed_lane():
    engine, head, spec, _ = owners(torch.device("cpu"))
    owner = FixedVerifyOwner(SpecShape(engine, head, spec, 3, 3, engine.context))
    owner.verify_batch(0, tuple(VerifyEntry(slot, 3, 11 + slot) for slot in (0, 2)))
    rows = owner.pending_shape.rows
    owner.note_draws((0b10, ()), torch.zeros(rows - 1, dtype=torch.int64))     # lane 1 keyed, one draw short
    with pytest.raises(ValueError, match="one keyed draw per row"):
        owner.commit_device(0, (30, 30), (0, 0), (2,))
    owner.note_draws((0b10, ()), None)
    with pytest.raises(ValueError, match="one keyed draw per row"):
        owner.commit_device(0, (30, 30), (0, 0), (2,))


def test_run_ahead_verify_decides_on_every_rank_and_a_device_commit_is_acknowledged():
    import array

    from tensorfold.families.deepseek_v4.cuda.dspark_serving import decide
    from tensorfold.families.deepseek_v4.cuda.engine import (
        _HEAD, DS41Engine, OP_DRAFT_COMMIT_DEVICE, OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_VERIFY_BATCH,
    )
    from tensorfold.cuda.tp_rows import greedy_tokens

    frames, echoes, ranks = [], [], []

    def send(frame):
        frames.append(frame)
        payload = array.array("i")
        payload.frombytes(frame[_HEAD.size:])
        ranks[1][0]._run(*_HEAD.unpack_from(frame), list(payload))

    for rank in range(2):
        engine, head, spec, events = owners(torch.device("cpu"))
        owner = FixedVerifyOwner(SpecShape(engine, head, spec, 3, 3, engine.context))
        leader = DS41Engine.__new__(DS41Engine)
        leader.rank, leader.world, leader.part, leader._draft_verify = rank, 2, None, owner
        leader.eos = (2,)
        leader.pipes = SimpleNamespace(send=send, acknowledge=echoes.append, acknowledgments=lambda: echoes[-1:],
                                       broken=False)
        ranks.append((leader, owner, events))
    leader, owner, _ = ranks[0]
    first = leader.announce(OP_DRAFT_VERIFY_BATCH, 0, 2, ids=(0, 3, 11, 2, 5, 12))
    # The host's decision from the same packet: the oracle for every rank's device decision.
    choices = greedy_tokens(first.compact.clone(), 8)
    drafts = first.drafts[:2].tolist()
    rooms, stops = (30, 0), (1, 1)
    want = [decide(choices[:4], 11, drafts[0], 30, (2,)), None]       # a room of zero commits nothing
    # d: the furthest row end the lanes can reach (5 + 4 committed + 4 verified); rank 0 refuses any other before
    # sending, so no rank replays a narrower index class.
    assert owner.ahead_end() == 13
    for end in (0, 12, 14):
        with pytest.raises(ValueError, match="furthest rows"):
            leader.announce(OP_DRAFT_VERIFY_AHEAD, 1, 2, 1, end, ids=(30, 1, 0, 1, 2))
    assert len(frames) == 1
    ahead = leader.announce(OP_DRAFT_VERIFY_AHEAD, 1, 2, 1, 13, ids=(30, 1, 0, 1, 2))
    assert frames[1] == _HEAD.pack(OP_DRAFT_VERIFY_AHEAD, 1, 2, 1, 13) + array.array("i", (30, 1, 0, 1, 2)).tobytes()
    counts, _ = ahead.accepted
    assert counts.tolist() == [len(want[0]), 0]
    for _, rank_owner, events in ranks:
        staged = rank_owner.shape._staged
        assert staged[:5, :2].tolist() == [[want[0][-1], 12], [3 + len(want[0]), 5], [0, 2],
                                           [len(want[0]), 0], [0, 2]]
        assert ("commit", [0, 2, 5], [len(want[0]), 0, -1]) in events            # inside the run-ahead verify
        assert rank_owner.pending == (1, (0, 2)) and rank_owner.next_sequence == 2
    assert ranks[1][1]._pending_positions is None and echoes == []
    # Another operation first: the leader settles the run-ahead vector on every device under its rooms.
    owner.locate({0: 3 + len(want[0]), 2: 5})
    owner.settle_rooms = (1, rooms, stops, (2,))
    leader.settle_draft()
    assert _HEAD.unpack_from(frames[2])[:4] == (OP_DRAFT_COMMIT_DEVICE, 1, 2, 1) and echoes == [frames[2]]
    for _, rank_owner, events in ranks:
        assert rank_owner.pending is None and rank_owner.device_settled[0] == 1
    assert owner.device_settled[1][1] == 0
    with pytest.raises(ValueError, match="device-decision frame"):
        ranks[1][0]._run(OP_DRAFT_VERIFY_AHEAD, 2, 2, 1, 13, [30, 1, 0, 1, 2])


def test_verify_frames_carry_their_decode_sample_in_their_own_staged_upload():
    """Rank 0 with expert balancing: each shape's router flag is column 0 of an extra staged row (written by the
    frame's one host upload), the owner's flag is host state consumed by exactly one frame, and other ranks keep the
    seven-row frame without a flag."""
    engine, head, spec, _ = owners(torch.device("cpu"))
    engine.target.expert_usage = object()          # rank 0 with expert balancing
    shapes = [SpecShape(engine, head, spec, width, 3, engine.context) for width in (1, 2, 3)]
    owner = FixedVerifyOwner(*shapes)
    for shape in shapes:
        flag = shape.step.expert_sample
        assert shape._staged.shape == (8, shape.bucket) and flag.shape == ()
        assert flag.data_ptr() == shape._staged[7].data_ptr()        # a view the captures read, not a copy
    entries = tuple(VerifyEntry(slot, 3, 11 + slot) for slot in (0, 2, 3))
    for sequence, flag in enumerate((2, None, 0, 2)):
        if flag is not None:
            owner.stage_expert_sample(flag)
        owner.verify_batch(sequence, entries)
        assert owner.pending_shape._staged[7].tolist() == [flag or 0, 0, 0]     # unstaged: never the last frame's
        owner.commit_batch(sequence, tuple((slot, 1) for slot in (0, 2, 3)))
    with pytest.raises(ValueError, match="decode routes"):
        owner.stage_expert_sample(1)
    with pytest.raises(ValueError, match="decode routes"):
        shapes[0].run((), 1)
    # Other ranks (and rank 0 without balancing): no flag row, and only an unsampled frame is accepted.
    engine, head, spec, _ = owners(torch.device("cpu"))
    plain = FixedVerifyOwner(SpecShape(engine, head, spec, 3, 3, engine.context))
    assert plain.shape._staged.shape[0] == 7 and plain.shape.step.expert_sample is None
    plain.stage_expert_sample(0)
    with pytest.raises(ValueError, match="decode routes"):
        plain.stage_expert_sample(2)


@pytest.mark.parametrize("flags", [(2, 0), (0, 2), (2, 2), (0, 0)])
def test_verify_and_run_ahead_frames_each_read_their_own_decode_sample(flags):
    """Rank 0 draws one decode sample per verify frame before announcing it; a run-ahead successor copies its
    predecessor's staged frame but reads only its own draw. The flag travels in no frame; followers never count."""
    import array

    from tensorfold.families.deepseek_v4.cuda.engine import (
        _HEAD,
        OP_DRAFT_VERIFY_AHEAD,
        OP_DRAFT_VERIFY_BATCH,
        DS41Engine,
    )

    frames, echoes, ranks, draws = [], [], [], []

    def send(frame):
        frames.append(frame)
        payload = array.array("i")
        payload.frombytes(frame[_HEAD.size:])
        ranks[1][0]._run(*_HEAD.unpack_from(frame), list(payload))

    script = iter(flags)

    class Observer:
        @staticmethod
        def sample(phase, *, may_copy):
            draws.append((phase, may_copy))
            return next(script)

    for rank in range(2):
        engine, head, spec, _ = owners(torch.device("cpu"))
        if rank == 0:
            engine.target.expert_usage = object()
        seen = []
        begin = engine.target.begin

        def recording(step, begin=begin, seen=seen):
            seen.append(None if step.expert_sample is None else step.expert_sample.item())
            return begin(step)

        engine.target.begin = recording
        owner = FixedVerifyOwner(SpecShape(engine, head, spec, 3, 3, engine.context))
        leader = DS41Engine.__new__(DS41Engine)
        leader.rank, leader.world, leader.part, leader._draft_verify = rank, 2, None, owner
        leader.eos = (2,)
        leader.expert_observer = Observer() if rank == 0 else None
        leader.pipes = SimpleNamespace(send=send, acknowledge=echoes.append, acknowledgments=lambda: echoes[-1:],
                                       broken=False)
        ranks.append((leader, owner, seen))
    leader, owner, seen = ranks[0]
    leader.announce(OP_DRAFT_VERIFY_BATCH, 0, 2, ids=(0, 3, 11, 2, 5, 12))
    leader.announce(OP_DRAFT_VERIFY_AHEAD, 1, 2, 1, 13, ids=(30, 1, 0, 1, 2))
    assert draws == [(1, True), (1, True)]
    # the run-ahead successor read the flag its acceptance launch staged, not the copy of its predecessor's frame
    assert seen == list(flags) and ranks[1][2] == [None, None]
    assert owner.pending_shape._staged[7, 0].item() == flags[1] and owner._expert_flag == 0
    assert ranks[1][1].pending_shape._staged.shape[0] == 7
    assert frames == [_HEAD.pack(OP_DRAFT_VERIFY_BATCH, 0, 2, 0, 0) + array.array("i", (0, 3, 11, 2, 5, 12)).tobytes(),
                      _HEAD.pack(OP_DRAFT_VERIFY_AHEAD, 1, 2, 1, 13) + array.array("i", (30, 1, 0, 1, 2)).tobytes()]
    # A paused prompt forward defers the history poll, as in ``step``.
    leader.part = object()
    script, draws[:] = iter((0,)), []
    leader._check_draft_vector = lambda *args: (owner, 2)
    leader.pipes = SimpleNamespace(send=lambda frame: None, broken=False)
    leader._run = lambda *args: None
    leader.announce(OP_DRAFT_VERIFY_AHEAD, 2, 2, 1, 13, ids=(30, 1, 0, 1, 2))
    assert draws == [(1, False)]


def test_grammar_verify_gathers_only_flagged_lane_rows_in_vector_order():
    import array

    from tensorfold.families.deepseek_v4.cuda.dspark_graph import VerifyOutput
    from tensorfold.families.deepseek_v4.cuda.engine import (
        DS41Engine, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_BATCH, _HEAD,
    )

    local_logits = torch.arange(12, dtype=torch.float32).reshape(-1, 1)
    result = VerifyOutput(torch.empty((8, 12, 3)), torch.empty((3, 3), dtype=torch.long), local_logits)
    frames, gathers, checked = [], [], []

    def verify(sequence, entries):
        checked.append((sequence, [entry.slot for entry in entries]))
        return result

    def gather(local):
        gathers.append(local.flatten().tolist())
        return torch.cat([local, local + 100], dim=1)

    def engine(rank):
        owner = DS41Engine.__new__(DS41Engine)
        owner.rank, owner.world, owner.part = rank, 8, None
        owner._draft_verify = SimpleNamespace(head=_RING_HEAD, bucket=3, depth=3, **_THREE, pending=None,
                                              verify_batch=verify)
        owner.pipes = SimpleNamespace(send=frames.append)
        owner.coll = SimpleNamespace(gather=gather)
        return owner

    leader, follower = engine(0), engine(1)
    entries = (3, 24, 11, 2, 30, 12, 1, 16, 13)
    output = leader.announce(OP_DRAFT_VERIFY_BATCH, 9, 3, 0b101, ids=entries)
    payload = array.array("i", entries)
    assert frames == [_HEAD.pack(OP_DRAFT_VERIFY_BATCH, 9, 3, 0b101, 0) + payload.tobytes()]
    assert follower._run(*_HEAD.unpack_from(frames[0]), payload).full_logits is None
    expected = [0., 1., 2., 3., 8., 9., 10., 11.]
    assert output.full_logits.tolist() == [[value, value + 100] for value in expected]
    assert gathers == [expected, expected] and checked == [(9, [3, 2, 1]), (9, [3, 2, 1])]
    with pytest.raises(ValueError, match="control frame"):
        leader.announce(OP_DRAFT_VERIFY_BATCH, 9, 3, 0b1000, ids=entries)
    with pytest.raises(ValueError, match="control frame"):
        leader.announce(OP_DRAFT_COMMIT_BATCH, 9, 3, 1, ids=(3, 1, 2, 1, 1, 1))
    assert len(frames) == 1


def test_exact_live_widths_share_one_pending_transaction():
    engine, head, spec, events = owners(torch.device("cpu"))
    shapes = tuple(SpecShape(engine, head, spec, width, 3, engine.context) for width in (1, 2, 3))
    owner = FixedVerifyOwner(*shapes)
    entries = tuple(VerifyEntry(slot, 3, 11 + slot) for slot in (0, 2, 3))
    for sequence, count in enumerate((2, 1, 3, 1)):
        out = owner.verify_batch(sequence, entries[:count])
        assert out.drafts.shape == (count, 3)
        assert events[-1] == ("begin", engine.context, list(range(0, 4 * count + 1, 4)))
        owner.commit_batch(sequence, tuple((entry.slot, 0) for entry in entries[:count]))
    assert owner.next_sequence == 4 and owner.pending is None


def test_verify_frames_replay_the_smallest_index_class_covering_their_rows():
    from tensorfold.families.deepseek_v4.cuda.graphs import VERIFY_INDEX_CLASSES, index_classes, smallest_class

    assert index_classes(16_384) == [8192, 16_384] and index_classes(8192) == [8192]
    assert index_classes(1 << 20) == [8192, 32_768, 1 << 20]
    assert index_classes(1 << 20, VERIFY_INDEX_CLASSES) == [32_768, 1 << 20]
    assert index_classes(32_768, VERIFY_INDEX_CLASSES) == [32_768]
    assert [smallest_class([8192, 32_768], need) for need in (1, 8192, 8193, 32_768)] == [8192, 8192, 32_768, 32_768]
    with pytest.raises(ValueError, match="past every captured index class"):
        smallest_class([8192, 32_768], 32_769)

    engine, head, spec, events = owners(torch.device("cpu"))       # context 16,384: classes 8,192 and 16,384
    engine.target.pool.owned[0] = list(range(256))                 # pages for every position of the context
    shapes = [SpecShape(engine, head, spec, width, depth, context)
              for width, depth in ((1, 3), (2, 2)) for context in index_classes(engine.context)]
    owner = FixedVerifyOwner(*reversed(shapes))
    assert owner.classes == [8192, 16_384] and owner.shapes == tuple(shapes) and owner.shape is shapes[-1]
    assert [owner.depth_for(width) for width in (1, 2)] == [3, 2]
    # A frame's rows end at position + depth + 1; its furthest lane picks the class, at any width.
    cases = ((((0, 8188),), 8192), (((0, 8189),), 16_384), (((0, 8189), (2, 10)), 8192),
             (((2, 10), (0, 8190)), 16_384))
    for sequence, (lanes, wanted) in enumerate(cases):
        events.clear()
        output = owner.verify_batch(sequence, tuple(VerifyEntry(slot, at, 11) for slot, at in lanes))
        shape = owner.pending_shape
        assert (shape.bucket, shape.index_context) == (len(lanes), wanted) and output.compact is shape.compact
        assert [event[1] for event in events if event[0] == "begin"] == [wanted]
        assert engine.target.index_context == engine.context
        owner.commit_batch(sequence, tuple((slot, 0) for slot, _ in lanes))
    # Rows past every class are refused before any device work, and so is a class too narrow for a frame.
    events.clear()
    with pytest.raises(ValueError, match="past every captured index class"):
        owner.verify_batch(4, (VerifyEntry(0, 16_381, 11),))
    with pytest.raises(ValueError, match="invalid or duplicate"):
        shapes[0].run([VerifyEntry(0, 8189, 11)])
    assert events == [] and owner.pending is None and owner.next_sequence == 4


def test_verify_catalogue_requires_every_width_at_every_index_class():
    engine, head, spec, _ = owners(torch.device("cpu"))
    narrow, wide = (SpecShape(engine, head, spec, 1, 3, context) for context in (8192, 16_384))
    for shapes in ((narrow, wide, SpecShape(engine, head, spec, 2, 2, 16_384)),       # width 2 lacks 8,192
                   (SpecShape(engine, head, spec, 1, 2, 8192), wide),                 # depths differ by class
                   (narrow, narrow, wide)):                                           # a duplicate key
        with pytest.raises(ValueError, match="every index class"):
            FixedVerifyOwner(*shapes)


def test_run_ahead_replays_the_class_covering_a_committed_block_and_the_next():
    engine, head, spec, events = owners(torch.device("cpu"))
    engine.target.pool.owned[0] = list(range(256))
    narrow, wide = (SpecShape(engine, head, spec, 1, 3, context) for context in (8192, 16_384))
    owner = FixedVerifyOwner(narrow, wide)
    owner.verify_batch(0, (VerifyEntry(0, 8184, 11),))
    # Each lane commits at most its four rows, then verifies four more: 8,184 + 8 rows fit the 8,192 class.
    assert owner.pending_shape is narrow and owner.ahead_end() == 8192
    events.clear()
    for end in (8191, 8193, None):           # a rank holding the positions refuses any other end
        with pytest.raises(ValueError, match="furthest rows"):
            owner.verify_ahead(1, (30,), (0,), (99,), end)
    assert events == [] and owner.next_sequence == 1
    # The fake target's tokens never match a draft, so the device commits the anchor alone.
    owner.verify_ahead(1, (30,), (0,), (99,), 8192)
    assert owner.pending_shape is narrow and narrow.step.positions.tolist() == [8185, 8186, 8187, 8188]
    assert events[0] == ("commit", [0], [1]) and [e[1] for e in events if e[0] == "begin"] == [8192]
    # Its positions stay on the device: a follower trusts rank 0's end (still bounded by the context) ...
    assert owner.ahead_end() is None and owner.ahead_shape(8192) is narrow
    with pytest.raises(ValueError, match="past every captured index class"):
        owner.ahead_shape(16_385)
    # ... and rank 0, which located them, refuses a class the rows could pass.
    owner.locate({0: 8185})
    assert owner.ahead_end() == 8193
    with pytest.raises(ValueError, match="furthest rows"):
        owner.ahead_shape(8192)
    events.clear()
    output = owner.verify_ahead(2, (30,), (0,), (99,), 8193)
    # The wider class replays the frame the narrower shape's ``accept`` staged.
    assert owner.pending_shape is wide and output.compact is wide.compact
    assert wide._staged.tolist() == narrow._staged.tolist() and wide._staged[:5, 0].tolist() == [2, 8186, 0, 1, 0]
    assert wide.step.positions.tolist() == [8186, 8187, 8188, 8189]
    assert events[0] == ("commit", [0], [1]) and [e[1] for e in events if e[0] == "begin"] == [16_384]


def test_verify_capture_allowance_counts_every_width_at_every_verify_class():
    from tensorfold.families.deepseek_v4.cuda.engine import draft_graph_bytes

    table = tuple((*row, None) for row in ((1, 5, 6), (2, 3, 8), (3, 3, 12), (4, 3, 16), (5, 2, 15)))
    assert draft_graph_bytes(table, 8192) == (5 * 32 + 16 * 9 + 264) << 20       # one class: 568 MiB
    assert draft_graph_bytes(table, 32_768) == draft_graph_bytes(table, 8192)    # the 32K class is the context
    assert draft_graph_bytes(table, 1 << 20) == (5 * 32 + 5 * 24 + 16 * 9 + 264) << 20   # 32K and 1M: 688 MiB
    assert draft_graph_bytes(table, 32_769) == draft_graph_bytes(table, 1 << 20)
    assert draft_graph_bytes(((1, 3, 4, None),), 1 << 20) == (32 + 24 + 4 * 9 + 264) << 20    # one width, two classes
    # a copy-ahead shape: one more width at both classes; its rows count only where they are the widest frame
    assert draft_graph_bytes(table, 1 << 20, 15) == draft_graph_bytes(table, 1 << 20) + ((32 + 24) << 20)
    assert draft_graph_bytes(((1, 3, 4, None),), 1 << 20, 15) == (2 * (32 + 24) + 16 * 9 + 264) << 20
    # a menu: one more forward per smaller count at each class
    assert draft_graph_bytes(((1, 5, 6, ((3, 4), 0.2)), *table[1:]), 1 << 20) == (
        draft_graph_bytes(table, 1 << 20) + (2 * 2 * 24 << 20))


def test_fixed_scheduler_cancels_a_lane_and_settles_the_vector_after_publishing_its_clean_status():
    from threading import Event
    from tensorfold.cuda.streams import Stream
    from tensorfold.families.deepseek_v4.cuda.engine import (
        FixedDraftDecoder, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_BATCH,
    )

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos = (99,)
    decoder.verify_rounds_by_active = [0] * 4
    decoder.accepted_by_active = [[], [0] * 4, [0] * 4, [0] * 4]
    sent, emitted = [], []
    cancel = Event()
    first = Stream([1] * 10, 3, cancel=Event(), out=[5],
                   emit=lambda tokens: emitted.append((sent[-1][0], tokens)))
    second = Stream([1] * 10, 6, cancel=cancel, out=[6])
    for slot, stream in enumerate((first, second)):
        stream.slot = slot
        stream.draft_seed = True
    # Row 2/3 are not reachable on the first stream due to the cap. The
    # second stream cancels after the vector starts, before any commit.
    compact = clean(torch.tensor([[[1., 10., 0.], [1., 11., 0.], [0., 0., 1.], [0., 0., 1.],
                                   [1., 12., 0.], [1., 13., 0.], [1., 14., 0.], [1., 15., 0.]]]))

    def announce(op, seq, count, grammar=0, sampled=0, *, ids):
        assert grammar == sampled == 0
        sent.append((op, seq, count, tuple(ids)))
        if op == OP_DRAFT_VERIFY_BATCH:
            cancel.set()
            return SimpleNamespace(compact=compact, drafts=torch.tensor([[10, 11, 12], [12, 13, 14]]))

    owner = SimpleNamespace(head=_RING_HEAD, next_sequence=7, depth=3, bucket=3, **_THREE)
    decoder.e = SimpleNamespace(_draft_verify=owner, context=32, settle_draft=deferred(owner, announce),
                                target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0], 1: [1]})),
                                announce=announce)
    lanes = [first, second]
    entries = [decoder._draft_entry(stream) for stream in lanes]
    assert entries == [(0, 10, 5), (1, 10, 6)]
    assert decoder._fixed_round(lanes, entries) == lanes
    # The clean vector publishes; its ending lanes then settle it with the acknowledged commit.
    assert sent == [(OP_DRAFT_VERIFY_BATCH, 7, 2, (0, 10, 5, 1, 10, 6)),
                    (OP_DRAFT_COMMIT_BATCH, 7, 2, (0, 2, 1, 0))]
    assert emitted == [(OP_DRAFT_VERIFY_BATCH, [10, 11])] and owner.decided is None
    assert (first.drafted, first.accepted, second.drafted) == (3, 2, 0)
    assert decoder.verify_rounds_by_active == [0, 0, 1, 0]
    assert decoder.accepted_by_active[2] == [0, 0, 1, 0]      # the live lane kept two drafts; the cancelled one none


def test_strict_dsml_speculation_masks_only_reachable_rows_and_commits_selected_tokens():
    xgr = pytest.importorskip("xgrammar")

    from tensorfold.cuda.streams import Stream
    from tensorfold.engine.grammar import Grammars
    from tensorfold.families.deepseek_v4.cuda.dspark_serving import decide_constrained
    from tensorfold.families.deepseek_v4.cuda.engine import FixedDraftDecoder
    from tensorfold.cuda.tp_rows import compact_packet, greedy_tokens
    from tensorfold.families.deepseek_v4.strict_tools_v41 import CLOSE, INVOKE_END, OPEN, Plan

    tools = [{"type": "function", "function": {"name": "now", "strict": True}}]
    plan = Plan(tools, required=False, parallel=False)
    header = plan.thinking_headers[0][len(OPEN):]
    words = ["", "thinking\n", "</think>", OPEN, header, f"{INVOKE_END}\n{CLOSE}", "invalid"]
    info = xgr.TokenizerInfo(words, xgr.VocabType.RAW, vocab_size=len(words), stop_token_ids=[0])
    grammars = Grammars(info)
    matcher = grammars.constraint(
        grammars.compile(plan.spec), think_end=2, answer_start=3,
        answer_opener=plan.opener, answer_headers=plan.thinking_headers,
        decode=lambda ids, **_kwargs: "".join(words[t] for t in ids),
    )
    request = Stream([1] * 192, count=12, constraint=matcher)
    request.forced = request.head = None
    request.pos = 0
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder._admitted(request)
    assert request.draft_seed
    matcher.advance([1])
    assert not matcher.active

    logits = torch.full((4, len(words)), float("-inf"))
    logits[0, 3] = logits[1, 4] = logits[2, 6] = 10.
    logits[2, 5] = 5.
    logits[3].fill_(float("nan"))  # follows an invalid proposal and is unreachable
    choices = greedy_tokens(compact_packet(logits, 0).unsqueeze(0), 4)
    chosen = decide_constrained(matcher, logits, choices, 1, [3, 4, 6], 8, (0,))
    assert chosen == [3, 4, 5]
    assert matcher.observed == 1 and not matcher.active    # speculative traversal rolled itself back
    matcher.advance(chosen)
    assert matcher.active and not matcher.finished
    _, calls, complete = plan.parse_finished("".join(words[t] for t in chosen))
    assert complete and calls[0]["function"]["name"] == "now"

    logits = torch.full((4, len(words)), float("-inf"))
    logits[0, 0] = 2.
    logits[1:].fill_(float("nan"))  # a terminating proposal has no child row
    choices = greedy_tokens(compact_packet(logits, 0).unsqueeze(0), 4)
    chosen = decide_constrained(matcher, logits, choices, 5, [0, 6, 6], 8, (0,))
    assert chosen == [0]
    matcher.advance(chosen)
    assert matcher.finished


@pytest.mark.parametrize("cancel", [False, True])
def test_constrained_verify_errors_and_cancellation_settle_only_the_affected_lane(monkeypatch, cancel):
    from threading import Event

    from tensorfold.cuda.streams import Stream
    from tensorfold.families.deepseek_v4.cuda import dspark_serving as serving
    from tensorfold.families.deepseek_v4.cuda.engine import (
        FixedDraftDecoder, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_BATCH,
    )

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos = (99,)
    decoder.verify_rounds_by_active = [0] * 4
    decoder.accepted_by_active = [[], [0] * 4, [0] * 4, [0] * 4]
    sent, emitted, advanced = [], [], []
    first_constraint = SimpleNamespace(advance=lambda tokens: advanced.append((0, tokens)))
    cancel_event = Event()
    rejected = RuntimeError("a test grammar rejected a chosen token")

    def last_advance(tokens):
        assert not cancel
        advanced.append((2, tokens))
        raise rejected

    last_constraint = SimpleNamespace(advance=last_advance)
    streams = [Stream([1] * 10, 2, cancel=event, constraint=constraint, out=[slot + 5],
                      emit=lambda tokens, lane=slot: emitted.append((lane, sent[-1][0], tokens)))
               for slot, event, constraint in ((0, None, first_constraint), (1, None, None),
                                                (2, cancel_event, last_constraint))]
    compact = clean(torch.tensor([[[1., float(index + 10), 0.] for index in range(12)]]))
    full_logits = torch.arange(8, dtype=torch.float32).view(-1, 1)

    def decision(constraint, logits, choices, anchor, drafts, room, eos):
        assert room == 1 and eos == (99,)
        if constraint is first_constraint:
            assert logits.flatten().tolist() == [0., 1., 2., 3.] and anchor == 5
            return [10]
        assert constraint is last_constraint and anchor == 7
        assert logits.flatten().tolist() == [4., 5., 6., 7.]
        if cancel:
            cancel_event.set()
        return [18]

    def announce(op, sequence, count, grammar=0, sampled=0, *, ids):
        sent.append((op, sequence, count, grammar, tuple(ids)))
        if op == OP_DRAFT_VERIFY_BATCH:
            return SimpleNamespace(
                compact=compact, drafts=torch.tensor([[10, 11, 12], [14, 15, 16], [18, 19, 20]]),
                full_logits=full_logits,
            )

    monkeypatch.setattr(serving, "decide_constrained", decision)
    owner = SimpleNamespace(head=_RING_HEAD, next_sequence=5, depth=3, **_THREE)
    decoder.e = SimpleNamespace(_draft_verify=owner, announce=announce, settle_draft=deferred(owner, announce))
    assert decoder._fixed_round(streams, [(0, 10, 5), (1, 10, 6), (2, 10, 7)]) == streams
    assert sent == [(OP_DRAFT_VERIFY_BATCH, 5, 3, 0b101, (0, 10, 5, 1, 10, 6, 2, 10, 7)),
                    (OP_DRAFT_COMMIT_BATCH, 5, 3, 0, (0, 1, 1, 1, 2, 0))]
    assert advanced == ([(0, [10])] if cancel else [(0, [10]), (2, [18])])
    assert streams[-1].error is (None if cancel else rejected)
    assert emitted == [(0, OP_DRAFT_VERIFY_BATCH, [10]), (1, OP_DRAFT_VERIFY_BATCH, [14])]


def test_fixed_scheduler_verifies_disjoint_lanes_through_a_paused_prompt(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.engine import Decoder, FixedDraftDecoder

    calls = []
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder._draft_round_events = (_TimingEvent(), _TimingEvent())
    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(head=_RING_HEAD, bucket=3, **_THREE))
    decoder._broken = decoder.inflight = decoder.split = None
    decoder.streams = {}
    decoder.filling = [SimpleNamespace(sid=i, draft_seed=True, done=False, cancel=None, out=[10])
                       for i in range(3)]
    first, second, third = decoder.filling
    decoder.finishing = (first, ())

    def filled(stream, _result):
        decoder.filling.remove(stream)
        decoder.streams[stream.sid] = stream
        calls.append(("publish-first", stream.sid))
        return []

    def fill():
        stream = decoder.filling[0]
        calls.append(("one-prompt-group", stream.sid))
        if stream is second and decoder.split is None:
            decoder.split = (second, (0, 9, True, None, True), 6)
            return []
        decoder.split = None
        decoder.finishing = (stream, ())
        return []

    def fixed(live, entries, end=None, group=False, copied=None):
        assert group == (decoder.split is not None)
        assert entries == tuple(s.sid for s in live)
        calls.append(("verify-and-commit", len(live)))
        return []

    decoder._filled = filled
    decoder._fill = fill
    decoder._draft_entry = lambda s: s.sid
    decoder._fixed_round, decoder.drafted_rounds = fixed, RoundCosts()
    monkeypatch.setattr(Decoder, "round", lambda _self: calls.append("ordinary") or [])

    for _ in range(4):
        assert decoder.round() == []
    assert calls == [("publish-first", first.sid), ("verify-and-commit", 1), ("one-prompt-group", second.sid),
                     ("verify-and-commit", 1), ("one-prompt-group", second.sid),
                     ("publish-first", second.sid), ("verify-and-commit", 2), ("one-prompt-group", third.sid),
                     ("publish-first", third.sid), ("verify-and-commit", 3)]
    # A fourth filling request does not invalidate any ready draft rings.
    decoder.filling.append(SimpleNamespace(sid=3, draft_seed=True,
                                          done=False, cancel=None, out=[10]))
    assert decoder.round() == []
    assert calls[-2:] == [("verify-and-commit", 3), ("one-prompt-group", 3)]


@pytest.mark.parametrize(("sampled", "commit_fails"), [(False, False), (True, False), (False, True)])
def test_load_adaptive_round_switch_drains_runahead_then_restarts_before_verifying(
        monkeypatch, sampled, commit_fails):
    from threading import Event

    from tensorfold.cuda import cohort
    from tensorfold.cuda.streams import Stream
    from tensorfold.engine.exact_sampling import Sampling
    from tensorfold.families.deepseek_v4.cuda.engine import (
        F_AHEAD, F_COMPACT, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_BATCH, OP_DRAFT_WINDOW,
        LoadAdaptiveDraftDecoder,
    )

    calls = []
    decoder = LoadAdaptiveDraftDecoder.__new__(LoadAdaptiveDraftDecoder)
    decoder._draft_round_events = (_TimingEvent(), _TimingEvent())
    decoder._broken = decoder.inflight = decoder.ahead = decoder.finishing = decoder.split = None
    decoder._draft_round_ms = None
    decoder.eos, decoder.decode_math = (99,), 0
    decoder.flip, decoder.rounds, decoder.drafted_rounds = 0, RoundCosts(), RoundCosts()
    decoder.draft_bypass_width = decoder.draft_fill_bypass_width = 3
    decoder.draft_bypass_rounds = 0
    decoder.verify_rounds_by_active = [0, 0]
    decoder.accepted_by_active = [[], [0] * 6]
    decoder.events = [
        (SimpleNamespace(record=lambda: None, elapsed_time=lambda _event: 10),
         SimpleNamespace(record=lambda: None, synchronize=lambda: calls.append("drain")))
        for _ in range(2)
    ]

    def stream(slot, anchor, *, cancel=None):
        policy = Sampling(4 + slot, temperature=1.0, top_k=0, top_p=0.95) if sampled else None
        s = Stream([1] * 12, 30, sampling=policy, sid=slot, out=[anchor], cancel=cancel,
                   emit=lambda values: calls.append(("emit", slot, tuple(values))))
        s.slot, s.forced, s.draft_seed, s.draft_stale = slot, None, True, False
        return s

    first, second, prompt = stream(0, 10), stream(1, 30), stream(2, 50, cancel=Event())
    prompt.pos = 0
    decoder.streams, decoder.filling = {0: first}, []
    owner = SimpleNamespace(head=_RING_HEAD, bucket=1, depth=5, depth_for=lambda n: 5,
                            tokens_for=lambda n: 6 * n, next_sequence=0, pending=None)
    last = []

    def packet(tokens):
        # Keyed decisions deliberately differ from the compact packet's argmax.
        return torch.tensor([[[1, 95 if sampled else token, 0] for token in tokens]], dtype=torch.float32)

    def step(entries, ids, rows, flags, sample):
        assert owner.pending is None and rows == list(range(len(entries)))
        assert bool(sample) == sampled
        if flags & F_AHEAD:
            assert flags == F_AHEAD | F_COMPACT and ids == [0, 0]
            ids = last[:]
            calls.append(("ahead", tuple(entries), tuple(ids)))
        else:
            assert flags == F_COMPACT
            calls.append(("ordinary", tuple(entries), tuple(ids)))
        last[:] = [token + 1 for token in ids]
        return packet(last), None, torch.tensor(last) if sampled else None

    failed = RuntimeError("missing all-rank commit acknowledgment")

    def announce(op, sequence, count=0, full=0, draw=0, ids=()):
        ids = tuple(ids)
        if op == OP_DRAFT_WINDOW:
            assert owner.pending is None and sequence == 1
            calls.append(("window", ids))
            return None
        if op == OP_DRAFT_VERIFY_BATCH:
            assert owner.pending is None and sequence == owner.next_sequence
            assert count == 1 and full == 0 and draw == int(sampled) and ids[0] == first.slot
            owner.pending = sequence
            calls.append(("verify", sequence, ids[:3]))
            target = list(range(ids[2] + 1, ids[2] + 7))
            return SimpleNamespace(compact=clean(packet(target)), drafts=torch.tensor([[90, 91, 92, 93, 94]]),
                                   sampled=torch.tensor(target) if sampled else None)
        assert op == OP_DRAFT_COMMIT_BATCH and owner.pending == sequence and ids == (first.slot, 1)
        calls.append(("commit", sequence))
        if commit_fails and sequence == 1:
            raise failed
        owner.pending = None
        owner.next_sequence += 1
        return None

    def fill():
        if decoder.split is None:             # a chunk's first group settles a decided vector first
            decoder.e.settle_draft()
            assert owner.pending is None
        decoder.split = (prompt, (0, 12, True, None, True), 8)
        calls.append("prompt group")
        return []

    decoder.e = SimpleNamespace(graphs=SimpleNamespace(sizes=(1, 2)), _draft_verify=owner, announce=announce,
                                step=step, context=64, target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0]})),
                                prompt_rows=8192,
                                settle_draft=deferred(owner, announce))
    decoder._fill = fill
    decoder._can_run_ahead_vector = lambda vector: False     # the settle paths, not run-ahead verification
    monkeypatch.setattr(cohort, "notify_failure", lambda: calls.append("retire cohort"))
    assert decoder.round() == []
    # The continuing lane's count waits for its next verify or the commit before another operation.
    assert calls == [("verify", 0, (0, 12, 10)), ("emit", 0, (11,))] and owner.decided == (0, ((0, 1),))

    # Two decoding requests plus a filling request are enough to bypass. The paused
    # prompt is carried into the resumed draft turn and owns a different slot.
    decoder.streams[1] = second
    decoder.filling.append(prompt)
    calls.clear()
    assert decoder.round() == []
    assert decoder.round() == []
    assert calls == [("commit", 0), ("ordinary", ((0, 13, 1), (1, 12, 1)), (11, 30)), "prompt group",
                     ("ahead", ((0, 14, 1), (1, 13, 1)), (12, 31)), "drain",
                     ("emit", 0, (12,)), ("emit", 1, (31,)), "prompt group"]
    assert first.draft_stale and second.draft_stale and decoder.draft_bypass_rounds == 2
    second.done = True  # A client-side stop retired its lane after the ahead replay launched.
    calls.clear()
    # The paused prompt's next group queues behind the verify, whose decided counts wait for the next operation; a
    # failed acknowledgment then retires the cohort after the clean vector's token was published.
    expected = ["drain", ("emit", 0, (13,)), ("window", (0, 15)), ("verify", 1, (0, 15, 13)), "prompt group",
                ("emit", 0, (14,)), ("commit", 1)]
    assert decoder.round() == []
    assert calls == expected[:-1] and owner.pending == 1 and owner.decided == (1, ((0, 1),))
    if commit_fails:
        with pytest.raises(RuntimeError, match="missing all-rank commit acknowledgment"):
            decoder._settle()
        assert calls == expected + ["retire cohort"]
        assert first.out == [10, 11, 12, 13, 14] and first.fed == 16 and owner.pending == 1
        with pytest.raises(RuntimeError, match="out of step") as broken:
            decoder.round()
        assert broken.value.__cause__ is failed and calls == expected + ["retire cohort"]
    else:
        assert decoder._settle() == []
        assert calls == expected
        assert first.out == [10, 11, 12, 13, 14] and first.fed == 16 and not first.draft_stale
        assert owner.pending is None and decoder.verify_rounds_by_active == [0, 2]
    assert second.out == [30, 31] and decoder.draft_bypass_rounds == 2


def test_load_adaptive_width_ignores_client_cancellation(monkeypatch):
    from threading import Event

    from tensorfold.families.deepseek_v4.cuda.engine import Decoder, FixedDraftDecoder, LoadAdaptiveDraftDecoder

    cancelled = Event()
    cancelled.set()
    decoder = LoadAdaptiveDraftDecoder.__new__(LoadAdaptiveDraftDecoder)
    decoder.draft_bypass_width = decoder.draft_fill_bypass_width = 2
    decoder.draft_bypass_rounds, decoder.split = 0, None
    decoder._broken, decoder.e = None, SimpleNamespace(settle_draft=lambda: None, prompt_rows=8192)
    decoder.streams = {0: SimpleNamespace(done=False, cancel=None)}
    decoder.filling = [SimpleNamespace(done=False, cancel=cancelled, prompt=[0] * 100, pos=0)]
    monkeypatch.setattr(Decoder, "round", lambda self: ["ordinary"])
    monkeypatch.setattr(FixedDraftDecoder, "round", lambda self: ["draft"])
    assert decoder.round() == ["draft"] and decoder.draft_bypass_rounds == 0
    cancelled.clear()
    assert decoder.round() == ["ordinary"] and decoder.draft_bypass_rounds == 1


def test_load_adaptive_draft_fill_width_applies_only_while_a_prompt_fills(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.engine import Decoder, FixedDraftDecoder, LoadAdaptiveDraftDecoder

    decoder = LoadAdaptiveDraftDecoder.__new__(LoadAdaptiveDraftDecoder)
    decoder.draft_bypass_width, decoder.draft_fill_bypass_width = 6, 3
    decoder.draft_bypass_rounds, decoder.split = 0, None
    decoder._broken, decoder.e = None, SimpleNamespace(settle_draft=lambda: None, prompt_rows=8192)
    lane = lambda: SimpleNamespace(done=False, cancel=None, prompt=[0] * 8300, pos=8200)   # noqa: E731
    decoder.streams = {i: lane() for i in range(2)}
    decoder.filling = [lane()]
    monkeypatch.setattr(Decoder, "round", lambda self: ["ordinary"])
    monkeypatch.setattr(FixedDraftDecoder, "round", lambda self: ["draft"])
    assert decoder.round() == ["draft"]                     # a prompt whose chunk has not paused: steady width 6
    decoder.split = ("paused", None, 0)
    assert decoder.round() == ["ordinary"]                  # 3 admitted while a chunk is paused across turns
    decoder.split = None
    decoder.filling[0].pos = 100
    assert decoder.round() == ["ordinary"]                  # more than a chunk cap left: its chunk boundaries too
    decoder.filling[0].pos = 8200
    decoder.streams[2], decoder.filling = decoder.filling[0], []
    assert decoder.round() == ["draft"]                     # the same 3 lanes once filled
    decoder.split = ("paused", None, 0)
    decoder.streams = {0: lane()}
    assert decoder.round() == ["draft"]                     # 1 admitted lane: below the fill width
    assert decoder.draft_bypass_rounds == 2


@pytest.mark.parametrize(("value", "width"), [(None, 13), ("1", 1), ("32", 32), ("33", -1), ("0", -1),
                                              ("", -1), ("7.0", -1)])
def test_experimental_draft_bypass_width_environment(monkeypatch, value, width):
    from tensorfold.families.deepseek_v4.cuda.engine import draft_schedule

    key = "TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH"
    if value is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("TENSORFOLD_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH", raising=False)
    monkeypatch.delenv("TENSORFOLD_DS41_EXPERIMENT_DRAFT_DEPTHS", raising=False)
    if width == -1:
        with pytest.raises(ValueError, match="must be an integer from 1 to 32"):
            draft_schedule(None)
    else:
        assert draft_schedule(None) == ((5, 4, 4, 3, 3, 3, 3, 3, 2, 2, 3, 3), (width, min(width, 6)))


def test_experimental_draft_fill_bypass_width_environment(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.engine import draft_schedule

    monkeypatch.delenv("TENSORFOLD_DS41_EXPERIMENT_DRAFT_DEPTHS", raising=False)
    monkeypatch.setenv("TENSORFOLD_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH", "3")
    monkeypatch.delenv("TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH", raising=False)
    assert draft_schedule(None)[1] == (13, 3)
    with pytest.raises(ValueError, match="requires TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH"):
        draft_schedule(2)
    monkeypatch.setenv("TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH", "6")
    assert draft_schedule(None)[1] == draft_schedule(2)[1] == (6, 3)
    monkeypatch.setenv("TENSORFOLD_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH", "0")
    with pytest.raises(ValueError, match="FILL_BYPASS_WIDTH must be an integer from 1 to 32"):
        draft_schedule(None)


def test_experimental_copy_depth_environment(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.engine import copy_depth

    key = "TENSORFOLD_DS41_EXPERIMENT_COPY_DEPTH"
    monkeypatch.delenv(key, raising=False)
    assert copy_depth() == 0
    monkeypatch.setenv(key, "15")
    assert copy_depth() == 15
    monkeypatch.setenv(key, "16")
    with pytest.raises(ValueError, match="must be an integer from 0 to 15"):
        copy_depth()


def test_vision_prefill_does_not_disable_ready_text_draft_rounds(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.engine import Decoder, FixedDraftDecoder

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder._draft_round_events = (_TimingEvent(), _TimingEvent())
    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(head=_RING_HEAD, bucket=3, **_THREE),
                                settle_draft=lambda: None)
    decoder._broken = decoder.inflight = decoder.finishing = decoder.split = None
    options = dict(draft=True, background=False, token_limit=None, head=None, pos=0, prompt=[1, 2],
                   forced=None, constraint=None, history=None, probabilities=None, sampling=None,
                   done=False, cancel=None, out=[10])
    text = SimpleNamespace(sid=0, vision=None, **options)
    image = SimpleNamespace(sid=1, vision=object(), **options)
    decoder._admitted(text)
    decoder._admitted(image)
    assert text.draft_seed and image.draft_seed       # image requests draft too
    decoder.streams, decoder.filling = {0: text}, [image]
    calls = []
    decoder._draft_entry = lambda s: s.sid
    decoder.drafted_rounds = RoundCosts()
    decoder._fixed_round = lambda active, entries, end=None, group=False, copied=None: (
        calls.append(("verify", active, entries)) or [])
    decoder._fill = lambda: calls.append(("prefill", decoder.filling[:])) or []

    def ordinary(active):
        assert active is decoder and active.filling == [image]
        return ["ordinary target result"]

    monkeypatch.setattr(Decoder, "round", ordinary)
    assert decoder.round() == []
    assert calls == [("verify", (text,), (0,)), ("prefill", [image])]
    assert text.draft_seed
    text.done = True
    assert decoder.round() == ["ordinary target result"]


def test_mixed_round_drains_old_ordinary_work_then_admits_draft_and_advances_background(monkeypatch):
    from threading import Event

    from tensorfold.cuda.streams import Stream
    from tensorfold.families.deepseek_v4.cuda.engine import Decoder, FixedDraftDecoder

    calls = []
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder._draft_round_events = (_TimingEvent(), _TimingEvent())
    decoder._broken = decoder.ahead = decoder.split = decoder._draft_round_ms = None
    decoder.eos = (99,)
    decoder.rounds = SimpleNamespace(
        add=lambda bucket, ms: calls.append(("ordinary_time", bucket, ms)),
        estimate=lambda bucket: 13 if bucket == 2 else pytest.fail("wrong ordinary bucket"),
    )
    decoder.e = SimpleNamespace(
        _draft_verify=SimpleNamespace(head=_RING_HEAD, bucket=3, depth=3, **_THREE), context=128,
        graphs=None,
        target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0], 1: [1], 2: [2]})),
    )

    def stream(sid, out, *, draft_seed=False, **options):
        value = Stream([1] * (63 if sid == 2 else 12), 9, sid=sid, out=out, **options)
        value.slot, value.forced = sid, None
        value.draft_seed = draft_seed
        return value

    ordinary = stream(1, [4], background=True, emit=lambda values: calls.append(("emit", values)))
    retired = stream(9, [5], background=True, emit=lambda _values: pytest.fail("emitted a stale lane"))
    joining = stream(0, [6], draft_seed=True)
    tail = stream(2, [7], draft_seed=True)
    cancelled = stream(3, [8], draft_seed=True, cancel=Event())
    cancelled.cancel.set()
    filling = stream(4, [], background=True)
    decoder.streams = {1: ordinary, 2: tail, 3: cancelled}
    decoder.filling = [joining, filling]
    decoder.finishing = (joining, "finished prompt")
    packet = torch.tensor([[[1., 11., 0.], [1., 12., 0.]]])
    started = SimpleNamespace(elapsed_time=lambda _end: 10)
    ended = SimpleNamespace(synchronize=lambda: calls.append("drain"))
    decoder.inflight = ([retired, ordinary], [13, 13], packet, None, None, 0., (started, ended, 2), (), None)

    def finish_prompt(value, completed):
        assert value is joining and completed == "finished prompt"
        assert decoder.inflight is None and ordinary.out == [4, 12]
        decoder.filling.remove(value)
        decoder.streams[value.sid] = value
        calls.append("finish_prompt")
        return []

    def verify(live, entries, end=None, group=False, copied=None):
        assert live == (joining,) and entries == ((0, 12, 6),) and not group      # ordinary lanes launch next
        assert end is decoder._draft_round_events[1]       # the round's device time ends at its launch
        calls.append("verify")
        return []

    def launch(active, live, pending):
        assert active is decoder and live == [ordinary, tail] and not pending
        assert decoder.inflight is None and not tail.draft_seed
        decoder.inflight = object()
        calls.append("launch")

    def fill_prompt():
        assert decoder.finishing is None and decoder.filling == [filling]
        assert decoder._prefill_round_ms() >= 13
        calls.append("fill")
        return []

    decoder.drafted_rounds = RoundCosts()
    decoder._filled, decoder._fixed_round, decoder._fill = finish_prompt, verify, fill_prompt
    monkeypatch.setattr(Decoder, "_launch", launch)
    assert decoder.round() == [cancelled]
    assert calls == ["drain", ("ordinary_time", 2, 10), ("emit", [12]), "finish_prompt", "verify", "launch", "fill"]
    assert joining.draft_seed and cancelled.done and decoder._draft_round_ms is None


def test_verify_owner_keeps_a_depth_per_vector_width_and_bounds_commits_by_that_width():
    from tensorfold.families.deepseek_v4.cuda.dspark_graph import FixedVerifyOwner, VerifyEntry
    DRAFT_DEPTHS = (5, 4, 3, 2, 1)
    DRAFT_SHAPES = tuple(enumerate(DRAFT_DEPTHS, 1))
    spec, head, ran, committed = SimpleNamespace(commit=lambda *_: None), object(), [], []
    shapes = [SimpleNamespace(bucket=b, depth=d, rows=d + 1, tokens=b * (d + 1), sizes=(b * (d + 1),), given=False,
                              spec=spec, head=head, index_context=64, scratch=7,
                              target=SimpleNamespace(device=torch.device("cpu")),
                              run=lambda entries, expert_sample=0, b=b: ran.append((b, len(entries))) or "output",
                              commit_checked=lambda slots, counts: committed.append(counts[:2].tolist()))
              for b, d in DRAFT_SHAPES]
    owner = FixedVerifyOwner(*shapes)
    assert owner.bucket == 5 and owner.depth == max(DRAFT_DEPTHS) == 5
    assert [owner.depth_for(width) for width in range(1, 6)] == list(DRAFT_DEPTHS)
    entries = (VerifyEntry(0, 10, 1), VerifyEntry(1, 20, 2))
    assert owner.verify_batch(0, entries) == "output" and ran == [(2, 2)]
    with pytest.raises(ValueError, match="consumed counts"):
        owner.commit_batch(0, ((0, 6), (1, 1)))            # a width-two vector verifies five rows per stream
    owner.commit_batch(0, ((0, 5), (1, 1)))
    assert committed == [[5, 1]] and owner.pending is None
    with pytest.raises(ValueError, match="consecutive widths"):
        FixedVerifyOwner(shapes[0], shapes[2])


@pytest.mark.parametrize(("depth", "context", "at", "admitted"), [
    (5, 63, 57, True),      # anchor and five target verification rows fit
    (5, 63, 58, False),     # the page rounds up past the context limit
    (4, 63, 58, True),      # both the draft and verification fit exactly
    (1, 63, 59, False),     # the drafter still computes five bidirectional rows
    (5, 128, 58, True),     # the last verification row fits the only owned page
    (5, 128, 59, False),    # the context fits the block but the owned page does not
])
def test_draft_admission_respects_context_and_owned_page_edges(depth, context, at, admitted):
    from tensorfold.families.deepseek_v4.cuda.engine import FixedDraftDecoder

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.e = SimpleNamespace(context=context, _draft_verify=SimpleNamespace(depth=depth),
                                target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0]})))
    stream = SimpleNamespace(prompt=[1] * at, out=[2], slot=0)

    assert decoder._draft_entry(stream) == ((0, at, 2) if admitted else None)


def test_a_full_verify_vector_drafts_three_streams_and_the_others_resume_later():
    from tensorfold.cuda.streams import Stream
    from tensorfold.families.deepseek_v4.cuda.engine import FixedDraftDecoder

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(head=_RING_HEAD, bucket=3))
    decoder._draft_entry = lambda stream: stream.sid
    decoder.streams = {}
    for sid in range(5):
        value = Stream([1] * 10, count=8, sid=sid, out=[10], background=sid == 0)
        value.forced = value.head = None
        value.pos = 0
        decoder._admitted(value)
        assert value.draft_seed                     # background streams draft too
        decoder.streams[sid] = value
    # Foreground streams take the vector first, in stream order; the rest decode ordinarily and stay eligible.
    ready, ordinary, cancelled = decoder._decode_groups()
    assert [s.sid for s, _ in ready] == [1, 2, 3] and not cancelled
    assert [s.sid for s in ordinary] == [0, 4]
    decoder.streams[4].draft_stale = True           # it decoded ordinarily: its window must restart
    del decoder.streams[2]
    ready, ordinary, _ = decoder._decode_groups()
    assert [s.sid for s, _ in ready] == [1, 3, 4] and [s.sid for s in ordinary] == [0]
    # A current window outranks a stale one among foreground streams; background still comes last.
    decoder.streams[5] = decoder.streams.pop(4)
    decoder.streams[5].sid = 5
    decoder.streams[6] = Stream([1] * 10, count=8, sid=6, out=[10])
    decoder.streams[6].forced = decoder.streams[6].head = None
    decoder.streams[6].pos = 0
    decoder._admitted(decoder.streams[6])
    ready, ordinary, _ = decoder._decode_groups()
    assert [s.sid for s, _ in ready] == [1, 3, 6] and [s.sid for s in ordinary] == [0, 5]
    # Back within one vector: every eligible stream drafts again, the background one included.
    del decoder.streams[1], decoder.streams[3]
    ready, ordinary, _ = decoder._decode_groups()
    assert [s.sid for s, _ in ready] == [0, 5, 6] and not ordinary


def test_a_stream_without_draft_room_stops_drafting_for_good():
    from tensorfold.cuda.streams import Stream
    from tensorfold.families.deepseek_v4.cuda.engine import FixedDraftDecoder

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(head=_RING_HEAD, bucket=3))
    decoder._draft_entry = lambda stream: None
    value = Stream([1] * 10, count=8, sid=0, out=[10])
    value.forced = value.head = None
    value.pos = 0
    decoder._admitted(value)
    decoder.streams = {0: value}
    ready, ordinary, _ = decoder._decode_groups()
    assert not ready and ordinary == [value] and not value.draft_seed


def test_resumed_streams_restart_their_draft_windows_on_every_rank_before_the_vector():
    from tensorfold.families.deepseek_v4.cuda.engine import FixedDraftDecoder, OP_DRAFT_WINDOW

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    sent = []
    decoder.e = SimpleNamespace(announce=lambda op, count, *, ids: sent.append((op, count, list(ids))))
    current = SimpleNamespace(slot=0, draft_stale=False)
    resumed = SimpleNamespace(slot=2, draft_stale=True)
    tail = SimpleNamespace(slot=3, draft_stale=True, draft_window_from=1215)
    decoder._restart_windows([(current, (0, 40, 7)), (resumed, (2, 300, 9)), (tail, (3, 1255, 4))])
    assert sent == [(OP_DRAFT_WINDOW, 2, [2, 300, 3, 1215])] and not resumed.draft_stale
    assert not tail.draft_stale and tail.draft_window_from is None
    decoder._restart_windows([(current, (0, 41, 7)), (resumed, (2, 304, 9))])
    assert len(sent) == 1                           # nothing stale: no extra control frame


def test_draft_window_frame_is_validated_and_applied_on_each_rank():
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine, OP_DRAFT_WINDOW

    engine = DS41Engine.__new__(DS41Engine)
    applied = []
    engine._draft_verify = SimpleNamespace(
        pending=None, shape=SimpleNamespace(scratch=3),
        head=SimpleNamespace(restart_window=lambda slots, starts: applied.append((slots, starts))))
    assert engine._run(OP_DRAFT_WINDOW, 2, 0, 0, 0, [0, 40, 2, 300]) is None
    assert applied == [([0, 2], [40, 300])]
    for count, ids in ((1, [3, 10]), (1, [0, -1]), (2, [0, 1]), (0, [])):
        with pytest.raises(ValueError, match="window frame"):
            engine._run(OP_DRAFT_WINDOW, count, 0, 0, 0, ids)


@pytest.mark.parametrize("op,slot_arg", [("OP_RESTORE", "a"), ("OP_COPY", "b"), ("OP_HRESTORE", "b")])
def test_prefix_ops_that_refill_a_slot_clear_its_draft_window(op, slot_arg):
    from tensorfold.families.deepseek_v4.cuda import engine as module
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    engine = DS41Engine.__new__(DS41Engine)
    reset, ran = [], []
    truncated = []
    engine._draft_verify = SimpleNamespace(pending=None, head=SimpleNamespace(
        reset_slot=reset.append, truncate=lambda slot, position: truncated.append((slot, position))))
    engine.prefix = SimpleNamespace(run=lambda *frame: ran.append(frame) or 900)
    code = getattr(module, op)
    engine._run(code, 4, 6, 0, 0, [])
    assert ran and reset == [4 if slot_arg == "a" else 6] and not truncated
    if op == "OP_RESTORE":                    # the slot's own chain (c=1): rows below the snapshot stay
        reset.clear()
        engine._run(code, 4, 6, 1, 0, [])
        assert reset == [] and truncated == [(4, 900)]
    reset.clear()
    from tensorfold.families.gemma4.sm70.ops import OP_SNAP
    engine._run(OP_SNAP, 4, 6, 1, 0, [])     # a snapshot only reads the slot
    assert reset == []


def test_draft_head_window_masks_rows_before_a_restart():
    from tensorfold.families.deepseek_v4.cuda.dspark_head import WINDOW, DSparkHead

    head = DSparkHead.__new__(DSparkHead)
    head.device = torch.device("cpu")
    head.window_start = torch.zeros(4, dtype=torch.int64)
    head.coverage = {}
    head.ring = torch.ones(4, 3, 256, 1, dtype=torch.float16)
    slots, anchors = torch.tensor([1, 2]), torch.tensor([200, 60])
    at, live = head._window(slots, anchors)
    assert at[0, 0] == 200 - WINDOW and live[0].all() and live[1].sum() == 60   # a short prompt: rows >= 0
    head.restart_window([1], [190])
    _, live = head._window(slots, anchors)
    assert live[0].sum() == 10 and live[0, -10:].all() and live[1].sum() == 60
    head.reset_slot(1)
    assert head.window_start.tolist() == [0, 0, 0, 0] and not head.ring[1].any()


def test_cold_long_prompt_seeds_the_whole_draft_window_across_singleton_tail():
    from tensorfold.cuda.streams import Stream
    from tensorfold.families.deepseek_v4.cuda.engine import FixedDraftDecoder
    from tensorfold.families.deepseek_v4.cuda.prefix import chunk_end, chunk_splits

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    tapped = []

    def step(entries, ids, logits_rows, flags, *, tap_from=None):
        (slot, start, rows), = entries
        assert slot == 0 and rows == len(ids) and flags == 0
        if tap_from is not None:
            tapped.extend(range(start + tap_from, start + rows))

    decoder.e = SimpleNamespace(step=step)
    prompt_length = 24 * 8192 + 1
    stream = Stream([10] * prompt_length, count=32)
    stream.forced = stream.head = None
    stream.slot = stream.pos = 0
    decoder._admitted(stream)
    bounds = chunk_splits([], stream.pos, prompt_length, 8192)
    assert bounds[-1] == prompt_length - 1
    start = stream.pos
    while start < prompt_length:
        stop = chunk_end(bounds, start, prompt_length)
        decoder._text_chunk(stream, start, stop, stop == prompt_length, 0)
        start = stop
    assert stream.draft_seed
    assert tapped == list(range(prompt_length - 128, prompt_length))


@pytest.mark.parametrize("pause_after_units", [0, 20])
def test_singleton_tap_packet_bypasses_decode_graph_and_seeds_draft_head(pause_after_units):
    import array

    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine, F_DRAFT_TAPS, OP_LAYERS, OP_STEP, _HEAD

    engine = DS41Engine.__new__(DS41Engine)
    engine.rank, engine.world, engine.slots, engine.units = 0, 8, 4, 80
    engine.geometry = SimpleNamespace(hidden=8)
    engine.expert_observer = None
    engine.part = engine.layer_marks = None
    frames, seeded, graph_calls, segments = [], [], [], []
    engine.pipes = SimpleNamespace(send=frames.append)

    def taps(state, stop, indices, out, marks):
        assert state["step"].positions.tolist() == [65]
        assert indices.tolist() == [0] and marks is None
        out.fill_(7)
        segments.append(stop)

    def insert_context(slots, values, positions):
        seeded.append((slots.tolist(), positions.tolist(), values.tolist()))

    engine._draft_verify = SimpleNamespace(
        pending=None, head=SimpleNamespace(insert_context=insert_context, note_rows=lambda *args: None),
    )
    engine.target = SimpleNamespace(
        device=torch.device("cpu"), pool=SimpleNamespace(owned={2: [12, 13]}),
        begin=lambda step: {"step": step}, layers_with_draft_taps=taps,
        end=lambda _state, rows: rows.tolist(),
    )
    engine.coll = SimpleNamespace(gather=lambda value: value)
    engine.graphs = SimpleNamespace(sizes=(1,), run=lambda *args, **kwargs: graph_calls.append(args) or "graph")

    result = engine.step([(2, 65, 1)], [10], [0], pause_after_units, tap_from=0)
    if pause_after_units:
        assert result is None and not seeded and engine.part[2] == (2,)
        assert engine.announce(OP_LAYERS, 80) == [0]
        assert engine.part is None and segments == [pause_after_units, 80]
    else:
        assert result == [0] and segments == [80]
    assert not graph_calls
    assert seeded == [([2], [65], [[7.0] * 24])]
    payload = array.array("i", [2, 65, 1, 10, 0, 0]).tobytes()
    assert frames[0] == _HEAD.pack(OP_STEP, 1, 1, 1, F_DRAFT_TAPS | pause_after_units) + payload
    assert engine.step([(2, 65, 1)], [10], [0]) == "graph"
    assert len(graph_calls) == 1


def test_image_prompt_tail_taps_its_image_and_text_rows_into_the_draft_head():
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine, F_IMAGE
    from tensorfold.families.deepseek_v4.cuda.vision import IMAGE_TOKEN_ID, OUT_DIM

    engine = DS41Engine.__new__(DS41Engine)
    engine.rank, engine.world, engine.slots, engine.units, engine.vocab = 0, 8, 4, 80, 1000
    engine.geometry = SimpleNamespace(hidden=8)
    engine.expert_observer = None
    engine.part = engine.layer_marks = None
    engine.pipes = SimpleNamespace(send=lambda _frame: None)
    engine.image_features = torch.zeros(2, OUT_DIM, dtype=torch.float16)
    seen, seeded = {}, []

    def begin(step):
        seen.update(ids=step.ids.tolist(), image=step.image.tolist(), image_rows=step.image_rows.tolist())
        return {"step": step}

    def taps(state, stop, indices, out, marks):
        assert indices.tolist() == [1, 2, 3] and stop == 80
        out.fill_(3)

    def insert_context(slots, values, positions):
        seeded.append((slots.tolist(), positions.tolist()))

    engine._draft_verify = SimpleNamespace(pending=None, head=SimpleNamespace(insert_context=insert_context,
                                                                          note_rows=lambda *args: None))
    engine.target = SimpleNamespace(device=torch.device("cpu"), pool=SimpleNamespace(owned={1: [0]}),
                                    begin=begin, layers_with_draft_taps=taps, end=lambda _state, rows: rows.tolist())
    engine.coll = SimpleNamespace(gather=lambda value: value)
    engine.graphs = SimpleNamespace(sizes=(1,), run=lambda *args, **kwargs: pytest.fail("an image chunk replayed"))
    # Rows 1 and 2 are image span rows (prompt-cache ids >= vocab); the tap window covers rows 1-3.
    assert engine.step([(1, 10, 4)], [5, 1001, 1002, 7], [3], F_IMAGE, tap_from=1) == [3]
    assert seen == {"ids": [5, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 7], "image": [False, True, True, False],
                    "image_rows": [1, 2]}
    assert seeded == [([1, 1, 1], [11, 12, 13])]


def test_draft_trace_distinguishes_shadow_admission_and_active_fallback(monkeypatch):
    from tensorfold.cuda.streams import Stream
    from tensorfold.families.deepseek_v4.cuda import engine

    def stream(**options):
        result = Stream([10] * 192, count=32, **options)
        result.forced = result.head = None
        result.pos = 0
        return result

    decoder = engine.FixedDraftDecoder.__new__(engine.FixedDraftDecoder)
    monkeypatch.setattr(engine, "TRACE_DRAFT", False)
    hidden = stream()
    decoder._admitted(hidden)
    assert hidden.draft_seed and "dspark_admission" not in hidden.stats()

    monkeypatch.setattr(engine, "TRACE_DRAFT", True)
    excluded = stream(sampling=SimpleNamespace(temperature=float("nan")))
    excluded.head, excluded.pos = object(), len(excluded.prompt)
    shadow = engine.Decoder.__new__(engine.Decoder)
    shadow._admitted(excluded)
    assert excluded.stats()["dspark_shadow"]
    assert excluded.stats()["dspark_admission"] == ("sampling",)

    eligible = stream()
    decoder._admitted(eligible)
    assert eligible.stats()["dspark_admission"] == ()
    assert "dspark_shadow" not in eligible.stats()
    monkeypatch.setattr(engine.Decoder, "_launch", lambda *_args: None)
    decoder._launch([eligible], {})
    assert eligible.draft_seed and eligible.draft_stale
    assert eligible.stats()["dspark_fallback"] == "ordinary_decode"


def test_paused_prefill_disjointness_is_checked_before_vector_transport():
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine, OP_DRAFT_VERIFY_BATCH

    engine = DS41Engine.__new__(DS41Engine)
    engine.part = (object(), object(), (4, 8))
    engine._draft_verify = SimpleNamespace(head=_RING_HEAD, bucket=3, pending=None)
    engine.pipes = SimpleNamespace(send=lambda _frame: pytest.fail("overlapping verify reached followers"))
    assert engine._check_draft_vector(OP_DRAFT_VERIFY_BATCH, 0, 2, 0, 0, (3, 14, 5, 7, 9, 2)) == (
        engine._draft_verify, 3,
    )
    with pytest.raises(RuntimeError, match="overlaps a paused prompt slot"):
        engine.announce(OP_DRAFT_VERIFY_BATCH, 0, 2, ids=(3, 14, 5, 8, 9, 2))


def test_paused_prefill_check_reads_entry_slots_not_sampling_words():
    """Production crash: a paused prompt in slot 0 while a top_p=1.0 sampled lane verifies. Its device-sampling
    words (shift word 0) follow the entries and must not be read as slots."""
    from tensorfold.cuda.device_sampling import WORDS, row_words
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine, OP_DRAFT_VERIFY_BATCH

    engine = DS41Engine.__new__(DS41Engine)
    engine.part = (object(), object(), (0,))
    engine._draft_verify = SimpleNamespace(head=_RING_HEAD, bucket=3, pending=None)
    sampling = SimpleNamespace(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, seed=12345, min_log=float("-inf"))
    words = row_words(sampling)
    assert len(words) == WORDS and 0 in words[::3]
    assert engine._check_draft_vector(OP_DRAFT_VERIFY_BATCH, 0, 1, 0, 1, (3, 14, 5, *words)) == (
        engine._draft_verify, 3,
    )
    with pytest.raises(RuntimeError, match="overlaps a paused prompt slot"):
        engine._check_draft_vector(OP_DRAFT_VERIFY_BATCH, 0, 1, 0, 1, (0, 14, 5, *words))


def test_engine_ordinary_announce_keeps_its_existing_wire(monkeypatch):
    import array

    from tensorfold.families.deepseek_v4.cuda.engine import _HEAD, DS41Engine, OP_ATTACH, OP_DRAFT_VERIFY_BATCH

    engine = DS41Engine.__new__(DS41Engine)
    sent = []
    engine.pipes = SimpleNamespace(send=sent.append)
    monkeypatch.setattr(engine, "_attach", lambda slot, tokens: (slot, tokens))
    assert engine.announce(OP_ATTACH, 2, 64) == (2, 64)
    assert sent == [_HEAD.pack(OP_ATTACH, 2, 64, 0, 0) + array.array("i").tobytes()]
    with pytest.raises(ValueError, match="control frame"):
        engine.announce(OP_DRAFT_VERIFY_BATCH, 0, 1, ids=(0, 1, 2))
    assert len(sent) == 1


def _sampled_rows(*rows):
    return torch.tensor(rows, dtype=torch.float32)


def test_sampled_verify_keeps_the_target_law_for_point_mass_proposals(cpu_effective_rows):
    from tensorfold.engine.exact_sampling import Sampling
    from tensorfold.families.deepseek_v4.cuda.dspark_serving import decide_sampled

    first = [2., 1., 0., -1., -3.]
    second = [0., 3., 1., 0., 0.]
    logits = _sampled_rows(first, second, second, second)
    target = torch.softmax(torch.tensor(first, dtype=torch.float64), -1).numpy()
    draws, followers = 6000, {}
    counts = [0] * 5
    for seed in range(draws):
        chosen = decide_sampled(Sampling(seed, temperature=1.0, top_k=0, top_p=1.0), logits, 7, [1, 1, 1], 40, 8, ())
        assert 1 <= len(chosen) <= 4
        counts[chosen[0]] += 1
        if chosen[0] == 1 and len(chosen) > 1:
            followers[chosen[1]] = followers.get(chosen[1], 0) + 1
    # Pearson chi-square with 4 degrees of freedom: p = 1e-4 at 23.5.
    chi = sum((c - draws * p) ** 2 / (draws * p) for c, p in zip(counts, target))
    assert chi < 23.5, (counts, chi)
    # The accepted first proposal's child follows the second row's law.
    law = torch.softmax(torch.tensor(second, dtype=torch.float64), -1).numpy()
    n = sum(followers.values())
    chi = sum((followers.get(t, 0) - n * p) ** 2 / (n * p) for t, p in enumerate(law))
    assert chi < 23.5, (followers, chi)


def test_sampled_verify_emits_the_serial_decoders_draws(cpu_effective_rows):
    from tensorfold.cuda.sampling import sample_rows
    from tensorfold.engine.exact_sampling import Sampling
    from tensorfold.families.deepseek_v4.cuda.dspark_serving import decide_sampled

    g = torch.Generator().manual_seed(9)
    for seed in range(200):
        policy = Sampling(seed, temperature=1.0, top_k=0, top_p=0.95)
        logits = torch.randn((4, 32), generator=g) * 2
        serial = [sample_rows(logits[j:j + 1], [41 + j], policy)[0] for j in range(4)]
        drafts = [serial[0], serial[1], (serial[2] + 1) % 32] if seed % 2 else [serial[0], (serial[1] + 1) % 32, 0]
        chosen = decide_sampled(policy, logits, 7, drafts, 40, 8, ())
        assert chosen == serial[:len(chosen)]
        assert len(chosen) == (3 if seed % 2 else 2)


def test_sampled_verify_honors_filters_room_and_end_tokens(cpu_effective_rows):
    from tensorfold.engine.exact_sampling import Sampling
    from tensorfold.families.deepseek_v4.cuda.dspark_serving import decide_sampled

    peaked = [2., 1., 0., -1., -3.]                # p(0) ~ 0.64: top_p 0.5 keeps only token 0
    logits = _sampled_rows(peaked, peaked, peaked, peaked)
    for seed in range(50):
        narrow = Sampling(seed, temperature=1.0, top_k=0, top_p=0.5)
        assert decide_sampled(narrow, logits, 7, [1, 0, 0], 40, 8, ()) == [0]
        assert decide_sampled(narrow, logits, 7, [0, 0, 0], 40, 8, ()) == [0, 0, 0, 0]
        assert decide_sampled(narrow, logits, 7, [0, 0, 0], 40, 2, ()) == [0, 0]
        assert decide_sampled(narrow, logits, 7, [0, 0, 0], 40, 8, (0,)) == [0]
    with pytest.raises(ValueError, match="geometry"):
        decide_sampled(Sampling(1, temperature=1.0, top_k=0, top_p=1.0), logits[:3], 7, [0, 0, 0], 40, 8, ())


def test_fixed_round_draws_sampled_lanes_on_the_device_and_commits_the_serial_tokens():
    from tensorfold.cuda.streams import Stream
    from tensorfold.engine.exact_sampling import Sampling
    from tensorfold.cuda.device_sampling import WORDS, row_words
    from tensorfold.families.deepseek_v4.cuda.engine import (
        FixedDraftDecoder, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_BATCH,
    )

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos = (99,)
    decoder.verify_rounds_by_active = [0] * 4
    decoder.accepted_by_active = [[], [0] * 4, [0] * 4, [0] * 4]
    sent = []
    policy = Sampling(3, temperature=1.0, top_k=0, top_p=0.95)
    greedy = Stream([1] * 10, 8, out=[5])
    sampled = Stream([1] * 10, 8, policy, out=[6])
    for slot, stream in enumerate((greedy, sampled)):
        stream.slot, stream.draft_seed = slot, True
    compact = clean(torch.tensor([[[1., 10., 0.], [1., 11., 0.], [1., 12., 0.], [1., 13., 0.],
                                   [1., 1., 0.], [1., 1., 0.], [1., 1., 0.], [1., 1., 0.]]]))

    def announce(op, seq, count, grammar=0, lanes=0, *, ids):
        sent.append((op, seq, count, grammar, lanes, tuple(ids)))
        if op == OP_DRAFT_VERIFY_BATCH:
            # the sampled lane's device draws: rows 0 and 1 match drafts 4, 4; row 2 draws 9, not the draft 2
            return SimpleNamespace(compact=compact, drafts=torch.tensor([[10, 11, 12], [4, 4, 2]]),
                                   sampled=torch.tensor([4, 4, 9, 3]))

    owner = SimpleNamespace(head=_RING_HEAD, next_sequence=4, depth=3, bucket=3, **_THREE)
    decoder.e = SimpleNamespace(_draft_verify=owner, context=64, settle_draft=deferred(owner, announce),
                                target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0], 1: [1]})),
                                announce=announce)
    lanes = [greedy, sampled]
    entries = [decoder._draft_entry(stream) for stream in lanes]
    decoder._fixed_round(lanes, entries)
    op, _, _, grammar, device, ids = sent[0]
    assert (op, grammar, device) == (OP_DRAFT_VERIFY_BATCH, 0, 0b10)
    assert list(ids[6:]) == row_words(policy) and len(ids) == 6 + WORDS
    # Both lanes continue: their counts wait for the next verify (or the commit before another operation).
    assert len(sent) == 1 and owner.decided == (4, ((0, 4), (1, 3)))
    decoder.e.settle_draft()
    assert sent[1] == (OP_DRAFT_COMMIT_BATCH, 4, 2, 0, 0, (0, 4, 1, 3))
    assert greedy.out == [5, 10, 11, 12, 13] and sampled.out == [6, 4, 4, 9]


def test_fixed_round_runs_the_next_verify_ahead_on_device_decisions_until_a_lane_can_end():
    from tensorfold.cuda.streams import Stream
    from tensorfold.families.deepseek_v4.cuda.dspark_graph import VerifyOutput
    from tensorfold.families.deepseek_v4.cuda.engine import (
        FixedDraftDecoder, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_VERIFY_BATCH,
    )

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos = (99,)
    decoder.verify_rounds_by_active = [0, 0]
    decoder.accepted_by_active = [[], [0] * 4]
    decoder._broken = decoder.inflight = decoder.split = decoder.finishing = None
    decoder.filling = []
    lane = Stream([1] * 10, 12, out=[5])
    lane.slot, lane.draft_seed, lane.forced, lane.draft_stale = 0, True, None, False
    decoder.streams = {0: lane}
    target = lambda q: 100 + q          # the target's token after position q; each block keeps two drafts
    sent, device = [], {}

    def block(position, accepted=None):
        device["at"] = position
        rows = [target(position + 1 + j) for j in range(4)]
        return VerifyOutput(clean(torch.tensor([[[1., float(t), 0.] for t in rows]])),
                            torch.tensor([[rows[0], rows[1], 7]]), None, accepted=accepted)

    def announce(op, seq, count, c=0, d=0, *, ids):
        sent.append((op, seq, tuple(ids)))
        if op == OP_DRAFT_VERIFY_BATCH:
            owner.pending, owner.next_sequence = (seq, (0,)), seq + 1
            return block(ids[1])
        if op == OP_DRAFT_VERIFY_AHEAD:     # the device keeps the anchor and two drafts, within the room
            assert d == device["at"] + 2 * 4     # the class covers a whole committed block, then a verified one
            kept = min(3, ids[0])
            owner.pending, owner.next_sequence = (seq, (0,)), seq + 1
            return block(device["at"] + kept, (torch.tensor([kept]), None))
        assert op == OP_DRAFT_COMMIT_BATCH
        owner.pending = None

    owner = SimpleNamespace(head=_RING_HEAD, next_sequence=0, depth=3, bucket=1, **_THREE,
                            pending=None, settle_rooms=None, locate=lambda positions: located.append(positions),
                            ahead_end=lambda: device["at"] + 2 * 4)
    located = []
    decoder.e = SimpleNamespace(_draft_verify=owner, context=64, part=None, settle_draft=deferred(owner, announce),
                                target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0]})), announce=announce)
    assert decoder.round() == [] and decoder.round() == [] and decoder.round() == []
    assert decoder.round() == [lane]
    # Each AHEAD frame decides the vector in flight under the room before its tokens: the host's same decision.
    assert sent == [(OP_DRAFT_VERIFY_BATCH, 0, (0, 10, 5)), (OP_DRAFT_VERIFY_AHEAD, 1, (11, 1, 99)),
                    (OP_DRAFT_VERIFY_AHEAD, 2, (8, 1, 99)), (OP_DRAFT_VERIFY_AHEAD, 3, (5, 1, 99)),
                    (OP_DRAFT_COMMIT_BATCH, 3, (0, 2))]
    assert lane.out == [5, *range(111, 122)] and lane.fed == 21 and lane.done
    assert located == [{0: 13}, {0: 16}, {0: 19}] and decoder.vector is None
    assert decoder.accepted_by_active[1] == [0, 0, 4, 0]


def _idle_grammar_lanes(fail_at=None):
    """A decoder over two lanes whose drafts are all the target's tokens (q + 100 after position q), and the frames it
    sends: a free lane, and one whose idle grammar's trigger is 115 and whose ``advance`` fails at ``fail_at``."""
    from tensorfold.cuda.streams import Stream
    from tensorfold.engine.grammar import Window
    from tensorfold.families.deepseek_v4.cuda.engine import (
        FixedDraftDecoder, OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_VERIFY_BATCH,
    )

    class Grammar:
        triggers, active, seen = (115,), False, ()

        def idle(self):
            return not self.active

        def advance(self, tokens):
            if fail_at in tokens:
                raise ValueError("the reply's grammar failed")
            self.seen = (*self.seen, *tokens)
            self.active |= 115 in tokens

        def window(self, tokens, parents):
            assert self.active          # an idle lane's reachable rows never read the grammar
            return Window(tokens, parents)

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos = (99,)
    decoder.verify_rounds_by_active = [0] * 3
    decoder.accepted_by_active = [[], [0] * 4, [0] * 4]
    decoder._broken = decoder.inflight = decoder.split = decoder.finishing = None
    decoder.filling = []
    free = Stream([1] * 10, 40, out=[5])
    ruled = Stream([1] * 10, 40, constraint=Grammar(), out=[5])
    for slot, lane in enumerate((free, ruled)):
        lane.slot, lane.draft_seed, lane.forced, lane.draft_stale = slot, True, None, False
    decoder.streams = {0: free, 1: ruled}
    sent, at = [], [10, 10]

    def block(accepted=None, full=None):
        rows = [[101 + p + j for j in range(4)] for p in at]
        packet = torch.tensor([[[1., float(t), 0.] for row in rows for t in row]])
        return VerifyOutput(clean(packet), torch.tensor([row[:3] for row in rows]), None, full_logits=full,
                            accepted=accepted)

    def announce(op, seq, count, c=0, d=0, *, ids):
        sent.append((op, seq, c, tuple(ids)))
        owner.pending, owner.next_sequence = (seq, (0, 1)), seq + 1
        if op == OP_DRAFT_VERIFY_BATCH:
            if owner.decided is not None:                  # the counts the frame carries lead to its entries
                assert [at[slot] + n for slot, n in owner.decided[1]] == [ids[1], ids[4]]
            owner.decided = None
            at[:] = ids[1], ids[4]
            return block(full=torch.zeros(4, 8) if c else None)
        assert op == OP_DRAFT_VERIFY_AHEAD
        ends, counts = ids[4:], []
        for i in range(2):
            row, stop = [101 + at[i] + j for j in range(4)], ids[2 * i + 1]
            hit = [j for j, t in enumerate(row) if any(stop >> e & 1 and t == end for e, end in enumerate(ends))]
            counts.append(hit[0] + 1 if hit else 4)
        at[:] = [p + n for p, n in zip(at, counts)]
        return block((torch.tensor(counts), None))

    owner = SimpleNamespace(head=_RING_HEAD, next_sequence=0, depth=3, bucket=2, **_THREE,
                            pending=None, decided=None, settle_rooms=None, locate=lambda positions: None,
                            ahead_end=lambda: max(at) + 8)
    decoder.e = SimpleNamespace(_draft_verify=owner, context=64, part=None, settle_draft=deferred(owner, announce),
                                target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0], 1: [1]})),
                                announce=announce)
    return decoder, owner, free, ruled, sent


def test_run_ahead_continues_under_an_idle_grammar_and_its_trigger_waits_one_round():
    """Two lanes, one with an idle grammar: the device ends that lane's block at the trigger token, its row in the
    successor already in flight commits nothing, and the next verify asks for its full rows at the trigger."""
    from tensorfold.families.deepseek_v4.cuda.engine import OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_VERIFY_BATCH

    decoder, _, free, ruled, sent = _idle_grammar_lanes()
    # Round 1: blocks at 10, then at 14 ahead. Round 2: the ruled lane's block ends at 115 with its successor (15) in
    # flight. Round 3: that lane waits while the free one moves on to 22; the next verify starts from 22 and 15.
    for _ in range(3):
        assert decoder.round() == []
    ahead = [frame for frame in sent if frame[0] == OP_DRAFT_VERIFY_AHEAD]
    # Bit 0: the model's end token; bit 1: the grammar's trigger, for the ruled lane only.
    assert [frame[3][1::2][:2] for frame in ahead] == [(1, 3)] * len(ahead) and ahead[0][3][4:] == (99, 115)
    assert [frame[0] for frame in sent] == [OP_DRAFT_VERIFY_BATCH, OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_VERIFY_AHEAD,
                                            OP_DRAFT_VERIFY_BATCH]
    assert sent[3][2] == 0b10 and sent[3][3][:6] == (0, 22, 122, 1, 15, 115)
    assert free.out == [5, *range(111, 127)] and ruled.out == [5, *range(111, 120)]     # no token lost or repeated
    assert ruled.constraint.seen == tuple(ruled.out[1:])


def test_a_grammar_that_fails_on_its_chosen_tokens_ends_only_its_own_run_ahead_lane():
    decoder, owner, free, ruled, _ = _idle_grammar_lanes(fail_at=113)
    assert decoder.round() == [ruled]
    assert "grammar failed" in str(ruled.error) and ruled.out == [5]        # nothing of the failed choice is published
    # The free lane keeps its tokens; in the successor already in flight the failed lane commits nothing.
    assert free.out == [5, *range(111, 115)] and owner.settle_rooms[1] == (free.count - len(free.out), 0)


def test_idle_strict_grammar_lane_uses_unmasked_choices_until_the_grammar_starts():
    xgr = pytest.importorskip("xgrammar")

    from tensorfold.engine.grammar import Grammars
    from tensorfold.families.deepseek_v4.cuda.dspark_serving import decide_unmasked
    from tensorfold.families.deepseek_v4.strict_tools_v41 import CLOSE, INVOKE_END, OPEN, Plan

    tools = [{"type": "function", "function": {"name": "now", "strict": True}}]
    plan = Plan(tools, required=False, parallel=False)
    header = plan.thinking_headers[0][len(OPEN):]
    words = ["", "thinking\n", "</think>", OPEN, header, f"{INVOKE_END}\n{CLOSE}", "invalid"]
    info = xgr.TokenizerInfo(words, xgr.VocabType.RAW, vocab_size=len(words), stop_token_ids=[0])
    grammars = Grammars(info)
    matcher = grammars.constraint(
        grammars.compile(plan.spec), think_end=2, answer_start=3,
        answer_opener=plan.opener, answer_headers=plan.thinking_headers,
        decode=lambda ids, **_kwargs: "".join(words[t] for t in ids),
    )
    matcher.advance([1])
    assert matcher.idle()
    # free thinking rows: every unmasked choice that follows its draft is kept
    rows = [(1, None), (1, None), (1, None), (1, None)]
    assert decide_unmasked(matcher, rows, 1, [1, 1, 1], 8, (0,)) == [1, 1, 1, 1]
    # a drafted </think> reaches the answer grammar: only the rows before the first constrained row are reachable
    tokens = [1, 1, 2, 3]
    window = matcher.window(tokens, [-1, 0, 1, 2])
    limit = min(window.rows[0] if window.rows else 4, len(window.tokens))
    assert 1 <= limit < 4
    rows = [(t, None) for t in tokens[1:]] + [(6, None)]
    chosen = decide_unmasked(matcher, rows, 1, tokens[1:], 8, (0,))
    assert chosen == tokens[1:limit + 1][:limit] and len(chosen) == limit
    assert matcher.observed == 1                  # the window rolled itself back
    matcher.advance(chosen)
    assert not matcher.idle() or limit == 1


def test_unmasked_streams_and_run_ahead_with_an_idle_grammar():
    from types import SimpleNamespace as NS

    from tensorfold.families.deepseek_v4.cuda.round_sampling import device_decided, needs_row, plain, unmasked

    idle = NS(idle=lambda: True)
    busy = NS(idle=lambda: False)
    stream = lambda constraint: NS(forced=None, history=None, probabilities=None, sampling=None, constraint=constraint)
    assert unmasked(stream(None)) and unmasked(stream(idle)) and not unmasked(stream(busy))
    assert unmasked(stream(NS())) is False                       # a constraint without ``idle`` is always masked
    assert plain(stream(idle)) and device_decided(stream(idle)) and not needs_row(stream(idle))
    assert not plain(stream(busy)) and needs_row(stream(busy))


def test_draft_ring_coverage_tracks_contiguous_rows_resets_and_wrap():
    from tensorfold.families.deepseek_v4.cuda.dspark_head import RING, WINDOW, DSparkHead

    head = DSparkHead.__new__(DSparkHead)
    head.device = torch.device("cpu")
    head.window_start = torch.zeros(4, dtype=torch.int64)
    head.ring = torch.zeros(4, 1, RING, 1, dtype=torch.float16)
    head.coverage = {}
    head.note_rows(1, 1000, 1200)            # prompt tail tap
    head.note_rows(1, 1200, 1210)            # verify commits extend it
    head.note_rows(1, 1210, 1215)
    # next turn resumes in place at 1215 with a 40-token tail: rows [n - WINDOW, 1215) are valid
    n = 1255
    assert head.covers(1, n - WINDOW, 1215, n)
    assert not head.covers(1, n - WINDOW, 1220, n)         # rows past the chain's end were never written
    head.note_rows(1, 1100, 1150)            # a rewrite (sibling resume) ends coverage at its own end
    assert head.coverage[1][:2] == (1000, 1150)
    head.note_rows(2, 0, 100)
    head.note_rows(2, 300, 400)              # not contiguous: older rows dropped
    assert head.coverage[2][:2] == (300, 400)
    head.note_rows(3, 0, 300)                # rows wrapped: position 10's ring row was overwritten by 266
    assert not head.covers(3, 10, 200, 210) and head.covers(3, 60, 300, 300)
    head.coverage[1] = (1000, 1215, 1215)
    head.truncate(1, 1150)                   # an in-place resume rewinds to its own snapshot
    assert head.coverage[1][:2] == (1000, 1150)
    head.restart_window([1], [1300])
    assert head.coverage[1][:2] == (1300, 1300)
    head.note_rows(1, 1300, 1340)
    head.restart_window([1], [1310])                       # a restart inside written rows keeps them covered
    assert head.coverage[1][:2] == (1310, 1340)
    assert head.masks(1, 1300) and not head.masks(1, 1310)  # a rewound resume's window from 1300 is masked
    head.reset_slot(1)
    assert 1 not in head.coverage


class _TimingEvent:
    """A CUDA timing event stand-in: drafted rounds that run beside a prompt fill time themselves on the device."""

    def record(self):
        pass

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return 30.0


def _cached_resume(**fields):
    base = dict(draft=True, token_limit=None, forced=None, constraint=None, stop_eos=True, history=None,
                probabilities=None, sampling=None, head=None, pos=1215, prompt=list(range(1255)), vision=None,
                slot=1, background=False)
    return SimpleNamespace(**(base | fields))


def _admitting_decoder(covered, masked=False):
    from tensorfold.families.deepseek_v4.cuda.engine import FixedDraftDecoder

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    asked = []
    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(head=SimpleNamespace(
        covers=lambda *args: asked.append(args) or covered, masks=lambda *args: asked.append(args) or masked)))
    return decoder, asked


def test_short_tail_keeps_the_full_window_when_the_slot_ring_holds_it():
    stream = _cached_resume()
    decoder, asked = _admitting_decoder(True)
    decoder._admitted(stream)
    assert asked == [(1, 1255 - 128, 1215, 1255), (1, 1255 - 128)]
    assert stream.draft_seed and not stream.draft_stale and stream.draft_window_from is None


def test_short_tail_without_ring_rows_drafts_from_its_own_tapped_rows(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import engine

    monkeypatch.setattr(engine, "TRACE_DRAFT", True)
    stream = _cached_resume()                 # a resume on another slot, or after ordinary rounds ended a reply
    decoder, _ = _admitting_decoder(False)
    decoder.draft_counts = {"admitted_full": 0, "admitted_partial_window": 0, "admitted_undrafted": 0}
    decoder._admitted(stream)
    assert stream.draft_seed and stream.draft_stale and stream.draft_window_from == 1215
    assert stream.dspark_admission == () and stream.dspark_fallback == "partial_window"
    decoder._admitted(_cached_resume(sampling=SimpleNamespace(temperature=float("nan"))))
    decoder._admitted(_cached_resume(pos=1000))
    assert decoder.draft_counts == {"admitted_full": 1, "admitted_partial_window": 1, "admitted_undrafted": 1}


def test_exact_repeat_without_ring_rows_drafts_from_an_empty_window():
    stream = _cached_resume(head=object(), pos=1255, slot=2)
    decoder, asked = _admitting_decoder(True)
    decoder._admitted(stream)
    assert asked[0] == (2, 1255 - 128, 1255, 1255) and stream.draft_seed and not stream.draft_stale
    decoder, _ = _admitting_decoder(False)                 # a fork into another slot: its ring is empty
    decoder._admitted(stream)
    assert stream.draft_seed and stream.draft_stale and stream.draft_window_from == 1255


def test_long_uncached_prompt_needs_no_ring_rows():
    stream = _cached_resume(pos=1000)                     # the prompt's own forward taps the whole window
    decoder, asked = _admitting_decoder(False)
    decoder._admitted(stream)
    assert asked == [(1, 1255 - 128)] and stream.draft_seed and not stream.draft_stale
    assert stream.draft_window_from is None
    # A window restarted past it (the anchor of a reply this resume rewinds) would mask its rows: restart first.
    decoder, _ = _admitting_decoder(False, masked=True)
    decoder._admitted(stream)
    assert not stream.draft_stale and stream.draft_window_from == 1255 - 128
    sent = []
    decoder.e.announce = lambda op, count, *, ids: sent.append((op, count, list(ids)))
    decoder._restart_windows([(stream, (1, 1255, 7))])
    assert sent[0][1:] == (1, [1, 1255 - 128]) and stream.draft_window_from is None


def test_ordinary_round_before_the_first_vector_restarts_at_the_anchor(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import engine

    monkeypatch.setattr(engine.Decoder, "_launch", lambda *_args: None)
    stream = _cached_resume()
    decoder, _ = _admitting_decoder(False)
    decoder._admitted(stream)
    decoder._launch([stream], {})                         # its tail rows end before the ordinary token
    assert stream.draft_stale and stream.draft_window_from is None


def test_a_timed_fixed_round_ends_its_device_time_at_the_launch_not_after_the_host_decisions():
    from tensorfold.families.deepseek_v4.cuda.engine import FixedDraftDecoder

    order = []
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder._launch_vector = lambda live, entries, copied=None: order.append("launch") or "vector"
    decoder._continue = lambda vector: order.append(("collect and decide", vector)) or ["done"]
    end = SimpleNamespace(record=lambda: order.append("end"))
    assert decoder._fixed_round(("lane",), ((0, 1, 2),), end) == ["done"]
    assert order == ["launch", "end", ("collect and decide", "vector")]
    order.clear()
    assert decoder._fixed_round(("lane",), ((0, 1, 2),)) == ["done"]
    assert order == ["launch", ("collect and decide", "vector")]


@pytest.mark.parametrize(("full", "sink"), [(0, None), (1, None), (0, "scores")])
def test_a_paused_chunks_next_group_queues_behind_the_verify_before_its_collect(full, sink):
    """The group launches once a turn: behind a vector decided on the device, before the host reads it. After its
    collect: behind a vector with full rows (a grammar's masks run on the device after the read), and a scored chunk's
    group (the host waits for the last one's scores, which would hold the vector's tokens for that group)."""
    from tensorfold.families.deepseek_v4.cuda.engine import FixedDraftDecoder

    order = []
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder._draft_round_events = (_TimingEvent(), _TimingEvent())
    decoder._broken = decoder.inflight = decoder.finishing = decoder._draft_round_ms = None
    decoder.drafted_rounds = RoundCosts()
    decoder.drafted_rounds.add(6, 31.0)
    lane = SimpleNamespace(done=False, draft_seed=True)
    chunk = (0, 9, True, sink, True)
    decoder.streams, decoder.filling, decoder.split = {0: lane}, ["prompt"], ("prompt", chunk, 4)
    decoder.e = SimpleNamespace(settle_draft=lambda: order.append("settle"),
                                _draft_verify=SimpleNamespace(tokens_for=lambda count: 6 * count))
    decoder._decode_groups = lambda: ([(lane, (0, 1, 2))], [], [])
    decoder._restart_windows = lambda ready: None
    vector = SimpleNamespace(full=full, grouped=False)
    decoder._launch_vector = lambda live, entries, copied=None: order.append("verify") or vector
    decoder._continue = lambda v: order.append("collect") or []

    def fill():
        order.append(("group", decoder._prefill_round_ms()))
        decoder.split = ("prompt", chunk, decoder.split[2] + 4)
        return []

    decoder._fill = fill
    assert decoder.round() == []
    measured = decoder._draft_round_events[0].elapsed_time(decoder._draft_round_events[1])
    after = bool(full or sink)
    assert order == (["verify", "collect", ("group", measured)] if after else ["verify", ("group", 31.0), "collect"])
    assert vector.grouped == (not after) and decoder.split[2] == 8 and decoder._draft_round_ms is None


def test_a_queued_group_leaves_room_for_the_vectors_rows_not_its_stream_count():
    """One more stream can take half as many verify rows again (10 streams of 3 rows, 11 of 4): a width not measured
    yet is bounded by the rows of the measured ones."""
    from tensorfold.families.deepseek_v4.cuda.engine import DRAFT_DEPTHS, FixedDraftDecoder

    planned = []
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(
        tokens_for=lambda count: count * (DRAFT_DEPTHS[count - 1] + 1)))
    decoder._draft_round_ms, decoder.drafted_rounds = None, RoundCosts()
    decoder.drafted_rounds.add(30, 45.0)
    decoder._launch_vector = lambda live, entries, copied=None: SimpleNamespace(full=0)
    decoder._continue = lambda vector: []
    decoder._fill = lambda: planned.append(decoder._prefill_round_ms())
    for width in (10, 11, 9):
        decoder._fixed_round(("lane",) * width, (), group=True)
    assert planned == [45.0, 66.0, 45.0]


def test_only_a_paused_prompt_on_other_slots_advances_beside_an_unsettled_vector():
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine, OP_ATTACH, OP_LAYERS

    engine = DS41Engine.__new__(DS41Engine)
    engine._draft_verify = SimpleNamespace(pending=(3, (0, 2)), decided=(3, ((0, 1), (2, 4))), settle_rooms=None)
    engine.expert_observer = None
    engine.pipes = SimpleNamespace(send=lambda frame: None)
    engine.settle_draft = lambda: settled.append(True) or setattr(engine._draft_verify, "pending", None)
    engine._layers = lambda stop: ran.append(stop)
    engine._attach = lambda slot, cap: ran.append(("attach", slot))
    settled, ran = [], []
    engine.part = (None, None, (1,))
    engine.announce(OP_LAYERS, 12)
    assert ran == [12] and not settled and engine._draft_verify.pending      # its commit rides in the next verify
    engine._run(OP_LAYERS, 14, 0, 0, 0, [])                                  # a follower takes the same frame
    with pytest.raises(RuntimeError, match="must settle its pending vector"):
        engine._run(OP_ATTACH, 5, 1, 0, 0, [])
    for part, stop in (((None, None, (2,)), 16), ((None, None, (1,)), -1), (None, 16)):
        engine.part, engine._draft_verify.pending = part, (3, (0, 2))
        with pytest.raises(RuntimeError, match="must settle its pending vector"):
            engine._run(OP_LAYERS, stop, 0, 0, 0, [])                        # its own slot, a drop, nothing paused
        settled.clear()
        engine.announce(OP_LAYERS, stop)
        assert settled


@pytest.mark.parametrize("grouped", [False, True])
def test_an_ended_reply_behind_a_queued_group_leaves_its_commit_to_the_next_operation(grouped):
    from tensorfold.cuda.streams import Stream
    from tensorfold.families.deepseek_v4.cuda.engine import FixedDraftDecoder, OP_DRAFT_COMMIT_BATCH, _Vector

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos, decoder.vector = (99,), None
    decoder.verify_rounds_by_active, decoder.accepted_by_active = [0, 0], [[], [0] * 4]
    lane, sent = Stream([1] * 10, 3, out=[5]), []
    lane.slot, lane.draft_seed = 0, True
    owner = SimpleNamespace(head=_RING_HEAD, device_settled=None)
    announce = lambda op, *a, ids=(): sent.append((op, tuple(ids)))
    decoder.e = SimpleNamespace(_draft_verify=owner, settle_draft=deferred(owner, announce), announce=announce)
    packet = torch.tensor([[[1., 10., 0.], [1., 11., 0.], [1., 12., 0.], [1., 13., 0.]]])
    output = SimpleNamespace(compact=clean(packet), drafts=torch.tensor([[10, 11, 12]]))
    vector = _Vector((lane,), ((0, 10, 5),), 0, 3, [False], 0, 0, output)
    vector.grouped = grouped
    assert decoder._collect_vector(vector) == [lane] and lane.out == [5, 10, 11]
    assert sent == ([] if grouped else [(OP_DRAFT_COMMIT_BATCH, (0, 2))])


def _serial_rows(confidence, live, budget):
    """The rule of ``shared_rows``, one draft at a time: the likeliest next draft of any lane."""
    lanes, depth = len(confidence), len(confidence[0])
    chance = [[0.0] * depth for _ in range(lanes)]
    for i in range(lanes):
        product = float(live[i])
        for j in range(depth):
            c = confidence[i][j]
            product = 0.0 if c != c else torch.tensor(product).mul(torch.sigmoid(torch.tensor(c))).item()
            chance[i][j] = product
    rows = [1] * lanes
    for _ in range(budget):
        rows[min((i for i in range(lanes) if rows[i] <= depth),
                 key=lambda i: (-chance[i][rows[i] - 1], rows[i], i))] += 1
    return rows


def test_shared_rows_go_to_the_drafts_likeliest_to_be_kept_and_lay_out_the_frame():
    """The kernel (on CUDA or under the Triton interpreter; torch operations on the CPU) against the serial rule: ties,
    NaN and infinite confidences, scratch lanes, and every row tensor of the frame."""
    import random

    from tensorfold.families.deepseek_v4.cuda.dspark_graph import shared_rows

    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    engine, head, spec, _ = owners(device)
    rng = random.Random(5)
    for bucket, depth, tokens in ((3, 5, 12), (2, 5, 3), (3, 5, 16), (1, 5, 4), (2, 3, 6)):
        shape = SpecShape(engine, head, spec, bucket, depth, engine.context, tokens=tokens)
        assert shape.shared and shape.rows == depth + 1 and shape.compact.shape == (8, bucket * (depth + 1) + 1, 3)
        for trial in range(60):
            pick = (lambda: rng.choice((-1.0, 0.0, 1.0, float("nan"), float("inf"), float("-inf")))) if trial % 3 == 0 \
                else lambda: rng.gauss(0.5, 2.0)
            confidence = [[pick() for _ in range(depth)] for _ in range(bucket)]
            slots = rng.sample(range(5), bucket)
            if trial % 4 == 1:
                slots[rng.randrange(bucket)] = shape.scratch
            live = [slot != shape.scratch for slot in slots]
            staged = torch.zeros_like(shape._staged)
            staged[:3] = torch.tensor([[rng.randrange(101) for _ in slots], [rng.randrange(9000) for _ in slots],
                                       slots])
            shape._staged.copy_(staged)
            drafts = torch.tensor([[rng.randrange(101) for _ in range(depth)] for _ in range(bucket)], device=device)
            scores = torch.tensor(confidence, dtype=torch.float32, device=device)
            want = _serial_rows(confidence, live, tokens - bucket)
            assert sum(want) == tokens
            assert shared_rows(scores, torch.tensor(live, device=device), tokens - bucket).tolist() == want
            # the frame reads rank 0's words of the gathered packet: any stride
            packed = torch.full((bucket, depth + 2), 7.0, device=device)
            packed[:, 2:] = scores
            kept = shape._share(drafts, packed[:, 2:])
            step, at, base = shape.step, 0, staged.tolist()
            assert step.qsl.tolist() == [sum(want[:i]) for i in range(bucket + 1)]
            for i, n in enumerate(want):
                block = [base[0][i], *drafts[i].tolist()][:n]
                assert step.ids[at:at + n].tolist() == block
                assert step.positions[at:at + n].tolist() == [base[1][i] + j for j in range(n)]
                assert step.token_req[at:at + n].tolist() == [i] * n
                assert step.valid[at:at + n].tolist() == [live[i]] * n
                assert kept[i].tolist() == block[1:] + [-1] * (depth + 1 - n)
                assert shape.row_of[i * (depth + 1):(i + 1) * (depth + 1)].tolist() == [
                    at + min(j, n - 1) for j in range(depth + 1)]
                at += n


def test_a_menu_runs_the_row_count_worth_most_at_its_price():
    """The kernel and the torch operations against the rule itself, over dead lanes and NaN confidences; a forced count
    overrides it."""
    import random

    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    engine, head, spec, _ = owners(device)
    rng, seen = random.Random(11), set()
    for bucket, sizes, price in ((1, (2, 3, 4, 6), 0.24), (3, (5, 9, 14), 0.3), (2, (4, 12), 0.35), (3, (6, 18), 0.1)):
        engine.target.hash_state.max_tokens = 32
        shape = SpecShape(engine, head, spec, bucket, 5, engine.context, tokens=sizes[-1], menu=(sizes[:-1], price))
        assert shape.shared and shape.sizes == sizes and [step.ids.numel() for step in shape.steps] == list(sizes)
        for trial in range(60):
            level = rng.choice((-2, 0, 2, 4))
            scores = [[float("nan") if rng.random() < 0.05 else rng.gauss(level, 1.5) for _ in range(5)]
                      for _ in range(bucket)]
            slots = rng.sample(range(5), bucket)
            if bucket > 1 and trial % 4 == 1:
                slots[rng.randrange(bucket)] = shape.scratch
            chances = []
            for slot, row in zip(slots, scores):
                product = float(slot != shape.scratch)
                for score in row:
                    product = 0.0 if score != score else product / (1 + math.exp(-score))
                    chances.append(product)
            chances.sort(reverse=True)
            worth = [sum(chance - price for chance in chances[:size - bucket]) for size in sizes]
            shape._staged.zero_()
            shape._staged[1] = 7
            shape._staged[2] = torch.tensor(slots)
            drafts = torch.arange(5 * bucket, device=device).view(bucket, 5)
            confidence = torch.tensor(scores, dtype=torch.float32, device=device)
            for forced in (None, rng.randrange(len(sizes))):
                pick = worth.index(max(worth)) if forced is None else forced
                kept = shape._share(drafts, confidence, forced)
                assert shape._flags.tolist() == [k == pick for k in range(len(sizes))]
                assert shape.step.qsl[-1].item() == sizes[pick] == bucket + int((kept >= 0).sum())
                seen.add((bucket, pick))
    assert len(seen) > 8
    for menu in (((3,), 0.0), ((3,), 1.0), ((), 0.2), ((2,), 0.2), ((9, 5), 0.2), ((12,), 0.2)):
        with pytest.raises(ValueError, match="row menu"):
            SpecShape(engine, head, spec, 2, 5, engine.context, tokens=12, menu=menu)


def test_a_frame_with_shared_rows_returns_every_lane_in_the_full_layout():
    engine, head, spec, events = owners(torch.device("cpu"))
    scores = torch.tensor([[3.0, 3.0, -4.0], [-5.0, 0.0, 0.0], [4.0, 4.0, 4.0]])
    plain = head.draft
    head.draft = lambda *args, confidence=False, **options: (
        (plain(*args, **options), scores) if confidence else plain(*args, **options))
    shape = SpecShape(engine, head, spec, 3, 3, engine.context, tokens=8)        # three anchors, five drafts of nine
    output = shape.run((VerifyEntry(2, 126, 11), VerifyEntry(0, 40, 20), VerifyEntry(3, 5, 30)))
    step = engine.target.last
    drafts = plain(torch.tensor([11, 20, 30]), None, None, lambda ids: ids[:, None].half(), lambda x: x, depth=3)
    first, second, third = drafts.tolist()
    assert step.qsl.tolist() == [0, 3, 4, 8] and step.token_req.tolist() == [0, 0, 0, 1, 2, 2, 2, 2]
    assert step.ids.tolist() == [11, *first[:2], 20, 30, *third]
    assert step.positions.tolist() == [126, 127, 128, 40, 5, 6, 7, 8]
    assert output.drafts.tolist() == [[*first[:2], -1], [-1] * 3, third]
    # each output row reads its verify row; a lane's rows past its end repeat its last one and are never reached
    ids = [11, *first[:2], first[1], *[20] * 4, 30, *third]
    assert output.local_logits[:, 0].tolist() == [float(t) for t in ids] and output.compact.shape == (8, 13, 3)
    assert head.rotary[2, [126, 127, 128]].tolist() == [126, 127, 128] and head.rotary[0, 40] == 40
    # acceptance stops where the verified drafts do, whatever the rows past them hold
    compact = torch.zeros(8, 13, 3)
    tokens = [*first[:2], 7, 7, 1, 1, 1, 1, *third, 9]
    compact[:, :12, 1] = torch.tensor(tokens, dtype=torch.float32)
    lanes = lambda *v: torch.tensor(v)
    counts = shape.accept(VerifyOutput(compact, output.drafts, None), None, lanes(-1, -1, -1), lanes(9, 9, 9),
                          lanes(0, 0, 0), torch.empty(0, dtype=torch.int64), 3)
    assert counts.tolist() == [3, 1, 4] and shape._staged[0].tolist() == [7, 1, 9]
    for tokens in (3, 13, True):
        with pytest.raises(ValueError, match="at least one draft and at most every draft"):
            SpecShape(engine, head, spec, 3, 3, engine.context, tokens=tokens)


def test_a_lane_is_decided_from_the_rows_its_vector_verified():
    """Three lanes of one shared vector: two drafts verified and kept, none verified, and a grammar lane that must see
    only its verified drafts."""
    from tensorfold.cuda.streams import Stream
    from tensorfold.families.deepseek_v4.cuda.engine import FixedDraftDecoder, _Vector

    seen = []

    class Constraint:
        triggers, waits = (), False

        def window(self, tokens, parents):
            seen.append(list(tokens))
            return SimpleNamespace(tokens=tokens, rows=())

        def advance(self, tokens):
            seen.append(list(tokens))

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos, decoder._broken, decoder.vector = (99,), None, None
    decoder.verify_rounds_by_active, decoder.accepted_by_active = [0] * 4, [[]] + [[0] * 4 for _ in range(3)]
    lanes = [Stream([1, 2], 20, out=[5]) for _ in range(3)]
    for slot, lane in enumerate(lanes):
        lane.slot = slot
    lanes[2].constraint = Constraint()
    owner = SimpleNamespace(head=_RING_HEAD, **_THREE, decided=None, device_settled=None, pending_positions={})
    owner.decide = lambda sequence, decisions: setattr(owner, "decided", decisions)
    decoder.e = SimpleNamespace(_draft_verify=owner, full_sampler=None)
    rows = torch.zeros(12, 3)
    rows[:, 0], rows[:, 1] = 1.0, torch.tensor([10., 11., 12., 12., 20., 20., 20., 20., 30., 31., 31., 31.])
    compact = clean(rows[None].expand(8, -1, -1).clone())
    drafts = torch.tensor([[10, 11, -1], [-1, -1, -1], [30, -1, -1]])
    output = VerifyOutput(compact, drafts, None, full_logits=torch.zeros(4, 8))
    vector = _Vector(tuple(lanes), ((0, 2, 5), (1, 2, 5), (2, 2, 5)), 0, 3, (False,) * 3, 0b100, False, output)
    assert decoder._collect_vector(vector) == []
    assert [lane.out for lane in lanes] == [[5, 10, 11, 12], [5, 20], [5, 30, 31]]
    assert owner.decided == ((0, 3), (1, 1), (2, 2)) and seen == [[5, 30], [30, 31]]
    assert decoder.accepted_by_active[3] == [1, 1, 1, 0] and [lane.drafted for lane in lanes] == [2, 0, 1]


@pytest.mark.parametrize("table", [(3, 6, 11), (2, 3, 4), (6, 12, 18), ((2, 3, 6), 6, (4, 9, 15, 18))])
def test_replies_do_not_depend_on_how_a_vectors_rows_are_shared(table):
    """Three lanes decoded to their ends by the decoder, control frames, verify owner and shapes, over a target whose
    next token depends on its row's lane, position and input: right and wrong drafts, any confidences, end tokens, a
    vector that narrows as lanes end, and run-ahead successors decided on the device."""
    import random

    from tensorfold.cuda.streams import Stream
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine, FixedDraftDecoder

    menus = [(rows[:-1], 0.3) if isinstance(rows, tuple) else None for rows in table]
    table = [rows[-1] if menu else rows for rows, menu in zip(table, menus)]
    device, rng = torch.device("cpu"), random.Random(sum(table))
    parts, head, spec, events = owners(device)
    target, lengths, ahead = parts.target, {}, []
    target.hash_state.max_tokens = 32
    follow = lambda slot, position, token: (7 * token + 3 * position + 5 * slot + 1) % 101

    def end(step, rows):
        slots = step.req_slot[step.token_req.long()].tolist()
        starts = step.qsl.tolist()
        lengths.update({slot: b - a for slot, a, b in zip(step.req_slot.tolist(), starts, starts[1:])})
        logits = torch.zeros(len(slots), 101)
        for row, fed in enumerate(zip(slots, step.positions.tolist(), step.ids.tolist())):
            logits[row, follow(*fed)] = 1.0
        return logits

    def draft(anchors, positions, slots, embed, project, *, depth, noise=None, out=None, confidence=False):
        drafts = torch.zeros(len(anchors), depth, dtype=torch.int64)
        scores = torch.zeros(len(anchors), depth)
        for i, (token, position, slot) in enumerate(zip(anchors.tolist(), positions.tolist(), slots.tolist())):
            for j in range(depth):
                right = rng.random() < 0.7
                token = follow(slot, position + j, token) if right else rng.randrange(101)
                drafts[i, j], scores[i, j] = token, rng.choice((rng.gauss(right, 1.0), float("nan"), 0.0))
        drafts = drafts if out is None else out.copy_(drafts)
        return (drafts, scores) if confidence else drafts

    def commit(slots, counts):
        assert all(count <= lengths[slot] for slot, count in zip(slots.tolist(), counts.tolist()) if count >= 0)

    target.end, head.draft, spec.commit = end, draft, commit
    head.note_rows, head.covers, head.masks = _RING_HEAD.note_rows, _RING_HEAD.covers, _RING_HEAD.masks
    owner = FixedVerifyOwner(*(SpecShape(parts, head, spec, width, 5, parts.context, tokens=rows, menu=menu)
                               for width, (rows, menu) in enumerate(zip(table, menus), 1)))
    assert all(shape.shared == (shape.tokens < 6 * shape.bucket or len(shape.sizes) > 1) for shape in owner.shapes)
    run_ahead = owner.verify_ahead
    owner.verify_ahead = lambda *args, **options: ahead.append(1) or run_ahead(*args, **options)
    engine = DS41Engine.__new__(DS41Engine)
    engine.rank, engine.world, engine.part, engine.context, engine.target = 0, 1, None, parts.context, target
    engine._draft_verify = owner
    engine.pipes = SimpleNamespace(send=lambda frame: None, acknowledgments=lambda: [], broken=False)

    def announce(*args, **options):         # the host's copy of a frame's outputs, which the next frame reuses
        output = DS41Engine.announce(engine, *args, **options)
        return output and output._replace(compact=output.compact.clone(), drafts=output.drafts.clone())

    engine.announce = announce
    for _ in range(5):
        decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
        decoder.e, decoder.eos, decoder._broken = engine, (rng.randrange(101),), None
        decoder.verify_rounds_by_active, decoder.accepted_by_active = [0] * 4, [[]] + [[0] * 6 for _ in range(3)]
        decoder.inflight = decoder.split = decoder.finishing = None
        decoder.filling, decoder.streams, want = [], {}, {}
        for slot, room in ((0, 60), (2, 40), (3, 20)):
            lane = Stream([1] * rng.randint(2, 30), rng.randint(2, room), out=[rng.randrange(101)])
            lane.slot, lane.draft_seed, lane.forced, lane.draft_stale = slot, True, None, False
            decoder.streams[slot], reply = lane, lane.out[:]
            while len(reply) < lane.count and (len(reply) == 1 or reply[-1] not in decoder.eos):
                reply.append(follow(slot, len(lane.prompt) + len(reply) - 1, reply[-1]))
            want[slot] = reply
        while decoder.streams:
            for lane in decoder.round():
                assert lane.error is None and lane.out == want.pop(lane.slot)
                del decoder.streams[lane.slot]
        assert not want and decoder._settle() == [] and owner.pending is None     # a successor of the last end token
    assert len(ahead) > 5
    if any(menus):
        assert {entry[2][-1] for entry in events if entry[0] == "begin"} >= {2, 3, 4, 6, 9}


def test_the_row_table_gives_every_stream_five_drafts_and_shares_the_listed_rows(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import engine

    monkeypatch.delenv(engine.DRAFT_ROWS_ENV, raising=False)
    assert engine.verify_shapes((5, 4, 3)) == ((1, 5, 6, None), (2, 4, 10, None), (3, 3, 12, None))
    monkeypatch.setenv(engine.DRAFT_ROWS_ENV, "6,9,14")
    depths, bypass = engine.draft_schedule(None)
    assert depths == (5, 5, 5) and bypass == (engine.DRAFT_BYPASS_WIDTH, engine.DRAFT_FILL_BYPASS_WIDTH)
    assert engine.verify_shapes(depths) == ((1, 5, 6, None), (2, 5, 9, None), (3, 5, 14, None))
    monkeypatch.setenv(engine.DRAFT_ROWS_ENV, "3/4/6@0.24,9,8/14@.3")
    assert engine.verify_shapes(engine.draft_schedule(None)[0]) == (
        (1, 5, 6, ((3, 4), 0.24)), (2, 5, 9, None), (3, 5, 14, ((8,), 0.3)))
    with pytest.raises(ValueError, match="fixed-depth"):
        engine.draft_schedule(3)
    for value in ("", "7", "6,2", "6,13", "6,x", "6," * 16 + "6", "3/6", "6@0.2", "6/3@0.2", "1/6@0.2", "3/7@0.2",
                  "3/3@0.2", "3/6@0", "3/6@.0", "3/6@1.2", "3//6@0.2", "6,2/9@0.2"):
        monkeypatch.setenv(engine.DRAFT_ROWS_ENV, value)
        with pytest.raises(ValueError, match="row counts"):
            engine.draft_schedule(None)


def test_a_given_shape_verifies_the_hosts_drafts_without_the_draft_head():
    engine, head, spec, events = owners(torch.device("cpu"))
    copy = SpecShape(engine, head, spec, 1, 9, engine.context, given=True)      # past the draft head's block
    given = tuple(range(20, 29))
    output = copy.run((VerifyEntry(2, 40, 11, given=given),))
    assert engine.target.last.ids.tolist() == [11, *given]
    assert engine.target.last.positions.tolist() == list(range(40, 50))
    assert output.drafts.tolist() == [list(given)] and not any(event[0] == "draft" for event in events)
    assert head.rotary[2, 40:50].tolist() == list(range(40, 50))                 # the draft window stays current
    for entry in (VerifyEntry(2, 40, 11), VerifyEntry(2, 40, 11, given=given[:-1]),
                  VerifyEntry(2, 40, 11, given=(*given[:-1], 101))):
        with pytest.raises(ValueError, match="takes host drafts"):
            copy.run((entry,))
    with pytest.raises(ValueError, match="takes host drafts"):
        SpecShape(engine, head, spec, 1, 3, engine.context).run((VerifyEntry(2, 40, 11, given=(1, 2, 3)),))
    for depth in (0, 16):
        with pytest.raises(ValueError, match="admitted bucket, depth"):
            SpecShape(engine, head, spec, 1, depth, engine.context, given=True)


def test_a_copied_vector_settles_in_the_next_verify_and_carries_its_predecessors_commit():
    engine, head, spec, events = owners(torch.device("cpu"))
    widths = [SpecShape(engine, head, spec, width, 3, engine.context) for width in (1, 2)]
    copy = SpecShape(engine, head, spec, 1, 9, engine.context, given=True)
    owner = FixedVerifyOwner(*widths, copies=(copy,))
    assert owner.copy_depth == 9 and owner.depth == 3 and owner.shapes == (*widths, copy)
    events.clear()
    owner.verify_batch(0, (VerifyEntry(2, 40, 11),))
    owner.decide(0, ((2, 4),))
    pending = owner.carried(owner.decided[1], {2: 44})
    owner.verify_batch(1, (VerifyEntry(2, 44, 12, pending=pending[2], given=tuple(range(9))),))
    assert owner.pending_shape is copy and [e for e in events if e[0] == "commit"][-1] == ("commit", [2], [4])
    owner.decide(1, ((2, 10),))             # every draft and the target's own token
    pending = owner.carried(owner.decided[1], {2: 54})
    owner.verify_batch(2, (VerifyEntry(2, 54, 13, pending=pending[2]), VerifyEntry(0, 5, 1)))
    assert [e for e in events if e[0] == "commit"][-1] == ("commit", [2, 5], [10, -1])
    with pytest.raises(ValueError, match="holds one stream"):
        owner.verify_batch(3, tuple(VerifyEntry(slot, at, 1, pending=VerifyCommit(at, 4, 0), given=(1,) * 9)
                                    for slot, at in ((2, 54), (0, 5))))
    with pytest.raises(ValueError, match="one one-stream shape of host drafts"):
        FixedVerifyOwner(*widths, copies=(widths[0],))


def test_a_copy_ahead_frame_runs_alike_on_every_rank_and_carries_its_predecessors_commit():
    import array

    from tensorfold.families.deepseek_v4.cuda.engine import (
        _HEAD, DS41Engine, OP_DRAFT_VERIFY_BATCH, OP_DRAFT_VERIFY_COPY,
    )

    frames, ranks = [], []

    def send(frame):
        frames.append(frame)
        payload = array.array("i")
        payload.frombytes(frame[_HEAD.size:])
        ranks[1][0]._run(*_HEAD.unpack_from(frame), list(payload))

    for rank in range(2):
        engine, head, spec, events = owners(torch.device("cpu"))
        copy = SpecShape(engine, head, spec, 1, 9, engine.context, given=True)
        owner = FixedVerifyOwner(SpecShape(engine, head, spec, 3, 3, engine.context), copies=(copy,))
        peer = DS41Engine.__new__(DS41Engine)
        peer.rank, peer.world, peer.part, peer._draft_verify = rank, 2, None, owner
        peer.pipes = SimpleNamespace(send=send, broken=False)
        ranks.append((peer, owner, engine.target, events))
    leader, owner = ranks[0][:2]
    given = tuple(range(20, 29))
    leader.announce(OP_DRAFT_VERIFY_BATCH, 0, 1, ids=(0, 3, 11))
    owner.decide(0, ((0, 2),))
    leader.announce(OP_DRAFT_VERIFY_COPY, 1, 1, ids=(0, 5, 13, *given))
    assert frames[1] == (_HEAD.pack(OP_DRAFT_VERIFY_COPY, 1, 1, 0, 0)
                         + array.array("i", (0, 5, 13, *given, 0, 2)).tobytes())
    owner.decide(1, ((0, 10),))
    leader.announce(OP_DRAFT_VERIFY_BATCH, 2, 1, ids=(0, 15, 17))
    for _, rank_owner, target, events in ranks:
        assert [e[1:] for e in events if e[0] == "commit" and e[1][0] == 0] == [([0], [2]), ([0, 5, 5], [10, -1, -1])]
        assert rank_owner.pending == (2, (0,)) and target.last.positions[:4].tolist() == [15, 16, 17, 18]
    for count, full, ids in ((1, 0, (0, 15, 17, *given[1:])), (1, 1, (0, 15, 17, *given)), (2, 0, (0, 15, 17, *given))):
        with pytest.raises(ValueError, match="copy-ahead verify|control frame"):
            leader._check_draft_vector(OP_DRAFT_VERIFY_COPY, 3, count, full, 0, (*ids, 0, 1))
    assert len(frames) == 3


def test_an_image_prompts_copies_are_its_own_tokens_not_its_cache_ids():
    """The reply repeats the text before an image: the drafts run into the image's span, whose rows the prompt holds as
    ids past the vocabulary (``vision.prefix_ids``)."""
    from tensorfold.cuda.streams import Stream
    from tensorfold.families.deepseek_v4.cuda.engine import FixedDraftDecoder

    text, image = list(range(20, 30)), [5] * 4
    lane = Stream([*text, *range(200_000, 200_004), 7], 32, vision=SimpleNamespace(token_ids=(*text, *image, 7)),
                  out=list(text))
    lane.slot, lane.forced, lane.head, lane.pos = 0, None, None, 0
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.copy_accepted = [0] * 9
    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(head=_RING_HEAD, copy_depth=8), context=16384,
                                target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0]})))
    decoder._admitted(lane)
    lane.copies.index()                                 # its thread may still be running
    assert decoder._copied(lane) == [*image, 7, *text[:3]]


def test_a_stream_that_repeats_its_prompt_drafts_the_copy_and_returns_to_dspark():
    """The reply is the prompt's 40-token passage, one token changed, then new text: DSpark runs ahead until the reply
    repeats COPY_MATCH tokens, copies then take ``copy_depth`` drafts, and the changed token ends them."""
    from tensorfold.cuda.streams import Stream
    from tensorfold.families.deepseek_v4.cuda.engine import (
        COPY_MATCH, FixedDraftDecoder, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_VERIFY_BATCH,
        OP_DRAFT_VERIFY_COPY,
    )

    passage = list(range(200, 240))
    reply = [*passage[:30], 999, *passage[31:40], *range(500, 530)]
    prompt = [7, *passage, 8, 9]
    script = [*prompt, *reply]
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos, decoder._broken = (99,), None
    decoder.verify_rounds_by_active, decoder.accepted_by_active = [0, 0], [[], [0] * 4]
    decoder.copy_accepted = [0] * 13
    decoder.inflight = decoder.split = decoder.finishing = None
    decoder.filling = []
    lane = Stream(prompt, len(reply), out=reply[:1])
    lane.slot, lane.draft_seed, lane.forced, lane.draft_stale, lane.head, lane.pos = 0, True, None, False, None, 0
    ran, at = [], {}

    def block(position, drafts, accepted=None):
        at["position"] = position
        rows = [script[q + 1] if q + 1 < len(script) else 98 for q in range(position, position + len(drafts) + 1)]
        return VerifyOutput(clean(torch.tensor([[[1., float(t), 0.] for t in rows]])), torch.tensor([drafts]), None,
                            accepted=accepted)

    def announce(op, seq, count, c=0, d=0, *, ids):
        ids = list(ids)
        if op == OP_DRAFT_COMMIT_BATCH:
            owner.pending = None
            return None
        owner.pending, owner.next_sequence, owner.decided = (seq, (0,)), seq + 1, None    # a carried commit settles
        dspark = lambda q: [script[q + 1] if q + 1 < len(script) else 98, 0, 0]       # one right draft a block
        if op == OP_DRAFT_VERIFY_AHEAD:
            ran.append("ahead")
            kept = min(2, ids[0])
            return block(at["position"] + kept, dspark(at["position"] + kept), (torch.tensor([kept]), None))
        assert ids[2] == script[ids[1]]
        ran.append("copy" if op == OP_DRAFT_VERIFY_COPY else "dspark")
        assert op in (OP_DRAFT_VERIFY_BATCH, OP_DRAFT_VERIFY_COPY) and len(ids) == (15 if ran[-1] == "copy" else 3)
        return block(ids[1], ids[3:] or dspark(ids[1]))

    owner = SimpleNamespace(head=SimpleNamespace(note_rows=lambda *_: None, covers=lambda *_: True,
                                                 masks=lambda *_: False),
                            next_sequence=0, depth=3, bucket=1, depth_for=lambda _count: 3, copy_depth=12, pending=None,
                            settle_rooms=None, locate=lambda positions: None, ahead_end=lambda: at["position"] + 8)
    decoder.e = SimpleNamespace(_draft_verify=owner, context=16384, part=None, settle_draft=deferred(owner, announce),
                                target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0, 1]})), announce=announce)
    decoder._admitted(lane)
    lane.copies.index()                              # its thread may still be running
    decoder.streams = {0: lane}
    done = []
    while not done:
        done = decoder.round()
    assert done == [lane] and lane.out == reply and decoder.vector is None
    first = ran.index("copy")
    assert COPY_MATCH // 2 <= first <= COPY_MATCH and ran[:2] == ["dspark", "ahead"]
    assert decoder.copy_accepted[12] >= 1 and sum(decoder.copy_accepted) == ran.count("copy")
    assert "ahead" in ran[len(ran) - ran[::-1].index("copy"):]      # new text: DSpark runs ahead again
    assert sum(decoder.accepted_by_active[1]) == decoder.verify_rounds_by_active[1] == len(ran) - ran.count("copy")
