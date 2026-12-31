"""DSpark graph-owner boundaries, with independent target and head witnesses."""

import array
import math
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from providerone.families.deepseek_v4.cuda.dspark_graph import (
    COPY_BREAK, COPY_TOKENS, FixedVerifyOwner, PostedDrafts, Readback, SpecShape, StagedCopies, VerifyCommit, VerifyEntry, VerifyOutput,
    extended_drafts, refuse_poisoned,
)
from providerone.families.deepseek_v4.cuda.graphs import SlotPages
from providerone.families.deepseek_v4.cuda.schedule import PromptTurns, RoundCosts
from tests.cpu_sampling_fixture import effective_rows_on_cpu  # noqa: F401 - pytest fixture

# DSparkHead's host ring bookkeeping for decoder fakes (no rows held: short tails stay blocked).
_RING_HEAD = SimpleNamespace(note_rows=lambda *args: None, covers=lambda *args: False, masks=lambda *args: False)


def clean(compact, drawn=None):
    """Fake gathered packets (``ds41_round.packet_words``) of greedy rows [world, rows, 3], every rank's clean status row and
    ``drawn`` keyed tokens, which the last rank holds (none: token 0)."""
    draws = torch.zeros_like(compact)
    if drawn is not None:
        score = torch.full(compact.shape[:2], -1.0, dtype=torch.float64)
        score[-1] = 0.5
        draws[:, :, :2] = score[:, :, None].contiguous().view(torch.float32)
        draws[-1, :, 2] = torch.tensor(drawn, dtype=torch.float32)
    return torch.cat((compact, torch.zeros((compact.shape[0], 1, 3)), draws), 1).flatten(1)


PEAK = 6.0      # the logit of a fake target's one likely token of 101, the others' 0


def deferred(owner, announce):
    """DS41Engine's deferred-commit hooks for decoder fakes: the owner records a vector's counts (``decide``);
    ``settle_draft`` announces them as the acknowledged commit. Returns ``settle_draft``."""
    from providerone.families.deepseek_v4.cuda.engine import OP_DRAFT_COMMIT_BATCH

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
        c = SimpleNamespace(ll_max=16 * 5120, hier_max=16 * 5120, path=lambda n, dims: "hier")
        g = SimpleNamespace(hidden=2, head_dim=512)
        hash_state = SimpleNamespace(max_tokens=16, err=torch.zeros(1, dtype=torch.int32, device=device))
        c2 = {}
        pool = SimpleNamespace(owned=owned)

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
        def end(step, tap_rows, out=None):
            logits = torch.stack((step.ids, step.positions, step.ids + step.positions), 1).float()
            return logits if out is None else out.copy_(logits)

        @staticmethod
        def embed(ids):
            return ids[:, None].half()

        @staticmethod
        def head_logits(rows):
            return rows.float()

    target = Target()
    target.device = device
    target.shared_stream = torch.cuda.Stream(device) if device == "cuda" or getattr(device, "type", None) == "cuda" else None

    class Spec:
        def validate_step(self, owner, step):
            if owner is not target:
                raise ValueError("DSpark verify state belongs to another target")
            assert step.spec in (self, None)

        def commit(self, slots, counts, frame=None):
            if frame is not None:
                following, requests, pages, tables = frame
                requests.copy_(following)
                torch.index_select(pages, 0, following, out=tables)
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
        def draft(anchors, positions, owner, embed, project, *, depth, noise=None):
            events.append(("draft", depth))
            target.draft_ll_max = target.c.ll_max
            tokens = project(embed(anchors)).long() + torch.arange(1, depth + 1, device=device)
            return tokens, torch.zeros(tokens.shape, device=device)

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
    from providerone.families.deepseek_v4.cuda.collectives import LL_MAX, VERIFY_LL_MAX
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
    from providerone.families.deepseek_v4.cuda.engine import MAX_TOKENS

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
    from providerone.families.deepseek_v4.cuda.graphs import DecodeGraphs, buckets, shape_keys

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

    def draft(anchors, positions, owners, embed, project, *, depth, noise=None):
        assert embed is None
        return original(anchors, positions, owners, engine.target.embed, project, depth=depth)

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

    def commit(slots, counts, frame):
        assert slots.data_ptr() == shape._staged[4].data_ptr() and slots.dtype == torch.int64
        assert counts.data_ptr() == shape._staged[3].data_ptr() and counts.dtype == torch.int64
        assert slots.stride() == counts.stride() == (1,)
        commits.append((active[-1] if active else current, slots.tolist(), counts.tolist()))
        original(slots, counts, frame)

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
    other shapes in the same pool before and after it; every body has the target's second stream to itself. A captured
    frame's drafts reach the host as they are chosen."""
    import random

    menu, entries = ((4, 7), 0.3), [VerifyEntry(0, 65, 11), VerifyEntry(2, 14, 31), VerifyEntry(3, 9, 50)]
    rng, seen = random.Random(3), set()
    with torch.inference_mode():
        shapes, scores = [], torch.zeros(3, 3)
        for device in (torch.device("cpu"), torch.device("cuda", torch.cuda.current_device())):
            engine, head, spec, _ = owners(device)
            confidences = scores.to(device, copy=True)
            plain, end = head.draft, engine.target.end

            def draft(*args, plain=plain, confidences=confidences, **options):
                drafts, scores = plain(*args, **options)
                return drafts, confidences if scores.shape == confidences.shape else scores     # the neighbours' own

            head.draft = draft
            if device.type == "cuda":
                side = torch.cuda.Stream()

                def forked(step, rows, end=end, side=side, **options):     # the shared expert's fork and join
                    main = torch.cuda.current_stream()
                    side.wait_stream(main)
                    with torch.cuda.stream(side):
                        doubled = step.ids * 2
                    main.wait_stream(side)
                    return end(step, rows, **options).add_((doubled - 2 * step.ids)[:, None])

                engine.target.end = forked
            posted = PostedDrafts(device) if device.type == "cuda" else None
            shapes.append((SpecShape(engine, head, spec, 3, 3, engine.context, tokens=12, menu=menu, posted=posted), confidences))
            if device.type == "cuda":
                pool, stream, outer = torch.cuda.graph_pool_handle(), torch.cuda.Stream(), torch.cuda.Stream()
                around = [SpecShape(engine, head, spec, width, 3, engine.context) for width in (4, 2)]
                around[0].capture(pool, stream, outer)
                shapes[-1][0].capture(pool, stream, outer)
                around[1].capture(pool, stream, outer)
                posted.restart()
        for trial in range(40):
            scores = torch.tensor([[rng.gauss(rng.choice((-2, 0, 3)), 1.0) for _ in range(3)] for _ in range(3)])
            outputs = []
            for shape, confidences in shapes:
                confidences.copy_(scores)
                if shape.graph is not None and trial % 3 == 0:
                    around[trial % 2].run(entries[:2])          # its temporaries share the pool
                output = shape.run(entries)
                if shape.posted is not None:
                    done = torch.cuda.Event()
                    done.record()
                    assert shape.posted.wait(done)[:9].tolist() == output.drafts.flatten().tolist()
                flags = shape._flags.tolist()
                rows = shape.sizes[flags.index(True)]               # a captured frame's logits live in the menu's buffer
                outputs.append((flags, output.drafts.tolist(), output.local_logits[:rows].tolist(), output.compact.tolist()))
            assert outputs[0] == outputs[1]
            seen.add(outputs[0][0].index(True))
        assert seen == {0, 1, 2}


@pytest.mark.parametrize("active", (1, 2, 3))
def test_fixed_vector_owner_settles_once_and_omits_scratch_from_commit(active):
    engine, head, spec, events = owners(torch.device("cpu"))
    shape = SpecShape(engine, head, spec, 3, 3, engine.context)
    owner = FixedVerifyOwner(shape)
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
    from providerone.families.deepseek_v4.cuda.kernels.mu_state import (
        ERR_CONTINUE, _mu_commit_c2_accepted, _mu_commit_history_accepted,
    )
    from providerone.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET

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

    from providerone.cuda import cohort
    from providerone.families.deepseek_v4.cuda.engine import (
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
        owner.rank, owner.world, owner.parts = rank, 8, {}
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

    from providerone.families.deepseek_v4.cuda.engine import _HEAD, DS41Engine, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_BATCH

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
        leader.rank, leader.world, leader.parts, leader._draft_verify = rank, 2, {}, owner
        leader.readback = None if rank else Readback("cpu")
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
            errors = [error or token < 0 for error, token in zip(errors, tokens, strict=True)]      # ``coded_block``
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


def coded_block(rng, drafts, tokens):
    """(a block's draws as ``ds41_reject`` leaves them for ``tokens``, the draws they stand for: -1 for a row that must not be
    reached). ``drafts`` of the lane, -1 past the verified ones; the rows past the block keep their keyed ``tokens``."""
    from providerone.cuda.sm70.ds41_reject import BLOCK_TOKEN

    verified = (*drafts, -1).index(-1)
    last = rng.randint(0, verified)                     # a head's block; copies follow it
    end = rng.randint(0, last)
    draws = [t + BLOCK_TOKEN if j < end and rng.random() < 0.5 or j == end else -1 if j <= last else t
             for j, t in enumerate(tokens)]
    if rng.random() < 0.1:
        return ([-1 if j <= last else t for j, t in enumerate(tokens)],) * 2           # no row picked a token
    stands = [*drafts[:end], *tokens[end:]]
    return draws, [-1 if end < j <= last else t for j, t in enumerate(stands)]


def test_device_acceptance_matches_the_host_rule_on_adverse_packets():
    """``SpecShape.accept`` (the native launch on CUDA, torch ops on the CPU) against the plain host rule: rank ties,
    NaN/+inf maxima and flags, each lane's own end tokens, rooms, lanes drawn in the frame and after it."""
    import random

    from providerone.cuda.sm70.ds41_round import FRAME_DRAW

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
                         float(rng.random() < 0.03)] for _ in range(bucket * rows)] for _ in range(8)]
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
            later = [i for i in keyed if rng.random() < 0.5]       # drawn after the frame
            picks = [later.index(i) if i in later else FRAME_DRAW if i in keyed else -1 for i in range(n)]
            vector = lambda v: torch.tensor(v, dtype=torch.int64, device=device)
            coded = dict(sampled)
            for i in keyed:
                if picks[i] == FRAME_DRAW and rng.random() < 0.5:
                    coded[i], sampled[i] = coded_block(rng, drafts[i], sampled[i])
            drawn = [t for i in range(bucket) for t in (coded[i] if i in keyed else [0] * rows)]
            output = VerifyOutput(clean(torch.tensor(compact), drawn).to(device), vector(drafts), None)
            counts = shape.accept(output, vector([t for i in later for t in sampled[i]]) if later else None, picks, rooms,
                                  stops, eos)
            want, want_staged = _host_acceptance(compact, drafts, sampled, rooms, stops, eos, staged, rows)
            assert counts.tolist() == want, (bucket, depth, trial)
            assert shape._staged.tolist() == want_staged, (bucket, depth, trial)


@pytest.mark.parametrize("expert_sampled", (False, True))
def test_startup_eager_warm_keeps_the_frame_and_acceptance_bounds_its_operands(expert_sampled):
    """``SpecShape.warm_eager`` (a Triton launch on CUDA or under the interpreter) leaves the shape's staged frame and
    packets as they were (rank 0's flag row included); an acceptance refuses more end tokens than its launch compares and
    a sample flag its frame has no row for."""
    from providerone.families.deepseek_v4.cuda.dspark_graph import MAX_END_TOKENS

    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    engine, head, spec, _ = owners(device)
    if expert_sampled:
        engine.target.expert_usage = object()
    shape = SpecShape(engine, head, spec, 3, 3, engine.context)
    rows = shape._staged.shape[0]
    assert rows == 7 + expert_sampled
    shape._staged.copy_(torch.arange(rows * shape.bucket).view(rows, shape.bucket))
    shape.packets.fill_(1.5)
    live = (shape._staged, shape.packets)
    before = [t.clone() for t in live]
    shape.warm_eager()
    assert all(torch.equal(a, b) for a, b in zip(before, live, strict=True))
    output = VerifyOutput(shape.packets, torch.zeros((shape.bucket, shape.depth), dtype=torch.int64, device=device), None)
    lanes = [0] * shape.bucket
    with pytest.raises(ValueError, match=f"at most {MAX_END_TOKENS} end tokens"):
        shape.accept(output, None, [-1] * shape.bucket, lanes, lanes, [0] * (MAX_END_TOKENS + 1))
    if not expert_sampled:
        with pytest.raises(ValueError, match="only on rank 0"):
            shape.accept(output, None, [-1] * shape.bucket, lanes, lanes, [], 2)


def test_device_decision_needs_one_keyed_draw_per_row_of_each_lane_drawn_after_the_frame():
    from providerone.cuda.device_sampling import row_words
    from providerone.engine.exact_sampling import Sampling

    engine, head, spec, _ = owners(torch.device("cpu"))
    owner = FixedVerifyOwner(SpecShape(engine, head, spec, 3, 3, engine.context))
    owner.verify_batch(0, tuple(VerifyEntry(slot, 3, 11 + slot) for slot in (0, 2)))
    rows, words = owner.pending_shape.rows, tuple(row_words(Sampling(3, temperature=1.0, top_k=0, top_p=0.9)))
    owner.note_draws((0b10, words), torch.zeros(rows - 1, dtype=torch.int64))      # lane 1 cut, one draw short
    with pytest.raises(ValueError, match="one keyed draw per row"):
        owner.commit_device(0, (30, 30), (0, 0), (2,))
    owner.note_draws((0b10, words), None)
    with pytest.raises(ValueError, match="one keyed draw per row"):
        owner.commit_device(0, (30, 30), (0, 0), (2,))


def test_run_ahead_verify_decides_on_every_rank_and_a_device_commit_is_acknowledged():
    import array

    from providerone.families.deepseek_v4.cuda.dspark_serving import decide
    from providerone.families.deepseek_v4.cuda.engine import (
        _HEAD, DS41Engine, OP_DRAFT_COMMIT_DEVICE, OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_VERIFY_BATCH,
    )
    from providerone.cuda.tp_rows import greedy_tokens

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
        leader.rank, leader.world, leader.parts, leader._draft_verify = rank, 2, {}, owner
        leader.readback = None if rank else Readback("cpu")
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
    owner.settle_rooms = lambda: (1, rooms, stops, (2,))
    leader.settle_draft()
    assert _HEAD.unpack_from(frames[2])[:4] == (OP_DRAFT_COMMIT_DEVICE, 1, 2, 1) and echoes == [frames[2]]
    for _, rank_owner, events in ranks:
        assert rank_owner.pending is None and rank_owner.device_settled[0] == 1
    assert owner.device_settled[1][1] == 0
    with pytest.raises(ValueError, match="device-decision frame"):
        ranks[1][0]._run(OP_DRAFT_VERIFY_AHEAD, 2, 2, 1, 13, [30, 1, 0, 1, 2])


def test_each_rank_masks_its_own_tokens_before_the_pending_vector_is_decided():
    import array

    from providerone.families.deepseek_v4.cuda.engine import (
        _HEAD, DS41Engine, OP_DRAFT_MASK, OP_DRAFT_VERIFY_BATCH,
    )

    sent, ranks = [], []

    def send(frame):
        frame = frame[1] if isinstance(frame, dict) else frame
        sent.append(frame)
        payload = array.array("i")
        payload.frombytes(frame[_HEAD.size:])
        ranks[1]._run(*_HEAD.unpack_from(frame), payload)

    for rank in range(2):
        engine, head, spec, _ = owners(torch.device("cpu"))
        engine.rank = rank
        engine.target.end = lambda step, rows, out=None: torch.zeros(len(step.ids), 64)
        leader = DS41Engine.__new__(DS41Engine)
        leader.rank, leader.world, leader.parts, leader.vocab = rank, 2, {}, 128
        leader._draft_verify = FixedVerifyOwner(SpecShape(engine, head, spec, 3, 3, engine.context))
        leader.pipes = SimpleNamespace(send=send, broken=False)
        ranks.append(leader)
    leader = ranks[0]
    masks = np.zeros((2, 4), dtype=np.int32)            # 128 tokens: 7 and 70 for one row, 127 for another
    masks[0, 0], masks[0, 2], masks[1, 3] = 1 << 7, 1 << 6, -(1 << 31)
    index = [-1, 0, -1, -1, -1, -1, -1, 1]              # lane 0's second row, lane 1's last
    with pytest.raises(ValueError, match="mask frame"):
        leader.announce(OP_DRAFT_MASK, 0, 2, 2, ids=index, masks=masks)             # nothing is pending
    leader.announce(OP_DRAFT_VERIFY_BATCH, 0, 2, ids=(0, 3, 11, 2, 5, 12))
    for bad, count in (([-1, 2, *index[2:]], 2), (index[:-1], 2), (index, 3)):
        with pytest.raises(ValueError, match="mask frame"):
            leader.announce(OP_DRAFT_MASK, 0, count, 2, ids=bad, masks=masks)
    assert len(sent) == 1
    leader.announce(OP_DRAFT_MASK, 0, 2, 2, ids=index, masks=masks)
    assert len(sent[1]) == _HEAD.size + 4 * (len(index) + 4)                        # this rank's half of each mask
    for rank, (first, second) in enumerate((([7], []), ([6], [63]))):
        output = ranks[rank]._draft_verify._pending_output
        rows = [(row == 0).nonzero()[:, 0].tolist() for row in output.local_logits[:8]]
        assert rows == [[*range(64)], first, *[[*range(64)]] * 5, second]
        got = output.compact[0, :8, :2].tolist()
        assert got[1] == [0, 64 * rank + first[0]] and got[7][0] == (0 if second else -np.inf) and got[0] == [0, 64 * rank]
    leader._draft_verify.decide(0, ((0, 1), (2, 1)))
    with pytest.raises(ValueError, match="undecided"):
        leader._draft_verify.mask(0, index, masks[:, :2].flatten())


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

    from providerone.families.deepseek_v4.cuda.engine import (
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
        def sample(phase):
            draws.append(phase)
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
        leader.rank, leader.world, leader.parts, leader._draft_verify = rank, 2, {}, owner
        leader.readback = None if rank else Readback("cpu")
        leader.eos = (2,)
        leader.expert_observer = Observer() if rank == 0 else None
        leader.pipes = SimpleNamespace(send=send, acknowledge=echoes.append, acknowledgments=lambda: echoes[-1:],
                                       broken=False)
        ranks.append((leader, owner, seen))
    leader, owner, seen = ranks[0]
    leader.announce(OP_DRAFT_VERIFY_BATCH, 0, 2, ids=(0, 3, 11, 2, 5, 12))
    leader.announce(OP_DRAFT_VERIFY_AHEAD, 1, 2, 1, 13, ids=(30, 1, 0, 1, 2))
    assert draws == [1, 1]
    # the run-ahead successor read the flag its acceptance launch staged, not the copy of its predecessor's frame
    assert seen == list(flags) and ranks[1][2] == [None, None]
    assert owner.pending_shape._staged[7, 0].item() == flags[1] and owner._expert_flag == 0
    assert ranks[1][1].pending_shape._staged.shape[0] == 7
    assert frames == [_HEAD.pack(OP_DRAFT_VERIFY_BATCH, 0, 2, 0, 0) + array.array("i", (0, 3, 11, 2, 5, 12)).tobytes(),
                      _HEAD.pack(OP_DRAFT_VERIFY_AHEAD, 1, 2, 1, 13) + array.array("i", (30, 1, 0, 1, 2)).tobytes()]


def test_grammar_verify_gathers_only_flagged_lane_rows_in_vector_order():
    import array

    from providerone.families.deepseek_v4.cuda.dspark_graph import VerifyOutput
    from providerone.families.deepseek_v4.cuda.engine import (
        DS41Engine, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_BATCH, _HEAD,
    )

    local_logits = torch.arange(12, dtype=torch.float32).reshape(-1, 1)
    result = VerifyOutput(clean(torch.empty((8, 12, 3))), torch.empty((3, 3), dtype=torch.long), local_logits)
    frames, gathers, checked = [], [], []

    def verify(sequence, entries):
        checked.append((sequence, [entry.slot for entry in entries]))
        return result

    def gather(local):
        gathers.append(local.flatten().tolist())
        return torch.cat([local, local + 100], dim=1)

    def engine(rank):
        owner = DS41Engine.__new__(DS41Engine)
        owner.rank, owner.world, owner.parts = rank, 8, {}
        owner._draft_verify = SimpleNamespace(head=_RING_HEAD, bucket=3, depth=3, depth_for=lambda _count: 3, pending=None,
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
    from providerone.families.deepseek_v4.cuda.graphs import index_classes, smallest_class, verify_classes

    assert index_classes(16_384) == [8192, 16_384] and index_classes(8192) == [8192]
    assert index_classes(1 << 20) == [8192, 32_768, 1 << 20]
    assert verify_classes(1 << 20) == [65_536, 1 << 20] and verify_classes(65_536) == [65_536]
    assert [smallest_class([8192, 32_768], need) for need in (1, 8192, 8193, 32_768)] == [8192, 8192, 32_768, 32_768]
    with pytest.raises(ValueError, match="past every captured index class"):
        smallest_class([8192, 32_768], 32_769)

    engine, head, spec, events = owners(torch.device("cpu"))       # context 16,384: classes 8,192 and 16,384
    engine.target.pool.owned[0] = list(range(256))                 # pages for every position of the context
    shapes = [SpecShape(engine, head, spec, width, depth, context)
              for width, depth in ((1, 3), (2, 2)) for context in index_classes(engine.context)]
    owner = FixedVerifyOwner(*reversed(shapes))
    assert owner.classes == {1: [8192, 16_384], 2: [8192, 16_384]} and owner.shapes == tuple(shapes) and owner.shape is shapes[-1]
    assert [owner.depth_for(width) for width in (1, 2)] == [3, 2]
    # A frame's rows end at position + depth + 1; its furthest lane picks the class, at any width.
    cases = ((((0, 8188),), 8192), (((0, 8189),), 16_384), (((0, 8189), (2, 10)), 8192),
             (((2, 10), (0, 8190)), 16_384))
    for sequence, (lanes, wanted) in enumerate(cases):
        events.clear()
        output = owner.verify_batch(sequence, tuple(VerifyEntry(slot, at, 11) for slot, at in lanes))
        shape = owner.pending_shape
        assert (shape.bucket, shape.index_context) == (len(lanes), wanted) and output.packets is shape.packets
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


def test_verify_catalogue_requires_every_width_up_to_the_widest_index_class():
    engine, head, spec, events = owners(torch.device("cpu"))
    engine.target.pool.owned[0] = list(range(256))
    narrow, wide = (SpecShape(engine, head, spec, 1, 3, context) for context in (8192, 16_384))
    for shapes in ((narrow, wide, SpecShape(engine, head, spec, 2, 2, 8192)),         # width 2 ends at 8,192
                   (SpecShape(engine, head, spec, 1, 2, 8192), wide),                 # depths differ by class
                   (narrow, narrow, wide)):                                           # a duplicate key
        with pytest.raises(ValueError, match="up to the widest index class"):
            FixedVerifyOwner(*shapes)
    # A width may lack a narrower class: its frames take the next one.
    owner = FixedVerifyOwner(narrow, wide, SpecShape(engine, head, spec, 2, 2, 16_384))
    assert owner.classes == {1: [8192, 16_384], 2: [16_384]}
    for sequence, lanes in enumerate(((0,), (0, 2))):
        owner.verify_batch(sequence, tuple(VerifyEntry(slot, 10, 11) for slot in lanes))
        assert (owner.pending_shape.bucket, owner.pending_shape.index_context) == ((1, 8192), (2, 16_384))[sequence]
        owner.commit_batch(sequence, tuple((slot, 0) for slot in lanes))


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
    assert owner.pending_shape is wide and output.packets is wide.packets
    assert wide._staged.tolist() == narrow._staged.tolist() and wide._staged[:5, 0].tolist() == [2, 8186, 0, 1, 0]
    assert wide.step.positions.tolist() == [8186, 8187, 8188, 8189]
    assert events[0] == ("commit", [0], [1]) and [e[1] for e in events if e[0] == "begin"] == [16_384]


def test_verify_capture_allowance_counts_every_forward_at_every_verify_class():
    from providerone.families.deepseek_v4.cuda.engine import DRAFT_GRAPH_BYTES, DRAFT_GRAPH_ROWS, draft_graph_bytes

    table = tuple((width, 5, 6 * width, None) for width in range(1, 6))

    def forwards(count, etp=4, widest=30):
        fixed, each_row, each_forward = DRAFT_GRAPH_BYTES[etp]
        return fixed + widest * each_row + count * each_forward

    assert draft_graph_bytes(table, 8192, 4) == draft_graph_bytes(table, 65_536, 4) == forwards(5)     # one class: the context
    assert draft_graph_bytes(table, 65_537, 4) == draft_graph_bytes(table, 1 << 20, 4) == forwards(10)     # 64K and the context
    assert draft_graph_bytes(((1, 5, 6, ((3, 4), 0.2)), *table[1:]), 1 << 20, 4) == forwards(10 + 2 * 2)     # a menu's counts
    # copied drafts that share the counts of the drafter's own add none; a count only they fill has a twin without it
    assert draft_graph_bytes(((1, 15, 6, ((3, 4), 0.2)), *table[1:]), 1 << 20, 4) == forwards(10 + 2 * 2)
    assert draft_graph_bytes(((1, 15, 16, ((6,), 0.2)), *table[1:]), 1 << 20, 4) == forwards(10 + 2 * 2)
    assert draft_graph_bytes(table, 8192, 2) == draft_graph_bytes(table, 8192, 1) == forwards(5, 2) > forwards(5)
    # frames narrower than any that was measured (--dspark-fixed-depth, one stream) keep the reserve of the narrowest one
    assert draft_graph_bytes(((1, 1, 2, None),), 8192, 4) == forwards(1, widest=DRAFT_GRAPH_ROWS)


def test_graph_allowances_hold_what_the_graphs_took_on_the_v100s():
    """Startup refuses to serve when they do not: the most measured at ETP4 for each kind of table, in MiB."""
    from providerone.families.deepseek_v4.cuda.engine import (COPY_DEPTH, DRAFT_GRAPH_BYTES, DRAFT_ROWS, GRAPH_BYTES,
                                                               GRAPH_EACH_BYTES, draft_graph_bytes, verify_shapes)
    from providerone.families.deepseek_v4.cuda.graphs import shape_keys

    assert GRAPH_BYTES + GRAPH_EACH_BYTES[4] * len(shape_keys(16, 1 << 20)) >= 490 << 20
    fixed, each_row, each_forward = DRAFT_GRAPH_BYTES[4]
    for forwards, widest, took in ((24, 48, 422), (32, 64, 664), (46, 64, 868), (60, 40, 544), (68, 40, 600), (72, 40, 624),
                                   (80, 32, 638)):
        assert fixed + widest * each_row + forwards * each_forward >= took << 20
    assert draft_graph_bytes(verify_shapes(DRAFT_ROWS, COPY_DEPTH), 1 << 20, 4) >= 638 << 20


def test_fixed_scheduler_cancels_a_lane_and_settles_the_vector_after_publishing_its_clean_status():
    from threading import Event
    from providerone.cuda.streams import Stream
    from providerone.families.deepseek_v4.cuda.engine import (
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
    packets = clean(torch.tensor([[[1., 10., 0.], [1., 11., 0.], [0., 0., 1.], [0., 0., 1.],
                                   [1., 12., 0.], [1., 13., 0.], [1., 14., 0.], [1., 15., 0.]]]))

    def announce(op, seq, count, grammar=0, sampled=0, *, ids):
        assert grammar == sampled == 0
        sent.append((op, seq, count, tuple(ids)))
        if op == OP_DRAFT_VERIFY_BATCH:
            cancel.set()
            return VerifyOutput(packets, torch.tensor([[10, 11, 12], [12, 13, 14]]), None)

    owner = SimpleNamespace(head=_RING_HEAD, next_sequence=7, depth=3, bucket=3, depth_for=lambda _count: 3)
    decoder.e = SimpleNamespace(readback=Readback("cpu"), _draft_verify=owner, context=32, settle_draft=deferred(owner, announce),
                                target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0], 1: [1]})),
                                announce=announce)
    lanes = [first, second]
    entries = [decoder._draft_entry(stream) for stream in lanes]
    assert entries == [(0, 10, 5), (1, 10, 6)]
    assert decoder._fixed_round(lanes, entries, _TimingEvent()) == lanes
    # The clean vector publishes; its ending lanes then settle it with the acknowledged commit.
    assert sent == [(OP_DRAFT_VERIFY_BATCH, 7, 2, (0, 10, 5, 1, 10, 6)),
                    (OP_DRAFT_COMMIT_BATCH, 7, 2, (0, 2, 1, 0))]
    assert emitted == [(OP_DRAFT_VERIFY_BATCH, [10, 11])] and owner.decided is None
    assert (first.drafted, first.accepted, second.drafted) == (3, 2, 0)
    assert decoder.verify_rounds_by_active == [0, 0, 1, 0]
    assert decoder.accepted_by_active[2] == [0, 0, 1, 0]      # the live lane kept two drafts; the cancelled one none


def test_strict_dsml_speculation_masks_only_reachable_rows_and_commits_selected_tokens():
    xgr = pytest.importorskip("xgrammar")

    from providerone.cuda.streams import Stream
    from providerone.engine.grammar import Grammars
    from providerone.families.deepseek_v4.cuda.engine import OP_DRAFT_MASK, FixedDraftDecoder, _Vector
    from providerone.cuda.tp_rows import compact_packet
    from providerone.families.deepseek_v4.strict_tools_v41 import CLOSE, INVOKE_END, OPEN, Plan

    tools = [{"type": "function", "function": {"name": "now", "strict": True}}]
    plan = Plan(tools, required=False, parallel=False)
    header = plan.thinking_headers[0][len(OPEN):]
    words = ["", "thinking\n", "</think>", OPEN, header, f"{INVOKE_END}\n{CLOSE}", *(f"invalid{i}" for i in range(26))]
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

    decoder.eos, decoder._broken, decoder.vector = (0,), None, None
    decoder.verify_rounds_by_active, decoder.accepted_by_active = [0] * 2, [[], [0] * 4]
    request.slot, request.out = 0, [1]

    def verified(logits, anchor, drafts):
        """The tokens the lane chooses from its rows' ``logits``, in one vector."""
        def announce(op, sequence, count, masks_sent, _d=0, *, ids, masks):
            assert op == OP_DRAFT_MASK and (sequence, count, masks_sent) == (0, 1, len(masks))
            for row, mask in enumerate(ids):
                if mask >= 0:
                    allowed = np.unpackbits(masks[mask:mask + 1].view(np.uint8), bitorder="little").astype(bool)
                    logits[row].masked_fill_(~torch.from_numpy(allowed), float("-inf"))
            return VerifyOutput(clean(compact_packet(logits, 0)[None]), torch.tensor([drafts]), logits)

        owner = SimpleNamespace(head=_RING_HEAD, depth=3, pending=(0, (0,)), decided=None, device_settled=None,
                                drafts=lambda event: None, decide=lambda *decision: None)
        decoder.e = SimpleNamespace(_draft_verify=owner, readback=Readback("cpu"), announce=announce, vocab=len(words),
                                    settle_draft=lambda: None)
        output = VerifyOutput(clean(compact_packet(logits, 0)[None]), torch.tensor([drafts]), logits)
        vector = _Vector((request,), ((0, 192, anchor),), 0, 3, (False,), 0, (False,), output, Readback("cpu"))
        before = len(request.out)
        decoder._mask(vector)
        assert matcher.observed == len(request.out)            # speculative traversal rolled itself back
        decoder._collect_vector(vector)
        assert request.error is None
        return request.out[before:]

    logits = torch.full((4, len(words)), float("-inf"))
    logits[0, 3] = logits[1, 4] = logits[2, 6] = 10.
    logits[2, 5] = 5.
    logits[3].fill_(float("nan"))  # follows an invalid proposal and is unreachable
    chosen = verified(logits, 1, [3, 4, 6])
    assert chosen == [3, 4, 5]
    assert matcher.active and not matcher.finished
    _, calls, complete = plan.parse_finished("".join(words[t] for t in chosen))
    assert complete and calls[0]["function"]["name"] == "now"

    logits = torch.full((4, len(words)), float("-inf"))
    logits[0, 0] = 2.
    logits[1:].fill_(float("nan"))  # a terminating proposal has no child row
    verified(logits, 5, [0, 6, 6])
    assert matcher.finished and request.done


@pytest.mark.parametrize("cancel", [False, True])
def test_constrained_verify_errors_and_cancellation_settle_only_the_affected_lane(cancel):
    from threading import Event

    from providerone.cuda.streams import Stream
    from providerone.engine.grammar import Window
    from providerone.families.deepseek_v4.cuda.engine import (
        FixedDraftDecoder, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_BATCH,
    )

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos = (99,)
    decoder.filling = [SimpleNamespace(background=False, done=False)]       # a prompt fills: nothing runs ahead
    decoder.finishing, decoder.inflight, decoder.streams, decoder.turns = None, None, {}, PromptTurns()
    decoder.verify_rounds_by_active = [0] * 4
    decoder.accepted_by_active = [[], [0] * 4, [0] * 4, [0] * 4]
    sent, emitted, advanced = [], [], []
    windows = []

    def window(tokens, parents):
        windows.append(tokens)
        if cancel and len(windows) == 2:            # the last lane's client leaves while its masks are made
            cancel_event.set()
        return Window(tokens, list(parents))

    first_constraint = SimpleNamespace(advance=lambda tokens: advanced.append((0, tokens)), window=window)
    cancel_event = Event()
    rejected = RuntimeError("a test grammar rejected a chosen token")

    def last_advance(tokens):
        assert not cancel
        advanced.append((2, tokens))
        raise rejected

    last_constraint = SimpleNamespace(advance=last_advance, window=window)
    streams = [Stream([1] * 10, 2, cancel=event, constraint=constraint, out=[slot + 5],
                      emit=lambda tokens, lane=slot: emitted.append((lane, sent[-1][0], tokens)))
               for slot, event, constraint in ((0, None, first_constraint), (1, None, None),
                                                (2, cancel_event, last_constraint))]
    packets = clean(torch.tensor([[[1., float(index + 10), 0.] for index in range(12)]]))

    def announce(op, sequence, count, grammar=0, sampled=0, *, ids):
        sent.append((op, sequence, count, grammar, tuple(ids)))
        if op == OP_DRAFT_VERIFY_BATCH:
            return VerifyOutput(packets, torch.tensor([[10, 11, 12], [14, 15, 16], [18, 19, 20]]), None)

    owner = SimpleNamespace(head=_RING_HEAD, next_sequence=5, depth=3, depth_for=lambda _count: 3, pending=(5, (0, 1, 2)),
                            drafts=lambda event: None)
    decoder.e = SimpleNamespace(readback=Readback("cpu"), _draft_verify=owner, announce=announce, settle_draft=deferred(owner, announce))
    assert decoder._fixed_round(streams, [(0, 10, 5), (1, 10, 6), (2, 10, 7)], _TimingEvent()) == streams
    # no full rows; a grammar without a constrained row sends no masks
    assert sent == [(OP_DRAFT_VERIFY_BATCH, 5, 3, 0, (0, 10, 5, 1, 10, 6, 2, 10, 7)),
                    (OP_DRAFT_COMMIT_BATCH, 5, 3, 0, (0, 1, 1, 1, 2, 0 if cancel else 1))]
    assert windows == [[5, 10, 11, 12], [7, 18, 19, 20]]
    assert advanced == ([(0, [10])] if cancel else [(0, [10]), (2, [18])])
    assert streams[-1].error is (None if cancel else rejected)
    assert emitted == [(0, OP_DRAFT_VERIFY_BATCH, [10]), (1, OP_DRAFT_VERIFY_BATCH, [14])]


def test_fixed_scheduler_verifies_disjoint_lanes_through_a_paused_prompt(monkeypatch):
    from providerone.families.deepseek_v4.cuda.engine import Decoder, FixedDraftDecoder

    calls = []
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    _timed(decoder)
    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(head=_RING_HEAD, bucket=4), settle_draft=lambda: None)
    decoder._broken = decoder.inflight = None
    decoder.streams, decoder.paused, decoder.turns = {}, {}, PromptTurns()
    decoder.filling = [SimpleNamespace(sid=i, draft_seed=True, done=False, cancel=None, out=[10], background=False)
                       for i in range(3)]
    first, second, third = decoder.filling
    decoder.finishing, decoder.grouped = (first, ()), True

    def filled(stream, _result):
        decoder.filling.remove(stream)
        decoder.streams[stream.sid] = stream
        calls.append(("publish-first", stream.sid))
        return []

    def fill():
        stream = decoder.filling[0]
        calls.append(("one-prompt-group", stream.sid))
        decoder.grouped = True
        if stream is second and not decoder.paused:
            decoder.paused = {second.sid: (second, (), 6, None)}
            return []
        decoder.paused = {}
        decoder.finishing = (stream, ())
        return []

    def fixed(live, entries, end):
        assert entries == tuple(s.sid for s in live)
        calls.append(("verify-and-commit", len(live)))
        return []

    decoder._filled = filled
    decoder._fill = fill
    decoder._draft_entry = lambda s: s.sid
    decoder._fixed_round = fixed
    monkeypatch.setattr(Decoder, "_round", lambda _self: calls.append("ordinary") or [])

    for _ in range(4):
        assert decoder.round() == []
    assert calls == [("publish-first", first.sid), ("verify-and-commit", 1), ("one-prompt-group", second.sid),
                     ("verify-and-commit", 1), ("one-prompt-group", second.sid),
                     ("publish-first", second.sid), ("verify-and-commit", 2), ("one-prompt-group", third.sid),
                     ("publish-first", third.sid), ("verify-and-commit", 3)]
    # A fourth filling request does not invalidate any ready draft rings, and with no group behind the last verify its own
    # goes before the next one.
    decoder.filling.append(SimpleNamespace(sid=3, draft_seed=True,
                                          done=False, cancel=None, out=[10], background=False))
    assert decoder.round() == []
    assert calls[-4:] == [("verify-and-commit", 3), ("one-prompt-group", 3), ("publish-first", 3), ("verify-and-commit", 4)]


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize(("sampled", "commit_fails"), [(False, False), (True, False), (False, True)])
def test_load_adaptive_round_switch_drains_runahead_then_restarts_before_verifying(
        monkeypatch, sampled, commit_fails, stored):
    from threading import Event

    from providerone.cuda import cohort
    from providerone.cuda.streams import Stream
    from providerone.engine.exact_sampling import Sampling
    from providerone.families.deepseek_v4.cuda.engine import (
        F_AHEAD, F_COMPACT, F_DRAFT_ROWS, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_BATCH, OP_DRAFT_WINDOW,
        LoadAdaptiveDraftDecoder,
    )

    calls = []
    decoder = LoadAdaptiveDraftDecoder.__new__(LoadAdaptiveDraftDecoder)
    _timed(decoder)
    decoder._broken = decoder.inflight = decoder.ahead = decoder.finishing = None
    decoder.paused, decoder.turns = {}, PromptTurns()
    decoder._draft_round_ms = None
    decoder.eos, decoder.decode_math = (99,), 0
    decoder.flip, decoder.rounds = 0, RoundCosts()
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
    noted, rows_flag = [], F_DRAFT_ROWS if stored else 0
    head = SimpleNamespace(**vars(_RING_HEAD) | {"note_rows": lambda *args: noted.append(args)})
    owner = SimpleNamespace(head=head, bucket=1, depth=5, depth_for=lambda n: 5, next_sequence=0,
                            pending=None)
    last = []

    def packet(tokens):
        # Keyed decisions deliberately differ from the compact packet's argmax.
        return torch.tensor([[[1, 95 if sampled else token, 0] for token in tokens]], dtype=torch.float32)

    def step(entries, ids, rows, flags, sample):
        assert owner.pending is None and rows == list(range(len(entries)))
        assert bool(sample) == sampled
        if flags & F_AHEAD:
            assert flags == F_AHEAD | F_COMPACT | rows_flag and ids == [0, 0]
            ids = last[:]
            calls.append(("ahead", tuple(entries), tuple(ids)))
        else:
            assert flags == F_COMPACT | rows_flag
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
            return VerifyOutput(clean(packet(target)), torch.tensor([[90, 91, 92, 93, 94]]), None,
                                sampled=torch.tensor(target) if sampled else None)
        assert op == OP_DRAFT_COMMIT_BATCH and owner.pending == sequence and ids == (first.slot, 1)
        calls.append(("commit", sequence))
        if commit_fails and sequence == 1:
            raise failed
        owner.pending = None
        owner.next_sequence += 1
        return None

    def fill():
        decoder.e.settle_draft()          # a prompt group's announce settles a decided vector first
        assert owner.pending is None
        decoder.paused, decoder.grouped = {prompt.sid: (prompt, (), 8, None)}, True
        calls.append("prompt group")
        return []

    decoder.e = SimpleNamespace(graphs=SimpleNamespace(sizes=(1, 2), tapped=lambda n: stored), _draft_verify=owner, announce=announce,
                                readback=Readback("cpu"),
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
    assert calls == [("commit", 0), "prompt group", ("ordinary", ((0, 13, 1), (1, 12, 1)), (11, 30)), "prompt group",
                     ("ahead", ((0, 14, 1), (1, 13, 1)), (12, 31)), "drain",
                     ("emit", 0, (12,)), ("emit", 1, (31,)), "prompt group"]
    assert first.draft_stale == second.draft_stale == (not stored) and decoder.draft_bypass_rounds == 2
    if stored:                          # both ordinary rounds' rows are in the ring, behind the verified one: no restart
        assert noted == [(0, 12, 13), (0, 13, 14), (1, 12, 13), (0, 14, 15), (1, 13, 14)]
    second.done = True  # A client-side stop retired its lane after the ahead replay launched.
    calls.clear()
    # The prompt group settles the decided vector first; its failed acknowledgment retires the cohort after the
    # clean vector's token was published.
    expected = ["drain", ("emit", 0, (13,)), *([] if stored else [("window", (0, 15))]), ("verify", 1, (0, 15, 13)),
                ("emit", 0, (14,)), ("commit", 1)]
    if commit_fails:
        with pytest.raises(RuntimeError, match="missing all-rank commit acknowledgment"):
            decoder.round()
        assert calls == expected + ["retire cohort"]
        assert first.out == [10, 11, 12, 13, 14] and first.fed == 16 and owner.pending == 1
        with pytest.raises(RuntimeError, match="out of step") as broken:
            decoder.round()
        assert broken.value.__cause__ is failed and calls == expected + ["retire cohort"]
    else:
        assert decoder.round() == []
        assert calls == expected + ["prompt group"]
        assert first.out == [10, 11, 12, 13, 14] and first.fed == 16 and not first.draft_stale
        assert owner.pending is None and decoder.verify_rounds_by_active == [0, 2]
    assert second.out == [30, 31] and decoder.draft_bypass_rounds == 2


def test_load_adaptive_width_ignores_client_cancellation(monkeypatch):
    from threading import Event

    from providerone.families.deepseek_v4.cuda.engine import Decoder, FixedDraftDecoder, LoadAdaptiveDraftDecoder

    cancelled = Event()
    cancelled.set()
    decoder = LoadAdaptiveDraftDecoder.__new__(LoadAdaptiveDraftDecoder)
    decoder.draft_bypass_width = decoder.draft_fill_bypass_width = 2
    decoder.draft_bypass_rounds, decoder.paused, decoder.turns = 0, {}, PromptTurns()
    decoder._broken, decoder.e = None, SimpleNamespace(settle_draft=lambda: None, prompt_rows=8192)
    decoder.grouped = True                                  # no group goes first
    decoder.streams = {0: SimpleNamespace(sid=0, done=False, cancel=None, background=False)}
    decoder.filling = [SimpleNamespace(sid=1, done=False, cancel=cancelled, prompt=[0] * 100, pos=0, background=False)]
    monkeypatch.setattr(Decoder, "_round", lambda self: ["ordinary"])
    monkeypatch.setattr(FixedDraftDecoder, "_round", lambda self: ["draft"])
    assert decoder.round() == ["draft"] and decoder.draft_bypass_rounds == 0
    cancelled.clear()
    assert decoder.round() == ["ordinary"] and decoder.draft_bypass_rounds == 1


def test_load_adaptive_draft_fill_width_applies_only_while_a_prompt_fills(monkeypatch):
    from providerone.families.deepseek_v4.cuda.engine import Decoder, FixedDraftDecoder, LoadAdaptiveDraftDecoder

    decoder = LoadAdaptiveDraftDecoder.__new__(LoadAdaptiveDraftDecoder)
    decoder.draft_bypass_width, decoder.draft_fill_bypass_width = 6, 3
    decoder.draft_bypass_rounds, decoder.paused, decoder.turns = 0, {}, PromptTurns()
    decoder._broken, decoder.e = None, SimpleNamespace(settle_draft=lambda: None, prompt_rows=8192)
    decoder.grouped = True                                  # no group goes first
    lane = lambda sid=7, background=False: SimpleNamespace(                          # noqa: E731
        sid=sid, done=False, cancel=None, prompt=[0] * 8300, pos=8200, background=background)
    decoder.streams = {i: lane(i) for i in range(2)}
    decoder.filling = [lane()]
    monkeypatch.setattr(Decoder, "_round", lambda self: ["ordinary"])
    monkeypatch.setattr(FixedDraftDecoder, "_round", lambda self: ["draft"])
    assert decoder.round() == ["draft"]                     # a prompt whose chunk has not paused: steady width 6
    decoder.paused = {7: "paused"}
    assert decoder.round() == ["ordinary"]                  # 3 admitted while a chunk is paused across turns
    decoder.filling[0].background = True
    for decoder.turns.credit in (0.0, 400.0):               # a background one beside decoding streams, held or not
        assert decoder.round() == ["draft"]
    decoder.filling.append(lane(8))                         # nor does its paused chunk make a short prompt's fill long
    assert decoder.round() == ["draft"]
    decoder.filling.pop()
    decoder.filling[0].background = False
    decoder.paused = {}
    decoder.filling[0].pos = 100
    assert decoder.round() == ["ordinary"]                  # more than a chunk cap left: its chunk boundaries too
    decoder.filling[0].pos = 8200
    decoder.streams[2], decoder.filling = decoder.filling[0], []
    assert decoder.round() == ["draft"]                     # the same 3 lanes once filled
    decoder.filling, decoder.paused, decoder.streams = [lane()], {7: "paused"}, {}
    assert decoder.round() == ["draft"]                     # 1 admitted lane: below the fill width
    assert decoder.draft_bypass_rounds == 2


@pytest.fixture
def draft_variables(monkeypatch):
    """``engine`` with no draft experiment variable set."""
    from providerone.families.deepseek_v4.cuda import engine

    for name in (engine.DRAFT_ROWS_ENV, engine.COPY_DEPTH_ENV, engine.DRAFT_BYPASS_WIDTH_ENV,
                 engine.DRAFT_FILL_BYPASS_WIDTH_ENV):
        monkeypatch.delenv(name, raising=False)
    return engine


@pytest.mark.parametrize(("value", "width"), [(None, 13), ("1", 1), ("32", 32), ("33", -1), ("0", -1),
                                              ("", -1), ("7.0", -1)])
def test_experimental_draft_bypass_width_environment(draft_variables, monkeypatch, value, width):
    engine = draft_variables
    if value is not None:
        monkeypatch.setenv(engine.DRAFT_BYPASS_WIDTH_ENV, value)
    if width == -1:
        with pytest.raises(ValueError, match="must be an integer from 1 to 32"):
            engine.draft_schedule(None)
    else:
        assert engine.draft_schedule(None)[1] == (width, min(width, 6))


def test_experimental_draft_fill_bypass_width_environment(draft_variables, monkeypatch):
    engine = draft_variables
    monkeypatch.setenv(engine.DRAFT_FILL_BYPASS_WIDTH_ENV, "3")
    assert engine.draft_schedule(None)[1] == (13, 3)
    with pytest.raises(ValueError, match="requires PROVIDERONE_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH"):
        engine.draft_schedule(2)
    monkeypatch.setenv(engine.DRAFT_BYPASS_WIDTH_ENV, "6")
    assert engine.draft_schedule(None)[1] == engine.draft_schedule(2)[1] == (6, 3)
    monkeypatch.setenv(engine.DRAFT_FILL_BYPASS_WIDTH_ENV, "0")
    with pytest.raises(ValueError, match="FILL_BYPASS_WIDTH must be an integer from 1 to 32"):
        engine.draft_schedule(None)


def test_the_built_in_draft_table_ends_below_the_bypass_width_and_copies_at_one_to_four_streams(draft_variables):
    from providerone.families.deepseek_v4.cuda.dspark_serving import own_rows

    shapes, _ = draft_variables.draft_schedule(None)
    assert [width for width, *_ in shapes] == list(range(1, draft_variables.DRAFT_BYPASS_WIDTH))
    assert [depth for _, depth, *_ in shapes] == [31, 22, 13, 20] + [5] * 8
    assert [rows for _, _, rows, _ in shapes] == [32, 24, 16, 24, 24, 24, 32, 32, 32, 32, 32, 32]
    assert [shape[0] for shape in shapes if own_rows(*shape) is not None] == [1, 2]
    assert draft_variables.draft_graph_bytes(shapes, 1 << 20, 4) == 764 << 20
    assert draft_variables.draft_graph_bytes(shapes, 1 << 20, 2) == 1816 << 20


@pytest.mark.parametrize(("depth", "widths"), [(1, 5), (2, 4), (3, 3), (5, 2)])
def test_a_fixed_depth_keeps_the_calibration_bucket(draft_variables, monkeypatch, depth, widths):
    engine = draft_variables
    assert engine.draft_schedule(depth) == (
        tuple((width, depth, width * (depth + 1), None) for width in range(1, widths + 1)), None)
    monkeypatch.setenv(engine.DRAFT_ROWS_ENV, "6,9")
    with pytest.raises(ValueError, match="fixed-depth"):
        engine.draft_schedule(depth)


def test_copied_drafts_deepen_the_narrow_widths_of_a_row_table(draft_variables, monkeypatch):
    engine = draft_variables
    assert engine.copy_depth() == engine.COPY_DEPTH == 31
    assert engine.verify_shapes("6/16/32@.13,8/12/24@.26", 31) == ((1, 31, 32, ((6, 16), 0.13)), (2, 22, 24, ((8, 12), 0.26)))
    assert engine.verify_shapes("2/6/16@.2,12,18,24/32@.2,20/30@.2", 15) == (
        (1, 15, 16, ((2, 6), 0.2)), (2, 10, 12, None), (3, 15, 18, None), (4, 15, 32, ((24,), 0.2)),
        (5, 5, 30, ((20,), 0.2)))
    # past every draft; without a menu; a width that copies not; past the mailboxes of a conditional node's exchanges
    for rows in ("6/17@.2", "16", "6,12,18,24,20/31@.2", "6,12,18,24/33@.2"):
        with pytest.raises(ValueError, match="row counts"):
            engine.verify_shapes(rows, 15)
    monkeypatch.setenv(engine.COPY_DEPTH_ENV, "0")
    assert engine.copy_depth() == 0
    for depth in ("5", "32"):
        monkeypatch.setenv(engine.COPY_DEPTH_ENV, depth)
        with pytest.raises(ValueError, match="COPY_DEPTH must be"):
            engine.copy_depth()


def test_vision_prefill_does_not_disable_ready_text_draft_rounds(monkeypatch):
    from providerone.families.deepseek_v4.cuda.engine import Decoder, FixedDraftDecoder

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    _timed(decoder)
    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(head=_RING_HEAD, bucket=3), settle_draft=lambda: None)
    decoder._broken = decoder.inflight = decoder.finishing = None
    decoder.paused, decoder.turns = {}, PromptTurns()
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
    decoder._fixed_round = lambda active, entries, end: (
        calls.append(("verify", active, entries)) or [])
    decoder._fill = lambda: calls.append(("prefill", decoder.filling[:])) or []

    def ordinary(active):
        assert active is decoder and active.filling == [image]
        return ["ordinary target result"]

    monkeypatch.setattr(Decoder, "_round", ordinary)
    assert decoder.round() == []
    assert calls == [("prefill", [image]), ("verify", (text,), (0,)), ("prefill", [image])]
    assert text.draft_seed
    text.done = True
    assert decoder.round() == ["ordinary target result"]


def test_mixed_round_drains_old_ordinary_work_then_admits_draft_and_advances_background(monkeypatch):
    from threading import Event

    from providerone.cuda.streams import Stream
    from providerone.families.deepseek_v4.cuda.engine import Decoder, FixedDraftDecoder

    calls = []
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    _timed(decoder)
    decoder._broken = decoder.ahead = decoder._draft_round_ms = None
    decoder.paused, decoder.turns = {}, PromptTurns()
    decoder.eos = (99,)
    decoder.rounds = SimpleNamespace(
        add=lambda bucket, ms: calls.append(("ordinary_time", bucket, ms)),
        estimate=lambda bucket: 13 if bucket == 2 else pytest.fail("wrong ordinary bucket"),
    )
    decoder.e = SimpleNamespace(
        _draft_verify=SimpleNamespace(head=_RING_HEAD, bucket=3, depth=3), context=128, graphs=None,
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
    decoder.finishing, decoder.grouped = (joining, "finished prompt"), True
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

    def verify(live, entries, end):
        assert live == (joining,) and entries == ((0, 12, 6),)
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

    decoder._filled, decoder._fixed_round, decoder._fill = finish_prompt, verify, fill_prompt
    monkeypatch.setattr(Decoder, "_launch", launch)
    assert decoder.round() == [cancelled]
    assert calls == ["drain", ("ordinary_time", 2, 10), ("emit", [12]), "finish_prompt", "verify", "launch", "fill"]
    assert joining.draft_seed and cancelled.done and decoder._draft_round_ms is None


def test_verify_owner_keeps_a_depth_per_vector_width_and_bounds_commits_by_that_width():
    from providerone.families.deepseek_v4.cuda.dspark_graph import FixedVerifyOwner, VerifyEntry
    DRAFT_DEPTHS = (5, 4, 3, 2, 1)
    DRAFT_SHAPES = tuple(enumerate(DRAFT_DEPTHS, 1))
    spec, head, ran, committed = SimpleNamespace(commit=lambda *_: None), object(), [], []
    shapes = [SimpleNamespace(bucket=b, depth=d, rows=d + 1, tokens=b * (d + 1), sizes=(b * (d + 1),), copies=None,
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
    from providerone.families.deepseek_v4.cuda.engine import FixedDraftDecoder

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.e = SimpleNamespace(context=context, _draft_verify=SimpleNamespace(depth=depth),
                                target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0]})))
    stream = SimpleNamespace(prompt=[1] * at, out=[2], slot=0)

    assert decoder._draft_entry(stream) == ((0, at, 2) if admitted else None)


@pytest.mark.parametrize(("prompt", "count", "context", "pages"), [
    (64, 64, 1 << 20, 3),       # prompt and reply fill their pages exactly: one more page holds the last drafts
    (64, 40, 1 << 20, 2),       # the pages already have the room
    (64, 64, 128, 2),           # the context bounds it: the reply's last tokens decode undrafted
])
def test_admission_reserves_the_pages_of_a_verify_frame_at_the_replys_end(prompt, count, context, pages):
    from providerone.families.deepseek_v4.cuda.engine import FixedDraftDecoder

    decoder, placed = FixedDraftDecoder.__new__(FixedDraftDecoder), []
    decoder.e = SimpleNamespace(context=context, budget=1 << 30, slot_bytes=lambda rows: rows,
                                _draft_verify=SimpleNamespace(depth=15))
    decoder._broken, decoder.next_id, decoder.filling, decoder.draft_room = None, 0, [], 15
    decoder.place = lambda s, capacity, reuse, publish: placed.append(capacity)
    decoder._admitted = lambda s: None
    stream = SimpleNamespace(prompt=[1] * prompt, count=count, vision=None, probabilities=None, draft=True,
                             publish=True, penalties=None, slot=0)
    decoder.admit(stream)
    assert placed == [pages * 64]

    decoder.e.target = SimpleNamespace(pool=SimpleNamespace(owned={0: [0] * pages}))
    stream.out = [2] * (count - 1)                      # one token to go: the furthest anchor
    assert (decoder._draft_entry(stream) is None) == (context == 128)


def test_a_full_verify_vector_drafts_three_streams_and_the_others_resume_later():
    from providerone.cuda.streams import Stream
    from providerone.families.deepseek_v4.cuda.engine import FixedDraftDecoder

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
    from providerone.cuda.streams import Stream
    from providerone.families.deepseek_v4.cuda.engine import FixedDraftDecoder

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
    from providerone.families.deepseek_v4.cuda.engine import FixedDraftDecoder, OP_DRAFT_WINDOW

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
    from providerone.families.deepseek_v4.cuda.engine import DS41Engine, OP_DRAFT_WINDOW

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
    from providerone.families.deepseek_v4.cuda import engine as module
    from providerone.families.deepseek_v4.cuda.engine import DS41Engine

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
    from providerone.families.gemma4.sm70.ops import OP_SNAP
    engine._run(OP_SNAP, 4, 6, 1, 0, [])     # a snapshot only reads the slot
    assert reset == []


def test_a_restarted_draft_window_starts_at_its_anchor_until_a_reset():
    from providerone.families.deepseek_v4.cuda.dspark_head import DSparkHead

    head = DSparkHead.__new__(DSparkHead)
    head.device = torch.device("cpu")
    head.window_start = torch.zeros(4, dtype=torch.int64)
    head.coverage, head.started = {}, {}
    head.ring = torch.ones(4, 3, 256, 1, dtype=torch.float16)
    head.restart_window([1, 3], [190, 7])
    assert head.window_start.tolist() == [0, 190, 0, 7] and head.masks(1, 189) and not head.masks(1, 190)
    head.reset_slot(1)
    head.reset_slot(3)
    assert not head.masks(1, 0)
    assert head.window_start.tolist() == [0, 0, 0, 0] and not head.ring[1].any()


def test_cold_long_prompt_seeds_the_whole_draft_window_across_singleton_tail():
    from providerone.cuda.streams import Stream
    from providerone.families.deepseek_v4.cuda.engine import FixedDraftDecoder
    from providerone.families.deepseek_v4.cuda.prefix import chunk_end, chunk_splits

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

    from providerone.families.deepseek_v4.cuda.engine import DS41Engine, F_PROMPT, OP_LAYERS, OP_STEP, _HEAD

    engine = DS41Engine.__new__(DS41Engine)
    engine.rank, engine.world, engine.slots, engine.units = 0, 8, 4, 80
    engine.geometry = SimpleNamespace(hidden=8)
    engine.expert_observer = None
    engine.parts, engine.layer_marks = {}, None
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
        begin=lambda step, after: {"step": step}, layers_with_draft_taps=taps,
        end=lambda _state, rows: rows.tolist(),
    )
    engine.coll = SimpleNamespace(gather=lambda value: value)
    engine.graphs = SimpleNamespace(sizes=(1,), run=lambda *args, **kwargs: graph_calls.append(args) or "graph")

    result = engine.step([(2, 65, 1)], [10], [0], pause_after_units, tap_from=0)
    if pause_after_units:
        assert result is None and not seeded and list(engine.parts) == [2]
        assert engine.announce(OP_LAYERS, 80, 2) == [0]
        assert not engine.parts and segments == [pause_after_units, 80]
    else:
        assert result == [0] and segments == [80]
    assert not graph_calls
    assert seeded == [([2], [65], [[7.0] * 24])]
    payload = array.array("i", [2, 65, 1, 10, 0, 0, -1]).tobytes()
    assert frames[0] == _HEAD.pack(OP_STEP, 1, 1, 1, F_PROMPT | pause_after_units) + payload
    assert engine.step([(2, 65, 1)], [10], [0]) == "graph"
    assert len(graph_calls) == 1


@pytest.mark.parametrize("pause_after_units", [0, 60])
def test_a_chunk_that_leaves_rows_out_seeds_the_draft_head_at_its_own_positions(pause_after_units):
    from dataclasses import replace

    from providerone.families.deepseek_v4.cuda.engine import DS41Engine, OP_LAYERS

    engine = DS41Engine.__new__(DS41Engine)
    engine.rank, engine.world, engine.slots, engine.units = 0, 8, 4, 80
    engine.geometry = SimpleNamespace(hidden=8)
    engine.expert_observer = engine.graphs = None
    engine.parts, engine.layer_marks = {}, None
    engine.pipes = SimpleNamespace(send=lambda _frame: None)
    seeded = []

    def begin(step, after):
        assert after == 0
        return {"step": step}

    def taps(state, stop, indices, out, marks):
        assert indices.tolist() == list(range(572, 700))        # rows of the whole chunk
        if len(state["step"].positions) == 700:                 # Target._trim: the last 509 rows go on
            state["step"] = replace(state["step"], positions=state["step"].positions[191:])
        out.copy_(indices[:, None].expand(-1, 24))

    engine._draft_verify = SimpleNamespace(pending=None, head=SimpleNamespace(
        insert_context=lambda *rows: seeded.append(rows), note_rows=lambda *args: None))
    engine.target = SimpleNamespace(device=torch.device("cpu"), pool=SimpleNamespace(owned={2: list(range(16))}),
                                    begin=begin, layers_with_draft_taps=taps, end=lambda _state, rows: rows.tolist())
    engine.coll = SimpleNamespace(gather=lambda value: value)
    result = engine.step([(2, 300, 700)], [10] * 700, [699], pause_after_units, tap_from=572, after=0)
    assert (result or engine.announce(OP_LAYERS, 80, 2)) == [699]
    (slots, values, positions), = seeded
    assert slots.tolist() == [2] * 128 and positions.tolist() == list(range(872, 1000))
    assert values[:, 0].tolist() == list(range(572, 700))


def test_image_prompt_tail_taps_its_image_and_text_rows_into_the_draft_head():
    from providerone.families.deepseek_v4.cuda.engine import DS41Engine, F_IMAGE
    from providerone.families.deepseek_v4.cuda.vision import IMAGE_TOKEN_ID, OUT_DIM

    engine = DS41Engine.__new__(DS41Engine)
    engine.rank, engine.world, engine.slots, engine.units, engine.vocab = 0, 8, 4, 80, 1000
    engine.geometry = SimpleNamespace(hidden=8)
    engine.expert_observer = None
    engine.parts, engine.layer_marks = {}, None
    engine.pipes = SimpleNamespace(send=lambda _frame: None)
    engine.image_features = torch.zeros(2, OUT_DIM, dtype=torch.float16)
    seen, seeded = {}, []

    def begin(step, after):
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
    from providerone.cuda.streams import Stream
    from providerone.families.deepseek_v4.cuda import engine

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
    decoder.e = SimpleNamespace(graphs=None)
    decoder._launch([eligible], {})
    assert eligible.draft_seed and eligible.draft_stale
    assert eligible.stats()["dspark_fallback"] == "ordinary_decode"


def test_paused_prefill_disjointness_is_checked_before_vector_transport():
    from providerone.families.deepseek_v4.cuda.engine import DS41Engine, OP_DRAFT_VERIFY_BATCH

    engine = DS41Engine.__new__(DS41Engine)
    engine.parts = {4: object(), 8: object()}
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
    from providerone.cuda.device_sampling import WORDS, row_words
    from providerone.families.deepseek_v4.cuda.engine import DS41Engine, OP_DRAFT_VERIFY_BATCH

    engine = DS41Engine.__new__(DS41Engine)
    engine.parts = {0: object()}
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

    from providerone.families.deepseek_v4.cuda.engine import _HEAD, DS41Engine, OP_ATTACH, OP_DRAFT_VERIFY_BATCH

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
    from providerone.engine.exact_sampling import Sampling
    from providerone.families.deepseek_v4.cuda.dspark_serving import decide_sampled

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
    from providerone.cuda.sampling import sample_rows
    from providerone.engine.exact_sampling import Sampling
    from providerone.families.deepseek_v4.cuda.dspark_serving import decide_sampled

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
    from providerone.engine.exact_sampling import Sampling
    from providerone.families.deepseek_v4.cuda.dspark_serving import decide_sampled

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


@pytest.mark.parametrize("top_p", (0.95, 1.0))
def test_fixed_round_draws_sampled_lanes_on_the_device_and_commits_the_serial_tokens(top_p):
    """The lane with a nucleus cut draws after the frame, the other one in it."""
    from providerone.cuda.streams import Stream
    from providerone.engine.exact_sampling import Sampling
    from providerone.cuda.device_sampling import WORDS, row_words
    from providerone.families.deepseek_v4.cuda.engine import (
        FixedDraftDecoder, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_BATCH,
    )

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos = (99,)
    decoder.verify_rounds_by_active = [0] * 4
    decoder.accepted_by_active = [[], [0] * 4, [0] * 4, [0] * 4]
    sent = []
    policy = Sampling(3, temperature=1.0, top_k=0, top_p=top_p)
    greedy = Stream([1] * 10, 8, out=[5])
    sampled = Stream([1] * 10, 8, policy, out=[6])
    for slot, stream in enumerate((greedy, sampled)):
        stream.slot, stream.draft_seed = slot, True
    packets = clean(torch.tensor([[[1., 10., 0.], [1., 11., 0.], [1., 12., 0.], [1., 13., 0.],
                                   [1., 1., 0.], [1., 1., 0.], [1., 1., 0.], [1., 1., 0.]]]),
                    [0] * 8 if top_p < 1 else [0, 0, 0, 0, 4, 4, 9, 3])

    def announce(op, seq, count, grammar=0, lanes=0, *, ids):
        sent.append((op, seq, count, grammar, lanes, tuple(ids)))
        if op == OP_DRAFT_VERIFY_BATCH:
            # the sampled lane's device draws: rows 0 and 1 match drafts 4, 4; row 2 draws 9, not the draft 2
            return VerifyOutput(packets, torch.tensor([[10, 11, 12], [4, 4, 2]]), None,
                                sampled=torch.tensor([4, 4, 9, 3]) if top_p < 1 else None)

    owner = SimpleNamespace(head=_RING_HEAD, next_sequence=4, depth=3, bucket=3, depth_for=lambda _count: 3)
    decoder.e = SimpleNamespace(readback=Readback("cpu"), _draft_verify=owner, context=64, settle_draft=deferred(owner, announce),
                                target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0], 1: [1]})),
                                announce=announce)
    lanes = [greedy, sampled]
    entries = [decoder._draft_entry(stream) for stream in lanes]
    decoder._fixed_round(lanes, entries, _TimingEvent())
    op, _, _, grammar, device, ids = sent[0]
    assert (op, grammar, device) == (OP_DRAFT_VERIFY_BATCH, 0, 0b10)
    assert list(ids[6:]) == row_words(policy) and len(ids) == 6 + WORDS
    # Both lanes continue: their counts wait for the next verify (or the commit before another operation).
    assert len(sent) == 1 and owner.decided == (4, ((0, 4), (1, 3)))
    decoder.e.settle_draft()
    assert sent[1] == (OP_DRAFT_COMMIT_BATCH, 4, 2, 0, 0, (0, 4, 1, 3))
    assert greedy.out == [5, 10, 11, 12, 13] and sampled.out == [6, 4, 4, 9]


@pytest.mark.parametrize("waiting", ("none", "background held back", "background due", "foreground"))
def test_fixed_round_runs_the_next_verify_ahead_on_device_decisions_until_a_lane_can_end(waiting):
    from providerone.cuda.streams import Stream
    from providerone.families.deepseek_v4.cuda.dspark_graph import VerifyOutput
    from providerone.families.deepseek_v4.cuda.engine import (
        FixedDraftDecoder, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_VERIFY_BATCH,
    )

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos = (99,)
    decoder.verify_rounds_by_active = [0, 0]
    decoder.accepted_by_active = [[], [0] * 4]
    decoder._broken = decoder.inflight = decoder.finishing = None
    decoder.filling, decoder.paused = [], {}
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

    owner = SimpleNamespace(head=_RING_HEAD, next_sequence=0, depth=3, bucket=1, depth_for=lambda _count: 3,
                            pending=None, settle_rooms=None, locate=lambda positions: located.append(positions),
                            ahead_end=lambda: device["at"] + 2 * 4)
    located = []
    decoder.e = SimpleNamespace(readback=Readback("cpu"), _draft_verify=owner, context=64, settle_draft=deferred(owner, announce),
                                target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0]})), announce=announce)
    decoder.turns = PromptTurns(clock=lambda: 0.0)
    _timed(decoder)
    if waiting != "none":
        decoder.filling = [SimpleNamespace(background=waiting != "foreground", done=False)]
        decoder.turns.credit = 0.0 if waiting == "background held back" else 400.0
        decoder._fill = lambda: []
        if waiting != "background held back":           # a prompt's group runs next: nothing ahead of it
            assert decoder.round() == [] and decoder.vector is None
            assert [op for op, _, _ in sent] == [OP_DRAFT_VERIFY_BATCH]
            return
    assert decoder.round() == [] and decoder.round() == [] and decoder.round() == []
    assert decoder.round() == [lane]
    # Each AHEAD frame decides the vector in flight under the room before its tokens: the host's same decision.
    assert sent == [(OP_DRAFT_VERIFY_BATCH, 0, (0, 10, 5)), (OP_DRAFT_VERIFY_AHEAD, 1, (11, 1, 99)),
                    (OP_DRAFT_VERIFY_AHEAD, 2, (8, 1, 99)), (OP_DRAFT_VERIFY_AHEAD, 3, (5, 1, 99)),
                    (OP_DRAFT_COMMIT_BATCH, 3, (0, 2))]
    assert lane.out == [5, *range(111, 122)] and lane.fed == 21 and lane.done
    assert located == [{0: 13}, {0: 16}, {0: 19}] and decoder.vector is None
    assert decoder.accepted_by_active[1] == [0, 0, 4, 0]


def _idle_grammar_lanes(fail_at=None, trigger=115):
    """A decoder over two lanes whose drafts are all the target's tokens (q + 100 after position q), and the frames it
    sends: a free lane, and one with an idle grammar whose ``advance`` fails at ``fail_at``."""
    from providerone.cuda.streams import Stream
    from providerone.engine.grammar import Window
    from providerone.families.deepseek_v4.cuda.engine import (
        FixedDraftDecoder, OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_VERIFY_BATCH,
    )

    class Grammar:
        active, seen = False, ()

        def advance(self, tokens):
            if fail_at in tokens:
                raise ValueError("the reply's grammar failed")
            self.seen = (*self.seen, *tokens)
            self.active |= trigger in tokens

        def window(self, tokens, parents):
            return Window(tokens, parents)

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos = (99,)
    decoder.verify_rounds_by_active = [0] * 3
    decoder.accepted_by_active = [[], [0] * 4, [0] * 4]
    decoder._broken = decoder.inflight = decoder.finishing = None
    decoder.filling, decoder.paused = [], {}
    free = Stream([1] * 10, 40, out=[5])
    ruled = Stream([1] * 10, 40, constraint=Grammar(), out=[5])
    for slot, lane in enumerate((free, ruled)):
        lane.slot, lane.draft_seed, lane.forced, lane.draft_stale = slot, True, None, False
    decoder.streams = {0: free, 1: ruled}
    _timed(decoder)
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

    owner = SimpleNamespace(head=_RING_HEAD, next_sequence=0, depth=3, bucket=2, depth_for=lambda _count: 3,
                            pending=None, decided=None, settle_rooms=None, locate=lambda positions: None,
                            ahead_end=lambda: max(at) + 8, drafts=lambda event: None)
    decoder.e = SimpleNamespace(readback=Readback("cpu"), _draft_verify=owner, context=64, settle_draft=deferred(owner, announce),
                                target=SimpleNamespace(pool=SimpleNamespace(owned={0: [0], 1: [1]})),
                                announce=announce)
    return decoder, owner, free, ruled, sent


@pytest.mark.parametrize("trigger", [114, 115])
def test_run_ahead_continues_through_a_grammars_trigger(trigger):
    """Two lanes, one with an idle grammar whose trigger is the last token of its first block, which no draft was, or the
    first draft of its second: from then on its rows are decided under the grammar, and every verify runs ahead."""
    from providerone.families.deepseek_v4.cuda.engine import OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_VERIFY_BATCH

    decoder, _, free, ruled, sent = _idle_grammar_lanes(trigger=trigger)
    for _ in range(3):                      # blocks at 10, 14 and 18, each decided as its successor starts
        assert decoder.round() == []
    assert [frame[0] for frame in sent] == [OP_DRAFT_VERIFY_BATCH, *[OP_DRAFT_VERIFY_AHEAD] * 3]
    # (room, stops) of the free and the ruled lane, then the end token. A grammar lane's room: the rows its grammar keeps.
    assert [frame[3] for frame in sent[1:]] == [(39, 1, 4, 1, 99), (35, 1, 4, 1, 99), (31, 1, 4, 1, 99)]
    assert free.out == ruled.out == [5, *range(111, 123)]           # no token lost or repeated
    assert ruled.constraint.seen == tuple(ruled.out[1:])


def test_a_grammar_that_fails_on_its_chosen_tokens_ends_only_its_own_run_ahead_lane():
    decoder, owner, free, ruled, _ = _idle_grammar_lanes(fail_at=113)
    assert decoder.round() == [ruled]
    assert "grammar failed" in str(ruled.error) and ruled.out == [5]        # nothing of the failed choice is published
    # The free lane keeps its tokens; in the successor already in flight the failed lane commits nothing.
    assert free.out == [5, *range(111, 115)] and owner.settle_rooms()[1] == (free.count - len(free.out), 0)


def test_an_idle_strict_grammar_constrains_no_row_before_a_drafted_trigger():
    xgr = pytest.importorskip("xgrammar")

    from providerone.engine.grammar import Grammars
    from providerone.families.deepseek_v4.strict_tools_v41 import CLOSE, INVOKE_END, OPEN, Plan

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
    parents = [-1, 0, 1, 2]
    window = matcher.window([1, 1, 1, 1], parents)              # free thinking
    assert window.tokens == [1, 1, 1, 1] and not window.rows
    window = matcher.window([1, 1, 2, 3], parents)              # a drafted </think>
    assert window.tokens == [1, 1, 2, 3] and window.rows == [2, 3]
    assert matcher.observed == 1 and matcher.idle()             # the window rolled itself back
    matcher.advance([1, 2])
    assert not matcher.idle()


def test_unmasked_streams_and_run_ahead_with_an_idle_grammar():
    from types import SimpleNamespace as NS

    from providerone.families.deepseek_v4.cuda.round_sampling import device_decided, needs_row, plain, unmasked

    idle = NS(idle=lambda: True)
    busy = NS(idle=lambda: False)
    stream = lambda constraint: NS(forced=None, history=None, probabilities=None, sampling=None, constraint=constraint)
    assert unmasked(stream(None)) and unmasked(stream(idle)) and not unmasked(stream(busy))
    assert unmasked(stream(NS())) is False                       # a constraint without ``idle`` is always masked
    assert plain(stream(idle)) and device_decided(stream(idle)) and not needs_row(stream(idle))
    assert not plain(stream(busy)) and needs_row(stream(busy))


def test_draft_ring_coverage_tracks_contiguous_rows_resets_and_wrap():
    from providerone.families.deepseek_v4.cuda.dspark_head import RING, WINDOW, DSparkHead

    head = DSparkHead.__new__(DSparkHead)
    head.device = torch.device("cpu")
    head.window_start = torch.zeros(4, dtype=torch.int64)
    head.ring = torch.zeros(4, 1, RING, 1, dtype=torch.float16)
    head.coverage, head.started = {}, {}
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
    """A CUDA timing event stand-in: drafted rounds time themselves on the device."""

    def record(self):
        pass

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return 30.0


def _timed(decoder):
    decoder._draft_round_events, decoder.verifies = (_TimingEvent(), _TimingEvent()), RoundCosts()


def _cached_resume(**fields):
    base = dict(draft=True, token_limit=None, forced=None, constraint=None, stop_eos=True, history=None,
                probabilities=None, sampling=None, head=None, pos=1215, prompt=list(range(1255)), vision=None,
                slot=1, background=False)
    return SimpleNamespace(**(base | fields))


def _admitting_decoder(covered, masked=False):
    from providerone.families.deepseek_v4.cuda.engine import FixedDraftDecoder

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
    from providerone.families.deepseek_v4.cuda import engine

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
    from providerone.families.deepseek_v4.cuda import engine

    monkeypatch.setattr(engine.Decoder, "_launch", lambda *_args: None)
    stream = _cached_resume()
    decoder, _ = _admitting_decoder(False)
    decoder._admitted(stream)
    decoder.e.graphs = SimpleNamespace(tapped=lambda n: False)
    decoder._launch([stream], {})                         # its tail rows end before the ordinary token
    assert stream.draft_stale and stream.draft_window_from is None
    # A round that stores its rows starts the window again there; later ones extend it.
    noted = []
    decoder.e.graphs, decoder.e._draft_verify.head.note_rows = SimpleNamespace(tapped=lambda n: True), lambda *a: noted.append(a)
    for stream.fed in (1300, 1301):
        decoder._launch([stream], {})
    assert stream.draft_stale and stream.draft_window_from == 1299 and noted == [(1, 1299, 1300), (1, 1300, 1301)]


def test_a_stored_ordinary_round_keeps_an_admitted_window():
    from providerone.families.deepseek_v4.cuda import engine

    stream = _cached_resume()                             # partial: its tail was tapped from 1215 on
    decoder, _ = _admitting_decoder(False)
    decoder._admitted(stream)
    decoder.e._draft_verify.head.note_rows = lambda *args: None
    stream.fed = 1256
    decoder._stored([stream])
    assert stream.draft_stale and stream.draft_window_from == 1215
    decoder.e.graphs = SimpleNamespace(tapped=lambda n: n <= 12)
    assert decoder._draft_rows([stream]) == engine.F_DRAFT_ROWS and decoder._draft_rows([stream] * 13) == 0
    stream.draft_seed = False                             # nobody drafts: nothing to store
    assert decoder._draft_rows([stream]) == 0


def test_a_window_start_no_vector_moved_still_masks_after_an_ordinary_reply(monkeypatch):
    """A resume rewinds below the start of the slot's window, and its whole reply decodes in ordinary rounds that store
    their rows: the pending restart never runs. The next turn's rows are all there, but the start still hides them."""
    from providerone.families.deepseek_v4.cuda import engine
    from providerone.families.deepseek_v4.cuda.dspark_head import RING, DSparkHead

    monkeypatch.setattr(engine.Decoder, "_launch", lambda *_args: None)
    head = DSparkHead.__new__(DSparkHead)
    head.device, head.coverage, head.started = torch.device("cpu"), {}, {}
    head.window_start, head.ring = torch.zeros(2, dtype=torch.int64), torch.zeros(2, 1, RING, 1, dtype=torch.float16)
    decoder, _ = _admitting_decoder(True)
    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(head=head), graphs=SimpleNamespace(tapped=lambda n: True))
    head.note_rows(1, 4800, 5000)
    head.restart_window([1], [5000])
    head.note_rows(1, 5000, 5010)
    for pos, length, reply in ((4900, 4950, 30), (4980, 5030, 0)):
        head.truncate(1, pos)
        turn = _cached_resume(pos=pos, prompt=list(range(length)))
        head.note_rows(1, pos, length)                    # the prompt's own rows
        decoder._admitted(turn)
        for turn.fed in range(length + 1, length + 1 + reply):
            decoder._launch([turn], {})
    lo = 5030 - 128
    assert head.covers(1, lo, 4980, 5030) and head.window_start[1] == 5000
    assert not turn.draft_stale and turn.draft_window_from == lo      # the window restarts at its first row
    decoder.e.announce = lambda op, count, *, ids: head.restart_window(ids[0::2], ids[1::2])
    decoder._restart_windows([(turn, (1, 5030, 7))])
    assert head.window_start[1] == lo and not head.masks(1, lo) and head.coverage[1][:2] == (lo, 5030)


def test_decode_graphs_store_the_rows_they_replayed():
    from providerone.families.deepseek_v4.cuda.graphs import TAP_STREAMS, DecodeGraphs, buckets

    graphs, stored = DecodeGraphs.__new__(DecodeGraphs), []
    graphs.sizes, graphs.taps = buckets(32), torch.arange(TAP_STREAMS * 2.0).view(TAP_STREAMS, 2)
    assert [n for n in range(1, 40) if graphs.tapped(n)] == list(range(1, TAP_STREAMS + 1))
    staged = torch.tensor([[7, 8, 0], [40, 50, 0], [2, 5, 9]])
    shape = SimpleNamespace(stage=lambda *a, **k: None, staged=staged, taps=graphs.taps[:3], run=lambda: torch.zeros(1, 3, 3),
                            local=None, host_compact=[torch.zeros(1, 3, 3)] * 2, host_ids=[torch.zeros(3)] * 2,
                            next_ids=torch.zeros(3), flip=0)
    graphs.classes, graphs.shapes, graphs.last = {2: [64], 3: [64]}, {(2, 64): shape}, None
    graphs.e = SimpleNamespace(rank=0, _draft_verify=SimpleNamespace(head=SimpleNamespace(
        insert_context=lambda *a: stored.append([t.tolist() for t in a]))))
    graphs.run([(2, 40, 1), (5, 50, 1)], [7, 8], True, full=False)
    assert stored == []
    graphs.run([(2, 40, 1), (5, 50, 1)], [7, 8], True, full=False, draft_rows=True)
    assert stored == [[[2, 5], [[0.0, 1.0], [2.0, 3.0]], [40, 50]]]     # the live rows only: slots, taps, positions
    shape.taps = None
    with pytest.raises(RuntimeError, match="no draft rows"):
        graphs.run([(2, 40, 1), (5, 50, 1)], [7, 8], True, full=False, draft_rows=True)


def test_a_timed_fixed_round_ends_its_device_time_at_the_launch_not_after_the_host_decisions():
    from providerone.families.deepseek_v4.cuda.engine import FixedDraftDecoder

    order = []
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder._launch_vector = lambda live, entries: order.append("launch") or "vector"
    decoder._continue = lambda vector: order.append(("collect and decide", vector)) or ["done"]
    end = SimpleNamespace(record=lambda: order.append("end"))
    assert decoder._fixed_round(("lane",), ((0, 1, 2),), end) == ["done"]
    assert order == ["launch", "end", ("collect and decide", "vector")]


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
    """The layout launch (torch operations on the CPU) against the serial rule: ties,
    NaN and infinite confidences, scratch lanes, and every row tensor of the frame."""
    import random

    from providerone.families.deepseek_v4.cuda.dspark_graph import shared_rows

    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    engine, head, spec, _ = owners(device)
    rng = random.Random(5)
    for bucket, depth, tokens in ((3, 5, 12), (2, 5, 3), (3, 5, 16), (1, 5, 4), (2, 3, 6)):
        shape = SpecShape(engine, head, spec, bucket, depth, engine.context, tokens=tokens)
        assert shape.rows == depth + 1 and shape.packets.shape == (8, (2 * bucket * (depth + 1) + 1) * 3)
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
                assert shape.owners[at:at + n].tolist() == [slots[i]] * n
                assert kept[i].tolist() == block[1:] + [-1] * (depth + 1 - n)
                assert shape.row_of[i * (depth + 1):(i + 1) * (depth + 1)].tolist() == [
                    at + min(j, n - 1) for j in range(depth + 1)]
                at += n


def test_a_menu_runs_the_row_count_worth_most_at_its_price():
    """The layout launch (torch operations on the CPU) against the rule itself, over dead lanes and NaN confidences; a forced count
    overrides it."""
    import random

    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    engine, head, spec, _ = owners(device)
    rng, seen = random.Random(11), set()
    for bucket, sizes, price in ((1, (2, 3, 4, 6), 0.24), (3, (5, 9, 14), 0.3), (2, (4, 12), 0.35), (3, (6, 18), 0.1)):
        engine.target.hash_state.max_tokens = 32
        shape = SpecShape(engine, head, spec, bucket, 5, engine.context, tokens=sizes[-1], menu=(sizes[:-1], price))
        assert shape.sizes == sizes and [step.ids.numel() for step in shape.steps] == list(sizes)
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


@pytest.mark.parametrize("etp", (4, 2, 1))
def test_a_menus_sums_stay_on_the_mailboxes_at_every_etp(etp):
    """The conditional graph nodes of a menu's forwards refuse NCCL, which ETP 2 and 1 take past 16 and 11 rows in
    every other frame."""
    from providerone.families.deepseek_v4.cuda.collectives import HIER_MAX, Collectives
    from providerone.families.deepseek_v4.cuda.engine import MENU_ROWS

    engine, head, spec, _ = owners(torch.device("cpu"))
    target, begin, paths = engine.target, engine.target.begin, []
    target.hash_state.max_tokens = 32
    admits = lambda rows, dims, f32=False: rows
    target.c = coll = Collectives(SimpleNamespace(small_gather_bytes=1 << 18, small_gather=SimpleNamespace(
        hier_lines=admits, reduce_lines=admits,
        hier128_units=admits if etp == 4 else lambda *_: 0)), etp=etp)
    target.begin = lambda step: paths.append(coll.path(step.ids.numel() * 5120, 5120)) or begin(step)
    limits = coll.ll_max, coll.hier_max
    menu = SpecShape(engine, head, spec, 4, 5, engine.context, tokens=24, menu=((12, 17), 0.2))
    menu._stage(())
    for size in range(3):
        menu._body(size)
    assert paths == ["hier128" if etp == 4 else "hier"] * 3
    assert (coll.ll_max, coll.hier_max) == limits and MENU_ROWS * 5120 <= HIER_MAX
    SpecShape(engine, head, spec, 4, 5, engine.context).run(())
    assert paths[3:] == ["hier128" if etp == 4 else "nccl"]
    coll.reduce = coll.small = False                    # no small collectives on this host, or switched off
    with pytest.raises(RuntimeError, match="needs the small NVLink collectives for 24 rows"):
        menu._body(0)
    assert (coll.ll_max, coll.hier_max) == limits


def test_a_frame_with_shared_rows_returns_every_lane_in_the_full_layout():
    engine, head, spec, events = owners(torch.device("cpu"))
    scores = torch.tensor([[3.0, 3.0, -4.0], [-5.0, 0.0, 0.0], [4.0, 4.0, 4.0]])
    plain = head.draft
    head.draft = lambda *args, **options: (plain(*args, **options)[0], scores)
    shape = SpecShape(engine, head, spec, 3, 3, engine.context, tokens=8)        # three anchors, five drafts of nine
    output = shape.run((VerifyEntry(2, 126, 11), VerifyEntry(0, 40, 20), VerifyEntry(3, 5, 30)))
    step = engine.target.last
    drafts, _ = plain(torch.tensor([11, 20, 30]), None, None, lambda ids: ids[:, None].half(), lambda x: x, depth=3)
    first, second, third = drafts.tolist()
    assert step.qsl.tolist() == [0, 3, 4, 8] and step.token_req.tolist() == [0, 0, 0, 1, 2, 2, 2, 2]
    assert step.ids.tolist() == [11, *first[:2], 20, 30, *third]
    assert step.positions.tolist() == [126, 127, 128, 40, 5, 6, 7, 8]
    assert output.drafts.tolist() == [[*first[:2], -1], [-1] * 3, third]
    # each output row reads its verify row; a lane's rows past its end repeat its last one and are never reached
    ids = [11, *first[:2], first[1], *[20] * 4, 30, *third]
    assert output.lane_logits([0, 1, 2], 4)[:, 0].tolist() == [float(t) for t in ids]
    assert output.lane_logits([0, 2], 4)[:, 0].tolist() == [float(t) for t in ids[:4] + ids[8:]]
    assert output.compact.shape == (8, 13, 3) and output.packets.shape == (8, 75)
    assert head.rotary[2, [126, 127, 128]].tolist() == [126, 127, 128] and head.rotary[0, 40] == 40
    # acceptance stops where the verified drafts do, whatever the rows past them hold
    compact = torch.zeros(8, 12, 3)
    tokens = [*first[:2], 7, 7, 1, 1, 1, 1, *third, 9]
    compact[:, :, 1] = torch.tensor(tokens, dtype=torch.float32)
    counts = shape.accept(VerifyOutput(clean(compact), output.drafts, None), None, [-1] * 3, [9] * 3, [0] * 3, [])
    assert counts.tolist() == [3, 1, 4] and shape._staged[0].tolist() == [7, 1, 9]
    for tokens in (3, 13, True):
        with pytest.raises(ValueError, match="at least one draft and at most every draft"):
            SpecShape(engine, head, spec, 3, 3, engine.context, tokens=tokens)


def test_a_lane_is_decided_from_the_rows_its_vector_verified():
    """Three lanes of one shared vector: two drafts verified and kept, none verified, and a grammar lane whose window has
    only its verified drafts."""
    from providerone.cuda.streams import Stream
    from providerone.families.deepseek_v4.cuda.engine import FixedDraftDecoder, _Vector

    seen = []

    class Constraint:
        def window(self, tokens, parents):
            seen.append(list(tokens))
            return SimpleNamespace(tokens=tokens, rows=(), bits=None)

        def advance(self, tokens):
            seen.append(list(tokens))

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos, decoder._broken, decoder.vector = (99,), None, None
    decoder.verify_rounds_by_active, decoder.accepted_by_active = [0] * 4, [[]] + [[0] * 4 for _ in range(3)]
    lanes = [Stream([1, 2], 20, out=[5]) for _ in range(3)]
    for slot, lane in enumerate(lanes):
        lane.slot = slot
    lanes[2].constraint = Constraint()
    owner = SimpleNamespace(head=_RING_HEAD, depth_for=lambda _count: 3, decided=None, device_settled=None,
                            pending=(0, (0, 1, 2)), drafts=lambda event: None)
    owner.decide = lambda sequence, decisions: setattr(owner, "decided", decisions)
    decoder.e = SimpleNamespace(_draft_verify=owner)
    rows = torch.zeros(12, 3)
    rows[:, 0], rows[:, 1] = 1.0, torch.tensor([10., 11., 12., 12., 20., 20., 20., 20., 30., 31., 31., 31.])
    packets = clean(rows[None].expand(8, -1, -1).clone())
    drafts = torch.tensor([[10, 11, -1], [-1, -1, -1], [30, -1, -1]])
    vector = _Vector(tuple(lanes), ((0, 2, 5), (1, 2, 5), (2, 2, 5)), 0, 3, (False,) * 3, 0, (False,) * 3,
                     VerifyOutput(packets, drafts, None), Readback("cpu"))
    decoder._mask(vector)
    assert decoder._collect_vector(vector) == []
    assert [lane.out for lane in lanes] == [[5, 10, 11, 12], [5, 20], [5, 30, 31]]
    assert owner.decided == ((0, 3), (1, 1), (2, 2)) and seen == [[5, 30], [30, 31]]
    assert decoder.accepted_by_active[3] == [1, 1, 1, 0] and [lane.drafted for lane in lanes] == [2, 0, 1]


VOCAB = 128


class _Rule:
    """A reply grammar over VOCAB tokens (``engine.grammar.Constraint``'s part in a verify round): idle until its trigger,
    then two tokens in three are allowed, which ones depending on every token since."""

    def __init__(self, trigger):
        self.trigger, self.state = trigger, None

    def idle(self):
        return self.state is None

    def after(self, state, token):
        if state is None:
            return 1 if token == self.trigger else None
        return (5 * state + token) % 97

    @staticmethod
    def allows(state, token):
        return state is None or (state + token) % 3 > 0

    def window(self, tokens, parents):
        from providerone.engine.grammar import Window

        assert list(parents) == list(range(-1, len(tokens) - 1))
        window, state, rows, bits = Window([], []), self.state, [], []
        for row, token in enumerate(tokens):
            if row:
                if not self.allows(state, token):
                    break
                state = self.after(state, token)
            window.tokens.append(token)
            window.parents.append(row - 1)
            if state is not None:
                rows.append(row)
                bits.append(np.packbits([self.allows(state, t) for t in range(VOCAB)], bitorder="little").view(np.int32))
        if rows:
            window.rows, window.bits = rows, np.stack(bits)
        return window

    @staticmethod
    def mask(logits, window):
        logits[window.rows] = logits[window.rows].masked_fill(
            torch.from_numpy(np.unpackbits(window.bits.view(np.uint8), axis=1, bitorder="little") == 0), float("-inf"))
        return logits

    def advance(self, tokens):
        for token in tokens:
            assert self.allows(self.state, token)
            self.state = self.after(self.state, token)


@pytest.mark.parametrize("table", [(3, 6, 11), (2, 3, 4), (6, 12, 18), ((2, 3, 6), 6, (4, 9, 15, 18)),
                                   ((2, 6, 16), (4, 7, 21), (5, 15, 28))])
def test_replies_do_not_depend_on_how_a_vectors_rows_are_shared(cpu_effective_rows, table):
    """Three lanes decoded to their ends by the decoder, control frames, verify owner and shapes, over a target whose
    next token depends on its row's lane, position and input: right and wrong drafts, any confidences, end tokens, a
    vector that narrows as lanes end, and run-ahead successors decided on the device. The last table's streams copy:
    each reply follows its prompt but for a few changed tokens, and vectors with nothing staged take the shapes without
    counts for copies. Half the replies are drawn at temperature 1 or 1.4, half of these from their 20 best tokens (such a
    lane is decided from its full rows, beside lanes under masks): their tokens are the host rule's keyed draws. Three in
    four replies follow a grammar that is idle until its trigger, or active from the start: they are the serial decoder's
    choices among the tokens it allows."""
    import random
    from collections import Counter

    from providerone.engine.exact_sampling import Sampling, choose

    from providerone.cuda.copy_ahead import CopySource
    from providerone.cuda.streams import Stream
    from providerone.families.deepseek_v4.cuda.dspark_serving import own_rows
    from providerone.families.deepseek_v4.cuda.engine import DS41Engine, FixedDraftDecoder

    menus = [(rows[:-1], 0.3) if isinstance(rows, tuple) else None for rows in table]
    table = [rows[-1] if menu else rows for rows, menu in zip(table, menus)]
    device, rng = torch.device("cpu"), random.Random(sum(table))
    parts, head, spec, events = owners(device)
    target, lengths, ahead, drawn, ruled = parts.target, {}, [], Counter(), Counter()
    target.hash_state.max_tokens, parts.geometry.vocab = 32, VOCAB
    target.pool.owned[3] = [12, 13, 14]                     # room for the longest prompt, reply and block
    parts.slot_pages.set(3, target.pool.owned[3])
    copying = table[0] == 16
    copies, longest = StagedCopies.empty(parts.slots, "cpu") if copying else None, []
    follow = lambda slot, position, token: (7 * token + (not copying) * 3 * position + 5 * slot + 1) % VOCAB

    def end(step, rows, out=None):
        slots = step.req_slot[step.token_req.long()].tolist()
        starts = step.qsl.tolist()
        lengths.update({slot: b - a for slot, a, b in zip(step.req_slot.tolist(), starts, starts[1:])})
        logits = torch.zeros(len(slots), VOCAB)
        for row, fed in enumerate(zip(slots, step.positions.tolist(), step.ids.tolist())):
            logits[row, follow(*fed)] = PEAK
        return logits if out is None else out.copy_(logits)

    def draft(anchors, positions, slots, embed, project, *, depth, noise=None):
        drafts = torch.zeros(len(anchors), depth, dtype=torch.int64)
        scores = torch.zeros(len(anchors), depth)
        for i, (token, position, slot) in enumerate(zip(anchors.tolist(), positions.tolist(), slots.tolist())):
            for j in range(depth):
                right = rng.random() < (0.95 if copying else 0.7)
                token = follow(slot, position + j, token) if right else rng.randrange(VOCAB)
                drafts[i, j], scores[i, j] = token, rng.choice(
                    (rng.gauss(right, 1.0), float("nan"), 0.0) if not copying else (4.0, 5.0, 3.0))
        return drafts, scores

    settle = spec.commit

    def commit(slots, counts, frame=None):
        assert all(count <= lengths[slot] for slot, count in zip(slots.tolist(), counts.tolist()) if count >= 0)
        settle(slots, counts, frame)

    target.end, head.draft, spec.commit = end, draft, commit
    head.note_rows, head.covers, head.masks = _RING_HEAD.note_rows, _RING_HEAD.covers, _RING_HEAD.masks
    build = lambda widths: tuple(SpecShape(parts, head, spec, width, depth, parts.context, tokens=rows, menu=menu,
                                           copies=copies) for width, depth, rows, menu in widths)
    widths = [(width, 15 if copying else 5, *row) for width, row in enumerate(zip(table, menus), 1)]
    plain = [(*width[:2], *own) for width in widths if (own := own_rows(*width)) is not None]
    assert [(width, rows, menu) for width, _, rows, menu in plain] == (
        [(1, 6, ((2,), 0.3)), (2, 7, ((4,), 0.3)), (3, 15, ((5,), 0.3))] if copying else [])
    owner = FixedVerifyOwner(*build(widths), copies=copies, plain=build(plain))
    ran, settled = Counter(), []
    for shape in owner.shapes:
        shape._verify = lambda *args, shape=shape, run=shape._verify: ran.update([shape in owner._plain.values()]) or run(*args)
    masked, mask, run_ahead = [], owner.mask, owner.verify_ahead
    owner.mask = lambda *args: masked.append(args[0]) or mask(*args)
    owner.verify_ahead = lambda *args, **options: ahead.append(1) or run_ahead(*args, **options)
    late, stage_copy, behind = random.Random(1), owner.stage_copy, Counter()
    if copying:                                             # what a frame posts, in time or not: copies searched behind it
        def posted(event, patience=None):
            if patience is None or late.random() < 0.3:
                return None
            return owner._pending_output.drafts[:len(owner.pending[1])].tolist()

        def staged(slot, position, matched, tokens):
            lane = decoder.streams[slot]
            behind[list(tokens) != lane.copies.drafts(COPY_TOKENS)] += len(tokens) > 0
            stage_copy(slot, position, matched, tokens)

        owner.drafts, owner.stage_copy = posted, staged
    engine = DS41Engine.__new__(DS41Engine)
    engine.rank, engine.world, engine.parts, engine.context, engine.target = 0, 1, {}, parts.context, target
    engine.vocab, gathered = VOCAB, []
    engine.coll = SimpleNamespace(gather=lambda part: gathered.append(owner.pending[0]) or part)
    engine._draft_verify, engine.readback = owner, Readback(device)
    engine.pipes = SimpleNamespace(send=lambda frame: None, acknowledgments=lambda: [], broken=False)
    for _ in range(12):
        decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
        decoder.e, decoder.eos, decoder._broken = engine, (rng.randrange(VOCAB),), None
        decoder.verify_rounds_by_active, decoder.accepted_by_active = [0] * 4, [[]] + [
            [0] * (owner.depth + 1) for _ in range(3)]
        decoder.inflight = decoder.finishing = None
        decoder.paused, decoder.turns = {}, PromptTurns()
        _timed(decoder)
        decoder.copied_slots = owner.copying if copying else None
        decoder.filling, decoder.streams, want = [], {}, {}
        for slot, room in ((0, 100), (2, 90), (3, 80)) if copying else ((0, 60), (2, 40), (3, 20)):
            prompt, first = [1] * rng.randint(2, 30), rng.randrange(VOCAB)
            if copying:                     # the reply's own tokens, some changed, before the reply
                prompt.append(first)
                while len(prompt) < 70:
                    prompt.append(follow(slot, 0, prompt[-1]) if rng.random() < 0.97 else rng.randrange(VOCAB))
            policy = rng.choice((None, None, Sampling(rng.randrange(1 << 40), rng.choice((1.0, 1.4)), 0, 1.0),
                                 Sampling(rng.randrange(1 << 40), 1.0, 20, 1.0)))
            rule = rng.choice((None, _Rule(rng.randrange(VOCAB)), _Rule(first), _Rule(0)))
            lane = Stream(prompt, rng.randint(2, room), policy, constraint=rule, out=[first])
            grammar = None if rule is None else _Rule(rule.trigger)
            for each in (rule, grammar):
                if each is not None:
                    each.advance([first])
            if copying:
                lane.copies, lane.copied = CopySource(array.array("i", prompt), lane.count, 8), None
                lane.copies.index()
            lane.slot, lane.draft_seed, lane.forced, lane.draft_stale = slot, True, None, False
            decoder.streams[slot], reply = lane, lane.out[:]
            while len(reply) < lane.count and (len(reply) == 1 or reply[-1] not in decoder.eos):
                at = len(lane.prompt) + len(reply) - 1
                row, ids = np.zeros(VOCAB, dtype=np.float32), np.arange(VOCAB)
                row[follow(slot, at, reply[-1])] = PEAK
                if grammar is not None:
                    ids = ids[[grammar.allows(grammar.state, t) for t in range(VOCAB)]]
                token = int(ids[row[ids].argmax()])
                if policy is not None:
                    token = int(choose(row[ids], ids, at + 1, policy))
                    drawn[token == follow(slot, at, reply[-1])] += 1
                if grammar is not None:
                    ruled[grammar.idle(), token == follow(slot, at, reply[-1])] += 1
                    grammar.advance([token])
                reply.append(token)
            want[slot] = reply
        while decoder.streams:
            if rng.random() < 0.2:                          # another operation: it settles a successor in flight first
                settled.append(owner.pending is not None and owner.decided is None)
                engine.settle_draft()
                assert owner.pending is None
            for lane in decoder.round():
                assert lane.error is None and lane.out == want.pop(lane.slot)
                del decoder.streams[lane.slot]
        assert not want and decoder._settle() == [] and owner.pending is None     # a successor of the last end token
        longest.append(max(k for counts in decoder.accepted_by_active[1:] for k, n in enumerate(counts) if n))
    assert len(ahead) > 5 and min(drawn[True], drawn[False]) > 5
    assert min(ruled[False, True], ruled[False, False], ruled[True, True]) > 5      # masks that mattered or not
    assert any(settled)
    assert {*masked} & {*gathered}                          # vectors with masks and a lane that reads its full rows
    assert max(longest) == 15 if copying else max(longest) <= 5
    assert not copying or min(ran[True], ran[False]) > 5    # vectors with staged tokens and without
    assert not copying or min(behind[True], behind[False]) > 5      # copies searched behind a vector's drafts and without
    if any(menus) and not copying:
        assert {entry[2][-1] for entry in events if entry[0] == "begin"} >= {2, 3, 4, 6, 9}


def test_the_row_table_gives_every_stream_five_drafts_and_shares_the_listed_rows(draft_variables, monkeypatch):
    engine = draft_variables
    assert engine.verify_shapes("6,9,14", 0) == ((1, 5, 6, None), (2, 5, 9, None), (3, 5, 14, None))
    assert engine.verify_shapes("3/4/6@0.24,9,8/14@.3", 0) == (
        (1, 5, 6, ((3, 4), 0.24)), (2, 5, 9, None), (3, 5, 14, ((8,), 0.3)))
    monkeypatch.setenv(engine.DRAFT_ROWS_ENV, "6,9,14")
    monkeypatch.setenv(engine.COPY_DEPTH_ENV, "0")
    assert engine.draft_schedule(None) == (engine.verify_shapes("6,9,14", 0),
                                           (engine.DRAFT_BYPASS_WIDTH, engine.DRAFT_FILL_BYPASS_WIDTH))
    for value in ("", "7", "6,2", "6,13", "6,x", "6," * 16 + "6", "3/6", "6@0.2", "6/3@0.2", "1/6@0.2", "3/7@0.2",
                  "3/3@0.2", "3/6@0", "3/6@.0", "3/6@1.2", "3//6@0.2", "6,2/9@0.2"):
        with pytest.raises(ValueError, match="row counts"):
            engine.verify_shapes(value, 0)


@pytest.mark.parametrize("depth", [9, 15, 31])
def test_a_lane_whose_block_agrees_with_its_staged_copy_drafts_on_from_it(depth):
    copies = StagedCopies.empty(5, "cpu")
    copies.since[:4] = torch.tensor([90, 60, 90, 0])
    text = list(range(20, 20 + COPY_TOKENS))
    for slot, base in ((0, 100), (1, 100), (2, 100), (3, 100)):
        copies.rows[slot, 0], copies.rows[slot, 1:] = base, torch.tensor(text)
    copies.rows[3, 1 + 12:] = -1                                 # 12 tokens staged
    slots = torch.tensor([0, 1, 2, 3, 4, 0])
    positions = torch.tensor([103, 103, 95, 99, 0, 97 + COPY_TOKENS])
    drafts = torch.tensor([[24, 25, 26, 27, 28], [24, 25, 26, 27, 9], [16, 17, 18, 19, 20], [20, 21, 22, 23, 24],
                           [1, 2, 3, 4, 5], [146, 147, 0, 0, 0]])
    scores = torch.arange(30.0).view(6, 5) - 15
    got, chance = extended_drafts(copies, slots, positions, drafts, scores, depth)
    more = [text[9:4 + depth], [], [], text[5:min(depth, 12)], [], []]      # position 95: before the staged text
    assert got.tolist() == [row + (tail + [0] * depth)[:depth - 5] for row, tail in zip(drafts.tolist(), more)]
    assert chance[:, :5].equal(scores)
    assert chance[:, 5:].isfinite().sum(1).tolist() == [len(tail) for tail in more]
    for lane, tail, repeated in ((0, more[0], 103 + 1 + 5 - 90), (3, more[3], 99 + 1 + 5 - 0)):     # tokens before the sixth draft
        want = [1 - COPY_BREAK / (repeated + j) for j in range(len(tail))]
        assert chance[lane, 5:5 + len(tail)].sigmoid().tolist() == pytest.approx(want, abs=1e-6)
    # a frame lays the lanes' rows out from them, on the device and on the host; chances of two lanes are either the same
    # product or far apart (the host multiplies in FP64, so its order of equal products of other factors is another one)
    logits = torch.arange(5) % 2 + 0.3 * (torch.arange(6) // 2)[:, None]
    devices = [torch.device("cpu")] + [torch.device("cuda", 0)] * torch.cuda.is_available()
    laid = []
    for device in devices:
        engine, head, spec, _ = owners(device)
        engine.target.hash_state.max_tokens, spec.max_rows = 24, 32
        table = StagedCopies.empty(engine.slots, device)
        for whole, part in zip(table, copies):
            whole[:4] = part[:4].to(device)
        shape = SpecShape(engine, head, spec, 3, depth, engine.context, tokens=24, menu=((7, 14), 0.3), copies=table)
        laid.append([])
        for lanes in ([0, 1, 3], [3, 0, 2], [5, 2, 0], [4, 1, 0]):
            shape._staged.zero_()
            shape._staged[1] = positions[lanes]
            shape._staged[2] = torch.where(slots[lanes] == 4, shape.scratch, slots[lanes])
            for size in (None, 0, 1, 2):
                for level in (-3.0, 3.0):
                    kept = shape._share(drafts[lanes].to(device), (logits[lanes] + level).to(device), size)
                    count, step = shape.sizes[shape._flags.tolist().index(True)], shape.step
                    rows = (step.ids, step.positions, step.valid, step.token_req, shape.owners)
                    laid[-1].append([kept.tolist(), shape._flags.tolist(), step.qsl.tolist(), shape.row_of.tolist(),
                                     *(t[:count].tolist() for t in rows)])
        assert max(sum(token >= 0 for token in lane) for kept, *_ in laid[-1] for lane in kept) > 5
    assert all(rows == laid[0] for rows in laid)


def test_a_copy_is_staged_on_every_rank_beside_a_pending_vector():
    from providerone.families.deepseek_v4.cuda.engine import _HEAD, DS41Engine, OP_DRAFT_COPY, OP_DRAFT_VERIFY_BATCH

    ranks = []

    def send(frame):
        payload = array.array("i")
        payload.frombytes(frame[_HEAD.size:])
        ranks[1][0]._run(*_HEAD.unpack_from(frame), list(payload))

    for rank in range(2):
        engine, head, spec, events = owners(torch.device("cpu"))
        plain = head.draft
        head.draft = lambda *args, plain=plain, **options: (plain(*args, **options)[0], torch.full((1, 5), 3.0))
        copies = StagedCopies.empty(engine.slots, "cpu")
        shape = SpecShape(engine, head, spec, 1, 15, engine.context, tokens=16, menu=((2, 6), 0.2), copies=copies)
        own = SpecShape(engine, head, spec, 1, 15, engine.context, tokens=6, menu=((2,), 0.2), copies=copies)
        owner = FixedVerifyOwner(shape, copies=copies, plain=(own,))
        with pytest.raises(ValueError, match="first counts of its width's menu"):
            FixedVerifyOwner(shape, copies=copies, plain=(shape,))
        peer = DS41Engine.__new__(DS41Engine)
        peer.rank, peer.world, peer.parts, peer._draft_verify = rank, 2, {}, owner
        peer.pipes = SimpleNamespace(send=send, broken=False)
        ranks.append((peer, owner, engine.target, events))
    leader, owner = ranks[0][:2]
    leader.announce(OP_DRAFT_VERIFY_BATCH, 0, 1, ids=(0, 3, 11))
    assert all(rank_owner.pending_shape.sizes == (2, 6) for _, rank_owner, *_ in ranks)       # nothing staged
    owner.decide(0, ((0, 2),))
    leader.announce(OP_DRAFT_COPY, 0, 6, 4, ids=range(14, 34))        # the decided vector stays pending
    assert owner.pending == (0, (0,)) and owner.decided is not None
    leader.announce(OP_DRAFT_VERIFY_BATCH, 1, 1, ids=(0, 5, 13))     # the head drafts 14, 15, ...
    for _, rank_owner, target, events in ranks:
        assert [e[1:] for e in events if e[0] == "commit"][-1] == ([0], [2]) and rank_owner.pending == (1, (0,))
        assert target.last.ids.tolist() == list(range(13, 29))
        assert target.last.positions.tolist() == list(range(5, 21))
        assert rank_owner.pending_shape.sizes == (2, 6, 16) and rank_owner.copying == {0}
        assert rank_owner.copies.since.tolist() == [2] + [0] * (len(rank_owner.copies.since) - 1)
    for slot, position, matched, tokens in ((5, 0, 0, (1,)), (0, -1, 0, (1,)), (0, 0, 0, (101,)), (0, 3, 4, (1,)),
                                            (0, 0, 0, (1,) * (COPY_TOKENS + 1))):
        with pytest.raises(ValueError, match="staged copy"):
            owner.stage_copy(slot, position, matched, tokens)


def test_a_stream_stages_its_copy_until_the_reply_leaves_it_and_forgets_an_earlier_streams():
    from providerone.cuda.copy_ahead import CopySource
    from providerone.cuda.streams import Stream
    from providerone.families.deepseek_v4.cuda.engine import FixedDraftDecoder, OP_DRAFT_COPY

    sent, passage = [], list(range(200, 800))
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.copied_slots = copying = set()                  # the verifier's, which its stages keep

    def announce(op, slot, position, matched, ids):
        sent.append((op, slot, position, matched, list(ids)))
        (copying.add if ids else copying.discard)(slot)

    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(depth=31), announce=announce)

    def stream(prompt, out):
        lane = Stream(prompt, 400, out=out)
        lane.slot, lane.copied, lane.copies = 1, None, CopySource(array.array("i", prompt), 400, 8)
        lane.copies.index()
        return lane

    lane = stream([7, *passage, 8], passage[:5])
    decoder._stage_copies([lane])
    assert sent == []                                       # five tokens repeat, not eight
    lane.out += passage[5:10]
    decoder._stage_copies([lane])
    assert sent == [(OP_DRAFT_COPY, 1, 612, 10, passage[10:266])]
    lane.out += passage[10:170]                             # 96 staged tokens are left: three vectors of 32 rows
    decoder._stage_copies([lane])
    assert len(sent) == 1
    lane.out += passage[170:171]
    decoder._stage_copies([lane])
    assert sent[1:] == [(OP_DRAFT_COPY, 1, 773, 171, passage[171:427])]
    lane.out += [1, *passage[171:178]]                      # an inserted token: the copy moves by one
    for _ in range(2):
        decoder._stage_copies([lane])
    assert sent[2:] == [(OP_DRAFT_COPY, 1, 781, 0, [])] and copying == set()       # forgotten once
    lane.out += passage[178:179]
    decoder._stage_copies([lane])
    assert sent[3:] == [(OP_DRAFT_COPY, 1, 782, 8, passage[179:435])] and copying == {1}
    for _ in range(2):
        decoder._stage_copies([stream([1, 2, 3], [4])])     # the slot's next streams copy nothing
    assert sent[4:] == [(OP_DRAFT_COPY, 1, 4, 0, [])] and copying == set()


def test_a_copy_is_searched_behind_the_drafts_in_flight_and_holds_only_if_they_are_kept():
    from providerone.cuda.copy_ahead import CopySource
    from providerone.cuda.streams import Stream
    from providerone.families.deepseek_v4.cuda.engine import FixedDraftDecoder

    sent, passage = [], list(range(200, 800))
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.copied_slots = copying = set()

    def announce(op, slot, position, matched, ids):
        sent.append((position, matched, list(ids)))
        (copying.add if ids else copying.discard)(slot)

    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(depth=31), announce=announce)
    prompt = [7, *passage, 8, *passage[40:49], 9, 9]        # passage[40:49] goes on in two ways
    lane = Stream(prompt, 400, out=passage[:5])
    lane.slot, lane.copied, lane.copies = 1, None, CopySource(array.array("i", prompt), 400, 8)
    lane.copies.index()
    decoder._stage_copies([lane], [[*passage[5:9], 1]])     # neither with the drafts nor without
    assert sent == [] and lane.copies.n == len(prompt) + 5
    decoder._stage_copies([lane], [passage[5:10]])
    assert sent.pop() == (len(prompt) + 5, 5, passage[5:261]) and lane.copies.n == len(prompt) + 5
    lane.out += passage[5:11]                               # all five kept: the copy goes on, with the next drafts too
    decoder._stage_copies([lane], [passage[11:16]])
    decoder._stage_copies([lane], [[*passage[11:14], 1, 2]])                # and where they leave it for nowhere
    assert sent == []
    lane.out += [*passage[11:13], 1]                        # refused: nothing repeats
    decoder._stage_copies([lane], [[2, 3, 4, 5, 6]])
    assert sent.pop() == (len(prompt) + 14, 0, []) and copying == set()
    lane.out += passage[20:28]
    decoder._stage_copies([lane], [passage[28:33]])
    assert sent.pop() == (len(prompt) + 22, 8, passage[28:284])
    lane.out += [passage[28], 1]                            # behind one kept draft
    decoder._stage_copies([lane])
    assert sent.pop() == (len(prompt) + 24, 0, []) and copying == set()
    lane.out += passage[40:48]                              # the drafts go another way than the copy of the text
    decoder._stage_copies([lane])
    assert sent.pop()[2][:3] == [passage[48], 9, 9]
    decoder._stage_copies([lane], [[passage[48], *passage[49:53]]])
    assert sent.pop() == (len(prompt) + 32, 8, passage[48:304])
    lane.out += [passage[48], 3]
    decoder._stage_copies([lane], [[1, 2, 3, *passage[100:108]]])           # what repeats began in the drafts alone
    assert sent.pop() == (len(prompt) + 34, 0, []) and sent == []


def test_the_copies_of_a_vector_wait_for_the_drafts_before_it_only_so_long(monkeypatch):
    from providerone.families.deepseek_v4.cuda.engine import COPY_PATIENCE, FixedDraftDecoder

    decoder, asked = FixedDraftDecoder.__new__(FixedDraftDecoder), []
    lanes = [[1, 2, 3, -1, -1, -1], [4, 5, 6, 7, 8, 9], [-1] * 6]
    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(drafts=lambda *args: asked.append(args) or lanes))
    assert decoder._posted(SimpleNamespace(depth=6, event="done")) == [[1, 2, 3], [4, 5, 6, 7, 8, 9], []]
    assert asked == [("done", COPY_PATIENCE)]
    assert decoder._posted(SimpleNamespace(depth=5, event="done")) is None and len(asked) == 1     # none copies
    lanes = None
    assert decoder._posted(SimpleNamespace(depth=6, event="done")) is None

    posted, clock = PostedDrafts.__new__(PostedDrafts), [0.0]
    posted.host, posted.sent = torch.zeros(4, dtype=torch.int64), 1
    monkeypatch.setattr("providerone.families.deepseek_v4.cuda.dspark_graph.time", SimpleNamespace(
        perf_counter=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))
    running = SimpleNamespace(query=lambda: False)
    assert posted.wait(running, 0.002) is None and clock[0] == pytest.approx(0.002, abs=1e-4)
    posted.host[:] = torch.tensor([5, 6, -1, 1])
    assert posted.wait(running, 0.0).tolist() == [5, 6, -1, 1]
    posted.sent = 2
    with pytest.raises(RuntimeError, match="without posting"):
        posted.wait(SimpleNamespace(query=lambda: True), 0.002)


@pytest.mark.parametrize("made", [False, True], ids=["tuple", "compact"])
def test_an_image_prompts_copies_are_its_own_tokens_not_its_cache_ids(made):
    """The reply repeats the text before an image: the copy runs into the image's span, whose rows the prompt holds as
    ids past the vocabulary (``vision.prefix_ids``). Admission takes the compact ids the frontend made: it converts nothing."""
    from providerone.cuda.streams import Stream
    from providerone.families.deepseek_v4.cuda.engine import FixedDraftDecoder

    text, image, sent = list(range(20, 30)), [5] * 4, []
    own = (*text, *image, 7)
    vision = SimpleNamespace(token_ids=None if made else own, compact=array.array("i", own) if made else None)
    lane = Stream([*text, *range(200_000, 200_004), 7], 32, vision=vision, out=list(text))
    lane.slot, lane.forced, lane.head, lane.pos = 0, None, None, 0
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.copied_slots = set()
    decoder.e = SimpleNamespace(_draft_verify=SimpleNamespace(head=_RING_HEAD, depth=15),
                                announce=lambda *args, ids: sent.append(ids))
    decoder._admitted(lane)
    lane.copies.index()                                 # its thread may still be running
    decoder._stage_copies([lane])
    assert sent[0][:8] == [*image, 7, *text[:3]]
