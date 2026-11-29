"""Scoped lifecycle/authority checks for the private native C1 producer binding."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from tensorfold.engine.exact_sampling import Sampling
from tensorfold.families.deepseek_v4.cuda import pipeline_native_draft as native


def test_native_tap_rows_preserve_absolute_prefix_and_sampling_noise():
    taps = native.tap_rows(8192, 8192)
    assert len(taps) == 128 and (taps[0], taps[-1]) == ((8064, 8064), (8191, 8191))
    assert native.tap_rows(9, 8201) == tuple((i, 8192 + i) for i in range(9))
    assert native.proposal_noise(None) is None
    original = Sampling(123, temperature=0.8, top_k=7, top_p=0.95, min_p=0.125)
    assert native.proposal_noise(original) == native.proposal_noise(Sampling(123, temperature=0.8, top_k=0, top_p=1))


def output_owner():
    owner = native.PipelineNativeDraft.__new__(native.PipelineNativeDraft)
    owner.ready, owner.closed, owner.failed, owner.pending = True, False, False, None
    owner.input_stage = False
    return owner


def test_ordinary_output_carries_no_logits_for_unscored_and_resets_stage_taps():
    owner = output_owner()
    steps = []
    positions = torch.arange(8064, 8192)
    logits = object()

    def forward(_step, score, *, boundary, draft_taps):
        assert boundary == "boundary" and draft_taps == native.tap_rows(8192, 8192)
        return SimpleNamespace(logits=logits if score is not None else None, positions=positions, taps="native-taps")

    def insert(slots, taps, coords):
        assert slots.tolist() == [0] * 128 and taps == "native-taps" and coords is positions
        steps.append("insert")

    owner.target = SimpleNamespace(forward_stage=forward)
    owner.proposals = SimpleNamespace(head=SimpleNamespace(
        reset_slot=lambda slot: steps.append(("reset", slot)), insert_context=insert,
        note_rows=lambda *coords: steps.append(("note", coords))))
    step = SimpleNamespace(num_reqs=1, ids=torch.zeros(8192))
    assert owner.ordinary_output(step, None, "boundary", 8192) is None
    assert owner.ordinary_output(step, object(), "boundary", 8192) is logits
    owner.reset_slot(0)
    assert steps == ["insert", ("note", (0, 8064, 8192)), "insert", ("note", (0, 8064, 8192)), ("reset", 0)]


@pytest.mark.parametrize(("kept", "reject"), [(0, False), (2, False), (1, True)])
def test_adapter_holds_taps_through_fence_and_limits_validation_to_reached_rows(monkeypatch, kept, reject):
    @dataclass
    class Step:
        positions: object
        spec: object = None
        single_token_slots: bool = True

    owner = output_owner()
    owner.world = SimpleNamespace(rank=4, retired=False, check=lambda: None)
    owner.eos = ()
    events = []
    owner.verify = SimpleNamespace(execute=lambda _seq, width, _frame, compute: (
        compute("incoming") if width == 2 else pytest.fail("wrong fixed head width")))
    owner.rollback = SimpleNamespace(
        begin=lambda step: step, validate_step=lambda *_: None, validate_commit=lambda counts: events.append(("check", counts)),
        commit=lambda counts: events.append(("commit", counts)), commit_complete=lambda: True,
        retire=lambda: events.append("retire-target") or True)
    head = SimpleNamespace(covers=lambda *args: True,
                           insert_context=lambda _slots, _taps, positions: events.append(("insert", positions.tolist())),
                           note_rows=lambda *args: events.append(("note", args)))
    owner.proposals = SimpleNamespace(head=head, draft=lambda seq, _wire, _lanes, depth: torch.tensor([[31]]))
    owner.receipts = SimpleNamespace(
        proposals=lambda _seq, _wire, **kw: tuple(kw["local"]), verdict=lambda _seq, local: local,
        retire=lambda receipt: events.append(("retire-receipt", receipt.decisions)))
    logits = torch.zeros(2, 64)
    logits[0, 30 if reject else 31] = 1
    logits[1, 32] = float("nan") if reject else 1
    owner.target = SimpleNamespace(
        device="cpu", g=SimpleNamespace(hidden=2), w=SimpleNamespace(rank=0), units=40,
        c=SimpleNamespace(gather_rank_major=lambda packet: packet.unsqueeze(0)),
        _resume_stage=lambda step, incoming: step,
        layers_with_draft_taps=lambda _step, _units, rows, taps: taps.fill_(7),
        end=lambda step, rows: logits, lattice=SimpleNamespace(check=lambda: None))
    monkeypatch.setattr(native.torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None, query=lambda: True))
    request = SimpleNamespace(handle=SimpleNamespace(slot=0), position=8192, depth=1, room=2,
                              anchor=30, stop_eos=False, sampling=None)
    chosen = owner.prepare_draft(0, b"native", request, lambda ids: Step(torch.tensor([8192, 8193])))
    assert chosen.proposed == (31,) and chosen.emitted == ((30,) if reject else (31, 32))
    with pytest.raises(RuntimeError, match="still borrowed"):
        owner.reset_slot(0)
    chosen.check(kept)
    chosen.apply(kept)
    assert chosen.fence(float("inf"))
    chosen.retire(SimpleNamespace(decisions=((0, kept),)))
    assert owner.pending is None
    assert [item for item in events if isinstance(item, tuple) and item[0] == "insert"] == (
        [("insert", list(range(8192, 8192 + kept)))] if kept else [])
    assert events[-3:] == [("retire-receipt", ((0, kept),)), "retire-target", ("note", (0, 8192, 8192 + kept))]
