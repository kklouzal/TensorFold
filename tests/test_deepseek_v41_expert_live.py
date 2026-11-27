from types import SimpleNamespace

import pytest

from tensorfold.families.deepseek_v4.cuda.expert_live import LiveExpertPlacement
from tensorfold.families.deepseek_v4.cuda.expert_rebalance_wire import PeerRefusal, Phase, Refusal
from tensorfold.families.deepseek_v4.cuda.expert_transfer import (
    expert_groups_changed, expert_owner_crossings, local_expert_layout, plan_expert_transfers,
)


def setup_transfer(etp):
    row = tuple(range(384))
    current = (row,) * 40
    cut = 384 // (8 // etp)
    changed = list(row)
    changed[0], changed[cut] = changed[cut], changed[0]
    desired = (tuple(changed), *current[1:])
    plan = plan_expert_transfers(current, desired, etp=etp)
    actions = []
    decoder = SimpleNamespace(broken=None, retire_placement_prefixes=lambda: actions.append("retire"))
    engine = SimpleNamespace(rank=0, expert_tensor_parallel_size=etp, decoder=decoder)
    live = LiveExpertPlacement(engine, epoch=4, placement=current, operation=33)

    class History:
        def validate_live_placement(self, candidate, *, expected_epoch):
            assert candidate == plan and expected_epoch == 4
            actions.append("validate")
            return True

        def commit_live_placement(self, candidate, *, expected_epoch):
            assert candidate == plan and expected_epoch == 4 and live.epoch == 5
            actions.append("commit")
            return 5

    return live, plan, History(), actions


@pytest.mark.parametrize("etp", (1, 2, 4))
def test_unchanged_local_slots_keep_the_arithmetic_route(etp):
    _, plan, _, _ = setup_transfer(etp)
    for owner in range(8 // etp):
        assert local_expert_layout(plan.current[0], owner=owner, group_slots=plan.group_slots) is None
        layout = local_expert_layout(plan.proposed[0], owner=owner, group_slots=plan.group_slots)
        if owner >= 2:
            assert layout is None
        else:
            selected, inverse = layout
            offset = owner * plan.group_slots
            assert selected == plan.proposed[0][offset:offset + plan.group_slots]
            assert all(inverse[logical] == slot for slot, logical in enumerate(selected))
            assert inverse.count(-1) == 384 - plan.group_slots


def test_etp2_owner_crossings_are_incident_to_each_individual_moved_route():
    _, plan, _, _ = setup_transfer(2)
    row = list(plan.proposed[0])
    row[1], row[2] = row[2], row[1]  # within-owner reorder
    row[192], row[288] = row[288], row[192]  # independent crossing between groups 2 and 3
    row = tuple(row)
    assert expert_groups_changed(row, group_slots=96)
    assert not expert_groups_changed(plan.current[0], group_slots=96)
    canonical = plan.current[0]
    assert not expert_groups_changed((canonical[1], canonical[0], *canonical[2:]), group_slots=96)
    for owner in range(4):
        bits = expert_owner_crossings(row, owner=owner, group_slots=96)
        expected = [0, 96] if owner < 2 else [192, 288]
        assert [expert for expert, selected in enumerate(bits) if selected] == expected
        assert not any(expert_owner_crossings(plan.current[0], owner=owner, group_slots=96))


@pytest.mark.parametrize("rank", range(8))
def test_w1152_owner_tables_only_publish_with_live_apply(monkeypatch, rank):
    import torch

    from tensorfold.families.deepseek_v4.cuda import expert_live
    from tensorfold.families.deepseek_v4.cuda.expert_rebalance_wire import decode_receipt

    _, plan, _, _ = setup_transfer(2)
    layers = [SimpleNamespace(expert_to_local=None, expert_affected=None, expert_groups_changed=False)
              for _ in plan.current]
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: stream)
    carrier = (16, 16, rank % 2 * 128, ((1152, 1320), (1152, 1320), (5120, 330)))
    transfers = []
    movement = SimpleNamespace(enqueue=lambda: transfers.append("apply"), carrier_layout=(carrier,) * 40)
    monkeypatch.setattr(expert_live, "prepare_movement", lambda *args, **kwargs: movement)
    engine = SimpleNamespace(rank=rank, expert_tensor_parallel_size=2, graphs=object(), part=None,
                             w=SimpleNamespace(group=rank // 2, layers=layers, w1152_c1_fp32=True),
                             target=SimpleNamespace(lattice=None),
                             prefix=SimpleNamespace(retire_placement_prefixes=lambda: None),
                             comm=SimpleNamespace(device="cpu", check=lambda: None, barrier=lambda: None))
    live = LiveExpertPlacement(engine, epoch=0, placement=plan.current, operation=33)
    observations = []

    def capture():
        assert engine.graphs is None
        bits = layers[0].expert_affected
        local_moves = [] if bits is None else bits.nonzero().flatten().tolist()
        observations.append((layers[0].expert_groups_changed, local_moves))
        assert all(not layer.expert_groups_changed and layer.expert_affected is None for layer in layers[1:])
        engine.graphs = object()

    engine.recapture_expert_graphs = capture
    canonical = plan.current[1]
    within = (canonical[1], canonical[0], *canonical[2:])
    proposed = (plan.proposed[0], within, *plan.proposed[2:])
    desired = tuple(e for row in proposed for e in row)
    ready = live.handle(Phase.READY, 0, 1, 1, desired)
    assert decode_receipt(ready).refusal == Refusal.NONE
    assert not transfers and layers[0].expert_affected is None and not layers[0].expert_groups_changed
    live.handle(Phase.ABORTED, 0, 1, 1, ())
    assert live.prepared is None and layers[0].expert_affected is None and not layers[0].expert_groups_changed
    for epoch, placement in enumerate((proposed, plan.current), 1):
        ids = tuple(e for row in placement for e in row)
        live.handle(Phase.READY, epoch - 1, epoch, epoch + 1, ids)
        live.handle(Phase.APPLIED, epoch - 1, epoch, epoch + 1, ())
        assert live.epoch == epoch and live.placement == placement
    assert observations == [(True, [0, 96] if rank < 4 else []), (False, [])]
    assert transfers == ["apply", "apply"] and all(layer.expert_affected is None for layer in layers)


@pytest.mark.parametrize("etp", (1, 2, 4))
def test_live_placement_commits_only_after_all_rank_apply_receipts(etp):
    live, plan, history, actions = setup_transfer(etp)

    def round_trip(phase, transaction, ids=()):
        assert (transaction.current_epoch, transaction.target_epoch, transaction.nonce) == (4, 5, 1)
        actions.append(phase)
        if phase == Phase.READY:
            assert len(ids) == 40 * 384 and live.placement == plan.current
        else:
            assert phase == Phase.APPLIED and not ids
            live.epoch, live.placement = 5, plan.proposed

    live._round_trip = round_trip
    assert live.apply(plan, expected_epoch=4, history=history)
    assert actions == ["validate", Phase.READY, "retire", Phase.APPLIED, "commit"]
    assert live.engine.decoder.broken is None


def test_live_placement_aborts_a_clean_preflight_refusal_without_retirement():
    live, plan, history, actions = setup_transfer(2)

    def round_trip(phase, transaction, ids=()):
        actions.append(phase)
        if phase == Phase.READY:
            raise PeerRefusal(((3, Refusal.PREFLIGHT),))
        assert phase == Phase.ABORTED and not ids

    live._round_trip = round_trip
    with pytest.raises(PeerRefusal):
        live.apply(plan, expected_epoch=4, history=history)
    assert actions == ["validate", Phase.READY, Phase.ABORTED]
    assert live.engine.decoder.broken is None and live.placement == plan.current


def test_live_placement_poisons_the_cohort_after_a_partial_apply():
    live, plan, history, actions = setup_transfer(4)
    failure = RuntimeError("missing apply receipt")

    def round_trip(phase, transaction, ids=()):
        actions.append(phase)
        if phase == Phase.APPLIED:
            raise failure

    live._round_trip = round_trip
    with pytest.raises(RuntimeError, match="missing apply receipt"):
        live.apply(plan, expected_epoch=4, history=history)
    assert actions == ["validate", Phase.READY, "retire", Phase.APPLIED]
    assert live.engine.decoder.broken is failure


@pytest.mark.parametrize("degree", (None, 1, 2, 4))
def test_live_placement_uses_degree_specific_model_sidecar(tmp_path, monkeypatch, degree):
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    options = []
    monkeypatch.setattr(DS41Engine, "_initialize", lambda self, model_dir, **kw: options.append(kw))

    DS41Engine(tmp_path, rank=0, tp=8, serve=True, expert_tensor_parallel_size=degree)
    assert options[0]["expert_balance_state"] == tmp_path / f"expert-balance-etp{degree or 4}.json"
    assert options[0]["expert_balance_live"] is True

    explicit = tmp_path / "store" / "explicit.json"
    DS41Engine(tmp_path, rank=0, tp=8, serve=True, expert_balance_state=explicit)
    assert options[1]["expert_balance_state"] == explicit


def test_expert_balance_opt_out_ignores_model_sidecar(tmp_path, monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    options = []
    monkeypatch.setattr(DS41Engine, "_initialize", lambda self, model_dir, **kw: options.append(kw))
    path = tmp_path / "expert-balance-etp4.json"
    path.write_text("not valid state")

    DS41Engine(tmp_path, rank=0, tp=8, serve=True, no_expert_balance=True)
    assert options[0]["expert_balance_state"] is None and options[0]["expert_balance_live"] is False
    with pytest.raises(ValueError, match="disabled expert balancing"):
        DS41Engine(tmp_path, rank=0, tp=8, serve=True, no_expert_balance=True, expert_balance_state=path)


def test_native_1m_etp2_storage_pair_requires_identity_without_opening_history(tmp_path, monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine
    from tensorfold.families.deepseek_v4.cuda.startup import ExpertStartup

    options = []
    monkeypatch.setattr(DS41Engine, "_initialize", lambda self, model_dir, **kw: options.append(kw))
    env = "TENSORFOLD_DS41_EXPERIMENT_NATIVE1M_ETP2_STORAGE"
    legacy = "TENSORFOLD_DS41_EXPERIMENT_COMPACT_ETP2_DOWN"
    monkeypatch.delenv(env, raising=False)
    monkeypatch.delenv(legacy, raising=False)
    history = tmp_path / "expert-balance-etp2.json"
    history.write_text("deliberately unrelated history")
    config = dict(rank=0, tp=8, serve=True, expert_tensor_parallel_size=2)
    DS41Engine(tmp_path, **config, no_expert_balance=True)
    assert options.pop()["startup"] is None
    for mode in ("raw", "compact"):
        monkeypatch.setenv(env, mode)
        DS41Engine(tmp_path, **config, no_expert_balance=True)
        chosen = options.pop()
        assert chosen["native1m_storage"] == mode and isinstance(chosen["startup"], ExpertStartup)
        assert not chosen["compact_etp2_down"] and not chosen["expert_balance_live"]
        assert chosen["expert_placement"] is None and chosen["expert_balance_state"] is None
        with pytest.raises(ValueError, match="identity placement"):
            DS41Engine(tmp_path, **config)
        for option in ("expert_placement", "expert_balance_state"):
            with pytest.raises(ValueError, match="disabled expert balancing"):
                DS41Engine(tmp_path, **config, no_expert_balance=True, **{option: history})
    monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match="must be raw or compact"):
        DS41Engine(tmp_path, **config, no_expert_balance=True)
    assert not options and history.read_text() == "deliberately unrelated history"


def test_expert_shutdown_flushes_both_snapshots_without_proposing(monkeypatch):
    import torch
    from tensorfold.families.deepseek_v4.cuda.expert_observer import ExpertObserver

    actions = []
    observations, device = iter(([1], [2])), object()
    observer = object.__new__(ExpertObserver)
    observer.write = None
    observer.copy_pending = True

    def request_snapshot():
        actions.append("copy")
        return True

    observer.usage = SimpleNamespace(poll_snapshot=lambda: SimpleNamespace(tolist=lambda: next(observations)),
                                     request_snapshot=request_snapshot, counts=SimpleNamespace(device=device))

    def record(rows):
        actions.append(rows)
        return True

    observer.history = SimpleNamespace(record=record, flush=lambda: actions.append("flush"))
    def stream(bound_device):
        assert bound_device is device
        return SimpleNamespace(synchronize=lambda: actions.append("fence"))

    monkeypatch.setattr(torch.cuda, "current_stream", stream)
    observer._finish_pending()
    assert actions == [[1], "copy", "fence", [2], "flush"]
