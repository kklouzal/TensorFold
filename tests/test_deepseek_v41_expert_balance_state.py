"""CPU history resumption and committed placement contracts."""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event

import pytest

from providerone.families.deepseek_v4.cuda import expert_balance_state
from providerone.families.deepseek_v4.cuda.expert_balance import HALF_LIFE_PERIODS, PERIODS
from providerone.families.deepseek_v4.cuda.expert_balance_state import ExpertBalanceState, open_startup_history
from providerone.families.deepseek_v4.cuda.expert_transfer import plan_expert_transfers


def imbalance_summary(periods, placement, groups=2):
    """report's {"mean", "worst"} of one phase, recomputed: a layer's busiest group over the mean, periods weighed by age."""
    ratios = []
    for layer, slots in enumerate(placement):
        parts = [(0.5 ** (age / HALF_LIFE_PERIODS), period[layer][list(slots)].reshape(groups, -1).sum(axis=1))
                 for age, period in enumerate(periods) if period[layer].any()]
        if parts:
            ratios.append(sum(w * p.max() * groups / p.sum() for w, p in parts) / sum(w for w, _ in parts))
    return {"mean": round(sum(ratios) / len(ratios), 4), "worst": round(max(ratios), 4)} if ratios else None


def plain(snapshot):
    """``ExpertBalanceState.snapshot()`` as lists, to compare."""
    periods, exposures = snapshot
    return [[period.tolist() for period in phase] for phase in periods], exposures


def state(path, *, checkpoint="fixture", etp=4, current=None):
    return ExpertBalanceState(path, checkpoint=checkpoint, etp=etp, layers=1, experts=4,
                              half_life_routes=4, current=current)


def test_saved_routes_count_toward_the_gate_across_restarts(tmp_path):
    history = state(tmp_path / "expert-load.json")
    initial = history.path.read_bytes()
    assert history.record((((4, 4, 0, 0),), ((0, 0, 0, 0),)))
    assert history.path.read_bytes() == initial
    assert history.live_recommendation(minimum_routes=12) is None
    history.flush()
    history.close()
    resumed = state(history.path)
    assert plain(resumed.snapshot()) == plain(history.snapshot())
    assert resumed.snapshot()[1] == ((8,), (0,))
    assert resumed.live_recommendation(minimum_routes=12) is None
    # Decode routes after the restart add to the prefill routes saved before it.
    assert resumed.record((((0, 0, 0, 0),), ((4, 0, 0, 0),)))
    epoch, plan = resumed.live_recommendation(minimum_routes=12)
    assert resumed.placement_snapshot() == (epoch, plan.current) == (0, ((0, 1, 2, 3),))
    assert plan.proposed != plan.current
    resumed.flush()
    resumed.close()
    again = state(history.path)
    try:
        assert plain(again.snapshot()) == plain(resumed.snapshot())
    finally:
        again.close()


def test_periods_close_when_full_and_the_oldest_leave(tmp_path):
    path = tmp_path / "history.json"
    # A period has 1/12 of the half-life's routes in the phase's most observed layer.
    history = ExpertBalanceState(path, checkpoint="fixture", etp=4, layers=2, experts=4, half_life_routes=12 * HALF_LIFE_PERIODS)
    idle = ((0, 0, 0, 0),) * 2
    for step in range(3):
        history.record((idle, ((1, 2, 1, step), (1, 0, 0, 0))))
    # 4, 9 and 15 routes: 9 did not fill it, the third snapshot did.
    assert plain(history.snapshot()) == ([[], [[[3, 6, 3, 3], [3, 0, 0, 0]]]], ((0, 0), (15, 3)))
    assert history.decode_load().tolist() == [[0.2, 0.4, 0.2, 0.2], [1, 0, 0, 0]]
    first = history.snapshot()[0][1]
    history.record((((0, 5, 0, 0), (0, 0, 0, 0)), idle))
    assert history.snapshot()[0][1] is first and not first[0].flags.writeable       # an idle phase keeps its periods
    history.record((idle, ((0, 0, 0, 7), (0, 0, 0, 0))))
    assert plain(history.snapshot())[0] == [[[[0, 5, 0, 0], [0] * 4]], [[[0, 0, 0, 7], [0] * 4], first[0].tolist()]]
    for step in range(PERIODS + 5):
        history.record((idle, ((0, 0, 12, step), (0, 0, 0, 0))))
    kept = history.snapshot()[0][1]
    assert len(kept) == PERIODS and [period[0, 3] for period in kept[:3]] == [PERIODS + 4, PERIODS + 3, PERIODS + 2]
    history.flush()
    history.close()
    resumed = ExpertBalanceState(path, checkpoint="fixture", etp=4, layers=2, experts=4, half_life_routes=12 * HALF_LIFE_PERIODS)
    assert plain(resumed.snapshot()) == plain(history.snapshot())
    resumed.close()


def test_the_first_routes_of_a_new_period_hardly_weigh(tmp_path):
    """Else the chance of one short snapshot would move experts of a placement that is even for all work."""
    history = ExpertBalanceState(tmp_path / "history.json", checkpoint="fixture", etp=4, layers=1, experts=8,
                                 half_life_routes=8000 * HALF_LIFE_PERIODS)
    even, few = ((1000,) * 8,), ((2, 2, 2, 2, 0, 0, 0, 0),)
    history.record((even, even))
    history.record((even, few))
    assert [len(phase) for phase in history.snapshot()[0]] == [2, 2]
    assert history.live_recommendation(minimum_routes=1) is None
    assert history.report(minimum_routes=1)["decode_imbalance"] == {"mean": 1.0011, "worst": 1.0011}
    assert history.decode_load()[0] == pytest.approx([0.125] * 8, abs=2e-4)
    history.record((((0,) * 8,), ((2000, 2000, 2000, 2000, 0, 0, 0, 0),)))      # now it is full
    assert history.live_recommendation(minimum_routes=1) is not None
    history.close()


def test_v4_history_of_the_former_default_half_life_migrates(tmp_path):
    """The file of a server before periods: its placements stay, its averages become the first periods."""
    path, before = tmp_path / "expert-balance.json", as_json(legacy_v3())
    saved = {key: before[key] for key in ("checkpoint", "layers", "experts", "loads", "exposures")}
    path.write_text(json.dumps({**saved, "version": 4, "half_life_routes": 262144, "placements": {"4": entry(before)}}))
    history = state(path)
    assert history.placement_snapshot() == (3, ((0, 2, 1, 3),)) and plain(history.snapshot()) == (V3_PERIODS, ((8,), (6,)))
    history.close()
    assert json.loads(path.read_bytes()) == {
        **{key: before[key] for key in ("checkpoint", "layers", "experts", "exposures")}, "version": 5, "half_life_routes": 4,
        "periods": V3_PERIODS, "placements": {"4": entry(before)}}


def test_observation_invalidates_a_plan_still_being_computed(tmp_path, monkeypatch):
    history = state(tmp_path / "history.json")
    assert history.record((((4, 4, 0, 0),), ((4, 4, 0, 0),)))
    assert history.live_recommendation(minimum_routes=4) is not None
    original = expert_balance_state.plan_expert_placement
    planning, observed = Event(), Event()

    def blocked_plan(*args, **kwargs):
        planning.set()
        assert observed.wait(timeout=5)
        return original(*args, **kwargs)

    monkeypatch.setattr(expert_balance_state, "plan_expert_placement", blocked_plan)
    with ThreadPoolExecutor(max_workers=1) as worker:
        proposal = worker.submit(history.live_recommendation, minimum_routes=4)
        assert planning.wait(timeout=5)
        history.record((((0, 0, 4, 4),), ((0, 0, 4, 4),)))
        observed.set()
        assert proposal.result(timeout=5) is None
    history.close()


def test_history_refuses_mismatched_checkpoint_and_bad_counts(tmp_path):
    history = state(tmp_path / "history.json")
    history.flush()
    history.close()
    with pytest.raises(ValueError, match="another checkpoint"):
        state(history.path, checkpoint="other")
    history = state(history.path)
    before = history.snapshot()
    with pytest.raises(ValueError, match="counts values"):
        history.record((((0, 0, -1, 0),), ((0, 0, 0, 0),)))
    assert history.snapshot() == before
    history.close()


def test_active_writer_holds_stable_lock_until_close(tmp_path):
    history = state(tmp_path / "history.json")
    marker = tmp_path / "history.json.lock"
    inode = marker.stat().st_ino
    with pytest.raises(RuntimeError, match="already has a writer"):
        state(history.path)
    history.close()
    with pytest.raises(RuntimeError, match="closed"):
        history.flush()
    other = state(history.path)
    try:
        assert marker.stat().st_ino == inode
        assert marker.read_bytes() == b""
    finally:
        other.close()


def test_constructor_failure_releases_lock_and_symlink_is_refused(tmp_path):
    path = tmp_path / "history.json"
    path.write_text("bad JSON")
    with pytest.raises(ValueError, match="history JSON"):
        state(path)
    path.unlink()
    usable = state(path)
    usable.close()
    target = tmp_path / "untouched"
    target.write_text("prior")
    other = tmp_path / "other.json"
    marker = tmp_path / "other.json.lock"
    marker.symlink_to(target)
    with pytest.raises(OSError):
        state(other)
    assert marker.is_symlink() and target.read_text() == "prior"


def test_live_open_migrates_v1_loads_and_exposures_without_selecting_old_proposal(tmp_path):
    path = tmp_path / "history.json"
    before = {
        "version": 1, "checkpoint": "fixture", "etp": 4, "layers": 1, "experts": 4,
        "half_life_routes": 262144, "loads": [[[0.5, 0.5, 0, 0]], [[0.5, 0.5, 0, 0]]],
        "exposures": [[8], [8]],
    }
    path.write_text(json.dumps(before))
    advisory = path.with_name("history.json.placement.json")
    prior_advisory = b'{"version":1,"checkpoint":"fixture","etp":4,"placement":[[0,2,1,3]]}'
    advisory.write_bytes(prior_advisory)
    with pytest.raises(ValueError, match="another checkpoint"):
        state(path, checkpoint="other")
    assert json.loads(path.read_bytes()) == before

    live = state(path)
    # The one average of each phase becomes its first period, whatever half-life it had.
    first = [[[[65536, 65536, 0, 0]]]] * 2
    assert plain(live.snapshot()) == (first, ((8,), (8,)))
    assert live.placement_snapshot() == (0, ((0, 1, 2, 3),))
    # Migrated routes count as fresh; the advisory map is never selected.
    epoch, plan = live.live_recommendation(minimum_routes=4)
    assert (epoch, plan.current) == (0, ((0, 1, 2, 3),))
    assert advisory.read_bytes() == prior_advisory
    saved = json.loads(path.read_bytes())
    expected = {key: value for key, value in before.items() if key not in ("etp", "loads")}
    assert saved == {**expected, "version": 5, "half_life_routes": 4, "periods": first, "placements": {"4": {
        "epoch": 0, "placement": [[0, 1, 2, 3]], "basis": [[0], [0]], "committed_at": None}}}
    live.close()


def test_live_commit_is_epoch_bound_and_resumes_exact_placement(tmp_path):
    path = tmp_path / "history.json"
    live = state(path)
    assert live.record((((4, 4, 0, 0),), ((4, 4, 0, 0),)))
    epoch, proposal = live.live_recommendation(minimum_routes=4)
    assert epoch == 0 and live.validate_live_placement(proposal, expected_epoch=epoch)
    assert live.placement_snapshot() == (epoch, proposal.current)
    assert proposal.proposed != proposal.current
    with pytest.raises(ValueError, match="active placement epoch"):
        live.validate_live_placement(proposal, expected_epoch=1)
    wrong_old = plan_expert_transfers(proposal.proposed, proposal.current, etp=4)
    with pytest.raises(ValueError, match="active placement epoch"):
        live.validate_live_placement(wrong_old, expected_epoch=epoch)

    assert live.commit_live_placement(proposal, expected_epoch=epoch) == 1
    assert live.placement_snapshot() == (1, proposal.proposed)
    no_change = plan_expert_transfers(proposal.proposed, proposal.proposed, etp=4)
    assert not live.validate_live_placement(no_change, expected_epoch=1)
    saved = path.read_bytes()
    assert live.commit_live_placement(no_change, expected_epoch=1) == 1
    with pytest.raises(ValueError, match="active placement epoch"):
        live.commit_live_placement(proposal, expected_epoch=epoch)
    assert path.read_bytes() == saved
    assert live.live_recommendation(minimum_routes=4) is None
    # New routes after a commit must also wait out the rebalance interval.
    crowded = tuple(4 if expert in proposal.proposed[0][:2] else 0 for expert in range(4))
    live.record(((crowded,), (crowded,)))
    committed_at = json.loads(path.read_bytes())["placements"]["4"]["committed_at"]
    interval = expert_balance_state.MIN_REBALANCE_INTERVAL_S
    assert live.live_recommendation(minimum_routes=4, now=committed_at + interval - 1) is None
    assert live.live_recommendation(minimum_routes=4, now=committed_at + interval) is not None
    report = live.report(minimum_routes=4)
    assert report["epoch"] == 1 and report["routes_since_commit"] == 16
    # the imbalance summaries are read back until the periods or the placement change
    periods, placement = live.snapshot()[0], live.placement_snapshot()[1]
    fresh = {name: imbalance_summary(phase, placement) for name, phase in zip(("prefill", "decode"), periods)}
    assert report["periods"] == [2, 2] and {name: report[f"{name}_imbalance"] for name in fresh} == fresh
    assert live.report(minimum_routes=4) == report
    live.record(((crowded,), (tuple(reversed(crowded)),)))
    changed = live.report(minimum_routes=4)
    assert changed["decode_imbalance"] == imbalance_summary(live.snapshot()[0][1], placement)
    expected = plain(live.snapshot())
    live.flush()
    live.close()
    assert live.report(minimum_routes=4)["state"] == "closed"

    with pytest.raises(ValueError, match="conflicts with the committed epoch"):
        state(path, current=proposal.current)
    resumed = state(path, current=proposal.proposed)
    assert resumed.placement_snapshot() == (1, proposal.proposed)
    assert plain(resumed.snapshot()) == expected
    resumed.close()


def test_saved_epoch_beyond_the_int64_wire_is_refused_and_the_last_one_does_not_commit(tmp_path):
    # the startup status (engine _EXPERT_EPOCH) and the rebalance wire carry signed int64 epochs
    path = tmp_path / "history.json"
    live = state(path)
    assert live.record((((4, 4, 0, 0),), ((4, 4, 0, 0),)))
    epoch, proposal = live.live_recommendation(minimum_routes=4)
    assert live.commit_live_placement(proposal, expected_epoch=epoch) == 1
    live.close()
    saved = json.loads(path.read_bytes())
    saved["placements"]["4"]["epoch"] = 1 << 63
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="invalid committed expert placement epoch"):
        state(path, current=proposal.proposed)
    saved["placements"]["4"]["epoch"] = (1 << 63) - 1
    path.write_text(json.dumps(saved))
    last = state(path, current=proposal.proposed)
    assert last.placement_snapshot()[0] == (1 << 63) - 1
    back = plan_expert_transfers(proposal.proposed, proposal.current, etp=4)
    with pytest.raises(OverflowError, match="exceeded the history encoding"):
        last.validate_live_placement(back, expected_epoch=(1 << 63) - 1)
    last.close()


@pytest.mark.parametrize("after_replace", [False, True])
def test_failed_live_commit_prevents_any_further_publication(tmp_path, monkeypatch, after_replace):
    path = tmp_path / "history.json"
    live = state(path)
    epoch, start = live.placement_snapshot()
    assert epoch == 0
    proposed = ((0, 2, 1, 3),)
    plan = plan_expert_transfers(start, proposed, etp=4)
    atomic_replace = expert_balance_state._atomic_replace

    def fail(destination, data):
        if after_replace:
            atomic_replace(destination, data)
        raise OSError("simulated publication failure")

    with monkeypatch.context() as patch:
        patch.setattr(expert_balance_state, "_atomic_replace", fail)
        with pytest.raises(OSError, match="publication failure"):
            live.commit_live_placement(plan, expected_epoch=0)
        with pytest.raises(RuntimeError, match="publication failed"):
            live.flush()
        with pytest.raises(RuntimeError, match="publication failed"):
            live.placement_snapshot()
    live.close()
    resumed = state(path)
    assert resumed.placement_snapshot() == ((1, proposed) if after_replace else (0, start))
    resumed.close()


def legacy_v3(*, etp=4, epoch=3, placement=((0, 2, 1, 3),), exposures=((8,), (6,)), basis=((4,), (2,)),
              committed_at=1796261951.3339124, loads=(((0.25, 0.25, 0.25, 0.25),), ((0.5, 0.5, 0.0, 0.0),))):
    return {"version": 3, "checkpoint": "fixture", "etp": etp, "layers": 1, "experts": 4, "half_life_routes": 4,
            "loads": loads, "exposures": exposures, "epoch": epoch, "placement": placement, "basis": basis,
            "committed_at": committed_at}


V3_PERIODS = [[[[32768] * 4]], [[[65536, 65536, 0, 0]]]]        # legacy_v3's loads as periods


def as_json(value):
    return json.loads(json.dumps(value))


def entry(data):
    return {key: data[key] for key in ("epoch", "placement", "basis", "committed_at")}


def test_v3_file_migrates_in_place_with_exact_history_and_placement(tmp_path):
    path = tmp_path / "expert-balance-etp4.json"
    before = as_json(legacy_v3())
    path.write_text(json.dumps(before))
    history = state(path, current=((0, 2, 1, 3),))
    try:
        assert history.placement_snapshot() == (3, ((0, 2, 1, 3),))
        assert plain(history.snapshot()) == (V3_PERIODS, ((8,), (6,)))
        assert history.report(minimum_routes=4)["routes_since_commit"] == 8
    finally:
        history.close()
    saved = json.loads(path.read_bytes())
    assert saved == {"version": 5, "checkpoint": "fixture", "layers": 1, "experts": 4, "half_life_routes": 4,
                     "periods": V3_PERIODS, "exposures": before["exposures"], "placements": {"4": entry(before)}}


def test_missing_history_imports_legacy_siblings_and_leaves_them_unchanged(tmp_path):
    etp4 = as_json(legacy_v3())
    etp2 = as_json(legacy_v3(etp=2, epoch=5, placement=((2, 1, 0, 3),), exposures=((2,), (1,)), basis=((1,), (1,)),
                             committed_at=1.5, loads=(((0.5, 0.5, 0.0, 0.0),), ((1.0, 0.0, 0.0, 0.0),))))
    (tmp_path / "expert-balance-etp4.json").write_text(json.dumps(etp4))
    (tmp_path / "expert-balance-etp2.json").write_text(json.dumps(etp2))
    originals = {name: (tmp_path / name).read_bytes() for name in ("expert-balance-etp4.json", "expert-balance-etp2.json")}
    path = tmp_path / "expert-balance.json"
    held = state(tmp_path / "expert-balance-etp2.json", etp=2, current=((2, 1, 0, 3),))
    try:
        # A running writer of a legacy sibling refuses the import.
        with pytest.raises(RuntimeError, match="already has a writer"):
            state(path)
        assert not path.exists()
    finally:
        held.close()
    (tmp_path / "expert-balance-etp2.json").write_bytes(originals["expert-balance-etp2.json"])
    history = state(path, etp=2)
    try:
        assert history.placement_snapshot() == (5, ((2, 1, 0, 3),))
        # The most observed sibling supplies the shared routes; the other's gate restarts at the import.
        assert history.snapshot()[1] == ((8,), (6,))
        assert history.report(minimum_routes=4)["routes_since_commit"] == 0
    finally:
        history.close()
    saved = json.loads(path.read_bytes())
    assert saved["periods"] == V3_PERIODS and saved["exposures"] == etp4["exposures"]
    assert saved["placements"] == {"2": {**entry(etp2), "basis": etp4["exposures"]}, "4": entry(etp4)}
    assert {name: (tmp_path / name).read_bytes() for name in originals} == originals
    # The ETP-agnostic file now exists, so the siblings are not read again.
    (tmp_path / "expert-balance-etp4.json").write_text("not valid state")
    again = state(path)
    assert again.placement_snapshot() == (3, ((0, 2, 1, 3),))
    again.close()


def test_legacy_sibling_of_another_etp_or_identity_is_refused(tmp_path):
    (tmp_path / "expert-balance-etp2.json").write_text(json.dumps(legacy_v3(etp=4)))
    with pytest.raises(ValueError, match="another ETP degree"):
        state(tmp_path / "expert-balance.json")
    (tmp_path / "expert-balance-etp2.json").write_text(json.dumps(legacy_v3(etp=2)))
    with pytest.raises(ValueError, match="another checkpoint"):
        state(tmp_path / "expert-balance.json", checkpoint="other")
    assert not (tmp_path / "expert-balance.json").exists()


def test_etp_switch_keeps_routes_and_separate_placements(tmp_path):
    path = tmp_path / "expert-balance.json"
    identity = (tuple(range(8)),)

    def wide(etp, current=None):
        return ExpertBalanceState(path, checkpoint="fixture", etp=etp, layers=1, experts=8, half_life_routes=4,
                                  current=current)

    crowded = ((4, 4, 4, 4, 0, 0, 0, 0),)
    four = wide(4)
    assert four.record((crowded, crowded))
    epoch, plan = four.live_recommendation(minimum_routes=4)
    assert four.commit_live_placement(plan, expected_epoch=epoch) == 1
    four.flush()
    routes = plain(four.snapshot())
    four.close()

    two = wide(2)
    assert plain(two.snapshot()) == routes
    # A new ETP starts from the identity at epoch 0 and counts every saved route.
    assert two.placement_snapshot() == (0, identity)
    assert two.report(minimum_routes=4)["routes_since_commit"] == 32
    assert two.startup_rebalance(minimum_routes=4) == (0, 1, 1)
    two_placement = two.placement_snapshot()[1]
    assert two_placement not in (identity, plan.proposed)
    assert two.record((crowded, crowded))
    two.flush()
    routes = plain(two.snapshot())
    two.close()

    again = wide(4, current=plan.proposed)
    try:
        assert again.placement_snapshot() == (1, plan.proposed)
        assert plain(again.snapshot()) == routes
    finally:
        again.close()
    saved = json.loads(path.read_bytes())
    assert sorted(saved["placements"]) == ["2", "4"]
    assert as_json(two_placement) == saved["placements"]["2"]["placement"]
    with pytest.raises(ValueError, match="conflicts with the committed epoch"):
        wide(2, current=identity)


def test_startup_rebalance_needs_routes_and_gain_and_resets_the_live_gate(tmp_path):
    path = tmp_path / "history.json"
    history = state(path)
    history.record((((2, 2, 0, 0),), ((0, 0, 0, 0),)))
    history.flush()
    before = path.read_bytes()
    # Below the required routes in the least observed layer: nothing changes.
    assert history.startup_rebalance(minimum_routes=5) is None
    assert history.placement_snapshot() == (0, ((0, 1, 2, 3),))
    history.close()
    assert path.read_bytes() == before

    history = state(path)
    previous, epoch, changed = history.startup_rebalance(minimum_routes=4)
    assert (previous, epoch, changed) == (0, 1, 1)
    _, placement = history.placement_snapshot()
    assert placement != ((0, 1, 2, 3),) and {placement[0][0], placement[0][1]} != {0, 1}
    saved = json.loads(path.read_bytes())["placements"]["4"]
    assert saved["epoch"] == 1 and saved["basis"] == [[4], [0]] and saved["committed_at"] is not None
    # Startup bypasses the live gate but restarts it.
    assert history.report(minimum_routes=4)["routes_since_commit"] == 0
    assert history.record((((2, 2, 0, 0),), ((2, 2, 0, 0),)))
    assert history.live_recommendation(minimum_routes=4) is None
    # A balanced placement is not moved again.
    assert history.startup_rebalance(minimum_routes=4) is None
    history.close()
    resumed = state(path, current=placement)
    assert resumed.placement_snapshot() == (1, placement)
    resumed.close()


def test_startup_rebalance_keeps_moves_below_min_gain(tmp_path):
    path = tmp_path / "history.json"
    history = ExpertBalanceState(path, checkpoint="fixture", etp=4, layers=1, experts=4, half_life_routes=1 << 20)
    # 101 + 100 against 100 + 99 routes: the busiest group is 0.5% above the mean.
    history.record((((101, 100, 100, 99),), ((101, 100, 100, 99),)))
    assert history.startup_rebalance(minimum_routes=800) is None
    assert history.placement_snapshot() == (0, ((0, 1, 2, 3),))
    history.close()


def test_open_startup_history_rebalances_unless_the_placement_is_explicit(tmp_path):
    path = tmp_path / "history.json"
    seed = state(path)
    seed.record((((4, 4, 0, 0),), ((4, 4, 0, 0),)))
    seed.flush()
    seed.close()
    options = {"checkpoint": "fixture", "etp": 4, "layers": 1, "experts": 4, "half_life_routes": 4}
    history, committed = open_startup_history(path, explicit=((0, 1, 2, 3),), **options)
    assert committed is None and history.placement_snapshot() == (0, ((0, 1, 2, 3),))
    history.close()
    history, committed = open_startup_history(path, **options)
    assert committed[:2] == (0, 1) and history.placement_snapshot()[0] == 1
    history.close()
    with pytest.raises(ValueError, match="conflicts with the committed epoch"):
        open_startup_history(path, explicit=((0, 1, 2, 3),), **options)


@pytest.mark.parametrize("change", [
    {"half_life_routes": 8}, {"layers": 2}, {"checkpoint": "other"}, {"etp": 4},
    {"placements": {"8": None}}, {"version": 6}, {"version": 4},
    {"periods": [[]]}, {"periods": [[], [[[1, 0, 0, 0]]]]}, {"periods": [[], [[[1, 0, 0]]]]},
    {"periods": [[], [[[1, 0, 0, -1]]]]}, {"periods": [[], [[[0, 0, 0, 0.5]]]]}, {"periods": [[], [[[0] * 4]] * 25]},
    {"exposures": [[0], [8]]},
])
def test_current_history_refuses_another_identity_or_layout(tmp_path, change):
    path = tmp_path / "history.json"
    state(path).close()
    saved = json.loads(path.read_bytes())
    path.write_text(json.dumps({**saved, **change}))
    with pytest.raises(ValueError):
        state(path)


def test_entry_basis_and_placement_are_validated(tmp_path):
    path = tmp_path / "history.json"
    state(path).close()
    saved = json.loads(path.read_bytes())
    for bad, message in (({"basis": [[1], [0]]}, "basis exceeds"), ({"placement": [[0, 0, 1, 2]]}, "every expert"),
                         ({"extra": 1}, "entry")):
        path.write_text(json.dumps({**saved, "placements": {"2": {**saved["placements"]["4"], **bad}}}))
        with pytest.raises(ValueError, match=message):
            state(path)


def test_version_2_entry_of_another_etp_resaves_with_a_zero_basis(tmp_path):
    v2 = as_json(legacy_v3(etp=2, placement=((2, 1, 0, 3),)))
    for key in ("basis", "committed_at"):
        del v2[key]
    v2["version"] = 2
    (tmp_path / "expert-balance-etp2.json").write_text(json.dumps(v2))
    path = tmp_path / "expert-balance.json"
    state(path).close()
    assert json.loads(path.read_bytes())["placements"]["2"] == {
        "epoch": 3, "placement": [[2, 1, 0, 3]], "basis": [[0], [0]], "committed_at": None}
    # The other ETP's entry stays readable after the migration.
    resumed = state(path, etp=2)
    try:
        assert resumed.placement_snapshot() == (3, ((2, 1, 0, 3),))
        assert resumed.report(minimum_routes=4)["routes_since_commit"] == 14
    finally:
        resumed.close()


def test_import_accepts_a_sibling_already_migrated_in_place(tmp_path):
    etp4 = tmp_path / "expert-balance-etp4.json"
    etp4.write_text(json.dumps(legacy_v3()))
    state(etp4, current=((0, 2, 1, 3),)).close()
    migrated = json.loads(etp4.read_bytes())
    assert migrated["version"] == 5
    etp2 = as_json(legacy_v3(etp=2, epoch=5, placement=((2, 1, 0, 3),), exposures=((2,), (1,)), basis=((1,), (1,)),
                             loads=(((0.5, 0.5, 0.0, 0.0),), ((1.0, 0.0, 0.0, 0.0),))))
    (tmp_path / "expert-balance-etp2.json").write_text(json.dumps(etp2))
    path = tmp_path / "expert-balance.json"
    history = state(path)
    try:
        assert history.placement_snapshot() == (3, ((0, 2, 1, 3),))
    finally:
        history.close()
    saved = json.loads(path.read_bytes())
    assert saved["exposures"] == migrated["exposures"]
    assert saved["placements"] == {"2": {**entry(etp2), "basis": migrated["exposures"]},
                                   "4": migrated["placements"]["4"]}
