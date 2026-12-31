"""CPU contracts for the placement proposals that even the expert groups' loads over the history's periods."""
import numpy as np
import pytest

from providerone.families.deepseek_v4.cuda.expert_balance import (
    DECODE_WEIGHT, HALF_LIFE_PERIODS, LAYER_SWAPS, MIN_GAIN, excess, mean_load, plan_expert_placement, targets)

IDENTITY = (tuple(range(384)),)


def skewed(rng, first_half, experts=384, routes=1 << 20):
    """One layer's period: routes of which the first half of the experts has the share ``first_half``."""
    parts = rng.lognormal(0, 1, (2, experts // 2))
    parts *= np.array([[first_half], [1 - first_half]]) / parts.sum(axis=1, keepdims=True)
    return np.rint(parts.reshape(1, -1) * routes).astype(np.int64)


def errors(periods, placement, groups=2):
    """[period, layer] the busiest group over the mean, minus 1."""
    return np.array([[row[list(slots)].reshape(groups, -1).sum(axis=1).max() * groups / row.sum() - 1
                      for row, slots in zip(period, placement, strict=True)] for period in periods])


def swaps(old, new, size=192):
    return [sum(len(set(a[at:at + size]) - set(b[at:at + size])) for at in range(0, len(a), size)) // 2
            for a, b in zip(old, new, strict=True)]


def test_targets_are_shares_weighted_by_phase_and_age():
    period = np.array([[1, 3], [0, 0]])
    shares, weights = targets(((period, 10 * period), (np.array([[2, 2], [5, 0]]),)))
    assert shares.tolist() == [[[.25, .75], [0, 0]], [[.25, .75], [0, 0]], [[.5, .5], [1, 0]]]
    older = 0.5 ** (1 / HALF_LIFE_PERIODS)
    # The first layer: prompts a part of 1, decoding of 3. The second was only decoded.
    want = np.array([1 / (1 + older), older / (1 + older), DECODE_WEIGHT]) / (1 + DECODE_WEIGHT)
    assert weights[:, 0] == pytest.approx(want) and weights[:, 1].tolist() == [0, 0, 1]
    assert weights.sum(axis=0) == pytest.approx(1)
    ages = targets(((), (period,) * (HALF_LIFE_PERIODS + 1)))[1][:, 0]
    assert ages[0] == pytest.approx(2 * ages[-1])
    # A period weighs by how full it is: here the newer one has 5 of the 20 routes in its most observed layer.
    started = targets(((), (np.array([[1, 3], [2, 3]]), 10 * period)), full=20)[1]
    assert started[:, 0] == pytest.approx(np.array([.25, older]) / (.25 + older)) and started[:, 1].tolist() == [1, 0]
    assert mean_load((np.array([[1, 3]]), np.array([[3, 1]])))[0] == pytest.approx(
        np.array([1 + 3 * older, 3 + older]) / (4 * (1 + older)))
    with pytest.raises(ValueError, match="at least one"):
        targets(((), ()))


def test_excess_is_the_busiest_group_over_the_mean():
    shares = np.array([[.1, .2, .3, .4], [.25] * 4])
    assert excess(shares, (0, 1, 2, 3), 2) == pytest.approx([.4, 0])
    assert excess(shares, (0, 3, 1, 2), 2) == pytest.approx([0, 0])
    assert excess(shares, (0, 1, 2, 3), 4) == pytest.approx([.6, 0])


@pytest.mark.parametrize("phases", [((0.56,), (0.48,)), ((), (0.56, 0.44)), ((0.55, 0.45), (0.45, 0.55))])
def test_opposite_errors_that_add_up_to_an_even_load_are_all_repaired(phases):
    """Of prompts and decoding, and of two kinds of work of one phase: their sum shows nothing to repair."""
    rng = np.random.default_rng(1)
    history = tuple(tuple(skewed(rng, share) for share in phase) for phase in phases)
    periods = [p for phase in history for p in phase]
    assert errors(periods, IDENTITY).max() > 0.09
    placement = plan_expert_placement(history, etp=4)
    assert errors(periods, placement).max() < 0.02
    assert 0 < swaps(IDENTITY, placement)[0] <= LAYER_SWAPS
    assert plan_expert_placement(history, etp=4, current=placement) == placement


def test_a_new_kind_of_work_does_not_undo_the_placement_for_the_old_one():
    rng = np.random.default_rng(2)
    code, prose = skewed(rng, 0.56), skewed(rng, 0.45)
    first = plan_expert_placement(((), (code,) * 6), etp=4)
    second = plan_expert_placement(((), (prose,) * 6 + (code,) * 6), etp=4, current=first)
    assert errors((prose,), first).max() > 0.05
    assert errors((code, prose), second).max() < 0.02
    # When the old kind returns, nothing has to move.
    assert plan_expert_placement(((), (code,) * 6 + (prose,) * 6), etp=4, current=second) == second


def test_a_layer_moves_only_for_the_least_gain():
    rng = np.random.default_rng(3)
    for share, moves in ((0.5 + 0.45 * MIN_GAIN, False), (0.5 + 0.7 * MIN_GAIN, True)):       # excess: twice the share's
        period = np.concatenate([skewed(rng, share) for _ in range(6)])
        start = IDENTITY * 6
        assert all((new != old) is moves for new, old in
                   zip(plan_expert_placement(((), (period,)), etp=4), start, strict=True))
    flat = np.full((1, 384), 1000)
    assert plan_expert_placement(((flat,), (flat,)), etp=4) == IDENTITY


def test_a_layer_makes_a_bounded_number_of_swaps():
    crowded = np.array([[100] * 192 + [1] * 192])
    placement = plan_expert_placement(((), (crowded,)), etp=4)
    assert swaps(IDENTITY, placement) == [LAYER_SWAPS]
    assert plan_expert_placement(((), (crowded,)), etp=4, current=placement) != placement       # the next one goes on


@pytest.mark.parametrize("etp", [1, 2, 4])
def test_proposal_is_deterministic_balances_and_keeps_resident_slots(etp):
    groups, size = 8 // etp, 4
    period = np.arange(size * groups, 0, -1)[None] * 1000
    identity = (tuple(range(size * groups)),)
    placement = plan_expert_placement(((period,), (period,)), etp=etp)
    assert placement == plan_expert_placement(((period,), (period,)), etp=etp, current=identity)
    assert type(placement) is type(placement[0]) is tuple and set(map(type, placement[0])) == {int}
    assert sorted(placement[0]) == list(identity[0])
    assert errors((period,), placement, groups).max() < errors((period,), identity, groups).max()
    assert all(slot == expert for slot, expert in enumerate(placement[0]) if slot // size == expert // size)


def test_an_unobserved_layer_or_phase_has_no_part():
    rng = np.random.default_rng(4)
    seen, idle = skewed(rng, 0.56), np.zeros((1, 384), dtype=np.int64)
    alone = plan_expert_placement(((), (seen,)), etp=4)
    assert alone != IDENTITY
    for history in (((seen,), ()), ((idle,), (seen,)), ((seen,), (idle,)), ((), (idle, seen)), ((), (1000 * seen,))):
        assert plan_expert_placement(history, etp=4) == alone
    assert plan_expert_placement(((idle,), (idle,)), etp=4) == IDENTITY


def test_reject_invalid_work_or_map():
    period = np.array([[7, 7, 1, 1]])
    for bad in (((0, 0, 2, 3),), ((0, 1, 2),), ((0, 1, 2, True),), ((0, 1, 2, 3.0),)):
        with pytest.raises(ValueError, match="every expert exactly once"):
            plan_expert_placement(((period,), (period,)), etp=4, current=bad)
    with pytest.raises(ValueError, match="match the load shape"):
        plan_expert_placement(((period,), (period,)), etp=4, current=((0, 1, 2, 3),) * 2)
    with pytest.raises(ValueError, match="prefill and decode"):
        plan_expert_placement(((period,),), etp=4)
    with pytest.raises(ValueError, match="divide evenly"):
        plan_expert_placement(((period,), ()), etp=1)
    with pytest.raises(ValueError, match="ETP1, ETP2 or ETP4"):
        plan_expert_placement(((period,), ()), etp=8)
