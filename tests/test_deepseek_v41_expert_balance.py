"""CPU contracts for observed expert loads and decode-weighted placement proposals."""
import pytest

from tensorfold.families.deepseek_v4.cuda.expert_balance import (
    DECODE_WEIGHT, balance_objective, imbalance, plan_expert_placement, rolling_expert_load)


def test_route_decay_and_idle_layer():
    initial = rolling_expert_load(None, ((4, 0), (0, 4)), half_life_routes=4)
    assert initial == ((1.0, 0.0), (0.0, 1.0))
    second = rolling_expert_load(initial, ((0, 4), (0, 0)), half_life_routes=4)
    assert second == ((0.5, 0.5), initial[1])
    assert rolling_expert_load(second, ((0, 0), (0, 0)), half_life_routes=4) == second
    assert rolling_expert_load(initial, ((0, 10**400), (0, 0)), half_life_routes=4)[0] == (0.0, 1.0)
    assert rolling_expert_load(None, ((0, 0),), half_life_routes=4) == ((0.0, 0.0),)


def test_objective_weights_decode_and_drops_unobserved_phases():
    [mixed] = balance_objective((((1.0, 0.0),), ((0.0, 1.0),)))
    total = 1 + DECODE_WEIGHT
    assert mixed == pytest.approx((1 / total, DECODE_WEIGHT / total))
    # Proportions are renormalized per phase, so route volume does not shift the weight.
    assert balance_objective((((2.0, 0.0),), ((0.0, 0.5),))) == balance_objective((((1.0, 0.0),), ((0.0, 1.0),)))
    assert balance_objective((((0.5, 0.5),), ((0.0, 0.0),))) == (((0.5, 0.5)),)
    assert balance_objective((((0.0, 0.0),), ((0.0, 0.0),))) == (((0.0, 0.0)),)


@pytest.mark.parametrize("etp", [1, 2, 4])
def test_proposal_is_deterministic_balances_and_is_stable(etp):
    groups = 8 // etp
    experts = 4 * groups
    row = tuple(float(experts - e) for e in range(experts))
    identity = tuple(range(experts))
    [proposal] = plan_expert_placement((row,), etp=etp)
    assert [proposal] == list(plan_expert_placement((row,), etp=etp, current=(identity,)))
    assert sorted(proposal) == list(identity)
    assert imbalance(row, proposal, groups) < imbalance(row, identity, groups)
    # Replanning from the result does not move anything back.
    assert plan_expert_placement((row,), etp=etp, current=(proposal,)) == (proposal,)


def test_balancing_beyond_one_swap_keeps_resident_slots():
    row = (8.0, 8.0, 8.0, 8.0, 1.0, 1.0, 1.0, 1.0)
    [proposal] = plan_expert_placement((row,), etp=4)
    assert imbalance(row, proposal, 2) == pytest.approx(1.0)
    assert sum(old != new for old, new in zip(range(8), proposal, strict=True)) == 4
    assert all(slot == expert for slot, expert in enumerate(proposal) if slot // 4 == expert // 4)


def test_gains_below_the_threshold_do_not_move_experts():
    incumbent = ((1, 0, 3, 2),)
    # Groups 10.0 vs 9.6: the best swap (5.0 for 4.9) lowers the busiest group by ~1% of the mean.
    assert plan_expert_placement(((5.0, 5.0, 4.9, 4.7),), etp=4, current=incumbent) == incumbent
    assert plan_expert_placement(((5.0, 5.0, 4.9, 4.7),), etp=4, current=incumbent, min_gain=0.005) != incumbent
    assert plan_expert_placement(((0.0, 0.0, 0.0, 0.0),), etp=4, current=incumbent) == incumbent
    assert plan_expert_placement(((4.0, 4.0, 4.0, 4.0),), etp=4, current=incumbent) == incumbent


def test_reject_invalid_work_or_map():
    with pytest.raises(ValueError, match="integer counts"):
        rolling_expert_load(None, ((True, 0),), half_life_routes=4)
    with pytest.raises(ValueError, match="every expert exactly once"):
        plan_expert_placement(((7.0, 7.0, 1.0, 1.0),), etp=4, current=((0, 0, 2, 3),))
    with pytest.raises(ValueError, match="matching shapes"):
        balance_objective((((7, 7, 1, 1),), ((4, 4),)))
    with pytest.raises(ValueError, match="min_gain"):
        plan_expert_placement(((7.0, 7.0, 1.0, 1.0),), etp=4, min_gain=0)
