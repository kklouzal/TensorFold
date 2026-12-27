"""CPU contracts for observed expert loads and the placement proposals that balance prompts and decoding."""
import random

import numpy as np
import pytest

from tensorfold.families.deepseek_v4.cuda import expert_balance
from tensorfold.families.deepseek_v4.cuda.expert_balance import (
    DECODE_WEIGHT, MIN_GAIN, group_loads, imbalance, plan_expert_placement, rolling_expert_load)


def plan(row, **options):
    """The plan of one layer whose two phases have the same load."""
    return plan_expert_placement(((row,), (row,)), **options)


def test_route_decay_and_idle_layer():
    initial = rolling_expert_load(None, ((4, 0), (0, 4)), half_life_routes=4)
    assert initial == ((1.0, 0.0), (0.0, 1.0))
    second = rolling_expert_load(initial, ((0, 4), (0, 0)), half_life_routes=4)
    assert second == ((0.5, 0.5), initial[1])
    assert rolling_expert_load(second, ((0, 0), (0, 0)), half_life_routes=4) == second
    assert rolling_expert_load(initial, ((0, 10**400), (0, 0)), half_life_routes=4)[0] == (0.0, 1.0)
    assert rolling_expert_load(None, ((0, 0),), half_life_routes=4) == ((0.0, 0.0),)


def errors(loads, placement, groups=2):
    """Each phase's busiest group over the mean, minus 1, layer by layer."""
    return [[imbalance(row, slots, groups) - 1 for row in rows] for *rows, slots in zip(*loads, placement, strict=True)]


def skewed(rng, experts, first_half):
    """Random proportions of which the first half of the experts has ``first_half``."""
    parts = []
    for share in (first_half, 1 - first_half):
        part = [rng.lognormvariate(0, 1) for _ in range(experts // 2)]
        parts += [share * value / sum(part) for value in part]
    return tuple(parts)


def test_opposite_errors_of_the_phases_are_both_repaired():
    # Prompts overload group 0 by 12%, decoding group 1 by 4%: weighted 1 to 3 they add up to an even load.
    rng = random.Random(1)
    loads = tuple(tuple(skewed(rng, 384, share) for _ in range(6)) for share in (0.56, 0.48))
    identity = (tuple(range(384)),) * 6
    for prefill, decode, slots in zip(*loads, identity, strict=True):
        mixed = [a + DECODE_WEIGHT * b for a, b in zip(prefill, decode, strict=True)]
        assert imbalance(mixed, slots, 2) == pytest.approx(1.0)
    assert all(early == pytest.approx(0.12) and late == pytest.approx(0.04) for early, late in errors(loads, identity))
    placement = plan_expert_placement(loads, etp=4)
    assert max(map(max, errors(loads, placement))) <= MIN_GAIN / 2
    # A few swaps (two slots each) do it, and planning again moves nothing.
    assert all(sum(old != new for old, new in zip(identity[0], row, strict=True)) <= 8 for row in placement)
    assert plan_expert_placement(loads, etp=4, current=placement) == placement


def test_refining_does_not_stop_on_an_order_that_admission_refuses():
    """Prompts gained enough and both phases are near even, but decoding lost more by weight: further swaps still count."""
    for seed in range(400):
        rng = random.Random(seed)
        shares = np.array([skewed(rng, 48, share) for share in (0.5123, 0.5002)])
        least = MIN_GAIN / 2
        order = expert_balance._refine(shares, [1.0, DECODE_WEIGHT], 2, least)
        peaks = lambda slots: shares[:, slots].reshape(2, 2, 24).sum(axis=2).max(axis=1)
        falls = peaks(np.arange(48)) - peaks(order)
        near = max(peaks(order) - 0.5) <= 0.5 * least
        if falls.max() >= least and near and falls @ (1.0, DECODE_WEIGHT) < least:
            # refused only because no swap is left that would lower the weighted squares
            assert (expert_balance._refine(shares[:, order], [1.0, DECODE_WEIGHT], 2, least) == np.arange(48)).all()


def test_a_phase_within_the_threshold_does_not_move_a_layer():
    rng = random.Random(2)
    loads = tuple(tuple(skewed(rng, 384, share) for _ in range(6)) for share in (0.509, 0.491))      # 1.8% each, opposite
    identity = (tuple(range(384)),) * 6
    assert plan_expert_placement(loads, etp=4) == identity


def test_a_phase_gains_only_what_the_other_does_not_lose_by_weight():
    # The best swap takes a phase of 5% to 2.5% and moves 1% into another that is even or has nothing to lose.
    uneven, touched, flat = (0.2725, 0.2525, 0.26, 0.215), (0.255, 0.245, 0.25, 0.25), (0.25,) * 4
    start = ((0, 1, 2, 3),)
    assert group_loads(uneven, start[0], 2) == pytest.approx([0.525, 0.475])
    moved = plan_expert_placement(((uneven,), (flat,)), etp=4)
    assert errors(((uneven,), (touched,)), moved)[0] == pytest.approx([0.025, 0.01])
    # 2.5% of prompts for 1% of decoding, which counts three times: refused. The other way round it is a gain.
    assert plan_expert_placement(((uneven,), (touched,)), etp=4) == start
    assert plan_expert_placement(((touched,), (uneven,)), etp=4) == moved


def test_phases_are_normalized_and_an_unobserved_one_has_no_part():
    loads = ((5.0, 5.0, 1.0, 1.0),), ((1.0, 4.0, 4.0, 1.0),)
    want = plan_expert_placement(loads, etp=4)
    assert plan_expert_placement((tuple(tuple(v * 1000 for v in row) for row in loads[0]), loads[1]), etp=4) == want
    nothing = ((0.0,) * 4,)
    for one in loads:
        assert plan_expert_placement((one, nothing), etp=4) == plan_expert_placement((nothing, one), etp=4) == \
            plan_expert_placement((one, one), etp=4)
    assert plan_expert_placement((nothing, nothing), etp=4) == ((0, 1, 2, 3),)


@pytest.mark.parametrize("etp", [1, 2, 4])
def test_proposal_is_deterministic_balances_and_is_stable(etp):
    groups = 8 // etp
    experts = 4 * groups
    row = tuple(float(experts - e) for e in range(experts))
    identity = tuple(range(experts))
    [proposal] = plan(row, etp=etp)
    assert [proposal] == list(plan(row, etp=etp, current=(identity,)))
    assert sorted(proposal) == list(identity)
    assert imbalance(row, proposal, groups) < imbalance(row, identity, groups)
    # Replanning from the result does not move anything back.
    assert plan(row, etp=etp, current=(proposal,)) == (proposal,)


def test_balancing_beyond_one_swap_keeps_resident_slots():
    row = (8.0, 8.0, 8.0, 8.0, 1.0, 1.0, 1.0, 1.0)
    [proposal] = plan(row, etp=4)
    assert imbalance(row, proposal, 2) == pytest.approx(1.0)
    assert sum(old != new for old, new in zip(range(8), proposal, strict=True)) == 4
    assert all(slot == expert for slot, expert in enumerate(proposal) if slot // 4 == expert // 4)


def test_gains_below_the_threshold_do_not_move_experts():
    incumbent = ((1, 0, 3, 2),)
    # Groups 10.0 vs 9.6: the best swap (5.0 for 4.9) lowers the busiest group by ~1% of the mean.
    assert plan((5.0, 5.0, 4.9, 4.7), etp=4, current=incumbent) == incumbent
    assert plan((5.0, 5.0, 4.9, 4.7), etp=4, current=incumbent, min_gain=0.005) != incumbent
    assert plan((0.0, 0.0, 0.0, 0.0), etp=4, current=incumbent) == incumbent
    assert plan((4.0, 4.0, 4.0, 4.0), etp=4, current=incumbent) == incumbent


def test_reject_invalid_work_or_map():
    with pytest.raises(ValueError, match="integer counts"):
        rolling_expert_load(None, ((True, 0),), half_life_routes=4)
    with pytest.raises(ValueError, match="every expert exactly once"):
        plan((7.0, 7.0, 1.0, 1.0), etp=4, current=((0, 0, 2, 3),))
    with pytest.raises(ValueError, match="matching shapes"):
        plan_expert_placement((((7, 7, 1, 1),), ((4, 4),)), etp=4)
    with pytest.raises(ValueError, match="prefill and decode"):
        plan_expert_placement((((7, 7, 1, 1),),), etp=4)
    with pytest.raises(ValueError, match="min_gain"):
        plan((7.0, 7.0, 1.0, 1.0), etp=4, min_gain=0)
