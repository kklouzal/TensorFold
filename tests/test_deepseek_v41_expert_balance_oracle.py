"""The expert observer's worker-thread math against scalar forms of it: the placement rule recomputed value by value, one
``json.dumps`` for the saved bytes, and per-value checks for the validation of the tables."""
import json
import random
from itertools import product
from math import isfinite

import numpy as np
import pytest

from providerone.families.deepseek_v4.cuda import expert_balance_state
from providerone.families.deepseek_v4.cuda.expert_balance import (
    DECODE_WEIGHT, EVEN, HALF_LIFE_PERIODS, LAYER_SWAPS, MIN_GAIN, MIN_SWAP_GAIN, plan_expert_placement)
from providerone.families.deepseek_v4.cuda.expert_balance_state import ExpertBalanceState


# ---- oracle: the scalar implementation -------------------------------------------------------------------------------
def scalar_plan_layer(phases, incumbent, groups):
    """``phases``: (prefill, decode), each the layer's periods newest first. Every swap is scored by recomputing the loads."""
    size, loads = len(incumbent) // groups, []
    seen = [any(sum(period) for period in phase) for phase in phases]
    for phase, weight, observed in zip(phases, (1.0, DECODE_WEIGHT), seen, strict=True):
        if observed:
            ages = [0.5 ** (age / HALF_LIFE_PERIODS) if sum(period) else 0.0 for age, period in enumerate(phase)]
            loads += [(weight * by_age / sum(ages), [count / sum(period) for count in period])
                      for by_age, period in zip(ages, phase, strict=True) if by_age]
    whole = sum(weight for weight, _ in loads)

    def over(slots):            # weighted means of the busiest group's excess and of the groups' squared excess
        busiest = square = 0.0
        for weight, row in loads:
            parts = [groups * sum(row[expert] for expert in slots[at:at + size]) - 1 for at in range(0, len(slots), size)]
            busiest += weight / whole * max(parts)
            square += weight / whole * sum(part * part for part in parts) / groups
        return busiest, square

    slots = list(incumbent)
    for _ in range(LAYER_SWAPS if loads else 0):
        busiest, square = over(slots)
        if busiest < EVEN:
            break
        best, better = MIN_SWAP_GAIN, None
        for left, right in product(range(len(slots)), repeat=2):
            if left // size < right // size:
                other = slots.copy()
                other[left], other[right] = other[right], other[left]
                fall = square - over(other)[1]
                if fall > best + 1e-13:
                    best, better = fall, other
        if better is None:
            break
        slots = better
    if not loads or over(incumbent)[0] - over(slots)[0] < MIN_GAIN:
        return tuple(incumbent)
    chosen = []
    for at in range(0, len(slots), size):       # who stays keeps the slot, the others come in order
        coming = iter(sorted(set(slots[at:at + size]) - set(incumbent[at:at + size])))
        chosen += [expert if expert in slots[at:at + size] else next(coming) for expert in incumbent[at:at + size]]
    return tuple(chosen)


def old_table(values, lengths, valid, description):
    if not isinstance(values, (tuple, list)) or len(values) != lengths[0]:
        raise ValueError(f"invalid {description} shape")
    if len(lengths) == 1:
        if any(not valid(value) for value in values):
            raise ValueError(f"invalid {description} values")
        return tuple(values)
    return tuple(old_table(row, lengths[1:], valid, description) for row in values)


def old_encode(metadata, periods, exposures, placements):
    plain = [[period.tolist() for period in phase] for phase in periods]
    data = {"version": 5, **metadata, "periods": plain, "exposures": exposures,
            "placements": {str(etp): {"epoch": epoch, "placement": placement, "basis": basis,
                                      "committed_at": committed_at}
                           for etp, (epoch, placement, basis, committed_at) in sorted(placements.items())}}
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()


# ---- helpers -----------------------------------------------------------------------------------------------------------
def bits(value):
    """Exact identity of a nested table: each leaf's type and, for floats, its bit pattern (0.0 vs -0.0 included)."""
    if isinstance(value, (tuple, list)):
        return type(value), tuple(bits(item) for item in value)
    return type(value), value.hex() if type(value) is float else value


def outcome(call):
    try:
        return "ok", bits(call())
    except (ValueError, TypeError, OverflowError) as error:     # compared by exact type and message
        return type(error), str(error)


def counts_table(rng, layers, experts, *, idle=0.3):
    rows = []
    for _ in range(layers):
        if rng.random() < idle:
            rows.append(tuple(0 for _ in range(experts)))
            continue
        top = rng.choice((1, 7, 40, 5000))
        rows.append(tuple(rng.randrange(top + 1) if rng.random() < 0.6 else 0 for _ in range(experts)))
    return tuple(rows)


@pytest.mark.parametrize("seed", range(4))
def test_plans_match_the_scalar_rule(seed):
    rng = random.Random(300 + seed)
    moved = 0
    for etp in (1, 2, 4):
        groups, layers = 8 // etp, 5
        experts = groups * rng.choice((3, 4, 5))
        history = tuple(tuple(np.array([[0 if idle else int(1000 * rng.lognormvariate(0, 0.7)) for _ in range(experts)]
                                        for idle in (rng.random() < 0.2 for _ in range(layers))])
                              for _ in range(count)) for count in rng.choice(((1, 1), (3, 2), (0, 4), (2, 0))))
        current = tuple(tuple(rng.sample(range(experts), experts)) for _ in range(layers))
        want = tuple(scalar_plan_layer([[period[layer].tolist() for period in phase] for phase in history], slots, groups)
                     for layer, slots in enumerate(current))
        assert plan_expert_placement(history, etp=etp, current=current) == want
        moved += sum(new != old for new, old in zip(want, current, strict=True))
    assert moved > 5


BAD_LOAD_ROWS = ((0.5, -0.0, 0.25), (0.5, float("nan"), 0.1), (0.5, float("inf"), 0.1), (0.5, -1e-300, 0.1),
                 (0.5, True, 0.1), (0.5, "1", 0.1), (2, 0, 0), (-1, 0, 0), (10**400, 0, 0.5), (0.5, None, 0.1),
                 (1, 0, 0.0), (0.5, 0.5, 0.5))


def test_history_row_validation_matches_the_per_value_checks():
    from providerone.families.deepseek_v4.cuda.expert_balance_state import (
        _EXPOSURE_ROW,
        _MAX_EXPOSURE,
        _ints,
        _proportions,
        _table,
    )

    def exposure(v):
        return type(v) is int and 0 <= v <= _MAX_EXPOSURE

    cases = (
        (_EXPOSURE_ROW, exposure, ((0, 5, _MAX_EXPOSURE), (0, -1, 2), (0, _MAX_EXPOSURE + 1, 2), (0, True, 1),
                                  (0, 1.0, 1), (0, None, 1), (0, "2", 1))),
        (_proportions, lambda v: type(v) in (int, float) and 0 <= v <= 1, BAD_LOAD_ROWS + ((0, 1, 0.5), (1.0, 1, 1))),
        (_ints(), lambda v: type(v) is int, ((0, 2, 1), (0, 2, 1.0), (0, False, 1), (2**70, -3, 0))),
    )
    for new, old, rows in cases:
        for first in rows:
            for second in rows:
                table = ((first, second), [second, first])
                assert outcome(lambda t=table, new=new: _table(t, (2, 2, 3), new, "x")) == outcome(
                    lambda t=table, old=old: old_table(t, (2, 2, 3), old, "x")), table
    for shape_error in (((0, 1, 2), (0, 1)), ((0, 1, 2),), "abc", ((0, 1, 2), "abc")):
        assert outcome(lambda t=shape_error: _table(t, (2, 3), _EXPOSURE_ROW, "x")) == outcome(
            lambda t=shape_error: old_table(t, (2, 3), exposure, "x"))


@pytest.mark.parametrize("seed", range(4))
def test_saved_history_is_byte_identical_to_one_json_dumps(tmp_path, seed):
    rng = random.Random(200 + seed)
    path = tmp_path / "history.json"
    history = ExpertBalanceState(path, checkpoint="fixture é\"x", etp=4, layers=3, experts=8,
                                 half_life_routes=rng.choice((4, 262144.5)))
    placement = tuple(tuple(rng.sample(range(8), 8)) for _ in range(3))
    for _ in range(3):          # each save reuses the text of the periods that the one before wrote
        history.record((counts_table(rng, 3, 8), counts_table(rng, 3, 8)))
        periods, exposures = history.snapshot()
        placements = {4: (3, placement, exposures, rng.random() * 1e9), 2: (2**63 - 1, placement, ((0,) * 3,) * 2, 1.5),
                      1: (0, ((tuple(range(8)),) * 3), exposures, None)}
        assert history._encode(periods, exposures, placements) == old_encode(history._metadata, periods, exposures, placements)
    history.flush()
    saved = json.loads(path.read_bytes())
    assert path.read_bytes() == old_encode(history._metadata, *history.snapshot(), {
        4: (saved["placements"]["4"]["epoch"], tuple(map(tuple, saved["placements"]["4"]["placement"])),
            tuple(map(tuple, saved["placements"]["4"]["basis"])), saved["placements"]["4"]["committed_at"])})
    history.close()


def test_an_unchanged_no_move_plan_is_not_recomputed(tmp_path, monkeypatch):
    history = ExpertBalanceState(tmp_path / "history.json", checkpoint="fixture", etp=4, layers=1, experts=4,
                                 half_life_routes=4)
    history.record((((4, 4, 4, 4),), ((4, 4, 4, 4),)))        # balanced: no move
    plans, original = [], expert_balance_state.plan_expert_placement

    def counted(*args, **kwargs):
        plans.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(expert_balance_state, "plan_expert_placement", counted)
    assert history.live_recommendation(minimum_routes=4) is None
    assert history.live_recommendation(minimum_routes=4) is None
    history.record((((0, 0, 0, 0),), ((0, 0, 0, 0),)))        # idle: the same periods
    assert history.live_recommendation(minimum_routes=4) is None
    assert len(plans) == 1
    history.record((((8, 8, 0, 0),), ((8, 8, 0, 0),)))        # a new period: planned again, and a move
    assert history.live_recommendation(minimum_routes=4) is not None and len(plans) == 2
    history.close()

