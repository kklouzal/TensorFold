"""The expert observer's worker-thread history math against its scalar formulation (the code before vectorizing,
kept here verbatim as the oracle): every stored value, every persisted byte and every validation error match. That code
planned for one weighted sum of the phases: a layer with one observed phase still gets its plan, and one with two is
checked against a scalar form of the present rule."""
import json
import random
from itertools import combinations
from math import exp, expm1, fsum, isfinite, log

import numpy as np
import pytest

from tensorfold.families.deepseek_v4.cuda import expert_balance_state
from tensorfold.families.deepseek_v4.cuda.expert_balance import (
    group_loads,
    imbalance,
    plan_expert_placement,
    rolling_expert_load,
)
from tensorfold.families.deepseek_v4.cuda.expert_balance_state import ExpertBalanceState

# ---- oracle: the scalar implementation -------------------------------------------------------------------------------
_LN_2 = log(2.0)


def _old_shape(rows):
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("expert load requires a nonempty rectangular layer table")
    return len(rows), len(rows[0])


def _old_check_load(values):
    if any(type(value) not in (int, float) or value < 0
           or (type(value) is float and not isfinite(value)) for value in values):
        raise ValueError("expert loads must be finite nonnegative numbers")


def old_rolling_expert_load(previous, counts, *, half_life_routes):
    half, scale = half_life_routes.as_integer_ratio()
    shape = _old_shape(counts)
    if previous is None:
        previous = [(0.0,) * shape[1]] * shape[0]
    result = []
    for history, row in zip(previous, counts, strict=True):
        _old_check_load(history)
        if any(value > 1 for value in history):
            raise ValueError("previous expert load must contain proportions")
        if any(type(count) is not int or count < 0 for count in row):
            raise ValueError("observed routes must be nonnegative integer counts")
        total = sum(row)
        if not total:
            result.append(tuple(history))
            continue
        fresh = tuple(count / total for count in row)
        prior = fsum(history)
        if not prior:
            result.append(fresh)
            continue
        try:
            decay = -_LN_2 * (total * scale / half)
        except OverflowError:
            result.append(fresh)
            continue
        keep, update = exp(decay), -expm1(decay)
        mixed = tuple(keep * (old / prior) + update * observed for old, observed in zip(history, fresh, strict=True))
        normalizer = fsum(mixed)
        result.append(tuple(value / normalizer for value in mixed))
    return tuple(result)


def old_balance_objective(loads, *, decode_weight=3.0):     # the phases' one score, in which their errors cancel
    prefill, decode = loads
    rows = []
    for early, late in zip(prefill, decode, strict=True):
        _old_check_load(early)
        _old_check_load(late)
        mass = fsum(early), fsum(late)
        weights = (1.0 if mass[0] else 0.0, decode_weight if mass[1] else 0.0)
        total = sum(weights)
        if not total:
            rows.append((0.0,) * len(early))
            continue
        rows.append(tuple((weights[0] * (a / mass[0] if mass[0] else 0.0)
                           + weights[1] * (b / mass[1] if mass[1] else 0.0)) / total
                          for a, b in zip(early, late, strict=True)))
    return tuple(rows)


def old_group_loads(row, placement, groups):
    size = len(placement) // groups
    return [fsum(row[expert] for expert in placement[start:start + size])
            for start in range(0, len(placement), size)]


def old_imbalance(row, placement, groups):
    totals = old_group_loads(row, placement, groups)
    mass = fsum(totals)
    return max(totals) * groups / mass if mass else None


def _old_refine(weights, groups, floor):
    size = len(weights) // groups
    order = np.arange(len(weights))
    for _ in range(len(weights)):
        table = weights[order].reshape(groups, size)
        totals = table.sum(axis=1)
        best, move = floor, None
        for left, right in combinations(range(groups), 2):
            shift = table[left][:, None] - table[right][None, :]
            gain = 2.0 * shift * (totals[left] - totals[right]) - 2.0 * shift * shift
            index = int(np.argmax(gain))
            if gain.flat[index] > best:
                best = float(gain.flat[index])
                move = left * size + index // size, right * size + index % size
        if move is None:
            break
        a, b = move
        order[a], order[b] = order[b], order[a]
    return order


def _old_canonical(incumbent, chosen, groups):
    size = len(incumbent) // groups
    slots = []
    for start in range(0, len(incumbent), size):
        selected = set(chosen[start:start + size])
        old = incumbent[start:start + size]
        incoming = iter(sorted(selected.difference(old)))
        slots.extend(expert if expert in selected else next(incoming) for expert in old)
    return tuple(slots)


def old_plan_expert_placement(rows, *, etp, current=None, min_gain=0.02):
    groups = 8 // etp
    layers, experts = _old_shape(rows)
    current = ((tuple(range(experts)),) * layers) if current is None else current
    result = []
    for row, incumbent in zip(rows, current, strict=True):
        if any(type(expert) is not int for expert in incumbent) or set(incumbent) != set(range(experts)):
            raise ValueError("each layer must contain every expert exactly once")
        _old_check_load(row)
        incumbent = tuple(incumbent)
        totals = old_group_loads(row, incumbent, groups)
        mass = fsum(totals)
        if not mass:
            result.append(incumbent)
            continue
        mean = mass / groups
        weights = np.array([row[expert] for expert in incumbent], dtype=np.float64)
        order = _old_refine(weights, groups, 0.5 * (0.1 * min_gain * mean) ** 2)
        chosen = _old_canonical(incumbent, tuple(incumbent[i] for i in order), groups)
        moved = max(totals) - max(old_group_loads(row, chosen, groups)) >= min_gain * mean
        result.append(chosen if moved else incumbent)
    return tuple(result)


def scalar_plan_layer(phases, incumbent, groups, min_gain=0.02, decode_weight=3.0):
    """The rule for two phases, value by value: swaps by the weighted fall of the squared group loads,
    until both phases are nearly even, then admission."""
    size, target = len(incumbent) // groups, min_gain / groups
    shares = [[value / fsum(row) for value in row] for row in phases]
    weights, slots = (1.0, decode_weight), list(incumbent)
    peak = lambda row, placement: max(old_group_loads(row, placement, groups))
    before = [peak(row, incumbent) for row in shares]
    while True:
        now = [peak(row, slots) for row in shares]
        falls = [b - n for b, n in zip(before, now)]
        if (max(falls) >= target and falls[0] + decode_weight * falls[1] >= target
                and max(now) <= 1 / groups + target / 2):
            break
        best, move = 0.5 * (0.1 * target) ** 2, None
        for left, right in combinations(range(len(slots)), 2):
            if left // size == right // size:
                continue
            gain = 0.0
            for weight, row in zip(weights, shares, strict=True):
                totals = old_group_loads(row, slots, groups)
                a, b = totals[left // size], totals[right // size]
                shift = row[slots[left]] - row[slots[right]]
                gain += weight * (a * a + b * b - (a - shift) ** 2 - (b + shift) ** 2)
            if gain > best * (1 + 1e-9):
                best, move = gain, (left, right)
        if move is None:
            break
        a, b = move
        slots[a], slots[b] = slots[b], slots[a]
    chosen = _old_canonical(incumbent, slots, groups)
    falls = [peak(row, incumbent) - peak(row, chosen) for row in shares]
    return chosen if max(falls) >= target and falls[0] + decode_weight * falls[1] >= target else incumbent


def old_table(values, lengths, valid, description):
    if not isinstance(values, (tuple, list)) or len(values) != lengths[0]:
        raise ValueError(f"invalid {description} shape")
    if len(lengths) == 1:
        if any(not valid(value) for value in values):
            raise ValueError(f"invalid {description} values")
        return tuple(values)
    return tuple(old_table(row, lengths[1:], valid, description) for row in values)


def old_encode(metadata, loads, exposures, placements):
    data = {"version": 4, **metadata, "loads": loads, "exposures": exposures,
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


def counts_table(rng, layers, experts, *, idle=0.3, big=False):
    rows = []
    for _ in range(layers):
        if rng.random() < idle:
            rows.append(tuple(0 for _ in range(experts)))
            continue
        top = rng.choice((1, 7, 40, 5000) + ((1 << 60, 10**400) if big else ()))
        rows.append(tuple(rng.randrange(top + 1) if rng.random() < 0.6 else 0 for _ in range(experts)))
    return tuple(rows)


@pytest.mark.parametrize("seed", range(6))
def test_rolling_loads_match_the_scalar_formula_bit_for_bit_over_record_steps(seed):
    rng = random.Random(seed)
    layers, experts = rng.choice(((1, 4), (3, 8), (5, 48)))
    half_life = rng.choice((4, 262144, 1000.5, 0.75, 1e-300))
    new = old = None
    for step in range(8):
        counts = counts_table(rng, layers, experts, big=seed % 2 == 1)
        old = old_rolling_expert_load(old, counts, half_life_routes=half_life)
        new = rolling_expert_load(new, counts, half_life_routes=half_life)
        assert bits(new) == bits(old), step
    # int proportions (a hand-written or legacy history) on idle and observed rows
    history = tuple(tuple(1 if e == layer % experts else 0 for e in range(experts)) for layer in range(layers))
    counts = counts_table(rng, layers, experts, idle=0.5)
    assert bits(rolling_expert_load(history, counts, half_life_routes=half_life)) == bits(
        old_rolling_expert_load(history, counts, half_life_routes=half_life))


def test_rolling_loads_match_on_the_exactness_and_overflow_branches():
    history = ((0.25, 0.25, 0.5, 0.0),) * 4
    counts = (((1 << 53) - 1, 1, 0, 3), ((1 << 53) + 1, 1, 0, 3), (10**400, 1, 0, 7), (0, 0, 0, 0))
    for half_life in (4, 1e-300, 262144):
        assert bits(rolling_expert_load(history, counts, half_life_routes=half_life)) == bits(
            old_rolling_expert_load(history, counts, half_life_routes=half_life))
    zero = ((0.0, 0.0, 0.0, 0.0), (0, 0, 0, 0))
    assert bits(rolling_expert_load(zero, counts[:2], half_life_routes=4)) == bits(
        old_rolling_expert_load(zero, counts[:2], half_life_routes=4))


@pytest.mark.parametrize("seed", range(4))
def test_imbalance_and_plans_of_one_phase_match_the_scalar_formula(seed):
    rng = random.Random(100 + seed)
    for etp in (1, 2, 4):
        groups = 8 // etp
        experts = groups * rng.choice((1, 3, 6, 24))
        layers = 6
        phases = [rolling_expert_load(None, counts_table(rng, layers, experts, idle=0.25), half_life_routes=4)
                  for _ in range(2)]
        phases[0] = (tuple(1 if e == 0 else 0 for e in range(experts)),) + phases[0][1:]     # int row
        current = tuple(tuple(rng.sample(range(experts), experts)) for _ in range(layers))
        nothing = ((0.0,) * experts,) * layers
        for loads in phases:
            for row, slots in zip(loads, current, strict=True):
                assert bits(group_loads(row, slots, groups)) == bits(old_group_loads(row, slots, groups))
                assert bits(imbalance(row, slots, groups)) == bits(old_imbalance(row, slots, groups))
            shares = old_balance_objective((loads, nothing))        # one phase's proportions
            for start in (None, current):
                for gain in (0.02, 0.001):
                    want = old_plan_expert_placement(shares, etp=etp, current=start, min_gain=gain)
                    for pair in ((loads, nothing), (nothing, loads)):
                        assert plan_expert_placement(pair, etp=etp, current=start, min_gain=gain) == want


@pytest.mark.parametrize("seed", range(4))
def test_plans_of_two_phases_match_the_scalar_rule(seed):
    rng = random.Random(300 + seed)
    moved = 0
    for etp in (1, 2, 4):
        groups, layers = 8 // etp, 5
        experts = groups * rng.choice((3, 5, 6))      # of 2 a group, a swap and its complement tie
        loads = tuple(tuple(tuple(rng.lognormvariate(0, 0.7) for _ in range(experts)) for _ in range(layers))
                      for _ in range(2))
        current = tuple(tuple(rng.sample(range(experts), experts)) for _ in range(layers))
        want = tuple(scalar_plan_layer((early, late), slots, groups) for early, late, slots in zip(*loads, current, strict=True))
        assert plan_expert_placement(loads, etp=etp, current=current) == want
        moved += sum(new != old for new, old in zip(want, current, strict=True))
    assert moved > 5


def test_the_former_score_hides_opposite_errors():
    """Prompts and decoding overload opposite groups, 9% and 3%: at weights 1 and 3 the former score is even."""
    experts, rng = 32, random.Random(7)
    loads = []
    for first_half in (0.545, 0.485):
        values = [rng.uniform(1, 3) for _ in range(experts)]
        halves = sum(values[:16]), sum(values[16:])
        loads.append((tuple(v * (first_half / halves[0] if e < 16 else (1 - first_half) / halves[1])
                            for e, v in enumerate(values)),))
    assert old_plan_expert_placement(old_balance_objective(loads), etp=4) == (tuple(range(experts)),)
    [placement] = plan_expert_placement(loads, etp=4)
    assert max(old_imbalance(row, placement, 2) for (row,) in loads) <= 1.01


BAD_LOAD_ROWS = ((0.5, -0.0, 0.25), (0.5, float("nan"), 0.1), (0.5, float("inf"), 0.1), (0.5, -1e-300, 0.1),
                 (0.5, True, 0.1), (0.5, "1", 0.1), (2, 0, 0), (-1, 0, 0), (10**400, 0, 0.5), (0.5, None, 0.1),
                 (1, 0, 0.0), (0.5, 0.5, 0.5))


def test_load_validation_errors_match_the_scalar_checks():
    counts = ((1, 1, 0),)
    for row in BAD_LOAD_ROWS:
        assert outcome(lambda row=row: rolling_expert_load((row,), counts, half_life_routes=4)) == outcome(
            lambda row=row: old_rolling_expert_load((row,), counts, half_life_routes=4)), row
        rows = (row + (0.0,),) * 2          # four experts: two EP groups
        good = ((0.25, 0.25, 0.25, 0.25),) * 2
        for loads in ((rows, good), (good, rows)):
            new = outcome(lambda loads=loads: plan_expert_placement(loads, etp=4))
            old = outcome(lambda rows=rows: old_plan_expert_placement(rows, etp=4))
            assert (new[0] == "ok") if old[0] == "ok" else (new == old), row
    for row in ((1, -1, 0), (1, True, 0), (1, 1.0, 0), (1, None, 0), (0, 0, 0), (10**400, 0, 1)):
        assert outcome(lambda row=row: rolling_expert_load(None, (row,), half_life_routes=4)) == outcome(
            lambda row=row: old_rolling_expert_load(None, (row,), half_life_routes=4)), row
    for current in (((0, 0, 2, 3),), ((0, 1, 2, True),), ((0, 1, 2, 3.0),), ((3, 2, 1, 0),)):
        assert outcome(lambda c=current: plan_expert_placement((((4.0, 1.0, 1.0, 1.0),),) * 2, etp=4, current=c)) == \
            outcome(lambda c=current: old_plan_expert_placement(((4.0, 1.0, 1.0, 1.0),), etp=4, current=c)), current


def test_history_row_validation_matches_the_per_value_checks():
    from tensorfold.families.deepseek_v4.cuda.expert_balance_state import (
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
    for _ in range(3):
        history.record((counts_table(rng, 3, 8), counts_table(rng, 3, 8)))
    loads, exposures = history.snapshot()
    # an int row as a hand-written or legacy file may hold, other ETPs' entries, and no commit time
    loads = ((tuple(1 if e == 2 else 0 for e in range(8)),) + loads[0][1:], loads[1])
    placement = tuple(tuple(rng.sample(range(8), 8)) for _ in range(3))
    placements = {4: (3, placement, exposures, rng.random() * 1e9), 1: (0, ((tuple(range(8)),) * 3), exposures, None),
                  2: (2**63 - 1, placement, ((0,) * 3,) * 2, 1.5)}
    assert history._encode(loads, exposures, placements) == old_encode(history._metadata, loads, exposures, placements)
    nan = (loads[0], ((float("nan"),) * 8,) * 3)
    assert outcome(lambda: history._encode(nan, exposures, placements)) == outcome(
        lambda: old_encode(history._metadata, nan, exposures, placements))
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
    history.record((((0, 0, 0, 0),), ((0, 0, 0, 0),)))        # idle: the same loads table
    assert history.live_recommendation(minimum_routes=4) is None
    assert len(plans) == 1
    history.record((((8, 8, 0, 0),), ((8, 8, 0, 0),)))        # new loads: planned again, and a move
    assert history.live_recommendation(minimum_routes=4) is not None and len(plans) == 2
    history.close()

