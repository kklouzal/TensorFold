"""CPU load estimates and balanced, non-replicated expert placement proposals."""
from itertools import combinations
from math import exp, expm1, fsum, isfinite, log

import numpy as np


_LN_2 = log(2.0)


def _shape(rows):
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("expert load requires a nonempty rectangular layer table")
    return len(rows), len(rows[0])


def _check_load(values):
    if any(type(value) not in (int, float) or value < 0
           or (type(value) is float and not isfinite(value)) for value in values):
        raise ValueError("expert loads must be finite nonnegative numbers")


def rolling_expert_load(previous, counts, *, half_life_routes):
    """Return normalized load rows for one phase, indexed by layer and global expert.

    Decay is in observed routes per layer. A nonempty batch contributes its route
    proportions, and an idle row keeps its history. None starts a new history.
    Observation cadence and the decision to propose placement belong to the caller.
    """
    if (type(half_life_routes) not in (int, float) or half_life_routes <= 0
            or (type(half_life_routes) is float and not isfinite(half_life_routes))):
        raise ValueError("half_life_routes must be finite and positive")
    half, scale = half_life_routes.as_integer_ratio()
    shape = _shape(counts)
    if previous is None:
        previous = [(0.0,) * shape[1]] * shape[0]
    elif _shape(previous) != shape:
        raise ValueError("previous expert load and counts must have the same shape")
    result = []
    for history, row in zip(previous, counts, strict=True):
        _check_load(history)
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


# Decode carries this many times prefill's weight in the one placement objective:
# a layer has a single expert layout, and decode is where an overloaded EP group
# stalls every active stream. Decode loads are sampled from ordinary decode rounds
# and DSpark verify frames (FixedVerifyOwner.stage_expert_sample).
DECODE_WEIGHT = 3.0
# A layer moves only when its busiest EP group falls by at least this fraction of
# the mean group load. It keeps ordinary sampling noise from swapping experts back
# and forth between rebalances.
MIN_GAIN = 0.02


def balance_objective(loads, *, decode_weight=DECODE_WEIGHT):
    """Combine (prefill, decode) proportion tables into one load row per layer.

    Each phase is normalized per layer before weighting, so the objective does not
    depend on how many routes each phase happened to observe. A phase without
    routes in a layer drops out of that layer's objective.
    """
    if len(loads) != 2:
        raise ValueError("expert balance objective requires prefill and decode loads")
    prefill, decode = loads
    if _shape(prefill) != _shape(decode):
        raise ValueError("expert load phases must have matching shapes")
    rows = []
    for early, late in zip(prefill, decode, strict=True):
        _check_load(early)
        _check_load(late)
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


def group_loads(row, placement, groups):
    """Return each EP group's summed load for one layer, in group order."""
    size = len(placement) // groups
    return [fsum(row[expert] for expert in placement[start:start + size])
            for start in range(0, len(placement), size)]


def imbalance(row, placement, groups):
    """Busiest group over the mean group load (1.0 is even); None for an unobserved layer."""
    totals = group_loads(row, placement, groups)
    mass = fsum(totals)
    return max(totals) * groups / mass if mass else None


def _refine(weights, groups, floor):
    """Greedy cross-group swaps that most reduce the sum of squared group loads.

    Exchanging slot i (group l) with slot j (group r) moves s = w_i - w_j from l
    to r and reduces the sum of squares by 2 s (T_l - T_r) - 2 s^2. Stop when the
    best swap gains less than `floor`. Each swap strictly lowers a bounded
    quantity, and the slot count bounds the rounds.
    """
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


def _canonical(incumbent, chosen, groups):
    """Keep every expert that stays in its group on its existing physical slot."""
    size = len(incumbent) // groups
    slots = []
    for start in range(0, len(incumbent), size):
        selected = set(chosen[start:start + size])
        old = incumbent[start:start + size]
        incoming = iter(sorted(selected.difference(old)))
        slots.extend(expert if expert in selected else next(incoming) for expert in old)
    return tuple(slots)


def _balance_layer(row, incumbent, groups, min_gain):
    totals = group_loads(row, incumbent, groups)
    mass = fsum(totals)
    if not mass:
        return incumbent
    mean = mass / groups
    weights = np.array([row[expert] for expert in incumbent], dtype=np.float64)
    # Swaps that close a gap smaller than a tenth of the admission gain are not worth moving for.
    floor = 0.5 * (0.1 * min_gain * mean) ** 2
    order = _refine(weights, groups, floor)
    chosen = _canonical(incumbent, tuple(incumbent[i] for i in order), groups)
    if max(totals) - max(group_loads(row, chosen, groups)) < min_gain * mean:
        return incumbent
    return chosen


def plan_expert_placement(rows, *, etp, current=None, min_gain=MIN_GAIN):
    """Return [layer][physical slot] global expert IDs for TP8 ETP1/2/4.

    `rows` is one objective load row per layer (see `balance_objective`). Each
    consecutive equal-size group of slots is one EP group. A layer changes only
    when its busiest group drops by `min_gain` of the mean group load. Experts that
    stay in their group keep their physical slots.
    """
    if type(etp) is not int or etp not in (1, 2, 4):
        raise ValueError("expert placement requires TP8 ETP1, ETP2 or ETP4")
    if not _positive_gain(min_gain):
        raise ValueError("min_gain must be finite and positive")
    layers, experts = _shape(rows)
    groups = 8 // etp
    if experts % groups:
        raise ValueError("expert count must divide evenly across EP groups")
    identity = tuple(range(experts))
    if current is None:
        current = (identity,) * layers
    elif _shape(current) != (layers, experts):
        raise ValueError("current expert placement must match the load shape")
    expected = set(identity)
    result = []
    for row, incumbent in zip(rows, current, strict=True):
        if any(type(expert) is not int for expert in incumbent) or set(incumbent) != expected:
            raise ValueError("each layer must contain every expert exactly once")
        _check_load(row)
        result.append(_balance_layer(row, tuple(incumbent), groups, min_gain))
    return tuple(result)


def _positive_gain(value):
    return type(value) in (int, float) and value > 0 and isfinite(value)
