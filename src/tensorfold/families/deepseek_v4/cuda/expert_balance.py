"""CPU load estimates and balanced, non-replicated expert placement proposals.

These run on the expert observer's worker thread while the scheduler serves from
the same process, and otherwise only at startup, in the /stats summary and on
live-placement fence paths (serving held); no serving-path caller. Each loop step
is one table row (vectorized where IEEE elementwise operations reproduce the
scalar results exactly) and ends with ``release_gil``, so a scheduler thread
waiting for the GIL gets it within about one row's work rather than after the
interpreter's switch interval (5 ms).
"""
from itertools import combinations
from math import exp, expm1, fsum, isfinite, log
from operator import mul
from time import sleep

import numpy as np


_LN_2 = log(2.0)
# Above this a route count or row total is not exact in binary64, so a count's
# share is not one IEEE division of exact operands (Python's int / int is).
_EXACT_INT = 1 << 53


def release_gil():
    """Let another thread take the GIL now (``time.sleep(0)`` releases it; ``os.sched_yield`` does not)."""
    sleep(0)


def _shape(rows):
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("expert load requires a nonempty rectangular layer table")
    return len(rows), len(rows[0])


def _check_load(values):
    kinds = set(map(type, values))
    if kinds == {float}:            # the common case, in C: every value finite, so min is exact
        valid = all(map(isfinite, values)) and min(values) >= 0
    elif kinds == {int}:
        valid = min(values) >= 0
    else:
        valid = all(type(value) in (int, float) and value >= 0
                    and (type(value) is int or isfinite(value)) for value in values)
    if not valid:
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
        if max(history) > 1:
            raise ValueError("previous expert load must contain proportions")
        if set(map(type, row)) != {int} or min(row) < 0:
            raise ValueError("observed routes must be nonnegative integer counts")
        result.append(_roll(history, row, half, scale))
        release_gil()
    return tuple(result)


def _roll(history, row, half, scale):
    """One validated row; every value is the scalar formula's (``count / total``, then ``keep * (old / prior) +
    update * share`` and its ``fsum`` normalization), computed elementwise in binary64."""
    total = sum(row)
    if not total:
        return tuple(history)
    if total < _EXACT_INT:          # exact operands: one correctly rounded division, as int / int
        fresh = np.array(row, dtype=np.float64) / total
    else:
        fresh = np.array([count / total for count in row], dtype=np.float64)
    prior = fsum(history)
    if not prior:
        return tuple(fresh.tolist())
    try:
        decay = -_LN_2 * (total * scale / half)
    except OverflowError:
        return tuple(fresh.tolist())
    keep, update = exp(decay), -expm1(decay)
    mixed = keep * (np.array(history, dtype=np.float64) / prior) + update * fresh
    return tuple((mixed / fsum(mixed.tolist())).tolist())


# A layer has one placement for both phases, and each is balanced for itself: one weighted sum of their loads can be even
# while prompts overload one EP group and decode the other. An uneven decode load counts this many times an equally uneven
# prefill load, since there an overloaded group stalls every active stream. Decode loads are sampled from ordinary decode
# rounds and DSpark verify frames (FixedVerifyOwner.stage_expert_sample).
DECODE_WEIGHT = 3.0
# A layer moves only when the busiest EP group of a phase falls by at least this fraction of the phase's mean group load.
# It keeps ordinary sampling noise from swapping experts back and forth between rebalances.
MIN_GAIN = 0.02


def group_loads(row, placement, groups):
    """Return each EP group's summed load for one layer, in group order."""
    size = len(placement) // groups
    return [fsum(map(row.__getitem__, placement[start:start + size])) for start in range(0, len(placement), size)]


def imbalance(row, placement, groups):
    """Busiest group over the mean group load (1.0 is even); None for an unobserved layer."""
    totals = group_loads(row, placement, groups)
    mass = fsum(totals)
    return max(totals) * groups / mass if mass else None


def _refine(shares, weights, groups, least):
    """Greedy cross-group swaps that most reduce the phases' weighted sum of squared group loads.

    ``shares``: [phase][slot]. Exchanging slot i (group l) with slot j (group r) moves s = w_i - w_j of a phase from l to r
    and reduces its sum of squares by 2 s (T_l - T_r) - 2 s^2. Each swap strictly lowers a bounded quantity, and the slot
    count bounds the rounds.

    Stop when no swap is worth it, or as soon as two phases are admitted (``_balance_layer``'s rule) and within half of it: evening
    both out to the end takes half as many swaps again, and the next hour's loads are not more even for it.
    """
    # Swaps that close a gap smaller than a tenth of the admission gain are not worth moving for.
    floor = 0.5 * (0.1 * least) ** 2
    phases, slots = shares.shape
    size = slots // groups
    order = np.arange(slots)
    start = None
    for _ in range(slots):
        table = shares[:, order].reshape(phases, groups, size)
        totals = table.sum(axis=2)
        peaks = totals.max(axis=1)
        start = peaks if start is None else start
        falls = start - peaks
        if (phases > 1 and max(falls) >= least and fsum(map(mul, weights, falls)) >= least
                and max(peaks - totals.mean(axis=1)) <= 0.5 * least):
            break
        best, move = floor, None
        for left, right in combinations(range(groups), 2):
            gain = 0.0
            for weight, loads, total in zip(weights, table, totals, strict=True):
                shift = loads[left][:, None] - loads[right][None, :]
                gain = gain + weight * (2.0 * shift * (total[left] - total[right]) - 2.0 * shift * shift)
            index = int(np.argmax(gain))
            if gain.flat[index] > best:
                best = float(gain.flat[index])
                move = left * size + index // size, right * size + index % size
        if move is None:
            break
        a, b = move
        order[a], order[b] = order[b], order[a]
        release_gil()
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


def _balance_layer(shares, weights, incumbent, groups, min_gain):
    """``shares``: the observed phases' proportions by expert; ``weights``: theirs, the lightest one's 1."""
    least = min_gain / groups       # of a phase's mean group load
    order = _refine(np.array(shares, dtype=np.float64)[:, list(incumbent)], weights, groups, least)
    chosen = _canonical(incumbent, tuple(incumbent[i] for i in order), groups)
    falls = [max(group_loads(row, incumbent, groups)) - max(group_loads(row, chosen, groups)) for row in shares]
    # One phase must gain enough, and still so after what the other one loses, by weight.
    if max(falls) < least or fsum(map(mul, weights, falls)) < least:
        return incumbent
    return chosen


def plan_expert_placement(loads, *, etp, current=None, min_gain=MIN_GAIN, decode_weight=DECODE_WEIGHT):
    """Return [layer][physical slot] global expert IDs for TP8 ETP1/2/4.

    `loads` are the (prefill, decode) tables. Each phase is normalized per layer, so the plan does not depend on how many
    routes a phase happened to observe; a phase without routes in a layer has no part in that layer's placement. Each
    consecutive equal-size group of slots is one EP group. A layer changes only when a phase's busiest group drops by
    `min_gain` of its mean group load. Experts that stay in their group keep their physical slots.
    """
    if type(etp) is not int or etp not in (1, 2, 4):
        raise ValueError("expert placement requires TP8 ETP1, ETP2 or ETP4")
    if not _positive(min_gain) or not _positive(decode_weight):
        raise ValueError("min_gain and decode_weight must be finite and positive")
    if len(loads) != 2:
        raise ValueError("expert placement requires prefill and decode loads")
    prefill, decode = loads
    layers, experts = _shape(prefill)
    if _shape(decode) != (layers, experts):
        raise ValueError("expert load phases must have matching shapes")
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
    for early, late, incumbent in zip(prefill, decode, current, strict=True):
        if set(map(type, incumbent)) != {int} or set(incumbent) != expected:
            raise ValueError("each layer must contain every expert exactly once")
        shares, weights = [], []
        for row, weight in ((early, 1.0), (late, decode_weight)):
            _check_load(row)
            mass = fsum(row)
            if mass:
                shares.append((np.array(row, dtype=np.float64) / mass).tolist())
                weights.append(weight)
        incumbent = tuple(incumbent)
        result.append(_balance_layer(shares, [weight / min(weights) for weight in weights], incumbent, groups, min_gain)
                      if shares else incumbent)
        release_gil()
    return tuple(result)


def _positive(value):
    return type(value) in (int, float) and value > 0 and isfinite(value)
