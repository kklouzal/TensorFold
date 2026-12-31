"""How even the expert groups' loads are, and placements that make them even. CPU only.

A layer has one placement for all work, but no two kinds of work use the same experts: Python code and Chinese prose can each
load one of two groups 10% more and still look even when added up. So the history (``ExpertBalanceState``) is not one average. It
keeps the routes of the last ``PERIODS`` periods of prompts and of decoding apart, and a placement is planned to be even for
every one of them, recent ones and decoding first. Such a placement also fits work that comes back later, so it seldom has to
change.

These run on the expert observer's worker thread while the scheduler serves from
the same process, and otherwise only at startup, in the /stats summary and on
live-placement fence paths (serving held); no serving-path caller. Each step is
about one layer's work and ends with ``release_gil``, so a scheduler thread
waiting for the GIL gets it then rather than after the
interpreter's switch interval (5 ms).
"""
from itertools import combinations
from time import sleep

import numpy as np

# The history keeps this many periods of a phase. One ends with the snapshot in which the phase's most observed layer has
# 1/HALF_LIFE_PERIODS of --expert-balance-half-life routes (by default 131072), and weighs half as much HALF_LIFE_PERIODS later.
PERIODS = 24
HALF_LIFE_PERIODS = 12
# Decoding weighs this many times what prompts do: there an overloaded group stalls every active stream. Decode loads are sampled
# from ordinary decode rounds and DSpark verify frames (FixedVerifyOwner.stage_expert_sample).
DECODE_WEIGHT = 3.0
# A layer moves only if the busier group's excess over the mean, averaged over the periods by weight, falls by this much of the
# mean load. It keeps sampling noise from moving experts back and forth.
MIN_GAIN = 0.01
# Of the swaps of a layer, only those that lower the weighted mean square of the excess by this much, and at most this many.
MIN_SWAP_GAIN = 4e-5
LAYER_SWAPS = 6
# A layer whose weighted mean excess is below this is even.
EVEN = 0.004


def release_gil():
    """Let another thread take the GIL now (``time.sleep(0)`` releases it; ``os.sched_yield`` does not)."""
    sleep(0)


def targets(history, *, full=1.0):
    """The loads that a placement should be even for, of ``history``: (prefill, decode), each the periods' route counts
    [layer, expert], newest first. Returns shares [target, layer, expert], each row's sum 1 or, unobserved, 0; and weights
    [target, layer], a layer's sum 1, or 0 if it was never observed. A phase's weight does not depend on its number of periods
    or routes, and one that a layer never saw has no part there. A period whose most observed layer has fewer than ``full``
    routes weighs that much less: a new one has a few at first, whose chance would move experts."""
    if len(history) != 2 or not any(map(len, history)):
        raise ValueError("expert balance needs the prefill and decode periods, and at least one of them")
    shares, weights = [], []
    for periods, weight in zip(history, (1.0, DECODE_WEIGHT), strict=True):
        if not len(periods):
            continue
        counts = np.asarray(periods, dtype=np.float64)
        mass = counts.sum(axis=2, keepdims=True)
        shares.append(counts / np.maximum(mass, 1.0))
        by_age = 0.5 ** (np.arange(len(counts)) / HALF_LIFE_PERIODS) * np.minimum(mass[:, :, 0].max(axis=1) / full, 1.0)
        by_age = by_age[:, None] * (mass[:, :, 0] > 0)
        total = by_age.sum(axis=0)
        weights.append(weight * by_age / np.where(total > 0, total, 1.0))
    shares, weights = np.concatenate(shares), np.concatenate(weights)
    total = weights.sum(axis=0)
    return shares, weights / np.where(total > 0, total, 1.0)


def mean_load(periods, *, full=1.0):
    """[layer, expert] shares of one phase over its ``periods``, by their weight; zeros where it was never observed."""
    shares, weights = targets((periods, ()), full=full)
    return (shares * weights[:, :, None]).sum(axis=0)


def excess(shares, slots, groups):
    """[target] how far the busiest of ``groups`` equal parts of ``slots`` is over the mean, in means; ``shares``: [target, expert]
    of one layer."""
    return shares[:, slots].reshape(len(shares), groups, -1).sum(axis=2).max(axis=1) * groups - 1.0


def _refine(shares, weights, groups):
    """The slots of one layer after greedy swaps between groups. ``shares``: [target, slot].

    Each swap is the one that most lowers the weighted mean square of the groups' excess. Exchanging slot i (group l) with
    slot j (group r) moves s = a_i - b_j of a target from l to r and lowers its sum of squared group loads by
    2 s (T_l - T_r) - 2 s^2; summed over the targets by weight this needs one matrix product a pair of groups."""
    slots = shares.shape[1]
    size = slots // groups
    order = np.arange(slots)
    for _ in range(LAYER_SWAPS):
        table = shares[:, order].reshape(-1, groups, size)
        loads = table.sum(axis=2)
        if weights @ (loads.max(axis=1) * groups - 1.0) < EVEN:
            break
        best, move = MIN_SWAP_GAIN / (2.0 * groups), None
        for left, right in combinations(range(groups), 2):
            a, b = table[:, left], table[:, right]
            apart = (loads[:, left] - loads[:, right])[:, None]
            wa, wb = weights[:, None] * a, weights[:, None] * b
            # No @ on matrices: OpenBLAS would run it on all its threads, which then spin beside the serving ones.
            gain = ((wa * (apart - a)).sum(axis=0)[:, None] - (wb * (apart + b)).sum(axis=0)
                    + 2.0 * np.einsum("ti,tj->ij", wa, b))
            index = int(np.argmax(gain))
            if gain.flat[index] > best:
                best = float(gain.flat[index])
                move = left * size + index // size, right * size + index % size
        if move is None:
            break
        order[list(move)] = order[list(move[::-1])]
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


def plan_expert_placement(history, *, etp, current=None, full=1.0):
    """Return [layer][physical slot] global expert IDs for TP8 ETP1/2/4: ``current`` (default: in order), with the experts
    swapped that make the groups' loads even over ``history``, whose periods close at ``full`` routes (``targets``).

    Each consecutive equal-size group of slots is one EP group. A layer changes only for ``MIN_GAIN``. Experts that stay
    in their group keep their physical slots.
    """
    if type(etp) is not int or etp not in (1, 2, 4):
        raise ValueError("expert placement requires TP8 ETP1, ETP2 or ETP4")
    shares, weights = targets(history, full=full)
    _, layers, experts = shares.shape
    groups = 8 // etp
    if experts % groups:
        raise ValueError("expert count must divide evenly across EP groups")
    identity = tuple(range(experts))
    if current is None:
        current = (identity,) * layers
    elif len(current) != layers:
        raise ValueError("current expert placement must match the load shape")
    result = []
    for layer, incumbent in enumerate(current):
        incumbent = tuple(incumbent)
        if set(map(type, incumbent)) != {int} or len(incumbent) != experts or set(incumbent) != set(identity):
            raise ValueError("each layer must contain every expert exactly once")
        load, weight = shares[:, layer], weights[:, layer]
        order = _refine(load[:, incumbent], weight, groups)
        chosen = _canonical(incumbent, tuple(incumbent[i] for i in order), groups)
        gain = weight @ (excess(load, incumbent, groups) - excess(load, chosen, groups))
        result.append(chosen if gain >= MIN_GAIN else incumbent)
        release_gil()
    return tuple(result)
