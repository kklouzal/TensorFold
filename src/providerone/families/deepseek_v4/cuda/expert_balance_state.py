"""Checkpoint-scoped route history and committed live expert placements.

Observed routes do not depend on the expert tensor-parallel degree:
every ETP observes the same logical experts. One sidecar therefore holds the
shared history for a checkpoint, geometry and period, and keeps each
ETP's committed placement, epoch and live-rebalance gate separately.

The history is the routes [layer, expert] of the last periods of each phase (``expert_balance``: why not one average), and
their number since the start.
"""
import contextlib
import fcntl
import json
from math import ceil, fsum, isfinite, ulp
import os
from pathlib import Path
import stat
import tempfile
from threading import Lock
import time

import numpy as np

from .expert_balance import (
    DECODE_WEIGHT, HALF_LIFE_PERIODS, MIN_GAIN, PERIODS, excess, mean_load, plan_expert_placement, release_gil, targets)
from .expert_transfer import ExpertTransferPlan, plan_expert_transfers


_PHASES = 2  # Prefill and decode, in the device snapshot's order.
# Version 4 moved the ETP out of the identity, version 5 replaced its fading average by periods; older files are migrated on open.
_VERSION = 5
_MIGRATED_ROUTES = 1 << 17      # an older file's average becomes one period of this many routes
_ETPS = (1, 2, 4)
_MAX_EXPOSURE = (1 << 64) - 1
# epochs travel in signed int64 fields (the engine's startup history status, its control-frame header and
# expert_rebalance_wire), so a saved or committed epoch stays within that range
_MAX_EPOCH = (1 << 63) - 1
# At most one live rebalance per hour, measured in wall time across restarts.
MIN_REBALANCE_INTERVAL_S = 3600.0


def fresh_routes(half_life_routes):
    """The routes since the last placement that a new one needs, in the least observed layer: two periods' (of both phases)."""
    return ceil(2 * half_life_routes / HALF_LIFE_PERIODS)


def _positive(value):
    return (type(value) in (int, float) and value > 0
            and (type(value) is int or isfinite(value)))


def _table(values, lengths, valid, description):
    """Validate the expected bounded rectangular shape before taking ownership.

    ``valid`` judges one innermost row (never empty: every length is positive) as a whole."""
    if not isinstance(values, (tuple, list)) or len(values) != lengths[0]:
        raise ValueError(f"invalid {description} shape")
    if len(lengths) == 1:
        if not valid(values):
            raise ValueError(f"invalid {description} values")
        release_gil()
        return tuple(values)
    return tuple(_table(row, lengths[1:], valid, description) for row in values)


def _ints(low=None, high=None):
    """A row of ints (not bools) within the optional inclusive bounds."""
    return lambda row: (set(map(type, row)) == {int} and (low is None or min(row) >= low)
                        and (high is None or max(row) <= high))


def _proportions(row):
    """A row of ints or floats, each in [0, 1]."""
    if set(map(type, row)) == {float}:      # the common case, in C: every value finite, so min and max are exact
        return all(map(isfinite, row)) and min(row) >= 0 and max(row) <= 1
    return all(type(value) in (int, float) and 0 <= value <= 1 for value in row)


_EXPOSURE_ROW = _ints(0, _MAX_EXPOSURE)
_COUNT_ROW = _ints(0, 1 << 53)              # a period's sums stay exact in int64, its shares in binary64


def _counts(rows):
    """Validated rows of route counts as an immutable int64 table."""
    counts = np.array(rows, dtype=np.int64)
    counts.setflags(write=False)
    return counts


def _placement(values, layers, experts):
    rows = _table(values, (layers, experts), _ints(), "expert placement")
    expected = set(range(experts))
    if any(set(row) != expected for row in rows):
        raise ValueError("each layer must contain every expert exactly once")
    return rows


def _legacy_history_paths(path):
    """Version 1-3 sidecars named after one ETP, next to an ETP-agnostic history path.

    `expert-balance.json` has the legacy siblings `expert-balance-etp1.json`,
    `expert-balance-etp2.json` and `expert-balance-etp4.json`.
    """
    path = Path(path)
    return {etp: path.with_name(f"{path.stem}-etp{etp}{path.suffix}") for etp in _ETPS}


def _atomic_replace(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


def _claim_history(path):
    """Keep the same companion inode across writers without editing it."""
    marker = path.with_name(path.name + ".lock")
    marker.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(marker, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise ValueError(f"invalid expert balance history lock: {marker}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"expert balance history already has a writer: {path}") from exc
    except BaseException:
        os.close(fd)
        raise
    return fd


class ExpertBalanceState:
    """Own observed loads and the durable live placement epoch of one ETP.

    The recorder accepts a detached CPU snapshot of nonnegative route counts.
    It returns whether a flush is due, based on observed routes since the last
    save. The caller may retry a failed flush without recording the batch again.
    Recommendations require a caller-selected minimum of routes observed since
    the last committed placement (across restarts, counting both phases) and
    MIN_REBALANCE_INTERVAL_S of wall time since that commit. The scheduler commits a new live epoch only after all ranks
    have finished changing their expert banks and route tables.
    The stable companion lock is held until close, after the recorder and any
    final flush have finished.

    Periods and exposures are shared by every ETP. Each ETP's committed
    placement, epoch, gate basis and commit time are kept separately in the
    same file; other ETPs' entries are preserved unchanged on every save.
    A missing file imports the legacy per-ETP siblings (`_legacy_history_paths`):
    the one with the most route exposures supplies the periods and exposures, and
    each keeps its placement under its ETP. The siblings are left in place.
    """

    def __init__(self, path, *, checkpoint, etp, layers, experts, half_life_routes, current=None):
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError("expert balance history requires a checkpoint identity")
        if type(etp) is not int or etp not in _ETPS:
            raise ValueError("expert balance history requires TP8 ETP1, ETP2 or ETP4")
        if (type(layers) is not int or layers <= 0 or type(experts) is not int or experts <= 0
                or experts % (8 // etp)):
            raise ValueError("expert balance history requires balanced layer geometry")
        if not _positive(half_life_routes):
            raise ValueError("half_life_routes must be finite and positive")
        self.path = Path(path).expanduser().absolute()
        self._metadata = dict(checkpoint=checkpoint, layers=layers, experts=experts,
                              half_life_routes=half_life_routes)
        self._full = half_life_routes / HALF_LIFE_PERIODS      # a period closes with these routes in its most observed layer
        self._etp = etp
        self._shape = (_PHASES, layers, experts)
        identity = (tuple(range(experts)),) * layers
        explicit = current is not None
        self._current = _placement(current, layers, experts) if explicit else identity
        self._epoch = 0
        self._committed_at = None
        self._others = {}
        self._placement_poisoned = False
        self._lock = Lock()
        self._imbalances = None          # report's (periods, placement, summaries) for the last tables it read
        self._texts = {}                 # _encode's {id(period): (period, its JSON)} of the last save
        self._settled = None             # (periods, placement, epoch) the last live plan left unchanged
        self._history_fd = _claim_history(self.path)
        legacy_fds = []
        try:
            saved = self._read(self.path)
            if saved is None:
                saved = self._import_legacy(legacy_fds)
            if saved is None:
                self._periods = ((),) * _PHASES
                self._exposures = ((0,) * layers,) * _PHASES
                entries, current_format = {}, False
            else:
                self._periods, self._exposures, entries, current_format = saved
            entry = entries.pop(etp, None)
            self._others = entries
            # New history or a new ETP: every saved route counts toward the first proposal.
            self._basis = ((0,) * layers,) * _PHASES
            if entry is not None:
                saved_epoch, saved_placement, self._basis, self._committed_at = entry
                if explicit and self._current != saved_placement:
                    raise ValueError(f"startup expert placement conflicts with the committed epoch: {self.path}")
                self._current = saved_placement
                self._epoch = saved_epoch
            if entry is not None and current_format:
                self._saved_exposures = self._exposures
            else:
                # Publish this ETP's new entry, or migrate a legacy or imported history.
                self._save(epoch=self._epoch, placement=self._current)
        except BaseException as error:
            try:
                self.close()
            except OSError as cleanup:
                raise error from cleanup
            raise
        finally:
            for fd in legacy_fds:
                os.close(fd)

    def placement_snapshot(self):
        """Return the immutable active epoch and map together."""
        with self._lock:
            self._require_open()
            return self._epoch, self._current

    def _require_open(self):
        if self._history_fd is None:
            raise RuntimeError("expert balance history is closed")
        if self._placement_poisoned:
            raise RuntimeError("live expert placement publication failed; reopen history before reuse")

    def close(self):
        """Release the writer after the caller stops recording and flushes."""
        with self._lock:
            if self._history_fd is not None:
                fd, self._history_fd = self._history_fd, None
                os.close(fd)

    def _encode(self, periods, exposures, placements):
        """``json.dumps`` of the version 5 document (compact separators, no NaN), byte for byte, built from one
        call per table row so no single encoder call holds the GIL for long (``release_gil`` between rows)."""
        def dumps(value):
            return json.dumps(value, separators=(",", ":"), allow_nan=False)

        def rows(table):
            encoded = []
            for row in table:
                encoded.append(dumps(row if type(row) is tuple else row.tolist()))
                release_gil()
            return "[" + ",".join(encoded) + "]"

        entries = ",".join(
            f'{dumps(str(etp))}:{{"epoch":{dumps(epoch)},"placement":{rows(placement)},"basis":{dumps(basis)},'
            f'"committed_at":{dumps(committed_at)}}}'
            for etp, (epoch, placement, basis, committed_at) in sorted(placements.items()))
        # A commit saves while serving is held. Tables are immutable, so only those new since the last save are encoded.
        texts = {}
        for period in (period for phase in periods for period in phase):
            texts[id(period)] = self._texts.get(id(period)) or (period, rows(period))
        self._texts = texts                 # holds the tables, so no id is reused
        head = dumps({"version": _VERSION, **self._metadata})[:-1]
        periods = "[" + ",".join("[" + ",".join(texts[id(p)][1] for p in phase) + "]" for phase in periods) + "]"
        return f'{head},"periods":{periods},"exposures":{dumps(exposures)},"placements":{{{entries}}}}}'.encode()

    def _save(self, *, epoch, placement, basis=None, committed_at=None):
        if basis is None:
            basis, committed_at = self._basis, self._committed_at
        placements = {**self._others, self._etp: (epoch, placement, basis, committed_at)}
        _atomic_replace(self.path, self._encode(self._periods, self._exposures, placements))
        self._saved_exposures = self._exposures

    def _import_legacy(self, fds):
        """Merge the per-ETP siblings of a missing ETP-agnostic history.

        A sibling is usually a version 1-3 file of its named ETP; one already
        migrated in place to version 4 may hold several ETPs' entries. Each
        ETP's entry comes from the route source if it has one, else from that
        ETP's own sibling, else from the lowest other sibling. Each sibling's
        writer lock is held (in `fds`) until the caller has saved the merged
        history, so a running writer refuses the import.
        """
        found = {}
        for etp, sibling in _legacy_history_paths(self.path).items():
            if not os.path.lexists(sibling):
                continue
            fds.append(_claim_history(sibling))
            saved = self._read(sibling, legacy_etp=etp)
            if saved is not None:
                found[etp] = saved
        if not found:
            return None
        # The most observed history supplies the shared periods; ties prefer the active ETP, then the lowest.
        source = max(sorted(found), key=lambda etp: (sum(map(sum, found[etp][1])), etp == self._etp))
        periods, exposures, _, _ = found[source]
        entries = {}
        for etp in _ETPS:
            holders = [sibling for sibling in sorted(found) if etp in found[sibling][2]]
            if not holders:
                continue
            holder = max(holders, key=lambda sibling: (sibling == source, sibling == etp))
            epoch, placement, basis, committed_at = found[holder][2][etp]
            if holder != source:
                # Its gate basis counted another history's routes: restart it at the imported exposures.
                basis = exposures
            entries[etp] = (epoch, placement, basis, committed_at)
        return periods, exposures, entries, False

    def _read(self, path, *, legacy_etp=None):
        """Return (periods, exposures, {etp: (epoch, placement, basis, committed_at)}, current format) or None.

        `legacy_etp` names the ETP of a sibling; a version 1-3 sibling must belong to that ETP.
        Version 2 entries count every saved route (a zero basis); version 1 files have no entry. Before version 5 there was
        one average a phase, of any half-life: it becomes the first period.
        """
        phases, layers, experts = self._shape
        # Counts and exposures need at most 20 characters in JSON, the finite
        # binary64 proportions of older files 24. Also budget the array delimiters,
        # and one placement, basis, epoch and commit time for each ETP.
        limit = len(json.dumps(self._metadata)) + 1024
        limit += (PERIODS + 1) * phases * (4 + layers * (26 * experts + 24))
        limit += len(_ETPS) * (layers * (3 + experts * (len(str(experts - 1)) + 1)) + phases * (4 + 21 * layers))

        def open_file(name, flags):
            return os.open(name, flags | os.O_NONBLOCK | os.O_NOFOLLOW)

        try:
            stream = open(path, "rb", opener=open_file)
        except FileNotFoundError:
            return None
        with stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                raise ValueError(f"invalid or oversized expert balance history: {path}")
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"oversized expert balance history: {path}")
        try:
            payload = json.loads(data)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"invalid expert balance history JSON: {path}") from exc
        version = payload.get("version") if type(payload) is dict else None
        if type(version) is not int or version not in (1, 2, 3, 4, _VERSION):
            raise ValueError(f"unsupported expert balance history version: {path}")
        fields = self._metadata.keys() | {"version", "periods" if version == _VERSION else "loads", "exposures"}
        if version >= 4:
            fields |= {"placements"}
        else:
            fields |= {"etp"}
            if version >= 2:
                fields |= {"epoch", "placement"}
            if version == 3:
                fields |= {"basis", "committed_at"}
        if (payload.keys() != fields
                or any((type(payload[key]) is not type(expected) or payload[key] != expected)
                       if version == _VERSION or key != "half_life_routes" else not _positive(payload[key])
                       for key, expected in self._metadata.items())):
            raise ValueError(f"expert balance history belongs to another checkpoint, geometry or half-life: {path}")
        exposures = _table(payload["exposures"], (phases, layers), _EXPOSURE_ROW, "expert route exposures")
        periods = (self._read_periods(payload["periods"], exposures) if version == _VERSION else
                   self._first_periods(payload["loads"], exposures))
        if version >= 4:
            placements = payload["placements"]
            if type(placements) is not dict or not placements.keys() <= {str(etp) for etp in _ETPS}:
                raise ValueError(f"invalid per-ETP expert placements: {path}")
            entries = {int(key): self._entry(value, int(key), exposures, version, path)
                       for key, value in placements.items()}
            return periods, exposures, entries, version == _VERSION
        etp = payload["etp"]
        if type(etp) is not int or etp not in _ETPS or legacy_etp not in (None, etp):
            raise ValueError(f"expert balance history belongs to another ETP degree: {path}")
        if version == 1:
            return periods, exposures, {}, False
        return periods, exposures, {etp: self._entry(payload, etp, exposures, version, path)}, False

    def _read_periods(self, saved, exposures):
        """Version 5's: up to ``PERIODS`` tables of route counts [layer, expert] for each phase, newest first."""
        phases, layers, experts = self._shape
        if type(saved) is not list or len(saved) != phases or any(
                type(phase) is not list or len(phase) > PERIODS for phase in saved):
            raise ValueError("invalid expert balance periods shape")
        result = tuple(tuple(_counts(_table(period, (layers, experts), _COUNT_ROW, "expert balance periods"))
                             for period in phase) for phase in saved)
        for phase, seen in zip(result, exposures, strict=True):
            if bool(phase) != any(seen) or any((period.any(axis=1) & ~np.array([total > 0 for total in seen])).any() for period in phase):
                raise ValueError("expert balance periods and route exposure disagree")
        return result

    def _first_periods(self, saved, exposures):
        """Versions 1 to 4 kept one average [layer, expert] a phase: as one full period, or none if it was never observed."""
        experts, result = self._shape[2], []
        loads = _table(saved, self._shape, _proportions, "expert load history")
        for phase, seen in zip(loads, exposures, strict=True):
            for row, total in zip(phase, seen, strict=True):
                mass = fsum(row)
                if (not total and mass) or (total and abs(mass - 1) > experts * ulp(1.0)):
                    raise ValueError("expert load history and route exposure disagree")
            counts = np.rint(np.array(phase) * _MIGRATED_ROUTES).astype(np.int64)
            counts.setflags(write=False)
            result.append((counts,) if counts.any() else ())
        return tuple(result)

    def _entry(self, payload, etp, exposures, version, path):
        """Validate one ETP's committed placement, epoch, gate basis and commit time."""
        phases, layers, experts = self._shape
        fields = {"epoch", "placement"} | ({"basis", "committed_at"} if version >= 3 else set())
        if version >= 4 and (type(payload) is not dict or payload.keys() != fields):
            raise ValueError(f"invalid per-ETP expert placement entry: {path}")
        if experts % (8 // etp):
            raise ValueError(f"expert balance history requires balanced layer geometry: {path}")
        epoch = payload["epoch"]
        if type(epoch) is not int or not 0 <= epoch <= _MAX_EPOCH:
            raise ValueError(f"invalid committed expert placement epoch: {path}")
        placement = _placement(payload["placement"], layers, experts)
        if version == 2:
            return epoch, placement, ((0,) * layers,) * phases, None
        basis = _table(payload["basis"], (phases, layers), _EXPOSURE_ROW, "expert route basis")
        if any(old > new for phase, start in zip(exposures, basis, strict=True)
               for new, old in zip(phase, start, strict=True)):
            raise ValueError(f"expert route basis exceeds the observed exposures: {path}")
        committed_at = payload["committed_at"]
        if committed_at is not None and (type(committed_at) is not float or not isfinite(committed_at)):
            raise ValueError(f"invalid expert placement commit time: {path}")
        return epoch, placement, basis, committed_at

    def snapshot(self):
        """Return the immutable periods (newest first) and cumulative exposures of each phase."""
        with self._lock:
            return self._periods, self._exposures

    def decode_load(self):
        """[layer, expert] shares of decoding's routes over its periods (``mean_load``); None before the first."""
        periods = self.snapshot()[0][1]
        return mean_load(periods, full=self._full) if periods else None

    def record(self, raw_counts):
        """Add a snapshot's route counts [phase, layer, expert] to each phase's newest period, or to a new one if that is full."""
        counts = _table(raw_counts, self._shape, _COUNT_ROW, "expert route counts")
        increment = tuple(tuple(sum(row) for row in phase) for phase in counts)
        with self._lock:
            self._require_open()
            if any(total for phase in increment for total in phase):
                totals = tuple(tuple(value + added for value, added in zip(phase, more, strict=True))
                               for phase, more in zip(self._exposures, increment, strict=True))
                if any(total > _MAX_EXPOSURE for phase in totals for total in phase):
                    raise OverflowError("expert route exposure exceeded the history encoding")
                self._periods = tuple(self._extended(periods, phase) if any(more) else periods for periods, phase, more
                                      in zip(self._periods, counts, increment, strict=True))
                self._exposures = totals
            return any(new - old >= fresh_routes(self._metadata["half_life_routes"])
                       for phase, before in zip(self._exposures, self._saved_exposures, strict=True)
                       for new, old in zip(phase, before, strict=True))

    def _extended(self, periods, counts):
        counts = _counts(counts)
        if periods and int(periods[0].sum(axis=1).max()) < self._full:
            counts = periods[0] + counts
            counts.setflags(write=False)
            periods = periods[1:]
        return (counts, *periods)[:PERIODS]

    def flush(self):
        """Atomically preserve the latest observations without modifying placement."""
        with self._lock:
            self._require_open()
            if self._saved_exposures != self._exposures:
                self._save(epoch=self._epoch, placement=self._current)

    def live_recommendation(self, *, minimum_routes, now=None):
        """Plan a transfer once enough routes and wall time have passed since the last commit."""
        if not _positive(minimum_routes):
            raise ValueError("minimum_routes must be finite and positive")
        with self._lock:
            self._require_open()
            if self._fresh_routes() < minimum_routes or self._interval_left(now) > 0:
                return None
            periods, active, epoch = self._periods, self._current, self._epoch
        settled = self._settled
        if settled is not None and settled[0] is periods and settled[1] is active and settled[2] == epoch:
            return None     # planning is deterministic: these tables already planned to no move
        etp = self._etp
        proposed = plan_expert_placement(periods, etp=etp, current=active, full=self._full)
        if proposed == active:
            self._settled = periods, active, epoch
            return None
        plan = plan_expert_transfers(active, proposed, etp=etp)
        with self._lock:
            self._require_open()
            if periods is not self._periods or epoch != self._epoch:
                return None
            return epoch, plan

    def test_recommendation(self, *, limit):
        """Developer test trigger (``expert_observer.TEST_REBALANCES``), in place of ``live_recommendation``: while
        the committed epoch is below ``limit``, swap layer 0's slots ``epoch % group`` of groups 0 and 1 (``group``:
        the slots per expert group), ignoring the route, interval and gain gates. Every swap keeps the
        captures, except the first from the identity placement under the experimental W576 combine."""
        with self._lock:
            self._require_open()
            active, epoch = self._current, self._epoch
        if epoch >= limit:
            return None
        group = len(active[0]) // (8 // self._etp)
        row = list(active[0])
        row[epoch % group], row[group + epoch % group] = row[group + epoch % group], row[epoch % group]
        return epoch, plan_expert_transfers(active, (tuple(row), *active[1:]), etp=self._etp)

    def _fresh_routes(self, basis=None):
        """Routes (both phases) in the least observed layer since the last committed placement or `basis`."""
        basis = self._basis if basis is None else basis
        return min(sum(totals) - sum(starts) for totals, starts in zip(
            zip(*self._exposures), zip(*basis), strict=True))

    def startup_rebalance(self, *, minimum_routes):
        """Commit a placement planned from the saved history before any expert bank loads.

        Requires `minimum_routes` in total (both phases) in the least observed
        layer. Nothing moves at startup, so the routes-since-commit and
        MIN_REBALANCE_INTERVAL_S gates do not apply; ``MIN_GAIN`` still does.
        Returns (previous epoch, committed epoch, changed layers), or None when
        the data is insufficient or no layer would move.
        """
        if not _positive(minimum_routes):
            raise ValueError("minimum_routes must be finite and positive")
        with self._lock:
            self._require_open()
            if self._fresh_routes(((0,) * self._shape[1],) * _PHASES) < minimum_routes:
                return None
            current = self._current
            proposed = plan_expert_placement(self._periods, etp=self._etp, current=current, full=self._full)
            if proposed == current:
                return None
            if self._epoch == _MAX_EPOCH:
                raise OverflowError("expert placement epoch exceeded the history encoding")
            previous = self._epoch
            changed = sum(old != new for old, new in zip(current, proposed, strict=True))
            return previous, self._commit(proposed), changed

    def _interval_left(self, now):
        if self._committed_at is None:
            return 0.0
        return max(0.0, self._committed_at + MIN_REBALANCE_INTERVAL_S - (time.time() if now is None else now))

    def report(self, *, minimum_routes):
        """Bounded scalar summary for /stats: epoch, gate progress and EP-group imbalance."""
        with self._lock:
            # No _require_open: /stats must stay readable after close or a poisoned publication.
            state = ("poisoned" if self._placement_poisoned else
                     "closed" if self._history_fd is None else "open")
            periods, placement = self._periods, self._current
            summary = {"state": state, "epoch": self._epoch, "committed_at": self._committed_at,
                       "routes_since_commit": self._fresh_routes(), "routes_required": minimum_routes,
                       "seconds_until_eligible": round(self._interval_left(None), 1),
                       "periods": [len(phase) for phase in self._periods],
                       "decode_weight": DECODE_WEIGHT, "min_gain": MIN_GAIN}
        # Periods and placement are immutable tables the state replaces (a record about once a minute, a commit), so
        # their summaries are computed once per pair of tables; a scrape in between reads them back.
        cached = self._imbalances
        if cached is None or cached[0] is not periods or cached[1] is not placement:
            groups, summaries = 8 // self._etp, []
            for name, phase in zip(("prefill", "decode"), periods, strict=True):
                ratios = []         # a layer's busiest group over the mean, averaged over the phase's periods by their weight
                shares, weights = targets((phase, ()), full=self._full) if phase else (None, None)
                for layer, slots in enumerate(placement if phase else ()):
                    if weights[:, layer].any():
                        ratios.append(1.0 + float(weights[:, layer] @ excess(shares[:, layer], slots, groups)))
                    release_gil()
                summaries.append((name, (round(fsum(ratios) / len(ratios), 4), round(max(ratios), 4)) if ratios
                                  else None))
            cached = self._imbalances = (periods, placement, tuple(summaries))
        for name, ratios in cached[2]:
            summary[f"{name}_imbalance"] = {"mean": ratios[0], "worst": ratios[1]} if ratios is not None else None
        return summary

    def _validate_live_placement(self, plan, expected_epoch):
        self._require_open()
        _, layers, experts = self._shape
        etp = self._etp
        if type(plan) is not ExpertTransferPlan or plan.etp != etp or plan.group_slots != experts // (8 // etp):
            raise ValueError("expert transfer plan belongs to another geometry")
        if type(expected_epoch) is not int or expected_epoch != self._epoch or plan.current != self._current:
            raise ValueError("expert transfer plan does not match the active placement epoch")
        if type(plan.proposed) is not tuple or any(type(row) is not tuple for row in plan.proposed):
            raise ValueError("proposed expert placement must be immutable")
        proposed = _placement(plan.proposed, layers, experts)
        changed = proposed != self._current
        if changed != bool(plan.rounds):
            raise ValueError("expert transfer plan does not match the proposed placement")
        if changed and self._epoch == _MAX_EPOCH:
            raise OverflowError("expert placement epoch exceeded the history encoding")
        return changed

    def validate_live_placement(self, plan, *, expected_epoch):
        """Check a proposal before the scheduler changes any device state."""
        with self._lock:
            return self._validate_live_placement(plan, expected_epoch)

    def commit_live_placement(self, plan, *, expected_epoch):
        """Persist only after the scheduler confirms all-rank device completion."""
        with self._lock:
            if not self._validate_live_placement(plan, expected_epoch):
                return self._epoch
            return self._commit(plan.proposed)

    def _commit(self, placement):
        """Publish the next epoch for this ETP; the caller holds the lock and validated the placement."""
        next_epoch = self._epoch + 1
        committed_at = time.time()
        try:
            self._save(epoch=next_epoch, placement=placement, basis=self._exposures, committed_at=committed_at)
            self._epoch = next_epoch
            self._current = placement
            self._basis = self._exposures
            self._committed_at = committed_at
        except BaseException:
            # A failed directory fsync can leave either version on disk.
            # Further local writes could overwrite an already published epoch.
            self._placement_poisoned = True
            raise
        return next_epoch


def open_startup_history(path, *, checkpoint, etp, layers, experts, half_life_routes, explicit=None):
    """Open one ETP's history before its expert banks load and rebalance it from the saved routes.

    The startup plan needs ``fresh_routes`` in the least observed layer.
    An explicit placement must match this ETP's committed one and is kept as
    given. Returns the open history and `startup_rebalance`'s result.
    """
    history = ExpertBalanceState(path, checkpoint=checkpoint, etp=etp, layers=layers, experts=experts,
                                 half_life_routes=half_life_routes, current=explicit)
    try:
        committed = None if explicit is not None else history.startup_rebalance(minimum_routes=fresh_routes(half_life_routes))
    except BaseException as error:
        try:
            history.close()
        except OSError as cleanup:
            raise error from cleanup
        raise
    return history, committed
