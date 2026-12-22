"""One decode round's token choices for every DeepSeek-V4.1 SM70 stream with one host wait (rank 0).

Positive-temperature streams with top_k off and no grammar, penalties, probabilities or forced reply draw on the
device in a decode graph round (``device_sampling``: the host rule below, bit for bit, on each rank's vocabulary
shard); their tokens land in the same wait. An eager round draws them from its full rows below.

Plain greedy streams (no sampling, grammar, penalties, probabilities or forced reply) choose from the decode graph's
compact packet (``tensorfold.cuda.tp_rows``), all-gathered in the graph (8 x [rows, 3] FP32) and copied to pinned
host memory behind it (``graphs.Shape``).

Every other stream needs its full-vocabulary row (the round's eager gather after the graph): its grammar mask and
penalties are applied when the round launches (their state already holds every decided token), then the rows'
device work is queued by kind: greedy and top-k groups with ``tensorfold.cuda.sampling``'s stream packets
(``_group_packet`` / ``_group_choose``, ``sample_streams``' exact path), top-k-off rows with rank 0's one-rank keyed
draw (``DeviceSampler.packet``, as drafted verify rows and first tokens: without a top_p or min_p cut the host rule
sorts and draws the whole vocabulary, about 45 ms a row). The packets reach the host in the same wait as the round
(copied before the round's done event); only rare tie repairs, and a top_p too small for the device draw, read again.
A failure is the stream's own (it fails alone, as ``_choose``)."""

from __future__ import annotations

import torch

from tensorfold.cuda.sampling import MARGIN, _group_choose, _group_packet, sample_rows, validate_rows


def unmasked(s) -> bool:
    """No grammar mask applies to the stream's next row: no grammar, or one idle at the chosen tokens."""
    idle = getattr(s.constraint, "idle", None)
    return s.constraint is None or (callable(idle) and idle())


def _unmodified(s) -> bool:
    return s.forced is None and s.history is None and s.probabilities is None and unmasked(s)


def plain(s) -> bool:
    """A stream whose token is the argmax of its unmodified row (the compact packet decides it)."""
    return _unmodified(s) and (s.sampling is None or s.sampling.temperature <= 0)


def device_sampled(s) -> bool:
    """A positive-temperature stream the decode graph's keyed draw serves (``device_sampling``)."""
    from tensorfold.cuda.device_sampling import eligible

    return _unmodified(s) and eligible(s.sampling)


def device_decided(s) -> bool:
    """A stream whose token the decode graph decides on the device this round (its grammar, if any, is idle and
    advances on the host after the round: an ordinary run-ahead round needs ``s.constraint is None`` as well)."""
    return plain(s) or device_sampled(s)


def needs_row(s, graph: bool = True) -> bool:
    """A stream that needs its full-vocabulary row this round (sampling, masks/penalties or a probabilities sink);
    ``graph``: a decode graph round, whose keyed draw serves ``device_sampled`` streams."""
    return (not plain(s) and not (graph and device_sampled(s))
            and not (s.forced is not None and s.probabilities is None))


class RowSampling:
    """The full-row streams of one round: constructed at launch (queues the device work, no host wait), ``choose``
    after the round's done event. Members are row indices of the round's full logits; a forced stream's row is only
    kept in ``scored`` (its probabilities sink), the caller takes the forced token. ``sampler``: rank 0's one-rank
    full-vocabulary ``DeviceSampler``."""

    def __init__(self, live, positions, rows: torch.Tensor, members, sampler):
        from tensorfold.cuda.device_sampling import eligible

        self.errors, self.scored = {}, {}
        greedy, topk, keyed, self.host = [], {}, [], []
        width = rows.shape[1]
        for g in members:
            s = live[g]
            try:
                row = rows[g:g + 1]
                if s.forced is None:            # ``Decoder._choose``'s order: grammar mask, then penalties
                    if s.constraint is not None:
                        row = row.clone()
                        s.constraint.mask(row)
                    if s.history is not None:
                        row = s.history.apply(row, copy=s.constraint is None)
                    validate_rows(row, [positions[g]], s.sampling)
                    sampling = s.sampling
                    if sampling is None or sampling.temperature <= 0:
                        greedy.append(g)
                    elif not sampling.top_k:
                        (keyed if eligible(sampling) else self.host).append(g)
                    else:
                        topk.setdefault(min(width, int(sampling.top_k) + MARGIN), []).append(g)
                self.scored[g] = row
            except Exception as error:          # noqa: BLE001  (this request fails alone)
                self.errors[g] = error
        self.groups = []
        for count, group in ([(0, greedy)] if greedy else []) + sorted(topk.items()):
            stacked = torch.cat([self.scored[g] for g in group])
            starts = list(range(len(group) + 1))
            count, _, scores, packet, kept = _group_packet(stacked, starts, count, list(range(len(group))))
            self.groups.append((count, group, scores, packet.to("cpu", non_blocking=True), kept))
        self.keyed = None
        if keyed:
            packet = sampler.packet(torch.cat([self.scored[g] for g in keyed]), [positions[g] for g in keyed],
                                    [live[g].sampling for g in keyed])
            self.keyed = keyed, packet.to("cpu", non_blocking=True)
        self.live, self.positions = live, positions

    def choose(self) -> dict:
        """{row g: token or Exception} for every unforced member, after the round's packets landed."""
        out = dict(self.errors)
        for count, group, scores, packet, kept in self.groups:
            words = packet.numpy()
            for i, g in enumerate(group):
                got = [[]]
                try:
                    _group_choose(got, count, [0], scores[i:i + 1], words[i:i + 1], kept, [0, 1],
                                  [[self.positions[g]]], [self.live[g].sampling])
                    out[g] = got[0][0]
                except Exception as error:      # noqa: BLE001
                    out[g] = error
        if self.keyed is not None:
            from tensorfold.cuda.device_sampling import drawn

            group, packet = self.keyed
            for g, (token, error) in zip(group, drawn(packet), strict=True):
                out[g] = token if error is None else error
        for g in self.host:
            try:
                out[g] = sample_rows(self.scored[g], [self.positions[g]], self.live[g].sampling)[0]
            except Exception as error:          # noqa: BLE001
                out[g] = error
        return out
