"""ds41_hc_quarter's residuals, which four linked GPUs share, from the first transition to the last, with an Engram layer, draft
taps and the drafter's probe, against FP64 arithmetic and the present kernels; the same rows on every GPU, whatever the tokens
beside them in the same kernel, eager and in graphs, with plain sums in the same mailbox in between. Needs the V100 cube mesh (8 GPUs)."""

import hashlib
import json
import sys

import pytest
import torch
from test_ds41_sum_transition import boundary, run_ranks, sums

# Up to 12 rows and more: two kernels, of which the second rounds a sum's parts to FP16. Its blocks have two to six units of up to four
# rows, and each number of units is another division of the work.
FEW = 12
ROWS, KINDS, REPLAYS = (1, 2, 3, 5, 6, 8, 9, 12, 13, 16, 22, 25, 32, 37, 49, 64), ("FP32", "pair", "weighted"), 100
STEPS, ENGRAM, TAPS = 7, 2, (3, 4, 5)       # the transition before an Engram layer, those that leave taps; the last has no mixes
WORLD, PART = 8, 1280


@pytest.mark.skipif(torch.cuda.device_count() < 8 or torch.cuda.get_device_capability() != (7, 0), reason="8 SM70 GPUs")
def test_a_shared_residual_gives_the_rows_of_a_whole_one():
    reports = run_ranks("check", program=__file__)
    if not reports[0]["lines"]:
        pytest.skip("the visible GPUs are not the halves of a cube mesh")
    assert [r["errors"] for r in reports] == [[]] * WORLD
    assert all(len(r["rows"]) == len(ROWS) * len(KINDS) for r in reports)
    assert all(r["rows"] == reports[0]["rows"] for r in reports)
    assert all(a["residuals"] == b["residuals"] for a, b in zip(reports[:4], reports[4:]))


def exact_sum(partials):
    """FP64 sum over the ranks of ``Collectives.pending``'s operands."""
    def one(a, b=None, weights=None):
        if weights is not None:
            used = (weights != 0).double()[:, :, None]
            a = (torch.nan_to_num(a.double()).view(len(b), 6, -1) * used).sum(1)
        return a.double() if b is None else a.double() + b.double()
    return sum(one(*p) for p in partials)


class Table:
    """An Engram layer's operands, the same on every rank: keys and value FP16 [M, 25600], q and k [4, 5120], a third of
    the rows dead."""

    def __init__(self, rows):
        g = torch.Generator(device="cuda").manual_seed(rows)
        normal = lambda *shape: torch.randn(*shape, generator=g, device="cuda")
        self.rows, self.q, self.k = (normal(rows, 20 * PART) * 2 + 0.3).half(), 1 + 0.3 * normal(4, 4 * PART), 1 + 0.3 * normal(4, 4 * PART)
        self.live = torch.arange(rows, device="cuda") % 3 != 1

    def shared(self, rows):
        """The operands of ``Residual.transition``: the ranks' columns of the first ``rows`` rows."""
        return self.rows[:rows].view(rows, WORLD, -1).transpose(0, 1).contiguous(), self.q * self.k, self.live[:rows]


class Exact:
    """The chain in FP64: ``step`` returns the normalized rows; ``residual`` [M, 4, 5120]."""

    def __init__(self, norm_weight, fn, scale, base):
        self.norm, self.fn, self.base = norm_weight.double(), fn.double(), base.double()
        self.scale = scale.double().repeat_interleave(torch.tensor([4, 4, 16], device="cuda"))
        self.residual = self.logits = None

    def step(self, y, table=None):
        from test_ds41_hc import solved

        rms = lambda x, dim: (x.square().mean(dim, keepdim=True) + 1e-20).sqrt()
        pre = y.new_tensor([1, 0, 0, 0]).expand(len(y), 4)
        if self.logits is None:
            self.residual = y[:, None].repeat(1, 4, 1)
        else:
            pre, post, comb = solved(self.logits)
            self.residual = torch.einsum("tsc,tso->toc", self.residual, comb) + post[:, :, None] * y[:, None]
        if table is not None:
            rows = table.rows.double().view(len(y), 5, -1)
            keys, weight = rows[:, :4], table.q.double() * table.k.double()
            dot = (self.residual / rms(self.residual, 2) * weight * keys / rms(keys, 2)).sum(2) / (4 * PART) ** 0.5
            gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot)) * table.live[:, None]
            self.residual = self.residual + gate[:, :, None] * rows[:, 4:]
        self.collapse = torch.einsum("tsc,ts->tc", self.residual, pre)
        self.logits = self.residual.flatten(1) @ self.fn.T / rms(self.residual.flatten(1), 1) * self.scale + self.base
        return self.collapse / rms(self.collapse, 1) * self.norm


def whole_chain(c, rest, calls, table, gate, probe):
    """The same with the kernels that keep the whole residual on every GPU: what a step above 64 rows or an eager one runs."""
    from providerone.cuda.sm70 import ds41_hc
    from providerone.families.deepseek_v4.cuda.kernels.band import draft_tap
    from providerone.families.deepseek_v4.cuda.kernels.engram import apply_engram_gate
    from providerone.families.deepseek_v4.cuda.kernels.mhc import expand_hc

    rows = len(table.rows)
    hidden, mix, out, taps = torch.empty(rows, 4, 4 * PART, device="cuda"), None, [], []
    operands = {k: rest[k] for k in ("fn", "scale", "base")}
    for s, call in enumerate(calls):
        y, more = c.pending(*call), operands if s + 1 < STEPS else {}
        if s == ENGRAM:
            pre, post, comb = ds41_hc.mixes(mix)
            hidden = expand_hc(y.now(), hidden, post, comb, inplace=True)
            hidden = apply_engram_gate(hidden, table.rows, table.q, table.k, table.live, inplace=True)
            y = None
        taken, (x, mix) = mix, ds41_hc.transition(hidden, y, mix, rest["norm_weight"], gate, **more)
        out.append(x)
        if s in TAPS:
            taps.append(draft_tap(hidden, torch.arange(rows, device="cuda"), torch.empty_like(x)))
    pre = ds41_hc.mixes(taken, iters=1)[0]
    return out, torch.cat(taps, 1), torch.einsum("tsc,ts->tc", hidden, pre) @ probe


def check(c, rank):
    from providerone.cuda.sm70 import ds41_hc, ds41_hc_quarter

    error = lambda x, w: float((x.double() - w).norm() / w.norm())
    digest = lambda *x: hashlib.sha256(b"".join(v.contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()
                                                for v in x)).hexdigest()
    gate, mine, errors = ds41_hc.gate("cuda"), slice(rank % 4 * PART, (rank % 4 + 1) * PART), []
    c.share_residuals("cuda")
    report = {"errors": errors, "rows": [], "residuals": []}
    probe = torch.randn(4 * PART, generator=torch.Generator(device="cuda").manual_seed(5), device="cuda") * 0.05

    def chain(rest, calls, table, rows, plain=False, side=None):
        """Every step's rows, the whole taps, the probe's sums and this GPU's columns of the residual; ``plain``: with the sum's
        own launch between the transitions. ``side``: the stream that joins the taps."""
        residual, out = c.residual(rows, 4 * PART), []
        part = torch.empty(rows, len(TAPS), PART, dtype=torch.float16, device="cuda")
        whole, probed = torch.empty(rows, len(TAPS) * 4 * PART, dtype=torch.float16, device="cuda"), torch.empty(rows, 22, device="cuda")
        residual.columns.fill_(float("nan"))
        for s, call in enumerate(calls):
            mixes = [rest[k] for k in ("fn", "scale", "base")] if s + 1 < STEPS else []
            out.append(residual.transition(c.pending(*call), rest["norm_weight"], *mixes,
                                           engram=table.shared(rows) if s == ENGRAM else None,
                                           tap=part[:, TAPS.index(s)] if s in TAPS else None,
                                           probe=None if mixes else (probe, probed)))
            if plain:
                c.pending(*call).now()
        main = torch.cuda.current_stream()
        if side is not None:
            side.wait_stream(main)
        with torch.cuda.stream(side):
            ds41_hc_quarter.joined(part, whole, residual.state, c.world)
        if side is not None:
            main.wait_stream(side)
        return [*out, whole, probed, residual.columns]

    for rows in ROWS:
        rest, table = {k: x for k, x in boundary(rows, rows)[1].items() if k in ("norm_weight", "fn", "scale", "base")}, Table(rows)
        for kind in KINDS:
            partials = [[sums(rows, r, 100 * rows + s)[kind] for r in range(WORLD)] for s in range(STEPS)]
            calls, exact, label = [p[rank] for p in partials], Exact(**rest), f"{kind} {rows} rows"
            result = chain(rest, calls, table, rows, plain=rows % 2 == 0)
            *out, whole, probed, residual = result
            old, old_taps, old_probe = whole_chain(c, rest, calls, table, gate, probe)
            taps = []
            for s in range(STEPS):
                want = exact.step(exact_sum(partials[s]), table if s == ENGRAM else None)
                if s in TAPS:
                    taps.append(exact.residual.mean(1) / 64)
                if not error(out[s], want) <= 1.2 * error(old[s], want):
                    errors.append(f"{label}, step {s}: {error(out[s], want):.2e}, not {error(old[s], want):.2e}")
            taps = torch.cat(taps, 1)
            if not error(whole, taps) <= 1.2 * error(old_taps, taps):
                errors.append(f"{label}: taps {error(whole, taps):.2e}, not {error(old_taps, taps):.2e}")
            # The collapse crosses the links in FP16, so each of its products is off by a rounding of 2^-12 on average: 5
            # standard deviations of their sum. The drafter compares such sums; it does not add them to a token's value.
            want = exact.collapse @ probe.double()
            spread = (exact.collapse * probe.double()).norm(dim=1)
            if not ((probed.double().sum(1) - want).abs() <= 5 * 2.0 ** -12 * spread).all():
                errors.append(f"{label}: probe off by {float(((probed.double().sum(1) - want).abs() / spread).max()):.2e}, "
                              f"{float(((old_probe.double() - want).abs() / spread).max()):.2e} with whole residuals")
            # A transition's residual is within 2^-21 of FP64's (test_ds41_hc), and the chain adds its steps' errors up. A sum
            # rounded to FP16 would be some 70 times further off. Above 12 rows eight roundings to FP16 of a sum's parts are in it, 1.3
            # times the error of one of the sum, as whole residuals have it.
            if not error(residual, exact.residual[:, :, mine]) <= (STEPS * 2.0 ** -21 if rows <= FEW else 2.0 ** -11):
                errors.append(f"{label}: residual {error(residual, exact.residual[:, :, mine]):.2e}")
            report["rows"].append(digest(*out, whole, probed))
            report["residuals"].append(digest(residual))
            few = rows // 3 if rows <= FEW else rows - 1
            if few and (few > FEW) == (rows > FEW):             # the first tokens alone, in the same kernel
                less = [tuple(x[:len(x) // rows * few].contiguous() for x in call) for call in calls]
                if digest(*chain(rest, less, table, few)) != digest(*(x[:few] for x in result)):
                    errors.append(f"{label}: the first {few} depend on the others")
            if rows in (6, 16, 32):
                wrong, graph, side = torch.zeros((), dtype=torch.int64, device="cuda"), torch.cuda.CUDAGraph(), torch.cuda.Stream()
                with torch.cuda.graph(graph):
                    for x, y in zip(result, chain(rest, calls, table, rows, plain=True, side=side)):
                        wrong.add_((x != y).any())
                for _ in range(REPLAYS):
                    graph.replay()
                torch.cuda.synchronize()
                if int(wrong):
                    errors.append(f"{label}: {int(wrong)} results of {REPLAYS} replays differ")
                del graph
    if int(c.residuals.gate) % 1024 or int((c.residuals.arrived % 1024).any()):
        errors.append("a meeting did not end")
    return report


def rank_main(rank, world, port):
    from providerone.cuda.comm import NCCL
    from providerone.families.deepseek_v4.cuda.collectives import Collectives

    comm = NCCL()
    comm.open(rank, world, "127.0.0.1", port, row_reduce=True, hier128=(80, 4 * PART))
    lines = comm.small_gather is not None and comm.small_gather.hier128_units(80, 4 * PART) > 0
    report = {"lines": lines, **(check(Collectives(comm), rank) if lines else {})}
    torch.cuda.synchronize()
    comm.close()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    rank_main(*map(int, sys.argv[2:5]))
