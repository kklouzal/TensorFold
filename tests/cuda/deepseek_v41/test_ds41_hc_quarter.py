"""ds41_hc_quarter.transition, whose residual four linked GPUs share, against FP64 arithmetic and the present transition over a chain
of boundaries; the same rows on every GPU, whatever the tokens beside them, eager and in graphs, with plain sums in the same
mailbox in between. Needs the V100 cube mesh (8 GPUs)."""

import hashlib
import json
import sys

import pytest
import torch
from test_ds41_sum_transition import boundary, run_ranks, sums

# Up to 12 rows and more: two kernels. Groups of up to 4, 8 and 12 rows: the shapes of the second.
ROWS, KINDS, STEPS, REPLAYS = (1, 2, 3, 5, 6, 8, 9, 12, 13, 16, 22, 25, 32, 37, 48, 64), ("FP32", "pair", "weighted"), 6, 100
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


class Exact:
    """The chain in FP64: ``step`` returns the normalized rows; ``residual`` [M, 4, 5120]."""

    def __init__(self, norm_weight, fn, scale, base):
        self.norm, self.fn, self.base = norm_weight.double(), fn.double(), base.double()
        self.scale = scale.double().repeat_interleave(torch.tensor([4, 4, 16], device="cuda"))
        self.residual = self.logits = None

    def step(self, y):
        from test_ds41_hc import solved

        if self.logits is None:
            self.residual, c = y[:, None].repeat(1, 4, 1), y
        else:
            pre, post, comb = solved(self.logits)
            self.residual = torch.einsum("tsc,tso->toc", self.residual, comb) + post[:, :, None] * y[:, None]
            c = torch.einsum("tsc,ts->tc", self.residual, pre)
        rms = (self.residual.square().mean((1, 2))[:, None] + 1e-20).sqrt()
        self.logits = self.residual.flatten(1) @ self.fn.T / rms * self.scale + self.base
        return c / (c.square().mean(1, keepdim=True) + 1e-20).sqrt() * self.norm


def check(c, rank):
    from providerone.cuda.sm70 import ds41_hc, ds41_hc_quarter

    error = lambda x, w: float((x.double() - w).norm() / w.norm())
    digest = lambda *x: hashlib.sha256(b"".join(v.contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()
                                                for v in x)).hexdigest()
    gate, state = ds41_hc.gate("cuda"), ds41_hc_quarter.State("cuda")
    mine, errors = slice(rank % 4 * PART, (rank % 4 + 1) * PART), []
    report = {"errors": errors, "rows": [], "residuals": []}

    def chain(rows, rest, calls, plain=False):
        """The rows of every step and the residual; ``plain``: with the sum's own launch between the transitions."""
        residual, taken, out = torch.full((rows, 4, PART), float("nan"), device="cuda"), None, []
        for call in calls:
            out.append(ds41_hc_quarter.transition(residual, c.pending(*call), taken, rest["norm_weight"], rest["fn"], state))
            if plain:
                c.pending(*call).now()
            taken = rest["scale"], rest["base"]
        return out, residual

    for rows in ROWS:
        rest = {k: x for k, x in boundary(rows, rows)[1].items() if k in ("norm_weight", "fn", "scale", "base")}
        for kind in KINDS:
            partials = [[sums(rows, r, 100 * rows + s)[kind] for r in range(WORLD)] for s in range(STEPS)]
            calls, exact = [p[rank] for p in partials], Exact(**rest)
            out, residual = chain(rows, rest, calls, plain=rows % 2 == 0)
            whole, mix = torch.empty(rows, 4, 4 * PART, device="cuda"), None
            for s in range(STEPS):
                want = exact.step(exact_sum(partials[s]))
                old, mix = ds41_hc.transition(whole, c.pending(*calls[s]), mix, gate=gate, **rest)
                if not error(out[s], want) <= 1.2 * error(old, want):
                    errors.append(f"{kind} {rows} rows, step {s}: {error(out[s], want):.2e}, not {error(old, want):.2e}")
            # A transition's residual is within 2^-21 of FP64's (test_ds41_hc), and the chain adds its steps' errors up. A sum
            # rounded to FP16 would be some 70 times further off.
            if not error(residual, exact.residual[:, :, mine]) <= STEPS * 2.0 ** -21:
                errors.append(f"{kind} {rows} rows: residual {error(residual, exact.residual[:, :, mine]):.2e}")
            report["rows"].append(digest(*out))
            report["residuals"].append(digest(residual))
            few = rows // 3
            if few:             # the first tokens alone
                less = [tuple(x[:len(x) // rows * few].contiguous() for x in call) for call in calls]
                alone, part = chain(few, rest, less)
                if digest(part, *alone) != digest(residual[:few], *(x[:few] for x in out)):
                    errors.append(f"{kind} {rows} rows: the first {few} depend on the others")
            if rows in (6, 16, 32):
                wrong, graph = torch.zeros((), dtype=torch.int64, device="cuda"), torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    again, part = chain(rows, rest, calls, plain=True)
                    for x, y in zip([*out, residual], [*again, part]):
                        wrong.add_((x != y).any())
                for _ in range(REPLAYS):
                    graph.replay()
                torch.cuda.synchronize()
                if int(wrong):
                    errors.append(f"{kind} {rows} rows: {int(wrong)} results of {REPLAYS} replays differ")
                del graph
    if int(state.gate) % 1024 or int((state.arrived % 1024).any()):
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
