"""ds41_draft_tokens (a block's Markov steps in one launch) on a cohort of GPUs, one process each.

Every rank holds a shard of one synthetic vocabulary. The tokens are checked step by step against FP64 scores over the
whole vocabulary (the kernel's own previous token as input): the chosen score is the largest up to FP32 rounding, the
lowest id among equal ones, and all ranks agree; the confidences against FP64; captured replays with new inputs; and
rows without a comparable score. ``python test_ds41_draft_tokens.py OUTPUT.json`` also times the launch at 1-16 requests.
"""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
BLOCK, RANK, SHARD, HIDDEN = 5, 256, 16160, 5120
MASK = (1 << 64) - 1


def _devices():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return ([d for d in visible.split(",") if d] if visible else [str(i) for i in range(torch.cuda.device_count())])[:8]


def _launch(replays, timings):
    devices = _devices()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    environment = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": os.pathsep.join(
        [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    workers = [subprocess.Popen([sys.executable, __file__, "worker", str(r), str(len(devices)), str(port), str(replays),
                                 str(int(timings))], env={**environment, "CUDA_VISIBLE_DEVICES": d},
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for r, d in enumerate(devices)]
    reports, failures = [], []
    for rank, worker in enumerate(workers):
        try:
            out, err = worker.communicate(timeout=900)
        except subprocess.TimeoutExpired:
            for other in workers:
                other.kill()
            raise RuntimeError(f"rank {rank} timed out") from None
        if worker.returncode:
            failures.append(f"rank {rank} exited {worker.returncode}: {err[-3000:]}")
        else:
            reports.append(json.loads(out.strip().splitlines()[-1]))
    if failures:
        raise RuntimeError("\n".join(failures))
    return reports


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0) or len(_devices()) < 8,
                    reason="needs eight SM70 GPUs with NVLink")
def test_one_launch_drafts_the_vocabularys_best_tokens_on_every_rank():
    reports = _launch(300, False)
    assert not [e for r in reports for e in r["errors"]]
    assert all(r["admitted"] for r in reports)
    assert all(r["digest"] == reports[0]["digest"] for r in reports)          # the same tokens and confidences everywhere


def _mix(x):
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def _gumbel(seed, position, ids):
    """The sampler's noise (``device_sampling._uniform``) in FP64, from Python integers."""
    import numpy as np

    key = np.uint64(_mix(_mix((seed + 0x9E3779B97F4A7C15) & MASK) ^ (position * 0xD1B54A32D192ED03 & MASK)))
    x = np.arange(ids, dtype=np.uint64) ^ key
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    u = (x >> np.uint64(12)).astype(np.float64) * 2.0 ** -52 + 2.0 ** -53
    return torch.from_numpy(-np.log(-np.log(u))).cuda()


def worker(rank, world, port, replays, timings):
    import hashlib

    from providerone.cuda import small_gather
    from providerone.cuda.comm import NCCL
    from providerone.cuda.sm70 import ds41_draft_tokens as dt
    from providerone.cuda.sm70.ds41_reject import DRAFT_SALT
    from providerone.families.deepseek_v4.cuda.collectives import Collectives

    os.environ.setdefault(small_gather.ENV, str(small_gather.MAX_CAPACITY))
    torch.cuda.set_device(0)
    comm = NCCL()
    comm.open(rank, world, "127.0.0.1", port, lines=dt.MAILBOX_LINES)
    report = {"rank": rank, "admitted": dt.admitted(comm), "errors": []}
    errors, digest = report["errors"], hashlib.sha256()
    if not report["admitted"]:
        print(json.dumps(report), flush=True)
        return
    g = torch.Generator(device="cuda").manual_seed(7)                          # the same draws on every rank
    normal = lambda *shape: torch.randn(*shape, generator=g, device="cuda")
    vocabulary, first = SHARD * world, rank * SHARD
    weight = (normal(vocabulary, RANK) * 0.2).bfloat16()
    embed = (normal(vocabulary, RANK) * 0.2).bfloat16()
    confidence = normal(1, HIDDEN + RANK) * 0.02
    drafter = dt.Tokens(comm, weight[first:first + SHARD].clone(), embed, confidence, first)

    def inputs(requests, seed):
        g.manual_seed(seed)
        base = normal(requests * BLOCK, vocabulary) * 3
        anchors = torch.randint(0, vocabulary, (requests,), generator=g, device="cuda")
        seeds = torch.randint(-(1 << 62), 1 << 62, (requests,), generator=g, device="cuda")
        inverse = torch.where(torch.arange(requests, device="cuda") % 3 == 1, 0.0, 1 / 0.7).double()
        positions = torch.randint(0, 1 << 20, (requests,), generator=g, device="cuda")
        residual, pre = normal(requests * BLOCK, 4, HIDDEN), torch.softmax(normal(requests * BLOCK, 4), 1)
        return base, anchors, (seeds, inverse, positions), residual, pre

    def check(label, tokens, scores, base, anchors, noise, residual, pre):
        requests, steps = tokens.shape
        digest.update(tokens.cpu().numpy().tobytes())
        previous = anchors
        for step in range(steps):
            want = base[step::BLOCK].double() + embed[previous].double() @ weight.double().T
            if noise is not None:
                seeds, inverse, positions = noise
                for b in range(requests):
                    if inverse[b] > 0:
                        want[b] = want[b] * inverse[b] + _gumbel(int(seeds[b]), int(positions[b]) + 1 + step, vocabulary)
            got = want.gather(1, tokens[:, step:step + 1])[:, 0]
            short = (want.max(1).values - got).max().item()
            if short > 3e-5:
                errors.append(f"{label} step {step}: {short} below the best score")
            previous = tokens[:, step]
        if scores is not None:
            digest.update(scores.cpu().numpy().tobytes())
            before = torch.cat((anchors[:, None], tokens[:, :-1]), 1)
            hidden = torch.einsum("rsd,rs->rd", residual.double(), pre.double()).view(requests, BLOCK, HIDDEN)[:, :steps]
            want = torch.cat((hidden, embed[before].double()), 2) @ confidence[0].double()
            worst = (scores.double() - want).abs().max().item()
            if worst > 2e-6:
                errors.append(f"{label}: confidences off by {worst}")

    shard = lambda base: base[:, first:first + SHARD].contiguous()
    for requests in (1, 2, 3, 5, 8, 12, 16):
        for steps in (1, 2, 3, 5):
            base, anchors, noise, residual, pre = inputs(requests, 100 * requests + steps)
            for keyed in (False, True):
                for confident in (False, True):
                    tokens = torch.full((requests, steps), -1, dtype=torch.int64, device="cuda")
                    scores = drafter.draft(shard(base), anchors, tokens, noise=noise if keyed else None,
                                           **(dict(residual=residual, pre=pre) if confident else {}))
                    check(f"B{requests} D{steps} keyed={keyed} confident={confident}", tokens, scores, base, anchors,
                          noise if keyed else None, residual, pre)

    # The residual's part of the confidences as the sums that ds41_hc_quarter leaves: any split of the columns will do.
    for requests, steps in ((1, 5), (3, 2), (12, 5)):
        base, anchors, noise, residual, pre = inputs(requests, 70 + requests)
        plain, tokens = (torch.empty((requests, steps), dtype=torch.int64, device="cuda") for _ in range(2))
        drafter.draft(shard(base), anchors, plain, noise=noise)
        rows = torch.einsum("rsd,rs->rd", residual.double(), pre.double()) * confidence[0, :HIDDEN].double()
        sums = torch.stack([part.sum(1) for part in rows.tensor_split(22, 1)], 1).float().contiguous()
        steady = torch.empty((requests, steps), device="cuda")
        scores = drafter.draft(shard(base), anchors, tokens, noise=noise, sums=sums, steady=steady)
        if not torch.equal(plain, tokens):
            errors.append(f"B{requests}: the confidences' sums moved a token")
        check(f"B{requests} D{steps} sums", tokens, scores, base, anchors, noise, residual, pre)
        if not torch.equal(steady[:, 0], scores[:, 0]):
            errors.append(f"B{requests} D{steps}: the first step's steady confidence is another one")

    # What rejection sampling reads: the scores without their noise, and the confidences no draft moves; the tokens stay.
    for requests in (1, 4, 16):
        base, anchors, noise, residual, pre = inputs(requests, 40 + requests)
        plain, tokens = (torch.empty((requests, BLOCK), dtype=torch.int64, device="cuda") for _ in range(2))
        kept = torch.full((requests * BLOCK, SHARD), 7.0, device="cuda")
        steady = torch.empty((requests, BLOCK), device="cuda")
        given = dict(noise=noise, residual=residual, pre=pre)
        usual = drafter.draft(shard(base), anchors, plain, **given)
        scores = drafter.draft(shard(base), anchors, tokens, **given, kept=kept, steady=steady)
        if not torch.equal(plain, tokens) or not torch.equal(usual, scores):
            errors.append(f"B{requests}: keeping the scores moved a result")
        before = torch.cat((anchors[:, None], tokens[:, :-1]), 1).flatten()
        inverse = noise[1].repeat_interleave(BLOCK)
        want = (shard(base).double() + embed[before].double() @ drafter.weight.view(torch.bfloat16).double().T) * inverse[:, None]
        off = (kept.double() - want).abs()[inverse > 0].max().item()
        if off > 3e-5 or (kept[inverse <= 0] != 7.0).any():
            errors.append(f"B{requests}: kept scores off by {off}")
        hidden = torch.einsum("rsd,rs->rd", residual.double(), pre.double()).view(requests, BLOCK, HIDDEN)
        want = torch.cat((hidden, embed[anchors].double()[:, None].expand(-1, BLOCK, -1)), 2) @ confidence[0].double()
        if (steady.double() - want).abs().max().item() > 4e-6:
            errors.append(f"B{requests}: steady confidences off")
        digest.update(steady.cpu().numpy().tobytes())
        # A flagged request draws with noise of its own and alone has its scores kept; the others notice nothing.
        flags = (torch.arange(requests, device="cuda") % 2 == 0).long()
        own = torch.where(flags != 0, noise[0] ^ DRAFT_SALT, noise[0]), noise[1], torch.where(flags != 0, noise[2] * 8 - 1, noise[2])
        drafter.draft(shard(base), anchors, plain, **{**given, "noise": own})
        kept.fill_(7.0)
        drafter.draft(shard(base), anchors, tokens, **given, kept=kept, steady=steady, flags=flags)
        if not torch.equal(plain, tokens):
            errors.append(f"B{requests}: a flagged request's noise")
        written = (kept != 7.0).any(1).view(requests, BLOCK)
        if not torch.equal(written, ((flags != 0) & (noise[1] > 0))[:, None].expand(-1, BLOCK)):
            errors.append(f"B{requests}: scores kept of other requests than the flagged ones")
        # Sharper drafts and a bonus on the staged copy's token: the draw and the kept scores are of one law, step by step.
        copies = torch.full((requests + 1, 1 + BLOCK + 3), -1, dtype=torch.int64, device="cuda")
        slots = torch.arange(requests, device="cuda").flip(0)
        drafter.draft(shard(base), anchors, plain, **given, kept=kept, steady=steady, flags=flags, sharpen=1.07)
        tested = [b for b in range(requests) if flags[b] and noise[1][b] > 0]
        # by turns: a copy that follows, one behind an older text, one the drafts leave, one of another text, one that ends after
        # two tokens, one that reaches the table's last column
        for b in range(requests):
            row, kind = copies[slots[b]], tested.index(b) % 6 if b in tested else 0
            row[0] = noise[2][b] + 1 - int(kind == 1)
            at = 1 + (kind == 1)
            row[at:at + BLOCK] = plain[b]
            if kind == 1:
                row[1] = anchors[b]
            if kind == 2:
                row[at + 2] = (plain[b, 2] + SHARD + 5) % vocabulary
            if kind == 3:
                row[0] = noise[2][b]
                row[1] = (anchors[b] + 1) % vocabulary
            if kind == 4:
                row[3:] = -1
            if kind == 5:
                row[0], row[1:5], row[5], row[6:] = noise[2][b] - 4, 0, anchors[b], plain[b, :copies.shape[1] - 6]
        usual = torch.empty_like(tokens)            # what requests that are not tested draw: nothing of the law reaches them
        drafter.draft(shard(base), anchors, usual, **given, kept=kept, steady=steady, flags=flags)
        for bonus in (0.0, 4.0, 60.0):
            kept.fill_(7.0)
            drafter.draft(shard(base), anchors, tokens, **given, kept=kept, steady=steady, flags=flags, sharpen=1.07,
                          slots=slots, copies=copies, bonus=bonus)
            others = torch.tensor([b not in tested for b in range(requests)], device="cuda")
            if not torch.equal(tokens[others], usual[others]):
                errors.append(f"B{requests} bonus {bonus}: the law moved a request that is not tested")
            previous = anchors.clone()
            follows = torch.zeros(requests, dtype=torch.bool)
            for b in range(requests):
                at = int(noise[2][b] - copies[slots[b], 0] + 1)
                follows[b] = at >= 0 and (at == 0 or copies[slots[b], at] == anchors[b])
            for step in range(BLOCK):
                law = base[step::BLOCK].double() + embed[previous].double() @ weight.double().T
                for b in range(requests):
                    if not (flags[b] and noise[1][b] > 0):
                        continue
                    law[b] *= noise[1][b] * 1.07
                    at = int(noise[2][b] - copies[slots[b], 0] + 1)
                    told = int(copies[slots[b], at + 1 + step]) if follows[b] and at + 1 + step < copies.shape[1] else -1
                    if told >= 0:
                        law[b, told] += bonus
                    if (kept[b * BLOCK + step].double() - law[b, first:first + SHARD]).abs().max().item() > 4e-5:
                        errors.append(f"B{requests} bonus {bonus} request {b} step {step}: kept scores of another law")
                    drawn = law[b] + _gumbel(int(noise[0][b] ^ DRAFT_SALT), int(noise[2][b]) * 8 + step, vocabulary)
                    if (drawn.max() - drawn[tokens[b, step]]).item() > 5e-5:
                        errors.append(f"B{requests} bonus {bonus} request {b} step {step}: not the law's draw")
                    if bonus == 60.0 and told >= 0 and int(tokens[b, step]) != told:
                        errors.append(f"B{requests} request {b} step {step}: a sure copy was left")
                    follows[b] &= told == int(tokens[b, step])
                previous = tokens[:, step]
            digest.update(tokens.cpu().numpy().tobytes())

    # Tokens into a wider table's columns (the verify step's ids), equal scores, one finite score, none.
    table = torch.full((2, 7), -1, dtype=torch.int64, device="cuda")
    base, anchors, *_ = inputs(2, 5)
    drafter.draft(shard(base), anchors, table[:, 1:6])
    alone = torch.empty((2, 5), dtype=torch.int64, device="cuda")
    drafter.draft(shard(base), anchors, alone)
    if not torch.equal(table[:, 1:6], alone) or (table[:, [0, 6]] != -1).any():
        errors.append("strided output")
    flat = dt.Tokens(comm, torch.zeros_like(drafter.weight).view(torch.bfloat16), embed, confidence, first)
    base = torch.zeros(BLOCK, vocabulary, device="cuda")
    ties = [vocabulary - 1, 3 * SHARD - 1, SHARD + 17, 207, 1000]
    for step, tie in enumerate(ties):
        base[step, tie:] = 1.0
    base[4] = float("-inf")
    base[4, 5 * SHARD + 3] = -1e30
    one = torch.empty((1, 5), dtype=torch.int64, device="cuda")
    flat.draft(shard(base), anchors[:1], one)
    if one[0].tolist() != [*ties[:4], 5 * SHARD + 3]:
        errors.append(f"equal scores: {one[0].tolist()}")
    flat.draft(shard(torch.full_like(base, float("nan"))), anchors[:1], one)
    if one[0].tolist() != [0] * 5:
        errors.append(f"NaN logits: {one[0].tolist()}")

    # Captured, replayed with new inputs beside a gather on the same communicator.
    live = [inputs(3, 900 + i) for i in range(4)]
    held = [t.clone() for t in (shard(live[0][0]), live[0][1], *live[0][2], live[0][3], live[0][4])]
    out, coll = torch.empty((3, 5), dtype=torch.int64, device="cuda"), Collectives(comm)

    def body():
        scores = drafter.draft(held[0], held[1], out, noise=tuple(held[2:5]), residual=held[5], pre=held[6])
        return scores, coll.gather_rank_major(out[:, 4:].contiguous())

    eager = []
    for base, anchors, noise, residual, pre in live:
        for t, v in zip(held, (shard(base), anchors, *noise, residual, pre)):
            t.copy_(v)
        scores, _ = body()
        eager.append((out.clone(), scores.clone()))
        check("replay reference", out, scores, base, anchors, noise, residual, pre)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scores, last = body()
    wrong = torch.zeros((), dtype=torch.int64, device="cuda")
    for i in range(replays):
        base, anchors, noise, residual, pre = live[i % 4]
        for t, v in zip(held, (shard(base), anchors, *noise, residual, pre)):
            t.copy_(v)
        graph.replay()
        wrong += (out != eager[i % 4][0]).any() | (scores != eager[i % 4][1]).any() | (last != out[None, :, 4:]).any()
    if int(wrong):
        errors.append(f"{int(wrong)} of {replays} replays differ")
    del graph

    if timings:
        report["us"] = {}
        for requests in (1, 2, 4, 6, 8, 12, 16):
            base, anchors, noise, residual, pre = inputs(requests, requests)
            local, keyed = shard(base), noise
            tokens = torch.empty((requests, BLOCK), dtype=torch.int64, device="cuda")
            call = lambda: drafter.draft(local, anchors, tokens, noise=keyed, residual=residual, pre=pre)
            call()
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured):
                call()
            best = []
            for _ in range(5):
                torch.cuda.synchronize()
                begin = time.perf_counter()
                for _ in range(200):
                    captured.replay()
                torch.cuda.synchronize()
                best.append((time.perf_counter() - begin) / 200 * 1e6)
            report["us"][requests] = round(sorted(best)[2], 1)
            del captured
    torch.cuda.synchronize()
    report["digest"] = digest.hexdigest()
    comm.close()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(*(int(v) for v in sys.argv[2:7]))
    else:
        reports = _launch(300, True)
        Path(sys.argv[1]).write_text(json.dumps(reports))
        print("errors:", [e for r in reports for e in r["errors"]])
        for requests, us in reports[0]["us"].items():
            print(f"B{requests}: {us} us")
