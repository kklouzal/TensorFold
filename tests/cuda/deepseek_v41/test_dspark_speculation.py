"""DeepSeek-V4.1 DSpark verify state (one SM70 GPU): a verify forward's snapshot + commit(count) leaves
exactly the state a forward of only the first ``count`` rows commits (Engram history, C2 partials, window rings), and
the TP8 Markov greedy merge equals the full-vocabulary argmax (the vendored patch-85 state kernels do not run under
the Triton interpreter)."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
DEV = "cuda"


def _step(requests, slots_total, ids_of):
    """requests [(slot, start, count)] -> a Step-like namespace."""
    positions, token_req, qsl, ids = [], [], [0], []
    for r, (slot, start, count) in enumerate(requests):
        positions += list(range(start, start + count))
        token_req += [r] * count
        ids += [ids_of(slot, p) for p in range(start, start + count)]
        qsl.append(qsl[-1] + count)
    t = lambda v, dt: torch.tensor(v, dtype=dt, device=DEV)            # noqa: E731
    return SimpleNamespace(ids=t(ids, torch.long), positions=t(positions, torch.long),
                           valid=torch.ones(len(ids), dtype=torch.bool, device=DEV), token_req=t(token_req, torch.int32),
                           qsl=t(qsl, torch.int32), num_reqs=len(requests),
                           req_slot=t([s for s, _, _ in requests] + [slots_total] * 8, torch.int32))


def _states(slots):
    from tensorfold.families.deepseek_v4.cuda.kernels import mu_state
    gen = torch.Generator().manual_seed(5)
    vocab = 512
    token_map = torch.randint(0, 400, (vocab,), generator=gen).to(DEV)
    primes = torch.randint(1000, 5000, (2, 24), generator=gen).to(DEV)
    offsets = torch.randint(0, 100, (2, 24), generator=gen).to(DEV)
    mult = torch.randint(1, 50, (2, 4), generator=gen).to(DEV)
    hs = mu_state.MuEngramHashState(token_map, primes, offsets, mult, slots=slots, pad_token_id=2, max_tokens=512,
                                    max_context=16384)
    c2 = {3: mu_state.MuC2State(torch.rand(512, generator=gen).to(DEV) + 0.5, slots=slots)}
    return hs, c2


def _forward(hs, c2, rings, step, spec, values, scores):
    """The Target's per-slot state writes of one forward (hash, C2, ring insert), committed or snapshotted."""
    from tensorfold.families.deepseek_v4.cuda.kernels import mu_packed as pk
    hs(step.ids, step.positions, step.valid, step.token_req, step.qsl, step.req_slot)
    if spec is not None:
        spec.snapshot_hash(step)
    else:
        hs.commit_all(step.ids, step.positions, step.valid, step.qsl, step.req_slot, step.num_reqs, step.token_req)
    for layer, state in c2.items():
        state(values, scores, step.positions, step.token_req, step.qsl, step.req_slot)
        if spec is not None:
            spec.snapshot_c2(layer, values, scores, step)
        else:
            state.commit_all(values, scores, step.positions, step.qsl, step.req_slot, step.num_reqs, step.token_req)
    window = (step.positions.float()[:, None] + torch.arange(512, device=DEV) / 1024).half()
    for layer in range(rings.shape[0]):
        if spec is not None:
            spec.backup_ring(layer, step)
        pk.insert_ring(rings[layer], window + layer, step.positions, step.valid, step.token_req, step.qsl,
                       step.req_slot)


def test_verify_commit_equals_short_forward():
    from tensorfold.families.deepseek_v4.cuda.speculation import Speculation
    slots, layers = 3, 2
    ids_of = lambda slot, p: (p * 7 + slot * 13) % 500 + 3                    # noqa: E731
    results = []
    for mode in ("spec", "short"):
        hs, c2 = _states(slots)
        rings = torch.zeros(layers, slots + 1, 128, 512, dtype=torch.float16, device=DEV)
        target = SimpleNamespace(hash_state=hs, c2=c2)
        spec = Speculation(target, rings)
        gen = torch.Generator().manual_seed(9)
        # a prompt of 200 rows per slot (committed), then a verify block of 6 rows at 200..205 on slots 0 and 2
        prompt = _step([(0, 0, 200), (2, 0, 197)], slots, ids_of)
        v = torch.randn(prompt.positions.shape[0], 512, generator=gen).to(DEV)
        _forward(hs, c2, rings, prompt, None, v, v * 0.5)
        counts = [3, 6]
        verify = [(0, 200, 6), (2, 197, 6)]
        v = torch.randn(12, 512, generator=gen).to(DEV)
        if mode == "spec":
            step = _step(verify, slots, ids_of)
            _forward(hs, c2, rings, step, spec, v, v * 0.5)
            spec.commit(torch.tensor([0, 2], dtype=torch.int32, device=DEV),
                        torch.tensor(counts, dtype=torch.int64, device=DEV))
        else:                                   # only the kept rows, committed
            keep = torch.cat([torch.arange(0, 3), torch.arange(6, 12)]).to(DEV)
            step = _step([(0, 200, 3), (2, 197, 6)], slots, ids_of)
            _forward(hs, c2, rings, step, None, v[keep], v[keep] * 0.5)
        results.append((hs.history.clone(), {k: (s.partial.clone(), s.committed.clone()) for k, s in c2.items()},
                        rings.clone(), int(hs.err), [int(s.err) for s in c2.values()]))
    (h1, c1, r1, e1, f1), (h2, c2_, r2, e2, f2) = results
    assert e1 == e2 == 0 and f1 == f2 == [0]
    assert torch.equal(h1, h2)
    for k in c1:
        assert torch.equal(c1[k][0], c2_[k][0]) and torch.equal(c1[k][1], c2_[k][1])
    assert torch.equal(r1, r2)


def test_commit_without_pending_is_a_no_op():
    from tensorfold.families.deepseek_v4.cuda.speculation import Speculation
    hs, c2 = _states(2)
    rings = torch.zeros(1, 3, 128, 512, dtype=torch.float16, device=DEV)
    spec = Speculation(SimpleNamespace(hash_state=hs, c2=c2), rings)
    before = (hs.history.clone(), rings.clone())
    spec.commit(torch.tensor([0, 1], dtype=torch.int32, device=DEV), torch.tensor([-1, -1], device=DEV))
    assert torch.equal(hs.history, before[0]) and torch.equal(rings, before[1]) and int(hs.err) == 0


def test_sharded_markov_merge_is_the_full_argmax():
    from tensorfold.families.deepseek_v4.cuda.dspark_markov import ShardedMarkov
    gen = torch.Generator().manual_seed(1)
    vocab, rank, world, b = 1024, 256, 8, 3
    weight = (torch.randn(vocab, rank, generator=gen) * 0.05).bfloat16().to(DEV)
    embed = torch.randn(vocab, rank, generator=gen).bfloat16().to(DEV)
    logits = torch.randn(b, vocab, generator=gen).to(DEV)
    logits[1, 5] = logits[1, 900] = 50.0                       # an exact tie across shards: lowest index wins
    weight[5] = weight[900] = 0
    prev = torch.tensor([3, 4, 1000], device=DEV)
    part = vocab // world
    packets = [ShardedMarkov(weight[k * part:(k + 1) * part], embed, k * part, None, 1)
               .local_packet(logits[:, k * part:(k + 1) * part].contiguous(), prev) for k in range(world)]
    merged = ShardedMarkov.merge(torch.cat(packets, -1), world)
    bias = embed[prev].float() @ weight.float().t()
    want = (logits + bias).argmax(-1)
    assert merged.tolist() == want.tolist()
    assert merged[1].item() == 5
