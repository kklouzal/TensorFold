"""Native DSpark verify snapshots versus the independently committed short forward."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0), reason="SM70 required")
DEVICE = "cuda"


def _step(requests, slots_total, *, masked=()):
    """requests [(slot, start, count)] → one request-ordered native step."""
    from tensorfold.families.deepseek_v4.cuda.target import Step

    positions, token_req, qsl, ids = [], [], [0], []
    for request, (slot, start, count) in enumerate(requests):
        positions.extend(range(start, start + count))
        token_req.extend([request] * count)
        ids.extend((p * 7 + slot * 13) % 500 + 3 for p in range(start, start + count))
        qsl.append(qsl[-1] + count)

    def tensor(values, dtype):
        return torch.tensor(values, dtype=dtype, device=DEVICE)

    live = torch.ones(len(ids), dtype=torch.bool, device=DEVICE)
    if masked:
        live[list(masked)] = False
    req_slot = tensor([slot for slot, _, _ in requests] + [slots_total] * 8, torch.int32)
    return Step(ids=tensor(ids, torch.long), positions=tensor(positions, torch.long), valid=live,
                token_req=tensor(token_req, torch.int32), qsl=tensor(qsl, torch.int32), qsl_cpu=qsl,
                num_reqs=len(requests), req_slot=req_slot,
                block_table=torch.full((len(requests), 1), -1, dtype=torch.int32, device=DEVICE),
                prefill=[], decode_index=None)


def _target(slots, layers, rotorquant, *, pages=1):
    from tensorfold.families.deepseek_v4.cuda.kernels import mu_state
    from tensorfold.families.deepseek_v4.cuda.kernels.mu_packed import PackedLayout
    from tensorfold.families.deepseek_v4.cuda.rotor_cache import RotorCache
    from tensorfold.families.deepseek_v4.cuda.target import Pool

    generator = torch.Generator().manual_seed(5)
    token_map = torch.randint(0, 400, (512,), generator=generator).to(DEVICE)
    primes = torch.randint(1000, 5000, (2, 24), generator=generator).to(DEVICE)
    offsets = torch.randint(0, 100, (2, 24), generator=generator).to(DEVICE)
    multipliers = torch.randint(1, 50, (2, 4), generator=generator).to(DEVICE)
    hs = mu_state.MuEngramHashState(token_map, primes, offsets, multipliers, slots=slots, pad_token_id=2,
                                   max_tokens=512, max_context=16_384)
    c2 = {3: mu_state.MuC2State(torch.rand(512, generator=generator).to(DEVICE) + 0.5, slots=slots)}
    layout = PackedLayout({3: 2}, 64, rotorquant=rotorquant)
    pool = Pool(SimpleNamespace(layers=layers), pages, slots + 1, DEVICE, layout=layout)
    rotor = RotorCache(DEVICE) if rotorquant else None
    return SimpleNamespace(hash_state=hs, c2=c2, pool=pool, rotor=rotor)


def _forward(target, step, values, scores, spec=None):
    """Use the production Engram, C2, H64 encoder and window insertion kernels."""
    from tensorfold.families.deepseek_v4.cuda.kernels import mu_packed

    hs = target.hash_state
    hs(step.ids, step.positions, step.valid, step.token_req, step.qsl, step.req_slot)
    if spec is not None:
        spec.snapshot_hash(step)
    else:
        hs.commit_all(step.ids, step.positions, step.valid, step.qsl, step.req_slot, step.num_reqs, step.token_req)
    for layer, state in target.c2.items():
        state(values, scores, step.positions, step.token_req, step.qsl, step.req_slot)
        if spec is not None:
            spec.snapshot_c2(layer, values, scores, step)
        else:
            state.commit_all(values, scores, step.positions, step.qsl, step.req_slot, step.num_reqs, step.token_req)
    column = torch.arange(512, device=DEVICE) / 512 - 0.5
    amplitude = 0.25 + step.positions.float()[:, None] / 64
    for layer, ring in enumerate(target.pool.rings):
        raw = ((amplitude + layer / 8) * column[None, :]).half()
        window = target.rotor.pack(raw, step.valid, layer) if target.rotor is not None else raw
        if spec is not None:
            spec.backup_ring(layer, step)
        mu_packed.insert_ring(ring, window, step.positions, step.valid, step.token_req, step.qsl, step.req_slot)


def _committed(target):
    history = target.hash_state.history.clone()
    c2 = tuple(t.clone() for state in target.c2.values() for t in (state.partial, state.committed))
    rings = tuple(ring.view(torch.uint8).clone() for ring in target.pool.rings)
    return history, *c2, *rings


def _assert_exact(first, second):
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_prepared_d7_tape_reuses_one_four_row_graph_after_fenced_commit():
    from tensorfold.families.deepseek_v4.cuda.dspark_graph import FixedVerifyOwner, SpecShape, VerifyEntry
    from tensorfold.families.deepseek_v4.cuda.graphs import SlotPages
    from tensorfold.families.deepseek_v4.cuda.speculation import Speculation

    target, reference = (_target(2, 2, True, pages=3) for _ in range(2))
    target.device, target.index_context, target.units = torch.device(DEVICE, 0), 16_384, 1
    target.g = SimpleNamespace(hidden=1, head_dim=512)
    target.begin = lambda step: step
    target.end = lambda step, _: torch.stack((step.ids, step.positions), 1).float()
    pages = SlotPages(3, 3, target.device)
    pages.set(0, target.pool.attach(0, 135))
    spec = Speculation(target)

    def forward(model, step, transaction):
        values = (step.ids.float()[:, None] / 256).expand(-1, 512).contiguous()
        _forward(model, step, values, values * 0.5, transaction)

    def layer(step, stop, rows, out):
        forward(target, step, spec)
        out.zero_()

    def unreachable(*args, **kwargs):
        raise AssertionError("the prepared verifier ran the learned drafter again")

    target.layers_with_draft_taps = layer
    head = SimpleNamespace(block_size=7, draft=unreachable, insert_context=lambda *args, **kwargs: None,
                           ring=torch.empty((3, 3, 256, 512), dtype=torch.float16, device=target.device))
    engine = SimpleNamespace(target=target, world=8, rank=0, streams=2, slots=3, context=16_384, slot_pages=pages,
                             geometry=SimpleNamespace(bos=1, vocab=512),
                             comm=SimpleNamespace(all_gather=lambda packet, out: out.copy_(packet[None])))
    owner = FixedVerifyOwner(SpecShape(engine, head, spec, 1, 3, engine.context, prepared_tape=True))
    for model in (target, reference):
        forward(model, _step([(0, 0, 127)], 2), None)
    owner.capture()
    _assert_exact(_committed(target), _committed(reference))
    shape = owner.shape
    graph = shape.graph

    first = (VerifyEntry(0, 127, 21, proposals=(24, 31, 80)),)
    second = (VerifyEntry(0, 131, 95, proposals=(96, 71, 8)),)
    for proposals in (None, (24, 31), (24, True, 80), (24, 31, 512)):
        with pytest.raises(ValueError, match="prepared tape"):
            owner.verify_batch(0, (VerifyEntry(0, 127, 21, proposals=proposals),))
    standard = SpecShape(engine, head, spec, 1, 3, engine.context, use_prepared_embedding=True)
    with pytest.raises(ValueError, match="explicit proposals"):
        standard.run(first)
    assert owner.pending is None and owner.next_sequence == 0
    _assert_exact(_committed(target), _committed(reference))

    before = owner.verify_batch(0, first)
    assert before.drafts.tolist() == [[24, 31, 80]]
    assert before.local_logits.int().tolist() == [[21, 127], [24, 128], [31, 129], [80, 130]]
    with pytest.raises(ValueError, match="verify sequence"):
        owner.verify_batch(1, second)
    with pytest.raises(ValueError, match="pending slots"):
        owner.commit_batch(0, ((1, 4),))
    owner.commit_batch(0, ((0, 4),))
    prefix = _step([(0, 127, 4)], 2)
    prefix.ids.copy_(torch.tensor([21, 24, 31, 80], device=DEVICE))
    forward(reference, prefix, None)
    _assert_exact(_committed(target), _committed(reference))

    for sequence, keep in ((1, 0), (2, 3)):
        tail = owner.verify_batch(sequence, second)
        assert shape.graph is graph and tail.local_logits.data_ptr() == before.local_logits.data_ptr()
        assert tail.drafts.tolist() == [[96, 71, 8]]
        assert tail.local_logits.int().tolist() == [[95, 131], [96, 132], [71, 133], [8, 134]]
        owner.commit_batch(sequence, ((0, keep),))
        if keep:
            kept = _step([(0, 131, keep)], 2)
            kept.ids.copy_(torch.tensor([95, 96, 71], device=DEVICE))
            forward(reference, kept, None)
        _assert_exact(_committed(target), _committed(reference))
    assert owner.pending is None and owner.next_sequence == 3


@pytest.mark.parametrize("rotorquant", [False, True], ids=["fp16", "h64"])
@pytest.mark.parametrize("rows", [6, 8])
def test_verify_commit_equals_short_forward_with_wrapping_and_cancel(rotorquant, rows):
    from tensorfold.families.deepseek_v4.cuda.speculation import Speculation

    slots, layers = 3, 2
    speculative = _target(slots, layers, rotorquant)
    reference = _target(slots, layers, rotorquant)
    spec = Speculation(speculative)
    rings = speculative.pool.rings
    payload = (spec.cand_n, spec.history, spec._addresses, spec._backup, spec._saved, *spec.partials, *spec.positions)
    row_bytes = 272 if rotorquant else 1024
    assert spec.nbytes == Speculation.state_bytes(slots, layers, 1, row_bytes)
    assert spec.nbytes == sum(tensor.nbytes for tensor in payload)
    assert tuple(view.data_ptr() for view in spec._rings) == tuple(ring.data_ptr() for ring in rings)

    generator = torch.Generator().manual_seed(9)
    prompt = _step([(0, 0, 127), (1, 0, 128), (2, 0, 255)], slots)
    values = torch.randn(len(prompt.ids), 512, generator=generator).to(DEVICE)
    for target in (speculative, reference):
        _forward(target, prompt, values, values * 0.5)
    verify = _step([(0, 127, rows), (1, 128, rows), (2, 255, rows), (slots, 0, rows)], slots, masked=(rows - 1,))
    values = torch.randn(len(verify.ids), 512, generator=generator).to(DEVICE)
    _forward(speculative, verify, values, values * 0.5, spec)
    short = _step([(0, 127, 3), (1, 128, rows)], slots)
    keep = torch.tensor([0, 1, 2, *range(rows, 2 * rows)], device=DEVICE)
    accepted = values[keep]
    _forward(reference, short, accepted, accepted * 0.5)

    # Compile the exact commit shape with no live commits, then replay with accepted, rejected and padded slots.
    req_slots = torch.arange(slots + 1, device=DEVICE, dtype=torch.int32)
    counts = torch.full((slots + 1,), -1, device=DEVICE, dtype=torch.int64)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        spec.commit(req_slots, counts)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        spec.commit(req_slots, counts)
    counts.copy_(torch.tensor([3, rows, 0, 0], device=DEVICE, dtype=torch.int64))
    graph.replay()
    _assert_exact(_committed(speculative), _committed(reference))
    assert int(speculative.hash_state.err) == 0 and int(speculative.c2[3].err) == 0
    if rotorquant:
        assert torch.count_nonzero(rings[0][0, 127, 256:]).item() > 0
    # This continuation consumes the accepted C2 partial, including the cancelled slot's earlier partial.
    resumed = _step([(0, 130, 2), (1, 128 + rows, 2), (2, 255, 2)], slots)
    values = torch.randn(len(resumed.ids), 512, generator=generator).to(DEVICE)
    for target in (speculative, reference):
        _forward(target, resumed, values, values * 0.5)
    _assert_exact(_committed(speculative), _committed(reference))
    assert int(speculative.hash_state.err) == 0 and int(speculative.c2[3].err) == 0


def test_commit_rejects_missing_and_out_of_range_counts_without_mutation():
    from tensorfold.families.deepseek_v4.cuda.kernels.mu_state import ERR_CONTINUE
    from tensorfold.families.deepseek_v4.cuda.speculation import Speculation

    target = _target(2, 2, True)
    spec = Speculation(target)
    counts = torch.full((2,), -1, dtype=torch.int64, device=DEVICE)
    slots = torch.arange(2, device=DEVICE, dtype=torch.int32)
    before = _committed(target)
    spec.commit(slots, counts)
    _assert_exact(_committed(target), before)
    assert int(target.hash_state.err) == 0 and int(target.c2[3].err) == 0
    verify = _step([(0, 0, 4)], 2)
    values = torch.full((4, 512), 0.125, device=DEVICE)
    _forward(target, verify, values, values, spec)

    # Slot zero has four candidates. Slot one has never run a verify forward.
    before = _committed(target)
    counts[0] = torch.iinfo(torch.int64).max
    counts[1] = 0
    spec.commit(slots, counts)
    _assert_exact(_committed(target), before)
    assert int(target.hash_state.err) == ERR_CONTINUE and int(target.c2[3].err) == ERR_CONTINUE


def test_captured_target_verify_uses_snapshots_before_h64_writes():
    from tensorfold.families.deepseek_v4.cuda.speculation import Speculation
    from tensorfold.families.deepseek_v4.cuda.target import Target

    slots, layers = 2, 2
    target = Target.__new__(Target)
    target.__dict__.update(vars(_target(slots, layers, True)))
    target.rotor_cache = target.rotor
    target.slots = slots + 1
    target.g = SimpleNamespace(hc=4, eps=1e-6)
    target.w = SimpleNamespace(layers=tuple(range(layers)))
    target.engram_trace = None
    target.c = SimpleNamespace(sum=lambda x: x)
    target._norm = lambda x, _: x
    target._linear = lambda x, weight: x if weight is None else weight(x)
    target._attend = lambda query, *_args, **_kwargs: torch.zeros_like(query)
    target.embed = lambda ids: torch.zeros((ids.numel(), 512), device=ids.device, dtype=torch.float16)
    target.end = lambda state, _: state["hashes"]
    reference = _target(slots, layers, True)
    generator = torch.Generator().manual_seed(19)
    prompt = _step([(0, 0, 127), (1, 0, 128)], slots)
    values = torch.randn(len(prompt.ids), 512, generator=generator).to(DEVICE)
    for model in (target, reference):
        _forward(model, prompt, values, values * 0.5)
    original = _committed(target)

    step = _step([(0, 127, 4), (1, 128, 4), (slots, 0, 4)], slots)
    step.ids[-4:] = 700  # Out of the synthetic hash vocabulary. The graph scratch request must be masked.
    step.spec = Speculation(target)
    req_slot = step.req_slot.clone()
    step.req_slot.fill_(slots)
    values = torch.randn(len(step.ids), 512, generator=generator).to(DEVICE)
    rope = torch.zeros(135, 64, device=DEVICE, dtype=torch.float32)
    rope[:, :32] = 1  # Identity RoPE keeps the independent short-forward window operands.
    column = torch.arange(512, device=DEVICE) / 512 - 0.5
    amplitude = 0.25 + step.positions.float()[:, None] / 64
    comp = SimpleNamespace(index=3, ratio=2, comp_wkv=None, comp_wgate=lambda x: x * 0.5)

    def layers_with_fixture_projections(state, _stop):
        batch = state["step"]
        assert batch is not step and batch.valid is state["shared"]["rotor_valid"]
        torch._assert_async((~batch.valid[-4:]).all(), "verify reader did not mask a scratch request")
        target._compress(comp, values, batch)
        for index in range(layers):
            raw = ((amplitude + index / 8) * column[None, :]).half()
            raw[-4:] = float("nan")  # A masked scratch row cannot trip the H64 codec.
            layer = SimpleNamespace(index=index, ratio=0, qa_kv=lambda x: (x, x), q_norm=None, kv_norm=None,
                                    wq_b=None, wo_a=None, wo_b=None, sink=None)
            target.attention(layer, raw, batch, rope, state["shared"])

    target.layers = layers_with_fixture_projections
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        target.forward(step, None)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        target.forward(step, None)
    _assert_exact(_committed(target), original)
    step.req_slot.copy_(req_slot)
    graph.replay()
    proposed = _committed(target)
    assert step.valid.all()  # The graph still owns the original staging mask.
    _assert_exact(proposed[:3], original[:3])
    for before, after in zip(original[3:], proposed[3:], strict=True):
        assert not torch.equal(before[0], after[0])
        assert torch.equal(before[slots], after[slots])

    counts = torch.tensor([2, 0, -1], dtype=torch.int64, device=DEVICE)
    step.spec.commit(step.req_slot[:3], counts)
    short = _step([(0, 127, 2)], slots)
    _forward(reference, short, values[:2], values[:2] * 0.5)
    _assert_exact(_committed(target), _committed(reference))
    assert int(target.hash_state.err) == int(target.c2[3].err) == 0
    assert target.rotor_cache.status.tolist() == [0, -2]
