"""SM70 layer-primitive parity for the narrowed native-window eager page table."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine
from tensorfold.families.deepseek_v4.cuda.kernels import mu_packed as packed
from tensorfold.families.deepseek_v4.cuda.kernels.kv_pack import I_ROW, ROTOR_ROW, pack_rows
from tensorfold.families.deepseek_v4.cuda.kernels.quant_rope import attention_qdq
from tensorfold.families.deepseek_v4.cuda.rotor_cache import RotorCache
from tensorfold.families.deepseek_v4.cuda.target import BLOCK, Target


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0), reason="needs native SM70 RotorQuant"
)
NATIVE = 1_048_576
WIDTH = NATIVE // BLOCK
FIRST = ((2, 896, 127), (0, 1023, 1), (1, 62, 2), (3, 128, 1))
PEER = ((4, 1024, 2),)
CONTINUED = ((2, 1023, 129), (1, 64, 2))
SHORT_CONTINUED = ((2, 1152, 9), (1, 66, 1))


def page_maps():
    # Reverse physical rows and give the three long grants distinct poison
    # tail pages. The peer owns its own physical frames and history.
    physical = {
        0: list(range(19, 1, -1)), 1: [21, 20],
        2: [*range(39, 21, -1), 43], 3: [42, 41, 40],
        4: list(range(60, 43, -1)),
    }
    poison = {0: 1, 2: 61, 4: 62}
    owned = {
        slot: pages + [poison[slot]] * (WIDTH - len(pages)) if slot in poison else pages
        for slot, pages in physical.items()
    }
    return physical, owned


def assert_disjoint_peer(owned, paused, peer):
    paused_slots = {slot for slot, _, _ in paused}
    peer_slots = {slot for slot, _, _ in peer}
    assert paused_slots.isdisjoint(peer_slots)
    retained = {page for slot in paused_slots for page in owned[slot]}
    assert retained.isdisjoint(page for slot in peer_slots for page in owned[slot])


def planned_steps(owned, device, rotor):
    engine = DS41Engine.__new__(DS41Engine)
    seen = []

    def layer(step, stop, _marks):
        seen.append((step, stop))

    engine.target = SimpleNamespace(device=device, pool=SimpleNamespace(owned=owned), rotor_cache=rotor,
                                    begin=lambda step: step, layers=layer)
    engine.context, engine.slots = NATIVE, 6
    engine.expert_observer = engine.graphs = engine.part = engine.layer_marks = None
    engine.units = 2
    engine._end = lambda state, _rows: state

    def begin(entries, stop=2):
        return engine._step(entries, [1] * sum(count for _, _, count in entries), [], stop=stop)

    assert_disjoint_peer(owned, FIRST, PEER)
    assert begin(FIRST, stop=1) is None
    retained = engine.part[0]
    assert retained.block_table.shape == (4, 16)
    peer = begin(PEER)
    assert peer.block_table.shape == (1, WIDTH) and peer.prefill == []
    assert engine._layers(2) is retained and engine.part is None
    assert [stop for _, stop in seen] == [1, 2, 2]
    assert seen[0][0] is seen[2][0] is retained
    continued = begin(CONTINUED)
    assert continued.block_table.shape == (2, 32)
    assert retained.prefill == [(0, 0, 127, 1022)]
    assert continued.prefill == [(0, 0, 129, 1151)]
    assert retained.decode_index.tolist() == [127, 128, 129, 130]
    assert continued.decode_index.tolist() == [129, 130]
    short = begin(SHORT_CONTINUED)
    assert short.block_table.shape == (2, 32)
    assert short.prefill == [(0, 0, 9, 1160)] and short.decode_index.tolist() == [9]
    return retained, peer, continued, short


def old_table(owned, entries, device):
    # The pre-change eager path padded each request to the largest owned list.
    width = max(len(owned[slot]) for slot, _, _ in entries)
    return torch.tensor([owned[slot] + [0] * (width - len(owned[slot])) for slot, _, _ in entries],
                        dtype=torch.int32, device=device)


def warm_history(cache, ring, physical, rotor, layout, layer, device, generator):
    histories = ((0, 1023), (1, 62), (2, 896), (4, 1024))
    counts = [count for _, count in histories]
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    positions = torch.cat([torch.arange(count, device=device) for count in counts])
    req = torch.repeat_interleave(torch.arange(len(histories), dtype=torch.int32, device=device),
                                  torch.tensor(counts, device=device))
    qsl = torch.tensor(offsets, dtype=torch.int32, device=device)
    slots = torch.tensor([slot for slot, _ in histories], dtype=torch.int32, device=device)
    table = old_table(physical, [(slot, 0, count) for slot, count in histories], device)
    valid = torch.ones_like(positions, dtype=torch.bool)
    data = torch.randn((positions.numel(), 512), device=device, dtype=torch.float16, generator=generator) * 0.30
    wire = rotor.pack(data, valid, layer)
    for compressed, rows in ((True, wire), (False, data[:, :128])):
        packed.insert_rows(cache, rows, positions, valid, req, table, layout=layout, layer=layer,
                           compressed=compressed)
    packed.insert_ring(ring, wire, positions, valid, req, qsl, slots)


def expected_writes(cache, ring, step, physical, compressed, index_rows, window, layout, layer):
    expected_cache, expected_ring = cache.clone(), ring.clone()
    ratio, _, latent, index = layout.regions[layer]
    slots, positions, requests, active = (value.tolist() for value in
                                          (step.req_slot, step.positions, step.token_req, step.valid))
    keys = pack_rows(index_rows, False)
    for row, (position, request, valid) in enumerate(zip(positions, requests, active, strict=True)):
        if not valid:
            continue
        slot = slots[request]
        if position > positions[step.qsl_cpu[request + 1] - 1] - packed.RING:
            expected_ring[slot, position % packed.RING].copy_(window[row])
        if (position + 1) % ratio == 0:
            page = physical[slot][position // BLOCK]
            offset = (position % BLOCK) // ratio
            zone = latent + offset * ROTOR_ROW
            expected_cache[page, zone:zone + ROTOR_ROW].copy_(compressed[row])
            zone = index + offset * I_ROW
            expected_cache[page, zone:zone + I_ROW].copy_(keys[row])
    return expected_cache, expected_ring


def assert_ordered_selection(selected, valid):
    assert torch.all(selected >= -1)
    assert torch.all(selected[~valid] == -1)
    live = selected >= 0
    assert torch.all(~live[:, 1:] | (live[:, :-1] & (selected[:, 1:] > selected[:, :-1])))


def assert_live_output(output, valid):
    assert torch.isfinite(output).all() and torch.all(output[~valid] == 0)
    assert torch.all(torch.count_nonzero(output[valid].flatten(1), dim=1) > 0)


def assert_single_key_response(blank, changed):
    assert torch.isfinite(changed).all()
    assert torch.count_nonzero(blank) == 0 and torch.count_nonzero(changed[0]) > 0
    assert torch.equal(blank[1:].view(torch.int16), changed[1:].view(torch.int16))


@pytest.mark.parametrize("ratio,layer", [(1, 20), (2, 2)])
def test_native_eager_page_extent_keeps_packed_history_and_attention_exact(ratio, layer):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(441 + ratio)

    def normal(*shape):
        return torch.randn(shape, device=device, dtype=torch.float16, generator=gen) * 0.25

    physical, owned = page_maps()
    rotor = RotorCache(device)
    layout = packed.PackedLayout({layer:ratio}, BLOCK, rotorquant=True)
    cache = torch.full((63, layout.page_bytes), 0xFF, dtype=torch.uint8, device=device)
    ring = torch.full((6, packed.RING, ROTOR_ROW), 0xFF, dtype=torch.uint8, device=device)
    warm_history(cache, ring, physical, rotor, layout, layer, device, gen)
    reference, candidate = [cache.clone(), ring.clone()], [cache.clone(), ring.clone()]
    steps = planned_steps(owned, device, rotor)
    marker = rotor.pack(torch.full((1, 512), 0.5, dtype=torch.float16, device=device),
                        torch.ones(1, dtype=torch.bool, device=device), layer)[0]

    def execute(pair, step, width, query, q_index, weights, compact, index_rows, window, sink):
        pages, history = pair
        table = step.block_table
        for compressed, values in ((True, compact), (False, index_rows)):
            packed.insert_rows(pages, values, step.positions, step.valid, step.token_req, table,
                               layout=layout, layer=layer, compressed=compressed)

        # One actual local index shard. An identity one-member gather still
        # runs the real row-split packing and selection for the 129-row chunk.
        selected = packed.select_positions(
            q_index, weights, step.positions, step, pages, table, layout=layout, source=layer, ratio=ratio,
            width=NATIVE // ratio, all_reduce=lambda scores: scores, score_dtype=torch.float32,
            row_split=(0, 1, lambda send, recv: recv[0].copy_(send))
        )
        legal = (step.positions + 1) // ratio
        assert torch.equal((selected >= 0).sum(1), torch.where(step.valid, legal.clamp(max=512), 0))
        assert torch.all((selected < legal[:, None]) | ~step.valid[:, None])

        assert_ordered_selection(selected, step.valid)
        target = SimpleNamespace(rotor_cache=rotor)

        def attend(topk, q=query, r=history, w=window, s=sink):
            return Target._attend(target, q, step, r, w, s, cache=pages, block_table=table,
                                  layout=layout, layer=layer, topk=topk)

        # Probe the first omitted logical column independently of the index
        # selector. A future ID must have the same effect as a pad ID.
        output = attend(selected)
        assert_live_output(output, step.valid)
        ids = selected.clone()
        ids[:, -1] = -1
        padded = attend(ids)
        ids[:, -1] = width * (BLOCK // ratio)
        masked = attend(ids)
        assert torch.equal(padded.view(torch.int16), masked.view(torch.int16))

        # Activate one known historical compressed key for row zero and
        # neutralize window values/scores. Alter that physical row only.
        probe_ids = torch.full_like(selected, -1)
        probe_ids[0, 0] = 0
        zero = tuple(torch.zeros_like(value) for value in (query, history, window, sink))
        page = physical[int(step.req_slot[0])][0]
        offset = layout.regions[layer][2]
        row = pages[page, offset:offset + ROTOR_ROW]
        saved = row.clone()
        try:
            row.zero_()
            blank = attend(probe_ids, *zero)
            row.copy_(marker)
            changed = attend(probe_ids, *zero)
        finally:
            row.copy_(saved)
        assert_single_key_response(blank, changed)
        packed.insert_ring(history, window, step.positions, step.valid, step.token_req, step.qsl, step.req_slot)
        return selected, output, changed

    for epoch, (entries, step) in enumerate(zip((FIRST, PEER, CONTINUED, SHORT_CONTINUED), steps, strict=True)):
        full_table = old_table(owned, entries, device)
        width = step.block_table.shape[1]
        assert torch.equal(step.block_table, full_table[:, :width])
        if epoch == 0:
            # Production eager positions are valid. Add a deliberate dead row
            # beyond the compact pitch in its own request, so its impossible
            # position cannot shift the valid peers' contiguous ring writes.
            positions, valid = step.positions.clone(), step.valid.clone()
            positions[-1], valid[-1] = 1025, False
            step = replace(step, positions=positions, valid=valid)
        full = replace(step, block_table=full_table)
        tokens = step.ids.numel()
        query = rotor.rotate(normal(tokens, 8, 512), step.valid, layer)
        q_index = attention_qdq(normal(tokens * 4, 128), fp4=True, group=32).view(tokens, 4, 128)
        i_rows = normal(tokens, 128)
        window = rotor.pack(normal(tokens, 512), step.valid, layer)
        compact = rotor.pack(normal(tokens, 512), step.valid, layer)
        weights = normal(tokens, 4)
        sink = normal(8).float()
        want_cache, want_ring = expected_writes(*reference, step, physical, compact, i_rows, window, layout, layer)
        lhs = execute(reference, full, width, query, q_index, weights, compact, i_rows, window, sink)
        rhs = execute(candidate, step, width, query, q_index, weights, compact, i_rows, window, sink)
        assert torch.equal(lhs[0], rhs[0])
        assert all(torch.equal(left.view(torch.int16), right.view(torch.int16))
                   for left, right in zip(lhs[1:], rhs[1:], strict=True))
        for pages, history in (reference, candidate):
            assert torch.equal(pages, want_cache)
            assert torch.equal(history, want_ring)
            assert torch.all(pages[[0, 1, 61, 62]] == 0xFF) and torch.all(history[-1] == 0xFF)
            assert torch.all(pages[physical[3]] == 0xFF) and torch.all(history[3] == 0xFF)
    assert rotor.status.tolist() == [0, -2]
