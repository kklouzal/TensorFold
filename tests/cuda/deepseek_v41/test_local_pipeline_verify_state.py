"""Host typed-address and intervention bounds for the private PP2 diagnostic."""

from types import SimpleNamespace

import pytest
import torch

import local_pipeline_verify_state as state


def layout(layer=2, ratio=2):
    rows = 64 // ratio
    return SimpleNamespace(block_size=64, rotorquant=True, compressed_row_bytes=272,
                           page_bytes=rows * 340, regions={layer: (ratio, rows, 0, rows * 272)})


def fake_target():
    p = layout()
    g = SimpleNamespace(pages=6, layout=p, owned={0: [2, 4, 1], 1: [5, 0, 3]},
                        cache=torch.zeros((6, p.page_bytes), dtype=torch.uint8))
    return SimpleNamespace(pool=g, slots=3, w=SimpleNamespace(stage=SimpleNamespace(layer_ids=range(2, 3))))


def test_typed_causal_frontiers_have_exact_independent_addresses():
    p = layout()
    rows = {key: (width, spans) for key, width, spans in
            state.addresses(p, {0: [2, 4, 1], 1: [5, 0, 3]}, 6, (127, 127), (132, 127))}
    assert rows == {("latent", 2, 0): (272, ((4, 31 * 272, 1), (1, 0, 2))),
                    ("index", 2, 0): (68, ((4, 32 * 272 + 31 * 68, 1), (1, 32 * 272, 2)))}
    ratio_one = layout(20, 1)
    assert list(state.addresses(ratio_one, {0: [2, 4, 1], 1: [5, 0, 3]}, 6, (132, 127), (133, 133)))[0] == (
        ("latent", 20, 0), 272, ((1, 4 * 272, 1),))
    with pytest.raises(ValueError, match="unique"):
        list(state.addresses(p, {0: [2, 4, 1], 1: [5, 2, 3]}, 6, (0, 0), (132, 127)))


def test_dead_payload_uses_valid_same_plane_rows_without_touching_live():
    target = fake_target()
    target.pool.cache[2, :272] = 17
    target.pool.cache[2, 32 * 272:32 * 272 + 68] = 23
    target.pool.cache[5, :272] = 19
    target.pool.cache[5, 32 * 272:32 * 272 + 68] = 29
    live = state.cache_rows(target, (0, 0), (132, 127))
    changed = state.change_dead(target, (132, 127), (133, 133), live)
    assert len(changed["replacement"]) == 2  # slot 1 only, no new compressed row for position 132 in slot 0
    assert {x["plane"] for x in changed["replacement"]} == {"latent", "index"}
    assert all(item["slot"] == 1 for item in changed["replacement"])
    assert state.equal_rows(live, state.cache_rows(target, (0, 0), (132, 127)))
    assert not target.pool.cache[4].any()


def test_ring_projection_reconstructs_rejected_wrap_from_independent_prefix():
    target = fake_target()
    ring = torch.zeros((3, 128, 272), dtype=torch.uint8)
    target.pool.rings = [None, None, ring]
    for slot in range(2):
        for pos in range(127):
            ring[slot, pos].fill_(pos)
    oldest = state.ring_rows(target, (127, 127))
    for slot in range(2):
        for pos in range(127, 133):
            ring[slot, pos % 128].fill_(pos - slot)
    rows = state.ring_rows(target, (132, 127), prefix=oldest, prefix_cut=127)
    assert rows[("ring", 2, 0)][:, 0].tolist() == list(range(5, 132))
    assert rows[("ring", 2, 1)][:, 0].tolist() == list(range(127))


def test_foreign_typed_plane_fails_before_writing_any_bytes():
    target = fake_target()
    good = state.cache_rows(target, (0, 0), (132, 127))
    bad = {key: torch.full_like(value, 9) for key, value in good.items()}
    bad["index", 2, 1] = bad["index", 2, 1][:2]
    with pytest.raises(ValueError, match="typed stage/slot footprint"):
        state.cache_rows(target, (0, 0), (132, 127), bad)
    assert not target.pool.cache.any()


def test_first_difference_uses_absolute_historical_ring_row():
    key = "ring", 2, 0
    old = bytes(127 * 272)
    changed = bytearray(old)
    changed[2 * 272 + 11] = 4
    changed[2 * 272 + 12] = 8
    assert state.differing_groups({key: old}, {key: changed}, {key: (127, 272)}, (132,)) == [
        {"plane": "ring", "source_layer": 2, "slot": 0, "first_logical_row": 7, "first_row_byte": 11,
         "differing_rows": 1, "differing_bytes": 2}]
