"""Target._engram_ahead on one V100: the Engram parts that shared_stream makes beside earlier layers have the bits of the
lookup and projection on the forward's own stream, eagerly and from a captured CUDA graph replayed with new hashes, on both
sides of the row counts up to which that stream reads the rows itself. A pinned random table and random Q5_K weights at the
lane's shape; a dense launch in place of each attention, ``moe``'s fork and join behind it; an exchange of one rank."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_ds41_dense import _q5k_rows
from test_ds41_engram_lookup import ids_of, table

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 CUDA required")

COLUMNS, WIDTH, TABLES = 3200, 6144, (3000, 1096)


@pytest.fixture(scope="module")
def target():
    from providerone.cuda.sm70 import ds41_dense as dense
    from providerone.cuda.sm70 import ds41_engram
    from providerone.families.deepseek_v4.cuda import ab
    from providerone.families.deepseek_v4.cuda.engram import HostEngram
    from providerone.families.deepseek_v4.cuda.target import Target

    ab.choose("ahead")      # experiment only
    dense.prepare()
    ds41_engram.prepare()
    rng, own, side = np.random.default_rng(7), dense.Scratch("cuda", 0), dense.Scratch("cuda", 0)
    t = Target.__new__(Target)
    t.weights, t.engram_projections = {}, {}
    for layer in (1, 14):
        planes = dense.Planes(dense.Q5K, COLUMNS, WIDTH, "cuda")
        planes.pack(torch.from_numpy(_q5k_rows(rng, COLUMNS, WIDTH)).cuda(), 13, 0)
        t.weights[layer], t.engram_projections[layer] = dense.Group([planes], own), dense.Group([planes], side)
    t.table, t.engram = table(sum(TABLES)), HostEngram.__new__(HostEngram)
    scales = torch.rand(sum(TABLES), 8, generator=torch.Generator().manual_seed(7)) * 1e-3 + 1e-4    # finite FP16 projections
    t.table.view(-1, 8, 18)[..., :2] = scales.half()[..., None].contiguous().view(torch.uint8)
    t.engram.rows, t.engram.address = TABLES, t.table.data_ptr()
    t.engram_rows = torch.empty(64, WIDTH, dtype=torch.float16, device="cuda")
    t.c = SimpleNamespace(world=SimpleNamespace(world=1, rank=0, all_gather=lambda part, parts: None))
    t.shared_stream = torch.cuda.Stream()
    return t


def ahead(t, hashes, x):
    """The two parts as layers 1 and 14 take them."""
    parts, taken = {}, []
    for layer in range(15):
        if layer in t.weights:
            taken.append(parts.pop(layer) + 0)
        t._engram_ahead(layer, hashes, parts)
        t.weights[1](x)
        main = torch.cuda.current_stream()
        t.shared_stream.wait_stream(main)
        main.wait_stream(t.shared_stream)
    return taken


def direct(t, hashes):
    rows = torch.empty(len(hashes), WIDTH, dtype=torch.float16, device="cuda")
    return [t.weights[layer](t.engram.lookup(hashes, channel, rows))[0] for channel, layer in enumerate(t.weights)]


def new_hashes(rows, seed):
    return torch.stack([ids_of(rows, n, seed + n) for n in TABLES], 1).cuda()


@pytest.mark.parametrize("rows", [3, 6, 8, 9, 16, 17, 32, 64])
def test_parts_made_ahead_have_the_bits_of_the_forwards_own_stream(target, rows):
    hashes = new_hashes(rows, 0)
    x = torch.randn(rows, WIDTH, device="cuda").half()
    torch.cuda.synchronize()

    def same(taken):
        torch.cuda.synchronize()
        want = direct(target, hashes)
        assert all(w.isfinite().all() and w.any() for w in want)
        assert all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(taken, want, strict=True))

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        same(ahead(target, hashes, x))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        taken = ahead(target, hashes, x)
    for seed in range(1, 6):
        hashes.copy_(new_hashes(rows, seed))
        graph.replay()
        same(taken)
