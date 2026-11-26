import pytest


@pytest.mark.parametrize("heads,dim", [(2, 256), (0, 128)])
def test_replayed_qkv_uses_the_new_physical_bank(heads, dim):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires the Gemma SM70 graph and pointer-table kernels")
    from tensorfold.cuda.sm70.gemma4_native import extension
    from tensorfold.families.gemma4.sm70.rings import SlidingRings

    ext = extension()
    layer, layers = (0, 1) if heads else (1, 3)  # DFlash shares its table with full-attention layers
    bank = SlidingRings((layer,), layers, 4, 256, dim, "cuda", physical_slots=2)
    ktab, vtab, ptab = (table[layer] for table in bank.tables)
    if not heads:
        for table in bank.tables:
            table[0].fill_(9)
            table[2].fill_(27)
    logical = torch.tensor([3], dtype=torch.int32, device="cuda")
    at = torch.tensor([11], dtype=torch.int32, device="cuda")
    qkv = torch.arange((heads + 2) * dim, dtype=torch.float32, device="cuda").view(1, -1) / dim
    q = torch.empty((1, heads, dim), dtype=torch.float16, device="cuda") if heads else qkv
    norm = torch.ones(dim, dtype=torch.bfloat16, device="cuda")
    freq = torch.linspace(1., .001, dim // 2, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def launch():
        ext.qkv_prep(qkv, 1, heads, dim, 2, norm, norm, freq, at, logical, q, ktab, vtab, ptab, 256, 1e-6, 0)

    with torch.cuda.stream(stream):
        bank.bind(3, 0)
        launch()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    with torch.cuda.stream(stream):
        graph.replay()
        k, v = bank.keys[0, 0, 11].clone(), bank.values[0, 0, 11].clone()
        assert int(bank.positions[0, 0, 11]) == 11
        bank.retire(3, 0)
        bank.bind(3, 1)
        graph.replay()
        assert torch.count_nonzero(bank.keys[:, 0]) == 0
        assert torch.count_nonzero(bank.values[:, 0]) == 0
        assert (bank.positions[:, 0] == -1).all()
        assert int(bank.positions[0, 1, 11]) == 11
        assert torch.equal(bank.keys[0, 1, 11].view(torch.int16), k.view(torch.int16))
        assert torch.equal(bank.values[0, 1, 11].view(torch.int16), v.view(torch.int16))
        if not heads:
            assert all((table[0] == 9).all() and (table[2] == 27).all() for table in bank.tables)
    stream.synchronize()
