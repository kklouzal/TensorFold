"""Physical SM70 graph and validity-mask tests for sampled logical routes."""

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 CUDA route-count capture test")


@pytest.mark.parametrize(("layers", "experts", "top_k"), [(30, 128, 8), (40, 384, 6)])
def test_exact_route_counts_exclude_padding_and_warmup(layers, experts, top_k):
    from tensorfold.cuda.sm70.expert_usage import DECODE, PREFILL, ExpertUsage

    usage = ExpertUsage("cuda", layers=layers, experts=experts, top_k=top_k)
    rows = 100  # exercises multiple tiles and a partially populated final tile
    routes = torch.arange(rows * top_k, dtype=torch.int32).view(rows, top_k) % experts
    routes[2, :3] = torch.tensor([0, -1, experts])
    ids = routes.cuda()
    mask = torch.zeros(rows, dtype=torch.bool, device="cuda")
    usage.count_routes(ids, mask, layer=0, phase=DECODE)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        usage.count_routes(ids, mask, layer=0, phase=DECODE)
    graph.replay()                                 # warm-up or wholly unsampled batch
    live = torch.arange(rows) % 4 == 2
    mask.copy_(live)
    graph.replay()
    usage.count_routes(ids[:3], layer=layers - 1, phase=PREFILL)
    assert usage.request_snapshot()
    assert not usage.request_snapshot()
    mask.zero_()
    graph.replay()                                 # cannot contribute to either bucket
    torch.cuda.synchronize()

    def histogram(values):
        values = values.flatten()
        return torch.bincount(values[(0 <= values) & (values < experts)].long(), minlength=experts)

    expected = torch.zeros((2, layers, experts), dtype=torch.int64)
    expected[DECODE, 0] = histogram(routes[live])
    expected[PREFILL, -1] = histogram(routes[:3])
    snapshot = usage.poll_snapshot()
    assert torch.equal(snapshot, expected)
    assert usage.poll_snapshot() is None
    assert usage.request_snapshot()
    torch.cuda.synchronize()
    assert torch.count_nonzero(usage.poll_snapshot()) == 0
    assert torch.equal(snapshot, expected)          # earlier copies have independent storage


def test_batched_decode_counts_follow_replay_and_ignore_unused_bank_rows():
    from tensorfold.cuda.sm70.expert_usage import DECODE, PREFILL, ExpertUsage

    layers, rows, top_k, experts = 30, 96, 8, 128
    usage = ExpertUsage("cuda", layers=layers, experts=experts, top_k=top_k)
    bank = torch.empty((layers, rows, top_k), dtype=torch.int32, device="cuda")
    staged = torch.empty_like(bank)
    usage.count_decode_layers(bank, 0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bank.copy_(staged)
    expected = torch.zeros((layers, experts), dtype=torch.int64)
    for active in (16, 0, 65):
        routes = torch.arange(bank.numel(), dtype=torch.int32).reshape(bank.shape)
        routes = (routes + active) % experts
        routes[:, 0, :2] = torch.tensor([-1, experts])
        routes[:, active:] = 0    # would make expert zero obviously wrong if padded rows were counted
        staged.copy_(routes)
        graph.replay()
        if active:
            usage.count_decode_layers(bank, active)
        for layer, row in enumerate(routes[:, :active].flatten(1)):
            valid = (0 <= row) & (row < experts)
            expected[layer] += torch.bincount(row[valid].long(), minlength=experts)
    assert usage.request_snapshot()
    torch.cuda.synchronize()
    observed = usage.poll_snapshot()
    assert torch.equal(observed[DECODE], expected)
    assert not observed[PREFILL].any()
    with pytest.raises(ValueError, match="row prefix"):
        usage.count_decode_layers(bank, rows + 1)
