"""Native MXFP4 gate/up bit parity for the serving draft shape."""

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0), reason="SM70 required")


def test_mxfp4_gate_up_shared_table_matches_generic_on_graph_replay():
    from tensorfold.cuda.sm70 import mxfp4_ds41 as mx

    m, top, experts, n, k = 5, 3, 64, 576, 5120
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(12)
    gate = torch.randint(0, 256, (experts, n, k // 2), device=device, dtype=torch.uint8, generator=gen)
    up = torch.randint(0, 256, gate.shape, device=device, dtype=torch.uint8, generator=gen)
    scales = torch.randint(111, 128, (experts, n, k // 32), device=device,
                           dtype=torch.uint8, generator=gen)
    # Both signed zero codes are mapped to the same positive float zero.
    gate[0, 0].fill_(0x80)
    up[0, 0].fill_(0x08)
    x = torch.randn((m, k), device=device, dtype=torch.float16, generator=gen)
    ids = torch.tensor([[0, -1, 63], [1, 1, 10], [-1, 61, 9], [5, 12, -1], [62, 31, 55]],
                       dtype=torch.int32, device=device)
    output = torch.empty((m * top, 2, n), dtype=torch.float16, device=device)
    extended_x = torch.zeros((m + 1, k), dtype=x.dtype, device=device)
    extended_ids = torch.full((m + 1, top), -1, dtype=ids.dtype, device=device)
    ordinary = torch.empty(((m + 1) * top, 2, n), dtype=output.dtype, device=device)
    gate_up = mx.extension().gate_up
    bank = (gate, scales, up, scales, False)

    # A payload with all 16 codes and repeated byte pairs exercises both nibbles.
    codes = torch.arange(256, device=device).to(torch.uint8)
    gate[63, 1, :256].copy_(codes)
    up[63, 1, :256].copy_(codes.flip(0))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gate_up(output, x, x, ids, *bank)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        gate_up(output, x, x, ids, *bank)
    for replay in range(2):
        if replay:
            ids[4].copy_(ids[0])
            x.mul_(-0.5)
        extended_x[:m].copy_(x)
        extended_ids[:m].copy_(ids)
        # Each CTA owns one expert route. An extra unowned token selects
        # the generic launch while preserving every compared CTA's inputs.
        gate_up(ordinary, extended_x, extended_x, extended_ids, *bank)
        expected = ordinary[:m * top].view(torch.int16)
        output.fill_(float("nan"))
        gate_up(output, x, x, ids, *bank)
        assert torch.equal(output.view(torch.int16), expected)
        output.fill_(float("nan"))
        graph.replay()
        words = output.view(torch.int16)
        assert torch.equal(words, expected)
        assert torch.isfinite(output).all()
        assert words[0, :, 0].tolist() == [0, 0]
        assert (words[ids.flatten() < 0] == 0).all()
