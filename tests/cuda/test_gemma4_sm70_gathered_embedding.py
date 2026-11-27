"""Private Gemma SM70 gathered BF16 embedding epilogue checks."""
import pytest
import torch

from tensorfold.cuda.sm70.gemma4_native import extension

RANKS, SHARD, WIDTH, MASK = 8, 32768, 2816, 4
BOUNDARY = (0, 0x8000, 1, 0x8001, 0x007F, 0x807F, 0x7F7F, 0xFF7F,
            0x7F80, 0xFF80, 0x7FC1, 0xFFC2, 0x7F81, 0xFF82)


@pytest.fixture
def native():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires an actual V100/SM70 checkout")
    return extension()


def _words(rows, offset):
    count = RANKS * rows * WIDTH
    addresses = torch.arange(count, device="cuda", dtype=torch.int32)
    staged = (0x3E00 + (addresses % WIDTH + 17 * (addresses // WIDTH) + offset) % 128).to(torch.int16)
    staged = staged.view(RANKS, rows, WIDTH)
    edge = torch.tensor(BOUNDARY, device="cuda", dtype=torch.int32).to(torch.int16)
    staged[..., :edge.numel()].copy_(edge)
    staged[..., -edge.numel():].copy_(edge.flip(0))
    return staged


def _tokens(rows, mode, offset):
    # Real draft masks are token 4. Other rows cross the first/last owner and shard boundaries.
    tokens = [((row + offset) % RANKS) * SHARD + (SHARD - 1 if row % 2 else 0) for row in range(rows)]
    if mode == "draft":
        tokens[1::3] = [MASK] * len(tokens[1::3])
        tokens[2::3] = [MASK] * len(tokens[2::3])
    if offset == 0:
        tokens[0] = MASK
    return torch.tensor(tokens, device="cuda", dtype=torch.int64)


@pytest.mark.parametrize(("mode", "rows"), (
    ("serial", 1), ("serial", 4), ("serial", 8), ("serial", 16),
    ("draft", 3), ("draft", 12), ("verify", 3), ("verify", 12),
))
def test_gathered_embedding_matches_native_bits_during_capture_and_replay(native, mode, rows):
    # This is the exact raw receive layout: the dtype view does not copy or convert the gathered words.
    receive = torch.empty((RANKS, rows, WIDTH // 2), device="cuda", dtype=torch.int32)
    gathered = receive.view(torch.bfloat16)
    ids = _tokens(rows, mode, 0)
    positions = torch.arange(rows, device="cuda", dtype=torch.int64)
    out = torch.empty((rows, WIDTH), device="cuda", dtype=torch.float32)
    expected = torch.empty_like(out)
    scale = 1.0 if mode == "draft" else float(torch.tensor(WIDTH ** 0.5, dtype=torch.bfloat16))
    evidence = []

    def check():
        # Independent selection in the integer domain preserves the signaling NaN and signed-zero bits.
        selected = receive[ids // SHARD, positions].contiguous()
        native.embed(positions, rows, selected.view(torch.bfloat16), WIDTH, scale, expected)
        assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
        assert (out.view(torch.int32)[:, 1] == -(1 << 31)).all().item()
        evidence.append(out.view(torch.int32)[:, WIDTH // 2].tolist())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        receive.copy_(_words(rows, 0).view(torch.int32))
        native._embed_gathered(ids, gathered, scale, out)
    torch.cuda.current_stream().wait_stream(stream)
    check()

    # Capture after warming on the same stream. Input pointers stay fixed across changed owners and words.
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        native._embed_gathered(ids, gathered, scale, out)
    for offset in (7, 3):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            ids.copy_(_tokens(rows, mode, offset))
            receive.copy_(_words(rows, offset).view(torch.int32))
            graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        check()
    assert evidence[0] != evidence[1] and evidence[1] != evidence[2]


def test_gathered_embedding_rejects_unowned_or_invalid_layout_before_write(native):
    rows = 2
    ids = _tokens(rows, "serial", 0)
    packet_words = RANKS * rows * WIDTH
    storage = torch.empty((packet_words + 2 * rows * WIDTH,), device="cuda", dtype=torch.int16)
    gathered = storage[:packet_words].view(torch.bfloat16).view(RANKS, rows, WIDTH)
    output = storage[packet_words:].view(torch.float32).view(rows, WIDTH)
    gathered.view(torch.int16).copy_(_words(rows, 0))
    output.fill_(-41.0)
    overlapping_gather = storage[2:2 + 2 * rows * WIDTH].view(torch.float32).view(rows, WIDTH)
    overlapping_ids = output.view(torch.int64).reshape(-1)[1:rows + 1]
    raw_before = storage.clone()
    for input_ids, received, out, error in (
        (ids, gathered, overlapping_gather, "overlaps"),
        (overlapping_ids, gathered, output, "overlaps"),
        (torch._neg_view(ids), gathered, output, "plain contiguous"),
        (ids, torch._neg_view(gathered), output, "plain contiguous"),
        (ids, gathered, torch._neg_view(output), "plain contiguous"),
        (ids, gathered.transpose(0, 1), output, "plain contiguous"),
        (ids.to(torch.int32), gathered, output, "int64 token"),
        (ids, gathered.view(torch.int16), output, "rank-major BF16"),
        (ids, gathered, output.view(torch.int32), "FP32"),
        (_tokens(17, "serial", 0), gathered, output, "1..16"),
        (ids.cpu(), gathered, output, "plain contiguous CUDA"),
    ):
        with pytest.raises(RuntimeError, match=error):
            native._embed_gathered(input_ids, received, 1.0, out)
        assert torch.equal(storage, raw_before)

    # Adjacent active spans of the same storage are valid.
    native._embed_gathered(ids, gathered, 1.0, output)
    assert torch.equal(gathered.view(torch.int16), raw_before[:packet_words].view(RANKS, rows, WIDTH))
    assert not (output == -41.0).any().item()
