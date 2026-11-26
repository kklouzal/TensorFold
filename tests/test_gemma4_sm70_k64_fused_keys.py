"""Private standalone comparison with the 5e858985 packet and host chooser."""
import os

import pytest


@pytest.fixture
def runtime():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if not interpret and (not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0)):
        pytest.skip("requires the Triton interpreter or an actual SM70 device")
    from tools.gemma4_sm70_k64_fused_keys import materialize_keys
    from tensorfold.families.gemma4.sm70 import shortlist

    return torch, shortlist, materialize_keys, "cpu" if interpret else "cuda"


def stock_keys(torch, logits, width):
    bits = logits.view(torch.int32)
    bits = torch.where(bits == -(1 << 31), 0, bits)
    ordered = bits ^ ((bits >> 31) & 0x7fffffff)
    reverse = torch.arange(width - 1, -1, -1, dtype=torch.int64, device=logits.device)
    return ordered.to(torch.int64).mul_(1 << 15).bitwise_or_(reverse)


@pytest.mark.parametrize("concurrency", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("rows_per_request", [1, 3])
def test_keys_bit_exact_at_all_component_shapes(runtime, concurrency, rows_per_request):
    torch, shortlist, materialize, device = runtime
    rows = concurrency * rows_per_request
    generator = torch.Generator().manual_seed(25831 + rows)
    original = torch.randint(-(1 << 31), 1 << 31, (rows, shortlist.SHARD),
                             generator=generator, dtype=torch.int64).int()
    # Explicit signed zeros, subnormals, finite extremes, masks, and distinct
    # positive/negative NaN payloads bracketing tiles and the row boundary.
    words = (0, 0x80000000, 1, 0x80000001, 0x7f7fffff, 0xff7fffff, 0x7f800000,
             0xff800000, 0x7f800001, 0xff800001, 0x7fc12345, 0xffc12345)
    columns = (0, 1, 63, 64, 1023, 1024, 2047, 2048, 16383, 16384, 32766, 32767)
    signed = [word - (1 << 32) if word >= 1 << 31 else word for word in words]
    original[:, list(columns)] = torch.tensor(signed, dtype=torch.int32)
    logits = original.to(device).view(torch.float32)
    if device == "cuda":
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            actual = materialize(logits)
            expected = stock_keys(torch, logits, shortlist.SHARD)
        stream.synchronize()
    else:
        actual = materialize(logits)
        expected = stock_keys(torch, logits, shortlist.SHARD)
    assert actual.dtype == torch.int64 and actual.shape == logits.shape and actual.is_contiguous()
    assert torch.equal(actual, expected)
    assert torch.equal(logits.view(torch.int32).cpu(), original)


def packet_with_keys(torch, shortlist, scores, keys, rank):
    # The stock rank_packet tail, applied to the candidate key tensor.
    from tensorfold.cuda.sampling import score_flags

    _, columns = torch.topk(keys, shortlist.K, dim=-1, sorted=True)
    bits = scores.gather(1, columns).contiguous().view(torch.int32).to(torch.int64)
    ids = columns + rank * shortlist.SHARD
    invalid = score_flags(scores)[:, None].to(torch.int64)
    return torch.cat((bits, ids, invalid), dim=1)


def test_exact_packet_and_seeded_choice_with_cutoff_ties(runtime):
    torch, shortlist, materialize, device = runtime
    from tensorfold.engine.exact_sampling import Sampling

    shards = []
    for rank in range(shortlist.WORLD):
        local = torch.full((3, shortlist.SHARD), -torch.inf, device=device)
        local[0, :80] = 2
        local[1, :64:2] = -0.0
        local[1, 1:64:2] = 0.0
        local[2, :64] = -torch.arange(64, dtype=torch.float32, device=device) + rank / 32
        shards.append(local)

    def roles():
        expected = torch.stack([shortlist.rank_packet(scores, rank) for rank, scores in enumerate(shards)])
        actual = torch.stack([packet_with_keys(torch, shortlist, scores, materialize(scores), rank)
                              for rank, scores in enumerate(shards)])
        assert actual.shape == (shortlist.WORLD, 3, shortlist.WORDS) and actual.dtype == torch.int64
        assert torch.equal(actual, expected)
        return actual.cpu(), expected.cpu()

    positions = (0, 131071, 2**64 - 1)
    actual, expected = roles()
    assert actual[0, 1, :2].tolist() == [-(1 << 31), 0]
    for seed in (806, 807):
        policy = Sampling(seed, .82, 64, .92, .02)
        assert shortlist.choose_packet(actual, positions, policy) == shortlist.choose_packet(expected, positions, policy)

    # A negative NaN outside the largest K must still be detected in the
    # entire row, independently of the compound key ordering.
    shards[7].view(torch.int32)[0, -1] = -(1 << 22) + 1
    shards[6][1, -1] = torch.inf
    for local in shards:
        local[2].fill_(-torch.inf)
    actual, expected = roles()
    assert actual[:, :, -1].any(0).tolist() == [True, True, False]
    assert (actual[7, 0, shortlist.K:2 * shortlist.K] != (shortlist.WORLD * shortlist.SHARD - 1)).all()
    for packets in (actual, expected):
        for row, message in enumerate(("NaN or positive infinity", "NaN or positive infinity", "one finite score")):
            with pytest.raises(ValueError, match=message):
                shortlist.choose_packet(packets[:, row:row + 1], positions[row:row + 1], policy)
