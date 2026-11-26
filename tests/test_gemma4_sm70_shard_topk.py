"""Independent stable full-score checks for the private Gemma shard diagnostic."""
import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from tensorfold.cuda.sampling import sample_rows
from tensorfold.engine.exact_sampling import Sampling, choose_rows
from tools.gemma4_sm70_shard_topk import (
    PACKET_WORDS, SHARDS, SHARD_WIDTH, TOP_K, packet_fields, rank_packet, sample_packets,
)


@pytest.fixture(params=("cpu", "cuda"))
def device(request):
    if request.param == "cuda" and (
            not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0)):
        pytest.skip("native Gemma shortlist coverage requires SM70")
    return torch.device(request.param)


def stable_top(scores, ids):
    order = np.stack([np.lexsort((tokens, -values))[:TOP_K]
                      for values, tokens in zip(scores, ids, strict=True)])
    return np.take_along_axis(scores, order, axis=1), np.take_along_axis(ids, order, axis=1)


def gather_packets(shards, device):
    operands = shards.to(device)
    packets = torch.stack([rank_packet(shard, rank) for rank, shard in enumerate(operands)]).cpu().numpy()
    if device.type == "cuda":
        assert torch.equal(operands.view(torch.int32).cpu(), shards.view(torch.int32))
    return packets


@pytest.mark.parametrize("batch", (1, 4, 8, 16))
@pytest.mark.parametrize("rows_per_request", (1, 3))
def test_canonical_eight_rank_union_and_absolute_sampling(device, batch, rows_per_request):
    rows = batch * rows_per_request
    generator = torch.Generator().manual_seed(806 + rows)
    shards = torch.randn((SHARDS, rows, SHARD_WIDTH), dtype=torch.float32, generator=generator)
    # More zero ties than global K, including both zero signs and several
    # rank transitions at the cutoff. The positive subnormal sorts ahead
    # of either zero sign, despite carrying a much larger global ID.
    shards[:, 0].fill_(-1)
    shards[:, 0, :12:2] = -0.0
    shards[:, 0, 1:12:2] = 0.0
    shards[0, 0, 12] = torch.finfo(torch.float32).max
    shards[7, 0, 12] = 2.0 ** -149
    shards[6, 0, 13] = -(2.0 ** -149)
    shards[5, 0, 13] = -torch.finfo(torch.float32).max
    if rows > 1:
        # More than K equal candidates on one shard as well as the global
        # tie above. Stable ordinal selection must apply before transport.
        shards[7, 1, :96] = 24.0

    original = shards.view(torch.int32).clone()
    packets = gather_packets(shards, device)
    assert packets.shape == (SHARDS, rows, PACKET_WORDS) and packets.dtype == np.int64
    assert torch.equal(shards.view(torch.int32), original)
    scores, ids, invalid = packet_fields(packets)
    assert not invalid.any()

    for rank in range(SHARDS):
        local = shards[rank].numpy()
        global_ids = np.broadcast_to(np.arange(rank * SHARD_WIDTH, (rank + 1) * SHARD_WIDTH), local.shape)
        expected, expected_ids = stable_top(local, global_ids)
        np.testing.assert_array_equal(packets[rank, :, TOP_K:2 * TOP_K], expected_ids)
        np.testing.assert_array_equal(packets[rank, :, :TOP_K].astype(np.int32), expected.view(np.int32))

    full = shards.transpose(0, 1).reshape(rows, SHARDS * SHARD_WIDTH).numpy()
    full_ids = np.broadcast_to(np.arange(SHARDS * SHARD_WIDTH, dtype=np.int64), full.shape)
    want_scores, want_ids = stable_top(full, full_ids)
    got_scores, got_ids = stable_top(scores, ids)
    np.testing.assert_array_equal(got_ids, want_ids)
    np.testing.assert_array_equal(got_scores.view(np.int32), want_scores.view(np.int32))
    assert len(np.unique(want_ids[0] // SHARD_WIDTH)) > 1
    assert np.signbit(want_scores[0, want_scores[0] == 0]).any()

    positions = np.arange(rows, dtype=np.uint64) + 25275
    positions[-1] = np.iinfo(np.uint64).max
    policies = (None, Sampling(408, .55, TOP_K, .92, .03), Sampling(-21, 1.35, TOP_K, .87, 0.0))
    native_full = torch.from_numpy(full).to(device) if device.type == "cuda" else None
    for policy in policies:
        expected = want_ids[:, 0].tolist() if policy is None else choose_rows(want_scores, want_ids, positions, policy)
        assert sample_packets(packets, positions, policy) == expected
        if native_full is not None:
            assert sample_rows(native_full, positions, policy) == expected


def test_full_row_invalid_flags_and_entire_vocabulary_mask(device):
    shards = torch.full((SHARDS, 4, SHARD_WIDTH), -torch.inf, dtype=torch.float32)
    shards[3, 1, :TOP_K] = 0.5
    # Negative quiet NaN in the signed-key low tail. It must set the invalid
    # flag even though the shortlist omits it.
    shards[3, 1].view(torch.int32)[-1] = -(1 << 22) + 1
    shards[6, 2, 7] = torch.inf
    shards[7, 3, 19] = -1.0
    packets = gather_packets(shards, device)
    values, _, invalid = packet_fields(packets)
    assert invalid.tolist() == [False, True, True, False] and not np.isnan(values[1]).any()
    stochastic = Sampling(731, .9, TOP_K, .88, .01)
    for policy, masked_error in ((None, "at least one finite score"), (stochastic, "finite scores or -inf masks")):
        with pytest.raises(ValueError, match=masked_error):
            sample_packets(packets[:, :1], [17], policy)
        for row in (1, 2):
            with pytest.raises(ValueError, match="NaN or positive infinity"):
                sample_packets(packets[:, row:row + 1], [17], policy)
        assert sample_packets(packets[:, 3:], [17], policy) == [7 * SHARD_WIDTH + 19]
