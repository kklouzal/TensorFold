"""DSpark keyed Markov proposals on the GPU: greedy rows unchanged, keyed rows the reference Gumbel maximum."""

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from tensorfold.cuda import device_sampling as ds
from tensorfold.families.deepseek_v4.cuda.dspark_markov import ShardedMarkov

C1, C2, M1, M2 = (ds._signed(c) for c in (0x9E3779B97F4A7C15, 0xD1B54A32D192ED03, 0xBF58476D1CE4E5B9,
                                          0x94D049BB133111EB))


def shr(x, k):
    return (x >> k) & ((1 << (64 - k)) - 1)


def mix(x):
    x = x ^ shr(x, 30)
    x = x * M1
    x = x ^ shr(x, 27)
    x = x * M2
    return x ^ shr(x, 31)


def test_keyed_markov_rows_follow_the_reference_and_keep_greedy_rows():
    g = torch.Generator(device="cuda").manual_seed(1)
    vocab, rank, first, b = 16160, 256, 3 * 16160, 6
    weight = (torch.randn((vocab, rank), generator=g, device="cuda") * 0.02).bfloat16()
    embed = (torch.randn((129280, rank), generator=g, device="cuda") * 0.02).bfloat16()
    markov = ShardedMarkov(weight, embed, first, None, 1)
    logits = torch.randn((b, vocab), generator=g, device="cuda") * 3
    prev = torch.tensor([5, 9, 11, 13, 17, 19], device="cuda")
    seeds = torch.tensor([ds._signed(s) for s in (1, 2, 3, 2 ** 63 + 5, 7, 8)], device="cuda")
    inverse = torch.tensor([0.0, 1.0, 1 / 0.7, 1.0, 0.0, 2.0], dtype=torch.float64, device="cuda")
    positions = torch.tensor([10, 20, 30, 40, 50, 60], device="cuda")
    greedy = markov.local_packet(logits, prev)
    keyed = markov.local_packet(logits, prev, (seeds, inverse, positions))
    value = logits + markov.bias(prev)
    ids = torch.arange(first, first + vocab, device="cuda")
    x = mix(seeds + C1)
    x = mix(x ^ (positions * C2))
    x = mix(x[:, None] ^ ids[None, :])
    u = shr(x, 12).double() * 2.0 ** -52 + 2.0 ** -53
    reference = (value.double() * inverse[:, None] - torch.log(-torch.log(u))).float()
    for r in range(b):
        if inverse[r] == 0:
            assert torch.equal(keyed[r], greedy[r])
        else:
            assert int(keyed[r, 1]) == first + int(reference[r].argmax())


def test_step_offsets_strided_prev_and_column_output():
    """draft()'s form: positions + offset, prev read through a strided column, the token written into ``out``."""
    g = torch.Generator(device="cuda").manual_seed(2)
    vocab, rank, first, b = 16160, 256, 2 * 16160, 4
    weight = (torch.randn((vocab, rank), generator=g, device="cuda") * 0.02).bfloat16()
    embed = (torch.randn((129280, rank), generator=g, device="cuda") * 0.02).bfloat16()
    markov = ShardedMarkov(weight, embed, first, None, 1)
    logits = torch.randn((b, vocab), generator=g, device="cuda") * 3
    tokens = torch.tensor([[3, 7, 0], [11, 13, 0], [17, 19, 0], [23, 29, 0]], device="cuda")
    seeds = torch.tensor([1, 2, 3, 4], device="cuda")
    inverse = torch.tensor([1.0, 0.0, 2.0, 1.0], dtype=torch.float64, device="cuda")
    positions = torch.tensor([10, 20, 30, 40], device="cuda")
    prev = tokens[:, 1]                                   # stride 3
    expected = markov.local_packet(logits, prev.contiguous(), (seeds, inverse, positions + 2))
    assert torch.equal(markov.local_packet(logits, prev, (seeds, inverse, positions), offset=2), expected)
    assert torch.equal(markov.local_packet(logits, prev), markov.local_packet(logits, prev.contiguous()))
    out = markov.step(logits, prev, (seeds, inverse, positions), offset=2, out=tokens[:, 2])
    assert out.data_ptr() == tokens[:, 2].data_ptr() and torch.equal(tokens[:, 2], expected[:, 1].long())


def test_a_row_of_only_nan_scores_still_drafts_a_token_of_the_shard():
    """The next step and the verify frame read embedding rows at the drafted id, so it must exist; other rows keep
    their bits."""
    g = torch.Generator(device="cuda").manual_seed(4)
    vocab, rank, first, b = 16160, 256, 5 * 16160, 3
    weight = (torch.randn((vocab, rank), generator=g, device="cuda") * 0.02).bfloat16()
    embed = (torch.randn((129280, rank), generator=g, device="cuda") * 0.02).bfloat16()
    markov = ShardedMarkov(weight, embed, first, None, 1)
    logits, prev = torch.randn((b, vocab), generator=g, device="cuda") * 3, torch.tensor([5, 9, 11], device="cuda")
    keyed = (torch.tensor([1, 2, 3], device="cuda"), torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64, device="cuda"),
             torch.tensor([10, 20, 30], device="cuda"))
    for noise in (None, keyed):
        clean = markov.local_packet(logits, prev, noise)
        poisoned = logits.clone()
        poisoned[1] = float("nan")
        got = markov.local_packet(poisoned, prev, noise)
        assert int(got[1, 1]) == first and torch.equal(got[[0, 2]], clean[[0, 2]])


@pytest.mark.parametrize("rows", [5, 3])
def test_the_last_step_carries_the_blocks_confidence_logits(rows):
    """``last_step``: the same token as ``step``, and DeepSeek's confidence logit of every row (the unnormalized block
    output beside the Markov embedding of the token before the draft) taken from rank 0's gathered words."""
    g = torch.Generator(device="cuda").manual_seed(3)
    vocab, rank, first, b, width = 16160, 256, 0, 3, 5120
    weight = (torch.randn((vocab, rank), generator=g, device="cuda") * 0.02).bfloat16()
    embed = (torch.randn((129280, rank), generator=g, device="cuda") * 0.02).bfloat16()
    head = torch.randn((1, width + rank), generator=g, device="cuda") * 0.05
    hidden = torch.randn((b * 5, width), generator=g, device="cuda")
    logits = torch.randn((b, vocab), generator=g, device="cuda") * 3
    anchors = torch.tensor([5, 9, 11], device="cuda")
    tokens = torch.randint(0, 129280, (b, rows), generator=g, device="cuda")
    noise = (torch.tensor([1, 2, 3], device="cuda"), torch.tensor([1.0, 0.0, 2.0], dtype=torch.float64, device="cuda"),
             torch.tensor([10, 20, 30], device="cuda"))
    previous = torch.cat((anchors[:, None], tokens[:, :-1]), 1)
    want = torch.cat((hidden.view(b, 5, width)[:, :rows], embed[previous].float()), 2).double() @ head[0].double()
    alone = ShardedMarkov(weight, embed, first, None, 1)
    token = alone.step(logits, tokens[:, rows - 2], noise, offset=rows)
    # eight ranks: only rank 0's confidences may count, and its maximum is the largest here
    parts = lambda packet: torch.stack([packet] + [torch.full_like(packet, -9.0)] * 7)
    for markov in (alone, ShardedMarkov(weight, embed, first, parts, 8)):
        block = tokens.clone()
        got = markov.last_step(logits, block[:, rows - 2], noise, rows, block[:, rows - 1], hidden, head, anchors,
                               block)
        assert got.shape == (b, rows) and (got.double() - want).abs().max() < 1e-3 * want.abs().max()
        assert torch.equal(block[:, rows - 1], token) and torch.equal(block[:, :-1], tokens[:, :-1])
