"""Copy-ahead drafts against a direct search of the same tokens."""

import array
import random

import pytest

np = pytest.importorskip("numpy")

from tensorfold.cuda.copy_ahead import LONGEST, PLACES, CopySource


def direct(tokens, match, count):
    """(the drafts, the length of the match) at the longest match among the latest PLACES places, the latest of equals."""
    n, best, length, left = len(tokens), None, match - 1, PLACES
    for end in range(n - 1, match - 1, -1):
        if n > match and left and tokens[end - match:end] == tokens[n - match:]:
            left, same = left - 1, match
            while same < min(end, LONGEST) and tokens[end - 1 - same] == tokens[n - 1 - same]:
                same += 1
            if same > length:
                best, length = end, same
    if best is None:
        return None, 0
    out = list(tokens)
    for i in range(count):
        out.append(out[best + i])
    return out[n:], length


@pytest.mark.parametrize("match", [1, 2, 4])
def test_drafts_continue_the_earlier_place_with_the_longest_match(match):
    rng = random.Random(match)
    found = 0
    for _ in range(300):
        words = rng.choice((2, 5, 40))
        prompt = [rng.randrange(words) for _ in range(rng.randrange(0, 40))]
        source = CopySource(array.array("i", prompt), 64, match)
        source.index()
        tokens = list(prompt)
        assert (source.drafts(5), source.matched()) == direct(tokens, match, 5)
        while len(tokens) < len(prompt) + 60:
            block = [rng.randrange(words) for _ in range(rng.randrange(1, 4))]
            source.extend(block)
            tokens += block
            assert (source.drafts(7), source.matched()) == direct(tokens, match, 7)
            found += source.drafts(7) is not None
    assert found > 1000


def test_equal_hashes_of_other_tokens_and_an_unfinished_index_draft_nothing(monkeypatch):
    prompt = array.array("i", [1, 2, 3, 4, 5, 6, 1, 2])
    source = CopySource(prompt, 8, 2)
    assert source.drafts(3) is None                 # still indexing
    source.index()
    source.ids[:2] = 7, 8                           # the hash still names this run; its tokens differ
    assert source.drafts(3) is None and source.matched() == 0
    source = CopySource(prompt, 8, 2)
    source.index()
    assert source.drafts(3) == [3, 4, 5]
    with pytest.raises(ValueError, match="positive match length"):
        CopySource(prompt, 8, 0)


def test_the_length_of_a_match_is_counted_to_its_first_difference():
    prompt = [1, 9, 2, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5, 6]
    source = CopySource(np.array(prompt, np.int32), 8, 3)
    assert source.matched() == 0                        # not indexed yet
    source.index()
    assert source.matched() == 5 and source.drafts(2) == [7, 8]
    source.extend([7, 0])
    assert source.matched() == 0
    whole = CopySource(np.array([4, 5, 6, 4, 5, 6], np.int32), 8, 3)
    whole.index()
    assert whole.matched() == 3                         # the text begins there


def test_an_earlier_place_with_a_longer_match_goes_before_the_latest():
    prompt = [1, 2, 3, 4, 50, 51, 9, 9, 3, 4, 60, 61, 1, 2, 3, 4]
    source = CopySource(np.array(prompt, np.int32), 8, 2)
    source.index()
    assert (source.drafts(2), source.matched()) == ([50, 51], 4)
    source.extend([9, 3, 4])                            # in the reply: 9 3 4 stood before 60 only
    assert (source.drafts(2), source.matched()) == ([60, 61], 3)


def test_long_texts_are_searched_quickly_and_a_match_stops_at_the_longest():
    run = list(range(1000, 1000 + LONGEST + 40))
    source = CopySource(np.array(run + [7] + run + [8] + run, np.int32), 8, 5)
    source.index()
    assert source.matched() == LONGEST and source.drafts(1) == [8]
