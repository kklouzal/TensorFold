"""Copy-ahead drafts against a direct search of the same tokens."""

import array
import random

import pytest

np = pytest.importorskip("numpy")

from tensorfold.cuda.copy_ahead import CopySource


def direct(tokens, match, count):
    n = len(tokens)
    for end in range(n - 1, match - 1, -1):
        if n > match and tokens[end - match:end] == tokens[n - match:]:
            out = list(tokens)
            for i in range(count):
                out.append(out[end + i])
            return out[n:]
    return None


@pytest.mark.parametrize("match", [1, 2, 4])
def test_drafts_continue_the_latest_earlier_occurrence(match):
    rng = random.Random(match)
    found = 0
    for _ in range(300):
        words = rng.choice((2, 5, 40))
        prompt = [rng.randrange(words) for _ in range(rng.randrange(0, 40))]
        source = CopySource(array.array("i", prompt), 64, match)
        source.index()
        tokens = list(prompt)
        assert source.drafts(5) == direct(tokens, match, 5)
        while len(tokens) < len(prompt) + 60:
            block = [rng.randrange(words) for _ in range(rng.randrange(1, 4))]
            source.extend(block)
            tokens += block
            assert source.drafts(7) == direct(tokens, match, 7)
            found += source.drafts(7) is not None
    assert found > 1000


def test_equal_hashes_of_other_tokens_and_an_unfinished_index_draft_nothing(monkeypatch):
    prompt = array.array("i", [1, 2, 3, 4, 5, 6, 1, 2])
    source = CopySource(prompt, 8, 2)
    assert source.drafts(3) is None                 # still indexing
    source.index()
    assert source.drafts(3) == [3, 4, 5]
    source.ids[:2] = 7, 8                           # the hash still names this run; its tokens differ
    assert source.drafts(3) is None
    with pytest.raises(ValueError, match="positive match length"):
        CopySource(prompt, 8, 0)
