"""Which verify frames ``ds41_indexer`` takes in one launch, by ``ds41_indexer.cpp``'s plan restated for the V100: a row's CTAs
must be resident with all others', and a slot of the gather's mailbox (``index_shard.GATHER_BYTES``) must hold every row's
query and score lines."""

import re
from pathlib import Path

import pytest

pytest.importorskip("torch")

SM70 = Path(__file__).resolve().parents[1] / "src/tensorfold/cuda/sm70"
SMS, SM_SHARED = 80, 96 * 1024
LOCAL = 3200 + 16384            # sizeof(Local): the selection's space, then the queries or the pool copies


def _constant(name):
    return int(re.search(rf"\b{name} = (\d+)", (SM70 / "ds41_indexer_launch.h").read_text())[1])


def _plan(rows, keys, most, least):
    """(CTAs a row, mailbox lines), or None where the rows do not fit on the device together."""
    ranks, group, chunk = _constant("kRanks"), _constant("kGroup"), _constant("kChunk")
    up = lambda a, b: -(-a // b)
    groups = keys // (ranks * group)
    score_lines = lambda held: up(held * (group // chunk), _constant("kLineChunks"))

    def used(n, parts):
        return up(n, up(n, min(up(n, least), parts)))

    for parts in range(most, 0, -1):
        shared = LOCAL + max(up(groups, parts), least) * ranks * group * 2
        if shared > 95 * 1024:
            return None
        if rows * parts <= SMS * min(8, 65536 // (256 * 128), SM_SHARED // (shared + 1024)):
            lines = max(used(n, parts) * score_lines(up(n, used(n, parts))) for n in range(1, groups + 1))
            return parts, rows * (_constant("kQueryLines") + lines)
    return None


def test_the_mailbox_takes_the_verify_frames_of_up_to_four_streams():
    from tensorfold.cuda.sm70.ds41_indexer import LEAST, PARTS
    from tensorfold.families.deepseek_v4.cuda.kernels.index_shard import GATHER_BYTES

    slot, rest = divmod(GATHER_BYTES, 120)
    assert not rest and GATHER_BYTES % 8 == 0

    def fits(rows, keys):
        plan = _plan(rows, keys, PARTS, LEAST)
        return plan is not None and plan[1] <= slot

    assert _plan(16, 131_072, PARTS, LEAST) == (5, slot) and _plan(8, 262_144, PARTS, LEAST) == (8, 4816)
    # What ``index_shard`` and ``graphs.VERIFY_LONG_CLASSES`` say: every row count up to these, and no more.
    for keys, most in ((16_384, 64), (32_768, 59), (65_536, 31), (131_072, 16), (262_144, 8), (524_288, 0)):
        assert [rows for rows in range(1, 65) if fits(rows, keys)] == list(range(1, most + 1)), keys
