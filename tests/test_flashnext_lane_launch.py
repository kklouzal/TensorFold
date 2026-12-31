"""Flash Next's lane matmul launch table (host): measured chips only, blocks that exist, fixed K slices untouched."""

import re
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")

from providerone.families.qwen4_exp.cuda import qmm  # noqa: E402

POLICY = Path(qmm.__file__).parents[3] / "cuda" / "kernels" / "qmm_policy.cuh"


def _lane_blocks() -> dict[int, tuple[int, ...]]:
    """PROVIDERONE_QMM_LANE_TILES: {block: (rows, columns, warps down, warps across, stages, group size or 0)}."""

    text = POLICY.read_text()
    body = text[text.index("#define PROVIDERONE_QMM_LANE_TILES(X)"):]
    body = body[:body.index("\n\n")]
    rows = re.findall(r"X\((\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\)", body)
    assert rows and len(rows) == body.count("X("), body
    return {int(r[0]): tuple(map(int, r[1:])) for r in rows}


def test_other_chips_keep_the_row_buckets_with_clusters():
    shapes = [(n, k) for n, k in qmm.SPLITS] + [shape for table in qmm.LANE.values() for shape in table]
    for chip in ((12, 1, 48), (12, 0, 188), (12, 0, 36), (9, 0, 132), (8, 9, 128)):
        assert chip not in qmm.LANE
        assert {qmm.lane_launch(n, k, m, chip) for n, k in shapes for m in range(1, 129)} == {(0, True)}, chip


def test_the_row_buckets_keep_their_launch():
    """Every chip's default, the row bucket's block (``BUCKET_TILES``): 64 columns on one warp down and four across,
    4 stages, the lane matmul's launch before the block table."""

    blocks = _lane_blocks()
    assert {b: blocks[t] for b, t in qmm.shared.BUCKET_TILES.items()} == {b: (b, 64, 1, 4, 4, 0) for b in (16, 32, 64)}


def test_the_table_names_existing_blocks_for_ascending_row_ranges():
    blocks = _lane_blocks()
    for chip, table in qmm.LANE.items():
        for (n, k), entries in table.items():
            rows = [r for r, _, _ in entries]
            assert rows == sorted(set(rows)) and rows[0] >= 1, (chip, n, k)
            assert all(tile in blocks and blocks[tile][5] in (0, qmm.GS) and isinstance(clusters, bool)
                       for _, tile, clusters in entries), (chip, n, k)
            assert qmm.lane_launch(n, k, rows[-1] + 1, chip) == (0, True)
