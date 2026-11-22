"""Native staged-frame checks around captured replay, without loading model weights."""
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.graphs import DecodeGraphs, Shape


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def make_graphs(bucket, classes):
    engine = SimpleNamespace(rank=1, slots=bucket + 1, geometry=SimpleNamespace(bos=2),
                             target=SimpleNamespace(device=torch.device("cuda")),
                             slot_pages=SimpleNamespace(width=16))
    graphs = object.__new__(DecodeGraphs)
    graphs.e, graphs.sizes, graphs.classes, graphs.last = engine, (bucket,), {bucket: classes}, None
    graphs.shapes = {}
    for context in classes:
        shape = Shape(engine, bucket, context)
        shape.next_ids = torch.empty(bucket, device="cuda", dtype=torch.int64)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            torch.add(shape.staged[0], 29, out=shape.next_ids)
        shape.graph = graph
        graphs.shapes[bucket, context] = shape
    return graphs


@pytest.mark.parametrize("rows,bucket", [(1, 1), (3, 4), (31, 32)])
def test_decode_graph_ahead_frame(rows, bucket):
    graphs = make_graphs(bucket, (8192, 32768))
    entries = [(row, 8188 - row % 3, 1) for row in range(rows)]
    ids = [100 + row for row in range(rows)]

    def check(frame):
        shape = graphs.shapes[bucket, graphs.index_class(bucket, frame)]
        pad = bucket - len(frame)
        expected = [ids + [2] * pad, [e[1] for e in frame] + [0] * pad,
                    [e[0] for e in frame] + [bucket] * pad]
        assert shape.staged.cpu().tolist() == expected
        assert shape.next_ids.cpu().tolist() == [i + 29 for i in expected[0]]

    graphs.run(entries, ids, compact=True, full=False)
    check(entries)
    for _ in range(6):  # include the transition from context class 8192 to 32768
        entries = [(slot, pos + 1, 1) for slot, pos, _ in entries]
        graphs.run(entries, None, compact=True, full=False, ahead=True)
        ids = [token + 29 for token in ids]
        check(entries)

    # A different frame cannot take its token IDs from this replay.
    advanced = [(slot, pos + 1, 1) for slot, pos, _ in entries]
    unrelated = [(slot, pos + 41, 1) for slot, pos, _ in entries]
    invalid = [advanced[:-1], unrelated]
    if rows > 1:
        invalid.append([(rows - 1 - row, pos, 1) for row, (_, pos, _) in enumerate(advanced)])
    for frame in invalid:
        with pytest.raises(RuntimeError, match="same slots and rows"):
            graphs.run(frame, None, compact=True, full=False, ahead=True)
    check(entries)

    entries = [(rows - 1 - row, pos, 1) for row, (_, pos, _) in enumerate(unrelated)]
    ids = [777] * rows
    graphs.run(entries, ids, compact=True, full=False)
    check(entries)
    entries = [(slot, pos + 1, 1) for slot, pos, _ in entries]
    graphs.run(entries, None, compact=True, full=False, ahead=True)
    ids = [token + 29 for token in ids]
    check(entries)
