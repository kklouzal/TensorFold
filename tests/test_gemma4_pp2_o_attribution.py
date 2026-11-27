"""Host coverage of the private Gemma PP2 O receipt and rank-order contracts."""

from pathlib import Path
import json
from struct import pack, unpack
from types import SimpleNamespace


def test_o_attribution_distinguishes_shared_and_live_results(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent / "cuda"))
    import gemma4_local_pipeline_o_attribution as attribution

    monkeypatch.setattr(attribution, "HIDDEN", 3)
    monkeypatch.setattr(attribution, "GROUP", 2)
    frame = SimpleNamespace(label="ordinary-c1", tokens=(77,), mode="decode", scores=((0, 39, 77, 92),))
    data = {"tp8": pack("<3f", 1, 1, 1), "pp2-live": pack("<3f", 10, 3, 1),
            "pp2-paired": pack("<3f", 1, 3, 1), "pp2-wide": pack("<3f", 2, 3, 1)}
    digests = {key: attribution.put(tmp_path, f"{key}-{frame.label}.total", raw) for key, raw in data.items()}
    stock_digests = []
    tag = "0" * 64
    for rank in range(8):
        leaf = f"tp8-{rank}-{frame.label}"
        panel = attribution.put(tmp_path, leaf + ".attention", pack("<2f", rank, rank + 1))
        stock_digests.append(panel)
        attribution.record(tmp_path, leaf + ".json", {
            "rank": rank, "frame": frame.label, "shape": [1, 2], "dtype": "torch.float32",
            "attention": panel, "weights": [tag] * 3, "partial": tag, "total": digests["tp8"], "lanes": 8,
        })
    for rank in range(4):
        shared = stock_digests[2 * rank:2 * rank + 2]
        attribution.record(tmp_path, f"pp2-{rank}-{frame.label}.json", {
            "rank": rank, "frame": frame.label, "shape": [1, 4], "dtype": "torch.float32", "partial": tag,
            "attention": [tag, shared[1]] if rank == 3 else shared, "shared_attention": shared,
            "total": digests["pp2-live"], "lanes": 4,
            "replayed_partials": {name: tag for name in attribution.TOTALS[2:]},
            "replayed_totals": {name: digests[name] for name in attribution.TOTALS[2:]},
        })
    [result] = attribution.compare(tmp_path, (frame,))["frames"]
    assert result["full_live_attention_matches_tp8_by_group"] == [[True, True]] * 3 + [[False, True]]
    assert {name: (rows[0]["position"], rows[0]["different_words"], rows[0]["max_abs"])
            for name, rows in result["deltas"].items()} == {
                "projection_under_same_tp4": (39, 1, 1.0), "pairing_and_reduction": (39, 1, 2.0),
                "shared_input_total": (39, 2, 2.0), "observed_total": (39, 2, 9.0),
            }
    pp2 = tmp_path / f"pp2-3-{frame.label}.json"
    original = pp2.read_bytes()
    exact = json.loads(original)
    exact["attention"] = exact["shared_attention"]
    pp2.write_text(json.dumps(exact))
    try:
        attribution.compare(tmp_path, (frame,))
    except ValueError as error:
        assert "complete real input was shared" in str(error)
    else:
        raise AssertionError("same-input wide replay drift passed")
    pp2.write_bytes(original)

    leaf = tmp_path / f"tp8-7-{frame.label}.attention"
    leaf.write_bytes(pack("<2f", 17, 18))
    try:
        attribution.compare(tmp_path, (frame,))
    except ValueError as error:
        assert "bytes changed" in str(error)
    else:
        raise AssertionError("changed original input passed")


def test_o_fold_preserves_actual_reduce_path_and_rank_order(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent / "cuda"))
    from gemma4_local_pipeline_o_attribution import ordered_total

    class Scalar:
        def __init__(self, value):
            self.value = value

        def clone(self):
            return Scalar(self.value)

        def add_(self, other):
            self.value, = unpack("<f", pack("<f", self.value + other.value))

    rows = object()
    parts = [Scalar(value) for value in (2**24, 1, -(2**24), 0.5)]
    gather = SimpleNamespace(index_select=lambda axis, selected: parts if (axis, selected) == (1, rows) else ())
    assert ordered_total((gather, 4), rows, 4).value == 0.5
    assert all(part.value == value for part, value in zip(parts, (2**24, 1, -(2**24), 0.5), strict=True))
    ready = SimpleNamespace(index_select=lambda axis, selected: 42 if (axis, selected) == (0, rows) else None)
    assert ordered_total((ready, 1), rows, 1) == 42
    try:
        ordered_total((gather, 4), rows, 8)
    except ValueError as error:
        assert "native reduce route" in str(error)
    else:
        raise AssertionError("changed collective route passed")
