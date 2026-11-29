from types import SimpleNamespace

import pytest

from local_pipeline_output_b import capture, compare, file_name, save


def test_capture_observes_the_full_input_and_returns_the_wide_path():
    import torch

    values = torch.arange(10, dtype=torch.float16).view(5, 2)
    wide = torch.tensor([[1.0], [2.0]], dtype=torch.float16)
    parts = tuple(wide.split(1))
    calls = []

    class Target:
        g = SimpleNamespace(o_lora=1)
        w = SimpleNamespace(layers=[SimpleNamespace(wo_b=wide)])

        @staticmethod
        def _linear(inputs, weight):
            calls.append(inputs.clone())
            return (inputs.float() @ weight.float()).half()

        def forward_stage(self, step):
            return self._linear(values, self.w.layers[0].wo_b)

    target = Target()
    rows = torch.tensor([1, 4])
    boundary, (observed, combined, left, right) = capture(
        target, SimpleNamespace(ids=torch.arange(5)), 0, parts, rows)
    assert all(call.shape[0] == 5 for call in calls)
    assert torch.equal(observed, values[rows])
    assert torch.equal(combined, boundary[rows])
    assert torch.equal(left, values[rows, :1])
    assert torch.equal(right, 2 * values[rows, 1:])
    assert "_linear" not in vars(target)


def test_projection_attribution_distinguishes_pre_and_post_rounding(tmp_path):
    import torch

    frame = SimpleNamespace(label="forced-0", probes=((0, 7), (1, 8)))
    ranks = []
    inputs = torch.zeros(2, 2048, dtype=torch.float16)
    empty = torch.zeros(2, 5120, dtype=torch.float16)
    for rank in range(8):
        record = {}
        if rank < 4:
            joined, left, right = (empty.clone() for _ in range(3))
            if rank == 0:
                joined[1, 0] = 1 + 2**-10
                left[1, 0] = 1
                right[1, 0] = 2**-11
            name = file_name(rank, 0, frame.label)
            record["output_b"] = {"path": name, "probe_rows": [0, 1],
                                  "sha256": save(tmp_path / name, (inputs, joined, left, right))}
        ranks.append({"pp2-agreed": {"frames": [record]}, "pp2": {"frames": [{}]}})

    result = compare(tmp_path, (frame,), 0, ranks, arm="pp2-agreed")["frames"][0]
    assert result["stage_wide_vs_split_sum"]["max_abs"] == 2**-11
    assert result["stage_wide_vs_split_fp16"]["max_abs"] == 2**-10
    assert result["stage_fp16_bits_different"] == 1
    assert [p["stage_fp16_bits_different"] for p in result["probes"]] == [0, 1]
    assert result["probes"][1]["forced_token"] == 8

    control = ranks[0]["pp2"]["frames"][0]
    control["output_b"] = {}
    with pytest.raises(ValueError, match="only the instrumented input stage"):
        compare(tmp_path, (frame,), 0, ranks, arm="pp2-agreed")
    del control["output_b"]

    (tmp_path / file_name(0, 0, frame.label)).write_bytes(b"changed")
    with pytest.raises(ValueError, match="operand identity changed"):
        compare(tmp_path, (frame,), 0, ranks, arm="pp2-agreed")
