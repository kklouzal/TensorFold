"""Check the Gemma loader's physical expert rows without a GPU or checkpoint download."""
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.gemma4.sm70 import weights


@pytest.mark.parametrize("etp", [1, 2, 4])
def test_gemma_loader_uses_placed_ids_and_preserves_packed_lanes(tmp_path, monkeypatch, etp):
    from tensorfold import checkpoint_metadata, tensor_file
    from tensorfold.cuda import direct_read
    from tensorfold.families.gemma4.sm70.target import remap_expert_routes

    hidden, width, experts = 2816, 704, 128
    rank = etp - 1
    count = experts // (8 // etp)
    lane_width = width // etp
    offset = rank * lane_width
    identity = tuple(range(experts))
    moved = list(identity)
    moved[0], moved[count] = moved[count], moved[0]
    moved[1], moved[2] = moved[2], moved[1]
    placement = (identity, tuple(moved))
    config = SimpleNamespace(
        hidden=hidden, heads=16, kv_heads=8, global_kv_heads=2, head_dim=256, global_head_dim=512,
        experts=experts, top_k=8, moe_width=width, intermediate=2112, layers=2, vocab=8, sliding=lambda _: True,
    )
    reads = []

    class Reader:
        def __init__(self, _paths, reader=None):
            self.reader = reader
            self.where = {}

        def close(self):
            pass

        def get(self, name, _device):
            if ".experts." not in name:
                if name.endswith(".weight_global_scale"):
                    return torch.tensor(1.0)
                if name.endswith(".weight_packed"):
                    return torch.zeros((2112, hidden // 2), dtype=torch.uint8)
                if name.endswith(".weight_scale"):
                    return torch.ones((2112, hidden // 16), dtype=torch.uint8)
                return torch.zeros((8, hidden), dtype=torch.bfloat16)
            layer = int(name.split(".layers.")[1].split(".")[0])
            expert_text, projection, part = name.split(".experts.")[1].split(".")
            expert = int(expert_text)
            if part == "weight_global_scale":
                reads.append((layer, expert, projection))
                return torch.tensor(float(expert + 1))
            if projection == "down_proj":
                if part == "weight_packed":
                    codes = ((torch.arange(width // 2) + expert) % 256).to(torch.uint8)
                    return codes.expand(hidden, -1)
                scales = ((torch.arange(width // 16) + expert) % 64 + 32).to(torch.uint8)
                return scales.expand(hidden, -1)
            bias = 0 if projection == "gate_proj" else 17
            if part == "weight_packed":
                codes = ((torch.arange(width) + expert + bias) % 256).to(torch.uint8)
                return codes[:, None].expand(-1, hidden // 2)
            scales = ((torch.arange(width) + expert + bias) % 64 + 32).to(torch.uint8)
            return scales[:, None].expand(-1, hidden // 16)

    monkeypatch.setattr(checkpoint_metadata, "read_config", lambda _root: {})
    monkeypatch.setattr(checkpoint_metadata, "read_json", lambda _root, _name: None)
    monkeypatch.setattr(tensor_file, "checkpoint_path", lambda root, name: root / name)
    monkeypatch.setattr(direct_read, "SafeTensors", Reader)
    monkeypatch.setattr(weights, "validate_headers", lambda raw, headers, *, vision: config)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    model = weights.load(tmp_path, rank, device="cpu", expert_tensor_parallel_size=etp, expert_placement=placement)

    canonical = model.layers[0].expert_to_local
    assert canonical.dtype == torch.int32 and canonical.is_contiguous()
    assert canonical.tolist() == list(range(count)) + [-1] * (experts - count)
    layer = model.layers[1]
    actual_map = layer.expert_to_local.tolist()
    for logical in range(experts):
        expected = moved.index(logical)
        assert actual_map[logical] == (expected if expected < count else -1)
    logical = torch.tensor([[count, 0, 2, 1]], dtype=torch.int32)
    local = torch.empty_like(logical)
    remap_expert_routes(layer.expert_to_local, logical, local)
    assert local.tolist() == [[0, -1, 1, 2]]
    assert reads == [(layer_id, expert, projection) for layer_id, row in enumerate(placement)
                     for expert in row[:count] for projection in ("gate_proj", "up_proj", "down_proj")]
    for slot, expert in enumerate(moved[:count]):
        gu, down = layer.experts_gate_up, layer.experts_down
        for projection, bias in enumerate((0, 17)):
            first = projection * lane_width
            assert gu.codes[slot, first, 0].item() == (offset + expert + bias) % 256
            assert gu.scales[slot, first, 0].item() == (offset + expert + bias) % 64 + 32
            assert gu.rowmul[slot, first].item() == pytest.approx(1 / (expert + 1))
        assert down.codes[slot, 0, 0].item() == (offset // 2 + expert) % 256
        assert down.scales[slot, 0, 0].item() == (offset // 16 + expert) % 64 + 32
        assert down.rowmul[slot, 0].item() == pytest.approx(1 / (expert + 1))
