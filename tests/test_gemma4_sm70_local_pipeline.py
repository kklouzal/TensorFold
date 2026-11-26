from pathlib import Path
from types import SimpleNamespace

import pytest

from tensorfold.families.gemma4.sm70 import weights as W


def test_local_pipeline_covers_all_blocks_and_exact_tp4_expert_lanes():
    first, last = W.LocalPipelineStage(0), W.LocalPipelineStage(1)
    assert [*first.layer_ids, *last.layer_ids] == list(range(30))
    assert first.owns_input and not first.owns_output
    assert last.owns_output and not last.owns_input
    assert first.query_groups(True) == (2, 2) and last.query_groups(False) == (4,)
    assert W.dense_split(2112, 4) == [(rank * 528, 528) for rank in range(4)]
    assert [W.expert_slice(128, 704, rank, 4, world=4) for rank in range(4)] == [
        (0, 128, rank * 176, 176) for rank in range(4)
    ]
    assert [W.expert_slice(128, 704, rank, 4) for rank in range(8)] == [
        (rank // 4 * 64, 64, rank % 4 * 176, 176) for rank in range(8)
    ]


@pytest.mark.parametrize("index", [False, -1, 2])
def test_local_pipeline_stage_rejects_non_stage_indices(index):
    with pytest.raises(ValueError, match="must be 0 or 1"):
        W.LocalPipelineStage(index)


@pytest.mark.parametrize("world,rank,etp,stage,error", [
    (4, 0, 4, None, "requires TP8"),
    (8, 0, 4, W.LocalPipelineStage(0), "requires one TP4"),
    (4, 4, 4, W.LocalPipelineStage(1), "local rank"),
    (4, 0, 2, W.LocalPipelineStage(0), "requires ETP4"),
])
def test_pipeline_loader_refuses_unsupported_topology_before_checkpoint(tmp_path, world, rank, etp, stage, error):
    with pytest.raises(ValueError, match=error):
        W.load(tmp_path, rank, world, device="cpu", expert_tensor_parallel_size=etp, stage=stage)


@pytest.mark.parametrize("stage_index,rank", [(0, 0), (0, 3), (1, 1), (1, 2), (None, 5)])
def test_local_pipeline_payload_reads_owned_layers_and_tied_vocabulary_bytes(stage_index, rank):
    import torch

    c = SimpleNamespace(hidden=16, heads=16, kv_heads=8, global_kv_heads=2, head_dim=16, global_head_dim=16,
                        intermediate=128, experts=8, moe_width=64, layers=30, vocab=16,
                        sliding=lambda layer: layer % 2 == 0)
    tied = W.CT_PREFIX + "embed_tokens.weight"
    tensor = torch.arange(c.vocab * c.hidden).reshape(c.vocab, c.hidden).bfloat16()
    path, offset = Path("authorized.safetensors"), 96
    calls, spans = [], []

    def code(projection, n, k):
        tags = {"q_proj": 7, "k_proj": 31, "v_proj": 67, "o_proj": 97}
        return ((torch.arange(n)[:, None] + torch.arange(k // 2)[None, :] * 3 +
                 tags.get(projection, 5)) % 256).byte()

    def get(name, device):
        assert device == "cpu"
        calls.append(name)
        if name == tied:
            return tensor
        if ".weight_" not in name:
            return torch.ones(1, dtype=torch.bfloat16)
        projection, suffix = name.split(".")[-2:]
        if suffix == "weight_global_scale":
            return torch.ones(1)
        layer = int(name.split(".layers.", 1)[1].split(".", 1)[0])
        shapes = {"q_proj": (c.heads * 16, c.hidden), "k_proj": ((c.kv_heads if c.sliding(layer) else 2) * 16,
                                                              c.hidden),
                  "v_proj": (c.kv_heads * 16, c.hidden), "o_proj": (c.hidden, c.heads * 16)}
        if projection in shapes:
            n, k = shapes[projection]
        else:
            width = c.moe_width if ".experts." in name else c.intermediate
            n, k = (c.hidden, width) if projection == "down_proj" else (width, c.hidden)
        return code(projection, n, k) if suffix == "weight_packed" else torch.full((n, k // 16), 0x38,
                                                                                     dtype=torch.uint8)

    def read(file, first, size, device):
        spans.append((file, first, size, device))
        return tensor.view(torch.uint8).flatten()[first - offset:first - offset + size].clone()

    reader = SimpleNamespace(get=get, reader=SimpleNamespace(read=read),
                             where={tied: (path, offset, tensor.numel() * 2, "BF16", list(tensor.shape))})
    stage = W.LocalPipelineStage(stage_index) if stage_index is not None else None
    world = 8 if stage is None else 4
    layer_ids = range(30) if stage is None else stage.layer_ids
    local_experts = c.experts // (world // 4)
    got = W._load_rank(reader, {}, c, rank, world, 4, stage, torch.device("cpu"))
    assert got.config is c and got.stage is stage and len(got.layers) == len(layer_ids)
    assert (got.world, got.rank, got.expert_first, got.expert_count, got.expert_width) == (
        world, rank, rank // 4 * local_experts, local_experts, 16)
    assert {int(name.split(".layers.", 1)[1].split(".", 1)[0])
            for name in calls if ".layers." in name} == set(layer_ids)
    if stage is None:
        shard = c.vocab // world
        assert got.embed is tensor and got.norm is not None and spans == []
        assert torch.equal(got.head, tensor[rank * shard:(rank + 1) * shard])
        assert got.head.untyped_storage().data_ptr() == got.embed.untyped_storage().data_ptr()
    elif stage.owns_input:
        assert got.embed is tensor and got.head is None and got.norm is None
        assert calls.count(tied) == 1 and spans == []
    else:
        shard = c.vocab // 4
        assert got.embed is None and got.norm is not None
        assert torch.equal(got.head, tensor[rank * shard:(rank + 1) * shard])
        assert tied not in calls and spans == [(path, offset + rank * shard * c.hidden * 2,
                                                 shard * c.hidden * 2, torch.device("cpu"))]
    q_rows, kv_rows = (c.heads // world) * 16, (c.kv_heads // world) * 16
    for gid, layer in zip(layer_ids, got.layers, strict=True):
        q = code("q_proj", c.heads * 16, c.hidden)[rank * q_rows:(rank + 1) * q_rows]
        if c.sliding(gid):
            k = code("k_proj", c.kv_heads * 16, c.hidden)[rank * kv_rows:(rank + 1) * kv_rows]
            v = code("v_proj", c.kv_heads * 16, c.hidden)[rank * kv_rows:(rank + 1) * kv_rows]
            expected = torch.cat([q, k, v] if world == 8 else [q[:32], k[:16], v[:16], q[32:], k[16:], v[16:]])
        else:
            kv = rank // (world // 2)
            k = code("k_proj", 32, c.hidden)[kv * 16:(kv + 1) * 16]
            expected = torch.cat([q, k])
        assert layer.sliding == c.sliding(gid)
        assert torch.equal(layer.qkv.codes, expected)
        assert torch.equal(layer.o.codes, code("o_proj", c.hidden, c.heads * 16)[:,
                                         rank * q_rows // 2:(rank + 1) * q_rows // 2])
        assert layer.experts_gate_up.codes.shape == (local_experts, 32, 8)
        assert layer.experts_down.codes.shape == (local_experts, 16, 8)


@pytest.mark.parametrize("defect", ["misindexed", "duplicate"])
def test_local_pipeline_refuses_the_wrong_authoritative_shard(tmp_path, monkeypatch, defect):
    from tensorfold import checkpoint_metadata
    from tensorfold.cuda import direct_read

    monkeypatch.setattr(checkpoint_metadata, "read_config", lambda root: {})
    monkeypatch.setattr(checkpoint_metadata, "read_json", lambda root, name: {"weight_map": {"a": "x", "b": "y"}})
    retired = []

    class Inventory:
        def __init__(self, files, reader=None):
            self.reader = reader
            self.where = {}
            if files:
                file, = files
                key = ("b" if file.name == "x" else "a") if defect == "misindexed" else "a"
                self.where[key] = (file, 0, 0, "BF16", [])

        def close(self):
            retired.append(True)

    monkeypatch.setattr(direct_read, "SafeTensors", Inventory)
    expected = "differs from the checkpoint shard inventory" if defect == "misindexed" else "unique tensors"
    with pytest.raises(ValueError, match=expected):
        W.load(tmp_path, rank=0, world=4, device="cpu", stage=W.LocalPipelineStage(0))
    assert retired == [True]
