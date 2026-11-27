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
    (4, 0, 3, W.LocalPipelineStage(0), "requires ETP1, ETP2 or ETP4"),
])
def test_pipeline_loader_refuses_unsupported_topology_before_checkpoint(tmp_path, world, rank, etp, stage, error):
    with pytest.raises(ValueError, match=error):
        W.load(tmp_path, rank, world, device="cpu", expert_tensor_parallel_size=etp, stage=stage)


@pytest.mark.parametrize("stage,world", [(None, 8), (W.LocalPipelineStage(1), 4)])
def test_private_input_shard_refuses_other_owners_before_checkpoint(tmp_path, stage, world):
    with pytest.raises(ValueError, match="private Gemma 4 TP4 input stage"):
        W.load(tmp_path, 0, world, device="cpu", stage=stage, _shard_input_embedding=True)


@pytest.mark.parametrize("stage_index,rank,sharded", [(0, 0, False), (0, 3, False), (1, 1, False),
                                                       (1, 2, False), (None, 5, False),
                                                       *((0, rank, True) for rank in range(4))])
@pytest.mark.parametrize("etp", [1, 2, 4])
def test_local_pipeline_payload_reads_owned_layers_and_tied_vocabulary_bytes(stage_index, rank, sharded, etp):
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
    local_experts, local_width = c.experts * etp // world, c.moe_width // etp
    first_expert = rank // etp * local_experts
    got = W._load_rank(reader, {}, c, rank, world, etp, stage, torch.device("cpu"), shard_input_embedding=sharded)
    assert got.sharded_input_embedding is sharded
    assert got.config is c and got.stage is stage and len(got.layers) == len(layer_ids)
    assert (got.world, got.rank, got.expert_first, got.expert_count, got.expert_width) == (
        world, rank, first_expert, local_experts, local_width)
    assert {int(name.split(".layers.", 1)[1].split(".", 1)[0])
            for name in calls if ".layers." in name} == set(layer_ids)
    assert {int(name.split(".experts.", 1)[1].split(".", 1)[0])
            for name in calls if ".experts." in name} == set(range(first_expert, first_expert + local_experts))
    if stage is None:
        shard = c.vocab // world
        assert got.embed is tensor and got.norm is not None and spans == []
        assert torch.equal(got.head, tensor[rank * shard:(rank + 1) * shard])
        assert got.head.untyped_storage().data_ptr() == got.embed.untyped_storage().data_ptr()
    elif stage.owns_input:
        assert got.head is None and got.norm is None
        if sharded:
            shard = c.vocab // 4
            want = tensor[rank * shard:(rank + 1) * shard]
            assert got.embed.untyped_storage().nbytes() == want.numel() * 2
            assert torch.equal(got.embed.view(torch.int16), want.view(torch.int16))
            assert tied not in calls and spans == [(path, offset + rank * shard * c.hidden * 2,
                                                   shard * c.hidden * 2, torch.device("cpu"))]
        else:
            assert got.embed is tensor and calls.count(tied) == 1 and spans == []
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
        gate = code("gate_proj", c.moe_width, c.hidden)
        up = code("up_proj", c.moe_width, c.hidden)
        down = code("down_proj", c.hidden, c.moe_width)
        lane_start = rank % etp * local_width
        lane = slice(lane_start, lane_start + local_width)
        column_lane = slice(lane.start // 2, lane.stop // 2)
        expected_gate_up = torch.cat([gate[lane], up[lane]])
        assert torch.equal(layer.experts_gate_up.codes, expected_gate_up.expand(local_experts, -1, -1))
        assert torch.equal(layer.experts_down.codes, down[:, column_lane].expand(local_experts, -1, -1))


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


def _stage_target(monkeypatch, index, etp=4):
    import torch
    from tensorfold.families.gemma4.sm70 import target as T

    def sliding(layer):
        return layer % 6 != 5

    c = SimpleNamespace(hidden=2816, head_dim=256, global_head_dim=512, layers=30, vocab=16, window=256,
                        experts=128, moe_width=704,
                        rope_theta=1e4, global_rope_theta=1e6, global_rotary_fraction=0.25, eps=1e-6, sliding=sliding)
    stage = W.LocalPipelineStage(index)
    layers = [SimpleNamespace(sliding=sliding(i), norms={"input": object()}) for i in stage.layer_ids]
    endpoint = torch.empty(4, c.hidden, dtype=torch.bfloat16)
    count = c.experts * etp // 4
    weights = SimpleNamespace(config=c, stage=stage, rank=1, world=4, layers=layers,
                              sharded_input_embedding=False,
                              expert_first=1 // etp * count, expert_count=count, expert_width=c.moe_width // etp,
                              embed=endpoint if stage.owns_input else None,
                              head=endpoint if stage.owns_output else None,
                              norm=object() if stage.owns_output else None)
    comm = SimpleNamespace(rank=1, world=4, device=endpoint.device)
    monkeypatch.setattr(T, "extension", SimpleNamespace)
    monkeypatch.setattr(T, "AllReduce", lambda _: None)
    target = T.Target(weights, comm, context=512, slots=2, prompt_rows=256, kv_format="rotorquant-iso64-norm4-h64")
    return T, target


@pytest.mark.parametrize("etp", [1, 2, 4])
def test_target_admits_each_matched_stage_expert_slice_only(monkeypatch, etp):
    T, target = _stage_target(monkeypatch, 1, etp)
    target.w.expert_first += 1
    with pytest.raises(ValueError, match="stage-local expert slice"):
        T.Target(target.w, target.comm, context=512)


@pytest.mark.parametrize("wrong", ["communicator", "current_cuda_device"])
def test_wrong_pipeline_device_fails_before_native_loading(monkeypatch, wrong):
    import torch

    T, target = _stage_target(monkeypatch, 0)
    weights, comm = target.w, target.comm
    if wrong == "communicator":
        comm.device = torch.device("cuda", 1)
    else:
        comm.device = torch.device("cuda", 1)
        weights.embed = SimpleNamespace(device=comm.device)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def not_called():
        pytest.fail("invalid stage reached the native extension loader")

    monkeypatch.setattr(T, "extension", not_called)
    with pytest.raises(ValueError, match="communicator must own the current stage device"):
        T.Target(weights, comm, context=512)


@pytest.mark.parametrize("index,full_count,expected_taps", [(0, 2, (1, 6, 11)), (1, 3, (17, 22, 27))])
def test_pipeline_local_q4_pool_and_global_tap_order(monkeypatch, index, full_count, expected_taps):
    import torch

    T, target = _stage_target(monkeypatch, index)
    pool = target.pool
    groups = (15 - full_count) * 2
    assert target.layout_heads == (2, 4) and target.tap_layer_ids == expected_taps
    assert target.tap_layers == tuple(i - 15 * index for i in expected_taps)
    assert pool.ring_k.shape == (groups, 2, 512, 256)
    assert pool.sk_tab[0, 1].item() != pool.sk_tab[1, 1].item()
    assert pool.token_bytes() == full_count * 2 * 272
    assert T.ring_slot_bytes(target.w, 256) == groups * 512 * (4 * 256 + 4)
    pool.attach(1, 256)
    assert pool.full[1].shape == (full_count, 2, 256, 272) and pool.full[1].dtype == torch.uint8
    for group in range(groups):
        pool.ring_k[group, 1, :2].fill_(group)
    snap = pool.snapshot(1, 2)
    pool.ring_k[:, 1, :2].zero_()
    pool.restore(1, snap)
    assert pool.ring_k[:, 1, 1, 0].tolist() == list(range(groups))
    assert pool.ring_p[:, 1, :3].tolist() == [[0, 1, -1]] * groups
    pool.detach(1)
    assert pool.capacity[1] == 0 and pool.fk_tab[:, 1].count_nonzero().item() == 0


def test_two_sliding_groups_use_separate_tables_and_original_output_order(monkeypatch):
    import torch

    T, target = _stage_target(monkeypatch, 0)
    rows, d = 2, 256
    layout = T.Layout(target.device, rows, 1, target.layout_heads)
    layout.stage([1], [0])
    layout.upload()
    proj = torch.empty(rows, 8 * d)
    proj[:, :4 * d].fill_(3)
    proj[:, 4 * d:].fill_(7)
    out = torch.empty(rows, 4 * d, dtype=torch.float16)
    banks = []

    def qkv(part, m, heads, width, mode, _qw, _kw, _inv, _pos, _slot, q, kt, vt, pt, ring, _eps, fmt):
        assert (part.shape, part.stride(), m, heads, width, mode) == ((rows, 4 * d), (8 * d, 1), rows, 2, d, 1)
        assert ring == target.ring and fmt == 0 and q.is_contiguous()
        banks.append(tuple(tab.data_ptr() for tab in (kt, vt, pt)))
        q.fill_(part[0, 0].item())

    def attention(q, lay, heads, width, kt, vt, pt, slots, window, group_out):
        assert lay is layout and (heads, width, slots, window) == (2, d, 512, 256)
        assert banks[-1] == tuple(tab.data_ptr() for tab in (kt, vt, pt))
        assert group_out.is_contiguous()
        group_out.copy_(q.view(rows, 2 * d))

    target.ext.qkv_prep, target._attention = qkv, attention
    target._pipeline_sliding_attention(proj, layout, rows, 2, {"q": object(), "k": object()}, out)
    assert banks == [tuple(tab[i].data_ptr() for tab in (target.pool.sk_tab, target.pool.sv_tab, target.pool.sp_tab))
                     for i in (2, 3)]
    assert out[0].tolist() == [3.0] * (2 * d) + [7.0] * (2 * d)


@pytest.mark.parametrize("prompt,expected_dtype", [(True, "float16"), (False, "float32")])
def test_pipeline_boundary_requires_complete_sender_and_exact_receiver_dtype(monkeypatch, prompt, expected_dtype):
    import torch

    T, sender = _stage_target(monkeypatch, 0)
    _, receiver = _stage_target(monkeypatch, 1)
    sender.pool.attach(0, 256)
    receiver.pool.attach(0, 256)
    layout = T.Layout(sender.device, 2, 1, (2, 4))
    layout.stage([0], [0])
    ids = torch.zeros(2, dtype=torch.int64)
    sender.ext.embed = lambda *args: args[-1].fill_(3)
    sender.ext.rms = lambda *args: args[-1].copy_(args[0])
    state = sender.begin(ids, layout, prompt=prompt, logits="none")
    with pytest.raises(RuntimeError, match="completed input-stage"):
        sender.boundary(state)
    state["next"] = len(sender.w.layers)
    residual, taps = sender.boundary(state)
    assert residual.dtype == torch.float32 and taps is None
    seen = []

    def norm(h, gamma, eps, x):
        assert gamma is receiver.w.layers[0].norms["input"]
        assert eps == receiver.c.eps and h.dtype == torch.float32
        seen.append(x.dtype)
        x.copy_(h)

    receiver.ext.ffn_input_norm = norm
    received = receiver.begin(None, layout, prompt=prompt, residual=residual)
    assert seen == [getattr(torch, expected_dtype)]
    assert torch.equal(received["h"], residual) and received["h"].data_ptr() != residual.data_ptr()
    with pytest.raises(ValueError, match="FP32 boundary residual"):
        receiver.begin(None, layout, prompt=prompt, residual=residual.half())
    with pytest.raises(ValueError, match="own forward state"):
        receiver.layers(state, 1)
