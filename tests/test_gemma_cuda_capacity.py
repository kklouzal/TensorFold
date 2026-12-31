"""Processor metadata and the DFlash companion's precision reach Gemma's real header-only serving geometry."""

import math
import sys
from types import ModuleType

import pytest
from gemma_cuda_target_metadata_test import inventory, tiny_config
from test_gemma_cuda_dflash_metadata import config as draft_config
from test_gemma_cuda_dflash_metadata import write_checkpoint

from providerone.cuda import capacity as common
from providerone.families.gemma4.cuda import capacity
from providerone.families.gemma4.cuda.vision import vision_shapes


@pytest.mark.parametrize("component", ["image_processor", "video_processor"])
def test_admission_accounts_for_largest_declared_processor_pool(component, tmp_path, monkeypatch):
    raw = tiny_config()
    raw.update(image_token_id=90, video_token_id=91, vision_config={
        "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1,
        "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 64,
        "patch_size": 16, "pooling_kernel_size": 3, "position_embedding_size": 1024,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "hidden_activation": "gelu_pytorch_tanh", "rms_norm_eps": 1e-6,
    })
    _, where = inventory(raw)
    headers = {name: {"dtype": value[3], "shape": value[4]} for name, value in where.items()}
    headers.update({name: {"dtype": "BF16", "shape": shape} for name, shape in vision_shapes(raw).items()})
    headers.update({
        "embed_vision.embedding_projection.weight": {"dtype": "U32", "shape": (64, 8)},
        "embed_vision.embedding_projection.scales": {"dtype": "BF16", "shape": (64, 1)},
        "embed_vision.embedding_projection.biases": {"dtype": "BF16", "shape": (64, 1)},
    })
    options = {"image_processor": {"max_soft_tokens": 70}, "video_processor": {"max_soft_tokens": 70}}
    metadata = ModuleType("providerone.checkpoint_metadata")
    metadata.read_config = lambda directory: raw
    metadata.read_json = lambda directory, filename: options
    runtime = ModuleType("torch")
    monkeypatch.setitem(sys.modules, "providerone.checkpoint_metadata", metadata)
    monkeypatch.setitem(sys.modules, "torch", runtime)
    monkeypatch.setattr(common, "headers", lambda directory: headers)

    def admitted(directory, context, explicit, torch, geometry, rule, *, weight_estimator,
                 device_workspace_bytes, host_workspace_bytes):
        # The boundary stands in for physical admission, not the family formula.
        # Real config/header validation, processor policy and geometry all run.
        assert torch is runtime
        vocab = (raw.get("text_config") or raw)["vocab_size"]
        assert device_workspace_bytes == 76 * vocab  # R16 bias map copies/gather; no rejection q/p owners
        assert host_workspace_bytes >= 12 * vocab
        weights, _ = weight_estimator(directory)
        return {"weights": weights, "geometry": geometry,
                "context_window": context if context is not None else (raw.get("text_config") or raw)["max_position_embeddings"]}

    monkeypatch.setattr(common, "admit", admitted)
    small_plan = capacity.admit(tmp_path, 128, True, vision=True)
    small_weights, small = small_plan["weights"], small_plan["geometry"]
    options[component]["max_soft_tokens"] = 1120
    large_plan = capacity.admit(tmp_path, 128, True, vision=True)
    large_weights, large = large_plan["weights"], large_plan["geometry"]

    assert small_weights == large_weights
    assert large.needed(128) > small.needed(128)
    # Independent minimum: the native pool's one_hot(int64) -> float32
    # conversion owns both dense matrices during conversion. A legal 1120-
    # token spatial grid has 1120 * 3**2 patches. The old fixed280 admission
    # was below this unavoidable allocation peak even for this tiny tower.
    minimum_pool_bytes = (1120 * 3**2) * 1120 * (8 + 4)
    assert large.needed(128) >= minimum_pool_bytes


def test_drafter_admission_counts_bf16_or_private_fp8_copies(tmp_path, monkeypatch):
    """--drafter-bits 16 admits the companion's BF16 bytes; 8 admits what DFlash(bits=8) keeps resident (checked
    against the loaded tensors in test_gemma_cuda_dflash): per fused projection ([k|v|q], o, [gate|up], down, fc) an
    E4M3 byte per weight and an FP32 scale per output row over rows padded to 128, the BF16 norms, and the private
    FP8 copy of the target's tied [vocab, hidden] head; its load staging holds every BF16 source. The companion's K/V
    geometry does not depend on its weight precision."""
    raw = tiny_config()
    text = raw["text_config"]
    _, where = inventory(raw)
    target_headers = {name: {"dtype": value[3], "shape": value[4]} for name, value in where.items()}
    draft_dir = tmp_path / "draft"
    draft_dir.mkdir()
    draft, _ = write_checkpoint(draft_dir, {**draft_config(), "num_target_layers": text["num_hidden_layers"],
                                            "vocab_size": text["vocab_size"],
                                            "dflash_config": {"target_layer_ids": [0, 1], "mask_token_id": 4}})
    metadata = ModuleType("providerone.checkpoint_metadata")
    metadata.read_config = lambda directory: raw
    monkeypatch.setitem(sys.modules, "providerone.checkpoint_metadata", metadata)
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    read = common.headers                   # the companion's real header-only read; the target's inventory above
    monkeypatch.setattr(common, "headers", lambda directory: read(directory) if directory == draft_dir
                        else target_headers)
    runtime_workspace = []

    def admitted(directory, context, explicit, torch, geometry, rule, *, weight_estimator,
                 device_workspace_bytes, host_workspace_bytes):
        runtime_workspace.append((device_workspace_bytes, host_workspace_bytes))
        return {"weights": weight_estimator(directory)[0], "geometry": geometry,
                "context_window": context if context is not None else (raw.get("text_config") or raw)["max_position_embeddings"]}

    monkeypatch.setattr(common, "admit", admitted)

    alone_plan = capacity.admit(tmp_path, 128, True)
    bf16_plan = capacity.admit(tmp_path, 128, True, drafter_dir=draft_dir)
    fp8_plan = capacity.admit(tmp_path, 128, True, drafter_dir=draft_dir, drafter_bits=8)
    alone, plain = alone_plan["weights"], alone_plan["geometry"]
    bf16, with_bf16 = bf16_plan["weights"], bf16_plan["geometry"]
    fp8, with_fp8 = fp8_plan["weights"], fp8_plan["geometry"]
    shapes = draft.shapes().values()
    assert bf16.resident - alone.resident == sum(2 * math.prod(s) for s in shapes)

    def copy(n, k):                         # E4M3 codes and FP32 row scales over 128-padded output rows
        rows = -(-n // 128) * 128
        return rows * k + rows * 4

    hidden, width, heads = draft.hidden, draft.width, draft.heads * draft.head_dim
    kvq = (2 * draft.kv_heads * draft.head_dim + heads, hidden)
    fused = [(hidden, len(draft.tap_layers) * hidden)] + draft.layers * [kvq, (hidden, heads), (2 * width, hidden),
                                                                        (hidden, width)]
    assert fp8.resident - alone.resident == (sum(copy(n, k) for n, k in fused)
                                            + sum(2 * n for (n,) in (s for s in shapes if len(s) == 1))
                                            + copy(text["vocab_size"], text["hidden_size"]))
    assert fp8.staging >= sum(2 * math.prod(s) for s in shapes)
    assert with_fp8.needed(128) == with_bf16.needed(128) > plain.needed(128)
    # Complete effective distributions alone own int64 IDs+FP64 probabilities at every simultaneous verify row.
    # Admission must charge the full supported top-k0 policy, not just the card's bounded top64 packet.
    vocab = text["vocab_size"]
    assert runtime_workspace[0] == (alone_plan["logit_bias_workspace"]["device_bytes"],
                                     alone_plan["logit_bias_workspace"]["host_bytes"])
    assert runtime_workspace[0][0] == 76 * vocab  # R16 bias bound; no rejection p/q rows
    assert runtime_workspace[1] == runtime_workspace[2]
    assert runtime_workspace[1][1] >= 16 * 16 * vocab
    assert all(full > serial for full, serial in zip(runtime_workspace[1], runtime_workspace[0]))


def test_native_a8_eager_admission_owns_quantizer_and_softcap_without_graph_or_weight_double_charge(tmp_path, monkeypatch):
    """Real header/geometry path, sparse metadata file only; no GPU allocation."""
    import json
    import struct
    from types import SimpleNamespace
    from providerone.families.gemma4.dflash_metadata import DraftConfig

    raw = tiny_config();text = raw['text_config']
    text.update(hidden_size=2816, vocab_size=262144)
    _, where = inventory(raw)
    target_headers = {name:{'dtype':value[3],'shape':value[4]} for name,value in where.items()}
    directory=tmp_path/'draft';directory.mkdir()
    draft_raw={**draft_config(),'hidden_size':2816,'vocab_size':262144,
        'num_target_layers':text['num_hidden_layers'],'head_dim':64,'block_size':5,
        'dflash_config':{'target_layer_ids':[0,1],'mask_token_id':4}}
    draft=DraftConfig.from_dict(draft_raw)
    offset=0;header={}
    for name,shape in draft.shapes().items():
        size=math.prod(shape)*2;header[name]={'dtype':'BF16','shape':list(shape),'data_offsets':[offset,offset+size]};offset+=size
    encoded=json.dumps(header).encode();(directory/'config.json').write_text(json.dumps(draft_raw))
    with (directory/'model.safetensors').open('wb') as stream:
        stream.write(struct.pack('<Q',len(encoded))+encoded);stream.truncate(8+len(encoded)+offset)
    metadata=ModuleType('providerone.checkpoint_metadata');metadata.read_config=lambda path:raw
    runtime=ModuleType('torch');runtime.cuda=SimpleNamespace(get_device_capability=lambda:(12,1))
    monkeypatch.setitem(sys.modules,'providerone.checkpoint_metadata',metadata);monkeypatch.setitem(sys.modules,'torch',runtime)
    original=common.headers;monkeypatch.setattr(common,'headers',lambda path:original(path) if path==directory else target_headers)
    monkeypatch.setattr(common,'admit',lambda *args,**kwargs:{'geometry':args[4],
        'weights':kwargs['weight_estimator'](args[0])[0],'context_window':128})
    plain=capacity.admit(tmp_path,128,True,drafter_dir=directory,drafter_bits=8,max_rows=5)
    native=capacity.admit(tmp_path,128,True,drafter_dir=directory,drafter_bits=8,max_rows=5,dflash_head_native_a8=True)
    assert native['weights']==plain['weights'] and 'dflash_head_native_a8' not in plain and 'dflash_graph' not in native
    work=native['dflash_head_native_a8']['workspace']
    assert work=={'activation_bytes':33808,'logits_softcap_bytes':12582912}
    delta=native['geometry'].needed(128)-plain['geometry'].needed(128)
    assert work['activation_bytes']<=delta<=sum(work.values())
    runtime.cuda.get_device_capability=lambda:(12,0)
    with pytest.raises(ValueError,match='SM121'):
        capacity.admit(tmp_path,128,True,drafter_dir=directory,drafter_bits=8,max_rows=5,dflash_head_native_a8=True)
