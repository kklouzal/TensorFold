"""Pairing/content boundaries in the existing startup-manifest schema."""
import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import threading
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models

from tensorfold.engine.model_identity import ModelIdentity, capture_model_identity
from tensorfold.families.qwen4_exp.cuda.dflash2_manifest import (
    SCHEMA, VERSION, bind_pairing, pairing_contract, prepare_pairing_inputs, select_method, tokenizer_contract,
)
from tensorfold.families.qwen4_exp.cuda.execution_identity import header_identified
from tensorfold.families.qwen4_exp.cuda.dflash2_weights import DFlash2Plan, load_shard
from tensorfold.families.qwen4_exp.cuda.dflash2_runtime import DFlash2Runtime
from tensorfold.families.qwen4_exp.rope import RopeParameters

from test_flashnext_dflash2 import Head, make_weights, target


def preflight_pairing(manifest, *, files, target_config, draft_plan, context, kv_identity, target_numerics,
                      authorize, max_file_bytes, max_total_bytes, reuse=None):
    """Single-process preflight: the engine's prepare/content/bind phases without the rank exchange."""
    prepared = prepare_pairing_inputs(manifest, files=files, target_config=target_config, draft_plan=draft_plan,
                                      context=context, kv_identity=kv_identity, target_numerics=target_numerics)
    authority = capture_model_identity({name: path for name, path in files.items() if not header_identified(name)},
        runtime_identity={"schema": SCHEMA, "version": VERSION},
        authorize=authorize, max_file_bytes=max_file_bytes, max_total_bytes=max_total_bytes,
        reuse=reuse, reuse_is_immutable=reuse is not None)
    return bind_pairing(prepared, authority)


@pytest.fixture
def packet(tmp_path):
    draft, metadata = tmp_path / "draft", tmp_path / "metadata"
    draft.mkdir()
    metadata.mkdir()
    c, _ = make_weights(draft)
    plan = DFlash2Plan.read(draft, tp=(0, 8))
    target = {"hidden_size": c.hidden, "vocab_size": c.vocab, "num_hidden_layers": c.target_layers,
              "hc_count": c.hc_streams, "num_attention_heads": 8, "head_dim": 4,
              "max_position_embeddings": 4096,
              "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "mrope_section": [0, 0, 2]}}
    (metadata / "config.json").write_text(json.dumps(target))
    (metadata / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{messages}}"}))
    tokenizer = Tokenizer(models.WordLevel({"token" + str(i): i for i in range(c.vocab)}, unk_token="token0"))
    tokenizer.save(str(metadata / "tokenizer.json"))
    from gguf_fixture import tiny_model
    from tensorfold.families.qwen4_exp.cuda.execution_identity import artifact_record

    target_file = tiny_model(tmp_path / "tiny.gguf")
    files = {"target/tiny.gguf": target_file,
             "draft/config.json": draft / "config.json", "draft/model.safetensors": draft / "model.safetensors",
             **{"metadata/" + path.name: path for path in metadata.iterdir()}}
    artifacts = {name: artifact_record(name, path) for name, path in files.items()}
    numerics = {"execution_dtype": "float16", "recurrent_state_dtype": "float32",
                "rope": RopeParameters.from_config(target).metadata()}
    contract = pairing_contract(c, target_config=target,
        tokenizer=tokenizer_contract(tokenizer, vocab_size=c.vocab, mask_id=c.mask),
        context=64, kv_identity="actual-int8-h32-schema-v1", target_numerics=numerics)
    section = {**contract, "target_artifacts": sorted(name for name in files if name.startswith("target/")),
               "metadata_artifacts": sorted(name for name in files if name.startswith("metadata/")),
               "draft_config": "draft/config.json", "draft_weights": "draft/model.safetensors",
               "target_config_file": "metadata/config.json", "tokenizer_file": "metadata/tokenizer.json"}
    manifest = {"schema": SCHEMA, "version": 1, "artifacts": artifacts, "draft_pairing": section}
    params = {"files": files, "target_config": target, "draft_plan": plan, "context": 64,
              "kv_identity": "actual-int8-h32-schema-v1", "target_numerics": numerics,
              "authorize": lambda _name, path: path.resolve(strict=True),
              "max_file_bytes": max(record["size"] for record in artifacts.values()),
              "max_total_bytes": sum(record["size"] for record in artifacts.values())}
    return manifest, params


def test_preload_closure_contract_and_issued_authority_reuse_never_grant_eligibility(packet):
    manifest, params = packet
    binding = preflight_pairing(manifest, **params)
    assert type(binding.authority) is ModelIdentity
    assert binding.plan.source_sha256 == manifest["artifacts"]["draft/model.safetensors"]["sha256"]
    assert binding.qualification == "unqualified-candidate"
    assert "requires-independent-live" in binding.receipt()["eligible_execution"]
    binding.verify_unchanged()
    reused = preflight_pairing(manifest, reuse=binding.authority, **params)
    # The GGUF target is header-identified, never content-hashed.
    assert reused.authority.bytes_read == 0 and reused.authority.hashes_reused == len(params["files"]) - 1
    assert reused.identity == binding.identity
    weights = load_shard(binding.plan, device="cpu", source_authority=binding.authority, chunk_bytes=4096)
    assert weights.nbytes == binding.plan.resident_bytes
    view = binding.contract
    view["features"]["completed_layers"] = [0]
    assert binding.contract["features"]["completed_layers"] != [0]


@pytest.mark.parametrize("bad_rank,owned_case", [(None, None), (3, None), (None, "native"),
    (None, "old-reference"), (None, "mixed"), (None, "invalid-plan"), (None, "wrong-rank")])
def test_cpu_pairing_phase_refusal_cannot_strand_other_ranks_in_content_exchange(packet, monkeypatch, bad_rank, owned_case):
    from tensorfold.families.qwen4_exp.cuda import execution_identity as identity

    manifest, params = packet
    values, condition = {}, threading.Condition()

    class Store:
        def set(self, key, value):
            with condition:
                values[key] = value.encode() if isinstance(value, str) else value
                condition.notify_all()

        def wait(self, keys, timeout):
            with condition:
                if not condition.wait_for(lambda: all(key in values for key in keys), timeout=5):
                    raise RuntimeError("test phase wait did not retire")

        def get(self, key):
            self.wait([key], None)
            with condition:
                return values[key]

        def delete_key(self, key):
            with condition:
                return values.pop(key, None) is not None

    store = Store()
    monkeypatch.setattr(identity, "artifact_files", lambda engine: (params["files"], None))
    engines = [SimpleNamespace(rank=rank, tp=8, multi=None, _startup_store=store,
                              kv_pair=SimpleNamespace(identity=params["kv_identity"]),
                              rope=SimpleNamespace(metadata=lambda: params["target_numerics"]["rope"]))
               for rank in range(8)]

    phase_local = threading.local()
    actual_phase, actual_retire = identity._phase, identity._retire_store
    def assert_unpublished():
        assert getattr(phase_local.engine, "_owned_expert_plan", None) is phase_local.previous
    def observed_phase(*args, **kwargs):
        assert_unpublished()
        result = actual_phase(*args, **kwargs)
        assert_unpublished()
        return result
    def observed_retire(*args, **kwargs):
        assert_unpublished()
        result = actual_retire(*args, **kwargs)
        assert_unpublished()
        return result
    monkeypatch.setattr(identity, "_phase", observed_phase)
    monkeypatch.setattr(identity, "_retire_store", observed_retire)
    from tensorfold.families.qwen4_exp.expert_partition import ExpertPartition
    from tensorfold.families.qwen4_exp.cuda.owned_experts import Plan
    def owned_plan(rank, *, invalid=False):
        # CPU pairing metadata only, not a loaded/native model fixture.
        return Plan(ExpertPartition(8, rank, 512, 640, 4), params["draft_plan"].config.hidden,
                    11, 32, 5958 if invalid else 64, False)
    native_manifest = copy.deepcopy(manifest)
    native_manifest["draft_pairing"]["target_numerics"]["owned_expert_native"] = list(owned_plan(0).identity)
    def prepare(engine):
        phase_local.engine = engine
        phase_local.previous = getattr(engine, "_owned_expert_plan", None)
        body = manifest if owned_case in (None, "old-reference") or (owned_case == "mixed" and engine.rank == 3) else native_manifest
        def prepare_owned():
            if owned_case is None or owned_case == "mixed" and engine.rank == 3:
                return None
            rank = (engine.rank + 1) % 8 if owned_case == "wrong-rank" and engine.rank == 3 else engine.rank
            return owned_plan(rank, invalid=owned_case == "invalid-plan" and engine.rank == 3)
        return identity.prepare_dflash_pairing(engine, body, target_config=params["target_config"],
            plan=replace(params["draft_plan"], tp=(engine.rank, 8)),
            context=params["context"] + int(engine.rank == bad_rank),
            prepare_owned_experts=None if owned_case is None else prepare_owned)

    with ThreadPoolExecutor(max_workers=8) as workers:
        tasks = [workers.submit(prepare, engine) for engine in engines]
        if bad_rank is not None or owned_case in ("old-reference", "mixed", "invalid-plan", "wrong-rank"):
            for task in tasks:
                with pytest.raises(ValueError, match="different pairing" if owned_case == "mixed" else "preflight refused"):
                    task.result(timeout=10)
            assert all(not hasattr(engine, "_dflash_pairing") for engine in engines)
            assert all(not hasattr(engine, "_owned_expert_plan") for engine in engines)
        else:
            plans = [task.result(timeout=10) for task in tasks]
            assert len({engine._dflash_pairing.identity for engine in engines}) == 1
            if owned_case == "native":
                assert all(engine._owned_expert_plan.partition.rank == engine.rank for engine in engines)
                assert all(engine._owned_expert_plan.mtp is False for engine in engines)
                assert len({engine._owned_expert_plan.identity for engine in engines}) == 1
                reference = preflight_pairing(manifest, **params)
                assert engines[0]._dflash_pairing.identity != reference.identity
            else:
                assert all(not hasattr(engine, "_owned_expert_plan") for engine in engines)
            assert all(plan.source_sha256 == manifest["artifacts"]["draft/model.safetensors"]["sha256"] for plan in plans)
            hashed = sum(record["size"] for name, record in manifest["artifacts"].items() if not name.endswith(".gguf"))
            assert sum(engine._dflash_pairing.authority.bytes_read for engine in engines) == hashed
            assert all(engine._dflash_pairing.authority.bytes_read == 0 for engine in engines[1:])
            repeated = [workers.submit(prepare, engine) for engine in engines]
            assert all(task.result(timeout=10).source_sha256 == plans[0].source_sha256 for task in repeated)
            assert all(engine._dflash_pairing.authority.bytes_read == 0 for engine in engines)
    assert not values  # Every outcome and retirement acknowledgement was consumed.


@pytest.mark.parametrize("mutation", ["omitted-input", "bad-digest", "mask-piece", "mapping", "prelayer-features",
                                     "unbounded-kv", "nominal-q", "qualified-boolean", "target-theta"])
def test_forged_or_incomplete_pairings_refuse_before_any_device_work(packet, mutation):
    manifest, params = packet
    body = copy.deepcopy(manifest)
    section = body["draft_pairing"]
    if mutation == "omitted-input":
        del body["artifacts"]["metadata/tokenizer_config.json"]
    elif mutation == "bad-digest":
        body["artifacts"]["draft/model.safetensors"]["sha256"] = "0" * 64
    elif mutation == "mask-piece":
        section["tokenizer"]["mask_token"] = "another-token"
    elif mutation == "mapping":
        section["tokenizer"]["token_ids_sha256"] = "0" * 64
    elif mutation == "prelayer-features":
        section["features"]["boundary"] = "pre-layer-input"
    elif mutation == "unbounded-kv":
        section["runtime"]["window_policy"] = "full-prefix-allocation-with-mask"
    elif mutation == "nominal-q":
        section["selector"]["proposal_probabilities"] = "pre-selector-logits"
    elif mutation == "qualified-boolean":
        section["qualified"] = True
    else:
        params = {**params, "target_numerics": copy.deepcopy(params["target_numerics"])}
        params["target_numerics"]["rope"]["rope_theta"] = 10000
        section["target_numerics"]["rope"]["rope_theta"] = 10000
    with pytest.raises(ValueError):
        preflight_pairing(body, **params)


def test_content_authority_detects_changed_inputs_and_rejects_disk_json_hash_authority(packet):
    manifest, params = packet
    binding = preflight_pairing(manifest, **params)
    path = params["files"]["metadata/tokenizer_config.json"]
    path.write_text(json.dumps({"chat_template": "changed"}))
    with pytest.raises(ValueError, match="changed"):
        binding.verify_unchanged()
    with pytest.raises(ValueError, match="process"):
        load_shard(binding.plan, device="cpu", source_authority={"passed": True}, chunk_bytes=4096)


def test_method_selection_never_routes_dflash_into_stock_mtp():
    assert select_method({"architectures": ["DFlash2DraftModel"]}) == "dflash2"
    assert select_method({"architectures": ["DSparkDraftModel"]}) is None
    for raw, choice in (({"architectures": ["DFlash2DraftModel"]}, "mtp"),
                        ({"architectures": ["DFlashDraftModel"]}, "auto"),
                        ({"architectures": ["StockMTP"]}, "dflash")):
        with pytest.raises(ValueError):
            select_method(raw, choice)


def test_unpinned_source_fails_before_cuda_allocation(packet):
    _manifest, params = packet
    with pytest.raises(ValueError, match="pinned before"):
        load_shard(params["draft_plan"], device="cuda", chunk_bytes=4096)


def test_runtime_consumes_pairing_plan_and_preserves_runtime_local_snapshot_scope(packet):
    manifest, params = packet
    binding = preflight_pairing(manifest, **params)
    w = target(binding.plan.config)
    w.comm = SimpleNamespace(world=8, rank=0)
    w.head = Head(w.head.weight[:binding.plan.config.vocab // 8])
    runtime = DFlash2Runtime(w, binding.plan, context=64, pairing=binding)
    state = SimpleNamespace(pos=0, slot_generation=0, dflash2=None)
    runtime.init_state(state)
    assert runtime.nbytes == binding.plan.resident_bytes
    assert runtime.record(state)["snapshot_scope"] == "current-runtime-numerical-profile-rank"
    runtime.close_state(state)
    runtime.close()


def test_mask_row_outside_the_tokenizer_and_declared_feature_boundary():
    vocabulary = {"token" + str(i): i for i in range(6)}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="token0"))
    # A padded model-vocabulary row that no text encodes to is admitted (Qwen4's 248077).
    assert tokenizer_contract(tokenizer, vocab_size=8, mask_id=7)["mask_token"] is None
    assert tokenizer_contract(tokenizer, vocab_size=8, mask_id=5)["mask_token"] == "token5"


def test_attention_mix_boundary_is_an_explicit_pairing_choice(packet):
    from tensorfold.families.qwen4_exp.cuda.dflash2_features import ATTENTION_MIX, COMPLETED

    manifest, params = packet
    assert manifest["draft_pairing"]["features"]["boundary"] == COMPLETED
    mixed = copy.deepcopy(manifest)
    contract = pairing_contract(params["draft_plan"].config, target_config=params["target_config"],
        tokenizer=manifest["draft_pairing"]["tokenizer"], context=params["context"],
        kv_identity=params["kv_identity"], target_numerics=params["target_numerics"], boundary=ATTENTION_MIX)
    mixed["draft_pairing"]["features"] = contract["features"]
    binding = preflight_pairing(mixed, **params)
    assert binding.contract["features"]["boundary"] == ATTENTION_MIX
    # The mix boundary stages no stream rows: its admitted frame extent is the taps alone.
    sizes = dict(slots=2, context=64, prefill_rows=8, execution_rows=8, keep=2, points=2)
    c = binding.plan.config
    assert binding.plan.boundary == ATTENTION_MIX
    assert binding.plan.resources(**sizes)["feature_frame_bytes"] == 16 * len(c.taps) * c.hidden * 2
    assert params["draft_plan"].resources(**sizes)["feature_frame_bytes"] > 16 * len(c.taps) * c.hidden * 2
    for boundary in ("unknown", None):
        forged = copy.deepcopy(manifest)
        forged["draft_pairing"]["features"]["boundary"] = boundary
        with pytest.raises(ValueError, match="boundary"):
            preflight_pairing(forged, **params)
