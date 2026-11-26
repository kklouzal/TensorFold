"""Cohort startup agreement, byte identity and one durable expert-history writer."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Condition
from types import SimpleNamespace

import pytest

from tensorfold import cli, serve_options
from tensorfold.cuda.expert_transfer import plan_expert_transfers
from tensorfold.families import gemma4
from tensorfold.families.gemma4.sm70 import engine, expert_startup
from tests.gemma4_tiny import TINY


class Store:
    def __init__(self):
        self.cv = Condition()
        self.data = {}

    def set(self, key, value):
        with self.cv:
            self.data[key] = value.encode() if isinstance(value, str) else value
            self.cv.notify_all()

    def wait(self, keys, timeout):
        with self.cv:
            if not self.cv.wait_for(lambda: all(key in self.data for key in keys), 7):
                raise TimeoutError(f"unmatched startup phase: {keys}")

    def get(self, key):
        with self.cv:
            return self.data[key]

    def delete_key(self, key):
        with self.cv:
            return self.data.pop(key, None) is not None


def checkpoint(root: Path):
    raw = {
        **TINY, "hidden_activation": "gelu_pytorch_tanh", "rms_norm_eps": 1e-6,
        "max_position_embeddings": 262_144, "num_experts": 128, "top_k_experts": 8,
        "moe_intermediate_size": 704, "hidden_size": 2816, "num_attention_heads": 16,
        "num_key_value_heads": 8, "num_global_key_value_heads": 2, "head_dim": 256, "global_head_dim": 512,
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1_000_000, "partial_rotary_factor": 0.5},
        },
    }
    (root / "config.json").write_text(json.dumps(raw))
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"tensor.a": "a.safetensors", "tensor.b": "b.safetensors"},
    }))
    (root / "a.safetensors").write_bytes(b"exact target shard A")
    (root / "b.safetensors").write_bytes(b"exact target shard B")
    return raw


def cohort(etp=4):
    store = Store()
    return [SimpleNamespace(rank=rank, world=8, comm=SimpleNamespace(store=store),
                            expert_tensor_parallel_size=etp, _expert_balance_history=None)
            for rank in range(8)]


def rank_results(engines, action):
    def run(item):
        try:
            return action(item)
        except BaseException as error:
            return error

    with ThreadPoolExecutor(max_workers=8) as workers:
        return list(workers.map(run, engines))


@pytest.mark.parametrize("etp", [1, 2, 4])
def test_resume_requires_one_writer_and_one_exact_checkpoint_read(tmp_path, etp):
    raw = checkpoint(tmp_path)
    sidecar = tmp_path / "balance.json"
    first = cohort(etp)
    observed = rank_results(first, lambda item: expert_startup.prepare_expert_startup(item, tmp_path, raw, sidecar))
    assert all(isinstance(row, expert_startup.ExpertStartup) for row in observed), observed
    assert sum(row.authority.bytes_read for row in observed) == sum(
        (tmp_path / name).stat().st_size for name in ("config.json", "model.safetensors.index.json",
                                                     "a.safetensors", "b.safetensors"))
    assert all(row.authority.bytes_read == 0 for row in observed[1:])
    assert len({row.authority.model_prefix for row in observed}) == 1
    assert all(row.source[1] == (tmp_path / "a.safetensors", tmp_path / "b.safetensors") for row in observed)
    assert all(item._expert_balance_history is None for item in first[1:])
    writer = first[0]._expert_balance_history
    epoch, identity = writer.placement_snapshot()
    assert epoch == 0 and all((row.epoch, row.placement) == (0, identity) for row in observed)
    moved = list(identity[0])
    other = 128 // (8 // etp)
    moved[0], moved[other] = moved[other], moved[0]
    selection = (tuple(moved), *identity[1:])
    assert writer.commit_live_placement(plan_expert_transfers(identity, selection, etp=etp), expected_epoch=0) == 1
    writer.close()

    resumed = cohort(etp)
    rows = rank_results(resumed, lambda item: expert_startup.prepare_expert_startup(item, tmp_path, raw, sidecar))
    assert all(isinstance(row, expert_startup.ExpertStartup) for row in rows), rows
    assert all((row.epoch, row.placement) == (1, selection) for row in rows)
    resumed[0]._expert_balance_history.close()

    (tmp_path / "b.safetensors").write_bytes(b"changed target shard")
    refused = rank_results(cohort(etp), lambda item: expert_startup.prepare_expert_startup(item, tmp_path, raw, sidecar))
    assert all(isinstance(row, ValueError) and "another checkpoint" in str(row) for row in refused), refused


def test_path_disagreement_alias_and_bad_signed_epoch_refuse_before_weights(tmp_path):
    raw = checkpoint(tmp_path)
    state = tmp_path / "balance.json"
    refused = rank_results(
        cohort(), lambda item: expert_startup.prepare_expert_startup(
            item, tmp_path, raw, tmp_path / "alternate.json" if item.rank == 7 else state),
    )
    assert all(isinstance(row, ValueError) and "matching history path" in str(row) for row in refused), refused
    assert not state.exists()

    failed = rank_results(
        cohort(), lambda item: expert_startup.prepare_expert_startup(item, tmp_path, raw, tmp_path / "a.safetensors"),
    )
    assert all(isinstance(row, ValueError) and "must not alias" in str(row) for row in failed), failed
    assert (tmp_path / "a.safetensors").read_bytes() == b"exact target shard A"

    first = cohort()
    good = rank_results(first, lambda item: expert_startup.prepare_expert_startup(item, tmp_path, raw, state))
    assert all(isinstance(row, expert_startup.ExpertStartup) for row in good), good
    first[0]._expert_balance_history.close()
    data = json.loads(state.read_text())
    data["epoch"] = 1 << 63
    state.write_text(json.dumps(data))
    subsequent = cohort()
    refused = rank_results(subsequent, lambda item: expert_startup.prepare_expert_startup(item, tmp_path, raw, state))
    assert all(isinstance(row, ValueError) and "invalid Gemma expert startup" in str(row) for row in refused), refused
    subsequent[0]._expert_balance_history.close()


def test_loaded_source_change_is_an_agreed_failure(tmp_path):
    raw = checkpoint(tmp_path)
    ranks = cohort()
    observed = rank_results(ranks, lambda item: expert_startup.prepare_expert_startup(
        item, tmp_path, raw, tmp_path / "state.json"))
    assert all(isinstance(row, expert_startup.ExpertStartup) for row in observed), observed
    try:
        (tmp_path / "b.safetensors").write_bytes(b"new shard")
        refused = rank_results(ranks, lambda item: expert_startup.finish_expert_startup(item, observed[item.rank]))
        assert all(isinstance(row, ValueError) and "execution input changed" in str(row) for row in refused), refused
    finally:
        ranks[0]._expert_balance_history.close()


def test_parsed_config_is_checked_against_captured_content(tmp_path):
    raw = checkpoint(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({**raw, "rms_norm_eps": 1e-5}))
    ranks = cohort()
    refused = rank_results(ranks, lambda item: expert_startup.prepare_expert_startup(
        item, tmp_path, raw, tmp_path / "state.json"))
    assert all(isinstance(row, ValueError) and "changed during startup" in str(row) for row in refused), refused
    assert not (tmp_path / "state.json").exists()


def test_loaded_startup_publishes_one_inactive_observer_and_retires_store(tmp_path, monkeypatch):
    from tensorfold.cuda.sm70 import expert_observer
    from tensorfold.families.gemma4.sm70 import expert_movement

    raw = checkpoint(tmp_path)
    ranks = cohort()
    state = tmp_path / "state.json"
    observed = rank_results(ranks, lambda item: expert_startup.prepare_expert_startup(item, tmp_path, raw, state))
    assert all(isinstance(row, expert_startup.ExpertStartup) for row in observed), observed
    for item in ranks:
        item.comm.device = object()
        item.w = SimpleNamespace(config=expert_startup.Config.from_dict(raw))
    monkeypatch.setattr(expert_movement, "ExpertMover", lambda w, comm, **options: SimpleNamespace(**options))
    monkeypatch.setattr(expert_observer, "ExpertObserver", lambda device, history, **options: SimpleNamespace(
        device=device, history=history, **options))

    try:
        completed = rank_results(ranks, lambda item: expert_startup.finish_expert_startup(item, observed[item.rank]))
        assert completed == [None] * 8
        assert not ranks[0].comm.store.data
        for rank, item in enumerate(ranks):
            live = item.live_expert_placement
            assert live.epoch == observed[rank].epoch and live.mover.placement == observed[rank].placement
            assert hasattr(item, "expert_observer") is (rank == 0)
        leader = ranks[0]
        observer = leader.expert_observer
        assert observer.history is leader._expert_balance_history
        assert (observer.layers, observer.experts, observer.top_k) == (raw["num_hidden_layers"], 128, 8)
        assert observer.after_flush == leader.expert_maintenance.after_flush
    finally:
        ranks[0]._expert_balance_history.close()


def test_cli_option_is_experimental_gemma_tp8_only_and_forwarded(tmp_path, monkeypatch):
    from tensorfold import families

    argv = ["serve", str(tmp_path), "--backend", "cuda", "--master", "127.0.0.1",
            "--expert-balance-state", str(tmp_path / "state.json"), "--no-drafts"]
    family = SimpleNamespace(model_type="gemma4_text", package=gemma4)
    with pytest.raises(ValueError, match="requires Gemma 4 NVFP4"):
        serve_options.check(cli.build_parser().parse_args(argv), family, "cuda", config_dir=tmp_path)
    args = cli.build_parser().parse_args([*argv, "--tp", "8"])
    serve_options.check(args, family, "cuda", config_dir=tmp_path)
    with pytest.raises(ValueError, match="requires Gemma 4 NVFP4"):
        serve_options.check(args, SimpleNamespace(model_type="qwen4_exp"), "cuda", config_dir=tmp_path)
    monkeypatch.setattr(families, "read_config", lambda _: {
        "model_type": "gemma4_text", "quantization_config": {"quant_method": "compressed-tensors"},
    })
    monkeypatch.setattr(engine, "Gemma4SM70Engine", lambda _, **options: options)
    assert "expert_balance_state" not in gemma4.cuda_engine(tmp_path, tp=8)
    result = gemma4.cuda_engine(tmp_path, tp=8, expert_balance_state=args.expert_balance_state)
    assert result["expert_balance_state"] == args.expert_balance_state


@pytest.mark.parametrize("attach_observer", [False, True])
def test_startup_failure_notifies_first_and_closes_writer_once(monkeypatch, tmp_path, attach_observer):
    from tensorfold.cuda import cohort as notifier

    calls = []
    primary = ValueError("rank startup refused")
    monkeypatch.setattr(notifier, "report_startup_failure", lambda error: calls.append(("report", error)))
    monkeypatch.setattr(notifier, "notify_failure", lambda: calls.append("notify"))

    def fail(self, _directory, **options):
        self.comm = SimpleNamespace(close=lambda *, abort: calls.append(("comm", abort)))
        self.pipes = SimpleNamespace(close=lambda: calls.append("pipes"))
        self._expert_balance_history = SimpleNamespace(close=lambda: calls.append("writer"))
        if attach_observer:
            def retire_failed():
                calls.append("observer")
                self._expert_balance_history.close()

            self.expert_observer = SimpleNamespace(retire_failed=retire_failed)
        raise primary

    monkeypatch.setattr(engine.Gemma4SM70Engine, "_initialize", fail)
    with pytest.raises(ValueError) as caught:
        engine.Gemma4SM70Engine(tmp_path, rank=0, tp=8, master="127.0.0.1", master_port=30000)
    assert caught.value is primary
    cleanup = ["observer", "writer"] if attach_observer else ["writer"]
    assert calls == [("report", primary), "notify", *cleanup, "pipes", ("comm", True)]
