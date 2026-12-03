"""Snapshot identities include prompt kernels, their modes, and library versions."""

from importlib import metadata
from types import SimpleNamespace

from tensorfold import cli, families
from tensorfold.families import qwen4_exp
from tensorfold.server import app
from tests.cli_server_fixture import prepared_tokenizer
from tests.mlx_host_protocol_fakes import mlx_host_protocol as _mlx_host_protocol  # noqa: F401 (pytest registration)


def test_snapshot_identity_changes_with_mlx_lm_version(monkeypatch, tmp_path, mlx_host_protocol):
    (tmp_path / "config.json").write_text('{"model_type":"fake"}')
    (tmp_path / "model.safetensors").write_bytes(b"owned host-only identity fixture")
    tokenizer = prepared_tokenizer(tmp_path)
    captured = []

    class Captured(Exception):
        pass

    def capture(*args, **kwargs):
        assert args[1] is tokenizer and tokenizer.eos_token_ids == (2,)
        captured.append(kwargs["model_id"])
        raise Captured

    monkeypatch.setattr(app, "ChatApp", capture)
    monkeypatch.setattr(families, "kernel_version", lambda *args: "fixed-kernels")
    family = SimpleNamespace(title="fake", model_type="fake", package=SimpleNamespace(load=lambda *a, **k: (None, tokenizer)))
    args = cli.build_parser().parse_args(["serve", str(tmp_path), "--no-drafts", "--prompt-cache-gib", "0"])
    for version in ("0.31.3", "0.31.4"):
        monkeypatch.setattr(metadata, "version", lambda name, value=version: value)
        try:
            cli._serve_mlx(args, family, tmp_path, 0, [], 1 << 30)
        except Captured:
            pass
    assert len(captured) == 2 and captured[0] != captured[1]
    assert "mlx_lm=0.31.3" in captured[0] and "mlx_lm=0.31.4" in captured[1]


def test_snapshot_identity_names_the_gpu_generation(monkeypatch, tmp_path, mlx_host_protocol):
    # the generation selects kernels with other bits (M5 lane matmuls, per-row kernels before): a snapshot
    # directory carried to another Mac must miss
    from tensorfold.kernels import device

    (tmp_path / "config.json").write_text('{"model_type":"fake"}')
    (tmp_path / "model.safetensors").write_bytes(b"owned host-only identity fixture")
    tokenizer = prepared_tokenizer(tmp_path)
    captured = []

    class Captured(Exception):
        pass

    def capture(*args, **kwargs):
        captured.append(kwargs["model_id"])
        raise Captured

    monkeypatch.setattr(app, "ChatApp", capture)
    monkeypatch.setattr(families, "kernel_version", lambda *args: "fixed-kernels")
    family = SimpleNamespace(title="fake", model_type="fake", package=SimpleNamespace(load=lambda *a, **k: (None, tokenizer)))
    args = cli.build_parser().parse_args(["serve", str(tmp_path), "--no-drafts", "--prompt-cache-gib", "0"])
    for generation in (16, 17):
        monkeypatch.setattr(device, "generation", lambda value=generation: value)
        try:
            cli._serve_mlx(args, family, tmp_path, 0, [], 1 << 30)
        except Captured:
            pass
    assert len(captured) == 2 and "|gpu=g16|" in captured[0] and "|gpu=g17|" in captured[1]


def test_flash_prompt_attention_mode_changes_the_family_key(monkeypatch):
    family = families.families()["qwen4_exp"]
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(kernel_select=False))])
    dense = families.kernel_version(family, model)
    model.layers[0].self_attn.kernel_select = True
    sparse = families.kernel_version(family, model)
    assert dense != sparse
    monkeypatch.setenv("TF_FLASH_FUSED", "0")
    assert families.kernel_version(family, model) == sparse
    assert callable(qwen4_exp.kernel_version)


def test_flash_key_still_tracks_kernel_sources(monkeypatch):
    family = families.families()["qwen4_exp"]
    before = families.kernel_version(family, None)
    monkeypatch.setattr(qwen4_exp, "KERNEL_VERSION", "test-revision")
    assert families.kernel_version(family, None) != before


def test_flash_key_carries_the_prefill_key():
    family = families.families()["qwen4_exp"]
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(kernel_select=True))],
                            prefill_key="flash-prefill=fast;architecture=x;matmul=custom")
    fast = families.kernel_version(family, model)
    model.prefill_key = "flash-prefill=mlx"
    assert families.kernel_version(family, model) != fast and "prompt_attention=1" in fast


def test_flash_key_carries_the_decode_key():
    # the decode-path kernels (dense route, fused stack) set the bits of every window up to fused_rows rows
    family = families.families()["qwen4_exp"]
    model = SimpleNamespace(layers=[], prefill_key="flash-prefill=mlx", decode_key="flash-decode=dense:lane;fused:1")
    lane = families.kernel_version(family, model)
    model.decode_key = "flash-decode=dense:rows;fused:1"
    assert families.kernel_version(family, model) != lane and lane.endswith("|flash-decode=dense:lane;fused:1")
