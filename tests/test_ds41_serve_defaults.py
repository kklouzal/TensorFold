"""A DeepSeek-V4.1 launch that leaves options out gets the settings in daily use (deploy/v100/ds41/serve.sh)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from providerone import cli, families, serve_options
from providerone.families import deepseek_v4

CONTEXT = 1 << 20


@pytest.fixture
def model(tmp_path, monkeypatch):
    """A model folder whose shards, and the drafter beside them, lie elsewhere."""
    root, shards = tmp_path / "model", tmp_path / "shards"
    root.mkdir(), shards.mkdir()
    (shards / "one.gguf").touch(), (shards / "V4.1-DSpark.gguf").touch()
    (root / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "gguf_file": str(shards / "one.gguf")}))
    monkeypatch.setattr(families, "read_config", lambda directory: json.loads((Path(directory) / "config.json").read_text()))
    monkeypatch.setattr(deepseek_v4, "rope_parameters", lambda *_: type("Rope", (), {"context_limit": CONTEXT}))
    return root


def chosen(root, *flags, tp="8"):
    args = cli.build_parser().parse_args(["serve", str(root), "--tp", tp, *flags])
    return deepseek_v4.cuda_serve_defaults(args, root)


def test_a_bare_launch_gets_the_speed_settings_of_serve_sh(model):
    script = (Path(__file__).parents[1] / "deploy/v100/ds41/serve.sh").read_text()
    # What the script sets for speed and the launch does not choose is the engine's own default already, or a folder's.
    same = {"--expert-tensor-parallel-size": "4", "--mtp-drafts": "5", "--context": str(CONTEXT)}
    got = chosen(model)
    for flag in ("parallel", "kv-full-windows", "kv-dtype", "prefix-pin-ttl", "prefix-pin-slots", "draft-method", "max-tokens"):
        value = re.search(rf"--{flag} (\S+)", script).group(1)
        mine = got[flag.replace("-", "_")]
        assert (float(value) == mine if isinstance(mine, float) else value == str(mine)), flag
    for flag, value in same.items():
        assert f"{flag} {value}" in script
    assert f"DS41_HOST_BYTES:-{deepseek_v4.HOST_BYTES}" in script and deepseek_v4.DS41_CUDA_DSPARK_DEPTH == 5
    assert got["drafter"].endswith("shards/V4.1-DSpark.gguf")


def test_an_option_that_was_given_stays(model):
    got = chosen(model, "--parallel", "4", "--kv-full-windows", "2", "--prefix-pin-ttl", "0", "--max-tokens", "99", "--no-drafts")
    assert got == {"prefix_pin_slots": 16, "kv_dtype": deepseek_v4.ROTOR_KV_DTYPE}
    assert chosen(model, "--kv-full-windows", "20")["parallel"] == "20"
    assert "parallel" not in chosen(model, "--kv-full-windows", "auto")
    assert chosen(model, "--drafter", "/other.gguf")["draft_method"] == "dspark"
    assert chosen(model, tp="1") == {}


@pytest.mark.parametrize("flags", [("--context", "131072"), ("--no-graphs",), ("--yarn-factor", "8"), ("--kv-dtype", "bf16")])
def test_what_the_pool_refuses_goes_without_pool_and_drafts_and_says_so(model, capsys, flags):
    got = chosen(model, *flags)
    assert not got.keys() & {"kv_full_windows", "parallel", "draft_method", "drafter"}
    assert "replies are slower" in capsys.readouterr().out
    assert "slower" not in (chosen(model, *flags, "--no-drafts"), capsys.readouterr().out)[1]
    args = cli.build_parser().parse_args(["serve", str(model), "--tp", "8", *flags, "--drafter", str(model.parent / "shards/V4.1-DSpark.gguf")])
    vars(args).update(deepseek_v4.cuda_serve_defaults(args, model))             # a drafter given by name is not dropped
    with pytest.raises(ValueError, match="the model's whole context"):
        serve_options.check(args, SimpleNamespace(model_type="deepseek_v41", package=deepseek_v4, title="x"), model)


def test_a_drafter_linked_from_the_hugging_face_cache_keeps_its_name(model, tmp_path):
    (tmp_path / "blob").touch()
    link = tmp_path / "shards/V4.1-DSpark.gguf"
    link.unlink(), link.symlink_to(tmp_path / "blob")
    assert chosen(model)["drafter"] == str(link)            # serve_options.check wants the suffix
    (tmp_path / "blob").unlink()
    assert "drafter" not in chosen(model)


def test_mtp_drafts_0_turns_drafting_off(model, capsys):
    assert "draft_method" not in chosen(model, "--mtp-drafts", "0") and "slower" not in capsys.readouterr().out


def test_the_checkpoints_own_reply_limit_goes_first(model):
    (model / "generation_config.json").write_text('{"max_new_tokens": 8192}')
    assert "max_tokens" not in chosen(model) and chosen(model, "--max-tokens", "9").get("max_tokens") is None


def test_no_drafter_or_two_of_them_is_said_aloud(model, capsys):
    (model / "Other-DSpark.gguf").touch()
    assert "drafter" not in chosen(model) and "no draft model" in capsys.readouterr().out


def test_the_host_tier_leaves_room_for_the_engram_table(monkeypatch):
    from providerone.cuda import capacity
    from providerone.families.deepseek_v4.cuda.prefix import default_host_bytes

    for available, engram, expected in ((334, 103, 128), (213, 103, 66), (100, 103, 0)):
        monkeypatch.setattr(capacity, "_meminfo", lambda a=available: {"MemAvailable": a << 30, "MemTotal": a << 30})
        assert default_host_bytes(engram << 30) == expected << 30
    monkeypatch.setattr(capacity, "_meminfo", lambda: None)
    assert default_host_bytes(0) == 0


def test_the_launcher_allows_for_the_models_own_tier(model, tmp_path):
    from tools import launch_cuda_tp as launcher

    assert launcher.default_host_bytes([str(model), "--parallel", "8"]) == deepseek_v4.HOST_BYTES
    assert launcher.default_host_bytes(["owner/name", str(tmp_path)]) == launcher.DEFAULT_HOST_BYTES
