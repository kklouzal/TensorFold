"""Gemma 4 single-GPU --kv-dtype RotorQuant: CLI/family/engine boundaries, no model or CUDA work."""

import json
from types import SimpleNamespace as NS

import pytest

from providerone import cli, families
from providerone.families import gemma4

Q8, Q4, H64 = "rotorquant8-norm", "rotorquant-iso64-norm4", "rotorquant-iso64-norm4-h64"


def raw(method="compressed-tensors", **changes):
    quant = ({"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"}
             if method == "compressed-tensors" else {"quant_method": "modelopt", "quant_algo": "NVFP4"})
    return {"model_type": "gemma4", "text_config": {"enable_moe_block": True}, "quantization_config": quant,
            **changes}


def family():
    return NS(title=gemma4.TITLE, model_type="gemma4", package=gemma4)


def test_help_names_the_single_gpu_formats(capsys):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["serve", "--help"])
    text = "".join(capsys.readouterr().out.split())        # argparse wraps lines, also at hyphens
    assert "CTNVFP4ononeGPU:bf16,rotorquant8-normorrotorquant-iso64-norm4" in text


@pytest.mark.parametrize("name", [Q8, Q4])
def test_serve_options_admit_both_formats_for_gemma(tmp_path, name):
    (tmp_path / "config.json").write_text(json.dumps(raw()))
    args = cli.build_parser().parse_args(["serve", str(tmp_path), "--kv-dtype", name, "--no-drafts"])
    cli._check_serve_options(args, family(), tmp_path)


@pytest.mark.parametrize("name", [None, Q8, Q4])
def test_family_forwards_only_a_rotorquant_selection(monkeypatch, tmp_path, name):
    from providerone.cuda import precision
    from providerone.families.gemma4.cuda import engine
    monkeypatch.setattr(families, "read_config", lambda *_: raw())
    monkeypatch.setattr(precision, "mode", lambda: precision.CHECKPOINT)
    seen = []
    monkeypatch.setattr(engine, "Gemma4Engine", lambda *args, **kwargs: seen.append(kwargs) or "loaded")
    options = {} if name is None else {"kv_dtype": name}
    assert gemma4.cuda_engine(tmp_path, drafter="owned/draft", drafter_bits=8, **options) == "loaded"
    assert seen[0].get("kv_dtype") == name


def test_v100_format_and_unknown_formats_are_refused_before_metadata(monkeypatch, tmp_path):
    monkeypatch.setattr(families, "read_config", lambda *_: pytest.fail("refused format read metadata"))
    for name in (H64, "rotorquant8", "int8"):
        with pytest.raises(ValueError, match="one GPU serves --kv-dtype"):
            gemma4.cuda_engine(tmp_path, kv_dtype=name)


def test_tp8_refuses_the_single_gpu_q4_format(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match=f"--tp 8 does not serve --kv-dtype {Q4}"):
        gemma4.cuda_engine(tmp_path, tp=8, kv_dtype=Q4)


def test_dense_e2b_refuses_rotorquant(monkeypatch, tmp_path):
    from providerone.families.gemma4.cuda import e2b_metadata
    monkeypatch.setattr(families, "read_config", lambda *_: raw())
    monkeypatch.setattr(e2b_metadata, "is_dense_gemma", lambda _: True)
    with pytest.raises(ValueError, match="dense E2B keeps BF16 KV"):
        gemma4.cuda_engine(tmp_path, kv_dtype=Q8)


@pytest.mark.parametrize("options", [{"global_trig": True}, {"global_cache": "k"}])
def test_engine_refuses_derived_bf16_tables_before_admission(tmp_path, options):
    from providerone.families.gemma4.cuda.engine import Gemma4Engine
    with pytest.raises(ValueError, match="BF16 raw rows"):
        Gemma4Engine(tmp_path, kv_dtype=Q8, **options)
