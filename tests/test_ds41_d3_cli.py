import json

import pytest

from tensorfold import cli, families
from tensorfold.families import deepseek_v4


@pytest.fixture
def config(tmp_path):
    from tensorfold.families.deepseek_v4.cuda.vision import IMAGE_TOKEN_ID, _VISION_CONFIG

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v41",
        "gguf_file": "backbone.gguf",
        "vision_config": _VISION_CONFIG,
        "image_token_id": IMAGE_TOKEN_ID,
    }))
    (model / "backbone.gguf").touch()
    draft = tmp_path / "dspark"
    draft.mkdir()
    return model, draft


def command(model, draft):
    return ["serve", str(model), "--backend", "cuda", "--tp", "8", "--master", "127.0.0.1",
            "--kv-dtype", deepseek_v4.ROTOR_KV_DTYPE, "--kv-full-windows", "auto", "--context", "1048576",
            "--draft-method", "dspark", "--drafter", str(draft)]


@pytest.mark.parametrize("vision_flags", [[], ["--vision"]])
@pytest.mark.parametrize("fixed_depth", [None, 1, 2, 3, 4, 5])
def test_full_window_dspark_uses_the_local_draft_bundle(config, monkeypatch, vision_flags, fixed_depth):
    from tensorfold.families.deepseek_v4.cuda import engine

    model, draft = config
    depth_flags = (["--mtp-drafts", "5"] if fixed_depth is None
                   else ["--dspark-fixed-depth", str(fixed_depth)])
    args = cli.build_parser().parse_args([*command(model, draft), *depth_flags, *vision_flags])
    cli._check_serve_options(args, families.detect(model), "cuda", model)
    monkeypatch.setattr(engine, "DS41Engine", lambda path, **options: (path, options))
    path, options = deepseek_v4.cuda_engine(model, drafter=args.drafter, draft_method=args.draft_method,
                                            mtp_drafts=args.mtp_drafts, dspark_fixed_depth=args.dspark_fixed_depth,
                                            tp=8, context=args.context,
                                            kv_full_windows=args.kv_full_windows, kv_dtype=args.kv_dtype,
                                            **cli._vision_options(args))
    assert path == model and options["context"] == 1048576
    assert options["draft_root"] == draft and options["dspark_fixed_depth"] == fixed_depth
    assert options["kv_full_windows"] == "auto" and options.get("vision", False) == bool(vision_flags)


@pytest.mark.parametrize(("opts", "message"), [
    (["--mtp-drafts", "3"], "stream-count depth schedule"),
    (["--dspark-fixed-depth", "0"], "requires an integer from 1 through 5"),
    (["--dspark-fixed-depth", "6"], "requires an integer from 1 through 5"),
    (["--dspark-fixed-depth", "5", "--mtp-drafts", "5"], "cannot be combined"),
    (["--dspark-fixed-depth", "2", "--draft-method", "none"], "requires DeepSeek-V4.1 CUDA"),
    (["--no-drafts"], "cannot use --no-drafts"),
    (["--drafter", "auto"], "local FT bundle"),
    (["--drafter", "nonexistent-local-fixture"], "local FT bundle"),
    (["--kv-dtype", "bf16"], "requires TP8 RotorQuant"),
    (["--no-graphs"], "CUDA graphs"),
    (["--yarn-factor", "2"], "native YaRN"),
])
def test_d3_refuses_unsupported_profiles(config, opts, message):
    model, draft = config
    args = cli.build_parser().parse_args([*command(model, draft), *opts])
    with pytest.raises(ValueError, match=message):
        cli._check_serve_options(args, families.detect(model), "cuda", model)


def test_ordinary_deepseek_does_not_construct_a_draft_owner(config, monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import engine

    model, draft = config
    monkeypatch.setattr(engine, "DS41Engine", lambda path, **options: options)
    options = deepseek_v4.cuda_engine(model, drafter=str(draft), tp=8)
    assert "draft_root" not in options and "dspark_fixed_depth" not in options


@pytest.mark.parametrize("etp", [1, 2])
def test_dspark_admits_lower_target_etp(config, etp):
    model, draft = config
    args = cli.build_parser().parse_args([*command(model, draft), "--expert-tensor-parallel-size", str(etp)])
    cli._check_serve_options(args, families.detect(model), "cuda", model)
