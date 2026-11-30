import json

import pytest

from tensorfold import cli, families
from tensorfold.families import deepseek_v4


def draft_config(draft, width):
    (draft / "official/config.json").write_text(json.dumps({"text_config": {
        "hidden_size": 5120, "moe_intermediate_size": 2304, "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3, "dspark_target_layer_ids": [37, 38, 39], "dspark_block_size": width,
        "dspark_markov_rank": 256, "dspark_noise_token_id": 128799, "num_attention_heads": 64,
        "head_dim": 512, "q_lora_rank": 1280, "o_groups": 8, "o_lora_rank": 1024, "vocab_size": 129280,
        "sliding_window": 128, "hc_mult": 4, "num_nextn_predict_layers": 3, "swiglu_limit": 10.0,
        "routed_scaling_factor": 1.5,
    }}))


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
    (draft / "official").mkdir(parents=True)
    (draft / "ft").mkdir()
    draft_config(draft, 5)
    return model, draft


def command(model, draft):
    return ["serve", str(model), "--backend", "cuda", "--tp", "8", "--master", "127.0.0.1",
            "--kv-dtype", deepseek_v4.ROTOR_KV_DTYPE, "--kv-full-windows", "auto", "--context", "1048576",
            "--draft-method", "dspark", "--drafter", str(draft)]


@pytest.mark.parametrize("vision_flags", [[], ["--vision"]])
@pytest.mark.parametrize(("width", "fixed_depth"), [
    (5, None), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (7, None), (7, 7),
])
def test_full_window_dspark_uses_the_local_draft_bundle(config, monkeypatch, vision_flags, width, fixed_depth):
    from tensorfold.families.deepseek_v4.cuda import engine

    model, draft = config
    draft_config(draft, width)
    depth_flags = (["--mtp-drafts", str(width)] if fixed_depth is None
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
    assert options["draft_mtp_drafts"] == (width if fixed_depth is None else None)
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


@pytest.mark.parametrize(("width", "opts", "message"), [
    (5, ["--mtp-drafts", "7"], "stream-count depth schedule"),
    (7, ["--mtp-drafts", "5"], "stream-count depth schedule"),
    (7, ["--dspark-fixed-depth", "8"], "requires an integer from 1 through 7"),
    (6, [], "geometry"),
    (7.0, [], "geometry"),
])
def test_draft_depth_must_match_actual_bundle(config, width, opts, message):
    model, draft = config
    draft_config(draft, width)
    args = cli.build_parser().parse_args([*command(model, draft), *opts])
    with pytest.raises(ValueError, match=message):
        cli._check_serve_options(args, families.detect(model), "cuda", model)


def test_direct_engine_binds_the_configured_drafter_width_before_initialization(config, monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    model, draft = config
    draft_config(draft, 7)
    initialized = []
    monkeypatch.setattr(DS41Engine, "_initialize", lambda self, path, **options: initialized.append(options))
    flags = dict(rank=0, tp=8, serve=True, no_expert_balance=True, kv_full_windows=1, draft_root=draft)
    DS41Engine(model, dspark_fixed_depth=7, **flags)
    assert initialized[0]["draft_block"] == initialized[0]["dspark_fixed_depth"] == 7
    with pytest.raises(ValueError, match="stream-count depth schedule"):
        DS41Engine(model, draft_mtp_drafts=5, **flags)
    assert len(initialized) == 1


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
