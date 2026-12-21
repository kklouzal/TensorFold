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
    cli._check_serve_options(args, families.detect(model), model)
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
        cli._check_serve_options(args, families.detect(model), model)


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
    cli._check_serve_options(args, families.detect(model), model)


BUILT_IN_DEPTHS = (5, 4, 4, 3, 3, 3, 3, 3, 2, 2, 3, 3)
PRODUCTION_DRAFT_ENV = {"TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH": "13",
                        "TENSORFOLD_DS41_EXPERIMENT_DRAFT_DEPTHS": "5,4,4,3,3,3,3,3,2,2,3,3",
                        "TENSORFOLD_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH": "2"}


def startup_options(config, monkeypatch, tmp_path, env, *flags):
    """The options DS41Engine resolves at startup (its rank-local ``_initialize`` arguments) from a production-style
    DSpark command line plus ``flags``, under exactly the draft experiment variables ``env``."""
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    model, _ = config
    for name in PRODUCTION_DRAFT_ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    args = cli.build_parser().parse_args([
        "serve", str(model), "--backend", "cuda", "--tp", "8", "--master", "127.0.0.1",
        "--kv-dtype", deepseek_v4.ROTOR_KV_DTYPE, "--parallel", "16", "--kv-full-windows", "1", "--context", "1048576",
        "--prefix-host-bytes", "137438953472", "--prefix-pin-ttl", "300", "--prefix-pin-slots", "16",
        "--expert-balance-state", str(tmp_path / "expert-balance.json"), "--vision", *flags])
    cli._check_serve_options(args, families.detect(model), model)
    captured = []
    monkeypatch.setattr(DS41Engine, "_initialize", lambda self, path, **options: captured.append(options))
    depth = {"mtp_drafts": args.mtp_drafts, "dspark_fixed_depth": args.dspark_fixed_depth}
    deepseek_v4.cuda_engine(model, drafter=args.drafter, draft_method=args.draft_method, tp=8, rank=0,
                            context=args.context, parallel=args.parallel, kv_full_windows=args.kv_full_windows,
                            kv_dtype=args.kv_dtype, expert_tensor_parallel_size=args.expert_tensor_parallel_size,
                            expert_balance_state=args.expert_balance_state, prefix_host_bytes=args.prefix_host_bytes,
                            prefix_pin_ttl=args.prefix_pin_ttl, prefix_pin_slots=args.prefix_pin_slots,
                            **depth, **cli._vision_options(args))
    (options,) = captured
    del options["startup"]          # a fresh resource owner per construction
    return options


@pytest.mark.parametrize("etp", ["4", "2", "1"])
def test_dspark_drafting_defaults_are_the_production_experiment_settings(config, monkeypatch, tmp_path, etp):
    flags = ("--draft-method", "dspark", "--drafter", str(config[1]), "--mtp-drafts", "5",
             "--expert-tensor-parallel-size", etp)
    built_in = startup_options(config, monkeypatch, tmp_path, {}, *flags)
    production = startup_options(config, monkeypatch, tmp_path, PRODUCTION_DRAFT_ENV, *flags)
    assert built_in == production
    assert built_in["draft_depths"] == BUILT_IN_DEPTHS and built_in["draft_bypass_width"] == (13, 2)


def test_dspark_drafting_experiment_variables_override_each_default(config, monkeypatch, tmp_path):
    flags = ("--draft-method", "dspark", "--drafter", str(config[1]), "--mtp-drafts", "5")
    resolved = lambda env, *more: (lambda o: (o["draft_depths"], o["draft_bypass_width"]))(
        startup_options(config, monkeypatch, tmp_path, env, *flags, *more))
    assert resolved({"TENSORFOLD_DS41_EXPERIMENT_DRAFT_DEPTHS": "5,3,3,3,2",
                     "TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH": "6",
                     "TENSORFOLD_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH": "3"}) == ((5, 3, 3, 3, 2), (6, 3))
    assert resolved({"TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH": "4"}) == (BUILT_IN_DEPTHS, (4, 2))
    assert resolved({"TENSORFOLD_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH": "1"}) == (BUILT_IN_DEPTHS, (13, 1))
    with pytest.raises(ValueError, match="DRAFT_DEPTHS must list 1 to 16 depths"):
        resolved({"TENSORFOLD_DS41_EXPERIMENT_DRAFT_DEPTHS": "5,6"})


def test_fixed_depth_calibration_keeps_its_former_bucket_without_a_bypass(config, monkeypatch, tmp_path):
    flags = ("--draft-method", "dspark", "--drafter", str(config[1]), "--dspark-fixed-depth", "2")
    options = startup_options(config, monkeypatch, tmp_path, {}, *flags)
    assert options["draft_depths"] == (5, 4, 3, 2, 1) and options["draft_bypass_width"] is None
    options = startup_options(config, monkeypatch, tmp_path, PRODUCTION_DRAFT_ENV, *flags)
    assert options["draft_depths"] == BUILT_IN_DEPTHS and options["draft_bypass_width"] == (13, 2)
    options = startup_options(config, monkeypatch, tmp_path, {"TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH": "6"},
                              *flags)
    assert options["draft_bypass_width"] == (6, 6)
    with pytest.raises(ValueError, match="FILL_BYPASS_WIDTH requires"):
        startup_options(config, monkeypatch, tmp_path, {"TENSORFOLD_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH": "2"},
                        *flags)


def test_ordinary_deepseek_has_no_draft_schedule_and_refuses_a_bypass(config, monkeypatch, tmp_path):
    options = startup_options(config, monkeypatch, tmp_path, {"TENSORFOLD_DS41_EXPERIMENT_DRAFT_DEPTHS": "5,4"})
    assert options["draft_depths"] == () and options["draft_bypass_width"] is None
    with pytest.raises(ValueError, match="draft bypass requires RotorQuant Q4 CUDA serving with DSpark"):
        startup_options(config, monkeypatch, tmp_path, {"TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH": "9"})


def test_long_prompt_experiments_are_off_unless_their_variables_are_set(config, monkeypatch, tmp_path):
    pool, parts = "TENSORFOLD_DS41_EXPERIMENT_PREFILL_POOL_KEYS", "TENSORFOLD_DS41_EXPERIMENT_SCAN_PARTS"
    resolved = lambda env: (lambda o: (o["prefill_pool_min"], o["scan_pauses"]))(
        startup_options(config, monkeypatch, tmp_path, env))
    monkeypatch.delenv(pool, raising=False)
    monkeypatch.delenv(parts, raising=False)
    assert resolved({}) == (None, 0)
    assert resolved({pool: "24576", parts: "8"}) == (24_576, 7)
    assert resolved({parts: "1"}) == (24_576, 0)         # one part: a scan that never pauses
    for name, value in ((pool, "0"), (pool, "-1"), (pool, "1048577"), (parts, "0"), (parts, "17"), (parts, "8.0")):
        with pytest.raises(ValueError, match=f"{name} must be an integer from 1 to"):
            resolved({pool: "24576", parts: "8", name: value})
