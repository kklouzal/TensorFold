"""DeepSeek-V4.1 SM70 startup helpers on CPU: the phase timeline and the parallel extension prebuild (every module's
``extension()`` runs once, concurrently; a build failure re-raises at ``wait``)."""

import sys
import threading
import time
import types

import pytest

from tensorfold.families.deepseek_v4.cuda.startup import Prebuild, Timeline


def _fake(name, seconds, error=None, calls=None):
    module = types.ModuleType(name)

    def extension():
        calls.append((name, threading.get_ident()))
        time.sleep(seconds)
        if error:
            raise error
    module.extension = extension
    sys.modules[name] = module
    return name


def test_timeline_phases_and_notes():
    clock = Timeline(3)
    with clock.phase("engram") as note:
        note[0] = "fill 1.0"
    clock.add("graphs", time.perf_counter(), 2.0)
    line = clock.line()
    assert line.startswith("[tensorfold] rank 3 startup (")
    assert "engram (fill 1.0) @" in line and "graphs @" in line and "2.0s" in line


def test_prebuild_runs_every_extension_once_in_parallel():
    calls = []
    names = [_fake(f"_ds41_fake_ext{i}", 0.2, calls=calls) for i in range(4)]
    clock = Timeline(0)
    started = time.perf_counter()
    prebuild = Prebuild(clock, names)
    prebuild.wait(names[0])
    prebuild.wait()
    assert time.perf_counter() - started < 0.6          # four 0.2 s builds at once, not one after another
    assert sorted(n for n, _ in calls) == sorted(names) and len({t for _, t in calls}) == 4
    assert "extensions (slowest _ds41_fake_ext" in clock.line()
    prebuild.wait()                                     # idempotent: no second timeline row
    assert clock.line().count("extensions (") == 1


def test_prebuild_reraises_a_build_failure():
    calls = []
    good, bad = _fake("_ds41_fake_good", 0.0, calls=calls), _fake("_ds41_fake_bad", 0.0, RuntimeError("nvcc"), calls)
    prebuild = Prebuild(Timeline(0), [good, bad])
    prebuild.wait(good)
    with pytest.raises(RuntimeError, match="nvcc"):
        prebuild.wait()


def test_deepseek_q4_and_yarn_flags_are_family_bound(tmp_path, monkeypatch):
    from tensorfold import cli, families
    from tensorfold.families import deepseek_v4
    from tensorfold.families.deepseek_v4.cuda.weights import Geometry

    (tmp_path / "config.json").write_text('{"model_type":"deepseek_v41"}')
    family = families.detect(tmp_path)
    monkeypatch.setattr(Geometry, "from_config", classmethod(lambda cls, raw: cls()))
    args = cli.build_parser().parse_args(["serve", str(tmp_path), "--backend", "cuda", "--tp", "8",
                                          "--master", "127.0.0.1", "--kv-dtype", "rotorquant-iso64-norm4-h64", "--yarn-factor", "2"])
    cli._check_serve_options(args, family, "cuda", tmp_path)
    rope = deepseek_v4.rope_parameters(tmp_path, args.yarn_factor)
    assert (args.kv_dtype, rope.factor, rope.context_limit) == ("rotorquant-iso64-norm4-h64", 2, 131_072)
    assert deepseek_v4.rope_parameters(tmp_path).factor == 16
    for invalid in (0.5, float("inf"), float("nan")):
        args.yarn_factor = invalid
        with pytest.raises(ValueError, match="YaRN factor"):
            cli._check_serve_options(args, family, "cuda", tmp_path)
    args.yarn_factor = None
    args.kv_dtype = "int4"
    with pytest.raises(ValueError, match="not --kv-dtype int4"):
        cli._check_serve_options(args, family, "cuda", tmp_path)


def test_deepseek_gguf_keeps_its_native_default_and_accepts_q4_yarn2(tmp_path, monkeypatch):
    import json

    from tensorfold import cli
    from tensorfold.families.deepseek_v4.cuda.weights import Geometry

    config = {"model_type": "deepseek_v41", "quantization_config": {"quant_method": "gguf"},
              "gguf_file": "backbone.gguf", "engram_file": "engram.gguf", "max_position_embeddings": 1_048_576}
    (tmp_path / "config.json").write_text(json.dumps(config))
    for name in ("gguf_file", "engram_file"):
        (tmp_path / config[name]).touch()
    monkeypatch.setattr(Geometry, "from_config", classmethod(lambda cls, raw: cls()))
    monkeypatch.setattr(cli.stacks, "start", lambda: None)
    supplied = []

    def serve(args, family, directory, context):
        assert family.model_type == "deepseek_v41" and directory == tmp_path
        supplied.append((args.kv_dtype, args.yarn_factor, context))
        return 0

    monkeypatch.setattr(cli, "_serve_cuda", serve)
    command = ["serve", str(tmp_path), "--backend", "cuda", "--tp", "8", "--master", "127.0.0.1",
               "--no-update-check"]
    parser = cli.build_parser()
    assert cli.cmd_serve(parser.parse_args(command)) == 0
    assert cli.cmd_serve(parser.parse_args([*command, "--kv-dtype", "rotorquant-iso64-norm4-h64", "--yarn-factor", "2",
                                           "--context", "65536"])) == 0
    assert supplied == [("bf16", None, 1_048_576), ("rotorquant-iso64-norm4-h64", 2.0, 65_536)]


@pytest.mark.parametrize("fault", [False, True])
def test_rotorquant_follower_detects_device_fault_while_its_pipe_is_idle(monkeypatch, fault):
    torch = pytest.importorskip("torch")
    from tensorfold.cuda import cohort
    from tensorfold.families.deepseek_v4.cuda import engine

    events = []
    frames = iter((engine._HEAD.pack(engine.OP_LAYERS, 1, 0, 0, 0), TimeoutError(), None))

    def receive(timeout):
        events.append(("receive", timeout))
        frame = next(frames)
        if isinstance(frame, TimeoutError):
            raise frame
        return frame

    def query():
        events.append(("query",))
        if fault:
            raise RuntimeError("device trap")
        return True

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: types.SimpleNamespace(query=query))
    monkeypatch.setattr(cohort, "notify_failure", lambda: events.append(("notify",)))
    follower = object.__new__(engine.DS41Engine)
    follower.target = types.SimpleNamespace(rotor_cache=object())
    follower.pipes = types.SimpleNamespace(receive=receive)
    follower._run = lambda op, first, *_: events.append(("run", op, first))
    if fault:
        with pytest.raises(RuntimeError, match="device trap"):
            follower.follow()
    else:
        follower.follow()
    expected = [("receive", engine.PIPE_TIMEOUT), ("run", engine.OP_LAYERS, 1),
                ("receive", engine.ROTOR_ERROR_POLL_S), ("query",)]
    assert events == expected + ([("notify",)] if fault else [("receive", engine.PIPE_TIMEOUT)])


@pytest.mark.parametrize("rank", [0, 1])
def test_engram_unmaps_after_device_retirement(monkeypatch, rank):
    torch = pytest.importorskip("torch")
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    e = object.__new__(DS41Engine)
    e._closed, e.rank, e.graphs = False, rank, object()
    actions = []

    def unmap():
        assert e.graphs is None
        actions.append("unmap")

    e.scheduler = types.SimpleNamespace(close=lambda: actions.append("drain")) if rank == 0 else None
    e.pipes = types.SimpleNamespace(send=lambda _: actions.append("stop peers"))
    e.engram = types.SimpleNamespace(close=unmap)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: actions.append("device fence"))
    e.close()
    e.close()
    assert actions == (["drain", "stop peers"] if rank == 0 else []) + ["device fence", "unmap"]


def test_engram_stays_mapped_if_device_retirement_fails(monkeypatch):
    torch = pytest.importorskip("torch")
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    e = object.__new__(DS41Engine)
    graph = object()
    e._closed, e.rank, e.graphs = False, 1, graph
    e.engram = types.SimpleNamespace(close=lambda: pytest.fail("released unretired mapping"))

    def fail():
        raise RuntimeError("device progress failed")

    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    with pytest.raises(RuntimeError, match="device progress failed"):
        e.close()
    assert e.graphs is graph


def _cold_chunk_engine(max_tokens):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from tensorfold.families.deepseek_v4.cuda.target import Target

    target = Target.__new__(Target)
    target.device = torch.device("cpu")
    target.g = SimpleNamespace(hc=4)
    target.w = SimpleNamespace(rank=0)
    target.slots = 3
    target.rotor_cache = object()
    target.engram_trace = None
    target.pool = SimpleNamespace(owned={0: list(range(160)), 1: list(range(160, 320))},
                                  layout=SimpleNamespace(block_size=64))

    class HashState:
        def __call__(self, ids, *_args, **_kwargs):
            return ids

        def commit_all(self, *_args):
            pass

    target.hash_state = HashState()
    target.embed = lambda ids: torch.zeros((len(ids), 4), dtype=torch.float16)
    target.layers = lambda _state, _stop, _marks: None
    return SimpleNamespace(target=target, graphs=None, slots=target.slots, units=2, part=None, layer_marks=None,
                           max_tokens=max_tokens, _end=lambda state, rows: state)


@pytest.mark.parametrize(
    "entries,token_count,max_tokens,expected",
    [
        ([(0, 0, 1023)], 1023, 8192, True),
        ([(0, 0, 1024)], 1024, 8192, True),
        ([(0, 0, 8192)], 8192, 8192, True),
        ([(0, 0, 8193)], 8193, 8193, False),
        ([(0, 0, 1025)], 1025, 1024, False),
        ([(0, 1, 8192)], 8192, 8192, False),
        ([(0, 0, 1024), (1, 0, 1)], 1025, 8192, False),
        ([(0, 0, 8)], 8, 8192, False),
        ([(0, 0, 1025)], 1024, 8192, False),
    ],
    ids=["old-short", "new-boundary", "max-chunk", "wider-private", "smaller-private",
         "resume", "mixed", "decode", "incomplete-entry"],
)
def test_engine_selects_legacy_operands_for_complete_cold_text_chunks(entries, token_count, max_tokens, expected):
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    engine = _cold_chunk_engine(max_tokens)
    result = DS41Engine._step(engine, entries, [1] * token_count, [])
    cold = result["shared"].get("rotor_cold_legacy")
    assert (cold is not None) is expected
    if cold is not None:
        assert cold["table"].tolist() == [list(range(-(-token_count // 64)))]
        assert cold["ring"].shape == (1, 128, 512)


def test_engine_media_and_resumed_steps_do_not_inherit_paused_cold_scratch():
    torch = pytest.importorskip("torch")
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine, F_IMAGE
    from tensorfold.families.deepseek_v4.cuda.vision import OUT_DIM

    engine = _cold_chunk_engine(8192)
    assert DS41Engine._step(engine, [(0, 0, 8192)], [1] * 8192, [], stop=1) is None
    paused, _ = engine.part
    cold = paused["shared"]["rotor_cold_legacy"]
    resumed = DS41Engine._step(engine, [(1, 128, 1024)], [1] * 1024, [])
    assert "rotor_cold_legacy" not in resumed["shared"]
    assert engine.part[0] is paused and paused["shared"]["rotor_cold_legacy"] is cold
    assert DS41Engine._layers(engine, -1) is None and engine.part is None

    engine.vocab = 129280
    engine.image_features = torch.zeros((1, OUT_DIM), dtype=torch.float16)
    engine.target.bias_vl = object()
    engine.target.embed = lambda ids: torch.zeros((len(ids), OUT_DIM), dtype=torch.float16)
    media = DS41Engine._step(engine, [(0, 0, 1024)], [1, engine.vocab] + [1] * 1022, [], stop=F_IMAGE)
    assert media["step"].image[1].item()
    assert "rotor_cold_legacy" not in media["shared"]
