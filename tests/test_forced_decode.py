"""tools/quality_eval/forced_decode.py: which text is forced and how, and the judge of two results. No GPU is used."""

import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from tools.quality_eval import forced_decode

HERE = Path(forced_decode.__file__).parent


def arguments(**options):
    return SimpleNamespace(**{"corpus": HERE / "corpus-v2.ds41.tokens.json", "limit_documents": None, "split": False,
                              **options})


# ---------------------------------------------------------------- the documents

@pytest.fixture(scope="module")
def long_corpus(tmp_path_factory):
    """Stands for corpus-long2.ds41.tokens.json, which is built locally: 64 documents, as many as it has."""
    path = tmp_path_factory.mktemp("long") / "long.json"
    path.write_text(json.dumps({"documents": [{"id": f"long{i}", "kind": "x", "prompt": list(range(i, i + 4000)),
                                               "continuation": list(range(760))} for i in range(64)]}))
    return path


def test_the_run_forces_every_document_of_the_release_gate(long_corpus):
    documents = forced_decode.run_documents(arguments(long_corpus=long_corpus))
    long = [len(forced) for _, kind, _, forced in documents if kind == "long"]
    assert len(documents) == 321 and long == [1160] * 64
    # The gate forces 169,390 tokens; 74,230 of them are the real long documents'.
    assert sum(len(forced) for *_, forced in documents) - sum(long) == 169390 - 74230
    assert forced_decode.run_documents(arguments(long_corpus=long_corpus, limit_documents=5)) == documents[:5]


def test_the_prompt_pass_mixes_the_kinds_and_builds_long_chats(long_corpus):
    documents = forced_decode.rows_documents(arguments(long_corpus=long_corpus))
    assert len(documents) == 195 == len({name for name, *_ in documents})
    chats = [(prompt, forced) for _, kind, prompt, forced in documents if kind == "chat32k"]
    assert len(chats) == 8 and all(len(prompt) + len(forced) == 32768 for prompt, forced in chats)
    assert len({kind for _, kind, *_ in documents[:20]}) >= 5       # a short run sees most kinds


def small_corpora(tmp_path):
    """One document that ``run`` takes and one too short for it, and two long ones; ``rows`` takes the same."""
    def document(name, kind, prompt, forced):
        return {"id": name, "kind": kind, "prompt": [(i * 7 + len(name)) % 50 for i in range(prompt)],
                "continuation": [(i * 3 + 1) % 50 for i in range(forced)]}

    paths = tmp_path / "short.json", tmp_path / "long.json"
    paths[0].write_text(json.dumps({"documents": [document("a", "chat-code", 700, 90), document("b", "chat", 300, 5)]}))
    paths[1].write_text(json.dumps({"documents": [document(f"long{i}", "x", 1500 + i, 700) for i in range(9)]}))
    return {"corpus": paths[0], "long_corpus": paths[1]}


class Engine:
    """Stands for the engine: its scores depend only on the position and the token fed there."""

    def __init__(self, torch, chunk_error=0.0):
        self.torch, self.chunk_error, self.steps, self.slots = torch, chunk_error, [], {}

    def announce(self, op, slot, tokens=0):
        self.steps.append((op, slot, tokens))
        self.slots[slot] = []

    def step(self, entries, ids, rows, after=None):
        (slot, at, count), = entries
        assert at == len(self.slots[slot]) and count == len(ids) > 0        # nothing is skipped or fed twice
        self.slots[slot] += ids
        self.steps.append((slot, at, count, len(rows), after))
        if not rows:
            return None
        assert rows == list(range(count))
        torch = self.torch
        fed = torch.tensor([[at + row, ids[row]] for row in rows], dtype=torch.float32)
        scores = torch.sin(fed[:, :1] * 0.37 + fed[:, 1:] * 1.7 + torch.arange(50) * 0.9)
        return scores * (1 + self.chunk_error * slot)


@pytest.fixture
def ops(monkeypatch):
    """torch without a GPU, and the two operations' names in place of the engine's module."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    module = ModuleType("providerone.families.gemma4.sm70.ops")
    module.OP_ATTACH, module.OP_DETACH = "attach", "detach"
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return torch


def test_the_decode_path_forces_the_text_in_the_servers_rounds(tmp_path, ops):
    engine, out = Engine(ops), str(tmp_path / "a.npz")
    args = arguments(**small_corpora(tmp_path), out=out)
    forced_decode.run_rank(engine, args)
    assert engine.steps[:6] == [("attach", 0, 8192), (0, 0, 699, 0, None), (0, 699, 6, 6, None), (0, 705, 24, 24, None),
                                (0, 729, 16, 16, None), (0, 745, 32, 32, None)]
    with np.load(out) as saved:
        result = dict(saved)
    assert list(result["names"][:2]) == ["a", "long0"] and len(result["names"]) == 10       # "b" is too short
    first = result["doc"] == 0
    assert result["pos"][first].tolist() == list(range(700, 790))               # every forced token once, in order
    assert result["rows"][first].tolist() == [6] * 6 + [24] * 24 + [16] * 16 + [32] * 32 + [6] * 6 + [6] * 6
    # A token's score is the row before it: position 699 feeds the last prompt token.
    prompt, forced = forced_decode.run_documents(args)[0][2:]
    scores = ops.sin(ops.tensor(699 * 0.37 + prompt[-1] * 1.7) + ops.arange(50) * 0.9).log_softmax(-1)
    assert result["lp"][0] == pytest.approx(float(scores[forced[0]]), abs=1e-4)
    assert result["top"][0].tolist() == scores.topk(32).indices.tolist()


def test_the_prompt_pass_differs_only_in_the_rule(tmp_path, ops, capsys):
    engine, out = Engine(ops), str(tmp_path / "r")
    forced_decode.rows_rank(engine, arguments(**small_corpora(tmp_path), out=out))
    results = {}
    for rule in ("all", "rows", "points"):
        with np.load(f"{out}-{rule}.npz") as saved:
            results[rule] = dict(saved)
    assert all(np.array_equal(results["all"][name], results[rule][name]) for name in results["all"] for rule in results)
    number = list(results["all"]["names"]).index("a")
    assert results["all"]["rows"][results["all"]["doc"] == number].tolist() == list(range(1, 91))
    # Chunks of ``points`` end at the kept points; ``after`` is the distance to the next one. ``all`` never passes it.
    # The first prompt without its last token has 699 tokens: points at 399 and 466, for one at 233 would be too early.
    fills = [step for step in engine.steps if len(step) == 5 and step[3] == 0]
    assert {after for slot, *_, after in fills if slot == 0} == {None}
    assert {(1, 0, 699, 0, 0), (2, 0, 399, 0, 0), (2, 399, 67, 0, 0), (2, 466, 233, 0, 0)} <= set(fills)
    # A chat of 32,768 tokens, 512 of them forced: 32,255 are filled before the first forced round.
    assert {(1, 0, 8192, 0, 24063), (1, 24576, 7679, 0, 0), (0, 24576, 7679, 0, None)} <= set(fills)
    assert "prompts of 0-700 tokens: all " in capsys.readouterr().out


def test_split_keeps_the_chunks_equal(tmp_path, ops):
    engine = Engine(ops)
    forced_decode.rows_rank(engine, arguments(**small_corpora(tmp_path), out=str(tmp_path / "s"), split=True))
    fills = [step for step in engine.steps if len(step) == 5 and step[3] == 0]
    chunks = [sorted((at, count) for slot, at, count, *_ in fills if slot == number) for number in (0, 1)]
    assert chunks[0] == chunks[1] and {after for slot, *_, after in fills if slot == 0} == {None}
    assert (tmp_path / "s-split.npz").exists() and (tmp_path / "s-points.npz").exists()


# ---------------------------------------------------------------- starting the ranks

class Rank:
    started, codes = [], {}

    def __init__(self, command, env):
        self.command, self.env, self.returncode = command, env, None
        self.number = int(command[-1])
        self.started.append(self)

    def poll(self):
        self.returncode = self.codes.get(self.number, 0)
        return self.returncode

    wait = poll

    def kill(self):
        raise AssertionError("no rank is running")


@pytest.mark.parametrize(("codes", "expected"), [({}, 0), ({3: 1}, 2)])
def test_each_rank_gets_its_own_gpu_and_a_failed_one_fails_the_run(codes, expected, tmp_path, monkeypatch, capsys):
    launcher = ModuleType("launch_cuda_tp")
    launcher.RANK_NUMA_EXEC = ("numa", "--")
    monkeypatch.setitem(sys.modules, "launch_cuda_tp", launcher)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(forced_decode.subprocess, "Popen", Rank)
    monkeypatch.setattr(Rank, "started", [])
    monkeypatch.setattr(Rank, "codes", codes)
    (tmp_path / "long.json").write_text("{}")
    command = ["run", str(tmp_path), "out.npz", "--limit-documents", "3", "--long-corpus", str(tmp_path / "long.json")]
    assert forced_decode.main(command) == expected
    assert [rank.env["CUDA_VISIBLE_DEVICES"] for rank in Rank.started] == list("01234567")
    assert Rank.started[2].command == ["numa", "--", sys.executable, str(HERE / "forced_decode.py"), *command,
                                       "--rank", "2"]
    assert ("exit codes" in capsys.readouterr().err) == bool(codes)


@pytest.mark.parametrize("command", ["run", "rows"])
def test_a_missing_long_corpus_stops_before_any_gpu_work(command, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(forced_decode.subprocess, "Popen", Rank)
    monkeypatch.setattr(Rank, "started", [])
    long = tmp_path / "corpus-long2.ds41.tokens.json"
    assert forced_decode.main([command, str(tmp_path), "out", "--long-corpus", str(long)]) == 2 and not Rank.started
    said = capsys.readouterr().err
    assert said.count("\n") == 1 and f"{long} is missing" in said
    assert "run `python3 tools/quality_eval/build_corpora.py MODEL_DIR` first" in said
    long.write_text("{}")
    model = str(tmp_path / "absent")
    assert forced_decode.main([command, model, "out", "--long-corpus", str(long)]) == 2 and not Rank.started
    assert "absent does not exist" in capsys.readouterr().err


# ---------------------------------------------------------------- the judge

def result_file(path, loss=0.0, seed=1, documents=60, tokens=40, **changes):
    """Scores of known text; ``loss``: what is added to every token's loss, with some noise that differs by ``seed``."""
    base, noise = np.random.default_rng(0), np.random.default_rng(seed)
    count = documents * tokens
    logits = base.normal(size=(count, 32)) * 2
    logits.sort(axis=1)
    top_lp = np.log(0.9) + logits[:, ::-1] - np.log(np.exp(logits).sum(1, keepdims=True))
    lp = base.normal(-1.5, 0.5, count) - loss + noise.normal(0, 0.01, count) * (seed > 1)
    data = {"lp": lp.astype(np.float32), "top": np.tile(np.arange(32), (count, 1)), "top_lp": top_lp.astype(np.float32),
            "rows": np.tile([6, 24], count // 2).astype(np.int16), "doc": np.repeat(np.arange(documents), tokens),
            "pos": np.tile(np.arange(tokens), documents), "names": np.array([f"d{i}" for i in range(documents)]),
            "kinds": np.array(["chat", "long"] * (documents // 2))}
    np.savez(path, **{**data, **changes})
    return str(path)


def test_compare_passes_an_equal_version_and_fails_a_worse_one(tmp_path, capsys):
    a = result_file(tmp_path / "a.npz")
    same, worse = result_file(tmp_path / "b.npz", seed=2), result_file(tmp_path / "c.npz", loss=0.004, seed=3)
    better = result_file(tmp_path / "d.npz", loss=-0.004, seed=4)
    assert forced_decode.main(["compare", a, same]) == 0
    printed = capsys.readouterr().out
    assert printed.splitlines()[-1].startswith("PASS: the interval of all tokens ends at ")
    assert [line.split()[0] for line in printed.splitlines()[:5]] == ["all", "rows", "rows", "chat", "long"]
    assert forced_decode.main(["compare", a, worse]) == 1 and "FAIL: " in capsys.readouterr().out
    assert forced_decode.main(["compare", a, worse, "--limit", "0.006"]) == 0
    assert forced_decode.main(["compare", a, better]) == 0
    capsys.readouterr()
    assert forced_decode.main(["compare", a, a]) == 0
    assert "d +0.00000 [+0.00000, +0.00000]  kl 0.0000  top1 1.0000  same bits 1.000" in capsys.readouterr().out


def test_compare_measures_the_planted_loss_and_its_interval(tmp_path):
    sides = []
    for path in (result_file(tmp_path / "a.npz"), result_file(tmp_path / "b.npz", loss=0.004, seed=3)):
        with np.load(path) as saved:
            sides.append(dict(saved))
    comparison = forced_decode.Comparison(*sides)
    assert comparison.difference.mean() == pytest.approx(0.004, abs=0.0008)
    high = comparison.line("all", np.ones(len(sides[0]["lp"]), bool))
    assert comparison.difference.mean() < high < comparison.difference.mean() + 0.001


def test_a_loss_in_few_documents_widens_the_interval(tmp_path):
    """The tokens of one document are not independent: a loss of 0.1 in 3 of 60 documents is not 120 observations."""
    a = result_file(tmp_path / "a.npz")
    with np.load(a) as saved:
        side = dict(saved)
    other = {**side, "lp": side["lp"] - np.where(side["doc"] % 20 == 7, 0.1, 0).astype(np.float32)}
    comparison = forced_decode.Comparison(side, other)
    high = comparison.line("all", np.ones(len(side["lp"]), bool))
    spread = comparison.difference.std() / math.sqrt(len(side["lp"]))
    assert comparison.difference.mean() == pytest.approx(0.005, rel=1e-3)
    assert high > comparison.difference.mean() + 4 * 1.96 * spread


def test_compare_groups_the_prompt_pass_by_the_distance_from_the_prompt(tmp_path, capsys):
    rows = np.tile(np.arange(1, 301, dtype=np.int16), 8)
    files = [result_file(tmp_path / name, seed=seed, rows=rows) for name, seed in (("a.npz", 1), ("b.npz", 2))]
    assert forced_decode.main(["compare", *files]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split("  ")[0] for line in lines[1:4]] == ["tokens 1-64", "tokens 65-256", "tokens 257-512"]
    assert [int(line.split(" n ")[1].split()[0]) for line in lines[1:4]] == [512, 1536, 352]


def test_compare_refuses_other_text_and_missing_files(tmp_path, capsys):
    a = result_file(tmp_path / "a.npz")
    other = result_file(tmp_path / "b.npz", documents=20)
    assert forced_decode.main(["compare", a, other]) == 2 and forced_decode.main(["compare", a, "absent.npz"]) == 2
    (tmp_path / "text.npz").write_text("no archive")
    assert forced_decode.main(["compare", a, str(tmp_path / "text.npz")]) == 2
    (tmp_path / "cut.npz").write_bytes(Path(a).read_bytes()[:-100])
    assert forced_decode.main(["compare", a, str(tmp_path / "cut.npz")]) == 2
    assert capsys.readouterr().err.count("cannot do it: ") == 4


def test_coarse_kl_of_known_distributions():
    def side(probabilities):
        return {"top": np.arange(2)[None], "top_lp": np.log(np.array([probabilities]))}

    expected = 0.5 * math.log(0.5 / 0.25) + 0.3 * math.log(0.3 / 0.5) + 0.2 * math.log(0.2 / 0.25)
    assert forced_decode.coarse_kl(side([0.5, 0.3]), side([0.25, 0.5]), [0]) == pytest.approx(expected)
