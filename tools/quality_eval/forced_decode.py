"""Does a change to the DeepSeek-V4.1 target cost quality? Known text forced through the real engine on eight GPUs.

  forced_decode.py run MODEL_DIR OUT.npz [--limit-documents N] [--kv-dtype NAME] [--expert-tensor-parallel-size 4]
                   [--master-port 29700] [--corpus FILE] [--long-corpus FILE]
  forced_decode.py rows MODEL_DIR OUT-PREFIX [--split] [the same options]
  forced_decode.py compare A.npz B.npz [--limit 0.002]

Text that is forced does not depend on what the model would have said, so two versions see the same tokens and can be
compared token by token. That needs far fewer tokens than a comparison of answers.

run      The decode path. Each document's prompt is processed, then its known continuation goes through the target in
         rounds of 6 to 40 rows, the counts that drafting uses while serving (quality_eval.py's server path decodes with
         few rows a round). Saved for each token: its log probability, the 32 likeliest tokens and theirs. 321
         documents, 169,390 tokens; 6 to 11 minutes on eight V100s, model loading not included.
rows     The prompt path. Each document's prompt is processed several times in ONE engine, by different rules, and then
         the same text is forced in rounds of 32 rows, so nothing but the rule differs. One file OUT-PREFIX-RULE.npz
           each: all      every row runs every layer
           rows     as the server does it: rows that nothing reads are left out
           points   the same with three kept points inside the prompt, as prefix reuse leaves them
         --split    instead: "split" (the chunks of "points", every row in every layer) and "points"
         195 documents; 8 to 11 minutes on eight V100s. It also prints prompt tokens a second.
compare  Version B against version A on the same text. d is B's loss minus A's in nats a token (+0.001 is 0.1 %
         perplexity; negative: B is better), with a 95 % interval from whole documents, because the tokens of one
         document are not independent. PASS: the upper end of the interval of all tokens is at most --limit. FAIL: it is
         not, either because B is worse or because the text is too short to say. Groups and kinds are printed, not
         judged; so are KL (a lower bound), the share of equal first choices and the share of bit-identical scores.

The long documents are not in the repository. Build their file once, before the first run:
  python3 tools/quality_eval/build_corpora.py MODEL_DIR

Run ``run`` once with each version's own package and compare the files; the tool calls only the engine's step and
announce, so releases with those calls can be compared. It holds all eight GPUs: stop every server first. A pass cannot
show faults of sampling, drafting, grammar or the server: use tools/ds41_checks for those.

Exit code: 0 done or PASS, 1 FAIL, 2 a rank failed or a file cannot be used. ``compare`` needs numpy only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RANKS = 8
CONTEXT, PARALLEL = 65536, 16
ROUNDS = (6, 24, 16, 32, 6, 40, 8, 24, 6, 16, 32)       # one stream: 6 or 16 rows; two: 8; 6 to 8: 24 or 32; 12: 40
TOP = 32                                                # tokens kept for each position
RANK_WAIT_S = 15                                       # how long the other ranks may go on after one failed
RULES = {0: "all", 1: "rows", 2: "points"}              # engine slot: the prompt's rule
SPLIT_RULES = {0: "split", 1: "points"}
ROUND, CHUNK, CHAT = 32, 8192, 32768                    # ``rows``: tokens of a round, a prompt chunk, a long chat
SPEED_BANDS = ((0, 700), (700, 2700), (2700, 5400), (5400, 8300), (30000, 40000))       # prompt tokens


class Unusable(RuntimeError):
    """An input that cannot be used (exit code 2)."""


# ---------------------------------------------------------------- documents: (name, kind, prompt, forced text)

def corpora(args) -> tuple[list[dict], list[dict]]:
    """The documents of the short and of the long corpus."""
    return tuple(json.loads(path.read_text(encoding="utf-8"))["documents"] for path in (args.corpus, args.long_corpus))


def run_documents(args) -> list[tuple]:
    short, long = corpora(args)
    found = [(doc["id"], doc["kind"], doc["prompt"], doc["continuation"]) for doc in short
             if len(doc["prompt"]) <= 6000 and len(doc["continuation"]) >= 24]
    for doc in long:
        ids = doc["prompt"] + doc["continuation"]
        found.append((doc["id"], "long", ids[:1000], ids[1000:2160]))
    return found[:args.limit_documents]


def rows_documents(args) -> list[tuple]:
    short, long = corpora(args)
    found = [(doc["id"], doc["kind"], doc["prompt"], doc["continuation"][:256]) for doc in short
             if 256 <= len(doc["prompt"]) <= 6000 and len(doc["continuation"]) >= 24]
    whole = [(doc["id"], doc["prompt"] + doc["continuation"]) for doc in long]
    found += [(name, "long", ids[:-512], ids[-512:]) for name, ids in whole]
    for chat in range(8):                                   # long chats: other documents, then one that goes on
        last = whole[chat][1]
        before = [token for k in range(1, 40) for token in whole[(chat * 7 + k + 8) % len(whole)][1]]
        found.append((f"chat32k-{chat}", "chat32k", before[:CHAT - len(last)] + last[:-512], last[-512:]))
    if math.gcd(len(found), 73) != 1:
        raise Unusable(f"{len(found)} documents: the order needs a number that 73 does not divide")
    order = sorted(range(len(found)), key=lambda i: i * 73 % len(found))        # a limited run sees every kind
    return [found[i] for i in order][:args.limit_documents]


# ---------------------------------------------------------------- one rank

def open_engine(args):
    from providerone.families.deepseek_v4.cuda.engine import DS41Engine

    return DS41Engine(Path(args.model), rank=args.rank, tp=RANKS, master="127.0.0.1", master_port=args.master_port,
                      context=CONTEXT, parallel=PARALLEL, serve=False, prefix_host_bytes=0, kv_dtype=args.kv_dtype,
                      expert_tensor_parallel_size=args.expert_tensor_parallel_size, no_expert_balance=True)


class Scores:
    """What the forced tokens scored, in the form ``compare`` reads."""

    def __init__(self):
        self.columns = {name: [] for name in ("lp", "top", "top_lp", "rows", "doc", "pos")}

    def add(self, logits, wanted: list[int], document: int, first: int, rows) -> None:
        """``logits``: one row for each of the ``wanted`` tokens, the first at position ``first`` of document number
        ``document``; ``rows``: the group that ``compare`` puts each token in."""
        import numpy as np
        import torch

        scores = logits.float().log_softmax(-1)
        ids = torch.tensor(wanted, device=scores.device)[:, None]
        top_scores, top = scores.topk(TOP, -1)
        for name, column in (("lp", scores.gather(1, ids)[:, 0].cpu().numpy()), ("top", top.int().cpu().numpy()),
                             ("top_lp", top_scores.cpu().numpy()), ("rows", np.asarray(rows, np.int16)),
                             ("doc", np.full(len(wanted), document, np.int32)),
                             ("pos", np.arange(first, first + len(wanted), dtype=np.int32))):
            self.columns[name].append(column)

    def loss(self) -> tuple[int, float]:
        """(tokens so far, their mean loss)."""
        values = [float(-column.sum(dtype="float64")) for column in self.columns["lp"]]
        count = sum(len(column) for column in self.columns["lp"])
        return count, sum(values) / count

    def save(self, path: str, documents: list[tuple]) -> None:
        import numpy as np

        np.savez(path, **{name: np.concatenate(parts) for name, parts in self.columns.items()},
                 names=np.array([doc[0] for doc in documents]), kinds=np.array([doc[1] for doc in documents]))


def force(engine, slot: int, ids: list[int], at: int, sizes):
    """Force ``ids[at:]`` through ``slot`` in rounds of ``sizes`` rows. For each round: (its logits, the position of the
    first token they predict, those tokens)."""
    while at < len(ids) - 1:
        count = min(next(sizes), len(ids) - 1 - at)
        logits = engine.step([(slot, at, count)], ids[at:at + count], list(range(count)))
        at += count
        yield logits, at + 1 - count, ids[at + 1 - count:at + 1]


def run_rank(engine, args) -> None:
    """Rank 0 of ``run``."""
    import itertools

    from providerone.families.gemma4.sm70.ops import OP_ATTACH, OP_DETACH

    documents, scores, began = run_documents(args), Scores(), time.time()
    for number, (_, _, prompt, forced) in enumerate(documents):
        ids = prompt + forced
        engine.announce(OP_ATTACH, 0, 8192 if len(ids) < 8000 else 16384)
        at = len(prompt) - 1                                # the last prompt token opens the first round, as in serving
        engine.step([(0, 0, at)], ids[:at], [])
        for logits, first, wanted in force(engine, 0, ids, at, itertools.cycle(ROUNDS)):
            scores.add(logits, wanted, number, first, [len(wanted)] * len(wanted))
        engine.announce(OP_DETACH, 0)
        if number % 40 == 39 or number == len(documents) - 1:
            count, loss = scores.loss()
            print(f"{number + 1} documents, {count} tokens, loss {loss:.5f}, {time.time() - began:.0f} s", flush=True)
    scores.save(args.out, documents)


def fill_prompt(engine, slot: int, ids: list[int], rule: str) -> None:
    """Process the prompt ``ids`` in ``slot`` by ``rule``: chunks end at 8,192 tokens and at each kept point, and
    ``after`` tells the engine how many tokens follow the chunk before the next row that something reads."""
    size, points = len(ids), []
    if rule in ("points", "split"):
        points = sorted({point for point in (size // 3, 2 * size // 3, size - 300) if 256 <= point < size})
    start = 0
    while start < size:
        point = next((point for point in points if point > start), size)
        end = min(point, start + CHUNK)
        engine.step([(slot, start, end - start)], ids[start:end], [],
                    after=None if rule in ("all", "split") else point - end)
        start = end


def rows_rank(engine, args) -> None:
    """Rank 0 of ``rows``."""
    import itertools

    import numpy as np
    import torch

    from providerone.families.gemma4.sm70.ops import OP_ATTACH, OP_DETACH

    documents, rules, began = rows_documents(args), SPLIT_RULES if args.split else RULES, time.time()
    scores, fills = {slot: Scores() for slot in rules}, []          # fills: (prompt tokens, slot, seconds)

    def room(tokens):
        return (tokens + 63) // 64 * 64

    for _, _, prompt, _ in documents[:12]:                          # every shape once, before any time counts
        for slot, rule in rules.items():
            engine.announce(OP_ATTACH, slot, room(len(prompt)))
            fill_prompt(engine, slot, prompt, rule)
            engine.announce(OP_DETACH, slot)
    for number, (_, _, prompt, forced) in enumerate(documents):
        ids, at = prompt + forced, len(prompt) - 1
        for slot in ((number + turn) % len(rules) for turn in range(len(rules))):       # each rule comes first in turn
            engine.announce(OP_ATTACH, slot, room(len(ids)))
            torch.cuda.synchronize()
            start = time.perf_counter()
            fill_prompt(engine, slot, ids[:at], rules[slot])
            torch.cuda.synchronize()
            fills.append((at, slot, time.perf_counter() - start))
            for logits, first, wanted in force(engine, slot, ids, at, itertools.repeat(ROUND)):
                since = np.arange(first, first + len(wanted)) - len(prompt) + 1         # tokens since the prompt's end
                scores[slot].add(logits, wanted, number, first, np.minimum(since, 30000))
            engine.announce(OP_DETACH, slot)
        if number % 20 == 19 or number == len(documents) - 1:
            losses = ", ".join(f"{rule} loss {scores[slot].loss()[1]:.5f}" for slot, rule in rules.items())
            print(f"{number + 1} documents, {losses}, {time.time() - began:.0f} s", flush=True)
    for slot, rule in rules.items():
        scores[slot].save(f"{args.out}-{rule}.npz", documents)
    for low, high in SPEED_BANDS:
        speeds = []
        for slot, rule in rules.items():
            own = [(tokens, seconds) for tokens, ran, seconds in fills if ran == slot and low <= tokens < high]
            if own:
                speeds.append(f"{rule} {sum(t for t, _ in own) / sum(s for _, s in own):.0f} tok/s")
        if speeds:
            print(f"prompts of {low}-{high} tokens: {', '.join(speeds)}", flush=True)


def rank_main(args, work) -> int:
    import torch

    engine = open_engine(args)
    if args.rank:
        engine.follow()
        engine.close()
        return 0
    try:
        with torch.inference_mode():
            work(engine, args)
    finally:
        engine.close()
    return 0


def launch(args, argv: list[str], work) -> int:
    """Start this command once on each GPU, each rank bound to its GPU's NUMA node; or be one of those ranks."""
    if args.rank is not None:
        return rank_main(args, work)
    if not args.long_corpus.exists():
        raise Unusable(f"{args.long_corpus} is missing: run `python3 tools/quality_eval/build_corpora.py "
                       "MODEL_DIR` first")
    for path in (args.model, args.corpus):
        if not path.exists():
            raise Unusable(f"{path} does not exist")
    sys.path.insert(0, str(HERE.parent))
    from launch_cuda_tp import RANK_NUMA_EXEC

    command = [*RANK_NUMA_EXEC, sys.executable, str(Path(__file__).resolve()), *argv]
    ranks = [subprocess.Popen([*command, "--rank", str(rank)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank)))
             for rank in range(RANKS)]
    try:
        while any(rank.poll() is None for rank in ranks):
            if any(rank.returncode not in (None, 0) for rank in ranks):
                time.sleep(RANK_WAIT_S)
                break
            time.sleep(1)
    finally:
        for rank in ranks:
            if rank.poll() is None:
                rank.kill()
    codes = [rank.wait() for rank in ranks]
    if any(codes):
        raise Unusable(f"a rank failed; exit codes {codes}")
    return 0


# ---------------------------------------------------------------- compare

def coarse_kl(a: dict, b: dict, positions) -> float:
    """The mean KL divergence of B from A over A's likeliest tokens that B also lists, with the rest as one more
    outcome: a lower bound of the true one."""
    total = 0.0
    for i in positions:
        listed = dict(zip(b["top"][i], b["top_lp"][i]))
        shared = [(p, listed[token]) for token, p in zip(a["top"][i], a["top_lp"][i]) if token in listed]
        rest_a, rest_b = (1 - sum(math.exp(pair[side]) for pair in shared) for side in (0, 1))
        total += sum(math.exp(p) * (p - q) for p, q in shared)
        if rest_a > 1e-7 and rest_b > 1e-7:
            total += rest_a * math.log(rest_a / rest_b)
    return total / len(positions)


class Comparison:
    """Version B's scores against version A's on the same tokens."""

    SAMPLES, KL_POSITIONS = 4000, 20000

    def __init__(self, a: dict, b: dict):
        import numpy as np

        for name in ("names", "pos", "rows", "doc"):
            if not np.array_equal(a[name], b[name]):
                raise Unusable("the files do not hold the same forced text")
        self.a, self.b, self.rng = a, b, np.random.default_rng(0)
        self.difference = a["lp"].astype(np.float64) - b["lp"]

    def line(self, name: str, chosen) -> float | None:
        """Print one group of tokens; the upper end of its interval, None for an empty group."""
        import numpy as np

        a, b, count = self.a, self.b, int(chosen.sum())
        if not count:
            return None
        documents, difference = a["doc"][chosen], self.difference[chosen]
        sums = np.bincount(documents, difference, len(a["names"]))
        counts = np.bincount(documents, minlength=len(a["names"]))
        sums, counts = sums[counts > 0], counts[counts > 0]
        pick = self.rng.integers(0, len(sums), (self.SAMPLES, len(sums)))
        low, high = np.percentile(sums[pick].sum(1) / counts[pick].sum(1), [2.5, 97.5])
        some = self.rng.choice(np.flatnonzero(chosen), min(count, self.KL_POSITIONS), replace=False)
        perplexity = [math.exp(-side["lp"][chosen].mean()) for side in (a, b)]
        first = (a["top"][chosen][:, 0] == b["top"][chosen][:, 0]).mean()
        same = (a["lp"][chosen] == b["lp"][chosen]).mean()
        print(f"{name:18} n {count:7}  ppl {perplexity[0]:.4f} -> {perplexity[1]:.4f}  d {difference.mean():+.5f} "
              f"[{low:+.5f}, {high:+.5f}]  kl {coarse_kl(a, b, some):.4f}  top1 {first:.4f}  same bits {same:.3f}")
        return float(high)

    def groups(self) -> list[tuple]:
        """(name, tokens) of the groups by ``rows``: a round's rows (``run``) or tokens since the prompt (``rows``)."""
        rows = self.a["rows"]
        if rows.max() <= 64:
            return [("rows 1-20", rows <= 20), ("rows 21-64", rows > 20)]
        return [("tokens 1-64", rows <= 64), ("tokens 65-256", (rows > 64) & (rows <= 256)),
                ("tokens 257-512", rows > 256)]


def compare(args) -> int:
    import numpy as np

    sides = []
    for path in (args.a, args.b):
        with np.load(path) as file:
            sides.append(dict(file))
    comparison, kinds = Comparison(*sides), sides[0]["kinds"][sides[0]["doc"]]
    high = comparison.line("all", np.ones(len(kinds), bool))
    if high is None:
        raise Unusable("the files hold no tokens")
    for name, chosen in comparison.groups():
        comparison.line(name, chosen)
    for kind in sorted(set(kinds)):
        comparison.line(kind, kinds == kind)
    passed = high <= args.limit
    print(f"{'PASS' if passed else 'FAIL'}: the interval of all tokens ends at {high:+.5f}, the limit is "
          f"{args.limit:+.5f}")
    return 0 if passed else 1


# ---------------------------------------------------------------- commands

def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("a positive number is needed")
    return value


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, work, out, does in (("run", run_rank, "OUT.npz", "score the decode path"),
                                  ("rows", rows_rank, "OUT-PREFIX", "score the prompt path")):
        command = commands.add_parser(name, help=does)
        command.add_argument("model", type=Path, metavar="MODEL_DIR")
        command.add_argument("out", metavar=out)
        command.add_argument("--limit-documents", type=positive, metavar="N", help="a short run: the first N documents")
        command.add_argument("--kv-dtype", default="rotorquant-iso64-norm4-h64", help="default %(default)s")
        command.add_argument("--expert-tensor-parallel-size", type=int, choices=(1, 2, 4), default=4)
        command.add_argument("--master-port", type=int, default=29700)
        command.add_argument("--corpus", type=Path, default=HERE / "corpus-v2.ds41.tokens.json")
        command.add_argument("--long-corpus", type=Path, default=HERE / "corpus-long2.ds41.tokens.json")
        command.add_argument("--rank", type=int, help=argparse.SUPPRESS)        # set for the processes it starts
        if name == "rows":
            command.add_argument("--split", action="store_true", help="compare the rows alone, with the same chunks")
        command.set_defaults(func=lambda args, work=work: launch(args, argv, work))
    pair = commands.add_parser("compare", help="judge version B against version A")
    pair.add_argument("a", metavar="A.npz")
    pair.add_argument("b", metavar="B.npz")
    pair.add_argument("--limit", type=float, default=0.002, help="nats a token (default %(default)s)")
    pair.set_defaults(func=compare)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (Unusable, OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        if getattr(args, "rank", None) is not None:
            raise                       # a rank's own fault: its traceback is the message
        print(f"cannot do it: {error if isinstance(error, Unusable) else repr(error)}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
