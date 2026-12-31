"""Rebuilds the quality texts of the DeepSeek-V4.1 releases that this repository does not store.

    python3 tools/quality_eval/build_corpora.py MODEL_DIR

It writes these files beside this one, byte for byte those that the releases of December 2026 were judged with, or stops:

  corpus-long2.json, corpus-long2.ds41.tokens.json    64 excerpts of README.md, docs/ and src/ as of one public commit
  corpus-short.ds41.tokens.json                       2,880 prompts of 41 to 64 tokens, slices of corpus v2 and of long2,
                                                      each with the next token as its continuation

Needs git with the full history, and the ``tokenizers`` package (a dependency of ProviderOne; the serving image has it).
MODEL_DIR is the served model directory: the files depend on its tokenizer. No GPU, a few seconds.
"""

import argparse
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMIT = "0913d721e0e37b01f2f476d82b672fdad4be954f"
TEXT_SHA256 = "6660b87de4a44d0fdc0279415eb7c6f50d44536893670d4254ebc53846a05592"      # matrix_benchmark.py corpus
CORPUS_SHA256 = "4bbb8e6f6a30b4b95cfebaec3ed04a637c2370da10967a54f816492e24e1662b"
TOKENS_SHA256 = "227738f34dcbb521a454097bf4b028e4ad5094fa90445fed02ca893426608379"
SHORT_SHA256 = "adb2504a57b63c90b0ee0df95fc4061709f8a6153cbd2836bb399aba99df9efe"
CONTINUATION_TOKENS = 192
SHORT_SOURCES = (("corpus-v2.ds41.tokens.json", 8), ("corpus-long2.ds41.tokens.json", 12))     # slices of a document
# (first character, characters) of each document in the text of COMMIT.
SPANS = (
    (55106, 8973), (72430, 11994), (94164, 15997), (119845, 19996), (155624, 23989), (194792, 27997),
    (237603, 31996), (277348, 9498), (292670, 12991), (313330, 16996), (355226, 20997), (400647, 24991),
    (441092, 28994), (479924, 30997), (533577, 14941), (571109, 22997), (620687, 23997), (646821, 27991),
    (680244, 23996), (707772, 27962), (738217, 15997), (758098, 23951), (786515, 11995), (802681, 23990),
    (832211, 23989), (860885, 27998), (891974, 23992), (921582, 23990), (951304, 19988), (977133, 23992),
    (1004733, 27998), (1035005, 15998), (1055129, 8994), (1068083, 11996), (1085022, 11990), (1099391, 15996),
    (1117681, 27993), (1150858, 19999), (1175294, 15994), (1195988, 27993), (1226211, 11998), (1240331, 11996),
    (1255725, 11990), (1272711, 11996), (1290099, 11994), (1304449, 11997), (1318614, 11956), (1333624, 19991),
    (1355661, 11980), (1372319, 15984), (1394082, 15999), (1413426, 19996), (1439401, 15998), (1457994, 19999),
    (1481139, 19997), (1506137, 27998), (1538669, 8997), (1552638, 8999), (1564686, 15997), (1582992, 11998),
    (1597715, 27955), (1628783, 19994), (1652492, 11998), (1669815, 23995),
)


def checked(name: str, data: bytes, expected: str) -> bytes:
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit(f"{name} differs from the corpus of the earlier releases: results would not be comparable. "
                         "Is MODEL_DIR a DeepSeek-V4.1-Flash 1214 directory?")
    return data


def source_text(repo: Path, model: Path) -> str:
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "text"
        subprocess.run([sys.executable, str(HERE.parent / "matrix_benchmark.py"), "corpus", "--repo", str(repo),
                        "--commit", COMMIT, "--tokenizer", str(model), "--out", str(out)],
                       check=True, stdout=subprocess.DEVNULL)
        return checked("the source text", out.read_bytes(), TEXT_SHA256).decode("utf-8")


def corpus_bytes(text: str) -> bytes:
    documents = [{"id": f"long-{i:02d}", "kind": "prose", "text": text[start:start + length]}
                 for i, (start, length) in enumerate(SPANS)]
    # The schema names are part of the pinned bytes (CORPUS_SHA256, TOKENS_SHA256, SHORT_SHA256).
    return json.dumps({"schema": "tensorfold.quality-corpus", "version": 1,
                       "license": "frozen benchmark corpus excerpts (corpus-0913d721)",
                       "notes": "long-context teacher-forced quality corpus v2: every prompt >= ~2K tokens "
                                "(sequence-parallel prefill path)", "documents": documents}).encode()


def token_file(corpus: str, documents: list, model: Path) -> dict:
    sha = {name: hashlib.sha256((model / f"{name}.json").read_bytes()).hexdigest()
           for name in ("tokenizer", "tokenizer_config")}
    return {"schema": "tensorfold.quality-corpus-tokens", "version": 1, "corpus": corpus, "corpus_sha256": CORPUS_SHA256,
            "corpus_version": 1, "tokenizer_sha256": sha["tokenizer"],
            "tokenizer_config_sha256": sha["tokenizer_config"], "documents": documents}


def long_tokens(corpus: bytes, model: Path) -> bytes:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    documents = []
    for doc in json.loads(corpus)["documents"]:
        ids = tokenizer.encode(doc["text"], add_special_tokens=False).ids
        cut = len(ids) - min(CONTINUATION_TOKENS, len(ids) // 3)
        documents.append({"id": doc["id"], "kind": doc["kind"], "prompt": ids[:cut], "continuation": ids[cut:]})
    return (json.dumps(token_file("corpus-long2.json", documents, model), separators=(",", ":")) + "\n").encode()


def short_tokens(sources: list[bytes], model: Path) -> bytes:
    """Slices of 41 to 64 tokens (``random.Random(0)``), spread evenly over each document of the token files."""
    rng, documents = random.Random(0), []
    for source, (_, slices) in zip(sources, SHORT_SOURCES):
        for doc in json.loads(source)["documents"]:
            ids, at = doc["prompt"] + doc["continuation"], 0
            step = (len(ids) - 70) // slices
            for number in range(slices):
                if at + 70 > len(ids):
                    break
                size = rng.randint(41, 64)
                documents.append({"id": f"{doc['id']}#{number}", "kind": doc["kind"], "prompt": ids[at:at + size],
                                  "continuation": [ids[at + size]]})
                at += max(step, size)
    return json.dumps(token_file("short slices of v2 and long2", documents, model)).encode()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="served model directory with tokenizer.json")
    parser.add_argument("--repo", type=Path, default=HERE.parents[1], help="a clone with the full history")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args(argv)
    corpus = checked("corpus-long2.json", corpus_bytes(source_text(args.repo, args.model)), CORPUS_SHA256)
    tokens = checked("corpus-long2.ds41.tokens.json", long_tokens(corpus, args.model), TOKENS_SHA256)
    short = checked("corpus-short.ds41.tokens.json",
                    short_tokens([(HERE / SHORT_SOURCES[0][0]).read_bytes(), tokens], args.model), SHORT_SHA256)
    for name, data in (("corpus-long2.json", corpus), ("corpus-long2.ds41.tokens.json", tokens),
                       ("corpus-short.ds41.tokens.json", short)):
        (args.out / name).write_bytes(data)
        print(f"wrote {args.out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
