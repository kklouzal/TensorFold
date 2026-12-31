# Nemotron 3.5 Lightning (`nemotron_h`)

How to serve this model, which combines Mamba-2, attention and MoE blocks, on one or two NVIDIA GPUs. It serves one request at a time, without images.
The only format is MLX affine 4-bit in groups of 64; prompts use BF16, and `--prefill-fp8` is refused.

## Run

```bash
providerone pull TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit
providerone serve TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit --name bench
```

The checkpoint includes `mtp-4bit.safetensors`; `pull` and `serve` check that it is available.
`--no-drafts` or request field `"draft": false` selects serial decoding.

## CUDA

Use the [CUDA container setup](../../RUNBOOK.md#nvidia-gpus). For two GPUs, pull the checkpoint on both
machines and start rank 1 first:

```bash
providerone serve TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit --tp 2 --rank 1 --master 192.0.2.1
providerone serve TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit --tp 2 --rank 0 --master 192.0.2.1 --name bench --host 0.0.0.0
```

The default cap is three MTP drafts. Later drafts stop when their cumulative head confidence falls below
20%; the first draft is retained. `--mtp-drafts N` sets a cap from zero to eight. Context copies can also
supply proposals, and verification uses windows of up to 16 rows.

The shared grouped expert kernel handles routed experts and two half-width shared experts. Mamba
convolution and recurrent state commit by replaying the kept rows before the next window. Attention
uses fixed 512-key chunks and merges them in order. Prefill uses separate prompt-chunk kernels.

Requests take turns. The engine retains prompt and reply states for prefix reuse; `"draft": false`
uses a separate serial engine. The default requested context is 16,384 tokens, subject to startup
memory admission; `--context` sets an explicit window. Inspect the reported capacity before sending
long requests. Proposal sampling uses the public draft list below.

## Draft vocabulary provenance

The shipped `draft_ids.txt` contains 32,768 sorted IDs. It can be rebuilt byte for byte from CPython
3.14.5's standard-library Python files, excluding `site-packages`, plus tracked Python and Markdown
files from ProviderOne commit `cfea94372391f3761d42d0d8946462adf28a68b4`.
No PyPI package source or working-tree text is part of this corpus.

Tokenizer JSON SHA-256:

```text
623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7
```

Use `tokenizers==0.22.2` and the archived commit's `tools/draft_vocab.py`, whose SHA-256 is
`980f3d0c3520260d49841b85b5298b08109b7148e99fb5d7a03f4011df7b26a4`.
Place the matching tokenizer at `tokenizer.json`. In an empty output directory within a repository clone,
export the tracked corpus and copy a clean CPython 3.14.5 stdlib:

```bash
git archive --format=tar --prefix=corpus/providerone/ cfea94372391f3761d42d0d8946462adf28a68b4 | tar -xf -
python3.14 -B - <<'PYTHON'
from pathlib import Path
import shutil
import sys
import sysconfig
assert sys.version_info[:3] == (3, 14, 5)
source = Path(sysconfig.get_path("stdlib")).resolve()
for path in sorted(source.rglob("*.py")):
    rel = path.relative_to(source)
    if "site-packages" in rel.parts or "__pycache__" in rel.parts:
        continue
    path.resolve().relative_to(source)
    dest = Path("corpus/cpython") / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)
PYTHON
TOKENIZERS_PARALLELISM=false python3 -B corpus/providerone/tools/draft_vocab.py tokenizer.json draft_ids.txt --size 32768 --min-count 1 'corpus/cpython/**/*.py' 'corpus/providerone/**/*.py' 'corpus/providerone/**/*.md'
```

The verified stdlib came from Homebrew CPython 3.14.5. The selected corpus contains 1,849 stdlib Python
files and 173 package Python/Markdown files. The generator reads 1,995 nonempty UTF-8 files and
10,172,943 tokens. It skips unreadable files and text over its default 2,000,000-character limit.
It keeps IDs below 1024, then IDs by frequency, then the lowest unused IDs until full.

Expected output SHA-256:

```text
436840405e3507339efe85c410bb87a927ede7eb44eae620c0dda225c392d45f
```

A different stdlib distribution can change the selected files. Check the output hash before adopting a
rebuild. This subset affects draft proposals only; the target still verifies against its full vocabulary.

## Measurements

This page has no speed from an NVIDIA GPU. To measure, use the [public benchmark command](README.md#measurements) with the server above.
After a change, compare drafted with serial output and resumed with fresh output for each number of GPUs. The rules of the sampler:
[sampling contracts](../components/cuda-nemotron-sampling.md).

With the removed MLX backend, on a 64 GB M5 Pro with TensorFold 0.3.5.1 and `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit@8bbcb5b6`
(TensorFold's issue #70; [setup](../records/measurement-archive.md#a-64-gb-m5-pro-on-0351)), the fitted context was the full
262,144 tokens and the lifetime peak footprint 42.21 GiB, reached during load and warm-up. A 261,780-token prompt
prefilled in 311.5 s and resumed in 0.63 s with 261,774 tokens cached. Decode medians were 146.0, 123.3, 131.3 and
135.3 tok/s with MTP (code sampled, chat sampled, code greedy, chat greedy) and 107.8, 109.0, 109.5 and 109.0 with
`--no-drafts`. All 180 concurrent replies at 1, 2, 4 and 8 streams equaled their solo runs, and every solo run
equaled `"draft": false`. These are 0.3.5.1 results, not a later release's.
