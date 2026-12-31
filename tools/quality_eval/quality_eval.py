#!/usr/bin/env python3
"""Teacher-forced output-quality evaluation of a served model, and A/B comparison of two runs.

  tokenize --corpus corpus-v1.json --tokenizer DIR [--chat-template FILE] --out corpus-v1.tokens.json
      Freeze a corpus into token IDs (needs ``transformers`` and ``providerone``; run it once per corpus version,
      e.g. inside the serving image). Chat documents (``messages``) use ProviderOne's served template renderer,
      thinking off; text documents (``text``) are tokenized raw, without BOS.
  score --tokens corpus-v1.tokens.json --out RUN.json [--url http://127.0.0.1:8000] [--backend providerone|vllm]
        [--top 20] [--repeat 1] [--model NAME] [--continuation-limit N] [--serial-decode]
      ProviderOne: POST /v1/providerone/score (the server must run with PROVIDERONE_PRIVATE_SCORE=1). Every
      document's prompt tokens are scored by prompt-pass (prefill) rows and its continuation by teacher-forced
      decode/MTP-verify rows (``--continuation-limit N``: only the first N, for prefill-path runs). vLLM: /v1/completions with ``prompt_logprobs`` over prompt+continuation (one pass).
      For ProviderOne, ``--serial-decode`` requests scoring without draft verification.
  cachecheck --tokens corpus.tokens.json --mode extend|repeat|prime --out-cold COLD.json --out-cached CACHED.json
        [--url ...] [--top 20] [--continuation-limit N] [--min-prompt 64] [--align ROWS] [--prime-first]
      Prefix-cache qualification (ProviderOne only). Per document: prime the server's prompt cache with a plain
      greedy /v1/completions request (``extend``: the first half of the prompt plus one token; ``repeat``: the
      whole prompt; ``prime``: the document's ``prime`` ids, e.g. an earlier turn of its conversation, expecting
      its ``cached`` tokens reused), score the document borrowing that state (score ``reuse``), then score it cold. Writes two
      runs restricted to the rows the cached request computed, so ``compare COLD.json CACHED.json`` judges them.
      ``--align ROWS``: the server keeps extension points only at multiples of ROWS, so an ``extend`` hit resumes at the
      one at or below the prime's end.
      ``--prime-first``: prime every document before scoring any, so with more documents than the server keeps in
      VRAM the early hits come from what later primes evicted (the host tier).
  compare A.json B.json [--margin 0.005] [--prefill-kinds PREFIX,...] [--out RESULT.json]
      Paired per-token statistics of B against A per path and kind, and a verdict (see ``compare``'s doc).
      ``--prefill-kinds`` restricts only the prefill verdict to those document kinds; decode keeps every document
      and per-kind means still cover every kind.

Standard library only for ``score`` and ``compare``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
import urllib.request
from functools import partial
from pathlib import Path

SCHEMA_TOKENS = "tensorfold.quality-corpus-tokens"      # the name inside the frozen files, whose bytes are pinned
SCHEMA_RUN = "providerone.quality-run"
SCHEMA_RESULT = "providerone.quality-comparison"
CONTINUATION_TOKENS = 192          # text documents: at most this many final tokens are scored by decode rows


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- tokenize

def tokenize(args) -> None:
    from transformers import AutoTokenizer
    from providerone.server.text import CHANNEL_MARKERS, render_prompt_ids

    corpus_path, tok_dir = Path(args.corpus), Path(args.tokenizer)
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    # Exported padding/truncation are batch settings, not the model's tokenization (as in
    # providerone.token_metadata.load_tokenizer); AEON Gemma 4 ships left padding to 4096.
    tok.backend_tokenizer.no_padding()
    tok.backend_tokenizer.no_truncation()
    template = None
    if getattr(args, "deepseek_v41", False):
        # DeepSeek-V4.1 is served through ProviderOne's version of its encoder (families/deepseek_v4/prompts_v41), not Jinja.
        from providerone.families.deepseek_v4.prompts_v41 import DeepSeekV41Tokenizer
        v41 = DeepSeekV41Tokenizer(tok)
        render_prompt_ids = lambda _tok, messages, enable_thinking, add_generation_prompt: v41.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, thinking_mode="chat")
    if args.chat_template:
        # The served template (``serve --chat-template``) replaces the checkpoint's, as the server does.
        template = Path(args.chat_template)
        tok.chat_template = template.read_text(encoding="utf-8")
    docs = []
    for doc in corpus["documents"]:
        if "messages" in doc:                        # chat document (v1 kind "chat"; v2 kinds "chat-*")
            messages = doc["messages"]
            if messages[-1]["role"] != "assistant":
                raise SystemExit(f"{doc['id']}: a chat document ends with the assistant reply it scores")
            prompt = render_prompt_ids(tok, messages[:-1], enable_thinking=False, add_generation_prompt=True)
            full = render_prompt_ids(tok, messages, enable_thinking=False, add_generation_prompt=False)
            if full[:len(prompt)] == prompt:
                continuation = full[len(prompt):]
            else:
                # Gemma 4 (thinking off) opens the reply with an empty thought channel that its
                # history rendering omits: score the history reply after the served prompt.
                at = next(i for i, (a, b) in enumerate(zip(prompt, full)) if a != b)
                opener, closer = CHANNEL_MARKERS
                if tok.decode(prompt[at:]) != f"{opener}\n{closer}":
                    raise SystemExit(f"{doc['id']}: the rendered conversation does not extend its generation prompt")
                continuation = full[at:]
        else:
            ids = [int(t) for t in tok(doc["text"], add_special_tokens=False)["input_ids"]]
            cut = len(ids) - min(CONTINUATION_TOKENS, len(ids) // 3)
            prompt, continuation = ids[:cut], ids[cut:]
        if len(prompt) < 2 or not continuation:
            raise SystemExit(f"{doc['id']}: too short")
        docs.append({"id": doc["id"], "kind": doc["kind"], "prompt": prompt, "continuation": continuation})
    out = {"schema": SCHEMA_TOKENS, "version": 1, "corpus": corpus_path.name, "corpus_sha256": _sha(corpus_path),
           "corpus_version": corpus["version"],
           "tokenizer_sha256": _sha(tok_dir / "tokenizer.json"),
           "tokenizer_config_sha256": _sha(tok_dir / "tokenizer_config.json"),
           **({"chat_template": template.name, "chat_template_sha256": _sha(template)} if template else {}),
           "documents": docs}
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
    total = sum(len(d["prompt"]) + len(d["continuation"]) for d in docs)
    print(f"{len(docs)} documents, {total} tokens "
          f"(prompt {sum(len(d['prompt']) for d in docs)}, continuation {sum(len(d['continuation']) for d in docs)})")


# ----------------------------------------------------------------------------------------------- score

def _post(url: str, body: dict, timeout: float = 1800.0) -> dict:
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as error:
        raise SystemExit(f"{url}: HTTP {error.code}: {error.read()[:2000]!r}") from None


def _score_providerone(url: str, doc: dict, top: int, model: str | None, *, draft: bool = True) -> dict:
    body = {"prompt": doc["prompt"], "continuation": doc["continuation"], "top_logprobs": top}
    if model:
        body["model"] = model
    if not draft:
        body["draft"] = False
    got = _post(url.rstrip("/") + "/v1/providerone/score", body)
    prompt = got["prompt"]
    if [row["id"] for row in prompt] != doc["prompt"][1:] or [row["id"] for row in got["continuation"]] != doc["continuation"]:
        raise SystemExit(f"{doc['id']}: the server scored different tokens than the corpus")
    reply = got["continuation"]
    if reply[0].get("origin") != "prompt-end" or any(row.get("origin") == "prompt-end" for row in reply[1:]):
        raise SystemExit(f"{doc['id']}: unexpected row origins")
    stats = got.get("stats")
    if not draft and stats and stats.get("drafted", 0) != 0:
        raise SystemExit(f"{doc['id']}: the server reported drafts during serial scoring")
    # The reply's first token comes from the prompt pass's head, so it belongs to the prefill path.
    return {"prefill": prompt + reply[:1], "decode": reply[1:], "stats": stats}


def _score_vllm(url: str, doc: dict, top: int, model: str | None) -> dict:
    ids = doc["prompt"] + doc["continuation"]
    body = {"prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": top}
    if model:
        body["model"] = model
    got = _post(url.rstrip("/") + "/v1/completions", body)
    rows = got["choices"][0]["prompt_logprobs"]
    if len(rows) != len(ids) or rows[0] is not None:
        raise SystemExit(f"{doc['id']}: vLLM returned {len(rows)} prompt rows for {len(ids)} tokens")
    scored = []
    for i in range(1, len(ids)):
        entries = rows[i]
        own = entries.get(str(ids[i]))
        if own is None:
            raise SystemExit(f"{doc['id']}: vLLM omitted the prompt token's own logprob at {i}")
        ranked = sorted(((int(k), v) for k, v in entries.items() if v.get("rank") is not None and v["rank"] <= top),
                        key=lambda kv: kv[1]["rank"])
        scored.append({"id": ids[i], "logprob": float(own["logprob"]),
                       "top": [[k, float(v["logprob"])] for k, v in ranked]})
    cut = len(doc["prompt"])                          # prompt rows plus the reply's first token, as ProviderOne
    return {"prefill": scored[:cut], "decode": scored[cut:], "stats": None}


def score(args) -> None:
    if args.serial_decode and args.backend != "providerone":
        raise SystemExit("--serial-decode requires the ProviderOne scoring backend")
    tokens_path = Path(args.tokens)
    corpus = json.loads(tokens_path.read_text(encoding="utf-8"))
    if corpus.get("schema") != SCHEMA_TOKENS:
        raise SystemExit("not a frozen corpus token file")
    scorer = _score_providerone if args.backend == "providerone" else _score_vllm
    if args.serial_decode:
        scorer = partial(_score_providerone, draft=False)
    limit = args.continuation_limit
    if limit is not None and limit < 1:
        raise SystemExit("--continuation-limit needs at least one token (the prompt-end row)")
    documents = corpus["documents"] if limit is None else [
        {**doc, "continuation": doc["continuation"][:limit]} for doc in corpus["documents"]]
    runs = []
    for repeat in range(args.repeat):
        docs, t0 = [], time.perf_counter()
        for doc in documents:
            got = scorer(args.url, doc, args.top, args.model)
            docs.append({"id": doc["id"], "kind": doc["kind"], **got})
        seconds = time.perf_counter() - t0
        runs.append({"seconds": round(seconds, 3), "documents": docs})
        summary = _summary(docs)
        rows = [tuple(row["origin"]) for doc in docs for row in doc["decode"] if isinstance(row.get("origin"), list)]
        if rows:
            print("decode rows scored by (verify row, window rows): " + ", ".join(
                f"{k}: {rows.count(k)}" for k in sorted(set(rows))))
        print(f"repeat {repeat}: {seconds:.1f}s " + "  ".join(
            f"{path}: nll {s['nll']:.5f} ppl {s['ppl']:.4f} n {s['n']}" for path, s in summary.items()))
    if len(runs) > 1:
        same = all(_bitwise(runs[0]["documents"], run["documents"]) for run in runs[1:])
        print("repeats bitwise identical" if same else "REPEATS DIFFER")
    out = {"schema": SCHEMA_RUN, "version": 1, "backend": args.backend, "label": args.label, "url": args.url,
           "top": args.top, "tokens_file": tokens_path.name, "tokens_sha256": _sha(tokens_path),
           **({"continuation_limit": limit} if limit is not None else {}),
           **({"decode_mode": "serial"} if args.serial_decode else {}),
           "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": runs}
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")


def _score_rows(url: str, doc: dict, top: int, model: str | None, reuse: bool) -> dict:
    body = {"prompt": doc["prompt"], "continuation": doc["continuation"], "top_logprobs": top, "reuse": reuse}
    if model:
        body["model"] = model
    return _post(url.rstrip("/") + "/v1/providerone/score", body)


def cachecheck(args) -> None:
    tokens_path = Path(args.tokens)
    corpus = json.loads(tokens_path.read_text(encoding="utf-8"))
    if corpus.get("schema") != SCHEMA_TOKENS:
        raise SystemExit("not a frozen corpus token file")
    limit = args.continuation_limit
    base = args.url.rstrip("/")
    cold_docs, cached_docs, misses = [], [], []
    t0 = time.perf_counter()
    documents = list(corpus["documents"])
    if args.shuffle_seed is not None:            # a representative prefix when --max-seconds stops early
        random.Random(args.shuffle_seed).shuffle(documents)

    def write():
        for docs, out, label in ((cold_docs, args.out_cold, "cold"), (cached_docs, args.out_cached, "cached")):
            Path(out).write_text(json.dumps({"schema": SCHEMA_RUN, "version": 1, "backend": "providerone",
                "label": f"cachecheck-{args.mode}-{label}", "url": args.url, "top": args.top,
                "tokens_file": tokens_path.name, "tokens_sha256": _sha(tokens_path),
                **({"continuation_limit": limit} if limit is not None else {}),
                "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "runs": [{"seconds": round(time.perf_counter() - t0, 3), "documents": docs}]},
                separators=(",", ":")) + "\n", encoding="utf-8")

    def primed(doc):
        prime = {"extend": doc["prompt"][:len(doc["prompt"]) // 2 + 1], "repeat": doc["prompt"],
                 "reply": doc["prompt"][:len(doc["prompt"]) // 2 + 1]}.get(args.mode)
        if args.mode == "prime":                 # the document's own prime (an earlier turn) and expected hit
            prime = doc["prime"]
        return prime

    def post_prime(prime):
        # reply: a multi-token greedy reply, whose finished request keeps a reply-end point; its ids come back
        reply_mode = args.mode == "reply"
        body = {"prompt": prime, "max_tokens": args.reply_tokens if reply_mode else 1, "temperature": 0}
        if reply_mode:
            body.update(return_token_ids=True, ignore_eos=True)
        if args.model:
            body["model"] = args.model
        out = _post(base + "/v1/completions", body)
        if reply_mode:
            ids = (out.get("providerone") or {}).get("token_ids")
            if not ids or len(ids) < 2:
                raise SystemExit("reply mode: the prime returned no reply token ids (return_token_ids)")
            return [int(t) for t in ids]
        return None

    skipped = [doc["id"] for doc in documents if len(doc["prompt"]) < args.min_prompt]
    documents = [doc for doc in documents if len(doc["prompt"]) >= args.min_prompt]
    if args.prime_first and args.mode == "reply":
        raise SystemExit("reply mode primes each document right before scoring it")
    if args.prime_first:
        for doc in documents:
            post_prime(primed(doc))
    for doc in documents:
        if args.max_seconds is not None and time.perf_counter() - t0 > args.max_seconds:
            print(f"stopped after {args.max_seconds}s")
            break
        if limit is not None:
            doc = {**doc, "continuation": doc["continuation"][:limit]}
        prime = primed(doc)
        if not args.prime_first:
            reply = post_prime(prime)
            if reply is not None:              # the scored prompt continues the conversation after the reply
                doc = {**doc, "prompt": prime + reply + doc["prompt"][len(prime):]}
                prime = prime + reply
        expected_reply = len(prime) - 1 if args.mode == "reply" else None
        cached = _score_rows(args.url, doc, args.top, args.model, True)
        cold = _score_rows(args.url, doc, args.top, args.model, False)
        n = int(cached.get("cached_tokens") or 0)
        # extend: the prime's exact end resumes one row early with its last token as ``next``, so a prompt that
        # continues it reuses every prime row
        expected = {"extend": len(prime), "repeat": len(doc["prompt"]),
                    "reply": expected_reply}.get(args.mode, doc.get("cached"))
        if args.align and args.mode == "extend":
            expected = expected // args.align * args.align
        if n != expected or not expected:       # (an aligned prime shorter than ROWS reuses nothing)
            # Excluded from both runs: a miss scores (nearly) the same rows twice and would dilute the comparison.
            print(f"{doc['id']}: cached {n} tokens, expected {expected} (a miss: excluded)")
            misses.append(doc["id"])
            continue
        keep = {row["position"] for row in cached["prompt"]}
        if [row["id"] for row in cached["continuation"]] != doc["continuation"]:
            raise SystemExit(f"{doc['id']}: the cached request scored different continuation tokens")
        for label, got, sink in (("cold", cold, cold_docs), ("cached", cached, cached_docs)):
            prompt = [row for row in got["prompt"] if row["position"] in keep]
            reply = got["continuation"]
            sink.append({"id": doc["id"], "kind": doc["kind"], "prefill": prompt + reply[:1], "decode": reply[1:],
                         "stats": got.get("stats"), "cached_tokens": got.get("cached_tokens", 0), "label": label})
        if len(cold_docs) % 10 == 0:
            write()
    seconds = time.perf_counter() - t0
    print(f"{args.mode}: {len(cold_docs)} documents (exact hits; {len(misses)} misses excluded), "
          f"{len(skipped)} shorter than {args.min_prompt} "
          f"skipped, {seconds:.1f}s; identical rows: "
          f"{sum(a['prefill'] == b['prefill'] and a['decode'] == b['decode'] for a, b in zip(cold_docs, cached_docs))}")
    write()


def _bitwise(a: list, b: list) -> bool:
    return all(x["prefill"] == y["prefill"] and x["decode"] == y["decode"] for x, y in zip(a, b, strict=True))


def _summary(docs: list) -> dict:
    out = {}
    for path in ("prefill", "decode"):
        values = [-row["logprob"] for doc in docs for row in doc[path]]
        if not values:                       # ``--continuation-limit 1`` leaves no decode row
            continue
        nll = math.fsum(values) / len(values)
        out[path] = {"n": len(values), "nll": nll, "ppl": math.exp(nll)}
    return out


# ----------------------------------------------------------------------------------------------- compare

def _rows(run: dict) -> dict:
    """(doc, path, index) -> row of the first repeat."""
    return {(doc["id"], path, i): (doc["kind"], row)
            for doc in run["runs"][0]["documents"] for path in ("prefill", "decode")
            for i, row in enumerate(doc[path])}


def _coarse_kl(p_top: list, q_top: list) -> tuple[float, float] | None:
    """KL(P||Q) on the partition {ids in both top lists} + one tail bucket: a lower bound of the true KL (data
    processing inequality). Also returns P's tail mass, which bounds what the partition cannot see."""
    if not p_top or not q_top:
        return None
    q = dict((int(k), v) for k, v in q_top)
    shared = [(int(k), v) for k, v in p_top if int(k) in q]
    kl = math.fsum(math.exp(lp) * (lp - q[k]) for k, lp in shared)
    p_tail = max(0.0, 1.0 - math.fsum(math.exp(lp) for _, lp in shared))
    q_tail = max(0.0, 1.0 - math.fsum(math.exp(q[k]) for k, _ in shared))
    if p_tail > 0.0:
        kl += p_tail * (math.log(p_tail) - math.log(max(q_tail, 1e-30)))
    return max(kl, 0.0), p_tail


def _t_central(t: float, df: int) -> float:
    """P(|T| <= t) for Student's t with integer df >= 1 (closed forms, Abramowitz & Stegun 26.7.3-26.7.4)."""
    theta = math.atan(t / math.sqrt(df))
    c2, term, total = math.cos(theta) ** 2, 1.0, 1.0
    if df % 2:  # odd: (2/pi)(theta + sin(theta) cos(theta) (1 + 2/3 cos^2 + 2*4/(3*5) cos^4 + ...))
        for k in range(1, (df - 1) // 2):
            term *= c2 * (2 * k) / (2 * k + 1)
            total += term
        return 2 / math.pi * (theta + (math.sin(theta) * math.cos(theta) * total if df > 1 else 0.0))
    for k in range(1, df // 2):  # even: sin(theta) (1 + 1/2 cos^2 + 1*3/(2*4) cos^4 + ...)
        term *= c2 * (2 * k - 1) / (2 * k)
        total += term
    return math.sin(theta) * total


def _t_quantile(level: float, df: int) -> float:
    """Two-sided Student t quantile q with P(|T| <= q) = level."""
    lo, hi = 0.0, 1.0
    while _t_central(hi, df) < level:
        hi *= 2.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if _t_central(mid, df) < level else (lo, mid)
    return hi


def _paired(diffs: list, rng: random.Random, groups: list, boot: int) -> dict:
    """Mean of B-A per-token NLL differences d = sum / tokens, with two document-clustered 95% intervals (tokens
    within a document are correlated, so resampling or t over tokens alone would understate the uncertainty):

      ci95_bootstrap  percentile interval of a document-blocked bootstrap. With few documents (G ~ 16) it is
                      mildly anti-conservative: resampling G clusters understates the spread by about (G-1)/G and
                      percentiles carry no small-sample t correction.
      ci95_cluster_t  cluster-robust (CR1) interval of the ratio mean: se^2 = G/(G-1) sum_g (S_g - d n_g)^2 /
                      (sum_g n_g)^2 over documents g with difference sum S_g over n_g tokens, and a Student t
                      quantile with G-1 degrees of freedom; unbounded with one document.

    ``compare`` judges each and keeps the more conservative verdict."""
    n = len(diffs)
    mean = math.fsum(diffs) / n
    var = math.fsum((d - mean) ** 2 for d in diffs) / max(1, n - 1)
    by_group: dict = {}
    for d, g in zip(diffs, groups):
        by_group.setdefault(g, []).append(d)
    blocks = [(math.fsum(v), len(v)) for v in by_group.values()]
    means = []
    for _ in range(boot):
        picks = [blocks[rng.randrange(len(blocks))] for _ in blocks]
        means.append(math.fsum(s for s, _ in picks) / sum(c for _, c in picks))
    means.sort()
    lo, hi = means[int(0.025 * boot)], means[min(boot - 1, int(0.975 * boot))]
    boot_mean = math.fsum(means) / boot
    boot_se = math.sqrt(math.fsum((m - boot_mean) ** 2 for m in means) / max(1, boot - 1))
    g = len(blocks)
    if g > 1:
        cluster_se = math.sqrt(g / (g - 1) * math.fsum((s - mean * c) ** 2 for s, c in blocks)) / n
        half = _t_quantile(0.95, g - 1) * cluster_se
    else:
        cluster_se, half = math.inf, math.inf
    cluster = [mean - half, mean + half]
    return {"n": n, "documents": g, "mean_diff": mean, "token_sd": math.sqrt(var),
            "naive_se": math.sqrt(var / n), "block_se": boot_se, "cluster_se": cluster_se,
            "ci95_bootstrap": [lo, hi], "ci95_cluster_t": cluster, "identical_tokens": sum(1 for d in diffs if d == 0.0)}


VERDICTS = ("identical", "better", "equivalent", "inconclusive", "worse-within-margin", "worse")  # most favourable first


def _verdict(ci: list, m: float, identical: bool) -> str:
    lo, hi = ci
    if identical:
        return "identical"
    if hi < 0:
        return "better"
    if lo > 0 and hi > m:
        return "worse"
    if -m < lo and hi < m and lo <= 0:
        return "equivalent"
    if lo > 0:
        return "worse-within-margin"
    return "inconclusive"


def compare(args) -> None:
    """Verdict per path (prefill, decode) on mean per-token NLL difference d = NLL(B) - NLL(A), in nats/token.

    Predeclared sensitivity (policy D14/F4): ``--margin`` M (default 0.005 nats/token, about 0.5% perplexity) is
    the smallest difference treated as material; it is fixed before looking at results. With a 95% CI [lo, hi]
    of d (the document-blocked bootstrap and the cluster-robust t interval of ``_paired`` are each judged and the
    more conservative verdict is kept, in the order identical, better, equivalent, inconclusive,
    worse-within-margin, worse; ``ci95`` and ``verdict_interval`` name the interval that decided):
      better      hi < 0              (B's NLL is lower: a significant improvement, however small)
      worse       lo > 0 and hi > M   (significantly higher NLL that cannot be excluded from being material)
      equivalent  -M < lo and hi < M  (TOST-style: the whole CI lies inside the margin)
      worse-within-margin lo > 0 and hi <= M (a real but immaterial loss: reported, never called equivalent)
      inconclusive otherwise          (non-significance is not equivalence: rerun with more tokens or keep A)
    Identical tokens (bitwise equal target-token scores) give d = 0 exactly and an 'identical' verdict. 'identical'
    compares only each position's target-token logprob; ``top_identical_positions`` reports how many positions
    also returned bitwise-equal top-k lists (the rest of the distribution).
    """
    a, b = json.loads(Path(args.a).read_text()), json.loads(Path(args.b).read_text())
    if a["tokens_sha256"] != b["tokens_sha256"]:
        raise SystemExit("the runs scored different frozen corpora")
    if a.get("continuation_limit") != b.get("continuation_limit"):
        raise SystemExit("the runs scored different continuation limits")
    if a.get("decode_mode") != b.get("decode_mode"):
        raise SystemExit("the runs used different decoding modes")
    ra, rb = _rows(a), _rows(b)
    if set(ra) != set(rb):
        raise SystemExit("the runs scored different positions")
    rng = random.Random(args.seed)
    kinds = tuple(args.prefill_kinds.split(",")) if args.prefill_kinds else None
    result = {"schema": SCHEMA_RESULT, "version": 1, "a": {"file": args.a, "label": a.get("label"), "backend": a["backend"]},
              "b": {"file": args.b, "label": b.get("label"), "backend": b["backend"]}, "margin": args.margin,
              **({"prefill_kinds": list(kinds)} if kinds else {}),
              "bootstrap": args.bootstrap, "seed": args.seed, "paths": {}}
    for path in ("prefill", "decode"):
        every = sorted(k for k in ra if k[1] == path)
        keys = [k for k in every if path != "prefill" or kinds is None or ra[k][0].startswith(kinds)]
        if not keys:
            continue
        per_kind: dict = {}  # every kind of the path, including kinds outside the verdict
        for key in every:
            (kind, x), (_, y) = ra[key], rb[key]
            if x["id"] != y["id"]:
                raise SystemExit(f"{key}: different target tokens")
            per_kind.setdefault(kind, []).append((-y["logprob"]) - (-x["logprob"]))
        diffs, groups, agree, kls, tails, nll_a, nll_b, same_top = [], [], 0, [], [], [], [], 0
        for key in keys:
            (_, x), (_, y) = ra[key], rb[key]
            d = (-y["logprob"]) - (-x["logprob"])
            diffs.append(d)
            groups.append(key[0])
            nll_a.append(-x["logprob"])
            nll_b.append(-y["logprob"])
            same_top += x["top"] == y["top"]
            if x["top"] and y["top"]:
                agree += int(x["top"][0][0] == y["top"][0][0])
                got = _coarse_kl(x["top"], y["top"])
                if got is not None:
                    kls.append(got[0])
                    tails.append(got[1])
        stats = _paired(diffs, rng, groups, args.bootstrap)
        judged = [(_verdict(stats[name], args.margin, stats["identical_tokens"] == len(diffs)), name)
                  for name in ("ci95_bootstrap", "ci95_cluster_t")]
        verdict, interval = max(judged, key=lambda item: VERDICTS.index(item[0]))  # ties keep the bootstrap
        stats.update(ci95=stats[interval], verdict_interval=interval)
        lo, hi = stats["ci95"]
        mean_a, mean_b = math.fsum(nll_a) / len(nll_a), math.fsum(nll_b) / len(nll_b)
        entry = {"verdict": verdict, "nll_a": mean_a, "nll_b": mean_b, "ppl_a": math.exp(mean_a),
                 "ppl_b": math.exp(mean_b), **stats, "top_identical_positions": same_top,
                 "per_kind_mean_diff": {k: math.fsum(v) / len(v) for k, v in sorted(per_kind.items())}}
        if kls:
            kls_sorted = sorted(kls)
            entry.update({"top1_agreement": agree / len(kls), "kl_lower_bound_mean": math.fsum(kls) / len(kls),
                          "kl_lower_bound_p99": kls_sorted[min(len(kls) - 1, int(0.99 * len(kls)))],
                          "kl_lower_bound_max": kls_sorted[-1], "tail_mass_mean": math.fsum(tails) / len(tails),
                          "kl_positions": len(kls)})
        result["paths"][path] = entry
        (blo, bhi), (tlo, thi) = stats["ci95_bootstrap"], stats["ci95_cluster_t"]
        print(f"{path:8s} {verdict:20s} nll A {mean_a:.5f} B {mean_b:.5f}  d {stats['mean_diff']:+.5f} "
              f"CI95 [{lo:+.5f}, {hi:+.5f}] {interval[5:]} (bootstrap [{blo:+.5f}, {bhi:+.5f}], cluster t "
              f"[{tlo:+.5f}, {thi:+.5f}]; block SE {stats['block_se']:.5f}, cluster SE {stats['cluster_se']:.5f}, "
              f"n {stats['n']}, {stats['documents']} docs, top-k identical {same_top}/{len(keys)})"
              + (f"  top1 {entry['top1_agreement']:.4f}  KL>= {entry['kl_lower_bound_mean']:.2e} "
                 f"(p99 {entry['kl_lower_bound_p99']:.2e})" if kls else ""))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("tokenize")
    p.add_argument("--corpus", required=True)
    p.add_argument("--tokenizer", required=True, help="directory holding tokenizer.json and tokenizer_config.json")
    p.add_argument("--chat-template", help="the served chat template file (default: the checkpoint's own)")
    p.add_argument("--deepseek-v41", action="store_true",
                   help="render chat documents with DeepSeek's V4.1 encoder, as the DeepSeek-V4.1 server does")
    p.add_argument("--out", required=True)
    p.set_defaults(run=tokenize)
    p = sub.add_parser("score")
    p.add_argument("--tokens", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--backend", choices=("providerone", "vllm"), default="providerone")
    p.add_argument("--model")
    p.add_argument("--label", default="")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--continuation-limit", type=int,
                   help="score only each document's first N continuation tokens (a prefill-path run; compare "
                        "requires both runs to use the same N)")
    p.add_argument("--serial-decode", action="store_true", help="ProviderOne only: score continuation rows with drafting disabled")
    p.set_defaults(run=score)
    p = sub.add_parser("cachecheck")
    p.add_argument("--tokens", required=True)
    p.add_argument("--mode", choices=("extend", "repeat", "prime", "reply"), required=True,
                   help="reply: prime with a --reply-tokens greedy reply, then score prime + reply + the rest, which "
                        "resumes at the reply-end point (prime + reply - 1)")
    p.add_argument("--reply-tokens", type=int, default=32)
    p.add_argument("--out-cold", required=True)
    p.add_argument("--out-cached", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--continuation-limit", type=int)
    p.add_argument("--min-prompt", type=int, default=64)
    p.add_argument("--align", type=int, help="extend: hits resume at the multiple of ROWS at or below the prime end")
    p.add_argument("--shuffle-seed", type=int, help="score documents in this seeded random order")
    p.add_argument("--max-seconds", type=float, help="stop starting new documents after this long (results so far kept)")
    p.add_argument("--prime-first", action="store_true", help="prime every document before scoring any")
    p.set_defaults(run=cachecheck)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--margin", type=float, default=0.005)
    p.add_argument("--prefill-kinds", help="judge the prefill path only on documents whose kind starts with one of "
                                           "these comma-separated prefixes (e.g. 'text' for SC117; decode keeps every "
                                           "document; see docs/testing-methodology.md)")
    p.add_argument("--bootstrap", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p.set_defaults(run=compare)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main(sys.argv[1:])
