"""Private teacher labels aligned to actual W4 exact-host-hit decoder rows."""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import stat


ENV = "TENSORFOLD_DS41_EXPERIMENT_W4_HOST_EXACT_NLL"
SCHEMA = "tensorfold.ds41-host-exact-nll.v1"
RECEIPT = "[ds41 host-exact nll] "
PROMPT, REPLY, DEPTH = 8192, 512, 5
MAX_DOCUMENTS = 36
MAX_FIXTURE_BYTES = 4 << 20


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    prompt: tuple[int, ...]
    prompt_sha256: str
    continuation: tuple[int, ...]
    seed: int


def _ids(ids, length, vocab):
    if type(ids) is not list or len(ids) != length or any(type(t) is not int or not 0 <= t < vocab for t in ids):
        raise ValueError("W4 host-exact NLL fixture has invalid token IDs or extent")
    return tuple(ids)


def parse_fixture(raw, vocab):
    data = json.loads(raw)
    if (type(data) is not dict or set(data) != {"schema", "mode", "documents"} or data["schema"] != SCHEMA
            or data["mode"] not in ("greedy", "sampled") or type(data["documents"]) is not list
            or not 1 <= len(data["documents"]) <= MAX_DOCUMENTS):
        raise ValueError("W4 host-exact NLL requires the bounded, single-mode fixture")
    ids, prompts, documents = set(), set(), []
    for item in data["documents"]:
        if type(item) is not dict or set(item) != {"id", "prompt", "continuation", "seed"}:
            raise ValueError("W4 host-exact NLL fixture has an invalid document")
        identity, seed = item["id"], item["seed"]
        if (type(identity) is not str or not 0 < len(identity) <= 128 or identity in ids
                or type(seed) is not int or not 0 <= seed < 1 << 63):
            raise ValueError("W4 host-exact NLL fixture has an invalid document identity or seed")
        prompt = _ids(item["prompt"], PROMPT, vocab)
        digest = sha256(",".join(map(str, prompt)).encode("ascii")).hexdigest()
        if digest in prompts:
            raise ValueError("W4 host-exact NLL fixture repeats an exact prompt")
        ids.add(identity)
        prompts.add(digest)
        documents.append(Document(identity, prompt, digest, _ids(item["continuation"], REPLY, vocab), seed))
    return data["mode"], tuple(documents)


def load_fixture(spec, vocab, *, retain):
    """Validate the same exact mounted input on every rank before the startup vote."""
    expected, separator, name = spec.partition(":")
    if (not separator or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected)
            or not Path(name).is_absolute()):
        raise ValueError("W4 host-exact NLL requires SHA256:/absolute/fixture.json")
    path = Path(name)
    try:
        if path.resolve(strict=True) != path:
            raise ValueError("W4 host-exact NLL fixture is redirected")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as file:
            before = os.fstat(file.fileno())
            if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= MAX_FIXTURE_BYTES:
                raise ValueError("W4 host-exact NLL fixture is not a bounded regular file")
            raw = file.read(before.st_size + 1)
            after = os.fstat(file.fileno())
    except OSError as error:
        raise ValueError("Cannot read the exact W4 host-exact NLL fixture") from error
    if (len(raw) != before.st_size or (before.st_mtime_ns, before.st_ctime_ns) != (after.st_mtime_ns, after.st_ctime_ns)
            or sha256(raw).hexdigest() != expected):
        raise ValueError("W4 host-exact NLL fixture does not match its exact SHA-256")
    return expected, parse_fixture(raw, vocab) if retain else None


def gold_rows(remaining, proposals):
    """Only rows after an exact gold prefix are causal. Include the row predicting the first mismatching proposal."""
    if not remaining or len(proposals) != DEPTH:
        raise ValueError("W4 host-exact NLL requires a nonempty gold tail and one native D5 frame")
    matched = 0
    for gold, draft in zip(remaining, proposals):
        if gold != draft:
            break
        matched += 1
    return remaining[:matched + 1], matched


def _logprobs(logits, labels, vocab, rows):
    # As in the ordinary teacher scorer, normalize FP32 over the complete
    # gathered vocabulary. No sampler filters enter held-out NLL.
    import torch

    if (not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (rows, vocab)
            or not logits.is_cuda or not logits.is_floating_point()):
        raise ValueError("W4 host-exact NLL did not receive the complete native vocabulary rows")
    ids = torch.tensor(labels, dtype=torch.long, device=logits.device)
    scores = torch.log_softmax(logits[:len(labels)].float(), -1).gather(1, ids[:, None])[:, 0].tolist()
    if len(scores) != len(labels) or any(not isfinite(score) or score > 0.0 for score in scores):
        raise ValueError("W4 host-exact NLL encountered invalid held-out target scores")
    return scores


class HostExactNLL:
    """Own one authorized document at a time on the scheduler's existing worker."""

    def __init__(self, digest, fixture, vocab):
        self.digest, self.vocab = digest, vocab
        self.mode, self.documents = fixture
        self.next_document = 0
        self.stream = None
        self.rows, self.frames = [], []
        self.pending = None

    def authorize(self, stream):
        if self.stream is not None or self.next_document >= len(self.documents):
            raise ValueError("W4 host-exact NLL needs an idle owner and its next declared document")
        doc = self.documents[self.next_document]
        policy = stream.sampling
        same_policy = policy is None if self.mode == "greedy" else (
            policy is not None and (policy.seed, policy.temperature, policy.top_k, policy.top_p, policy.min_p)
            == (doc.seed, 1.0, 0, 1.0, 0.0))
        if (tuple(stream.prompt) != doc.prompt or stream.count != REPLY or stream.draft is not True
                or stream.stop_eos or stream.vision is not None or stream.constraint is not None
                or stream.penalties is not None or stream.probabilities is not None or stream.token_limit is not None
                or stream.background or stream.owed or not same_policy):
            raise ValueError("W4 host-exact NLL request differs from the declared text, gold, or native sampling scope")

    def attach(self, stream):
        self.stream = stream

    def remaining(self, stream, position):
        start = len(self.rows)
        if (stream is not self.stream or self.pending is not None or position != PROMPT + start
                or len(stream.out) != start or start >= REPLY):
            raise ValueError("W4 host-exact NLL row or request ownership changed")
        gold = self.documents[self.next_document].continuation
        if start and stream.out[-1] != gold[start - 1]:
            raise ValueError("W4 host-exact NLL lost the committed teacher anchor")
        return gold[start:]

    @staticmethod
    def row(position, token, logprob, origin):
        return {"position": position, "id": token, "logprob": logprob, "origin": origin, "top": []}

    def single(self, stream, position, logits, origin):
        remaining = self.remaining(stream, position)
        anchor = origin == "prompt-end"
        if anchor != (position == PROMPT) or not anchor and origin != "ordinary":
            raise ValueError("W4 host-exact NLL single row has the wrong native origin")
        token = remaining[0]
        score, = _logprobs(logits, (token,), self.vocab, 1)
        self.rows.append(self.row(position, token, score, origin))
        return token

    def verify(self, stream, sequence, entry, proposals, decisions, logits):
        slot, anchor, token = entry
        remaining = self.remaining(stream, anchor + 1)
        if (slot != stream.slot or anchor != stream.fed or token != stream.out[-1]
                or len(decisions) != DEPTH + 1 or (self.frames and sequence != self.frames[-1]["sequence"] + 1)):
            raise ValueError("W4 host-exact NLL verifier frame did not preserve its owner, anchor or sequence")
        chosen, matched = gold_rows(remaining, proposals)
        for _, error in decisions[:len(chosen)]:
            if error is not None:
                raise error
        scores = _logprobs(logits, chosen, self.vocab, DEPTH + 1)
        rows = [self.row(anchor + 1 + i, t, p, [i, DEPTH + 1])
                for i, (t, p) in enumerate(zip(chosen, scores, strict=True))]
        frame = {"sequence": sequence, "slot": slot, "anchor_position": anchor,
                 "commit_keep_count": len(chosen), "proposal_prefix_matches": matched}
        self.pending = frame, rows
        return list(chosen)

    def settle(self, sequence, chosen):
        if self.pending is None:
            if chosen is not None:
                raise ValueError("W4 host-exact NLL native commit has no owned prepared rows")
            return
        frame, rows = self.pending
        self.pending = None
        if chosen is not None:
            if sequence != frame["sequence"] or chosen != [row["id"] for row in rows]:
                raise ValueError("W4 host-exact NLL native commit differs from the prepared teacher rows")
            self.rows.extend(rows)
            self.frames.append(frame)

    def complete(self, stream):
        if stream is not self.stream:
            raise ValueError("W4 host-exact NLL attempted to retire an unrelated request")
        rows, frames, pending = self.rows, self.frames, self.pending
        self.stream = self.pending = None
        self.rows, self.frames = [], []
        doc = self.documents[self.next_document]
        if (pending is not None or stream.error is not None or stream.cached != PROMPT or stream.prefill_s != 0.0
                or stream.cancel is not None and stream.cancel.is_set()
                or len(rows) != REPLY or tuple(stream.out) != doc.continuation or not frames):
            raise ValueError("W4 host-exact NLL request did not score and commit every declared label")
        ordinary = sum(row["origin"] == "ordinary" for row in rows)
        if (sum(frame["commit_keep_count"] for frame in frames) + ordinary != REPLY - 1
                or stream.rounds != len(frames) + ordinary or stream.drafted != DEPTH * len(frames)
                or stream.accepted != sum(frame["proposal_prefix_matches"] for frame in frames)):
            raise ValueError("W4 host-exact NLL native counters did not reconcile to the scored rows")
        record = {"schema": 1, "fixture_sha256": self.digest, "id": doc.id, "prompt_sha256": doc.prompt_sha256,
                  "mode": self.mode, "tier": "host_restore", "cached_tokens": stream.cached,
                  "continuation": rows, "verify_batches": frames, "ordinary_rows": ordinary,
                  "rounds": stream.rounds, "drafted": stream.drafted, "accepted": stream.accepted}
        self.next_document += 1
        return record
