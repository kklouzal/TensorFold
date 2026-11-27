"""Private continuation-only quality witness for the two mixed DeepSeek schedules."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from hashlib import sha256
import json
import re
from threading import Lock

from tensorfold.engine.probabilities import Probabilities


def ordered_ids_digest(ids):
    return sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class ReplayRequest:
    key: str
    input_sha256: str
    forced: tuple[int, ...]


def from_plan(raw, expected_sha256):
    """Use one exact authenticated plan image; the ordinary generator supplies the prompt IDs."""
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("wrong mixed continuation plan")
    plan = json.loads(raw)
    if plan["schema"] != "tensorfold.deepseek.mixed-continuation-replay.v1":
        raise ValueError("unknown mixed continuation plan")
    requests = []
    arrivals = plan["requests"]
    if len(arrivals) != 17:
        raise ValueError("expected the 16 live incumbents and one newcomer")
    for count, item in zip((4096,) * 16 + (512,), arrivals, strict=True):
        forced = item["continuation_ids"]
        if (type(forced) is not list or len(forced) != count
                or any(type(token) is not int or not 0 <= token < 2**31 for token in forced)):
            raise ValueError("invalid authorized continuation")
        requests.append(ReplayRequest(item["key"], item["ordered_input_ids_sha256"], tuple(forced)))
    warmup = plan["warmup"]
    return Replay(requests, warmup["ordered_input_ids_sha256"], warmup["output_tokens"])


class ContinuationScores(Probabilities):
    """The engine sees a forced continuation but no prompt-scoring method."""

    def __init__(self, start, forced):
        super().__init__(0, start, len(forced))
        self.forced = forced
        self.origin_by_position = {}

    def origins(self, positions, origins):
        for position, origin in zip(positions, origins, strict=True):
            expected = "prompt-end" if position == self.start else (0, 1)
            if origin != expected or not self.start <= position < self.start + self.count:
                raise ValueError("unexpected mixed continuation origin")
            self.origin_by_position[position] = origin

    def packet(self, emitted):
        if tuple(emitted) != self.forced or len(self.rows) != self.count or len(self.origin_by_position) != self.count:
            raise ValueError("incomplete or changed mixed continuation")
        return [{"position": self.start + i, "id": row["id"], "logprob": row["logprob"],
                 "origin": self.origin_by_position[self.start + i]}
                for i, row in enumerate(self.emitted(emitted))]


class Replay:
    def __init__(self, requests, warmup_sha256, warmup_tokens):
        self.requests = {row.input_sha256: row for row in requests}
        if (len(self.requests) != len(requests) or len({row.key for row in requests}) != len(requests)
                or any(type(row.key) is not str or not row.key for row in requests)
                or any(type(digest) is not str or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                       for digest in (*self.requests, warmup_sha256))
                or warmup_sha256 in self.requests or type(warmup_tokens) is not int or warmup_tokens <= 0):
            raise ValueError("ambiguous mixed continuation authorization")
        self.warmup = (warmup_sha256, warmup_tokens)
        self.warmup_complete = False
        self.accepted = set()
        self.packets = {}
        self.lock = Lock()

    def claim(self, prompt, max_tokens):
        if (len(prompt) != 8192 or any(type(token) is not int or token < 0 for token in prompt)
                or type(max_tokens) is not int):
            raise ValueError("unexpected mixed continuation request shape")
        digest = ordered_ids_digest(prompt)
        row = self.requests.get(digest)
        if (row is None and (digest, max_tokens) != self.warmup
                or row is not None and max_tokens != len(row.forced)):
            raise ValueError("request is outside the mixed continuation plan")
        with self.lock:
            if digest in self.accepted:
                raise ValueError("mixed continuation request was already accepted")
            if row is not None and not self.warmup_complete:
                raise ValueError("mixed continuation warmup has not completed")
            self.accepted.add(digest)
        return row

    def complete_warmup(self, emitted_count):
        if emitted_count != self.warmup[1]:
            raise ValueError("incomplete mixed continuation warmup")
        with self.lock:
            self.warmup_complete = True

    def complete(self, row, packet):
        with self.lock:
            self.packets[row.key] = packet

    def result(self):
        with self.lock:
            if (not self.warmup_complete or len(self.accepted) != len(self.requests) + 1
                    or len(self.packets) != len(self.requests)):
                raise ValueError("mixed continuation run did not complete every authorized request")
            return [{"key": row.key, "ordered_input_ids_sha256": row.input_sha256, "scores": self.packets[row.key]}
                    for row in self.requests.values()]


@contextmanager
def install(engine_type, replay):
    """Install only in the isolated rank-zero diagnostic server, before accepting requests."""
    original = engine_type.generate

    @wraps(original)
    def generate(engine, prompt, max_tokens, sampling, on_tokens, draft=True, stop_eos=True, *,
                 probabilities=None, **kwargs):
        if probabilities is not None or stop_eos or kwargs.get("vision") is not None or kwargs.get("constraint") is not None:
            raise ValueError("mixed continuation replay requires the original unscored text request")
        row = replay.claim(prompt, max_tokens)
        emitted = []

        def deliver(tokens):
            emitted.extend(tokens)
            return on_tokens(tokens)

        if row is None:  # Keep the original warmup on the unscored generation path.
            result = original(engine, prompt, max_tokens, sampling, deliver, draft, stop_eos, **kwargs)
            replay.complete_warmup(len(emitted))
            return result
        if any(token >= engine.vocab for token in row.forced):
            raise ValueError("authorized continuation is outside the native vocabulary")
        scores = ContinuationScores(len(prompt), row.forced)
        result = original(engine, prompt, max_tokens, sampling, deliver, draft, stop_eos,
                          probabilities=scores, **kwargs)
        replay.complete(row, scores.packet(emitted))
        return result

    engine_type.generate = generate
    try:
        yield replay
    finally:
        engine_type.generate = original
