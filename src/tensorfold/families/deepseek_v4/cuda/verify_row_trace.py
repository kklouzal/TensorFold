"""Private C1 first-divergence trace for the fixed 8K FastRUA witness.

Join rank rows and rank-zero decisions by mode, sequence and absolute target position.
Only a decision with `reached=True` belongs to the emitted path. Validate the anchor
and preceding proposal IDs against the sealed common prefix. Each alternative is
owned by exactly one vocabulary shard. Values are the raw signed FP32 words.
"""

import hashlib
import json


PROMPT_TOKENS = 8192
OUTPUT_TOKENS = 512
SAMPLED_SEED = 1086178204
PROMPT_SHA256 = {
    "greedy": "c75747d19ddfe3a5a4ba20cae068a6c6f9beed37eaa8f8396d38418154bbd160",
    "sampled": "15c4c1dff7cbdc4a5f8b4515db8e4a28fe95cc6c44e5ecb0c68f3c9034a98770",
}
TARGETS = {
    "greedy": ((8203, (4524, 35346)), (8208, (54186, 2619))),
    "sampled": ((8226, (260, 26740)), (8249, (33864, 2619))),
}


def _emit(event):
    print("[ds41 verify-row trace] " + json.dumps(event, separators=(",", ":")), flush=True)


def _policy(mode, stream):
    sampling = stream.sampling
    policy = (
        sampling is not None and sampling.seed == SAMPLED_SEED and sampling.temperature == 1.0
        and sampling.top_k == 0 and sampling.top_p == 1.0 and sampling.min_p == 0.0
    ) if mode == "sampled" else (sampling is None or sampling.temperature == 0.0)
    if (not policy or stream.count != OUTPUT_TOKENS or len(stream.prompt) != PROMPT_TOKENS
            or not stream.draft or stream.stop_eos or stream.owed or stream.token_limit is not None
            or stream.constraint is not None or stream.history is not None
            or stream.probabilities is not None or stream.forced is not None):
        raise ValueError("verify-row trace requires the exact cold C1 greedy or keyed sampled request")


def frozen_request(mode, stream):
    _policy(mode, stream)
    digest = hashlib.sha256(",".join(map(str, stream.prompt)).encode()).hexdigest()
    if stream.cached != 0 or digest != PROMPT_SHA256[mode]:
        raise ValueError("verify-row trace prompt or cache state differs from the frozen witness")


class VerifyRowTrace:
    def __init__(self, rank, vocab, depth, *, first_anchor=PROMPT_TOKENS, targets=None):
        self.rank = rank
        self.shard = vocab // 8
        self.depth = depth
        self.first_anchor = first_anchor
        self.targets = TARGETS if targets is None else targets
        self.last = {}
        self.requests = {}
        self.rows = self.decisions = 0
        self.limit = sum(map(len, self.targets.values())) * (depth + 1)

    def check_request(self, mode, stream, at):
        if mode not in self.targets:
            raise ValueError("verify-row trace received an unconfigured sampling mode")
        if mode not in self.requests:
            frozen_request(mode, stream)
            if at != self.first_anchor:
                raise ValueError("verify-row trace first anchor differs from the frozen witness")
            self.requests[mode] = stream.sid
        else:
            _policy(mode, stream)
            if self.requests[mode] != stream.sid:
                raise ValueError("verify-row trace permits one frozen request per sampling mode")

    def _candidates(self, mode, at):
        for position, alternatives in self.targets[mode]:
            row = position - at - 1
            if 0 <= row <= self.depth:
                yield position, alternatives, row

    def shards(self, sequence, count, full, sampled, entries, local, vocab_first):
        if count != 1 or len(entries) != 1 or full or sampled not in (0, 1):
            raise ValueError("verify-row trace requires unmasked C1 compact greedy or native keyed sampling")
        slot, at, anchor = entries[0]
        mode = "sampled" if sampled else "greedy"
        if mode not in self.targets:
            raise ValueError("verify-row trace received an unconfigured sampling mode")
        previous = self.last.get(mode)
        if ((previous is None and at != self.first_anchor)
                or (previous is not None and (sequence <= previous[0] or at <= previous[1]))):
            raise ValueError("verify-row trace received repeated or non-progressing request frames")
        self.last[mode] = sequence, at
        for position, alternatives, row in self._candidates(mode, at):
            if self.rows == self.limit:
                raise RuntimeError("verify-row trace exceeded its bounded shard receipts")
            import torch

            if (local.dtype != torch.float32 or local.shape != (self.depth + 1, self.shard)
                    or vocab_first != self.rank * self.shard):
                raise ValueError("verify-row trace native logit or vocabulary shard differs")
            owned = [token for token in alternatives if vocab_first <= token < vocab_first + self.shard]
            words = local[row].view(torch.int32) if owned else None
            values = [[token, int(words[token - vocab_first])] for token in owned]
            _emit({"kind": "shard", "rank": self.rank, "mode": mode, "sequence": sequence, "slot": slot,
                   "anchor_position": at, "anchor_id": anchor, "target_position": position, "verify_row": row,
                   "depth": self.depth, "vocab_first": vocab_first, "logit_words": values})
            self.rows += 1

    def decision(self, sequence, mode, slot, at, anchor, proposals, rows, chosen, emitted):
        for position, _, row in self._candidates(mode, at):
            if self.decisions == self.limit:
                raise RuntimeError("verify-row trace exceeded its bounded decision receipts")
            _emit({"kind": "decision", "rank": self.rank, "mode": mode, "sequence": sequence, "slot": slot,
                   "anchor_position": at, "anchor_id": anchor, "target_position": position, "verify_row": row,
                   "depth": self.depth, "proposals": proposals, "target_choices": [token for token, _ in rows],
                   "target_errors": [error is not None for _, error in rows], "committed_choices": chosen,
                   "emitted_choices": emitted, "commit_keep_count": len(chosen), "reached": row < len(chosen)})
            self.decisions += 1
