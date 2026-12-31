"""Hash n-gram rows on the host, resetting on EOS and checking derived constants against the checkpoint."""

from __future__ import annotations

import math

import numpy as np

from ..ngram_hash import head_tables, layer_multipliers, ngram_rows


class NGram:
    def __init__(self, *, vocab: int, ngram_size: int, heads_per_ngram: int, vocab_base: int, divisor: int,
                 seed: int, eos: int, embed_dim: int, ple_index: int = 0) -> None:
        self.n = ngram_size
        self.context = ngram_size - 1
        self.per_ngram = heads_per_ngram
        self.heads = self.context * heads_per_ngram
        self.eos = eos
        self.head_sizes, self.head_offsets, total = head_tables(vocab_base, self.heads, ple_index)
        self.multipliers = layer_multipliers(vocab, ngram_size, ple_index, seed)
        self.rows = math.ceil(total / divisor) * divisor
        self.dims = embed_dim // self.heads

    def check(self, multipliers, offsets, sizes) -> None:
        for name, shipped, derived in (("layer_multipliers", multipliers, self.multipliers),
                                       ("ngram_heads_offsets", offsets, self.head_offsets),
                                       ("ngram_heads_vocab_sizes", sizes, self.head_sizes)):
            shipped = np.asarray(shipped).astype(np.int64).reshape(-1)
            if not np.array_equal(shipped, derived):
                raise ValueError(f"{name}: checkpoint {shipped} != derived {derived}")

    def ids(self, history: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        """Row ids [L, heads] for ``tokens`` [L] after ``history`` [n-1] (EOS resets the n-grams)."""

        seq = np.concatenate([np.asarray(history, dtype=np.int64), np.asarray(tokens, dtype=np.int64)])[None]
        return self._rows(seq)[0, -len(tokens):]

    def ids_many(self, histories, windows) -> np.ndarray:
        """``ids`` of several windows, concatenated in order: [sum of window lengths, heads].

        Each window follows its own [n-1] history. Shorter windows are right-padded to the longest; a row's ids read
        only its own and earlier positions, so padding never reaches a real row (integer arithmetic: the rows equal
        one ``ids`` call per window)."""

        lengths = [len(tokens) for tokens in windows]
        if not lengths or min(lengths) < 1 or len(histories) != len(lengths):
            raise ValueError("n-gram windows require one history and at least one token each")
        width = max(lengths)
        seq = np.full((len(lengths), self.context + width), self.eos, dtype=np.int64)
        for row, (history, tokens) in enumerate(zip(histories, windows)):
            seq[row, :self.context] = history
            seq[row, self.context:self.context + len(tokens)] = tokens
        rows = self._rows(seq)[:, self.context:]
        return np.concatenate([rows[row, :n] for row, n in enumerate(lengths)])

    def _rows(self, seq: np.ndarray) -> np.ndarray:
        """Row ids [B, width, heads] at every position of ``seq`` [B, width] (EOS resets the n-grams)."""

        return ngram_rows(seq, eos=self.eos, n=self.n, per_ngram=self.per_ngram, multipliers=self.multipliers,
                          head_sizes=self.head_sizes, head_offsets=self.head_offsets)

    def initial_history(self) -> np.ndarray:
        return np.full((self.context,), self.eos, dtype=np.int64)
