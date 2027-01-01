"""Chat prompts encoded a message at a time, each message's tokens cached by its text.

A conversation resends its whole history every turn; encoding it whole held the GIL for seconds at long contexts
(about 2 s at 724k tokens on a GB10) while the engine thread waited. Messages already seen now come from a cache and
new ones are encoded together with the GIL released, a long one in pieces at once where the tokenizer's rule allows it.
"""

from __future__ import annotations

import json
import re
import sys
import threading
from array import array
from collections import OrderedDict
from dataclasses import dataclass
from itertools import chain
from typing import Any

from providerone.server.prompt_origin import PromptEncodingError

LIMIT = 64 << 20         # bytes the cache holds: segment texts and their ids (about 7M tokens of English text)
PIECES = 8               # a batch's text is encoded in about this many equal parts at once, its long segments cut for it
PIECE_CHARS = 2000       # a segment is cut only into pieces of this many characters or more: about 1 ms of encoding each,
                         # several times what waking a thread for one costs

# The pre-tokenizer ``_LINE`` is proven for (DeepSeek-V4's): digits by threes, kana and ideographs, then words,
# punctuation and white space, each match a pre-token; the bytes of a pre-token are mapped one by one.
_LINE_SPLITS = (r"\p{N}{1,3}", "[一-龥\u3040-ゟ゠-ヿ]+",
                "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|"
                " ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+")
_LINE_RULE = {"type": "Sequence", "pretokenizers": [
    *({"type": "Split", "pattern": {"Regex": rule}, "behavior": "Isolated", "invert": False} for rule in _LINE_SPLITS),
    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]}
_LINE = re.compile(r"\n(?=\S)")      # a cut is made behind this line break


@dataclass(frozen=True, slots=True)
class _Segment:
    ids: array
    # Original-tokenizer control positions: token index, start, end, automatic.
    # Origin decisions are request-local and NEVER cached with the text.
    controls: array


class UnsupportedSegmentOpener(ValueError):
    """The current tokenizer cannot preserve encoding at this split."""


class SegmentEncoder:
    """``tok.encode(text, add_special_tokens=False).ids`` for chat text, a segment (from one ``opener`` to the next) at
    a time. Exact when the opener isolates the two sides before pre-tokenizing. The default requires a raw
    AddedToken. An explicit identity-normalizer route may qualify a normalized one. Thread-safe."""

    def __init__(self, tok: Any, opener: str, limit: int = LIMIT, *, identity_normalized: bool = False) -> None:
        if not self.qualifies(tok, opener, identity_normalized=identity_normalized):
            raise UnsupportedSegmentOpener(f"{opener!r} is not an added token the tokenizer splits on exactly")
        self.tok, self.opener, self.limit = tok, opener, int(limit)
        self.cache: OrderedDict[str, _Segment] = OrderedDict()
        self.held = 0
        self.lock = threading.Lock()
        self._controls = frozenset()
        self._lines = identity_normalized and self._splits_lines(tok)

    @staticmethod
    def _splits_lines(tok: Any) -> bool:
        """Whether a text's ids are those of its two parts, cut behind a line feed that a character other than white
        space follows; ``tok`` has passed ``_identity_normalized_opener``. Called p, the cut's place:

        - An added token's match across p would hold the line feed, which no added token does, and none takes white space
          or asks for a word's border beside it. So the matches are the same ones, each on its side of p, and the
          normalizer changes nothing.
        - The first two splits match no line feed: they cut the text between added tokens in the same places, and p lies
          in, or at the end of, a part that holds the line feed.
        - Of the third split's alternatives only ``[\\r\\n]*`` behind punctuation and ``\\s*[\\r\\n]+`` match a line feed,
          and one of them always does. Both end at p, since the next character is neither: p ends a pre-token. Both
          white-space alternatives behind them are tried only on a run without a line break, so the character their
          lookahead reads lies before the line feed. No alternative looks back or matches nothing, so the search goes
          on from p as from a text's start.
        - Each pre-token is mapped to bytes and merged by itself (a BPE without dropout).

        Python's white space (``\\S`` in ``_LINE``) holds all of the tokenizer's, and four control characters more."""
        rule = tok.pre_tokenizer
        return (rule is not None and json.loads(rule.__getstate__()) == _LINE_RULE
                and not any("\n" in token.content for token in tok.get_added_tokens_decoder().values()))

    def _pieces(self, segments: list[str]) -> list[list[str]]:
        """Each segment whole, or cut where ``_splits_lines`` proves the ids the same: a segment longer than one of
        ``PIECES`` equal parts of the whole batch, at the first line that starts behind each such part, as long as
        ``PIECE_CHARS`` and more follow it. A long line is never cut."""
        size = max(PIECE_CHARS, sum(map(len, segments)) // PIECES + 1)
        out = []
        for segment in segments:
            pieces, start = [], 0
            while (cut := _LINE.search(segment, start + size, len(segment) - PIECE_CHARS + 1)) is not None:
                pieces.append(segment[start:cut.end()])
                start = cut.end()
            pieces.append(segment[start:] if start else segment)
            out.append(pieces)
        return out

    @staticmethod
    def qualifies(tok: Any, opener: str, *, identity_normalized: bool = False) -> bool:
        """Check that an added token isolates the text on either side before pre-tokenizing.

        No token can overlap its start, where leftmost-longest matching would prefer the earlier one.
        Strip flags, padding and truncation would make separately encoded segments differ.
        """

        added = list(tok.get_added_tokens_decoder().values())
        token = next((t for t in added if t.content == opener), None)
        if token is None or token.lstrip or token.rstrip or token.single_word:
            return False
        if token.special and tok.encode_special_tokens or tok.truncation is not None or tok.padding is not None:
            return False
        others = [t for t in added if t.content != opener]
        if any(opener in t.content[1:] or any(opener.startswith(t.content[i:]) for i in range(1, len(t.content)))
               for t in others):
            return False
        if identity_normalized:
            return token.normalized and SegmentEncoder._identity_normalized_opener(tok, opener, others)
        return not token.normalized

    @staticmethod
    def _identity_normalized_opener(tok, opener, others):
        from importlib.metadata import PackageNotFoundError, version

        try:
            if version("tokenizers") != "0.23.3":
                return False
        except PackageNotFoundError:
            return False
        # the components' own states: the whole tokenizer serialized, its vocabulary included, takes 0.2 s
        model, state = tok.model, lambda part: None if part is None else json.loads(part.__getstate__())
        if state(tok.normalizer) != {"type": "Sequence", "normalizers": []}:
            return False
        if type(model).__name__ != "BPE" or model.dropout is not None:
            return False
        if state(tok.post_processor) != {"type": "ByteLevel", "add_prefix_space": True,
                                         "trim_offsets": False, "use_regex": True}:
            return False
        # The raw AddedToken pass precedes the normalized pass. It cannot
        # consume any part of this opener, and matching at its start must
        # have no longer alternative or neighbor-dependent whitespace.
        for token in others:
            text = token.content
            if token.single_word or token.lstrip or token.rstrip or text.startswith(opener):
                return False
            if not token.normalized and (text in opener or any(
                    opener.endswith(text[:i]) for i in range(1, min(len(text), len(opener)) + 1))):
                return False
        return True

    def encode(self, text: str, *, ids_credit=None, cache_credit=None, compact: bool = False) -> list[int] | array:
        """The ids as a list, or (``compact``) as one ``array('i')``: the cached segments' arrays copied whole, no
        Python int made per token."""
        return self._encode(text, ids_credit=ids_credit, cache_credit=cache_credit, compact=compact)

    def encode_origin(self, text, controls, replacements, content_bounds, *, ids_credit=None, cache_credit=None,
                      compact: bool = False):
        return self._encode(text, frozenset(controls), replacements, content_bounds,
                            ids_credit=ids_credit, cache_credit=cache_credit, compact=compact)

    def _encode(self, text, controls=None, replacements=None, content_bounds=None, *, ids_credit=None,
                cache_credit=None, compact=False):
        origin = text if controls is not None else None
        if cache_credit is not None:
            # OriginText -> base str can copy: reserve before that conversion too.
            cache_credit(self.limit, str.count(text, self.opener) + 1, str.__len__(text))
        raw = str.__str__(text)
        parts = raw.split(self.opener)
        segments = ([parts[0]] if parts[0] else []) + [self.opener + p for p in parts[1:]]
        with self.lock:
            if controls is not None and controls != self._controls:
                # A new reserved-ID authority invalidates cached position data.
                self.cache.clear()
                self.held = 0
                self._controls = controls
            authority = self._controls
            known = {s: self.cache[s] for s in segments if s in self.cache}
            for segment in known:
                self.cache.move_to_end(segment)
        missing = list(dict.fromkeys(s for s in segments if s not in known))
        fresh = {}
        held_ids = held_positions = previous_native = 0
        entries = 4 * len(missing) + len(known)
        if ids_credit is not None:
            ids_credit(0, entries=entries)  # Before batch Encoding wrappers/fresh containers exist.
        # A caller that accounts its memory counts one encoding a segment, so its segments stay whole.
        whole = not self._lines or ids_credit is not None or len(raw) < 2 * PIECE_CHARS     # (too short for two pieces)
        cuts = [[segment] for segment in missing] if whole else self._pieces(missing)
        encodings = iter(self.tok.encode_batch([piece for pieces in cuts for piece in pieces], add_special_tokens=False))
        for segment, pieces in zip(missing, cuts):
            encoded = [next(encodings) for _ in pieces]
            if ids_credit is not None:
                count = len(encoded[0])
                ids_credit(held_ids + previous_native + 3 * count, entries=entries,
                           positions=held_positions + 4 * count)
            tokens = [encoding.ids for encoding in encoded]
            native_ids = tokens[0] if len(tokens) == 1 else list(chain.from_iterable(tokens))
            positions = array("i")
            if ids_credit is None:
                content = content_bounds(segment, native_ids) if content_bounds is not None else None
            else:
                content = None  # Previous segment's lookup has no remaining consumer.
                if content_bounds is not None:
                    content = content_bounds(segment, native_ids, ids_credit=ids_credit,
                                             credit_base=held_ids + 3 * count,
                                             positions_base=held_positions + 4 * count, entries_base=entries)
            first = base = 0                # the piece's first token and first character in the segment
            for piece, encoding, ids in zip(pieces, encoded, tokens):
                if authority and not authority.isdisjoint(ids):
                    for index, token in enumerate(ids):
                        if token in authority:
                            start, end = encoding.token_to_chars(index) or (0, 0)
                            automatic = encoding.special_tokens_mask[index] if start == end else 0
                            offsets = base + start, base + end
                            if content is not None:
                                offsets = content(token, *offsets)
                            positions.extend((first + index, *offsets, automatic))
                first, base = first + len(ids), base + len(piece)
            fresh[segment] = _Segment(array("i", native_ids), positions)
            if ids_credit is not None:
                held_ids += count
                held_positions += len(positions)
                previous_native = count
                content = None
        if ids_credit is not None:
            # Known cache arrays are separately pinned by cache_credit. Pay all
            # fresh arrays, last getter, mapped output and one source slice.
            output_count = maximum_slice = 0
            expansion = max((len(ids) for ids in (replacements or {}).values()), default=1)
            for segment in segments:
                entry = known.get(segment) or fresh[segment]
                maximum_slice = max(maximum_slice, len(entry.ids))
                output_count += len(entry.ids) + (len(entry.controls) // 4 * expansion if origin is not None else 0)
            ids_credit(held_ids + previous_native + output_count + maximum_slice,
                       entries=entries, positions=held_positions + 4)
        out = array("i") if compact else []     # the same appends and extends either way
        base = 0
        for segment in segments:
            ids = known.get(segment)
            entry = ids if ids is not None else fresh[segment]
            if origin is None:
                out.extend(entry.ids)
            else:
                at = 0
                for offset in range(0, len(entry.controls), 4):
                    index, start, end, automatic = entry.controls[offset:offset + 4]
                    if not 0 <= start <= end <= len(segment):
                        raise PromptEncodingError("cached tokenizer offsets exceed their segment")
                    token = entry.ids[index]
                    if start == end and not automatic:
                        raise PromptEncodingError("reserved input token has no source origin")
                    out.extend(entry.ids[at:index])
                    if start != end and any(origin._mask[base + start:base + end]):
                        out.extend(replacements[token])
                    else:
                        out.append(token)
                    at = index + 1
                out.extend(entry.ids[at:])
            base += len(segment)
        with self.lock:
            try:
                for segment, ids in fresh.items() if self._controls == authority else ():
                    size = _size(segment, ids)
                    if segment not in self.cache and size <= self.limit:
                        held = self.held + size
                        self.cache[segment] = ids
                        self.held = held
                while self.held > self.limit and self.cache:
                    self.held -= _size(*self.cache.popitem(last=False))
            except MemoryError:
                # Drop only this cache's owners before a partial publication or
                # eviction can escape with an invalid byte charge.
                self.cache.clear()
                self.held = 0
                raise
        return out


def _size(segment: str, entry: _Segment) -> int:
    """An entry's bytes: its text (1, 2 or 4 bytes a character) and its ids, objects included."""

    return (sys.getsizeof(segment) + sys.getsizeof(entry) + sys.getsizeof(entry.ids)
            + sys.getsizeof(entry.controls))
