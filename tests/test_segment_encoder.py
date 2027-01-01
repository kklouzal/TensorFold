"""Chat text encoded a message at a time, each message's tokens cached, equals the text encoded whole."""

import random
import threading
import weakref
from array import array
from collections import OrderedDict

import pytest

tokenizers = pytest.importorskip("tokenizers")

from providerone.server.segments import LIMIT, SegmentEncoder, _size  # noqa: E402

OPEN, END = "<|im_start|>", "<|im_end|>"
PIECES = ["hello", " world", "\n", "  ", "\t", "é", "é", "日本語", "🙂", "<think>", "</think>", "<tool_call>",
          '{"a": 1}', END, "\n\n", " ", "x" * 40, "def f():\n    return 1\n", "İ", "\r\n", "1234567"]


def bpe():
    """A byte-level BPE with an NFC normalizer (Qwen's shape), trained here, and Qwen's added tokens."""

    tok = tokenizers.Tokenizer(tokenizers.models.BPE())
    tok.normalizer = tokenizers.normalizers.NFC()
    tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = tokenizers.decoders.ByteLevel()
    rng = random.Random(1)
    corpus = ["".join(rng.choice(PIECES) for _ in range(30)) for _ in range(300)]
    tok.train_from_iterator(corpus, tokenizers.trainers.BpeTrainer(
        vocab_size=600, initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet()))
    tok.add_special_tokens([OPEN, END])
    tok.add_tokens(["<think>", "</think>", "<tool_call>"])
    return tok


def chat(rng):
    text = "".join(f"{OPEN}{rng.choice(['system', 'user', 'assistant', 'tool'])}\n"
                   + "".join(rng.choice(PIECES) for _ in range(rng.randrange(0, 30))) + f"{END}\n"
                   for _ in range(rng.randrange(1, 10)))
    return (rng.choice(PIECES) if rng.random() < 0.2 else "") + text + (f"{OPEN}assistant\n" if rng.random() < .7 else "")


@pytest.mark.parametrize("limit", [30, 20_000, LIMIT])                # bytes: none, a few, all of them
def test_segments_equal_the_whole_text_with_any_cache_bound(limit):
    tok, rng = bpe(), random.Random(7)
    enc = SegmentEncoder(tok, OPEN, limit)
    convo = ""
    for turn in range(300):                                  # a growing conversation, sometimes edited
        convo = convo + chat(rng) if rng.random() < .8 else convo[: len(convo) // 2]
        assert enc.encode(convo) == tok.encode(convo, add_special_tokens=False).ids, turn
        other = chat(rng)
        assert enc.encode(other) == tok.encode(other, add_special_tokens=False).ids, turn
        packed = enc.encode(other, compact=True)                 # the same ids as one array('i')
        assert type(packed) is array and packed.typecode == "i"
        assert packed.tolist() == tok.encode(other, add_special_tokens=False).ids, turn
    assert enc.held == sum(_size(text, ids) for text, ids in enc.cache.items())
    assert enc.held <= limit


def test_oversized_segment_is_encoded_but_not_retained():
    tok = bpe()
    encoder = SegmentEncoder(tok, OPEN, 64)
    text = OPEN + "user\n" + "hello world " * 1000 + END
    assert encoder.encode(text) == tok.encode(text, add_special_tokens=False).ids
    assert encoder.held <= 64 and not encoder.cache


def test_threads_share_the_cache_and_each_gets_its_own_text():
    tok, rng = bpe(), random.Random(3)
    enc, texts, bad = SegmentEncoder(tok, OPEN, 500), [chat(rng) * 3 for _ in range(40)], []

    def work(offset):
        for i in range(200):
            text = texts[(offset + i) % len(texts)]
            if enc.encode(text) != tok.encode(text, add_special_tokens=False).ids:
                bad.append(text)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert bad == []


def test_an_opener_the_tokenizer_does_not_split_on_exactly_is_refused():
    tok = bpe()
    tok.add_special_tokens([tokenizers.AddedToken("<|lstrip|>", lstrip=True)])
    assert SegmentEncoder.qualifies(tok, OPEN)
    for opener in ("<|lstrip|>", "<|missing|>", "<think>"):   # <think> is added but normalized
        if not SegmentEncoder.qualifies(tok, opener):
            with pytest.raises(ValueError):
                SegmentEncoder(tok, opener)
    assert not SegmentEncoder.qualifies(tok, "<|lstrip|>") and not SegmentEncoder.qualifies(tok, "<|missing|>")


@pytest.mark.parametrize("change", ["ends with its prefix", "holds it", "special tokens encoded", "truncation",
                                    "padding"])
def test_a_tokenizer_whose_encoding_could_cross_the_opener_is_refused(change):
    tok = bpe()
    assert SegmentEncoder.qualifies(tok, OPEN)
    text = f"{OPEN}user\nxy{OPEN}assistant\n"
    if change == "ends with its prefix":                     # leftmost-longest: 'xy<|im' wins over the opener
        tok.add_tokens([tokenizers.AddedToken("xy<|im", normalized=False)])
    elif change == "holds it":
        tok.add_tokens([tokenizers.AddedToken(f"y{OPEN}", normalized=False)])
    elif change == "special tokens encoded":
        tok.encode_special_tokens = True
    elif change == "truncation":
        tok.enable_truncation(8)
    else:
        tok.enable_padding(length=64)
    assert not SegmentEncoder.qualifies(tok, OPEN)
    with pytest.raises(ValueError):
        SegmentEncoder(tok, OPEN)
    if change in ("ends with its prefix", "holds it"):     # the reason: split, the encoding differs from the whole one
        parts = [tok.encode(part, add_special_tokens=False).ids for part in (f"{OPEN}user\nxy", f"{OPEN}assistant\n")]
        assert parts[0] + parts[1] != tok.encode(text, add_special_tokens=False).ids


def test_a_qwen_template_gets_a_message_encoder_that_equals_the_whole_encode(tmp_path):
    pytest.importorskip("jinja2")
    from providerone.cuda.chat_template import ChatTemplate
    from providerone.cuda.server import _segment_encoder
    from tests.test_cuda_markers import TEMPLATE

    tok = bpe()
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text("{}")
    (tmp_path / "chat_template.jinja").write_text(TEMPLATE.replace("KEPT", "true"))
    template = ChatTemplate(tmp_path)
    enc = _segment_encoder(tok, template)
    assert enc is not None and enc.opener == OPEN
    rng = random.Random(5)
    talk = [{"role": "system", "content": "".join(rng.choice(PIECES) for _ in range(40))}]
    for turn in range(12):
        talk.append({"role": ("user", "assistant")[turn % 2], "content": "".join(rng.choice(PIECES) for _ in range(30))})
        text = template.render(talk, tools=None, enable_thinking=True)
        assert enc.encode(text) == tok.encode(text, add_special_tokens=False).ids, turn


def test_credits_precede_split_cache_lock_batch_and_python_getters():
    tok, calls, cache_calls = bpe(), [], []
    class Encoding:
        def __init__(self, value):
            self.value = value
        def __len__(self):
            return len(self.value)
        @property
        def ids(self):
            assert calls[-1][0] >= len(self.value)
            return self.value.ids
    class Guarded:
        def __getattr__(self, name):
            return getattr(tok, name)
        def encode_batch(self, missing, **kwargs):
            assert cache_calls and calls[-1][1]['entries'] >= len(missing)
            return [Encoding(value) for value in tok.encode_batch(missing, **kwargs)]
    encoder = SegmentEncoder(Guarded(), OPEN, limit=4096)
    text = f'{OPEN}user\né🙂{END}{OPEN}assistant\nanswer{END}'
    def cache_credit(limit, entries, chars):
        assert not encoder.lock.locked()
        cache_calls.append((limit, entries, chars))
    actual = encoder.encode(text, ids_credit=lambda n, **kw: calls.append((n, kw)), cache_credit=cache_credit)
    assert actual == tok.encode(text, add_special_tokens=False).ids
    assert cache_calls == [(4096, text.count(OPEN) + 1, len(text))]
    assert max(n for n, kw in calls) >= len(actual)
    # Cached arrays still require payment before constructing the output list.
    calls.clear()
    assert encoder.encode(text, ids_credit=lambda n, **kw: calls.append((n, kw)), cache_credit=cache_credit) == actual
    assert max(n for n, kw in calls) >= len(actual)


def test_fresh_segment_credits_cover_cumulative_arrays_not_only_largest_segment():
    tok, records = bpe(), []
    encoder = SegmentEncoder(tok, OPEN, limit=0)
    text = ''.join(f'{OPEN}user\n{value}{END}' for value in ['é🙂', 'long ' * 17, 'third 日本語'])
    result = encoder.encode(text, ids_credit=lambda n, **kw: records.append((n, kw)))
    assert result == tok.encode(text, add_special_tokens=False).ids
    counts = [len(tok.encode(OPEN + part, add_special_tokens=False)) for part in text.split(OPEN)[1:]]
    assert records[-1][0] >= 2 * sum(counts)
    assert not encoder.cache


def test_cache_credit_failure_happens_before_cache_or_native_batch():
    encoder = SegmentEncoder(bpe(), OPEN)
    primary = RuntimeError('cache pins denied')
    class Forbidden:
        def __enter__(self):
            pytest.fail('cache lock entered before credit')
        def __exit__(self, *args):
            pass
    encoder.lock = Forbidden()
    def denied(*args):
        raise primary
    with pytest.raises(RuntimeError) as caught:
        encoder.encode(OPEN + 'text', cache_credit=denied)
    assert caught.value is primary


def test_concurrent_publication_keeps_old_lock_entry_eligibility_and_lru_suffix():
    """Preserve the insert-all/trim semantics; naive per-insert eviction fails here."""
    from array import array

    from providerone.server.segments import _Segment
    tok = bpe()
    a, x, y = (OPEN + letter for letter in 'AXY')
    def entry(text):
        return _Segment(array('i', tok.encode(text, add_special_tokens=False).ids), array('i'))
    ea, ey = entry(a), entry(y)
    assert _size(a, ea) == _size(y, ey)
    class Concurrent:
        def __getattr__(self, name):
            return getattr(tok, name)
        def encode_batch(self, missing, **kwargs):
            assert missing == [x, y]
            with encoder.lock:
                encoder.cache[y] = ey
                encoder.cache.move_to_end(a)
                encoder.held += _size(y, ey)
            return tok.encode_batch(missing, **kwargs)
    encoder = SegmentEncoder(Concurrent(), OPEN, limit=2 * _size(a, ea))
    encoder.cache[a], encoder.held = ea, _size(a, ea)
    text = x + y
    assert encoder.encode(text, ids_credit=lambda n, **kw: None, cache_credit=lambda *args: None) == tok.encode(text, add_special_tokens=False).ids
    assert list(encoder.cache) == [a, x]
    assert encoder.held <= encoder.limit


def small_encoder():
    tok = tokenizers.Tokenizer(tokenizers.models.BPE(vocab={"a": 0, "b": 1, OPEN: 2}, merges=[]))
    tok.add_tokens([tokenizers.AddedToken(OPEN, normalized=False)])
    return SegmentEncoder(tok, OPEN)


def test_cache_size_failure_after_multiple_insertions_cannot_leave_it_over_limit(monkeypatch):
    from providerone.server import segments

    enc = small_encoder()
    first, second, third = (OPEN + value for value in ("a" * 512, "b" * 512, "a" * 513))
    enc.encode(first)
    enc.limit = enc.held + 16
    enc.cache.clear()
    enc.held = 0
    primary = MemoryError("controlled later cache size failure")
    def size(text, ids):
        if text == third:
            assert len(enc.cache) == 2 and enc.held > enc.limit
            raise primary
        return _size(text, ids)
    with monkeypatch.context() as patch:
        patch.setattr(segments, "_size", size)
        with pytest.raises(MemoryError) as caught:
            enc.encode(first + second + third)
        assert caught.value is primary and not enc.cache and enc.held == 0
    assert enc.encode(first) == enc.tok.encode(first, add_special_tokens=False).ids
    assert enc.held == sum(_size(text, ids) for text, ids in enc.cache.items()) <= enc.limit


@pytest.mark.parametrize("cut", ["size", "counter", "map-before", "map-after"])
def test_cache_publication_exhaustion_clears_charge_and_preserves_primary(monkeypatch, cut):
    from providerone.server import segments

    enc = small_encoder()
    enc.encode(OPEN + "a" * 512)
    new, primary = OPEN + "b" * 512, MemoryError("controlled cache publication failure")
    with monkeypatch.context() as patch:
        if cut == "size":
            def size(text, ids):
                if text == new:
                    raise primary
                return _size(text, ids)
            patch.setattr(segments, "_size", size)
        elif cut == "counter":
            class Counter(int):
                def __add__(self, other):
                    assert new not in enc.cache
                    raise primary
            enc.held = Counter(enc.held)
        else:
            class Publishing(OrderedDict):
                def __setitem__(self, key, value):
                    if key == new:
                        if cut == "map-after":
                            super().__setitem__(key, value)
                        raise primary
                    super().__setitem__(key, value)
            enc.cache = Publishing(enc.cache)
        with pytest.raises(MemoryError) as caught:
            enc.encode(new)
        assert caught.value is primary and not enc.cache and enc.held == 0
    enc.cache = OrderedDict(enc.cache)  # Retire the publication fault injector.
    assert enc.encode(new) == enc.tok.encode(new, add_special_tokens=False).ids
    assert enc.held == sum(_size(text, ids) for text, ids in enc.cache.items()) > 0


@pytest.mark.parametrize("cut", ["size", "counter", "map-before", "map-after"])
def test_cache_eviction_exhaustion_clears_charge_and_preserves_primary(monkeypatch, cut):
    from providerone.server import segments

    enc = small_encoder()
    old, new = OPEN + "a" * 512, OPEN + "b" * 512
    enc.encode(old)
    enc.limit = enc.held
    primary = MemoryError("controlled cache eviction failure")
    with monkeypatch.context() as patch:
        if cut in ("size", "counter"):
            class Size(int):
                def __rsub__(self, other):
                    raise primary
            def size(text, ids):
                if text == old:
                    assert text not in enc.cache
                    if cut == "size":
                        raise primary
                    return Size(_size(text, ids))
                return _size(text, ids)
            patch.setattr(segments, "_size", size)
        else:
            class Evicting(OrderedDict):
                def popitem(self, last=True):
                    if cut == "map-after":
                        super().popitem(last=last)
                    raise primary
            enc.cache = Evicting(enc.cache)
        with pytest.raises(MemoryError) as caught:
            enc.encode(new)
        assert caught.value is primary and not enc.cache and enc.held == 0
    assert enc.encode(new) == enc.tok.encode(new, add_special_tokens=False).ids
    assert list(enc.cache) == [new] and enc.held == _size(new, enc.cache[new]) <= enc.limit


def test_cache_containment_preserves_another_callers_borrowed_hit(monkeypatch):
    from providerone.server import segments

    enc = small_encoder()
    old, new = OPEN + "a" * 512, OPEN + "b" * 512
    expected = enc.encode(old)
    owner = weakref.ref(enc.cache[old].ids)
    native, entered, released, results, errors = enc.tok, threading.Event(), threading.Event(), [], []
    class Batch:
        def encode_batch(self, missing, **options):
            if not missing:
                entered.set()
                assert released.wait(3)
            return native.encode_batch(missing, **options)
    enc.tok = Batch()
    def read():
        try:
            results.append(enc.encode(old))
        except BaseException as error:  # noqa: BLE001 - surface every worker failure to the owning test
            errors.append(error)
    thread = threading.Thread(target=read)
    thread.start()
    primary = MemoryError("controlled competing publication failure")
    def size(text, ids):
        if text == new:
            raise primary
        return _size(text, ids)
    try:
        assert entered.wait(3)
        monkeypatch.setattr(segments, "_size", size)
        with pytest.raises(MemoryError) as caught:
            enc.encode(new)
        assert caught.value is primary and not enc.cache and enc.held == 0
        assert owner() is not None
    finally:
        released.set()
        thread.join(3)
    assert not thread.is_alive() and errors == [] and results == [expected]
    assert owner() is None


def test_concurrent_control_authority_change_does_not_publish_stale_positions():
    from providerone.server.prompt_origin import OriginText, trusted

    enc = small_encoder()
    old, outer, inner = (OPEN + value for value in ("aaa", "bbb", "aba"))
    enc.encode_origin(trusted(old), {2}, {2: [0]}, None)
    native = enc.tok
    class Batch:
        changed = False
        def encode_batch(self, missing, **options):
            if not self.changed:
                self.changed = True
                enc.encode_origin(trusted(inner), {0}, {0: [1]}, None)
            return native.encode_batch(missing, **options)
    enc.tok = Batch()
    assert enc.encode_origin(OriginText(outer), {2}, {2: [0]}, None) == [0, 1, 1, 1]
    assert enc._controls == frozenset({0})
    assert list(enc.cache) == [inner]
    assert enc.held == sum(_size(text, ids) for text, ids in enc.cache.items()) <= enc.limit


USER, THINK = "<｜User｜>", "<think>"            # DeepSeek-V4's message opener, and a control token in the text
# What may stand around a cut: line breaks and runs of them, every kind of white space, characters no split takes, digits
# and ideographs (the splits before the lines'), marks, and added tokens, whole and in parts
AROUND = ["\n", "\n", "\n\n", "\r\n", "\r", "\n \n", " \n", "\n ", "  ", "    ", "\t", "\x0b", "\x0c", "\x1c", "\x1f", "\x85",
          "\xa0", "\u2028", "\u2029", "\u3000", "\u200b", "\ufeff", "\x00", "\x7f", "a", "def", " word", "é", "e\u0301", "\u0301",
          "1", "1234567", "٣", "Ⅷ", "日本語", "かな", "カナ", ".", "...", " !", '",', "#include", "_x", "+", "€", "🙂", "👩\u200d💻",
          USER, THINK, "</think>", "<think", "｜User", "｜>", "<", "x" * 30]


def line_tokenizer(rule=None):
    """DeepSeek-V4's tokenizer but for its vocabulary, which is trained here: its normalizer, pre-tokenizer and
    post-processor, and some of its added tokens, which its text may spell."""
    from copy import deepcopy
    import json

    from providerone.server import segments

    processors = tokenizers.processors
    made = bpe().to_str()
    made = json.loads(made)
    made["normalizer"] = {"type": "Sequence", "normalizers": []}
    made["pre_tokenizer"] = deepcopy(segments._LINE_RULE) if rule is None else rule
    made["added_tokens"] = []
    for name in [name for name in made["model"]["vocab"] if name in (OPEN, END, THINK, "</think>", "<tool_call>")]:
        del made["model"]["vocab"][name]
    tok = tokenizers.Tokenizer.from_str(json.dumps(made))
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    tok.add_special_tokens([tokenizers.AddedToken("<｜end▁of▁sentence｜>", special=True)])
    tok.add_tokens([tokenizers.AddedToken(name, normalized=True) for name in (USER, THINK, "</think>")])
    return tok


def line_encoders(tok):
    """(an encoder that cuts long messages, one that never does)"""
    cutting, whole = (SegmentEncoder(tok, USER, identity_normalized=True) for _ in range(2))
    assert cutting._lines
    whole._lines = False
    return cutting, whole


@pytest.fixture(params=["trained", "checkpoint"])
def line_tok(request):
    import os
    from importlib.metadata import version
    from pathlib import Path

    if version("tokenizers") != "0.23.3":
        pytest.skip("the identity-normalizer route is proven for one tokenizers version")
    if request.param == "trained":
        return line_tokenizer()
    path = Path(os.environ.get("PROVIDERONE_DS41_MODEL", "")) / "tokenizer.json"
    if not path.exists():
        pytest.skip("set PROVIDERONE_DS41_MODEL to the served DeepSeek-V4.1 model directory")
    return tokenizers.Tokenizer.from_file(str(path))


def test_a_long_message_cut_at_lines_has_the_ids_and_controls_of_the_whole(line_tok, monkeypatch):
    from providerone.server import segments
    from providerone.server.prompt_origin import OriginText, trusted

    monkeypatch.setattr(segments, "PIECES", 1000)            # as many cuts as the floor below allows
    cutting, whole = line_encoders(line_tok)
    controls = {line_tok.token_to_id(name) for name in (USER, THINK, "</think>")}
    literal = {token: [1, 2] for token in controls}          # a control the request's own text spells
    rng, cuts = random.Random(11), 0
    for turn in range(500):
        monkeypatch.setattr(segments, "PIECE_CHARS", rng.choice((1, 2, 5, 20)))
        text = (USER if rng.random() < .8 else "") + "".join(rng.choices(AROUND, k=rng.randrange(1, 60)))
        cuts += sum(map(len, cutting._pieces([text]))) - 1
        for origin in (trusted(text), OriginText(text)):
            got = cutting.encode_origin(origin, controls, literal, None)
            assert got == whole.encode_origin(origin, controls, literal, None), (turn, text)
        assert cutting.encode(text) == line_tok.encode(text, add_special_tokens=False).ids, (turn, text)
    assert cuts > 600
    for text, entry in cutting.cache.items():
        assert whole.cache[text].controls == entry.controls and whole.cache[text].ids == entry.ids


def test_every_character_that_may_follow_a_cut_starts_a_pre_token():
    """Behind a line feed, whatever precedes it: no character that ``_LINE`` takes for visible is white space to the
    tokenizer's own rule (both planes that hold any)."""
    from providerone.server import segments

    every = [chr(c) for c in range(0x20000) if not 0xD800 <= c < 0xE000]
    for before in ("a\n", ".\n", " \r\n\n"):
        text = "".join(before + c for c in every)
        starts = {start for _, (start, _) in line_tokenizer().pre_tokenizer.pre_tokenize_str(text)}
        cuts = {match.end() for match in segments._LINE.finditer(text)}
        assert len(cuts) >= sum(not c.isspace() for c in every) and cuts <= starts


def test_pieces_are_few_long_and_end_at_lines(line_tok):
    from providerone.server import segments

    cutting, whole = line_encoders(line_tok)
    line = "A line of a file, with some words in it: 12345.\n"
    text = USER + line * 2000
    (pieces,) = cutting._pieces([text])
    assert "".join(pieces) == text and len(pieces) == segments.PIECES
    assert all(piece.endswith("\n") and len(piece) >= segments.PIECE_CHARS for piece in pieces)
    long, short = cutting._pieces([text, USER + line * 90])   # only what is longer than an equal part is cut
    assert len(long) == segments.PIECES and short == [USER + line * 90]
    (two,), (one,) = (cutting._pieces([USER + line * count]) for count in (90, 80))
    assert len(two) == 2 and len(one) == 1                  # two pieces of the least length, or none
    for endless in (USER + "x" * 50_000, USER + " " * 50_000 + "\n" * 50_000, USER + "a\n " * 20_000, ""):
        assert cutting._pieces([endless]) == [[endless]]   # no line that starts with a visible character
    assert cutting.encode(text) == whole.encode(text) == line_tok.encode(text, add_special_tokens=False).ids


def test_a_memory_accounting_caller_gets_whole_messages():
    tok, batches = line_tokenizer(), []

    class Recorded:
        def __getattr__(self, name):
            return getattr(tok, name)

        def encode_batch(self, texts, **options):
            batches.append(texts)
            return tok.encode_batch(texts, **options)

    encoder = SegmentEncoder(tok, USER, limit=0, identity_normalized=True)
    encoder.tok = Recorded()
    text = USER + "one line\n" * 1000
    plain = encoder.encode(text)
    assert encoder.encode(text, ids_credit=lambda *args, **kw: None) == plain
    assert len(batches[0]) > 1 and batches[1] == [text]


@pytest.mark.parametrize("change", ["another rule", "no rule", "a token with a line feed"])
def test_a_tokenizer_the_line_rule_is_not_proven_for_is_never_cut(change):
    from copy import deepcopy

    from providerone.server import segments

    rule = deepcopy(segments._LINE_RULE)
    if change == "another rule":
        rule["pretokenizers"][2]["pattern"]["Regex"] += "|\\n(?=a)"
    tok = line_tokenizer(rule)
    if change == "no rule":
        tok.pre_tokenizer = None
    elif change == "a token with a line feed":
        tok.add_tokens([tokenizers.AddedToken("\nEND", normalized=True)])
    encoder = SegmentEncoder(tok, USER, identity_normalized=True)
    assert not encoder._lines
    text = USER + "one line\nEND\n" * 1000
    assert encoder.encode(text) == tok.encode(text, add_special_tokens=False).ids
    raw = bpe()                                             # the raw opener's route, with its own pre-tokenizer
    assert not SegmentEncoder(raw, OPEN)._lines


@pytest.mark.parametrize("change", ["a normalizer", "no normalizer", "another post-processor", "no post-processor", "dropout", "another model"])
def test_the_normalized_opener_needs_the_components_it_is_proven_for(line_tok, change):
    assert SegmentEncoder.qualifies(line_tok, USER, identity_normalized=True)
    if change.endswith("normalizer"):
        line_tok.normalizer = tokenizers.normalizers.NFC() if change == "a normalizer" else None
    elif change.endswith("post-processor"):
        line_tok.post_processor = tokenizers.processors.ByteLevel(trim_offsets=True) if change.startswith("another") else None
    elif change == "dropout":
        line_tok.model.dropout = 0.1
    else:
        line_tok.model = tokenizers.models.WordLevel({"a": 0}, unk_token="a")
    assert not SegmentEncoder.qualifies(line_tok, USER, identity_normalized=True)
