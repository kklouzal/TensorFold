"""The thinking loop guard's detector and its gate (ThinkBudget with a loop), on synthetic text only."""
import random
import time

import pytest

from providerone.engine.call_gate import ThinkBudget, generate_gated
from providerone.engine.thought_loop import DEFAULT, RULES, LoopGuardConfig, NewlineTokens, ThoughtLoop, normalize

EOS, CHANNEL, END = 0, 1000, 1001                 # characters are their code points; markup is one token each
MARKUP = {EOS: "", CHANNEL: "<|channel>", END: "<channel|>"}


def decode(ids, **kwargs):
    return "".join(MARKUP[int(t)] if int(t) in MARKUP else chr(int(t)) for t in ids)


def chars(text):
    return [ord(c) for c in text]


def detector(config=DEFAULT):
    return ThoughtLoop(decode, NewlineTokens(decode), config)


def first_fire(text, config=DEFAULT, tokens=None):
    """(the index of the token the detector fired at, its rule), or None."""
    loop = detector(config)
    for index, token in enumerate(tokens if tokens is not None else chars(text)):
        rule = loop.feed(token)
        if rule is not None:
            return index, rule
    return None


def filler(count, start=0):
    """Distinct ordinary lines (each normalizes to its own text of at least 20 characters)."""
    return [f"note {i}: weigh option {i * 7919 % 100003} against plan {i * 31 + 5}" for i in range(start, start + count)]


def test_normalize_merges_case_list_markers_and_punctuation():
    variants = ["- Actually, 'the answer' is Final.", "* actually the answer is final!!", "3) ACTUALLY -- the answer -- is final",
                "> Actually: \"the answer\" is final?", "  •  actually the answer, is final"]
    assert {normalize(v) for v in variants} == {"actually the answer is final"}
    assert normalize("...!!!") == "" and normalize("   ") == ""


def test_one_line_fires_single_at_its_fifth_copy_and_punctuation_variants_count_as_one():
    line = "Actually, 'hello there friend' is the line. Final.\n"
    at, rule = first_fire(line * 6)
    assert rule == "single" and at == 5 * len(line) - 1               # the newline ending the fifth copy
    variants = "".join(f"{marker}Actually, hello there friend is the line{end}\n"
                       for marker, end in (("- ", "."), ("* ", "!"), ("", ""), ("1. ", "..."), ("> ", "?")))
    assert first_fire(variants)[1] == "single"
    assert first_fire(line * 4) is None
    assert first_fire("hmm\n" * 50) is None                             # under min_chars, alone or 3 together


def test_two_short_lines_fire_pair_and_three_fire_triple():
    a, b = "check the tone", "keep it brief"                        # each under 20 characters, together over
    text = f"{a}\n{b}\none\n{a}\n{b}\ntwo\n{a}\n{b}\nthree\n{a}\n{b}\n"
    assert first_fire(text) == (len(text) - 1, "pair")
    c = "then answer"
    text = f"{a}\n{b}\n{c}\none\n{a}\n{b}\n{c}\ntwo\n{a}\n{b}\n{c}\n"
    assert first_fire(text) == (len(text) - 1, "triple")


def block(lines, tag):
    """``lines`` distinct lines of one block, each one unit (under 64 characters; ``tag`` keeps blocks apart)."""
    return "".join(f"{tag} step {i}: weigh option {i} for the plan\n" for i in range(lines))


def test_a_long_looped_block_fires_triple_at_its_third_copy_up_to_the_window_limit():
    lead = "\n".join(filler(40)) + "\n"
    for lines in (3, 300, (DEFAULT.window - 3) // 2):           # 510 lines: the longest block the window catches
        copy = block(lines, "blk")
        third_unit = len(lead) + 2 * len(copy) + sum(len(line) + 1 for line in copy.split("\n")[:3]) - 1
        assert first_fire(lead + copy * 2) is None                          # a redraft repeats a block once
        assert first_fire(lead + copy * 3) == (third_unit, "triple")        # its third copy's third line
    too_long = block((DEFAULT.window - 3) // 2 + 1, "big")
    assert first_fire(lead + too_long * 5) is None                         # copies farther apart than the window


def test_a_block_repeated_farther_apart_than_the_window_is_not_cut():
    copy = block(300, "blk")

    def spaced(gap):                                                    # copies with distinct filler between them
        return "".join(copy + "\n".join(filler(gap, start=gap * n)) + "\n" for n in range(5))
    assert first_fire(spaced(250)) is None                              # copy starts 550 units apart
    assert first_fire(spaced(100))[1] == "triple"                       # 400 apart: three copies in 1,024 units


def test_a_block_of_long_lines_fires_at_its_third_copy():
    a = " ".join(f"alpha{i}" for i in range(120)) + "\n"              # ~840 one-character tokens each: cut at anchors
    b = " ".join(f"beta{i}" for i in range(120)) + "\n"
    assert first_fire((a + b) * 2) is None
    assert first_fire((a + b) * 3)[1] == "triple"                      # its third copy repeats every chunk triple


def word_text(ids, **kwargs):
    """A toy tokenizer: every id is its own word."""
    return "".join(f"w{int(t)} " for t in ids)


def word_fire(tokens):
    """(the index of the token the detector fired at, its rule) over word tokens, or None."""
    loop = ThoughtLoop(word_text, NewlineTokens(word_text))
    for index, token in enumerate(tokens):
        if loop.feed(token) is not None:
            return index, loop.rule
    return None


def test_unbroken_text_looping_with_any_period_up_to_120_tokens_is_caught_within_a_few_periods():
    # Anchors depend only on the ids around them, so a loop's chunks repeat with its own period wherever it starts in
    # a line: after a ramp (a window of anchors inside the loop, at most one capped chunk) it needs five copies of a
    # chunk of max(p, min_chunk_tokens) tokens or less (single) or about three periods (pair/triple). The bound
    # below has a margin of about 1.7x over the worst case measured (seeds 0-3, vocabularies of 2 to 5,000 ids).
    for p in range(1, 121):
        for seed in range(2):
            rng = random.Random(p * 1009 + seed)
            period = [rng.randrange(2 if seed else 5000) for _ in range(p)]
            prefix = [5000 + rng.randrange(5000) for _ in range(rng.choice((0, 37, 64, 333)))]   # unbroken, no loop
            found = word_fire(prefix + period * (2000 // p + 10))
            assert found is not None and found[0] >= len(prefix), (p, seed, found)
            assert found[0] - len(prefix) + 1 <= 8 * max(p, 16) + 128, (p, seed, found)


def test_unbroken_text_that_never_repeats_is_never_cut():
    for seed, vocab in ((1, 50_000), (2, 50)):              # a small vocabulary: k-grams recur, the text does not loop
        rng = random.Random(seed)
        assert word_fire([rng.randrange(vocab) for _ in range(20_000)]) is None


def test_varied_thought_with_occasional_repeats_is_not_cut():
    lines = []
    for i, line in enumerate(filler(600)):
        lines.append(line)
        if i % 150 == 0:
            lines.append("Let me check the plan again before answering.")   # 4 copies, far apart
        if i % 97 == 0:
            lines += ["Wait.", "Hmm.", ""]                                  # short and empty units
    assert first_fire("\n".join(lines) + "\n") is None


def test_repeats_spread_wider_than_the_window_never_fire_but_dense_ones_do():
    def spaced(gap):
        lines = []
        for copy in range(6):
            lines.append("Actually the user wants a warm reply here.")
            lines += filler(gap, start=copy * gap)
        return "\n".join(lines) + "\n"
    assert first_fire(spaced(300)) is None              # at most 4 copies inside any 1,024 units
    assert first_fire(spaced(200))[1] == "single"       # 5 copies inside 1,024 units


def test_a_loop_without_newlines_is_chunked_and_caught():
    sentence = "I should answer warmly but keep it short and in character, then check the word count again, "
    lead = "\n".join(filler(40)) + "\n"
    found = first_fire(lead + sentence * 60)                         # one character a token: a 92-token period
    assert found is not None and len(lead) <= found[0] < len(lead) + 8 * len(sentence) + 128
    found = first_fire(lead + "the " * 1000)                          # 8-token chunks: "the the "
    assert found is not None and len(lead) <= found[0] < len(lead) + 8 * 16 + 128


def test_a_newline_token_carrying_text_starts_the_next_unit():
    pieces = ["Actually", ", hello", " there", " friend.\nAct", "ually", ", hello", " there", " friend.\n"]
    vocab = {i + 2000: piece for i, piece in enumerate(dict.fromkeys(pieces))}
    ids = {piece: token for token, piece in vocab.items()}

    def text(tokens, **kwargs):
        return "".join(vocab[int(t)] for t in tokens)
    loop = ThoughtLoop(text, NewlineTokens(text))
    again = ["ually", ", hello", " there", " friend.\nAct"]            # each copy ends where the next begins
    script = [ids[p] for p in pieces[:4]] + [ids[p] for p in again] * 4
    rules = [loop.feed(t) for t in script]
    assert rules[-1] == "single" and rules.count(None) == len(script) - 1   # five copies, the fifth ends the script
    assert loop.feed(ids["ually"]) == "single"                               # stays fired


def test_cost_is_bounded_per_token():
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu",
             "nu", "xi", "omicron", "pi", "rho", "sigma", "tau"]
    vocab = {i: w for i, w in enumerate([*(w + " " for w in words), "\n"], start=3000)}
    newline = max(vocab)
    tokens, state = [], 12345
    while len(tokens) < 100_000:                         # ~100K tokens, ~560K characters of varied lines
        state = (state * 1103515245 + 12345) % (1 << 31)
        for _ in range(6 + state % 25):
            state = (state * 1103515245 + 12345) % (1 << 31)
            tokens.append(3000 + state % len(words))
        tokens.append(newline)

    def text(ids, **kwargs):
        return "".join(vocab[int(t)] for t in ids)
    loop = ThoughtLoop(text, NewlineTokens(text))
    started = time.perf_counter()
    for token in tokens:
        loop.feed(token)
    assert time.perf_counter() - started < 1.0 and loop.rule is None
    rng = random.Random(3)                               # 100K tokens without a newline: anchored chunks, same bound
    unbroken = [rng.randrange(50_000) for _ in range(100_000)]
    loop = ThoughtLoop(word_text, NewlineTokens(word_text))
    started = time.perf_counter()
    for token in unbroken:
        loop.feed(token)
    assert time.perf_counter() - started < 1.0 and loop.rule is None and len(loop._ids) < 64
    # a line repeated thousands of times with every rule off: still linear (a full window, three keys a unit)
    off = LoopGuardConfig(single_repeats=10**9, pair_repeats=10**9, triple_repeats=10**9)
    started = time.perf_counter()
    assert first_fire("Actually, 'hello there friend' Final.\n" * 20_000, config=off) is None
    assert time.perf_counter() - started < 3.0


@pytest.mark.parametrize("field", ["chunk_tokens", "min_chunk_tokens", "anchor_tokens", "anchor_window", "window",
                                   "min_chars", "single_repeats", "pair_repeats", "triple_repeats"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_config_refuses_nonpositive_or_non_integer_thresholds(field, value):
    with pytest.raises(ValueError):
        LoopGuardConfig(**{field: value})


def test_config_keeps_an_anchor_window_inside_every_chunk_span():
    assert LoopGuardConfig(anchor_window=57).anchor_window == 57          # 64 - 8 + 1: every chunk still ends at one
    for wrong in ({"anchor_window": 58}, {"chunk_tokens": 16, "min_chunk_tokens": 17}, {"anchor_tokens": 65}):
        with pytest.raises(ValueError):
            LoopGuardConfig(**wrong)


# --- the gate: ThinkBudget carrying a detector --------------------------------------------------------------------

CLOSE = [ord("\n"), END, ord("\n"), ord("\n")]
LOOP = "Actually, 'hello there friend' is the line. Final.\n"


def guard(budget=0, intent=None):
    gate = ThinkBudget(budget, CLOSE, END, stop_ids=(EOS,), decode=decode, loop=detector())
    gate.intent = intent
    return gate


def boundary(opened):
    from providerone.engine.grammar import AnswerBoundary
    return AnswerBoundary(None, think_end=END, think_starts=(CHANNEL,), thought_open=opened, decode=decode)


def run(reply, gate, width, answer="Done.", max_tokens=4000):
    """generate_gated as the server drives it: rounds of ``width`` tokens; the intent follows published tokens (and the
    forced close); a continuation after a cut writes ``answer`` and stops. (published reply, close index or None,
    the prompts each run started from)."""
    prompts, published, events = [], [], []

    def generate(prompt, count, feed):
        prompts.append(list(prompt))
        script = reply if len(prompts) == 1 else [*chars(answer), EOS]
        for at in range(0, min(count, len(script)), width):
            if feed(script[at:at + width]):
                break
        return {}

    def on_tokens(tokens):
        for token in tokens:
            if gate.intent is not None:
                if events and gate.intent.observed == events[0]:
                    gate.intent.force_think_close(token)
                else:
                    gate.intent.advance([token])
            published.append(token)
        return bool(tokens) and tokens[-1] == EOS
    generate_gated(generate, [7], max_tokens, [gate], on_tokens, on_think_close=events.append)
    return published, (events[0] if events else None), prompts


@pytest.mark.parametrize("width", [1, 3, 7, 16])
def test_the_guard_closes_a_looping_thought_after_the_round_it_fired_in(width):
    reply = chars(LOOP * 40)
    gate = guard()
    published, at, prompts = run(reply, gate, width)
    fired = 5 * len(LOOP) - 1                                 # the token the detector fired at
    cut = (fired // width + 1) * width                       # the first token of the next round becomes the close
    assert gate.loop_rule == "single" and not gate.open
    assert published[:cut] == reply[:cut] and published[cut:cut + 4] == CLOSE and at == cut + 1
    assert decode(published[cut + 4:]) == "Done." and len(prompts) == 2 and prompts[1][-4:] == CLOSE


def test_no_count_limit_without_a_loop_and_a_budget_still_closes_first():
    varied = chars("\n".join(filler(200)) + "\n")
    gate = guard()
    published, at, _ = run(varied, gate, 5, max_tokens=len(varied))
    assert at is None and published == varied and gate.loop_rule is None
    gate = guard(budget=30)                                   # the budget's close comes before the loop is seen
    published, at, _ = run(chars(LOOP * 40), gate, 4)
    assert at == 30 and gate.loop_rule is None and published[29:33] == CLOSE


def test_a_reply_that_never_opens_its_thought_is_never_cut():
    reply = chars(LOOP * 40)                                  # a direct answer that repeats itself
    gate = guard(intent=boundary(opened=False))
    published, at, _ = run(reply, gate, 3, max_tokens=len(reply))
    assert at is None and published == reply and gate.loop_rule is None


@pytest.mark.parametrize("width", [1, 4, 9])
def test_the_guard_starts_at_the_replys_thought_opener_or_inside_a_thought_the_prompt_opened(width):
    lead = chars(LOOP * 4)                                    # before the opener: answer text, never counted
    reply = [*lead, CHANNEL, *chars("thought\n"), *chars(LOOP * 40)]
    gate = guard(intent=boundary(opened=False))
    published, at, _ = run(reply, gate, width)
    assert gate.loop_rule == "single" and at is not None and published[at] == END
    # counting began after the opener's round: at least five copies after the opener, never the four before it
    assert at > len(lead) + 1 + 8 + 5 * len(LOOP) - 1
    gate = guard(intent=boundary(opened=True))
    published, at, _ = run(chars(LOOP * 40), gate, width)
    assert gate.loop_rule == "single" and published[at] == END and at <= 5 * len(LOOP) + width + 1


def test_a_natural_close_or_end_token_after_the_fire_is_left_alone():
    reply = [*chars(LOOP * 5), END, *chars(LOOP * 10)]          # fires at the fifth copy's newline; the model closes next
    gate = guard()
    published, at, _ = run(reply, gate, 1, max_tokens=len(reply))
    assert gate.loop_rule == "single" and at is None and published == reply and not gate.open
    reply = [*chars(LOOP * 5), EOS]
    gate = guard()
    published, at, _ = run(reply, gate, 1)
    assert at is None and published == reply


def test_the_answer_after_a_closed_thought_is_never_watched():
    reply = [*chars("short thought\n"), END, *chars(LOOP * 20)]
    gate = guard()
    published, at, _ = run(reply, gate, 3, max_tokens=len(reply))
    assert at is None and published == reply and gate.loop_rule is None


def test_rules_are_named_for_telemetry():
    assert RULES == ("single", "pair", "triple")
