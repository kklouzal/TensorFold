"""The required-tool gate inserts a valid call opener after the reasoning block."""

from __future__ import annotations

from providerone.engine.call_gate import CallGate

NL, END, NLNL = 91, 90, 92
OPEN, BLANK = 93, {NLNL, 94}
QWEN, NO_THINK, GEMMA, NAMED = "qwen", "no-think", "gemma", "named"
# The named call spells its lead and tool name one token at a time.
TEXT = {OPEN: "<tool_call>", 80: "=", 81: "a", 82: "b", 83: "c", 84: ">"}


def after(token):
    value = (5 * int(token) + 3) % 97
    return value if value not in (NL, END, NLNL) else (value + 4) % 97

def text(token):
    return TEXT.get(int(token), "?")


def encode(written):
    ids = {v: k for k, v in TEXT.items()}
    return [ids[c] for c in written]


def gate(kind):
    """Qwen's prompt opens the think block; Gemma 4's reply opens its own (here the chain's first two tokens)."""

    if kind == GEMMA:
        return CallGate(OPEN, BLANK.__contains__, think_open=after(8), think_end=after(after(8)))
    if kind == NAMED:
        return CallGate(OPEN, BLANK.__contains__, text=text, encode=encode, lead="=", names=["ab", "ac"], tail=">")
    return CallGate(OPEN, BLANK.__contains__, think_end=END, armed=kind != QWEN)


def meant(prompt, max_new, kind, *, budget=0):
    """The serial reply by hand: the budget's close, and the gate asked one token at a time."""

    out, last, check = [], prompt[-1], gate(kind) if kind else None
    while len(out) < max_new:
        tokens = [NL, END, NLNL] if budget and len(out) + 1 == budget else [after(last)]
        hit = check.cut(tokens) if check is not None and len(tokens) == 1 else None
        for token in (hit[1] if hit else tokens):
            if check is not None:
                check.observe(token)
            out.append(token)
        last = out[-1]
    return out[:max_new]


def test_the_cases_cut_where_meant():
    assert meant([8, 2], 6, NO_THINK)[0] == OPEN and after(2) != OPEN            # thinking off: the first word
    assert meant([3, 14, 15], 12, QWEN, budget=5)[4:8] == [NL, END, NLNL, OPEN]  # after the budget's close
    assert OPEN not in meant([5], 12, QWEN)                                      # a think block never closed
    reply = meant([9, 8], 6, GEMMA)                                              # the reply's own block, then
    assert reply[:3] == [after(8), after(after(8)), OPEN]                        # the answer's first word
    assert "".join(text(t) for t in meant([8, 2], 6, NAMED)[:5]) == "<tool_call>=ab>"   # lead and name forced


def test_a_sampled_opener_or_blank_passes_through():
    first = after(2)
    assert CallGate(first, lambda t: False).cut([first, 7]) is None
    assert CallGate(first, lambda t: False).cut([7, first]) == (0, [first])
    blank = CallGate(OPEN, {first}.__contains__)
    assert blank.cut([first, 7]) == (1, [OPEN]) and blank.cut([first, OPEN, 7]) is None
    thinking = CallGate(OPEN, BLANK.__contains__, think_end=END, armed=False)
    assert thinking.cut([7, END, NLNL, 8]) == (3, [OPEN]) and thinking.cut([7, 8]) is None
    channel = CallGate(OPEN, BLANK.__contains__, think_end=END, think_open=NL)
    assert channel.cut([NLNL, NL, 7, END, 8]) == (4, [OPEN]) and channel.cut([7]) == (0, [OPEN])


def test_the_lead_and_name_hold_to_the_offered_tools():
    named = gate(NAMED)
    assert named.cut([7]) == (0, [OPEN, 80])                                     # prose: the opener and the lead
    assert named.cut([OPEN, 80, 81, 83, 84, 7]) is None                          # "=ac>": an offered name
    assert named.cut([OPEN, 80, 81, 81]) == (3, encode("b>"))                    # "aa": the first name "a" starts
    assert named.cut([OPEN, 7]) == (1, encode("="))                              # the lead broken
    assert named.cut([OPEN, 80, 7]) == (2, encode("ab>"))                        # a name no tool has
    for token in [OPEN, 80, 81, 82, 84]:
        named.observe(token)
    assert named.done and named.cut([7, 7]) is None
