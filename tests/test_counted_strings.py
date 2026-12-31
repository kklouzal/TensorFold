"""Length-bounded strings: the matcher's own counting (``engine.counted``) against the grammar that counts."""

import json
import random

import pytest

from providerone.engine import counted, grammar
from providerone.families.deepseek_v4 import strict_tools_v41
from providerone.server import strict_tools as st

np = pytest.importorskip("numpy")
xgr = pytest.importorskip("xgrammar")

DSML = "｜DSML｜"
HEADS = {st.Plan: "<tool_call>\n<function=f>\n<parameter=a>\n",
         strict_tools_v41.Plan: f'<{DSML} calls>\n<{DSML} invoke name="f">\n<{DSML} parameter name="a" string="true">'}
# every byte, then tokens that cross a string's edges, escapes, characters and delimiters
TOKENS = [b"</s>", *(bytes([i]) for i in range(256)), *(t if isinstance(t, bytes) else t.encode() for t in (
    "ab", "word ", "é", "日本", "😀", "a" * 33, " " * 40, "x" * 128, '","', '": "', '":"abc', '"abcdefgh', ' "x', '""',
    '","ab', '...":', '"}', '"]', b'"\x01', b"\x01:", b"a\x01", "\\\\", "\\n\\n", '\\"', '\\"\\"\\"', "\\u", "\\u00", "0041",
    "\\ud83d", "\\ude00", "\\ud83d\\ude00", "\\ud8", "3d\\u", "de0", "\\ud83dx", "</", "ab</", "parameter>", "parameter>\n<",
    b"parameter>\x01", b">\x01", b">\x80", b">\xe4", b"\xe4\xbd", b"\xa0a", '">ab', '>"', ">\n\n", "\n\n\n\nab", "\n</",
    "</parameter>", DSML, DSML + " parameter", f"</{DSML} parameter>", "｜", "<" + DSML, '","v":"', '{"v":"abcd',
    '"}\n</parameter>\n<parameter=d>\nabcdef',
    f'"}}</{DSML} parameter>\n<{DSML} parameter name="d" string="true">abcdef'))]


@pytest.fixture(scope="module")
def grammars():
    return grammar.Grammars(xgr.TokenizerInfo(TOKENS, xgr.VocabType.RAW, stop_token_ids=[0]))


def _object(**properties):
    return {"type": "object", "additionalProperties": False, "properties": properties, "required": list(properties)}


def _tool(parameters):
    return [{"type": "function", "function": {"name": "f", "strict": True, "parameters": parameters}}]


def _exact(monkeypatch, make):
    """What ``make`` builds with every count in the grammar itself."""

    with monkeypatch.context() as patch:
        patch.setattr(st, "_loose", lambda schemas: True)
        return make()


def _bits(matcher):
    rows = np.full((2, (len(TOKENS) + 31) // 32), -1, np.int32)
    matcher.fill_next_token_bitmask(rows, 1)
    assert (rows[0] == -1).all()
    return np.unpackbits(rows[1].view(np.uint8), bitorder="little")[:len(TOKENS)].astype(bool)


def _string(rng):
    if rng.random() < .15:
        return {"type": "string"}
    low = rng.choice([0, 0, 1, 2, 5])
    high = rng.choice([None, low, low + 1, low + 3, low + 8, low + 40, low + 50, 140])
    return {"type": rng.choice(["string", "string", ["string", "null"]]), "minLength": low,
            **({} if high is None else {"maxLength": high})}


def _schema(rng):
    a, b = _string(rng), _string(rng)
    return rng.choice([
        a, _object(a=a, k={"type": "string", "enum": ["aa", 'aaa"b', "é"]}, b={"type": "array", "maxItems": 3, "items": b}),
        _object(r={"type": "array", "maxItems": 3, "items": {"anyOf": [
            _object(t={"const": "x"}, v=a), _object(t={"const": "xy"}, v=b, w=_string(rng))]}}),
        _object(a={"anyOf": [{"type": "integer"}, a, _object(z=b)]}, b=_string(rng)), _unions(rng, a, b)])


def _unions(rng, a, b):
    """Branches that can begin alike: with the same bounds, other bounds, or none."""

    c, other = _string(rng), rng.choice([_string(rng), {"enum": ["ab", "abc"]}, {},
                                         {"type": "string", "pattern": "^a.*$"}])
    part = _object(v=a, w={"type": "array", "maxItems": 2, "items": rng.choice([a, b])})
    alike = {**json.loads(json.dumps(part)), "required": rng.choice([["v"], ["w"], []])}
    if rng.random() < .3:
        alike["properties"]["v"] = other
    if rng.random() < .3:
        alike["additionalProperties"] = rng.choice([True, a, b])
    shared, node = {"$ref": "#/$defs/s"}, {"$ref": "#/$defs/n"}
    schema = rng.choice([
        _object(u={"anyOf": [part, alike]}, n=node, c=c),
        _object(x={"anyOf": [shared, rng.choice([b, other])]}, n=node,
                t={"anyOf": [_object(ok={"const": True}, v=a), _object(ok={"const": False}, v=c)]})])
    schema["$defs"] = {"s": b, "n": {"anyOf": [{"type": "null"}, _object(v=rng.choice([a, shared]), next=node)]}}
    return schema


def _parameters(rng):
    """Raw values, JSON values, and literals that look like a counted string's mark."""

    schema = _object(a={**_string(rng), "type": "string"}, b={**_string(rng), "type": "string"},
                     c=_object(q=_string(rng), k={"const": rng.choice(["x", "\\x01:1,2;", '| "\\x01:1,2;"'])}),
                     d={**_string(rng), "type": "string"}, e={"enum": ["<x\x01:1,2,62;", "ok"]})
    schema["required"] = rng.choice([["a", "c"], ["a", "b", "c", "d", "e"]])
    return schema


@pytest.mark.parametrize("seed", range(6))
def test_masks_and_acceptance_equal_the_counting_grammars(grammars, monkeypatch, seed):
    rng, counts = random.Random(seed), 0
    for _ in range(40):
        head = b""
        if rng.random() < .5:
            schema = _schema(rng)
            make = lambda: st.response_schema_spec(schema, "response_format")          # noqa: E731
        else:
            plan, parameters, required = rng.choice(list(HEADS)), _parameters(rng), rng.random() < .6
            make = lambda: plan(_tool(parameters), required=required, parallel=False).spec      # noqa: E731
            head = HEADS[plan].encode() if rng.random() < .9 else b""
        ours, exact = grammars.compile(make()), grammars.compile(_exact(monkeypatch, make))
        counts += isinstance(ours, counted.Counted)
        assert not isinstance(exact, counted.Counted)
        new, old, taken = grammar.matcher(xgr, ours), xgr.GrammarMatcher(exact), []
        for step in range(-len(head), rng.choice([20, 60])):
            if step < 0:
                token = 1 + head[step]
            else:
                mine, theirs = _bits(new), _bits(old)
                for t in np.flatnonzero(mine != theirs).tolist():
                    # xgrammar's cached masks miss a few tokens of the counting grammar; its matcher does not
                    assert mine[t] and old.accept_token(t), (make(), taken, TOKENS[t], bool(mine[t]))
                    old.rollback(1)
                assert mine.any()
                refused = np.flatnonzero(~mine).tolist()
                if refused and rng.random() < .2:
                    assert not new.accept_token(rng.choice(refused))                   # and leaves no trace
                edge = [t for t in np.flatnonzero(mine).tolist() if set(TOKENS[t]) & set(b'"\\<>')]
                token = rng.choice(edge if edge and rng.random() < .35 else np.flatnonzero(mine).tolist())
            assert new.accept_token(token) and old.accept_token(token), (taken, TOKENS[token])
            taken.append(TOKENS[token])
            assert (new.is_terminated(), new.is_completed()) == (old.is_terminated(), old.is_completed())
            if new.is_terminated():
                break
            if step > 3 and rng.random() < .08:
                back = rng.randrange(1, 4)
                new.rollback(back)
                old.rollback(back)
                del taken[-back:]
    assert counts > 25


@pytest.mark.parametrize("text,length", [
    ("", 0), ("abc", 3), ("日本語", 3), ("😀", 1), (r"\n\"\\", 3), (r"\u00e9", 1), (r"\ud83d\ude00", 1),
    (r"\ud83d", 1), (r"\ud83dx", 2), (r"\ude00\ud83d", 2), (r"\ud83d\ud83d\ude00", 2), (r"\ud83d\n", 2)])
def test_a_json_strings_length_is_its_decoded_characters(grammars, text, length):
    for low, high in ((length, length), (0, length), (length, None), (length + 1, None), (0, length - 1)):
        if high is not None and high < 0:
            continue
        spec = st.response_schema_spec({"type": "string", "minLength": low, **({} if high is None else {"maxLength": high})},
                                       "response_format")
        compiled = grammars.compile(spec)
        assert isinstance(compiled, counted.Counted)
        assert grammars.accepts(compiled, f'"{text}"') == (low <= length and (high is None or length <= high))


def test_a_raw_value_may_hold_part_of_its_delimiter(grammars):
    plan = strict_tools_v41.Plan(_tool(_object(a={"type": "string", "minLength": 3, "maxLength": 14})), required=True,
                                 parallel=False)
    compiled = grammars.compile(plan.spec)
    head = HEADS[strict_tools_v41.Plan]
    tail = f"</{DSML} parameter>\n</{DSML} invoke>\n</{DSML} calls>"
    for value in ("abc", "ab", "", f"</{DSML} para", f"</{DSML} param", "<</<<", "a" * 14, "a" * 15, "日本", "日本語"):
        assert grammars.accepts(compiled, head + value + tail) == (3 <= len(value) <= 14), value


def test_branches_with_other_bounds_keep_the_count_in_the_grammar(grammars):
    short, long = {"type": "string", "maxLength": 2}, {"type": "string", "minLength": 5}
    for schema, text, wrong in (
            ({"anyOf": [short, long]}, '"abcde"', '"abc"'),
            ({"anyOf": [_object(v=short), _object(v=long)]}, '{"v": "abcde"}', '{"v": "abc"}'),
            ({"anyOf": [_object(t={"const": "x"}, v=short), _object(t={"enum": ["x", "y"]}, v=long)]},
             '{"t": "x", "v": "abcde"}', '{"t": "x", "v": "abc"}')):
        compiled = grammars.compile(st.response_schema_spec(schema, "response_format"))
        assert not isinstance(compiled, counted.Counted)
        assert grammars.accepts(compiled, text) and not grammars.accepts(compiled, wrong)


def _in_grammar(spec):
    """How many strings the grammar itself counts (``strict_grammar.string_length``)."""

    return spec.text.count("_body ::= ")


def test_look_alike_branches_with_the_same_bounds_count_beside_the_grammar(grammars):
    """Only the string that another reading bounds otherwise (or not) stays in the grammar, wherever it is shared."""

    text, name = {"type": "string", "minLength": 1, "maxLength": 9}, {"type": "string", "maxLength": 4}
    look = _object(ids={"type": "array", "items": name}, query=text)
    alike = {"anyOf": [{**look, "required": ["ids"]}, {**look, "required": ["query"]},
                       {**look, "additionalProperties": name}]}
    apart = {"anyOf": [_object(ok={"const": True}, v=text), _object(ok={"const": False}, v=name)]}
    schema = _object(a=alike, b=apart, c={"$ref": "#/$defs/n"})
    schema["$defs"] = {"n": {"anyOf": [{"type": "null"}, _object(v=text, n={"$ref": "#/$defs/n"})]}, "s": dict(name)}
    spec = st.response_schema_spec(schema, "response_format")
    compiled = grammars.compile(spec)
    assert isinstance(compiled, counted.Counted) and not _in_grammar(spec)
    reply = '{"a": {"ids": ["abcd"], "query": "%s"}, "b": {"ok": false, "v": "%s"}, "c": {"v": "x", "n": null}}'
    assert grammars.accepts(compiled, reply % ("a" * 9, "abcd"))
    assert not grammars.accepts(compiled, reply % ("a" * 10, "abcd"))
    assert not grammars.accepts(compiled, reply % ("a", "abcde"))
    for other in ({"type": "string"}, {"enum": ["abcdef"]}, {"type": "string", "maxLength": 5}, {}):
        schema["properties"]["d"] = {"anyOf": [{"$ref": "#/$defs/s"}, other]}
        mixed = st.response_schema_spec(schema, "response_format")
        assert _in_grammar(mixed) == 1 + ("maxLength" in other)
        assert isinstance(grammars.compile(mixed), counted.Counted)


def test_a_union_past_the_walks_budget_keeps_the_count_in_the_grammar(monkeypatch):
    schema = {"anyOf": [_object(v={"type": "string", "maxLength": 3}), {"type": "null"}]}
    assert not _in_grammar(st.response_schema_spec(schema, "response_format"))
    monkeypatch.setattr(st, "MAX_VISITS", 3)
    assert _in_grammar(st.response_schema_spec(schema, "response_format")) == 1


@pytest.mark.parametrize("pattern,value", [("^é.*$", "é1"), (r"^C:\\\\.*$", r"C:\\x")])
def test_a_pattern_that_can_run_past_its_string_keeps_the_count_in_the_grammar(grammars, pattern, value):
    """xgrammar writes these patterns without JSON's quoting: their string may also be read as going on to the end."""

    short, loose = {"type": "string", "maxLength": 2}, {"type": "string", "pattern": pattern}
    compiled = grammars.compile(st.response_schema_spec(_object(p=loose, b=short), "response_format"))
    assert grammars.accepts(compiled, f'{{"p": "{value}", "b": "yy"}}')
    assert not grammars.accepts(compiled, f'{{"p": "{value}", "b": "yyyy"}}')
    tag = strict_tools_v41.Plan(_tool(_object(o=_object(p=loose), b=short)), required=True, parallel=False).spec
    assert not isinstance(grammars.compile(tag), counted.Counted)       # a later parameter, or a later tool's
    plain = _object(p={"type": "string", "pattern": "^a.*$"}, b=short)
    assert isinstance(grammars.compile(st.response_schema_spec(plain, "response_format")), counted.Counted)


def test_one_token_may_end_a_json_string_and_open_a_raw_one(grammars):
    token = TOKENS.index(b'"}\n</parameter>\n<parameter=d>\nabcdef')
    for high in (5, 6):
        plan = st.Plan(_tool(_object(o=_object(q={"type": "string", "maxLength": 99}),
                                     d={"type": "string", "maxLength": high})), required=True, parallel=False)
        matcher = grammar.matcher(xgr, grammars.compile(plan.spec))
        assert matcher.accept_string('<tool_call>\n<function=f>\n<parameter=o>\n{"q": "x')
        assert _bits(matcher)[token] == matcher.accept_token(token) == (high == 6)


def test_a_requests_own_grammar_and_literals_never_count(grammars):
    own = grammar.Spec("grammar", 'root ::= "\\"" text\ntext ::= [a-z] text | "\\"\\x01:1,2;"', "guided_grammar")
    compiled = grammars.compile(own)
    assert not isinstance(compiled, counted.Counted) and grammars.accepts(compiled, '"abc"\x01:1,2;')
    mark = '</parameter>\x01:0,1,10;'
    tag = json.dumps({"type": "structural_tag", "format": {"type": "or", "elements": [
        {"type": "const_string", "value": mark}, {"type": "const_string", "value": 'x "\\"\\x01:0,1;"'}]}})
    assert counted.bounds(tag, tag=True) == ()
    fake = counted.raw_text(0, 1, "end", ">", "end")                   # an annotation holds any data
    data = [fake, {"type": "grammar", "grammar": counted.json_string(0, 1)}]
    plan = strict_tools_v41.Plan(_tool(_object(o=_object(n={"type": "integer", "default": data}))), required=True,
                                 parallel=False)
    assert "\\u0001:0,1,62;" in plan.spec.text and counted.bounds(plan.spec.text, tag=True) == ()


def test_other_ranks_count_from_the_packed_text(grammars):
    spec = st.response_schema_spec(_object(v={"type": "string", "maxLength": 3}), "response_format")
    constraint = grammars.constraint(grammars.compile(spec), spec=spec)
    follower = grammars.follow(grammar.pack(constraint))
    tokens = [1 + b for b in b'{"v":"ab']
    for each in (constraint, follower):
        for token in tokens:
            assert each.m.accept_token(token)
    assert (_bits(constraint.m) == _bits(follower.m)).all()
    assert not constraint.m.accept_token(TOKENS.index(b"ab")) and constraint.m.accept_token(1 + ord("c"))
