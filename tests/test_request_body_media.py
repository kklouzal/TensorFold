"""``request_body.loads``: a request body with long inline media parses to what ``json.loads`` gives."""

import json

import pytest

from providerone.server import request_body
from providerone.server.request_body import LONG_URL, loads

LONG = "data:image/png;base64," + "iVBORw0KGgo+/=" * (LONG_URL // 14 + 1)
OTHER = LONG[:-3] + "ABC"
SHORT = "data:image/png;base64,iVBORw0KGgo="


def _bodies():
    part = lambda url: {"type": "image_url", "image_url": {"url": url}}          # noqa: E731
    quoted = json.dumps({"seen": LONG})                       # a tool result that itself spells a JSON with an image
    yield {"messages": [{"role": "user", "content": [part(LONG), {"type": "text", "text": "é \"data:x\" 漢"}, part(SHORT)]},
                        {"role": "tool", "content": quoted}, {"role": "user", "content": [part(OTHER), part(LONG)]}]}
    yield {"a": [LONG, [LONG, [OTHER]], {"b": LONG}], LONG: OTHER, "c": LONG + "é"}
    yield {"a": LONG + "\\", "b": "\\" + LONG, "c": LONG + "\n", "d": [], "e": None}
    yield {"a": 1}
    yield [LONG]


@pytest.mark.parametrize("ascii", (True, False))
@pytest.mark.parametrize("body", list(_bodies()))
def test_the_value_is_the_parsers(body, ascii):
    for indent in (None, 1):
        assert loads(json.dumps(body, ensure_ascii=ascii, indent=indent).encode()) == body


def test_a_repeated_key_keeps_its_last_value():
    raw = f'{{"a": "{LONG}", "a": "{OTHER}", "b": "{LONG}", "b": 1}}'.encode()
    assert loads(raw) == json.loads(raw) == {"a": OTHER, "b": 1}


def test_long_media_never_reaches_the_parser(monkeypatch):
    seen = []
    parse = request_body.json_nesting.loads
    monkeypatch.setattr(request_body.json_nesting, "loads", lambda raw: seen.append(len(raw)) or parse(raw))
    body = {"messages": [{"role": "user", "content": [{"image_url": {"url": LONG}}, {"image_url": {"url": OTHER}}]}]}
    assert loads(json.dumps(body).encode()) == body
    assert len(seen) == 1 and seen[0] < 500


@pytest.mark.parametrize("raw", (f'{{"a": "{LONG}\n"}}', f'{{"a": "x"{LONG}"}}', f'{{"a": "{LONG}"', f'{{"a": "{LONG}}}',
                                 f'{{"a": "{LONG}" "b"}}'))
def test_what_is_not_json_stays_refused_at_the_same_place(raw):
    with pytest.raises(json.JSONDecodeError) as plain:
        json.loads(raw)
    with pytest.raises(json.JSONDecodeError) as lifted:
        loads(raw.encode())
    assert str(lifted.value) == str(plain.value)


@pytest.mark.parametrize("odd", (b"", b"a"))
def test_utf_16_text_whose_bytes_read_like_media_is_that_text(odd):
    text = (b'"data:' + b"ab" * LONG_URL + odd + b'"' + (b"" if odd else b"b")).decode("utf-16-le")
    assert loads(json.dumps({"k": text}, ensure_ascii=False).encode("utf-16-le")) == {"k": text}
