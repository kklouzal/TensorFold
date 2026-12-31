"""The counts behind finished chat replies (``cuda.reply_audit``): where the next prompt stops matching, and invented calls.
Tokens here are characters, or pairs of them (id 1000 + n), so one text has several spellings in ids."""

from array import array

import pytest

from providerone.cuda import reply_audit
from providerone.cuda.reply_audit import Finished, ReplyAudit, invented_call

PAIRS = ["ab", "cd", "sum"]
END = 1                         # the end token, which no text shows
SYSTEM, TOOLS = "s" * 200, [{"type": "function", "function": {"name": "read_file"}}]


def decode(ids):
    return "".join(PAIRS[i - 1000] if i >= 1000 else "<end>" if i == END else chr(i) for i in ids)


def ids(text):
    return [ord(c) for c in text]


def turn(audit, prompt, out=(), cached=0, *, ask="hello", system=SYSTEM, tools=TOOLS, effort="high", answer=None, name="r"):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": ask}]
    return audit.read(Finished(name, array("i", prompt), cached, list(out), messages, tools, effort, answer, ("read_file",)))


@pytest.fixture
def audit():
    return ReplyAudit(decode)


def test_a_conversation_that_grows_counts_as_continued_and_logs_nothing(audit):
    prompt = ids("p" * 300)
    reply = [*ids("the sum"), END]
    assert turn(audit, prompt, reply) == [] and audit.outcomes["new"] == 1
    longer = [*prompt, *reply, *ids("next question")]
    assert turn(audit, longer, reply, cached=len(prompt)) == [] and turn(audit, longer, reply) == []
    assert turn(audit, [*longer, *reply[:-1], *ids("!")]) == []          # a cut reply's last id need not come back
    assert audit.outcomes == {"new": 1, "continued": 2, "repeated": 1, "reply": 0, "prompt": 0}


def test_a_reply_that_comes_back_in_other_ids_is_told_from_one_the_client_changed(audit):
    prompt = ids("p" * 300)
    reply = [*ids("say "), 1000, *ids("cd now"), END]                    # "say abcd now": the sampled spelling
    turn(audit, prompt, reply)
    other = [*prompt, *ids("say a"), *ids("b"), 1001, *ids(" now"), END, *ids("go on")]
    line, = turn(audit, other, name="q")
    assert line == (f"match q reply prompt={len(other)} cached=0 common=304 shared=304 reply_at=4/{len(reply)} same_text")
    assert audit.replies == {"same_text": 1, "other_text": 0} and audit.recomputed["same_text"] == len(reply) - 4
    audit = ReplyAudit(decode)
    turn(audit, prompt, reply)
    line, = turn(audit, [*prompt, *ids("say abcd not"), END])
    assert line.endswith("other_text") and audit.replies == {"same_text": 0, "other_text": 1}
    assert "abcd" not in line and "say" not in line


@pytest.mark.parametrize(("change", "named"), [
    ({"effort": "max"}, "effort"), ({"system": "t" * 200}, "system"), ({"tools": []}, "tools"),
    ({"effort": 1, "tools": []}, "effort,tools"), ({}, "messages")])
def test_a_prompt_that_changes_from_the_start_names_what_changed(audit, change, named):
    turn(audit, ids("p" * 700), ids("reply"))
    line, = turn(audit, ids("q" * 900), **change)
    assert f" prompt prompt=900 cached=0 common=0 shared=0 last_prompt=700 changed={named}" in line
    assert audit.outcomes["prompt"] == 1
    assert [name for name, count in audit.changed.items() if count] == [n for n in named.split(",") if n != "messages"]
    if change:                      # the old one is still remembered: going back to it continues it
        assert turn(audit, ids("p" * 700 + "reply" + "more")) == [] and audit.outcomes["continued"] == 1


def test_an_effort_of_another_name_is_not_blamed_for_a_later_change(audit):
    turn(audit, ids("p" * 700))
    line, = turn(audit, ids("p" * 500 + "q" * 300), effort="medium")
    assert line.endswith("common=448 shared=448 last_prompt=700 changed=messages")       # whole blocks


def test_tokens_another_prompt_shares_but_the_cache_lost_are_counted(audit):
    long = ids("p" * 9000)
    turn(audit, long, ids("reply"))
    line, = turn(audit, [*long, *ids("reply and more")], cached=1000)
    assert line.startswith("match r continued ") and " cached=1000 common=9005 shared=9005" in line
    line, = turn(audit, [*long[:8000], *ids("another chat")], cached=0, ask="other")      # a new one on the same start
    assert line.startswith("match r new ") and " shared=8000" in line
    assert turn(audit, [*long[:8000], *ids("a third")], cached=7000, ask="third") == []
    assert (audit.uncached, audit.uncached_tokens) == (2, 8005 + 8000)


def test_an_image_is_not_counted_as_lost_by_the_cache(audit):
    """Another picture of the same size has the same token ids here and other keys in the cache."""
    ask = [{"type": "text", "text": "what is it"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    turn(audit, ids("p" * 9000), ids("reply"), ask=ask)
    assert turn(audit, ids("p" * 9000), cached=0, ask=ask) == []
    assert (audit.uncached, audit.uncached_tokens) == (0, 0)


def test_a_digest_never_dumps_a_long_string_and_still_tells_contents_apart(monkeypatch):
    dumped = []
    real = reply_audit.json.dumps
    monkeypatch.setattr(reply_audit.json, "dumps", lambda *a, **k: (dumped.append(real(*a, **k)), dumped[-1])[1])
    message = lambda text, url: [{"role": "user", "content": [{"type": "text", "text": text},
                                                              {"type": "image_url", "image_url": {"url": url}}]}]
    text, url = "a" * 3_000_000 + "é\ud800", "data:image/png;base64," + "A" * 9_000_000
    one = reply_audit._digest(message(text, url))
    assert one == reply_audit._digest(message(text, url)) and max(map(len, dumped)) < 2000
    assert one != reply_audit._digest(message(text[1:] + "b", url)) and one != reply_audit._digest(message(text, url[:-1] + "B"))
    assert one != reply_audit._digest(message(text, url + "A"))


def test_the_remembered_conversations_are_bounded(audit, monkeypatch):
    monkeypatch.setattr(reply_audit, "CHATS", 3)
    for i in range(5):
        turn(audit, ids("p" * 70), ask=str(i))
    assert len(audit._chats) == 3 and audit.stats()["chats"] == 3


@pytest.mark.parametrize(("answer", "kind"), [
    ("I will.\n<tool_call>\n{}</tool_call>", "tool_call"), ("<tool_use><name>x", "tool_use"), ("<function=read_file>", "function"),
    ("<invoke name=\"x\">", "invoke"), ("  <read_file>\n<path>", "offered_name"), ("a <tool_call> in a sentence", None),
    ("```xml\n<tool_call>\n```\nThat is how.", None), ("````\n```\n<invoke>\n````\n<invoke>", "invoke"),
    ("<div>\n<functional>", None), ("    <tool_call>", None), ("", None)])
def test_invented_calls_are_told_by_kind(answer, kind):
    assert invented_call(answer, ("read_file",)) == kind


def test_invented_calls_are_counted_without_their_text(audit):
    assert turn(audit, ids("p"), answer="secret\n<read_file>") == ["invented_call r kind=offered_name"]
    turn(audit, ids("p"), answer="no call at all")
    turn(audit, ids("p"), answer="<tool_call>")
    assert audit.stats()["invented_calls"] == {"offered_name": 1, "tool_call": 1}


def test_the_thread_never_holds_a_reply_up_and_survives_a_failure(monkeypatch, capfd):
    import threading

    audit, go = ReplyAudit(decode), threading.Event()
    read = audit.read
    monkeypatch.setattr(audit, "read", lambda reply: (go.wait(10), read(reply))[1])
    reply = Finished("r", (1, 2, 3), 0, [4], [{"role": "user", "content": "x"}], [], None, None, ())
    for _ in range(reply_audit.PENDING + 5):
        audit.finished(reply)                       # returns while the thread waits
    assert audit.dropped >= 4
    audit.finished(reply)
    go.set()
    audit._queue.join()
    audit.finished(reply._replace(prompt=None))
    audit.finished(reply)
    audit._queue.join()
    assert audit.failed == 1 and "reply audit failed: TypeError" in capfd.readouterr().out
    assert audit.outcomes["new"] == 1 and audit.outcomes["repeated"] >= reply_audit.PENDING
