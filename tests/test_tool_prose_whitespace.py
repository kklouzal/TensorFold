"""Whitespace around tool calls is held until the server can classify it."""
import pytest

from providerone.server.tool_policy import visible_tool_prose
from tests.test_tool_call_repair import function, reply_events, stream_summary


@pytest.mark.parametrize('white', [' ', ' \n', '\t\r\n', '\u2003'])
def test_cumulative_tool_visibility_holds_only_ambiguous_whitespace(white):
    assert visible_tool_prose(white) == visible_tool_prose(white, calls=True) == ''
    assert visible_tool_prose(white, calls=False) == white
    prose = white + 'Meaningful ```text\n data \n``` ' + white
    assert visible_tool_prose(prose) == visible_tool_prose(prose, calls=True) == prose


@pytest.mark.parametrize('parallel', [False, True])
def test_whitespace_only_companion_never_streams_but_arguments_preserve_it(tmp_path, parallel):
    value = ' \n'
    call = f"<tool_call>\n{function('bash', command=value)}\n</tool_call>"
    frames, plain = reply_events(tmp_path, ' \n' + call, parallel_tool_calls=parallel)
    assert stream_summary(frames) == ('', [('bash', {'command': value})], 'tool_calls')
    assert plain['finish_reason'] == 'tool_calls'
    assert not plain['message']['content']


@pytest.mark.parametrize('parallel', [False, True])
def test_no_call_whitespace_is_restored_without_a_fake_call(tmp_path, parallel):
    raw = ' \n'
    frames, plain = reply_events(tmp_path, raw, parallel_tool_calls=parallel)
    assert stream_summary(frames) == (raw, [], 'stop')
    assert plain['finish_reason'] == 'stop'
    assert plain['message']['content'] == raw and not plain['message'].get('tool_calls')


def test_meaningful_prose_preserves_spaces_and_quoted_tool_markup_in_the_stream(tmp_path):
    raw = ' \nText `literal <tool_call>`'
    frames, _ = reply_events(tmp_path, raw)
    assert stream_summary(frames) == (raw, [], 'stop')
