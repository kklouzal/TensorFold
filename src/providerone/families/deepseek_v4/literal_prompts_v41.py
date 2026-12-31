"""ProviderOne's DeepSeek-V4.1 prompt: the family's default and only renderer.

Owned adaptation of ``encode_messages``/``render_message`` from DeepSeek-V4.1-Flash-1214's MIT
``encoding/encoding.py`` (vendor/encoding_dsv41.py, unmodified; LICENSES/DeepSeek-MIT.txt). The body follows
upstream statement for statement; string construction goes through the origin view, so encoder-written controls
stay trusted and request strings stay data. The last-user index is a pure function of the message list the loop
renders, so it is computed once instead of once per message.

Where it differs from that file it renders what DeepSeek's production toolkit does (deepseek-recipe 0.2.0):

  * a tool shows its name, description ("" without one) and parameters ({} without them), in that order.
    ``strict`` asks the server for constrained arguments and is not shown; other keys a client adds follow;
  * request text that spells ``<｜deepseek_image｜>`` is text (the file refuses the request);
  * a system message with nothing to show renders nothing (``prompts_v41._prepare``).

The toolkit shows no grounding markers as controls in tool arguments; the file does, and so does this renderer.
"""
from __future__ import annotations

import json

from providerone.server.prompt_origin import (MAX_ORIGIN_CHARS, OriginText, PromptEncodingError, as_origin,
                                             origin_concat, trusted)
from .literal_prompts import _NativeOrigin, _Template
from .vendor import encoding_dsv41 as native


_UNSHOWN = frozenset(('name', 'description', 'parameters', 'strict'))


def _shown_tool(function):
    """A tool's definition as the model reads it (the module's first difference)."""
    description, parameters = function.get('description'), function.get('parameters')
    return {'name': function['name'], 'description': '' if description is None else description,
            'parameters': {} if parameters is None else parameters,
            **{key: value for key, value in function.items() if key not in _UNSHOWN}}


def _assistant_text(text):
    """Assistant text as data, except the eight grounding markers (ref, box, point, polygon): the model generates
    them as control tokens and its reply comes back spelled out (upstream's ``_assistant_content``)."""
    if '<｜' not in text:
        return text
    parts, at = [], 0
    for match in native._GROUNDING_PATTERN.finditer(text):
        parts += (text[at:match.start()], trusted(match.group()))
        at = match.end()
    return origin_concat((*parts, text[at:])) if parts else text


class _V41Origin(_NativeOrigin):
    def __init__(self):
        super().__init__(native)

    def render_tools(self, tools):
        return _Template(native.TOOLS_TEMPLATE).format(
            tool_schemas=self.join('\n', [self.to_json(_shown_tool(tool)) for tool in tools]),
            dsml_token=self.dsml_token, tc_block_name=self.tool_calls_block_name,
            tool_call_tag_name=self.tool_call_tag_name, tool_parameter_tag_name=self.tool_parameter_tag_name,
            thinking_start_token=self.thinking_start_token, thinking_end_token=self.thinking_end_token)

    def encode_arguments_to_dsml(self, tool_call):
        arguments = tool_call['arguments']
        if not isinstance(arguments, dict):
            for _ in range(2):                       # upstream: JSON strings, including double-encoded ones
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except Exception:
                        break
                else:
                    break
            if not isinstance(arguments, dict):
                arguments = {'arguments': tool_call['arguments']}
        template = _Template('<{dsml_token}{tool_parameter_tag_name} name="{key}" string="{is_str}">'
                             '{value}</{dsml_token}{tool_parameter_tag_name}>')
        parts = [template.format(dsml_token=self.dsml_token, tool_parameter_tag_name=self.tool_parameter_tag_name,
                                 key=_assistant_text(OriginText(key)),
                                 is_str=trusted('true' if isinstance(value, str) else 'false'),
                                 value=_assistant_text(OriginText(value) if isinstance(value, str)
                                                       else self.to_json(value)))
                 for key, value in arguments.items()]
        return self.join('\n', parts)

    @staticmethod
    def render_reasoning_effort(index, thinking_mode, effort):
        # The closed, validated policy value: upstream renders and asserts it, the text is model-owned.
        return trusted(native.render_reasoning_effort(index, thinking_mode, effort))


def _render_message(o, index, messages, thinking_mode, drop_thinking, reasoning_effort, last_user_idx):
    assert 0 <= index < len(messages)
    assert thinking_mode in ['chat', 'thinking'], f'Invalid thinking_mode `{thinking_mode}`'
    msg = messages[index]
    role = msg.get('role')
    content = msg.get('content')
    tools = msg.get('tools')
    response_format = msg.get('response_format')
    tool_calls = msg.get('tool_calls')
    reasoning_content = msg.get('reasoning_content')
    wo_eos = msg.get('wo_eos', False)
    if tools:
        tools = native.tools_from_openai_format(tools)
    if tool_calls:
        tool_calls = native.tool_calls_from_openai_format(tool_calls)
    reasoning_effort_prompt = o.render_reasoning_effort(index, thinking_mode, reasoning_effort)
    prompt = o.SYSTEM_SP_TOKEN if index == 0 and (reasoning_effort_prompt or role == 'system') else trusted('')
    prompt += reasoning_effort_prompt
    if role == 'system':
        if index > 0:
            prompt += o.SYSTEM_SP_TOKEN
        prompt += o.system_msg_template.format(content=content or '')
        if tools:
            prompt += trusted('\n\n') + o.render_tools(tools)
        if response_format is not None:         # {} too: a schema that any JSON value satisfies
            prompt += trusted('\n\n') + o.response_format_template.format(schema=o.to_json(response_format))
    elif role == 'user':
        prompt += o.USER_SP_TOKEN
        content_blocks = msg.get('content_blocks')
        if content_blocks:
            parts = []
            for block in content_blocks:
                block_type = block.get('type')
                if block_type == 'text':
                    parts.append(block.get('text', ''))
                elif block_type == 'tool_result':
                    tool_content = block.get('content', '')
                    if isinstance(tool_content, list):
                        text_parts = []
                        for b in tool_content:
                            if b.get('type') == 'text':
                                text_parts.append(b.get('text', ''))
                            else:
                                text_parts.append(o.unsupported(b.get('type')))
                        tool_content = o.join('\n\n', text_parts)
                    parts.append(o.tool_output_template.format(content=tool_content))
                else:
                    parts.append(o.unsupported(block_type))
            prompt += o.join('\n\n', parts)
        else:
            prompt += content or ''
    elif role == 'latest_reminder':
        prompt += o.LATEST_REMINDER_SP_TOKEN + o.latest_reminder_msg_template.format(content=content)
    elif role == 'tool':
        raise NotImplementedError('deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()')
    elif role == 'assistant':
        thinking_part = trusted('')
        tc_content = trusted('')
        if tool_calls:
            tc_list = [o.tool_call_template.format(dsml_token=o.dsml_token, tool_call_tag_name=o.tool_call_tag_name,
                                                   name=native._tool_name_for_encoding(tc),
                                                   arguments=o.encode_arguments_to_dsml(tc))
                       for tc in tool_calls]
            tc_content += trusted('\n\n') + o.tool_calls_template.format(
                dsml_token=o.dsml_token, tool_calls=o.join('\n', tc_list), tc_block_name=o.tool_calls_block_name)
        summary_content = _assistant_text(as_origin(content or ''))
        rc = _assistant_text(as_origin(reasoning_content or ''))
        prev_has_task = index - 1 >= 0 and messages[index - 1].get('task') is not None
        if thinking_mode == 'thinking' and not prev_has_task:
            if not drop_thinking or index > last_user_idx:
                thinking_part = o.thinking_template.format(reasoning_content=rc) + o.thinking_end_token
        template = o.assistant_msg_wo_eos_template if wo_eos else o.assistant_msg_template
        prompt += template.format(reasoning=thinking_part, content=summary_content, tool_calls=tc_content)
    else:
        raise NotImplementedError(f'Unknown role: {role}')
    if index + 1 < len(messages) and messages[index + 1].get('role') not in ['assistant', 'latest_reminder']:
        return prompt
    task = messages[index].get('task')
    if task is not None:
        assert task in native.VALID_TASKS, f"Invalid task: '{task}'. Valid tasks are: {list(native.VALID_TASKS)}"
        task_sp_token = o.DS_TASK_SP_TOKENS[task]
        if task != 'action':
            prompt += task_sp_token
        else:
            prompt += o.ASSISTANT_SP_TOKEN
            prompt += o.thinking_end_token if thinking_mode != 'thinking' else o.thinking_start_token
            prompt += task_sp_token
    elif role == 'user' or (role == 'system' and index > 0):
        prompt += o.ASSISTANT_SP_TOKEN
        if not drop_thinking and thinking_mode == 'thinking':
            prompt += o.thinking_start_token
        elif drop_thinking and thinking_mode == 'thinking' and index >= last_user_idx:
            prompt += o.thinking_start_token
        else:
            prompt += o.thinking_end_token
    return prompt


def _place_images(blocks):
    """``blocks`` with each image part as the encoder's own (trusted) placeholder, in tool results too. Request text
    that spells the placeholder is data and stays text."""
    placed = []
    for block in blocks:
        if native._is_image_block(block):
            block = {'type': 'text', 'text': trusted(native.IMAGE_PLACEHOLDER)}
        elif isinstance(block, dict) and block.get('type') == 'tool_result' and isinstance(block.get('content'), list):
            block = {**block, 'content': _place_images(block['content'])}
        placed.append(block)
    return placed


def _place_message_images(o, messages):
    """Upstream's ``process_image_messages`` for messages this call owns, without its refusal of spelled placeholders
    and its image records (the server holds the decoded images)."""
    for msg in messages:
        if isinstance(msg.get('content'), list) and 'content_blocks' not in msg:
            msg['content_blocks'] = msg.pop('content')
        if msg.get('content_blocks'):
            msg['content_blocks'] = _place_images(msg['content_blocks'])
            if not isinstance(msg.get('content'), str):
                msg['content'] = o.join('\n\n', [block.get('text', '') for block in msg['content_blocks']
                                                 if isinstance(block, dict) and block.get('type') == 'text'])


def encode(messages, *, thinking_mode, reasoning_effort, drop_thinking=True, continued=False):
    """``encode_messages`` of the vendored encoder (no context, BOS added) with this module's differences and output
    origins. ``messages`` are request values (``prompt_origin.request_values``). ``continued``: they start with the
    assistant turn that follows a prompt encoded before (its reply prefix included), and only they are written;
    refused where they do not tell the whole conversation's text."""
    o = _V41Origin()
    messages = native.merge_tool_messages(messages)      # copies: the caller's messages stay as they are
    if continued:
        # the sort below puts results in the order of the last calls before them, here perhaps in the earlier prompt
        for msg in messages:
            if msg.get('role') == 'assistant' and msg.get('tool_calls'):
                break
            if sum(block.get('type') == 'tool_result' for block in msg.get('content_blocks') or ()) > 1:
                raise PromptEncodingError("tool results that follow no calls take their order from earlier messages")
    messages = native.sort_tool_results_by_call_order(messages)
    _place_message_images(o, messages)
    if continued:
        messages = [{'role': 'user', 'content': ''}, *messages]     # stands for the turn before; not written
    parts = [] if continued else [o.bos_token]
    effective_drop_thinking = drop_thinking and not any(m.get('tools') for m in messages)
    if thinking_mode == 'thinking' and effective_drop_thinking:
        messages = native._drop_thinking_messages(messages)
    last_user_idx = native.find_last_user_index(messages)
    # Upstream's ``prompt +=`` copies the whole origin-tracked prompt per message (quadratic in the conversation);
    # concatenate once instead, refusing at the same message as the incremental character budget did.
    size = sum(map(len, parts))
    for idx in range(int(continued), len(messages)):
        part = _render_message(o, idx, messages, thinking_mode, effective_drop_thinking, reasoning_effort,
                               last_user_idx)
        size += len(part)
        if size > MAX_ORIGIN_CHARS:
            raise PromptEncodingError("chat string exceeds the render-work character budget")
        parts.append(part)
    return origin_concat(parts)


def reserved_tokens(backend):
    """Every added token's spelling: in request text each is ordinary text, as in both of DeepSeek's encoders, whether
    or not this prompt format uses it (fill-in-the-middle, file, search and earlier tool-call markers included)."""
    return [token.content for token in backend.get_added_tokens_decoder().values()]
