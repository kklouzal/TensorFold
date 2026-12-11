"""The CUDA server's chat template: the checkpoint's own Jinja template, rendered as Hugging Face does."""
from __future__ import annotations

import json
import stat
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from tensorfold.chat_metadata import MissingChatTemplate, TemplateSource, resolve_chat_templates
from tensorfold.server.messages import _normalize_tool_call_arguments, late_system_role, normalize_messages
from tensorfold.server.request_options import effort_levels
from tensorfold.server.prompt_literals import (MAX_RENDER_BYTES, PromptEncodingError, PromptLiterals,
                                              RenderedPrompt, bounded_render)
from tensorfold.server.prompt_origin import origin_environment, trust_message_roles, trust_policy_strings, trusted
from tensorfold.token_metadata import resolve_token_roles, tokenizer_override
from tensorfold.checkpoint_metadata import read_json

from tensorfold.tensor_file import _regular_stream, checkpoint_path


@dataclass(frozen=True)
class CompiledTemplate:
    source: TemplateSource
    template: Any
    efforts: frozenset[str]
    late_system: str | None
    sha256: str


# Google's Gemma 4 template (google/gemma-4-26B-A4B-it@4d7ae498) and its four Harness derivatives scan from every
# message to the end of the conversation for the next non-tool role, and from every tool-calling message to the end
# for its results: O(messages^2) per render. Each scan's remaining iterations are empty once its flag is set, so for
# these exact sources the scans stop there (`break`; the environment enables loopcontrols): the same text in
# O(messages). Keyed by the bytes the proof covers (tests/test_gemma4_chat_template_linear.py); provenance still
# names the source as given.
_SCAN_STOPS = (("{%- set ns_tool_scan.stopped = true -%}", "{%- set ns_tool_scan.stopped = true -%}{%- break -%}"),
               ("{%- set next_nt.found = true -%}", "{%- set next_nt.found = true -%}{%- break -%}"))
LINEAR_SCAN_SOURCES = frozenset({
    "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",  # gemma4-chat-template-google-4d7ae498
    "c59098e2887e6739a3a64aa74fd2dd5e2e98ab3fbf27937a34e0421f2f4fed33",  # gemma4-chat-template-harness-20261119
    "c9bfe97c9d9e90beef33adfeaea4b38ec7e6b0410c3427cca6f82874fe950539",  # gemma4-chat-template-harness-20261119-t4
    "4577701d619a314a6b80f87de807a03d7d2f3fc8fe9cd323b135fea6aeddda7c",  # gemma4-chat-template-harness-20261208
    "6e40d0624f96f98cb45c18322ff0c352a4f11d8457d38a50e098e8a8ecf723c1",  # gemma4-chat-template-harness-20261208-t4
})


# What a Jinja render can read besides its arguments: the clock and Jinja's own randomness. A template using none of
# them renders a pure function of its arguments (``render_state``).
_IMPURE_NAMES = frozenset(("strftime_now", "lipsum"))
_IMPURE_FILTERS = frozenset(("random",))


def _pure(env, text: str) -> bool:
    """No name load of those globals (even one a template rebinds: conservative) and no use of those filters."""
    from jinja2 import nodes

    tree = env.parse(text)
    return not (any(node.name in _IMPURE_NAMES for node in tree.find_all(nodes.Name))
                or any(node.name in _IMPURE_FILTERS for node in tree.find_all(nodes.Filter)))


def _generation_extension():
    """Hugging Face's ``{% generation %}...{% endgeneration %}`` block (transformers' AssistantTracker): it marks the
    assistant span for ``return_assistant_tokens_mask`` and renders its body unchanged. Serving never asks for that
    mask, so the block is the body (Qwen4-35B-A3B's template uses it)."""
    import jinja2.ext
    from jinja2 import nodes

    class Generation(jinja2.ext.Extension):
        tags = frozenset({"generation"})

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.Scope(body, lineno=lineno)

    return Generation


def compiled_source(source: TemplateSource) -> str:
    """The Jinja text compiled for ``source``: its own text, with the proven scan stops for the sources above."""
    text = source.source
    if source.sha256 in LINEAR_SCAN_SOURCES:
        for old, new in _SCAN_STOPS:
            if text.count(old) != 1:
                raise AssertionError(f"chat template {source.sha256}: scan marker {old!r} is not unique")
            text = text.replace(old, new)
    return text


class ChatTemplate:
    """The model's own Jinja chat template, rendered the way Hugging Face's apply_chat_template does."""

    def __init__(self, model_dir: Path, *, template_file=None, template_name=None):
        import jinja2
        import jinja2.ext
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        self.options = (None if template_file is None else str(Path(template_file).expanduser().resolve()), template_name)
        self.specials = resolve_token_roles(model_dir)
        sources = resolve_chat_templates(model_dir, template_file=template_file, template_name=template_name)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        def raise_exception(message):
            raise jinja2.exceptions.TemplateError(message)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=[jinja2.ext.loopcontrols, _generation_extension()])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        env = origin_environment(env)
        compiled, routes, pure = {}, [], True
        probe_tools = [{"type": "function", "function": {"name": "tf_template_probe",
                        "parameters": {"type": "object", "properties": {}}}}]
        for route, source in enumerate(sources):
            if source not in compiled:
                text = compiled_source(source)
                pure = pure and _pure(env, text)
                compiled[source] = env.from_string(text), effort_levels(source.source), source.sha256
            template, efforts, fingerprint = compiled[source]
            late = late_system_role(lambda messages, template=template, tools=probe_tools if route else None:
                template.render(**self.specials, messages=messages, tools=tools, add_generation_prompt=False))
            routes.append(CompiledTemplate(source, template, efforts, late, fingerprint))
        self._routes = tuple(routes)
        self._render_state = tuple(route.sha256 for route in self._routes) if pure else None
        active = self._routes[0]
        self.template, self.efforts, self.late_system = active.template, active.efforts, active.late_system
        override = tokenizer_override()
        tokenizer_data = json.loads(override.text) if override is not None else (read_json(model_dir, "tokenizer.json") or {})
        self.literals = PromptLiterals(tokenizer_data, [route.source.source for route in self._routes],
                                       self.specials.values())

    def selected(self, *, tools=False):
        """The captured compilation used by this request route; no metadata I/O or compilation."""
        return self._routes[int(bool(tools))]

    def render_state(self):
        """What ``render`` reads besides its arguments (``cuda.prompt_reuse``): nothing when no route reads the clock
        (``strftime_now``) or Jinja's randomness (``lipsum``, ``random``): the routes' fingerprints; else None (a
        render that is not a pure function of its arguments is never reused)."""
        return self._render_state

    def provenance(self, *, tools=False):
        active = self.selected(tools=tools)
        return {"name": active.source.name, "source": active.source.origin, "sha256": active.sha256}

    def render(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None,
               enable_thinking: bool, extra: dict[str, Any] | None = None, allow_images: bool = False,
               allow_audio: bool = False, max_render_bytes: int = MAX_RENDER_BYTES,
               add_generation_prompt: bool = True, render_credit=None, render_time: datetime | None = None) -> str:
        active = self.selected(tools=tools)
        messages = _normalize_tool_call_arguments(normalize_messages(messages, late_system=active.late_system,
                                                                     allow_images=allow_images,
                                                                     allow_audio=allow_audio,
                                                                     audio_placeholders=allow_audio))
        try:
            if extra is not None and not isinstance(extra, dict):
                raise PromptEncodingError("chat template kwargs must be a mapping")
            if set(extra or {}) & {"messages", "tools", "add_generation_prompt"}:
                raise PromptEncodingError("chat template kwargs cannot replace prepared messages, tools or generation mode")
            if type(add_generation_prompt) is not bool:
                raise PromptEncodingError("generation prompt mode must be a boolean")
            values, _ = self.literals.protect({"messages": messages, "tools": tools or None,
                                              "extra": extra or {}}, max_bytes=max_render_bytes)
            kwargs = dict({key: trusted(value) for key, value in self.specials.items()},
                          messages=trust_message_roles(values["messages"]), tools=values["tools"],
                          add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking)
            if render_time is not None:
                if type(render_time) is not datetime:
                    raise PromptEncodingError("prepared template time must be a datetime")
                kwargs["strftime_now"] = render_time.strftime
            kwargs.update(values["extra"])
            trust_policy_strings(kwargs)
            text = bounded_render(active.template, kwargs, max_render_bytes,
                                  **({"render_credit": render_credit} if render_credit is not None else {}))
            return RenderedPrompt(text, self.literals.literals)
        except (PromptEncodingError, UnicodeError) as exc:
            from jinja2.exceptions import TemplateError

            raise TemplateError(str(exc)) from exc

    def encode(self, tokenizer, text, *, segments=None, ids_credit=None, cache_credit=None, compact=False):
        """Count and generate from the same provenance-aware token sequence: a list, or (``compact``) one
        ``array('i')`` of the same ids."""
        return self.literals.encode(tokenizer, text, segments=segments, ids_credit=ids_credit,
                                    cache_credit=cache_credit, compact=compact)


def load_chat_template(model_dir, *, template_file=None, template_name=None):
    """The server's prompt renderer: the family's own (its package's ``cuda_chat_template``, e.g. DeepSeek-V4.1's
    encoder), else the checkpoint's Jinja template."""
    root = Path(model_dir)
    if (root / "config.json").is_file():
        from tensorfold.families import families, model_type

        family = families().get(model_type(root))
        hook = getattr(family.package, "cuda_chat_template", None) if family is not None else None
        own = hook(root, template_file=template_file, template_name=template_name) if hook is not None else None
        if own is not None:
            return own
    return ChatTemplate(model_dir, template_file=template_file, template_name=template_name)


def prepare_chat_template(model_dir, *, template_file=None, template_name=None):
    """Capture before engine preparation; bare model APIs may have no chat metadata."""
    if template_file is None and template_name is None:
        root = Path(model_dir)
        path = checkpoint_path(root, "tokenizer.json")
        if not stat.S_ISDIR(root.stat().st_mode):
            raise NotADirectoryError(f"{root}: checkpoint metadata root must be a directory")
        try:
            (root / "tokenizer.json").lstat()
        except FileNotFoundError:
            return None
        # Establish presence/type without parsing the tokenizer twice. The
        # immutable checkpoint contract spans this admission and its later read.
        with _regular_stream(path):
            pass
    try:
        return load_chat_template(model_dir, template_file=template_file, template_name=template_name)
    except MissingChatTemplate:
        if template_file is not None or template_name is not None:
            raise
        return None
